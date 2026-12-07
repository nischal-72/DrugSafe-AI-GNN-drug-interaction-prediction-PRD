"""Masked GNN-evidence evaluation (PRD 8.5 #2): records of held-out drugs hidden, GNN is the only evidence.

200 seeded pairs from the cold_drug_s3 seed 0 TEST split (both drugs unseen by the EVAL checkpoint).
Per pair: a TRUE claim from the true label (category, label id, direction, roles) and a FALSE claim
(another random category of the same kind of direction, not recorded for the pair). The verdict engine
must never return SUPPORTED (records are hidden); we measure how often model_predicted_unconfirmed fires.

    .venv/Scripts/python.exe scripts/eval_masked.py
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.verify.claims import Claim  # noqa: E402
from src.verify.evidence import GNNEvidenceSource, RecordStore, load_categories  # noqa: E402
from src.verify.verdict import decide  # noqa: E402

TAUS = (0.3, 0.4, 0.5, 0.6, 0.7)
TAG = "model_predicted_unconfirmed"


KINDS = ("true", "reversed", "opposite", "random")


def build_claims(pairs: pd.DataFrame, categories: pd.DataFrame, seed: int = 0,
                 known: Optional[pd.DataFrame] = None) -> List[Tuple[Claim, str]]:
    """(claim, kind) per pair: the TRUE claim and up to three FALSE claims with these kinds:

    reversed - same label, roles swapped (directional labels only; skipped if that direction is recorded);
    opposite - the opposite_category of the true label, same roles (only where one exists and is not recorded);
    random   - a random category of the same direction kind not recorded for the pair (either order).
    `known` (default: `pairs`) holds every recorded (drug1, drug2, label) used for these exclusions.
    """
    rng = np.random.default_rng(seed)
    cats = categories.set_index("label", drop=False)
    kinds = {k: sorted(categories.loc[categories["direction"] == k, "effect_category"].unique())
             for k in ("symmetric", "precipitant->victim")}
    known = pairs if known is None else known
    directed, unordered = set(), {}
    for d1, d2, lbl in zip(known.drug1_id, known.drug2_id, known.label):
        c = cats.at[int(lbl), "effect_category"]
        directed.add((d1, d2, c))
        unordered.setdefault(frozenset((d1, d2)), set()).add(c)

    def pick_label(cat: str, kind: str) -> int:
        ok = categories[(categories.effect_category == cat) & (categories.direction == kind)]
        precise = ok[ok.precise] if "precise" in ok else ok
        labels = sorted((precise if len(precise) else ok)["label"])
        return int(labels[rng.integers(len(labels))])

    def effect(cid, p, v, cat, lbl):
        return Claim(id=cid, text=f"{cid}:{lbl}", precipitant_id=p, victim_id=v, claim_type="effect",
                     effect_category=cat, effect_label_id=lbl)

    out = []
    for i, (d1, d2, lbl) in enumerate(zip(pairs.drug1_id, pairs.drug2_id, pairs.label)):
        lbl = int(lbl)
        kind, cat = cats.at[lbl, "direction"], cats.at[lbl, "effect_category"]
        out.append((effect(f"t{i}", d1, d2, cat, lbl), "true"))
        if kind != "symmetric" and (d2, d1, cat) not in directed:
            out.append((effect(f"r{i}", d2, d1, cat, lbl), "reversed"))
        opp = cats.at[lbl, "opposite_category"]
        if isinstance(opp, str) and (d1, d2, opp) not in directed:
            out.append((effect(f"o{i}", d1, d2, opp, pick_label(opp, kind)), "opposite"))
        options = [c for c in kinds[kind] if c not in unordered[frozenset((d1, d2))]]
        fcat = options[rng.integers(len(options))]
        out.append((effect(f"f{i}", d1, d2, fcat, pick_label(fcat, kind)), "random"))
    return out


def evaluate(claims: Sequence[Tuple[Claim, str]], store: RecordStore, gnn_source: GNNEvidenceSource,
             taus: Sequence[float] = TAUS) -> pd.DataFrame:
    """Per tau and claim kind: share tagged model_predicted_unconfirmed by the engine (claimed order for
    directional effects, either order for symmetric ones; DECISIONS #47), and the old rule for comparison
    (category probability >= tau in either order, #31). Records must be hidden, so nothing may be SUPPORTED."""
    cat_names = list(store.categories["effect_category"].unique())
    evidence = []
    for c, kind in claims:
        fwd, rev = store.records_for_pair(c.precipitant_id, c.victim_id)
        assert not fwd and not rev and not store.listed(c.precipitant_id, c.victim_id), "records must be hidden"
        evidence.append((c, kind, gnn_source.get(c.precipitant_id, c.victim_id)))
    rows = []
    for tau in taus:
        res = [(kind, decide(c, [], [], g, tau, cat_names)) for c, kind, g in evidence]
        old = [(kind, g is not None and max(g.forward.category_probs.get(c.effect_category, 0.0),
                                            g.reverse.category_probs.get(c.effect_category, 0.0)) >= tau)
               for c, kind, g in evidence]
        n_true_tagged = sum(TAG in r.tags for k, r in res if k == "true")
        for kind in KINDS:
            rs = [r for k, r in res if k == kind]
            if not rs:
                continue
            tagged = sum(TAG in r.tags for r in rs)
            rows.append({
                "tau_high": tau, "kind": kind, "n": len(rs),
                "share_tagged": tagged / len(rs),
                "share_tagged_either_order_old": sum(t for k, t in old if k == kind) / len(rs),
                "precision_vs_true": (n_true_tagged / (n_true_tagged + tagged) if kind != "true" and
                                      n_true_tagged + tagged else float("nan")),
                "share_unverifiable": sum(r.verdict == "UNVERIFIABLE" for r in rs) / len(rs),
                "n_supported": sum(r.verdict == "SUPPORTED" for r in rs),
                "n_contradicted": sum(r.verdict == "CONTRADICTED" for r in rs),
                "n_no_gnn": sum(g is None for c, k, g in evidence if k == kind),
            })
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, meta: Dict[str, str]) -> str:
    n = df[df.tau_high == df.tau_high.iloc[0]].set_index("kind")["n"]
    head = "| tau_high | " + " | ".join(f"{k} (n={n[k]})" for k in KINDS if k in n) + " |"
    sep = "| --- " * (1 + sum(k in n for k in KINDS)) + "|"
    lines = ["# Masked GNN-evidence evaluation", ""] + [f"- **{k}:** {v}" for k, v in meta.items()]
    for col, title in (("share_tagged", "Share tagged `model_predicted_unconfirmed` (current engine: claimed order "
                                        "for directional effects, either order for symmetric)"),
                       ("share_tagged_either_order_old", "Old rule, for comparison: category probability >= tau in "
                                                         "either order")):
        lines += ["", f"## {title}", "", head, sep]
        for tau, g in df.groupby("tau_high"):
            g = g.set_index("kind")
            lines.append(f"| {tau:.1f} | " + " | ".join(f"{g.at[k, col]:.3f}" for k in KINDS if k in g.index) + " |")
    lines += ["", "TRUE = the recorded label (category, label id, roles). FALSE kinds: reversed = same label with the "
              "roles swapped (directional labels only); opposite = the opposite category of the same quantity "
              "(metabolism / serum concentration labels only); random = a random unrecorded category of the same "
              "direction kind. Every verdict is UNVERIFIABLE (records and DrugBank id-list entries of the held-out "
              f"drugs are hidden): SUPPORTED {int(df.n_supported.sum())}, CONTRADICTED {int(df.n_contradicted.sum())} "
              "over all rows.", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/masked_eval.md")
    args = ap.parse_args()

    from src.verify.evidence import load_predictor

    ckpt = ROOT / "checkpoints" / "gnn_siamese_eval"
    test = pd.read_parquet(ROOT / "data/splits/cold_drug_s3/seed_0/test.parquet")
    held = set(pd.read_csv(ckpt / "heldout_test_drugs.csv")["drug_id"])
    sample = test.sample(n=args.n, random_state=args.seed).reset_index(drop=True)
    assert sample.drug1_id.isin(held).all() and sample.drug2_id.isin(held).all(), "both drugs must be held out"
    cats = load_categories(ROOT / "configs/effect_categories.csv")
    store = RecordStore.from_data(ROOT / "data", ROOT / "configs/effect_categories.csv", exclude_drugs=held)
    drugs = pd.read_parquet(ROOT / "data/processed/drugs.parquet", columns=["drug_id", "smiles"])
    predictor = load_predictor("eval", checkpoint_root=ROOT / "checkpoints")
    gnn = GNNEvidenceSource(predictor, dict(zip(drugs.drug_id, drugs.smiles)), cats, store.names)
    ml = pd.read_csv(ROOT / "data/processed/multilabel_pairs.csv")
    ml["label"] = ml["original_label"] - 1
    known = pd.concat([test[["drug1_id", "drug2_id", "label"]], ml[["drug1_id", "drug2_id", "label"]]])
    claims = build_claims(sample, cats, args.seed, known)
    df = evaluate(claims, store, gnn)
    assert (df.n_supported == 0).all(), "no claim may be SUPPORTED with records hidden"
    pd.set_option("display.width", 220)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    counts = df[df.tau_high == TAUS[0]].set_index("kind")["n"].to_dict()
    meta = {"split": "cold_drug_s3 seed 0 TEST", "pairs": f"{args.n} (seed {args.seed})",
            "claims": ", ".join(f"{k} {v}" for k, v in counts.items()),
            "checkpoint": f"gnn_siamese_eval ({predictor.model_version})",
            "records hidden": f"all {len(held)} held-out drugs (exclude_drugs)",
            "claims without GNN evidence": str(int(df[df.tau_high == TAUS[0]].n_no_gnn.sum()))}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    md = to_markdown(df, meta)
    out.write_text(md, encoding="utf-8")
    (ROOT / "docs/results/masked_eval.md").write_text(md, encoding="utf-8")  # committed summary copy
    print(f"-> {out.relative_to(ROOT)} and docs/results/masked_eval.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
