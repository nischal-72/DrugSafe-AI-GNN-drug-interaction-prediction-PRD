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


def build_claims(pairs: pd.DataFrame, categories: pd.DataFrame, seed: int = 0,
                 known: Optional[pd.DataFrame] = None) -> List[Tuple[Claim, bool]]:
    """(claim, is_true) for every pair: one TRUE claim, one FALSE claim with the same roles.

    FALSE categories avoid every category recorded for the pair (either order) in `known` (default: `pairs`).
    """
    rng = np.random.default_rng(seed)
    cats = categories.set_index("label", drop=False)
    kinds = {k: sorted(categories.loc[categories["direction"] == k, "effect_category"].unique())
             for k in ("symmetric", "precipitant->victim")}
    recorded: Dict[frozenset, set] = {}
    known = pairs if known is None else known
    for d1, d2, lbl in zip(known.drug1_id, known.drug2_id, known.label):
        recorded.setdefault(frozenset((d1, d2)), set()).add(cats.at[int(lbl), "effect_category"])
    out = []
    for i, (d1, d2, lbl) in enumerate(zip(pairs.drug1_id, pairs.drug2_id, pairs.label)):
        lbl = int(lbl)
        kind = cats.at[lbl, "direction"]
        true_cat = cats.at[lbl, "effect_category"]
        out.append((Claim(id=f"t{i}", text=f"true:{lbl}", precipitant_id=d1, victim_id=d2, claim_type="effect",
                          effect_category=true_cat, effect_label_id=lbl), True))
        options = [c for c in kinds[kind] if c not in recorded[frozenset((d1, d2))]]
        fcat = options[rng.integers(len(options))]
        flabels = sorted(categories.loc[(categories.effect_category == fcat) & (categories.direction == kind), "label"])
        flbl = int(flabels[rng.integers(len(flabels))])
        out.append((Claim(id=f"f{i}", text=f"false:{flbl}", precipitant_id=d1, victim_id=d2, claim_type="effect",
                          effect_category=fcat, effect_label_id=flbl), False))
    return out


def evaluate(claims: Sequence[Tuple[Claim, bool]], store: RecordStore, gnn_source: GNNEvidenceSource,
             taus: Sequence[float] = TAUS) -> pd.DataFrame:
    cat_names = list(store.categories["effect_category"].unique())
    evidence = []
    for c, truth in claims:
        fwd, rev = store.records_for_pair(c.precipitant_id, c.victim_id)
        assert not fwd and not rev and not store.listed(c.precipitant_id, c.victim_id), "records must be hidden"
        evidence.append((c, truth, gnn_source.get(c.precipitant_id, c.victim_id)))
    rows = []
    for tau in taus:
        res = [(truth, decide(c, [], [], g, tau, cat_names)) for c, truth, g in evidence]
        tagged_t = [TAG in r.tags for t, r in res if t]
        tagged_f = [TAG in r.tags for t, r in res if not t]
        tp, fp = sum(tagged_t), sum(tagged_f)
        rows.append({
            "tau_high": tau,
            "n_true": len(tagged_t), "n_false": len(tagged_f),
            "recall_true_tagged": tp / len(tagged_t),
            "false_alarm_rate": fp / len(tagged_f),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "share_unverifiable": sum(r.verdict == "UNVERIFIABLE" for _, r in res) / len(res),
            "n_supported": sum(r.verdict == "SUPPORTED" for _, r in res),
            "n_contradicted": sum(r.verdict == "CONTRADICTED" for _, r in res),
            "n_no_gnn": sum(g is None for _, _, g in evidence),
        })
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, meta: Dict[str, str]) -> str:
    lines = ["# Masked GNN-evidence evaluation", ""] + [f"- **{k}:** {v}" for k, v in meta.items()] + [
        "", "| tau_high | recall (TRUE tagged) | false-alarm rate (FALSE tagged) | precision | UNVERIFIABLE | "
            "SUPPORTED | CONTRADICTED |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in df.itertuples():
        lines.append(f"| {r.tau_high:.1f} | {r.recall_true_tagged:.3f} | {r.false_alarm_rate:.3f} | {r.precision:.3f} | "
                     f"{r.share_unverifiable:.3f} | {r.n_supported} | {r.n_contradicted} |")
    lines += ["", "Recall = share of TRUE claims tagged `model_predicted_unconfirmed`; false-alarm rate = share of "
              "FALSE claims tagged; precision = tagged TRUE / all tagged. Every verdict is UNVERIFIABLE because "
              "all records (and DrugBank id-list entries) of the held-out drugs are hidden.", ""]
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
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    meta = {"split": "cold_drug_s3 seed 0 TEST", "pairs": f"{args.n} (seed {args.seed})",
            "claims": f"{df.n_true[0]} TRUE + {df.n_false[0]} FALSE",
            "checkpoint": f"gnn_siamese_eval ({predictor.model_version})",
            "records hidden": f"all {len(held)} held-out drugs (exclude_drugs)",
            "pairs without GNN evidence": str(df.n_no_gnn[0])}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(df, meta), encoding="utf-8")
    print(f"-> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
