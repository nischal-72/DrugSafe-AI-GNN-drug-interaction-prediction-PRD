"""Annotation subset: 60 queries stratified by type (seeded) -> data/eval/annotation_queries.csv and a blind
sheet data/eval/claims_blind.csv holding only those queries' claims (no verdicts, reasons, tags, evidence or
raw answers). Refuses to overwrite a blind sheet that already has human labels.

record_directional queries come in pairs (both orders of one drug pair); whole pairs are sampled.

    .venv/Scripts/python.exe scripts/make_annotation_sheet.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_queries import BLIND_COLS  # noqa: E402

HUMAN_COLS = ["annotator1_label", "annotator2_label"]


def select(queries: pd.DataFrame, n: int = 60, seed: int = 0) -> pd.DataFrame:
    """Stratified by query_type, proportional to the type counts; record_directional sampled as order pairs."""
    rng = np.random.default_rng(seed)
    total = len(queries)
    picked = []
    for qtype, g in queries.groupby("query_type", sort=False):
        k = round(len(g) * n / total)
        if qtype == "record_directional":
            unit = g.drug_ids.map(lambda s: "|".join(sorted(s.split(";"))))
            keys = sorted(unit.unique())
            chosen = set(rng.choice(keys, size=k // 2, replace=False))
            picked.append(g[unit.isin(chosen)])
        else:
            picked.append(g.iloc[sorted(rng.choice(len(g), size=k, replace=False))])
    out = pd.concat(picked).sort_values("query_id")
    assert len(out) == n, f"stratified sizes sum to {len(out)}, not {n}"
    return out


def has_human_labels(path: Path) -> bool:
    if not path.is_file():
        return False
    old = pd.read_csv(path, dtype=str).fillna("")
    return bool((old.reindex(columns=HUMAN_COLS).fillna("") != "").any().any())


def blind_sheet(scoring: pd.DataFrame, query_ids) -> pd.DataFrame:
    s = scoring[scoring.query_id.isin(set(query_ids)) & (scoring.claim_id.fillna("") != "")]
    return s.reindex(columns=BLIND_COLS).astype(object).fillna("")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dir", default="data/eval")
    args = ap.parse_args()
    d = ROOT / args.dir
    blind_path = d / "claims_blind.csv"
    if has_human_labels(blind_path):
        print(f"ERROR: {blind_path} already has human labels; not overwriting.")
        return 1
    queries = pd.read_csv(d / "queries_draft.csv")
    sub = select(queries, args.n, args.seed)
    print("queries per type:", sub.query_type.value_counts().to_dict())
    scoring = pd.read_csv(d / "claims_to_annotate.csv", dtype={"claim_id": str})
    missing = sorted(set(sub.query_id) - set(scoring.query_id))
    assert not missing, f"queries not run yet: {missing}"
    blind = blind_sheet(scoring, sub.query_id)
    no_claims = sub[~sub.query_id.isin(blind.query_id)]
    sub.to_csv(d / "annotation_queries.csv", index=False)
    blind.to_csv(blind_path, index=False)
    print(f"{len(blind)} claims from {blind.query_id.nunique()} queries -> {blind_path.relative_to(ROOT)}")
    print("queries with no claims (stopped or no LLM output):",
          no_claims.groupby("query_type").query_id.apply(list).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
