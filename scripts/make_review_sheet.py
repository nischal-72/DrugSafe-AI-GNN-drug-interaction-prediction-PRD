"""Review order for annotators -> data/eval/review_sheet.csv (read-only list; labels go in claims_blind.csv).

review_required: every claim whose LLM draft is incorrect or not_checkable (or missing), every
interaction_absent claim, and a seeded random 30% of the rest. Priority 1 = review first.

    .venv/Scripts/python.exe scripts/make_review_sheet.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["priority", "review_required", "review_reason", "query_id", "claim_id", "question", "claim_text",
        "claim_type", "llm_draft_label", "llm_draft_reason"]


def review_sheet(blind: pd.DataFrame, scoring: pd.DataFrame, share: float = 0.3, seed: int = 0) -> pd.DataFrame:
    types = scoring[["query_id", "claim_id", "claim_type"]].astype(str)
    df = blind.astype(str).merge(types, on=["query_id", "claim_id"], how="left", validate="one_to_one")
    draft = df["llm_draft_label"].fillna("").replace("nan", "")
    reason = pd.Series("", index=df.index)
    prio = pd.Series(5, index=df.index)
    for mask, p, why in ((draft == "incorrect", 1, "draft incorrect"),
                         (df["claim_type"] == "interaction_absent", 2, "no-interaction claim"),
                         (draft == "not_checkable", 3, "draft not_checkable"),
                         (draft == "", 3, "no draft")):
        new = mask & (prio == 5)
        prio[new], reason[new] = p, why
    rest = df.index[prio == 5]
    k = int(round(share * len(rest)))
    sampled = np.random.default_rng(seed).choice(rest, size=k, replace=False) if k else []
    prio[sampled], reason[sampled] = 4, f"random {int(share * 100)}% sample"
    df["priority"], df["review_reason"], df["review_required"] = prio, reason, prio < 5
    return df.sort_values(["priority", "query_id", "claim_id"])[COLS].reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/eval")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = ROOT / args.dir
    blind = pd.read_csv(d / "claims_blind.csv", dtype=str, keep_default_na=False)
    scoring = pd.read_csv(d / "claims_to_annotate.csv", dtype=str, keep_default_na=False)
    scoring = scoring[scoring.claim_id != ""]
    sheet = review_sheet(blind, scoring, seed=args.seed)
    sheet.to_csv(d / "review_sheet.csv", index=False)
    print(sheet.groupby(["priority", "review_reason"]).size().to_string())
    print(f"review_required: {int(sheet.review_required.sum())} / {len(sheet)} -> {(d / 'review_sheet.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
