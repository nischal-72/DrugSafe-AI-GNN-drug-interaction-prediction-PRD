"""Review order for annotators -> data/eval/review_sheet.csv (read-only list; labels go in claims_blind.csv).

With data/eval/claims_reference.csv (BC-2c): a claim whose reference label agrees with the LLM draft is
review-optional (a seeded random 20% is still reviewed); reference and draft disagreeing -> required.
Claims without a reference label: required if the draft is incorrect, not_checkable or missing, or the claim
is an interaction_absent claim; a seeded random 30% of the rest. Priority 1 = review first.

    .venv/Scripts/python.exe scripts/make_review_sheet.py
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["priority", "review_required", "review_reason", "query_id", "claim_id", "question", "claim_text",
        "claim_type", "llm_draft_label", "llm_draft_reason", "reference_label", "reference_source"]


def review_sheet(blind: pd.DataFrame, scoring: pd.DataFrame, share: float = 0.3, seed: int = 0,
                 reference: Optional[pd.DataFrame] = None, ref_share: float = 0.2) -> pd.DataFrame:
    types = scoring[["query_id", "claim_id", "claim_type"]].astype(str)
    df = blind.astype(str).merge(types, on=["query_id", "claim_id"], how="left", validate="one_to_one")
    if reference is not None:
        df = df.merge(reference[["query_id", "claim_id", "reference_label", "reference_source"]].astype(str),
                      on=["query_id", "claim_id"], how="left", validate="one_to_one")
    for c in ("reference_label", "reference_source"):
        df[c] = df[c].fillna("") if c in df else ""
    draft = df["llm_draft_label"].fillna("").replace("nan", "")
    ref = df["reference_label"]
    has_ref = ref != ""
    reason = pd.Series("", index=df.index)
    prio = pd.Series(5, index=df.index)
    for mask, p, why in ((has_ref & (ref != draft), 1, "reference disagrees with draft"),
                         (~has_ref & (draft == "incorrect"), 1, "draft incorrect"),
                         (~has_ref & (df["claim_type"] == "interaction_absent"), 2, "no-interaction claim"),
                         (~has_ref & (draft == "not_checkable"), 3, "draft not_checkable"),
                         (~has_ref & (draft == ""), 3, "no draft")):
        new = mask & (prio == 5)
        prio[new], reason[new] = p, why
    rng = np.random.default_rng(seed)
    for pool, frac, why in ((~has_ref, share, f"random {int(share * 100)}% sample"),
                            (has_ref, ref_share, f"random {int(ref_share * 100)}% of reference = draft")):
        rest = df.index[(prio == 5) & pool]
        k = int(round(frac * len(rest)))
        sampled = rng.choice(rest, size=k, replace=False) if k else []
        prio[sampled], reason[sampled] = 4, why
    reason[(prio == 5) & has_ref] = "reference agrees with draft (optional)"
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
    ref_path = d / "claims_reference.csv"
    reference = pd.read_csv(ref_path, dtype=str, keep_default_na=False) if ref_path.is_file() else None
    print(f"reference labels: {ref_path.relative_to(ROOT) if reference is not None else 'none'}")
    before = review_sheet(blind, scoring, seed=args.seed)  # BC-2b rule, for comparison
    print(f"review_required without reference labels: {int(before.review_required.sum())} / {len(before)}")
    sheet = review_sheet(blind, scoring, seed=args.seed, reference=reference)
    sheet.to_csv(d / "review_sheet.csv", index=False)
    print(sheet.groupby(["priority", "review_reason"]).size().to_string())
    print(f"review_required: {int(sheet.review_required.sum())} / {len(sheet)} -> {(d / 'review_sheet.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
