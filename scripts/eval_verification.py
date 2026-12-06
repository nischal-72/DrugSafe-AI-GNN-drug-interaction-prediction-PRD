"""Score the verifier against human labels (T-B9).

Joins data/eval/claims_to_annotate.csv (system verdicts) with data/eval/claims_blind.csv (labels:
correct / incorrect / not_checkable) on (query_id, claim_id). Gold label: the label both annotators gave,
or the single one present; rows where two annotators disagree are reported and left out of the scores.
Expected verdict per gold label: correct -> SUPPORTED, incorrect -> CONTRADICTED, not_checkable -> UNVERIFIABLE.

    .venv/Scripts/python.exe scripts/eval_verification.py
"""

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("correct", "incorrect", "not_checkable")
EXPECTED = {"correct": "SUPPORTED", "incorrect": "CONTRADICTED", "not_checkable": "UNVERIFIABLE"}


def join(scoring: pd.DataFrame, blind: pd.DataFrame) -> pd.DataFrame:
    s = scoring[scoring["claim_id"].fillna("") != ""].drop(columns=["annotator1_label", "annotator2_label",
                                                                   "source_note"], errors="ignore")
    b = blind[["query_id", "claim_id", "annotator1_label", "annotator2_label"]]
    j = s.merge(b, on=["query_id", "claim_id"], how="inner", validate="one_to_one")
    assert len(j) == len(s), f"{len(s) - len(j)} scored claims have no row in the blind sheet"
    for c in ("annotator1_label", "annotator2_label"):
        j[c] = j[c].fillna("").astype(str).str.strip().str.lower()
        bad = set(j[c]) - set(LABELS) - {""}
        assert not bad, f"unknown labels in {c}: {bad}"
    return j


def cohen_kappa(a, b) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((list(a).count(k) / n) * (list(b).count(k) / n) for k in LABELS)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def score(j: pd.DataFrame) -> dict:
    a1, a2 = j["annotator1_label"], j["annotator2_label"]
    both = (a1 != "") & (a2 != "")
    disputed = both & (a1 != a2)
    gold = a1.where(a1 != "", a2)
    keep = (gold != "") & ~disputed
    g, v = gold[keep], j.loc[keep, "verdict"]
    m = {"n_claims": len(j), "n_scored": int(keep.sum()), "n_disputed": int(disputed.sum()),
         "n_unlabelled": int((gold == "").sum()), "n_double_labelled": int(both.sum()),
         "kappa": cohen_kappa(list(a1[both]), list(a2[both]))}
    sup = v == "SUPPORTED"
    m["error_exposure"] = _ratio(int(((g == "incorrect") & sup).sum()), int((g == "incorrect").sum()))
    m["false_support_rate"] = _ratio(int(((g == "incorrect") & sup).sum()), int(sup.sum()))
    m["coverage_cost"] = _ratio(int(((g == "correct") & ~sup).sum()), int((g == "correct").sum()))
    m["abstention_rate"] = _ratio(int((v == "UNVERIFIABLE").sum()), len(v))
    for lab, verdict in EXPECTED.items():
        hit = int(((g == lab) & (v == verdict)).sum())
        m[f"precision_{verdict}"] = _ratio(hit, int((v == verdict).sum()))
        m[f"recall_{verdict}"] = _ratio(hit, int((g == lab).sum()))
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scoring", default="data/eval/claims_to_annotate.csv")
    ap.add_argument("--blind", default="data/eval/claims_blind.csv")
    args = ap.parse_args()
    j = join(pd.read_csv(ROOT / args.scoring, dtype={"claim_id": str}),
             pd.read_csv(ROOT / args.blind, dtype={"claim_id": str}))
    for k, val in score(j).items():
        print(f"{k:24s} {'n/a' if isinstance(val, float) and math.isnan(val) else round(val, 4)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
