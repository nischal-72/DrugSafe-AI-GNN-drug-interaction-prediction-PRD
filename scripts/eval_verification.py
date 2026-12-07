"""Score the verifier against labels (T-B9).

Joins data/eval/claims_to_annotate.csv (system verdicts) with data/eval/claims_blind.csv (labels:
correct / incorrect / not_checkable) on (query_id, claim_id).
Three label sets, each reported separately:
- human_reviewed (PRIMARY): rows with a human label (annotator1_label).
- reference_labelled: rows with a reference_label from data/eval/claims_reference.csv (DDInter / DrugBank,
  pair-level claims only). DrugBank listings are NOT independent of the system's own evidence.
- drafts_accepted (UNREVIEWED): all rows, the LLM draft accepted where no human label exists.
- Agreement: LLM draft vs human ("pre-annotation agreement") and reference vs human, on rows with both.
- Inter-annotator kappa: annotator1_label vs annotator2_label on doubly-labelled rows.
Expected verdict per label: correct -> SUPPORTED, incorrect -> CONTRADICTED, not_checkable -> UNVERIFIABLE.

    .venv/Scripts/python.exe scripts/eval_verification.py
"""

import argparse
import math
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("correct", "incorrect", "not_checkable")
EXPECTED = {"correct": "SUPPORTED", "incorrect": "CONTRADICTED", "not_checkable": "UNVERIFIABLE"}
LABEL_COLS = ("annotator1_label", "annotator2_label", "llm_draft_label", "reference_label")
REFERENCE_NOTE = "DrugBank listing is NOT independent of the system's own evidence"


def join(scoring: pd.DataFrame, blind: pd.DataFrame, reference: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    s = scoring[scoring["claim_id"].fillna("") != ""].drop(columns=["annotator1_label", "annotator2_label",
                                                                   "source_note"], errors="ignore")
    b = blind.reindex(columns=["query_id", "claim_id", *LABEL_COLS[:3]])
    j = s.merge(b, on=["query_id", "claim_id"], how="inner", validate="one_to_one")
    assert len(j) == len(b.dropna(subset=["claim_id"])), "every blind-sheet claim must have a scored row"
    ref = (reference if reference is not None else pd.DataFrame(columns=["query_id", "claim_id"]))
    ref = ref.reindex(columns=["query_id", "claim_id", "reference_label"]).astype(object)
    j = j.merge(ref, on=["query_id", "claim_id"], how="left", validate="one_to_one")
    for c in LABEL_COLS:
        j[c] = j[c].fillna("").astype(str).str.strip().str.lower()
        bad = set(j[c]) - set(LABELS) - {""}
        assert not bad, f"unknown labels in {c}: {bad}"
    return j


def cohen_kappa(a, b) -> float:
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in LABELS)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def metrics(gold: pd.Series, verdict: pd.Series) -> dict:
    keep = gold != ""
    g, v = gold[keep], verdict[keep]
    sup = v == "SUPPORTED"
    m = {"n": int(keep.sum()),
         "error_exposure": _ratio(int(((g == "incorrect") & sup).sum()), int((g == "incorrect").sum())),
         "false_support_rate": _ratio(int(((g == "incorrect") & sup).sum()), int(sup.sum())),
         "coverage_cost": _ratio(int(((g == "correct") & ~sup).sum()), int((g == "correct").sum())),
         "abstention_rate": _ratio(int((v == "UNVERIFIABLE").sum()), len(v))}
    for lab, verd in EXPECTED.items():
        hit = int(((g == lab) & (v == verd)).sum())
        m[f"precision_{verd}"] = _ratio(hit, int((v == verd).sum()))
        m[f"recall_{verd}"] = _ratio(hit, int((g == lab).sum()))
    return m


def _agreement(a: pd.Series, b: pd.Series) -> dict:
    both = (a != "") & (b != "")
    return {"n": int(both.sum()), "share_equal": _ratio(int((a[both] == b[both]).sum()), int(both.sum())),
            "kappa": cohen_kappa(a[both], b[both])}


def score(j: pd.DataFrame) -> dict:
    human, a2, drafts, ref = (j[c] for c in ("annotator1_label", "annotator2_label", "llm_draft_label",
                                             "reference_label"))
    double = (human != "") & (a2 != "")
    return {
        "primary_human_reviewed": metrics(human, j["verdict"]),
        "reference_labelled": metrics(ref, j["verdict"]),
        "secondary_drafts_accepted": metrics(human.where(human != "", drafts), j["verdict"]),
        "pre_annotation_agreement": _agreement(human, drafts),
        "reference_vs_human": _agreement(human, ref),
        "inter_annotator": {"n": int(double.sum()), "kappa": cohen_kappa(human[double], a2[double])},
        "n_claims": len(j), "n_unlabelled": int(((human == "") & (drafts == "")).sum()),
    }


def _fmt(x) -> str:
    return "n/a" if isinstance(x, float) and math.isnan(x) else (f"{x:.4f}" if isinstance(x, float) else str(x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scoring", default="data/eval/claims_to_annotate.csv")
    ap.add_argument("--blind", default="data/eval/claims_blind.csv")
    ap.add_argument("--reference", default="data/eval/claims_reference.csv")
    args = ap.parse_args()
    ref_path = ROOT / args.reference
    reference = pd.read_csv(ref_path, dtype=str, keep_default_na=False) if ref_path.is_file() else None
    j = join(pd.read_csv(ROOT / args.scoring, dtype=str, keep_default_na=False),
             pd.read_csv(ROOT / args.blind, dtype=str, keep_default_na=False), reference)
    s = score(j)
    print(f"claims {s['n_claims']}, with neither a human nor a draft label {s['n_unlabelled']}; "
          f"reference labels: {args.reference if reference is not None else 'none'}")
    for section in ("primary_human_reviewed (HUMAN LABELS)",
                    f"reference_labelled (DDInter / DrugBank, pair-level claims only; {REFERENCE_NOTE})",
                    "secondary_drafts_accepted (UNREVIEWED DRAFTS COUNTED AS LABELS)",
                    "pre_annotation_agreement (LLM draft vs human)", "reference_vs_human", "inter_annotator"):
        key = section.split(" ")[0]
        print(f"\n[{section}]")
        for k, v in s[key].items():
            print(f"  {k:24s} {_fmt(v)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
