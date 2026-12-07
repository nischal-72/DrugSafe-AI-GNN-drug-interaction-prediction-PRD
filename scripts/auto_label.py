"""Reference labels for pair-level claims (BC-2c 4) -> data/eval/claims_reference.csv (never the blind sheet).

- interaction_present with no specific effect (no effect category and no mechanism cue): correct if DDInter
  lists the pair; otherwise no reference label.
- interaction_absent (or a negated interaction_present) that is BARE (names no effect or mechanism and is not
  hedged; DECISIONS #51): incorrect if DDInter or DrugBank (id list or TDC record) lists the pair; otherwise
  no reference label (absence is never proof of safety). A listing does not refute "A does not affect B's
  metabolism" or "no major interaction": no label, caveat specific_absence / qualified_absence.
- a claim that states a severity level (claim_type severity with mild/minor, moderate, major/severe/serious):
  correct if it equals the DDInter level of the pair, incorrect if DDInter gives another known level.
- every other claim: no reference label.
DrugBank listings are NOT independent of the
system's own evidence.

    .venv/Scripts/python.exe scripts/auto_label.py
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, Set

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_ddinter_pairs import id_pairs  # noqa: E402
from src.verify.verdict import MECHANISM_CUE  # noqa: E402

OUT_COLS = ["query_id", "claim_id", "claim_type", "reference_label", "reference_source", "reference_caveat"]
SEVERITY_WORDS = [(re.compile(r"\b(mild|minor)\b", re.I), "Minor"), (re.compile(r"\bmoderate\b", re.I), "Moderate"),
                  (re.compile(r"\b(major|severe|serious)\b", re.I), "Major")]
HEDGE = re.compile(r"\b(significant\w*|major|marked\w*|appreciabl\w*|clinically|meaningful\w*|notabl\w*|"
                   r"substantial\w*|important)\b", re.I)
# Effect- or mechanism-specific wording in an absence claim (in addition to MECHANISM_CUE).
SPECIFIC = re.compile(r"\b(metaboli\w*|absorb\w*|absorption|pharmacokinetic\w*|pharmacodynamic\w*|pharmacologic\w*|"
                      r"pathways?|enzymes?|cyp\w*|affect\w*|alter\w*|change\w*|interfer\w*|action|clear\w*)\b", re.I)


def _key(a: str, b: str) -> tuple:
    return (a, b) if a <= b else (b, a)


def stated_level(text: str):
    found = {lvl for pat, lvl in SEVERITY_WORDS if pat.search(text)}
    return found.pop() if len(found) == 1 else None


def reference_labels(scoring: pd.DataFrame, ddinter: Dict[tuple, str], drugbank: Set[tuple]) -> pd.DataFrame:
    """ddinter: unordered id pair -> level; drugbank: unordered id pairs listed or recorded."""
    rows = []
    for r in scoring[scoring.claim_id.fillna("") != ""].itertuples():
        label = source = caveat = ""
        a, b = str(r.precipitant_id or ""), str(r.victim_id or "")
        ok = a and b and a != b and r.drug_status == "resolved"
        k = _key(a, b) if ok else None
        in_dd, in_db = ok and k in ddinter, ok and k in drugbank
        absent = (r.claim_type == "interaction_absent") != (r.polarity == "negated")
        if ok and r.claim_type in ("interaction_present", "interaction_absent") and absent:
            if MECHANISM_CUE.search(r.claim_text) or SPECIFIC.search(r.claim_text):
                caveat = "specific_absence"  # a listing does not refute a denial of one effect (DECISIONS #51)
            elif HEDGE.search(r.claim_text):
                caveat = "qualified_absence"  # nor a hedged one ("no major interaction")
            elif in_dd or in_db:
                label = "incorrect"
                source = "+".join(s for s, hit in (("DDInter", in_dd), ("DrugBank", in_db)) if hit)
        elif (ok and r.claim_type == "interaction_present" and not r.effect_category
              and not MECHANISM_CUE.search(r.claim_text)):
            if in_dd:
                label, source = "correct", "DDInter"
        elif ok and r.claim_type == "severity" and r.polarity != "negated":
            lvl = stated_level(r.claim_text)
            if lvl and in_dd and ddinter[k] != "Unknown":
                label, source = ("correct" if ddinter[k] == lvl else "incorrect"), f"DDInter level {ddinter[k]}"
        rows.append({"query_id": r.query_id, "claim_id": r.claim_id, "claim_type": r.claim_type,
                     "reference_label": label, "reference_source": source, "reference_caveat": caveat})
    return pd.DataFrame(rows, columns=OUT_COLS)


def drugbank_pairs(data: Path) -> Set[tuple]:
    listed = pd.read_parquet(data / "processed/db_listed_pairs.parquet", columns=["drug_a", "drug_b"])
    tdc = pd.read_parquet(data / "processed/pairs.parquet", columns=["drug1_id", "drug2_id"])
    return {_key(a, b) for a, b in zip(listed.drug_a, listed.drug_b)} | \
           {_key(a, b) for a, b in zip(tdc.drug1_id, tdc.drug2_id)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/eval")
    args = ap.parse_args()
    d = ROOT / args.dir
    scoring = pd.read_csv(d / "claims_to_annotate.csv", dtype=str, keep_default_na=False)
    blind = pd.read_csv(d / "claims_blind.csv", dtype=str, keep_default_na=False)
    scoring = scoring.merge(blind[["query_id", "claim_id"]], on=["query_id", "claim_id"])  # the annotation subset
    ddinter = id_pairs(pd.read_parquet(ROOT / "data/processed/ddinter_pairs.parquet"))
    ref = reference_labels(scoring, ddinter, drugbank_pairs(ROOT / "data"))
    out = d / "claims_reference.csv"
    ref.to_csv(out, index=False)
    print(ref.assign(reference_label=ref.reference_label.replace("", "(none)"))
          .groupby(["claim_type", "reference_label", "reference_source"]).size().to_string())
    print(f"labelled {int((ref.reference_label != '').sum())} / {len(ref)}; absence claims left unlabelled: "
          f"{ref.reference_caveat[ref.reference_caveat != ''].value_counts().to_dict()} -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
