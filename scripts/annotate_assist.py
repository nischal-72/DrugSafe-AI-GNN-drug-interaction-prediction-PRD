"""LLM draft labels for the blind sheet: per claim, the model sees ONLY the question and the claim text.

Writes only llm_draft_label and llm_draft_reason in data/eval/claims_blind.csv (other columns, including
human labels, are checked to be unchanged). Temperature 0, JSON mode, cached in data/cache/llm.

    .venv/Scripts/python.exe scripts/annotate_assist.py
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.interfaces.llm import LLMClient, LLMError  # noqa: E402

LABELS = ("correct", "incorrect", "not_checkable")
DRAFT_COLS = ["llm_draft_label", "llm_draft_reason"]
SYSTEM = """You pre-label claims about drug combinations for a human annotator who will check every label
against DDInter, DrugBank and FDA labels. Label the claim (not the whole answer):
- correct: established pharmacology states exactly this, including which drug affects which;
- incorrect: established sources state the opposite (wrong direction, wrong sign, or "no interaction"
  when an interaction is documented);
- not_checkable: dosing, timing, monitoring or lifestyle advice, or anything you cannot decide.
A lack of known interactions is never evidence of safety. Give a one-line reason."""
SCHEMA = {"type": "object", "required": ["label", "reason"],
          "properties": {"label": {"enum": list(LABELS)}, "reason": {"type": "string"}}}


def draft(llm: LLMClient, question: str, claim: str) -> tuple:
    user = f"Question: {question}\nClaim: {claim}"
    try:
        out = json.loads(llm.complete(SYSTEM, user, json_schema=SCHEMA))
    except (LLMError, json.JSONDecodeError) as e:
        return "", f"draft failed: {type(e).__name__}"
    label = str(out.get("label", "")).strip().lower()
    reason = " ".join(str(out.get("reason", "")).split())[:300]
    return (label, reason) if label in LABELS else ("", f"draft failed: invalid label {label!r}")


def assist(blind: pd.DataFrame, llm: LLMClient, redo: bool = False) -> pd.DataFrame:
    out = blind.copy()
    for c in DRAFT_COLS:
        out[c] = out[c].astype(object).fillna("") if c in out else ""
    for i, r in out.iterrows():
        if redo or not r["llm_draft_label"]:
            out.at[i, "llm_draft_label"], out.at[i, "llm_draft_reason"] = draft(llm, r["question"], r["claim_text"])
    others = [c for c in blind.columns if c not in DRAFT_COLS]
    assert out[others].equals(blind[others]), "only the draft columns may change"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", default="data/eval/claims_blind.csv")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from src.interfaces.llm import GroqClient, load_env

    load_env(ROOT / ".env")
    llm = GroqClient(max_retries=8)
    path = ROOT / args.blind
    blind = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = assist(blind, llm, args.redo)
    out.to_csv(path, index=False)
    print(out.llm_draft_label.replace("", "(failed)").value_counts().to_string())
    print(f"{len(out)} claims; LLM network calls {llm.network_calls} ({llm.network_seconds:.1f} s), "
          f"cache hits {llm.cache_hits} -> {path.relative_to(ROOT)}")
    print("answers per model:", llm.model_calls)
    return 0


if __name__ == "__main__":
    sys.exit(main())
