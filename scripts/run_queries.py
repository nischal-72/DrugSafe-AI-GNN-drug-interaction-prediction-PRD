"""Run evaluation queries through the pipeline -> claims to annotate (EVAL predictor, plain chatbot answers).

Writes data/eval/claims_to_annotate.csv (scoring file: answer, claim fields, system verdict, reason, tags,
evidence) and data/eval/claims_blind.csv (annotation sheet: question and claim text only, no system
output). LLM calls are cached in data/cache/llm. Refuses to overwrite a blind sheet that already holds labels.

    .venv/Scripts/python.exe scripts/run_queries.py --limit 5
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.verify.pipeline import CheckResult, Resources, check  # noqa: E402

LABEL_COLS = ["annotator1_label", "annotator2_label", "source_note"]
BLIND_COLS = ["query_id", "claim_id", "question", "claim_text", *LABEL_COLS, "llm_draft_label", "llm_draft_reason"]


def rows_for(qid: str, qtype: str, r: CheckResult) -> List[dict]:
    base = {"query_id": qid, "query_type": qtype, "question": r.question, "status": r.status,
            "error": r.error or "", "notes": " | ".join(r.notes), "raw_answer": r.answer or "",
            "drugs": "; ".join(f"{d.text}={d.drug_id or d.status}" for d in r.drugs)}
    if not r.claims:
        return [{**base, "claim_id": "", **{c: "" for c in LABEL_COLS}}]
    out = []
    for c, v in zip(r.claims, r.verdicts):
        out.append({**base, "claim_id": c.id, "claim_text": c.text, "precipitant_name": c.precipitant_name,
                    "precipitant_id": c.precipitant_id or "", "victim_name": c.victim_name,
                    "victim_id": c.victim_id or "", "drug_status": c.drug_status, "claim_type": c.claim_type,
                    "effect_category": c.effect_category or "", "effect_label_id": c.effect_label_id,
                    "polarity": c.polarity, "verdict": v.verdict, "reason_code": v.reason_code, "note": v.note,
                    "tags": ";".join(v.tags),
                    "evidence_text": " || ".join(f"[{e.source}] {e.text}" + (f" (p={e.probability:.2f})"
                                                 if e.probability is not None else "") for e in v.evidence),
                    **{col: "" for col in LABEL_COLS}})
    return out


def run(queries: pd.DataFrame, res: Resources, verbose: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for q in queries.itertuples():
        r = check(q.question, ground_answer=False, predictor="eval", resources=res)
        rows += rows_for(q.query_id, q.query_type, r)
        if verbose:
            print(f"\n=== {q.query_id} [{q.query_type}] {q.question}")
            print(f"status={r.status} error={r.error} drugs={[(d.text, d.drug_id or d.status) for d in r.drugs]}")
            if r.answer:
                print(f"ANSWER: {r.answer}")
            for c, v in zip(r.claims, r.verdicts):
                print(f"  {c.id} [{c.claim_type}/{c.effect_category}/{c.effect_label_id}/{c.polarity}] "
                      f"{c.precipitant_name} -> {c.victim_name}: {c.text}")
                print(f"     => {v.verdict} ({v.reason_code}) tags={v.tags}" + (f" note: {v.note}" if v.note else ""))
            print(f"SUMMARY: {r.summary}", flush=True)
    scoring = pd.DataFrame(rows)
    blind = scoring[scoring.claim_id != ""].reindex(columns=BLIND_COLS).astype(object).fillna("")
    return scoring, blind


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="data/eval/queries_draft.csv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--out-dir", default="data/eval")
    ap.add_argument("--force", action="store_true", help="overwrite a blind sheet that already has labels")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # LLM text has non-cp1252 characters

    from src.verify.pipeline import load_resources

    out = ROOT / args.out_dir
    blind_path = out / "claims_blind.csv"
    if blind_path.is_file() and not args.force:
        old = pd.read_csv(blind_path, dtype=str).fillna("")
        if (old[["annotator1_label", "annotator2_label"]] != "").any().any():
            print(f"ERROR: {blind_path} already has annotator labels; use --force to overwrite.")
            return 1
    queries = pd.read_csv(ROOT / args.queries)
    if args.ids:
        queries = queries[queries.query_id.isin(args.ids)]
    if args.limit:
        queries = queries.head(args.limit)
    from src.interfaces.llm import GroqClient, load_env

    load_env(ROOT / ".env")
    res = load_resources("eval", llm=GroqClient(max_retries=8))  # batch: wait out 429s (Retry-After honoured)
    t0 = time.perf_counter()
    scoring, blind = run(queries, res, verbose=True)
    wall = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    scoring.to_csv(out / "claims_to_annotate.csv", index=False)
    blind.to_csv(blind_path, index=False)
    llm = res.llm
    print(f"\n{len(queries)} queries, {len(blind)} claims -> {out.relative_to(ROOT)}/claims_to_annotate.csv, claims_blind.csv")
    print(f"wall time {wall:.1f} s; LLM network calls {getattr(llm, 'network_calls', '?')} "
          f"({getattr(llm, 'network_seconds', 0.0):.1f} s), cache hits {getattr(llm, 'cache_hits', '?')}")
    print("answers per model:", getattr(llm, "model_calls", "?"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
