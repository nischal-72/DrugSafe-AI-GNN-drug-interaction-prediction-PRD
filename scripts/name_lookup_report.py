"""Name-lookup report for DECISIONS #46: entries dropped by the stoplist / length rule, remaining
ambiguous names, the 20 spot-check names, and the queries that stopped on names in the BC-2b run.

    .venv/Scripts/python.exe scripts/name_lookup_report.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.verify.normalise import Normaliser  # noqa: E402

SPOT_CHECK = ["Advil", "Motrin", "Tylenol", "Eliquis", "Coumadin", "Lipitor", "Zocor", "Plavix", "Prozac", "Zoloft",
              "Xanax", "Valium", "Nexium", "Prilosec", "Glucophage", "Viagra", "Lasix", "Norvasc", "aspirin",
              "ibuprofin"]


def ambiguous_keys(n: Normaliser) -> pd.DataFrame:
    rows = [(k, n.resolve(k).candidates) for k, ids in n.index.items() if len(ids) > 1]
    rows = [(k, c) for k, c in rows if n.resolve(k).status == "ambiguous"]
    return pd.DataFrame([{"name": k, "drugs": "; ".join(f"{n.canonical[d]} ({d})" for d in c)} for k, c in rows])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pd.set_option("display.width", 200, "display.max_colwidth", 120, "display.max_rows", 500)
    table = pd.read_parquet(ROOT / "data/processed/drug_names.parquet")
    n = Normaliser(table)
    removed = pd.DataFrame(n.removed, columns=["kind", "name", "drugbank_id", "reason"])
    print("removed entries by reason and kind:")
    print(removed.groupby(["reason", "kind"]).size().to_string())
    short = removed[removed.reason == "short"]
    print(f"\nlength rule (< 5 characters): {len(short)} entries, {short.name.str.casefold().nunique()} distinct names; "
          "50 random (seed 0):")
    print(", ".join(f"{r.name} ({r.drugbank_id})" for r in short.sample(min(50, len(short)), random_state=0).itertuples()))
    stop = removed[removed.reason == "stoplist"]
    print(f"\nstoplist: {len(stop)} entries removed:")
    print(stop.assign(drug=stop.drugbank_id.map(n.canonical)).to_string(index=False))
    canon_hit = sorted(w for w in n.stop if w in {c.casefold() for c in n.canonical.values()})
    print(f"stoplist words equal to a canonical name: {canon_hit or 'none'}")

    amb = ambiguous_keys(n)
    print(f"\nremaining ambiguous names: {len(amb)}")
    if len(amb):
        print(amb.sort_values("name").to_string(index=False))

    print("\n20 spot-check names:")
    for name in SPOT_CHECK:
        m = n.resolve(name)
        print(f"  {name:12s} {m.status:20s} {m.drug_id or '-':9s} {n.canonical.get(m.drug_id, '') or m.candidates}")

    scoring = pd.read_csv(ROOT / "data/eval/claims_to_annotate.csv", dtype=str, keep_default_na=False)
    queries = pd.read_csv(ROOT / "data/eval/queries_draft.csv", dtype=str, keep_default_na=False)
    before = scoring.drop_duplicates("query_id").set_index("query_id")["status"]
    stopped = queries[queries.query_id.map(before).ne("ok") & ~queries.query_type.isin(["misspelling", "unknown_drug"])]
    print(f"\nqueries stopped on names in the BC-2b run (not misspelling / unknown_drug): {len(stopped)}")
    for q in stopped.itertuples():
        ms = n.find_mentions(q.question)
        after = "; ".join(f"{m.text}={m.status}" + (f":{n.canonical[m.drug_id]}" if m.drug_id else "") for m in ms)
        print(f"  {q.query_id} [{q.query_type}] before={before[q.query_id]}\n    {q.question}\n    after: {after}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
