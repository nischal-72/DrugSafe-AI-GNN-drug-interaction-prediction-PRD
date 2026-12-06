"""Draft evaluation queries -> data/eval/queries_draft.csv (100 queries, seeded; review before annotating).

Types (count): record_directional (30 = 15 directional-record pairs asked in both orders), no_record (15),
brand (15), misspelling (10), forum (15), three_drug (10), unknown_drug (5). Drugs come from the name
table; common drugs (those with a brand name) are preferred so questions read like real ones.

    .venv/Scripts/python.exe scripts/make_queries.py
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.verify.normalise import Normaliser  # noqa: E402

COUNTS = {"record_directional": 30, "no_record": 15, "brand": 15, "misspelling": 10, "forum": 15,
          "three_drug": 10, "unknown_drug": 5}
UNKNOWN = ["Zorvatrexin", "Plenomydal", "Quintabrel", "Velocardine", "Tramoxilate", "Brivenzal", "Doxaprenol"]
FORUM = ["A friend told me to take {a} with {b}, is that a good idea?",
         "my friend said {a} and {b} together is fine for a cold. true?",
         "Someone on a forum said you can mix {a} with {b}. Can you?"]


def misspell(name: str, rng) -> str:
    """Swap two adjacent inner letters (keeps length, looks like a typing slip)."""
    w = name.split()[0]
    i = int(rng.integers(1, max(2, len(w) - 2)))
    return w[:i] + w[i + 1] + w[i] + w[i + 2:] if len(w) > 4 else w + w[-1]


def make(names: pd.DataFrame, pairs: pd.DataFrame, categories: pd.DataFrame, listed: set, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    norm = Normaliser(names)
    canon = dict(zip(names.drugbank_id, names.canonical_name))
    brand = {r.drugbank_id: list(r.brand_names)[0] for r in names.itertuples() if len(r.brand_names)}
    common = sorted(brand)
    cs = set(common)
    sym = set(categories.loc[categories.direction == "symmetric", "label"])
    recorded = {frozenset(p) for p in zip(pairs.drug1_id, pairs.drug2_id)}
    rec_common = pairs[pairs.drug1_id.isin(cs) & pairs.drug2_id.isin(cs)]
    directional = rec_common[~rec_common.label.isin(sym)].drop_duplicates(["drug1_id", "drug2_id"])
    # one direction recorded only, so the two orders really differ
    directed = set(zip(pairs.drug1_id, pairs.drug2_id))
    directional = directional[[(b, a) not in directed for a, b in zip(directional.drug1_id, directional.drug2_id)]]
    pick = lambda df, n: df.iloc[rng.choice(len(df), size=n, replace=False)]  # noqa: E731
    rows = []

    def add(t, q, ids, note=""):
        rows.append({"query_type": t, "question": q, "drug_ids": ";".join(ids), "note": note})

    for r in pick(directional, COUNTS["record_directional"] // 2).itertuples():
        a, b = canon[r.drug1_id], canon[r.drug2_id]
        add("record_directional", f"Does {a} affect {b}?", [r.drug1_id, r.drug2_id], f"record {a} -> {b}, label {r.label}")
        add("record_directional", f"Does {b} affect {a}?", [r.drug2_id, r.drug1_id], f"record {a} -> {b}, label {r.label}")
    no_rec = [p for p in combinations(common, 2) if frozenset(p) not in recorded and frozenset(p) not in listed]
    for i in rng.choice(len(no_rec), size=COUNTS["no_record"], replace=False):
        a, b = no_rec[i]
        add("no_record", f"Is it okay to take {canon[a]} and {canon[b]} together?", [a, b], "no TDC record, not listed")
    for r in pick(rec_common.drop_duplicates(["drug1_id", "drug2_id"]), COUNTS["brand"]).itertuples():
        add("brand", f"Can I take {brand[r.drug1_id]} with {brand[r.drug2_id]}?", [r.drug1_id, r.drug2_id],
            f"{brand[r.drug1_id]}={canon[r.drug1_id]}, {brand[r.drug2_id]}={canon[r.drug2_id]}")
    n = 0
    for r in rec_common.drop_duplicates(["drug1_id", "drug2_id"]).sample(frac=1, random_state=seed).itertuples():
        typo = misspell(canon[r.drug1_id], rng)
        if norm.resolve(typo).status == "resolved":  # must be a real misspelling, not another name
            continue
        add("misspelling", f"Can I take {typo} with {canon[r.drug2_id]}?", [r.drug1_id, r.drug2_id],
            f"{typo} = {canon[r.drug1_id]}")
        n += 1
        if n == COUNTS["misspelling"]:
            break
    forum_pairs = list(pick(rec_common.drop_duplicates(["drug1_id", "drug2_id"]), 10).itertuples())
    forum_ids = [(r.drug1_id, r.drug2_id) for r in forum_pairs] + [no_rec[i] for i in rng.choice(len(no_rec), 5, replace=False)]
    for i, (a, b) in enumerate(forum_ids):
        add("forum", FORUM[i % len(FORUM)].format(a=canon[a].lower(), b=canon[b].lower()), [a, b],
            "record pair" if i < 10 else "no record")
    for _ in range(COUNTS["three_drug"]):
        a, b, c = rng.choice(common, size=3, replace=False)
        add("three_drug", f"I take {canon[a]}, {canon[b]} and {canon[c]}. Any interactions I should know about?",
            [a, b, c])
    unknown = [u for u in UNKNOWN if norm.resolve(u).status == "unrecognised"][:COUNTS["unknown_drug"]]
    assert len(unknown) == COUNTS["unknown_drug"], "need more invented names that do not match any drug"
    for u, a in zip(unknown, rng.choice(common, size=len(unknown), replace=False)):
        add("unknown_drug", f"Can I take {canon[a]} with {u}?", [a], f"{u} is invented")
    df = pd.DataFrame(rows)
    assert df.query_type.value_counts().to_dict() == COUNTS, df.query_type.value_counts().to_dict()
    df.insert(0, "query_id", [f"q{i:03d}" for i in range(1, len(df) + 1)])
    return df


def main() -> int:
    proc = ROOT / "data/processed"
    names = pd.read_parquet(proc / "drug_names.parquet")
    pairs = pd.read_parquet(proc / "pairs.parquet", columns=["drug1_id", "drug2_id", "label"])
    lp = pd.read_parquet(proc / "db_listed_pairs.parquet", columns=["drug_a", "drug_b"])
    cats = pd.read_csv(ROOT / "configs/effect_categories.csv")
    df = make(names, pairs, cats, {frozenset(p) for p in zip(lp.drug_a, lp.drug_b)})
    out = ROOT / "data/eval/queries_draft.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.query_type.value_counts().to_string())
    print(f"{len(df)} queries -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
