"""DrugBank id-list tier: data/processed/db_listed_pairs.parquet from the Kaggle drug-interactions cells.

A cell lists partner DrugBank ids only (no effect text, DECISIONS #28). A pair is listed if EITHER drug's
cell (over all rows of that id) names the other; many cells are empty, so one side is often enough.
Writes unordered pairs (drug_a < drug_b) among the project's 1,705 drugs with a has_tdc_label flag.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def listed_pairs(kaggle: pd.DataFrame) -> pd.DataFrame:
    """Unordered pairs with how they were found: by_a (a's cell lists b), by_b (b's cell lists a)."""
    k = kaggle.dropna(subset=["drugbank-id"])
    k = k[k["drug-interactions"].notna()]
    directed = set()
    for d, cell in zip(k["drugbank-id"], k["drug-interactions"]):
        for other in str(cell).split():
            if other != d:
                directed.add((d, other))
    rows = {}
    for d, o in directed:
        a, b = sorted((d, o))
        r = rows.setdefault((a, b), [False, False])
        r[0 if d == a else 1] = True
    return pd.DataFrame([(a, b, x, y) for (a, b), (x, y) in rows.items()],
                        columns=["drug_a", "drug_b", "by_a", "by_b"])


def main(data_dir: Path = ROOT / "data") -> None:
    kaggle = pd.read_csv(data_dir / "external/drugbank_kaggle/drugbank_clean.csv", low_memory=False,
                         usecols=["drugbank-id", "drug-interactions"])
    lp = listed_pairs(kaggle)
    both = int((lp.by_a & lp.by_b).sum())
    print(f"listed unordered pairs (all Kaggle ids): {len(lp):,}  (listed by both cells {both:,}, "
          f"by one cell only {len(lp) - both:,})")
    drugs = set(pd.read_parquet(data_dir / "processed/drugs.parquet", columns=["drug_id"])["drug_id"])
    lp = lp[lp.drug_a.isin(drugs) & lp.drug_b.isin(drugs)].copy()
    pairs = pd.read_parquet(data_dir / "processed/pairs.parquet", columns=["drug1_id", "drug2_id"])
    ml = pd.read_csv(data_dir / "processed/multilabel_pairs.csv", usecols=["drug1_id", "drug2_id"])
    tdc = {frozenset(p) for df in (pairs, ml) for p in zip(df.drug1_id, df.drug2_id)}
    lp["has_tdc_label"] = [frozenset(p) in tdc for p in zip(lp.drug_a, lp.drug_b)]
    print(f"among the {len(drugs):,} project drugs: {len(lp):,}  (by one cell only "
          f"{int((lp.by_a != lp.by_b).sum()):,})")
    print(f"  with a TDC label: {int(lp.has_tdc_label.sum()):,}   with no TDC label: {int((~lp.has_tdc_label).sum()):,}")
    listed_set = {frozenset(x) for x in zip(lp.drug_a, lp.drug_b)}
    covered = sum(p in listed_set for p in tdc)
    print(f"TDC unordered pairs that are listed: {covered:,} / {len(tdc):,}")
    out = data_dir / "processed/db_listed_pairs.parquet"
    lp.reset_index(drop=True).to_parquet(out, index=False)
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
