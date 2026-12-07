"""DDInter reference pairs (BC-2c 3) -> data/processed/ddinter_pairs.parquet.

Reads every CSV in data/external/ddinter/ (DDInter downloads; licence CC BY-NC-SA 4.0; git-ignored, never
committed). One row per unordered pair of normalised drug names with the most severe level listed
(Major > Moderate > Minor > Unknown). Names are mapped to DrugBank ids by EXACT normalised canonical name or
synonym (the BC-2c name index: stoplist and length rule applied; no fuzzy matching, no brands).

    .venv/Scripts/python.exe scripts/build_ddinter_pairs.py
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.verify.normalise import Normaliser  # noqa: E402

LEVELS = ("Unknown", "Minor", "Moderate", "Major")  # increasing severity
COLS = {"drug_a": "drug_a", "drug_b": "drug_b", "level": "level"}


def norm_name(s: str) -> str:
    return " ".join(str(s).casefold().split())


def read_ddinter(folder: Path) -> pd.DataFrame:
    """Concatenate the DDInter CSVs; columns Drug_A, Drug_B, Level are required (case-insensitive)."""
    files = sorted(folder.glob("*.csv"))
    assert files, f"no CSV files in {folder}"
    frames = []
    for f in files:
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        cols = {c.strip().casefold(): c for c in df.columns}
        missing = [k for k in COLS if k not in cols]
        assert not missing, f"{f.name}: missing columns {missing} (has {list(df.columns)})"
        frames.append(pd.DataFrame({v: df[cols[k]] for k, v in COLS.items()}).assign(file=f.name))
    return pd.concat(frames, ignore_index=True)


def name_index(names: pd.DataFrame) -> Dict[str, str]:
    """Exact normalised name -> DrugBank id over canonical names and synonyms (no brands, no fuzzy)."""
    n = Normaliser(names.assign(brand_names=[[] for _ in range(len(names))]))
    out = {}
    for key in n.index:
        m = n.resolve(key)  # key is in the index: exact lookup only (canonical name wins ties)
        if m.status == "resolved":
            out[norm_name(key)] = m.drug_id
    return out


def build_pairs(raw: pd.DataFrame, index: Dict[str, str]) -> pd.DataFrame:
    """Unordered name pairs (name_a < name_b) with the most severe level; id_a / id_b = each name's exact id."""
    rank = {lvl: i for i, lvl in enumerate(LEVELS)}
    df = raw.assign(a=raw.drug_a.map(norm_name), b=raw.drug_b.map(norm_name),
                    level=raw.level.str.strip().str.capitalize().where(lambda s: s.isin(LEVELS), "Unknown"))
    df = df[(df.a != "") & (df.b != "") & (df.a != df.b)]
    lo, hi = df[["a", "b"]].min(axis=1), df[["a", "b"]].max(axis=1)
    df = df.assign(name_a=lo, name_b=hi, rank=df.level.map(rank))
    pairs = df.sort_values("rank").groupby(["name_a", "name_b"], as_index=False).agg(level=("level", "last"))
    pairs["id_a"], pairs["id_b"] = pairs.name_a.map(index), pairs.name_b.map(index)
    return pairs


def id_pairs(pairs: pd.DataFrame) -> Dict[tuple, str]:
    """Unordered DrugBank id pair -> most severe DDInter level (both names mapped, two different drugs)."""
    rank = {lvl: i for i, lvl in enumerate(LEVELS)}
    out: Dict[tuple, str] = {}
    m = pairs.dropna(subset=["id_a", "id_b"])
    for a, b, lvl in zip(m.id_a, m.id_b, m.level):
        if a != b:
            k = (a, b) if a <= b else (b, a)
            if k not in out or rank[lvl] > rank[out[k]]:
                out[k] = lvl
    return out


def coverage(pairs: pd.DataFrame, listed: pd.DataFrame, tdc: pd.DataFrame, n_drugs: int,
             names_mapped: Optional[int] = None) -> dict:
    """listed: db_listed_pairs (drug_a, drug_b); tdc: pairs (drug1_id, drug2_id). Comparisons are unordered."""
    def keys(a, b):
        return {(x, y) if x <= y else (y, x) for x, y in zip(a, b)}
    dd = set(id_pairs(pairs))
    mapped = set(pairs.id_a.dropna()) | set(pairs.id_b.dropna())
    db = keys(listed.drug_a, listed.drug_b)
    td = keys(tdc.drug1_id, tdc.drug2_id)
    db_m = {p for p in db if p[0] in mapped and p[1] in mapped}  # restricted to drugs DDInter can name
    td_m = {p for p in td if p[0] in mapped and p[1] in mapped}
    return {"ddinter_name_pairs": len(pairs), "drugs_mapped": len(mapped), "share_of_drugs": len(mapped) / n_drugs,
            "mapped_pairs": len(dd),
            "drugbank_listed_pairs": len(db), "both_ddinter_and_drugbank": len(dd & db),
            "ddinter_not_drugbank": len(dd - db), "drugbank_not_ddinter_all": len(db - dd),
            "drugbank_not_ddinter_mapped_drugs": len(db_m - dd),
            "tdc_pairs": len(td), "both_ddinter_and_tdc": len(dd & td), "ddinter_not_tdc": len(dd - td),
            "tdc_not_ddinter_all": len(td - dd), "tdc_not_ddinter_mapped_drugs": len(td_m - dd),
            **({"ddinter_names_mapped": names_mapped} if names_mapped is not None else {})}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/external/ddinter")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder = ROOT / args.dir
    print("files:", ", ".join(f"{p.name} ({p.stat().st_size:,} B)" for p in sorted(folder.iterdir())))
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in (".txt", ".md") or "licen" in p.name.lower() or "readme" in p.name.lower():
            print(f"--- {p.name} ---\n{p.read_text(encoding='utf-8', errors='replace')[:2000]}")
    for f in sorted(folder.glob("*.csv")):
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        print(f"{f.name}: {len(df):,} rows, columns {list(df.columns)}")
    raw = read_ddinter(folder)
    print(f"total rows {len(raw):,}; level values: {raw.level.value_counts().to_dict()}")
    names = pd.read_parquet(ROOT / "data/processed/drug_names.parquet")
    index = name_index(names)
    pairs = build_pairs(raw, index)
    all_names = set(pairs.name_a) | set(pairs.name_b)
    mapped_names = {x for x in all_names if x in index}
    print(f"unordered name pairs {len(pairs):,}; levels {pairs.level.value_counts().to_dict()}; "
          f"distinct DDInter names {len(all_names):,}, mapped exactly {len(mapped_names):,}")
    out = ROOT / "data/processed/ddinter_pairs.parquet"
    pairs.to_parquet(out, index=False)
    listed = pd.read_parquet(ROOT / "data/processed/db_listed_pairs.parquet")
    tdc = pd.read_parquet(ROOT / "data/processed/pairs.parquet", columns=["drug1_id", "drug2_id"])
    cov = coverage(pairs, listed, tdc, len(names), len(mapped_names))
    for k, v in cov.items():
        print(f"  {k:36s} {v:.4f}" if isinstance(v, float) else f"  {k:36s} {v:,}")
    print(f"-> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
