"""BC-1: build data/processed/drug_names.parquet (drugbank_id, canonical_name, synonyms, brand_names, structure_id).

- canonical_name: Kaggle DrugBank 5.1.10 `name` column (first row per drugbank-id; drug_id fallback).
- synonyms: PubChem PUG REST synonyms by canonical SMILES (one request per structure, cached on
  disk under data/cache/pubchem/, resumable, <= 3 requests/s), filtered by looks_like_drug_name.
- brand_names: data/external/brand_map.csv entries whose generic resolves to a drug in the table.
"""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from src.verify.normalise import clean_synonyms  # noqa: E402

PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/synonyms/JSON"
MIN_INTERVAL = 1 / 3  # PubChem policy: at most 5/s; we stay at 3/s


def fetch_synonyms(smiles: str, session: requests.Session, retries: int = 4) -> dict:
    for attempt in range(retries):
        r = session.post(PUG, data={"smiles": smiles}, timeout=30)
        if r.status_code == 200:
            info = r.json()["InformationList"]["Information"]
            return {"status": 200, "cid": info[0].get("CID"), "synonyms": info[0].get("Synonym", [])}
        if r.status_code in (400, 404):  # not found / unparsable for PubChem: cache the miss
            return {"status": r.status_code, "synonyms": []}
        time.sleep(float(r.headers.get("Retry-After", 2 ** attempt)))  # 503 busy / 429
    raise RuntimeError(f"PubChem failed after {retries} attempts (last status {r.status_code})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--kaggle", default="data/external/drugbank_kaggle/drugbank_clean.csv")
    ap.add_argument("--brand-map", default="data/external/brand_map.csv")
    ap.add_argument("--limit", type=int, default=None, help="fetch at most N structures (smoke)")
    args = ap.parse_args()
    data = Path(args.data_dir)
    cache = data / "cache" / "pubchem"
    cache.mkdir(parents=True, exist_ok=True)

    drugs = pd.read_parquet(data / "processed" / "drugs.parquet")
    kag = pd.read_csv(args.kaggle, usecols=["drugbank-id", "name"]).dropna(subset=["drugbank-id"])
    names = kag.drop_duplicates("drugbank-id").set_index("drugbank-id")["name"]

    structures = drugs.drop_duplicates("structure_id")[["structure_id", "canonical_smiles"]]
    todo = [r for r in structures.itertuples() if not (cache / f"{r.structure_id}.json").is_file()]
    print(f"structures: {len(structures)}, cached: {len(structures) - len(todo)}, to fetch: {len(todo)}")
    lock, last = threading.Lock(), [0.0]

    def rate_limited_fetch(r) -> None:
        with lock:  # global spacing: at most 3 request starts per second across workers
            time.sleep(max(0.0, MIN_INTERVAL - (time.time() - last[0])))
            last[0] = time.time()
        session = requests.Session()
        session.headers["User-Agent"] = "drugsafe-research-script"
        res = fetch_synonyms(r.canonical_smiles, session)
        (cache / f"{r.structure_id}.json").write_text(json.dumps(res), encoding="utf-8")

    batch = todo[: args.limit] if args.limit else todo
    with ThreadPoolExecutor(max_workers=3) as pool:  # requests are latency-bound (~1.5 s each)
        for n, _ in enumerate(pool.map(rate_limited_fetch, batch), 1):
            if n % 100 == 0:
                print(f"  fetched {n}/{len(batch)}", flush=True)

    raw = {}
    for sid in structures.structure_id:
        f = cache / f"{sid}.json"
        raw[sid] = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {"status": None, "synonyms": []}

    rows = []
    for d in drugs.itertuples():
        canon = names.get(d.drug_id, d.drug_id)
        rows.append({
            "drugbank_id": d.drug_id,
            "canonical_name": canon,
            "synonyms": clean_synonyms(raw[d.structure_id]["synonyms"], exclude=[canon]),
            "brand_names": [],
            "structure_id": d.structure_id,
        })
    table = pd.DataFrame(rows)

    # Brand map: keep entries whose generic is a canonical name in the table.
    brands = pd.read_csv(args.brand_map)
    by_name = {n.casefold(): i for i, n in table["canonical_name"].items()}
    raw_syn = {d.drug_id: {s.casefold() for s in raw[d.structure_id]["synonyms"]} for d in drugs.itertuples()}
    brands["drugbank_id"] = [table.at[by_name[g.casefold()], "drugbank_id"] if g.casefold() in by_name else None
                             for g in brands["generic"]]
    brands["in_pubchem_synonyms"] = [bool(i) and b.casefold() in raw_syn[i]
                                     for b, i in zip(brands["brand"], brands["drugbank_id"])]
    pd.set_option("display.width", 200)
    print("\nbrand_map.csv review (kept = generic resolves to a drug in the table):")
    print(brands.assign(kept=brands["drugbank_id"].notna()).to_string(index=False))
    kept = brands[brands["drugbank_id"].notna()]
    for b, i in zip(kept["brand"], kept["drugbank_id"]):
        idx = table.index[table["drugbank_id"] == i][0]
        table.at[idx, "brand_names"] = table.at[idx, "brand_names"] + [b]

    out = data / "processed" / "drug_names.parquet"
    table.to_parquet(out, index=False)
    status = pd.Series([v["status"] for v in raw.values()]).value_counts(dropna=False)
    print(f"\nPubChem cache status per structure:\n{status.to_string()}")
    print(f"drugs: {len(table)}, Kaggle name found: {table.drugbank_id.isin(names.index).sum()}, "
          f"with >=1 synonym: {(table.synonyms.str.len() > 0).sum()}, "
          f"brands kept: {len(kept)}/{len(brands)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
