"""Verify PYTHONHASHSEED independence of data/splits files across seed 0 and 999."""

import json
import os
import subprocess
import sys

import pandas as pd


def run_subprocess_hashes(pythonhashseed: str) -> dict:
    code = """
import hashlib, json
from pathlib import Path

splits_dir = Path("data/splits")
results = {}

for p in sorted(splits_dir.rglob("*.parquet")):
    rel = str(p.relative_to(splits_dir))
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    results[rel] = h

for p in sorted(splits_dir.rglob("*.json")):
    rel = str(p.relative_to(splits_dir))
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    results[rel] = h

print(json.dumps(results))
"""
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(pythonhashseed)
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    return json.loads(out.strip())

if __name__ == "__main__":
    print("Verifying data/splits SHA-256 hashes across PYTHONHASHSEED=0 and PYTHONHASHSEED=999...")
    h0 = run_subprocess_hashes("0")
    h999 = run_subprocess_hashes("999")

    records = []
    all_files = sorted(set(h0.keys()).union(set(h999.keys())))
    mismatches = 0
    for f in all_files:
        d0 = h0.get(f, "MISSING")
        d999 = h999.get(f, "MISSING")
        match = (d0 == d999)
        if not match:
            mismatches += 1
        records.append({
            "file": f,
            "sha256_seed_0": d0,
            "sha256_seed_999": d999,
            "match": match,
        })

    df = pd.DataFrame(records)
    print(df.to_string(index=False))
    print(f"\nTotal files: {len(df)}, Mismatches: {mismatches}")
    assert mismatches == 0, f"Found {mismatches} hash mismatches!"
    print("[SUCCESS] All files are 100% bitwise identical across PYTHONHASHSEED=0 and PYTHONHASHSEED=999.")
