"""Package processed data and splits into dist/drugsafe_data.zip with content manifest."""

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict

import pandas as pd

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


def compute_content_hash(file_path: Path) -> Dict[str, Any]:
    """Compute content hash via pandas for tables, normalized json for dicts."""
    ext = file_path.suffix.lower()
    if ext == ".parquet":
        df = pd.read_parquet(file_path)
        h = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
        return {"type": "dataframe", "hash": h, "rows": len(df), "cols": len(df.columns)}
    elif ext == ".csv":
        df = pd.read_csv(file_path)
        h = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
        return {"type": "dataframe", "hash": h, "rows": len(df), "cols": len(df.columns)}
    elif ext == ".json":
        with open(file_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        h = hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
        return {"type": "json", "hash": h}
    else:
        # Fallback raw byte hash
        with open(file_path, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        return {"type": "binary", "hash": h}


def pack_data(
    data_dir: Path = Path("data"),
    output_zip: Path = Path("dist/drugsafe_data.zip"),
) -> None:
    """Zip data/processed and data/splits into output_zip with manifest.json."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {"files": {}}

    dirs_to_pack = [data_dir / "processed", data_dir / "splits", data_dir / "graphs"]
    all_files = []

    for d in dirs_to_pack:
        if not d.is_dir():
            continue
        for root, _, files in os.walk(d):
            for file in sorted(files):
                p = Path(root) / file
                all_files.append(p)

    print(f"Hashing {len(all_files)} files using content hashes...")
    for p in all_files:
        rel_key = str(p.relative_to(data_dir).as_posix())
        manifest["files"][rel_key] = compute_content_hash(p)

    manifest_json = json.dumps(manifest, indent=2)

    # Save manifest.json next to zip as well
    manifest_file = output_zip.parent / "manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        f.write(manifest_json)

    print(f"Creating zip archive at {output_zip}...")
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Add manifest
        zf.writestr("manifest.json", manifest_json)
        # Add all files under data/
        for p in all_files:
            arcname = str(p.relative_to(data_dir.parent).as_posix())
            zf.write(p, arcname=arcname)

    size_mb = output_zip.stat().st_size / (1024 * 1024)
    print(f"Data packaged successfully: {output_zip} ({size_mb:.2f} MB, {len(all_files)} files)")


if __name__ == "__main__":
    pack_data()
