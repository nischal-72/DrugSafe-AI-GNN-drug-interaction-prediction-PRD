"""Verify unzipped data integrity against manifest.json content hashes."""

import argparse
import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts.pack_data import compute_content_hash


def verify_manifest(
    manifest_path: Path = Path("manifest.json"),
    data_dir: Path = Path("data"),
) -> bool:
    """Verify that all files in manifest exist and have matching content hashes."""
    if not manifest_path.is_file():
        # Check if manifest is inside data or dist
        alt_paths = [data_dir / "manifest.json", Path("dist/manifest.json")]
        found = False
        for alt in alt_paths:
            if alt.is_file():
                manifest_path = alt
                found = True
                break
        if not found:
            print(f"[ERROR] Manifest file not found at {manifest_path}")
            return False

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files = manifest.get("files", {})
    print(f"Verifying {len(files)} files against manifest {manifest_path}...")

    failures = []
    for rel_path, expected in files.items():
        target = data_dir / rel_path
        if not target.is_file():
            failures.append(f"Missing file: {target}")
            continue

        actual = compute_content_hash(target)
        if actual["hash"] != expected["hash"]:
            failures.append(
                f"Hash mismatch on {rel_path}: expected {expected['hash'][:10]}, got {actual['hash'][:10]}"
            )

    if failures:
        print(f"\n[FAIL] {len(failures)} verification failures:")
        for fail in failures:
            print(f"  - {fail}")
        return False

    print(f"[OK] All {len(files)} data files verified successfully with matching content hashes.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify dataset against manifest.json")
    parser.add_argument(
        "--manifest",
        type=str,
        default="manifest.json",
        help="Path to manifest.json",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Path to data directory",
    )
    args = parser.parse_args()

    success = verify_manifest(Path(args.manifest), Path(args.data_dir))
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()

