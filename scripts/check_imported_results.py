"""Read-only checker for imported gnn_siamese results.

Checks:
  a) exactly 16 gnn_siamese split-seed JSONs with correct per-strategy seed counts; valid JSON;
     94 total result files across all models (the full matrix; --expected-total for a partial import).
     Checks B-E still run on whatever parsed, so a partial `results/` is still reported on.
  b) is_tuned True on every run (seed 0 tunes, other seeds inherit the saved config);
     device=cuda; git_commit identical; commit exists in repo.
  c) data_manifest_hash matches local manifest; n_train/n_val/n_test match split files.
  d) all metrics finite; n_classes_scored plausible; test_probs_path shape (n_test,86)
     and rows sum to 1 (atol 1e-3).
  e) print validation table.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_GNN = 16  # gnn_siamese split-seed runs (ms=0): random 3 + S1 3 + S2 5 + S3 5
# Full matrix recorded in docs/results/README.md: 48 baseline + 26 gnn_siamese + 20 gnn_coattn.
# `results/` is git-ignored, so pass --expected-total to check a partial import.
EXPECTED_TOTAL = 94


def check_a(results_dir: Path, expected_total: int = EXPECTED_TOTAL):
    print("\n=== CHECK A: file counts and valid JSON ===")
    errors = []
    gnn_runs_dir = results_dir / "runs" / "gnn_siamese"
    expected = {
        "random": list(range(3)),
        "cold_pair_s1": list(range(3)),
        "cold_drug_s2": list(range(5)),
        "cold_drug_s3": list(range(5)),
    }
    all_gnn_jsons = []
    for strategy, seeds in expected.items():
        strategy_dir = gnn_runs_dir / strategy
        for seed in seeds:
            fp = strategy_dir / f"seed_{seed}.json"
            if not fp.exists():
                errors.append(f"MISSING: {fp}")
            else:
                try:
                    with open(fp) as f:
                        json.load(f)
                    all_gnn_jsons.append(fp)
                except json.JSONDecodeError as e:
                    errors.append(f"INVALID JSON: {fp}: {e}")

    n_gnn = len(all_gnn_jsons)
    print(f"  gnn_siamese JSONs found and valid: {n_gnn} (expected {EXPECTED_GNN})")
    if n_gnn != EXPECTED_GNN:
        errors.append(f"Expected {EXPECTED_GNN} gnn_siamese JSONs, got {n_gnn}")

    total_jsons = list((results_dir / "runs").rglob("*.json"))
    n_total = len(total_jsons)
    print(f"  Total result JSONs across all models: {n_total} (expected {expected_total})")
    if n_total != expected_total:
        errors.append(f"Expected {expected_total} total result JSONs, got {n_total}")

    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        # Still hand back the JSONs that did parse: checks B-E are per-file and remain informative
        # on a partial `results/` (it is git-ignored, so a fresh clone holds only what was re-run).
        return False, all_gnn_jsons
    print("  [PASS]")
    return True, all_gnn_jsons


def check_b(gnn_jsons):
    print("\n=== CHECK B: is_tuned, device, git_commit, repo commit ===")
    errors = []
    git_commits = set()
    failures_is_tuned = []

    # Load tuning files for all four strategies
    tuning_dir = ROOT / "results" / "tuning"
    tuning_files = {}
    for strategy in ["random", "cold_pair_s1", "cold_drug_s2", "cold_drug_s3"]:
        tfp = tuning_dir / f"gnn_siamese_{strategy}.json"
        if not tfp.exists():
            errors.append(f"Missing tuning file: {tfp}")
        else:
            with open(tfp) as f:
                tuning_data = json.load(f)
            tuning_files[strategy] = tuning_data

    for fp in sorted(gnn_jsons):
        with open(fp) as f:
            d = json.load(f)
        strategy = d.get("strategy", fp.parent.name)
        seed = d.get("split_seed", int(fp.stem.split("_")[1]))
        is_tuned = d.get("is_tuned")
        device = d.get("device", "")
        commit = d.get("git_commit", "")
        d.get("config", {})

        # (i) every run used a tuning config, so is_tuned is True throughout.
        # This used to expect `seed == 0`, which contradicted both src/eval/runner.py and
        # docs/results/README.md: `is_tuned` records that a tuning config WAS USED, and tuning runs
        # on seed 0 only while the other seeds inherit the saved config (also True). The old rule
        # reported all 12 non-zero seeds as mismatches.
        if is_tuned is not True:
            failures_is_tuned.append(
                f"  {strategy}/seed_{seed}: is_tuned={is_tuned}, expected True "
                "(seed 0 tunes; other seeds inherit the saved config)"
            )

        # (ii) for each strategy, the stored config of every seed is identical to the others and to the selected config in the tuning file
        if strategy in tuning_files:
            tune_cfg = tuning_files[strategy].get("best_config", {})
            for s in ["random", "cold_pair_s1", "cold_drug_s2", "cold_drug_s3"]:
                if strategy != s:
                    continue
                strategy_dir = Path(fp).parent
                for seed_idx in range(5 if strategy.startswith("cold_drug") else 3):
                    seed_fp = strategy_dir / f"seed_{seed_idx}.json"
                    if seed_fp.exists():
                        with open(seed_fp) as f2:
                            d2 = json.load(f2)
                        if d2.get("config", {}) != tune_cfg:
                            errors.append(
                                f"  {strategy}/seed_{seed_idx}: config differs from tuning best_config"
                            )

        # (iii) per strategy, seed 0 runtime against the mean runtime of the other seeds
        runtime = d.get("runtime_seconds", float("nan"))
        if seed == 0 and strategy in tuning_files:
            other_runtimes = []
            for seed_idx in range(5 if strategy.startswith("cold_drug") else 3):
                if seed_idx == 0:
                    continue
                other_fp = Path(fp).parent / f"seed_{seed_idx}.json"
                if other_fp.exists():
                    with open(other_fp) as f3:
                        d3 = json.load(f3)
                    other_runtimes.append(d3.get("runtime_seconds", float("nan")))
            if other_runtimes:
                mean_other = sum(other_runtimes) / len(other_runtimes)
                ratio = runtime / mean_other if mean_other != 0 else float("nan")
                print(f"  {strategy}: seed0 runtime={runtime:.1f}s, other_seeds_mean={mean_other:.1f}s, ratio={ratio:.2f}x")

        if device != "cuda":
            errors.append(f"  {strategy}/seed_{seed}: device={device!r}, expected 'cuda'")

        if commit:
            git_commits.add(commit)

    if failures_is_tuned:
        print("  [FAIL] is_tuned mismatches:")
        for m in failures_is_tuned:
            print(m)
        errors.extend(failures_is_tuned)
    else:
        print("  is_tuned: [PASS]")

    if len(git_commits) == 1:
        commit = next(iter(git_commits))
        print(f"  git_commit: all identical -> {commit}")
        # Verify commit exists
        result = subprocess.run(
            ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
            cwd=ROOT,
            capture_output=True,
        )
        if result.returncode == 0:
            print(f"  git cat-file: [PASS] commit {commit} exists in repo")
        else:
            errors.append(f"  git_commit {commit} not found in repo")
            print(f"  [FAIL] git_commit {commit} not found in repo")
    else:
        errors.append(f"  git_commit not identical: {git_commits}")
        print(f"  [FAIL] git_commit values differ: {git_commits}")

    if not errors:
        print("  [PASS]")
    return len(errors) == 0, errors


def check_c(gnn_jsons, results_dir: Path):
    print("\n=== CHECK C: data_manifest_hash and split sizes ===")
    errors = []

    # Compute local manifest hash the same way verify_data.py does
    sys.path.insert(0, str(ROOT))

    # Find manifest.json
    manifest_path = ROOT / "dist" / "manifest.json"
    if not manifest_path.exists():
        alt = ROOT / "data" / "manifest.json"
        manifest_path = alt if alt.exists() else None
    if manifest_path is None:
        errors.append("manifest.json not found in dist/ or data/")
        print(f"  [FAIL] {errors[-1]}")
        return False, errors

    with open(manifest_path) as f:
        json.load(f)

    # Compute an 8-char hex hash of the manifest content (same as pack_data stores)
    # pack_data stores it as a short hash of the manifest JSON bytes
    import hashlib
    manifest_bytes = manifest_path.read_bytes()
    local_hash = hashlib.sha256(manifest_bytes).hexdigest()[:16]
    print(f"  Local manifest path: {manifest_path}")
    print(f"  Local manifest hash (sha256[:16]): {local_hash}")

    # Try to get split sizes
    try:
        from src.data.splits import get_split
    except ImportError as e:
        errors.append(f"Cannot import get_split: {e}")
        print(f"  [FAIL] {errors[-1]}")
        return False, errors

    hash_mismatches = []
    split_mismatches = []

    for fp in sorted(gnn_jsons):
        with open(fp) as f:
            d = json.load(f)
        strategy = d.get("strategy", fp.parent.name)
        seed = d.get("split_seed", int(fp.stem.split("_")[1]))

        # Check manifest hash
        stored_hash = d.get("data_manifest_hash", "")
        if stored_hash != local_hash:
            hash_mismatches.append(
                f"  {strategy}/seed_{seed}: stored={stored_hash!r}, local={local_hash!r}"
            )

        # Check split sizes
        try:
            train_df, val_df, test_df = get_split(strategy, seed)
            n_train_local = len(train_df)
            n_val_local = len(val_df)
            n_test_local = len(test_df)
        except Exception as e:
            split_mismatches.append(f"  {strategy}/seed_{seed}: get_split failed: {e}")
            continue

        n_train_stored = d.get("n_train")
        n_val_stored = d.get("n_val")
        n_test_stored = d.get("n_test")

        if (n_train_stored != n_train_local or
                n_val_stored != n_val_local or
                n_test_stored != n_test_local):
            split_mismatches.append(
                f"  {strategy}/seed_{seed}: stored=({n_train_stored},{n_val_stored},{n_test_stored})"
                f" local=({n_train_local},{n_val_local},{n_test_local})"
            )

    if hash_mismatches:
        print("  [FAIL] data_manifest_hash mismatches:")
        for m in hash_mismatches:
            print(m)
        errors.extend(hash_mismatches)
    else:
        print(f"  data_manifest_hash: all match {local_hash!r} [PASS]")

    if split_mismatches:
        print("  [FAIL] split size mismatches:")
        for m in split_mismatches:
            print(m)
        errors.extend(split_mismatches)
    else:
        print("  n_train/n_val/n_test: all match local splits [PASS]")

    return len(errors) == 0, errors


def check_d(gnn_jsons, results_dir: Path):
    print("\n=== CHECK D: metrics finite, n_classes_scored plausible, probs shape/sums ===")
    errors = []

    PLAUSIBLE = {
        "random": (80, 86),
        "cold_pair_s1": (80, 86),
        "cold_drug_s2": (75, 86),
        "cold_drug_s3": (50, 70),
    }

    for fp in sorted(gnn_jsons):
        with open(fp) as f:
            d = json.load(f)
        strategy = d.get("strategy", fp.parent.name)
        seed = d.get("split_seed", int(fp.stem.split("_")[1]))
        label = f"{strategy}/seed_{seed}"

        metrics = d.get("metrics", {})

        # Check finite metrics
        for key in ["accuracy", "top3_accuracy", "macro_f1", "macro_auroc", "macro_auprc",
                    "micro_auroc", "micro_auprc"]:
            val = metrics.get(key)
            if val is None or not math.isfinite(val):
                errors.append(f"  {label}: metrics.{key}={val} not finite")

        # Check n_classes_scored plausibility
        n_scored = metrics.get("n_classes_scored")
        lo, hi = PLAUSIBLE.get(strategy, (0, 86))
        if n_scored is None or not (lo <= n_scored <= hi):
            errors.append(
                f"  {label}: n_classes_scored={n_scored} outside plausible range [{lo},{hi}]"
            )

        # Check probs
        probs_path_str = d.get("test_probs_path", "")
        # The path is relative to ROOT
        probs_path = ROOT / probs_path_str
        n_test = d.get("n_test", 0)
        if probs_path.exists():
            try:
                data = np.load(str(probs_path))
                probs = data["probs"] if "probs" in data else data[data.files[0]]
                if probs.shape != (n_test, 86):
                    errors.append(
                        f"  {label}: probs shape {probs.shape}, expected ({n_test},86)"
                    )
                row_sums = probs.sum(axis=1)
                max_dev = np.abs(row_sums - 1.0).max()
                if max_dev > 1e-3:
                    errors.append(
                        f"  {label}: row sums max deviation {max_dev:.4f} > 1e-3"
                    )
            except Exception as e:
                errors.append(f"  {label}: error loading probs: {e}")
        else:
            errors.append(f"  {label}: test_probs_path not found: {probs_path}")

    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        return False, errors
    print("  [PASS] all metrics finite, n_classes_scored plausible, probs valid")
    return True, []


def print_table(gnn_jsons):
    print("\n=== TABLE E: gnn_siamese validation summary ===")
    header = f"{'strategy':<18} {'seed':>4} {'is_tuned':>8} {'macro_auprc':>11} {'macro_auroc':>11} {'macro_f1':>8} {'runtime_s':>9} {'n_scored':>8}"
    print(header)
    print("-" * len(header))
    for fp in sorted(gnn_jsons):
        with open(fp) as f:
            d = json.load(f)
        strategy = d.get("strategy", fp.parent.name)
        seed = d.get("split_seed", int(fp.stem.split("_")[1]))
        is_tuned = d.get("is_tuned")
        metrics = d.get("metrics", {})
        auprc = metrics.get("macro_auprc", float("nan"))
        auroc = metrics.get("macro_auroc", float("nan"))
        f1 = metrics.get("macro_f1", float("nan"))
        runtime = d.get("runtime_seconds", float("nan"))
        n_scored = metrics.get("n_classes_scored", "?")
        print(
            f"{strategy:<18} {seed:>4} {str(is_tuned):>8} "
            f"{auprc:>11.4f} {auroc:>11.4f} {f1:>8.4f} "
            f"{runtime:>9.1f} {str(n_scored):>8}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results", type=Path)
    parser.add_argument("--expected-total", default=EXPECTED_TOTAL, type=int,
                        help=f"result JSONs expected across all models (default {EXPECTED_TOTAL}, "
                             "the full recorded matrix)")
    args = parser.parse_args()

    results_dir = ROOT / args.results_dir if not args.results_dir.is_absolute() else args.results_dir

    all_ok = True

    ok_a, gnn_jsons = check_a(results_dir, args.expected_total)
    all_ok &= ok_a

    if gnn_jsons:
        ok_b, _ = check_b(gnn_jsons)
        all_ok &= ok_b

        ok_c, _ = check_c(gnn_jsons, results_dir)
        all_ok &= ok_c

        ok_d, _ = check_d(gnn_jsons, results_dir)
        all_ok &= ok_d

        print_table(gnn_jsons)
    else:
        print(f"No gnn_siamese result JSONs under {results_dir / 'runs' / 'gnn_siamese'} "
              "— skipping checks B-E")
        all_ok = False

    print("\n" + ("=== ALL CHECKS PASSED ===" if all_ok else "=== ONE OR MORE CHECKS FAILED ==="))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

