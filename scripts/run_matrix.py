"""Matrix execution loop over models x strategies x seeds (resumable)."""

import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from rdkit import RDLogger

from src.data.splits import VALID_SPLIT_SEEDS
from src.eval.runner import run_single_baseline

RDLogger.DisableLog("rdApp.*")

ALL_MODELS = ["majority", "morgan_xgb", "deepddi_style", "gnn_siamese"]
ALL_STRATEGIES = ["random", "cold_pair_s1", "cold_drug_s2", "cold_drug_s3"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full evaluation matrix across models and splits")
    parser.add_argument(
        "--models",
        nargs="+",
        default=ALL_MODELS,
        choices=ALL_MODELS,
        help="Models to execute",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=ALL_STRATEGIES,
        choices=ALL_STRATEGIES,
        help="Strategies to execute",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run on",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable hyperparameter tuning on validation sets",
    )
    parser.add_argument(
        "--subsample",
        type=float,
        default=None,
        help="Fraction of data to subsample (for testing/smoke runs)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run lightweight smoke configurations",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Compute bootstrap confidence intervals",
    )
    parser.add_argument(
        "--save-probs",
        action="store_true",
        help="Save test predictions as .npz",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing run results",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Results output directory",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Data directory",
    )

    args = parser.parse_args()
    results_base = Path(args.results_dir)

    total_runs = 0
    skipped_runs = 0
    executed_runs = 0

    print("=" * 60)
    print("DrugSafe AI - Matrix Evaluation Runner")
    print(f"Models: {args.models}")
    print(f"Strategies: {args.strategies}")
    print(f"Device: {args.device} | Smoke: {args.smoke} | Subsample: {args.subsample}")
    print("=" * 60)

    for model in args.models:
        for strategy in args.strategies:
            seeds = list(VALID_SPLIT_SEEDS[strategy])
            for seed in seeds:
                total_runs += 1
                out_json = results_base / "runs" / model / strategy / f"seed_{seed}.json"

                if out_json.is_file() and not args.force:
                    print(f"[SKIP] Run already exists: {model} | {strategy} | seed {seed}")
                    skipped_runs += 1
                    continue

                print(f"\n[RUN] Executing: {model} | {strategy} | seed {seed}")
                run_single_baseline(
                    model_name=model,
                    strategy=strategy,
                    split_seed=seed,
                    model_seed=42 + seed,
                    tune=args.tune,
                    subsample=args.subsample,
                    smoke=args.smoke,
                    device=args.device,
                    ci=args.ci,
                    save_probs=args.save_probs,
                    results_dir=args.results_dir,
                    data_dir=args.data_dir,
                )
                executed_runs += 1

    print("\n" + "=" * 60)
    print(f"Matrix Completed. Total: {total_runs} | Executed: {executed_runs} | Skipped: {skipped_runs}")
    print("=" * 60)


if __name__ == "__main__":
    main()

