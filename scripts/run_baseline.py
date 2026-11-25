"""CLI runner for an individual baseline evaluation run."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from rdkit import RDLogger

from src.eval.runner import run_single_baseline

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DDI baseline evaluation")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["majority", "morgan_xgb", "deepddi_style", "gnn_siamese"],
        help="Baseline model architecture",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        required=True,
        choices=["random", "cold_pair_s1", "cold_drug_s2", "cold_drug_s3"],
        help="Split partitioning strategy",
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Split seed (0..2 for random/s1, 0..4 for s2/s3)",
    )
    parser.add_argument(
        "--model-seed",
        type=int,
        default=42,
        help="Random seed for model initialization and training",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Tune hyperparameters on validation split before training",
    )
    parser.add_argument(
        "--subsample",
        type=float,
        default=None,
        help="Fraction of data to subsample for testing (e.g. 0.1)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke configuration (reduced epochs/trees, n_bits=1024)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Compute device",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Compute seeded bootstrap confidence intervals",
    )
    parser.add_argument(
        "--save-probs",
        action="store_true",
        help="Save test probabilities as float16 .npz file",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory to save output JSON and metrics",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root directory for data",
    )

    args = parser.parse_args()

    result = run_single_baseline(
        model_name=args.model,
        strategy=args.strategy,
        split_seed=args.seed,
        model_seed=args.model_seed,
        tune=args.tune,
        subsample=args.subsample,
        smoke=args.smoke,
        device=args.device,
        ci=args.ci,
        save_probs=args.save_probs,
        results_dir=args.results_dir,
        data_dir=args.data_dir,
    )

    print("\n" + "=" * 50)
    print(f"Run Complete: {result.model} | {result.strategy} | seed {result.split_seed}")
    print(f"Runtime: {result.runtime_seconds:.2f}s | Device: {result.device}")
    print(f"Classes scored: {result.metrics.get('n_classes_scored')}")
    print(f"Accuracy: {result.metrics.get('accuracy', 0.0):.4f}")
    print(f"Top-3 Accuracy: {result.metrics.get('top3_accuracy', 0.0):.4f}")
    print(f"Macro-F1: {result.metrics.get('macro_f1', 0.0):.4f}")
    print(f"Macro-AUROC: {result.metrics.get('macro_auroc', 0.0):.4f}")
    print(f"Macro-AUPRC: {result.metrics.get('macro_auprc', 0.0):.4f}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()

