"""CLI runner for an individual baseline evaluation run."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from rdkit import RDLogger

from src.eval.runner import resolve_model_rng_seed, run_single_baseline

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DDI baseline evaluation")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["majority", "morgan_xgb", "deepddi_style", "gnn_siamese", "gnn_coattn"],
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
        "--model-seeds",
        nargs="+",
        type=int,
        default=[0],
        help="Model seed indices (0 -> seed_<k>.json; m>=1 -> seed_<k>_ms<m>.json)",
    )
    parser.add_argument(
        "--model-seed",
        type=int,
        default=None,
        help="Optional explicit RNG seed override when running a single model seed",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Physical batch size for GNN training/eval",
    )
    parser.add_argument(
        "--accum-steps",
        type=int,
        default=None,
        help="Gradient accumulation steps for GNN training",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default=None,
        choices=["gine", "gin", "gat"],
        help="GNN encoder architecture ablation switch",
    )
    parser.add_argument(
        "--no-edge-features",
        action="store_true",
        help="Disable edge features in GNN encoder",
    )
    parser.add_argument(
        "--pair-mode",
        type=str,
        default=None,
        choices=["coattn", "siamese", "single_drug1", "single_drug2"],
        help="Pair fusion mode ablation switch",
    )
    parser.add_argument(
        "--use-fingerprint",
        action="store_true",
        help="Concatenate Morgan fingerprints (r=2, 2048 bits) into GNN head input",
    )
    parser.add_argument(
        "--output-model-name",
        type=str,
        default=None,
        help="Override output model directory name (for ablations)",
    )
    parser.add_argument(
        "--tuning-model",
        type=str,
        default=None,
        help="Model name whose tuning file to load (for ablations)",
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

    use_edge_features = False if args.no_edge_features else None

    for ms_idx in args.model_seeds:
        rng_seed = (
            args.model_seed
            if (args.model_seed is not None and len(args.model_seeds) == 1)
            else resolve_model_rng_seed(args.seed, ms_idx)
        )
        result = run_single_baseline(
            model_name=args.model,
            strategy=args.strategy,
            split_seed=args.seed,
            model_seed=rng_seed,
            model_seed_index=ms_idx,
            tune=args.tune,
            subsample=args.subsample,
            smoke=args.smoke,
            device=args.device,
            ci=args.ci,
            save_probs=args.save_probs,
            results_dir=args.results_dir,
            data_dir=args.data_dir,
            encoder=args.encoder,
            use_edge_features=use_edge_features,
            pair_mode=args.pair_mode,
            use_fingerprint=True if args.use_fingerprint else None,
            batch_size=args.batch_size,
            accum_steps=args.accum_steps,
            output_model_name=args.output_model_name,
            tuning_model_name=args.tuning_model,
        )

        print("\n" + "=" * 50)
        print(
            f"Run Complete: {result.model} | {result.strategy} | seed {result.split_seed} (ms {ms_idx})"
        )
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

