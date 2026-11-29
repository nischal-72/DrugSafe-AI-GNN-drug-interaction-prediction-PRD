"""Matrix execution loop over models x strategies x seeds (resumable)."""

import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from rdkit import RDLogger

from src.data.splits import VALID_SPLIT_SEEDS
from src.eval.runner import get_run_output_path, resolve_model_rng_seed, run_single_baseline

RDLogger.DisableLog("rdApp.*")

ALL_MODELS = ["majority", "morgan_xgb", "deepddi_style", "gnn_siamese", "gnn_coattn"]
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
        "--model-seeds",
        nargs="+",
        type=int,
        default=[0],
        help="Model seed indices (0 -> seed_<k>.json; m>=1 -> seed_<k>_ms<m>.json)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of split seeds to run",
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

    use_edge_features = False if args.no_edge_features else None
    save_model_name_override = args.output_model_name

    for model in args.models:
        save_model = save_model_name_override or model
        for strategy in args.strategies:
            seeds = args.seeds if args.seeds is not None else list(VALID_SPLIT_SEEDS[strategy])
            for seed in seeds:
                for ms_idx in args.model_seeds:
                    total_runs += 1
                    out_json = get_run_output_path(
                        results_base, save_model, strategy, seed, ms_idx
                    )

                    if out_json.is_file() and not args.force:
                        print(
                            f"[SKIP] Run already exists: {save_model} | {strategy} | seed {seed} (ms {ms_idx})"
                        )
                        skipped_runs += 1
                        continue

                    print(f"\n[RUN] Executing: {save_model} | {strategy} | seed {seed} (ms {ms_idx})")
                    run_single_baseline(
                        model_name=model,
                        strategy=strategy,
                        split_seed=seed,
                        model_seed=resolve_model_rng_seed(seed, ms_idx),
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
                        output_model_name=save_model_name_override,
                        tuning_model_name=args.tuning_model,
                    )
                    executed_runs += 1

    print("\n" + "=" * 60)
    print(f"Matrix Completed. Total: {total_runs} | Executed: {executed_runs} | Skipped: {skipped_runs}")
    print("=" * 60)


if __name__ == "__main__":
    main()

