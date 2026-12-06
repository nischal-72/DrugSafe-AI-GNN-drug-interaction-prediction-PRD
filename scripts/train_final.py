"""A4-lite: train the frozen predictor checkpoints.

eval: train on cold_drug_s3 split seed 0, early stop on val macro-AUPRC, fit temperature on val
      logits, evaluate on the S3 seed 0 test set once -> checkpoints/<model>_eval/
demo: same config on all pairs for best_epoch(eval) epochs, no early stopping, reuses the eval
      temperature -> checkpoints/<model>_demo/
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import RDLogger  # noqa: E402

from src.data.splits import get_split  # noqa: E402
from src.eval.calibration import fit_temperature, nll, reliability_table, softmax_t  # noqa: E402
from src.eval.metrics import compute_metrics  # noqa: E402
from src.eval.runner import get_library_versions, resolve_model_rng_seed  # noqa: E402
from src.models.gnn.dataset import load_graph_store  # noqa: E402
from src.train.freeze import WRAPPERS, load_label_map, predict_logits, save_frozen  # noqa: E402

RDLogger.DisableLog("rdApp.*")
logger = logging.getLogger("train_final")
STRATEGY, SPLIT_SEED, MODEL_SEED_INDEX = "cold_drug_s3", 0, 0


def git_provenance(cwd: Path = repo_root) -> dict:
    """Full HEAD hash and whether tracked or untracked (non-ignored) files differ from it."""
    def git(*a: str) -> str:
        return subprocess.check_output(["git", *a], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()

    try:
        return {"git_commit": git("rev-parse", "HEAD"), "working_tree_dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "working_tree_dirty": None}


def resolve_config(model: str, results_dir: Path) -> tuple[dict, str]:
    """Tuned config exactly as run_single_baseline resolves it (tuning file + ablation defaults)."""
    candidates = [results_dir / "tuning", repo_root / "docs" / "results" / "tuning"]
    path = next(p / f"{model}_{STRATEGY}.json" for p in candidates if (p / f"{model}_{STRATEGY}.json").is_file())
    cfg = dict(json.loads(path.read_text(encoding="utf-8"))["best_config"])
    cfg.setdefault("encoder", "gine")
    cfg.setdefault("use_edge_features", True)
    cfg.setdefault("pair_mode", "coattn" if model == "gnn_coattn" else "siamese")
    cfg.setdefault("use_fingerprint", False)
    return cfg, path.as_posix()


def subsample(df: pd.DataFrame, frac: float | None, seed: int) -> pd.DataFrame:
    if not frac:
        return df
    idx = np.random.default_rng(seed).permutation(len(df))[: max(10, int(len(df) * frac))]
    return df.iloc[idx].reset_index(drop=True)


def calibration_report(logits: np.ndarray, y: np.ndarray, t: float, train_classes: list) -> dict:
    """ECE (15 bins, all rows), NLL (rows whose label the model can predict) and macro-AUPRC."""
    known = np.isin(y, train_classes)
    out = {"temperature": t, "n_test": int(len(y)), "n_test_nll": int(known.sum())}
    for tag, temp in (("before", 1.0), ("after", t)):
        p = softmax_t(logits, temp)
        ece, table = reliability_table(p, y, n_bins=15)
        m = compute_metrics(y, p.astype(np.float32))
        out[tag] = {
            "ece_15": ece,
            "nll": nll(p[known], y[known]),
            "macro_auprc": m["macro_auprc"],
            "accuracy": m["accuracy"],
            "reliability": table,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=sorted(WRAPPERS), default="gnn_siamese")
    ap.add_argument("--mode", choices=["eval", "demo"], required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-root", default="checkpoints")
    ap.add_argument("--subsample", type=float, default=None, help="smoke only")
    ap.add_argument("--max-epochs", type=int, default=None, help="smoke only")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stdout)

    t0 = time.time()
    out_dir = Path(args.out_root) / f"{args.model}_{args.mode}"
    cfg, tuning_path = resolve_config(args.model, Path(args.results_dir))
    if args.max_epochs:
        cfg["max_epochs"] = args.max_epochs
    seed = resolve_model_rng_seed(SPLIT_SEED, MODEL_SEED_INDEX)
    label_map = load_label_map(Path(args.data_dir) / "processed" / "label_map.csv")
    common = {"tuning_file": tuning_path, "model_seed": seed, "library_versions": get_library_versions()}

    if args.mode == "eval":
        train_df, val_df, test_df = get_split(STRATEGY, SPLIT_SEED, data_dir=args.data_dir)
        train_df = subsample(train_df, args.subsample, 100)
        val_df = subsample(val_df, args.subsample, 101)
        test_df = subsample(test_df, args.subsample, 102)
        logger.info("eval: n_train=%d n_val=%d n_test=%d config=%s", len(train_df), len(val_df), len(test_df), cfg)

        wrapper = WRAPPERS[args.model](device=args.device, seed=seed, checkpoint_dir=out_dir, **cfg)
        wrapper.fit(train_df, val_df=val_df, data_dir=args.data_dir, checkpoint_name="trainer_best.pt")
        curve = wrapper.training_curve_
        best = max(curve, key=lambda r: (r["val_macro_auprc"], -r["epoch"]))
        tc = wrapper.train_classes_
        store = load_graph_store(Path(args.data_dir) / "graphs")
        bs = wrapper.config["batch_size"]

        # Temperature: VALIDATION logits only, rows whose label occurs in training.
        val_logits = predict_logits(wrapper.model, val_df, store, tc, bs, args.device)
        y_val = val_df["label"].to_numpy(int)
        known = np.isin(y_val, tc)
        temperature = fit_temperature(val_logits[known], y_val[known])
        logger.info("temperature=%.4f fitted on %d/%d val rows", temperature, known.sum(), len(y_val))

        # Test set: read once, at the end.
        y_test = test_df["label"].to_numpy(int)
        test_logits = predict_logits(wrapper.model, test_df, store, tc, bs, args.device)
        raw = compute_metrics(y_test, softmax_t(test_logits, 1.0).astype(np.float32))
        raw.pop("per_class_table", None)
        calib = calibration_report(test_logits, y_test, temperature, tc)
        calib["n_val_fit"], calib["n_val_excluded"] = int(known.sum()), int((~known).sum())

        stored_path = Path(args.results_dir) / "runs" / args.model / STRATEGY / f"seed_{SPLIT_SEED}.json"
        if not stored_path.is_file():
            stored_path = repo_root / "docs" / "results" / "runs" / args.model / STRATEGY / f"seed_{SPLIT_SEED}.json"
        comparison = None
        if stored_path.is_file() and not args.subsample:
            sm = json.loads(stored_path.read_text(encoding="utf-8"))["metrics"]
            comparison = {
                "stored_path": stored_path.as_posix(),
                **{k: {"stored": sm[k], "now": raw[k], "diff": raw[k] - sm[k]}
                   for k in ("macro_auprc", "macro_auroc", "macro_f1", "accuracy", "n_classes_scored")},
            }

        metrics = {
            "split": f"{STRATEGY} seed {SPLIT_SEED}", "subsample": args.subsample,
            "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
            "n_classes_scored": raw["n_classes_scored"], "best_epoch": best["epoch"],
            "best_val_macro_auprc": best["val_macro_auprc"], "epochs_run": len(curve),
            "test_uncalibrated": raw, "calibration": calib, "stored_result_comparison": comparison,
        }
        test_drugs = pd.concat([
            test_df[["drug1_id", "structure1_id"]].set_axis(["drug_id", "structure_id"], axis=1),
            test_df[["drug2_id", "structure2_id"]].set_axis(["drug_id", "structure_id"], axis=1),
        ]).drop_duplicates().sort_values("drug_id")
    else:
        eval_dir = Path(args.out_root) / f"{args.model}_eval"
        eval_metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
        temperature = json.loads((eval_dir / "config.json").read_text(encoding="utf-8"))["temperature"]
        cfg["max_epochs"] = args.max_epochs or eval_metrics["best_epoch"]
        pairs = subsample(pd.read_parquet(Path(args.data_dir) / "processed" / "pairs.parquet"), args.subsample, 103)
        logger.info("demo: n_pairs=%d epochs=%d config=%s", len(pairs), cfg["max_epochs"], cfg)

        wrapper = WRAPPERS[args.model](device=args.device, seed=seed, checkpoint_dir=out_dir, **cfg)
        wrapper.fit(pairs, val_df=None, data_dir=args.data_dir)
        curve, tc = wrapper.training_curve_, wrapper.train_classes_
        metrics = {
            "note": "trained on all data, not a valid test score",
            "n_train": len(pairs), "epochs": cfg["max_epochs"], "subsample": args.subsample,
            "temperature_source": (eval_dir / "config.json").as_posix(),
            "final_train_loss": curve[-1]["train_loss"],
        }
        test_drugs = pd.DataFrame(columns=["drug_id", "structure_id"])  # no held-out drugs

    extra = {"mode": args.mode, "runtime_seconds": round(time.time() - t0, 1), **common, **git_provenance()}
    save_frozen(out_dir, wrapper.model, args.model, wrapper.config, label_map, tc, temperature, extra)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    (out_dir / "training_curve.json").write_text(json.dumps(curve, indent=2), encoding="utf-8")
    test_drugs.to_csv(out_dir / "heldout_test_drugs.csv", index=False)
    logger.info("saved %s in %.1fs", out_dir, time.time() - t0)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("test_uncalibrated", "calibration")},
                     indent=2, default=float))
    if args.mode == "eval":
        c = metrics["calibration"]
        for tag in ("before", "after"):
            print(f"{tag:6s} T={1.0 if tag == 'before' else c['temperature']:.4f} "
                  f"ECE15={c[tag]['ece_15']:.4f} NLL={c[tag]['nll']:.4f} macroAUPRC={c[tag]['macro_auprc']:.4f}")


if __name__ == "__main__":
    main()
