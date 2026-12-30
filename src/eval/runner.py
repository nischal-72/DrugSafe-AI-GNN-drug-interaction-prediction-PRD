"""Execution runner for baseline evaluation and schema output generation."""

import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
import torch

from src.data.splits import get_split
from src.eval.metrics import compute_metrics
from src.eval.schema import RunResult
from src.models.baselines.deepddi_style import DeepDDIStyleBaseline
from src.models.baselines.majority import MajorityBaseline
from src.models.baselines.morgan_xgb import MorganXGBBaseline
from src.models.baselines.tuning import (
    SMOKE_TUNING_CANDIDATES,
    TUNING_CANDIDATES,
    get_tuning_file_path,
    tune_baseline,
)

logger = logging.getLogger(__name__)


def get_git_commit() -> str:
    """Get current git commit hash, or 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


BENCHMARK_PARQUETS = ("drugs.parquet", "pairs.parquet")


def compute_data_manifest_hash(data_dir: Union[str, Path] = "data") -> str:
    """Identify the benchmark data a run used: SHA-256 over name + byte size of BENCHMARK_PARQUETS.

    The file list is pinned deliberately. It used to glob every ``*.parquet`` under ``processed/``,
    so the Phase-B additions (``drug_names.parquet``, ``db_listed_pairs.parquet``) silently changed
    the stamp from ``9f52d4e2b594f788`` to ``613f3dad1a7d7f9a`` even though no benchmark row moved,
    which would make every new run mismatch the 94 archived result JSONs. Those two tables are
    reference data for the verifier and never feed training, evaluation or splitting.

    Size, not content: this is a cheap identity stamp, so two different files of equal size collide.
    Use :func:`compute_data_manifest_hash_v2` where content integrity actually matters.
    """
    proc_dir = Path(data_dir) / "processed"
    if not proc_dir.is_dir():
        return "none"

    hasher = hashlib.sha256()
    for name in sorted(BENCHMARK_PARQUETS):
        f = proc_dir / name
        if not f.is_file():
            continue
        hasher.update(f.name.encode())
        hasher.update(str(f.stat().st_size).encode())
    return hasher.hexdigest()[:16]


def compute_data_manifest_hash_v2(data_dir: Union[str, Path] = "data") -> str:
    """Compute SHA-256 hash over manifest file list and per-file hashes (parquet, splits, graphs).

    Uses ``manifest.json`` if present under ``data_dir`` or ``dist/``, otherwise hashes all
    files in ``processed/``, ``splits/``, and ``graphs/`` directly by content SHA-256.
    """
    data_path = Path(data_dir)
    manifest_candidates = [
        data_path / "manifest.json",
        data_path.parent / "dist" / "manifest.json",
    ]
    manifest_path = next((p for p in manifest_candidates if p.is_file()), None)

    hasher = hashlib.sha256()
    if manifest_path is not None:
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            files_dict = manifest.get("files", {})
            if files_dict:
                for rel_path in sorted(files_dict.keys()):
                    entry = files_dict[rel_path]
                    file_hash = entry.get("hash", "") if isinstance(entry, dict) else str(entry)
                    hasher.update(rel_path.encode("utf-8"))
                    hasher.update(b"\x00")
                    hasher.update(file_hash.encode("utf-8"))
                    hasher.update(b"\n")
                return hasher.hexdigest()[:16]
        except (json.JSONDecodeError, OSError):
            pass

    subdirs = [data_path / "processed", data_path / "splits", data_path / "graphs"]
    all_files = []
    for sd in subdirs:
        if sd.is_dir():
            for p in sd.rglob("*"):
                if p.is_file():
                    all_files.append(p)
    if not all_files:
        return "none"

    for p in sorted(all_files, key=lambda x: x.relative_to(data_path).as_posix()):
        rel = p.relative_to(data_path).as_posix()
        file_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(file_sha.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()[:16]


def resolve_model_rng_seed(split_seed: int, model_seed_index: int = 0) -> int:
    """Map (split_seed, model_seed_index) to a deterministic RNG seed."""
    if model_seed_index == 0:
        return 42 + split_seed
    return 42 + split_seed + 1000 * model_seed_index


def get_run_output_path(
    results_dir: Union[str, Path],
    model_name: str,
    strategy: str,
    split_seed: int,
    model_seed_index: int = 0,
) -> Path:
    """Return canonical output JSON path for (model, strategy, split_seed, model_seed_index)."""
    stem = f"seed_{split_seed}" if model_seed_index == 0 else f"seed_{split_seed}_ms{model_seed_index}"
    return Path(results_dir) / "runs" / model_name / strategy / f"{stem}.json"


def get_probs_output_path(
    results_dir: Union[str, Path],
    model_name: str,
    strategy: str,
    split_seed: int,
    model_seed_index: int = 0,
) -> Path:
    """Return canonical test probabilities .npz path."""
    stem = f"seed_{split_seed}" if model_seed_index == 0 else f"seed_{split_seed}_ms{model_seed_index}"
    return Path(results_dir) / "probs" / model_name / strategy / f"{stem}.npz"


def get_library_versions() -> Dict[str, str]:
    """Capture versions of core environment packages."""
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    try:
        import sklearn

        versions["scikit-learn"] = sklearn.__version__
    except ImportError:
        pass
    try:
        import xgboost

        versions["xgboost"] = xgboost.__version__
    except ImportError:
        pass
    try:
        import rdkit

        versions["rdkit"] = rdkit.__version__
    except ImportError:
        pass
    try:
        import torch_geometric

        versions["torch_geometric"] = torch_geometric.__version__
    except ImportError:
        pass
    return versions


def run_single_baseline(
    model_name: str,
    strategy: str,
    split_seed: int = 0,
    model_seed: int = 42,
    model_seed_index: int = 0,
    tune: bool = False,
    subsample: Optional[float] = None,
    smoke: bool = False,
    device: str = "cpu",
    ci: bool = False,
    save_probs: bool = False,
    results_dir: Union[str, Path] = "results",
    data_dir: str = "data",
    pairs_df: Optional[pd.DataFrame] = None,
    structure_smiles: Optional[Dict[str, str]] = None,
    encoder: Optional[str] = None,
    use_edge_features: Optional[bool] = None,
    pair_mode: Optional[str] = None,
    use_fingerprint: Optional[bool] = None,
    batch_size: Optional[int] = None,
    accum_steps: Optional[int] = None,
    output_model_name: Optional[str] = None,
    tuning_model_name: Optional[str] = None,
) -> RunResult:
    """Execute a single baseline run and write schema-compliant JSON result.

    Follows all evaluation integrity principles:
      - TRAIN data only for fitting.
      - VAL data only for hyperparameter selection and early stopping.
      - TEST data is read exactly once at the end.
      - Full 86 class probability space returned without exception.
    """
    t0 = time.time()
    logger.info(
        "Starting baseline run: model=%s strategy=%s split_seed=%d model_seed=%d device=%s",
        model_name,
        strategy,
        split_seed,
        model_seed,
        device,
    )

    # 1. Load train and val partitions (TEST NOT TOUCHED YET)
    train_df, val_df, test_df = get_split(
        strategy=strategy,
        seed=split_seed,
        data_dir=data_dir,
        pairs_df=pairs_df,
    )

    # Apply subsampling if requested
    if subsample is not None and 0.0 < subsample < 1.0:
        rng = np.random.default_rng(split_seed + 100)
        n_tr = max(10, int(len(train_df) * subsample))
        n_va = max(5, int(len(val_df) * subsample))
        n_te = max(5, int(len(test_df) * subsample))
        train_df = train_df.iloc[rng.permutation(len(train_df))[:n_tr]].copy().reset_index(drop=True)
        val_df = val_df.iloc[rng.permutation(len(val_df))[:n_va]].copy().reset_index(drop=True)
        test_df = test_df.iloc[rng.permutation(len(test_df))[:n_te]].copy().reset_index(drop=True)

    n_train = len(train_df)
    n_val = len(val_df)

    classes_in_train = sorted(list(set(train_df["label"].values.astype(int))))

    # 2. Hyperparameter selection / tuning (VAL only, test is strictly untouched)
    # Tuning always runs on split seed 0 with model seed index 0 only.
    is_tuned = False
    chosen_config: Dict[str, Any] = {}
    effective_tuning_model = tuning_model_name or model_name

    tuning_extra: Dict[str, Any] = {}
    if batch_size is not None:
        tuning_extra["batch_size"] = batch_size
    if accum_steps is not None:
        tuning_extra["accum_steps"] = accum_steps

    if tune and split_seed == 0 and model_seed_index == 0:
        logger.info("Tuning model %s for strategy %s...", effective_tuning_model, strategy)
        best_cfg, _ = tune_baseline(
            model_name=effective_tuning_model,
            strategy=strategy,
            train_df=train_df,
            val_df=val_df,
            device=device,
            seed=model_seed,
            smoke=smoke,
            results_dir=results_dir,
            data_dir=data_dir,
            structure_smiles=structure_smiles,
            extra_config=tuning_extra or None,
        )
        chosen_config.update(best_cfg)
        is_tuned = True
    else:
        tune_file = get_tuning_file_path(effective_tuning_model, strategy, results_dir=results_dir)
        if tune_file.is_file():
            with open(tune_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            chosen_config.update(saved.get("best_config", {}))
            is_tuned = True
        else:
            if smoke:
                smoke_cfgs = SMOKE_TUNING_CANDIDATES.get(effective_tuning_model, [{}])
                chosen_config.update(smoke_cfgs[0])
            else:
                std_cfgs = TUNING_CANDIDATES.get(effective_tuning_model, [{}])
                chosen_config.update(std_cfgs[0])

    if smoke and "n_bits" not in chosen_config and model_name == "morgan_xgb":
        chosen_config["n_bits"] = 1024

    if model_name in ("gnn_siamese", "gnn_coattn"):
        # Record all ablation switches explicitly in config
        chosen_config["encoder"] = encoder if encoder is not None else chosen_config.get("encoder", "gine")
        chosen_config["use_edge_features"] = (
            use_edge_features
            if use_edge_features is not None
            else chosen_config.get("use_edge_features", True)
        )
        default_pm = "coattn" if model_name == "gnn_coattn" else "siamese"
        chosen_config["pair_mode"] = (
            pair_mode if pair_mode is not None else chosen_config.get("pair_mode", default_pm)
        )
        chosen_config["use_fingerprint"] = (
            use_fingerprint
            if use_fingerprint is not None
            else chosen_config.get("use_fingerprint", False)
        )
        if batch_size is not None:
            chosen_config["batch_size"] = batch_size
        if accum_steps is not None:
            chosen_config["accum_steps"] = accum_steps

    save_model_name = output_model_name or model_name
    ckpt_suffix = f"_ms{model_seed_index}" if model_seed_index > 0 else ""

    # 3. Instantiate and fit model on TRAIN (using VAL for early stopping if applicable)
    if model_name == "majority":
        model = MajorityBaseline()
        model.fit(train_df)
    elif model_name == "morgan_xgb":
        model = MorganXGBBaseline(
            device=device,
            seed=model_seed,
            **chosen_config,
        )
        model.fit(
            train_df,
            val_df=val_df,
            structure_smiles=structure_smiles,
            data_dir=data_dir,
        )
    elif model_name == "deepddi_style":
        model = DeepDDIStyleBaseline(
            device=device,
            seed=model_seed,
            **chosen_config,
        )
        model.fit(
            train_df,
            val_df=val_df,
            structure_smiles=structure_smiles,
            data_dir=data_dir,
        )
    elif model_name in ("gnn_siamese", "gnn_coattn"):
        from src.train.trainer import CoAttnGNNBaseline, SiameseGNNBaseline

        cls = CoAttnGNNBaseline if model_name == "gnn_coattn" else SiameseGNNBaseline
        model = cls(
            device=device,
            seed=model_seed,
            checkpoint_dir=Path(results_dir).parent / "checkpoints",
            **chosen_config,
        )
        model.fit(
            train_df,
            val_df=val_df,
            structure_smiles=structure_smiles,
            data_dir=data_dir,
            checkpoint_name=f"{save_model_name}_{strategy}_seed_{split_seed}{ckpt_suffix}.pt",
        )
    else:
        raise ValueError(f"Unknown baseline model: {model_name}")

    # 4. Evaluate on TEST (TEST read once, at the end)
    n_test = len(test_df)
    y_test = test_df["label"].values.astype(int)
    classes_in_test = sorted(list(set(y_test)))

    test_proba = model.predict_proba(
        test_df,
        structure_smiles=structure_smiles,
        data_dir=data_dir,
    )

    # 5. Compute metrics
    metrics = compute_metrics(
        y_true=y_test,
        proba=test_proba,
        bootstrap_ci=ci and not smoke,
        n_bootstrap=200 if ci else 0,
        seed=model_seed,
    )
    per_class_table = metrics.pop("per_class_table")
    ci_data = metrics.pop("confidence_intervals", None)

    # 6. Save test probabilities if requested
    test_probs_path: Optional[str] = None
    if save_probs:
        probs_file = get_probs_output_path(
            results_dir, save_model_name, strategy, split_seed, model_seed_index
        )
        probs_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(probs_file, proba=test_proba.astype(np.float16))
        test_probs_path = str(probs_file.as_posix())

    runtime = round(time.time() - t0, 3)
    training_curve = getattr(model, "training_curve_", None)

    # 7. Construct and write RunResult
    run_result = RunResult(
        model=save_model_name,
        strategy=strategy,
        split_seed=split_seed,
        model_seed=model_seed,
        model_seed_index=model_seed_index,
        config=chosen_config,
        is_tuned=is_tuned,
        git_commit=get_git_commit(),
        data_manifest_hash=compute_data_manifest_hash(data_dir=data_dir),
        data_manifest_hash_v2=compute_data_manifest_hash_v2(data_dir=data_dir),
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        classes_present_train=classes_in_train,
        classes_present_test=classes_in_test,
        metrics=metrics,
        per_class_table=per_class_table,
        runtime_seconds=runtime,
        device=device,
        library_versions=get_library_versions(),
        test_probs_path=test_probs_path,
        training_curve=training_curve,
        confidence_intervals=ci_data,
    )

    out_file = get_run_output_path(
        results_dir, save_model_name, strategy, split_seed, model_seed_index
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(run_result.model_dump_json(indent=2))

    logger.info("Saved run result to %s (runtime: %.2fs)", out_file, runtime)
    return run_result
