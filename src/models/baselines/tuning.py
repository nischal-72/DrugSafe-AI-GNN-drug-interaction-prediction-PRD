"""Hyperparameter tuning for baseline models on validation split (FR-A8)."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from src.eval.metrics import compute_metrics
from src.models.baselines.deepddi_style import DeepDDIStyleBaseline
from src.models.baselines.morgan_xgb import MorganXGBBaseline

logger = logging.getLogger(__name__)

TUNING_CANDIDATES: Dict[str, List[Dict[str, Any]]] = {
    "morgan_xgb": [
        {"max_depth": 4, "learning_rate": 0.10, "n_estimators": 100},
        {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 100},
        {"max_depth": 8, "learning_rate": 0.03, "n_estimators": 100},
    ],
    "deepddi_style": [
        {"hidden_dim": 256, "dropout": 0.20, "lr": 1e-3, "max_epochs": 40},
        {"hidden_dim": 512, "dropout": 0.30, "lr": 1e-3, "max_epochs": 40},
        {"hidden_dim": 128, "dropout": 0.10, "lr": 5e-4, "max_epochs": 40},
    ],
    "gnn_siamese": [
        {"hidden_dim": 128, "num_layers": 4, "dropout": 0.1, "lr": 1e-3, "max_epochs": 60},
        {"hidden_dim": 256, "num_layers": 4, "dropout": 0.2, "lr": 5e-4, "max_epochs": 60},
        {"hidden_dim": 128, "num_layers": 3, "dropout": 0.1, "lr": 1e-3, "max_epochs": 60},
    ],
    "gnn_coattn": [
        {
            "hidden_dim": 128,
            "num_layers": 4,
            "dropout": 0.1,
            "weight_decay": 1e-4,
            "lr": 1e-3,
            "max_epochs": 60,
        },
        {
            "hidden_dim": 256,
            "num_layers": 4,
            "dropout": 0.2,
            "weight_decay": 1e-4,
            "lr": 5e-4,
            "max_epochs": 60,
        },
        {
            "hidden_dim": 128,
            "num_layers": 3,
            "dropout": 0.3,
            "weight_decay": 5e-4,
            "lr": 1e-3,
            "max_epochs": 60,
        },
    ],
    "majority": [{}],
}

SMOKE_TUNING_CANDIDATES: Dict[str, List[Dict[str, Any]]] = {
    "morgan_xgb": [
        {"max_depth": 3, "learning_rate": 0.10, "n_estimators": 10, "n_bits": 1024},
        {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 10, "n_bits": 1024},
        {"max_depth": 5, "learning_rate": 0.03, "n_estimators": 10, "n_bits": 1024},
    ],
    "deepddi_style": [
        {"hidden_dim": 64, "dropout": 0.10, "lr": 1e-3, "max_epochs": 2},
        {"hidden_dim": 128, "dropout": 0.20, "lr": 1e-3, "max_epochs": 2},
        {"hidden_dim": 32, "dropout": 0.00, "lr": 1e-3, "max_epochs": 2},
    ],
    "gnn_siamese": [
        {"hidden_dim": 64, "num_layers": 3, "dropout": 0.1, "lr": 1e-3, "max_epochs": 3},
        {"hidden_dim": 32, "num_layers": 2, "dropout": 0.0, "lr": 1e-3, "max_epochs": 3},
        {"hidden_dim": 64, "num_layers": 2, "dropout": 0.2, "lr": 1e-3, "max_epochs": 3},
    ],
    "gnn_coattn": [
        {"hidden_dim": 64, "num_layers": 3, "dropout": 0.1, "weight_decay": 1e-4, "lr": 1e-3, "max_epochs": 3},
        {"hidden_dim": 32, "num_layers": 2, "dropout": 0.2, "weight_decay": 1e-4, "lr": 1e-3, "max_epochs": 3},
        {"hidden_dim": 64, "num_layers": 2, "dropout": 0.3, "weight_decay": 5e-4, "lr": 1e-3, "max_epochs": 3},
    ],
    "majority": [{}],
}


def get_tuning_file_path(
    model: str,
    strategy: str,
    results_dir: Union[str, Path] = "results",
) -> Path:
    """Return path to saved tuning configuration."""
    return Path(results_dir) / "tuning" / f"{model}_{strategy}.json"


def tune_baseline(
    model_name: str,
    strategy: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: str = "cpu",
    seed: int = 42,
    smoke: bool = False,
    results_dir: Union[str, Path] = "results",
    data_dir: str = "data",
    structure_smiles: Optional[Dict[str, str]] = None,
    force_retune: bool = False,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], float]:
    """Tune baseline hyperparameters on validation set.

    Evaluation and selection use VAL ONLY. Never reads or touches TEST.
    Chosen configuration is saved to results/tuning/<model>_<strategy>.json.
    """
    tuning_file = get_tuning_file_path(model_name, strategy, results_dir=results_dir)
    if tuning_file.is_file() and not force_retune:
        with open(tuning_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("best_config", {}), float(data.get("best_val_macro_auprc", 0.0))

    candidates = (
        SMOKE_TUNING_CANDIDATES.get(model_name, [{}])
        if smoke
        else TUNING_CANDIDATES.get(model_name, [{}])
    )

    if model_name == "majority":
        best_cfg = {}
        best_auprc = 0.0
    else:
        best_cfg = candidates[0]
        best_auprc = -1.0
        val_y = val_df["label"].values.astype(int)

        for cfg in candidates:
            merged_cfg = dict(cfg)
            if extra_config:
                merged_cfg.update(extra_config)

            if model_name == "morgan_xgb":
                model = MorganXGBBaseline(
                    device=device,
                    seed=seed,
                    **merged_cfg,
                )
            elif model_name == "deepddi_style":
                model = DeepDDIStyleBaseline(
                    device=device,
                    seed=seed,
                    **merged_cfg,
                )
            elif model_name == "gnn_siamese":
                from src.train.trainer import SiameseGNNBaseline

                model = SiameseGNNBaseline(
                    device=device,
                    seed=seed,
                    **merged_cfg,
                )
            elif model_name == "gnn_coattn":
                from src.train.trainer import CoAttnGNNBaseline

                model = CoAttnGNNBaseline(
                    device=device,
                    seed=seed,
                    **merged_cfg,
                )
            else:
                raise ValueError(f"Unknown model for tuning: {model_name}")

            model.fit(
                train_df,
                val_df=val_df,
                structure_smiles=structure_smiles,
                data_dir=data_dir,
            )
            val_probs = model.predict_proba(
                val_df,
                structure_smiles=structure_smiles,
                data_dir=data_dir,
            )
            val_metrics = compute_metrics(val_y, val_probs)
            score = float(val_metrics.get("macro_auprc", 0.0))

            if score > best_auprc:
                best_auprc = score
                best_cfg = cfg

    # Save to disk
    tuning_file.parent.mkdir(parents=True, exist_ok=True)
    with open(tuning_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": model_name,
                "strategy": strategy,
                "seed": seed,
                "smoke": smoke,
                "best_config": best_cfg,
                "best_val_macro_auprc": best_auprc,
            },
            f,
            indent=2,
        )

    return best_cfg, best_auprc
