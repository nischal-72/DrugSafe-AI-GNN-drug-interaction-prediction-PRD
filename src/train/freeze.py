"""Frozen-checkpoint save/load shared by scripts/train_final.py, the predictor and tests (A4-lite)."""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data

from src.models.gnn.dataset import PairBatchCollate, PairGraphDataset
from src.train.trainer import (
    CoAttnGNNBaseline,
    SiameseGNNBaseline,
    compute_config_hash,
    get_git_commit,
)

WRAPPERS = {"gnn_siamese": SiameseGNNBaseline, "gnn_coattn": CoAttnGNNBaseline}
ABSENT_LOGIT = -1e9


def build_wrapper(model_name: str, model_config: Dict[str, Any], device: str = "cpu"):
    """Instantiate the same fit/predict wrapper the matrix runs use."""
    cfg = {**model_config, "device": device}
    return WRAPPERS[model_name](checkpoint_dir=None, **cfg)


def load_label_map(path: Union[str, Path]) -> pd.DataFrame:
    """Label map with reindexed `label` (0..85), original `label_id`, is_symmetric, template_text."""
    df = pd.read_csv(path)
    if "label" not in df.columns:
        df.insert(0, "label", df["label_id"] - 1)
    return df[["label", "label_id", "is_symmetric", "template_text"]]


def save_frozen(
    out_dir: Union[str, Path],
    model: nn.Module,
    model_name: str,
    model_config: Dict[str, Any],
    label_map: pd.DataFrame,
    train_classes: Iterable[int],
    temperature: float = 1.0,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write model.pt (state_dict), config.json and label_map.csv into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    label_map.to_csv(out / "label_map.csv", index=False)
    config = {
        "model_name": model_name,
        "model_config": model_config,
        "config_hash": compute_config_hash(model_config),
        "train_classes": sorted(int(c) for c in train_classes),
        "temperature": float(temperature),
        "git_commit": get_git_commit(),
        **(extra or {}),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return out


def load_frozen(ckpt_dir: Union[str, Path], device: str = "cpu") -> Tuple[nn.Module, Dict[str, Any]]:
    """Rebuild the pair model from config.json and load model.pt weights (eval mode)."""
    ckpt = Path(ckpt_dir)
    config = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    model = build_wrapper(config["model_name"], config["model_config"], device).model
    model.load_state_dict(torch.load(ckpt / "model.pt", map_location=device, weights_only=True))
    model.to(device).eval()
    return model, config


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    pairs_df: pd.DataFrame,
    graph_store: Dict[str, Data],
    train_classes: Iterable[int],
    batch_size: int = 512,
    device: str = "cpu",
) -> np.ndarray:
    """Raw (N, C) logits in stored pair order; classes absent from training set to ABSENT_LOGIT."""
    model.eval()
    loader = DataLoader(
        PairGraphDataset(pairs_df, graph_store=graph_store),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=PairBatchCollate(graph_store=graph_store),
    )
    absent = [c for c in range(model.num_classes) if c not in set(train_classes)]
    chunks = []
    for b in loader:
        logits = model.forward_pairs(
            b["unique_batch"].to(device), b["idx1"].to(device), b["idx2"].to(device)
        )
        if absent:
            logits[:, absent] = ABSENT_LOGIT
        chunks.append(logits.cpu().numpy())
    return np.vstack(chunks).astype(np.float64)
