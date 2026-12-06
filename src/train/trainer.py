"""GNN Trainer and Siamese Pair model execution pipeline (Milestone A3a)."""

import copy
import hashlib
import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data

from src.eval.metrics import compute_metrics
from src.models.baselines.features import (
    augment_symmetric_pairs,
    compute_morgan_fingerprints,
    get_structure_smiles_map,
)
from src.models.gnn.coattn import CoAttnPairGNN
from src.models.gnn.dataset import PairBatchCollate, PairGraphDataset, load_graph_store
from src.models.gnn.encoder import build_encoder
from src.models.gnn.siamese import NUM_CLASSES, SiamesePairGNN

logger = logging.getLogger(__name__)


def get_git_commit() -> str:
    """Retrieve current short git commit hash."""
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode("ascii")
            .strip()
        )
        return commit
    except Exception:
        return "unknown"


def compute_config_hash(config: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hash of configuration dictionary."""
    cfg_str = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(cfg_str.encode("utf-8")).hexdigest()


class GNNTrainer:
    """Trainer for SiamesePairGNN implementing AdamW, scheduler, early stopping, and checkpointing."""

    def __init__(
        self,
        model: SiamesePairGNN,
        config: Dict[str, Any],
        device: Union[str, torch.device] = "cpu",
        checkpoint_dir: Optional[Union[str, Path]] = "checkpoints",
        label_map: Optional[Dict[int, str]] = None,
    ):
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.label_map = label_map

        self.lr = float(config.get("lr", 1e-3))
        self.weight_decay = float(config.get("weight_decay", 1e-4))
        self.grad_clip = float(config.get("grad_clip", 1.0))
        self.batch_size = int(config.get("batch_size", 512))
        self.accum_steps = max(1, int(config.get("accum_steps", 1)))
        self.max_epochs = int(config.get("max_epochs", 60))
        self.patience = int(config.get("patience", 8))
        self.scheduler_type = str(config.get("scheduler", "reduce_on_plateau"))
        self.class_weight = str(config.get("class_weight", "sqrt_inv"))
        self.amp = bool(config.get("amp", False))

        self.model.to(self.device)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # Scheduler
        if self.scheduler_type == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, self.max_epochs),
                eta_min=self.lr * 0.01,
            )
        elif self.scheduler_type == "reduce_on_plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                factor=0.5,
                patience=3,
            )
        elif self.scheduler_type == "none":
            self.scheduler = None
        else:
            raise ValueError(f"Unknown scheduler type: '{self.scheduler_type}'")

        # AMP Scaler
        use_cuda = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp and use_cuda)

        self.training_curve: List[Dict[str, Any]] = []
        self.best_checkpoint_path: Optional[Path] = None

    def _compute_class_weights(self, y_train: np.ndarray, train_classes: List[int]) -> torch.Tensor:
        """Compute class weights for cross-entropy loss."""
        weights = torch.ones(self.model.num_classes, dtype=torch.float32)
        if self.class_weight == "sqrt_inv":
            counts = np.bincount(y_train, minlength=self.model.num_classes)
            for c in train_classes:
                weights[c] = float(1.0 / np.sqrt(max(1, counts[c])))
        return weights.to(self.device)

    def _forward_batch_loss(
        self,
        unique_b: Any,
        idx1: torch.Tensor,
        idx2: torch.Tensor,
        labels: torch.Tensor,
        loss_fn: nn.Module,
        fp1: Optional[torch.Tensor] = None,
        fp2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute loss for a batch (used inside autocast)."""
        kwargs: Dict[str, Any] = {}
        if fp1 is not None and fp2 is not None:
            kwargs["fp1"] = fp1
            kwargs["fp2"] = fp2
        logits = self.model.forward_pairs(unique_b, idx1, idx2, **kwargs)
        return loss_fn(logits, labels)

    def _backward_chunk(
        self,
        unique_b: Any,
        idx1: torch.Tensor,
        idx2: torch.Tensor,
        labels: torch.Tensor,
        loss_fn: nn.Module,
        scale: float,
        fp1: Optional[torch.Tensor] = None,
        fp2: Optional[torch.Tensor] = None,
    ) -> float:
        """Run forward + scaled backward for one chunk and return unscaled loss item."""
        use_cuda = self.device.type == "cuda"
        with torch.amp.autocast(device_type=self.device.type, enabled=self.amp and use_cuda):
            loss = self._forward_batch_loss(unique_b, idx1, idx2, labels, loss_fn, fp1=fp1, fp2=fp2)
            scaled_loss = loss * scale

        if self.amp and use_cuda:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        return float(loss.item())

    def _run_batch_with_oom_retry(
        self,
        batch_data: Dict[str, Any],
        loss_fn: nn.Module,
        accum_denom: int,
    ) -> float:
        """Run backward on a batch, retrying once split into halves on CUDA OOM."""
        unique_b = batch_data["unique_batch"].to(self.device)
        idx1 = batch_data["idx1"].to(self.device)
        idx2 = batch_data["idx2"].to(self.device)
        labels = batch_data["labels"].to(self.device)
        fp1 = batch_data["fp1"].to(self.device) if "fp1" in batch_data else None
        fp2 = batch_data["fp2"].to(self.device) if "fp2" in batch_data else None
        b_size = int(batch_data["batch_size"])

        try:
            return self._backward_chunk(
                unique_b, idx1, idx2, labels, loss_fn, 1.0 / accum_denom, fp1=fp1, fp2=fp2
            )
        except torch.cuda.OutOfMemoryError:
            if b_size <= 1:
                raise
            logger.warning(
                "CUDA OutOfMemoryError on batch of size %d; retrying split into halves.",
                b_size,
            )
            self.optimizer.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            mid = b_size // 2
            w1 = mid / b_size
            w2 = (b_size - mid) / b_size
            loss1 = self._backward_chunk(
                unique_b,
                idx1[:mid],
                idx2[:mid],
                labels[:mid],
                loss_fn,
                w1 / accum_denom,
                fp1=fp1[:mid] if fp1 is not None else None,
                fp2=fp2[:mid] if fp2 is not None else None,
            )
            loss2 = self._backward_chunk(
                unique_b,
                idx1[mid:],
                idx2[mid:],
                labels[mid:],
                loss_fn,
                w2 / accum_denom,
                fp1=fp1[mid:] if fp1 is not None else None,
                fp2=fp2[mid:] if fp2 is not None else None,
            )
            return loss1 * w1 + loss2 * w2

    def _optimizer_step(self) -> None:
        """Clip gradients and step optimizer/scaler."""
        use_cuda = self.device.type == "cuda"
        if self.amp and use_cuda:
            self.scaler.unscale_(self.optimizer)
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
            self.optimizer.step()
        self.optimizer.zero_grad()

    def train_epoch(self, train_loader: DataLoader, loss_fn: nn.Module) -> float:
        """Run single training epoch with optional gradient accumulation and OOM retry."""
        self.model.train()
        total_loss = 0.0
        n_samples = 0
        self.optimizer.zero_grad()
        n_batches = len(train_loader)

        for step_idx, batch_data in enumerate(train_loader):
            b_size = int(batch_data["batch_size"])
            loss_val = self._run_batch_with_oom_retry(batch_data, loss_fn, self.accum_steps)
            total_loss += loss_val * b_size
            n_samples += b_size

            if (step_idx + 1) % self.accum_steps == 0 or (step_idx + 1) == n_batches:
                self._optimizer_step()

        return total_loss / max(1, n_samples)

    @torch.no_grad()
    def evaluate(
        self,
        val_loader: DataLoader,
        loss_fn: nn.Module,
        val_y: np.ndarray,
        train_classes: List[int],
    ) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluate model on validation loader and return (val_loss, val_macro_auprc, metrics)."""
        self.model.eval()
        total_loss = 0.0
        n_samples = 0
        proba_chunks: List[np.ndarray] = []
        absent_classes = [c for c in range(self.model.num_classes) if c not in train_classes]

        for batch_data in val_loader:
            unique_b = batch_data["unique_batch"].to(self.device)
            idx1 = batch_data["idx1"].to(self.device)
            idx2 = batch_data["idx2"].to(self.device)
            labels = batch_data["labels"].to(self.device)
            fp1 = batch_data["fp1"].to(self.device) if "fp1" in batch_data else None
            fp2 = batch_data["fp2"].to(self.device) if "fp2" in batch_data else None
            b_size = batch_data["batch_size"]

            kwargs: Dict[str, Any] = {}
            if fp1 is not None and fp2 is not None:
                kwargs["fp1"] = fp1
                kwargs["fp2"] = fp2

            logits = self.model.forward_pairs(unique_b, idx1, idx2, **kwargs)
            loss = loss_fn(logits, labels)

            total_loss += loss.item() * b_size
            n_samples += b_size

            if absent_classes:
                logits[:, absent_classes] = -1e9

            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            proba_chunks.append(probs)

        val_loss = total_loss / max(1, n_samples)
        proba = np.vstack(proba_chunks)
        if absent_classes:
            proba[:, absent_classes] = 0.0
        row_sums = proba.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        proba = (proba / row_sums).astype(np.float32)

        metrics = compute_metrics(val_y, proba)
        val_macro_auprc = float(metrics.get("macro_auprc", 0.0))
        return val_loss, val_macro_auprc, metrics

    def save_checkpoint(
        self,
        epoch: int,
        best_val_macro_auprc: float,
        val_loss: float,
        checkpoint_name: str = "best_checkpoint.pt",
    ) -> Path:
        """Save training checkpoint storing model weights, optimizer, config, config_hash, git commit, and label map."""
        if self.checkpoint_dir is None:
            self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = self.checkpoint_dir / checkpoint_name

        ckpt = {
            "epoch": epoch,
            "model_state_dict": copy.deepcopy(self.model.state_dict()),
            "optimizer_state_dict": copy.deepcopy(self.optimizer.state_dict()),
            "best_val_macro_auprc": best_val_macro_auprc,
            "val_loss": val_loss,
            "config": self.config,
            "config_hash": compute_config_hash(self.config),
            "git_commit": get_git_commit(),
            "label_map": self.label_map,
        }
        torch.save(ckpt, ckpt_path)
        logger.info("Saved best checkpoint to %s", ckpt_path)
        return ckpt_path

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        graph_store: Optional[Dict[str, Data]] = None,
        checkpoint_name: str = "gnn_siamese_best.pt",
        fp_store: Optional[Dict[str, np.ndarray]] = None,
    ) -> "GNNTrainer":
        """Run full training loop with validation early stopping and checkpointing."""
        if graph_store is None:
            graph_store = load_graph_store()

        # 1. Augment symmetric training rows only
        aug_train = augment_symmetric_pairs(train_df)
        y_train = aug_train["label"].values.astype(int)
        train_classes = sorted(list(set(y_train)))

        # 2. DataLoaders
        train_dataset = PairGraphDataset(aug_train, graph_store=graph_store)
        collate_fn = PairBatchCollate(graph_store=graph_store, fp_store=fp_store)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
        )

        val_loader: Optional[DataLoader] = None
        val_y: Optional[np.ndarray] = None
        if val_df is not None and len(val_df) > 0:
            val_dataset = PairGraphDataset(val_df, graph_store=graph_store)
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
            )
            val_y = val_df["label"].values.astype(int)

        # 3. Loss function with optional sqrt_inv class weights
        weights = self._compute_class_weights(y_train, train_classes)
        loss_fn = nn.CrossEntropyLoss(weight=weights)

        # 4. Training loop
        best_val_metric = -1.0
        best_state: Optional[Dict[str, Any]] = None
        patience_counter = 0

        self.training_curve = []

        for epoch in range(1, self.max_epochs + 1):
            stop = False
            train_loss = self.train_epoch(train_loader, loss_fn)

            val_loss = 0.0
            val_macro_auprc = 0.0

            if val_loader is not None and val_y is not None:
                val_loss, val_macro_auprc, _ = self.evaluate(
                    val_loader, loss_fn, val_y, train_classes
                )

                if self.scheduler is not None:
                    if self.scheduler_type == "reduce_on_plateau":
                        self.scheduler.step(val_macro_auprc)
                    elif self.scheduler_type == "cosine":
                        self.scheduler.step()

                if val_macro_auprc > best_val_metric:
                    best_val_metric = val_macro_auprc
                    best_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                    self.best_checkpoint_path = self.save_checkpoint(
                        epoch=epoch,
                        best_val_macro_auprc=best_val_metric,
                        val_loss=val_loss,
                        checkpoint_name=checkpoint_name,
                    )
                else:
                    patience_counter += 1
                    stop = patience_counter >= self.patience
            else:
                best_state = copy.deepcopy(self.model.state_dict())

            current_lr = float(self.optimizer.param_groups[0]["lr"])
            self.training_curve.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4) if val_loader else None,
                "val_macro_auprc": round(val_macro_auprc, 4) if val_loader else None,
                "lr": current_lr,
            })

            logger.info(
                "Epoch %d/%d: train_loss=%.4f, val_loss=%.4f, val_macro_auprc=%.4f, lr=%.6f",
                epoch,
                self.max_epochs,
                train_loss,
                val_loss,
                val_macro_auprc,
                current_lr,
            )
            if stop:  # after the curve append, so the stopping epoch is recorded
                logger.info("Early stopping triggered at epoch %d", epoch)
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self


class _BaseGNNBaseline:
    """Shared wrapper exposing fit / predict_proba for Siamese and Co-Attention GNNs."""

    default_pair_mode: str = "siamese"

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
        batch_norm: bool = True,
        residual: bool = True,
        readout: str = "mean_max",
        fusion_hidden_dim: Optional[int] = None,
        fusion_layers: int = 2,
        fusion_dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        scheduler: str = "reduce_on_plateau",
        grad_clip: float = 1.0,
        batch_size: int = 512,
        accum_steps: int = 1,
        max_epochs: int = 60,
        patience: int = 8,
        class_weight: str = "sqrt_inv",
        amp: bool = False,
        device: str = "cpu",
        seed: int = 42,
        num_classes: int = NUM_CLASSES,
        node_dim: int = 45,
        edge_dim: int = 13,
        encoder: str = "gine",
        use_edge_features: bool = True,
        pair_mode: Optional[str] = None,
        use_fingerprint: bool = False,
        num_heads: int = 4,
        attn_dropout: float = 0.1,
        checkpoint_dir: Optional[Union[str, Path]] = "checkpoints",
        **kwargs: Any,
    ):
        resolved_pair_mode = pair_mode or self.default_pair_mode
        self.config = {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "batch_norm": batch_norm,
            "residual": residual,
            "readout": readout,
            "fusion_hidden_dim": fusion_hidden_dim,
            "fusion_layers": fusion_layers,
            "fusion_dropout": fusion_dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "scheduler": scheduler,
            "grad_clip": grad_clip,
            "batch_size": batch_size,
            "accum_steps": accum_steps,
            "max_epochs": max_epochs,
            "patience": patience,
            "class_weight": class_weight,
            "amp": amp,
            "device": device,
            "seed": seed,
            "num_classes": num_classes,
            "node_dim": node_dim,
            "edge_dim": edge_dim,
            "encoder": encoder,
            "use_edge_features": use_edge_features,
            "pair_mode": resolved_pair_mode,
            "use_fingerprint": use_fingerprint,
            "num_heads": num_heads,
            "attn_dropout": attn_dropout,
        }
        self.device = device
        self.seed = seed
        self.num_classes = num_classes
        self.checkpoint_dir = checkpoint_dir
        self.use_fingerprint = use_fingerprint

        self.encoder = build_encoder(
            encoder_type=encoder,
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_norm=batch_norm,
            residual=residual,
            readout=readout,
            use_edge_features=use_edge_features,
        )
        self.model = self._build_pair_model(resolved_pair_mode)
        self.trainer: Optional[GNNTrainer] = None
        self.train_classes_: List[int] = []
        self.training_curve_: List[Dict[str, Any]] = []
        self._fp_store: Optional[Dict[str, np.ndarray]] = None

    def _build_pair_model(self, pair_mode: str) -> nn.Module:
        raise NotImplementedError

    def _ensure_fp_store(
        self,
        structure_smiles: Optional[Dict[str, str]],
        data_dir: str,
    ) -> Optional[Dict[str, np.ndarray]]:
        if not self.use_fingerprint:
            return None
        if self._fp_store is None:
            smap = structure_smiles or get_structure_smiles_map(data_dir)
            raw_fps = compute_morgan_fingerprints(smap, n_bits=2048, radius=2)
            self._fp_store = {sid: arr for sid, (_, arr) in raw_fps.items()}
        return self._fp_store

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        graph_store: Optional[Dict[str, Data]] = None,
        data_dir: str = "data",
        checkpoint_name: str = "gnn_best.pt",
        structure_smiles: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> "_BaseGNNBaseline":
        """Fit GNN model on training pairs using validation split for early stopping."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        if graph_store is None:
            needed_ids = set(train_df["structure1_id"]).union(set(train_df["structure2_id"]))
            if val_df is not None:
                needed_ids = needed_ids.union(set(val_df["structure1_id"])).union(
                    set(val_df["structure2_id"])
                )
            graph_store = load_graph_store(
                graphs_dir=Path(data_dir) / "graphs", structure_ids=needed_ids
            )

        fp_store = self._ensure_fp_store(structure_smiles, data_dir)
        self.train_classes_ = sorted(list(set(train_df["label"].values.astype(int))))

        self.trainer = GNNTrainer(
            model=self.model,
            config=self.config,
            device=self.device,
            checkpoint_dir=self.checkpoint_dir,
        )

        self.trainer.fit(
            train_df=train_df,
            val_df=val_df,
            graph_store=graph_store,
            checkpoint_name=checkpoint_name,
            fp_store=fp_store,
        )

        self.training_curve_ = self.trainer.training_curve
        return self

    def predict_proba(
        self,
        df: pd.DataFrame,
        graph_store: Optional[Dict[str, Data]] = None,
        data_dir: str = "data",
        structure_smiles: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict class probabilities of shape (N, 86) for test DataFrame."""
        if graph_store is None:
            needed_ids = set(df["structure1_id"]).union(set(df["structure2_id"]))
            graph_store = load_graph_store(
                graphs_dir=Path(data_dir) / "graphs", structure_ids=needed_ids
            )

        fp_store = self._ensure_fp_store(structure_smiles, data_dir)
        absent_classes = [c for c in range(self.num_classes) if c not in self.train_classes_]
        return self.model.predict_proba(
            pairs_df=df,
            graph_store=graph_store,
            batch_size=self.config["batch_size"],
            device=self.device,
            absent_classes=absent_classes,
            fp_store=fp_store,
        )


class SiameseGNNBaseline(_BaseGNNBaseline):
    """Wrapper exposing standard fit / predict_proba interface for Siamese GNN."""

    default_pair_mode = "siamese"

    def _build_pair_model(self, pair_mode: str) -> nn.Module:
        return SiamesePairGNN(
            encoder=self.encoder,
            fusion_hidden_dim=self.config["fusion_hidden_dim"],
            fusion_layers=self.config["fusion_layers"],
            fusion_dropout=self.config["fusion_dropout"],
            batch_norm=self.config["batch_norm"],
            num_classes=self.num_classes,
            pair_mode=pair_mode,
            use_fingerprint=self.use_fingerprint,
        )


class CoAttnGNNBaseline(_BaseGNNBaseline):
    """Wrapper exposing standard fit / predict_proba interface for Co-Attention GNN."""

    default_pair_mode = "coattn"

    def _build_pair_model(self, pair_mode: str) -> nn.Module:
        return CoAttnPairGNN(
            encoder=self.encoder,
            num_heads=self.config["num_heads"],
            attn_dropout=self.config["attn_dropout"],
            fusion_hidden_dim=self.config["fusion_hidden_dim"],
            fusion_layers=self.config["fusion_layers"],
            fusion_dropout=self.config["fusion_dropout"],
            batch_norm=self.config["batch_norm"],
            num_classes=self.num_classes,
            pair_mode=pair_mode,
            use_fingerprint=self.use_fingerprint,
        )

