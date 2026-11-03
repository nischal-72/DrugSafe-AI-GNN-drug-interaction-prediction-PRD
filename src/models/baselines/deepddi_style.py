"""DeepDDI-style baseline: structural similarity profile + PCA + PyTorch MLP (FR-A5c)."""

import copy
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.eval.metrics import NUM_CLASSES
from src.models.baselines.features import (
    DeepDDIPreprocessor,
    augment_symmetric_pairs,
    compute_morgan_fingerprints,
    get_structure_smiles_map,
)

logger = logging.getLogger(__name__)


class DeepDDIMLP(nn.Module):
    """PyTorch MLP with BatchNorm and Dropout for DeepDDI pair features."""

    def __init__(
        self,
        in_dim: int = 100,
        hidden_dim: int = 256,
        out_dim: int = NUM_CLASSES,
        dropout: float = 0.2,
    ):
        super().__init__()
        mid_dim = max(16, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.BatchNorm1d(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, mid_dim),
            nn.BatchNorm1d(mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepDDIStyleBaseline:
    """DeepDDI-style baseline using Tanimoto reference similarity, PCA, and PyTorch MLP."""

    def __init__(
        self,
        pca_dims: int = 50,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        max_epochs: int = 40,
        patience: int = 5,
        class_weight: str = "sqrt_inv",
        device: str = "cpu",
        seed: int = 42,
        num_classes: int = NUM_CLASSES,
    ):
        self.pca_dims = pca_dims
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.class_weight = class_weight
        self.device = device
        self.seed = seed
        self.num_classes = num_classes

        self.preprocessor: Optional[DeepDDIPreprocessor] = None
        self.model: Optional[DeepDDIMLP] = None
        self.train_classes_: List[int] = []
        self.fps_: Optional[Dict[str, Tuple[Any, np.ndarray]]] = None

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        structure_smiles: Optional[Dict[str, str]] = None,
        data_dir: str = "data",
    ) -> "DeepDDIStyleBaseline":
        """Fit reference set, PCA, and PyTorch MLP on train pairs.

        Anything fitted on data (reference set, PCA, class weights) is fitted on TRAIN only.
        Selection uses VAL only.
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        if structure_smiles is None:
            structure_smiles = get_structure_smiles_map(data_dir=data_dir)

        self.fps_ = compute_morgan_fingerprints(
            structure_smiles, n_bits=2048, radius=2
        )

        # 1. Fit preprocessor strictly on raw train pairs (reference set from train only)
        self.preprocessor = DeepDDIPreprocessor(n_components=self.pca_dims, seed=self.seed)
        self.preprocessor.fit(train_df, self.fps_)

        # 2. Augmented train for symmetric classes
        aug_train = augment_symmetric_pairs(train_df)
        y_train = aug_train["label"].values.astype(int)
        self.train_classes_ = sorted(list(set(y_train)))

        X_train_np = self.preprocessor.transform_pairs(aug_train, self.fps_)

        # Class weights
        weights = torch.ones(self.num_classes, dtype=torch.float32)
        if self.class_weight == "sqrt_inv":
            counts = np.bincount(y_train, minlength=self.num_classes)
            for c in self.train_classes_:
                weights[c] = float(1.0 / np.sqrt(max(1, counts[c])))

        weights = weights.to(self.device)
        loss_fn = nn.CrossEntropyLoss(weight=weights)

        # Datasets & Loaders
        train_dataset = TensorDataset(
            torch.tensor(X_train_np, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
        )

        has_val = val_df is not None and len(val_df) > 0
        val_loader = None
        if has_val:
            X_val_np = self.preprocessor.transform_pairs(val_df, self.fps_)
            y_val = val_df["label"].values.astype(int)
            val_dataset = TensorDataset(
                torch.tensor(X_val_np, dtype=torch.float32),
                torch.tensor(y_val, dtype=torch.long),
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
            )

        # Model setup
        in_dim = 2 * self.pca_dims
        self.model = DeepDDIMLP(
            in_dim=in_dim,
            hidden_dim=self.hidden_dim,
            out_dim=self.num_classes,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # Training loop with early stopping on validation loss
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(self.max_epochs):
            self.model.train()
            train_loss = 0.0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = loss_fn(logits, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(batch_y)

            train_loss /= len(train_dataset)

            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for batch_x, batch_y in val_loader:
                        batch_x = batch_x.to(self.device)
                        batch_y = batch_y.to(self.device)
                        logits = self.model(batch_x)
                        loss = loss_fn(logits, batch_y)
                        val_loss += loss.item() * len(batch_y)
                val_loss /= len(val_dataset)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        break
            else:
                best_state = copy.deepcopy(self.model.state_dict())

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self

    def predict_proba(
        self,
        df: pd.DataFrame,
        structure_smiles: Optional[Dict[str, str]] = None,
        data_dir: str = "data",
    ) -> np.ndarray:
        """Predict class probabilities for pair DataFrame.

        Always returns an (N, 86) matrix, with exactly 0 for classes absent from train.
        Rows sum to 1.
        """
        n_samples = len(df)
        if n_samples == 0:
            return np.zeros((0, self.num_classes), dtype=np.float32)

        if self.model is None or self.preprocessor is None:
            raise RuntimeError("DeepDDIStyleBaseline is not fitted.")

        if self.fps_ is None:
            if structure_smiles is None:
                structure_smiles = get_structure_smiles_map(data_dir=data_dir)
            self.fps_ = compute_morgan_fingerprints(
                structure_smiles, n_bits=2048, radius=2
            )

        X_np = self.preprocessor.transform_pairs(df, self.fps_)
        self.model.eval()

        # Batch evaluation
        proba_list = []
        eval_batch_size = max(512, self.batch_size)
        absent_classes = [c for c in range(self.num_classes) if c not in self.train_classes_]

        with torch.no_grad():
            for i in range(0, n_samples, eval_batch_size):
                batch_x = torch.tensor(
                    X_np[i : i + eval_batch_size], dtype=torch.float32, device=self.device
                )
                logits = self.model(batch_x)
                # Mask out absent classes with large negative value before softmax
                if absent_classes:
                    logits[:, absent_classes] = -1e9
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                proba_list.append(probs)

        proba = np.vstack(proba_list)
        # Ensure exact 0 for absent classes and exact row sums of 1
        if absent_classes:
            proba[:, absent_classes] = 0.0
        row_sums = proba.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        proba = (proba / row_sums).astype(np.float32)

        return proba
