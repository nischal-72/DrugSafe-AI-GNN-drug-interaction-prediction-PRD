"""Morgan Fingerprint + XGBoost baseline (FR-A5b)."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.eval.metrics import NUM_CLASSES
from src.models.baselines.features import (
    augment_symmetric_pairs,
    build_pair_morgan_features,
    compute_morgan_fingerprints,
    get_structure_smiles_map,
)

logger = logging.getLogger(__name__)


class MorganXGBBaseline:
    """XGBoost baseline using order-aware concatenated Morgan fingerprints."""

    def __init__(
        self,
        n_bits: int = 2048,
        radius: int = 2,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        n_estimators: int = 100,
        subsample: float = 0.8,
        colsample_bytree: float = 0.5,
        class_weight: str = "sqrt_inv",
        device: str = "cpu",
        seed: int = 42,
        early_stopping_rounds: int = 10,
        num_classes: int = NUM_CLASSES,
    ):
        self.n_bits = n_bits
        self.radius = radius
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.class_weight = class_weight
        self.device = device
        self.seed = seed
        self.early_stopping_rounds = early_stopping_rounds
        self.num_classes = num_classes

        self.clf: Optional[XGBClassifier] = None
        self.train_classes_: List[int] = []
        self.label_to_mapped_: Dict[int, int] = {}
        self.mapped_to_label_: Dict[int, int] = {}
        self.fps_: Optional[Dict[str, Tuple[Any, np.ndarray]]] = None

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        structure_smiles: Optional[Dict[str, str]] = None,
        data_dir: str = "data",
    ) -> "MorganXGBBaseline":
        """Fit XGBoost model on order-aware training pair features.

        Training rows of symmetric classes are augmented with swapped copies (drug2, drug1).
        Validation set is used strictly for early stopping and metric evaluation on stored order.
        """
        if structure_smiles is None:
            structure_smiles = get_structure_smiles_map(data_dir=data_dir)

        # Compute & cache fingerprints
        self.fps_ = compute_morgan_fingerprints(
            structure_smiles, n_bits=self.n_bits, radius=self.radius
        )

        # Augmented train for symmetric classes
        aug_train = augment_symmetric_pairs(train_df)
        y_train = aug_train["label"].values.astype(int)

        self.train_classes_ = sorted(list(set(y_train)))
        self.label_to_mapped_ = {c: i for i, c in enumerate(self.train_classes_)}
        self.mapped_to_label_ = {i: c for i, c in enumerate(self.train_classes_)}
        y_train_mapped = np.array([self.label_to_mapped_[y] for y in y_train])

        # Feature matrix (scipy sparse CSR)
        X_train = build_pair_morgan_features(aug_train, self.fps_, n_bits=self.n_bits)

        # Sample weights
        sample_weight: Optional[np.ndarray] = None
        if self.class_weight == "sqrt_inv":
            counts = np.bincount(y_train, minlength=self.num_classes)
            class_weights = np.zeros(self.num_classes, dtype=np.float32)
            for c in self.train_classes_:
                class_weights[c] = 1.0 / np.sqrt(max(1, counts[c]))
            sample_weight = np.array([class_weights[y] for y in y_train], dtype=np.float32)

        # Prepare validation set for early stopping if available
        eval_set = None
        if val_df is not None and len(val_df) > 0:
            val_mask = val_df["label"].isin(self.train_classes_)
            if val_mask.any():
                val_sub = val_df[val_mask].copy()
                X_val = build_pair_morgan_features(val_sub, self.fps_, n_bits=self.n_bits)
                y_val_mapped = np.array(
                    [self.label_to_mapped_[y] for y in val_sub["label"].values.astype(int)]
                )
                eval_set = [(X_val, y_val_mapped)]

        k_classes = len(self.train_classes_)
        # XGBoost configuration
        self.clf = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            objective="multi:softprob",
            num_class=k_classes,
            tree_method="hist",
            device=self.device,
            random_state=self.seed,
            early_stopping_rounds=self.early_stopping_rounds if eval_set is not None else None,
            eval_metric="mlogloss",
        )

        self.clf.fit(
            X_train,
            y_train_mapped,
            sample_weight=sample_weight,
            eval_set=eval_set,
            verbose=False,
        )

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

        if self.clf is None:
            raise RuntimeError("MorganXGBBaseline is not fitted.")

        if self.fps_ is None:
            if structure_smiles is None:
                structure_smiles = get_structure_smiles_map(data_dir=data_dir)
            self.fps_ = compute_morgan_fingerprints(
                structure_smiles, n_bits=self.n_bits, radius=self.radius
            )

        X = build_pair_morgan_features(df, self.fps_, n_bits=self.n_bits)
        proba_mapped = self.clf.predict_proba(X)

        proba_full = np.zeros((n_samples, self.num_classes), dtype=np.float32)
        for mapped_idx, orig_cls in self.mapped_to_label_.items():
            proba_full[:, orig_cls] = proba_mapped[:, mapped_idx]

        # Guarantee rows sum to 1
        row_sums = proba_full.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        proba_full = proba_full / row_sums

        return proba_full
