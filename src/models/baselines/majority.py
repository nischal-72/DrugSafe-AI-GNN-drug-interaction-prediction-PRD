"""Majority class prior baseline (FR-A5a)."""

from typing import Any, List

import numpy as np
import pandas as pd

from src.eval.metrics import NUM_CLASSES
from src.models.baselines.features import augment_symmetric_pairs


class MajorityBaseline:
    """Majority baseline that predicts training class empirical priors."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        self.num_classes = num_classes
        self.priors: np.ndarray = np.zeros(num_classes, dtype=np.float32)
        self.train_classes: List[int] = []

    def fit(self, train_df: pd.DataFrame) -> "MajorityBaseline":
        """Compute empirical class priors on train pairs (with symmetric swap augmentation)."""
        aug_train = augment_symmetric_pairs(train_df)
        labels = aug_train["label"].values.astype(int)

        self.priors = np.zeros(self.num_classes, dtype=np.float32)
        if len(labels) > 0:
            counts = np.bincount(labels, minlength=self.num_classes)
            self.train_classes = sorted([c for c in range(self.num_classes) if counts[c] > 0])
            self.priors = (counts / len(labels)).astype(np.float32)

        return self

    def predict_proba(self, df: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        """Return (N, 86) probability matrix with empirical priors for each row."""
        n_samples = len(df)
        if n_samples == 0:
            return np.zeros((0, self.num_classes), dtype=np.float32)
        return np.tile(self.priors, (n_samples, 1)).astype(np.float32)
