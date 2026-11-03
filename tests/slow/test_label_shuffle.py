"""Slow scientific integrity test: Label-shuffle control (PRD 16.5: T-E5)."""

import numpy as np
import pytest

from src.data.splits import get_split
from src.eval.metrics import compute_metrics
from src.models.baselines.deepddi_style import DeepDDIStyleBaseline


@pytest.mark.slow
def test_t_e5_label_shuffle_control_macro_auroc_near_chance():
    """T-E5: Training on shuffled labels on S3 seed 0 gives macro-AUROC within 0.5 +- 0.05.

    Anything significantly higher indicates leakage and fails the scientific build gate.
    """
    train_df, val_df, test_df = get_split("cold_drug_s3", seed=0)

    # Subsample for speed
    rng = np.random.default_rng(42)
    n_train = 600
    n_val = 150
    n_test = 200

    train_sub = train_df.iloc[rng.permutation(len(train_df))[:n_train]].copy().reset_index(drop=True)
    val_sub = val_df.iloc[rng.permutation(len(val_df))[:n_val]].copy().reset_index(drop=True)
    test_sub = test_df.iloc[rng.permutation(len(test_df))[:n_test]].copy().reset_index(drop=True)

    # Shuffle labels in train and val to break any genuine chemical relationship
    train_sub["label"] = rng.permutation(train_sub["label"].values)
    val_sub["label"] = rng.permutation(val_sub["label"].values)

    # Train DeepDDI-style baseline
    model = DeepDDIStyleBaseline(
        pca_dims=20,
        hidden_dim=64,
        dropout=0.1,
        lr=1e-3,
        max_epochs=6,
        patience=2,
        seed=42,
    )
    model.fit(train_sub, val_df=val_sub)

    test_y = test_sub["label"].values.astype(int)
    test_probs = model.predict_proba(test_sub)

    metrics = compute_metrics(test_y, test_probs)
    macro_auroc = metrics["macro_auroc"]

    print(f"\n[Label-Shuffle Control] macro-AUROC: {macro_auroc:.4f} (target: 0.50 ± 0.05)")
    assert 0.45 <= macro_auroc <= 0.55, (
        f"Label-shuffle macro-AUROC {macro_auroc:.4f} is outside [0.45, 0.55]; possible leakage!"
    )

