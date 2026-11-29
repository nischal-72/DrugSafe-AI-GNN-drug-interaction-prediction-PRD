"""Slow scientific integrity test: Label-shuffle control (PRD 16.5: T-E5, T-E5g)."""

import numpy as np
import pytest

from src.data.splits import get_split
from src.eval.metrics import compute_metrics
from src.models.baselines.deepddi_style import DeepDDIStyleBaseline
from src.train.trainer import CoAttnGNNBaseline, SiameseGNNBaseline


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

    print(f"\n[DeepDDI Label-Shuffle Control] macro-AUROC: {macro_auroc:.4f} (target: 0.50 ± 0.05)")
    assert 0.45 <= macro_auroc <= 0.55, (
        f"DeepDDI label-shuffle macro-AUROC {macro_auroc:.4f} is outside [0.45, 0.55]; possible leakage!"
    )


@pytest.mark.slow
def test_t_e5g_label_shuffle_control_gnn_siamese():
    """T-E5g: Label-shuffle control for gnn_siamese on cold_drug_s3 seed 0 gives macro-AUROC within 0.5 +- 0.05."""
    train_df, val_df, test_df = get_split("cold_drug_s3", seed=0)

    # Subsample train and val for fast training
    rng = np.random.default_rng(42)
    n_train = 500
    n_val = 150

    train_sub = train_df.iloc[rng.permutation(len(train_df))[:n_train]].copy().reset_index(drop=True)
    val_sub = val_df.iloc[rng.permutation(len(val_df))[:n_val]].copy().reset_index(drop=True)

    # Shuffle labels
    train_sub["label"] = rng.permutation(train_sub["label"].values)
    val_sub["label"] = rng.permutation(val_sub["label"].values)

    model = SiameseGNNBaseline(
        hidden_dim=32,
        num_layers=2,
        dropout=0.1,
        lr=2e-3,
        batch_size=64,
        max_epochs=3,
        patience=2,
        seed=42,
    )
    model.fit(train_sub, val_df=val_sub)

    # Evaluate on full test_df to ensure sufficient support per scored class
    test_y = test_df["label"].values.astype(int)
    test_probs = model.predict_proba(test_df)

    metrics = compute_metrics(test_y, test_probs)
    macro_auroc = metrics["macro_auroc"]

    print(f"\n[GNN Siamese Label-Shuffle Control] macro-AUROC: {macro_auroc:.4f} (target: 0.50 ± 0.05)")
    assert 0.45 <= macro_auroc <= 0.55, (
        f"GNN label-shuffle macro-AUROC {macro_auroc:.4f} is outside [0.45, 0.55]; possible leakage!"
    )


@pytest.mark.slow
def test_t_e5g_label_shuffle_control_gnn_coattn():
    """T-E5g: Label-shuffle control for gnn_coattn on cold_drug_s3 seed 0 gives macro-AUROC in [0.45, 0.55]."""
    train_df, val_df, test_df = get_split("cold_drug_s3", seed=0)

    rng = np.random.default_rng(42)
    train_sub = train_df.iloc[rng.permutation(len(train_df))[:500]].copy().reset_index(drop=True)
    val_sub = val_df.iloc[rng.permutation(len(val_df))[:150]].copy().reset_index(drop=True)

    train_sub["label"] = rng.permutation(train_sub["label"].values)
    val_sub["label"] = rng.permutation(val_sub["label"].values)

    model = CoAttnGNNBaseline(
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.1,
        lr=2e-3,
        batch_size=64,
        max_epochs=3,
        patience=2,
        seed=42,
    )
    model.fit(train_sub, val_df=val_sub)

    test_y = test_df["label"].values.astype(int)
    test_probs = model.predict_proba(test_df)

    metrics = compute_metrics(test_y, test_probs)
    macro_auroc = metrics["macro_auroc"]

    print(f"\n[GNN CoAttn Label-Shuffle Control] macro-AUROC: {macro_auroc:.4f} (target: 0.50 ± 0.05)")
    assert 0.45 <= macro_auroc <= 0.55, (
        f"GNN CoAttn label-shuffle macro-AUROC {macro_auroc:.4f} is outside [0.45, 0.55]; possible leakage!"
    )
