"""Unit tests for evaluation metrics (PRD 16.5: T-E1, T-E2, T-E4)."""

import logging

import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.eval.metrics import NUM_CLASSES, compute_metrics


@pytest.mark.unit
def test_t_e1_metrics_match_sklearn_toy_cases():
    """T-E1: Metric functions match scikit-learn on toy cases.

    - Perfect predictions give AUROC 1 and macro-F1 1.
    - Constant scores give AUPRC equal to prevalence and AUROC 0.5.
    """
    n_samples = 60
    # Balanced 3-class ground truth
    y_true = np.array([0] * 20 + [1] * 20 + [2] * 20)

    # 1. Perfect predictions
    proba_perfect = np.zeros((n_samples, NUM_CLASSES), dtype=np.float64)
    for i, y in enumerate(y_true):
        proba_perfect[i, y] = 1.0

    res_perf = compute_metrics(y_true, proba_perfect)
    assert res_perf["accuracy"] == 1.0
    assert res_perf["top3_accuracy"] == 1.0
    assert res_perf["macro_f1"] == 1.0
    assert res_perf["macro_auroc"] == 1.0
    assert res_perf["macro_auprc"] == 1.0
    assert res_perf["n_classes_scored"] == 3

    # Direct sklearn match
    preds_perf = np.argmax(proba_perfect, axis=1)
    sk_f1 = f1_score(y_true, preds_perf, labels=[0, 1, 2], average="macro")
    assert np.isclose(res_perf["macro_f1"], sk_f1)

    # 2. Constant / uniform scores
    proba_const = np.full((n_samples, NUM_CLASSES), 1.0 / NUM_CLASSES, dtype=np.float64)
    res_const = compute_metrics(y_true, proba_const)

    # Constant predictions give AUROC 0.5
    assert np.isclose(res_const["macro_auroc"], 0.5, atol=1e-5)

    # In constant predictions, AUPRC equals class prevalence (20/60 = 1/3)
    expected_prevalence = 20.0 / 60.0
    for row in res_const["per_class_table"]:
        if row["class"] in [0, 1, 2]:
            assert np.isclose(row["auprc"], expected_prevalence, atol=1e-4)
            assert np.isclose(row["auroc"], 0.5, atol=1e-5)


@pytest.mark.unit
def test_t_e2_absent_classes_skipped_without_nan(caplog):
    """T-E2: Classes absent from test split are skipped with logged warning; no NaN in aggregates."""
    # Test set contains only classes 2 and 5 out of 86
    y_true = np.array([2] * 10 + [5] * 15)
    n_samples = len(y_true)

    proba = np.random.default_rng(42).dirichlet(np.ones(NUM_CLASSES), size=n_samples)

    with caplog.at_level(logging.WARNING):
        metrics = compute_metrics(y_true, proba)

    # Check warning was logged for absent classes
    assert any("absent from test split" in record.message for record in caplog.records)

    # Scored classes should only be classes 2 and 5
    assert metrics["n_classes_scored"] == 2

    # Aggregate metrics must NOT be NaN
    for k in ["accuracy", "top3_accuracy", "macro_f1", "macro_auroc", "macro_auprc", "micro_auroc", "micro_auprc"]:
        val = metrics[k]
        assert not np.isnan(val), f"Metric {k} is NaN"
        assert not np.isinf(val), f"Metric {k} is Inf"

    # Directional / symmetric breakdowns must not contain NaN
    for group in ["directional_metrics", "symmetric_metrics"]:
        for metric_name, val in metrics[group].items():
            assert not np.isnan(val), f"{group}[{metric_name}] is NaN"


@pytest.mark.unit
def test_t_e4_bootstrap_cis_seeded_and_contain_point_estimate():
    """T-E4: Bootstrap CIs are seeded and contain the point estimate."""
    rng = np.random.default_rng(123)
    n_samples = 100
    y_true = rng.integers(0, 5, size=n_samples)
    proba = rng.dirichlet(np.ones(NUM_CLASSES), size=n_samples)

    # Compute with seed 42
    res_a = compute_metrics(y_true, proba, bootstrap_ci=True, n_bootstrap=100, seed=42)
    ci_a = res_a.get("bootstrap_ci")
    assert ci_a is not None

    # Compute again with seed 42 -> must be identical
    res_b = compute_metrics(y_true, proba, bootstrap_ci=True, n_bootstrap=100, seed=42)
    ci_b = res_b.get("bootstrap_ci")
    assert ci_a == ci_b

    # Verify each CI contains the point estimate
    for key, point_key in [
        ("accuracy_ci", "accuracy"),
        ("top3_accuracy_ci", "top3_accuracy"),
        ("macro_f1_ci", "macro_f1"),
        ("macro_auroc_ci", "macro_auroc"),
        ("macro_auprc_ci", "macro_auprc"),
    ]:
        low, high = ci_a[key]
        point = res_a[point_key]
        assert low <= point <= high, f"Point estimate {point} not in CI [{low}, {high}] for {key}"
