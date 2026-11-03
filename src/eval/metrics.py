"""Evaluation metrics for multi-class DDI prediction (FR-A9)."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

# Reindexed 0-based indices for the 7 symmetric classes
SYMMETRIC_CLASSES_0INDEXED = frozenset({30, 32, 41, 48, 49, 55, 65})
NUM_CLASSES = 86


def top_k_accuracy(y_true: np.ndarray, proba: np.ndarray, k: int = 3) -> float:
    """Compute top-k accuracy."""
    if len(y_true) == 0:
        return 0.0
    top_k_preds = np.argsort(proba, axis=1)[:, -k:]
    correct = [y in preds for y, preds in zip(y_true, top_k_preds)]
    return float(np.mean(correct))


def compute_metrics(
    y_true: Union[np.ndarray, List[int], pd.Series],
    proba: Union[np.ndarray, List[List[float]]],
    class_metadata: Optional[Union[pd.DataFrame, Dict[int, Dict[str, Any]]]] = None,
    bootstrap_ci: bool = False,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute multi-class evaluation metrics per FR-A9.

    Args:
        y_true: Array-like of shape (N,) containing ground-truth class labels (0..85).
        proba: Array-like of shape (N, 86) containing predicted class probabilities.
        class_metadata: Optional DataFrame or dict providing per-class metadata
            (specifically 'is_symmetric'). If None, default 0-indexed symmetric set is used.
        bootstrap_ci: Whether to compute bootstrap confidence intervals.
        n_bootstrap: Number of bootstrap resamples (default 200).
        seed: Random seed for bootstrap resampling.

    Returns:
        Dictionary containing:
            - accuracy
            - top3_accuracy
            - macro_f1
            - macro_auroc
            - macro_auprc
            - micro_auroc
            - micro_auprc
            - n_classes_scored
            - per_class_table (list of dicts)
            - directional_metrics (dict)
            - symmetric_metrics (dict)
            - bootstrap_ci (optional dict)
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    proba = np.asarray(proba, dtype=np.float64)

    if proba.ndim != 2:
        raise ValueError(f"Expected 2D probability array, got shape {proba.shape}")
    num_classes = proba.shape[1]
    n_samples = len(y_true)

    if n_samples == 0:
        return {
            "accuracy": 0.0,
            "top3_accuracy": 0.0,
            "macro_f1": 0.0,
            "macro_auroc": 0.0,
            "macro_auprc": 0.0,
            "micro_auroc": 0.0,
            "micro_auprc": 0.0,
            "n_classes_scored": 0,
            "per_class_table": [],
            "directional_metrics": {},
            "symmetric_metrics": {},
        }

    # Determine is_symmetric per class
    is_symmetric_map: Dict[int, bool] = {}
    if class_metadata is not None:
        if isinstance(class_metadata, pd.DataFrame):
            for _, row in class_metadata.iterrows():
                cid = int(row.get("label_id", row.get("class", 0)))
                # If label_id was 1-based in label_map.csv
                if "label_id" in row and cid >= 1 and cid <= 86:
                    cid = cid - 1
                is_symmetric_map[cid] = bool(row.get("is_symmetric", False))
        elif isinstance(class_metadata, dict):
            for k_cls, v in class_metadata.items():
                if isinstance(v, dict):
                    is_symmetric_map[int(k_cls)] = bool(v.get("is_symmetric", False))
                else:
                    is_symmetric_map[int(k_cls)] = bool(v)

    for c in range(num_classes):
        if c not in is_symmetric_map:
            is_symmetric_map[c] = (c in SYMMETRIC_CLASSES_0INDEXED)

    # Predictions
    preds = np.argmax(proba, axis=1)

    # 1. Accuracy & Top-3 Accuracy
    acc = float(accuracy_score(y_true, preds))
    top3_acc = top_k_accuracy(y_true, proba, k=min(3, num_classes))

    # 2. Support per class
    counts = np.bincount(y_true, minlength=num_classes)
    classes_with_support = [c for c in range(num_classes) if counts[c] > 0]
    classes_absent = [c for c in range(num_classes) if counts[c] == 0]
    if classes_absent:
        logger.warning(
            "Evaluation encountered %d classes absent from test split: %s",
            len(classes_absent),
            classes_absent,
        )

    # 3. Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, preds, labels=list(range(num_classes)), zero_division=0
    )

    # Macro-F1 over classes with test support only (FR-A9 / T-E2: no NaN)
    if classes_with_support:
        macro_f1 = float(np.mean([f1[c] for c in classes_with_support]))
    else:
        macro_f1 = 0.0

    # 4. AUROC and AUPRC (One-vs-Rest for scorable classes)
    per_class_table = []
    scored_classes = []
    auroc_scores = {}
    auprc_scores = {}

    for c in range(num_classes):
        sup = int(counts[c])
        is_sym = is_symmetric_map[c]
        prec_c = float(precision[c])
        rec_c = float(recall[c])
        f1_c = float(f1[c])

        y_bin = (y_true == c).astype(np.int32)
        n_pos = int(np.sum(y_bin))
        n_neg = n_samples - n_pos

        auc_c: Optional[float] = None
        auprc_c: Optional[float] = None

        if n_pos > 0 and n_neg > 0:
            scores_c = proba[:, c]
            try:
                auc_c = float(roc_auc_score(y_bin, scores_c))
                auroc_scores[c] = auc_c
            except ValueError as err:
                logger.debug("AUROC failed for class %d: %s", c, err)

            try:
                auprc_c = float(average_precision_score(y_bin, scores_c))
                auprc_scores[c] = auprc_c
            except ValueError as err:
                logger.debug("AUPRC failed for class %d: %s", c, err)

            if auc_c is not None and auprc_c is not None:
                scored_classes.append(c)

        per_class_table.append({
            "class": c,
            "is_symmetric": is_sym,
            "support": sup,
            "precision": prec_c,
            "recall": rec_c,
            "f1": f1_c,
            "auroc": auc_c,
            "auprc": auprc_c,
        })

    n_classes_scored = len(scored_classes)
    macro_auroc = float(np.mean([auroc_scores[c] for c in scored_classes])) if scored_classes else 0.0
    macro_auprc = float(np.mean([auprc_scores[c] for c in scored_classes])) if scored_classes else 0.0

    # Micro AUROC and AUPRC
    if scored_classes:
        Y_bin_matrix = np.zeros((n_samples, len(scored_classes)), dtype=np.int32)
        for idx_col, c in enumerate(scored_classes):
            Y_bin_matrix[:, idx_col] = (y_true == c).astype(np.int32)
        proba_scored = proba[:, scored_classes]

        try:
            micro_auroc = float(roc_auc_score(Y_bin_matrix, proba_scored, average="micro"))
        except ValueError:
            micro_auroc = 0.0

        try:
            micro_auprc = float(average_precision_score(Y_bin_matrix, proba_scored, average="micro"))
        except ValueError:
            micro_auprc = 0.0
    else:
        micro_auroc = 0.0
        micro_auprc = 0.0

    # 5. Split by directional vs symmetric classes
    dir_classes = [c for c in classes_with_support if not is_symmetric_map[c]]
    sym_classes = [c for c in classes_with_support if is_symmetric_map[c]]

    dir_scored = [c for c in scored_classes if not is_symmetric_map[c]]
    sym_scored = [c for c in scored_classes if is_symmetric_map[c]]

    directional_metrics = {
        "n_classes_with_support": len(dir_classes),
        "n_classes_scored": len(dir_scored),
        "total_support": int(sum(counts[c] for c in dir_classes)),
        "macro_f1": float(np.mean([f1[c] for c in dir_classes])) if dir_classes else 0.0,
        "macro_auroc": float(np.mean([auroc_scores[c] for c in dir_scored])) if dir_scored else 0.0,
        "macro_auprc": float(np.mean([auprc_scores[c] for c in dir_scored])) if dir_scored else 0.0,
    }

    symmetric_metrics = {
        "n_classes_with_support": len(sym_classes),
        "n_classes_scored": len(sym_scored),
        "total_support": int(sum(counts[c] for c in sym_classes)),
        "macro_f1": float(np.mean([f1[c] for c in sym_classes])) if sym_classes else 0.0,
        "macro_auroc": float(np.mean([auroc_scores[c] for c in sym_scored])) if sym_scored else 0.0,
        "macro_auprc": float(np.mean([auprc_scores[c] for c in sym_scored])) if sym_scored else 0.0,
    }

    results = {
        "accuracy": acc,
        "top3_accuracy": top3_acc,
        "macro_f1": macro_f1,
        "macro_auroc": macro_auroc,
        "macro_auprc": macro_auprc,
        "micro_auroc": micro_auroc,
        "micro_auprc": micro_auprc,
        "n_classes_scored": n_classes_scored,
        "per_class_table": per_class_table,
        "directional_metrics": directional_metrics,
        "symmetric_metrics": symmetric_metrics,
    }

    # 6. Optional Seeded Bootstrap CIs (T-E4)
    if bootstrap_ci and n_bootstrap > 0 and n_samples > 1:
        rng = np.random.default_rng(seed)
        boot_acc = []
        boot_top3 = []
        boot_f1 = []
        boot_auroc = []
        boot_auprc = []

        for _ in range(n_bootstrap):
            idx = rng.choice(n_samples, size=n_samples, replace=True)
            y_b = y_true[idx]
            p_b = proba[idx]
            b_counts = np.bincount(y_b, minlength=num_classes)
            b_supp = [c for c in range(num_classes) if b_counts[c] > 0]
            b_preds = np.argmax(p_b, axis=1)

            boot_acc.append(float(accuracy_score(y_b, b_preds)))
            boot_top3.append(top_k_accuracy(y_b, p_b, k=min(3, num_classes)))

            _, _, b_f1_arr, _ = precision_recall_fscore_support(
                y_b, b_preds, labels=list(range(num_classes)), zero_division=0
            )
            boot_f1.append(float(np.mean([b_f1_arr[c] for c in b_supp])) if b_supp else 0.0)

            # Boot AUROC/AUPRC
            b_aucs = []
            b_prcs = []
            for c in b_supp:
                y_bin_b = (y_b == c).astype(np.int32)
                if np.sum(y_bin_b) > 0 and np.sum(y_bin_b) < n_samples:
                    try:
                        b_aucs.append(roc_auc_score(y_bin_b, p_b[:, c]))
                    except ValueError:
                        pass
                    try:
                        b_prcs.append(average_precision_score(y_bin_b, p_b[:, c]))
                    except ValueError:
                        pass
            boot_auroc.append(float(np.mean(b_aucs)) if b_aucs else macro_auroc)
            boot_auprc.append(float(np.mean(b_prcs)) if b_prcs else macro_auprc)

        def _make_ci(boot_vals: List[float], point_est: float) -> Tuple[float, float]:
            low = float(np.percentile(boot_vals, 2.5))
            high = float(np.percentile(boot_vals, 97.5))
            # Ensure point estimate is contained
            low = min(low, point_est)
            high = max(high, point_est)
            return (low, high)

        results["bootstrap_ci"] = {
            "n_bootstraps": n_bootstrap,
            "seed": seed,
            "accuracy_ci": _make_ci(boot_acc, acc),
            "top3_accuracy_ci": _make_ci(boot_top3, top3_acc),
            "macro_f1_ci": _make_ci(boot_f1, macro_f1),
            "macro_auroc_ci": _make_ci(boot_auroc, macro_auroc),
            "macro_auprc_ci": _make_ci(boot_auprc, macro_auprc),
        }

    return results
