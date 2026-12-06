"""Temperature scaling and calibration metrics (FR-A10, Milestone A4-lite)."""

from typing import Any, Dict, List, Tuple

import numpy as np
import torch


def softmax_t(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Softmax of logits / T (absent classes should already be set to a large negative value)."""
    z = torch.as_tensor(logits, dtype=torch.float64) / float(temperature)
    return torch.softmax(z, dim=-1).numpy()


def nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    """Mean negative log-likelihood of the true labels."""
    p = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(p, eps, 1.0))))


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> float:
    """Fit one temperature T > 0 minimising NLL of softmax(logits / T) (Guo et al., 2017)."""
    z = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)  # optimise log T so T stays > 0
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")
    loss_fn = torch.nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = loss_fn(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def reliability_table(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> Tuple[float, List[Dict[str, Any]]]:
    """Top-label ECE with equal-width bins, plus the per-bin reliability table."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        n = int(in_bin.sum())
        if n == 0:
            rows.append({"bin": f"{lo:.3f}-{hi:.3f}", "n": 0, "mean_conf": None, "accuracy": None})
            continue
        mc, acc = float(conf[in_bin].mean()), float(correct[in_bin].mean())
        ece += n / len(labels) * abs(mc - acc)
        rows.append({"bin": f"{lo:.3f}-{hi:.3f}", "n": n, "mean_conf": mc, "accuracy": acc})
    return float(ece), rows
