"""T-M12: temperature scaling keeps argmax and does not increase NLL on over-confident logits."""

import numpy as np
import pytest

from src.eval.calibration import fit_temperature, nll, reliability_table, softmax_t


def _overconfident(n=2000, c=10, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, c, n)
    logits = rng.normal(0, 1, (n, c))
    logits[np.arange(n), y] += 1.5  # true signal
    return logits * 4.0, y  # scale up -> over-confident


def test_tm12_argmax_unchanged_and_nll_not_increased():
    logits, y = _overconfident()
    t = fit_temperature(logits, y)
    assert t > 1.0  # over-confident logits need softening
    p1, pt = softmax_t(logits, 1.0), softmax_t(logits, t)
    np.testing.assert_array_equal(p1.argmax(1), pt.argmax(1))
    assert nll(pt, y) <= nll(p1, y)
    assert reliability_table(pt, y)[0] < reliability_table(p1, y)[0]


def test_reliability_table_bins_and_perfect_case():
    probs = np.eye(4)[[0, 1, 2, 3]]
    ece, rows = reliability_table(probs, np.array([0, 1, 2, 3]), n_bins=15)
    assert ece == pytest.approx(0.0)
    assert len(rows) == 15 and sum(r["n"] for r in rows) == 4
