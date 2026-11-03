"""Unit tests for Split API and determinism (Milestone A2 Task 1: T-S9)."""

import pandas as pd
import pytest

from src.data.splits import get_split, load_split_result


@pytest.mark.unit
@pytest.mark.parametrize("strategy", ["random", "cold_pair_s1", "cold_drug_s2", "cold_drug_s3"])
def test_t_s9_split_api_seed0_equals_headline(strategy):
    """T-S9 Part 1: Seed 0 equals the existing headline split."""
    # Load headline split
    hl_train, hl_val, hl_test, _, _ = load_split_result(f"data/splits/{strategy}")

    # Load via get_split(strategy, 0)
    train_0, val_0, test_0 = get_split(strategy, seed=0)

    pd.testing.assert_frame_equal(train_0, hl_train)
    pd.testing.assert_frame_equal(val_0, hl_val)
    pd.testing.assert_frame_equal(test_0, hl_test)


@pytest.mark.unit
@pytest.mark.parametrize("strategy", ["random", "cold_drug_s3"])
def test_t_s9_two_generations_identical_and_different_seeds_differ(strategy):
    """T-S9 Part 2 & 3: Two calls give identical frames; different seeds differ."""
    # Two calls with same seed
    tr_a, va_a, te_a = get_split(strategy, seed=1)
    tr_b, va_b, te_b = get_split(strategy, seed=1)

    pd.testing.assert_frame_equal(tr_a, tr_b)
    pd.testing.assert_frame_equal(va_a, va_b)
    pd.testing.assert_frame_equal(te_a, te_b)

    # Different seeds differ
    tr_0, _, te_0 = get_split(strategy, seed=0)
    assert not te_a.equals(te_0), f"Seed 0 and seed 1 produced identical test sets for {strategy}"
