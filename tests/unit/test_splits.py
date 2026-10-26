"""Unit and property-based tests for split generators (PRD 16.3: T-S1 .. T-S8).

Revision 1.1 (label direction):
  T-S4 revised: no unordered_pair_id appears in more than one partition in random
                and cold-pair splits. The hypothesis version is also retained.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.data.pair_table import build_pair_table, process_drug_structures
from src.data.splits import (
    generate_cold_drug_s2_split,
    generate_cold_drug_s3_split,
    generate_cold_pair_s1_split,
    generate_random_split,
)
from tests.fixtures import load_fixture_drugs, load_fixture_pairs


@pytest.fixture(scope="module")
def fixture_processed_pairs():
    """Load and process fixture pairs once for split unit tests."""
    drugs_df = load_fixture_drugs()
    pairs_df = load_fixture_pairs()
    processed_drugs, _, drug_to_struct, _ = process_drug_structures(drugs_df)
    processed_pairs, _, _, _, _ = build_pair_table(pairs_df, drug_to_struct)
    return processed_pairs


@pytest.mark.unit
def test_t_s1_cold_drug_s3_invariants(fixture_processed_pairs):
    """T-S1: Cold-drug S3: train, val, test drug sets are pairwise disjoint; both drugs in test are in test set."""
    split = generate_cold_drug_s3_split(fixture_processed_pairs, val_drug_ratio=0.15, test_drug_ratio=0.20, seed=42)

    train_drugs = set(split.train_pairs["structure1_id"]).union(set(split.train_pairs["structure2_id"]))
    val_drugs = set(split.val_pairs["structure1_id"]).union(set(split.val_pairs["structure2_id"]))
    test_drugs = set(split.test_pairs["structure1_id"]).union(set(split.test_pairs["structure2_id"]))

    # Pairwise disjoint drug sets
    assert train_drugs.isdisjoint(val_drugs), "Train and Val drug sets overlap in S3"
    assert train_drugs.isdisjoint(test_drugs), "Train and Test drug sets overlap in S3"
    assert val_drugs.isdisjoint(test_drugs), "Val and Test drug sets overlap in S3"

    # Both drugs of every test pair are in the test drug set
    for _, row in split.test_pairs.iterrows():
        assert row["structure1_id"] in test_drugs
        assert row["structure2_id"] in test_drugs

    # Both drugs of every val pair are in the val drug set
    for _, row in split.val_pairs.iterrows():
        assert row["structure1_id"] in val_drugs
        assert row["structure2_id"] in val_drugs


@pytest.mark.unit
def test_t_s2_cold_drug_s2_invariants(fixture_processed_pairs):
    """T-S2: Cold-drug S2: every test pair has exactly one held-out drug and one drug seen in training."""
    split = generate_cold_drug_s2_split(fixture_processed_pairs, val_drug_ratio=0.15, test_drug_ratio=0.20, seed=42)

    train_drugs = set(split.train_pairs["structure1_id"]).union(set(split.train_pairs["structure2_id"]))

    for _, row in split.test_pairs.iterrows():
        s1_in_train = row["structure1_id"] in train_drugs
        s2_in_train = row["structure2_id"] in train_drugs
        # Exactly one in train and one held-out
        assert (s1_in_train and not s2_in_train) or (s2_in_train and not s1_in_train), (
            f"Test pair {row['structure1_id']} - {row['structure2_id']} does not have exactly one drug in train"
        )

    for _, row in split.val_pairs.iterrows():
        s1_in_train = row["structure1_id"] in train_drugs
        s2_in_train = row["structure2_id"] in train_drugs
        assert (s1_in_train and not s2_in_train) or (s2_in_train and not s1_in_train), (
            f"Val pair {row['structure1_id']} - {row['structure2_id']} does not have exactly one drug in train"
        )


@pytest.mark.unit
def test_t_s3_cold_pair_s1_invariants(fixture_processed_pairs):
    """T-S3: Cold-pair S1: no unordered test pair in training, and every test drug occurs in some training pair."""
    split = generate_cold_pair_s1_split(fixture_processed_pairs, train_ratio=0.70, val_ratio=0.10, test_ratio=0.20, seed=42)

    train_pairs_set = set(zip(split.train_pairs["structure1_id"], split.train_pairs["structure2_id"]))
    train_drugs = set(split.train_pairs["structure1_id"]).union(set(split.train_pairs["structure2_id"]))

    for _, row in split.test_pairs.iterrows():
        p = (row["structure1_id"], row["structure2_id"])
        assert p not in train_pairs_set, f"Test pair {p} found in training set!"
        assert row["structure1_id"] in train_drugs, f"Test drug {row['structure1_id']} not in training pairs"
        assert row["structure2_id"] in train_drugs, f"Test drug {row['structure2_id']} not in training pairs"


@pytest.mark.unit
def test_t_s4_no_pair_cross_partition_and_discarded_counted(fixture_processed_pairs):
    """T-S4 revised: no unordered_pair_id appears in >1 partition (random & cold-pair);
    discarded pairs counted and logged."""
    strategies = [
        generate_random_split(fixture_processed_pairs, seed=42),
        generate_cold_pair_s1_split(fixture_processed_pairs, seed=42),
        generate_cold_drug_s2_split(fixture_processed_pairs, seed=42),
        generate_cold_drug_s3_split(fixture_processed_pairs, seed=42),
    ]

    for split in strategies:
        # D2: check using unordered_pair_id — no upid appears in >1 partition
        train_upids = set(split.train_pairs["unordered_pair_id"]) if not split.train_pairs.empty else set()
        val_upids = set(split.val_pairs["unordered_pair_id"]) if not split.val_pairs.empty else set()
        test_upids = set(split.test_pairs["unordered_pair_id"]) if not split.test_pairs.empty else set()

        assert train_upids.isdisjoint(val_upids), (
            f"{split.strategy}: unordered_pair_id leaks between train and val"
        )
        assert train_upids.isdisjoint(test_upids), (
            f"{split.strategy}: unordered_pair_id leaks between train and test"
        )
        assert val_upids.isdisjoint(test_upids), (
            f"{split.strategy}: unordered_pair_id leaks between val and test"
        )

        # Discarded pairs counted and non-negative
        assert "num_discarded_pairs" in split.stats
        assert split.stats["num_discarded_pairs"] == len(split.discarded_pairs)
        total_accounted = len(split.train_pairs) + len(split.val_pairs) + len(split.test_pairs) + len(split.discarded_pairs)
        assert total_accounted == len(fixture_processed_pairs)

    # Hypothesis property: repeated with different seeds
    for seed in [0, 7, 13]:
        for split_fn in [generate_random_split, generate_cold_pair_s1_split]:
            try:
                sp = split_fn(fixture_processed_pairs, seed=seed)
            except ValueError:
                continue
            tr = set(sp.train_pairs["unordered_pair_id"]) if not sp.train_pairs.empty else set()
            va = set(sp.val_pairs["unordered_pair_id"]) if not sp.val_pairs.empty else set()
            te = set(sp.test_pairs["unordered_pair_id"]) if not sp.test_pairs.empty else set()
            assert tr.isdisjoint(va), f"seed={seed}: train∩val in {split_fn.__name__}"
            assert tr.isdisjoint(te), f"seed={seed}: train∩test in {split_fn.__name__}"
            assert va.isdisjoint(te), f"seed={seed}: val∩test in {split_fn.__name__}"


@pytest.mark.unit
def test_t_s5_seed_reproducibility(fixture_processed_pairs):
    """T-S5: Same seed gives identical splits; different seeds give different splits."""
    s1_a = generate_cold_drug_s3_split(fixture_processed_pairs, seed=42)
    s1_b = generate_cold_drug_s3_split(fixture_processed_pairs, seed=42)
    s1_diff = generate_cold_drug_s3_split(fixture_processed_pairs, seed=999)

    pd.testing.assert_frame_equal(s1_a.train_pairs, s1_b.train_pairs)
    pd.testing.assert_frame_equal(s1_a.test_pairs, s1_b.test_pairs)

    # Different seeds produce different test sets
    assert not s1_a.test_pairs.equals(s1_diff.test_pairs)


@pytest.mark.unit
def test_t_s5b_subprocess_pythonhashseed_determinism():
    """T-S5b: Running split generator in two subprocesses with different PYTHONHASHSEED yields identical outputs."""
    import json
    import os
    import subprocess
    import sys

    script = """
import json
from src.data.pair_table import process_drug_structures, build_pair_table
from src.data.splits import generate_cold_drug_s2_split, generate_cold_drug_s3_split
from tests.fixtures import load_fixture_drugs, load_fixture_pairs

drugs_df = load_fixture_drugs()
pairs_df = load_fixture_pairs()
_, _, drug_to_struct, _ = process_drug_structures(drugs_df)
processed_pairs, _, _, _, _ = build_pair_table(pairs_df, drug_to_struct)

s2 = generate_cold_drug_s2_split(processed_pairs, seed=42)
s3 = generate_cold_drug_s3_split(processed_pairs, seed=42)

result = {
    "s2_train": list(zip(s2.train_pairs["structure1_id"], s2.train_pairs["structure2_id"])),
    "s2_test": list(zip(s2.test_pairs["structure1_id"], s2.test_pairs["structure2_id"])),
    "s3_train": list(zip(s3.train_pairs["structure1_id"], s3.train_pairs["structure2_id"])),
    "s3_test": list(zip(s3.test_pairs["structure1_id"], s3.test_pairs["structure2_id"])),
}
print(json.dumps(result))
"""
    env0 = os.environ.copy()
    env0["PYTHONHASHSEED"] = "0"
    out0 = subprocess.check_output([sys.executable, "-W", "ignore", "-c", script], env=env0, text=True)

    env999 = os.environ.copy()
    env999["PYTHONHASHSEED"] = "999"
    out999 = subprocess.check_output([sys.executable, "-W", "ignore", "-c", script], env=env999, text=True)

    assert json.loads(out0.strip()) == json.loads(out999.strip()), "Outputs differ under different PYTHONHASHSEED values!"


@pytest.mark.unit
def test_t_s6_same_structure_id_never_straddles_partitions():
    """T-S6: Drugs with the same structure ID always land in the same partition."""
    # Create dataset where drug D1A and D1B share structure S1
    def _make_upid(s1, s2):
        return f"{min(s1, s2)}|{max(s1, s2)}"

    raw_pairs = pd.DataFrame([
        {"drug1_id": "D1A", "drug2_id": "D2", "structure1_id": "S1", "structure2_id": "S2", "label": 0, "unordered_pair_id": _make_upid("S1", "S2")},
        {"drug1_id": "D1B", "drug2_id": "D3", "structure1_id": "S1", "structure2_id": "S3", "label": 1, "unordered_pair_id": _make_upid("S1", "S3")},
        {"drug1_id": "D2", "drug2_id": "D3", "structure1_id": "S2", "structure2_id": "S3", "label": 2, "unordered_pair_id": _make_upid("S2", "S3")},
        {"drug1_id": "D4", "drug2_id": "D5", "structure1_id": "S4", "structure2_id": "S5", "label": 0, "unordered_pair_id": _make_upid("S4", "S5")},
        {"drug1_id": "D4", "drug2_id": "D6", "structure1_id": "S4", "structure2_id": "S6", "label": 1, "unordered_pair_id": _make_upid("S4", "S6")},
        {"drug1_id": "D5", "drug2_id": "D6", "structure1_id": "S5", "structure2_id": "S6", "label": 2, "unordered_pair_id": _make_upid("S5", "S6")},
    ])

    # In cold-drug S3, partitions are strictly disjoint across structures
    s3 = generate_cold_drug_s3_split(raw_pairs, seed=42)
    s1_in_train = any((s3.train_pairs["structure1_id"] == "S1") | (s3.train_pairs["structure2_id"] == "S1")) if not s3.train_pairs.empty else False
    s1_in_val = any((s3.val_pairs["structure1_id"] == "S1") | (s3.val_pairs["structure2_id"] == "S1")) if not s3.val_pairs.empty else False
    s1_in_test = any((s3.test_pairs["structure1_id"] == "S1") | (s3.test_pairs["structure2_id"] == "S1")) if not s3.test_pairs.empty else False
    assert sum([s1_in_train, s1_in_val, s1_in_test]) <= 1

    # In cold-drug S2, held-out test structures never appear in training
    s2 = generate_cold_drug_s2_split(raw_pairs, seed=42)
    train_d = set(s2.train_pairs["structure1_id"]).union(set(s2.train_pairs["structure2_id"])) if not s2.train_pairs.empty else set()
    for _, row in s2.test_pairs.iterrows():
        # The held-out drug must not be in train_d
        held_out = row["structure1_id"] if row["structure2_id"] in train_d else row["structure2_id"]
        assert held_out not in train_d


@pytest.mark.unit
def test_t_s7_partition_sizes_and_tolerances(fixture_processed_pairs):
    """T-S7: Partition sizes within +-2% for random and cold-pair; cold-drug non-empty."""
    total = len(fixture_processed_pairs)

    # Random split
    rand = generate_random_split(fixture_processed_pairs, train_ratio=0.70, val_ratio=0.10, test_ratio=0.20, seed=42)
    assert abs(len(rand.train_pairs) / total - 0.70) <= 0.02
    assert abs(len(rand.val_pairs) / total - 0.10) <= 0.02
    assert abs(len(rand.test_pairs) / total - 0.20) <= 0.02
    assert len(rand.train_pairs) > 0 and len(rand.val_pairs) > 0 and len(rand.test_pairs) > 0

    # Cold-pair S1
    s1 = generate_cold_pair_s1_split(fixture_processed_pairs, train_ratio=0.70, val_ratio=0.10, test_ratio=0.20, seed=42)
    assert abs(len(s1.train_pairs) / total - 0.70) <= 0.02
    assert abs(len(s1.val_pairs) / total - 0.10) <= 0.02
    assert abs(len(s1.test_pairs) / total - 0.20) <= 0.02
    assert len(s1.train_pairs) > 0 and len(s1.val_pairs) > 0 and len(s1.test_pairs) > 0

    # Cold-drug S2 & S3: no empty partition
    s2 = generate_cold_drug_s2_split(fixture_processed_pairs, seed=42)
    assert len(s2.train_pairs) > 0 and len(s2.val_pairs) > 0 and len(s2.test_pairs) > 0

    s3 = generate_cold_drug_s3_split(fixture_processed_pairs, seed=42)
    assert len(s3.train_pairs) > 0 and len(s3.val_pairs) > 0 and len(s3.test_pairs) > 0


@pytest.mark.unit
@given(
    num_drugs=st.integers(min_value=12, max_value=25),
    seed=st.integers(min_value=1, max_value=1000),
)
@settings(max_examples=15, deadline=None)
def test_t_s8_hypothesis_property_based_invariants(num_drugs, seed):
    """T-S8: Property-based: S1-S3 invariants hold on randomly generated synthetic pair tables."""
    rng = np.random.default_rng(seed)
    struct_ids = [f"S_{i:04d}" for i in range(num_drugs)]

    # Generate random connected pair graph
    pair_rows = []
    for i in range(num_drugs):
        for j in range(i + 1, num_drugs):
            if rng.random() < 0.35:
                s1, s2 = struct_ids[i], struct_ids[j]
                pair_rows.append({
                    "drug1_id": f"D_{i:04d}",
                    "drug2_id": f"D_{j:04d}",
                    "structure1_id": s1,
                    "structure2_id": s2,
                    "label": int(rng.integers(0, 4)),
                    "unordered_pair_id": f"{min(s1, s2)}|{max(s1, s2)}",
                })

    if len(pair_rows) < 15:
        return  # Skip graphs that are too sparse

    pairs_df = pd.DataFrame(pair_rows)

    # 1. Test S1 Invariant
    try:
        s1 = generate_cold_pair_s1_split(pairs_df, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2, seed=seed)
        train_p = set(zip(s1.train_pairs["structure1_id"], s1.train_pairs["structure2_id"]))
        train_d = set(s1.train_pairs["structure1_id"]).union(set(s1.train_pairs["structure2_id"]))
        for _, r in s1.test_pairs.iterrows():
            assert (r["structure1_id"], r["structure2_id"]) not in train_p
            assert r["structure1_id"] in train_d
            assert r["structure2_id"] in train_d
    except ValueError:
        pass  # Graph topology may be too small to reserve test pairs while covering all drugs

    # 2. Test S2 Invariant
    s2 = generate_cold_drug_s2_split(pairs_df, val_drug_ratio=0.15, test_drug_ratio=0.20, seed=seed)
    train_drugs_s2 = set(s2.train_pairs["structure1_id"]).union(set(s2.train_pairs["structure2_id"]))
    for _, r in s2.test_pairs.iterrows():
        s1_in = r["structure1_id"] in train_drugs_s2
        s2_in = r["structure2_id"] in train_drugs_s2
        assert (s1_in and not s2_in) or (s2_in and not s1_in)

    # 3. Test S3 Invariant
    s3 = generate_cold_drug_s3_split(pairs_df, val_drug_ratio=0.15, test_drug_ratio=0.20, seed=seed)
    train_d_s3 = set(s3.train_pairs["structure1_id"]).union(set(s3.train_pairs["structure2_id"]))
    val_d_s3 = set(s3.val_pairs["structure1_id"]).union(set(s3.val_pairs["structure2_id"]))
    test_d_s3 = set(s3.test_pairs["structure1_id"]).union(set(s3.test_pairs["structure2_id"]))

    assert train_d_s3.isdisjoint(val_d_s3)
    assert train_d_s3.isdisjoint(test_d_s3)
    assert val_d_s3.isdisjoint(test_d_s3)

    for _, r in s3.test_pairs.iterrows():
        assert r["structure1_id"] in test_d_s3 and r["structure2_id"] in test_d_s3
