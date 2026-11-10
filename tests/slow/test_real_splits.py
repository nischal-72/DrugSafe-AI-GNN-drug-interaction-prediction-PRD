"""Slow tests checking split invariants on the real generated DrugBank dataset splits."""

from pathlib import Path

import pytest

from src.data.splits import VALID_SPLIT_SEEDS, get_split, load_split_result


@pytest.mark.slow
def test_real_splits_headline_invariants():
    """Verify split leakage invariants against REAL DrugBank dataset partitions in data/splits/."""
    splits_base = Path("data/splits")
    assert splits_base.is_dir(), "data/splits directory does not exist. Run scripts/run_pipeline.py first."

    # 1. Random Split
    train_rand, val_rand, test_rand, disc_rand, stats_rand = load_split_result(splits_base / "random")
    u_train_r = set(train_rand["unordered_pair_id"])
    u_val_r = set(val_rand["unordered_pair_id"])
    u_test_r = set(test_rand["unordered_pair_id"])

    assert u_train_r.isdisjoint(u_val_r), "Real Random: train and val unordered_pair_id overlap!"
    assert u_train_r.isdisjoint(u_test_r), "Real Random: train and test unordered_pair_id overlap!"
    assert u_val_r.isdisjoint(u_test_r), "Real Random: val and test unordered_pair_id overlap!"

    # 2. Cold-Pair S1 Split
    train_s1, val_s1, test_s1, disc_s1, stats_s1 = load_split_result(splits_base / "cold_pair_s1")
    u_train_s1 = set(train_s1["unordered_pair_id"])
    train_drugs_s1 = set(train_s1["structure1_id"]).union(set(train_s1["structure2_id"]))

    for _, row in test_s1.iterrows():
        u_id = row["unordered_pair_id"]
        assert u_id not in u_train_s1, f"Real S1: test unordered_pair_id {u_id} found in training pairs!"
        assert row["structure1_id"] in train_drugs_s1, f"Real S1: test drug {row['structure1_id']} not in training pairs!"
        assert row["structure2_id"] in train_drugs_s1, f"Real S1: test drug {row['structure2_id']} not in training pairs!"

    # 3. Cold-Drug S2 Split
    train_s2, val_s2, test_s2, disc_s2, stats_s2 = load_split_result(splits_base / "cold_drug_s2")
    train_drugs_s2 = set(train_s2["structure1_id"]).union(set(train_s2["structure2_id"]))

    for _, row in test_s2.iterrows():
        s1_in = row["structure1_id"] in train_drugs_s2
        s2_in = row["structure2_id"] in train_drugs_s2
        assert (s1_in and not s2_in) or (s2_in and not s1_in), (
            f"Real S2: test pair ({row['structure1_id']}, {row['structure2_id']}) does not have exactly one drug in train!"
        )

    for _, row in val_s2.iterrows():
        s1_in = row["structure1_id"] in train_drugs_s2
        s2_in = row["structure2_id"] in train_drugs_s2
        assert (s1_in and not s2_in) or (s2_in and not s1_in), (
            f"Real S2: val pair ({row['structure1_id']}, {row['structure2_id']}) does not have exactly one drug in train!"
        )

    # 4. Cold-Drug S3 Split
    train_s3, val_s3, test_s3, disc_s3, stats_s3 = load_split_result(splits_base / "cold_drug_s3")
    train_drugs_s3 = set(train_s3["structure1_id"]).union(set(train_s3["structure2_id"]))
    val_drugs_s3 = set(val_s3["structure1_id"]).union(set(val_s3["structure2_id"]))
    test_drugs_s3 = set(test_s3["structure1_id"]).union(set(test_s3["structure2_id"]))

    assert train_drugs_s3.isdisjoint(val_drugs_s3), "Real S3: train and val drug sets overlap!"
    assert train_drugs_s3.isdisjoint(test_drugs_s3), "Real S3: train and test drug sets overlap!"
    assert val_drugs_s3.isdisjoint(test_drugs_s3), "Real S3: val and test drug sets overlap!"

    for _, row in test_s3.iterrows():
        assert row["structure1_id"] in test_drugs_s3
        assert row["structure2_id"] in test_drugs_s3

    for _, row in val_s3.iterrows():
        assert row["structure1_id"] in val_drugs_s3
        assert row["structure2_id"] in val_drugs_s3

    print("\n[Passed] All split invariants verified successfully on real generated headline partitions!")


@pytest.mark.slow
def test_real_splits_all_seeds_and_strategies():
    """Verify split invariants across all 16 seeds and strategies exposed by get_split.

    Asserts:
      - T-S1..T-S4 style invariants for all seeds.
      - No unordered_pair_id appears in two partitions for random and S1.
      - Prints per-seed number of classes present in test split.
    """
    class_counts = {}
    for strategy, seeds in VALID_SPLIT_SEEDS.items():
        for seed in seeds:
            train_df, val_df, test_df = get_split(strategy, seed)

            u_train = set(train_df["unordered_pair_id"])
            u_val = set(val_df["unordered_pair_id"])
            u_test = set(test_df["unordered_pair_id"])

            train_drugs = set(train_df["structure1_id"]).union(set(train_df["structure2_id"]))
            val_drugs = set(val_df["structure1_id"]).union(set(val_df["structure2_id"]))
            test_drugs = set(test_df["structure1_id"]).union(set(test_df["structure2_id"]))

            n_test_classes = int(test_df["label"].nunique())
            class_counts[f"{strategy}_seed_{seed}"] = n_test_classes
            print(f"[Split Test] {strategy} seed {seed}: test_pairs={len(test_df)}, test_classes={n_test_classes}/86")

            # Invariant: No unordered_pair_id appears in two partitions for random and S1
            if strategy in ("random", "cold_pair_s1"):
                assert u_train.isdisjoint(u_val), f"{strategy} seed {seed}: train and val unordered_pair_id overlap!"
                assert u_train.isdisjoint(u_test), f"{strategy} seed {seed}: train and test unordered_pair_id overlap!"
                assert u_val.isdisjoint(u_test), f"{strategy} seed {seed}: val and test unordered_pair_id overlap!"

            # S1 Invariant: Every test drug occurs in some training pair
            if strategy == "cold_pair_s1":
                for s1, s2 in zip(test_df["structure1_id"], test_df["structure2_id"]):
                    assert s1 in train_drugs and s2 in train_drugs, (
                        f"S1 seed {seed}: test pair ({s1}, {s2}) contains drug unseen in training pairs!"
                    )

            # S2 Invariant: Every test pair has exactly one held-out drug and one seen in train
            elif strategy == "cold_drug_s2":
                for s1, s2 in zip(test_df["structure1_id"], test_df["structure2_id"]):
                    s1_in = s1 in train_drugs
                    s2_in = s2 in train_drugs
                    assert (s1_in and not s2_in) or (s2_in and not s1_in), (
                        f"S2 seed {seed}: test pair ({s1}, {s2}) does not have exactly one drug in train!"
                    )

            # S3 Invariant: Train, val, and test drug sets are pairwise disjoint
            elif strategy == "cold_drug_s3":
                assert train_drugs.isdisjoint(val_drugs), f"S3 seed {seed}: train and val drug sets overlap!"
                assert train_drugs.isdisjoint(test_drugs), f"S3 seed {seed}: train and test drug sets overlap!"
                assert val_drugs.isdisjoint(test_drugs), f"S3 seed {seed}: val and test drug sets overlap!"

    assert len(class_counts) == 16


@pytest.mark.slow
def test_t_s5b_real_data_subprocess_pythonhashseed_determinism():
    """T-S5b (Real data): Running split generator in two subprocesses with different PYTHONHASHSEED yields identical outputs."""
    import json
    import os
    import subprocess
    import sys

    script = """
import hashlib, json
import pandas as pd
from src.data.splits import generate_cold_drug_s2_split

pairs_df = pd.read_parquet("data/processed/pairs.parquet")
s2 = generate_cold_drug_s2_split(pairs_df, seed=42)

def hash_pairs(df):
    pairs_list = list(zip(df["structure1_id"], df["structure2_id"], df["label"]))
    return hashlib.sha256(json.dumps(pairs_list).encode("utf-8")).hexdigest()

res = {
    "train_len": len(s2.train_pairs),
    "val_len": len(s2.val_pairs),
    "test_len": len(s2.test_pairs),
    "disc_len": len(s2.discarded_pairs),
    "test_hash": hash_pairs(s2.test_pairs),
    "train_hash": hash_pairs(s2.train_pairs),
}
print(json.dumps(res))
"""
    env0 = os.environ.copy()
    env0["PYTHONHASHSEED"] = "0"
    out0 = subprocess.check_output([sys.executable, "-W", "ignore", "-c", script], env=env0, text=True)

    env999 = os.environ.copy()
    env999["PYTHONHASHSEED"] = "999"
    out999 = subprocess.check_output([sys.executable, "-W", "ignore", "-c", script], env=env999, text=True)

    assert json.loads(out0.strip()) == json.loads(out999.strip()), (
        f"Real data S2 splits differ under PYTHONHASHSEED=0 vs 999: {out0} vs {out999}"
    )
