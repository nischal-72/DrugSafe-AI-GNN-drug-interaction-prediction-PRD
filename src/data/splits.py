"""Split generation strategies for DDI prediction: Random, Cold-Pair (S1), Cold-Drug S2, and Cold-Drug S3.

Revision 1.1 (label direction) — Decision D2:
  Leakage unit = unordered_pair_id (built from the two STRUCTURE IDs, min|max).
  In random and cold-pair splits, all directed rows sharing the same unordered_pair_id
  land in the same partition. Cold-drug splits stay drug/structure-level (unchanged).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


@dataclass
class SplitResult:
    """Container for split partitions and metadata."""
    train_pairs: pd.DataFrame
    val_pairs: pd.DataFrame
    test_pairs: pd.DataFrame
    discarded_pairs: pd.DataFrame
    stats: Dict[str, Any]
    strategy: str
    seed: int


def _validate_input_pairs(pairs_df: pd.DataFrame) -> None:
    """Validate required columns in pair table."""
    required = {"drug1_id", "drug2_id", "structure1_id", "structure2_id", "label", "unordered_pair_id"}
    missing = required - set(pairs_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in pair table: {missing}")


def _compute_partition_stats(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    discarded_df: pd.DataFrame,
    total_input_pairs: int,
) -> Dict[str, Any]:
    """Compute statistics on generated partitions."""
    train_drugs = (
        set(train_df["structure1_id"]).union(set(train_df["structure2_id"]))
        if not train_df.empty
        else set()
    )
    val_drugs = (
        set(val_df["structure1_id"]).union(set(val_df["structure2_id"]))
        if not val_df.empty
        else set()
    )
    test_drugs = (
        set(test_df["structure1_id"]).union(set(test_df["structure2_id"]))
        if not test_df.empty
        else set()
    )
    all_retained_drugs = train_drugs | val_drugs | test_drugs

    train_classes = set(train_df["label"].unique()) if not train_df.empty else set()
    test_classes = set(test_df["label"].unique()) if not test_df.empty else set()
    val_classes = set(val_df["label"].unique()) if not val_df.empty else set()
    all_classes = train_classes | val_classes | test_classes
    missing_in_test = sorted(list(all_classes - test_classes))

    test_counts = test_df["label"].value_counts().to_dict() if not test_df.empty else {}
    classes_with_0 = len(all_classes - set(test_counts.keys()))
    classes_with_lt_10 = sum(1 for c in all_classes if test_counts.get(c, 0) < 10)
    classes_with_lt_30 = sum(1 for c in all_classes if test_counts.get(c, 0) < 30)

    # Classes actually present in test set (not just count < N)
    num_classes_in_test = len(test_classes)

    return {
        "total_input_pairs": total_input_pairs,
        "num_train_pairs": len(train_df),
        "num_val_pairs": len(val_df),
        "num_test_pairs": len(test_df),
        "num_discarded_pairs": len(discarded_df),
        "train_pair_ratio": (len(train_df) / total_input_pairs) if total_input_pairs > 0 else 0.0,
        "val_pair_ratio": (len(val_df) / total_input_pairs) if total_input_pairs > 0 else 0.0,
        "test_pair_ratio": (len(test_df) / total_input_pairs) if total_input_pairs > 0 else 0.0,
        "num_train_drugs": len(train_drugs),
        "num_val_drugs": len(val_drugs),
        "num_test_drugs": len(test_drugs),
        "num_total_retained_drugs": len(all_retained_drugs),
        "num_classes_in_test": num_classes_in_test,
        "missing_classes_in_test": [int(c) for c in missing_in_test],
        "test_class_support": {
            "classes_with_0": classes_with_0,
            "classes_with_lt_10": classes_with_lt_10,
            "classes_with_lt_30": classes_with_lt_30,
        },
    }


def generate_random_split(
    pairs_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> SplitResult:
    """Generate a random split across all pairs.

    Reported for comparison only as the optimistic upper bound.

    D2: Splits at the unordered_pair_id level so that both directions of a pair
    always land in the same partition.
    """
    _validate_input_pairs(pairs_df)
    total_pairs = len(pairs_df)
    if total_pairs == 0:
        raise ValueError("Input pairs DataFrame is empty.")

    # D2: group by unordered_pair_id; shuffle at group level
    unique_upids = pairs_df["unordered_pair_id"].unique()
    rng = np.random.default_rng(seed)
    shuffled_upids = rng.permutation(unique_upids)

    n_total_upids = len(shuffled_upids)
    n_test_u = int(round(test_ratio * n_total_upids))
    n_val_u = int(round(val_ratio * n_total_upids))

    test_upids = set(shuffled_upids[:n_test_u])
    val_upids = set(shuffled_upids[n_test_u: n_test_u + n_val_u])
    # Train gets the rest

    test_mask = pairs_df["unordered_pair_id"].isin(test_upids)
    val_mask = pairs_df["unordered_pair_id"].isin(val_upids)
    train_mask = ~test_mask & ~val_mask

    train_df = pairs_df[train_mask].reset_index(drop=True)
    val_df = pairs_df[val_mask].reset_index(drop=True)
    test_df = pairs_df[test_mask].reset_index(drop=True)
    discarded_df = pd.DataFrame(columns=pairs_df.columns)

    stats = _compute_partition_stats(train_df, val_df, test_df, discarded_df, total_pairs)
    return SplitResult(
        train_pairs=train_df,
        val_pairs=val_df,
        test_pairs=test_df,
        discarded_pairs=discarded_df,
        stats=stats,
        strategy="random",
        seed=seed,
    )


def generate_cold_pair_s1_split(
    pairs_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> SplitResult:
    """Generate cold-pair (S1) split.

    Invariant: No unordered test (or val) pair occurs in training, and every test (and val)
    drug occurs in some training pair.

    D2: The leakage unit is unordered_pair_id; all directed rows with the same
    unordered_pair_id land in the same partition.
    """
    _validate_input_pairs(pairs_df)
    total_pairs = len(pairs_df)
    if total_pairs == 0:
        raise ValueError("Input pairs DataFrame is empty.")

    # Work at the unordered_pair_id level
    upid_to_rows: Dict[str, List[int]] = {}
    for idx, row in pairs_df.iterrows():
        upid_to_rows.setdefault(row["unordered_pair_id"], []).append(idx)

    unique_upids = list(upid_to_rows.keys())
    rng = np.random.default_rng(seed)
    shuffled_upids = [unique_upids[i] for i in rng.permutation(len(unique_upids))]

    # Build a backbone that covers every structure
    all_structs = set(pairs_df["structure1_id"]).union(set(pairs_df["structure2_id"]))
    covered_structs: Set[str] = set()
    backbone_upids = []

    for upid in shuffled_upids:
        idx0 = upid_to_rows[upid][0]
        row0 = pairs_df.loc[idx0]
        s1, s2 = row0["structure1_id"], row0["structure2_id"]
        if s1 not in covered_structs or s2 not in covered_structs:
            backbone_upids.append(upid)
            covered_structs.add(s1)
            covered_structs.add(s2)
            if len(covered_structs) == len(all_structs):
                break

    backbone_set = set(backbone_upids)
    remaining_upids = [u for u in shuffled_upids if u not in backbone_set]

    n_total_upids = len(unique_upids)
    n_test_u = int(round(test_ratio * n_total_upids))
    n_val_u = int(round(val_ratio * n_total_upids))

    if len(remaining_upids) < (n_test_u + n_val_u):
        raise ValueError("Not enough pairs to satisfy cold-pair S1 split with current ratios.")

    test_upids = set(remaining_upids[:n_test_u])
    val_upids = set(remaining_upids[n_test_u: n_test_u + n_val_u])

    test_mask = pairs_df["unordered_pair_id"].isin(test_upids)
    val_mask = pairs_df["unordered_pair_id"].isin(val_upids)
    train_mask = ~test_mask & ~val_mask

    train_df = pairs_df[train_mask].reset_index(drop=True)
    val_df = pairs_df[val_mask].reset_index(drop=True)
    test_df = pairs_df[test_mask].reset_index(drop=True)
    discarded_df = pd.DataFrame(columns=pairs_df.columns)

    stats = _compute_partition_stats(train_df, val_df, test_df, discarded_df, total_pairs)
    return SplitResult(
        train_pairs=train_df,
        val_pairs=val_df,
        test_pairs=test_df,
        discarded_pairs=discarded_df,
        stats=stats,
        strategy="cold_pair_s1",
        seed=seed,
    )


def generate_cold_drug_s2_split(
    pairs_df: pd.DataFrame,
    val_drug_ratio: float = 0.15,
    test_drug_ratio: float = 0.20,
    seed: int = 42,
) -> SplitResult:
    """Generate cold-drug S2 split.

    Invariant:
    - Held-out drug sets are removed from training.
    - Every test pair contains exactly one held-out test drug and one drug seen in training.
    - Every val pair contains exactly one held-out val drug and one drug seen in training.
    - Pairs mixing val and test drugs, or between two held-out drugs, are discarded.

    D2: Cold-drug splits are drug/structure-level (unchanged); the leakage unit is
    the structure, not the unordered_pair_id.
    """
    _validate_input_pairs(pairs_df)
    total_pairs = len(pairs_df)
    if total_pairs == 0:
        raise ValueError("Input pairs DataFrame is empty.")

    # Unique structures
    all_structs = sorted(list(set(pairs_df["structure1_id"]).union(set(pairs_df["structure2_id"]))))
    n_structs = len(all_structs)

    rng = np.random.default_rng(seed)
    shuffled_structs = np.array(all_structs)[rng.permutation(n_structs)]

    n_test_drugs = max(1, int(round(test_drug_ratio * n_structs)))
    n_val_drugs = max(1, int(round(val_drug_ratio * n_structs)))

    test_drugs = set(shuffled_structs[:n_test_drugs])
    val_drugs = set(shuffled_structs[n_test_drugs: n_test_drugs + n_val_drugs])
    train_drugs = set(shuffled_structs[n_test_drugs + n_val_drugs:])

    train_rows = []
    other_rows = []
    for _, row in pairs_df.iterrows():
        s1 = row["structure1_id"]
        s2 = row["structure2_id"]
        if s1 in train_drugs and s2 in train_drugs:
            train_rows.append(row)
        else:
            other_rows.append(row)

    train_df = pd.DataFrame(train_rows, columns=pairs_df.columns).reset_index(drop=True)
    drugs_seen_in_train = (
        set(train_df["structure1_id"]).union(set(train_df["structure2_id"]))
        if not train_df.empty
        else set()
    )

    val_rows = []
    test_rows = []
    discarded_rows = []

    for row in other_rows:
        s1 = row["structure1_id"]
        s2 = row["structure2_id"]

        in_test_s1 = s1 in test_drugs
        in_test_s2 = s2 in test_drugs
        in_val_s1 = s1 in val_drugs
        in_val_s2 = s2 in val_drugs

        if (in_test_s1 and s2 in drugs_seen_in_train) or (in_test_s2 and s1 in drugs_seen_in_train):
            test_rows.append(row)
        elif (in_val_s1 and s2 in drugs_seen_in_train) or (in_val_s2 and s1 in drugs_seen_in_train):
            val_rows.append(row)
        else:
            # Pairs between test-test, val-val, test-val, or without training coverage
            discarded_rows.append(row)

    val_df = pd.DataFrame(val_rows, columns=pairs_df.columns).reset_index(drop=True)
    test_df = pd.DataFrame(test_rows, columns=pairs_df.columns).reset_index(drop=True)
    discarded_df = pd.DataFrame(discarded_rows, columns=pairs_df.columns).reset_index(drop=True)

    stats = _compute_partition_stats(train_df, val_df, test_df, discarded_df, total_pairs)
    return SplitResult(
        train_pairs=train_df,
        val_pairs=val_df,
        test_pairs=test_df,
        discarded_pairs=discarded_df,
        stats=stats,
        strategy="cold_drug_s2",
        seed=seed,
    )


def generate_cold_drug_s3_split(
    pairs_df: pd.DataFrame,
    val_drug_ratio: float = 0.15,
    test_drug_ratio: float = 0.20,
    seed: int = 42,
) -> SplitResult:
    """Generate cold-drug S3 split.

    Invariant:
    - Train, validation and test drug sets are pairwise disjoint.
    - Both drugs of every test pair are in the test drug set.
    - Both drugs of every val pair are in the val drug set.
    - Pairs mixing partitions (train-test, train-val, val-test) are discarded and logged.

    D2: Cold-drug splits are drug/structure-level (unchanged).
    """
    _validate_input_pairs(pairs_df)
    total_pairs = len(pairs_df)
    if total_pairs == 0:
        raise ValueError("Input pairs DataFrame is empty.")

    all_structs = sorted(list(set(pairs_df["structure1_id"]).union(set(pairs_df["structure2_id"]))))
    n_structs = len(all_structs)

    rng = np.random.default_rng(seed)
    shuffled_structs = np.array(all_structs)[rng.permutation(n_structs)]

    n_test_drugs = max(2, int(round(test_drug_ratio * n_structs)))
    n_val_drugs = max(2, int(round(val_drug_ratio * n_structs)))

    test_drugs = set(shuffled_structs[:n_test_drugs])
    val_drugs = set(shuffled_structs[n_test_drugs: n_test_drugs + n_val_drugs])
    train_drugs = set(shuffled_structs[n_test_drugs + n_val_drugs:])

    train_rows = []
    val_rows = []
    test_rows = []
    discarded_rows = []

    for _, row in pairs_df.iterrows():
        s1 = row["structure1_id"]
        s2 = row["structure2_id"]

        in_train_s1 = s1 in train_drugs
        in_train_s2 = s2 in train_drugs
        in_val_s1 = s1 in val_drugs
        in_val_s2 = s2 in val_drugs
        in_test_s1 = s1 in test_drugs
        in_test_s2 = s2 in test_drugs

        if in_train_s1 and in_train_s2:
            train_rows.append(row)
        elif in_val_s1 and in_val_s2:
            val_rows.append(row)
        elif in_test_s1 and in_test_s2:
            test_rows.append(row)
        else:
            # Crossed pairs
            discarded_rows.append(row)

    train_df = pd.DataFrame(train_rows, columns=pairs_df.columns).reset_index(drop=True)
    val_df = pd.DataFrame(val_rows, columns=pairs_df.columns).reset_index(drop=True)
    test_df = pd.DataFrame(test_rows, columns=pairs_df.columns).reset_index(drop=True)
    discarded_df = pd.DataFrame(discarded_rows, columns=pairs_df.columns).reset_index(drop=True)

    stats = _compute_partition_stats(train_df, val_df, test_df, discarded_df, total_pairs)
    return SplitResult(
        train_pairs=train_df,
        val_pairs=val_df,
        test_pairs=test_df,
        discarded_pairs=discarded_df,
        stats=stats,
        strategy="cold_drug_s3",
        seed=seed,
    )


def save_split_result(result: SplitResult, base_dir: str | Path) -> None:
    """Save split partitions and statistics to disk."""
    out_dir = Path(base_dir) / result.strategy
    out_dir.mkdir(parents=True, exist_ok=True)

    result.train_pairs.to_parquet(out_dir / "train.parquet", index=False)
    result.val_pairs.to_parquet(out_dir / "val.parquet", index=False)
    result.test_pairs.to_parquet(out_dir / "test.parquet", index=False)
    result.discarded_pairs.to_parquet(out_dir / "discarded.parquet", index=False)

    # Also save CSV for quick viewing
    result.train_pairs.head(100).to_csv(out_dir / "train_sample.csv", index=False)

    import json
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(result.stats, f, indent=2)


def load_split_result(strategy_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load split partitions and statistics from disk."""
    p = Path(strategy_dir)
    train_df = pd.read_parquet(p / "train.parquet")
    val_df = pd.read_parquet(p / "val.parquet")
    test_df = pd.read_parquet(p / "test.parquet")
    discarded_df = pd.read_parquet(p / "discarded.parquet")

    import json
    with open(p / "stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    return train_df, val_df, test_df, discarded_df, stats


def generate_k_cold_drug_splits(
    pairs_df: pd.DataFrame,
    strategy: str = "cold_drug_s3",
    k: int = 5,
    val_drug_ratio: float = 0.15,
    test_drug_ratio: float = 0.20,
) -> List[SplitResult]:
    """Generate K distinct seed-controlled cold-drug partitions (split_seed 0..K-1)."""
    results = []
    split_fn = (
        generate_cold_drug_s3_split
        if strategy == "cold_drug_s3"
        else generate_cold_drug_s2_split
    )
    for split_seed in range(k):
        res = split_fn(
            pairs_df,
            val_drug_ratio=val_drug_ratio,
            test_drug_ratio=test_drug_ratio,
            seed=split_seed,
        )
        results.append(res)
    return results


VALID_SPLIT_SEEDS: Dict[str, range] = {
    "random": range(3),
    "cold_pair_s1": range(3),
    "cold_drug_s2": range(5),
    "cold_drug_s3": range(5),
}


def get_split(
    strategy: str,
    seed: int,
    data_dir: str | Path = "data",
    pairs_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Retrieve or generate train, val, test splits for given strategy and seed.

    Valid strategies and seeds:
      - random: 0..2
      - cold_pair_s1: 0..2
      - cold_drug_s2: 0..4
      - cold_drug_s3: 0..4

    Caches splits under data_dir/splits/<strategy>/seed_<seed>/.
    Returns (train_df, val_df, test_df).
    """
    if strategy not in VALID_SPLIT_SEEDS:
        raise ValueError(
            f"Unknown split strategy '{strategy}'. Valid: {list(VALID_SPLIT_SEEDS.keys())}"
        )
    if seed not in VALID_SPLIT_SEEDS[strategy]:
        max_seed = len(VALID_SPLIT_SEEDS[strategy]) - 1
        raise ValueError(
            f"Invalid seed {seed} for strategy '{strategy}'. Valid range: 0..{max_seed}"
        )

    base_splits_dir = Path(data_dir) / "splits"
    cache_dir = base_splits_dir / strategy / f"seed_{seed}"
    train_path = cache_dir / "train.parquet"
    val_path = cache_dir / "val.parquet"
    test_path = cache_dir / "test.parquet"

    is_custom_df = pairs_df is not None
    if not is_custom_df and train_path.is_file() and val_path.is_file() and test_path.is_file():
        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)
        test_df = pd.read_parquet(test_path)
        return train_df, val_df, test_df

    if pairs_df is None:
        pairs_file = Path(data_dir) / "processed" / "pairs.parquet"
        if not pairs_file.is_file():
            raise FileNotFoundError(f"Pairs file not found at {pairs_file}")
        pairs_df = pd.read_parquet(pairs_file)

    generators = {
        "random": generate_random_split,
        "cold_pair_s1": generate_cold_pair_s1_split,
        "cold_drug_s2": generate_cold_drug_s2_split,
        "cold_drug_s3": generate_cold_drug_s3_split,
    }

    result = generators[strategy](pairs_df, seed=seed)

    # Check headline match for seed 0 on real data
    if seed == 0 and not is_custom_df:
        headline_dir = base_splits_dir / strategy
        headline_train = headline_dir / "train.parquet"
        if headline_train.is_file():
            hl_train = pd.read_parquet(headline_train)
            hl_val = pd.read_parquet(headline_dir / "val.parquet")
            hl_test = pd.read_parquet(headline_dir / "test.parquet")
            pd.testing.assert_frame_equal(result.train_pairs, hl_train)
            pd.testing.assert_frame_equal(result.val_pairs, hl_val)
            pd.testing.assert_frame_equal(result.test_pairs, hl_test)

    # Cache split
    if not is_custom_df:
        cache_dir.mkdir(parents=True, exist_ok=True)
        result.train_pairs.to_parquet(train_path, index=False)
        result.val_pairs.to_parquet(val_path, index=False)
        result.test_pairs.to_parquet(test_path, index=False)
        result.discarded_pairs.to_parquet(cache_dir / "discarded.parquet", index=False)

        import json
        with open(cache_dir / "stats.json", "w", encoding="utf-8") as f:
            json.dump(result.stats, f, indent=2)

    return result.train_pairs, result.val_pairs, result.test_pairs
