"""Data processing, featurisation, pair tables, and split generators."""

from src.data.featurisation import (
    DEFAULT_FEAT_CONFIG,
    InvalidSmilesError,
    atom_to_feature_blocks,
    bond_to_feature_blocks,
    clean_and_canonicalize_smiles,
    load_graph,
    one_hot_encode,
    save_graph,
    smiles_to_data,
)
from src.data.ingestion import inspect_raw_dataset, load_raw_drugbank
from src.data.pair_table import SYMMETRIC_CLASS_IDS, build_pair_table, process_drug_structures
from src.data.splits import (
    VALID_SPLIT_SEEDS,
    SplitResult,
    generate_cold_drug_s2_split,
    generate_cold_drug_s3_split,
    generate_cold_pair_s1_split,
    generate_k_cold_drug_splits,
    generate_random_split,
    get_split,
    load_split_result,
    save_split_result,
)

__all__ = [
    "DEFAULT_FEAT_CONFIG",
    "InvalidSmilesError",
    "clean_and_canonicalize_smiles",
    "smiles_to_data",
    "save_graph",
    "load_graph",
    "one_hot_encode",
    "atom_to_feature_blocks",
    "bond_to_feature_blocks",
    "load_raw_drugbank",
    "inspect_raw_dataset",
    "process_drug_structures",
    "build_pair_table",
    "SYMMETRIC_CLASS_IDS",
    "SplitResult",
    "generate_random_split",
    "generate_cold_pair_s1_split",
    "generate_cold_drug_s2_split",
    "generate_cold_drug_s3_split",
    "generate_k_cold_drug_splits",
    "get_split",
    "VALID_SPLIT_SEEDS",
    "save_split_result",
    "load_split_result",
]
