"""Data processing, featurisation, pair tables, and split generators."""

from src.data.featurisation import (
    DEFAULT_FEAT_CONFIG,
    InvalidSmilesError,
    clean_and_canonicalize_smiles,
    smiles_to_data,
    save_graph,
    load_graph,
    one_hot_encode,
    atom_to_feature_blocks,
    bond_to_feature_blocks,
)
from src.data.ingestion import load_raw_drugbank, inspect_raw_dataset
from src.data.pair_table import process_drug_structures, build_pair_table, SYMMETRIC_CLASS_IDS
from src.data.splits import (
    SplitResult,
    generate_random_split,
    generate_cold_pair_s1_split,
    generate_cold_drug_s2_split,
    generate_cold_drug_s3_split,
    generate_k_cold_drug_splits,
    save_split_result,
    load_split_result,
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
    "save_split_result",
    "load_split_result",
]
