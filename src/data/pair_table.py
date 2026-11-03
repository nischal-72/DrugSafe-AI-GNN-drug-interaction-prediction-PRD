"""Pair table construction, structure grouping, and label reindexing.

Revision 1.1 (label direction) — Decisions D1-D4 implemented:
D1. Pairs are DIRECTED exactly as in TDC: (drug1_id, drug2_id, label). IDs are never
    swapped or sorted. Drug1 occupies the #Drug1 slot of the label template.
D2. unordered_pair_id is built from the two STRUCTURE IDs (min, max). Used as the
    leakage unit for random and cold-pair splits.
D3. Duplicate handling:
    a) Reverse-direction pairs (A,B)->x and (B,A)->y are two valid samples.
    b) Same directed pair with different labels → multi-label; removed from the
       single-label dataset and saved to multilabel_pairs.csv.
    c) Same directed pair, same label → keep one.
    d) Structure-level duplicates: same directed structure pair (s1,s2) same label
       → keep one; different labels → multi-label at structure level (reported).
    e) Structure-level self-pairs removed.
D4. label_map.csv carries is_symmetric and template_text columns.
    The pairs table carries the is_symmetric flag.

Revision 1.2 (symmetric-order mitigation) — Milestone A1.3:
For symmetric-class rows, (drug1_id, drug2_id) is stored in a deterministic order
derived from SHA-256(f"{seed}|{unordered_pair_id}").  The first byte's LSB selects
whether the lexicographically-smaller structure ID goes first (even) or second (odd).
This is applied BEFORE splitting so all downstream files are consistent.
Directional rows are NEVER reordered (D1 is unaffected).
unordered_pair_id remains min|max and is unchanged.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from rdkit import Chem

from src.data.featurisation import clean_and_canonicalize_smiles, InvalidSmilesError

# The 7 symmetric interaction class IDs (1-based, as in TDC / label_map.csv)
SYMMETRIC_CLASS_IDS: frozenset = frozenset({31, 33, 42, 49, 50, 56, 66})

# Default seed string for symmetric-order SHA-256 hashing (matches configs/data.yaml seed)
_DEFAULT_SYM_SEED: str = "42"


def _sym_order_for_pair(
    drug1_id: str,
    drug2_id: str,
    struct1_id: str,
    struct2_id: str,
    unordered_pair_id: str,
    seed: str = _DEFAULT_SYM_SEED,
) -> Tuple[str, str, str, str]:
    """Return deterministic (drug1, drug2, struct1, struct2) ordering for a symmetric pair.

    Decision: SHA-256(f"{seed}|{unordered_pair_id}"). If the first byte's integer
    value is even, place the drug whose structure_id is the lexicographic minimum
    first; if odd, place the maximum-structure drug first.

    This guarantees:
    - Identical output regardless of the input order of the two drugs.
    - Stable across Python versions and PYTHONHASHSEED values.
    - unordered_pair_id (min|max of structure IDs) is never altered.
    """
    key = f"{seed}|{unordered_pair_id}"
    first_byte = hashlib.sha256(key.encode()).digest()[0]
    # Determine which drug has the lex-smaller structure ID
    if struct1_id <= struct2_id:
        min_drug, max_drug = drug1_id, drug2_id
        min_struct, max_struct = struct1_id, struct2_id
    else:
        min_drug, max_drug = drug2_id, drug1_id
        min_struct, max_struct = struct2_id, struct1_id

    if first_byte % 2 == 0:
        return (min_drug, max_drug, min_struct, max_struct)
    else:
        return (max_drug, min_drug, max_struct, min_struct)


def process_drug_structures(
    drugs_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str], Dict[str, str]]:
    """Clean and canonicalise SMILES, assign structure IDs, and record exclusions.

    Args:
        drugs_df: DataFrame with ['drug_id', 'smiles'].

    Returns:
        Tuple of:
            - processed_drugs_df: ['drug_id', 'smiles', 'canonical_smiles', 'structure_id']
            - exclusion_report_df: ['drug_id', 'smiles', 'reason']
            - drug_to_structure: dict mapping drug_id -> structure_id
            - drug_to_canonical_smiles: dict mapping drug_id -> canonical_smiles
    """
    valid_records = []
    exclusions = []

    canon_to_drugs: Dict[str, List[str]] = {}

    for _, row in drugs_df.iterrows():
        drug_id = str(row["drug_id"]).strip()
        smiles = str(row["smiles"]).strip()

        try:
            canon_smi, _ = clean_and_canonicalize_smiles(smiles)
            valid_records.append({"drug_id": drug_id, "smiles": smiles, "canonical_smiles": canon_smi})
            canon_to_drugs.setdefault(canon_smi, []).append(drug_id)
        except InvalidSmilesError as err:
            exclusions.append({"drug_id": drug_id, "smiles": smiles, "reason": str(err)})
        except Exception as err:
            exclusions.append({"drug_id": drug_id, "smiles": smiles, "reason": f"Unexpected error: {err}"})

    exclusion_report_df = pd.DataFrame(exclusions)
    if exclusion_report_df.empty:
        exclusion_report_df = pd.DataFrame(columns=["drug_id", "smiles", "reason"])

    # Assign deterministic structure IDs sorted by canonical SMILES
    sorted_canons = sorted(canon_to_drugs.keys())
    canon_to_struct_id = {c: f"S_{i:04d}" for i, c in enumerate(sorted_canons)}

    processed_drugs = []
    drug_to_structure = {}
    drug_to_canon = {}

    for rec in valid_records:
        struct_id = canon_to_struct_id[rec["canonical_smiles"]]
        rec["structure_id"] = struct_id
        processed_drugs.append(rec)
        drug_to_structure[rec["drug_id"]] = struct_id
        drug_to_canon[rec["drug_id"]] = rec["canonical_smiles"]

    processed_drugs_df = pd.DataFrame(processed_drugs)
    return processed_drugs_df, exclusion_report_df, drug_to_structure, drug_to_canon


def build_pair_table(
    raw_pairs_df: pd.DataFrame,
    drug_to_structure: Dict[str, str],
    raw_drugs_df: Optional[pd.DataFrame] = None,
    symmetric_class_ids: Optional[frozenset] = None,
    sym_seed: str = _DEFAULT_SYM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Build directed pair table per D1-D4; eliminate self-pairs; resolve duplicates.

    D1: Preserve drug order exactly as in input for directional classes. Never sort
        or swap IDs for directional rows.
    D2: unordered_pair_id = f"{min(s1,s2)}|{max(s1,s2)}" (structure IDs).
    D3: Directed duplicate resolution:
        - (A,B,x) and (B,A,y) -> two valid samples (x may == y).
        - (A,B,x) and (A,B,y) with x!=y -> multi-label (removed from single-label).
        - (A,B,x) and (A,B,x) -> keep one.
        Structure-level analogue applied after drug->structure mapping.
    D4: is_symmetric carried on each row.
    A1.3: For symmetric-class rows, stored (drug1_id, drug2_id) is set by
        SHA-256(f"{sym_seed}|{unordered_pair_id}") so that the order is
        deterministic regardless of input order and PYTHONHASHSEED.
        Applied AFTER deduplication and BEFORE splitting.

    Args:
        raw_pairs_df: DataFrame with ['Drug1_ID', 'Drug2_ID', 'Y'] or ['drug1_id', 'drug2_id', 'label'].
        drug_to_structure: Dict mapping drug_id -> structure_id.
        raw_drugs_df: Unused; kept for API compatibility.
        symmetric_class_ids: Set of original (TDC) label integers that are symmetric.
                             Defaults to SYMMETRIC_CLASS_IDS.
        sym_seed: Seed string for SHA-256 symmetric ordering. Defaults to 'drugsafe_v1'.

    Returns:
        Tuple of:
            - processed_pairs_df: directed pairs with 'unordered_pair_id', 'is_symmetric'
            - multilabel_pairs_df: pairs removed due to conflicting labels
            - struct_multilabel_df: structure-level multi-label pairs
            - label_map: dict with forward/reverse label mappings
            - stats: summary statistics dict
    """
    if symmetric_class_ids is None:
        symmetric_class_ids = SYMMETRIC_CLASS_IDS

    # --- Column normalisation ---
    col_map = {}
    for col in raw_pairs_df.columns:
        c_lower = col.lower()
        if "drug1" in c_lower:
            col_map[col] = "drug1_id"
        elif "drug2" in c_lower:
            col_map[col] = "drug2_id"
        elif c_lower in ("y", "label"):
            col_map[col] = "original_label"

    df = raw_pairs_df.rename(columns=col_map).copy()
    df["drug1_id"] = df["drug1_id"].astype(str).str.strip()
    df["drug2_id"] = df["drug2_id"].astype(str).str.strip()

    total_raw_pairs = len(df)

    # Drug-level self-pairs (same drug_id)
    self_drug_mask = df["drug1_id"] == df["drug2_id"]
    self_drug_pairs_count = int(self_drug_mask.sum())
    df = df[~self_drug_mask].copy()

    # Exclude pairs with unparsable drugs
    valid_mask = df["drug1_id"].isin(drug_to_structure) & df["drug2_id"].isin(drug_to_structure)
    pairs_with_excluded_drugs = int((~valid_mask).sum())
    df = df[valid_mask].copy()

    # Add structure IDs — D1: preserve direction (drug1->structure1, drug2->structure2)
    df["structure1_id"] = df["drug1_id"].map(drug_to_structure)
    df["structure2_id"] = df["drug2_id"].map(drug_to_structure)

    # Remove structure-level self-pairs (D3e)
    self_struct_mask = df["structure1_id"] == df["structure2_id"]
    self_struct_pairs_count = int(self_struct_mask.sum())
    df = df[~self_struct_mask].copy()

    # is_symmetric flag from original label (D4)
    df["is_symmetric"] = df["original_label"].isin(symmetric_class_ids)

    # --- D3: Drug-level directed deduplication ---
    # Key: (drug1_id, drug2_id) — directed, order matters
    directed_key = list(zip(df["drug1_id"], df["drug2_id"]))
    df["_directed_key"] = directed_key

    # Find directed pairs with multiple distinct labels -> multilabel
    label_by_directed = df.groupby("_directed_key")["original_label"].apply(set)
    multilabel_directed_keys = set(k for k, lbls in label_by_directed.items() if len(lbls) > 1)

    multilabel_pairs_df = df[df["_directed_key"].isin(multilabel_directed_keys)].copy()
    total_multilabel_drug_rows = len(multilabel_pairs_df)

    # Keep only single-label directed pairs
    df = df[~df["_directed_key"].isin(multilabel_directed_keys)].copy()
    # Deduplicate same directed pair, same label (D3c)
    df = df.drop_duplicates(subset=["_directed_key", "original_label"], keep="first").copy()
    df = df.drop(columns=["_directed_key"])

    # --- D3d: Structure-level directed deduplication ---
    # After mapping drugs to structures, (s1,s2) directed key may collapse multiple drug pairs
    df["_struct_directed_key"] = list(zip(df["structure1_id"], df["structure2_id"]))

    struct_label_by_key = df.groupby("_struct_directed_key")["original_label"].apply(set)
    struct_multilabel_keys = set(k for k, lbls in struct_label_by_key.items() if len(lbls) > 1)

    struct_multilabel_df = df[df["_struct_directed_key"].isin(struct_multilabel_keys)].copy()
    struct_multilabel_count = len(struct_multilabel_keys)

    # Remove structure-level multilabels from single-label dataset
    df = df[~df["_struct_directed_key"].isin(struct_multilabel_keys)].copy()
    # Deduplicate same directed structure pair, same label
    before_struct_dedup = len(df)
    df = df.drop_duplicates(subset=["_struct_directed_key", "original_label"], keep="first").copy()
    struct_dup_removed = before_struct_dedup - len(df)
    df = df.drop(columns=["_struct_directed_key"])

    # --- D2: unordered_pair_id from structure IDs (min, max) ---
    df["unordered_pair_id"] = df.apply(
        lambda r: f"{min(r['structure1_id'], r['structure2_id'])}|{max(r['structure1_id'], r['structure2_id'])}",
        axis=1,
    )
    if not struct_multilabel_df.empty:
        struct_multilabel_df["unordered_pair_id"] = struct_multilabel_df.apply(
            lambda r: f"{min(r['structure1_id'], r['structure2_id'])}|{max(r['structure1_id'], r['structure2_id'])}",
            axis=1,
        )

    # --- A1.3: Symmetric-order mitigation ---
    # For symmetric-class rows, rewrite (drug1_id, drug2_id, structure1_id, structure2_id)
    # to a deterministic order based on SHA-256(sym_seed|unordered_pair_id).
    # unordered_pair_id is unchanged. Directional rows are never touched.
    sym_mask = df["is_symmetric"]
    if sym_mask.any():
        reordered = df[sym_mask].apply(
            lambda r: _sym_order_for_pair(
                r["drug1_id"],
                r["drug2_id"],
                r["structure1_id"],
                r["structure2_id"],
                r["unordered_pair_id"],
                seed=sym_seed,
            ),
            axis=1,
        )
        df.loc[sym_mask, "drug1_id"] = [t[0] for t in reordered]
        df.loc[sym_mask, "drug2_id"] = [t[1] for t in reordered]
        df.loc[sym_mask, "structure1_id"] = [t[2] for t in reordered]
        df.loc[sym_mask, "structure2_id"] = [t[3] for t in reordered]

    # --- Reindex labels to 0..C-1 ---
    unique_labels = sorted(df["original_label"].unique().tolist())
    num_classes = len(unique_labels)
    orig_to_idx = {int(orig): int(idx) for idx, orig in enumerate(unique_labels)}
    idx_to_orig = {int(idx): int(orig) for idx, orig in enumerate(unique_labels)}

    df["label"] = df["original_label"].map(orig_to_idx)

    label_map = {
        "num_classes": num_classes,
        "original_to_reindexed": orig_to_idx,
        "reindexed_to_original": idx_to_orig,
    }

    # --- Final columns (D4: include is_symmetric, unordered_pair_id, original_label) ---
    processed_pairs_df = df[[
        "drug1_id", "drug2_id", "structure1_id", "structure2_id",
        "unordered_pair_id", "is_symmetric", "original_label", "label",
    ]].copy()

    # --- Stats ---
    class_counts = processed_pairs_df["label"].value_counts().sort_index().to_dict()
    imbalance_ratio = (
        float(max(class_counts.values()) / min(class_counts.values()))
        if class_counts
        else 0.0
    )

    unique_drugs_in_pairs = set(processed_pairs_df["drug1_id"]).union(set(processed_pairs_df["drug2_id"]))
    unique_structs_in_pairs = set(processed_pairs_df["structure1_id"]).union(set(processed_pairs_df["structure2_id"]))

    # Clean multilabel DF for export
    if not multilabel_pairs_df.empty:
        ml_export_cols = [c for c in multilabel_pairs_df.columns if c != "_directed_key"]
        multilabel_pairs_df = multilabel_pairs_df[ml_export_cols].copy()

    stats = {
        "total_raw_pairs": total_raw_pairs,
        "self_drug_pairs_count": self_drug_pairs_count,
        "self_structure_pairs_count": self_struct_pairs_count,
        "pairs_with_excluded_drugs": pairs_with_excluded_drugs,
        "multilabel_directed_drug_pairs_removed": len(multilabel_directed_keys),
        "multilabel_directed_drug_rows_removed": total_multilabel_drug_rows,
        "struct_multilabel_directed_keys_removed": struct_multilabel_count,
        "struct_level_same_label_dups_removed": struct_dup_removed,
        "final_num_pairs": int(len(processed_pairs_df)),
        "final_num_unique_drugs": int(len(unique_drugs_in_pairs)),
        "final_num_unique_structures": int(len(unique_structs_in_pairs)),
        "num_classes": num_classes,
        "class_counts": {int(k): int(v) for k, v in class_counts.items()},
        "imbalance_ratio": imbalance_ratio,
    }

    return processed_pairs_df, multilabel_pairs_df, struct_multilabel_df, label_map, stats
