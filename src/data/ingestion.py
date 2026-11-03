"""Data ingestion module for DrugBank DDI dataset via PyTDC."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import pandas as pd
from tdc.multi_pred import DDI

from src.utils.seed import set_seed


def load_raw_drugbank(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Download or load cached DrugBank DDI dataset via PyTDC.

    Args:
        raw_dir: Path to directory where raw TDC files are cached.

    Returns:
        DataFrame containing columns: Drug1_ID, Drug1, Drug2_ID, Drug2, Y.
    """
    path = Path(raw_dir)
    path.mkdir(parents=True, exist_ok=True)
    ddi = DDI(name="DrugBank", path=str(path))
    df = ddi.get_data()
    return df


def inspect_raw_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Inspect raw DrugBank DDI DataFrame and compute summary metrics.

    Args:
        df: Raw DataFrame from TDC.

    Returns:
        Dictionary of raw dataset statistics.
    """
    drugs1 = df[["Drug1_ID", "Drug1"]].rename(columns={"Drug1_ID": "drug_id", "Drug1": "smiles"})
    drugs2 = df[["Drug2_ID", "Drug2"]].rename(columns={"Drug2_ID": "drug_id", "Drug2": "smiles"})
    all_drugs = pd.concat([drugs1, drugs2]).drop_duplicates()

    # Self pairs in raw data
    self_pairs = int((df["Drug1_ID"] == df["Drug2_ID"]).sum())

    # Unordered pairs and duplicates
    unordered = df.apply(lambda r: tuple(sorted([r["Drug1_ID"], r["Drug2_ID"]])), axis=1)
    dup_pair_count = int(len(unordered) - unordered.nunique())

    # Label statistics
    unique_labels = sorted(df["Y"].unique().tolist())
    val_counts = df["Y"].value_counts().to_dict()
    imbalance_ratio = float(max(val_counts.values()) / min(val_counts.values()))

    stats = {
        "num_raw_rows": int(len(df)),
        "columns": df.columns.tolist(),
        "num_unique_drugs": int(len(all_drugs)),
        "num_classes": int(len(unique_labels)),
        "min_label": int(min(unique_labels)),
        "max_label": int(max(unique_labels)),
        "raw_self_pairs": self_pairs,
        "raw_duplicate_unordered_pairs": dup_pair_count,
        "class_counts": {int(k): int(v) for k, v in val_counts.items()},
        "imbalance_ratio": imbalance_ratio,
    }
    return stats
