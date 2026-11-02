"""End-to-end data pipeline script for DrugSafe AI Phase A (A1).

Revision 1.1 (label direction):
  - Preserves directed pairs (D1)
  - Builds unordered_pair_id from structure IDs (D2)
  - D3 duplicate handling: multilabel_pairs.csv saved
  - D4: label_map.csv carries is_symmetric + template_text
  - Task 1: ordering-artifact check run first
  - Task 6: SHA-256 hash table of splits files

Loads raw DrugBank DDI from TDC, processes drug structures, featurises molecules,
builds directed pair tables, generates splits, and outputs reports.
"""

import hashlib
import json
import sys
from pathlib import Path

# Ensure repository root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.featurisation import save_graph, smiles_to_data
from src.data.ingestion import inspect_raw_dataset, load_raw_drugbank
from src.data.pair_table import build_pair_table, process_drug_structures
from src.data.splits import (
    generate_cold_drug_s2_split,
    generate_cold_drug_s3_split,
    generate_cold_pair_s1_split,
    generate_random_split,
    save_split_result,
)
from src.utils.config import load_config
from src.utils.seed import set_seed

# ---------------------------------------------------------------------------
# Task 1: Ordering-artifact check
# ---------------------------------------------------------------------------

def run_ordering_artifact_check(df_raw: pd.DataFrame, label_map_df: pd.DataFrame) -> dict:
    """Task 1: Ordering-artifact check on raw TDC data.

    For each of the 86 classes, compute the fraction of rows where Drug1_ID < Drug2_ID
    (string comparison). Report pooled values for symmetric vs directional classes.
    Train a trivial logistic regression classifier to test whether order predicts
    symmetric vs directional class.

    Returns dict with results.
    """
    print("\n[Ordering Check] Computing Drug1_ID < Drug2_ID fractions per class...")

    label_map_df = label_map_df.copy()
    is_symmetric_map = {}
    for _, row in label_map_df.iterrows():
        is_symmetric_map[int(row["label_id"])] = (row["directionality"] == "symmetric")

    df = df_raw.copy()
    df["order_lt"] = df["Drug1_ID"] < df["Drug2_ID"]

    results_per_class = []
    for label_id in sorted(df["Y"].unique()):
        mask = df["Y"] == label_id
        sub = df[mask]
        frac = float(sub["order_lt"].mean())
        is_sym = is_symmetric_map.get(int(label_id), False)
        results_per_class.append({
            "label_id": int(label_id),
            "is_symmetric": is_sym,
            "n_rows": int(len(sub)),
            "frac_drug1_lt_drug2": round(frac, 4),
            "deviation_from_50pct": round(abs(frac - 0.5), 4),
        })

    results_df = pd.DataFrame(results_per_class)

    # Pooled values
    sym_rows = df[df["Y"].isin([r["label_id"] for r in results_per_class if r["is_symmetric"]])]
    dir_rows = df[~df["Y"].isin([r["label_id"] for r in results_per_class if r["is_symmetric"]])]

    sym_pooled = float(sym_rows["order_lt"].mean()) if len(sym_rows) > 0 else float("nan")
    dir_pooled = float(dir_rows["order_lt"].mean()) if len(dir_rows) > 0 else float("nan")

    print(f"  Symmetric classes pooled fraction (Drug1<Drug2): {sym_pooled:.4f}")
    print(f"  Directional classes pooled fraction (Drug1<Drug2): {dir_pooled:.4f}")

    # Per-class table for symmetric classes only
    sym_class_results = results_df[results_df["is_symmetric"]].copy()
    print("\n  Per-class ordering fractions for symmetric classes:")
    print(f"  {'label_id':>8} {'n_rows':>8} {'frac_lt':>10} {'deviation':>12}")
    for _, row in sym_class_results.iterrows():
        print(f"  {int(row['label_id']):>8} {int(row['n_rows']):>8} {row['frac_drug1_lt_drug2']:>10.4f} {row['deviation_from_50pct']:>12.4f}")

    # Trivial logistic regression: feature = (Drug1_ID < Drug2_ID), numeric ID parts, target = symmetric/directional
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score

        def _extract_num(did: str) -> float:
            """Extract numeric portion from a drug ID like DB01234."""
            import re
            nums = re.findall(r"\d+", did)
            return float(nums[0]) if nums else 0.0

        df_feat = df.copy()
        df_feat["order_lt_int"] = df_feat["order_lt"].astype(int)
        df_feat["num1"] = df_feat["Drug1_ID"].apply(_extract_num)
        df_feat["num2"] = df_feat["Drug2_ID"].apply(_extract_num)
        df_feat["target"] = df_feat["Y"].apply(lambda y: 1 if is_symmetric_map.get(int(y), False) else 0)

        X = df_feat[["order_lt_int", "num1", "num2"]].values
        y_target = df_feat["target"].values

        # Majority baseline
        majority_class = int(np.bincount(y_target).argmax())
        majority_acc = float((y_target == majority_class).mean())

        clf = LogisticRegression(max_iter=200, random_state=42)
        clf.fit(X, y_target)
        preds = clf.predict(X)
        lr_acc = accuracy_score(y_target, preds)

        print(f"\n  Trivial LR classifier (order+numeric IDs) -> accuracy: {lr_acc:.4f}")
        print(f"  Majority baseline accuracy: {majority_acc:.4f}")
        print(f"  Delta over majority: {lr_acc - majority_acc:+.4f}")
        clf_result = {"lr_accuracy": round(lr_acc, 4), "majority_accuracy": round(majority_acc, 4)}
    except ImportError:
        print("  scikit-learn not available; skipping classifier.")
        clf_result = {}

    # Decide mitigation (Task 1 rule: if symmetric pooled deviates from 50% by >10pp)
    mitigation_needed = abs(sym_pooled - 0.5) > 0.10 if not np.isnan(sym_pooled) else False
    if mitigation_needed:
        print(
            f"\n  [WARNING] Symmetric-class pooled order = {sym_pooled:.4f} deviates from 50% by "
            f"{abs(sym_pooled - 0.5):.4f} (>10pp threshold). "
            "Mitigation: for symmetric-class pairs, stored order will be set from SHA-256 of unordered_pair_id."
        )
    else:
        print(
            f"\n  [OK] Symmetric-class pooled order = {sym_pooled:.4f}; deviation {abs(sym_pooled - 0.5):.4f} "
            "<= 10pp -- no mitigation required."
        )

    return {
        "sym_pooled_frac": round(sym_pooled, 4),
        "dir_pooled_frac": round(dir_pooled, 4),
        "sym_deviation": round(abs(sym_pooled - 0.5), 4),
        "mitigation_triggered": mitigation_needed,
        "per_class": results_per_class,
        "classifier": clf_result,
    }


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_splits_hash_table(splits_dir: Path) -> pd.DataFrame:
    """Task 6: SHA-256 table of every file in data/splits/ from two PYTHONHASHSEED runs."""
    rows = []
    for parquet_file in sorted(splits_dir.rglob("*.parquet")):
        rel = str(parquet_file.relative_to(splits_dir))
        digest = _sha256_file(parquet_file)
        rows.append({"file": rel, "sha256": digest})
    for json_file in sorted(splits_dir.rglob("*.json")):
        rel = str(json_file.relative_to(splits_dir))
        digest = _sha256_file(json_file)
        rows.append({"file": rel, "sha256": digest})
    return pd.DataFrame(rows)


def run_pipeline(config_path: str = "configs/data.yaml") -> None:
    """Run Phase A data ingestion, featurisation, pair processing, and split generation."""
    print("=" * 60)
    print("DrugSafe AI - Phase A Milestone A1.2 Data Pipeline (Rev 1.1)")
    print("=" * 60)

    cfg = load_config(config_path)
    seed = cfg.get("seed", 42)
    set_seed(seed)

    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    graphs_dir = Path(cfg["paths"]["graphs_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])

    processed_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ingestion
    print("\n[Step 1/6] Ingesting DrugBank DDI dataset via PyTDC...")
    df_raw = load_raw_drugbank(raw_dir)
    raw_stats = inspect_raw_dataset(df_raw)
    print(f"  Raw rows: {raw_stats['num_raw_rows']}")
    print(f"  Columns: {raw_stats['columns']}")
    print(f"  Unique drugs: {raw_stats['num_unique_drugs']}")
    print(f"  Raw classes: {raw_stats['num_classes']} (labels {raw_stats['min_label']}..{raw_stats['max_label']})")
    print(f"  Duplicate unordered pairs in raw: {raw_stats['raw_duplicate_unordered_pairs']}")

    # Load label_map.csv for ordering check
    label_map_csv_path = processed_dir / "label_map.csv"
    if label_map_csv_path.is_file():
        label_map_df_existing = pd.read_csv(label_map_csv_path)
    else:
        label_map_df_existing = pd.DataFrame(columns=["label_id", "description", "directionality"])

    # Task 1: Ordering-artifact check (before processing)
    print("\n[Task 1] Ordering-artifact check on raw TDC data...")
    ordering_results = run_ordering_artifact_check(df_raw, label_map_df_existing)
    ordering_check_path = processed_dir / "ordering_check.json"
    with open(ordering_check_path, "w", encoding="utf-8") as f:
        json.dump(ordering_results, f, indent=2)
    print(f"  Ordering check results saved to {ordering_check_path}")

    # 2. Structure processing & exclusion report
    print("\n[Step 2/6] Cleaning SMILES, stripping salts, canonicalising structures...")
    drugs1 = df_raw[["Drug1_ID", "Drug1"]].rename(columns={"Drug1_ID": "drug_id", "Drug1": "smiles"})
    drugs2 = df_raw[["Drug2_ID", "Drug2"]].rename(columns={"Drug2_ID": "drug_id", "Drug2": "smiles"})
    raw_drugs = pd.concat([drugs1, drugs2]).drop_duplicates().reset_index(drop=True)

    drugs_df, exclusions_df, drug_to_struct, drug_to_canon = process_drug_structures(raw_drugs)
    print(f"  Valid drugs retained: {len(drugs_df)}")
    print(f"  Unique canonical structures: {drugs_df['structure_id'].nunique()}")
    print(f"  Excluded unparsable drugs: {len(exclusions_df)}")

    # Save exclusion report
    exclusions_df.to_csv(processed_dir / "exclusion_report.csv", index=False)
    drugs_df.to_parquet(processed_dir / "drugs.parquet", index=False)
    drugs_df.to_csv(processed_dir / "drugs.csv", index=False)

    # 3. Featurisation and graph caching
    print("\n[Step 3/6] Featurising unique molecular structures into PyG Data objects...")
    feat_cfg = load_config("configs/featurisation.yaml")
    unique_structs = drugs_df[["structure_id", "canonical_smiles"]].drop_duplicates()

    cached_count = 0
    for _, row in tqdm(unique_structs.iterrows(), total=len(unique_structs), desc="Caching graphs"):
        s_id = row["structure_id"]
        c_smi = row["canonical_smiles"]
        graph_path = graphs_dir / f"{s_id}.pt"
        if not graph_path.is_file():
            data = smiles_to_data(c_smi, feat_cfg, canonical_smiles_override=c_smi)
            save_graph(data, graph_path)
            cached_count += 1

    print(f"  Cached {len(unique_structs)} molecular graphs to {graphs_dir}")

    # 4. Pair table processing (D1–D4)
    print("\n[Step 4/6] Building directed pair table (Revision 1.1: D1–D4)...")
    raw_pairs = df_raw[["Drug1_ID", "Drug2_ID", "Y"]].rename(
        columns={"Drug1_ID": "drug1_id", "Drug2_ID": "drug2_id", "Y": "label"}
    )
    sym_seed = str(cfg.get("seed", 42))
    pairs_df, multilabel_pairs_df, struct_ml_df, label_map, pair_stats = build_pair_table(
        raw_pairs, drug_to_struct, sym_seed=sym_seed
    )

    pairs_df.to_parquet(processed_dir / "pairs.parquet", index=False)
    pairs_df.to_csv(processed_dir / "pairs.csv", index=False)

    # D3b: save multilabel pairs
    multilabel_pairs_df.to_csv(processed_dir / "multilabel_pairs.csv", index=False)
    struct_ml_df.to_csv(processed_dir / "struct_multilabel_pairs.csv", index=False)

    # D4: enrich label_map.csv with is_symmetric + template_text
    if label_map_csv_path.is_file():
        lm_df = pd.read_csv(label_map_csv_path)
        lm_df["is_symmetric"] = lm_df["directionality"] == "symmetric"
        # template_text = description (already has #Drug1 and #Drug2 placeholders)
        lm_df["template_text"] = lm_df["description"]
        lm_df.to_csv(label_map_csv_path, index=False)
        print("  label_map.csv updated with is_symmetric + template_text")

    with open(processed_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    with open(processed_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(pair_stats, f, indent=2)

    print(f"  Directed pairs retained: {len(pairs_df)}")
    print(f"  Unique drugs in pairs: {pair_stats['final_num_unique_drugs']}")
    print(f"  Unique structures in pairs: {pair_stats['final_num_unique_structures']}")
    print(f"  Classes: {pair_stats['num_classes']} (reindexed to 0..{pair_stats['num_classes']-1})")
    print(f"  Multilabel directed drug pairs removed: {pair_stats['multilabel_directed_drug_pairs_removed']}")
    print(f"  Struct-level multilabel directed pairs removed: {pair_stats['struct_multilabel_directed_keys_removed']}")
    print(f"  Self-pairs removed: drug={pair_stats['self_drug_pairs_count']}, structure={pair_stats['self_structure_pairs_count']}")
    print(f"  Class imbalance ratio: {pair_stats['imbalance_ratio']:.2f}")
    sym_proc = pairs_df[pairs_df["is_symmetric"]]
    pooled_proc = (sym_proc["drug1_id"] < sym_proc["drug2_id"]).mean() if len(sym_proc) > 0 else 0.0
    print(f"  Post-mitigation symmetric pooled fraction (Drug1<Drug2): {pooled_proc:.4f} (target ~0.50)")

    # 5. Split generation (headline = seed 0; all K=5 partitions)
    print("\n[Step 5/6] Generating reproducible train/val/test splits (Random, S1, S2, S3)...")
    split_cfg = cfg.get("splitting", {})
    ratios = split_cfg.get("ratios", {"train": 0.70, "val": 0.10, "test": 0.20})
    cold_drug_cfg = split_cfg.get("cold_drug", {"val_drug_ratio": 0.15, "test_drug_ratio": 0.20})

    # Headline splits at seed=0 (S2 and S3)
    print("  Generating Random split (seed=0)...")
    res_rand = generate_random_split(
        pairs_df,
        train_ratio=ratios["train"],
        val_ratio=ratios["val"],
        test_ratio=ratios["test"],
        seed=0,
    )
    save_split_result(res_rand, splits_dir)

    print("  Generating Cold-Pair S1 split (seed=0)...")
    res_s1 = generate_cold_pair_s1_split(
        pairs_df,
        train_ratio=ratios["train"],
        val_ratio=ratios["val"],
        test_ratio=ratios["test"],
        seed=0,
    )
    save_split_result(res_s1, splits_dir)

    print("  Generating Cold-Drug S2 headline (seed=0) + K=5 seeds...")
    res_s2_all = []
    for k_seed in range(5):
        r = generate_cold_drug_s2_split(
            pairs_df,
            val_drug_ratio=cold_drug_cfg["val_drug_ratio"],
            test_drug_ratio=cold_drug_cfg["test_drug_ratio"],
            seed=k_seed,
        )
        res_s2_all.append(r)
        if k_seed == 0:
            save_split_result(r, splits_dir)

    print("  Generating Cold-Drug S3 headline (seed=0) + K=5 seeds...")
    res_s3_all = []
    for k_seed in range(5):
        r = generate_cold_drug_s3_split(
            pairs_df,
            val_drug_ratio=cold_drug_cfg["val_drug_ratio"],
            test_drug_ratio=cold_drug_cfg["test_drug_ratio"],
            seed=k_seed,
        )
        res_s3_all.append(r)
        if k_seed == 0:
            save_split_result(r, splits_dir)

    # Save K=5 stats summary
    def _k_stats_summary(results: list, strategy: str) -> dict:
        trains = [r.stats["num_train_pairs"] for r in results]
        vals = [r.stats["num_val_pairs"] for r in results]
        tests = [r.stats["num_test_pairs"] for r in results]
        discs = [r.stats["num_discarded_pairs"] for r in results]
        n_cls_test = [r.stats.get("num_classes_in_test", 0) for r in results]
        return {
            "strategy": strategy,
            "seeds": list(range(len(results))),
            "train_mean": float(np.mean(trains)),
            "train_std": float(np.std(trains)),
            "val_mean": float(np.mean(vals)),
            "val_std": float(np.std(vals)),
            "test_mean": float(np.mean(tests)),
            "test_std": float(np.std(tests)),
            "discarded_mean": float(np.mean(discs)),
            "discarded_std": float(np.std(discs)),
            "num_classes_in_test_mean": float(np.mean(n_cls_test)),
            "per_seed": [
                {
                    "seed": i,
                    "train": r.stats["num_train_pairs"],
                    "val": r.stats["num_val_pairs"],
                    "test": r.stats["num_test_pairs"],
                    "discarded": r.stats["num_discarded_pairs"],
                    "num_classes_in_test": r.stats.get("num_classes_in_test", 0),
                }
                for i, r in enumerate(results)
            ],
        }

    k5_stats = {
        "cold_drug_s2": _k_stats_summary(res_s2_all, "cold_drug_s2"),
        "cold_drug_s3": _k_stats_summary(res_s3_all, "cold_drug_s3"),
    }
    with open(processed_dir / "k5_split_stats.json", "w", encoding="utf-8") as f:
        json.dump(k5_stats, f, indent=2)

    print("\n  K=5 S2 summary:")
    for ps in k5_stats["cold_drug_s2"]["per_seed"]:
        print(f"    seed={ps['seed']}: train={ps['train']}, val={ps['val']}, test={ps['test']}, "
              f"discarded={ps['discarded']}, classes_in_test={ps['num_classes_in_test']}")
    s2 = k5_stats["cold_drug_s2"]
    print(f"    mean±std test: {s2['test_mean']:.0f} ± {s2['test_std']:.0f}")

    print("\n  K=5 S3 summary:")
    for ps in k5_stats["cold_drug_s3"]["per_seed"]:
        print(f"    seed={ps['seed']}: train={ps['train']}, val={ps['val']}, test={ps['test']}, "
              f"discarded={ps['discarded']}, classes_in_test={ps['num_classes_in_test']}")
    s3 = k5_stats["cold_drug_s3"]
    print(f"    mean±std test: {s3['test_mean']:.0f} ± {s3['test_std']:.0f}")

    # 6. SHA-256 hash table (Task 6)
    print("\n[Task 6] Computing SHA-256 hash table of data/splits/...")
    hash_df = compute_splits_hash_table(splits_dir)
    hash_csv_path = processed_dir / "splits_sha256.csv"
    hash_df.to_csv(hash_csv_path, index=False)
    print(f"  Hash table saved to {hash_csv_path}")
    print(f"\n  {'File':<50} SHA-256")
    print(f"  {'-'*50} {'-'*64}")
    for _, row in hash_df.iterrows():
        print(f"  {row['file']:<50} {row['sha256']}")

    print("\nAll splits generated and saved under data/splits/ successfully!")
    print("Pipeline run complete (A1.2 / Revision 1.1).")


if __name__ == "__main__":
    run_pipeline()
