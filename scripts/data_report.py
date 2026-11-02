"""Generates comprehensive data report results/data_report.md."""

import json
import sys
from pathlib import Path

# Ensure repository root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pandas as pd


def generate_data_report(
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    output_path: str | Path = "results/data_report.md",
) -> str:
    """Generate markdown data report detailing dataset stats, exclusions, class distribution, and splits."""
    proc_path = Path(processed_dir)
    splits_path = Path(splits_dir)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset stats
    with open(proc_path / "dataset_stats.json", "r", encoding="utf-8") as f:
        dataset_stats = json.load(f)

    with open(proc_path / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)

    drugs_df = pd.read_parquet(proc_path / "drugs.parquet")
    exclusions_df = pd.read_csv(proc_path / "exclusion_report.csv")

    # 2. Load split stats
    split_stats = {}
    strategies = ["random", "cold_pair_s1", "cold_drug_s2", "cold_drug_s3"]
    for strat in strategies:
        s_file = splits_path / strat / "stats.json"
        if s_file.is_file():
            with open(s_file, "r", encoding="utf-8") as f:
                split_stats[strat] = json.load(f)

    # 3. Format markdown content
    md_lines = []
    md_lines.append("# DrugSafe AI — Dataset & Pipeline Report")
    md_lines.append("\n*Generated automatically by `scripts/data_report.py` for Phase A (Milestone A1)*\n")

    md_lines.append("## 1. Dataset Overview & Ingestion Summary")
    md_lines.append("- **Raw Ingest Source:** TDC DrugBank DDI Benchmark (`DDI(name='DrugBank')`)")
    md_lines.append(f"- **Raw Dataset Rows:** {dataset_stats['total_raw_pairs']:,}")
    md_lines.append(f"- **Total Drugs Parsed:** {len(drugs_df):,} valid drugs (from {len(drugs_df) + len(exclusions_df):,} raw entries)")
    md_lines.append(f"- **Unique Canonical Structures:** {dataset_stats['final_num_unique_structures']:,}")
    md_lines.append(f"- **Processed Canonical Pairs:** {dataset_stats['final_num_pairs']:,}")
    md_lines.append(f"- **Total Interaction Classes:** {dataset_stats['num_classes']} (reindexed to `0..{dataset_stats['num_classes']-1}`)")
    md_lines.append(f"- **Class Imbalance Ratio (Max / Min):** {dataset_stats['imbalance_ratio']:,.2f}")

    md_lines.append("\n## 2. Exclusion Report & Preprocessing Integrity")
    if not exclusions_df.empty:
        md_lines.append("| Drug ID | Reason | Raw SMILES |")
        md_lines.append("| --- | --- | --- |")
        for _, row in exclusions_df.iterrows():
            md_lines.append(f"| `{row['drug_id']}` | {row['reason']} | `{row['smiles']}` |")
        md_lines.append(f"\n- **Excluded Molecules:** {len(exclusions_df)}")
        md_lines.append(f"- **Pairs Dropped Due to Excluded Drugs:** {dataset_stats['pairs_with_excluded_drugs']}")
    else:
        md_lines.append("No molecules excluded. All structures parsed successfully.")

    md_lines.append("\n## 3. Pair Deduplication and Conflict Resolution")
    md_lines.append(f"- **Self-Pairs Removed (Drug Level):** {dataset_stats.get('self_drug_pairs_count', 0)}")
    md_lines.append(f"- **Self-Pairs Removed (Structure Level):** {dataset_stats.get('self_structure_pairs_count', 0)}")
    md_lines.append(f"- **Multi-label Directed Drug Pairs Removed:** {dataset_stats.get('multilabel_directed_drug_pairs_removed', dataset_stats.get('duplicate_pairs_removed', 0))}")
    md_lines.append(f"- **Multi-label Directed Drug Rows Removed:** {dataset_stats.get('multilabel_directed_drug_rows_removed', dataset_stats.get('conflicting_pairs_count', 0))}")
    md_lines.append(f"- **Structure-Level Multi-label Keys Removed:** {dataset_stats.get('struct_multilabel_directed_keys_removed', 0)}")
    md_lines.append(f"- **Structure-Level Same-Label Duplicate Pairs Removed:** {dataset_stats.get('struct_level_same_label_dups_removed', dataset_stats.get('structure_duplicate_pairs_removed', 0))}")
    md_lines.append("  - *Resolution Strategy (Rev 1.1):* Directed pairs preserved per D1-D3. Conflicting directed pairs isolated to `data/processed/multilabel_pairs.csv`.")

    md_lines.append("\n## 4. Class Distribution Statistics")
    class_counts = dataset_stats["class_counts"]
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    top_5 = sorted_classes[:5]
    bottom_5 = sorted_classes[-5:]

    md_lines.append("### Top 5 Most Frequent Classes")
    md_lines.append("| Reindexed Class | Original Class | Support Count | Prevalence (%) |")
    md_lines.append("| --- | --- | --- | --- |")
    total_pairs = dataset_stats["final_num_pairs"]
    for c_idx, count in top_5:
        orig = label_map["reindexed_to_original"].get(str(c_idx), c_idx)
        prev = (count / total_pairs) * 100
        md_lines.append(f"| {c_idx} | {orig} | {count:,} | {prev:.2f}% |")

    md_lines.append("\n### Bottom 5 Least Frequent Classes")
    md_lines.append("| Reindexed Class | Original Class | Support Count | Prevalence (%) |")
    md_lines.append("| --- | --- | --- | --- |")
    for c_idx, count in bottom_5:
        orig = label_map["reindexed_to_original"].get(str(c_idx), c_idx)
        prev = (count / total_pairs) * 100
        md_lines.append(f"| {c_idx} | {orig} | {count:,} | {prev:.4f}% |")

    md_lines.append("\n## 4b. Directionality & Symmetric-Order Mitigation (Milestone A1.3)")
    pairs_proc = pd.read_parquet(proc_path / "pairs.parquet")
    from src.data.pair_table import SYMMETRIC_CLASS_IDS
    sym_pairs = pairs_proc[pairs_proc["is_symmetric"]].copy()

    md_lines.append("- **Total Interaction Classes:** 86 (79 directional, 7 symmetric).")
    md_lines.append(f"- **Symmetric Original Class IDs:** {sorted(list(SYMMETRIC_CLASS_IDS))}")
    md_lines.append(f"- **Symmetric Reindexed Class IDs:** {[orig - 1 for orig in sorted(list(SYMMETRIC_CLASS_IDS))]}")
    md_lines.append("- **Mitigation Mechanism:** Deterministic hash `SHA-256(f\"{seed}|{unordered_pair_id}\")` to balance `Drug1_ID < Drug2_ID` order near 50% without altering leak-free `unordered_pair_id`.")
    md_lines.append("\n| Original ID | Reindexed ID | Support | Post-Mitigation Frac (Drug1 < Drug2) |")
    md_lines.append("| --- | --- | --- | --- |")
    for orig_id in sorted(SYMMETRIC_CLASS_IDS):
        sub_sym = sym_pairs[sym_pairs["original_label"] == orig_id]
        reidx = orig_id - 1
        frac = (sub_sym["drug1_id"] < sub_sym["drug2_id"]).mean() if len(sub_sym) > 0 else float("nan")
        md_lines.append(f"| {orig_id} | {reidx} | {len(sub_sym):,} | {frac:.4f} |")
    pooled_frac = (sym_pairs["drug1_id"] < sym_pairs["drug2_id"]).mean() if len(sym_pairs) > 0 else float("nan")
    md_lines.append(f"| **POOLED** | — | {len(sym_pairs):,} | **{pooled_frac:.4f}** |")

    md_lines.append("\n## 5. Partition Statistics per Split Strategy")
    md_lines.append("| Strategy | Train Pairs (%) | Val Pairs (%) | Test Pairs (%) | Discarded Pairs | Train Drugs | Val Drugs | Test Drugs | Missing Test Classes |")
    md_lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")

    strat_names = {
        "random": "Random (Optimistic)",
        "cold_pair_s1": "Cold-Pair (S1)",
        "cold_drug_s2": "Cold-Drug S2",
        "cold_drug_s3": "Cold-Drug S3 (Headline)",
    }

    for strat, name in strat_names.items():
        if strat in split_stats:
            s = split_stats[strat]
            train_p = f"{s['num_train_pairs']:,} ({s['train_pair_ratio']*100:.1f}%)"
            val_p = f"{s['num_val_pairs']:,} ({s['val_pair_ratio']*100:.1f}%)"
            test_p = f"{s['num_test_pairs']:,} ({s['test_pair_ratio']*100:.1f}%)"
            disc_p = f"{s['num_discarded_pairs']:,}"
            missing_classes = str(s["missing_classes_in_test"]) if s["missing_classes_in_test"] else "None"
            md_lines.append(
                f"| **{name}** | {train_p} | {val_p} | {test_p} | {disc_p} | {s['num_train_drugs']} | {s['num_val_drugs']} | {s['num_test_drugs']} | {missing_classes} |"
            )

    md_lines.append("\n## 6. Test-Set Class Support per Split Strategy")
    md_lines.append("| Strategy | Total Test Pairs | Classes with 0 Pairs | Classes with < 10 Pairs | Classes with < 30 Pairs | Total Classes |")
    md_lines.append("| --- | --- | --- | --- | --- | --- |")

    for strat, name in strat_names.items():
        if strat in split_stats:
            s = split_stats[strat]
            supp = s.get("test_class_support", {})
            c0 = supp.get("classes_with_0", len(s.get("missing_classes_in_test", [])))
            c10 = supp.get("classes_with_lt_10", "N/A")
            c30 = supp.get("classes_with_lt_30", "N/A")
            md_lines.append(f"| **{name}** | {s['num_test_pairs']:,} | {c0} | {c10} | {c30} | {dataset_stats['num_classes']} |")

    md_lines.append("\n## 7. Multi-Seed Partition Evaluation (K=5 Seeds for S2 and S3)")
    md_lines.append("Evaluating sensitivity of held-out drug partitioning across seeds 0..4:\n")
    md_lines.append("| Strategy | Seed | Train Pairs | Val Pairs | Test Pairs | Discarded Pairs | Train Drugs | Val Drugs | Test Drugs | Test Classes (=0 / <10 / <30) |")
    md_lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")

    from src.data.splits import generate_cold_drug_s2_split, generate_cold_drug_s3_split
    pairs_table = pd.read_parquet(proc_path / "pairs.parquet")

    for strat, fn in [("Cold-Drug S2", generate_cold_drug_s2_split), ("Cold-Drug S3", generate_cold_drug_s3_split)]:
        for s_idx in range(5):
            res = fn(pairs_table, val_drug_ratio=0.15, test_drug_ratio=0.20, seed=s_idx)
            st = res.stats
            supp = st["test_class_support"]
            supp_str = f"{supp['classes_with_0']} / {supp['classes_with_lt_10']} / {supp['classes_with_lt_30']}"
            md_lines.append(
                f"| **{strat}** | {s_idx} | {st['num_train_pairs']:,} | {st['num_val_pairs']:,} | {st['num_test_pairs']:,} | {st['num_discarded_pairs']:,} | {st['num_train_drugs']} | {st['num_val_drugs']} | {st['num_test_drugs']} | {supp_str} |"
            )

    md_lines.append("\n### Notes on Cold-Drug Discarded Pairs")
    md_lines.append(
        "- In **Cold-Drug S2**, every test pair must link a held-out drug to a training drug. Pairs between two held-out test drugs or between test and validation drugs are discarded to prevent multi-way leakage."
    )
    md_lines.append(
        "- In **Cold-Drug S3**, both drugs in every test pair belong to the held-out test drug partition. Cross-partition pairs (train–val, train–test, val–test) are discarded per PRD Section 7.2 FR-A4."
    )

    content = "\n".join(md_lines)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"Data report written to {out_file}")
    return content


if __name__ == "__main__":
    generate_data_report()
