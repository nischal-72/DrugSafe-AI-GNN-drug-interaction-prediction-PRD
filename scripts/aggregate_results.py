"""Aggregate experiment run JSONs into summary CSV and Markdown tables (Milestone A2)."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

_SEED_FILE_RE = re.compile(r"^seed_(\d+)(?:_ms(\d+))?\.json$")


def parse_seed_filename(filename: str) -> Tuple[int, int]:
    """Parse (split_seed, model_seed_index) from seed_<k>.json or seed_<k>_ms<m>.json."""
    m = _SEED_FILE_RE.match(filename)
    if not m:
        raise ValueError(f"Unrecognized seed filename: {filename}")
    return int(m.group(1)), int(m.group(2) or 0)


def format_mean_std(values: List[float], decimals: int = 4) -> str:
    """Format mean +- std string."""
    if not values:
        return "N/A"
    m = np.mean(values)
    s = np.std(values)
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"


def aggregate_runs(results_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load all run JSON files from results/runs/ and aggregate."""
    runs_dir = results_dir / "runs"
    records = []

    for json_file in sorted(runs_dir.rglob("seed_*.json")):
        if not _SEED_FILE_RE.match(json_file.name):
            continue
        file_seed, file_ms = parse_seed_filename(json_file.name)
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        m = data.get("metrics", {})
        dir_m = m.get("directional_metrics", {})
        sym_m = m.get("symmetric_metrics", {})

        records.append({
            "model": data.get("model") or json_file.parent.parent.name,
            "strategy": data.get("strategy") or json_file.parent.name,
            "split_seed": int(data.get("split_seed", file_seed)),
            "model_seed_index": int(data.get("model_seed_index") if data.get("model_seed_index") is not None else file_ms),
            "accuracy": m.get("accuracy", 0.0),
            "top3_accuracy": m.get("top3_accuracy", 0.0),
            "macro_f1": m.get("macro_f1", 0.0),
            "macro_auroc": m.get("macro_auroc", 0.0),
            "macro_auprc": m.get("macro_auprc", 0.0),
            "n_classes_scored": m.get("n_classes_scored", 0),
            "directional_macro_auprc": dir_m.get("macro_auprc", 0.0),
            "symmetric_macro_auprc": sym_m.get("macro_auprc", 0.0),
        })

    if not records:
        print("No run result JSONs found in", runs_dir)
        return pd.DataFrame(), pd.DataFrame()

    raw_df = pd.DataFrame(records)

    # Average model seeds within each (model, strategy, split_seed) partition BEFORE
    # averaging across partitions.
    metric_cols = [
        "accuracy",
        "top3_accuracy",
        "macro_f1",
        "macro_auroc",
        "macro_auprc",
        "n_classes_scored",
        "directional_macro_auprc",
        "symmetric_macro_auprc",
    ]
    df = (
        raw_df.groupby(["model", "strategy", "split_seed"], as_index=False)[metric_cols]
        .mean()
    )

    # Group by model and strategy
    summary_rows = []
    preferred_order = ["majority", "morgan_xgb", "deepddi_style", "gnn_siamese", "gnn_coattn"]
    found_models = df["model"].unique().tolist()
    models = [m for m in preferred_order if m in found_models] + [
        m for m in sorted(found_models) if m not in preferred_order
    ]
    strategies = ["random", "cold_pair_s1", "cold_drug_s2", "cold_drug_s3"]

    for model in models:
        for strategy in strategies:
            sub = df[(df["model"] == model) & (df["strategy"] == strategy)]
            if sub.empty:
                continue

            summary_rows.append({
                "model": model,
                "strategy": strategy,
                "n_seeds": len(sub),
                "accuracy": format_mean_std(sub["accuracy"].tolist()),
                "top3_accuracy": format_mean_std(sub["top3_accuracy"].tolist()),
                "macro_f1": format_mean_std(sub["macro_f1"].tolist()),
                "macro_auroc": format_mean_std(sub["macro_auroc"].tolist()),
                "macro_auprc": format_mean_std(sub["macro_auprc"].tolist()),
                "mean_n_classes_scored": f"{sub['n_classes_scored'].mean():.1f}",
                "directional_macro_auprc": format_mean_std(sub["directional_macro_auprc"].tolist()),
                "symmetric_macro_auprc": format_mean_std(sub["symmetric_macro_auprc"].tolist()),
                "_mean_auprc": float(sub["macro_auprc"].mean()),
                "_mean_f1": float(sub["macro_f1"].mean()),
                "_mean_acc": float(sub["accuracy"].mean()),
            })

    summary_df = pd.DataFrame(summary_rows)

    # Compute drop from random to S3 per model
    drop_rows = []
    for model in models:
        sub_rand = df[(df["model"] == model) & (df["strategy"] == "random")]
        sub_s3 = df[(df["model"] == model) & (df["strategy"] == "cold_drug_s3")]

        if not sub_rand.empty and not sub_s3.empty:
            acc_drop = sub_rand["accuracy"].mean() - sub_s3["accuracy"].mean()
            f1_drop = sub_rand["macro_f1"].mean() - sub_s3["macro_f1"].mean()
            auprc_drop = sub_rand["macro_auprc"].mean() - sub_s3["macro_auprc"].mean()
            auroc_drop = sub_rand["macro_auroc"].mean() - sub_s3["macro_auroc"].mean()
            drop_rows.append({
                "model": model,
                "strategy": "drop (random -> S3)",
                "n_seeds": f"{len(sub_rand)} -> {len(sub_s3)}",
                "accuracy": f"-{acc_drop:.4f}" if acc_drop >= 0 else f"+{-acc_drop:.4f}",
                "top3_accuracy": "N/A",
                "macro_f1": f"-{f1_drop:.4f}" if f1_drop >= 0 else f"+{-f1_drop:.4f}",
                "macro_auroc": f"-{auroc_drop:.4f}" if auroc_drop >= 0 else f"+{-auroc_drop:.4f}",
                "macro_auprc": f"-{auprc_drop:.4f}" if auprc_drop >= 0 else f"+{-auprc_drop:.4f}",
                "mean_n_classes_scored": "N/A",
                "directional_macro_auprc": "N/A",
                "symmetric_macro_auprc": "N/A",
            })

    drop_df = pd.DataFrame(drop_rows)
    return summary_df, drop_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate baseline run results into summary tables")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Path to results directory",
    )
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    summary_df, drop_df = aggregate_runs(results_dir)
    if summary_df.empty:
        return

    # Clean display columns
    display_cols = [
        "model",
        "strategy",
        "n_seeds",
        "accuracy",
        "top3_accuracy",
        "macro_f1",
        "macro_auroc",
        "macro_auprc",
        "mean_n_classes_scored",
        "directional_macro_auprc",
        "symmetric_macro_auprc",
    ]

    final_df = summary_df[display_cols].copy()
    if not drop_df.empty:
        final_df = pd.concat([final_df, drop_df[display_cols]], ignore_index=True)

    # Save CSV
    csv_path = results_dir / "baselines_summary.csv"
    final_df.to_csv(csv_path, index=False)
    print(f"Summary CSV written to {csv_path}")

    # Save Markdown
    md_path = results_dir / "baselines_summary.md"
    headers = list(final_df.columns)
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    data_lines = ["| " + " | ".join(str(val) for val in row) + " |" for row in final_df.values]
    table_str = "\n".join([header_line, separator_line] + data_lines)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# DrugSafe AI - Baseline Evaluation Summary (Milestone A2)\n\n")
        f.write(table_str)
        f.write("\n")
    print(f"Summary Markdown written to {md_path}")


if __name__ == "__main__":
    main()
