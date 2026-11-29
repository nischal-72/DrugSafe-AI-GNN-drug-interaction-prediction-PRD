"""Noise study report over split partitions x model seeds (Milestone A3b)."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

_SEED_FILE_RE = re.compile(r"^seed_(\d+)(?:_ms(\d+))?\.json$")
TARGET_STRATEGIES = ["cold_drug_s3", "cold_drug_s2"]
TARGET_MODELS = ["gnn_siamese", "gnn_coattn"]
METRICS = ["macro_auprc", "macro_auroc", "macro_f1"]


def parse_seed_filename(filename: str) -> Tuple[int, int]:
    """Parse (split_seed, model_seed_index) from seed_<k>.json or seed_<k>_ms<m>.json."""
    m = _SEED_FILE_RE.match(filename)
    if not m:
        raise ValueError(f"Unrecognized seed filename: {filename}")
    return int(m.group(1)), int(m.group(2) or 0)


def load_gnn_seed_grid(
    runs_dir: Path,
    models: Sequence[str] = TARGET_MODELS,
    strategies: Sequence[str] = TARGET_STRATEGIES,
) -> Dict[str, Dict[str, Dict[int, Dict[int, Dict[str, float]]]]]:
    """Load grid[model][strategy][split_seed][model_seed_idx] -> metric dict."""
    grid: Dict[str, Dict[str, Dict[int, Dict[int, Dict[str, float]]]]] = {}
    if not runs_dir.is_dir():
        return grid

    for model in models:
        model_dir = runs_dir / model
        if not model_dir.is_dir():
            continue
        for strategy in strategies:
            strat_dir = model_dir / strategy
            if not strat_dir.is_dir():
                continue
            for jf in sorted(strat_dir.glob("seed_*.json")):
                if not _SEED_FILE_RE.match(jf.name):
                    continue
                file_split, file_ms = parse_seed_filename(jf.name)
                with open(jf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                split_seed = int(data.get("split_seed", file_split))
                ms_idx = int(
                    data["model_seed_index"]
                    if data.get("model_seed_index") is not None
                    else file_ms
                )
                m = data.get("metrics", {})
                grid.setdefault(model, {}).setdefault(strategy, {}).setdefault(
                    split_seed, {}
                )[ms_idx] = {k: float(m[k]) for k in METRICS if k in m}
    return grid


def decompose_variance(partition_values: List[List[float]]) -> Dict[str, float]:
    """Decompose total variance into between-partition and within-partition (model-seed) shares.

    Uses sum-of-squares decomposition:
      SS_total = SS_between (partition means vs grand mean) + SS_within (runs vs partition mean).
    """
    all_vals = [v for part in partition_values for v in part]
    n_total = len(all_vals)
    if n_total == 0:
        return {"ss_total": 0.0, "partition_share": 0.0, "model_seed_share": 0.0}

    grand_mean = float(np.mean(all_vals))
    ss_total = float(sum((v - grand_mean) ** 2 for v in all_vals))
    if ss_total == 0.0:
        return {"ss_total": 0.0, "partition_share": 0.0, "model_seed_share": 0.0}

    ss_between = 0.0
    ss_within = 0.0
    for part in partition_values:
        if not part:
            continue
        pm = float(np.mean(part))
        ss_between += len(part) * (pm - grand_mean) ** 2
        ss_within += sum((v - pm) ** 2 for v in part)

    return {
        "ss_total": ss_total,
        "partition_share": ss_between / ss_total,
        "model_seed_share": ss_within / ss_total,
    }


def analyze_noise(
    grid: Dict[str, Dict[str, Dict[int, Dict[int, Dict[str, float]]]]],
    models: Sequence[str] = TARGET_MODELS,
    strategies: Sequence[str] = TARGET_STRATEGIES,
) -> Dict[str, Any]:
    """Compute per-partition stats, partition-mean stats, variance decomposition, and paired diffs."""
    per_partition: List[Dict[str, Any]] = []
    across_partitions: List[Dict[str, Any]] = []
    var_decomp: List[Dict[str, Any]] = []
    paired_partition: List[Dict[str, Any]] = []
    paired_cell: List[Dict[str, Any]] = []

    for strategy in strategies:
        for model in models:
            parts = grid.get(model, {}).get(strategy, {})
            if not parts:
                continue

            part_means: Dict[str, List[float]] = {k: [] for k in METRICS}
            part_lists: Dict[str, List[List[float]]] = {k: [] for k in METRICS}

            for split_seed in sorted(parts):
                ms_map = parts[split_seed]
                row: Dict[str, Any] = {
                    "strategy": strategy,
                    "model": model,
                    "split_seed": split_seed,
                    "n_model_seeds": len(ms_map),
                }
                for k in METRICS:
                    vals = [ms_map[ms][k] for ms in sorted(ms_map) if k in ms_map[ms]]
                    row[f"{k}_mean"] = float(np.mean(vals))
                    row[f"{k}_std"] = float(np.std(vals))
                    part_means[k].append(row[f"{k}_mean"])
                    part_lists[k].append(vals)
                per_partition.append(row)

            agg_row: Dict[str, Any] = {
                "strategy": strategy,
                "model": model,
                "n_partitions": len(parts),
            }
            for k in METRICS:
                agg_row[f"{k}_mean"] = float(np.mean(part_means[k]))
                agg_row[f"{k}_std"] = float(np.std(part_means[k]))
                vd = decompose_variance(part_lists[k])
                var_decomp.append({
                    "strategy": strategy,
                    "model": model,
                    "metric": k,
                    "partition_share": vd["partition_share"],
                    "model_seed_share": vd["model_seed_share"],
                })
            across_partitions.append(agg_row)

        # Paired differences between gnn_coattn and gnn_siamese
        if len(models) >= 2:
            m_a, m_b = models[1], models[0]  # gnn_coattn - gnn_siamese
            pa = grid.get(m_a, {}).get(strategy, {})
            pb = grid.get(m_b, {}).get(strategy, {})
            common_parts = sorted(set(pa) & set(pb))
            if common_parts:
                p_row: Dict[str, Any] = {
                    "strategy": strategy,
                    "pair": f"{m_a} - {m_b}",
                    "n_partitions": len(common_parts),
                }
                c_row: Dict[str, Any] = {
                    "strategy": strategy,
                    "pair": f"{m_a} - {m_b}",
                }
                for k in METRICS:
                    diffs_p = [
                        float(np.mean([pa[s][ms][k] for ms in pa[s]]))
                        - float(np.mean([pb[s][ms][k] for ms in pb[s]]))
                        for s in common_parts
                    ]
                    p_row[f"{k}_mean"] = float(np.mean(diffs_p))
                    p_row[f"{k}_std"] = float(np.std(diffs_p))
                    p_row[f"{k}_wins"] = sum(1 for d in diffs_p if d > 0)

                    diffs_c = []
                    for s in common_parts:
                        for ms in sorted(set(pa[s]) & set(pb[s])):
                            diffs_c.append(pa[s][ms][k] - pb[s][ms][k])
                    c_row["n_pairs"] = len(diffs_c)
                    if diffs_c:
                        c_row[f"{k}_mean"] = float(np.mean(diffs_c))
                        c_row[f"{k}_std"] = float(np.std(diffs_c))
                        c_row[f"{k}_wins"] = sum(1 for d in diffs_c if d > 0)
                    else:
                        c_row[f"{k}_mean"] = float("nan")
                        c_row[f"{k}_std"] = float("nan")
                        c_row[f"{k}_wins"] = 0
                paired_partition.append(p_row)
                paired_cell.append(c_row)

    return {
        "per_partition": per_partition,
        "across_partitions": across_partitions,
        "var_decomp": var_decomp,
        "paired_partition": paired_partition,
        "paired_cell": paired_cell,
    }


def generate_noise_study_report(results_dir: Path = Path("results")) -> Path:
    """Generate results/noise_study.md."""
    grid = load_gnn_seed_grid(results_dir / "runs")
    res = analyze_noise(grid)

    lines = [
        "# DrugSafe AI — GNN Noise Study (Partition vs Model Seed Variance)",
        "",
        "## (a) Per-Partition Mean ± Std Across Model Seeds",
        "",
        "| strategy | model | split_seed | n_model_seeds | macro_auprc | macro_auroc | macro_f1 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in res["per_partition"]:
        lines.append(
            f"| {r['strategy']} | {r['model']} | {r['split_seed']} | {r['n_model_seeds']} | "
            f"{r['macro_auprc_mean']:.4f} ± {r['macro_auprc_std']:.4f} | "
            f"{r['macro_auroc_mean']:.4f} ± {r['macro_auroc_std']:.4f} | "
            f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f} |"
        )

    lines.extend([
        "",
        "## (b) Mean ± Std Across Partitions (of Partition-Means)",
        "",
        "| strategy | model | n_partitions | macro_auprc | macro_auroc | macro_f1 |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for r in res["across_partitions"]:
        lines.append(
            f"| {r['strategy']} | {r['model']} | {r['n_partitions']} | "
            f"{r['macro_auprc_mean']:.4f} ± {r['macro_auprc_std']:.4f} | "
            f"{r['macro_auroc_mean']:.4f} ± {r['macro_auroc_std']:.4f} | "
            f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f} |"
        )

    lines.extend([
        "",
        "## (c) Variance Decomposition (Partition vs Model Seed)",
        "",
        "| strategy | model | metric | partition_share | model_seed_share |",
        "| --- | --- | --- | --- | --- |",
    ])
    for r in res["var_decomp"]:
        lines.append(
            f"| {r['strategy']} | {r['model']} | {r['metric']} | "
            f"{r['partition_share']:.1%} | {r['model_seed_share']:.1%} |"
        )

    lines.extend([
        "",
        "## (d1) Paired Differences on Partition-Means",
        "",
        "| strategy | pair | n_partitions | Δ macro_auprc | wins (AUPRC) | Δ macro_auroc | wins (AUROC) | Δ macro_f1 | wins (F1) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for r in res["paired_partition"]:
        n = r["n_partitions"]
        lines.append(
            f"| {r['strategy']} | {r['pair']} | {n} | "
            f"{r['macro_auprc_mean']:+.4f} ± {r['macro_auprc_std']:.4f} | {r['macro_auprc_wins']}/{n} | "
            f"{r['macro_auroc_mean']:+.4f} ± {r['macro_auroc_std']:.4f} | {r['macro_auroc_wins']}/{n} | "
            f"{r['macro_f1_mean']:+.4f} ± {r['macro_f1_std']:.4f} | {r['macro_f1_wins']}/{n} |"
        )

    lines.extend([
        "",
        "## (d2) Paired Differences per (Partition, Model Seed)",
        "",
        "| strategy | pair | n_pairs | Δ macro_auprc | wins (AUPRC) | Δ macro_auroc | wins (AUROC) | Δ macro_f1 | wins (F1) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for r in res["paired_cell"]:
        n = r["n_pairs"]
        lines.append(
            f"| {r['strategy']} | {r['pair']} | {n} | "
            f"{r['macro_auprc_mean']:+.4f} ± {r['macro_auprc_std']:.4f} | {r['macro_auprc_wins']}/{n} | "
            f"{r['macro_auroc_mean']:+.4f} ± {r['macro_auroc_std']:.4f} | {r['macro_auroc_wins']}/{n} | "
            f"{r['macro_f1_mean']:+.4f} ± {r['macro_f1_std']:.4f} | {r['macro_f1_wins']}/{n} |"
        )

    out_path = results_dir / "noise_study.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GNN noise study report")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()
    out = generate_noise_study_report(Path(args.results_dir))
    print(f"Saved noise study report to {out}")


if __name__ == "__main__":
    main()

