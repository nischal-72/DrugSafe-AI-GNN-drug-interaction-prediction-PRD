"""Ablation study comparison table generator (Milestone A3b)."""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts.compare_models import fmt_mean_std, load_runs

BASELINE_EXCLUSIONS = {"majority", "morgan_xgb", "deepddi_style"}
STRATEGIES = ["cold_drug_s3", "cold_drug_s2"]


def compute_ablation_rows(
    runs: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]],
    strategies: Sequence[str] = STRATEGIES,
    full_model: str = "gnn_coattn",
    siamese_model: str = "gnn_siamese",
) -> List[Dict[str, Any]]:
    """Compute per-ablation summary and paired diffs vs full gnn_coattn and vs gnn_siamese."""
    ablation_models = [
        m for m in sorted(runs.keys()) if m not in BASELINE_EXCLUSIONS
    ]
    # Put full_model and siamese_model first
    ordered = []
    for key in (full_model, siamese_model):
        if key in ablation_models:
            ordered.append(key)
    ordered.extend(m for m in ablation_models if m not in ordered)

    rows: List[Dict[str, Any]] = []
    for strategy in strategies:
        full_runs = runs.get(full_model, {}).get(strategy, {})
        siam_runs = runs.get(siamese_model, {}).get(strategy, {})

        for model in ordered:
            m_runs = runs.get(model, {}).get(strategy, {})
            if not m_runs:
                continue

            seeds = sorted(m_runs)
            auprcs = [m_runs[s]["metrics"]["macro_auprc"] for s in seeds]
            aurocs = [m_runs[s]["metrics"]["macro_auroc"] for s in seeds]
            f1s = [m_runs[s]["metrics"]["macro_f1"] for s in seeds]
            n_scored = [m_runs[s]["metrics"].get("n_classes_scored", 0) for s in seeds]

            common_full = sorted(set(seeds) & set(full_runs))
            if model != full_model and common_full:
                d_full = [
                    m_runs[s]["metrics"]["macro_auprc"] - full_runs[s]["metrics"]["macro_auprc"]
                    for s in common_full
                ]
                wins_full = f"{sum(1 for d in d_full if d > 0)}/{len(common_full)}"
                delta_full_str = fmt_mean_std(d_full, signed=True)
            else:
                d_full = []
                wins_full = "—"
                delta_full_str = "—"

            common_siam = sorted(set(seeds) & set(siam_runs))
            if model != siamese_model and common_siam:
                d_siam = [
                    m_runs[s]["metrics"]["macro_auprc"] - siam_runs[s]["metrics"]["macro_auprc"]
                    for s in common_siam
                ]
                wins_siam = f"{sum(1 for d in d_siam if d > 0)}/{len(common_siam)}"
                delta_siam_str = fmt_mean_std(d_siam, signed=True)
            else:
                d_siam = []
                wins_siam = "—"
                delta_siam_str = "—"

            rows.append({
                "strategy": strategy,
                "ablation": model,
                "n_partitions": len(seeds),
                "macro_auprc": fmt_mean_std(auprcs),
                "macro_auroc": fmt_mean_std(aurocs),
                "macro_f1": fmt_mean_std(f1s),
                "n_classes_scored": f"{np.mean(n_scored):.1f}",
                "delta_vs_coattn": delta_full_str,
                "wins_vs_coattn": wins_full,
                "delta_vs_siamese": delta_siam_str,
                "wins_vs_siamese": wins_siam,
                "_d_full": d_full,
                "_d_siam": d_siam,
            })
    return rows


def generate_ablation_report(results_dir: Path = Path("results")) -> Path:
    """Generate results/ablations.md from results/runs/."""
    runs = load_runs(results_dir / "runs")
    rows = compute_ablation_rows(runs)

    lines = [
        "# DrugSafe AI — GNN Ablation Study",
        "",
        "| strategy | ablation | n_partitions | macro_auprc | macro_auroc | macro_f1 | classes_scored | Δ AUPRC vs gnn_coattn | wins | Δ AUPRC vs gnn_siamese | wins |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['strategy']} | {r['ablation']} | {r['n_partitions']} | "
            f"{r['macro_auprc']} | {r['macro_auroc']} | {r['macro_f1']} | {r['n_classes_scored']} | "
            f"{r['delta_vs_coattn']} | {r['wins_vs_coattn']} | "
            f"{r['delta_vs_siamese']} | {r['wins_vs_siamese']} |"
        )

    out_path = results_dir / "ablations.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GNN ablation table")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()
    out = generate_ablation_report(Path(args.results_dir))
    print(f"Saved ablation report to {out}")


if __name__ == "__main__":
    main()

