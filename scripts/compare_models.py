"""Compare models on paired seeds, class-matched subsets, and S3 class-matched drops."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

STRATEGIES = ["random", "cold_pair_s1", "cold_drug_s2", "cold_drug_s3"]
MODEL_ORDER = ["majority", "morgan_xgb", "deepddi_style", "gnn_siamese", "gnn_coattn"]
_SEED_FILE_RE = re.compile(r"^seed_(\d+)(?:_ms(\d+))?\.json$")


def fmt_mean_std(vals: Sequence[float], signed: bool = False) -> str:
    """Format mean +- std across seeds."""
    if not vals:
        return "N/A"
    m = float(np.mean(vals))
    s = float(np.std(vals))
    prefix = "+" if signed and m >= 0 else ""
    return f"{prefix}{m:.4f} ± {s:.4f}"


def _average_partition_runs(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Average metrics and per_class_table across model seeds within a single split partition."""
    if len(seed_runs) == 1:
        return seed_runs[0]

    avg_metrics: Dict[str, Any] = {}
    metric_keys = set().union(*(r.get("metrics", {}).keys() for r in seed_runs))
    for k in metric_keys:
        vals = [
            r["metrics"][k]
            for r in seed_runs
            if isinstance(r.get("metrics", {}).get(k), (int, float))
        ]
        if vals:
            avg_metrics[k] = float(np.mean(vals))

    by_cls: Dict[int, List[Dict[str, Any]]] = {}
    for r in seed_runs:
        for row in r.get("per_class_table", []):
            by_cls.setdefault(int(row["class"]), []).append(row)

    avg_table: List[Dict[str, Any]] = []
    for cid in sorted(by_cls):
        rows = by_cls[cid]
        entry: Dict[str, Any] = {
            "class": cid,
            "is_symmetric": rows[0].get("is_symmetric", False),
            "support": int(round(float(np.mean([r.get("support", 0) for r in rows])))),
        }
        for field in ("precision", "recall", "f1", "auroc", "auprc"):
            vals = [r[field] for r in rows if r.get(field) is not None]
            entry[field] = float(np.mean(vals)) if vals else None
        avg_table.append(entry)

    base = dict(seed_runs[0])
    base["metrics"] = avg_metrics
    base["per_class_table"] = avg_table
    return base


def load_runs(runs_dir: Path) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
    """Load run JSONs into runs[model][strategy][seed], averaging model seeds first."""
    grouped: Dict[str, Dict[str, Dict[int, List[Dict[str, Any]]]]] = {}
    if not runs_dir.is_dir():
        return {}
    for json_file in sorted(runs_dir.rglob("seed_*.json")):
        if not _SEED_FILE_RE.match(json_file.name):
            continue
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        model = data["model"]
        strategy = data["strategy"]
        seed = int(data["split_seed"])
        grouped.setdefault(model, {}).setdefault(strategy, {}).setdefault(seed, []).append(data)

    runs: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    for model, strats in grouped.items():
        for strategy, seeds_map in strats.items():
            for seed, seed_runs in seeds_map.items():
                runs.setdefault(model, {}).setdefault(strategy, {})[seed] = (
                    _average_partition_runs(seed_runs)
                )
    return runs


def compute_paired_comparison(
    runs: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]],
    models: Sequence[str],
    reference_models: Sequence[str] = ("deepddi_style", "morgan_xgb"),
    class_matched: bool = False,
) -> List[Dict[str, Any]]:
    """Compute per-(strategy, seed) paired differences (model_a - model_b)."""
    rows: List[Dict[str, Any]] = []
    for model_a in models:
        for model_b in reference_models:
            if model_a == model_b or model_a not in runs or model_b not in runs:
                continue
            for strategy in STRATEGIES:
                seeds_a = runs[model_a].get(strategy, {})
                seeds_b = runs[model_b].get(strategy, {})
                common_seeds = sorted(set(seeds_a) & set(seeds_b))
                if not common_seeds:
                    continue

                d_auprc, d_auroc, d_f1, n_common_list = [], [], [], []
                for s in common_seeds:
                    ra, rb = seeds_a[s], seeds_b[s]
                    if not class_matched:
                        ma, mb = ra["metrics"], rb["metrics"]
                        d_auprc.append(ma["macro_auprc"] - mb["macro_auprc"])
                        d_auroc.append(ma["macro_auroc"] - mb["macro_auroc"])
                        d_f1.append(ma["macro_f1"] - mb["macro_f1"])
                    else:
                        ta = {r["class"]: r for r in ra["per_class_table"]}
                        tb = {r["class"]: r for r in rb["per_class_table"]}
                        common_cls = [
                            c
                            for c in ta
                            if c in tb
                            and ta[c]["auroc"] is not None
                            and ta[c]["auprc"] is not None
                            and tb[c]["auroc"] is not None
                            and tb[c]["auprc"] is not None
                        ]
                        if not common_cls:
                            continue
                        n_common_list.append(len(common_cls))
                        d_auprc.append(
                            float(np.mean([ta[c]["auprc"] for c in common_cls]))
                            - float(np.mean([tb[c]["auprc"] for c in common_cls]))
                        )
                        d_auroc.append(
                            float(np.mean([ta[c]["auroc"] for c in common_cls]))
                            - float(np.mean([tb[c]["auroc"] for c in common_cls]))
                        )
                        d_f1.append(
                            float(np.mean([ta[c]["f1"] for c in common_cls]))
                            - float(np.mean([tb[c]["f1"] for c in common_cls]))
                        )

                if not d_auprc:
                    continue
                n_s = len(d_auprc)
                rows.append({
                    "pair": f"{model_a} - {model_b}",
                    "model_a": model_a,
                    "model_b": model_b,
                    "strategy": strategy,
                    "n_seeds": n_s,
                    "mean_common_classes": float(np.mean(n_common_list)) if n_common_list else None,
                    "d_auprc": d_auprc,
                    "d_auroc": d_auroc,
                    "d_f1": d_f1,
                    "wins_auprc": sum(1 for d in d_auprc if d > 0),
                    "wins_auroc": sum(1 for d in d_auroc if d > 0),
                    "wins_f1": sum(1 for d in d_f1 if d > 0),
                })
    return rows


def compute_class_matched_drop(
    runs: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]],
    models: Sequence[str],
) -> List[Dict[str, Any]]:
    """Recompute random-split macro-AUPRC restricted to classes scored in each S3 seed."""
    rows: List[Dict[str, Any]] = []
    for model in models:
        rand_runs = runs.get(model, {}).get("random", {})
        s3_runs = runs.get(model, {}).get("cold_drug_s3", {})
        if not rand_runs or not s3_runs:
            continue

        rand_full = [r["metrics"]["macro_auprc"] for r in rand_runs.values()]
        rand_matched_per_s3, s3_auprc_list, drops_matched, n_s3_cls = [], [], [], []

        for s3_seed in sorted(s3_runs):
            s3_table = {r["class"]: r for r in s3_runs[s3_seed]["per_class_table"]}
            s3_scored = [c for c, r in s3_table.items() if r["auprc"] is not None]
            if not s3_scored:
                continue
            n_s3_cls.append(len(s3_scored))
            s3_auprc_k = float(np.mean([s3_table[c]["auprc"] for c in s3_scored]))
            s3_auprc_list.append(s3_auprc_k)

            rand_on_s3_k = []
            for r_seed in sorted(rand_runs):
                r_table = {r["class"]: r for r in rand_runs[r_seed]["per_class_table"]}
                common_r = [c for c in s3_scored if c in r_table and r_table[c]["auprc"] is not None]
                if common_r:
                    rand_on_s3_k.append(float(np.mean([r_table[c]["auprc"] for c in common_r])))

            if rand_on_s3_k:
                rm_k = float(np.mean(rand_on_s3_k))
                rand_matched_per_s3.append(rm_k)
                drops_matched.append(s3_auprc_k - rm_k)

        if not drops_matched:
            continue
        rows.append({
            "model": model,
            "n_s3_seeds": len(s3_auprc_list),
            "mean_s3_classes": float(np.mean(n_s3_cls)),
            "random_full": rand_full,
            "random_s3_matched": rand_matched_per_s3,
            "s3_auprc": s3_auprc_list,
            "matched_drop": drops_matched,
            "raw_drop": float(np.mean(s3_auprc_list) - np.mean(rand_full)),
        })
    return rows


def generate_comparison_report(results_dir: Path = Path("results")) -> Path:
    """Generate results/model_comparison.md from results/runs/."""
    runs = load_runs(results_dir / "runs")
    models = [m for m in MODEL_ORDER if m in runs] + sorted(m for m in runs if m not in MODEL_ORDER)

    paired = compute_paired_comparison(runs, models, class_matched=False)
    matched = compute_paired_comparison(runs, models, class_matched=True)
    drops = compute_class_matched_drop(runs, models)

    lines = [
        "# DrugSafe AI — Model Comparison Report",
        "",
        "Generated from per-seed result JSONs in `results/runs/`.",
        "",
        "## (a) Paired Comparison (All Scored Classes per Run)",
        "",
        "Differences are computed per `(strategy, split_seed)` as `model_a - model_b`.",
        "",
        "| comparison | strategy | n_seeds | Δ macro_auprc | wins (AUPRC) | Δ macro_auroc | wins (AUROC) | Δ macro_f1 | wins (F1) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in paired:
        n = r["n_seeds"]
        lines.append(
            f"| {r['pair']} | {r['strategy']} | {n} | "
            f"{fmt_mean_std(r['d_auprc'], signed=True)} | {r['wins_auprc']}/{n} | "
            f"{fmt_mean_std(r['d_auroc'], signed=True)} | {r['wins_auroc']}/{n} | "
            f"{fmt_mean_std(r['d_f1'], signed=True)} | {r['wins_f1']}/{n} |"
        )

    lines.extend([
        "",
        "## (b) Class-Matched Paired Comparison (Classes Scored by Both Models per Seed)",
        "",
        "| comparison | strategy | n_seeds | mean_common_classes | Δ macro_auprc | wins (AUPRC) | Δ macro_auroc | wins (AUROC) | Δ macro_f1 | wins (F1) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for r in matched:
        n = r["n_seeds"]
        lines.append(
            f"| {r['pair']} | {r['strategy']} | {n} | {r['mean_common_classes']:.1f} | "
            f"{fmt_mean_std(r['d_auprc'], signed=True)} | {r['wins_auprc']}/{n} | "
            f"{fmt_mean_std(r['d_auroc'], signed=True)} | {r['wins_auroc']}/{n} | "
            f"{fmt_mean_std(r['d_f1'], signed=True)} | {r['wins_f1']}/{n} |"
        )

    lines.extend([
        "",
        "## (c) Class-Matched Random-to-S3 Drop (Macro-AUPRC)",
        "",
        "For each S3 seed, random-split macro-AUPRC is recomputed using only the classes scored in that S3 seed.",
        "",
        "| model | n_s3_seeds | mean_s3_classes | random (full) | random (S3-matched) | cold_drug_s3 | matched_drop (S3 - rand_matched) | raw_drop (S3 - rand_full) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for r in drops:
        lines.append(
            f"| {r['model']} | {r['n_s3_seeds']} | {r['mean_s3_classes']:.1f} | "
            f"{fmt_mean_std(r['random_full'])} | {fmt_mean_std(r['random_s3_matched'])} | "
            f"{fmt_mean_std(r['s3_auprc'])} | {fmt_mean_std(r['matched_drop'], signed=True)} | "
            f"{r['raw_drop']:+.4f} |"
        )

    out_path = results_dir / "model_comparison.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare models from results/runs")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()
    out = generate_comparison_report(Path(args.results_dir))
    print(f"Saved model comparison report to {out}")


if __name__ == "__main__":
    main()

