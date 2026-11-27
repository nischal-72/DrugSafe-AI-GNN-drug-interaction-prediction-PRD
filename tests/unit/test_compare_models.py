"""Unit tests for scripts/compare_models.py with synthetic run JSONs (T-E11)."""

import json
from pathlib import Path

import pytest

from scripts.compare_models import (
    compute_class_matched_drop,
    compute_paired_comparison,
    generate_comparison_report,
    load_runs,
)


def _make_run(model: str, strategy: str, seed: int, per_class: list[dict]) -> dict:
    scored = [r for r in per_class if r["auroc"] is not None and r["auprc"] is not None]
    f1s = [r["f1"] for r in per_class if r["support"] > 0]
    return {
        "model": model,
        "strategy": strategy,
        "split_seed": seed,
        "metrics": {
            "macro_auprc": sum(r["auprc"] for r in scored) / len(scored),
            "macro_auroc": sum(r["auroc"] for r in scored) / len(scored),
            "macro_f1": sum(f1s) / len(f1s),
        },
        "per_class_table": per_class,
    }


def _cls(cid: int, support: int, auprc: float | None, auroc: float | None, f1: float) -> dict:
    return {
        "class": cid,
        "is_symmetric": False,
        "support": support,
        "precision": f1,
        "recall": f1,
        "f1": f1,
        "auroc": auroc,
        "auprc": auprc,
    }


@pytest.mark.unit
def test_t_e11_compare_models_paired_class_matched_and_drop(tmp_path: Path):
    """T-E11: Synthetic inputs verify paired diffs, class-matched diffs, and S3 class-matched drop."""
    runs_dir = tmp_path / "runs"

    # Random seed 0: class 0 scored by both, class 1 scored by both, class 2 scored only by deepddi_style
    # deepddi_style: class0=0.8, class1=0.6, class2=0.9 (full mean=0.7667; common {0,1} mean=0.7)
    # morgan_xgb:    class0=0.7, class1=0.4, class2=None (full mean=0.55; common {0,1} mean=0.55)
    ddi_rand0 = _make_run("deepddi_style", "random", 0, [
        _cls(0, 10, 0.8, 0.9, 0.7),
        _cls(1, 10, 0.6, 0.8, 0.5),
        _cls(2, 5, 0.9, 0.95, 0.8),
    ])
    xgb_rand0 = _make_run("morgan_xgb", "random", 0, [
        _cls(0, 10, 0.7, 0.85, 0.6),
        _cls(1, 10, 0.4, 0.75, 0.4),
        _cls(2, 0, None, None, 0.0),
    ])

    # Random seed 1: same setup
    ddi_rand1 = _make_run("deepddi_style", "random", 1, [
        _cls(0, 10, 0.8, 0.9, 0.7),
        _cls(1, 10, 0.6, 0.8, 0.5),
        _cls(2, 5, 0.9, 0.95, 0.8),
    ])
    xgb_rand1 = _make_run("morgan_xgb", "random", 1, [
        _cls(0, 10, 0.8, 0.85, 0.6),
        _cls(1, 10, 0.5, 0.75, 0.5),
        _cls(2, 0, None, None, 0.0),
    ])

    # S3 seed 0: only class 0 is scored (auprc: ddi=0.3, xgb=0.4)
    ddi_s3_0 = _make_run("deepddi_style", "cold_drug_s3", 0, [
        _cls(0, 10, 0.3, 0.7, 0.2),
        _cls(1, 0, None, None, 0.0),
        _cls(2, 0, None, None, 0.0),
    ])
    xgb_s3_0 = _make_run("morgan_xgb", "cold_drug_s3", 0, [
        _cls(0, 10, 0.4, 0.75, 0.3),
        _cls(1, 0, None, None, 0.0),
        _cls(2, 0, None, None, 0.0),
    ])

    for payload in [ddi_rand0, ddi_rand1, xgb_rand0, xgb_rand1, ddi_s3_0, xgb_s3_0]:
        out = runs_dir / payload["model"] / payload["strategy"] / f"seed_{payload['split_seed']}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload), encoding="utf-8")

    runs = load_runs(runs_dir)

    # (a) Paired comparison: morgan_xgb - deepddi_style on random
    paired = compute_paired_comparison(runs, ["morgan_xgb"], reference_models=("deepddi_style",), class_matched=False)
    rand_row = next(r for r in paired if r["strategy"] == "random")
    # Seed 0: 0.55 - 0.766667 = -0.216667; Seed 1: 0.65 - 0.766667 = -0.116667
    assert rand_row["d_auprc"][0] == pytest.approx(0.55 - (0.8 + 0.6 + 0.9) / 3, abs=1e-6)
    assert rand_row["d_auprc"][1] == pytest.approx(0.65 - (0.8 + 0.6 + 0.9) / 3, abs=1e-6)
    assert rand_row["wins_auprc"] == 0

    s3_row = next(r for r in paired if r["strategy"] == "cold_drug_s3")
    assert s3_row["d_auprc"][0] == pytest.approx(0.1, abs=1e-6)
    assert s3_row["wins_auprc"] == 1

    # (b) Class-matched: morgan_xgb - deepddi_style on random (only classes 0 and 1)
    matched = compute_paired_comparison(runs, ["morgan_xgb"], reference_models=("deepddi_style",), class_matched=True)
    m_rand = next(r for r in matched if r["strategy"] == "random")
    # Seed 0: 0.55 - 0.70 = -0.15; Seed 1: 0.65 - 0.70 = -0.05
    assert m_rand["mean_common_classes"] == pytest.approx(2.0)
    assert m_rand["d_auprc"][0] == pytest.approx(-0.15, abs=1e-6)
    assert m_rand["d_auprc"][1] == pytest.approx(-0.05, abs=1e-6)

    # (c) Class-matched drop: random restricted to S3-scored class {0}
    drops = compute_class_matched_drop(runs, ["deepddi_style", "morgan_xgb"])
    ddi_drop = next(r for r in drops if r["model"] == "deepddi_style")
    # Random on class {0}: 0.8 (both seeds); S3 on class {0}: 0.3 -> matched drop = -0.5
    assert ddi_drop["random_s3_matched"][0] == pytest.approx(0.8, abs=1e-6)
    assert ddi_drop["matched_drop"][0] == pytest.approx(-0.5, abs=1e-6)

    xgb_drop = next(r for r in drops if r["model"] == "morgan_xgb")
    # Random on class {0}: mean(0.7, 0.8) = 0.75; S3 on class {0}: 0.4 -> matched drop = -0.35
    assert xgb_drop["random_s3_matched"][0] == pytest.approx(0.75, abs=1e-6)
    assert xgb_drop["matched_drop"][0] == pytest.approx(-0.35, abs=1e-6)

    # Markdown report generation
    out_md = generate_comparison_report(tmp_path)
    assert out_md.is_file()
    content = out_md.read_text(encoding="utf-8")
    assert "Paired Comparison" in content
    assert "Class-Matched Paired Comparison" in content
    assert "Class-Matched Random-to-S3 Drop" in content

