# Milestone A2 Baseline Evaluation Record

These summary files (`baselines_summary.md` and `baselines_summary.csv`) record the full Milestone A2 baseline evaluation matrix executed on Google Colab (Tesla T4 GPU, `device=cuda`).

- **Scope:** 48 runs total (3 models: `majority`, `morgan_xgb`, `deepddi_style` × 4 split strategies: `random`, `cold_pair_s1`, `cold_drug_s2`, `cold_drug_s3`, with 3 / 3 / 5 / 5 split seeds respectively).
- **Git Commit:** `c59819ebb75ae06822aa2ef482293d5c184ecc41`
- **Variance Reporting:** All `± std` values in the summary tables denote the standard deviation across split seeds for each `(model, strategy)` cell.

