# Milestone A2 Baseline Evaluation Record and gnn_siamese Provenance

These summary files (`baselines_summary.md` and `baselines_summary.csv`) record the full Milestone A2 baseline evaluation matrix executed on Google Colab (Tesla T4 GPU, `device=cuda`).

- **Scope:** 48 baseline runs (3 models: `majority`, `morgan_xgb`, `deepddi_style` × 4 split strategies: `random`, `cold_pair_s1`, `cold_drug_s2`, `cold_drug_s3`, with 3 / 3 / 5 / 5 split seeds respectively), 26 `gnn_siamese` runs (16 split-seed runs with `ms=0` + 10 `cold_drug_s3` runs with `ms=1,2`), and 20 `gnn_coattn` runs (`cold_drug_s2` 5 runs `ms=0` + `cold_drug_s3` 15 runs `ms=0,1,2`), total **94** runs. Co-attention on `random` and `cold_pair_s1`, and the ablations, were NOT run. Baselines have a single training seed (`ms=0`).
- **Provenance by run group:**
  - **Baselines (`majority`, `morgan_xgb`, `deepddi_style`):** Google Colab Tesla T4 (`device=cuda`, Linux, `torch 2.14.1+cu130`, Python `3.13.16`). `majority` and seed 0 / `random` runs of `morgan_xgb` were recorded at commit `c59819ebb75ae06822aa2ef482293d5c184ecc41` (`rdkit 2026.09.1`); the remaining `morgan_xgb` and all `deepddi_style` runs were recorded at commit `2db9e34b4b41814216cfe6cd05ebf01eddcd634d` (`rdkit 2026.09.2`, `torch_geometric 2.8.1`). All store `data_manifest_hash=9f52d4e2b594f788`.
  - **`gnn_siamese` split-seed runs (16 runs, `ms=0`):** RTX 4050 Laptop GPU (Windows 11, `device=cuda`, `torch 2.6.0+cu124`, `torch_geometric 2.8.1`, `rdkit 2026.09.1`, Python `3.11.17`), commit `eaa81b2be9e2ccac46666030be840edeacdf60b7`, zip SHA-256 `0efac3a282f7524772b6216d3d99ddb2e1aac95e4aa6a44fccb2cac05854d456`, `data_manifest_hash=9f52d4e2b594f788`.
  - **`gnn_coattn` Stage 1 (`cold_drug_s3`, 5 runs, `ms=0`) & Stage 3 noise study (`cold_drug_s3`, 10 `gnn_siamese` + 10 `gnn_coattn` runs with `ms=1,2`):** Google Colab Tesla T4 (Account 1, `device=cuda`, Linux, `torch 2.14.1+cu130`, `torch_geometric 2.8.1`, `rdkit 2026.09.1`, Python `3.13.16`), commit `ae6604f8e7ad75489c9d9e05838cb6a6192cc9b3`, `data_manifest_hash=9f52d4e2b594f788`, `data_manifest_hash_v2=18bc356a071b655f`.
  - **`gnn_coattn` Stage 2 (`cold_drug_s2`, 5 runs, `ms=0`):** Google Colab Tesla T4 (Account 2, same software stack, commit `ae6604f8e7ad75489c9d9e05838cb6a6192cc9b3`, `data_manifest_hash=9f52d4e2b594f788`, `data_manifest_hash_v2=18bc356a071b655f`).
- **is_tuned meaning:** `is_tuned=True` indicates that the run used a saved tuning config (see `src/eval/runner.py`). Tuning was performed only on seed 0 (`ms=0`) of each strategy; the other seeds inherit the selected configuration.
- **data_manifest_hash:** All 94 result JSONs store `9f52d4e2b594f788`, matching `compute_data_manifest_hash("data")`. The 30 A3b JSONs also store `data_manifest_hash_v2=18bc356a071b655f`.
- **Error bars:** `± std` values in `baselines_summary.*` and `model_comparison.md` are computed across split partitions after first averaging model seeds within each partition.

## A3b runs

Recommended settings for a **6 GB GPU** (e.g. RTX 4050 Laptop): `--batch-size 128 --accum-steps 4` (effective batch size `512`). If a batch still hits `torch.cuda.OutOfMemoryError`, `GNNTrainer` logs a warning, clears the CUDA cache, and retries that batch once split into halves.

### Exact GPU Launch Commands
Run the full sequential, resumable A3b pipeline:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_a3b_gpu.ps1
```
Include `cold_drug_s2` model seeds `1..2` and/or `cold_drug_s2` ablations:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_a3b_gpu.ps1 -IncludeS2ModelSeeds -IncludeS2Ablations
```

### How to Resume
`scripts/run_matrix.py` skips any `(model, strategy, split_seed, model_seed)` whose output JSON (`results/runs/<model>/<strategy>/seed_<k>.json` or `seed_<k>_ms<m>.json`) already exists. Re-running `scripts/run_a3b_gpu.ps1` picks up from the first missing run without repeating completed runs or re-running tuning if `results/tuning/<model>_<strategy>.json` exists.

### How to Count Progress
```powershell
(Get-ChildItem results\runs -Recurse -Filter "seed_*.json").Count
Get-ChildItem results\runs -Recurse -Filter "seed_*.json" | Group-Object { $_.Directory.Parent.Name + "/" + $_.Directory.Name } | Select-Object Name, Count | Sort-Object Name
```
After runs finish, regenerate all A3b reports:
```powershell
.venv\Scripts\python.exe scripts/aggregate_results.py
.venv\Scripts\python.exe scripts/compare_models.py
.venv\Scripts\python.exe scripts/noise_study.py
.venv\Scripts\python.exe scripts/ablation_table.py
```