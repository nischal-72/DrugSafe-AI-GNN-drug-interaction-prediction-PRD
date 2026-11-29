# Milestone A2 Baseline Evaluation Record and gnn_siamese Provenance

These summary files (`baselines_summary.md` and `baselines_summary.csv`) record the full Milestone A2 baseline evaluation matrix executed on Google Colab (Tesla T4 GPU, `device=cuda`).

- **Scope:** 48 baseline runs (3 models: `majority`, `morgan_xgb`, `deepddi_style` × 4 split strategies: `random`, `cold_pair_s1`, `cold_drug_s2`, `cold_drug_s3`, with 3 / 3 / 5 / 5 split seeds respectively), plus 16 `gnn_siamese` runs (same strategies and seeds).
- **Git Commit (baselines):** `c59819ebb75ae06822aa2ef482293d5c184ecc41`
- **GNN runs provenance:**
  - Machine: laptop, NVIDIA GeForce RTX 4050 Laptop GPU, VRAM 6141 MiB, driver 572.40, CUDA 12.8, CPU Intel Core 5 210H (8 cores / 12 logical), 16 GB RAM.
  - OS: Windows 11 Home Single Language 26300.
  - Toolkit: PyTorch 2.6.0+cu124, other dependencies as in `requirements.txt`.
  - Git commit from the result files: `eaa81b2be9e2ccac46666030be840edeacdf60b7`.
  - Zip SHA-256: `0efac3a282f7524772b6216d3d99ddb2e1aac95e4aa6a44fccb2cac05854d456`.
  - Import date: 2026-11-29.
- **is_tuned meaning:** `is_tuned=True` indicates that the run used a saved tuning config (see `src/eval/runner.py:177`). Tuning was performed only on seed 0 of each strategy; the other seeds inherit the selected configuration, which explains the 3-5x longer runtimes for seed 0. For every strategy, the stored `config` of all seeds is identical and equals the selected config in `results/tuning/gnn_siamese_<strategy>.json`.
- **data_manifest_hash:** All 64 result JSONs store the same hash, `9f52d4e2b594f788`. Running `compute_data_manifest_hash("data")` (`src/eval/runner.py`) on the local data returns the same value. The function hashes only the names and byte sizes of `data/processed/*.parquet` (`drugs.parquet` 121075 bytes, `pairs.parquet` 2376627 bytes). An earlier reported local value of `9268b72b8a2f13eb` came from a different computation in the import checker and is not valid. Data identity is additionally established by `scripts/verify_data.py` (1802 files, including all 1684 graphs) and by the SHA-256 values of the pair and split files, which match the A1.4 record.
- **Baselines provenance:** Google Colab Tesla T4, device `cuda`, different library versions and commit from the GNN runs. The `± std` values in the summary tables are the standard deviation across split seeds.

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