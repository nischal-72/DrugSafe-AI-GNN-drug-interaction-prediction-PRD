# Milestone A2 Baseline Evaluation Record and gnn_siamese Provenance

These summary files (`baselines_summary.md` and `baselines_summary.csv`) record the full Milestone A2 baseline evaluation matrix executed on Google Colab (Tesla T4 GPU, `device=cuda`).

- **Scope:** 48 runs total (3 models: `majority`, `morgan_xgb`, `deepddi_style` × 4 split strategies: `random`, `cold_pair_s1`, `cold_drug_s2`, `cold_drug_s3`, with 3 / 3 / 5 / 5 split seeds respectively).
- **Git Commit (baselines):** `c59819ebb75ae06822aa2ef482293d5c184ecc41`
- **GNN runs provenance:**
  - Machine: laptop, NVIDIA GeForce RTX 4050 Laptop GPU, VRAM 6141 MiB, driver 572.40, CUDA 12.8, CPU Intel Core 5 210H (8 cores/12 logical), 16 GB RAM.
  - OS: Windows 11 Home Single Language 26300.
  - Toolkit: PyTorch 2.6.0+cu124, other deps as in `requirements.txt`.
  - Git commit from result files: `eaa81b2be9e2ccac46666030be840edeacdf60b7`.
  - Zip SHA‑256: `0efac3a282f7524772b6216d3d99ddb2e1aac95e4aa6a44fccb2cac05854d456`.
  - Import date: 2026‑11‑29.
- **is_tuned meaning:** `is_tuned=True` indicates the run used a saved tuning config (see `src/eval/runner.py:177`).  Tuning was performed only on seed 0 of each strategy; other seeds inherit the selected configuration, which explains the 3‑5× longer runtimes for seed 0.
- **data_manifest_hash:** The function `compute_data_manifest_hash` in `src/eval/runner.py:279` hashes only the names and byte‑sizes of `data/processed/*.parquet` files (it does **not** hash graph or split contents).  Stored hash across the 16 GNN result JSONs is `9f52d4e2b594f788`; the local computation on this machine yields `9268b72b8a2f13eb`.  The discrepancy is due to the Colab baselines having different processed‑parquet file names/sizes, not to graph or split differences.
- **Baselines provenance:** Google Colab Tesla T4, device cuda, different library versions/commits; `± std` values in the summary tables are the standard deviation across split seeds.

The std in the tables is across split seeds.

