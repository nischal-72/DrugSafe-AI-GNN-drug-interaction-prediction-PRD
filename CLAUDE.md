# CLAUDE.md — DrugSafe AI

## Goal & Architecture
DrugSafe AI is a two-layer drug–drug interaction (DDI) system:
1. **GNN Interaction Predictor:** Predicts 86-class DDI probabilities for directed drug pairs `(drug1, drug2)`.
2. **Claim Verification Layer (Phase B):** Verifies interaction claims against evidence with explicit abstention and before/after evaluation. **Safety invariant:** the system never states that a drug combination is safe.

## Environment
- **OS / Shell:** Windows, PowerShell (`;` for chaining, never `&&` or POSIX flags).
- **Python:** `.venv\Scripts\python.exe` (Python 3.11, `torch 2.14.1+cpu` locally).
- **Compute:** Local machine is CPU-only (smoke runs only); full GPU runs execute on Colab T4 (`notebooks/colab_*.ipynb`) or a CUDA laptop.

## Working Rules
- Always show real command output; never paraphrase or fabricate numbers.
- Never loosen test tolerances to make a test pass.
- Unit/integration tests must run offline using `tests/fixtures/` with fixed seeds.
- `results/`, `data/`, `checkpoints/`, `*.pt`, `*.npz`, `*.zip` are git-ignored; commit only small summaries/JSONs under `docs/results/`.
- Ask before changing any data processing or splitting logic.
- Run `pytest --cov=src` and `ruff check` before committing; commit with clear messages.

## Data Facts (TDC DrugBank DDI)
- **Raw -> Clean:** 191,808 raw rows -> **190,017** directed pairs, **1,705** valid drugs, **1,684** unique canonical structures.
- **Classes:** **86** classes (`0..85`): **79** directional (`#Drug1` precipitant, `#Drug2` victim) and **7** symmetric (reindexed IDs `30, 32, 41, 48, 49, 55, 65`).
- **Graph Features:** `node_dim = 45`, `edge_dim = 13` (validated on load by `T-L6`).
- **Leakage & Multi-Label:** Pairs preserve directed order `(drug1_id, drug2_id)`. Leakage unit for `random` and `cold_pair_s1` is `unordered_pair_id`. Same-direction conflicting multi-label pairs are isolated to `multilabel_pairs.csv`.

## Splits & Evaluation
- **Strategies:** `random` (3 seeds `0..2`), `cold_pair_s1` (3 seeds `0..2`), `cold_drug_s2` (5 seeds `0..4`, 1 unseen drug), `cold_drug_s3` (5 seeds `0..4`, both drugs unseen).
- Metrics are averaged over classes present/scored in each test partition (`~85.7` random, `~85.3` S1, `~82.8` S2, `~58.8` S3).
- Train-only fitting, val-only tuning/early stopping, test read once at the end.

## Main Results (Macro-AUPRC, Mean ± Std) & Key Decisions
- `majority`: random `0.0117 ± 0.0001`, S1 `0.0117 ± 0.0001`, S2 `0.0121 ± 0.0003`, S3 `0.0170 ± 0.0005`
- `morgan_xgb`: random `0.7135 ± 0.0133`, S1 `0.7105 ± 0.0043`, S2 `0.4978 ± 0.0279`, S3 `0.3235 ± 0.0344`
- `deepddi_style`: random `0.9136 ± 0.0067`, S1 `0.9157 ± 0.0131`, S2 `0.5750 ± 0.0389`, S3 `0.3396 ± 0.0537`
- `gnn_siamese`: random `0.9551 ± 0.0020`, S1 `0.9627 ± 0.0096`, S2 `0.6497 ± 0.0364`, S3 `0.3878 ± 0.0509`
- `gnn_coattn`: S2 `0.6488 ± 0.0379`, S3 `0.4009 ± 0.0477` (`+0.0130` over siamese on S3, 5/5; `93–97%` of S3 variance is from the drug partition).
- **Key Decisions:** `gnn_siamese` is the demo predictor (co-attention is ~7× slower on CPU for a small S3-only gain); `data_manifest_hash = 9f52d4e2b594f788`; model seed `0` uses `seed_<k>.json`, `m>=1` uses `seed_<k>_ms<m>.json`.
- **Checkpoint rule (A4-lite):** all evaluation (including masked-index tests) uses `checkpoints/gnn_siamese_eval/` (S3 seed 0 train set). `checkpoints/gnn_siamese_demo/` was trained on all 190,017 pairs (never out-of-sample on benchmark pairs), reuses the eval temperature and used a constant LR; it is for the demo/Phase B only. Predictor outputs are benchmark label texts, not clinical statements. Checkpoints are git-ignored and `gnn_siamese_eval/` is in none of the zips: rebuild it with `python scripts/train_final.py --mode eval` before running anything that evaluates.
- **`data_manifest_hash`:** covers `BENCHMARK_PARQUETS` (`drugs.parquet`, `pairs.parquet`) only, so Phase-B reference tables do not move the stamp (DECISIONS #54). It hashes name + byte size; use `compute_data_manifest_hash_v2` when content integrity matters.

## Code Layout & Main Commands
- `src/data/` (ingestion, featurisation, pair_table, splits), `src/eval/` (metrics, runner, schema), `src/models/baselines/`, `src/models/gnn/` (dataset, encoder, siamese, coattn), `src/train/` (trainer), `scripts/`, `docs/`.
- Commands:
  - `.venv\Scripts\python.exe -m pytest --cov=src -m "not slow"`
  - `.venv\Scripts\ruff.exe check src scripts tests`
  - `.venv\Scripts\python.exe scripts/run_baseline.py --model gnn_siamese --strategy cold_drug_s3 --seed 0 --subsample 0.1 --smoke`

## Phase Status
- **Done:** Phase A Milestones A1–A3 (data pipeline, evaluation harness, baselines, `gnn_siamese`, `gnn_coattn`, noise study).
- **Next:** A4-lite (explanation/calibration), then Phase B (claim verification layer) and Phase C (web app). Time is short: prefer the simplest design that works and keep optional extensions out.

