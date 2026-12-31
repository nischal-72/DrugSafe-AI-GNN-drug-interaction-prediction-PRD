# DrugSafe AI

Graph-neural drug–drug interaction (DDI) prediction with an evidence-verified medication query assistant.

> **Research prototype — not medical advice.** DrugSafe AI can be wrong or incomplete, and the absence of a
> warning never means a combination is safe. Always ask a pharmacist or doctor before combining medicines.

DrugSafe AI has two layers:

1. **GNN interaction predictor** — an 86-class DDI model that predicts directed drug pairs `(drug1, drug2)`.
2. **Claim verification layer** — checks generated or pasted medication answers claim by claim against
   reference records and the GNN, with explicit abstention when a claim cannot be verified.

## Contents

- [Quick start: run the web app](#quick-start-run-the-web-app)
- [Setup](#setup)
- [Tests and linting](#tests-and-linting)
- [Data pipeline](#data-pipeline)
- [Checkpoints and training](#checkpoints-and-training)
- [Evaluation and baselines](#evaluation-and-baselines)
- [Google Colab](#google-colab)
- [Results](#results)
- [Dataset and methodology](#dataset-and-methodology)
- [Project structure](#project-structure)
- [Scripts reference](#scripts-reference)
- [Documentation](#documentation)
- [Troubleshooting](#troubleshooting)

## Quick start: run the web app

The app answers a medication question (or checks an answer you paste), verifies each statement against
reference data, and shows the model prediction for every drug pair.

**Requirements:** the processed data in `data/processed/`, the **demo** checkpoint in
`checkpoints/gnn_siamese_demo/`, and `.env` with Groq credentials. Data and checkpoints are git-ignored, so
a fresh clone does not include them.

1. **Restore the runtime assets.** `demo_bundle.zip` in the project root contains the demo checkpoint, the
   processed tables (`pairs`, `multilabel_pairs`, `drugs`, `drug_names`, `db_listed_pairs`), and the LLM
   response cache. Because `*.zip` is git-ignored, obtain the zip from the project maintainer or release
   and unpack it at the repository root:

   ```powershell
   Expand-Archive -Path demo_bundle.zip -DestinationPath . -Force
   ```

2. **Create `.env`** at the repository root (git-ignored; never commit it):

   ```
   GROQ_API_KEY=...
   GROQ_MODEL=openai/gpt-oss-120b
   GROQ_FALLBACK_MODELS=openai/gpt-oss-20b,qwen/qwen3.8-27b
   ```

   `GROQ_API_KEY` and `GROQ_MODEL` are required. `GROQ_FALLBACK_MODELS` is optional. Without the
   credentials the page and `GET /api/health` load, but `POST /api/check` returns `500 internal_error`
   because the LLM client cannot be created.

3. **Start the app** (localhost only) and open <http://127.0.0.1:8000>:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1
   ```

   Or directly, on any OS:

   ```powershell
   .venv\Scripts\python.exe -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000
   ```

The app uses the **demo** checkpoint, which was trained on all pairs and must never be used for evaluation.

### API

| Method | Path | Body |
| --- | --- | --- |
| `GET` | `/api/health` | — |
| `POST` | `/api/check` | `{question, answer_text?, ground_answer=true, drug_overrides?}` |
| `POST` | `/api/predict` | `{drug_a, drug_b}` (DrugBank IDs or names) |

Every response carries a disclaimer. The API allows 20 requests per minute per client, limits request
size, and never logs question or answer text.

### Demo cases

Runs the six demo cases through the real API using Groq (overwrites `docs/demo_cases.md`):

```powershell
.venv\Scripts\python.exe scripts/demo_cases.py
```

## Setup

Tested on Windows with PowerShell and Python 3.11 (CPU-only `torch`). The `.ps1` helper scripts are
Windows-only.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_env.py
```

`scripts/check_env.py` verifies library versions, CUDA availability, molecular featurisation, and a
Siamese GNN forward pass. Check the Groq configuration with:

```powershell
.venv\Scripts\python.exe scripts/check_groq.py
```

Install only `rdkit`, never the legacy `rdkit-pypi`. If both are present, `import rdkit` resolves to the
old build and its DLLs clash with torch (tests die in `compute_morgan_fingerprints`, or importing rdkit
before torch raises `OSError: [WinError 1114] ... c10.dll`). Repair an affected venv with:

```powershell
.venv\Scripts\python.exe -m pip uninstall -y rdkit rdkit-pypi
Remove-Item -Recurse -Force .venv\Lib\site-packages\rdkit, .venv\Lib\site-packages\rdkit.libs, .venv\Lib\site-packages\rdkit_pypi.libs, .venv\Lib\site-packages\rdkit-stubs
.venv\Scripts\python.exe -m pip install rdkit==2026.9.1
```

## Tests and linting

```powershell
.venv\Scripts\python.exe -m pytest --cov=src -m "not slow"
.venv\Scripts\ruff.exe check src scripts tests
```

`pytest -v` also runs the slow tests in `tests/slow/`, which require the full processed data and splits
generated by the data pipeline. Unit and integration tests run offline with fixtures and fixed seeds.

## Data pipeline

Run the complete pipeline (downloads the TDC DrugBank DDI dataset via PyTDC; builds structures, graphs,
directed pairs, symmetric-order mitigation, and splits):

```powershell
.venv\Scripts\python.exe scripts/run_pipeline.py
.venv\Scripts\python.exe scripts/data_report.py   # writes results/data_report.md
```

The pipeline writes processed tables, `label_map.csv`, graphs under `data/graphs/`, and splits under
`data/splits/`. The reference tables used by the app (`drug_names.parquet`, `db_listed_pairs.parquet`) are
not produced by `run_pipeline.py`; they are built from external data by `scripts/build_name_table.py` and
`scripts/build_listed_pairs.py` (and `scripts/build_effect_categories.py` for effect categories), or
restored from `demo_bundle.zip`.

## Checkpoints and training

Checkpoints are git-ignored. There are two frozen `gnn_siamese` checkpoints:

| Checkpoint | Trained on | Used for |
| --- | --- | --- |
| `checkpoints/gnn_siamese_demo/` | all 190,017 pairs | web app and demo only |
| `checkpoints/gnn_siamese_eval/` | S3 seed-0 train split | every evaluation (including masked-index tests) |

The demo model has seen every benchmark pair and must never be evaluated. Training uses the tuned config
for `cold_drug_s3` (from `results/tuning/` or `docs/results/tuning/`) and requires `data/processed/` and
`data/graphs/` from the pipeline. Full training is done on a GPU; CPU is suitable for smoke runs.

```powershell
.venv\Scripts\python.exe scripts/train_final.py --mode eval
.venv\Scripts\python.exe scripts/train_final.py --mode demo
```

The eval checkpoint fits temperature on validation logits and evaluates the test split once; the demo
checkpoint reuses the eval temperature. See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for details.

## Evaluation and baselines

```powershell
# One baseline run
.venv\Scripts\python.exe scripts/run_baseline.py --model morgan_xgb --strategy cold_drug_s3 --seed 0

# Smoke run on a subsample (CPU)
.venv\Scripts\python.exe scripts/run_baseline.py --model gnn_siamese --strategy cold_drug_s3 --seed 0 --subsample 0.1 --smoke

# Full resumable matrix over models, strategies, and seeds
.venv\Scripts\python.exe scripts/run_matrix.py --device cpu

# Aggregate run JSONs into summary CSV/Markdown
.venv\Scripts\python.exe scripts/aggregate_results.py --results-dir results
```

Available models: `majority`, `morgan_xgb`, `deepddi_style`, `gnn_siamese`, `gnn_coattn`. Strategies:
`random` (seeds 0–2), `cold_pair_s1` (0–2), `cold_drug_s2` (0–4), `cold_drug_s3` (0–4). Runs are resumable:
`run_matrix.py` skips any configuration whose result JSON already exists.

Verification-layer evaluation, case studies, and GNN sanity checks use the eval checkpoint:

```powershell
.venv\Scripts\python.exe scripts/eval_masked.py
.venv\Scripts\python.exe scripts/eval_verification.py
.venv\Scripts\python.exe scripts/case_studies.py
```

`eval_verification.py` requires the annotation files under `data/eval/`; see
[`docs/ANNOTATION_GUIDE.md`](docs/ANNOTATION_GUIDE.md). `case_studies.py` uses the `cold_drug_s3` seed-0
test split and graphs from the pipeline and writes results under `docs/case_studies/`.

Package processed data and splits for Colab and verify the archive against its manifest:

```powershell
.venv\Scripts\python.exe scripts/pack_data.py
.venv\Scripts\python.exe scripts/verify_data.py --manifest dist/manifest.json --data-dir data
```

## Google Colab

- `notebooks/colab_gnn.ipynb` — GNN training and evaluation runs on a Colab GPU.
- `notebooks/colab_baselines.ipynb` — baseline matrix runs on a Colab GPU.
- `notebooks/colab_a3b.ipynb` — reduced Milestone A3b matrix (`gnn_coattn` on `cold_drug_s3` and
  `cold_drug_s2`, plus the model-seed noise study on `cold_drug_s3`).

For `colab_a3b.ipynb`:

- Set `STAGE` in Cell 1: `"1"` for `gnn_coattn` `cold_drug_s3`, `"2"` for `gnn_coattn` `cold_drug_s2`,
  `"3"` for `cold_drug_s3` model seeds `1 2`. Run one stage per session (`BATCH_SIZE=256`, `ACCUM_STEPS=2`).
- Cells 1–6 mount Google Drive at `/content/gdrive`, clone the repo with `GITHUB_TOKEN`, unpack
  `drugsafe_data.zip` (built with `scripts/pack_data.py`), and restore finished runs from
  `MyDrive/DrugSafe/a3b_results`.
- Cell 8 launches `scripts/run_matrix.py` in the background (guarded against duplicate runs); Cell 9 syncs
  new or changed files to Drive every 120 s; Cell 10 validates all JSONs and writes
  `MyDrive/DrugSafe/gnn_a3b_results.zip`.
- Install GPU dependencies from `requirements-colab.txt` (CPU `torch` is not installed there).

On a local CUDA laptop (Windows), `scripts/run_a3b_gpu.ps1` launches the same pipeline sequentially; it
is resumable and supports `-IncludeS2ModelSeeds` and `-IncludeS2Ablations`.

## Results

Macro-AUPRC (mean ± std across split partitions, averaged over model seeds within each partition):

| Model | random | cold_pair_s1 | cold_drug_s2 | cold_drug_s3 |
| --- | --- | --- | --- | --- |
| `majority` | 0.0117 ± 0.0001 | 0.0117 ± 0.0001 | 0.0121 ± 0.0003 | 0.0170 ± 0.0005 |
| `morgan_xgb` | 0.7135 ± 0.0133 | 0.7105 ± 0.0043 | 0.4978 ± 0.0279 | 0.3235 ± 0.0344 |
| `deepddi_style` | 0.9136 ± 0.0067 | 0.9157 ± 0.0131 | 0.5750 ± 0.0389 | 0.3396 ± 0.0537 |
| `gnn_siamese` | 0.9551 ± 0.0020 | 0.9627 ± 0.0096 | 0.6497 ± 0.0364 | 0.3878 ± 0.0509 |
| `gnn_coattn` | not run | not run | 0.6488 ± 0.0379 | 0.4009 ± 0.0477 |

- `gnn_siamese` is the demo predictor: co-attention is about 7× slower on CPU for a small S3-only gain
  (+0.0130 macro-AUPRC on `cold_drug_s3`, 5/5 partitions). For `gnn_coattn`, 93–97% of S3 variance comes
  from the held-out drug partition rather than the model seed.
- Full findings: [`docs/results/RESULTS.md`](docs/results/RESULTS.md),
  [`docs/results/model_comparison.md`](docs/results/model_comparison.md),
  [`docs/results/noise_study.md`](docs/results/noise_study.md), and
  [`docs/results/masked_eval.md`](docs/results/masked_eval.md).

## Dataset and methodology

DrugSafe AI processes the TDC DrugBank DDI benchmark into a leak-free, direction-faithful dataset:

- **Size:** 190,017 directed pairs, 1,705 valid drugs, 1,684 unique canonical structures.
- **Classes:** 86 classes (`0..85`): 79 directional (`#Drug1` precipitant, `#Drug2` victim) and 7
  symmetric (reindexed IDs `30, 32, 41, 48, 49, 55, 65`).
- **Graph features:** `node_dim = 45`, `edge_dim = 13`.
- **Symmetric-order mitigation:** for the 7 symmetric classes, pair order is set deterministically before
  splitting via `SHA-256(f"{seed}|{unordered_pair_id}")` without mutating `unordered_pair_id`.
- **Multi-label isolation:** same-direction conflicting multi-label pairs are isolated to
  `data/processed/multilabel_pairs.csv`.
- **Leak-free splitting:** `random` and `cold_pair_s1` group on `unordered_pair_id = f"{min(s1,s2)}|{max(s1,s2)}"`
  to prevent reverse-direction leakage; `cold_drug_s2` and `cold_drug_s3` group by molecular structure.
- **Train/val/test discipline:** train-only fitting, validation-only tuning and early stopping, test read
  once at the end. Metrics are averaged over classes present or scored in each test partition.

`data_manifest_hash` (`9f52d4e2b594f788`) covers the benchmark parquet files (`drugs.parquet`,
`pairs.parquet`) only; use `verify_data.py` for content-integrity checks.

## Project structure

```
configs/            data, featurisation, and verification configuration
docs/               PRD, model card, decisions, evaluation reports, case studies
notebooks/          Google Colab notebooks for GPU runs
scripts/            data, training, evaluation, annotation, and app helpers
src/
  app/              FastAPI app and static web UI
  data/             ingestion, featurisation, pair tables, splits
  eval/             metrics, calibration, evaluation runner
  interfaces/       LLM and predictor interfaces
  models/           baselines and GNN models (dataset, encoder, siamese, coattn)
  train/            training loop and checkpoint freezing
  verify/           claim verification pipeline and evidence sources
tests/              unit, integration, slow, and gate tests (fixtures under tests/fixtures/)
```

## Scripts reference

| Script | Purpose |
| --- | --- |
| `run_app.ps1` | Start the local web app (demo checkpoint) |
| `check_env.py` | Verify dependencies, featurisation, and a GNN forward pass |
| `check_groq.py` | One real Groq request to test `.env` credentials |
| `run_pipeline.py` | Full data pipeline (ingest, featurise, pairs, splits) |
| `data_report.py` | Dataset/partition report → `results/data_report.md` |
| `build_name_table.py`, `build_listed_pairs.py`, `build_effect_categories.py`, `build_ddinter_pairs.py` | Build Phase-B reference tables from external data |
| `train_final.py` | Train the frozen `eval` or `demo` checkpoint |
| `predict_demo.py` | Print top-3 calibrated predictions for a SMILES pair |
| `run_baseline.py`, `run_matrix.py` | Single baseline run / full resumable matrix |
| `aggregate_results.py`, `compare_models.py`, `ablation_table.py`, `noise_study.py` | Result aggregation and analysis tables |
| `eval_masked.py`, `eval_verification.py` | Verification-layer evaluations |
| `case_studies.py`, `demo_cases.py`, `run_queries.py` | Case studies and demo/annotation query runs |
| `make_queries.py`, `make_annotation_sheet.py`, `make_review_sheet.py`, `annotate_assist.py`, `auto_label.py` | Annotation workflow |
| `pack_data.py`, `verify_data.py` | Colab data archive and manifest verification |
| `verify_hash_seeds.py`, `check_imported_results.py`, `name_lookup_report.py`, `inspect_conflicts.py` | Reproducibility and audit checks |

Each script documents its usage in its module docstring.

## Documentation

- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — predictor capabilities, calibration, limits, intended use
- [`docs/results/RESULTS.md`](docs/results/RESULTS.md) — Phase A evaluation summary
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — design decisions and rationale
- [`docs/LABEL_DIRECTION.md`](docs/LABEL_DIRECTION.md) — label direction conventions
- [`docs/PRD.md`](docs/PRD.md) — product requirements
- [`docs/ANNOTATION_GUIDE.md`](docs/ANNOTATION_GUIDE.md) — annotation workflow
- [`docs/demo_cases.md`](docs/demo_cases.md) — demo case outputs
- [`docs/case_studies/README.md`](docs/case_studies/README.md) — interpretation case studies

## Troubleshooting

- **`/api/check` returns `500 internal_error`:** `.env` is missing or lacks `GROQ_API_KEY`/`GROQ_MODEL`.
- **`FileNotFoundError: No demo checkpoint`:** unpack `demo_bundle.zip` at the repo root or train it with
  `scripts/train_final.py --mode demo`.
- **`FileNotFoundError: No eval checkpoint`:** train it with `scripts/train_final.py --mode eval`; the eval
  checkpoint is not shipped in the demo bundle.
- **Slow tests fail on a fresh clone:** they need `data/splits/` from `scripts/run_pipeline.py`.
- **RDKit/torch DLL errors on Windows:** see the RDKit repair steps in [Setup](#setup).
- **No Groq key needed for fast tests:** unit and integration tests use stubs and never call the network.
