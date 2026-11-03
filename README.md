# DrugSafe AI

Graph-neural drug–drug interaction (DDI) prediction with an evidence-verified medication query assistant.

## Setup Instructions

### Prerequisites
- Python 3.11 installed (compatible with Python 3.10 to 3.12).
- Operating System: Windows / Linux / macOS.

### Installation

1. Create and activate a virtual environment:
   ```bash
   py -3.11 -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. Upgrade pip and install dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Running the Data Pipeline & Generating Reports

Run the complete data pipeline (ingestion, featurisation, directed pair construction, symmetric mitigation, and split generation):
```bash
python scripts/run_pipeline.py
```

Generate the comprehensive dataset and partition analysis markdown report (`results/data_report.md`):
```bash
python scripts/data_report.py
```

### Running Baseline Evaluations (Phase A — Milestone A2)

Run an individual baseline evaluation (e.g. Morgan XGBoost on cold-drug S3 seed 0):
```bash
python scripts/run_baseline.py --model morgan_xgb --strategy cold_drug_s3 --seed 0
```

Run smoke test on subsample locally (CPU-only):
```bash
python scripts/run_baseline.py --model morgan_xgb --strategy cold_drug_s3 --seed 0 --subsample 0.1 --smoke
```

Run the full matrix across all models, strategies, and seeds (resumable):
```bash
python scripts/run_matrix.py --device cpu
```

Aggregate run JSON results into summary CSV and Markdown tables:
```bash
python scripts/aggregate_results.py --results-dir results
```

Package processed data and splits with content manifest for Google Colab:
```bash
python scripts/pack_data.py
python scripts/verify_data.py --manifest dist/manifest.json --data-dir data
```

### Running Tests

Run fast unit and integration tests (CI default):
```bash
pytest -m "not slow and not gate" --cov=src
```

Run all tests including slow real-data split leakage verification:
```bash
pytest -v
```

Run code formatting and linting:
```bash
ruff check .
```

## Dataset & Pipeline Architecture (Phase A — Milestone A1.3)

DrugSafe AI implements a leak-free, direction-faithful processing pipeline for the TDC DrugBank benchmark:
- **Directed Drug Pairs:** Preserves raw input order `(Drug1_ID, Drug2_ID, label)` for the 79 pharmacologically directional interaction classes (67.93% of the dataset) where `#Drug1` is the precipitant/perpetrator and `#Drug2` is the victim drug.
- **Symmetric-Order Mitigation:** For the 7 clinical risk-synergy classes (31, 33, 42, 49, 50, 56, 66), order is deterministically set prior to splitting via `SHA-256(f"{seed}|{unordered_pair_id}")`. This eliminates order artifacts, balancing the pooled `Drug1_ID < Drug2_ID` fraction from **0.6300** to **0.4990** (~50.00% target) without mutating the leak-free `unordered_pair_id`.
- **Multi-Label Isolation:** Same-direction multi-label pairs (289 pairs) are isolated to `data/processed/multilabel_pairs.csv` to keep the single-label benchmark clean.
- **Leak-Free Partitioning:** Random and Cold-Pair (S1) splits group strictly on `unordered_pair_id = f"{min(s1,s2)}|{max(s1,s2)}"`, preventing reverse-direction leakage. Cold-Drug S2 and S3 group by molecular structure, evaluated across K=5 seeds (0..4).
- **Indexing Safety:** Verified by test `T-D10`, asserting that `label_map.csv` and pairs table `is_symmetric` flags strictly align across all 86 classes (reindexed `0..85`).

