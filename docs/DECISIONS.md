# Project Decisions Log

This document records architectural, data, and testing decisions made during the implementation of DrugSafe AI.

## Phase A - Milestone A1

### 1. PyTorch CPU Distribution
- **Decision:** Install PyTorch CPU distribution (`torch==2.14.1+cpu`) on Windows for local testing and CI.
- **Rationale:** PRD section 13 states CPU inference is required and task specifies CPU build is fine for Phase A milestone A1. It reduces download size by ~2GB and ensures complete reproducibility on machines without dedicated CUDA environments.

### 2. PyTorch Geometric Installation
- **Decision:** Plain pip install of `torch_geometric` without optional C++ extension wheels (`torch-scatter`, `torch-sparse`).
- **Rationale:** Explicit requirement in task description to maintain cross-platform simplicity and ease of setup.

### 3. Molecular Featurisation & Representation
- **Decision:**
  - Atom (node) features:
    1. Atomic number (one-hot: H, B, C, N, O, F, P, S, Cl, Br, I, other -> 12 dims)
    2. Degree (one-hot: 0 to 5 -> 6 dims)
    3. Formal charge (integer: scalar 1 dim or one-hot -2, -1, 0, +1, +2, other -> 6 dims)
    4. Hybridisation (one-hot: SP, SP2, SP3, SP3D, SP3D2, other -> 6 dims)
    5. Aromaticity (binary flag -> 1 dim)
    6. Hydrogen count / total degree of H (one-hot: 0 to 4 -> 5 dims)
    7. Ring membership (binary flag -> 1 dim)
    8. Chirality (one-hot: None, R, S, other -> 4 dims)
    Total node feature dim: 41.
  - Bond (edge) features:
    1. Bond type (one-hot: Single, Double, Triple, Aromatic -> 4 dims)
    2. Conjugation (binary flag -> 1 dim)
    3. Ring membership (binary flag -> 1 dim)
    4. Stereo (one-hot: None, Any, Z, E -> 4 dims)
    Total edge feature dim: 10.
  - Directed edges: Each chemical bond is represented as two directed edges (u -> v and v -> u) with identical edge attributes.
- **Rationale:** Matches exact requirements in FR-A2 and satisfies T-D1 (ethanol has 3 heavy atoms, 2 single bonds -> 4 directed edges; aspirin has 13 heavy atoms, 13 bonds -> 26 directed edges).

### 4. Fragment Handling and Salt Stripping
- **Decision:** Strip salts by keeping only the largest molecular fragment by heavy atom count. Canonicalize SMILES using RDKit's `MolToSmiles(mol, canonical=True)`.
- **Rationale:** Required by FR-A2 and verified by T-D4 (sodium acetate `CC(=O)[O-].[Na+]` strips `[Na+]` to leave the 4-heavy-atom acetate).

### 5. Pair Table Canonicalization & Structure IDs
- **Decision:**
  - Standardize drug pair IDs such that `(min(id1, id2), max(id1, id2))` forms an unordered canonical pair.
  - Collapse duplicate structures: Drugs sharing the identical canonical SMILES are mapped to a single `structure_id`. Unordered pairs of `(structure_id1, structure_id2)` are deduplicated.
  - Self-pairs `(structure_id1 == structure_id2)` are discarded.
  - If conflicting labels exist for the same unordered pair, record them in the exclusion/conflict report; default resolution retains the first recorded label with a warning.
- **Rationale:** Adheres strictly to FR-A3 and ensures cold-drug splits (grouping by structure ID) do not leak identical chemical structures across train/val/test partitions.

### 6. Split Strategy Invariants (FR-A4)
- **Decision:**
  - Random: Partition unordered pairs randomly according to train/val/test ratios (default 0.7 / 0.1 / 0.2).
  - Cold-Pair (S1): Test pairs are held out, but every test drug must appear in at least one training pair.
  - Cold-Drug S2: A fraction of drugs are held out. Test pairs consist of exactly one held-out drug and one training drug. Pairs between two held-out drugs or between validation and test drugs are discarded and logged.
  - Cold-Drug S3: Both drugs in every test pair belong to the held-out test drug set. Pairs mixing train-test, train-val, or val-test are discarded and logged.
  - Partitioning is strictly grouped by `structure_id` so duplicate structures never straddle splits.
- **Rationale:** Fully adheres to PRD section 7.2 FR-A4 and ensures all leakage tests T-S1 through T-S8 pass.

## Milestone A1.2 (Revision 1.1) — Label Directionality & Partition Refinements

### 7. Directed Pairs (Decision D1)
- **Decision:** Drug pairs are strictly **DIRECTED** tuples `(drug1_id, drug2_id, label)`. Drug IDs are never swapped or alphabetically sorted.
- **Rationale:** Investigation proved 79 of 86 interaction types (91.86%, 128,924 pairs, 67.85% of the dataset) are pharmacologically directional, where `#Drug1` is the perpetrator/precipitant and `#Drug2` is the victim/object. Alphabetical ID sorting inverted biological meaning for all directional interactions.

### 8. Cross-Partition Leakage Unit (Decision D2)
- **Decision:** The leakage unit across train, val, and test partitions in Random and Cold-Pair (S1) splits is `unordered_pair_id = f"{min(s1, s2)}|{max(s1, s2)}"`, constructed from deterministic structure IDs.
- **Rationale:** Prevents reverse-direction leakage: if directed pair `(A, B)` is in train, reverse-directed pair `(B, A)` is guaranteed to be in train (never in val or test). Cold-drug splits (S2/S3) continue partitioning at the structure/drug set level.

### 9. Duplicate Resolution & Multi-Label Isolation (Decision D3)
- **Decision:**
  - Reverse-direction pairs `(A, B, x)` and `(B, A, y)` are preserved as two valid distinct samples.
  - Same directed pair with conflicting labels `(A, B, x)` and `(A, B, y)` (289 raw pairs) represents genuine co-occurring multi-label effects (e.g. enzyme inhibition + increased serum concentration); these are excluded from single-label benchmark and saved to `data/processed/multilabel_pairs.csv`.
  - Same directed pair with identical label `(A, B, x)` retains the first instance.
  - Equivalent deduplication applied at the structure level; structure-level multilabels saved to `data/processed/struct_multilabel_pairs.csv`.
- **Rationale:** Preserves real biological dual interactions while eliminating noise and multi-label contamination from the single-label classification benchmark.

### 10. Directionality Metadata (Decision D4)
- **Decision:** `data/processed/label_map.csv` is enriched with `is_symmetric` (boolean) and `template_text` (raw template description). The processed pairs table carries `is_symmetric`.
- **Rationale:** Enables downstream models and evaluation metrics to treat the 7 symmetric risk-synergy classes (31, 33, 42, 49, 50, 56, 66) appropriately. Note that five templates read *"when #Drug1 is combined with #Drug2"*, while two (hypertension [31] and heart failure [50]) read *"when #Drug2 is combined with #Drug1"*; both phrasings represent mutual elevation of clinical risk and are symmetric in pharmacological meaning.

### 11. Task 1 Ordering-Artifact Check & Mitigation
- **Findings:**
  - Directional classes pooled `Drug1_ID < Drug2_ID` fraction: **0.4968** (deviation: 0.32pp from 50%).
  - Symmetric classes pooled `Drug1_ID < Drug2_ID` fraction: **0.6300** (deviation: **13.00pp** from 50%, driven by Class 49 at 63.07% and Class 50 at 3.85%).
  - Trivial logistic regression classifier (order + numeric IDs -> symmetric vs directional): accuracy = **0.6799**, exactly equal to majority baseline (**0.6799**, delta = **+0.0000**). ID order alone provides zero discriminative gain over class priors.
- **Initial Observation:** Symmetric classes in raw TDC exhibited a 13pp order imbalance toward `Drug1_ID < Drug2_ID` (specifically in Class 49, 60,751 rows at 63.07%).

## Milestone A1.3 — Symmetric-Order Pipeline Mitigation & Indexing Safety

### 12. Pre-Split Symmetric-Order Mitigation
- **Decision:**
  - For rows where `is_symmetric` is True, assign (drug1_id, drug2_id, structure1_id, structure2_id) deterministically via `SHA-256(f"{seed}|{unordered_pair_id}")`.
  - The first byte's parity decides whether the lexicographically smaller structure ID goes first (even) or second (odd).
  - Seed is sourced from config (`seed: 42`).
  - Directional rows are strictly preserved in raw TDC order (never reordered).
  - `unordered_pair_id` remains `min|max` and is unchanged.
  - Applied BEFORE dataset splitting so all downstream partitions are stable and consistent.
- **Results:**
  - Post-mitigation pooled symmetric `Drug1_ID < Drug2_ID` fraction dropped from **0.6300** to **0.4990** (near 0.5000 target).
  - Class 49 (60,445 rows) dropped from 0.6307 to **0.4989**.
  - Class 33 dropped from 0.6787 to **0.4910**.
  - Class 50 increased from 0.0385 to **0.5385**.
  - Class 66 increased from 0.2500 to **0.5197**.
  - Rotational data augmentation remains a separate training-time capability for Phase A2.

### 13. Indexing Safety & Class Verification (Test T-D10)
- **Decision:** Exactly 7 classes have `is_symmetric=True`. In original TDC 1-based labels they are `{31, 33, 42, 49, 50, 56, 66}`; in the reindexed 0..85 space they are `{30, 32, 41, 48, 49, 55, 65}`.
- Added comprehensive unit test `T-D10` asserting that `pairs_df.is_symmetric` strictly equals `label_map.csv.is_symmetric` for every row, prints all 7 template texts beside their reindexed IDs, and verifies 0..85 reindexed values.

## Phase A - Milestone A2 (Evaluation Harness & Baselines)

### 14. XGBoost Early Stopping on Validation mlogloss (Deviation from FR-A8)
- **Decision:** Use XGBoost's native `mlogloss` for tree-level early stopping (`early_stopping_rounds=10`), and subsequently compute and log validation macro-AUPRC on the selected model iteration.
- **Rationale:** PRD FR-A8 specifies early stopping on validation macro-AUPRC. However, computing one-vs-rest macro-AUPRC across all 86 classes inside XGBoost's inner boosting callback requires Python callbacks after every boosting round, which slows down CPU/GPU training by an order of magnitude and creates edge cases when the validation partition lacks instances of some classes (e.g. in Cold-Drug S3). Native `mlogloss` is evaluated directly in C++/CUDA, provides a convex loss surrogate for calibration and ranking, and converges reliably. Validation macro-AUPRC is evaluated after stopping and logged in all run JSONs and summary tables.

### 15. Order-Aware Baselines & Training Augmentation
- **Decision:** Baselines construct order-preserving concatenated pair features `[f(drug1), f(drug2)]`. For training rows where `is_symmetric` is True, a reverse copy `(drug2, drug1)` is added with the identical label. Validation and test sets are evaluated strictly on their stored ordering.
- **Rationale:** Aligns with FR-A5 and Decision D1. Concatenation maintains directional information for the 79 directional interaction classes, while training-time swap augmentation allows models to learn rotational invariance on the 7 symmetric classes without corrupting directional pairs.

### 16. DeepDDI Reference Set & PCA Fitting (Train-Only Isolation)
- **Decision:** The structural reference set for DeepDDI similarity profiles consists strictly of unique molecular structures appearing in the training split. PCA to 50 dimensions is fitted exclusively on the train similarity matrix. Self-similarity entries are zeroed.
- **Rationale:** Prevents data leakage from validation or test drugs into baseline representations. Test structures are projected through the frozen training reference set and PCA model.

### 17. Class Space & Absent Class Handling
- **Decision:** All models return an `(N, 86)` probability distribution where rows sum to 1.0. For classes absent from the training partition, output probabilities are strictly 0.0.
- **Rationale:** Guarantees uniform matrix dimensions and downstream inference contracts across all models and split strategies.

## Phase A - Milestone A3a (GNN Encoder, Siamese Pair Model, Training Loop)

### 18. Molecular Graph Feature Dimensions (45/13 vs 41/10) & Cache Alignment
- **Decision:** All molecular graphs in `data/graphs/` and the aggregated in-memory graph store `data/graphs_store.pt` are standardized to **45 node dimensions** and **13 edge dimensions**, exactly matching `configs/featurisation.yaml`.
- **Difference from Original 41/10 Estimate:** The early PRD estimate (41 node, 10 edge) assumed 1-dim scalar flags for booleans and omitted `other` fallback buckets on several categorical encodings. In `configs/featurisation.yaml`, all categorical features use explicit `allow_other: true` buckets and boolean flags (`is_aromatic`, `is_in_ring`, `is_conjugated`) are 2-dim one-hot vectors `[False, True]`, yielding `12+7+6+6+2+6+2+4 = 45` node dims and `5+2+2+4 = 13` edge dims.
- **Rationale:** An earlier caching optimization check in Milestone A1 skipped re-featurising 164 molecular graphs that had 12-dim edge features generated under an older schema. While pairwise independent forward passes succeeded, batch collation via `torch_geometric.data.Batch.from_data_list` failed with tensor shape mismatch along dimension 1. Re-featurising all 1,684 graphs using canonical `smiles_to_data` ensures consistent tensor shapes (45 node features, 13 bond features) across the dataset, and `load_graph` / `load_graph_store` now validate these dimensions loudly on load (test `T-L6`).

## Phase A - Milestone A3b (Co-Attention, Model Seeds, Ablations, Noise Study)

### 19. Bidirectional Cross-Attention & 6 GB GPU Memory Safety
- **Decision:** `CoAttnPairGNN` (`src/models/gnn/coattn.py`, registered as `gnn_coattn`) uses a shared graph encoder, `to_dense_batch` per-pair atom padding, separate multi-head cross-attention projections (`1->2` and `2->1`, default 4 heads), residual `LayerNorm(H + Dropout(context))`, masked mean+max pooling, and the same order-aware `[z1', z2', z1' - z2', z1' * z2']` fusion MLP as `gnn_siamese`.
- **Memory Safety:** Default physical `--batch-size 128` with `--accum-steps 4` keeps effective batch size at `512` on 6 GB VRAM GPUs. `GNNTrainer` additionally catches `torch.cuda.OutOfMemoryError`, clears cache, and retries the batch once split into halves.

### 20. Ablation Switches & `use_edge_features=False` Semantics
- **Decision:** Both `SiamesePairGNN` and `CoAttnPairGNN` record `encoder` (`gine`/`gin`/`gat`), `use_edge_features`, `pair_mode` (`coattn`/`siamese`/`single_drug1`/`single_drug2`), and `use_fingerprint` in every run JSON. When `use_edge_features=False` with `encoder="gine"`, `edge_attr` is zeroed out before `GINEConv` (preserving layer architecture/parameter count while ignoring bond attributes), whereas `encoder="gin"` uses PyG `GINConv` without edge inputs.
- **Tuning Regularisation:** Because `gnn_siamese` training curves overfit after ~5 epochs, the third `gnn_coattn` tuning candidate uses stronger regularisation (`dropout=0.3`, `weight_decay=5e-4`).

### 21. Model Seeds, Partition-First Averaging & `data_manifest_hash_v2`
- **Decision:** Model seed index `0` writes `seed_<k>.json` (preserving backward compatibility with all existing 64 runs where `model_seed = 42 + k`), and `m >= 1` writes `seed_<k>_ms<m>.json`. `aggregate_results.py` and `compare_models.py` average model seeds within each `(model, strategy, split_seed)` partition before computing cross-partition statistics.
- **Manifest Hash v2:** Added `compute_data_manifest_hash_v2` hashing the sorted manifest file list and per-file SHA-256 content hashes across `processed/`, `splits/`, and `graphs/`, stored alongside `data_manifest_hash`.

### 22. Demo Predictor Selection, Reduced A3b Scope, Mixed Hardware & Hash Resolution
- **Demo Predictor (`gnn_siamese`):** `gnn_siamese` is selected as the demo predictor. `gnn_coattn` is ~7× slower per epoch on CPU (~33.6s vs ~4.5s in local smoke runs) and yields only `+0.0130` macro-AUPRC on `cold_drug_s3` (`-0.0009` on `cold_drug_s2`); co-attention remains in the write-up as an experimental comparison.
- **Reduced A3b Scope:** `gnn_coattn` on `random` and `cold_pair_s1`, the ablation matrix, and `cold_drug_s2` extra model seeds (`ms=1,2`) were skipped due to compute/time constraints.
- **Mixed Hardware Provenance:** Runs were executed across Google Colab T4s (baselines, `gnn_coattn` stages 1–3, and `gnn_siamese` `ms=1,2` noise study across two Colab accounts) and an RTX 4050 Laptop GPU (`gnn_siamese` 16 split-seed runs), as detailed in `docs/results/README.md`.
- **Hash Discrepancy Resolved:** All 64 baseline/siamese result JSONs (and all 30 A3b JSONs) store `data_manifest_hash = 9f52d4e2b594f788`, which matches `compute_data_manifest_hash("data")` locally. The earlier `9268b72b8a2f13eb` value came from a different computation in the import checker and is invalid.




## Phase A - Milestone A4-lite (Frozen Predictor, Calibration, Minimal Interpretability)

### 23. Two Frozen Checkpoints (`scripts/train_final.py`)
- **Decision:** `gnn_siamese` only (co-attention stays supported in code and tests but is not trained here, see #22). Config = `results/tuning/gnn_siamese_cold_drug_s3.json` (`hidden_dim=128, num_layers=3, dropout=0.1, lr=1e-3, max_epochs=60`) plus the same wrapper defaults the matrix runs use (AdamW `weight_decay=1e-4`, `reduce_on_plateau`, `sqrt_inv` class weights, batch 512, patience 8), model seed index 0 (RNG seed 42).
  - `checkpoints/gnn_siamese_eval/`: trained on the `cold_drug_s3` seed 0 train set with early stopping on val macro-AUPRC; the test set is scored once at the end. This is the only checkpoint with a valid test score.
  - `checkpoints/gnn_siamese_demo/`: same config on all 190,017 pairs for `best_epoch(eval) = 10` epochs, no validation set, no early stopping. Without a validation signal `ReduceLROnPlateau` never steps, so the demo model trains at a constant `lr=1e-3`, whereas the eval run had halved the LR at epoch 7. Accepted: it is the simplest faithful "same config, fixed epochs" retrain; the demo model has no test score by construction.
- **Frozen format** (`src/train/freeze.py`, also used by tests): `model.pt` (state_dict only), `config.json` (model config, `config_hash`, `train_classes`, `temperature`, git commit, library versions), `label_map.csv` (reindexed `label`, `is_symmetric`, `template_text`), `metrics.json`, `training_curve.json`, `heldout_test_drugs.csv` (empty for demo). `trainer_best.pt` is the trainer's own resume checkpoint and is not used for inference.
- **Reproduction gap:** local CPU eval run (torch 2.14.1+cpu) gives test macro-AUPRC **0.4193** vs **0.3943** stored (CUDA, torch 2.6.0): **+0.0250**, same 60 classes scored. Its best epoch is 10, while the stored run's curve (11 epochs, patience 8) peaked at epoch 3, so the two runs followed different trajectories. The gap is within the S3 cross-partition std (0.0509) and the model-seed spread, but it is not negligible; the stored matrix numbers remain the reported results and this checkpoint is reported separately.
- **Curve length note:** `GNNTrainer.fit` broke out of the epoch loop on early stopping before appending that epoch, so the eval checkpoint's `training_curve.json` lists 17 epochs although 18 were trained. Fixed in the A4-lite follow-up (the `break` now runs after the curve append and log line; test `test_training_curve_records_early_stopping_epoch`, which fails on the old code with `[1, 2] != [1, 2, 3]`). Training itself is unchanged (same epochs, same best-state restore); existing checkpoints and result JSONs are not rewritten, so their curves still omit the stopping epoch.

### 24. Temperature Scaling (FR-A10)
- **Decision:** one scalar temperature fitted by LBFGS on log T to minimise NLL of the eval model's **validation** logits (S3 seed 0). Classes absent from training get logit -1e9 (probability 0), so the 24 of 4,570 val rows whose label never occurs in training are excluded from the fit (their NLL is infinite under any T). Test NLL is likewise reported over the 7,541 / 7,568 rows with a trainable label; ECE (15 equal-width bins, top label) uses all rows.
- **Result:** T = **1.5683**; on the S3 seed 0 test set ECE 0.2139 -> **0.0247**, NLL 2.0195 -> **1.8006**, macro-AUPRC 0.4193 -> 0.4262 (argmax, hence accuracy, unchanged; per-class AUPRC can move because dividing logits by T changes the cross-row ranking of a class's probabilities).
- **Demo model reuses the eval temperature.** The demo model has no held-out data to fit its own (every pair is in its training set; fitting T on training pairs would shrink T toward over-confidence). Same architecture, config and epoch budget make the eval T the best available estimate; its calibration on genuinely new drugs is unverified and stated as a limit in `docs/MODEL_CARD.md`.

### 25. Predictor Interface (FR-A12)
- **Decision:** `src/interfaces/predictor.py` defines `Predictor` (Protocol), pydantic `PairPrediction` (`a_as_drug1`, `b_as_drug1` top-k lists, `confidence` = top calibrated probability over both orders, `model_name`, `model_version` = `sha256(model.pt)[:8]-config_hash[:8]`), `StubPredictor` (hash-seeded Dirichlet, `STUB`/`stub-0`) and `GNNPredictor`. Featurisation reuses `smiles_to_data` (largest fragment, canonical SMILES) and both orders run in one forward pass over a 2-graph batch. `InvalidSmilesError` is the existing featurisation error; `UnknownDrugError` (a `KeyError`) covers DrugBank ids missing from `drugs.parquet`.
- **Scope cut:** FR-A12's atom-level attention output is not part of `PairPrediction` (siamese has no attention); per-atom saliency is available separately from `src/interpret/saliency.py`.

### 26. Minimal Interpretability (FR-A11, reduced)
- **Decision:** gradient x input saliency (sum over atom features of grad * x of the calibrated predicted-class probability, chosen order), rendered as RDKit atom-highlight SVGs (red raises, blue lowers, scaled per molecule). RDKit `SimilarityMaps` was dropped: it fails on molecules with fewer than 2 atoms (case-study smoke run) and writes ~1 MB SVGs.
- **Sanity check (model randomisation):** all layers re-initialised (3 seeds) on the first fixture pair (DB06261/DB00424): Spearman with the trained saliency 0.053 / 0.041 / 0.171 (mean **0.088**, threshold < 0.5), so the maps depend on the learned weights. Cross-attention maps, a second explainer and pharmacophore checks from FR-A11 are deferred.
- **Case studies:** `scripts/case_studies.py` picks, from the S3 seed 0 test set, the 3 most confident correct predictions with distinct predicted classes and drugs, and the most confident wrong prediction whose true class occurs in training (`docs/case_studies/`). These are read from the test set after the model and temperature were frozen.
- **Demo run and smoke check:** demo trained 10 epochs on 190,017 pairs in 2,775 s on CPU (epochs slowed to ~13 min while the laptop ran on battery, ~1.8 min on AC). `scripts/predict_demo.py` on ibuprofen/apixaban returns class 48 (symmetric, increased adverse-effect risk, p = 0.743) with ibuprofen as Drug1 and class 5 ("#Drug1 may increase the anticoagulant activities of #Drug2", p = 0.850) with apixaban as Drug1; the latter's template reads oddly for this pair, which illustrates that outputs are benchmark label texts, not clinical statements. `logs/` is git-ignored.

### 27. A4-lite Follow-up: Provenance
- **Decision:** both checkpoint `config.json` files gain `code_commit = f713d69cf9012aaa16ba945ee2cc88a0288705b8`, the commit containing the training code; `git_commit` (ffb9feb, HEAD at training time, before that code was committed) is kept as recorded. Weights, `config_hash` and `model_version` are unchanged (eval `aaf0b85f-cab5775c`, demo `868ff817-f5b54740`).
- **Future runs:** `scripts/train_final.py` stores the full 40-character HEAD hash as `git_commit` plus `working_tree_dirty` (`git status --porcelain` non-empty, untracked non-ignored files included), so a run from uncommitted code is visible in the checkpoint.
- **Evaluation rule:** every evaluation, including masked-index or benchmark lookups, uses `checkpoints/gnn_siamese_eval/`; the demo checkpoint saw all 190,017 pairs (see `docs/MODEL_CARD.md`, "Demo vs eval checkpoint").
- **predict_demo `--checkpoint {eval,demo}`** (default demo). On ibuprofen/apixaban both rank class 5 first with apixaban as Drug1 (demo 0.850, eval 0.757) and class 48 first with ibuprofen as Drug1 (demo 0.743, eval 0.371). This pair is a benchmark record (DB06605 -> DB01050, class 5) in the S3 seed 0 train split, so it is not an out-of-sample example for either checkpoint; the earlier note that the class 5 text "reads oddly" stands, and it is the benchmark's own label.

## Phase B/C - Milestone BC-1 (Verification Core)

### 28. Kaggle DrugBank 5.1.10 CSV: Names Only, No Interaction Descriptions
- **Check:** `data/external/drugbank_kaggle/drugbank_clean.csv` (git-ignored via `/data/`): 16,762 rows x 40 columns; 596 rows with a null `drugbank-id` dropped -> 16,166 rows for 15,235 unique ids (459 ids repeat: 419 on 2 rows, 17 on 3, the rest on 4 to 94 rows; always with the same `name`; the first row is used for the name). Interaction counts below are over all rows; with the first row per id only, 4,267 cells are non-empty and 153,222 / 190,017 pairs (0.8064) have the partner listed. The `drug-interactions` column (4,478 non-empty cells) holds **only space-separated DrugBank ids** (2,867,056 tokens, all `DB#####`): no interaction description text. The download README lists the included/excluded columns and has no licence text.
- **Coverage:** 1,700 / 1,705 project drugs (0.9971) have a Kaggle row; 155,470 / 190,017 pairs (0.8182) have the partner id listed in either drug's cell, but 0 pairs have a description.
- **Decision:** no `db_interactions.parquet` is written (an id-only table adds nothing over `pairs.parquet`). Record text is the TDC label template filled with Kaggle canonical names; the Kaggle file is used only for `canonical_name`.

### 29. Names, Brands and Normalisation (FR-B1)
- **Name table:** `scripts/build_name_table.py` -> `data/processed/drug_names.parquet`. Synonyms: PubChem PUG REST by canonical SMILES (one request per structure, cached in `data/cache/pubchem/`, resumable; 3 concurrent workers sharing a limiter of 3 request starts/s, since single requests take ~1.5 s). Filter `looks_like_drug_name`: letters/spaces/hyphens/apostrophes only (drops CAS, UNII, ChEMBL and other ids, InChIKeys, brackets and systematic names), <= 40 characters, <= 3 words, no salt/pharmacopoeia words, multi-word names with chemical-group words dropped; <= 15 per drug, canonical name excluded.
- **Brands:** `data/external/brand_map.csv` (98 brand -> generic rows) is assistant-written from general knowledge and tagged `curated (assistant-written; check in_pubchem_synonyms)`; the build prints each row with whether PubChem lists the brand as a synonym of that drug, and keeps rows whose generic matches a canonical name. It lives under the git-ignored `data/` as specified, so it is not versioned.
- **Normaliser:** exact (case-insensitive) lookup over canonical names, synonyms and brands, then rapidfuzz `ratio` (default threshold 88, configurable in `configs/verify.yaml`) for inputs of >= 5 characters. A key shared by several drugs, or fuzzy hits of different drugs within 2 points of the best, returns `ambiguous` with candidates; otherwise `unrecognised`. Free text is scanned longest n-gram first.

### 30. LLM, Claims, Effect Categories, Evidence (FR-B3..B6)
- **LLM:** `requests` (already installed; `httpx`/`openai` are not) against Groq's OpenAI-compatible endpoint. `GROQ_API_KEY`/`GROQ_MODEL` from the environment only; temperature 0; JSON mode with the schema appended to the system prompt; 30 s timeout; up to 3 retries on 429/5xx/timeouts with exponential backoff or `Retry-After`; responses cached in `data/cache/llm/` by sha256(model, system, user). Only status codes and attempt counts are logged.
- **Claims:** the LLM returns drug *names*; the decomposer resolves them with the normaliser and stores `precipitant_id`/`victim_id` plus `drug_status` (worst of the two) so the engine can return `unrecognised_drug`/`ambiguous_claim`. Invalid JSON or schema/category violations get one retry, then `error="invalid_llm_output"` with no claims; an LLM failure gives `error="llm_unavailable"`.
- **Effect categories:** `configs/effect_categories.csv` (from `scripts/build_effect_categories.py`), 20 categories (22 after #32) over the 86 labels; direction is per label (`symmetric` for the 7 symmetric classes). Anticoagulant-increased (5), antiplatelet-increased (52) and bleeding (65) are merged into `bleeding_risk` so that a "raises bleeding risk" claim is not CONTRADICTED by an anticoagulant record for the same pair.
- **Evidence:** `RecordStore` indexes `pairs.parquet` + `multilabel_pairs.csv` (1-based labels shifted to 0-based) by directed pair; `exclude_drugs` hides every record of those drugs (masked-index mode). GNN evidence requests all 86 classes for both orders and sums label probabilities per category. `configs/verify.yaml` selects `predictor: demo` for the app; evaluation must pass `eval`.

### 31. Verdict Engine, tau_high and Summary (FR-B7..B9)
- **Engine:** `decide` is pure. Records alone decide SUPPORTED/CONTRADICTED; the GNN only adds `model_predicted_unconfirmed` (category probability >= tau_high in either order; `model_reverse_order_only` when only the reverse order passes) or `conflict_gnn_agrees_with_claim` on a CONTRADICTED effect claim. Contradictions: interaction recorded for an absence claim, recorded effect denied, `direction_reversed`, `different_effect`. Negated effects and absence claims are never SUPPORTED. `severity` claims are UNVERIFIABLE (`no_evidence`, tag `severity_not_recorded`): the benchmark has no severity. Reason codes for no matching record: `low_model_confidence` when GNN evidence exists but is below tau_high (or above it, with the tag, reason `no_evidence`), `no_evidence` when there is no GNN evidence. The GNN never "agrees" with an absence claim: it has no negative class.
- **tau_high = 0.5:** in the eval model's calibrated reliability table (S3 seed 0 test, `docs/MODEL_CARD.md`), top-label confidence >= 0.467 covers 3,838 / 7,568 pairs (50.7%) with accuracy 0.621, and >= 0.533 covers 39.4% with accuracy 0.660; at 0.5 a calibrated assertion is right more often than wrong on unseen drugs. The engine applies tau to a *category* probability (sum over labels), which is >= the label probability, so it is slightly more permissive than the label-level numbers. **Tuning:** on the eval checkpoint's S3 *validation* set, sweep tau and pick the smallest value whose category-level precision reaches the target (e.g. 0.7); never tune on test, never with the demo checkpoint.
- **Summary:** only the four templates in `APPROVED_TEMPLATES`; a caution line (consult a pharmacist or doctor) for every pair with a record or a model prediction >= tau_high, otherwise "No interaction found in the available sources; this is not proof of safety."
- **Build result:** PubChem returned synonyms for 1,672 / 1,684 structures (8 not found, 4 rejected as bad requests); 1,659 / 1,705 drugs have >= 1 kept synonym (16,184 in total); 1,700 have a Kaggle canonical name (5 fall back to their DrugBank id). All 98 brand rows resolve; 58 also appear in that drug's kept PubChem synonyms (the others may sit beyond the 15-synonym cap).
- **Known strictness:** direction is enforced for every directional label, including `bleeding_risk`. "Ibuprofen increases apixaban's anticoagulant effect" is CONTRADICTED (`direction_reversed`) because the benchmark stores only apixaban -> ibuprofen (class 5), although clinically the bleeding risk is mutual. Treating `bleeding_risk` as symmetric is a candidate change, not made here.

### 32. Bleeding Labels Split by Direction (supersedes the `bleeding_risk` merge in #30 and the "known strictness" note in #29)
- **Decision (user):** `bleeding_risk` now holds only the symmetric label 65 ("risk or severity of bleeding"); label 5 (anticoagulant activities increased) and label 52 (antiplatelet activities increased) are their own directional categories, `anticoagulant_activity_increased` and `antiplatelet_activity_increased`, with strict direction. 22 categories in total.
- **Effects:** a reversed claim on label 65 is SUPPORTED (symmetric match in either order); a reversed claim on label 5 or 52 is CONTRADICTED (`direction_reversed`). Tests: `test_reversed_claim_on_symmetric_bleeding_label_is_supported`, `test_reversed_claim_on_directional_category_is_contradicted`.
- **Consequence:** a generic "X and Y increase bleeding risk" claim is now CONTRADICTED (`different_effect`) for a pair whose only record is directional label 5 or 52. On real data: "Ibuprofen and apixaban together increase bleeding risk" -> CONTRADICTED `different_effect` (record: apixaban -> ibuprofen, label 5). The decomposer must therefore pick `anticoagulant_activity_increased`/`antiplatelet_activity_increased` for drug-specific claims and `bleeding_risk` only for mutual bleeding-risk claims.

### 33. Local Secrets
- `.env` (git-ignored, rule added to `.gitignore`) holds `GROQ_API_KEY` (placeholder) and an empty `GROQ_MODEL`. Nothing loads it automatically: `GroqClient` reads the process environment, so the variables must be exported (or loaded by the app) before use.

### 34. Different-Effect and Implication Semantics (supersedes `different_effect` in #31 and the consequence note in #32)
- **Different effect:** a record of one effect does not show that another effect is false. An effect (or `interaction_present`) claim whose category differs from every record of the pair (both orders, pairs + multilabel table) is UNVERIFIABLE, reason `no_matching_record`, tag `different_effect_recorded`, with all recorded effect texts in the evidence (plus the usual GNN tags). It was CONTRADICTED (`different_effect`) before.
- **Still CONTRADICTED:** `interaction_absent` (or negated `interaction_present`) with any record; reversed direction on a directional category (strict, `direction_reversed`); the opposite direction of the same quantity (`opposite_effect_recorded`), only for record and claim in the same precipitant -> victim order; a negated claim whose effect is recorded (`recorded_effect_denied`) or implied (`implied_effect_denied`).
- **Opposites** (`opposite_category` column of `configs/effect_categories.csv`, set in `scripts/build_effect_categories.py`): `metabolism_increased`/`metabolism_decreased` and `serum_concentration_increased`/`serum_concentration_decreased` only. Excluded labels: 10 and 76 (active metabolites: a prodrug's parent can rise while its metabolite falls) and 42 (protein binding: free fraction, not total level). `therapeutic_efficacy_*` and `hypotension`/`hypertension` are not opposites: each category lumps different activities (e.g. "increase analgesic" vs "decrease sedative").
- **Implications** (`configs/effect_implications.csv`, with a rationale per rule): anticoagulant_activity_increased -> bleeding_risk and antiplatelet_activity_increased -> bleeding_risk (`order=either`: bleeding_risk is the symmetric pair-level category); metabolism_decreased -> serum_concentration_increased and metabolism_increased -> serum_concentration_decreased (`order=same`: the victim's parent-drug level). A claim implied by a record is SUPPORTED with tag `implied_by_record` and the implying record as evidence. An implication from the reversed order of a `same` rule gives UNVERIFIABLE `different_effect_recorded`, not CONTRADICTED. No transitive or derived contradictions (e.g. metabolism_increased does not contradict serum_concentration_increased).
- **Effect on the example:** "Ibuprofen and apixaban together increase bleeding risk" -> SUPPORTED `implied_by_record` (record apixaban -> ibuprofen, label 5), in either drug order.
- **Category-count bound:** `test_all_86_labels_map_to_exactly_one_category` allowed 15..20 categories when there were 20; the user-directed bleeding split (#32) added `anticoagulant_activity_increased` and `antiplatelet_activity_increased`, giving 22, so the upper bound was raised to 22. It is a sanity range on the category design, not a tolerance on a measured result.
- **Fixture:** the offline verdict fixture gained one record, aspirin -> fluconazole label 3 (metabolism_increased), used only by implication/opposite tests.

### 35. Drug Names Need Confirmation Unless Exact (BC-2 1a; supersedes the fuzzy rule in #29)
- Only an exact, case-insensitive match on a canonical name, synonym or brand is `resolved`. A fuzzy hit (rapidfuzz ratio >= 88) is never accepted: it returns `needs_confirmation` with every candidate within 2 points of the best and the score. A key shared by several drugs stays `ambiguous`. Look-alike pairs (hydroxyzine/hydralazine, clonidine/clonazepam, metformin/metronidazole, lamotrigine/lamivudine, prednisone/prednisolone) are tested in both directions with dropped and swapped letters.
- The pipeline stops before the LLM when any mention is `needs_confirmation` or `ambiguous` and returns the candidates. A claim whose LLM-written name is fuzzy gets `drug_status=needs_confirmation` and the verdict UNVERIFIABLE `ambiguous_claim` (tag `name_needs_confirmation`). The golden decomposer case "COUMADIN interacts with ibuprofin." now expects `victim_id=null`, `drug_status=needs_confirmation`.
- **Mention scan (found in the live smoke test):** longest-first fuzzy matching made "bupropion, is" and "Pantoprazole and" fuzzy two-word hits that hid the exact one-word names. `find_mentions` now tries exact names first (longest first) and only then fuzzy, and never fuzzy-matches a span with punctuation inside or a stopword at either end.

### 36. `precise` Labels and `effect_label_id` (BC-2 1b)
- `configs/effect_categories.csv` gains a per-label `precise` column (`scripts/build_effect_categories.py`). False for every label of: other_effect, other_toxicity, therapeutic_efficacy_decreased/increased, metabolic_electrolyte_disturbance, cardiotoxicity, neuromuscular_neurotoxicity, cns_depression, thrombosis_risk, hypotension, hypertension, cns_stimulation_serotonergic (stimulatory vs neuroexcitatory vs serotonergic) and adverse_effects_symmetric (catch-all). Also false for labels 10 and 76 (active metabolites) and 42 (protein binding) inside the otherwise precise serum-concentration categories. 17 of 86 labels are precise.
- The decomposer prompt lists the 86 templates (`id | category | template`) and asks for `effect_label_id` (or null). An id that does not exist or belongs to another category is dropped (the claim stays category-level) rather than failing the decomposition.
- Rule: a record supports an effect claim only if the labels are equal, or the record's label is precise and the claim names no label or a precise one. Otherwise a same-category record gives UNVERIFIABLE `no_matching_record`, tag `category_level_only`, with the recorded texts. The same rule gates `direction_reversed`, implications and opposites, so an imprecise record never supports or contradicts a different label. Test: recorded label 51 ("may decrease the analgesic activities") does not support a label-36 (antihypertensive) claim.

### 37. DrugBank Id-List Tier (BC-2 1c)
- `scripts/build_listed_pairs.py` reads every Kaggle row's `drug-interactions` cell (ids only, #28) and writes `data/processed/db_listed_pairs.parquet`: unordered pairs (`drug_a < drug_b`) among the 1,705 project drugs, listed if EITHER drug's cell names the other, with `by_a`, `by_b` and `has_tdc_label`. Output: 1,433,795 listed unordered pairs over all Kaggle ids (1,433,261 listed by both cells, 534 by one cell only); 470,595 among the 1,705 drugs (0 by one cell only there); 155,637 of those have a TDC label and 314,958 have none; 155,637 / 190,189 TDC unordered pairs (pairs + multilabel) are listed.
- `RecordStore.listed(a, b)` (either order; hidden for `exclude_drugs`, so masked runs hide it too). Rules: `interaction_present` -> SUPPORTED tag `listed_unspecified` when listed or any record exists; `interaction_absent` -> CONTRADICTED when listed (tag `interaction_listed`) or recorded (`interaction_recorded`); an effect claim with no matching record on a listed pair -> UNVERIFIABLE tag `listed_in_drugbank_no_detail`. The safety summary's caution line also fires for a listed-only pair.
- **Known risk (live smoke test):** the decomposer sometimes types a sentence that names a mechanism or a direction ("Esomeprazole impacts diazepam's metabolism") as `interaction_present`; it is then SUPPORTED by the listing although the record runs the other way. The prompt now says `interaction_present` is only for claims with no named effect or mechanism; it still happened in 2 of 19 claims. Annotation will measure it.

### 38. Pipeline and Groq Configuration (BC-2 0, 2)
- `.env` is loaded by `load_env()` in `src/interfaces/llm.py` (python-dotenv is not installed): existing variables win and values are never logged. `scripts/check_groq.py` made one uncached JSON-mode call: `model: openai/gpt-oss-120b`, `latency: 0.73 s`, `json parsed: True`.
- `src/verify/pipeline.check(question, ground_answer=False, predictor="demo")`: mentions -> stop on `needs_confirmation`/`ambiguous`; fewer than two drugs -> `fewer_than_two_drugs`; first 5 drugs only (10 pairs, with a note); pair findings; LLM answer (`ground_answer=True` puts the record lines, or "no record ... not proof of safety", into the system prompt; the app default is True, evaluation uses False); decomposition with the label templates; verdicts; summary. LLM failure (incl. timeout) -> `error=llm_unavailable`, no answer, evidence-only summary. Decomposition failure or no claims -> the answer is returned with `claims_checked=False` and a note to treat it as unverified, never as a checked answer.
- `GroqClient` counts network calls, their seconds and cache hits (no content).

### 39. Masked GNN-Evidence Evaluation (BC-2 3)
- `scripts/eval_masked.py`: 200 pairs (seed 0) from the cold_drug_s3 seed 0 TEST split, both drugs asserted to be in `heldout_test_drugs.csv`; EVAL checkpoint; `RecordStore` with all 314 held-out drugs excluded (records and id list). TRUE claim = true label (category, label id, roles); FALSE claim = a random other category of the same direction kind, avoiding every category recorded for the pair in the test split and the multilabel table.
- Result (`docs/results/masked_eval.md`, from `results/masked_eval.md`): at tau 0.3/0.4/0.5/0.6/0.7 the share of TRUE claims tagged `model_predicted_unconfirmed` is 0.530/0.450/0.365/0.270/0.200 and of FALSE claims 0.025/0.010/0.000/0.000/0.000 (precision 0.955/0.978/1.000/1.000/1.000); every verdict is UNVERIFIABLE, 0 SUPPORTED, 0 CONTRADICTED.
- **Caveat:** FALSE categories are drawn uniformly, so most are rare classes the model gives near-zero probability; the false-alarm rate is optimistic compared with plausible wrong claims (e.g. a common category with the wrong direction). tau_high stays 0.5 (#31).

### 40. Evaluation Scaffolding (BC-2 4, 5)
- `scripts/make_queries.py` -> `data/eval/queries_draft.csv` (100, seed 0): record_directional 30 (15 pairs whose reverse order has no record, asked in both orders), no_record 15 (no TDC record and not listed), brand 15, misspelling 10 (swapped letters, checked not to resolve exactly), forum 15, three_drug 10, unknown_drug 5 (invented names checked to be unrecognised). Drugs come from the 93 with a brand name. It is a draft for review.
- `scripts/run_queries.py` (EVAL predictor, `ground_answer=False`, cached LLM calls) writes the scoring file `claims_to_annotate.csv` and the blind sheet `claims_blind.csv` (query id, claim id, question, claim text, annotator labels, source note, empty `llm_draft_label`/`llm_draft_reason`; no verdicts, tags, evidence or answer). It refuses to overwrite a blind sheet that already has labels unless `--force`.
- `scripts/eval_verification.py` joins the two on (query_id, claim_id). Gold = the agreed label or the single label present; rows where two annotators disagree are counted and left out. Metrics: error exposure = incorrect claims shown SUPPORTED / incorrect claims; false-support rate = incorrect / SUPPORTED; coverage cost = correct claims not SUPPORTED / correct claims; abstention = UNVERIFIABLE / scored; per-verdict precision and recall with correct->SUPPORTED, incorrect->CONTRADICTED, not_checkable->UNVERIFIABLE; Cohen's kappa on doubly-labelled rows. T-B9 checks all of them on an 8-row hand-computed file (kappa 17/23).
- **Live smoke test (5 queries, gpt-oss-120b):** first run 6 network calls in 56.4 s with several HTTP 429 retries (rate limit; retries honoured), and two queries stopped on the mention-scan bug (#35). After the fix the final run made 2 network calls (15.2 s) with 8 cache hits; 5 queries gave 19 claims. One run crashed printing U+2011 to the cp1252 console before writing files; `run_queries.py` now writes stdout as UTF-8.

### 41. Mechanism Guard in the Verdict Stage (BC-2b 1; follows up the risk in #37)
- `decide` now checks every affirmed `interaction_present` claim against `MECHANISM_CUE` (word-initial stems: increas, decreas, reduc, rais, lower, enhanc, inhibit, induc, potentiat, metaboli, concentration, level(s), absorption, clearance, excretion, bleed, prolong, "risk of", toxicity, efficacy, "effect(s) of", activit). On a hit the claim is re-typed as an effect claim (tag `retyped_as_effect`) using the decomposer's `effect_category`, or the category of its `effect_label_id`. With neither, it is UNVERIFIABLE (`ambiguous_claim`, tag `mechanism_unspecified`). The decomposer now keeps `effect_category`/`effect_label_id` on `interaction_present` claims so the guard can use them.
- A plain `interaction_present` SUPPORTED (tag `listed_unspecified`) carries `note = "Listed as interacting in DrugBank; no mechanism or direction verified."`; `run_queries.py` writes it to a `note` column.
- Fixtures: the two mistyped claims from the BC-2 live smoke test (`tests/fixtures/llm/mistyped_claims.json`: "Esomeprazole impacts diazepam's metabolism"; "... the interaction can increase sedation or seizure risk"), both SUPPORTED before the guard and UNVERIFIABLE `mechanism_unspecified` after it. The hallucination-injection test has a mistyped mechanism claim on a listed-only pair.
- Limit: cue words are a heuristic. A mechanism phrased without them (e.g. "competes for CYP3A4") still passes as a bare interaction; the note keeps that SUPPORTED from claiming a mechanism.

### 42. Harder Masked Negatives (BC-2b 2; extends #39)
- `scripts/eval_masked.py` builds up to three FALSE claims per TRUE claim: `reversed` (same label, roles swapped; directional labels only, skipped if that direction is recorded), `opposite` (the `opposite_category`, same roles; metabolism / serum-concentration labels only, skipped if recorded) and `random` (as before). It reports, per kind and tau, the share tagged `model_predicted_unconfirmed` and the share tagged in the claimed order (excluding `model_reverse_order_only`). Summary: `docs/results/masked_eval.md` (copied from `results/masked_eval.md` by the script).
- Result (200 pairs: true 200, reversed 134, opposite 72, random 200; 0 SUPPORTED, 0 CONTRADICTED). Share tagged at tau 0.3 / 0.4 / 0.5 / 0.6 / 0.7: true 0.530 / 0.450 / 0.365 / 0.270 / 0.200; reversed 0.366 / 0.269 / 0.209 / 0.127 / 0.097; opposite 0.042 / 0.042 / 0.014 / 0.014 / 0.000; random 0.025 / 0.015 / 0.000 / 0.000 / 0.000. In the claimed order only: true 0.465 / 0.390 / 0.285 / 0.205 / 0.130; reversed 0.097 / 0.067 / 0.060 / 0.030 / 0.022.
- **Finding:** the engine tags a prediction in either drug order (both orders considered, #31), so a reversed-direction FALSE claim is tagged 20.9% of the time at tau 0.5, against 0.0% for random negatives; the #39 false-alarm rate was optimistic. The verdict is still UNVERIFIABLE and `model_reverse_order_only` marks most of these cases (0.209 -> 0.060 in the claimed order). Requiring the claimed order for directional categories would cut reversed false alarms to 0.060 but also true tags from 0.365 to 0.285; not changed here (a decision for the user).

### 43. Annotation Workflow (BC-2b 4, 5)
- `scripts/make_annotation_sheet.py`: 60 of the 100 draft queries, stratified by type in proportion (record_directional 18, no_record 9, brand 9, forum 9, misspelling 6, three_drug 6, unknown_drug 3; seed 0). record_directional queries are sampled as whole pairs (both orders). It writes `data/eval/annotation_queries.csv` and regenerates `claims_blind.csv` for those queries only; it refuses if the existing blind sheet has any human label.
- `docs/ANNOTATION_GUIDE.md`: plain-language rules. correct only if DDInter, DrugBank or the FDA label states the claim (direction included); incorrect only if a source states the opposite; a "no interaction" claim is incorrect if either source lists an interaction and correct only if both show none; not_checkable for advice and anything the sources do not cover. A missing record is never evidence of safety. Humans write `annotator1_label` / `annotator2_label` in `claims_blind.csv`.
- `scripts/annotate_assist.py`: draft label + one-line reason per claim from the Groq model, which sees only "Question: ... / Claim: ..." (temperature 0, JSON, cached). It writes only `llm_draft_label` / `llm_draft_reason` and asserts every other column is unchanged; failed drafts stay empty with a reason.
- `scripts/make_review_sheet.py` -> `data/eval/review_sheet.csv` (read-only ordering): priority 1 draft incorrect, 2 interaction_absent claims, 3 draft not_checkable or missing, 4 a seeded random 30% of the rest; `review_required` for priorities 1-4.
- `scripts/eval_verification.py`: the human label is `annotator1_label`. PRIMARY metrics on human-reviewed rows only; SECONDARY on all rows with unreviewed LLM drafts accepted (printed as "UNREVIEWED DRAFTS COUNTED AS LABELS"); "pre-annotation agreement" = draft vs human (share equal, kappa); inter-annotator kappa on rows with both annotators. The earlier "disputed rows are left out" rule (#40) is replaced: annotator2 is used only for kappa. T-B9 covers both modes on hand-computed 8-row files.

### 44. Full 100-Query Run (BC-2b 3)
- `scripts/run_queries.py` on all 100 draft queries: Groq `openai/gpt-oss-120b`, `ground_answer=False`, EVAL predictor, one model (no fallback). It ran in two parts (paused overnight and resumed from the LLM cache). Part 1 reached q058 with 81 HTTP 429 retries; part 2 made 40 network calls in 3,570.8 s (about 89 s per call, mostly waiting out 429s; 37 retries) with 114 cache hits, wall time 3,574.9 s. A final regeneration (after adding the `note` column, which an earlier edit had silently missed) made 0 network calls with 154 cache hits.
- Result: 77 queries answered and decomposed into 320 claims; 16 stopped at `needs_confirmation`, 7 at `fewer_than_two_drugs`. Claim types: effect 173, advice 83, interaction_absent 40, interaction_present 13, other 10, severity 1. Verdicts: UNVERIFIABLE 267, CONTRADICTED 34, SUPPORTED 19. Reasons: no_matching_record 102, out_of_scope 93, record_contradicts 34, ambiguous_claim 26, low_model_confidence 26, record_confirms 19, no_evidence 18, unrecognised_drug 2. All 4 bare-interaction SUPPORTED verdicts carry the listed note.
- The mechanism guard (#41) fired on 8 claims, all `mechanism_unspecified` (0 re-typed: the decomposer gave no category for any of them), e.g. "Omeprazole and amiodarone interact via CYP2C19 inhibition."
- Stopped queries: all 10 misspellings (8 `needs_confirmation`, by design; "Zolpdiem" and "Diazpeam" score below the fuzzy threshold, so those queries end as `fewer_than_two_drugs`); all 5 unknown-drug queries (`fewer_than_two_drugs`, as intended); 5 forum queries ("Someone on a forum said you can mix ..."); 3 queries with diphenhydramine (q003, q004, q033).
- **Name-table problems found (not fixed; they need a decision on name-table building):** (1) "mix" resolves exactly to mitoxantrone (DB01204) because PubChem lists the abbreviation "MIX" as a synonym. In the forum queries "forum" also fuzzy-matches the ceftazidime brand "Fortum" (90.9), so they stopped; otherwise "mix" would have silently added mitoxantrone as a third drug. The name table has 362 keys of 4 letters or fewer, so other short abbreviations may collide with ordinary words. (2) "Diphenhydramine" is ambiguous because PubChem lists it as a synonym of dimenhydrinate (DB00985), a salt that contains it.
- Annotation subset (#43): 60 queries (record_directional 18, no_record 9, brand 9, forum 9, misspelling 6, three_drug 6, unknown_drug 3), giving 197 claims from 46 queries. The other 14 queries have no claims: 6 misspelling and 3 unknown-drug queries (stopped by design), forum q076 and q079, no_record q033, and record_directional q003/q004 (the name-table problems above).

### 45. Groq Model Fallback on Rate Limits
- `GroqClient` reads `GROQ_FALLBACK_MODELS` (comma-separated) after `GROQ_MODEL`. Local `.env` (git-ignored): `openai/gpt-oss-120b`, then `openai/gpt-oss-20b`, then `qwen/qwen3.8-27b`. These are the general chat models in the live `/models` list. Left out: `openai/gpt-oss-safeguard-20b` (a safety classifier), `allam-2-7b` (4k context, too short for the 86-label prompt), and the prompt-guard, TTS and Whisper models.
- On 429, 5xx or a timeout, the client tries the next model straight away. It sleeps (Retry-After, else backoff) only after every model in a round has failed. With a single model it behaves exactly as before. Each answer is cached under the model that gave it, and a cached answer from any listed model is reused. `last_model` and `model_calls` record which model answered; they hold names only, never content.
- Consequence: all 100-query answers and decompositions (#44) came from `gpt-oss-120b`, since that run had no fallback configured. LLM drafts (#43) may mix models. The script prints answers per model. Drafts are only pre-annotations, and the primary metrics use human labels only. A smaller model may give weaker drafts, which shows up in the pre-annotation agreement.
- Draft run with fallback: 197/197 claims drafted (correct 129, not_checkable 45, incorrect 23). Answers by model: gpt-oss-120b 15, gpt-oss-20b 90, qwen3.8-27b 92. 182 network calls in 274.6 s, compared with about 89 s per call without fallback. Review sheet: 120/197 claims require review (draft incorrect 23, no-interaction 24, draft not_checkable 40, random 30% sample 33). No human labels exist yet, so primary metrics are n/a.

### 46. Name Lookup: Stoplist, Alias Length, Canonical Tiebreak (BC-2c D1; data logic change approved for this fix only)
- `configs/name_stoplist.txt` (223 words): function words, common question words, drug-class words (antihistamine, NSAID, statin, ...) and English words found matching names in the BC-2b answers (raise 102 fuzzy hits, rise, rises, sugar, depress, minor, drops, receptor, mix, forum). A stoplist word is never indexed as a name, never fuzzy-matched, is skipped as a one-word mention, and may not start or end a multi-word fuzzy span. "alcohol" is deliberately not on the list (ethanol questions are real questions). No stoplist word equals a canonical name.
- Synonyms and brands need at least 5 characters (`MIN_ALIAS_LEN`); canonical names are exempt ("Iron" is the only canonical name under 5). Removed: 366 short synonyms (358 distinct; no brand is under 5) plus 4 stoplist synonyms: MAY (nelarabine), MIX (mitoxantrone), Rise (clotiazepam), sugar (iron sucrose). Report: `scripts/name_lookup_report.py` (50 random removed entries in its output, e.g. NNO, ZLD, Equa, CDV, ZDV, BCNU, EtOH).
- A name that is the canonical name of exactly one drug resolves to it even if other drugs list it as a synonym (Diphenhydramine -> DB01075, not the salt dimenhydrinate). 111 names stay ambiguous: mostly salt/parent synonyms shared by both forms (theophylline/aminophylline brands, benzylpenicillin salts, dextropropoxyphene, trolamine salicylate, "chloride", "sulfate", "carbonate") and a few PubChem junk synonyms of potassium iodide ("colds dry cough", "headache nervousness"). They return `ambiguous` with candidates (never resolved silently).
- The 20 spot-check names (Advil ... aspirin) still resolve to the same ids; "ibuprofin" still needs confirmation (test on the real table, skipped when data/ is absent). All 8 queries stopped on names in BC-2b (q003, q004, q033 diphenhydramine; q073, q076, q079, q082, q085 "forum"/"mix") now resolve exactly their two drugs and run.
- Not fixed: possessives ("alprazolam's") fuzzy-match as needs_confirmation in free text; this affects the mention scan only (claims carry LLM-written names).

### 47. Claimed Order for Directional Effects (BC-2c D2; supersedes the either-order rule of #31 for effect claims)
- `decide`: for an effect claim, the GNN can add `model_predicted_unconfirmed` only from the claimed order (claim's precipitant as #Drug1) when the effect is directional. Symmetric effects keep either order. A category counts as symmetric only if all its labels are, unless the claim names a label, in which case that label's direction decides (mixed categories: cardiotoxicity, hypertension, hypotension, metabolic_electrolyte_disturbance, qtc_prolongation). A reverse-only prediction keeps the informational tag `model_reverse_order_only` with reason `low_model_confidence`. Pair-level claims (interaction_present/absent) and the summary's caution line still use either order (a caution never needs a direction).
- Masked eval (`docs/results/masked_eval.md`), share tagged, new rule vs old either-order rule, tau 0.3/0.4/0.5/0.6/0.7: true 0.495/0.425/0.335/0.260/0.195 (old 0.530/0.450/0.365/0.270/0.200); reversed 0.097/0.067/0.060/0.030/0.022 (old 0.366/0.269/0.209/0.127/0.097); opposite 0.028/0.028/0.000/0.000/0.000 (old 0.042/0.042/0.014/0.014/0.000); random 0.020/0.010/0.000/0.000/0.000 (old 0.025/0.015/0.000/0.000/0.000). At tau 0.5 the reversed false-tag rate drops from 20.9% to 6.0% for a 3-point loss on true claims (symmetric true claims keep either order, so the true row is above the old "claimed order" column of #42).

### 48. BC-2c Re-run of the 100 Queries and the Same 60-Query Subset
- `scripts/run_queries.py --force` (EVAL predictor, ground_answer=False): 16 network calls (151.6 s), 154 cache hits, wall 157.8 s, 11 HTTP 429 retries. Answers by model: gpt-oss-120b 164, gpt-oss-20b 4, qwen3.8-27b 2 (the 8 newly unblocked queries needed new calls; fallback #45). 92 queries have the same raw answer as BC-2b.
- 85 queries answered (77 before), 8 `needs_confirmation` (all misspellings; 16 before), 7 `fewer_than_two_drugs` (unchanged). 354 claims (320 before): effect 192, advice 90, interaction_absent 45, interaction_present 14, other 11, severity 2. Verdicts: UNVERIFIABLE 294, CONTRADICTED 40, SUPPORTED 20. Guard: 9 mechanism_unspecified, 0 re-typed. `model_predicted_unconfirmed` 17 (22 before; D2), `model_reverse_order_only` 10.
- Annotation subset: same 60 query ids in the same order (seed 0). Blind sheet: 218 claims from 51 queries (197 from 46 before); 9 queries without claims (6 misspellings, 3 unknown drugs, by design). No human labels exist yet. The blind sheet holds no verdicts, tags or evidence (checked by string search). LLM drafts: 197 from cache, 21 new; correct 140, not_checkable 49, incorrect 29.

### 49. DDInter Reference Pairs (BC-2c 3)
- Source: 8 DDInter download CSVs in `data/external/ddinter/` (`ddinter_downloads_code_{A,B,D,H,L,P,R,V}.csv`, by ATC code; licence CC BY-NC-SA 4.0 as stated by the user; the folder holds no licence file; git-ignored and never committed). Columns `DDInterID_A, Drug_A, DDInterID_B, Drug_B, Level`. Rows: A 56,367, B 15,140, D 25,681, H 11,727, L 65,389, P 5,492, R 30,563, V 12,024 (222,383 total). Levels: Moderate 130,367, Unknown 47,182, Major 33,896, Minor 10,938.
- `scripts/build_ddinter_pairs.py` -> `data/processed/ddinter_pairs.parquet`: 160,235 unordered pairs of normalised names (casefold, whitespace collapsed), most severe level kept (no pair has conflicting levels across files): Moderate 96,675, Unknown 29,813, Major 26,914, Minor 6,833. Names map to DrugBank ids by EXACT normalised canonical name or synonym only (BC-2c name index; no brands, no fuzzy): 1,202 of 1,939 DDInter names, each to a different drug.
- Coverage: 1,202 / 1,705 drugs (70.5%); 94,773 mapped unordered drug pairs. DrugBank id list (470,595 pairs): both 64,497; DDInter only 30,276; DrugBank only 406,098 (225,043 among drugs DDInter can name). TDC records (189,900 unordered pairs, both directions): both 36,933; DDInter only 57,840; TDC only 152,967 (85,108 among mapped drugs).
- Unmapped (737 names): biologics and products absent from TDC (trastuzumab, ustekinumab, cranberry, lactobacillus), and 218 route/formulation variants such as "diclofenac (ophthalmic)", of which 151 would map exactly if the parenthetical were dropped. Not done: that is a rule change beyond exact matching.

### 50. Reference Labels, Review Sheet, Three Label Sets (BC-2c 4-5)
- `scripts/auto_label.py` -> `data/eval/claims_reference.csv` (never the blind sheet). Rules as approved: bare interaction_present (no effect category, no mechanism cue) -> correct if DDInter lists the pair; interaction_absent (or negated presence) -> incorrect if DDInter, the DrugBank id list or a TDC record lists the pair; a severity claim naming one level -> compared with a known DDInter level; anything else -> no label. Result on the 218 subset claims: 26 labelled (interaction_absent incorrect 24: DDInter 7, DrugBank 7, both 10; interaction_present correct 2). The 2 severity claims got none (one pair not in DDInter, one with no resolved pair). `qualified_absence` caveat on 16 hedged absence claims.
- **Finding (decision needed):** none of the 24 absence claims labelled incorrect is a bare "they do not interact" claim. Each denies a specific effect or mechanism ("does not affect valproic acid concentrations", "no known pharmacokinetic interaction") or is hedged. A pair listing does not show that such a denial is false, and the LLM draft says correct for 19 of them. As implemented, the absence rule is not a reliable reference for these claims. Candidate fix (not made): apply it only to bare absence claims (no mechanism cue, no hedge), mirroring the #41 guard.
- `make_review_sheet.py`: the reference agrees with the draft -> optional (seeded 20% reviewed); disagrees -> required; no reference -> the BC-2b rules. Required: 135 / 218 (137 for the same claims without reference labels; 120 / 197 in BC-2b). Only 4 claims have reference = draft, and 22 disagree (the finding above).
- `eval_verification.py`: three label sets, each printed separately: human_reviewed (primary; 0 rows, as no human labels exist yet), reference_labelled (26 rows; printed with "DrugBank listing is NOT independent of the system's own evidence"), drafts_accepted (218 rows, unreviewed). Plus draft-vs-human and reference-vs-human agreement (0 rows yet). On the reference set: error exposure 0, false-support rate 0, recall of CONTRADICTED 0.708. The 7 DDInter-only absence claims are UNVERIFIABLE (`absence_not_provable`), because the system has no record for those pairs.

### 51. Absence Reference Rule Only for Bare Claims (amends #50; user: "do what's best")
- `auto_label.py` labels an absence claim incorrect from a DDInter/DrugBank listing only if it is bare: no mechanism cue (#41), no effect- or mechanism-specific wording (metabolism, absorption, pharmacokinetic, enzyme, affect, alter, change, interfere, ...), and no hedge (significant, major, marked, clinically, ...). Otherwise there is no reference label; the caveat column says `specific_absence` or `qualified_absence`. Why: a pair listing shows that the drugs interact somehow, not that a denial of one specific effect is false. The 24 labels this rule removed were all of that kind, and the LLM draft called 19 of them correct.
- Result: 2 / 218 reference labels (both bare interaction_present, DDInter, agreeing with the draft). The 32 absence claims: 30 specific_absence, 2 bare but not listed. Review sheet: 136 / 218 required (137 without reference). The reference set is now too small to give metrics; the DDInter table stays useful for bare claims in future runs and for the app.
