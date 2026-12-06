# Model Card: DrugSafe AI `gnn_siamese` interaction predictor (A4-lite)

**Not a clinical tool.** The model predicts which of 86 DrugBank interaction *description templates* a benchmark would attach to a directed drug pair. It does not say whether a combination is safe, and DrugSafe never presents an absence of a prediction as safety.

## Model

- Architecture: siamese GINE encoder (shared, 3 layers, hidden 128, residual, mean+max readout) with an order-aware fusion MLP over `[z1, z2, z1 - z2, z1 * z2]`, 86-way softmax. Input: RDKit molecular graphs (45 node / 13 edge features) of the largest fragment of each canonical SMILES.
- Training: AdamW (lr 1e-3, weight decay 1e-4), `sqrt_inv` class-weighted cross-entropy, batch 512, gradient clip 1.0, symmetric-class pairs augmented with their reverse order, model RNG seed 42 (model seed index 0). Hyper-parameters from `docs/results/tuning/gnn_siamese_cold_drug_s3.json`.
- Interface: `src/interfaces/predictor.py` (`GNNPredictor.predict_pair(smiles_a, smiles_b, top_k=3)`) returns calibrated top-k template predictions for both orders (a as Drug1 and b as Drug1), the top probability as confidence, and `model_version` (`sha256(model.pt)[:8]-config_hash[:8]`).

## Data and splits

- TDC DrugBank DDI: 191,808 raw rows -> **190,017** directed pairs over **1,705** drugs (1,684 unique canonical structures), 86 classes (79 directional: `#Drug1` precipitant, `#Drug2` victim; 7 symmetric). Same-direction multi-label conflicts are excluded.
- Evaluation split for the eval checkpoint: `cold_drug_s3` split seed 0, where every test pair has **both** drugs unseen in training (78,433 train / 4,570 val / 7,568 test pairs; 314 held-out test drugs listed in `checkpoints/gnn_siamese_eval/heldout_test_drugs.csv`). Pairs mixing test and validation drugs are discarded.

## The two checkpoints

| | `checkpoints/gnn_siamese_eval/` | `checkpoints/gnn_siamese_demo/` |
| --- | --- | --- |
| Training data | S3 seed 0 train set | all 190,017 pairs |
| Stopping | early stopping on val macro-AUPRC (patience 8): best epoch **10**, stopped after 18 | fixed **10** epochs (= eval best epoch), no validation |
| Temperature | **1.5683**, fitted on S3 seed 0 validation logits | reuses the eval temperature (no held-out data to fit its own) |
| Test score | valid (below) | none: "trained on all data, not a valid test score" |
| Use | reporting, case studies | demo app / Phase B |

Both are git-ignored; they are rebuilt with `scripts/train_final.py --model gnn_siamese --mode eval` then `--mode demo` (CPU: 762 s for eval; 2,775 s for demo, partly on battery power, see `config.json` `runtime_seconds`).

## Demo vs eval checkpoint

- **The demo model is never out-of-sample on the benchmark.** It was trained on all 190,017 pairs, so for any pair that has a record in the benchmark its output reflects a training label, not a prediction. Only pairs absent from the benchmark (or drugs outside it) get a genuine prediction from it, and its accuracy on those is unmeasured.
- **Borrowed temperature.** Its temperature (1.5683) was fitted on the validation set of the cold-drug (S3 seed 0) eval model, not on the demo model; its calibration is not measured.
- **Different learning-rate schedule.** It was trained for a fixed 10 epochs at a constant learning rate (1e-3): `ReduceLROnPlateau` needs a validation score and the demo run has none. The eval run used the scheduler (LR halved at epochs 7 and 14).
- **Rule: all evaluation uses the eval checkpoint** (`checkpoints/gnn_siamese_eval/`), including any masked-index or benchmark-lookup test. The demo checkpoint is for the demo app and Phase B examples only.
- **Example outputs are benchmark label texts.** Outputs such as those of `scripts/predict_demo.py` are DrugBank description templates with drug names filled in, not clinical statements Example: ibuprofen (DB01050) / apixaban (DB06605) is itself a benchmark pair (apixaban as Drug1, class 5, "#Drug1 may increase the anticoagulant activities of #Drug2") and sits in the S3 seed 0 *training* split, so both checkpoints rank class 5 first with apixaban as Drug1 (demo 0.850, eval 0.757) by reproducing a training label. The text reads oddly for this pair because it is the benchmark's template, not a clinical statement. Neither checkpoint's output on this pair is a test of the model.

## Test metrics

Eval checkpoint, S3 seed 0 test set, 60 classes scored (from `checkpoints/gnn_siamese_eval/metrics.json`, uncalibrated probabilities):

| accuracy | top-3 acc. | macro-F1 | macro-AUROC | macro-AUPRC | micro-AUPRC | directional macro-AUPRC | symmetric macro-AUPRC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.4818 | 0.7804 | 0.3378 | 0.8602 | 0.4193 | 0.4861 | 0.4301 | 0.2139 |

The stored matrix run for the same split and seed (`results/runs/gnn_siamese/cold_drug_s3/seed_0.json`, CUDA, torch 2.6.0) scored macro-AUPRC 0.3943; this CPU retrain (torch 2.14.1+cpu) is **+0.0250** (see `docs/DECISIONS.md` #23). The reported benchmark numbers are the matrix means over split seeds (from `docs/results/baselines_summary.md`):

| strategy | n seeds | macro-AUPRC | macro-F1 | accuracy | classes scored (mean) |
| --- | --- | --- | --- | --- | --- |
| random | 3 | 0.9551 ± 0.0020 | 0.9046 ± 0.0087 | 0.9235 ± 0.0081 | 85.7 |
| cold_pair_s1 | 3 | 0.9627 ± 0.0096 | 0.9134 ± 0.0155 | 0.9237 ± 0.0123 | 85.3 |
| cold_drug_s2 | 5 | 0.6497 ± 0.0364 | 0.5838 ± 0.0362 | 0.6744 ± 0.0212 | 82.8 |
| cold_drug_s3 | 5 | 0.3878 ± 0.0509 | 0.3234 ± 0.0435 | 0.4500 ± 0.0374 | 58.8 |

## Calibration

Temperature scaling, one T fitted on validation logits (4,546 of 4,570 rows; 24 rows with a label absent from training excluded). S3 seed 0 test set; ECE uses 15 equal-width top-label bins on all 7,568 rows, NLL the 7,541 rows whose label occurs in training:

| | T | ECE (15 bins) | NLL | macro-AUPRC | accuracy |
| --- | --- | --- | --- | --- | --- |
| before | 1.0000 | 0.2139 | 2.0195 | 0.4193 | 0.4818 |
| after | 1.5683 | 0.0247 | 1.8006 | 0.4262 | 0.4818 |

Reliability table (test set, top-label confidence):

| bin | n before | conf before | acc before | n after | conf after | acc after |
| --- | --- | --- | --- | --- | --- | --- |
| 0.067-0.133 | 0 | - | - | 5 | 0.121 | 0.000 |
| 0.133-0.200 | 7 | 0.188 | 0.000 | 200 | 0.176 | 0.230 |
| 0.200-0.267 | 56 | 0.242 | 0.179 | 594 | 0.237 | 0.249 |
| 0.267-0.333 | 201 | 0.305 | 0.269 | 880 | 0.302 | 0.282 |
| 0.333-0.400 | 382 | 0.369 | 0.202 | 1041 | 0.366 | 0.374 |
| 0.400-0.467 | 584 | 0.436 | 0.281 | 1010 | 0.434 | 0.429 |
| 0.467-0.533 | 749 | 0.500 | 0.352 | 853 | 0.500 | 0.484 |
| 0.533-0.600 | 690 | 0.566 | 0.358 | 751 | 0.564 | 0.570 |
| 0.600-0.667 | 672 | 0.634 | 0.387 | 620 | 0.632 | 0.579 |
| 0.667-0.733 | 661 | 0.699 | 0.442 | 526 | 0.698 | 0.624 |
| 0.733-0.800 | 745 | 0.766 | 0.537 | 467 | 0.765 | 0.702 |
| 0.800-0.867 | 753 | 0.833 | 0.560 | 331 | 0.834 | 0.782 |
| 0.867-0.933 | 899 | 0.901 | 0.608 | 197 | 0.898 | 0.893 |
| 0.933-1.000 | 1169 | 0.968 | 0.778 | 93 | 0.964 | 0.978 |

(Bin 0.000-0.067 is empty in both.) The demo model's calibration is not measured: it reuses this temperature.

## Interpretability

Gradient x input atom saliency (`src/interpret/saliency.py`) with RDKit heat-maps (`src/interpret/render.py`). Model-randomisation sanity check: Spearman between trained and re-initialised saliency on a fixture pair = 0.053 / 0.041 / 0.171 over 3 seeds (threshold < 0.5). Four case studies (3 confident correct, 1 confident failure) are in `docs/case_studies/README.md`. Saliency shows what moves this model's output; it is not evidence of a mechanism.

## Intended use

- Research demo and the prediction input to DrugSafe's claim-verification layer (Phase B), where a GNN prediction is one piece of evidence next to retrieved DrugBank text.
- Ranking candidate interaction *descriptions* for a drug pair, with calibrated probabilities, for a human reviewer.

## Limits

- **Fixed benchmark snapshot**: one TDC DrugBank DDI release; no newer interactions, no other sources.
- **1,705 drugs**: small molecules with a parsable structure only; biologics and drugs without SMILES are not covered, and other molecules are out of distribution.
- **Label-text templates, not patient outcomes**: classes are DrugBank description templates ("#Drug1 may increase ... of #Drug2"), not severity, frequency or clinical outcome.
- **No dose or patient context**: no dose, route, timing, age, renal/hepatic function or co-morbidity.
- **Moderate accuracy on new drugs**: macro-AUPRC about 0.39 on S3 (both drugs unseen; 0.3878 ± 0.0509 over 5 splits) and about 0.65 on S2, against about 0.96 when both drugs were seen in training.
- **No negative class**: the benchmark has only interacting pairs, so the model always outputs some interaction type and can never say a pair does not interact; a low probability is not evidence of safety.
- Calibration was measured on one split (S3 seed 0) and is transferred unverified to the demo model.
- **Not a clinical tool** and not medical advice.
