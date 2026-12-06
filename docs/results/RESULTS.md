# DrugSafe AI — Phase A Evaluation Summary (A2–A3b)

Macro-AUPRC (mean ± std across split partitions, after averaging model seeds within each partition) from `baselines_summary.csv`:

| model | random | cold_pair_s1 | cold_drug_s2 | cold_drug_s3 |
| --- | --- | --- | --- | --- |
| `majority` | 0.0117 ± 0.0001 | 0.0117 ± 0.0001 | 0.0121 ± 0.0003 | 0.0170 ± 0.0005 |
| `morgan_xgb` | 0.7135 ± 0.0133 | 0.7105 ± 0.0043 | 0.4978 ± 0.0279 | 0.3235 ± 0.0344 |
| `deepddi_style` | 0.9136 ± 0.0067 | 0.9157 ± 0.0131 | 0.5750 ± 0.0389 | 0.3396 ± 0.0537 |
| `gnn_siamese` | 0.9551 ± 0.0020 | 0.9627 ± 0.0096 | 0.6497 ± 0.0364 | 0.3878 ± 0.0509 |
| `gnn_coattn` | not run | not run | 0.6488 ± 0.0379 | 0.4009 ± 0.0477 |

## Key Empirical Findings

1. **Cold-drug GNN vs baselines (with caveat on `gnn_siamese` vs `morgan_xgb` on S3):**
   - `gnn_siamese` beats `deepddi_style` on **5/5** partitions in both macro-AUPRC and macro-F1 (`+0.0747 ± 0.0184` AUPRC on `cold_drug_s2`; `+0.0483 ± 0.0185` AUPRC on `cold_drug_s3`).
   - `gnn_coattn` beats both `deepddi_style` and `morgan_xgb` on **5/5** partitions on both `cold_drug_s2` and `cold_drug_s3` in macro-AUPRC and macro-F1.
   - *Note:* `gnn_siamese` beats `morgan_xgb` on **5/5** `cold_drug_s2` partitions, but on **4/5** `cold_drug_s3` partitions (`+0.0643 ± 0.0396` AUPRC, `+0.0539 ± 0.0343` F1).
2. **Small AUROC margins:** Macro-AUROC differences against `deepddi_style` are small (`+0.0052` on S2 [`5/5`] and `+0.0077` on S3 [`4/5`] for `gnn_siamese`; `+0.0051` on S2 [`3/5`] and `+0.0079` on S3 [`4/5`] for `gnn_coattn`) and are not won on every partition.
3. **Co-attention vs Siamese:** `gnn_coattn` improves over `gnn_siamese` by `+0.0130 ± 0.0081` macro-AUPRC on `cold_drug_s3` (`5/5` partitions; `14/15` `(partition, model_seed)` cells) and `-0.0009 ± 0.0093` on `cold_drug_s2` (`2/5` partitions) — a small gain limited to the hardest split.
4. **Noise decomposition on `cold_drug_s3`:** **93.3%** (`gnn_siamese`) to **97.0%** (`gnn_coattn`) of total macro-AUPRC variance comes from the held-out drug partition, versus only **6.7%** / **3.0%** from the model seed.
5. **Random-to-S3 generalization drop:** `gnn_siamese`'s class-matched random-to-S3 macro-AUPRC drop (`-0.5755 ± 0.0473`) is essentially the same as `deepddi_style`'s (`-0.5869 ± 0.0488`), so we make no claim of superior robustness to unseen drugs.

