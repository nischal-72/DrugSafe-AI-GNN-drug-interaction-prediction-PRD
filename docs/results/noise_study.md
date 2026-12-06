# DrugSafe AI — GNN Noise Study (Partition vs Model Seed Variance)

## (a) Per-Partition Mean ± Std Across Model Seeds

| strategy | model | split_seed | n_model_seeds | macro_auprc | macro_auroc | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| cold_drug_s3 | gnn_siamese | 0 | 3 | 0.4079 ± 0.0108 | 0.8753 ± 0.0049 | 0.3310 ± 0.0262 |
| cold_drug_s3 | gnn_siamese | 1 | 3 | 0.3494 ± 0.0078 | 0.8375 ± 0.0060 | 0.3081 ± 0.0167 |
| cold_drug_s3 | gnn_siamese | 2 | 3 | 0.4158 ± 0.0219 | 0.8629 ± 0.0009 | 0.3203 ± 0.0192 |
| cold_drug_s3 | gnn_siamese | 3 | 3 | 0.4545 ± 0.0074 | 0.8767 ± 0.0015 | 0.3962 ± 0.0098 |
| cold_drug_s3 | gnn_siamese | 4 | 3 | 0.3115 ± 0.0149 | 0.8294 ± 0.0179 | 0.2612 ± 0.0048 |
| cold_drug_s3 | gnn_coattn | 0 | 3 | 0.4182 ± 0.0071 | 0.8668 ± 0.0067 | 0.3562 ± 0.0124 |
| cold_drug_s3 | gnn_coattn | 1 | 3 | 0.3584 ± 0.0042 | 0.8434 ± 0.0074 | 0.3085 ± 0.0108 |
| cold_drug_s3 | gnn_coattn | 2 | 3 | 0.4183 ± 0.0080 | 0.8618 ± 0.0020 | 0.3519 ± 0.0143 |
| cold_drug_s3 | gnn_coattn | 3 | 3 | 0.4716 ± 0.0066 | 0.8762 ± 0.0058 | 0.4222 ± 0.0206 |
| cold_drug_s3 | gnn_coattn | 4 | 3 | 0.3379 ± 0.0131 | 0.8344 ± 0.0022 | 0.2809 ± 0.0112 |
| cold_drug_s2 | gnn_siamese | 0 | 1 | 0.6289 ± 0.0000 | 0.9288 ± 0.0000 | 0.5690 ± 0.0000 |
| cold_drug_s2 | gnn_siamese | 1 | 1 | 0.6216 ± 0.0000 | 0.9301 ± 0.0000 | 0.5571 ± 0.0000 |
| cold_drug_s2 | gnn_siamese | 2 | 1 | 0.6530 ± 0.0000 | 0.9259 ± 0.0000 | 0.5881 ± 0.0000 |
| cold_drug_s2 | gnn_siamese | 3 | 1 | 0.7191 ± 0.0000 | 0.9530 ± 0.0000 | 0.6520 ± 0.0000 |
| cold_drug_s2 | gnn_siamese | 4 | 1 | 0.6259 ± 0.0000 | 0.9183 ± 0.0000 | 0.5528 ± 0.0000 |
| cold_drug_s2 | gnn_coattn | 0 | 1 | 0.6224 ± 0.0000 | 0.9207 ± 0.0000 | 0.5556 ± 0.0000 |
| cold_drug_s2 | gnn_coattn | 1 | 1 | 0.6346 ± 0.0000 | 0.9308 ± 0.0000 | 0.6044 ± 0.0000 |
| cold_drug_s2 | gnn_coattn | 2 | 1 | 0.6388 ± 0.0000 | 0.9324 ± 0.0000 | 0.5874 ± 0.0000 |
| cold_drug_s2 | gnn_coattn | 3 | 1 | 0.7236 ± 0.0000 | 0.9541 ± 0.0000 | 0.6614 ± 0.0000 |
| cold_drug_s2 | gnn_coattn | 4 | 1 | 0.6246 ± 0.0000 | 0.9174 ± 0.0000 | 0.5683 ± 0.0000 |

## (b) Mean ± Std Across Partitions (of Partition-Means)

| strategy | model | n_partitions | macro_auprc | macro_auroc | macro_f1 |
| --- | --- | --- | --- | --- | --- |
| cold_drug_s3 | gnn_siamese | 5 | 0.3878 ± 0.0509 | 0.8563 ± 0.0195 | 0.3234 ± 0.0435 |
| cold_drug_s3 | gnn_coattn | 5 | 0.4009 ± 0.0477 | 0.8565 ± 0.0154 | 0.3439 ± 0.0481 |
| cold_drug_s2 | gnn_siamese | 5 | 0.6497 ± 0.0364 | 0.9312 ± 0.0116 | 0.5838 ± 0.0362 |
| cold_drug_s2 | gnn_coattn | 5 | 0.6488 ± 0.0379 | 0.9311 ± 0.0129 | 0.5954 ± 0.0369 |

## (c) Variance Decomposition (Partition vs Model Seed)

| strategy | model | metric | partition_share | model_seed_share |
| --- | --- | --- | --- | --- |
| cold_drug_s3 | gnn_siamese | macro_auprc | 93.3% | 6.7% |
| cold_drug_s3 | gnn_siamese | macro_auroc | 83.1% | 16.9% |
| cold_drug_s3 | gnn_siamese | macro_f1 | 86.7% | 13.3% |
| cold_drug_s3 | gnn_coattn | macro_auprc | 97.0% | 3.0% |
| cold_drug_s3 | gnn_coattn | macro_auroc | 89.4% | 10.6% |
| cold_drug_s3 | gnn_coattn | macro_f1 | 91.9% | 8.1% |
| cold_drug_s2 | gnn_siamese | macro_auprc | 100.0% | 0.0% |
| cold_drug_s2 | gnn_siamese | macro_auroc | 100.0% | 0.0% |
| cold_drug_s2 | gnn_siamese | macro_f1 | 100.0% | 0.0% |
| cold_drug_s2 | gnn_coattn | macro_auprc | 100.0% | 0.0% |
| cold_drug_s2 | gnn_coattn | macro_auroc | 100.0% | 0.0% |
| cold_drug_s2 | gnn_coattn | macro_f1 | 100.0% | 0.0% |

## (d1) Paired Differences on Partition-Means

| strategy | pair | n_partitions | Δ macro_auprc | wins (AUPRC) | Δ macro_auroc | wins (AUROC) | Δ macro_f1 | wins (F1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_drug_s3 | gnn_coattn - gnn_siamese | 5 | +0.0130 ± 0.0081 | 5/5 | +0.0002 ± 0.0051 | 2/5 | +0.0206 ± 0.0108 | 5/5 |
| cold_drug_s2 | gnn_coattn - gnn_siamese | 5 | -0.0009 ± 0.0093 | 2/5 | -0.0001 ± 0.0047 | 3/5 | +0.0116 ± 0.0203 | 3/5 |

## (d2) Paired Differences per (Partition, Model Seed)

| strategy | pair | n_pairs | Δ macro_auprc | wins (AUPRC) | Δ macro_auroc | wins (AUROC) | Δ macro_f1 | wins (F1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_drug_s3 | gnn_coattn - gnn_siamese | 15 | +0.0130 ± 0.0166 | 14/15 | +0.0002 ± 0.0126 | 8/15 | +0.0206 ± 0.0243 | 13/15 |
| cold_drug_s2 | gnn_coattn - gnn_siamese | 5 | -0.0009 ± 0.0093 | 2/5 | -0.0001 ± 0.0047 | 3/5 | +0.0116 ± 0.0203 | 3/5 |
