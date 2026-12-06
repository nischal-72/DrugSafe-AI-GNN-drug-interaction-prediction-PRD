# DrugSafe AI — Model Comparison Report

Generated from per-seed result JSONs in `results/runs/`.

## (a) Paired Comparison (All Scored Classes per Run)

Differences are computed per `(strategy, split_seed)` as `model_a - model_b`.

| comparison | strategy | n_seeds | Δ macro_auprc | wins (AUPRC) | Δ macro_auroc | wins (AUROC) | Δ macro_f1 | wins (F1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority - deepddi_style | random | 3 | -0.9019 ± 0.0067 | 0/3 | -0.4961 ± 0.0018 | 0/3 | -0.7908 ± 0.0117 | 0/3 |
| majority - deepddi_style | cold_pair_s1 | 3 | -0.9040 ± 0.0132 | 0/3 | -0.4953 ± 0.0024 | 0/3 | -0.7795 ± 0.0110 | 0/3 |
| majority - deepddi_style | cold_drug_s2 | 5 | -0.5629 ± 0.0390 | 0/5 | -0.4260 ± 0.0090 | 0/5 | -0.4625 ± 0.0403 | 0/5 |
| majority - deepddi_style | cold_drug_s3 | 5 | -0.3226 ± 0.0533 | 0/5 | -0.3487 ± 0.0196 | 0/5 | -0.2574 ± 0.0486 | 0/5 |
| majority - morgan_xgb | random | 3 | -0.7019 ± 0.0134 | 0/3 | -0.4842 ± 0.0029 | 0/3 | -0.5635 ± 0.0041 | 0/3 |
| majority - morgan_xgb | cold_pair_s1 | 3 | -0.6988 ± 0.0044 | 0/3 | -0.4838 ± 0.0028 | 0/3 | -0.5623 ± 0.0012 | 0/3 |
| majority - morgan_xgb | cold_drug_s2 | 5 | -0.4857 ± 0.0281 | 0/5 | -0.4103 ± 0.0134 | 0/5 | -0.4239 ± 0.0228 | 0/5 |
| majority - morgan_xgb | cold_drug_s3 | 5 | -0.3065 ± 0.0341 | 0/5 | -0.3251 ± 0.0149 | 0/5 | -0.2613 ± 0.0273 | 0/5 |
| morgan_xgb - deepddi_style | random | 3 | -0.2001 ± 0.0160 | 0/3 | -0.0119 ± 0.0017 | 0/3 | -0.2273 ± 0.0098 | 0/3 |
| morgan_xgb - deepddi_style | cold_pair_s1 | 3 | -0.2052 ± 0.0161 | 0/3 | -0.0115 ± 0.0009 | 0/3 | -0.2172 ± 0.0111 | 0/3 |
| morgan_xgb - deepddi_style | cold_drug_s2 | 5 | -0.0772 ± 0.0290 | 0/5 | -0.0157 ± 0.0058 | 0/5 | -0.0386 ± 0.0267 | 0/5 |
| morgan_xgb - deepddi_style | cold_drug_s3 | 5 | -0.0161 ± 0.0333 | 1/5 | -0.0236 ± 0.0109 | 0/5 | +0.0039 ± 0.0408 | 2/5 |
| deepddi_style - morgan_xgb | random | 3 | +0.2001 ± 0.0160 | 3/3 | +0.0119 ± 0.0017 | 3/3 | +0.2273 ± 0.0098 | 3/3 |
| deepddi_style - morgan_xgb | cold_pair_s1 | 3 | +0.2052 ± 0.0161 | 3/3 | +0.0115 ± 0.0009 | 3/3 | +0.2172 ± 0.0111 | 3/3 |
| deepddi_style - morgan_xgb | cold_drug_s2 | 5 | +0.0772 ± 0.0290 | 5/5 | +0.0157 ± 0.0058 | 5/5 | +0.0386 ± 0.0267 | 5/5 |
| deepddi_style - morgan_xgb | cold_drug_s3 | 5 | +0.0161 ± 0.0333 | 4/5 | +0.0236 ± 0.0109 | 5/5 | -0.0039 ± 0.0408 | 3/5 |
| gnn_siamese - deepddi_style | random | 3 | +0.0415 ± 0.0066 | 3/3 | +0.0011 ± 0.0016 | 2/3 | +0.1082 ± 0.0106 | 3/3 |
| gnn_siamese - deepddi_style | cold_pair_s1 | 3 | +0.0471 ± 0.0038 | 3/3 | +0.0006 ± 0.0005 | 3/3 | +0.1282 ± 0.0107 | 3/3 |
| gnn_siamese - deepddi_style | cold_drug_s2 | 5 | +0.0747 ± 0.0184 | 5/5 | +0.0052 ± 0.0030 | 5/5 | +0.1155 ± 0.0214 | 5/5 |
| gnn_siamese - deepddi_style | cold_drug_s3 | 5 | +0.0483 ± 0.0185 | 5/5 | +0.0077 ± 0.0093 | 4/5 | +0.0578 ± 0.0165 | 5/5 |
| gnn_siamese - morgan_xgb | random | 3 | +0.2415 ± 0.0153 | 3/3 | +0.0130 ± 0.0019 | 3/3 | +0.3355 ± 0.0111 | 3/3 |
| gnn_siamese - morgan_xgb | cold_pair_s1 | 3 | +0.2522 ± 0.0129 | 3/3 | +0.0121 ± 0.0006 | 3/3 | +0.3454 ± 0.0147 | 3/3 |
| gnn_siamese - morgan_xgb | cold_drug_s2 | 5 | +0.1519 ± 0.0259 | 5/5 | +0.0209 ± 0.0037 | 5/5 | +0.1541 ± 0.0241 | 5/5 |
| gnn_siamese - morgan_xgb | cold_drug_s3 | 5 | +0.0643 ± 0.0396 | 4/5 | +0.0312 ± 0.0171 | 5/5 | +0.0539 ± 0.0343 | 4/5 |
| gnn_coattn - deepddi_style | cold_drug_s2 | 5 | +0.0738 ± 0.0102 | 5/5 | +0.0051 ± 0.0061 | 3/5 | +0.1271 ± 0.0054 | 5/5 |
| gnn_coattn - deepddi_style | cold_drug_s3 | 5 | +0.0613 ± 0.0140 | 5/5 | +0.0079 ± 0.0076 | 4/5 | +0.0784 ± 0.0220 | 5/5 |
| gnn_coattn - morgan_xgb | cold_drug_s2 | 5 | +0.1510 ± 0.0280 | 5/5 | +0.0208 ± 0.0022 | 5/5 | +0.1657 ± 0.0230 | 5/5 |
| gnn_coattn - morgan_xgb | cold_drug_s3 | 5 | +0.0773 ± 0.0323 | 5/5 | +0.0314 ± 0.0132 | 5/5 | +0.0745 ± 0.0358 | 5/5 |

## (b) Class-Matched Paired Comparison (Classes Scored by Both Models per Seed)

| comparison | strategy | n_seeds | mean_common_classes | Δ macro_auprc | wins (AUPRC) | Δ macro_auroc | wins (AUROC) | Δ macro_f1 | wins (F1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority - deepddi_style | random | 3 | 85.7 | -0.9019 ± 0.0067 | 0/3 | -0.4961 ± 0.0018 | 0/3 | -0.7908 ± 0.0117 | 0/3 |
| majority - deepddi_style | cold_pair_s1 | 3 | 85.3 | -0.9040 ± 0.0132 | 0/3 | -0.4953 ± 0.0024 | 0/3 | -0.7795 ± 0.0110 | 0/3 |
| majority - deepddi_style | cold_drug_s2 | 5 | 82.8 | -0.5629 ± 0.0390 | 0/5 | -0.4260 ± 0.0090 | 0/5 | -0.4625 ± 0.0403 | 0/5 |
| majority - deepddi_style | cold_drug_s3 | 5 | 58.8 | -0.3226 ± 0.0533 | 0/5 | -0.3487 ± 0.0196 | 0/5 | -0.2574 ± 0.0486 | 0/5 |
| majority - morgan_xgb | random | 3 | 85.7 | -0.7019 ± 0.0134 | 0/3 | -0.4842 ± 0.0029 | 0/3 | -0.5635 ± 0.0041 | 0/3 |
| majority - morgan_xgb | cold_pair_s1 | 3 | 85.3 | -0.6988 ± 0.0044 | 0/3 | -0.4838 ± 0.0028 | 0/3 | -0.5623 ± 0.0012 | 0/3 |
| majority - morgan_xgb | cold_drug_s2 | 5 | 82.8 | -0.4857 ± 0.0281 | 0/5 | -0.4103 ± 0.0134 | 0/5 | -0.4239 ± 0.0228 | 0/5 |
| majority - morgan_xgb | cold_drug_s3 | 5 | 58.8 | -0.3065 ± 0.0341 | 0/5 | -0.3251 ± 0.0149 | 0/5 | -0.2613 ± 0.0273 | 0/5 |
| morgan_xgb - deepddi_style | random | 3 | 85.7 | -0.2001 ± 0.0160 | 0/3 | -0.0119 ± 0.0017 | 0/3 | -0.2273 ± 0.0098 | 0/3 |
| morgan_xgb - deepddi_style | cold_pair_s1 | 3 | 85.3 | -0.2052 ± 0.0161 | 0/3 | -0.0115 ± 0.0009 | 0/3 | -0.2172 ± 0.0111 | 0/3 |
| morgan_xgb - deepddi_style | cold_drug_s2 | 5 | 82.8 | -0.0772 ± 0.0290 | 0/5 | -0.0157 ± 0.0058 | 0/5 | -0.0386 ± 0.0267 | 0/5 |
| morgan_xgb - deepddi_style | cold_drug_s3 | 5 | 58.8 | -0.0161 ± 0.0333 | 1/5 | -0.0236 ± 0.0109 | 0/5 | +0.0039 ± 0.0408 | 2/5 |
| deepddi_style - morgan_xgb | random | 3 | 85.7 | +0.2001 ± 0.0160 | 3/3 | +0.0119 ± 0.0017 | 3/3 | +0.2273 ± 0.0098 | 3/3 |
| deepddi_style - morgan_xgb | cold_pair_s1 | 3 | 85.3 | +0.2052 ± 0.0161 | 3/3 | +0.0115 ± 0.0009 | 3/3 | +0.2172 ± 0.0111 | 3/3 |
| deepddi_style - morgan_xgb | cold_drug_s2 | 5 | 82.8 | +0.0772 ± 0.0290 | 5/5 | +0.0157 ± 0.0058 | 5/5 | +0.0386 ± 0.0267 | 5/5 |
| deepddi_style - morgan_xgb | cold_drug_s3 | 5 | 58.8 | +0.0161 ± 0.0333 | 4/5 | +0.0236 ± 0.0109 | 5/5 | -0.0039 ± 0.0408 | 3/5 |
| gnn_siamese - deepddi_style | random | 3 | 85.7 | +0.0415 ± 0.0066 | 3/3 | +0.0011 ± 0.0016 | 2/3 | +0.1082 ± 0.0106 | 3/3 |
| gnn_siamese - deepddi_style | cold_pair_s1 | 3 | 85.3 | +0.0471 ± 0.0038 | 3/3 | +0.0006 ± 0.0005 | 3/3 | +0.1282 ± 0.0107 | 3/3 |
| gnn_siamese - deepddi_style | cold_drug_s2 | 5 | 82.8 | +0.0747 ± 0.0184 | 5/5 | +0.0052 ± 0.0030 | 5/5 | +0.1155 ± 0.0214 | 5/5 |
| gnn_siamese - deepddi_style | cold_drug_s3 | 5 | 58.8 | +0.0483 ± 0.0185 | 5/5 | +0.0077 ± 0.0093 | 4/5 | +0.0578 ± 0.0165 | 5/5 |
| gnn_siamese - morgan_xgb | random | 3 | 85.7 | +0.2415 ± 0.0153 | 3/3 | +0.0130 ± 0.0019 | 3/3 | +0.3355 ± 0.0111 | 3/3 |
| gnn_siamese - morgan_xgb | cold_pair_s1 | 3 | 85.3 | +0.2522 ± 0.0129 | 3/3 | +0.0121 ± 0.0006 | 3/3 | +0.3454 ± 0.0147 | 3/3 |
| gnn_siamese - morgan_xgb | cold_drug_s2 | 5 | 82.8 | +0.1519 ± 0.0259 | 5/5 | +0.0209 ± 0.0037 | 5/5 | +0.1541 ± 0.0241 | 5/5 |
| gnn_siamese - morgan_xgb | cold_drug_s3 | 5 | 58.8 | +0.0643 ± 0.0396 | 4/5 | +0.0312 ± 0.0171 | 5/5 | +0.0539 ± 0.0343 | 4/5 |
| gnn_coattn - deepddi_style | cold_drug_s2 | 5 | 82.8 | +0.0738 ± 0.0102 | 5/5 | +0.0051 ± 0.0061 | 3/5 | +0.1271 ± 0.0054 | 5/5 |
| gnn_coattn - deepddi_style | cold_drug_s3 | 5 | 58.8 | +0.0613 ± 0.0140 | 5/5 | +0.0079 ± 0.0076 | 4/5 | +0.0784 ± 0.0220 | 5/5 |
| gnn_coattn - morgan_xgb | cold_drug_s2 | 5 | 82.8 | +0.1510 ± 0.0280 | 5/5 | +0.0208 ± 0.0022 | 5/5 | +0.1657 ± 0.0230 | 5/5 |
| gnn_coattn - morgan_xgb | cold_drug_s3 | 5 | 58.8 | +0.0773 ± 0.0323 | 5/5 | +0.0314 ± 0.0132 | 5/5 | +0.0745 ± 0.0358 | 5/5 |

## (c) Class-Matched Random-to-S3 Drop (Macro-AUPRC)

For each S3 seed, random-split macro-AUPRC is recomputed using only the classes scored in that S3 seed.

| model | n_s3_seeds | mean_s3_classes | random (full) | random (S3-matched) | cold_drug_s3 | matched_drop (S3 - rand_matched) | raw_drop (S3 - rand_full) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| majority | 5 | 58.8 | 0.0117 ± 0.0001 | 0.0167 ± 0.0004 | 0.0170 ± 0.0005 | +0.0003 ± 0.0001 | +0.0053 |
| morgan_xgb | 5 | 58.8 | 0.7135 ± 0.0133 | 0.7283 ± 0.0153 | 0.3235 ± 0.0344 | -0.4048 ± 0.0345 | -0.3900 |
| deepddi_style | 5 | 58.8 | 0.9136 ± 0.0067 | 0.9265 ± 0.0091 | 0.3396 ± 0.0537 | -0.5869 ± 0.0488 | -0.5740 |
| gnn_siamese | 5 | 58.8 | 0.9551 ± 0.0020 | 0.9633 ± 0.0076 | 0.3878 ± 0.0509 | -0.5755 ± 0.0473 | -0.5672 |
