# Masked GNN-evidence evaluation

- **split:** cold_drug_s3 seed 0 TEST
- **pairs:** 200 (seed 0)
- **claims:** true 200, reversed 134, opposite 72, random 200
- **checkpoint:** gnn_siamese_eval (aaf0b85f-cab5775c)
- **records hidden:** all 314 held-out drugs (exclude_drugs)
- **claims without GNN evidence:** 0

## Share tagged `model_predicted_unconfirmed` (either order, as the engine tags)

| tau_high | true (n=200) | reversed (n=134) | opposite (n=72) | random (n=200) |
| --- | --- | --- | --- | --- |
| 0.3 | 0.530 | 0.366 | 0.042 | 0.025 |
| 0.4 | 0.450 | 0.269 | 0.042 | 0.015 |
| 0.5 | 0.365 | 0.209 | 0.014 | 0.000 |
| 0.6 | 0.270 | 0.127 | 0.014 | 0.000 |
| 0.7 | 0.200 | 0.097 | 0.000 | 0.000 |

## Share tagged in the claimed order (excluding `model_reverse_order_only`)

| tau_high | true (n=200) | reversed (n=134) | opposite (n=72) | random (n=200) |
| --- | --- | --- | --- | --- |
| 0.3 | 0.465 | 0.097 | 0.028 | 0.020 |
| 0.4 | 0.390 | 0.067 | 0.028 | 0.010 |
| 0.5 | 0.285 | 0.060 | 0.000 | 0.000 |
| 0.6 | 0.205 | 0.030 | 0.000 | 0.000 |
| 0.7 | 0.130 | 0.022 | 0.000 | 0.000 |

TRUE = the recorded label (category, label id, roles). FALSE kinds: reversed = same label with the roles swapped (directional labels only); opposite = the opposite category of the same quantity (metabolism / serum concentration labels only); random = a random unrecorded category of the same direction kind. Every verdict is UNVERIFIABLE (records and DrugBank id-list entries of the held-out drugs are hidden): SUPPORTED 0, CONTRADICTED 0 over all rows.
