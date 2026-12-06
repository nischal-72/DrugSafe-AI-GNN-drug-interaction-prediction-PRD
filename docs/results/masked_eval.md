# Masked GNN-evidence evaluation

- **split:** cold_drug_s3 seed 0 TEST
- **pairs:** 200 (seed 0)
- **claims:** 200 TRUE + 200 FALSE
- **checkpoint:** gnn_siamese_eval (aaf0b85f-cab5775c)
- **records hidden:** all 314 held-out drugs (exclude_drugs)
- **pairs without GNN evidence:** 0

| tau_high | recall (TRUE tagged) | false-alarm rate (FALSE tagged) | precision | UNVERIFIABLE | SUPPORTED | CONTRADICTED |
| --- | --- | --- | --- | --- | --- | --- |
| 0.3 | 0.530 | 0.025 | 0.955 | 1.000 | 0 | 0 |
| 0.4 | 0.450 | 0.010 | 0.978 | 1.000 | 0 | 0 |
| 0.5 | 0.365 | 0.000 | 1.000 | 1.000 | 0 | 0 |
| 0.6 | 0.270 | 0.000 | 1.000 | 1.000 | 0 | 0 |
| 0.7 | 0.200 | 0.000 | 1.000 | 1.000 | 0 | 0 |

Recall = share of TRUE claims tagged `model_predicted_unconfirmed`; false-alarm rate = share of FALSE claims tagged; precision = tagged TRUE / all tagged. Every verdict is UNVERIFIABLE because all records (and DrugBank id-list entries) of the held-out drugs are hidden.
