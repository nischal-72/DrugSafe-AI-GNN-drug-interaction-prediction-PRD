# DrugSafe AI Offline Test Fixtures

## Contents
- `drugs.csv`: 40 approved small-molecule drugs with verified SMILES strings from DrugBank, including drugs sharing canonical structures.
- `pairs.csv`: 300 pairwise interactions between the fixture drugs.

## Synthetic Labels Notice
**Note:** The interaction class labels `Y` (integers 0 to 5, representing 6 classes) in `pairs.csv` are **synthetic labels** generated deterministically using a fixed NumPy random seed. They are designed exclusively for fast, offline unit and integration testing (PRD Section 16.1) without requiring network access, external API queries, or full TDC downloads.
