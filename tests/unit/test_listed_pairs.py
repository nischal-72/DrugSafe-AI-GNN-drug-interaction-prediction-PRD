"""scripts/build_listed_pairs.py: a pair is listed if either drug's cell names the other (cells may be empty)."""

import pandas as pd

from scripts.build_listed_pairs import listed_pairs


def test_listed_pairs_either_direction_and_empty_cells():
    kaggle = pd.DataFrame({
        "drugbank-id": ["DB00001", "DB00002", "DB00003", None, "DB00002"],
        "drug-interactions": ["DB00002 DB00003", None, "DB00001", "DB00009", "DB00004"],  # DB00002: 2 rows
    })
    lp = listed_pairs(kaggle).sort_values(["drug_a", "drug_b"]).reset_index(drop=True)
    got = [(r.drug_a, r.drug_b, r.by_a, r.by_b) for r in lp.itertuples()]
    assert got == [
        ("DB00001", "DB00002", True, False),  # DB00002's first cell is empty: listed by DB00001 only
        ("DB00001", "DB00003", True, True),
        ("DB00002", "DB00004", True, False),  # from DB00002's second row
    ]
