"""configs/effect_categories.csv: all 86 labels map to exactly one category, direction from symmetry."""

from tests.unit.verify_helpers import CATEGORIES

SYMMETRIC = {30, 32, 41, 48, 49, 55, 65}


def test_all_86_labels_map_to_exactly_one_category():
    assert sorted(CATEGORIES["label"]) == list(range(86))
    assert CATEGORIES["label"].is_unique
    assert CATEGORIES["effect_category"].notna().all()
    assert 15 <= CATEGORIES["effect_category"].nunique() <= 20


def test_direction_matches_symmetric_labels():
    sym = set(CATEGORIES.index[CATEGORIES["direction"] == "symmetric"])
    assert sym == SYMMETRIC
    assert set(CATEGORIES["direction"]) == {"symmetric", "precipitant->victim"}
