"""configs/effect_categories.csv: all 86 labels map to exactly one category, direction from symmetry."""

from tests.unit.verify_helpers import CATEGORIES

SYMMETRIC = {30, 32, 41, 48, 49, 55, 65}


def test_all_86_labels_map_to_exactly_one_category():
    assert sorted(CATEGORIES["label"]) == list(range(86))
    assert CATEGORIES["label"].is_unique
    assert CATEGORIES["effect_category"].notna().all()
    assert 15 <= CATEGORIES["effect_category"].nunique() <= 22  # 22 after the bleeding split (DECISIONS #32)


def test_direction_matches_symmetric_labels():
    sym = set(CATEGORIES.index[CATEGORIES["direction"] == "symmetric"])
    assert sym == SYMMETRIC
    assert set(CATEGORIES["direction"]) == {"symmetric", "precipitant->victim"}


def test_bleeding_labels_split_by_direction():
    cat = CATEGORIES.set_index("label")
    assert list(CATEGORIES.index[CATEGORIES["effect_category"] == "bleeding_risk"]) == [65]
    assert cat.at[65, "direction"] == "symmetric"
    assert (cat.at[5, "effect_category"], cat.at[5, "direction"]) == ("anticoagulant_activity_increased", "precipitant->victim")
    assert (cat.at[52, "effect_category"], cat.at[52, "direction"]) == ("antiplatelet_activity_increased", "precipitant->victim")
