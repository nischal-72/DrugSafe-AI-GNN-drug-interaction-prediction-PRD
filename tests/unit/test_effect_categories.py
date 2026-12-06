"""configs/effect_categories.csv: all 86 labels map to exactly one category, direction from symmetry."""

from src.verify.evidence import load_implications
from tests.unit.verify_helpers import CATEGORIES, ROOT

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


def test_opposite_pairs_are_explicit_and_mutual():
    opp = CATEGORIES.dropna(subset=["opposite_category"])
    pairs = set(zip(opp["effect_category"], opp["opposite_category"]))
    assert pairs == {("metabolism_increased", "metabolism_decreased"), ("metabolism_decreased", "metabolism_increased"),
                     ("serum_concentration_increased", "serum_concentration_decreased"),
                     ("serum_concentration_decreased", "serum_concentration_increased")}
    assert not set(opp["label"]) & {10, 42, 76}  # active metabolites / protein binding: another quantity


def test_implication_rules_use_known_categories():
    rules = load_implications(ROOT / "configs" / "effect_implications.csv")
    cats = set(CATEGORIES["effect_category"])
    assert rules and all(r.recorded_category in cats and r.claim_category in cats for r in rules)
    sym = set(CATEGORIES.loc[CATEGORIES["direction"] == "symmetric", "effect_category"])
    assert all((r.order == "either") == (r.claim_category in sym) for r in rules)  # only pair-level claims ignore order


IMPRECISE = {"other_effect", "other_toxicity", "therapeutic_efficacy_decreased", "therapeutic_efficacy_increased",
             "metabolic_electrolyte_disturbance", "cardiotoxicity", "neuromuscular_neurotoxicity", "cns_depression",
             "thrombosis_risk", "hypotension", "hypertension"}


def test_precise_column():
    assert CATEGORIES["precise"].dtype == bool
    imprecise = CATEGORIES[~CATEGORIES["precise"]]
    assert IMPRECISE <= set(imprecise["effect_category"])
    assert not CATEGORIES[CATEGORIES["effect_category"].isin(IMPRECISE)]["precise"].any()
    assert {10, 42, 76} <= set(imprecise["label"])  # metabolites / protein binding inside serum categories
    assert CATEGORIES.set_index("label").loc[[5, 52, 65, 46, 3, 72], "precise"].all()
