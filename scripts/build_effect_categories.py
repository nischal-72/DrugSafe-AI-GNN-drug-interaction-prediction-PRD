"""BC-1: write configs/effect_categories.csv from data/processed/label_map.csv and print it for review.

Each of the 86 reindexed labels gets exactly one effect category; direction comes from the label
(`symmetric` for the 7 symmetric classes, otherwise `precipitant->victim`, i.e. #Drug1 acts on #Drug2).
"""

import pandas as pd

CATEGORIES = {
    "metabolism_decreased": [46],
    "metabolism_increased": [3],
    "serum_concentration_increased": [72, 71, 17, 61, 76, 42],
    "serum_concentration_decreased": [74, 64, 66, 2, 12, 10],
    "therapeutic_efficacy_increased": [7, 68, 33, 35, 37],
    "therapeutic_efficacy_decreased": [69, 44, 13, 16, 28, 36, 51, 4, 60, 75],
    "bleeding_risk": [65],  # symmetric only
    "anticoagulant_activity_increased": [5],  # directional
    "antiplatelet_activity_increased": [52],  # directional
    "thrombosis_risk": [11, 25, 80],
    "qtc_prolongation": [19, 32],
    "cardiotoxicity": [14, 24, 53, 81, 84, 49],
    "hypotension": [59, 29, 9, 55],
    "hypertension": [70, 18, 83, 30],
    "cns_depression": [15, 31, 39, 40, 78],
    "cns_stimulation_serotonergic": [63, 26, 22],
    "neuromuscular_neurotoxicity": [20, 21, 47, 34, 43, 6],
    "metabolic_electrolyte_disturbance": [8, 77, 67, 82, 54, 23, 50, 41, 73],
    "nephrotoxicity": [56],
    "other_toxicity": [79, 62, 58, 27, 0, 85],
    "adverse_effects_symmetric": [48],
    "other_effect": [1, 38, 45, 57],
}

# Opposite directions of the same quantity (both ways). A recorded effect in one direction
# contradicts a claim of the opposite one for the same precipitant -> victim.
OPPOSITES = {
    "metabolism_increased": "metabolism_decreased",
    "serum_concentration_increased": "serum_concentration_decreased",
}
# Not opposites: therapeutic_efficacy_* and hypo/hypertension lump different activities (e.g. "increase
# analgesic" vs "decrease sedative"). Labels below are excluded because they describe another quantity:
# 10/76 active metabolites (a prodrug's parent can rise while its metabolite falls), 42 protein binding
# (free fraction, not total serum level).
NO_OPPOSITE_LABELS = {10, 42, 76}

# precise=false: the category lumps labels that mean different things, so a record supports a claim only
# when the claim names the same label (effect_label_id). Catch-all and heterogeneous categories:
IMPRECISE_CATEGORIES = {
    "other_effect", "other_toxicity", "therapeutic_efficacy_decreased", "therapeutic_efficacy_increased",
    "metabolic_electrolyte_disturbance", "cardiotoxicity", "neuromuscular_neurotoxicity", "cns_depression",
    "thrombosis_risk", "hypotension", "hypertension",
    "cns_stimulation_serotonergic",  # stimulatory vs neuroexcitatory vs serotonergic
    "adverse_effects_symmetric",  # catch-all "adverse effects"
}
# Labels of otherwise precise categories that describe another quantity (same reasons as NO_OPPOSITE_LABELS).
IMPRECISE_LABELS = {10, 42, 76}


def main(label_map: str = "data/processed/label_map.csv", out: str = "configs/effect_categories.csv") -> None:
    lm = pd.read_csv(label_map)
    lm["label"] = lm["label_id"] - 1
    cat_of = {lbl: c for c, labels in CATEGORIES.items() for lbl in labels}
    flat = [lbl for labels in CATEGORIES.values() for lbl in labels]
    assert sorted(flat) == list(range(86)), "every label must map to exactly one category"
    lm["effect_category"] = lm["label"].map(cat_of)
    lm["direction"] = lm["is_symmetric"].map({True: "symmetric", False: "precipitant->victim"})
    opp = {**OPPOSITES, **{b: a for a, b in OPPOSITES.items()}}
    assert set(opp) <= set(CATEGORIES)
    lm["opposite_category"] = lm["effect_category"].map(opp)
    lm.loc[lm["label"].isin(NO_OPPOSITE_LABELS), "opposite_category"] = None
    assert IMPRECISE_CATEGORIES <= set(CATEGORIES)
    lm["precise"] = ~(lm["effect_category"].isin(IMPRECISE_CATEGORIES) | lm["label"].isin(IMPRECISE_LABELS))
    table = lm[["label", "effect_category", "direction", "opposite_category", "precise", "template_text"]].sort_values(
        ["effect_category", "label"])
    table.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 140)
    for cat, g in table.groupby("effect_category", sort=False):
        print(f"\n{cat} ({len(g)} labels)")
        for r in g.itertuples():
            print(f"  {r.label:2d} {r.direction:19s} {r.template_text}")
    print(f"\n{table.effect_category.nunique()} categories, {len(table)} labels -> {out}")


if __name__ == "__main__":
    main()
