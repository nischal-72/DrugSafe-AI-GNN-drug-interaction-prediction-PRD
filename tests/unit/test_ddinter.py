"""scripts/build_ddinter_pairs.py on tiny hand-made CSVs (not DDInter data)."""

import pandas as pd
import pytest

from scripts.build_ddinter_pairs import build_pairs, coverage, id_pairs, name_index, read_ddinter

NAMES = pd.DataFrame([
    {"drugbank_id": "DB00682", "canonical_name": "Warfarin", "synonyms": [], "brand_names": ["Coumadin"]},
    {"drugbank_id": "DB00945", "canonical_name": "Acetylsalicylic acid", "synonyms": ["Aspirin"], "brand_names": []},
    {"drugbank_id": "DB01050", "canonical_name": "Ibuprofen", "synonyms": [], "brand_names": []},
    {"drugbank_id": "DB01075", "canonical_name": "Diphenhydramine", "synonyms": [], "brand_names": []},
    {"drugbank_id": "DB00985", "canonical_name": "Dimenhydrinate", "synonyms": ["Diphenhydramine"], "brand_names": []},
    {"drugbank_id": "DB00863", "canonical_name": "Ranitidine", "synonyms": [], "brand_names": []}])


def write(tmp_path):
    pd.DataFrame({"Drug_A": ["Warfarin", "aspirin", "Ibuprofen", "Diphenhydramine", "Coumadin"],
                  "Drug_B": ["Aspirin", " WARFARIN ", "Unknownium", "Ranitidine", "Ibuprofen"],
                  "Level": ["Major", "Moderate", "Minor", "Minor", "Minor"]}).to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame({"DDInterID_A": ["X1"], "Drug_A": ["Warfarin"], "DDInterID_B": ["X2"], "Drug_B": ["Ibuprofen"],
                  "level": ["weird"]}).to_csv(tmp_path / "b.csv", index=False)


def test_build_pairs_and_exact_mapping(tmp_path):
    write(tmp_path)
    raw = read_ddinter(tmp_path)
    assert len(raw) == 6
    index = name_index(NAMES)
    assert "coumadin" not in index and index["aspirin"] == "DB00945" and index["diphenhydramine"] == "DB01075"
    pairs = build_pairs(raw, index)
    got = {(a, b): lvl for a, b, lvl in zip(pairs.name_a, pairs.name_b, pairs.level)}
    assert got == {("aspirin", "warfarin"): "Major",  # both orders listed: most severe kept
                   ("ibuprofen", "unknownium"): "Minor", ("diphenhydramine", "ranitidine"): "Minor",
                   ("coumadin", "ibuprofen"): "Minor",  # brand name: not mapped (exact name or synonym only)
                   ("ibuprofen", "warfarin"): "Unknown"}  # unrecognised level -> Unknown
    assert id_pairs(pairs) == {("DB00682", "DB00945"): "Major", ("DB00863", "DB01075"): "Minor",
                               ("DB00682", "DB01050"): "Unknown"}
    listed = pd.DataFrame({"drug_a": ["DB00945", "DB00682"], "drug_b": ["DB00682", "DB09999"]})
    tdc = pd.DataFrame({"drug1_id": ["DB00682", "DB01050", "DB00863"], "drug2_id": ["DB01050", "DB00682", "DB00945"]})
    c = coverage(pairs, listed, tdc, n_drugs=len(NAMES))
    assert c["drugs_mapped"] == 5 and c["share_of_drugs"] == pytest.approx(5 / 6) and c["mapped_pairs"] == 3
    assert (c["both_ddinter_and_drugbank"], c["ddinter_not_drugbank"], c["drugbank_not_ddinter_all"],
            c["drugbank_not_ddinter_mapped_drugs"]) == (1, 2, 1, 0)
    assert (c["tdc_pairs"], c["both_ddinter_and_tdc"], c["ddinter_not_tdc"], c["tdc_not_ddinter_all"],
            c["tdc_not_ddinter_mapped_drugs"]) == (2, 1, 2, 1, 1)


def test_missing_columns_are_a_clear_error(tmp_path):
    pd.DataFrame({"A": ["x"], "B": ["y"]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(AssertionError, match="missing columns"):
        read_ddinter(tmp_path)
