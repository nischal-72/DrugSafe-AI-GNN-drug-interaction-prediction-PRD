"""T-B1: drug-name normalisation."""

import pytest

from src.verify.normalise import clean_synonyms, looks_like_drug_name
from tests.unit.verify_helpers import AP, IB, LITHIUM_CARBONATE, LITHIUM_CATION, WA, normaliser


@pytest.mark.parametrize("name", ["Advil", "ADVIL", "advil", "ibuprofen", "Ibuprofen", "IBUPROFEN", " Motrin "])
def test_brand_generic_and_case_resolve_identically(name):
    m = normaliser().resolve(name)
    assert (m.status, m.drug_id) == ("resolved", IB)


def test_eliquis_and_apixaban_resolve_identically():
    n = normaliser()
    assert n.resolve("Eliquis").drug_id == n.resolve("apixaban").drug_id == AP


def test_close_misspelling_resolves():
    m = normaliser().resolve("ibuprofin")
    assert m.status == "resolved" and m.drug_id == IB and 88 <= m.score < 100


def test_nonsense_and_short_input_unrecognised():
    n = normaliser()
    assert n.resolve("xyzzyx").status == "unrecognised"
    assert n.resolve("ib").status == "unrecognised"  # too short to fuzzy-match


def test_threshold_is_configurable():
    assert normaliser(threshold=99).resolve("ibuprofin").status == "unrecognised"


def test_ambiguity_returns_candidates():
    m = normaliser().resolve("lithium")
    assert m.status == "ambiguous" and m.drug_id is None
    assert m.candidates == sorted([LITHIUM_CATION, LITHIUM_CARBONATE])


def test_fuzzy_ambiguity_returns_candidates():
    m = normaliser(threshold=80).resolve("lithiun")  # misspelt key shared by two drugs (ratio 85.7)
    assert m.status == "ambiguous" and set(m.candidates) == {LITHIUM_CATION, LITHIUM_CARBONATE}


def test_find_mentions_in_free_text():
    text = "Can I take Advil with COUMADIN and lithium? Also xyzzyx."
    ms = normaliser().find_mentions(text)
    assert [(m.status, m.drug_id) for m in ms] == [("resolved", IB), ("resolved", WA), ("ambiguous", None)]
    assert text[ms[0].start:ms[0].end] == "Advil"


def test_find_mentions_prefers_longest_phrase():
    ms = normaliser().find_mentions("lithium carbonate with ibuprofen")
    assert [(m.text, m.drug_id) for m in ms] == [("lithium carbonate", LITHIUM_CARBONATE), ("ibuprofen", IB)]


def test_synonym_filter():
    keep = ["Advil", "Benadryl", "methylphenidate", "valproic acid", "Motrin IB", "amlodipine", "Casodex"]
    drop = ["15687-27-1", "CHEMBL521", "QNZCBYKSOIHPEH-UHFFFAOYSA-N", "WK2XYI10QM", "2-(4-isobutylphenyl)propanoic acid", "ibuprofen sodium",
            "isobutylphenyl propionic acid", "Ibuprofen [USAN]", "a" * 41, "one two three four"]
    assert all(looks_like_drug_name(s) for s in keep)
    assert not any(looks_like_drug_name(s) for s in drop)
    raw = ["Ibuprofen", "ADVIL", "Advil", "15687-27-1", *[f"Name{chr(97 + i)}" for i in range(20)]]
    out = clean_synonyms(raw, exclude=["ibuprofen"], max_n=15)
    assert out[0] == "ADVIL" and "Advil" not in out and len(out) == 15
