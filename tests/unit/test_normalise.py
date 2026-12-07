"""T-B1: drug-name normalisation."""

import pandas as pd
import pytest

from src.verify.normalise import Normaliser, clean_synonyms, looks_like_drug_name
from tests.unit.verify_helpers import AP, IB, LITHIUM_CARBONATE, LITHIUM_CATION, WA, normaliser


@pytest.mark.parametrize("name", ["Advil", "ADVIL", "advil", "ibuprofen", "Ibuprofen", "IBUPROFEN", " Motrin "])
def test_brand_generic_and_case_resolve_identically(name):
    m = normaliser().resolve(name)
    assert (m.status, m.drug_id) == ("resolved", IB)


def test_eliquis_and_apixaban_resolve_identically():
    n = normaliser()
    assert n.resolve("Eliquis").drug_id == n.resolve("apixaban").drug_id == AP


def test_close_misspelling_needs_confirmation():
    m = normaliser().resolve("ibuprofin")
    assert (m.status, m.drug_id, m.candidates) == ("needs_confirmation", None, [IB])
    assert 88 <= m.score < 100


LOOK_ALIKES = pd.DataFrame([
    {"drugbank_id": i, "canonical_name": n, "synonyms": [], "brand_names": []} for i, n in [
        ("DB00557", "Hydroxyzine"), ("DB01275", "Hydralazine"), ("DB00575", "Clonidine"), ("DB01068", "Clonazepam"),
        ("DB00331", "Metformin"), ("DB00916", "Metronidazole"), ("DB00555", "Lamotrigine"), ("DB00709", "Lamivudine"),
        ("DB00635", "Prednisone"), ("DB00860", "Prednisolone")]])
LOOK_ALIKE_PAIRS = [("Hydroxyzine", "Hydralazine"), ("Clonidine", "Clonazepam"), ("Metformin", "Metronidazole"),
                    ("Lamotrigine", "Lamivudine"), ("Prednisone", "Prednisolone")]


@pytest.mark.parametrize("a,b", LOOK_ALIKE_PAIRS)
def test_look_alike_names_never_resolve_to_each_other(a, b):
    n = Normaliser(LOOK_ALIKES)
    ids = dict(zip(LOOK_ALIKES.canonical_name, LOOK_ALIKES.drugbank_id))
    for x, y in ((a, b), (b, a)):
        assert (n.resolve(x).status, n.resolve(x).drug_id) == ("resolved", ids[x])  # exact name: itself
        for typo in (x[:-1], x[:-2] + x[-1], x[:3] + x[4] + x[3] + x[5:]):  # dropped or swapped letters
            m = n.resolve(typo)
            assert m.drug_id is None and m.status in ("needs_confirmation", "unrecognised"), typo
            assert m.drug_id != ids[y]
    # the other drug's name as a whole is a fuzzy hit at most, never an automatic resolution
    for x in (a, b):
        assert n.resolve(x[:4] + "zzz").status != "resolved"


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


def test_fuzzy_hit_shared_by_two_drugs_needs_confirmation():
    m = normaliser(threshold=80).resolve("lithiun")  # misspelt key shared by two drugs (ratio 85.7)
    assert m.status == "needs_confirmation" and set(m.candidates) == {LITHIUM_CATION, LITHIUM_CARBONATE}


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


def test_exact_single_word_beats_fuzzy_multiword_span():
    n = normaliser()
    for text in ("A friend told me to take Advil with warfarin, is that a good idea?",
                 "I take Advil, Coumadin and Eliquis. Any interactions?"):
        ms = n.find_mentions(text)
        assert all(m.status == "resolved" for m in ms), [(m.text, m.status) for m in ms]
    assert [m.drug_id for m in n.find_mentions("warfarin, is it ok with aspirin")] == [WA, "DB00945"]


def test_fuzzy_span_never_crosses_punctuation_or_stopwords():
    ms = normaliser().find_mentions("ibuprofin, is it ok with warfarin")
    assert [(m.text, m.status) for m in ms] == [("ibuprofin", "needs_confirmation"), ("warfarin", "resolved")]


# ---- DECISIONS #46 (BC-2c D1): stoplist, alias length, canonical-name tiebreak ----
D1_NAMES = pd.DataFrame([
    {"drugbank_id": "DB01204", "canonical_name": "Mitoxantrone", "synonyms": ["MIX", "DHAQ"], "brand_names": []},
    {"drugbank_id": "DB00438", "canonical_name": "Ceftazidime", "synonyms": [], "brand_names": ["Fortum"]},
    {"drugbank_id": "DB01075", "canonical_name": "Diphenhydramine", "synonyms": ["Benzhydramine"],
     "brand_names": ["Benadryl"]},
    {"drugbank_id": "DB00985", "canonical_name": "Dimenhydrinate", "synonyms": ["diphenhydramine", "Benzhydramine"],
     "brand_names": []},
    {"drugbank_id": "DB00264", "canonical_name": "Metoprolol", "synonyms": [], "brand_names": []},
    {"drugbank_id": "DB01118", "canonical_name": "Amiodarone", "synonyms": [], "brand_names": []},
    {"drugbank_id": "DB06724", "canonical_name": "Iron", "synonyms": [], "brand_names": []}])


def test_stoplist_word_is_never_a_drug_even_if_a_synonym():
    n = Normaliser(D1_NAMES)
    assert n.resolve("mix").status == "unrecognised" and n.resolve("MIX").status == "unrecognised"
    assert n.resolve("forum").status == "unrecognised"  # fuzzy (Fortum 90.9) never applies to stoplist words
    assert n.resolve("Fortum").drug_id == "DB00438"
    ms = n.find_mentions("Someone on a forum said you can mix metoprolol with amiodarone. Can you?")
    assert [(m.text, m.drug_id) for m in ms] == [("metoprolol", "DB00264"), ("amiodarone", "DB01118")]
    assert ("synonym", "MIX", "DB01204", "stoplist") in n.removed


def test_short_synonyms_are_dropped_but_short_canonical_names_kept():
    n = Normaliser(D1_NAMES)
    assert n.resolve("DHAQ").status == "unrecognised" and ("synonym", "DHAQ", "DB01204", "short") in n.removed
    assert n.resolve("iron").drug_id == "DB06724"  # canonical names are exempt from the length rule
    assert Normaliser(D1_NAMES, min_alias_len=4).resolve("DHAQ").drug_id == "DB01204"


def test_canonical_name_of_one_drug_wins_over_other_drugs_synonyms():
    n = Normaliser(D1_NAMES)
    m = n.resolve("Diphenhydramine")
    assert (m.status, m.drug_id) == ("resolved", "DB01075")
    assert n.resolve("benzhydramine").status == "ambiguous"  # a synonym of both, canonical of neither


def test_custom_stoplist_and_file_loads():
    from src.verify.normalise import load_stoplist
    words = load_stoplist()
    assert {"mix", "forum", "for", "all", "can", "take", "with", "raise", "sugar"} <= words
    assert not any(w.startswith("#") for w in words)
    assert Normaliser(D1_NAMES, stoplist=[], min_alias_len=3).resolve("mix").drug_id == "DB01204"  # both rules off


SPOT_CHECK = {"Advil": "DB01050", "Motrin": "DB01050", "Tylenol": "DB00316", "Eliquis": "DB06605",
              "Coumadin": "DB00682", "Lipitor": "DB01076", "Zocor": "DB00641", "Plavix": "DB00758",
              "Prozac": "DB00472", "Zoloft": "DB01104", "Xanax": "DB00404", "Valium": "DB00829",
              "Nexium": "DB00736", "Prilosec": "DB00338", "Glucophage": "DB00331", "Viagra": "DB00203",
              "Lasix": "DB00695", "Norvasc": "DB00381", "aspirin": "DB00945"}


def test_twenty_spot_check_names_on_the_real_table():
    from pathlib import Path
    p = Path(__file__).resolve().parents[2] / "data/processed/drug_names.parquet"
    if not p.is_file():
        pytest.skip("name table not built (data/ is git-ignored)")
    n = Normaliser(pd.read_parquet(p))
    for name, did in SPOT_CHECK.items():
        assert (n.resolve(name).status, n.resolve(name).drug_id) == ("resolved", did), name
    m = n.resolve("ibuprofin")
    assert (m.status, m.candidates) == ("needs_confirmation", ["DB01050"])
    assert n.resolve("Diphenhydramine").drug_id == "DB01075" and n.resolve("mix").status == "unrecognised"
