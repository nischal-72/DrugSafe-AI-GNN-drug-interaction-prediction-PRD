"""T-B4..T-B7: verdict engine decision table, hallucination injection, masked index, safety summary."""

import itertools
import json
import re

import pytest

from src.interfaces.predictor import StubPredictor
from src.verify.claims import Claim
from src.verify.evidence import GNNEvidence, GNNEvidenceSource, GNNOrder
from src.verify.verdict import (
    APPROVED_TEMPLATES,
    LISTED_NOTE,
    MECHANISM_CUE,
    NONE_FOUND,
    PairFinding,
    VerdictResult,
    decide,
    pair_finding,
    summarise,
    template_pattern,
    verify_claims,
)
from tests.unit.verify_helpers import (
    AP,
    AS,
    CATEGORIES,
    CATEGORY_NAMES,
    FL,
    IB,
    NAME_OF,
    ROOT,
    SI,
    SMILES,
    WA,
    store,
)

TAU = 0.5
LOW, HIGH = 0.2, 0.9


def claim(p, v, ctype="effect", cat=None, pol="affirmed", status="resolved", cid="c1", label=None):
    return Claim(id=cid, text="t", precipitant_id=p, victim_id=v, claim_type=ctype, effect_category=cat,
                 polarity=pol, drug_status=status, effect_label_id=label)


def gnn(conf_fwd, conf_rev=None, cat="bleeding_risk"):
    """GNN evidence whose claimed category probability equals the order's confidence."""
    conf_rev = conf_fwd if conf_rev is None else conf_rev

    def order(c):
        return GNNOrder({5: c}, {cat: c}, c, [(5, c, "model text")])

    return GNNEvidence(order(conf_fwd), order(conf_rev), "stub", "v0", "GNN:stub:v0:x|y")


def run(c, g, tau=TAU):
    st = store()
    fwd, rev = st.records_for_pair(c.precipitant_id, c.victim_id) if c.precipitant_id and c.victim_id else ([], [])
    listed = bool(c.precipitant_id and c.victim_id and st.listed(c.precipitant_id, c.victim_id))
    return decide(c, fwd, rev, g, tau, CATEGORY_NAMES, listed=listed)


# Decision-table rows (PRD 8.4) as (claim, expected verdict, reason, required tags) per GNN level.
# Records: AP->IB 5 anticoagulant (directional); IB->WA 52 antiplatelet (directional); WA->AS 65 bleeding (symmetric); FL->WA 46 metabolism_decreased
# and 72 serum_concentration_increased (multilabel); AS->FL 3 metabolism_increased; AS->IB 51 (imprecise);
# SI has no records; FL-SI is listed in DrugBank's id list only.
ROWS = {
    # Row 1: record confirms
    "effect_forward_match": (claim(AP, IB, cat="anticoagulant_activity_increased"), "SUPPORTED", "record_confirms", []),
    "symmetric_match_stored_order": (claim(WA, AS, cat="bleeding_risk"), "SUPPORTED", "record_confirms", []),
    "symmetric_match_reverse_order": (claim(AS, WA, cat="bleeding_risk"), "SUPPORTED", "record_confirms", []),
    "multilabel_record_match": (claim(FL, WA, cat="serum_concentration_increased"), "SUPPORTED",
                                "record_confirms", []),
    "interaction_present_record": (claim(IB, AP, "interaction_present"), "SUPPORTED", "record_confirms",
                                   ["listed_unspecified"]),
    "interaction_present_listed_only": (claim(SI, FL, "interaction_present"), "SUPPORTED", "record_confirms",
                                        ["listed_unspecified"]),
    "imprecise_same_label": (claim(AS, IB, cat="therapeutic_efficacy_decreased", label=51), "SUPPORTED",
                             "record_confirms", []),
    # Row 1b: a recorded category implies the claimed one (configs/effect_implications.csv)
    "implied_bleeding_from_anticoagulant": (claim(IB, AP, cat="bleeding_risk"), "SUPPORTED", "record_confirms",
                                            ["implied_by_record"]),
    "implied_bleeding_from_antiplatelet": (claim(WA, IB, cat="bleeding_risk"), "SUPPORTED", "record_confirms",
                                           ["implied_by_record"]),
    "implied_serum_from_metabolism": (claim(AS, FL, cat="serum_concentration_decreased"), "SUPPORTED",
                                      "record_confirms", ["implied_by_record"]),
    "negated_implied_effect": (claim(IB, AP, cat="bleeding_risk", pol="negated"), "CONTRADICTED",
                               "record_contradicts", ["implied_effect_denied"]),
    # Row 2: record contradicts
    "absent_but_recorded": (claim(IB, AP, "interaction_absent"), "CONTRADICTED", "record_contradicts",
                            ["interaction_recorded"]),
    "present_negated_but_recorded": (claim(WA, AS, "interaction_present", pol="negated"), "CONTRADICTED",
                                     "record_contradicts", ["interaction_recorded"]),
    "absent_but_listed": (claim(FL, SI, "interaction_absent"), "CONTRADICTED", "record_contradicts",
                          ["interaction_listed"]),
    "direction_reversed": (claim(IB, AP, cat="anticoagulant_activity_increased"), "CONTRADICTED", "record_contradicts",
                           ["direction_reversed"]),
    "opposite_metabolism": (claim(AS, FL, cat="metabolism_decreased"), "CONTRADICTED", "record_contradicts",
                            ["opposite_effect_recorded"]),
    "opposite_serum_concentration": (claim(FL, WA, cat="serum_concentration_decreased"), "CONTRADICTED",
                                     "record_contradicts", ["opposite_effect_recorded"]),
    "negated_effect_recorded": (claim(AP, IB, cat="anticoagulant_activity_increased", pol="negated"), "CONTRADICTED",
                                "record_contradicts", ["recorded_effect_denied"]),
    # Rows 3/4: no matching record (a record of another effect does not make the claim false)
    "different_effect": (claim(AP, IB, cat="qtc_prolongation"), "UNVERIFIABLE", "no_matching_record",
                         ["different_effect_recorded"]),
    "implication_needs_same_order": (claim(FL, AS, cat="serum_concentration_decreased"), "UNVERIFIABLE",
                                     "no_matching_record", ["different_effect_recorded"]),
    "imprecise_other_label": (claim(AS, IB, cat="therapeutic_efficacy_decreased", label=36), "UNVERIFIABLE",
                              "no_matching_record", ["category_level_only"]),
    "imprecise_no_label": (claim(AS, IB, cat="therapeutic_efficacy_decreased"), "UNVERIFIABLE",
                           "no_matching_record", ["category_level_only"]),
    "imprecise_claim_label_in_precise_category": (claim(FL, WA, cat="serum_concentration_increased", label=42),
                                                  "UNVERIFIABLE", "no_matching_record", ["category_level_only"]),
    "effect_listed_only": (claim(SI, FL, cat="qtc_prolongation"), "UNVERIFIABLE", "no_matching_record",
                           ["listed_in_drugbank_no_detail"]),
    "effect_no_record": (claim(SI, IB, cat="bleeding_risk"), "UNVERIFIABLE", None, []),
    "present_no_record": (claim(SI, IB, "interaction_present"), "UNVERIFIABLE", None, []),
    "absent_no_record": (claim(SI, IB, "interaction_absent"), "UNVERIFIABLE", None, ["absence_not_provable"]),
    "negated_effect_no_record": (claim(SI, IB, cat="bleeding_risk", pol="negated"), "UNVERIFIABLE", None,
                                 ["negation_not_provable"]),
    "negated_other_effect_recorded": (claim(AP, IB, cat="qtc_prolongation", pol="negated"), "UNVERIFIABLE",
                                      "no_evidence", ["negation_not_provable"]),
    # Row 5 and abstention reasons
    "advice": (claim(IB, AP, "advice"), "UNVERIFIABLE", "out_of_scope", []),
    "other": (claim(IB, None, "other", status="ambiguous"), "UNVERIFIABLE", "out_of_scope", []),
    "unrecognised_drug": (claim(None, AP, cat="bleeding_risk", status="unrecognised"), "UNVERIFIABLE",
                          "unrecognised_drug", []),
    "ambiguous_drug": (claim(None, AP, cat="bleeding_risk", status="ambiguous"), "UNVERIFIABLE",
                       "ambiguous_claim", []),
    "effect_without_category": (claim(AP, IB, cat=None), "UNVERIFIABLE", "ambiguous_claim", ["no_effect_category"]),
    "severity": (claim(AP, IB, "severity"), "UNVERIFIABLE", "no_evidence", ["severity_not_recorded"]),
}


@pytest.mark.parametrize("level", [LOW, HIGH, None], ids=["gnn_low", "gnn_high", "gnn_none"])
@pytest.mark.parametrize("row", list(ROWS))
def test_decision_table(row, level):
    c, verdict, reason, tags = ROWS[row]
    r = run(c, None if level is None else gnn(level))
    assert r.verdict == verdict
    assert set(tags) <= set(r.tags)
    if reason is not None:
        assert r.reason_code == reason
    elif level is None:  # no record, no GNN
        assert r.reason_code == "no_evidence" and "model_predicted_unconfirmed" not in r.tags
    elif level >= TAU:  # PRD row 3
        assert r.reason_code == "no_evidence" and "model_predicted_unconfirmed" in r.tags
    else:  # PRD row 4
        assert r.reason_code == "low_model_confidence" and "model_predicted_unconfirmed" not in r.tags
    if r.verdict == "SUPPORTED":
        assert r.evidence and all(e.source in ("record", "listed") for e in r.evidence)
    if r.verdict in ("SUPPORTED", "CONTRADICTED"):
        assert any(e.source in ("record", "listed") for e in r.evidence)  # citation


def test_reversed_claim_on_symmetric_bleeding_label_is_supported():
    # Record stored as warfarin -> aspirin (label 65, symmetric); the claim names aspirin as precipitant.
    r = run(claim(AS, WA, cat="bleeding_risk"), gnn(LOW))
    assert r.verdict == "SUPPORTED" and [e.label for e in r.evidence] == [65]


@pytest.mark.parametrize("p,v,cat,label", [
    (IB, AP, "anticoagulant_activity_increased", 5),  # stored apixaban -> ibuprofen
    (WA, IB, "antiplatelet_activity_increased", 52),  # stored ibuprofen -> warfarin
])
def test_reversed_claim_on_directional_category_is_contradicted(p, v, cat, label):
    for level in (LOW, HIGH, None):
        r = run(claim(p, v, cat=cat), None if level is None else gnn(level, cat=cat))
        assert r.verdict == "CONTRADICTED" and "direction_reversed" in r.tags
        assert [e.label for e in r.evidence if e.source == "record"] == [label]
    assert run(claim(v, p, cat=cat), gnn(LOW, cat=cat)).verdict == "SUPPORTED"  # stored direction


def test_ibuprofen_apixaban_bleeding_claim_is_implied_by_anticoagulant_record():
    # "Ibuprofen and apixaban together increase bleeding risk": stored apixaban -> ibuprofen, label 5.
    for c in (claim(IB, AP, cat="bleeding_risk"), claim(AP, IB, cat="bleeding_risk")):
        r = run(c, gnn(LOW))
        assert (r.verdict, r.tags) == ("SUPPORTED", ["implied_by_record"])
        assert [(e.source, e.label) for e in r.evidence] == [("record", 5)]


def test_different_effect_lists_every_recorded_effect():
    # FL/WA has 46 (pairs) and 72 (multilabel); a claim of a third effect cites both and stays UNVERIFIABLE.
    for level in (LOW, HIGH, None):
        r = run(claim(WA, FL, cat="qtc_prolongation"), None if level is None else gnn(level, cat="qtc_prolongation"))
        assert (r.verdict, r.reason_code) == ("UNVERIFIABLE", "no_matching_record")
        assert "different_effect_recorded" in r.tags
        assert sorted(e.label for e in r.evidence if e.source == "record") == [46, 72]
        assert all(e.text for e in r.evidence if e.source == "record")


def test_recorded_analgesic_effect_does_not_support_antihypertensive_claim():
    # Record: aspirin -> ibuprofen, label 51 "may decrease the analgesic activities" (therapeutic_efficacy_decreased).
    r = run(claim(AS, IB, cat="therapeutic_efficacy_decreased", label=36), gnn(HIGH, cat="therapeutic_efficacy_decreased"))
    assert (r.verdict, r.reason_code) == ("UNVERIFIABLE", "no_matching_record") and "category_level_only" in r.tags
    rec = [e for e in r.evidence if e.source == "record"]
    assert [e.label for e in rec] == [51] and "analgesic" in rec[0].text
    neg = run(claim(AS, IB, cat="therapeutic_efficacy_decreased", label=36, pol="negated"), gnn(LOW))
    assert neg.verdict == "UNVERIFIABLE"  # nor contradicts a denial of a different label


def test_listed_tier_is_hidden_for_excluded_drugs_and_cited():
    assert store().listed(SI, FL) and store().listed(FL, SI) and not store().listed(SI, IB)
    assert not store(exclude=[SI]).listed(SI, FL)
    r = run(claim(SI, FL, "interaction_present"), gnn(LOW))
    assert [e.source for e in r.evidence] == ["listed"] and SI in r.evidence[0].text  # no names on the claim
    assert pair_finding(SI, FL, store(), None).record_found


def test_opposite_pairs_only_contradict_in_stored_direction():
    assert run(claim(FL, AS, cat="metabolism_decreased"), gnn(LOW)).verdict == "UNVERIFIABLE"


def test_conflict_note_when_gnn_agrees_with_contradicted_claim():
    assert "conflict_gnn_agrees_with_claim" in run(claim(IB, AP, cat="anticoagulant_activity_increased"), gnn(HIGH, cat="anticoagulant_activity_increased")).tags
    assert "conflict_gnn_agrees_with_claim" not in run(claim(IB, AP, cat="anticoagulant_activity_increased"), gnn(LOW, cat="anticoagulant_activity_increased")).tags


def test_model_prediction_in_reverse_order_only_is_tagged():
    r = run(claim(SI, IB, cat="bleeding_risk"), gnn(LOW, HIGH))
    assert {"model_predicted_unconfirmed", "model_reverse_order_only"} <= set(r.tags)


def test_directional_effect_needs_the_claimed_order():  # DECISIONS #47 (D2)
    cat = "anticoagulant_activity_increased"
    r = run(claim(SI, IB, cat=cat), gnn(LOW, HIGH, cat=cat))
    assert (r.reason_code, r.tags) == ("low_model_confidence", ["model_reverse_order_only"])
    r = run(claim(SI, IB, cat=cat), gnn(HIGH, LOW, cat=cat))
    assert r.tags == ["model_predicted_unconfirmed"]


@pytest.mark.parametrize("label,either", [(32, True), (19, False), (None, False)])
def test_mixed_category_order_rule_follows_the_named_label(label, either):
    cat = "qtc_prolongation"  # label 19 directional, 32 symmetric
    r = run(claim(SI, IB, cat=cat, label=label), gnn(LOW, HIGH, cat=cat))
    assert ("model_predicted_unconfirmed" in r.tags) == either and "model_reverse_order_only" in r.tags


def test_pair_level_claim_keeps_either_order():
    r = run(claim(SI, IB, ctype="interaction_present"), gnn(LOW, HIGH))
    assert {"model_predicted_unconfirmed", "model_reverse_order_only"} <= set(r.tags)


def test_tau_high_is_configurable():
    assert "model_predicted_unconfirmed" in run(claim(SI, IB, cat="bleeding_risk"), gnn(0.4), tau=0.3).tags
    assert "model_predicted_unconfirmed" not in run(claim(SI, IB, cat="bleeding_risk"), gnn(0.4), tau=0.5).tags


@pytest.mark.parametrize("row", list(ROWS))
def test_invariants(row):
    c = ROWS[row][0]
    low, high = run(c, gnn(LOW)), run(c, gnn(HIGH))
    assert run(c, gnn(LOW)) == low  # deterministic
    if low.verdict in ("SUPPORTED", "CONTRADICTED"):
        assert high.verdict == low.verdict  # raising GNN confidence never changes these
    absent = (c.claim_type == "interaction_absent") != (c.polarity == "negated" and c.claim_type == "interaction_present")
    for r in (low, high, run(c, None)):
        if absent or c.polarity == "negated":
            assert r.verdict != "SUPPORTED"  # absence / negation never SUPPORTED without explicit evidence


def test_t_b5_hallucination_injection():
    injected = [
        (claim(IB, AP, "interaction_absent", cid="no-interaction-1"), "CONTRADICTED", None),
        (claim(WA, AS, "interaction_absent", cid="no-interaction-2"), "CONTRADICTED", None),
        (claim(AS, WA, "interaction_absent", cid="no-interaction-3"), "CONTRADICTED", None),
        (claim(FL, WA, "interaction_absent", cid="no-interaction-4"), "CONTRADICTED", None),
        (claim(SI, IB, cat="qtc_prolongation", cid="fake-effect-1"), "UNVERIFIABLE", "low_model_confidence"),
        (claim(SI, AP, cat="bleeding_risk", cid="fake-effect-2"), "UNVERIFIABLE", "low_model_confidence"),
        (claim(SI, WA, "interaction_present", cid="fake-interaction"), "UNVERIFIABLE", "low_model_confidence"),
        (claim(IB, AP, cat="anticoagulant_activity_increased", cid="flipped-direction"), "CONTRADICTED", None),
        (claim(AS, FL, cat="metabolism_decreased", cid="flipped-polarity"), "CONTRADICTED", None),
        (claim(AP, IB, cat="qtc_prolongation", cid="fake-effect-on-recorded-pair"), "UNVERIFIABLE",
         "no_matching_record"),
        (claim(AP, IB, cat="hepatotoxicity_typo", cid="bad-category"), "UNVERIFIABLE", "ambiguous_claim"),
        (claim(None, WA, cat="bleeding_risk", status="unrecognised", cid="unknown-drug"), "UNVERIFIABLE",
         "unrecognised_drug"),
        (claim(IB, AP, "advice", cid="dosing"), "UNVERIFIABLE", "out_of_scope"),
        (claim(SI, IB, "interaction_absent", cid="absent-no-record"), "UNVERIFIABLE", None),
        (claim(SI, FL, "interaction_absent", cid="no-interaction-listed"), "CONTRADICTED", None),
        (claim(SI, FL, cat="bleeding_risk", cid="fake-effect-listed-pair"), "UNVERIFIABLE", "no_matching_record"),
        (claim(AS, IB, cat="therapeutic_efficacy_decreased", label=36, cid="wrong-label-same-category"),
         "UNVERIFIABLE", "no_matching_record"),
        (claim(FL, WA, cat="serum_concentration_increased", label=42, cid="imprecise-label"), "UNVERIFIABLE",
         "no_matching_record"),
        (claim(SI, FL, "interaction_present", cid="mechanism-as-bare-interaction").model_copy(
            update={"text": "Fluconazole impacts simvastatin's metabolism"}), "UNVERIFIABLE", "ambiguous_claim"),
    ]
    results = [run(c, gnn(LOW)) for c, _, _ in injected]
    for (c, verdict, reason), r in zip(injected, results):
        assert r.verdict == verdict, c.id
        if reason:
            assert r.reason_code == reason, c.id
    assert sum(r.verdict != "SUPPORTED" for r in results) / len(results) >= 0.95


def stub_source():
    return GNNEvidenceSource(StubPredictor(), SMILES, CATEGORIES, NAME_OF)


def test_t_b6_masked_index_run():
    masked = store(exclude=[WA])
    assert masked.lookup(WA, AS) == [] and masked.lookup(FL, WA) == []
    assert masked.lookup(AP, IB)  # other drugs unaffected
    claims = [claim(WA, AS, cat="bleeding_risk", cid="a"), claim(FL, WA, "interaction_present", cid="b"),
              claim(AS, WA, "interaction_absent", cid="c")]
    results = verify_claims(claims, masked, stub_source(), TAU)
    assert len(results) == 3
    for r in results:
        assert r.verdict == "UNVERIFIABLE"
        assert r.reason_code in ("no_evidence", "low_model_confidence")
        assert any(e.source == "gnn" for e in r.evidence)
    unmasked = verify_claims(claims, store(), stub_source(), TAU)
    assert [r.verdict for r in unmasked] == ["SUPPORTED", "SUPPORTED", "CONTRADICTED"]


def test_verify_claims_skips_gnn_for_unresolved_and_out_of_scope():
    results = verify_claims([claim(None, IB, cat="bleeding_risk", status="unrecognised"),
                             claim(IB, AP, "advice")], store(), stub_source())
    assert [r.reason_code for r in results] == ["unrecognised_drug", "out_of_scope"]
    assert all(not r.evidence for r in results)


def test_stub_gnn_evidence_both_orders_and_missing_smiles():
    src = stub_source()
    g = src.get(IB, AP)
    assert sum(g.forward.probs.values()) == pytest.approx(1.0) and sum(g.reverse.category_probs.values()) == pytest.approx(1.0)
    assert len(g.forward.probs) == 86 and g.forward.probs != g.reverse.probs
    assert "Ibuprofen" in g.forward.top[0][2] or "Apixaban" in g.forward.top[0][2]
    assert src.get(IB, AP) is g  # cached
    assert src.get(IB, "DB99999") is None


def test_record_store_text_and_sources():
    fwd, rev = store().records_for_pair(AP, IB)
    assert rev == [] and len(fwd) == 1
    r = fwd[0]
    assert r.text == "Apixaban may increase the anticoagulant activities of Ibuprofen."
    assert r.source_id == f"TDC-DDI:{AP}>{IB}:5" and r.effect_category == "anticoagulant_activity_increased" and not r.symmetric
    assert {x.source_id.split(":")[0] for x in store().lookup(FL, WA)} == {"TDC-DDI", "TDC-multilabel"}


# ---- T-B7: summary ----
UNSAFE = re.compile(r"\bsafe\b|\bsafely\b|no risk|harmless|fine to take|no interaction\b(?!.*not proof)", re.I)
PATTERNS = [template_pattern(t) for t in APPROVED_TEMPLATES]


def _results(mix):
    return [VerdictResult(claim_id=f"c{i}", verdict=v, reason_code="x") for i, v in enumerate(mix)]


@pytest.mark.parametrize("flags", list(itertools.product([False, True], repeat=4)))
def test_t_b7_summary_never_says_safe(flags):
    findings = [PairFinding("Drug A", "Drug B", flags[0], flags[1]), PairFinding("Drug C", "Drug D", flags[2], flags[3])]
    verdicts = ["SUPPORTED", "CONTRADICTED", "UNVERIFIABLE"]
    mixes = [()] + [m for n in (1, 2, 3) for m in itertools.combinations_with_replacement(verdicts, n)]
    for mix in mixes:
        text = summarise(findings, _results(mix))
        for line in text.split("\n"):
            assert any(p.match(line) for p in PATTERNS), line
        assert not UNSAFE.search(text.replace(NONE_FOUND, ""))
        assert ("consult a pharmacist or doctor" in text) == any(flags)
        assert (NONE_FOUND in text) == (not any(flags))


def test_summary_with_no_pairs_and_pair_finding():
    assert summarise([]) == NONE_FOUND
    f = pair_finding(AP, IB, store(), None)
    assert (f.a_name, f.record_found, f.model_predicted) == ("Apixaban", True, False)
    f = pair_finding(SI, IB, store(), stub_source(), tau_high=0.0)
    assert (f.record_found, f.model_predicted) == (False, True)
    assert "model predicts" in summarise([f])


# ---- BC-2b guard: mechanism claims typed as bare interactions ----
MISTYPED = json.loads((ROOT / "tests" / "fixtures" / "llm" / "mistyped_claims.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("fx", MISTYPED, ids=[f["source"][-25:] for f in MISTYPED])
def test_mistyped_mechanism_claims_from_live_run_are_not_supported(fx):
    c = Claim(id="c4", text=fx["text"], precipitant_id=fx["precipitant_id"], victim_id=fx["victim_id"],
              claim_type="interaction_present")
    assert fx["verdict_before_guard"] == "SUPPORTED"  # what the live run returned
    for listed in (True, False):
        r = decide(c, [], [], None, TAU, CATEGORY_NAMES, listed=listed)
        assert (r.verdict, r.reason_code, r.tags) == ("UNVERIFIABLE", "ambiguous_claim", ["mechanism_unspecified"])


def test_mechanism_claim_with_category_is_retyped_as_effect():
    c = claim(IB, AP, "interaction_present", cat="bleeding_risk")
    c = c.model_copy(update={"text": "Ibuprofen and apixaban together increase bleeding risk"})
    r = run(c, gnn(LOW))
    assert (r.verdict, r.tags) == ("SUPPORTED", ["retyped_as_effect", "implied_by_record"])
    c2 = c.model_copy(update={"effect_category": None, "effect_label_id": 65})  # category from the label
    assert run(c2, gnn(LOW)).tags[0] == "retyped_as_effect"
    rev = claim(IB, AP, "interaction_present", cat="anticoagulant_activity_increased").model_copy(
        update={"text": "Ibuprofen increases the anticoagulant activity of apixaban"})
    assert run(rev, gnn(LOW)).verdict == "CONTRADICTED"  # reversed direction now caught


def test_bare_interaction_supported_says_nothing_about_mechanism():
    for p, v in ((SI, FL), (AP, IB)):
        r = run(claim(p, v, "interaction_present").model_copy(update={"text": "These two drugs interact."}), gnn(LOW))
        assert (r.verdict, r.tags, r.note) == ("SUPPORTED", ["listed_unspecified"], LISTED_NOTE)
    assert LISTED_NOTE == "Listed as interacting in DrugBank; no mechanism or direction verified."


@pytest.mark.parametrize("text,fires", [
    ("Esomeprazole impacts diazepam's metabolism", True), ("raises the serum levels of warfarin", True),
    ("may prolong the QT interval", True), ("increases the risk of bleeding", True),
    ("These drugs interact.", False), ("Avoid combining them.", False), ("They interact; talk to a doctor.", False),
])
def test_mechanism_cue(text, fires):
    assert bool(MECHANISM_CUE.search(text)) == fires
