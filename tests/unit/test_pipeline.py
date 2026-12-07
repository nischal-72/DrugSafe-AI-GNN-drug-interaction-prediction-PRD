"""src/verify/pipeline.check with StubLLM / StubPredictor (offline)."""

import json

import requests

from src.interfaces.llm import GroqClient, LLMError, StubLLM
from src.interfaces.predictor import StubPredictor
from src.verify.evidence import GNNEvidenceSource
from src.verify.pipeline import Resources, check
from src.verify.verdict import NONE_FOUND
from tests.unit.verify_helpers import AP, CATEGORIES, IB, NAME_OF, SMILES, WA, normaliser, store

Q = "Can I take Advil with Eliquis?"
ANSWER = "Apixaban may increase the anticoagulant effect of ibuprofen, so bleeding risk rises."
DECOMP = json.dumps({"claims": [
    {"text": "Apixaban may increase the anticoagulant effect of ibuprofen", "precipitant": "apixaban",
     "victim": "ibuprofen", "claim_type": "effect", "effect_category": "anticoagulant_activity_increased",
     "effect_label_id": 5, "polarity": "affirmed"},
    {"text": "bleeding risk rises", "precipitant": "ibuprofen", "victim": "apixaban", "claim_type": "effect",
     "effect_category": "bleeding_risk", "effect_label_id": 65, "polarity": "affirmed"}]})


class Capture(StubLLM):
    def complete(self, system, user, json_schema=None):
        self.systems = getattr(self, "systems", []) + [system]
        return super().complete(system, user, json_schema)


def res(llm):
    gnn = GNNEvidenceSource(StubPredictor(), SMILES, CATEGORIES, NAME_OF)
    return Resources(normaliser(), store(), CATEGORIES, gnn, llm, 0.5)


def test_check_end_to_end():
    llm = StubLLM({Q: ANSWER, ANSWER: DECOMP})
    r = check(Q, resources=res(llm))
    assert (r.status, r.error, r.claims_checked, r.answer) == ("ok", None, True, ANSWER)
    assert [d.drug_id for d in r.drugs] == [IB, AP] and r.pairs == [[IB, AP]]
    assert [(v.verdict, v.tags) for v in r.verdicts] == [("SUPPORTED", []), ("SUPPORTED", ["implied_by_record"])]
    assert "Caution" in r.summary and "2 supported" in r.summary and llm.calls == 2


def test_ground_answer_puts_record_text_in_the_prompt_only_when_asked():
    for ground, present in ((True, True), (False, False)):
        llm = Capture({Q: ANSWER, ANSWER: DECOMP})
        check(Q, ground_answer=ground, resources=res(llm))
        assert ("Apixaban may increase the anticoagulant activities of Ibuprofen." in llm.systems[0]) == present


def test_fuzzy_or_ambiguous_names_stop_before_the_llm():
    llm = StubLLM({})
    r = check("Is ibuprofin ok with warfarin?", resources=res(llm))
    assert r.status == "needs_confirmation" and llm.calls == 0 and r.answer is None
    m = [d for d in r.drugs if d.status != "resolved"][0]
    assert (m.text, m.status, m.candidates) == ("ibuprofin", "needs_confirmation", [f"Ibuprofen ({IB})"])
    r = check("lithium with Advil", resources=res(llm))
    assert r.status == "needs_confirmation" and r.drugs[0].status == "ambiguous" and len(r.drugs[0].candidates) == 2


def test_fewer_than_two_drugs():
    r = check("Is Advil with zorbaxolin a problem?", resources=res(StubLLM({})))
    assert (r.status, r.error, r.verdicts) == ("error", "fewer_than_two_drugs", [])


def test_cap_five_drugs_ten_pairs():
    q = "ibuprofen apixaban warfarin aspirin fluconazole simvastatin"
    r = check(q, resources=res(StubLLM({})))  # LLM has no answer -> evidence only
    assert len(r.pairs) == 10 and WA in {x for p in r.pairs for x in p}
    assert any("first 5" in n for n in r.notes)


def test_llm_timeout_degrades_to_evidence_only():
    class Timeouts:
        def post(self, *a, **k):
            raise requests.Timeout()
    groq = GroqClient(api_key="test", model="test", cache_dir=None, max_retries=1, session=Timeouts(),
                      sleep=lambda s: None)
    r = check(Q, resources=res(groq))
    assert (r.status, r.error, r.answer, r.claims_checked, r.verdicts) == ("ok", "llm_unavailable", None, False, [])
    assert r.summary.startswith("Caution:") and "Claims checked" not in r.summary


def test_invalid_decomposition_keeps_answer_unverified():
    llm = StubLLM({Q: ANSWER, ANSWER: ["{bad", "{still bad"]})
    r = check(Q, resources=res(llm))
    assert (r.answer, r.error, r.claims_checked, r.verdicts) == (ANSWER, "invalid_llm_output", False, [])
    assert any("unverified" in n for n in r.notes)


def test_decomposer_failure_after_answer_is_not_shown_as_checked():
    class AnswerThenFail:
        calls = 0

        def complete(self, system, user, json_schema=None):
            self.calls += 1
            if json_schema is None:
                return ANSWER
            raise LLMError("LLM HTTP 503 after 4 attempts")
    r = check(Q, resources=res(AnswerThenFail()))
    assert (r.answer, r.error, r.claims_checked) == (ANSWER, "llm_unavailable", False)


def test_no_record_pair_summary_never_says_safe():
    q, a = "simvastatin and apixaban?", "They are commonly used together."
    llm = StubLLM({q: a, a: json.dumps({"claims": []})})
    r = check(q, resources=res(llm))
    assert r.error == "no_claims" and not r.claims_checked
    assert r.summary in (NONE_FOUND,) or r.summary.startswith("Caution")
    assert "safe" not in r.summary.replace(NONE_FOUND, "").lower()


def test_run_queries_writes_scoring_and_blind_rows():
    import pandas as pd

    from scripts.run_queries import BLIND_COLS, run
    queries = pd.DataFrame({"query_id": ["q001", "q002"], "query_type": ["brand", "misspelling"],
                            "question": [Q, "Is ibuprofin ok with warfarin?"]})
    scoring, blind = run(queries, res(StubLLM({Q: ANSWER, ANSWER: DECOMP})))
    assert list(scoring.claim_id) == ["c1", "c2", ""] and list(scoring.status) == ["ok", "ok", "needs_confirmation"]
    assert list(scoring.verdict.iloc[:2]) == ["SUPPORTED", "SUPPORTED"] and scoring.raw_answer.iloc[0] == ANSWER
    assert list(blind.columns) == BLIND_COLS and len(blind) == 2


def test_scoring_rows_carry_the_listed_note():
    from scripts.run_queries import rows_for
    from src.verify.verdict import LISTED_NOTE
    q = "simvastatin with fluconazole?"
    a = "They interact."
    dec = json.dumps({"claims": [{"text": "They interact.", "precipitant": "simvastatin", "victim": "fluconazole",
                                  "claim_type": "interaction_present", "polarity": "affirmed"}]})
    r = check(q, resources=res(StubLLM({q: a, a: dec})))
    assert rows_for("q1", "forum", r)[0]["note"] == LISTED_NOTE
