"""T-B2 (subset): decomposer golden set (10 recorded outputs) and malformed JSON handling."""

import json
from pathlib import Path

import pytest

from src.interfaces.llm import LLMError, LLMOutputError, StubLLM
from src.verify.claims import RETRY_NOTE, Claim, decompose, decomposition_schema
from tests.unit.verify_helpers import CATEGORY_NAMES, IB, normaliser

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "llm" / "decomposer_golden.json"
CASES = json.loads(GOLDEN.read_text(encoding="utf-8"))
FIELDS = ["claim_type", "precipitant_id", "victim_id", "drug_status", "effect_category", "polarity"]


def test_golden_set_has_ten_recorded_outputs():
    assert len(CASES) == 10


@pytest.mark.parametrize("case", CASES, ids=[c["input"][:30] for c in CASES])
def test_golden_set(case):
    out = decompose(case["input"], StubLLM.from_file(GOLDEN), normaliser(), CATEGORY_NAMES)
    assert out.error is None
    got = [{f: getattr(c, f) for f in FIELDS} for c in out.claims]
    assert got == case["expected"]
    for c in out.claims:
        Claim.model_validate(c.model_dump())  # schema-valid
        assert c.id.startswith("c") and c.text


def _ok(text="x"):
    return json.dumps({"claims": [{"text": text, "precipitant": "ibuprofen", "victim": "apixaban",
                                   "claim_type": "interaction_present", "polarity": "affirmed"}]})


def test_malformed_json_retries_once_then_succeeds():
    llm = StubLLM({"q": ["{not json", _ok()]})
    out = decompose("q", llm, normaliser(), CATEGORY_NAMES)
    assert out.error is None and out.claims[0].precipitant_id == IB and llm.calls == 2


@pytest.mark.parametrize("bad", [
    "{not json",
    json.dumps({"claims": [{"text": "x", "claim_type": "made_up", "polarity": "affirmed"}]}),
    json.dumps({"claims": [{"text": "x", "claim_type": "effect", "effect_category": "liver_stuff",
                            "polarity": "affirmed"}]}),
    json.dumps({"no_claims": []}),
])
def test_invalid_output_twice_degrades_gracefully(bad):
    llm = StubLLM({"q": [bad, bad]})
    out = decompose("q", llm, normaliser(), CATEGORY_NAMES)
    assert out.claims == [] and out.error == "invalid_llm_output" and llm.calls == 2


def test_llm_failure_degrades_gracefully():
    class Down:
        def complete(self, *a, **k):
            raise LLMError("timeout")

    out = decompose("q", Down(), normaliser(), CATEGORY_NAMES)
    assert out.claims == [] and out.error == "llm_unavailable"


def test_unusable_output_is_retried_not_reported_as_an_outage():
    """A client that validates JSON itself (GroqClient) raises LLMOutputError, not LLMError.

    Regression: `decompose` caught it as an outage, so the production retry never happened and the
    user was told the answer service was down when it had in fact answered.
    """
    class BadThenGood:
        def __init__(self):
            self.prompts = []

        def complete(self, system, user, json_schema=None):
            self.prompts.append(system)
            if len(self.prompts) == 1:
                raise LLMOutputError("LLM returned invalid JSON")
            return _ok()

    llm = BadThenGood()
    out = decompose("q", llm, normaliser(), CATEGORY_NAMES)
    assert out.error is None and out.claims[0].precipitant_id == IB
    # the second attempt must differ, or a cache or temperature 0 replays the same bad answer
    assert len(llm.prompts) == 2 and llm.prompts[1] != llm.prompts[0]
    assert RETRY_NOTE in llm.prompts[1]


def test_unusable_output_twice_degrades_to_invalid_output():
    class AlwaysBad:
        calls = 0

        def complete(self, system, user, json_schema=None):
            type(self).calls += 1
            raise LLMOutputError("LLM returned invalid JSON")

    out = decompose("q", AlwaysBad(), normaliser(), CATEGORY_NAMES)
    assert out.claims == [] and out.error == "invalid_llm_output" and AlwaysBad.calls == 2


def test_schema_restricts_effect_category_to_the_list():
    schema = decomposition_schema(CATEGORY_NAMES)
    allowed = schema["properties"]["claims"]["items"]["properties"]["effect_category"]["enum"]
    assert allowed[:-1] == CATEGORY_NAMES and allowed[-1] is None


def _effect(label, cat="therapeutic_efficacy_decreased"):
    return json.dumps({"claims": [{"text": "x", "precipitant": "aspirin", "victim": "ibuprofen", "claim_type": "effect",
                                   "effect_category": cat, "effect_label_id": label, "polarity": "affirmed"}]})


def test_effect_label_id_kept_only_when_it_matches_the_category():
    from tests.unit.verify_helpers import CATEGORIES
    llm = StubLLM({"a": _effect(36), "b": _effect(5), "c": _effect(999), "d": _effect(None)})
    ids = [decompose(q, llm, normaliser(), CATEGORY_NAMES, CATEGORIES).claims[0].effect_label_id for q in "abcd"]
    assert ids == [36, None, None, None]  # 5 is anticoagulant (other category); 999 does not exist


def test_prompt_lists_the_86_label_templates():
    from tests.unit.verify_helpers import CATEGORIES

    class Capture:
        def complete(self, system, user, json_schema=None):
            self.system, self.schema = system, json_schema
            return _effect(51)
    cap = Capture()
    decompose("q", cap, normaliser(), CATEGORY_NAMES, CATEGORIES)
    assert "51 | therapeutic_efficacy_decreased | #Drug1 may decrease the analgesic activities of #Drug2." in cap.system
    assert len(cap.schema["properties"]["claims"]["items"]["properties"]["effect_label_id"]["enum"]) == 87


def test_brand_with_generic_in_brackets_resolves():
    from src.verify.claims import resolve_name
    from tests.unit.verify_helpers import AP, IB, normaliser
    n = normaliser()
    assert resolve_name(n, "Eliquis (apixaban)").drug_id == AP and resolve_name(n, "Advil (Ibuprofen)").drug_id == IB
    assert resolve_name(n, "Advil (apixaban)").status == "unrecognised"  # parts disagree: not resolved
    assert resolve_name(n, "Lithium (salt)").drug_id is None  # an ambiguous part is never resolved
    assert resolve_name(n, "Eliquis").drug_id == AP
