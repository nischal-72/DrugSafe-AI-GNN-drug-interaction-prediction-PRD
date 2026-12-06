"""T-B2 (subset): decomposer golden set (10 recorded outputs) and malformed JSON handling."""

import json
from pathlib import Path

import pytest

from src.interfaces.llm import LLMError, StubLLM
from src.verify.claims import Claim, decompose, decomposition_schema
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


def test_schema_restricts_effect_category_to_the_list():
    schema = decomposition_schema(CATEGORY_NAMES)
    allowed = schema["properties"]["claims"]["items"]["properties"]["effect_category"]["enum"]
    assert allowed[:-1] == CATEGORY_NAMES and allowed[-1] is None
