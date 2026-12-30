"""src/app/api.py with TestClient, StubLLM and StubPredictor (offline; no data/, no checkpoints, no network)."""

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.app.api import DISCLAIMER, STATIC, create_app
from src.interfaces.llm import StubLLM
from src.interfaces.predictor import StubPredictor
from src.verify.evidence import GNNEvidenceSource
from src.verify.pipeline import Resources
from tests.unit.test_pipeline import ANSWER, DECOMP, Q
from tests.unit.verify_helpers import AP, CATEGORIES, IB, NAME_OF, SMILES, WA, normaliser, store

XSS = '<img src=x onerror="alert(1)"> & <script>alert(2)</script>'


def make(llm=None, rate_limit=100, factory=None, **kw):
    llm = llm if llm is not None else StubLLM({Q: ANSWER, ANSWER: DECOMP})
    res = Resources(normaliser(), store(), CATEGORIES, GNNEvidenceSource(StubPredictor(), SMILES, CATEGORIES, NAME_OF),
                    llm, 0.5)
    app = create_app(factory or (lambda: res), rate_limit=rate_limit, env_path=None)
    return TestClient(app, **kw)


def test_health_does_not_load_resources():
    r = make().get("/api/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "predictor": "demo", "resources_loaded": False,
                                                 "disclaimer": DISCLAIMER}


def test_valid_query():
    r = make().post("/api/check", json={"question": Q})
    d = r.json()
    assert r.status_code == 200 and d["status"] == "ok" and d["claims_checked"] and d["answer_source"] == "generated"
    assert [(c["verdict"], c["tag_labels"]) for c in d["claims"]] == [("SUPPORTED", []),
                                                                     ("SUPPORTED", ["implied by record"])]
    assert d["claims"][0]["evidence"][0]["source"] == "record" and d["claims"][0]["evidence"][0]["ref"]
    assert [x["drugbank_id"] for x in d["drugs"]] == [IB, AP] and d["summary"]["level"] == "caution"
    g = d["gnn"]
    assert len(g) == 1 and [o["drug1"] for o in g[0]["orders"]] == ["Ibuprofen", "Apixaban"]
    assert all(len(o["top_k"]) == 3 and 0 < o["confidence"] <= 1 for o in g[0]["orders"])
    assert "model prediction" in g[0]["label"].lower() and "safe" not in d["summary"]["message"].lower()


@pytest.mark.parametrize("q", ["", "   "])
def test_empty_query(q):
    r = make().post("/api/check", json={"question": q})
    assert r.status_code == 422 and r.json()["error"] == "invalid_request"


@pytest.mark.parametrize("q", ["Is Advil OK for a headache?", "Can I take Advil with ibuprofen?"])
def test_one_drug_and_the_same_drug_twice(q):
    d = make().post("/api/check", json={"question": q}).json()
    assert (d["status"], d["error"], d["claims"]) == ("error", "fewer_than_two_drugs", [])
    assert len(d["drugs"]) == 1 and d["drugs"][0]["drugbank_id"] == IB


def test_more_than_five_drugs_checks_the_first_five():
    q = "ibuprofen apixaban warfarin aspirin fluconazole simvastatin"
    d = make(llm=StubLLM({})).post("/api/check", json={"question": q}).json()
    assert len(d["drugs"]) == 6 and any("first 5" in n for n in d["notes"]) and len(d["gnn"]) == 10
    assert d["error"] == "llm_unavailable" and d["summary"]["message"].startswith("Caution")


def test_xss_is_escaped_in_json_and_page_uses_text_content():
    c = make(llm=StubLLM({XSS: DECOMP}))
    r = c.post("/api/check", json={"question": Q, "answer_text": XSS})
    assert "<img" not in r.text and "<script" not in r.text and "\\u003cimg" in r.text
    assert r.json()["answer_text"] == XSS  # same string once parsed
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js and "outerHTML" not in js and "insertAdjacentHTML" not in js
    assert "textContent" in js
    assert "Content-Security-Policy" in r.headers and r.headers["X-Content-Type-Options"] == "nosniff"


def test_disclaimer_in_every_response():
    c = make(rate_limit=4)
    responses = [c.get("/api/health"), c.post("/api/check", json={"question": Q}), c.post("/api/check", json={}),
                 c.post("/api/predict", json={"drug_a": "Advil", "drug_b": "Eliquis"}),
                 c.post("/api/predict", json={"drug_a": "Advil", "drug_b": "Advil"}), c.get("/api/nothing"),
                 c.post("/api/check", json={"question": Q})]  # the 5th POST is over the limit of 4
    assert [r.status_code for r in responses] == [200, 200, 422, 200, 400, 404, 429]
    assert all(r.json()["disclaimer"] == DISCLAIMER for r in responses)


def test_query_and_answer_text_never_logged(caplog):
    secret_q = "Can I take Advil with Eliquis? zqxsecretquestion"
    secret_a = "Zqxsecretanswer apixaban raises ibuprofen."
    with caplog.at_level(logging.DEBUG):
        r = make(llm=StubLLM({secret_a: DECOMP})).post("/api/check", json={"question": secret_q, "answer_text": secret_a})
    assert r.status_code == 200 and "check status=ok" in caplog.text
    assert "zqxsecret" not in caplog.text.lower()


def test_rate_limit_returns_429():
    c = make(rate_limit=2)
    codes = [c.post("/api/check", json={"question": "Is Advil OK?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429] and c.get("/api/health").status_code == 200  # health is not limited


def test_needs_confirmation_then_drug_overrides():
    c = make(llm=StubLLM({ANSWER: DECOMP}))
    q = "Is ibuprofin ok with warfarin?"
    d = c.post("/api/check", json={"question": q, "answer_text": ANSWER}).json()
    assert d["status"] == "needs_confirmation" and d["claims"] == [] and d["answer_text"] is None
    m = [x for x in d["drugs"] if x["status"] != "resolved"][0]
    assert m["input"] == "ibuprofin" and m["candidates"] == [{"drugbank_id": IB, "name": "Ibuprofen"}]
    d = c.post("/api/check", json={"question": q, "answer_text": ANSWER, "drug_overrides": {"ibuprofin": IB}}).json()
    assert d["status"] == "ok" and [x["drugbank_id"] for x in d["drugs"]] == [IB, WA] and d["claims"]
    r = c.post("/api/check", json={"question": q, "drug_overrides": {"ibuprofin": "DB99999"}})
    assert r.status_code == 400 and r.json()["error"] == "unknown_drug_id"


def test_answer_text_bypasses_generation():
    llm = StubLLM({ANSWER: DECOMP})  # no recorded answer for Q: generating one would fail
    d = make(llm=llm).post("/api/check", json={"question": Q, "answer_text": ANSWER}).json()
    assert d["answer_source"] == "pasted" and d["answer_text"] == ANSWER and d["claims_checked"] and llm.calls == 1


def test_predict_by_name_or_id():
    c = make()
    d = c.post("/api/predict", json={"drug_a": "Advil", "drug_b": AP}).json()
    assert d["gnn"]["pair"] == [IB, AP] and len(d["gnn"]["orders"]) == 2
    r = c.post("/api/predict", json={"drug_a": "ibuprofin", "drug_b": "Eliquis"})
    assert r.status_code == 400 and r.json()["candidates"] == [{"drugbank_id": IB, "name": "Ibuprofen"}]


def test_request_size_limit_and_errors_without_stack_traces():
    c = make()
    r = c.post("/api/check", content=json.dumps({"question": "x" * 20000}), headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["error"] == "request_too_large"

    def broken():
        raise RuntimeError("secret internal detail")
    r = make(factory=broken, raise_server_exceptions=False).post("/api/check", json={"question": Q})
    assert r.status_code == 500 and r.json()["error"] == "internal_error"
    assert "Traceback" not in r.text and "secret internal detail" not in r.text


def test_static_page_serves_required_elements():
    c = make()
    r = c.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    html = r.text
    for el_id in ("question", "examples", "paste-toggle", "answer-text", "confirm", "results", "summary", "claims",
                  "raw-toggle", "raw-view", "gnn", "disclaimer", "status"):
        assert f'id="{el_id}"' in html, el_id
    assert html.count('class="example"') == 6 and "not medical advice" in html.lower()
    assert "<script>" not in html and "style=" not in html  # no inline code (CSP)
    for f in ("app.js", "styles.css"):
        assert c.get(f"/static/{f}").status_code == 200
    assert Path(STATIC / "index.html").is_file()


def test_static_page_explains_the_verdicts_and_tallies_them():
    """The landing view teaches the three verdicts, and results carry a tally with a table view."""
    html = make().get("/").text
    for el_id in ("explainer", "tally", "tally-legend", "tally-table", "skeleton"):
        assert f'id="{el_id}"' in html, el_id
    for word in ("Supported", "Contradicted", "Unverifiable"):
        assert word in html, word
    # abstention is the point of the system: say so before the user meets it
    assert "abstains" in html and "Table view" in html


def test_page_never_offers_a_safe_signal():
    """Safety invariant in the UI: no green all-clear, and SUPPORTED is not a safety claim."""
    html = make().get("/").text.lower()
    css = make().get("/static/styles.css").text.lower()
    for phrase in ("is safe", "no interaction found", "all clear", "safe to take"):
        assert phrase not in html.replace("combination is safe", ""), phrase
    assert "does <em>not</em> mean the combination is safe" in make().get("/").text
    # SUPPORTED is drawn in the status green, so the words that stop it reading as "safe to
    # take" must be on the page and must NOT live only in #explainer, which hides on the first
    # result. The disclaimer and the footer are always visible, so the green is never alone.
    assert "#0aac23" in css, "the supported verdict is drawn in the status green"
    page = make().get("/").text
    always_on = page.split('id="results"')[0].split('id="explainer"')[0]
    assert "the absence of a warning never means a combination is safe" in always_on
    assert "A missing warning is not proof of safety." in page
