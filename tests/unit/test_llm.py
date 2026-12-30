"""LLM client tests with mocked HTTP (no network)."""

import json
import os

import pytest
import requests

from src.interfaces.llm import GroqClient, LLMError, LLMOutputError, StubLLM, load_env


class FakeResponse:
    def __init__(self, status=200, content=None, headers=None, body=None):
        self.status_code, self.headers = status, headers or {}
        self._body = body if body is not None else {"choices": [{"message": {"content": content}}]}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append(json)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def client(session, tmp_path, **kw):
    sleeps = []
    kw.setdefault("fallback_models", [])  # independent of a local GROQ_FALLBACK_MODELS
    c = GroqClient(api_key="test-key", model="test-model", cache_dir=tmp_path / "llm",
                   session=session, sleep=sleeps.append, **kw)
    return c, sleeps


def test_missing_env_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY and GROQ_MODEL"):
        GroqClient()


def test_env_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GROQ_MODEL", "m")
    assert GroqClient(cache_dir=None).model == "m"


def test_success_json_mode_and_request_shape(tmp_path):
    s = FakeSession(FakeResponse(content='{"claims": []}'))
    c, _ = client(s, tmp_path)
    assert json.loads(c.complete("sys", "user", json_schema={"type": "object"})) == {"claims": []}
    body = s.calls[0]
    assert body["temperature"] == 0 and body["model"] == "test-model"
    assert body["response_format"] == {"type": "json_object"}
    assert "JSON schema" in body["messages"][0]["content"]


def test_plain_text_mode_has_no_response_format(tmp_path):
    s = FakeSession(FakeResponse(content="hello"))
    c, _ = client(s, tmp_path)
    assert c.complete("sys", "user") == "hello" and "response_format" not in s.calls[0]


def test_invalid_json_raises_and_is_not_cached(tmp_path):
    s = FakeSession(FakeResponse(content="not json"), FakeResponse(content='{"ok": 1}'))
    c, _ = client(s, tmp_path)
    with pytest.raises(LLMError, match="invalid JSON"):
        c.complete("sys", "user", json_schema={})
    assert c.complete("sys", "user", json_schema={}) == '{"ok": 1}'
    assert len(s.calls) == 2


def test_429_then_success_honours_retry_after(tmp_path):
    s = FakeSession(FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse(503),
                    FakeResponse(content="ok"))
    c, sleeps = client(s, tmp_path, backoff=0.5)
    assert c.complete("s", "u") == "ok"
    assert sleeps == [7.0, 1.0]  # Retry-After, then exponential backoff 0.5 * 2**1


def test_retries_are_bounded(tmp_path):
    s = FakeSession(*[FakeResponse(500) for _ in range(3)])
    c, sleeps = client(s, tmp_path, max_retries=2)
    with pytest.raises(LLMError, match="500 after 3 attempts"):
        c.complete("s", "u")
    assert len(s.calls) == 3 and len(sleeps) == 2


def test_timeout_retries_then_fails(tmp_path):
    s = FakeSession(requests.Timeout(), requests.Timeout())
    c, _ = client(s, tmp_path, max_retries=1)
    with pytest.raises(LLMError, match="Timeout"):
        c.complete("s", "u")


def test_non_retryable_4xx_and_bad_shape(tmp_path):
    c, _ = client(FakeSession(FakeResponse(401)), tmp_path)
    with pytest.raises(LLMError, match="401"):
        c.complete("s", "u")
    c, _ = client(FakeSession(FakeResponse(body={"unexpected": True})), tmp_path)
    with pytest.raises(LLMError, match="shape"):
        c.complete("s", "u2")


def test_fallback_switches_model_on_429_without_sleeping(tmp_path):
    s = FakeSession(FakeResponse(429, headers={"Retry-After": "30"}), FakeResponse(content="from b"))
    c, sleeps = client(s, tmp_path, fallback_models=["model-b", "test-model", " "])
    assert c.models == ["test-model", "model-b"]  # primary first, no duplicates or blanks
    assert c.complete("s", "u") == "from b" and sleeps == []
    assert [b["model"] for b in s.calls] == ["test-model", "model-b"]
    assert (c.last_model, c.model_calls) == ("model-b", {"test-model": 0, "model-b": 1})
    c2, _ = client(FakeSession(), tmp_path, fallback_models=["model-b"])  # cached under model-b: no HTTP
    assert c2.complete("s", "u") == "from b" and c2.last_model == "model-b"


def test_fallback_sleeps_only_when_every_model_is_limited(tmp_path):
    s = FakeSession(FakeResponse(429, headers={"Retry-After": "9"}), FakeResponse(429, headers={"Retry-After": "4"}),
                    FakeResponse(429), FakeResponse(content="ok"))
    c, sleeps = client(s, tmp_path, fallback_models=["model-b"])
    assert c.complete("s", "u") == "ok" and sleeps == [4.0]  # the soonest Retry-After
    assert [b["model"] for b in s.calls] == ["test-model", "model-b", "test-model", "model-b"]
    s = FakeSession(*[FakeResponse(429) for _ in range(4)])
    c, sleeps = client(s, tmp_path, max_retries=1, fallback_models=["model-b"])
    with pytest.raises(LLMError, match="429 after 2 attempts"):
        c.complete("s", "u2")
    assert len(s.calls) == 4 and len(sleeps) == 1


def test_fallback_models_from_env(monkeypatch):
    monkeypatch.setenv("GROQ_FALLBACK_MODELS", "b, c")
    assert GroqClient(api_key="k", model="a", cache_dir=None).models == ["a", "b", "c"]


def test_cache_hit_makes_no_http_call(tmp_path):
    s = FakeSession(FakeResponse(content="cached answer"))
    c, _ = client(s, tmp_path)
    assert c.complete("s", "u") == "cached answer"
    c2, _ = client(FakeSession(), tmp_path)  # no outcomes: any HTTP call would fail
    assert c2.complete("s", "u") == "cached answer"
    assert list((tmp_path / "llm").glob("*.json"))
    assert "test-key" not in next((tmp_path / "llm").glob("*.json")).read_text()


def test_stub_llm_replays_and_rejects_unknown(tmp_path):
    stub = StubLLM({"q": ["bad", "good"], "r": "only"})
    assert [stub.complete("", "q"), stub.complete("", "q"), stub.complete("", "q")] == ["bad", "good", "good"]
    assert stub.complete("", "r") == "only"
    with pytest.raises(LLMError):
        stub.complete("", "unknown")
    f = tmp_path / "rec.json"
    f.write_text(json.dumps([{"input": "a", "llm_output": "{}"}]))
    assert StubLLM.from_file(f).complete("", "a") == "{}"


def test_load_env_sets_missing_variables_only(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nDS_TEST_A=one\nDS_TEST_B=\"two\"\nDS_TEST_EMPTY=\nnot a line\n", encoding="utf-8")
    monkeypatch.delenv("DS_TEST_A", raising=False)
    monkeypatch.delenv("DS_TEST_EMPTY", raising=False)
    monkeypatch.setenv("DS_TEST_B", "kept")
    try:
        assert load_env(env) == ["DS_TEST_A", "DS_TEST_EMPTY"]
        assert (os.environ["DS_TEST_A"], os.environ["DS_TEST_B"], os.environ["DS_TEST_EMPTY"]) == ("one", "kept", "")
    finally:
        os.environ.pop("DS_TEST_A", None)
        os.environ.pop("DS_TEST_EMPTY", None)
    assert load_env(tmp_path / "missing.env") == []


def test_400_moves_to_the_next_model_and_fails_only_when_all_reject(tmp_path):
    s = FakeSession(FakeResponse(400), FakeResponse(content='{"ok": 1}'))
    c, sleeps = client(s, tmp_path, fallback_models=["model-b"])
    assert c.complete("s", "u", json_schema={}) == '{"ok": 1}' and c.last_model == "model-b" and sleeps == []
    s = FakeSession(FakeResponse(429), FakeResponse(422), FakeResponse(400))  # a then b in round 1, a again in 2
    c, sleeps = client(s, tmp_path, fallback_models=["model-b"])
    with pytest.raises(LLMError, match="every model"):
        c.complete("s", "u2")
    assert [b["model"] for b in s.calls] == ["test-model", "model-b", "test-model"] and len(sleeps) == 1
    c, _ = client(FakeSession(FakeResponse(400)), tmp_path)  # a single model: 400 is final, as before
    with pytest.raises(LLMError, match="LLM HTTP 400$"):
        c.complete("s", "u3")


def test_unparseable_json_is_an_output_error_not_an_outage(tmp_path):
    """A service that answers with non-JSON in JSON mode is not 'unavailable': callers may retry.

    Regression: this raised a bare LLMError, so `decompose` reported `llm_unavailable` and never
    took its retry. The bad answer must also stay out of the cache, or the retry replays it.
    """
    s = FakeSession(FakeResponse(content="here you go: {not json"))
    c, _ = client(s, tmp_path)
    with pytest.raises(LLMOutputError, match="invalid JSON"):
        c.complete("s", "u", json_schema={})
    assert issubclass(LLMOutputError, LLMError)  # old `except LLMError` callers still catch it
    assert list((tmp_path / "llm").glob("*.json")) == []  # never cached


def test_a_differing_prompt_is_not_served_the_cached_answer(tmp_path):
    """The cache key covers the system prompt, so a corrected retry prompt reaches the service."""
    s = FakeSession(FakeResponse(content='{"a": 1}'), FakeResponse(content='{"a": 2}'))
    c, _ = client(s, tmp_path)
    assert c.complete("sys", "u", json_schema={}) == '{"a": 1}'
    assert c.complete("sys", "u", json_schema={}) == '{"a": 1}' and c.cache_hits == 1
    assert c.complete("sys + correction", "u", json_schema={}) == '{"a": 2}'
    assert c.network_calls == 2
