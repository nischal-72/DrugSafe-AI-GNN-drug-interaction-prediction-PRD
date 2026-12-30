"""Provider-agnostic LLM interface (PRD section 6) with a replay stub and a Groq client.

Prompts, responses and keys are never logged; only status codes, attempt counts and cache hits.
"""

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Protocol, Sequence, Union

import requests

logger = logging.getLogger(__name__)
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# Anchored at the repository root, so the key and the cache are found from any working directory.
ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT / ".env"
CACHE_DIR = ROOT / "data" / "cache" / "llm"


class LLMError(RuntimeError):
    """The LLM call failed (missing config, HTTP error after retries, timeout, invalid output)."""


class LLMOutputError(LLMError):
    """The service answered, but the answer is unusable (e.g. not JSON in JSON mode).

    Separate from a transport or config failure so a caller can retry the prompt instead of
    reporting the service as unavailable. Catch it before LLMError, which is its base class.
    """


def load_env(path: Union[str, Path] = ENV_PATH) -> list:
    """Copy KEY=VALUE lines of a .env file into os.environ (existing variables win).

    Returns the names it set; never logs or returns values. python-dotenv is not installed.
    """
    p = Path(path)
    if not p.is_file():
        return []
    names = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v
            names.append(k)
    return names


class LLMClient(Protocol):
    def complete(self, system: str, user: str, json_schema: Optional[dict] = None) -> str: ...


def _key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


class StubLLM:
    """Replays recorded outputs keyed by the user message (tests/fixtures); unknown input -> LLMError."""

    def __init__(self, responses: Dict[str, Union[str, list]]):
        # A list value replays its items in order (e.g. malformed JSON, then a valid retry).
        self.responses = {k: list(v) if isinstance(v, list) else [v] for k, v in responses.items()}
        self.calls = 0

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "StubLLM":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({c["input"]: c["llm_output"] for c in data})

    def complete(self, system: str, user: str, json_schema: Optional[dict] = None) -> str:
        self.calls += 1
        queue = self.responses.get(user)
        if not queue:
            raise LLMError("StubLLM has no recorded output for this input")
        return queue.pop(0) if len(queue) > 1 else queue[0]


class GroqClient:
    """Groq OpenAI-compatible chat completions; temperature 0, retries, on-disk cache.

    Model fallback: GROQ_MODEL first, then GROQ_FALLBACK_MODELS (comma-separated). On 429/5xx/timeout
    the next model is tried at once; the client sleeps (Retry-After or backoff) only after every model
    in a round failed. Answers are cached per model; a cached answer from any listed model is reused.
    last_model / model_calls record which model answered (names only, never content).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cache_dir: Union[str, Path, None] = CACHE_DIR,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff: float = 1.0,
        session: Optional[requests.Session] = None,
        sleep: Callable[[float], None] = time.sleep,
        fallback_models: Optional[Sequence[str]] = None,
    ):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self.model = model or os.environ.get("GROQ_MODEL")
        if not self.api_key or not self.model:
            raise LLMError("Set GROQ_API_KEY and GROQ_MODEL in the environment to use GroqClient.")
        if fallback_models is None:
            fallback_models = os.environ.get("GROQ_FALLBACK_MODELS", "").split(",")
        self.models = list(dict.fromkeys([self.model, *(m.strip() for m in fallback_models if m.strip())]))
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout, self.max_retries, self.backoff = timeout, max_retries, backoff
        self.session = session or requests.Session()
        self.sleep = sleep
        self.network_calls = self.cache_hits = 0  # counters only; nothing about content is kept
        self.network_seconds = 0.0
        self.last_model: Optional[str] = None
        self.model_calls: Dict[str, int] = {m: 0 for m in self.models}  # answers per model (network + cache)

    def _cache_file(self, model: str, system: str, user: str) -> Optional[Path]:
        return self.cache_dir / f"{_key(model, system, user)}.json" if self.cache_dir is not None else None

    def complete(self, system: str, user: str, json_schema: Optional[dict] = None) -> str:
        if json_schema is not None:  # JSON mode needs the word JSON in the prompt; give the schema too
            system = f"{system}\n\nRespond with a single JSON object matching this JSON schema:\n{json.dumps(json_schema)}"
        for m in self.models:
            f = self._cache_file(m, system, user)
            if f is not None and f.is_file():
                logger.info("LLM cache hit")
                self.cache_hits += 1
                self.last_model = m
                self.model_calls[m] += 1
                return json.loads(f.read_text(encoding="utf-8"))["content"]

        body = {
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if json_schema is not None:
            body["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        try:
            content, model = self._post(body)
        finally:
            self.network_calls += 1
            self.network_seconds += time.perf_counter() - t0
        if json_schema is not None:
            try:
                json.loads(content)
            except json.JSONDecodeError as e:
                # The service answered; the answer is just unusable. Not cached, so a retry can differ.
                raise LLMOutputError("LLM returned invalid JSON") from e
        self.last_model = model
        self.model_calls[model] += 1
        f = self._cache_file(model, system, user)
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"content": content}), encoding="utf-8")
        return content

    def _post(self, body: dict) -> tuple:
        """One round = each model once; returns (content, model). Sleeps only between rounds."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        rejected: Dict[str, int] = {}  # model -> 400/422 (e.g. Groq json_validate_failed): skip it for this call
        for attempt in range(self.max_retries + 1):
            waits, err = [], None
            for model in (m for m in self.models if m not in rejected):
                try:
                    r = self.session.post(GROQ_URL, json={"model": model, **body}, headers=headers,
                                          timeout=self.timeout)
                except (requests.Timeout, requests.ConnectionError) as e:
                    logger.warning("LLM request failed (%s) on %s, attempt %d", type(e).__name__, model, attempt + 1)
                    waits.append(self.backoff * 2 ** attempt)
                    err = LLMError(f"LLM request failed after {attempt + 1} attempts: {type(e).__name__}")
                    continue
                if r.status_code == 200:
                    try:
                        return r.json()["choices"][0]["message"]["content"], model
                    except (ValueError, KeyError, IndexError) as e:
                        raise LLMError("Unexpected LLM response shape") from e
                if r.status_code == 429 or r.status_code >= 500:
                    logger.warning("LLM HTTP %d on %s, attempt %d", r.status_code, model, attempt + 1)
                    try:
                        waits.append(float(r.headers.get("Retry-After")))
                    except (TypeError, ValueError):
                        waits.append(self.backoff * 2 ** attempt)
                    err = LLMError(f"LLM HTTP {r.status_code} after {attempt + 1} attempts")
                    continue
                if r.status_code in (400, 422) and len(self.models) > 1:
                    logger.warning("LLM HTTP %d on %s; trying the next model", r.status_code, model)
                    rejected[model] = r.status_code
                    continue
                raise LLMError(f"LLM HTTP {r.status_code}")  # other 4xx (auth, not found): not retryable
            if len(rejected) == len(self.models):
                raise LLMError(f"LLM HTTP {rejected[self.models[-1]]} from every model")
            if attempt < self.max_retries:
                self.sleep(min(waits))  # the soonest any model is expected back
        raise err
