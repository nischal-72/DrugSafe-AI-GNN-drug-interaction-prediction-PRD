"""One real Groq call in JSON mode: prints the model, latency and whether the JSON parsed. Never the key."""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.llm import GroqClient, LLMError, load_env  # noqa: E402


def main() -> int:
    load_env(Path(__file__).resolve().parents[1] / ".env")
    if not os.environ.get("GROQ_MODEL"):
        print("ERROR: GROQ_MODEL is empty. Set it in .env to a model id from the Groq console.")
        return 1
    if not os.environ.get("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY is empty.")
        return 1
    client = GroqClient(cache_dir=None, max_retries=1)  # no cache: this must be a real call
    t0 = time.perf_counter()
    try:
        out = client.complete("You are a test endpoint.", 'Return {"ok": true} as JSON.', json_schema={
            "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})
    except LLMError as e:
        print(f"model: {client.model}\nERROR after {time.perf_counter() - t0:.2f} s: {e}")
        return 1
    latency = time.perf_counter() - t0
    try:
        parsed = json.loads(out)
        ok = True
    except json.JSONDecodeError:
        parsed, ok = None, False
    print(f"model: {client.model}\nlatency: {latency:.2f} s\njson parsed: {ok}\nresponse: {parsed}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
