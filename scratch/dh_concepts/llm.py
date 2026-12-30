# ABOUTME: One structured-JSON judge call over OpenRouter at temperature 0: schema enforced by response_format and restated in the
# ABOUTME: system prompt, one retry on a malformed body, usage and cost counted. Copied from scratch/da_glm_style/llm.py and narrowed.
from __future__ import annotations

import collections
import json
import threading
import time

from dotenv import load_dotenv

load_dotenv()
_CLIENT: dict = {}


class Usage:
    def __init__(self):
        self.c = collections.Counter()
        self._lock = threading.Lock()

    def add(self, model: str, prompt_tokens: int, completion_tokens: int, cached: int, cost: float | None) -> None:
        from src.infra.endpoints.openrouter import provider_price
        price = provider_price(model) or {"in": 0, "out": 0}
        est = prompt_tokens * float(price["in"]) / 1e6 + completion_tokens * float(price["out"]) / 1e6
        with self._lock:
            self.c["calls"] += 1
            self.c["input"] += prompt_tokens
            self.c["cached_input"] += cached
            self.c["output"] += completion_tokens
            self.c["usd_x1e6"] += int(round(1e6 * (cost if cost is not None else est)))
            self.c["reported_cost_calls"] += int(cost is not None)

    def as_dict(self) -> dict:
        return {**dict(self.c), "usd": self.usd()}

    def usd(self) -> float:
        return self.c["usd_x1e6"] / 1e6


def json_call(system: str, user: str, schema: dict, model: str, usage: Usage, attempts: int = 2,
              temperature: float = 0.0, max_tokens: int = 4096) -> dict:
    """The model answers with ONE JSON object matching `schema`; a malformed body is retried once, then raised."""
    from src.data.synth.ours.stage_runtime import _parse_json
    from src.infra.endpoints.openrouter import EmptyCompletionError, OpenRouterClient, ProviderRejectionError
    client = _CLIENT.get("c") or _CLIENT.setdefault("c", OpenRouterClient())
    sys_msg = system + "\n\nReturn ONLY a JSON object matching this schema, nothing else:\n" + json.dumps(schema)
    last = ""
    for attempt in range(1, attempts + 1):
        try:
            res = client.chat(model, [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}],
                              temperature=temperature, max_tokens=max_tokens,
                              response_format={"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": schema}})
        except ProviderRejectionError as exc:
            raise RuntimeError(f"refused by the provider: {str(exc)[:160]}")
        except EmptyCompletionError as exc:
            last = f"empty completion: {str(exc)[:160]}"
            time.sleep(5 * attempt)
            continue
        usage.add(model, res.prompt_tokens, res.completion_tokens, getattr(res, "cached_tokens", 0) or 0, res.cost)
        try:
            d = _parse_json(res.content)
        except Exception as exc:  # noqa: BLE001 - a malformed body is retried once, then reported
            last = f"parse: {type(exc).__name__}: {str(exc)[:80]} | finish={res.finish_reason} | content[:120]={res.content[:120]!r}"
            continue
        missing = [k for k in schema.get("required", []) if not isinstance(d, dict) or k not in d]
        if missing or not isinstance(d.get("verdict"), bool):
            last = f"missing required keys {missing} or non-boolean verdict: {str(d)[:120]}"
            continue
        return d
    raise RuntimeError(f"no valid structured output after {attempts} attempts: {last}")
