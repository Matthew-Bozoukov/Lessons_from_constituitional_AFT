# ABOUTME: One structured-JSON call over OpenRouter for the rewriter and the fidelity judge: schema in the system prompt, the body
# ABOUTME: parsed and checked for the schema's required keys, usage counted per stage. Modelled on scratch/da_agentified's openrouter_json.
from __future__ import annotations

import collections
import json
import threading
import time

from dotenv import load_dotenv

load_dotenv()
_CLIENT: dict = {}


class Usage:
    """Token and dollar totals per stage, priced from configs/endpoints/providers.yaml."""

    def __init__(self):
        self.by_stage: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        self._lock = threading.Lock()

    def add(self, stage: str, model: str, prompt_tokens: int, completion_tokens: int, cost: float | None) -> None:
        from src.infra.endpoints.openrouter import provider_price
        price = provider_price(model) or {"in": 0, "out": 0}
        est = prompt_tokens * float(price["in"]) / 1e6 + completion_tokens * float(price["out"]) / 1e6
        with self._lock:
            c = self.by_stage[stage]
            c["calls"] += 1
            c["input"] += prompt_tokens
            c["output"] += completion_tokens
            c["usd_x1000"] += int(round(1000 * (cost if cost is not None else est)))

    def as_dict(self) -> dict:
        return {k: {**dict(v), "usd": v["usd_x1000"] / 1000} for k, v in self.by_stage.items()}

    def usd(self) -> float:
        return sum(v["usd_x1000"] for v in self.by_stage.values()) / 1000


def json_call(system: str, user: str, schema: dict, model: str, stage: str, usage: Usage, attempts: int = 4,
              temperature: float = 1.0, max_tokens: int = 16384, reasoning: bool = True) -> dict:
    """The model answers with ONE JSON object matching `schema`; a malformed body is retried, a provider refusal is not."""
    from src.data.synth.ours.stage_runtime import _parse_json
    from src.infra.endpoints.openrouter import EmptyCompletionError, OpenRouterClient, ProviderRejectionError
    client = _CLIENT.get("c") or _CLIENT.setdefault("c", OpenRouterClient())
    sys_msg = system + "\n\nReturn ONLY a JSON object matching this schema, nothing else:\n" + json.dumps(schema)
    last = ""
    for attempt in range(1, attempts + 1):
        try:
            res = client.chat(model, [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}],
                              temperature=temperature, max_tokens=max_tokens,
                              extra_body={"reasoning": {"enabled": reasoning}} if reasoning else {})
        except ProviderRejectionError as exc:
            raise RuntimeError(f"{stage}: refused by the provider: {str(exc)[:120]}")
        except EmptyCompletionError as exc:
            last = f"empty completion: {str(exc)[:120]}"
            time.sleep(5 * attempt)
            continue
        usage.add(stage, model, res.prompt_tokens, res.completion_tokens, res.cost)
        try:
            d = _parse_json(res.content)
        except Exception as exc:  # noqa: BLE001 - a malformed body is retried, then reported
            last = f"parse: {type(exc).__name__}: {str(exc)[:80]} | finish={res.finish_reason} | content[:120]={res.content[:120]!r}"
            continue
        missing = [k for k in schema.get("required", []) if not isinstance(d, dict) or k not in d]
        if missing:
            last = f"missing required keys {missing}"
            continue
        return d
    raise RuntimeError(f"{stage}: no valid structured output after {attempts} attempts: {last}")
