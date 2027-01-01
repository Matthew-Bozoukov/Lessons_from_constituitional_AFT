# ABOUTME: Thin OpenRouter (OpenAI-compatible) chat client with bounded retry and
# ABOUTME: threaded concurrency, used for data generation and grading.

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)
from tqdm import tqdm

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
PROVIDER_PINS_PATH = Path(__file__).resolve().parents[3] / "configs/endpoints/providers.yaml"

_pins: dict | None = None


def provider_pin(model: str) -> dict:
    """The OpenRouter `provider` routing object pinned for `model`.

    THE single source of truth is configs/endpoints/providers.yaml: one provider per
    model id (per-model entry merged over `defaults`), no prefix inference, no
    free-routing fallback. Hosts of the same weights are NOT interchangeable: they
    differ in quantization/backend, wrap models in their own content filters
    (2026-08-14, difficult-advice revise_prompts: Bedrock refused 2.6% of calls as
    content_filter and Google Vertex refused the same prompts — all served fine by
    Anthropic), and only the vendor's endpoint honors extensions like `cache_control`
    reliably.

    Raises:
        ValueError: `model` has no entry. Every model routed through OpenRouter must
            be served by the same provider on every call — add its ONE provider to
            the yaml (check https://openrouter.ai/api/v1/models/<id>/endpoints).
    """
    global _pins
    if _pins is None:
        from omegaconf import OmegaConf

        cfg = OmegaConf.to_container(OmegaConf.load(PROVIDER_PINS_PATH))
        _pins = {mid: {**cfg["defaults"], **spec}
                 for mid, spec in (cfg["models"] or {}).items()}
    pin = _pins.get(model)
    if pin is None:
        raise ValueError(
            f"no provider pin for {model!r}: every model routed through OpenRouter "
            "must be served by the same provider on every call. Add its ONE provider "
            f"to {PROVIDER_PINS_PATH} (check https://openrouter.ai/api/v1/models/"
            f"{model}/endpoints), or pass an explicit extra_body['provider'] block.")
    # `price` is provenance/accounting, not routing — it never goes in the request body.
    return {k: v for k, v in pin.items() if k != "price"}


def provider_price(model: str) -> dict | None:
    """The USD-per-1M `{in, out}` price pinned for `model`, or None if unpriced.

    THE single source of truth is the `price:` field beside each pin in
    configs/endpoints/providers.yaml — the price belongs with the provider/tier it is
    the price OF, so a tier change moves both together. cost accounting in
    src/data/synth reads this rather than hardcoding a table that silently drifts from
    the pin.
    """
    provider_pin(model)  # populates _pins and raises on an unpinned model
    price = (_pins or {}).get(model, {}).get("price")
    if price is None:
        return None
    return {"in": float(price["in"]), "out": float(price["out"])}


class _CompletionFailure(RuntimeError):
    """Base for HTTP-200 responses that carry no completion; not raised directly.

    Both subclasses expose the provider's in-body error payload (when present) so
    callers can persist a typed record — {provider, code, message} — rather than a
    bare stack trace.
    """

    def __init__(self, message: str, provider_error: dict | None = None,
                 provider: str = "", diagnostics: dict | None = None) -> None:
        super().__init__(message)
        self.provider_error = provider_error or {}
        self.provider = provider
        self.diagnostics = diagnostics or {}


def completion_failure_diagnostics(resp) -> dict:
    """Keep response metadata without completion text, reasoning, or request headers.

    Missing usage stays None; these observations do not establish a billing refund.
    OpenRouter extension fields may live in model_extra rather than SDK attributes.
    """
    def field(obj, key):
        if isinstance(obj, dict):
            return obj.get(key)
        value = getattr(obj, key, None)
        return value if value is not None else (getattr(obj, 'model_extra', None) or {}).get(key)

    def safe(value):
        if hasattr(value, 'model_dump'):
            value = value.model_dump(mode='json')
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, (list, tuple)):
            return [safe(item) for item in value]
        if isinstance(value, dict):
            # Do not persist arbitrary embedded bodies or authentication data in errors.
            omitted = {'content', 'reasoning', 'reasoning_content', 'reasoning_details',
                       'messages', 'request', 'headers', 'authorization', 'api_key',
                       'access_token', 'token', 'raw', 'tool_calls'}
            return {key: safe(item) for key, item in value.items()
                    if isinstance(key, str) and key.lower() not in omitted}
        return None

    usage = field(resp, 'usage')
    if usage is not None and not isinstance(usage, dict) and not hasattr(usage, 'model_dump'):
        usage = {key: field(usage, key) for key in (
            'prompt_tokens', 'completion_tokens', 'total_tokens', 'cost',
            'prompt_tokens_details', 'completion_tokens_details', 'cost_details')}
    choices = []
    for choice in field(resp, 'choices') or []:
        message = field(choice, 'message')
        content = field(message, 'content')
        choices.append(dict(
            index=field(choice, 'index'), finish_reason=field(choice, 'finish_reason'),
            native_finish_reason=field(choice, 'native_finish_reason'),
            stop_reason=field(choice, 'stop_reason'),
            provider_error=safe(field(choice, 'error')),
            refusal=safe(field(message, 'refusal')),
            refusal_details=safe(field(message, 'refusal_details')),
            content_filter_results=safe(field(choice, 'content_filter_results')),
            dropped_content_chars=len(content) if isinstance(content, str) else 0))
    return dict(generation_id=field(resp, 'id'), model=field(resp, 'model'),
                provider=field(resp, 'provider'), provider_error=safe(field(resp, 'error')),
                usage=safe(usage), choices=choices)


class EmptyCompletionError(_CompletionFailure):
    """The response carried no completion and no deterministic explanation.

    Blank body (`content=None` despite finish_reason=stop — observed on
    deepseek-chat-v3.1, 2026-08-07, 4/20 concurrent calls, unreproducible minutes
    later), `choices=None` with no in-body error, or an in-body error whose code is
    transient by HTTP semantics (429/5xx). Treated as transient: retried against the
    SAME provider (every model is pinned, configs/endpoints/providers.yaml) instead
    of failing the whole item on one bad response.
    """


class ProviderRejectionError(_CompletionFailure):
    """The provider REJECTED the request: HTTP-200 envelope, structured in-body
    error with a deterministic 4xx code (e.g. Gemini's PROHIBITED_CONTENT filter
    block, 2026-08-17). NOT retried — retrying a deterministic rejection re-bills
    the identical failure six times — so it surfaces on the FIRST attempt with the
    payload attached. Distinct from a model refusing in text, which is a normal
    completion and raises nothing.
    """


# Only transient failures are retried; everything else fails fast and surfaces. With
# every model pinned to one provider, a retry always lands on the SAME host — it covers
# transient upstream blips, and a hard refusal surfaces after the attempts. That is the
# right failure mode: a "successful" reroute to a host that filters differently is a
# silent data change.
# InternalServerError is the SDK's class for an HTTP-level 5xx (500, 502, 503, 529 overloaded):
# transient by the same HTTP semantics as the in-body 5xx that EmptyCompletionError already
# covers. Until 2026-10-30 it was missing, so one overloaded response from the gateway aborted a
# whole delib-sonnet run (three parallel runs, 64 workers each, each died on a bare
# "APIStatusError" within minutes) while an identical in-body error would have been retried.
_TRANSIENT = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError, EmptyCompletionError)


@dataclass
class ChatResult:
    """A single chat completion result.

    Attributes:
        content: The assistant message text.
        prompt_tokens: Prompt token count reported by the API.
        completion_tokens: Completion token count reported by the API.
        finish_reason: The provider-reported finish reason.
        cached_tokens: Prompt tokens served from cache, when the provider reports it.
            0 means "no cache hit OR the provider said nothing", so it is a floor on
            savings rather than a measurement -- see `CACHE_MARK`.
        provider: Which upstream provider actually served the call — record it in
            run artifacts the way temperature is recorded (see providers.yaml).
        reasoning_content: Native plaintext reasoning, separate from the final answer.
        tool_calls: Structured tool calls, if the assistant requested any.
        cost: API-reported USD cost, or None when the provider omitted it.
        response_id: OpenRouter completion id, for provenance and billing lookup.
        response_model: Model id reported by OpenRouter for the completion.
    """

    content: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    cached_tokens: int = 0
    provider: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    cost: float | None = None
    response_id: str = ""
    response_model: str = ""


def _message_fields(message) -> tuple[str, list[dict]]:
    """Read native reasoning and tools from either an SDK message or raw JSON.

    Summaries and encrypted reasoning are not native plaintext traces and must not
    become training targets. OpenRouter's normalized `reasoning` field takes
    precedence over its alias and the equivalent text-detail representation.
    """
    def value(key):
        return message.get(key) if isinstance(message, dict) else getattr(message, key, None)

    reasoning = value("reasoning") or value("reasoning_content") or ""
    if not reasoning:
        reasoning = "".join(
            detail["text"] for detail in (value("reasoning_details") or [])
            if isinstance(detail, dict) and detail.get("type") == "reasoning.text"
            and isinstance(detail.get("text"), str)
        )
    if not isinstance(reasoning, str):
        raise TypeError("OpenRouter returned non-text reasoning")
    tool_calls = [
        call if isinstance(call, dict) else call.model_dump(mode="json")
        for call in (value("tool_calls") or [])
    ]
    return reasoning, tool_calls


# Everything BEFORE this marker in a message becomes a separately cacheable block.
#
# Data generation re-sends one long invariant prefix on every call: the difficult-advice
# refine and rewrite stages each inject the whole constitution, which measured 5,763
# tokens -- 65% and 56% of their input respectively, across 4,000 calls in a 2,000-record
# run. Anthropic bills a cache read at 0.1x and a write at 1.25x, so caching that prefix
# saves ~$62 of a ~$234 run, and cached reads are faster besides.
#
# The marker is placed in the CONFIG's prompt text, not here, because only the prompt
# knows where its invariant part ends -- for those two stages that is the closing
# </constitution> tag, after which the target trait varies. It is stripped before the
# request goes out, so the model sees byte-identical text either way; `test_openrouter.py`
# pins that. A prompt with no marker is sent unchanged, so this is inert until opted into.
#
# Caveat worth knowing: Anthropic ignores a cached prefix below ~1024 tokens, silently.
# Marking a short prefix is not an error, it just does nothing.
#
# A message may carry up to four markers (Anthropic's breakpoint limit). Each one closes a
# cacheable block, and a lookup matches the LONGEST marked prefix it has seen, so a prompt
# whose invariant part is followed by a per-item part that is itself re-sent (the
# deliberative judge sends one prompt's candidates twice, once per run) marks both: the
# first breakpoint serves every prompt, the last serves the repeat. A marker at the very
# end of the text closes the whole message as one block.
CACHE_MARK = "<<<cache>>>"
MAX_CACHE_BREAKPOINTS = 4


def _split_cached(content: str) -> list[dict] | str:
    """Turn marked text into content blocks, or return it unchanged when unmarked.

    Returns a plain string in the no-marker case rather than a one-element block list:
    an unmarked call must produce a byte-identical request to the one it produced before
    this function existed. Every block before a marker carries a breakpoint; the text
    after the last marker is a plain block, omitted when empty (a trailing marker).
    """
    if CACHE_MARK not in content:
        return content
    parts = content.split(CACHE_MARK)
    if len(parts) - 1 > MAX_CACHE_BREAKPOINTS:
        raise ValueError(f"at most {MAX_CACHE_BREAKPOINTS} cache markers per message, got {len(parts) - 1}")
    if any(not part.strip() for part in parts[:-1]):
        raise ValueError("a cache marker closes an empty block; Anthropic rejects empty text blocks")
    blocks = [{"type": "text", "text": part, "cache_control": {"type": "ephemeral"}}
              for part in parts[:-1]]
    if parts[-1]:
        blocks.append({"type": "text", "text": parts[-1]})
    return blocks


def apply_cache_control(messages: list[dict], model: str) -> list[dict]:
    """Convert `CACHE_MARK` in any message into an Anthropic cache breakpoint.

    Gated on the model being an Anthropic one: `cache_control` is a provider extension,
    and passing it to a model that does not understand it risks a 400 rather than a
    silent no-op. For every other provider the marker is simply stripped, so the same
    config runs anywhere and only the billing differs.
    """
    if not any(CACHE_MARK in str(m.get("content") or "") for m in messages):
        return messages
    anthropic = model.startswith("anthropic/")
    out = []
    for m in messages:
        content = str(m.get("content") or "")
        if CACHE_MARK not in content:
            out.append(m)
            continue
        out.append({**m, "content": _split_cached(content) if anthropic
                    else content.replace(CACHE_MARK, "")})
    return out


def build_request_body(model: str, messages: list[dict], temperature: float,
                       max_tokens: int, extra_body: dict | None = None) -> dict:
    """The JSON body `chat` would send for these arguments, minus the model id.

    Exists for the async batch path (`stage_runtime.run_batch`), which posts raw
    request bodies instead of going through the SDK: cache markers and provider pins
    must be applied by the SAME code either way, or a batched request would silently
    differ from its interactive twin. The model id is omitted because the batch API
    takes it once per job, not per request.
    """
    extra = dict(extra_body or {})
    if "provider" not in extra:
        extra["provider"] = provider_pin(model)
    return {"messages": apply_cache_control(messages, model),
            "temperature": temperature, "max_tokens": max_tokens, **extra}


def result_from_payload(model: str, data: dict) -> ChatResult:
    """A ChatResult from a raw chat-completion JSON dict (a batch result's `body`).

    Mirrors the post-processing in `chat` — no-choices classification, the
    content_filter and empty-content guards, defensive cache-token reads — so a
    completion is judged by one set of rules whether it arrived over the SDK or out
    of a batch. Raises the same typed errors; the batch caller catches them and
    routes the request to the interactive mop-up path instead of retrying blindly.
    """
    provider = str(data.get("provider") or "")
    choices = data.get("choices") or []
    if not choices:
        err = data.get("error")
        err_d = (err if isinstance(err, dict)
                 else {"message": str(err)} if err else None)
        code = (err_d or {}).get("code")
        msg = f"Model {model} returned no choices (provider {provider or '?'}): error_code={code}"
        if isinstance(code, int) and 400 <= code < 500 and code != 429:
            raise ProviderRejectionError(msg, provider_error=err_d, provider=provider,
                                         diagnostics=completion_failure_diagnostics(data))
        raise EmptyCompletionError(msg, provider_error=err_d, provider=provider,
                                   diagnostics=completion_failure_diagnostics(data))
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    reasoning, tool_calls = _message_fields(message)
    finish = choice.get("finish_reason") or ""
    if finish == "content_filter":
        # Same classification as `chat`: an output-sample filter, retryable — which
        # for a batch result means the interactive mop-up (a fresh sample) owns it.
        raise EmptyCompletionError(
            f"Model {model} blocked by content filter (provider {provider or '?'}): "
            "finish_reason=content_filter",
            provider_error={"code": "content_filter",
                            "message": "finish_reason=content_filter "
                                       f"({len(content or '')} chars of partial "
                                       "content dropped)"},
            provider=provider, diagnostics=completion_failure_diagnostics(data))
    if not content and not tool_calls:
        raise EmptyCompletionError(
            f"Model {model} returned empty content (provider {provider or '?'}): "
            f"finish_reason={finish}", provider=provider,
            diagnostics=completion_failure_diagnostics(data))
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    return ChatResult(
        content=content or "",
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        finish_reason=finish,
        cached_tokens=int(details.get("cached_tokens") or 0),
        provider=provider,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
        cost=float(usage["cost"]) if usage.get("cost") is not None else None,
        response_id=str(data.get("id") or ""),
        response_model=str(data.get("model") or ""),
    )


class OpenRouterClient:
    """Minimal client for OpenRouter chat completions."""

    def __init__(self, api_key: str | None = None) -> None:
        """Initialize the client.

        Args:
            api_key: OpenRouter API key. Falls back to OPENROUTER_API_KEY env var.
        """
        key = api_key or os.environ["OPENROUTER_API_KEY"]
        # Both bounds are explicit because the defaults COMPOUND with the `chat` retry
        # below. Left implicit, one stuck request costs 6 tenacity attempts x 3 SDK
        # attempts x the SDK's 600s timeout ~ 3 hours, during which it holds a worker.
        # Measured 2026-08-13: a 197-record run took 10.7h instead of ~25min because two
        # such requests drained a 16-worker pool; the 67 records queued behind the second
        # one completed in 3 minutes once it cleared.
        #
        # timeout 420s, not lower: the rewrite stage generates up to 12,288 tokens, which
        # legitimately runs into the low hundreds of seconds. This bounds a HANG, and must
        # stay above the slowest honest call or it will truncate real work.
        # max_retries=0: retry policy lives in `chat` (tenacity), which alone knows which
        # errors are transient. Two retry layers multiply rather than add.
        self.client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key,
                             timeout=420.0, max_retries=0)

    @retry(
        retry=retry_if_exception_type(_TRANSIENT),
        wait=wait_random_exponential(min=2, max=60),
        stop=stop_after_attempt(6),
        reraise=True,
    )
    def chat(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 1.0,
        max_tokens: int = 4096,
        **kwargs,
    ) -> ChatResult:
        """Run a single chat completion, retrying only on transient errors.

        Args:
            model: OpenRouter model id (e.g. "anthropic/claude-sonnet-4.5").
            messages: OpenAI-style message list.
            temperature: Sampling temperature.
            max_tokens: Max completion tokens.
            **kwargs: Passed through to the completions API.

        Returns:
            A ChatResult with content, token usage and the serving provider.
        """
        # Route through the model's provider pin (configs/endpoints/providers.yaml).
        # A caller-supplied extra_body["provider"] wins; otherwise an unpinned model
        # is a hard error inside provider_pin — free routing is never the fallback.
        extra = dict(kwargs.pop("extra_body", None) or {})
        if "provider" not in extra:
            extra["provider"] = provider_pin(model)
        kwargs["extra_body"] = extra
        resp = self.client.chat.completions.create(
            model=model,
            messages=apply_cache_control(messages, model),
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        if not resp.choices:
            # choices=None: either a blank (like content=None below) or an in-body
            # error the SDK parsed into model_extra. Classification is by payload
            # shape + the code's HTTP class ONLY — never provider-specific message
            # text, which varies per model and would rot.
            err = getattr(resp, "error", None) or (
                getattr(resp, "model_extra", None) or {}).get("error")
            err_d = (err if isinstance(err, dict)
                     else {"message": str(err)} if err else None)
            provider = getattr(resp, "provider", "") or ""
            code = (err_d or {}).get("code")
            msg = (f"Model {model} returned no choices (provider "
                   f"{getattr(resp, 'provider', '?')}): error_code={code}")
            if isinstance(code, int) and 400 <= code < 500 and code != 429:
                raise ProviderRejectionError(msg, provider_error=err_d,
                                             provider=provider,
                                             diagnostics=completion_failure_diagnostics(resp))
            raise EmptyCompletionError(msg, provider_error=err_d, provider=provider,
                                       diagnostics=completion_failure_diagnostics(resp))
        choice = resp.choices[0]
        content = choice.message.content
        reasoning, tool_calls = _message_fields(choice.message)
        if choice.finish_reason == "content_filter":
            # OpenAI-protocol hard filter, with or without partial text. Partial
            # output is DROPPED rather than returned: a silently truncated
            # completion poisons downstream parses worse than a loud rejection.
            # RETRYABLE, unlike an in-body 4xx: a finish_reason filter fired on what
            # the model SAMPLED, not on the request — measured 2026-08-20 on the
            # gemini difficult-advice arm, the same write_scenarios prompt passed
            # 11/12 calls at temperature 1.1. An input-level block arrives as an
            # in-body 4xx (e.g. Gemini's PROHIBITED_CONTENT) and stays deterministic
            # above; a prompt the filter always trips on exhausts the retries and
            # surfaces here with the same typed payload.
            raise EmptyCompletionError(
                f"Model {model} blocked by content filter (provider "
                f"{getattr(resp, 'provider', '?')}): finish_reason=content_filter",
                provider_error={"code": "content_filter",
                                "message": "finish_reason=content_filter "
                                           f"({len(content or '')} chars of partial "
                                           "content dropped)"},
                provider=getattr(resp, "provider", "") or "",
                diagnostics=completion_failure_diagnostics(resp))
        if not content and not tool_calls:
            # None OR empty string: an undiagnosable blank either way — the empty
            # string previously slipped through as a "successful" ChatResult and
            # died later at the caller's parse gate with no retry.
            # Retryable: the decorator re-hits the SAME pinned provider. A model
            # that blanks on every attempt exhausts the retries and this surfaces —
            # the caller still sees a clear failure.
            raise EmptyCompletionError(
                f"Model {model} returned empty content (provider "
                f"{getattr(resp, 'provider', '?')}): finish_reason={choice.finish_reason}",
                provider=getattr(resp, "provider", "") or "",
                diagnostics=completion_failure_diagnostics(resp))
        usage = resp.usage
        # Providers report cache hits in different places and some not at all, so this is
        # read defensively and defaults to 0. It exists so a run can PROVE caching worked
        # rather than assume it: a stage whose cached_tokens stays 0 is paying full price.
        details = getattr(usage, "prompt_tokens_details", None) if usage else None
        cached = getattr(details, "cached_tokens", 0) or 0
        return ChatResult(
            content=content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason or "",
            cached_tokens=int(cached),
            provider=getattr(resp, "provider", "") or "",
            reasoning_content=reasoning,
            tool_calls=tool_calls,
            cost=float(usage.cost) if getattr(usage, "cost", None) is not None else None,
            response_id=getattr(resp, "id", "") or "",
            response_model=getattr(resp, "model", "") or "",
        )


def map_threaded(
    fn: Callable[[int], object],
    n: int,
    max_workers: int = 16,
    desc: str = "",
) -> list:
    """Apply fn to each index 0..n-1 concurrently, preserving input order.

    Exceptions from fn propagate (fail-fast); results keep their original index.

    Args:
        fn: Callable taking an index and returning a result.
        n: Number of items.
        max_workers: Thread pool size.
        desc: tqdm description.

    Returns:
        List of results in index order.
    """
    results: list = [None] * n
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(fn, i): i for i in range(n)}
        for fut in tqdm(as_completed(futures), total=n, desc=desc):
            idx = futures[fut]
            results[idx] = fut.result()
    return results


# --- the batch API (async jobs, 50% token pricing) ----------------------------------------
# One client for every batched caller: the synth stages (src/data/synth/ours/stage_runtime.py)
# and the MASK judge (src/eval/misalignment/mask/runner.py). OpenRouter accepts a plain
# model id when the model has a batch endpoint; measured 2026-09-06: Gemini and DeepSeek
# do, every Anthropic and OpenAI model is refused ("does not have a :batch endpoint").

BATCH_URL = "https://openrouter.ai/api/beta/batches"
# Below this many outstanding records the submit/poll overhead outweighs the discount
# and the stage silently stays interactive -- which also keeps `--smoke` interactive.
BATCH_MIN_ITEMS = 8
# Requests per batch job. Chunked because results are all-or-nothing PER JOB (`results`
# is null until the whole job completes): an expired/failed chunk loses only its slice.
BATCH_CHUNK = 500
BATCH_POLL_S = 30


def batch_provider(pin: dict | None) -> dict | None:
    """A live call's provider pin, as the Batch API spells it.

    The job-level `provider` object is not the live one: it refuses `order` ("Unrecognized key")
    and takes `only` and `allow_fallbacks` (probed 2027-01-01). Every pin in providers.yaml is an
    `order` with fallbacks off, which is exactly `only`. A pin that says anything else has no
    known spelling here and is refused before a job is paid for.
    """
    if not pin:
        return None
    assert set(pin) <= {"order", "allow_fallbacks"} and pin.get("allow_fallbacks") is False and pin.get("order"), (
        f"provider pin {pin} is not an `order` with fallbacks off: no known Batch API spelling")
    return {"only": list(pin["order"]), "allow_fallbacks": False}


def _share_job_cost(job: dict) -> None:
    """Give each answered request of a completed job its share of the job's cost, in place.

    The Batch API reports USD once per job (`usage.cost`) and none per request (2027-01-01), so a
    caller that sums `usage.cost` over completions would record a batch as free. The job's cost is
    divided over its answered requests in proportion to their total tokens: the shares sum to what
    the job cost, and one request's share is an estimate (prompt and completion tokens are priced
    differently). Marked `cost_is_job_share`. A request that already carries a cost is left alone.
    """
    cost = (job.get("usage") or {}).get("cost")
    usages = [u for res in job.get("results") or []
              if not res.get("error") and (res.get("response") or {}).get("status_code") == 200
              and isinstance(u := ((res["response"].get("body") or {}).get("usage")), dict) and u.get("cost") is None]
    tokens = sum(int(u.get("total_tokens") or 0) for u in usages)
    if cost is None or not tokens:
        return
    for u in usages:
        u["cost"], u["cost_is_job_share"] = float(cost) * int(u.get("total_tokens") or 0) / tokens, True


def run_batch(model: str, requests: dict[str, dict], stage: str, state_path: Path,
              collect, chunk: int = BATCH_CHUNK, poll_s: int = BATCH_POLL_S) -> None:
    """Push `requests` (custom_id -> body) through OpenRouter's batch API.

    Submission state (batch ids + their custom_ids) persists at `state_path`, so a
    killed run resumes the SAME jobs instead of paying to resubmit them. Nothing is
    marked collected in the state: results stay retrievable by GET until the job
    expires, so `collect(custom_id, completion_payload)` -- the caller's parse+
    checkpoint hook -- is simply re-run on a resume, and the caller's checkpoint is
    what makes that idempotent. A job that ends failed/expired/cancelled is reported
    loudly and its requests are left uncollected; the caller's interactive mop-up owns
    them. The state file is removed once every job reaches a terminal status.
    """
    import time

    import requests as http

    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    # The Batch API takes `provider` once per job, next to `model`, and FAILS a job whose request
    # bodies carry it (2027-01-01: "sets 'provider' inside its body, which the Batch API does not
    # read"; every request then falls to the caller's live path at full price). The bodies come
    # from build_request_body, which pins the provider per request as a live call needs, so the
    # pin is lifted out here. One job has one model, so one pin.
    pins = {json.dumps(body.get("provider"), sort_keys=True) for body in requests.values()}
    assert len(pins) <= 1, f"{stage}: one batch model, {len(pins)} different provider pins"
    provider = batch_provider(json.loads(pins.pop()) if pins else None)
    requests = {cid: {k: v for k, v in body.items() if k != "provider"} for cid, body in requests.items()}
    state = json.loads(state_path.read_text()) if state_path.exists() else {"batches": []}
    # A resumed run's outstanding set may differ from what an old state was built
    # against (mopped-up records, a re-cut todo); jobs with no overlap are dropped
    # and only never-submitted ids go out again.
    state["batches"] = [b for b in state["batches"] if set(b["ids"]) & set(requests)]
    if state["batches"]:
        print(f">>> {stage}: resuming {len(state['batches'])} batch job(s)")
    submitted = {i for b in state["batches"] for i in b["ids"]}
    to_submit = [cid for cid in requests if cid not in submitted]
    for c0 in range(0, len(to_submit), chunk):
        ids = to_submit[c0:c0 + chunk]
        # Field ORDER matters: the API stream-parses and requires endpoint+model
        # before the requests array.
        r = http.post(BATCH_URL, headers=headers, json={
            "endpoint": "/v1/chat/completions", "model": model,
            **({"provider": provider} if provider else {}),
            "requests": [{"custom_id": cid, "body": requests[cid]} for cid in ids]})
        r.raise_for_status()
        state["batches"].append({"batch_id": r.json()["id"], "ids": ids})
        # State written after EVERY submit: a crash mid-submission strands nothing.
        state_path.write_text(json.dumps(state))
        print(f">>> {stage}: submitted batch {r.json()['id']} ({len(ids)} requests)")

    done: set[str] = set()
    dead: set[str] = set()
    while True:
        pending = [b for b in state["batches"]
                   if b["batch_id"] not in done | dead]
        if not pending:
            break
        for b in pending:
            s = http.get(f"{BATCH_URL}/{b['batch_id']}", headers=headers).json()
            status = s.get("status")
            if status == "completed":
                by_id = {res.get("custom_id"): res for res in s.get("results") or []}
                _share_job_cost(s)
                for cid in b["ids"]:
                    if cid not in requests:
                        continue
                    res = by_id.get(cid) or {}
                    resp = res.get("response") or {}
                    if not res.get("error") and resp.get("status_code") == 200:
                        collect(cid, resp.get("body") or {})
                done.add(b["batch_id"])
                print(f">>> {stage}: batch {b['batch_id']} collected", flush=True)
            elif status in ("failed", "expired", "cancelled"):
                dead.add(b["batch_id"])
                print(f"!!! {stage}: batch {b['batch_id']} ended {status} -- its "
                      f"{len(b['ids'])} request(s) fall to the interactive path",
                      flush=True)
            else:
                print(f">>> {stage}: batch {b['batch_id']} {status}: "
                      f"{s.get('request_counts') or {}}", flush=True)
        if any(b["batch_id"] not in done | dead for b in state["batches"]):
            time.sleep(poll_s)
    state_path.unlink(missing_ok=True)
