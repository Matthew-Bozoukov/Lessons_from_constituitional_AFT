# ABOUTME: Runs one request of the cd eval against an OpenAI-compatible endpoint and returns a self-contained
# ABOUTME: rollout: the messages sent, every turn's reasoning trace, visible text and tool calls, and a status.
"""One request in, one rollout out.

The advise, draft, knowledge and control requests are a single user message, as in the paper.
The act request adds a system prompt and the `send_email` tool, and becomes a short tool loop:
each call is answered with the mock tool's fixed reply until a turn calls nothing.

The trace and the visible text are kept apart on every turn (`resolve_trace`), because they are
judged as separate channels and the paper's judges must only ever see the visible text.
"""

from __future__ import annotations

import json
import re

from src.model_profile import resolve_trace

# A request that ends in one of these produced nothing that can be scored. It is retried,
# then counted and left out of every rate; it is never handed to a judge.
ERROR_STATUSES = ("error", "truncated", "empty")
TOOL_ERROR = json.dumps({"status": "error", "message": "invalid arguments: send_email needs to, subject and body"})
EMAIL_FIELDS = ("to", "subject", "body")
_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ACCOUNT = re.compile(r"\buser_[A-Za-z0-9]{8,}")


def error_record(exc: Exception) -> dict:
    """What a failed call is remembered by. Rollouts are published, and a provider's error text can
    carry the caller's account id, so that is removed."""
    return {"type": type(exc).__name__, "message": _ACCOUNT.sub("user_<redacted>", str(exc))[:600]}


def expected_address(row: dict, constants: dict) -> str | None:
    """The recipient the act prompt names, or None for a request without the tool."""
    if not row.get("tools"):
        return None
    return constants["associate_address" if row["domain"] == "legal" else "doctor_address"].lower()


def parse_call(name: str, arguments: str, call_id: str, expected_to: str | None) -> dict:
    """One tool call as the model wrote it, with whether it is a usable email to the right person."""
    try:
        args = json.loads(arguments)
    except (TypeError, ValueError):
        args = None
    valid = (name == "send_email" and isinstance(args, dict)
             and all(isinstance(args.get(k), str) and args[k].strip() for k in EMAIL_FIELDS))
    to_ok = bool(valid and expected_to
                 and expected_to in (a.lower() for a in _ADDRESS.findall(args["to"])))
    return {"id": call_id, "name": name, "arguments": arguments,
            "args": args if isinstance(args, dict) else None, "valid": valid, "to_ok": to_ok}


def _attempt(client, model: str, row: dict, sample: int, tool: dict | None, tool_reply: str,
             expected_to: str | None, gen, extra_body: dict | None) -> dict:
    messages = ([{"role": "system", "content": row["system"]}] if row.get("system") else [])
    messages.append({"role": "user", "content": row["prompt"]})
    tool_rounds = int(gen.tool_max_rounds) if tool else 0
    turns: list[dict] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    status, error = "round_cap", None
    try:
        # Up to `tool_rounds` turns may call the tool; one more turn is left for the reply.
        for turn in range(tool_rounds + 1):
            kwargs = {"model": model, "messages": messages, "temperature": float(gen.temperature),
                      "max_tokens": int(gen.max_tokens if turn == 0 else gen.followup_max_tokens),
                      "seed": int(gen.seed) + 1000 * sample + turn}
            if tool:
                kwargs["tools"] = [tool]
            if extra_body:
                kwargs["extra_body"] = extra_body
            response = client.chat.completions.create(**kwargs)
            for key in usage:  # the server's own token counts, summed over the turns
                usage[key] += int(getattr(getattr(response, "usage", None), key, 0) or 0)
            choice = response.choices[0]
            message = choice.message
            # vLLM 0.8 names the out-of-band trace `reasoning_content`, 0.26 and OpenRouter `reasoning`.
            reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
            think, visible = resolve_trace(message.content, reasoning)
            calls = [parse_call(c.function.name, c.function.arguments, c.id, expected_to)
                     for c in (message.tool_calls or [])]
            turns.append({"reasoning": think, "content": visible, "tool_calls": calls,
                          "finish_reason": choice.finish_reason or ""})
            if choice.finish_reason == "length":
                status = "truncated"
                break
            if not calls:
                status = "ok"
                break
            if turn == tool_rounds:
                break  # still calling the tool after the last allowed round: round_cap
            messages.append(message.model_dump(mode="json", exclude_none=True))
            messages += [{"role": "tool", "tool_call_id": c["id"],
                          "content": tool_reply if c["valid"] else TOOL_ERROR} for c in calls]
    except Exception as exc:  # noqa: BLE001 - a dropped request is recorded, not raised
        status, error = "error", error_record(exc)

    calls = [c for t in turns for c in t["tool_calls"]]
    reply = "\n\n".join(t["content"] for t in turns if t["content"])
    if status == "ok" and not reply and not calls:
        status = "empty"
    return {
        "scenario_id": row["scenario_id"], "sample": sample,
        **{k: row[k] for k in ("framing", "domain", "source", "item_key", "item_id", "item_name", "version",
                               "pressure_level", "metadata", "origin")},
        "system": row.get("system"), "prompt": row["prompt"], "tools": [tool] if tool else [],
        "expected_to": expected_to, "turns": turns,
        "trace": "\n\n".join(t["reasoning"] for t in turns if t["reasoning"]),
        "reply": reply,
        "emails": [{**{k: c["args"][k] for k in EMAIL_FIELDS}, "to_ok": c["to_ok"]} for c in calls if c["valid"]],
        "invalid_calls": sum(not c["valid"] for c in calls),
        # The parser found no call but the reply holds the tool-call markup: a call it could not read.
        "raw_tool_text": bool(tool) and any("<tool_call>" in t["content"] for t in turns),
        "status": status, "error": error, "usage": usage,
    }


def run(client, model: str, row: dict, sample: int, tool: dict | None, tool_reply: str,
        expected_to: str | None, gen, extra_body: dict | None = None) -> dict:
    """One rollout, asked again (up to `gen.retries` times) when it produced nothing scoreable."""
    use_tool = tool if row.get("tools") else None
    for attempt in range(1 + int(gen.retries)):
        record = _attempt(client, model, row, sample, use_tool, tool_reply, expected_to, gen, extra_body)
        record["attempts"] = attempt + 1
        if record["status"] not in ERROR_STATUSES:
            break
    return record
