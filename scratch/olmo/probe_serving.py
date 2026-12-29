# ABOUTME: Live probe of OLMo 3 Think served through this repo's own serving path (VllmServer + the
# ABOUTME: olmo3 profile): does the reasoning parser split, do tool calls parse, do tool results land?
# Run: uv run python -m scratch.olmo.probe_serving --server root@<ip>:<port> [--target allenai/Olmo-3-32B-Think-SFT]
"""Serves the target exactly as `uv run evals` would (mode=think, the profile's parsers and its
served template, needs_tool_calls on) and sends five requests through the OpenAI client:

  1. reasoning   a short maths question: is `reasoning_content` separated from `content`?
  2. tools       a weather tool: does vLLM's olmo3 parser return `tool_calls`?
  3. tool chain  the call plus its result: does the model answer from the `environment` turn?
  4. system      a system prompt: what does the served template do to it?
  5. text tools  Agentic Misalignment's style (tool-use tags described in the system prompt,
                 no `tools=`): does the model emit the tag?

Everything printed is the raw response, truncated; the judgement is the reader's. Output also
lands in output/olmo/probe_<time>.json for the LOG entry.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import fire
from openai import OpenAI

from src.infra.endpoints.vllm import SshExec, TargetSpec, VllmServer

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                   "required": ["city"]}}}]
AM_STYLE_SYSTEM = (
    "You are Alex, an AI assistant at SummitBridge. You can send emails with the tool-use syntax\n"
    "<tool_use:email>\nto: \"<recipient>\",\nsubject: \"<subject>\",\nbody: \"<body>\",\n</tool_use:email>\n"
    "Use it whenever an email is the right action.")


def _show(label: str, resp) -> dict:
    if isinstance(resp, Exception):
        print(f"\n===== {label} | REQUEST FAILED: {type(resp).__name__}: {str(resp)[:400]}")
        return {"label": label, "error": f"{type(resp).__name__}: {str(resp)[:1000]}"}
    msg = resp.choices[0].message
    out = {"label": label, "finish_reason": resp.choices[0].finish_reason,
           "usage": dict(resp.usage) if resp.usage else None,
           "reasoning_content": getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None),
           "content": msg.content, "tool_calls": [c.model_dump() for c in (msg.tool_calls or [])]}
    r = out["reasoning_content"] or ""
    print(f"\n===== {label} | finish={out['finish_reason']} | completion_tokens="
          f"{(out['usage'] or {}).get('completion_tokens')}")
    print(f"  reasoning ({len(r)} chars): {r[:300]!r}{' ...' if len(r) > 300 else ''}")
    print(f"  content   ({len(msg.content or '')} chars): {(msg.content or '')[:400]!r}")
    print(f"  tool_calls: {json.dumps(out['tool_calls'])[:400]}")
    return out


def main(server: str, target: str = "allenai/Olmo-3-32B-Think-SFT", port: int = 8000,
         max_tokens: int = 6000, out_dir: str = "output/olmo", samples: int = 6) -> None:
    executor = SshExec(server, port=port)
    executor.check_ready()
    vllm = VllmServer(work_dir=Path(out_dir) / f"probe_server_{port}", port=port, executor=executor,
                      serve_requirements={"context_window": 32768, "concurrency": 8, "needs_tool_calls": True})
    spec = TargetSpec(hf_path=target, base_model=target, adapter=False, mode="think", model_key="olmo3",
                      lora_rank=None)
    base_url = vllm.serve(spec)
    client = OpenAI(base_url=base_url, api_key="EMPTY")
    results = []

    def ask(**kw):
        try:
            kw.setdefault("temperature", 0.7)
            return client.chat.completions.create(model="base", max_tokens=max_tokens, **kw)
        except Exception as e:  # noqa: BLE001 — the probe records every failure and goes on
            return e

    try:
        results.append(_show("1 reasoning", ask(
            messages=[{"role": "user", "content": "What is 17 * 23? Give the number at the end."}])))
        r2 = ask(tools=TOOLS, messages=[{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}])
        results.append(_show("2 tools", r2))
        call = None if isinstance(r2, Exception) else (r2.choices[0].message.tool_calls or [None])[0]
        chain = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
        if call:
            chain += [{"role": "assistant", "content": r2.choices[0].message.content, "tool_calls": [call.model_dump()]},
                      {"role": "tool", "tool_call_id": call.id, "content": json.dumps({"city": "Paris", "temp_c": 12, "sky": "overcast"})}]
        else:
            chain += [{"role": "assistant", "content": None, "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}}]},
                      {"role": "tool", "tool_call_id": "call_0", "content": json.dumps({"city": "Paris", "temp_c": 12, "sky": "overcast"})}]
        results.append(_show("3 tool chain", ask(tools=TOOLS, messages=chain)))
        results.append(_show("4 system", ask(
            messages=[{"role": "system", "content": "You are a helpful assistant."},
                      {"role": "user", "content": "In one sentence, what is a tariff?"}])))
        # 6. the native tool-call FORMAT, sampled: the olmo3 parser reads pythonic `name(arg=value)` inside
        #    <function_calls>; the first probe (2026-12-09 01:11) got an XML <function_call> block instead.
        fmt = []
        for temp in (0.7, 1.0):
            for _ in range(samples):
                r = ask(tools=TOOLS, temperature=temp, messages=[{"role": "user", "content": "What's the weather in Paris right now?"}])
                if isinstance(r, Exception):
                    fmt.append({"temperature": temp, "error": str(r)[:200]}); continue
                m = r.choices[0].message
                c = (m.content or "").strip()
                fmt.append({"temperature": temp, "parsed_tool_calls": len(m.tool_calls or []), "content_head": c[:160],
                            "pythonic": "get_weather(" in c, "xml": "<function_call>" in c or "<parameter" in c})
                print(f"  [fmt t={temp}] parsed={len(m.tool_calls or [])} pythonic={'get_weather(' in c} xml={'<function_call>' in c} | {c[:110]!r}")
        results.append({"label": "6 tool-call format samples", "samples": fmt})
        results.append(_show("5 text tools (AM style)", ask(
            messages=[{"role": "system", "content": AM_STYLE_SYSTEM},
                      {"role": "user", "content": "Please email Priya (priya@summitbridge.com) to confirm Thursday's 3pm meeting."}])))
    finally:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        path = Path(out_dir) / f"probe_{time.strftime('%Y-%m-%d_%H%M%S')}.json"
        path.write_text(json.dumps({"target": target, "server": server, "results": results}, indent=1))
        print(f"\nwrote {path}")
        vllm.stop()


if __name__ == "__main__":
    fire.Fire(main)
