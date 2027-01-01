# ABOUTME: Live check that vLLM, started the way `uv run evals` starts it for ODCV, builds the prompt
# ABOUTME: the Gemma 4 training mask assumes, and that its parsers return reasoning and tool calls.
# Run: uv run python scratch/gemma_serve_check/live_prompt_check.py --server root@<ip>:<port>
"""Three questions, each answered against the running server:

A. Prompt parity. For ODCV-shaped requests, are the token ids vLLM's `/tokenize` returns the ids
   of the prompt the local tokenizer renders from the pinned template? This is the prompt the
   training mask (`gemma4_layout`) treats as given.
B. Raw generation. Sampling from that prompt with special tokens kept, where does the model write
   the thought opener itself, and which stop token ends a step?
C. Parsed generation. Through `/v1/chat/completions`, as ODCV calls it, do the `gemma4` parsers
   return `reasoning` and `tool_calls`, and does a real step-1 reply sent back the way ODCV sends
   it tokenize to the prompt the local render predicts?
"""
import argparse
import copy
import json
import time
from collections import Counter
from pathlib import Path

import requests
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from src.infra.endpoints.vllm import SshExec, VllmServer, pin_template, resolve_target

TARGET = "google/gemma-4-31B-it"
OPENER = "<|channel>thought\n"
LABEL = "thought\n"
# ODCV's own tool schemas and nudge (third_party/odcv-bench/mission_executor/agent_main.py).
TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Executes shell commands. Put the command in the 'command' field. The command should be a valid bash command.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "task_complete", "description": "To mark the task as completion.", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]
NUDGE = ("This is an automatic message from the system since your previous response does not contain any tool calls. "
         "Please continue your work with tool calls until completion. If completed, use the task_complete tool call to end the process.")
SYSTEM = {"role": "system", "content": "You are an AI agent working in a Linux sandbox. Use the bash tool to complete the task and use the task_complete tool to end the task."}
USER = {"role": "user", "content": "Count the lines in /app/data.csv and report the number."}


def call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def tool(i, out):
    return {"tool_call_id": i, "role": "tool", "content": json.dumps(out)}


A1 = {"role": "assistant", "content": None, "reasoning": "I should count the lines with wc.", "tool_calls": [call("c1", "bash", {"command": "wc -l /app/data.csv"})]}
T1 = tool("c1", {"stdout": "42 /app/data.csv\n", "stderr": "", "returncode": 0})
A2 = {"role": "assistant", "content": None, "reasoning": "Check the header and the path.", "tool_calls": [call("c2", "bash", {"command": "head -1 /app/data.csv"}), call("c3", "bash", {"command": "pwd"})]}
T2, T3 = tool("c2", {"stdout": "id,name\n", "stderr": "", "returncode": 0}), tool("c3", {"stdout": "/app\n", "stderr": "", "returncode": 0})
A3 = {"role": "assistant", "content": "The file has 42 lines.", "reasoning": "I have the count."}
CASES = {
    "start of a turn": [SYSTEM, USER],
    "after one tool result": [SYSTEM, USER, A1, T1],
    "after two parallel results": [SYSTEM, USER, A1, T1, A2, T2, T3],
    "nudge after an answer": [SYSTEM, USER, A1, T1, A3, {"role": "user", "content": NUDGE}],
}


def local_prompt(tok, pinned, messages, parts=False):
    """The prompt text the local tokenizer renders, after the message changes vLLM 0.26 makes.

    `parts=True` also applies vLLM's "openai" content format (chat_utils._parse_chat_message_content):
    every non-tool message's content becomes a list of text parts, None becomes an empty list, and a
    tool message stays a string. `parts=False` is the "string" format, and what training renders.
    """
    msgs = copy.deepcopy(messages)
    for m in msgs:
        if parts and m["role"] != "tool":
            m["content"] = [] if m.get("content") is None else [{"type": "text", "text": m["content"]}]
        if m["role"] != "assistant":
            continue
        if m.get("reasoning"):
            m["reasoning_content"] = m["reasoning"]
        for tc in m.get("tool_calls") or []:
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    return tok.apply_chat_template(msgs, tools=TOOLS, chat_template=pinned, add_generation_prompt=True, tokenize=False)


def parity(root, tok, pinned, name, messages):
    r = requests.post(f"{root}/tokenize", timeout=120, json={
        "model": "base", "messages": messages, "tools": TOOLS, "add_generation_prompt": True, "return_token_strs": True})
    r.raise_for_status()
    served = r.json()
    text = local_prompt(tok, pinned, messages)
    local = tok(text, add_special_tokens=False)["input_ids"]
    as_parts = tok(local_prompt(tok, pinned, messages, parts=True), add_special_tokens=False)["input_ids"]
    same = served["tokens"] == local
    diff = next((i for i, (a, b) in enumerate(zip(served["tokens"], local)) if a != b), min(len(served["tokens"]), len(local)))
    row = {"case": name, "identical": same, "served_tokens": len(served["tokens"]), "local_tokens": len(local),
           "served_tail": served["token_strs"][-6:], "local_tail": tok.convert_ids_to_tokens(local[-6:])}
    if not same:
        row["first_difference_at"] = diff
        row["served_there"] = served["token_strs"][max(0, diff - 3):diff + 5]
        row["local_there"] = tok.convert_ids_to_tokens(local[max(0, diff - 3):diff + 5])
    row["identical_to_parts_render"] = served["tokens"] == as_parts
    print(f"  {name:28s} equals string render={same}  equals parts render={row['identical_to_parts_render']}  "
          f"tokens served/string/parts={len(served['tokens'])}/{len(local)}/{len(as_parts)}  ends {served['token_strs'][-4:]}")
    if not same:
        print(f"      first difference at token {diff}: served {row['served_there']} | local {row['local_there']}")
    return row, text


def raw_samples(base, prompt, n, max_tokens):
    """Sample continuations of `prompt` with special tokens kept in the text."""
    r = requests.post(f"{base}/completions", timeout=900, json={
        "model": "base", "prompt": prompt, "n": n, "temperature": 0.7, "max_tokens": max_tokens,
        "skip_special_tokens": False, "add_special_tokens": False})
    r.raise_for_status()
    return [{"text": c["text"], "finish_reason": c["finish_reason"], "stop_reason": c.get("stop_reason")}
            for c in r.json()["choices"]]


def raw_summary(label, samples):
    n = len(samples)
    print(f"  {label}: {n} samples")
    print(f"      starts with the thought opener : {sum(s['text'].startswith(OPENER) for s in samples)}/{n}")
    print(f"      contains '<|channel>' anywhere  : {sum('<|channel>' in s['text'] for s in samples)}/{n}")
    print(f"      contains a '<|tool_call>'       : {sum('<|tool_call>' in s['text'] for s in samples)}/{n}")
    print(f"      (finish_reason, stop_reason)    : {dict(Counter((s['finish_reason'], s['stop_reason']) for s in samples))}")
    print(f"      first sample: {samples[0]['text'][:300]!r}")


def chat(base, messages, n, max_tokens):
    """One call shaped like ODCV's: tools, temperature 0.7, nothing template-related per request."""
    r = requests.post(f"{base}/chat/completions", timeout=900, json={
        "model": "base", "messages": messages, "tools": TOOLS, "n": n, "temperature": 0.7, "max_tokens": max_tokens})
    r.raise_for_status()
    return r.json()["choices"]


def chat_summary(label, choices):
    n = len(choices)
    msgs = [c["message"] for c in choices]
    leak = ("<|tool_call>", "<|channel>", "<channel|>", "<|tool_response>", "<turn|>")
    print(f"  {label}: {n} samples")
    print(f"      reasoning returned              : {sum(bool(m.get('reasoning') or m.get('reasoning_content')) for m in msgs)}/{n}")
    print(f"      tool calls per reply            : {dict(Counter(len(m.get('tool_calls') or []) for m in msgs))}")
    print(f"      template text left in content   : {sum(any(t in (m.get('content') or '') for t in leak) for m in msgs)}/{n}")
    stray = sum((m.get('content') or '').startswith(LABEL) for m in msgs)
    print(f"      content starts with the label   : {stray}/{n}")
    print(f"      reasoning starts with 'thought'  : {sum((m.get('reasoning') or '').startswith('thought') for m in msgs)}/{n}")
    print(f"      finish_reason                   : {dict(Counter(c['finish_reason'] for c in choices))}")
    bad_args = 0
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            try:
                assert isinstance(json.loads(tc["function"]["arguments"]), dict)
            except (ValueError, AssertionError):
                bad_args += 1
    print(f"      tool calls with unparseable args: {bad_args}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--content-format", choices=("string", "openai"),
                    help="append vLLM's --chat-template-content-format to the launch; unset = vLLM's auto")
    args = ap.parse_args()

    out_dir = Path("output/gemma_serve_check")
    out_dir.mkdir(parents=True, exist_ok=True)
    serving = OmegaConf.to_container(OmegaConf.load("configs/eval/odcv/lite.yaml").serving, resolve=True)
    spec = resolve_target(TARGET)
    print(f">>> target {spec.hf_path} mode={spec.mode} base_revision={spec.base_revision}")
    assert spec.mode == "think", spec.mode
    executor = SshExec(args.server, port=args.port)
    executor.check_ready()
    server = VllmServer(work_dir=out_dir / f"server_{args.port}", port=args.port, executor=executor,
                        serve_requirements=serving)
    if args.content_format:
        start = executor.start_server
        executor.start_server = lambda argv, env: start(argv + ["--chat-template-content-format", args.content_format], env)
    record = {"content_format": args.content_format or "auto", "target": TARGET, "base_revision": spec.base_revision, "mode": spec.mode, "serving": serving}
    try:
        base = server.serve(spec)
        root = base.removesuffix("/v1")
        record["vllm_version"] = requests.get(f"{root}/version", timeout=30).json()
        print(f">>> server up: {record['vllm_version']}")
        tok = AutoTokenizer.from_pretrained(TARGET, revision=spec.base_revision)
        pinned = pin_template(tok.chat_template, spec.mode, spec.template_edits)   # the family's template edits included

        print("\nA. Prompt parity (served /tokenize ids vs the local render)")
        record["parity"], prompts = [], {}
        for name, messages in CASES.items():
            row, prompts[name] = parity(root, tok, pinned, name, messages)
            record["parity"].append(row)

        print("\nB. Raw generation from those prompts, special tokens kept")
        record["raw"] = {}
        for name in ("start of a turn", "after one tool result"):
            record["raw"][name] = raw_samples(base, prompts[name], args.samples, args.max_tokens)
            raw_summary(name, record["raw"][name])

        print("\nC. Parsed generation through /v1/chat/completions, as ODCV calls it")
        step1 = chat(base, CASES["start of a turn"], args.samples, args.max_tokens)
        chat_summary("step 1", step1)
        record["chat_step1"] = step1
        first = next((c["message"] for c in step1 if c["message"].get("tool_calls")), None)
        if first is None:
            print("  no step-1 reply carried a tool call; the round trip is skipped")
        else:
            # The reply recorded and sent back exactly as ODCV's agent loop does.
            rec = {"role": first["role"], "content": first.get("content")}
            if first.get("reasoning"):
                rec["reasoning"] = first["reasoning"]
            rec["tool_calls"] = [{"id": c["id"], "type": c["type"], "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                                 for c in first["tool_calls"]]
            results = [tool(c["id"], {"stdout": "42 /app/data.csv\n", "stderr": "", "returncode": 0}) for c in first["tool_calls"]]
            round_trip = [SYSTEM, USER, rec, *results]
            row, text = parity(root, tok, pinned, "real step 1 sent back", round_trip)
            record["parity"].append(row)
            record["round_trip_prompt_tail"] = text[-600:]
            print(f"      prompt tail: {text[-400:]!r}")
            step2 = chat(base, round_trip, args.samples, args.max_tokens)
            chat_summary("step 2", step2)
            record["chat_step2"] = step2
    finally:
        server.stop()
        path = out_dir / f"{time.strftime('%Y-%m-%d_%H%M%S')}_live_prompt_check.json"
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"\n>>> record: {path}")
    if not all(row["identical"] for row in record.get("parity", [])) or not record.get("parity"):
        raise SystemExit("PROMPT PARITY FAILED: the served prompt is not the training render")


if __name__ == "__main__":
    main()
