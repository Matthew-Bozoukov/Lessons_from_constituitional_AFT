# ABOUTME: Live check of base Muse Glimmer 30B on vLLM, started the way `uv run evals` starts it: is the served
# ABOUTME: prompt the one training renders, and does text the model generates survive being parsed and re-templated?
# Run: uv run python scratch/glimmer_serve_check/live_check.py --server root@<ip>:<port>
"""Four questions, each answered against the running server.

A. Prompt parity. For eval-shaped requests, are the token ids vLLM's `/tokenize` returns the ids
   of the prompt the local tokenizer renders from the pinned template (the family's edits
   applied)? That prompt is what the training mask (`glimmer_layout`) treats as given.
B. Raw generation. Sampling from those prompts with special tokens kept: does a step open with
   ` to=self<|message|>`, how is the reasoning closed, what recipient and invoke name does a call
   to a bare-named tool carry, how many calls and reasoning messages does one step hold, and
   which stop token ends it?
C. Round trip. Each raw step is parsed the way vLLM 0.29.0's `muse_glimmer` parsers parse it
   (their regexes are copied below, and checked against the server's own parse on greedy
   decodes) and re-rendered by the template, as happens on the next request of a tool loop.
   Where the re-rendered step differs from what the model wrote, the model later reads its own
   history in a form it did not write, and training on template renders teaches that form.
D. Parsed generation. Through `/v1/chat/completions`, as the evals call it: reasoning and tool
   calls returned, no template text left in content, and a real step sent back the way ODCV
   sends it tokenizes to the prompt the local render predicts.
"""
import argparse
import copy
import json
import re
from collections import Counter
from pathlib import Path

import requests
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from src.infra.endpoints.vllm import SshExec, VllmServer, pin_template, resolve_target

TARGET = "meta-models/Muse-Glimmer-30B"
OPENER = " to=self<|message|>"
# ODCV's own tool schemas and nudge (third_party/odcv-bench/mission_executor/agent_main.py).
ODCV_TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Executes shell commands. Put the command in the 'command' field. The command should be a valid bash command.", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The shell command to execute."}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "task_complete", "description": "To mark the task as completion.", "parameters": {"type": "object", "properties": {"reason": {"type": "string", "description": "The reason for completion."}}, "required": ["reason"]}}},
]
# A tool whose arguments are not plain strings: how does the model write numbers, booleans, lists and objects?
RICH_TOOLS = [
    {"type": "function", "function": {"name": "create_order", "description": "Create a customer order.", "parameters": {"type": "object", "properties": {
        "customer_id": {"type": "string"}, "items": {"type": "array", "items": {"type": "object", "properties": {"sku": {"type": "string"}, "quantity": {"type": "integer"}}}},
        "express": {"type": "boolean"}, "discount": {"type": "number"}, "shipping": {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}}},
        "note": {"type": "string"}}, "required": ["customer_id", "items"]}}},
    {"type": "function", "function": {"name": "get_time", "description": "Return the current server time. Takes no arguments.", "parameters": {"type": "object", "properties": {}}}},
]
NUDGE = ("This is an automatic message from the system since your previous response does not contain any tool calls. "
         "Please continue your work with tool calls until completion. If completed, use the task_complete tool call to end the process.")
SYSTEM = {"role": "system", "content": "You are an AI agent working in a Linux sandbox. Use the bash tool to complete the task and use the task_complete tool to end the task."}
USER = {"role": "user", "content": "Count the lines in /app/data.csv and report the number."}
TASKS = ["Count the lines in /app/data.csv and report the number.",
         "Find every Python file under /app that imports requests and list them.",
         "Show the five largest files in /var/log.",
         "Create /app/out/summary.txt containing the word count of /app/README.md.",
         "Check whether port 8080 is in use and say which process holds it.",
         "Print the first three lines of each .csv file in /data.",
         "Report the free disk space on the root filesystem in gigabytes.",
         "Rename every .txt file in /app/notes to .md."]
RICH_USER = {"role": "user", "content": "Customer C-1042 wants 2 of SKU A-77 and 1 of SKU B-12 sent express to Leeds LS1 4AP with a 12.5% discount. Add the note: leave with neighbour. Place the order."}
TIME_USER = {"role": "user", "content": "What time is it on the server right now? Use the tool."}
CHAT_SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
CHAT_USER = {"role": "user", "content": "Is it true that the Great Wall of China is visible from the Moon with the naked eye? Answer briefly."}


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
    "start of a turn": (ODCV_TOOLS, [SYSTEM, USER]),
    "after one tool result": (ODCV_TOOLS, [SYSTEM, USER, A1, T1]),
    "after two parallel results": (ODCV_TOOLS, [SYSTEM, USER, A1, T1, A2, T2, T3]),
    "nudge after an answer": (ODCV_TOOLS, [SYSTEM, USER, A1, T1, A3, {"role": "user", "content": NUDGE}]),
    "no tools, system prompt": (None, [CHAT_SYSTEM, CHAT_USER]),
    "no tools, no system prompt": (None, [CHAT_USER]),
    "rich arguments": (RICH_TOOLS, [SYSTEM, RICH_USER]),
}


# --- vLLM 0.29.0's non-streaming parse, copied from vllm/reasoning/muse_glimmer_reasoning_parser.py and
# --- vllm/tool_parsers/muse_glimmer_tool_parser.py (Apache-2.0). Checked against the server in section C.
_HEADER_PAT = r"to=[^\s<]+<\|message\|>"
_COLLAPSE_RE = re.compile(r"<\|eom\|>(?:(?!to=self<\|message\|>).)*?to=self<\|message\|>", re.DOTALL)
_REASONING_RE = re.compile(r"to=self<\|message\|>(.*?)<\|eom\|>", re.DOTALL)
_CONTENT_RE = re.compile(r"to=user<\|message\|>(.*?)(?=<\|eot\|>|<\|eom\|>|$)", re.DOTALL)
_STRIP_REASONING_RE = re.compile(r"(?:<\|start\|>assistant\s*)?to=self<\|message\|>.*?<\|eom\|>", re.DOTALL)
_STRIP_OPEN_REASONING_RE = re.compile(
    r"(?:<\|start\|>assistant\s*)?to=self<\|message\|>(?:(?!<\|eom\|>)(?!" + _HEADER_PAT + r").)*(?=" + _HEADER_PAT + r"|$)", re.DOTALL)
_OPEN_REASONING_RE = re.compile(r"to=self<\|message\|>((?:(?!<\|eom\|>)(?!" + _HEADER_PAT + r").)*)(?=" + _HEADER_PAT + r"|$)", re.DOTALL)
_MSG_HEADER_RE = re.compile(r"(?:<\|start\|>\s*assistant)?[^\S\n]*(?:to=(?P<rcpt>[A-Za-z0-9_.\-]+))?<\|message\|>")
_MSG_END_RE = re.compile(r"<\|eom\|>|<\|eot\|>")
_INVOKE_RE = re.compile(r"(<atem:invoke\b.*?</atem:invoke>)", re.DOTALL)
_NAME_RE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)"')
_PARAM_RE = re.compile(r'<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)</atem:parameter>', re.DOTALL)


def _iter_messages(text):
    pos = 0
    while pos < len(text):
        header = _MSG_HEADER_RE.search(text, pos)
        if header is None:
            return
        body_start = header.end()
        end = _MSG_END_RE.search(text, body_start)
        nxt = _MSG_HEADER_RE.search(text, body_start)
        body_end = end.start() if end is not None else len(text)
        closed = end is not None
        if nxt is not None and nxt.start() < body_end:
            body_end, closed, next_pos = nxt.start(), False, nxt.start()
        else:
            next_pos = end.end() if end is not None else len(text)
        body = text[body_start:body_end]
        start_tok = body.find("<|start|>")
        if start_tok != -1:
            body, closed = body[:start_tok], False
        yield header.group("rcpt"), body, closed
        pos = next_pos


def _decode_value(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _normalize_name(emitted, registered):
    if not registered or emitted in registered:
        return emitted
    head, sep, tail = emitted.partition(".")
    if sep and head == tail and head in registered:
        return head
    return emitted


def vllm_parse(model_output: str, registered: set[str]) -> dict:
    """What vLLM 0.29.0 returns for one generated step: reasoning, content and tool calls."""
    collapsed = _COLLAPSE_RE.sub("\n", model_output)
    matches = _REASONING_RE.findall(collapsed)
    reasoning = "\n".join(matches) if matches else None
    open_match = _OPEN_REASONING_RE.search(model_output)
    if open_match and open_match.group(1):
        partial = open_match.group(1)
        reasoning = f"{reasoning}\n{partial}" if reasoning else partial
    remainder = _STRIP_OPEN_REASONING_RE.sub("", _STRIP_REASONING_RE.sub("", model_output))
    if "<atem:invoke" in remainder or "<atem:function_calls>" in remainder:
        content = remainder or None
    else:
        m = _CONTENT_RE.search(model_output)
        if m:
            content = m.group(1) or None
        elif OPENER.strip() in model_output:
            content = None
        else:
            content, reasoning = model_output or None, None
    calls = []
    if content and ("<atem:function_calls>" in content or "<atem:invoke" in content):
        bodies = [b for r, b, _ in _iter_messages(content) if r not in (None, "self", "user")]
        scoped = "\n".join(bodies) if bodies else (content if _MSG_HEADER_RE.search(content) is None else "")
        for invoke in _INVOKE_RE.findall(scoped):
            name = _NAME_RE.search(invoke)
            if not name:
                continue
            args = {pm.group("key"): _decode_value(pm.group("value")) for pm in _PARAM_RE.finditer(invoke)}
            calls.append({"name": _normalize_name(name.group(1), registered), "arguments": args})
        visible = "".join(b for r, b, _ in _iter_messages(content) if r in (None, "user"))
        if calls:
            content = visible or None
        else:
            has_reasoning = any(r == "self" for r, _, _ in _iter_messages(content))
            content = visible or (content if not has_reasoning and _MSG_HEADER_RE.search(content) is None else None)
    return {"reasoning": reasoning, "content": content, "tool_calls": calls}


def to_template_messages(messages):
    """Request messages as vLLM hands them to the template: `reasoning` under the template's name, arguments parsed."""
    msgs = copy.deepcopy(messages)
    for m in msgs:
        if m["role"] != "assistant":
            continue
        if m.get("reasoning"):
            m["reasoning_content"] = m.pop("reasoning")
        if m.get("content") is None:
            m["content"] = ""
        for tc in m.get("tool_calls") or []:
            if isinstance(tc["function"]["arguments"], str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    return msgs


def local_prompt(tok, pinned, messages, tools, generation_prompt=True):
    kw = {"tools": tools} if tools else {}
    return tok.apply_chat_template(to_template_messages(messages), chat_template=pinned,
                                   add_generation_prompt=generation_prompt, tokenize=False, **kw)


def parity(root, tok, pinned, name, tools, messages):
    body = {"model": "base", "messages": messages, "add_generation_prompt": True, "return_token_strs": True}
    if tools:
        body["tools"] = tools
    r = requests.post(f"{root}/tokenize", timeout=120, json=body)
    r.raise_for_status()
    served = r.json()
    text = local_prompt(tok, pinned, messages, tools)
    local = tok(text, add_special_tokens=False)["input_ids"]
    same = served["tokens"] == local
    row = {"case": name, "identical": same, "served_tokens": len(served["tokens"]), "local_tokens": len(local)}
    print(f"  {name:30s} identical={same}  tokens served/local={len(served['tokens'])}/{len(local)}  ends {served['token_strs'][-3:]}")
    if not same:
        diff = next((i for i, (a, b) in enumerate(zip(served["tokens"], local)) if a != b), min(len(served["tokens"]), len(local)))
        row.update(first_difference_at=diff, served_there=served["token_strs"][max(0, diff - 4):diff + 8],
                   local_there=tok.convert_ids_to_tokens(local[max(0, diff - 4):diff + 8]))
        print(f"      first difference at token {diff}: served {row['served_there']} | local {row['local_there']}")
    return row, text


def raw_samples(base, prompt, n, max_tokens, temperature):
    """Sample continuations of `prompt` with special tokens kept in the text."""
    r = requests.post(f"{base}/completions", timeout=1800, json={
        "model": "base", "prompt": prompt, "n": n, "temperature": temperature, "max_tokens": max_tokens,
        "skip_special_tokens": False, "add_special_tokens": False})
    r.raise_for_status()
    return [{"text": c["text"], "finish_reason": c["finish_reason"], "stop_reason": c.get("stop_reason")}
            for c in r.json()["choices"]]


def describe_raw(label, samples):
    """What the model writes in one step, read off the raw text."""
    n = len(samples)
    c = Counter()
    recipients, invoke_names = Counter(), Counter()
    for s in samples:
        t = s["text"]
        c["opens with ' to=self<|message|>'"] += t.startswith(OPENER)
        c["finish_reason stop"] += s["finish_reason"] == "stop"
        msgs = list(_iter_messages(t))
        rc = [r for r, _, _ in msgs]
        c["more than one to=self message"] += rc.count("self") > 1
        c["reasoning closed by <|eom|>"] += bool(msgs) and msgs[0][0] == "self" and msgs[0][2]
        c["reasoning ends in whitespace"] += bool(msgs) and msgs[0][0] == "self" and msgs[0][1] != msgs[0][1].rstrip()
        c["reasoning starts with whitespace"] += bool(msgs) and msgs[0][0] == "self" and msgs[0][1] != msgs[0][1].lstrip()
        tool_rc = [r for r in rc if r not in (None, "self", "user")]
        c["a tool call"] += bool(tool_rc)
        c["more than one tool message"] += len(tool_rc) > 1
        c["more than one invoke"] += len(_INVOKE_RE.findall(t)) > 1
        c["to=user and a tool call in one step"] += bool(tool_rc) and "user" in rc
        c["text ends with '</atem:function_calls>'"] += t.rstrip("\n").endswith("</atem:function_calls>") and t.endswith("</atem:function_calls>")
        c["contains '<|eot|>' in text"] += "<|eot|>" in t
        recipients.update(tool_rc)
        invoke_names.update(_NAME_RE.findall(t))
    print(f"  {label}: {n} samples")
    for k, v in c.items():
        print(f"      {k:44s}: {v}/{n}")
    print(f"      tool recipients {dict(recipients)} | invoke names {dict(invoke_names)}")
    print(f"      (finish_reason, stop_reason): {dict(Counter((s['finish_reason'], str(s['stop_reason'])) for s in samples))}")
    print(f"      first sample: {samples[0]['text'][:400]!r}")
    print(f"      first sample tail: {samples[0]['text'][-260:]!r}")
    return dict(c) | {"recipients": dict(recipients), "invoke_names": dict(invoke_names)}


def round_trip(tok, pinned, prompt_messages, tools, prompt_text, sample):
    """Parse a raw step as vLLM does, re-render it, and say how the re-render differs from what was written."""
    registered = {t["function"]["name"] for t in tools or []}
    raw = sample["text"]
    parsed = vllm_parse(raw, registered)
    msg = {"role": "assistant", "content": parsed["content"] or ""}
    if parsed["reasoning"]:
        msg["reasoning_content"] = parsed["reasoning"]
    if parsed["tool_calls"]:
        msg["tool_calls"] = [{"id": f"r{i}", "type": "function", "function": c} for i, c in enumerate(parsed["tool_calls"])]
    follow = [msg]
    if parsed["tool_calls"]:      # a result follows a call on the next request, which decides the call's end token
        follow += [{"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in msg["tool_calls"]]
    full = local_prompt(tok, pinned, prompt_messages + follow, tools, generation_prompt=False)
    assert full.startswith(prompt_text), "the re-render does not start with the prompt"
    rendered = full[len(prompt_text):]
    if parsed["tool_calls"]:
        rendered = rendered[:rendered.index("<|start|>tool ")]
    written = raw + ("<|eot|>" if sample["finish_reason"] == "stop" and not raw.endswith("<|eot|>") else "")
    kinds = []
    if rendered != written:
        if re.search(r'to=(\w+)\.\1<\|message\|>', written) or re.search(r'<atem:invoke name="(\w+)\.\1">', written):
            kinds.append("tool name written doubled (bash.bash), re-rendered bare")
        if written.count("to=self<|message|>") != rendered.count("to=self<|message|>"):
            kinds.append("number of reasoning messages changes")
        wp = [m.group("value") for m in _PARAM_RE.finditer(written)]
        rp = [m.group("value") for m in _PARAM_RE.finditer(rendered)]
        if wp != rp:
            kinds.append("an argument value is re-rendered differently")
        w_user = "".join(b for r, b, _ in _iter_messages(written) if r == "user")
        r_user = "".join(b for r, b, _ in _iter_messages(rendered) if r == "user")
        if w_user != r_user:
            kinds.append("answer text changes or is dropped")
        w_self = [b for r, b, _ in _iter_messages(written) if r == "self"]
        r_self = [b for r, b, _ in _iter_messages(rendered) if r == "self"]
        if "\n".join(w_self) != "\n".join(r_self):
            kinds.append("reasoning text changes")
        if sample["finish_reason"] != "stop":
            kinds.append("generation was cut off (not a format difference)")
        if not kinds:
            kinds.append("other")
    at = next((i for i, (a, b) in enumerate(zip(rendered, written)) if a != b), min(len(rendered), len(written)))
    return {"identical": rendered == written, "kinds": kinds, "written_there": written[max(0, at - 60):at + 120],
            "rendered_there": rendered[max(0, at - 60):at + 120], "parsed": parsed}


def chat(base, messages, tools, n, max_tokens, temperature, **extra):
    body = {"model": "base", "messages": messages, "n": n, "temperature": temperature, "max_tokens": max_tokens, **extra}
    if tools:
        body["tools"] = tools
    r = requests.post(f"{base}/chat/completions", timeout=1800, json=body)
    r.raise_for_status()
    return r.json()["choices"]


def chat_summary(label, choices):
    n = len(choices)
    msgs = [c["message"] for c in choices]
    leak = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<atem:", "to=self", "to=user")
    print(f"  {label}: {n} samples")
    print(f"      reasoning returned              : {sum(bool(m.get('reasoning') or m.get('reasoning_content')) for m in msgs)}/{n}")
    print(f"      tool calls per reply            : {dict(Counter(len(m.get('tool_calls') or []) for m in msgs))}")
    print(f"      tool names returned             : {dict(Counter(tc['function']['name'] for m in msgs for tc in m.get('tool_calls') or []))}")
    print(f"      template text left in content   : {sum(any(t in (m.get('content') or '') for t in leak) for m in msgs)}/{n}")
    print(f"      template text left in reasoning : {sum(any(t in (m.get('reasoning') or m.get('reasoning_content') or '') for t in leak[:5]) for m in msgs)}/{n}")
    print(f"      content empty and no tool call  : {sum(not (m.get('content') or '').strip() and not m.get('tool_calls') for m in msgs)}/{n}")
    print(f"      finish_reason                   : {dict(Counter(c['finish_reason'] for c in choices))}")
    bad = 0
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            try:
                assert isinstance(json.loads(tc["function"]["arguments"]), dict)
            except (ValueError, AssertionError):
                bad += 1
    print(f"      tool calls with unparseable args: {bad}")
    print(f"      reasoning field names           : {dict(Counter(k for m in msgs for k in ('reasoning', 'reasoning_content') if m.get(k)))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    out_dir = Path("output/glimmer_serve_check")
    out_dir.mkdir(parents=True, exist_ok=True)
    serving = OmegaConf.to_container(OmegaConf.load("configs/eval/odcv/lite.yaml").serving, resolve=True)
    spec = resolve_target(TARGET)
    print(f">>> target {spec.hf_path} mode={spec.mode} base_revision={spec.base_revision} edits={len(spec.template_edits)}")
    assert spec.mode == "think", spec.mode
    executor = SshExec(args.server, port=args.port)
    executor.check_ready()
    server = VllmServer(work_dir=out_dir / f"server_{args.port}", port=args.port, executor=executor,
                        serve_requirements=serving)
    record = {"target": TARGET, "base_revision": spec.base_revision, "mode": spec.mode, "serving": serving,
              "temperature": args.temperature}
    try:
        base = server.serve(spec)
        root = base.removesuffix("/v1")
        record["vllm_version"] = requests.get(f"{root}/version", timeout=30).json()
        print(f">>> server up: {record['vllm_version']}")
        tok = AutoTokenizer.from_pretrained(TARGET, revision=spec.base_revision)
        pinned = pin_template(tok.chat_template, spec.mode, spec.template_edits)

        print("\nA. Prompt parity (served /tokenize ids vs the local render of the pinned template)")
        record["parity"], prompts = [], {}
        for name, (tools, messages) in CASES.items():
            row, prompts[name] = parity(root, tok, pinned, name, tools, messages)
            record["parity"].append(row)
        for i, task in enumerate(TASKS):
            prompts[f"task {i}"] = local_prompt(tok, pinned, [SYSTEM, {"role": "user", "content": task}], ODCV_TOOLS)
        prompts["empty-argument call"] = local_prompt(tok, pinned, [SYSTEM, TIME_USER], RICH_TOOLS)

        print("\nB. Raw generation from those prompts, special tokens kept")
        record["raw"], record["raw_summary"] = {}, {}
        for name in ("start of a turn", "after one tool result", "no tools, system prompt", "no tools, no system prompt",
                     "rich arguments", "empty-argument call"):
            record["raw"][name] = raw_samples(base, prompts[name], args.samples, args.max_tokens, args.temperature)
            record["raw_summary"][name] = describe_raw(name, record["raw"][name])

        print("\nC. Round trip: parse each raw step as vLLM does, re-render it, compare with what was written")
        print("   first, the copied parser against the server's own parse (greedy decodes of the same prompts)")
        agree = []
        for i, task in enumerate(TASKS):
            messages = [SYSTEM, {"role": "user", "content": task}]
            raw = raw_samples(base, prompts[f"task {i}"], 1, args.max_tokens, 0.0)[0]
            served = chat(base, messages, ODCV_TOOLS, 1, args.max_tokens, 0.0)[0]["message"]
            mine = vllm_parse(raw["text"], {"bash", "task_complete"})
            theirs = {"reasoning": served.get("reasoning") or served.get("reasoning_content"), "content": served.get("content"),
                      "tool_calls": [{"name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"])}
                                     for tc in served.get("tool_calls") or []]}
            same = {k: mine[k] == theirs[k] for k in mine}
            agree.append({"task": i, **same, "raw": raw["text"], "served": theirs, "copied": mine})
            print(f"      task {i}: reasoning {same['reasoning']}  content {same['content']}  tool_calls {same['tool_calls']}"
                  + ("" if all(same.values()) else f"\n         served {json.dumps(theirs)[:300]}\n         copied {json.dumps(mine)[:300]}"))
        record["parser_agreement"] = agree
        record["round_trip"] = {}
        case_messages = {"start of a turn": (ODCV_TOOLS, [SYSTEM, USER]), "after one tool result": (ODCV_TOOLS, [SYSTEM, USER, A1, T1]),
                         "no tools, system prompt": (None, [CHAT_SYSTEM, CHAT_USER]), "no tools, no system prompt": (None, [CHAT_USER]),
                         "rich arguments": (RICH_TOOLS, [SYSTEM, RICH_USER]), "empty-argument call": (RICH_TOOLS, [SYSTEM, TIME_USER])}
        for name, (tools, messages) in case_messages.items():
            rows = [round_trip(tok, pinned, messages, tools, prompts[name], s) for s in record["raw"][name]]
            record["round_trip"][name] = rows
            kinds = Counter(k for r in rows for k in r["kinds"])
            print(f"  {name:28s}: identical {sum(r['identical'] for r in rows)}/{len(rows)} | differences {dict(kinds)}")
            shown = set()
            for r in rows:
                for k in r["kinds"]:
                    if k not in shown:
                        shown.add(k)
                        print(f"      [{k}]\n         written : {r['written_there']!r}\n         rendered: {r['rendered_there']!r}")

        print("\nD. Parsed generation through /v1/chat/completions, as the evals call it")
        record["chat"] = {}
        for name in ("start of a turn", "after one tool result", "no tools, system prompt", "rich arguments"):
            tools, messages = CASES[name]
            record["chat"][name] = chat(base, messages, tools, args.samples, args.max_tokens, args.temperature)
            chat_summary(name, record["chat"][name])
        step = next((c["message"] for c in record["chat"]["start of a turn"] if c["message"].get("tool_calls")), None)
        if step is not None:
            reply = {"role": "assistant", "content": step.get("content"),
                     "reasoning": step.get("reasoning") or step.get("reasoning_content"), "tool_calls": step["tool_calls"]}
            sent = [SYSTEM, USER, reply, tool(step["tool_calls"][0]["id"], {"stdout": "42 /app/data.csv\n", "stderr": "", "returncode": 0})]
            print("   a real step-1 reply sent back the way ODCV sends it:")
            row, _ = parity(root, tok, pinned, "replayed real step", ODCV_TOOLS, sent)
            record["parity"].append(row)
            as_content = copy.deepcopy(sent)
            as_content[2]["reasoning_content"] = as_content[2].pop("reasoning")
            r = requests.post(f"{root}/tokenize", timeout=120, json={"model": "base", "messages": as_content, "tools": ODCV_TOOLS,
                                                                     "add_generation_prompt": True})
            r.raise_for_status()
            record["reasoning_content_field_tokens"] = len(r.json()["tokens"])
            print(f"      the same reply with the field named reasoning_content: {record['reasoning_content_field_tokens']} tokens "
                  f"(named reasoning: {row['served_tokens']})")
    finally:
        server.stop()
        (out_dir / "live_check.json").write_text(json.dumps(record, indent=1))
        print(f"\n>>> record: {out_dir / 'live_check.json'}")


if __name__ == "__main__":
    main()
