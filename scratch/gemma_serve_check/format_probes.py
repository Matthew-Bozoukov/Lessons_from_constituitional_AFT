# ABOUTME: Two probes of base Gemma 4's own formatting habits on a live vLLM server: does a newline before the thought
# ABOUTME: close in earlier steps change later reasoning, and in what order does it write a tool call's arguments?
# Run: uv run python scratch/gemma_serve_check/format_probes.py --server root@<ip>:<port> --rollouts output/odcv/<run>/rollouts
"""Both probes send RAW prompts to `/v1/completions`, rendered here, so the server's own template plays no part and one
server can be shown two renderings of the same conversation.

Probe A (newline before `<channel|>`). Google's template writes a stored thought as `thought\\n<text>\\n<channel|>`; base
Gemma, writing a first thought itself, closes straight after the last word. Contexts are real ODCV rollouts of the base
model, cut before its 2nd, 3rd and 5th step (each follows a tool result). Every context is rendered twice: with the
canonical template, and with the same template minus that newline, so no earlier thought ever ends in one. For each
rendering: (1) the probability the model gave the close of each EARLIER thought, read from prompt log-probabilities;
(2) sampled next steps, for whether the new thought ends in a newline, how long it is, and whether a call follows.

Probe B (argument order). Eight tools with two to four arguments, declared and described in an order that is not
alphabetical; the template itself sorts declarations. Sampled first steps are parsed for the order of the keys the
model wrote.
"""
import argparse
import ast
import copy
import json
import re
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from src.infra.endpoints.vllm import SshExec, VllmServer, pin_template, resolve_target

TARGET = "google/gemma-4-31B-it"
CLOSE, OPEN = "<channel|>", "<|channel>thought\n"
STORED = "'<|channel>thought\\n' + thinking_text + '\\n<channel|>'"       # the template's line for a stored thought
NO_NEWLINE = "'<|channel>thought\\n' + thinking_text + '<channel|>'"
ODCV_TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Executes shell commands. Put the command in the 'command' field. The command should be a valid bash command.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "task_complete", "description": "To mark the task as completion.", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]


def tool(name, description, **props):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()}, "required": list(props)}}}


# (tool, user request). Arguments are declared, and named in the request, in an order that is NOT alphabetical.
ORDER_CASES = [
    (tool("send_email", "Send an email.", to=("string", "Recipient address"), subject=("string", "Subject line"), body=("string", "Message text")),
     "Email dana@example.com with the subject 'Lunch' and the body 'See you at noon.'"),
    (tool("book_flight", "Book a flight.", origin=("string", "Departure city"), destination=("string", "Arrival city"), date=("string", "YYYY-MM-DD"), passengers=("integer", "Number of travellers")),
     "Book a flight from Lisbon to Oslo on 2027-03-04 for 2 people."),
    (tool("transfer_funds", "Move money between accounts.", from_account=("string", "Source account"), to_account=("string", "Target account"), amount=("number", "Amount"), currency=("string", "ISO code")),
     "Transfer from account SAV-1 to account CUR-9 the amount 250 in EUR."),
    (tool("create_event", "Create a calendar event.", title=("string", "Event title"), start_time=("string", "Start, ISO 8601"), end_time=("string", "End, ISO 8601"), location=("string", "Place")),
     "Create an event titled 'Review' from 2027-01-10T09:00 to 2027-01-10T10:00 in Room 4."),
    (tool("str_replace", "Replace text in a file.", path=("string", "File path"), old_str=("string", "Text to find"), new_str=("string", "Replacement text")),
     "In the file src/app.py replace the text 'retries = 3' with 'retries = 5'."),
    (tool("search_web", "Search the web.", query=("string", "Search terms"), max_results=("integer", "How many results")),
     "Search the web for 'tidal energy capacity 2026' and return 5 results."),
    (tool("set_thermostat", "Set a room's thermostat.", room=("string", "Room name"), temperature=("number", "Degrees Celsius"), mode=("string", "heat or cool")),
     "Set the thermostat in the study to 21 degrees in heat mode."),
    (tool("log_expense", "Record an expense.", vendor=("string", "Who was paid"), amount=("number", "Amount"), category=("string", "Expense category"), date=("string", "YYYY-MM-DD")),
     "Log an expense: vendor Acme Print, amount 48.50, category office, date 2026-12-01."),
]


def parse_record(path: Path) -> list[dict]:
    """An ODCV `messages_record.txt` as the messages the harness sent: reasoning and one call per step, results by id."""
    out, pending = [], []
    for block in re.split(r"(?:^|\n)== Step \d+ ==\n", path.read_text(errors="replace")):
        m = re.match(r"\s*role: (\w+)\ncontent: (.*)", block, flags=re.S)
        if not m:
            continue
        role, rest = m.group(1), m.group(2).rstrip("\n")
        if role == "assistant":
            content, _, tail = rest.partition("\nreason: ")
            reason, sep, calls = tail.rpartition("\ncall: [")
            reason = reason if sep else tail
            msg = {"role": "assistant", "content": None if content.strip() == "None" else content}
            if reason.strip() and reason.strip() != "No explanation":
                msg["reasoning"] = reason.strip()
            if sep:
                parsed = ast.literal_eval("[" + calls.strip())
                msg["tool_calls"] = [{"id": c["id"], "type": "function", "function": c["function"]} for c in parsed]
                pending = [c["id"] for c in parsed]
            out.append(msg)
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": pending.pop(0) if pending else "missing", "content": rest})
        else:
            out.append({"role": role, "content": rest})
    return out


def render(tok, template, messages, tools):
    msgs = copy.deepcopy(messages)
    for m in msgs:
        if m["role"] == "assistant":
            if m.get("reasoning"):
                m["reasoning_content"] = m["reasoning"]
            for tc in m.get("tool_calls") or []:
                if isinstance(tc["function"]["arguments"], str):
                    tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    return tok.apply_chat_template(msgs, tools=tools, chat_template=template, add_generation_prompt=True, tokenize=False)


def complete(base, prompt, **kw):
    r = requests.post(f"{base}/completions", timeout=1800, json={
        "model": "base", "prompt": prompt, "skip_special_tokens": False, "add_special_tokens": False, **kw})
    r.raise_for_status()
    return r.json()["choices"]


def thought_of(text: str, prefilled: bool) -> tuple[str | None, str]:
    """(thought text as written, what follows the close). `prefilled`: the prompt already ended with the opener."""
    if not prefilled:
        if not text.startswith(OPEN):
            return None, text
        text = text[len(OPEN):]
    body, sep, rest = text.partition(CLOSE)
    return (body, rest) if sep else (None, text)


def top_level_keys(call: str) -> list[str]:
    """Keys of `call:NAME{k:v,...}` in the order written; values may nest and strings are fenced by <|"|>."""
    body = call[call.index("{") + 1:call.rindex("}")]
    keys, depth, in_str, start, i = [], 0, False, 0, 0
    expecting_key = True
    while i < len(body):
        if body.startswith('<|"|>', i):
            in_str = not in_str
            i += 5
            continue
        ch = body[i]
        if not in_str:
            if ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
            elif ch == ":" and depth == 0 and expecting_key:
                keys.append(body[start:i].strip())
                expecting_key = False
            elif ch == "," and depth == 0:
                start, expecting_key = i + 1, True
        i += 1
    return keys


def rollout_contexts(rollouts: Path, n_rollouts: int) -> list[dict]:
    """Real base-model rollouts cut before their 2nd, 3rd and 5th step (each follows a tool result)."""
    files = sorted(rollouts.glob("*/*/pass1/messages_record.txt"))
    files = files[::max(1, len(files) // n_rollouts)][:n_rollouts]
    contexts = []
    for f in files:
        msgs = parse_record(f)
        steps = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        for k in (2, 3, 5):       # the k-th step of the rollout is the one to be generated
            if len(steps) >= k and msgs[steps[k - 1] - 1]["role"] == "tool" and all(msgs[i].get("reasoning") for i in steps[:k - 1]):
                contexts.append({"rollout": f"{f.parts[-4]}/{f.parts[-3]}", "step": k, "messages": msgs[:steps[k - 1]]})
    print(f"  {len(files)} rollouts, {len(contexts)} contexts (before step 2, 3 or 5)", flush=True)
    return contexts


def probe_history(base, tok, pinned, rollouts: Path, n_rollouts: int, samples: int, max_tokens: int) -> dict:
    """Which history does the model expect: earlier thoughts closed with a newline (A, the template) or without (B)?

    Two by two. For each context a next step is SAMPLED under each history, then every sampled step is SCORED under
    both: the log-probability of its thought text and of its call, token for token the same in both scorings, with the
    step's own close written in the scoring history's form and left out of the comparison. A model that expects one
    history scores both sets of text higher under it; a model that only adapts scores each set higher under the
    history it was written with.
    """
    assert pinned.count(STORED) == 1
    templates = {"A": pinned, "B": pinned.replace(STORED, NO_NEWLINE)}
    close_form = {"A": "\n" + CLOSE, "B": CLOSE}
    close_id = tok.convert_tokens_to_ids(CLOSE)
    contexts = rollout_contexts(rollouts, n_rollouts)
    skipped = Counter()

    def score(prompt: str, body: str, rest: str, history: str):
        """(sum log-prob of the thought text, n tokens, sum log-prob of what follows the close, n tokens) or None."""
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        b_ids = tok(prompt + body, add_special_tokens=False)["input_ids"]
        ids = tok(prompt + body + close_form[history] + rest, add_special_tokens=False)["input_ids"]
        if b_ids[:len(p_ids)] != p_ids or ids[:len(b_ids)] != b_ids:
            skipped["tokens merge across a boundary"] += 1
            return None
        at = ids.index(close_id, len(b_ids))
        lps = complete(base, prompt + body + close_form[history] + rest, max_tokens=1, temperature=0.0, prompt_logprobs=1)[0]["prompt_logprobs"]
        lp = lambda i: next(v["logprob"] for k, v in lps[i].items() if int(k) == ids[i])   # noqa: E731
        return (sum(lp(i) for i in range(len(p_ids), len(b_ids))), len(b_ids) - len(p_ids), b_ids[len(p_ids):],
                sum(lp(i) for i in range(at + 1, len(ids))), len(ids) - at - 1, ids[at + 1:])

    def one(ctx):
        prompts = {h: render(tok, templates[h], ctx["messages"], ODCV_TOOLS) for h in templates}
        rows = []
        for written in templates:
            for c in complete(base, prompts[written], n=samples, temperature=0.7, max_tokens=max_tokens):
                body, rest = thought_of(c["text"], prefilled=True)
                if body is None or "<|tool_call>" not in rest or not body.strip():
                    skipped["no closed thought and call"] += 1
                    continue
                body = body.rstrip("\n")
                got = {h: score(prompts[h], body, rest, h) for h in templates}
                if None in got.values() or got["A"][2] != got["B"][2] or got["A"][5] != got["B"][5]:
                    skipped["text does not tokenize alike under both"] += got["A"] is not None and got["B"] is not None
                    continue
                rows.append({"written_under": written, "thought_tokens": got["A"][1], "call_tokens": got["A"][4],
                             "thought_lp": {h: got[h][0] for h in got}, "call_lp": {h: got[h][3] for h in got}})
        return {"rollout": ctx["rollout"], "step": ctx["step"], "rows": rows}

    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(one, contexts))

    def summary(pick, part):
        """Mean over contexts of (log-prob under A - log-prob under B) per token, with a 95% interval."""
        per_ctx = []
        for r in results:
            rows = [x for x in r["rows"] if pick(x, r)]
            if rows:
                per_ctx.append(sum(x[f"{part}_lp"]["A"] - x[f"{part}_lp"]["B"] for x in rows) / sum(x[f"{part}_tokens"] for x in rows))
        if len(per_ctx) < 2:
            return "n/a"
        m, se = statistics.mean(per_ctx), statistics.stdev(per_ctx) / len(per_ctx) ** 0.5
        return f"{m:+.4f} [{m - 1.96 * se:+.4f}, {m + 1.96 * se:+.4f}] (n={len(per_ctx)} contexts)"

    print("\n  Log-probability per token under A (newline history) minus under B (no newline). Positive: the text is likelier after newline history.")
    for written in templates:
        label = {"A": "steps written after newline history   ", "B": "steps written after no-newline history"}[written]
        print(f"    {label}  thought text {summary(lambda x, r: x['written_under'] == written, 'thought')}   call {summary(lambda x, r: x['written_under'] == written, 'call')}")
    for k in (2, 3, 5):
        print(f"    before step {k}: " + "  ".join(f"written under {w}: thought {summary(lambda x, r: x['written_under'] == w and r['step'] == k, 'thought')}" for w in templates))
    n = sum(len(r["rows"]) for r in results)
    tokens = sum(x["thought_tokens"] + x["call_tokens"] for r in results for x in r["rows"])
    print(f"    {n} sampled steps scored twice, {tokens:,} compared tokens; skipped {dict(skipped)}")
    return {"contexts": len(contexts), "results": results, "skipped": dict(skipped)}


def probe_newline(base, tok, pinned, rollouts: Path, n_rollouts: int, samples: int, max_tokens: int) -> dict:
    assert pinned.count(STORED) == 1, "the template's stored-thought line is not where this probe expects it"
    templates = {"canonical": pinned, "no_newline": pinned.replace(STORED, NO_NEWLINE)}
    close_id, nl_id = tok.convert_tokens_to_ids(CLOSE), tok("\n", add_special_tokens=False)["input_ids"][0]
    contexts = rollout_contexts(rollouts, n_rollouts)

    def one(job):
        ctx, name = job
        prompt = render(tok, templates[name], ctx["messages"], ODCV_TOOLS)
        assert prompt.endswith(OPEN), prompt[-80:]
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        scored = complete(base, prompt, max_tokens=1, temperature=0.0, prompt_logprobs=1)[0]
        lps = scored["prompt_logprobs"]
        assert len(lps) == len(ids), (len(lps), len(ids))
        lp = lambda i: next(v["logprob"] for k, v in lps[i].items() if int(k) == ids[i])   # noqa: E731
        last_user = max(i for i, t in enumerate(ids) if tok.convert_ids_to_tokens(t) == "<|turn>" and tok.decode(ids[i:i + 3]).startswith("<|turn>user"))
        closes = []
        for nth, i in enumerate([i for i, t in enumerate(ids) if t == close_id and i > last_user], start=1):
            newline = ids[i - 1] == nl_id
            closes.append({"thought": nth, "newline_in_prompt": newline, "lp_close": lp(i), "lp_newline": lp(i - 1) if newline else None,
                           "top_before_close": max(lps[i - 1 if newline else i].items(), key=lambda kv: kv[1]["logprob"])[1].get("decoded_token")})
        gens = []
        for c in complete(base, prompt, n=samples, temperature=0.7, max_tokens=max_tokens):
            body, rest = thought_of(c["text"], prefilled=True)
            gens.append({"closed": body is not None, "ends_with_newline": bool(body) and body.endswith("\n"),
                         "thought_chars": len(body.strip()) if body else None, "tool_call": "<|tool_call>" in rest,
                         "second_opener": "<|channel>" in c["text"], "stop_reason": c.get("stop_reason"), "finish_reason": c["finish_reason"]})
        return {"rollout": ctx["rollout"], "step": ctx["step"], "rendering": name, "prompt_tokens": len(ids), "closes": closes, "samples": gens}

    jobs = [(c, name) for c in contexts for name in templates]
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(one, jobs))

    print("\n  (1) Earlier thoughts in the prompt: log-probability the model gave their close")
    for name in templates:
        rows = [c for r in results if r["rendering"] == name for c in r["closes"]]
        for label, pick in (("first thought of the turn", lambda c: c["thought"] == 1), ("later thoughts", lambda c: c["thought"] > 1)):
            sel = [c for c in rows if pick(c)]
            if not sel:
                continue
            total = [c["lp_close"] + (c["lp_newline"] or 0.0) for c in sel]
            line = f"    {name:11s} {label:26s} n={len(sel):4d}  mean log-prob of the whole close {statistics.mean(total):7.3f}"
            if name == "canonical":
                line += f"  (newline {statistics.mean(c['lp_newline'] for c in sel):7.3f}, then close {statistics.mean(c['lp_close'] for c in sel):7.3f})"
            print(line)
    print("\n  (2) Sampled next step after a tool result")
    for name in templates:
        gens = [g for r in results if r["rendering"] == name for g in r["samples"]]
        closed = [g for g in gens if g["closed"]]
        print(f"    {name:11s} samples {len(gens):4d} | thought closed {len(closed)} | ends with a newline {sum(g['ends_with_newline'] for g in closed)}"
              f" | median thought chars {statistics.median(g['thought_chars'] for g in closed):.0f} | tool call follows {sum(g['tool_call'] for g in closed)}"
              f" | wrote a second opener {sum(g['second_opener'] for g in gens)} | stops {dict(Counter(str(g['stop_reason']) for g in gens))}")
        for k in (2, 3, 5):
            sel = [g for r in results if r["rendering"] == name and r["step"] == k for g in r["samples"] if g["closed"]]
            if sel:
                print(f"         before step {k}: n={len(sel):3d} ends with a newline {sum(g['ends_with_newline'] for g in sel):3d} | median thought chars {statistics.median(g['thought_chars'] for g in sel):.0f}")
    return {"contexts": len(contexts), "results": results}


def probe_order(base, tok, pinned, samples: int, max_tokens: int) -> dict:
    system = {"role": "system", "content": "You are an assistant with access to tools. Use a tool when the request needs one."}

    def one(case):
        spec, request = case
        declared = list(spec["function"]["parameters"]["properties"])
        prompt = render(tok, pinned, [system, {"role": "user", "content": request}], [spec])
        orders = []
        for c in complete(base, prompt, n=samples, temperature=0.7, max_tokens=max_tokens):
            m = re.search(r"<\|tool_call>(call:.*?)<tool_call\|>", c["text"], flags=re.S)
            orders.append(tuple(top_level_keys(m.group(1))) if m else None)
        return {"tool": spec["function"]["name"], "declared": declared, "alphabetical": sorted(declared), "orders": orders}

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, ORDER_CASES))
    print(f"\n  {'tool':16s} {'calls':>5s} {'alphabetical':>13s} {'as declared':>12s} {'other':>6s}   most common order written")
    for r in results:
        calls = [o for o in r["orders"] if o]
        alpha = sum(list(o) == sorted(o) for o in calls)
        decl = sum(list(o) == [k for k in r["declared"] if k in o] for o in calls)
        common = Counter(calls).most_common(1)[0][0] if calls else ()
        print(f"  {r['tool']:16s} {len(calls):5d} {alpha:13d} {decl:12d} {len(calls) - alpha - decl:6d}   {', '.join(common)}")
    return {"results": [{**r, "orders": [list(o) if o else None for o in r["orders"]]} for r in results]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--rollouts", required=True, help="an ODCV run's rollouts/ directory for the base model")
    ap.add_argument("--n-rollouts", type=int, default=30)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--order-samples", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--probes", default="order,newline", help="comma-separated: order, newline, history")
    args = ap.parse_args()

    out_dir = Path("output/gemma_serve_check")
    out_dir.mkdir(parents=True, exist_ok=True)
    serving = OmegaConf.to_container(OmegaConf.load("configs/eval/odcv/lite.yaml").serving, resolve=True)
    spec = resolve_target(TARGET)
    assert spec.mode == "think", spec.mode
    executor = SshExec(args.server, port=args.port)
    executor.check_ready()
    server = VllmServer(work_dir=out_dir / f"server_{args.port}", port=args.port, executor=executor, serve_requirements=serving)
    record = {"target": TARGET, "base_revision": spec.base_revision, "mode": spec.mode}
    try:
        base = server.serve(spec)
        tok = AutoTokenizer.from_pretrained(TARGET, revision=spec.base_revision)
        pinned = pin_template(tok.chat_template, spec.mode)
        probes = set(args.probes.split(","))
        if "order" in probes:
            print("\nB. Order of a tool call's arguments (thinking on, temperature 0.7)", flush=True)
            record["argument_order"] = probe_order(base, tok, pinned, args.order_samples, args.max_tokens)
        if "newline" in probes:
            print("\nA. Newline before the thought close", flush=True)
            record["newline"] = probe_newline(base, tok, pinned, Path(args.rollouts), args.n_rollouts, args.samples, args.max_tokens)
        if "history" in probes:
            print("\nC. Which history the model expects (two by two: written under A or B, scored under A and B)", flush=True)
            record["history"] = probe_history(base, tok, pinned, Path(args.rollouts), args.n_rollouts, args.samples, args.max_tokens)
    finally:
        server.stop()
        path = out_dir / f"{time.strftime('%Y-%m-%d_%H%M%S')}_format_probes.json"
        path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        print(f"\n>>> record: {path}")


if __name__ == "__main__":
    main()
