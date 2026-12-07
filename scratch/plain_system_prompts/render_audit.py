# ABOUTME: Audits how the rows of the 2026-11-30 mixes turn into training text: what the trainer's table loader changes, what the
# ABOUTME: renderer drops, and whether every tool call, tool definition and message survives. Run: uv run python -m scratch.plain_system_prompts.render_audit
"""Rendering audit of the 2026-11-30 plain mix and its eight arms (reads the Hub, changes nothing).

For every row it compares three things: the row as written in mixture.jsonl (Python's json), the text render_chat makes
from that, and the text the trainer makes today (HF's json loader, then render_chat). It then reads each rendered tool
call, tool definition and tool result back out of the text and checks it against the row.
"""
import collections
import hashlib
import json
import re

from datasets import load_dataset
from dotenv import load_dotenv
from transformers import AutoTokenizer

from src.infra.huggingface import resolve_dataset
from src.model_profile import model_profile, render_chat

QWEN = "Qwen/Qwen3.6-27B"
MIXES = ["plain", "da-5", "da-15-a", "da-15-b", "da-15-c", "da-25", "da-tools-15-a", "da-tools-15-b", "da-tools-15-c"]
CALL = re.compile(r"<tool_call>\n<function=([^>\n]+)>\n(.*?)</function>\n</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>\n", re.S)
RESPONSE = re.compile(r"<tool_response>\n(.*?)\n</tool_response>", re.S)


def nulls(value, path=""):
    """Paths of explicit nulls that sit as dict values (what the renderer drops)."""
    if isinstance(value, dict):
        for k, v in value.items():
            if v is None:
                yield f"{path}.{k}"
            else:
                yield from nulls(v, f"{path}.{k}")
    elif isinstance(value, list):
        for v in value:
            yield from nulls(v, path + "[]")


def main() -> None:
    load_dotenv(".env")
    profile = model_profile(QWEN)
    tok = AutoTokenizer.from_pretrained(QWEN, revision=profile.revision)
    render = lambda r: render_chat(tok, r["messages"], r.get("tools"), render_kwargs=profile.render_kwargs)  # noqa: E731
    seen, c, examples = set(), collections.Counter(), collections.defaultdict(list)
    note = lambda kind, text: len(examples[kind]) < 4 and examples[kind].append(text)  # noqa: E731
    for name in MIXES:
        path, ref = resolve_dataset(f"dougalldeepmind/2026-11-30-{name}-mix", None, None)
        direct = [json.loads(line) for line in open(path, encoding="utf-8").read().split("\n") if line]
        loaded = load_dataset("json", data_files=path, split="train")
        assert len(direct) == len(loaded)
        diff = collections.Counter()
        for d, l in zip(direct, loaded):
            a, b = render(d), render(l)
            if a == b:
                continue
            al, bl = a.split("\n"), b.split("\n")
            kind = "line count changed"
            if len(al) == len(bl):
                kinds = set()
                for u, v in zip(al, bl):
                    if u == v:
                        continue
                    try:
                        kinds.add("a number re-spelt" if json.loads(u) != json.loads(v) or not u.startswith("{") else "tool definition keys reordered")
                    except ValueError:
                        kinds.add("other text changed")
                    note(f"loader:{name}", f"{u[:120]!r} -> {v[:120]!r}")
                kind = " + ".join(sorted(kinds))
            diff[kind] += 1
        print(f"{name:14} {len(direct):5} rows @ {ref['revision'][:8]} | rows the trainer's loader renders differently: {sum(diff.values())} {dict(diff)}", flush=True)
        for row in direct:
            h = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            c["distinct rows"] += 1
            text = render(row)
            # explicit nulls in the data as written
            for m in row["messages"]:
                for call in m.get("tool_calls") or []:
                    for p in nulls(call["function"]["arguments"]):
                        c["explicit null in a tool-call argument"] += 1
                        note("null argument", f"{row['source']} {call['function']['name']}{p}")
            for t in row.get("tools") or []:
                for p in nulls(t):
                    c["explicit null in a tool definition"] += 1
                    note("null in tool definition", f"{row['source']} {t['function']['name']}{p}")
            # every tool call, read back out of the rendered text
            want = [call["function"] for m in row["messages"] for call in (m.get("tool_calls") or [])]
            got = CALL.findall(text)
            got = got[1:] if got and got[0][0] == "example_function_name" else got
            c["tool calls"] += len(want)
            if len(got) != len(want):
                c["rows whose tool calls could not be read back one for one"] += 1
                continue
            for fn, (gname, body) in zip(want, got):
                args = fn["arguments"] if isinstance(fn["arguments"], dict) else json.loads(fn["arguments"])
                back = dict(PARAM.findall(body))
                if gname != fn["name"]:
                    c["tool name differs"] += 1
                for k, v in args.items():
                    c["arguments"] += 1
                    if v is None:
                        c["argument dropped because its value is null"] += k not in back
                        continue
                    if k not in back:
                        c["argument missing from the text"] += 1
                        note("missing argument", f"{row['source']} {fn['name']}.{k} = {str(v)[:60]!r}")
                        continue
                    ok = back[k] == v if isinstance(v, str) else (lambda s: json.loads(s) == v)(back[k]) if not isinstance(v, str) else False
                    if not ok:
                        c["argument value differs after rendering"] += 1
                        note("argument differs", f"{row['source']} {fn['name']}.{k}: {str(v)[:70]!r} -> {back[k][:70]!r}")
                    c[f"argument type {type(v).__name__}"] += 1
            # tool definitions, read back out of the tool block
            if row.get("tools"):
                block = text.split("<tools>\n", 1)[1].split("\n</tools>", 1)[0].split("\n")
                c["tool definitions"] += len(row["tools"])
                for t, line in zip(row["tools"], block):
                    back = json.loads(line)
                    if back != t:
                        c["tool definition differs after rendering"] += 1
                        note("tool definition differs", f"{row['source']} {t['function']['name']}")
                c["rows with non-ASCII in the tool block written as escapes"] += bool(re.search(r"\\u[0-9a-f]{4}", "\n".join(block)))
            # tool results and message text
            results = [m.get("content") or "" for m in row["messages"] if m["role"] == "tool"]
            back = RESPONSE.findall(text)
            c["tool results"] += len(results)
            c["tool results that differ after rendering"] += sum(a != b for a, b in zip(results, back)) + abs(len(results) - len(back))
            last_user = max(i for i, m in enumerate(row["messages"]) if m["role"] == "user")
            for i, m in enumerate(row["messages"]):
                if m["role"] in ("system", "user", "assistant") and (m.get("content") or "").strip():
                    c["message texts"] += 1
                    c["message text not found word for word in the render"] += m["content"].strip() not in text
                if m.get("reasoning_content"):
                    c["reasoning traces"] += 1
                    c["reasoning not found word for word in the render"] += m["reasoning_content"].strip() not in text
                    c["reasoning present on a turn before the last user message"] += i < last_user
            c["rows with a trained tool-call turn that has no reasoning"] += any(
                m["role"] == "assistant" and m.get("tool_calls") and not m.get("reasoning_content") for m in row["messages"][last_user:])
    print("\n=== over the distinct rows of all nine mixes")
    for k, v in c.items():
        print(f"  {v:7,}  {k}")
    for kind, ex in examples.items():
        print(f"\n  examples, {kind}:")
        for e in ex:
            print("    ", e)


if __name__ == "__main__":
    main()
