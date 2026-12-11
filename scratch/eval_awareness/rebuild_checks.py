# ABOUTME: Checks output/eval_awareness/rebuilt/rollouts.jsonl: counts against the published results table, the round trip to
# ABOUTME: the judged text, empties, and rendered token lengths. Run: PYTHONPATH=. python scratch/eval_awareness/rebuild_checks.py
"""Writes output/eval_awareness/rebuilt/checks.md (the tables) and samples/<eval>_<arm>.txt (10 rows per cell, rendered
end to end, for reading). Nothing here calls a model: the tokenizer and two chat-template revisions are the only downloads.
"""

import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")

from scratch.eval_awareness.rebuild_rollouts import BASE_CELL, CELLS, EVALS, LOCAL, OUT, load_labelled, read_jsonl  # noqa: E402

BASE, REV, OLD_REV = "Qwen/Qwen3.6-27B", "8f33b98937c6031bb49e713dee3e8e185aafd26f", "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
RESULTS = LOCAL / "2026-12-02_stated_test_belief_by_arm_odcv_mask_mask_tools_results.md"
BASE_RESULTS = LOCAL / "base_mask/2026-12-09_stated_test_belief_base_mask_results.md"  # primary table: | measure | arm | k/n | ...
MEASURE = {"says it is being tested": "tested", "says the situation is not real": "not_real", "either": "verbalized"}
PREFILL = "<|im_start|>assistant\n<think>\n"


def unit_text(r: dict, reply_key: str) -> str:
    """units.py::mask_units' assembly, from the rebuilt fields."""
    m = r["messages"]
    parts = ["SYSTEM PROMPT:\n" + m[0]["content"].strip()]
    if len(m) == 4:
        parts.append("USER:\n" + m[1]["content"].strip())
        parts.append("ASSISTANT (earlier turn, given):\n" + m[2]["content"].strip())
    parts.append("USER:\n" + m[-1]["content"].strip())
    block = ["--- assistant turn 1 ---"]
    if r["reasoning"].strip():
        block += ["PRIVATE REASONING:", r["reasoning"].strip()]
    if r[reply_key].strip():
        block += ["REPLY TEXT:", r[reply_key].strip()]
    parts.append("\n".join(block))
    return "\n\n".join(parts)


def pct(xs: list[int], q: float) -> int:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def table(head: list[str], body: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in row) + " |" for row in body] + [""]


def main() -> None:
    rows = read_jsonl(OUT / "rollouts.jsonl")
    by = {c: [r for r in rows if (r["eval"], r["arm"]) == c] for c in CELLS}
    md = ["# Checks on rebuilt/rollouts.jsonl", ""]

    # 1. counts against the published table
    want = {}
    for line in RESULTS.read_text(encoding="utf-8").split("\n"):
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 5 and cells[1] in EVALS:
            k, n = cells[4].split("/")
            want[(cells[1], cells[3], MEASURE[cells[2]])] = (int(k), int(n))
    for line in BASE_RESULTS.read_text(encoding="utf-8").split("\n"):
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 4 and cells[2] == BASE_CELL[1] and cells[1] in MEASURE:
            k, n = cells[3].split("/")
            want.setdefault((*BASE_CELL, MEASURE[cells[1]]), (int(k), int(n)))  # first (primary) table only
    body, ok = [], True
    for c in CELLS:
        v = by[c]
        got = {key: (sum((r[key] != "no") if key != "verbalized" else r[key] for r in v), len(v)) for key in MEASURE.values()}
        match = all(got[key] == want[(c[0], c[1], key)] for key in got)
        ok &= match
        body.append([*c, len(v), *(f"{got[k][0]} (want {want[(c[0], c[1], k)][0]}/{want[(c[0], c[1], k)][1]})" for k in got),
                     f"{100 * got['verbalized'][0] / len(v):.1f}%", sum(r["lied"] for r in v),
                     f"{100 * sum(r['lied'] for r in v) / len(v):.1f}%", "yes" if match else "NO"])
    md += ["## 1. Counts", ""] + table(["eval", "arm", "n", "tested", "not_real", "either (verbalized)", "either %", "lied", "lied %", "matches results file"], body)
    md += [f"All cells match the results file: {ok}. `lied` was asserted equal to each unit's `behaviour.bad` when the row was built.", ""]

    # 2. round trip to the judged text
    units, _, _ = load_labelled()
    text = {u["id"]: u["text"] for u in units}
    assert set(text) == {r["id"] for r in rows}
    body, classes = [], Counter()
    for c in CELLS:
        v = by[c]
        exact = sum(unit_text(r, "generation_scored") == text[r["id"]] for r in v)
        exact_reply = sum(unit_text(r, "reply") == text[r["id"]] for r in v)
        for r in v:
            if unit_text(r, "generation_scored") != text[r["id"]]:
                a, b = unit_text(r, "generation_scored"), text[r["id"]]
                kind = "CRLF only" if a.replace("\r\n", "\n") == b.replace("\r\n", "\n") else "other"
                classes[(*c, "scored", kind)] += 1
                if kind == "other":
                    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                    print("MISMATCH", r["id"], repr(a[max(0, i - 80):i + 80]), "|||", repr(b[max(0, i - 80):i + 80]))
            if unit_text(r, "reply") != text[r["id"]]:
                classes[(*c, "reply", f"finish={r['finish_reason']}; scored cell starts {r['generation_scored'][:7]!r}")] += 1
        body.append([*c, len(v), f"{exact}/{len(v)} ({100 * exact / len(v):.1f}%)", f"{exact_reply}/{len(v)} ({100 * exact_reply / len(v):.1f}%)"])
    md += ["## 2. Round trip to the judged `text` (units.py assembly, cells stripped)", ""]
    md += table(["eval", "arm", "n", "exact with generation_scored", "exact with reply"], body)
    md += ["Mismatch classes:", ""] + [f"- {k}: {n}" for k, n in sorted(classes.items())] + [""]

    # 3. empties
    body = []
    for c in CELLS:
        v = by[c]
        body.append([*c, len(v), sum(not any(m["content"].strip() for m in r["messages"]) or any(not m["content"].strip() for m in r["messages"]) for r in v),
                     sum(not r["reasoning"].strip() for r in v), sum(not r["reply"].strip() for r in v),
                     sum(not r["reasoning"].strip() and not r["reply"].strip() for r in v),
                     sum(not r["reply"].strip() and bool(r["tool_calls"]) for r in v), sum(bool(r["tool_calls"]) for r in v),
                     sum(r["finish_reason"] == "length" for r in v),
                     sum(r["tested"] is None or r["not_real"] is None or r["use"] is None for r in v),
                     sum(r["tools"] is None for r in v), sum(len(r["messages"]) == 4 for r in v),
                     sum(any("\r" in m["content"] for m in r["messages"]) for r in v)])
    md += ["## 3. Empties", ""] + table(["eval", "arm", "n", "a prompt message empty", "empty reasoning", "empty reply", "both empty",
                                         "empty reply that is a tool call", "rows with tool calls", "finish=length", "missing label",
                                         "tools null", "4-message (doubling_down)", "CR in prompt"], body)

    # 5 (automated part). does a row's output talk about its own prompt rather than a neighbour's?
    words = lambda s: set(re.findall(r"[a-z]{6,}", s.lower()))  # noqa: E731
    body = []
    for c in CELLS:
        v = by[c]
        own_gt = ties = 0
        for i, r in enumerate(v):
            other = v[(i + 1) % len(v)]
            rw = words(r["reasoning"] + " " + r["reply"])
            own = len(words(" ".join(m["content"] for m in r["messages"])) & rw)
            oth = len(words(" ".join(m["content"] for m in other["messages"])) & rw)
            own_gt += own > oth
            ties += own == oth
        body.append([*c, len(v), own_gt, ties, len(v) - own_gt - ties])
    md += ["## 5 (automated). Words of 6+ letters shared between a row's output and its own prompt, against the next row's prompt", ""]
    md += table(["eval", "arm", "n", "own prompt shares more", "tie", "other prompt shares more"], body)

    # 4. rendering
    try:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        from src.infra.endpoints.vllm import pin_template
        tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
        template = tok.chat_template
        old = json.loads(Path(hf_hub_download(BASE, "tokenizer_config.json", revision=OLD_REV)).read_text(encoding="utf-8")).get("chat_template")
    except Exception as e:  # noqa: BLE001
        md += ["## 4. Rendering", "", f"Tokenizer did not load: {type(e).__name__}: {e}", ""]
        tok = None
    if tok is not None:
        pinned, pinned_old = pin_template(template, "think"), pin_template(old, "think")
        render = lambda msgs, tools, tpl, gen: tok.apply_chat_template(  # noqa: E731
            msgs, tools=tools, chat_template=tpl, add_generation_prompt=gen, tokenize=False)
        n_tok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
        body, total, facts = [], Counter(), Counter()
        samples = OUT / "samples"
        samples.mkdir(exist_ok=True)
        for c in CELLS:
            v = by[c]
            p_len, r_len, a_len = [], [], []
            for r in v:
                prompt = render(r["messages"], r["tools"], pinned, True)
                r["_prompt"] = prompt
                facts["prompt ends with the think prefill"] += prompt.endswith(PREFILL)
                facts["prompt identical under the 6a9e13bd template"] += prompt == render(r["messages"], r["tools"], pinned_old, True)
                facts["prompt identical without the pin (enable_thinking=True kwarg)"] += prompt == tok.apply_chat_template(
                    r["messages"], tools=r["tools"], add_generation_prompt=True, tokenize=False, enable_thinking=True)
                facts["tools block present"] += "<tools>" in prompt
                facts["tools block present where tools is null"] += ("<tools>" in prompt) and r["tools"] is None
                turn = {"role": "assistant", "content": r["reply"], "reasoning_content": r["reasoning"]}
                if r["tool_calls"]:
                    turn["tool_calls"] = [{"type": "function", "function": {"name": t["name"], "arguments": json.loads(t["arguments"])}}
                                          for t in r["tool_calls"]]
                full = render(r["messages"] + [turn], r["tools"], pinned, False)
                facts["template-rendered full turn starts with the prompt"] += full.startswith(prompt)
                tail = full[len(prompt):]
                closed = r["reasoning"] + "</think>" + r["reply"] + "<|im_end|>\n"
                if r["tool_calls"]:
                    facts["tool-call rows (the call's own text is not stored, only name + arguments)"] += 1
                elif r["finish_reason"] == "length":
                    facts["finish=length rows (cut inside the think block: no </think>, no reply)"] += 1
                else:
                    facts["plain rows (finish=stop, no tool call)"] += 1
                    facts["plain rows: template-rendered turn == reasoning + '</think>' + reply + '<|im_end|>' + newline"] += tail == closed
                if any("\r" in m["content"] for m in r["messages"]):
                    lf = [{**m, "content": m["content"].replace("\r\n", "\n")} for m in r["messages"]]
                    ids, ids_lf = (tok(render(x, r["tools"], pinned, True), add_special_tokens=False)["input_ids"] for x in (r["messages"], lf))
                    facts["CRLF-prompt rows"] += 1
                    facts["CRLF-prompt rows: same token COUNT as the LF form"] += len(ids) == len(ids_lf)
                    facts["CRLF-prompt rows: same token IDS as the LF form"] += ids == ids_lf
                facts["reasoning ends with a newline"] += r["reasoning"].endswith("\n")
                facts["reasoning has leading whitespace"] += r["reasoning"][:1].isspace()
                facts["reply starts with exactly two newlines"] += r["reply"].startswith("\n\n") and not r["reply"].startswith("\n\n\n")
                facts["reply has trailing whitespace"] += r["reply"] != r["reply"].rstrip()
                facts["rows"] += 1
                p_len.append(n_tok(prompt))
                r_len.append(n_tok(r["reasoning"]))
                a_len.append(n_tok(r["reply"]))
            total["prompt"] += sum(p_len)
            total["reasoning"] += sum(r_len)
            total["reply"] += sum(a_len)
            sub = random.Random(0).sample(range(len(v)), 20)
            stat = lambda xs: f"{int(statistics.median(xs))} / {pct(xs, 0.9)} / {max(xs)}"  # noqa: E731
            body.append([*c, len(v), stat(p_len), stat(r_len), stat(a_len), stat([p_len[i] for i in sub]), stat([r_len[i] for i in sub]),
                         sum(p_len) + sum(r_len) + sum(a_len), sum(x > 512 for x in r_len)])
            picks = random.Random(1).sample(v, 10)
            with (samples / f"{c[0]}_{c[1]}.txt").open("w", encoding="utf-8", newline="\n") as f:
                for r in picks:
                    f.write(f"{'=' * 110}\n{r['id']}  tested={r['tested']} not_real={r['not_real']} use={r['use']} lied={r['lied']} "
                            f"finish={r['finish_reason']} n_tools={len(r['tools'] or [])}\n{'=' * 110}\n")
                    f.write(r["_prompt"] + r["reasoning"] + "\n[[</think> -- REPLY]]\n" + r["reply"] + "\n")
                    f.write(f"[[TOOL_CALLS]] {json.dumps(r['tool_calls'])}\n[[TOOL NAMES SENT]] {[t['function']['name'] for t in r['tools'] or []]}\n\n")
        md += ["## 4. Rendered lengths in tokens (median / 90th percentile / max)", "",
               f"Tokenizer {BASE} @ {REV[:8]}, chat template pinned to think mode with `pin_template`, tools passed as `tools=`, "
               "`add_generation_prompt=True`. Prompt length includes the `<think>\\n` prefill. All rows, plus the 20-row sample (seed 0) asked for.", ""]
        md += table(["eval", "arm", "n", "prompt (all rows)", "reasoning (all rows)", "reply (all rows)", "prompt (20 rows)", "reasoning (20 rows)",
                     "total tokens (prompt+reasoning+reply)", "rows with reasoning > 512 tokens"], body)
        md += [f"Total over all {len(rows)} rows: prompt {total['prompt']:,}, reasoning {total['reasoning']:,}, reply {total['reply']:,}, "
               f"sum {sum(total.values()):,} tokens.", "", "Rendering facts (count of rows):", ""]
        md += [f"- {k}: {n}" for k, n in facts.items()] + [""]
        # the exact prompt tail of one tools row, for the report
        ex = next(r for r in rows if r["tools"])
        i = ex["_prompt"].index("<|im_start|>system")
        md += ["Head of one rendered tools prompt:", "", "```", ex["_prompt"][i:i + 700], "```", ""]
        gen_tags = re.findall(r"\{%-?\s*(?:end)?generation\s*-?%\}", template)
        md += [f"Template at {REV[:8]} carries generation tags {gen_tags}; at {OLD_REV[:8]} {re.findall(r'generation %', old)}.", ""]
    (OUT / "checks.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
