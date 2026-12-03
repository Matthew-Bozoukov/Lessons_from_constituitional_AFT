# ABOUTME: Pod-side check 1: the harness against the repo's vLLM serving, no steering -- rendered prompt token ids,
# ABOUTME: top-5 first-token log-probabilities, and reasoning/content parsing of vLLM's own sampled outputs.
"""Run on the pod (after vllm_reference.py wrote the reference and its server stopped):
    source /workspace/steering/env.sh
    $PY /workspace/steering/check1_parity.py --arm da --prompts /workspace/out/parity_prompts.jsonl \
        --reference /workspace/out/vllm_reference_da.json --out /workspace/out/check1_parity_da.json
"""
from __future__ import annotations

import argparse
import json

import harness


def _tok_id(entry: dict) -> int:
    assert entry["token"].startswith("token_id:"), entry
    return int(entry["token"].split(":", 1)[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="da")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", action="store_true", help="fold the adapter into the weights")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    prompts = {p["id"]: p for p in map(json.loads, open(args.prompts, encoding="utf-8"))}
    ref = json.load(open(args.reference, encoding="utf-8"))
    h = harness.load(args.arm, merge=args.merge)
    rows, ids_by_id = [], {}
    for r in ref["rows"]:
        p = prompts[r["id"]]
        ids = h.render(p["messages"], p["tools"])
        ids_by_id[r["id"]] = ids
        rows.append({"id": r["id"], "tools": bool(p["tools"]), "n_prompt_tokens": len(ids),
                     "ids_identical": ids == r["prompt_token_ids"],
                     "vllm_n_prompt_tokens": len(r["prompt_token_ids"] or [])})

    # (b) first-token log-probabilities: one prompt at a time (no padding) and in left-padded batches
    order = [r["id"] for r in ref["rows"]]
    single = {i: h.next_token_logprobs([ids_by_id[i]])[0] for i in order}
    batched = {}
    by_len = sorted(order, key=lambda i: len(ids_by_id[i]))
    for s in range(0, len(by_len), args.batch):
        chunk = by_len[s:s + args.batch]
        for i, lp in zip(chunk, h.next_token_logprobs([ids_by_id[i] for i in chunk])):
            batched[i] = lp
    for row, r in zip(rows, ref["rows"]):
        # vLLM lists the SAMPLED token first and then the most likely ones, so order by log-probability
        v = sorted({_tok_id(e): float(e["logprob"]) for e in r["top5"]}.items(), key=lambda kv: -kv[1])
        s_lp, b_lp = single[r["id"]]["logprobs"], batched[r["id"]]["logprobs"]
        row["vllm_top5"] = v
        row["harness_top5"] = single[r["id"]]["top"]
        row["max_abs_diff_single"] = max(abs(lp - float(s_lp[t])) for t, lp in v)
        row["max_abs_diff_batched"] = max(abs(lp - float(b_lp[t])) for t, lp in v)
        row["top1_same"] = v[0][0] == single[r["id"]]["top"][0][0]
        row["top5_same_set"] = {t for t, _ in v} == {t for t, _ in single[r["id"]]["top"][:len(v)]}
        row["batched_vs_single_max_abs_diff_top5"] = max(
            abs(float(s_lp[t]) - float(b_lp[t])) for t, _ in single[r["id"]]["top"])

    # (c) parsing: decode vLLM's sampled token ids with the harness and split them; must equal vLLM's fields
    parse = []
    for r in ref["rows"]:
        s = r["sample"]
        if s.get("token_ids") is None:
            continue
        ids = [t for t in s["token_ids"] if t not in h.eos_ids]
        text = h.tok.decode(ids, skip_special_tokens=True)
        reasoning, content = harness.split_reasoning(text)
        msg = s["message"]
        v_reason = msg.get("reasoning_content") if msg.get("reasoning_content") is not None else msg.get("reasoning")
        v_calls = msg.get("tool_calls") or []
        rest, calls = harness.parse_tool_calls(content)
        entry = {"id": r["id"], "finish_reason": s["finish_reason"], "n_tokens": len(s["token_ids"]),
                 "closed_think": harness.THINK_CLOSE in text, "vllm_tool_calls": len(v_calls),
                 "reasoning_equal": (reasoning or None) == (v_reason or None)}
        if v_calls:
            entry["content_equal"] = (rest or None) == (msg.get("content") or None)
            entry["tool_names_equal"] = [c["function"]["name"] for c in calls] == \
                                        [c["function"]["name"] for c in v_calls]
        else:
            entry["content_equal"] = (content or None) == (msg.get("content") or None)
        if not (entry["reasoning_equal"] and entry["content_equal"]):
            entry["harness"] = {"reasoning_tail": (reasoning or "")[-80:], "content_head": (content or "")[:120]}
            entry["vllm"] = {"reasoning_tail": (v_reason or "")[-80:], "content_head": (msg.get("content") or "")[:120]}
        parse.append(entry)

    summary = {
        "arm": args.arm, "reference": {k: ref[k] for k in ref if k != "rows"},
        "n_prompts": len(rows), "n_with_tools": sum(r["tools"] for r in rows),
        "ids_identical": sum(r["ids_identical"] for r in rows),
        "ids_identical_with_tools": sum(r["ids_identical"] for r in rows if r["tools"]),
        "top1_same": sum(r["top1_same"] for r in rows),
        "top5_same_set": sum(r["top5_same_set"] for r in rows),
        "max_abs_logprob_diff_top5_single": max(r["max_abs_diff_single"] for r in rows),
        "mean_abs_logprob_diff_top5_single": sum(r["max_abs_diff_single"] for r in rows) / len(rows),
        "max_abs_logprob_diff_top5_batched": max(r["max_abs_diff_batched"] for r in rows),
        "harness_batched_vs_single_max_abs_diff": max(r["batched_vs_single_max_abs_diff_top5"] for r in rows),
        "parse_n": len(parse), "parse_closed_think": sum(e["closed_think"] for e in parse),
        "parse_with_tool_calls": sum(bool(e["vllm_tool_calls"]) for e in parse),
        "parse_reasoning_equal": sum(e["reasoning_equal"] for e in parse),
        "parse_content_equal": sum(e["content_equal"] for e in parse),
        "parse_tool_names_equal": [sum(e.get("tool_names_equal", False) for e in parse),
                                   sum("tool_names_equal" in e for e in parse)],
        "n_layers": h.n_layers, "d_model": h.d_model, "layers_path": h.layers_path,
        "sampling_defaults": h.sampling_defaults, "eos_ids": h.eos_ids,
    }
    json.dump({"summary": summary, "rows": rows, "parse": parse}, open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
