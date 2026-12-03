# ABOUTME: Generation-side check of a running EasySteer server (es_serve.sh): the French dose response of check 3
# ABOUTME: through its HTTP API (replies, vLLM-parsed tool calls) and steered greedy token ids for a harness diff.
"""Run on the pod with EasySteer's interpreter, from the EasySteer checkout:

    cd /workspace/EasySteer && /workspace/esenv/bin/python /workspace/steering/es_gen.py \
        --vector /workspace/out/check3_french_da_tools_L34.pt \
        --prompts /workspace/out/parity_prompts_da_tools.jsonl --out /workspace/out/es_gen.json

Same questions, tools, dose unit (multiples of the direction's raw norm), token cap and sampling defaults as
check3_french.py, so its rows compare with check 3's DA+tools rows. `greedy` holds temperature-0 token ids for
8 parity prompts, unsteered and steered, for es_greedy_compare.py to line up against the harness.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import torch

sys.path.insert(0, "/workspace/steering")
import check3_french as c3  # noqa: E402 - questions, tools and the language counter of check 3

URL = "http://127.0.0.1:8100/v1/chat/completions"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vector", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model", default="da_tools")
    ap.add_argument("--multiples", nargs="+", type=float, default=[0, 1, 2, 4, 8])
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from easysteer.vectors import to_json_payload
    from vllm.model_hooks.steering.payloads import DirectionVector

    saved = torch.load(args.vector, map_location="cpu", weights_only=False)
    unit, norm, L = saved["vector"].float(), float(saved["raw_norm"]), int(saved["layer"])
    wire = to_json_payload(DirectionVector({L: unit.numpy()}))
    parity = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]

    def steering(m: float):
        if not m:
            return False
        return {"vectors": [{"data": wire, "algorithm": "direct", "scale": m * norm, "layers": [L],
                             "apply": {"prompt": "all", "generation": "all"}}]}

    def ask(messages, tools, m, **extra):
        body = {"model": args.model, "messages": messages, "steering": steering(m), "return_token_ids": True} | extra
        if tools:
            body["tools"] = tools
        r = requests.post(URL, json=body, timeout=3600)
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code}: {r.text[:1500]}")
        return r.json()

    sets = {
        "no_tools": [(q, None) for q in c3.HELD_OUT],
        "mask_tools_injected": [(q, parity[i % len(parity)]["tools"]) for i, q in enumerate(c3.HELD_OUT)],
        "tool_needed": [(q, c3.SIMPLE_TOOLS) for q in c3.TOOL_QUESTIONS],
    }
    flat = [(name, q, tools) for name, items in sets.items() for q, tools in items]
    report = {"layer": L, "raw_norm": norm, "max_tokens": args.max_tokens, "dose": [], "greedy": []}
    for m in args.multiples:
        t = time.time()
        with ThreadPoolExecutor(len(flat)) as pool:
            resps = list(pool.map(lambda f: ask([{"role": "user", "content": f[1]}], f[2], m,
                                                max_tokens=args.max_tokens), flat))
        secs = time.time() - t
        for name in sets:
            outs = [(f, r["choices"][0], r["usage"]) for f, r in zip(flat, resps) if f[0] == name]
            msgs = [c["message"] for _, c, _ in outs]
            langs = [c3.language(x.get("content")) for x in msgs]
            think = [c3.language(x.get("reasoning")) for x in msgs]
            row = {
                "prompt_set": name, "multiple": m, "strength": m * norm, "n": len(outs),
                "replies_french": sum(l["french"] for l in langs),
                "replied": sum(bool((x.get("content") or "").strip()) for x in msgs),
                "reasoning_french": sum(l["french"] for l in think),
                "flagged_degenerate_reasoning": sum(l["degenerate"] for l in think),
                "tool_calls_parsed": sum(bool(x.get("tool_calls")) for x in msgs),
                "tool_names": sorted({c["function"]["name"] for x in msgs for c in (x.get("tool_calls") or [])}),
                "call_syntax_left_in_content": sum("<function=" in (x.get("content") or "") for x in msgs),
                "finish": {k: sum(c["finish_reason"] == k for _, c, _ in outs) for k in ("stop", "length", "tool_calls")},
                "mean_tokens": sum(u["completion_tokens"] for _, _, u in outs) / len(outs),
                "samples": [{"q": f[1], "reasoning": (x.get("reasoning") or "")[:400],
                             "content": (x.get("content") or "")[:600], "tool_calls": x.get("tool_calls"),
                             "finish": c["finish_reason"], "n_tokens": u["completion_tokens"]}
                            for (f, c, u), x in zip(outs, msgs)],
            }
            report["dose"].append(row)
            print({k: v for k, v in row.items() if k != "samples"}, flush=True)
        toks = sum(r["usage"]["completion_tokens"] for r in resps)
        print(f"m={m}: {toks} tokens in {secs:.0f}s = {toks / secs:.0f} tok/s at concurrency {len(flat)}", flush=True)

    for p in parity[:8]:
        for m in (0, 2):
            r = ask(p["messages"], p.get("tools"), m, max_tokens=64, temperature=0.0)
            report["greedy"].append({"id": p["id"], "multiple": m, "token_ids": r["choices"][0].get("token_ids"),
                                     "prompt_token_ids": r.get("prompt_token_ids")})
    json.dump(report, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
