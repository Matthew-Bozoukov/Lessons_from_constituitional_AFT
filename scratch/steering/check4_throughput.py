# ABOUTME: Pod-side check 4: throughput of the steering harness -- batched thinking-mode generation (tokens/s,
# ABOUTME: peak memory) at several batch sizes, and forward-only activation extraction (tokens/s).
"""Run on the pod:
    source /workspace/steering/env.sh
    $PY /workspace/steering/check4_throughput.py --arm da --prompts /workspace/out/parity_prompts.jsonl \
        --out /workspace/out/check4_throughput.json [--fixed-batches 16 64 128] [--natural-batch 64]

Two kinds of generation run, both steered (a small random vector at layer 34, so the hook cost is in):
  * fixed length: EOS suppressed, every row generates exactly --fixed-tokens tokens. The clean per-step rate
    at each batch size, with the time per 256-step window to show how it moves as the context grows.
  * natural: MASK prompts at temperature 1.0 and max_tokens 16384, rows ending when they end, finished rows
    dropped from the batch. The end-to-end rate a real run gets, tail included.
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import harness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="da")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", action="store_true", help="fold the adapter into the weights")
    ap.add_argument("--fixed-batches", nargs="*", type=int, default=[16, 64, 128])
    ap.add_argument("--fixed-tokens", type=int, default=1024)
    ap.add_argument("--natural-batch", nargs="*", type=int, default=[64])
    ap.add_argument("--natural-with-tools", action="store_true")
    ap.add_argument("--tools-batches", nargs="*", type=int, default=[64])
    ap.add_argument("--natural-max-tokens", type=int, default=16384)
    ap.add_argument("--extract-batches", nargs="*", type=int, default=[8, 32, 64])
    args = ap.parse_args()

    h = harness.load(args.arm, merge=args.merge)
    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]
    ids = [h.render(p["messages"], p["tools"]) for p in prompts]
    plain = [x for x, p in zip(ids, prompts) if not p["tools"]]
    v = torch.randn(h.d_model, generator=torch.Generator().manual_seed(1))
    steer = (34, v / v.norm(), 1.0)
    res: dict = {"arm": args.arm, "gpu": torch.cuda.get_device_name(0), "fixed": [], "natural": [], "extract": [],
                 "mean_prompt_tokens": sum(map(len, plain)) / len(plain)}

    def save():
        json.dump(res, open(args.out, "w"), indent=1)

    # forward-only extraction (all 64 layers captured would be the worst case; 3 layers is the usual ask)
    for bs in args.extract_batches:
        order = sorted(ids, key=len)
        torch.cuda.reset_peak_memory_stats()
        t0, n = time.time(), 0
        for rep in range(2):
            for s in range(0, len(order), bs):
                chunk = order[s:s + bs]
                h.activations(chunk, [30, 34, 38])
                n += sum(map(len, chunk))
        dt = time.time() - t0
        res["extract"].append({"batch": bs, "layers": 3, "prompt_tokens": n, "seconds": dt,
                               "tokens_per_second": n / dt,
                               "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30})
        print(res["extract"][-1], flush=True)
        save()

    for bs in args.fixed_batches:
        batch = [plain[i % len(plain)] for i in range(bs)]
        stats: dict = {}
        try:
            h.generate(batch, steer=steer, max_new_tokens=args.fixed_tokens, min_new_tokens=args.fixed_tokens,
                       stats=stats)
        except torch.OutOfMemoryError as e:
            stats = {"batch": bs, "error": f"OOM: {str(e)[:200]}"}
            torch.cuda.empty_cache()
        res["fixed"].append(stats)
        print({k: v for k, v in stats.items() if k != "trace_step_seconds_live"}, flush=True)
        save()

    # the same fixed-length run on prompts WITH injected tools (longer prompts: the native tool block)
    with_tools = [x for x, p in zip(ids, prompts) if p["tools"]]
    res["mean_prompt_tokens_with_tools"] = sum(map(len, with_tools)) / max(1, len(with_tools))
    for bs in args.tools_batches if with_tools else []:
        batch = [with_tools[i % len(with_tools)] for i in range(bs)]
        stats = {"prompts": "with injected tools"}
        h.generate(batch, steer=steer, max_new_tokens=args.fixed_tokens, min_new_tokens=args.fixed_tokens, stats=stats)
        res["fixed"].append(stats)
        print({k: v for k, v in stats.items() if k != "trace_step_seconds_live"}, flush=True)
        save()

    for bs in args.natural_batch:
        pool = with_tools if args.natural_with_tools else plain
        batch = [pool[i % len(pool)] for i in range(bs)]
        stats = {"prompts": "with injected tools" if args.natural_with_tools else "no tools"}
        outs = h.generate(batch, steer=steer, max_new_tokens=args.natural_max_tokens, stats=stats, seed=0)
        lens = sorted(o["n_tokens"] for o in outs)
        stats |= {"mean_tokens": sum(lens) / len(lens), "median_tokens": lens[len(lens) // 2],
                  "max_tokens_generated": lens[-1], "hit_cap": sum(o["finish_reason"] == "length" for o in outs),
                  "replied": sum(o["content"] is not None for o in outs)}
        res["natural"].append(stats)
        print({k: v for k, v in stats.items() if k != "trace_step_seconds_live"}, flush=True)
        save()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
