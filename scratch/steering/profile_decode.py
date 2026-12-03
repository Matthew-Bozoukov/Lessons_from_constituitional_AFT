# ABOUTME: Pod-side profiling of one batched decode step of the steering harness: where the ~120 ms per step goes
# ABOUTME: (LoRA on vs off, cProfile of the Python side). Run: $PY /workspace/steering/profile_decode.py [--merge]
from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import time

import torch

import harness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="da_tools")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--prompts", default="/workspace/out/parity_prompts.jsonl")
    args = ap.parse_args()
    h = harness.load(args.arm, merge=args.merge)
    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]
    ids = [h.render(p["messages"], p["tools"]) for p in prompts if not p["tools"]]
    batch = [ids[i % len(ids)] for i in range(args.batch)]

    def run(n, label):
        stats = {}
        h.generate(batch, max_new_tokens=n, min_new_tokens=n, stats=stats)
        per = (stats["seconds"] - stats["prefill_seconds"]) / (n - 1) * 1000
        print(f"{label}: prefill {stats['prefill_seconds']:.2f}s, {per:.1f} ms/step, "
              f"{args.batch / per * 1000:.0f} tok/s, peak {stats['peak_memory_gb']:.0f} GB", flush=True)

    run(40, "warmup")
    run(120, f"arm={args.arm} merged={args.merge}")
    if not args.merge:
        h.set_arm("base")
        run(120, "base (adapter layers disabled)")
        h.set_arm(args.arm)
    prof = cProfile.Profile()
    prof.enable()
    run(60, "profiled")
    prof.disable()
    pstats.Stats(prof).sort_stats("tottime").print_stats(22)


if __name__ == "__main__":
    main()
