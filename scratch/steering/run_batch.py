# ABOUTME: Pod-side batch CLI for the steering harness: `extract` writes residual activations for a JSONL of
# ABOUTME: conversations, `generate` writes (optionally steered) thinking-mode completions as JSONL.
"""Run on the pod (source /workspace/steering/env.sh first).

Input JSONL, one conversation per line: {"id": ..., "messages": [...], "tools": [...] | null}. A line may
carry "token_ids" instead of messages (already rendered). `extract` also accepts "append_text": text
tokenized (no special tokens) and appended after the rendered prompt, for reading activations over a
completion the model already wrote.

  $PY /workspace/steering/run_batch.py extract --arm da --input convs.jsonl --layers 30 34 38 \
        --out-dir /workspace/out/acts [--pool none|last|mean] [--dtype float16|float32] [--batch 16]
      -> <out-dir>/<n:06d>.pt per conversation: {"id", "token_ids" (list[int]), "layers" (list[int]),
         "acts": tensor [n_layers_requested, T, d_model] (pool none), or [n_layers_requested, d_model]
         (pool last = the final position, mean = mean over positions)}, in the order of --layers,
         plus <out-dir>/index.jsonl (id, file, n_tokens). Layer L = output of block L = hidden_states[L+1].

  $PY /workspace/steering/run_batch.py generate --arm da --input convs.jsonl --out completions.jsonl \
        [--steer-layer 34 --steer-vector v.pt --steer-strength 8.0] [--max-tokens 16384] [--temperature 1.0]
        [--top-p .. --top-k ..] [--batch 64] [--seed 0] [--n 1]
      -> one line per conversation (per sample when --n > 1): {"id", "sample", "reasoning", "content",
         "tool_calls", "finish_reason", "n_tokens", "prompt_tokens", "steer": {...} | null}.
         Finished batches are appended as they complete; rerunning skips ids already written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import harness


def read_rows(h, path: str, append_ok: bool = False) -> list[dict]:
    rows = []
    for n, line in enumerate(open(path, encoding="utf-8")):
        if not line.strip():
            continue
        r = json.loads(line)
        ids = r.get("token_ids") or h.render(r["messages"], r.get("tools"))
        if append_ok and r.get("append_text"):
            ids = ids + h.tok(r["append_text"], add_special_tokens=False).input_ids
        rows.append({"n": n, "id": r.get("id", n), "ids": ids})
    return rows


def extract(args) -> None:
    h = harness.load(args.arm)
    rows = read_rows(h, args.input, append_ok=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]
    order = sorted(rows, key=lambda r: len(r["ids"]))
    with (out / "index.jsonl").open("a", encoding="utf-8") as index:
        for s in range(0, len(order), args.batch):
            chunk = order[s:s + args.batch]
            acts = h.activations([r["ids"] for r in chunk], args.layers)
            for i, r in enumerate(chunk):
                a = torch.stack([acts[L][i] for L in args.layers])          # [n_layers, T, d]
                if args.pool == "last":
                    a = a[:, -1]
                elif args.pool == "mean":
                    a = a.mean(1)
                a = a.to(dtype)
                assert torch.isfinite(a).all(), f"non-finite after cast to {args.dtype}; use --dtype float32"
                name = f"{r['n']:06d}.pt"
                torch.save({"id": r["id"], "token_ids": r["ids"], "layers": list(args.layers), "acts": a,
                            "arm": args.arm, "pool": args.pool}, out / name)
                index.write(json.dumps({"id": r["id"], "file": name, "n_tokens": len(r["ids"])}) + "\n")
            print(f"{min(s + args.batch, len(order))}/{len(order)}", flush=True)


def generate(args) -> None:
    h = harness.load(args.arm)
    steer, steer_meta = None, None
    if args.steer_vector:
        steer = (args.steer_layer, harness.load_vector(args.steer_vector), args.steer_strength)
        steer_meta = {"layer": args.steer_layer, "vector": args.steer_vector, "strength": args.steer_strength}
    rows = [dict(r, sample=k) for r in read_rows(h, args.input) for k in range(args.n)]
    done = set()
    if Path(args.out).exists():
        done = {(json.loads(l)["id"], json.loads(l)["sample"]) for l in open(args.out, encoding="utf-8")}
    rows = [r for r in rows if (r["id"], r["sample"]) not in done]
    order = sorted(rows, key=lambda r: len(r["ids"]))
    sampling = {k: getattr(args, k) for k in ("temperature", "top_p", "top_k") if getattr(args, k) is not None}
    with open(args.out, "a", encoding="utf-8") as f:
        for b, s in enumerate(range(0, len(order), args.batch)):
            chunk = order[s:s + args.batch]
            stats: dict = {}
            outs = h.generate([r["ids"] for r in chunk], steer, max_new_tokens=args.max_tokens,
                              seed=None if args.seed is None else args.seed + b, stats=stats, **sampling)
            for r, o in zip(chunk, outs):
                f.write(json.dumps({"id": r["id"], "sample": r["sample"], "reasoning": o["reasoning"],
                                    "content": o["content"], "tool_calls": o["tool_calls"],
                                    "finish_reason": o["finish_reason"], "n_tokens": o["n_tokens"],
                                    "prompt_tokens": o["prompt_tokens"], "arm": args.arm, "steer": steer_meta},
                                   ensure_ascii=False) + "\n")
            f.flush()
            print(f"{min(s + args.batch, len(order))}/{len(order)}  {stats['tokens_per_second']:.0f} tok/s  "
                  f"peak {stats['peak_memory_gb']:.0f} GB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--arm", default="da")
    e.add_argument("--input", required=True)
    e.add_argument("--layers", nargs="+", type=int, required=True)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--pool", choices=["none", "last", "mean"], default="none")
    e.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    e.add_argument("--batch", type=int, default=16)
    e.set_defaults(fn=extract)
    g = sub.add_parser("generate")
    g.add_argument("--arm", default="da")
    g.add_argument("--input", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--steer-layer", type=int, default=34)
    g.add_argument("--steer-vector")
    g.add_argument("--steer-strength", type=float, default=1.0)
    g.add_argument("--max-tokens", type=int, default=16384)
    g.add_argument("--temperature", type=float)
    g.add_argument("--top-p", type=float)
    g.add_argument("--top-k", type=int)
    g.add_argument("--batch", type=int, default=64)
    g.add_argument("--seed", type=int)
    g.add_argument("--n", type=int, default=1)
    g.set_defaults(fn=generate)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
