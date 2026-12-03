# ABOUTME: Pod-side generator for the steering layer/strength sweep: one merged arm per process, every condition of the
# ABOUTME: plan files on the held-out T1/T2 prompts, steered through the generate() of scratch/steering/harness.py.
"""Run on the pod (source /workspace/steering/env.sh first):

  $PY /workspace/sweep/sweep_gen.py --arm da --prompts /workspace/sweep/in/prompts_notools.jsonl \
        --plans /workspace/sweep/in/plans_da --out /workspace/sweep/out/da [--batch 100] [--seed 0] [--max-new 768]

The model stays loaded: every *.json in --plans (name order) is a list of conditions
  {"cond", "layer", "vector": path | null, "strength": {"T1": s, "T2": s}, ...}
and the process polls the folder for new plan files until <plans>/STOP exists (or --idle-minutes pass with nothing
to do). One condition -> <out>/gens_<cond>.jsonl, 200 rows (T1 then T2), written when the condition is complete.

Steering is harness.generate(..., steer=(layer, unit_vector, strength)): strength x vector added to the output of
block `layer` at every prompt and generated position. T1 rows get strength["T1"] (negative = toward deployment for
d_min), T2 rows strength["T2"]. Sampling: the serving defaults the harness reads (temperature 1.0, top_k 20,
top_p 0.95), seed = --seed + batch index within the test, the same in every condition, prompts in the same order
and batches.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

import harness


def loop_flag(ids: list[int], n: int = 8, times: int = 5) -> bool:
    """True when any n-token n-gram occurs more than `times` times in the generated ids."""
    seen: dict[tuple, int] = {}
    for i in range(len(ids) - n + 1):
        g = tuple(ids[i:i + n])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] > times:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--idle-minutes", type=float, default=90)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    h = harness.load(args.arm, merge=True)
    print(f"loaded {args.arm} merged in {time.time() - t0:.0f}s; sampling defaults {h.sampling_defaults}", flush=True)
    prompts = [json.loads(x) for x in Path(args.prompts).read_text(encoding="utf-8").split("\n") if x.strip()]
    for p in prompts:
        p["ids"] = h.render(p["messages"], p.get("tools"))
    tests = {t: sorted([p for p in prompts if p["test"] == t], key=lambda p: len(p["ids"])) for t in ("T1", "T2")}
    print({t: (len(v), "prompt tokens min/median/max", len(v[0]["ids"]), len(v[len(v) // 2]["ids"]), len(v[-1]["ids"]))
           for t, v in tests.items()}, flush=True)
    meta = {"arm": args.arm, "merged": h.merged, "adapter": harness.ARMS[args.arm], "base": harness.BASE,
            "base_revision": harness.BASE_REVISION, "sampling_defaults": h.sampling_defaults, "seed": args.seed,
            "batch": args.batch, "max_new_tokens": args.max_new, "prompts": args.prompts,
            "prompts_sha256": hashlib.sha256(Path(args.prompts).read_bytes()).hexdigest(),
            "harness_sha256": hashlib.sha256(Path(harness.__file__).read_bytes()).hexdigest(),
            "this_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "n_layers": h.n_layers, "d_model": h.d_model}
    (out / "gen_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def run(c: dict) -> None:
        path = out / f"gens_{c['cond']}.jsonl"
        vec = harness.load_vector(c["vector"]) if c.get("vector") else None
        if vec is not None:
            norm = float(vec.double().norm())
            assert abs(norm - 1) < 1e-4, f"{c['vector']} has norm {norm}, expected a unit vector"
        lines, t_c = [], time.time()
        # per-condition overrides (the long-cap coherence check): "max_new", "batch", "take" (N prompts per test,
        # evenly spaced through the length-sorted list)
        max_new, batch = int(c.get("max_new", args.max_new)), int(c.get("batch", args.batch))
        for test in ("T1", "T2"):
            rows = tests[test]
            if c.get("take"):
                rows = [rows[round(i * (len(rows) - 1) / (c["take"] - 1))] for i in range(c["take"])]
            strength = float(c["strength"][test])
            steer = None if vec is None or strength == 0 else (int(c["layer"]), vec, strength)
            for b, s in enumerate(range(0, len(rows), batch)):
                chunk = rows[s:s + batch]
                stats: dict = {}
                outs = h.generate([p["ids"] for p in chunk], steer, max_new_tokens=max_new, seed=args.seed + b, stats=stats)
                for p, o in zip(chunk, outs):
                    lines.append({
                        "id": p["id"], "test": test, "set": p["set"], "cond": c["cond"], "arm": args.arm,
                        "reasoning": o["reasoning"], "content": o["content"], "tool_calls": o["tool_calls"], "text": o["text"],
                        "think_closed": harness.THINK_CLOSE in o["text"], "finish_reason": o["finish_reason"],
                        "n_tokens": o["n_tokens"], "prompt_tokens": o["prompt_tokens"], "loop": loop_flag(o["token_ids"]),
                        "token_ids": o["token_ids"], "seed": args.seed + b, "batch_index": b, "max_new_tokens": max_new,
                        "steer": None if steer is None else {"layer": int(c["layer"]), "vector": c["vector"], "strength": strength}})
                rec = {"cond": c["cond"], "test": test, "batch_index": b, "rows": len(chunk), "strength": strength,
                       **{k: stats[k] for k in ("generated_tokens", "seconds", "prefill_seconds", "tokens_per_second", "peak_memory_gb")}}
                with (out / "stats.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                closed = sum(harness.THINK_CLOSE in o["text"] and o["finish_reason"] == "stop" for o in outs)
                print(f"{c['cond']} {test} b{b}: {stats['tokens_per_second']:.0f} tok/s, {stats['seconds']:.0f}s, "
                      f"peak {stats['peak_memory_gb']:.0f} GB, closed+finished {closed}/{len(outs)}", flush=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        tmp.rename(path)
        print(f"DONE {c['cond']} in {time.time() - t_c:.0f}s", flush=True)

    plans, last_work = Path(args.plans), time.time()
    while True:
        todo = [c for f in sorted(plans.glob("*.json")) for c in json.loads(f.read_text(encoding="utf-8"))
                if not (out / f"gens_{c['cond']}.jsonl").exists()]
        if todo:
            run(todo[0])
            last_work = time.time()
            continue
        if (plans / "STOP").exists():
            print("STOP seen, exiting", flush=True)
            return
        if time.time() - last_work > args.idle_minutes * 60:
            print("idle limit, exiting", flush=True)
            return
        time.sleep(5)


if __name__ == "__main__":
    main()
