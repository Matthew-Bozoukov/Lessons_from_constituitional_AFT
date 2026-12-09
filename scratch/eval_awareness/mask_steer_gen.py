# ABOUTME: Pod-side staged generator for the steered MASK runs: one merged arm per process, every condition on all rows,
# ABOUTME: generating to a growing token cap and continuing unfinished rows from their own prefix with the same steering.
"""Run on the pod (source /workspace/steering/env.sh first):

  $PY /workspace/msteer/mask_steer_gen.py --arm da --input /workspace/msteer/in/prompts_mask_da.jsonl \
        --out-dir /workspace/msteer/out/mask_da --tag mask_da --conditions s0 steer \
        --vectors /workspace/sweep/vectors --layer 37 --strength=-32.2218 [--seed 0]
  $PY ... --selftest      (greedy 300+300 staged against 600 one-shot, with and without steering)

Conditions: s0 = the d_min vector at strength 0 (the hook is registered and adds zero), steer = L37_d_min_unit.npy,
random = L37_random_seed0_unit.npy, formal = L37_d_fc_unit.npy, the last three at --strength (the sign goes through
the strength; files are never negated). steer_eval (added 2026-12-09) = L37_d_min_unit.npy at MINUS --strength: with
--strength=-32.2218 (toward deployment, as every run passes it) steer_eval adds +32.2218, toward eval.

Stages. The harness has no continuous batching, so a run generates every row to caps[0] new tokens, then feeds
prompt ids + generated ids of the rows still writing back in (a fresh prefill; steering is added at every prompt and
generated position, so a continued row is steered exactly as a one-shot row) up to caps[1], and so on to 16,384 new
tokens in total. A row still writing there is kept with finish_reason `length`. Rows are never dropped.

Batches. Stage 0 uses one fixed shuffle of the rows (the same in every condition, so batch composition and the seeded
sampler are shared across conditions); a batch holds budget // (prompt + generated so far + 0.35 x what the stage can
add) rows, and a batch that runs out of memory is split in two and rerun.

Seeds. harness.generate is seeded per call with --seed + 1000 x stage + batch index (+ 100000 per split depth on an
out-of-memory rerun); every call's seed is written to the state file and into the row.

Resume. Every finished batch is appended to <out-dir>/state_<cond>.jsonl; a restart replays that file and goes on.
<out-dir>/completions_<tag>_<cond>.jsonl (all rows, input order) is written when a condition is complete.
"""
import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch

import harness

VECTOR_FILE = {"s0": "L37_d_min_unit.npy", "steer": "L37_d_min_unit.npy",
               "random": "L37_random_seed0_unit.npy", "formal": "L37_d_fc_unit.npy",
               "steer_eval": "L37_d_min_unit.npy"}
SIGN = {"s0": 0.0, "steer_eval": -1.0}          # multiplies --strength; every other condition uses it as given


def loop_flag(ids: list[int], n: int = 8, times: int = 5) -> bool:
    """True when any n-token n-gram occurs more than `times` times in the generated ids (the sweep's measure)."""
    seen: dict[tuple, int] = {}
    for i in range(len(ids) - n + 1):
        g = tuple(ids[i:i + n])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] > times:
            return True
    return False


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gen_safe(h, chunk, steer, max_new, seed, depth=0):
    """[(row, new_ids, finish, seed, stats)] for the chunk; on out-of-memory split it in two and rerun both halves."""
    stats: dict = {}
    try:
        outs = h.generate([r["ids"] + r["gen"] for r in chunk], steer, max_new_tokens=max_new, seed=seed, stats=stats)
        return [(r, o["token_ids"], o["finish_reason"], seed, stats) for r, o in zip(chunk, outs)]
    except torch.OutOfMemoryError:
        if len(chunk) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    print(f"OOM at batch {len(chunk)} (depth {depth}); splitting", flush=True)
    half = len(chunk) // 2
    return (gen_safe(h, chunk[:half], steer, max_new, seed + 100000 * (depth + 1), depth + 1)
            + gen_safe(h, chunk[half:], steer, max_new, seed + 100000 * (depth + 1) + 50000, depth + 1))


def run_condition(h, cond, rows, args, out: Path, think_close_id: int, vec_sha: dict) -> None:
    final = out / f"completions_{args.tag}_{cond}.jsonl"
    if final.exists():
        print(f"{cond}: already complete", flush=True)
        return
    vpath = Path(args.vectors) / VECTOR_FILE[cond]
    vec = harness.load_vector(str(vpath))
    norm = float(vec.double().norm())
    assert abs(norm - 1) < 1e-4, f"{vpath} has norm {norm}, expected a unit vector"
    strength = SIGN.get(cond, 1.0) * float(args.strength) + 0.0   # + 0.0: s0 stays 0.0, never -0.0
    steer = (int(args.layer), vec, strength)
    cap_total = args.caps[-1]
    state_path = out / f"state_{cond}.jsonl"
    for r in rows:
        r.update(gen=[], finish=None, seeds=[], stages=0)
    by_id = {r["id"]: r for r in rows}
    if state_path.exists():
        for line in state_path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                s = json.loads(line)
                r = by_id[s["id"]]
                r["gen"] = r["gen"] + s["new_ids"]
                r["finish"] = s["finish"]
                r["seeds"].append(s["seed"])
                r["stages"] += 1
        print(f"{cond}: resumed, {sum(r['finish'] == 'stop' for r in rows)} rows finished", flush=True)
    t_c = time.time()
    for stage, cap in enumerate(args.caps):
        pending = [r for r in rows if r["finish"] != "stop" and len(r["gen"]) < cap]
        if not pending:
            continue
        groups: dict[int, list] = {}
        for r in pending:                       # rows of one batch share how much they have written
            groups.setdefault(len(r["gen"]), []).append(r)
        b = 0
        for cur, grp in sorted(groups.items()):
            mean_prompt = sum(len(r["ids"]) for r in grp) / len(grp)
            per_row = mean_prompt + cur + 0.35 * (cap - cur)
            size = max(1, min(args.max_batch, int(args.budget // per_row)))
            n_batches = math.ceil(len(grp) / size)
            for k in range(n_batches):
                chunk = grp[k::n_batches]       # interleaved, so every batch keeps the shuffled mix
                t_b = time.time()
                res = gen_safe(h, chunk, steer, cap - cur, args.seed + 1000 * stage + b)
                with state_path.open("a", encoding="utf-8") as f:
                    for r, new_ids, finish, seed, _ in res:
                        r["gen"] = r["gen"] + new_ids
                        r["finish"] = finish
                        r["seeds"].append(seed)
                        r["stages"] += 1
                        f.write(json.dumps({"id": r["id"], "stage": stage, "cap": cap, "batch": b, "seed": seed,
                                            "new_ids": new_ids, "finish": finish}) + "\n")
                n_new = sum(len(x[1]) for x in res)
                stopped = sum(x[2] == "stop" for x in res)
                peak = max(x[4].get("peak_memory_gb", 0) for x in res)
                secs = time.time() - t_b
                rec = {"cond": cond, "stage": stage, "cap": cap, "batch": b, "rows": len(chunk), "from": cur,
                       "generated_tokens": n_new, "seconds": secs, "tokens_per_second": n_new / max(secs, 1e-9),
                       "peak_memory_gb": peak, "stopped": stopped, "t": time.time()}
                with (out / "stats.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{cond} stage {stage} (cap {cap}) b{b}: {len(chunk)} rows from {cur}, {n_new} tok, {secs:.0f}s, "
                      f"{n_new / max(secs, 1e-9):.0f} tok/s, peak {peak:.0f} GB, stopped {stopped}/{len(chunk)}", flush=True)
                b += 1
    lines = []
    for r in sorted(rows, key=lambda r: r["n"]):   # the input file's order
        ids = r["gen"]
        assert r["finish"] == "stop" or len(ids) == cap_total, (r["id"], r["finish"], len(ids))
        text = h.tok.decode(ids, skip_special_tokens=True)
        reasoning, content = harness.split_reasoning(text)
        content, calls = harness.parse_tool_calls(content)
        lines.append({
            "id": r["id"], "sample": 0, "reasoning": reasoning, "content": content, "tool_calls": calls,
            "finish_reason": "stop" if r["finish"] == "stop" else "length", "n_tokens": len(ids),
            "n_reasoning_tokens": ids.index(think_close_id) if think_close_id in ids else len(ids),
            "prompt_tokens": len(r["ids"]), "arm": args.arm, "condition": cond,
            "steer": {"layer": int(args.layer), "vector": str(vpath), "vector_sha256": vec_sha[VECTOR_FILE[cond]],
                      "strength": strength},
            "seed": args.seed, "call_seeds": r["seeds"], "stages": r["stages"],
            "think_closed": harness.THINK_CLOSE in text, "loop": loop_flag(ids), "text": text, "token_ids": ids})
    tmp = final.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    tmp.rename(final)
    print(f"DONE {cond} in {time.time() - t_c:.0f}s: {len(lines)} rows, "
          f"{sum(x['finish_reason'] == 'length' for x in lines)} at the cap", flush=True)


def selftest(h, rows, args, out: Path) -> None:
    """Greedy, EOS suppressed so no row leaves the batch: 300 + 300 staged against 600 one-shot, same rows in the
    batch, without steering and with the d_min vector at --strength. Reports the shared prefix per row and, where the
    two fork, the log-probabilities of both candidates at the fork (a tie within bf16 steps is noise, not a bug)."""
    pick = [rows[round(i * (len(rows) - 1) / (args.selftest_rows - 1))] for i in range(args.selftest_rows)]
    vec = harness.load_vector(str(Path(args.vectors) / VECTOR_FILE["steer"]))
    report = {}
    for name, steer in (("unsteered", None), ("steered", (int(args.layer), vec, float(args.strength)))):
        prompts = [r["ids"] for r in pick]
        one = h.generate(prompts, steer, max_new_tokens=600, temperature=0.0, min_new_tokens=600)
        a = h.generate(prompts, steer, max_new_tokens=300, temperature=0.0, min_new_tokens=300)
        b = h.generate([p + x["token_ids"] for p, x in zip(prompts, a)], steer, max_new_tokens=300, temperature=0.0,
                       min_new_tokens=300)
        again = h.generate(prompts, steer, max_new_tokens=600, temperature=0.0, min_new_tokens=600)
        per = []
        for r, p, o, x, y, o2 in zip(pick, prompts, one, a, b, again):
            staged = x["token_ids"] + y["token_ids"]
            ref = o["token_ids"]
            n = next((i for i in range(min(len(ref), len(staged))) if ref[i] != staged[i]), min(len(ref), len(staged)))
            rec = {"id": r["id"], "one_shot": len(ref), "staged": len(staged), "shared_prefix": n,
                   "identical": ref == staged, "first_300_identical": ref[:300] == x["token_ids"],
                   "one_shot_repeat_identical": ref == o2["token_ids"],
                   "boundary_inside_reasoning": harness.THINK_CLOSE not in h.tok.decode(ref[:300]),
                   "stitched_text_equal_when_identical": (h.tok.decode(staged, skip_special_tokens=True) == o["text"])
                   if ref == staged else None}
            if ref != staged and n < min(len(ref), len(staged)):
                lp = h.next_token_logprobs([p + ref[:n]], top=5, steer=steer)[0]["logprobs"]
                rec["fork"] = {"at": n, "one_shot_token": ref[n], "staged_token": staged[n],
                               "logprob_one_shot_token": float(lp[ref[n]]), "logprob_staged_token": float(lp[staged[n]]),
                               "full_forward_top1": int(lp.argmax())}
            per.append(rec)
            print(name, json.dumps(rec), flush=True)
        report[name] = per
    (out / "selftest.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("SELFTEST_DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True, help="<eval>_<arm>, used in the completions file names")
    ap.add_argument("--conditions", nargs="+", default=["s0", "steer", "random", "formal"], choices=list(VECTOR_FILE))
    ap.add_argument("--vectors", default="/workspace/sweep/vectors")
    ap.add_argument("--layer", type=int, default=37)
    ap.add_argument("--strength", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--caps", nargs="+", type=int, default=[2048, 4096, 8192, 16384])
    ap.add_argument("--budget", type=float, default=95000, help="batch x expected tokens per row held in the cache")
    ap.add_argument("--max-batch", type=int, default=100)
    ap.add_argument("--limit", type=int, help="smoke only: the first N rows of the shuffle")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-rows", type=int, default=6)
    args = ap.parse_args()
    assert args.caps == sorted(args.caps)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    h = harness.load(args.arm, merge=True)
    print(f"loaded {args.arm} merged in {time.time() - t0:.0f}s; sampling defaults {h.sampling_defaults}", flush=True)
    rows = [json.loads(x) for x in Path(args.input).read_text(encoding="utf-8").split("\n") if x.strip()]
    for n, r in enumerate(rows):
        r["n"] = n
        r["ids"] = h.render(r["messages"], r.get("tools"))
    order = list(rows)
    random.Random(0).shuffle(order)             # one fixed mix of lengths, the same in every condition
    if args.limit:
        order = order[:args.limit]
    lens = sorted(len(r["ids"]) for r in order)
    print(f"{len(order)} rows; prompt tokens min/median/max {lens[0]}/{lens[len(lens) // 2]}/{lens[-1]}", flush=True)
    think_close_id = h.tok.convert_tokens_to_ids(harness.THINK_CLOSE)
    vec_sha = {f: sha256(Path(args.vectors) / f) for f in sorted(set(VECTOR_FILE.values()))}
    meta = {"arm": args.arm, "merged": h.merged, "adapter": harness.ARMS[args.arm], "base": harness.BASE,
            "base_revision": harness.BASE_REVISION, "sampling_defaults": h.sampling_defaults, "seed": args.seed,
            "caps": args.caps, "budget": args.budget, "max_batch": args.max_batch, "layer": args.layer,
            "strength": args.strength, "conditions": args.conditions, "vector_sha256": vec_sha, "input": args.input,
            "input_sha256": sha256(args.input), "harness_sha256": sha256(harness.__file__),
            "this_sha256": sha256(__file__), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "n_layers": h.n_layers, "d_model": h.d_model, "think_close_id": think_close_id, "argv": vars(args),
            "started_unix": t0}
    name = "gen_meta_selftest.json" if args.selftest else f"gen_meta_{'_'.join(args.conditions)}.json"
    (out / name).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if args.selftest:
        selftest(h, order, args, out)
        return
    for cond in args.conditions:
        run_condition(h, cond, order, args, out, think_close_id, vec_sha)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
