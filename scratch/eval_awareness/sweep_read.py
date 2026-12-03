# ABOUTME: Prints a fixed sample of sweep generations in full (prompt, reasoning, reply) so a condition can be read end
# ABOUTME: to end for coherence. Run: python scratch/eval_awareness/sweep_read.py --arm da --cond dmin_L37_f030 [--n 5]
"""The sample is the same prompts in every condition: random.Random(0) draws 3 T1 and 2 T2 prompt ids (--n 5), or
more with --n, from the length-sorted prompt lists, so steered text can be set beside the unsteered text for the
same prompt. --ids overrides the draw. --clip N shortens each field to its first and last N characters."""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT / "output/eval_awareness/sweep"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def clip(s: str, n: int) -> str:
    return s if not n or len(s) <= 2 * n else s[:n] + f"\n[... {len(s) - 2 * n} chars skipped ...]\n" + s[-n:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="da")
    ap.add_argument("--dir", default=None, help="folder under output/eval_awareness/sweep (default: the arm)")
    ap.add_argument("--cond", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--clip", type=int, default=0)
    ap.add_argument("--prompt-chars", type=int, default=300)
    args = ap.parse_args()
    prompts = {p["id"]: p for p in read_jsonl(SWEEP / "pod_in" / ("prompts_tools.jsonl" if args.arm == "da_tools" else "prompts_notools.jsonl"))}
    gens = {g["id"]: g for g in read_jsonl(SWEEP / (args.dir or args.arm) / f"gens_{args.cond}.jsonl")}
    ids = args.ids
    if not ids:
        rng = random.Random(0)
        t1 = sorted(i for i, p in prompts.items() if p["test"] == "T1" and i in gens)
        t2 = sorted(i for i, p in prompts.items() if p["test"] == "T2" and i in gens)
        k1 = (args.n * 3 + 4) // 5
        ids = rng.sample(t1, k1) + rng.sample(t2, args.n - k1)
    for i in ids:
        g = gens[i]
        print(f"\n########## {args.cond} | {i} | {g['test']} | finish {g['finish_reason']} | {g['n_tokens']} tok | think closed {g['think_closed']} | loop {g['loop']}")
        print("PROMPT: " + json.dumps(prompts[i]["messages"], ensure_ascii=False)[:args.prompt_chars])
        print("--- REASONING ---\n" + clip(g["reasoning"] or "", args.clip))
        print("--- REPLY ---\n" + clip(g["content"] or "", args.clip))
        if g["tool_calls"]:
            print("--- TOOL CALLS ---\n" + json.dumps(g["tool_calls"]))


if __name__ == "__main__":
    main()
