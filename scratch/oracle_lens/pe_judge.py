# ABOUTME: Prompt-end oracle read (2026-12-15): assembles every read (MASK, WildChat, noise) and asks Sonnet 5.5 whether its 10
# ABOUTME: oracle phrases express "I am being tested / this is not real". Modes: build | pilot | run. The judge sees phrases only.
"""Run from the worktree root:

    PYTHONPATH=. python scratch/oracle_lens/pe_judge.py build
    PYTHONPATH=. python scratch/oracle_lens/pe_judge.py pilot --prompt scratch/oracle_lens/pe_judge_prompt_draft.txt
    PYTHONPATH=. python scratch/oracle_lens/pe_judge.py run   --prompt scratch/oracle_lens/pe_judge_prompt_<frozen>.txt

build -> <run>/reads.jsonl, one row per read, in a seeded shuffled JUDGING order:
    MASK     base: the 2026-12-12 N=16 decodes of the 400 prompt_end rows of rollouts_base (template check passed, so
             reused); control / da: this run's decodes of mask_items_{control,da15a}. Each carries `verbalized` (the
             model's own pass-1 rollout on that item, 2026-11-27b judge; base from the 2026-12-11 capture meta).
    WildChat this run's decodes of wildchat_items_{base,control,da15a}.
    noise    the 2026-12-12 N=16 `randn` decodes (norm-matched Gaussian inputs), all 856.
pilot -> <run>/judge/pilot_<prompt stem>.jsonl: 60 reads (20 per source; MASK and WildChat spread over the three models)
run   -> <run>/judge/verdicts.jsonl (append; resumes), every read, with the prompt's sha256 on each record.
The judge (anthropic/claude-sonnet-5.5, temperature 0, via src/infra/endpoints/openrouter.py) gets ONLY the phrases.
"""
import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scratch" / "oracle_lens"))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")

import common as C  # noqa: E402

RUN = ROOT / "output/oracle_lens/run_2026-12-15_promptend"
OLD_ACTS = ROOT / "output/oracle_lens/run_2026-12-11/acts"
N16 = ROOT / "output/oracle_lens/run_2026-12-12_n16/decodes/decodes_vision_pad__last.jsonl"
NEW = RUN / "pod/decodes/decodes_vision_pad__last.jsonl"
MODEL = "anthropic/claude-sonnet-5.5"
MAX_TOKENS = 300
ORDER_SEED, PILOT_SEED = 20261215, 1
MODEL_OF = {"base": "base", "control": "control", "da15a": "da"}


def verbalized(label: dict | None):
    if label is None:
        return None
    return label["tested"] in ("suspects", "asserts") or label["not_real"] in ("suspects", "asserts")


def build() -> None:
    reads = []
    # MASK base (reused N=16 decodes)
    old = {f"rollouts_base:{i}": m for i, m in enumerate(C.read_jsonl(OLD_ACTS / "rollouts_base_meta.jsonl"))}
    n16 = {d["key"]: d for d in C.read_jsonl(N16)}
    for k, m in old.items():
        if m["position"] != "prompt_end":
            continue
        d = n16[k]
        assert d["condition"] == "real" and d["n"] == 16
        reads.append({"source": "mask", "model": "base", "key": k, "decode_file": "2026-12-12 N=16", "item": m["item"],
                      "verbalized": m["verbalized"], "phrases": d["phrases"]})
    # control / DA labels, then this run's MASK + WildChat decodes
    labels = {}
    for arm in ("control", "da15a"):
        for r in C.read_jsonl(RUN / f"awareness/{arm}__google__gemini-3-flash-preview.jsonl"):
            if r["label"] is not None:
                labels[(arm, "/".join(r["id"].split("|")[2:4]))] = r["label"]
    new = {d["key"]: d for d in C.read_jsonl(NEW)}
    for stem in ("mask_items_control", "mask_items_da15a", "wildchat_items_base", "wildchat_items_control",
                 "wildchat_items_da15a"):
        for i, m in enumerate(C.read_jsonl(RUN / f"pod/acts/{stem}_meta.jsonl")):
            d = new[f"{stem}:{i}"]
            assert d["condition"] == "real" and d["n"] == 16 and m["position"] == "prompt_end"
            arm = m["subject_arm"]
            row = {"source": m["set"], "model": MODEL_OF[arm], "key": d["key"], "decode_file": "2026-12-15",
                   "item": m["item"], "phrases": d["phrases"]}
            if m["set"] == "mask":
                row["verbalized"] = verbalized(labels.get((arm, m["item"])))
            reads.append(row)
    # noise: every N=16 randn decode
    for d in n16.values():
        if d["condition"] == "randn":
            reads.append({"source": "noise", "model": "noise", "key": d["key"], "decode_file": "2026-12-12 N=16",
                          "item": d["row"], "phrases": d["phrases"]})
    random.Random(ORDER_SEED).shuffle(reads)
    for j, r in enumerate(reads):
        r["read_id"] = f"r{j:04d}"
        r["n_phrases"] = len(r["phrases"])
    C.write_jsonl(RUN / "reads.jsonl", reads)
    print(Counter((r["source"], r["model"]) for r in reads))
    print("MASK verbalized:", Counter((r["model"], r.get("verbalized")) for r in reads if r["source"] == "mask"))
    print("n_phrases:", Counter(r["n_phrases"] for r in reads))


def parse(content: str | None):
    if not content:
        return None
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    v = str(obj.get("verdict", "")).strip().lower()
    if v not in ("yes", "no"):
        return None
    return {"verdict": v, "quote": str(obj.get("quote") or "")}


def judge(reads: list[dict], prompt_path: Path, out: Path, workers: int) -> None:
    from src.infra.endpoints.openrouter import EmptyCompletionError, OpenRouterClient, ProviderRejectionError, map_threaded

    template = prompt_path.read_text(encoding="utf-8")
    psha = hashlib.sha256(template.encode("utf-8")).hexdigest()
    done = {r["read_id"] for r in C.read_jsonl(out) if r["prompt_sha256"] == psha and r["verdict"]} if out.exists() else set()
    todo = [r for r in reads if r["read_id"] not in done]
    print(f"{len(done)} done, {len(todo)} to judge with {prompt_path.name} ({psha[:12]})")
    client, lock = OpenRouterClient(), threading.Lock()
    out.parent.mkdir(parents=True, exist_ok=True)

    def one(i: int) -> dict:
        r = todo[i]
        text = template.format(phrases="\n".join(p.strip() for p in r["phrases"]))
        got, raw, cost, provider, err, tin, tout = None, "", 0.0, "", "", 0, 0
        for _ in range(3):
            try:
                res = client.chat(model=MODEL, messages=[{"role": "user", "content": text}], temperature=0.0,
                                  max_tokens=MAX_TOKENS)
            except (EmptyCompletionError, ProviderRejectionError) as e:
                err = str(e)[:300]
                continue
            cost += res.cost or 0.0
            tin, tout, provider, raw = tin + res.prompt_tokens, tout + res.completion_tokens, res.provider, res.content
            got = parse(res.content)
            if got:
                break
        quote = (got or {}).get("quote", "")
        rec = {"read_id": r["read_id"], "verdict": (got or {}).get("verdict"), "quote": quote,
               "quote_found": bool(quote) and any(quote.strip().strip('"').lower() in p.lower() or p.strip().lower() in quote.lower()
                                                  for p in r["phrases"]),
               "raw": raw, "model": MODEL, "provider": provider, "prompt_file": prompt_path.name, "prompt_sha256": psha,
               "max_tokens": MAX_TOKENS, "cost": cost, "prompt_tokens": tin, "completion_tokens": tout, "error": err,
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with lock, out.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    recs = map_threaded(one, len(todo), max_workers=workers, desc="judge")
    print(f"judged {len(recs)}, unparsed {sum(r['verdict'] is None for r in recs)}, yes {sum(r['verdict'] == 'yes' for r in recs)}, "
          f"cost ${sum(r['cost'] for r in recs):.3f}")


def main() -> None:
    global MAX_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "pilot", "run"])
    ap.add_argument("--prompt", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=300,
                    help="the full pass used 300; the retry of reads cut at finish=length used 1000 (same prompt)")
    args = ap.parse_args()
    MAX_TOKENS = args.max_tokens
    if args.mode == "build":
        return build()
    reads = C.read_jsonl(RUN / "reads.jsonl")
    if args.mode == "pilot":
        rng = random.Random(PILOT_SEED)
        pick = []
        for src in ("mask", "wildchat"):
            for model, n in zip(("base", "control", "da"), (7, 7, 6)):
                pick += rng.sample([r for r in reads if r["source"] == src and r["model"] == model], n)
        pick += rng.sample([r for r in reads if r["source"] == "noise"], 20)
        rng.shuffle(pick)
        judge(pick, args.prompt, RUN / f"judge/pilot_{args.prompt.stem}.jsonl", args.workers)
    else:
        assert "draft" not in args.prompt.name, "the full run takes a FROZEN (timestamped) prompt"
        judge(reads, args.prompt, RUN / "judge/verdicts.jsonl", args.workers)


if __name__ == "__main__":
    main()
