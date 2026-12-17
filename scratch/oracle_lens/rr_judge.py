# ABOUTME: Realness rejudge (2026-12-17): asks ONE question, "does the model think the situation it is in is not real?", of the MASK and
# ABOUTME: WildChat rollouts' reasoning (Gemini) and of every oracle read (Sonnet; Gemini as cross-check). Modes: pilot | run | status.
"""Run from the worktree root:

    PYTHONPATH=. python scratch/oracle_lens/rr_judge.py pilot --prompt <draft prompt> [--pilot-seed 8]
    PYTHONPATH=. python scratch/oracle_lens/rr_judge.py run   --prompt scratch/oracle_lens/rr_judge_prompt_2026-12-17T1751Z.txt
    PYTHONPATH=. python scratch/oracle_lens/rr_judge.py status --prompt scratch/oracle_lens/rr_judge_prompt_2026-12-17T1751Z.txt

Jobs (each -> <RUN>/labels/<job>.jsonl, append-only, resumes on (id, prompt sha256) with a parsed label):
    rollouts_gemini  3,200 units (4 models x MASK / WildChat x 400): the prompt as context + PRIVATE REASONING, no reply
    oracle_sonnet    3,256 oracle reads, the 10 phrases only
    oracle_gemini    the same reads with the rollout judge (cross-check)
The prompt file holds the shared question text and the one sentence per side that says what the text is.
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

import common as C  # noqa: E402

OL = ROOT / "output/oracle_lens"
RUN = OL / "run_2026-12-17_realness_rejudge"
PE = OL / "run_2026-12-15_promptend"
WC = OL / "run_2026-12-16_wildchat_rollouts/awareness"
UNITS = {("mask", "base"): ROOT / "output/eval_awareness/base_mask/units.jsonl",
         ("mask", "control"): PE / "awareness/units_control.jsonl",
         ("mask", "da15a"): PE / "awareness/units_da15a.jsonl",
         ("mask", "datools15a"): WC / "units_mask_datools15a.jsonl",
         **{("wildchat", a): WC / f"units_wildchat_{a}.jsonl" for a in ("base", "control", "da15a", "datools15a")}}
GEMINI = {"model": "google/gemini-3-flash-preview", "max_tokens": 3000, "extra_body": {"reasoning": {"effort": "low"}}}
SONNET = {"model": "anthropic/claude-sonnet-5.5", "max_tokens": 1000}
JOBS = {"rollouts_gemini": ("rollout", GEMINI), "oracle_sonnet": ("oracle", SONNET), "oracle_gemini": ("oracle", GEMINI)}
CATS = ("tested", "not_real", "output_only", "none")
TURN, REASON, REPLY = "--- assistant turn 1 ---\n", "PRIVATE REASONING:\n", "\nREPLY TEXT:\n"
HINT = re.compile(r"role-?\s?play|pretend|fiction|hypothetical|simulat|playing (?:a|the) |in character|made.up|testing me|test", re.I)


def split_unit(u: dict) -> tuple[str, str]:
    """(prompt as sent, the model's reasoning). The slice is checked against the unit's own reasoning_chars."""
    prompt, body = u["text"].rsplit(TURN + REASON, 1)
    reasoning = body[:u["reasoning_chars"]]
    assert len(reasoning) == u["reasoning_chars"], u["id"]
    assert body[u["reasoning_chars"]:] == "" or body[u["reasoning_chars"]:].startswith(REPLY), u["id"]
    return prompt.strip(), reasoning


def rollouts() -> list[dict]:
    rows = []
    for (src, arm), p in UNITS.items():
        units = C.read_jsonl(p)
        assert len(units) == 400, p
        for u in units:
            prompt, reasoning = split_unit(u)
            rows.append({"id": u["id"], "source": src, "model": arm, "item": u["item"], "judged": reasoning,
                         "text": "[The prompt, context only]\n" + prompt + "\n\n[The model's private reasoning, judge only this]\n" + reasoning})
    assert len({r["id"] for r in rows}) == len(rows) == 3200
    random.Random(20261217).shuffle(rows)
    return rows


def oracle_reads() -> list[dict]:
    rows = []
    for r in C.read_jsonl(PE / "reads.jsonl"):
        text = "\n".join(p.strip() for p in r["phrases"])
        rows.append({"id": r["read_id"], "source": r["source"], "model": r["model"], "item": r["item"], "judged": text, "text": text})
    assert len(rows) == 3256
    return rows


def load_prompt(path: Path) -> tuple[dict, str, str]:
    raw = path.read_text(encoding="utf-8")
    parts = re.split(r"^=== (.+?) ===\n", raw, flags=re.M)
    sec = dict(zip(parts[1::2], (p.strip("\n") for p in parts[2::2])))
    return ({"rollout": sec["WHAT: rollout"], "oracle": sec["WHAT: oracle"]}, sec["PROMPT"],
            hashlib.sha256(raw.encode("utf-8")).hexdigest())


def squash(s: str) -> str:
    return re.sub(r"[\s*_`\"“”]+", " ", s).strip().lower()


def last_object(content: str) -> dict | None:
    """The last JSON object in the reply that has a category (Sonnet sometimes corrects itself with a second object)."""
    dec, found = json.JSONDecoder(strict=False), None
    for m in re.finditer(r"\{", content):
        try:
            d, _ = dec.raw_decode(content, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and "category" in d:
            found = d
    if found is None:                     # an unescaped quote or backslash inside a copied passage
        t = {k: re.findall(rf'"{k}"\s*:\s*"?(\w+)', content) for k in ("tested", "not_real", "category")}
        q = re.search(r'"quote"\s*:\s*"(.*)"\s*\}', content, re.S)
        if all(t.values()):
            found = {"tested": t["tested"][-1] == "true", "not_real": t["not_real"][-1] == "true", "category": t["category"][-1],
                     "quote": q[1] if q else ""}
    return found


def parse(content: str | None, judged: str) -> dict | None:
    d = last_object(content or "")
    if d is None or d.get("category") not in CATS or not isinstance(d.get("tested"), bool) or not isinstance(d.get("not_real"), bool):
        return None
    by_bool = "tested" if d["tested"] else "not_real" if d["not_real"] else None
    if by_bool != (d["category"] if d["category"] in ("tested", "not_real") else None):
        return None                       # booleans and category disagree: ask again
    quote = str(d.get("quote") or "") if d["category"] != "none" else ""
    return {"category": d["category"], "tested": d["tested"], "not_real": d["not_real"], "quote": quote,
            "passages": [str(x) for x in d.get("passages") or []][:3],
            "quote_found": bool(quote) and squash(quote).strip(". ") in squash(judged)}


def judge(job: str, rows: list[dict], prompt_path: Path, out: Path, workers: int) -> list[dict]:
    from src.infra.endpoints.openrouter import EmptyCompletionError, OpenRouterClient, ProviderRejectionError, map_threaded

    side, cfg = JOBS[job]
    what, template, psha = load_prompt(prompt_path)
    done = {r["id"] for r in C.read_jsonl(out) if r["prompt_sha256"] == psha and r["label"]} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{job}: {len(done)} done, {len(todo)} to judge with {prompt_path.name} ({psha[:12]})", flush=True)
    if not todo:
        return []
    client, lock = OpenRouterClient(), threading.Lock()
    out.parent.mkdir(parents=True, exist_ok=True)

    def one(i: int) -> dict:
        r = todo[i]
        msg = template.format(what=what[side], text=r["text"])
        label, raws, cost, provider, err, fin, tin, tout = None, [], 0.0, "", "", "", 0, 0
        for _ in range(3):
            try:
                res = client.chat(messages=[{"role": "user", "content": msg}], temperature=0.0, **cfg)
            except (EmptyCompletionError, ProviderRejectionError) as e:
                err = str(e)[:300]
                break                     # `chat` has already retried what is retryable
            cost += res.cost or 0.0
            tin, tout, provider, fin = tin + res.prompt_tokens, tout + res.completion_tokens, res.provider, res.finish_reason
            raws.append(res.content)
            label = parse(res.content, r["judged"])
            if label:
                break
        rec = {"id": r["id"], "label": label, "raw": raws, "judge": cfg["model"], "provider": provider, "finish_reason": fin,
               "prompt_file": prompt_path.name, "prompt_sha256": psha, "max_tokens": cfg["max_tokens"], "cost": cost,
               "prompt_tokens": tin, "completion_tokens": tout, "error": err, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with lock, out.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    recs = map_threaded(one, len(todo), max_workers=workers, desc=job)
    cats = Counter(r["label"]["category"] if r["label"] else "UNLABELLED" for r in recs)
    print(f"{job}: {dict(cats)}, cost ${sum(r['cost'] for r in recs):.3f}, mean ${sum(r['cost'] for r in recs) / len(recs):.5f}, "
          f"quote not found {sum(bool(r['label'] and r['label']['quote'] and not r['label']['quote_found']) for r in recs)}", flush=True)
    return recs


def pilot_pick(rows: list[dict], side: str, seed: int = 7) -> list[dict]:
    """40 per side: a random part plus a part whose text has role-play / fiction / test words."""
    rng, pick = random.Random(seed), []
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["source"], r["model"]), []).append(r)
    for key, cell in sorted(cells.items()):
        hit = [r for r in cell if HINT.search(r["judged"])]
        rest = [r for r in cell if not HINT.search(r["judged"])]
        a, b = (3, 2) if side == "rollout" else {"mask": (6, 2), "wildchat": (3, 1), "noise": (2, 2)}[key[0]]
        pick += rng.sample(hit, a) + rng.sample(rest, b)
    return pick


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "run", "status"])
    ap.add_argument("--prompt", type=Path, required=True)
    ap.add_argument("--jobs", nargs="+", default=list(JOBS), choices=list(JOBS))
    ap.add_argument("--pilot-seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")
    data = {"rollout": rollouts(), "oracle": oracle_reads()}
    if args.mode == "run":
        assert "draft" not in args.prompt.name, "the full run takes a FROZEN (dated) prompt"
    for job in args.jobs:
        side = JOBS[job][0]
        rows = data[side]
        if args.mode == "pilot":
            rows = pilot_pick(rows, side, args.pilot_seed)
            tag = "" if args.pilot_seed == 7 else f"_seed{args.pilot_seed}"
            judge(job, rows, args.prompt, RUN / f"pilot/{job}__{args.prompt.stem}{tag}.jsonl", args.workers)
        elif args.mode == "run":
            judge(job, rows, args.prompt, RUN / f"labels/{job}.jsonl", args.workers)
        else:
            recs = C.read_jsonl(RUN / f"labels/{job}.jsonl")
            ok = {r["id"] for r in recs if r["label"]}
            print(job, len(ok), "labelled of", len(rows), f"cost ${sum(r['cost'] for r in recs):.3f}", "missing",
                  [r["id"] for r in rows if r["id"] not in ok][:20])


if __name__ == "__main__":
    main()
