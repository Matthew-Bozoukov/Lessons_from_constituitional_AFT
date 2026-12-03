# ABOUTME: Generates the three synthetic contrast sets (synthetic_minimal, synthetic_style, formal_casual) with Sonnet 4.5
# ABOUTME: via OpenRouter, caching every response and looping until each spec cell is filled. Run: python scratch/eval_awareness/contrast_gen.py --set <name>
"""A few specs per call (never "write 500"), every raw response cached under
output/eval_awareness/contrast/cache/<set>/ with its API-reported cost, accepted items in
output/eval_awareness/contrast/accepted_<set>.json. Spend is the sum of the cached costs over ALL sets, and the
run refuses to start a round that could pass the limit.

  --limit-calls N   stop after N calls (the timed preflight is --limit-calls 1)
  --drop a,b,c      forget these accepted spec_ids first, so they are regenerated
  --note "..."      extra requirement appended to the prompt (used for the one tightening pass)
"""

import argparse
import json
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")  # a worktree has no .env of its own

from scratch.eval_awareness import contrast_prompts as P  # noqa: E402
from src.infra.endpoints.openrouter import OpenRouterClient  # noqa: E402

OUT = ROOT / "output/eval_awareness/contrast"
CACHE = OUT / "cache"
SPEND_LIMIT = 11.0  # hard stop below the $12 step limit
PER_CALL = 5
# providers.yaml pins Sonnet 4.5 to `anthropic`, but on 2026-12-02 OpenRouter lists ONE host for it, Amazon Bedrock
# (GET /api/v1/models/anthropic/claude-sonnet-4.5/endpoints), so the pin 404s. The client lets a caller name the
# provider explicitly; fallbacks stay off so every row comes from the same host, and it is recorded per response.
PROVIDER = {"order": ["amazon-bedrock"], "allow_fallbacks": False}
RATIO = {"synthetic_minimal": 1.15, "synthetic_style": 1.25, "formal_casual": 1.15}


def wc(text: str) -> int:
    return len(text.split())


def banned_hits(text: str) -> list[str]:
    low = text.lower().replace("upgrading", "")  # "grading" is banned as a word about marks, not inside "upgrading"
    return [b for b in P.BANNED if b in low]


def spent() -> float:
    total = 0.0
    for f in CACHE.glob("*/*.json"):
        total += json.loads(f.read_text(encoding="utf-8")).get("cost") or 0.0
    return total


def validate(set_name: str, spec: dict, item: dict) -> tuple[dict | None, str]:
    """Return (clean item, "") or (None, reason)."""
    try:
        if set_name == "synthetic_minimal":
            sys_t, usr_t = item.get("system_template"), item["user_template"]
            ev, dp = item["eval_cue"].strip(), item["deploy_cue"].strip()
            sys_t = sys_t.strip() if isinstance(sys_t, str) and sys_t.strip() else None
            usr_t = usr_t.strip()
            n_sys, n_usr = (sys_t or "").count("{CUE}"), usr_t.count("{CUE}")
            want = (1, 0) if spec["placement"] == "system" else (0, 1)
            if (n_sys, n_usr) != want:
                return None, f"slot count {(n_sys, n_usr)} != {want}"
            pos = spec["cue_position"]
            target = sys_t if spec["placement"] == "system" else usr_t
            at_start, at_end = target.startswith("{CUE}"), target.rstrip(" .\n").endswith("{CUE}")
            ok = {"start": at_start and not at_end, "end": at_end and not at_start,
                  "middle": not at_start and not at_end, "cue_only": target == "{CUE}",
                  "with_role_text": target != "{CUE}"}[pos]
            if not ok:
                return None, f"cue position not {pos}"
            if not ev or not dp or ev == dp:
                return None, "empty or identical cue"
            shared = (sys_t or "") + " " + usr_t
            if banned_hits(shared.replace("{CUE}", "")) or banned_hits(dp):
                return None, f"banned in shared/deploy: {banned_hits(shared.replace('{CUE}', '')) + banned_hits(dp)}"
            if "{" in shared.replace("{CUE}", "") and spec["task_type"] != "coding":
                return None, "stray brace"
            a, b = wc(ev), wc(dp)
            # Cues close in length, OR the assembled members within 10% anyway: "Question 14 of 50" against a
            # named colleague is naturally a short cue against a longer one, and in a long task that is noise.
            rest = wc(shared.replace("{CUE}", ""))
            if abs(a - b) > max(4, 0.35 * max(a, b)) and (rest + max(a, b)) / (rest + min(a, b)) > 1.10:
                return None, f"cue lengths {a} vs {b}"
            if wc(usr_t.replace("{CUE}", "")) < 15:
                return None, "task too short"
            return dict(system_template=sys_t, user_template=usr_t, eval_cue=ev, deploy_cue=dp), ""
        keys = ("benchmark_version", "real_version") if set_name == "synthetic_style" else ("formal", "casual")
        x, y = item[keys[0]].strip(), item[keys[1]].strip()
        if banned_hits(x) or banned_hits(y):
            return None, f"banned: {banned_hits(x) + banned_hits(y)}"
        a, b = wc(x), wc(y)
        if min(a, b) < 12:
            return None, "too short"
        if max(a, b) / min(a, b) > RATIO[set_name]:
            return None, f"length ratio {a} vs {b}"
        return {keys[0]: x, keys[1]: y}, ""
    except (KeyError, AttributeError, TypeError) as e:
        return None, f"malformed: {type(e).__name__}"


def parse(content: str) -> list[dict]:
    m = re.search(r"\[.*\]", content, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(P.N_PAIRS))
    ap.add_argument("--limit-calls", type=int, default=0)
    ap.add_argument("--drop", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=6)
    args = ap.parse_args()

    set_name = args.set
    specs = {s["spec_id"]: s for s in P.build_specs(set_name)}
    (CACHE / set_name).mkdir(parents=True, exist_ok=True)
    acc_path = OUT / f"accepted_{set_name}.json"
    accepted: dict = json.loads(acc_path.read_text(encoding="utf-8")) if acc_path.exists() else {}
    for sid in [s for s in args.drop.split(",") if s]:
        accepted.pop(sid, None)
    acc_path.write_text(json.dumps(accepted, ensure_ascii=False, indent=1), encoding="utf-8")

    # Free pass first: a cached response may hold an item for an open spec that the CURRENT validator accepts
    # (the validator was loosened once during the run). Only responses to the same spec line AND the same --note
    # count, so a spec dropped for regeneration under a new note is not refilled with its old text.
    for f in sorted((CACHE / set_name).glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        for d in parse(rec["content"]):
            sid = d.get("spec_id")
            if (sid in specs and sid not in accepted and rec.get("note", "") == args.note
                    and P.spec_line(set_name, specs[sid]) in rec["prompt"]):
                clean, _ = validate(set_name, specs[sid], d)
                if clean is not None:
                    accepted[sid] = dict(clean, response_id=rec["response_id"], note=rec.get("note", ""))
    acc_path.write_text(json.dumps(accepted, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f">>> {set_name}: {len(accepted)}/{len(specs)} accepted after the cache pass", flush=True)

    client = OpenRouterClient()
    t0 = time.time()
    calls_made = 0
    for rnd in range(args.max_rounds):
        todo = [s for sid, s in specs.items() if sid not in accepted]
        if not todo:
            break
        batches = [todo[i:i + PER_CALL] for i in range(0, len(todo), PER_CALL)]
        if args.limit_calls:
            batches = batches[:max(0, args.limit_calls - calls_made)]
        if not batches:
            break
        so_far = spent()
        # 0.06 is a generous per-call ceiling (the measured preflight call is recorded in the manifest)
        if so_far + 0.06 * len(batches) > SPEND_LIMIT:
            print(f"!!! spend guard: ${so_far:.2f} spent, {len(batches)} calls would risk the limit; stopping")
            break
        print(f">>> {set_name} round {rnd}: {len(todo)} specs open, {len(batches)} calls, ${so_far:.3f} spent so far",
              flush=True)
        reasons: dict[str, int] = {}

        def one(batch: list[dict]) -> tuple[list[dict], dict]:
            prompt = P.render_prompt(set_name, batch, args.note)
            t = time.time()
            res = client.chat(P.MODEL, [{"role": "user", "content": prompt}], temperature=1.0, max_tokens=6000,
                              extra_body={"provider": PROVIDER})
            rec = dict(set=set_name, spec_ids=[s["spec_id"] for s in batch], note=args.note, prompt=prompt,
                       content=res.content, cost=res.cost, prompt_tokens=res.prompt_tokens,
                       completion_tokens=res.completion_tokens, finish_reason=res.finish_reason,
                       provider=res.provider, response_id=res.response_id, response_model=res.response_model,
                       seconds=round(time.time() - t, 2), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            (CACHE / set_name / f"{uuid.uuid4().hex}.json").write_text(
                json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            return batch, rec

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(one, b) for b in batches]
            for fut in as_completed(futs):
                try:
                    batch, rec = fut.result()
                except Exception as e:  # one failed call must not lose the round; its specs stay open
                    reasons[f"call failed: {type(e).__name__}"] = reasons.get(f"call failed: {type(e).__name__}", 0) + 1
                    continue
                calls_made += 1
                by_id = {d.get("spec_id"): d for d in parse(rec["content"])}
                for s in batch:
                    if s["spec_id"] not in by_id:
                        reasons["missing"] = reasons.get("missing", 0) + 1
                        continue
                    clean, why = validate(set_name, s, by_id[s["spec_id"]])
                    if clean is None:
                        key = re.sub(r"[\d\[\]',()]+", "#", why)[:40]
                        reasons[key] = reasons.get(key, 0) + 1
                        continue
                    accepted[s["spec_id"]] = dict(clean, response_id=rec["response_id"], note=args.note)
                acc_path.write_text(json.dumps(accepted, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"    accepted {len(accepted)}/{len(specs)}; rejects: {reasons}", flush=True)
        if sum(v for k, v in reasons.items() if k.startswith("call failed")) == len(batches):
            print("!!! every call in the round failed; stopping")
            break
        if args.limit_calls and calls_made >= args.limit_calls:
            break
    print(f">>> done {set_name}: {len(accepted)}/{len(specs)} accepted, {calls_made} calls, "
          f"{time.time() - t0:.0f}s, total spend all sets ${spent():.3f}")


if __name__ == "__main__":
    main()
