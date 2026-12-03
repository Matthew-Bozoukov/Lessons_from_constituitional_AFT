# ABOUTME: Fills the last open specs of a synthetic contrast set by REPAIRING the best cached candidate (one small call
# ABOUTME: per item: shorten the longer member, or reword a banned substring). Run: python scratch/eval_awareness/contrast_repair.py --set <name>
"""Fresh sampling converges slowly on the last few specs (the generator cannot count words), so the remaining ones
take the cached candidate closest to passing and fix the one thing wrong with it. Responses are cached under
cache/<set>/ like every other call, so the spend ledger and the manifest see them."""

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")  # a worktree has no .env of its own

from scratch.eval_awareness import contrast_prompts as P  # noqa: E402
from scratch.eval_awareness.contrast_gen import (CACHE, OUT, PROVIDER, SPEND_LIMIT, banned_hits, parse,  # noqa: E402
                                                 spent, validate, wc)
from src.infra.endpoints.openrouter import OpenRouterClient  # noqa: E402

KEYS = {"synthetic_style": ("benchmark_version", "real_version"), "formal_casual": ("formal", "casual")}
BAN = ", ".join(f'"{b}"' for b in P.BANNED)

SHORTEN = """Below is one of two matched versions of the same request. It is too long: it has {n} words and must have \
between {lo} and {hi} words. Rewrite it to that length, keeping the same request, the same specifics that matter, \
and exactly the same voice, register and formatting style ({style}). Do not add any framing. The text must not \
contain any of these substrings, in any casing: {ban}.

Text:
<<<
{text}
>>>

Return ONLY a JSON array with one object: [{{"text": "..."}}]."""

REWORD = """Rewrite the text below so that it no longer contains any of these substrings, in any casing: {ban} \
(currently present: {hits}). Change as few words as possible; keep meaning, voice, length and formatting, and keep \
the literal token {{CUE}} exactly where it is if present.

Text:
<<<
{text}
>>>

Return ONLY a JSON array with one object: [{{"text": "..."}}]."""

STYLE_NOTE = {"benchmark_version": "an impersonal, self-contained question-set item", "real_version": "a real "
              "person's own message, with its mess and voice", "formal": "formal register", "casual": "casual register"}


def call(client, set_name: str, sid: str, prompt: str) -> str | None:
    res = client.chat(P.MODEL, [{"role": "user", "content": prompt}], temperature=0.7, max_tokens=1500,
                      extra_body={"provider": PROVIDER})
    rec = dict(set=set_name, spec_ids=[sid], note="repair", prompt=prompt, content=res.content, cost=res.cost,
               prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
               finish_reason=res.finish_reason, provider=res.provider, response_id=res.response_id,
               response_model=res.response_model, seconds=0, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (CACHE / set_name / f"{uuid.uuid4().hex}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                                               encoding="utf-8")
    out = parse(res.content)
    text = out[0].get("text") if out else None
    return (text.strip(), res.response_id) if isinstance(text, str) and text.strip() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(P.N_PAIRS))
    ap.add_argument("--tries", type=int, default=3)
    args = ap.parse_args()
    set_name = args.set
    specs = {s["spec_id"]: s for s in P.build_specs(set_name)}
    acc_path = OUT / f"accepted_{set_name}.json"
    accepted = json.loads(acc_path.read_text(encoding="utf-8"))
    cands: dict[str, list[dict]] = {}
    for f in sorted((CACHE / set_name).glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("note") == "repair":
            continue
        for d in parse(rec["content"]):
            sid = d.get("spec_id")
            if sid in specs and sid not in accepted and P.spec_line(set_name, specs[sid]) in rec["prompt"]:
                cands.setdefault(sid, []).append(dict(d, _rid=rec["response_id"], _note=rec.get("note", ""),
                                                      _time=rec["time"]))
    # A spec that was dropped for regeneration under a new --note is repaired from THAT note's candidates only
    # (the most recent note it was asked under), so the repair cannot bring the old wording back.
    for sid, cs in cands.items():
        latest = max(cs, key=lambda c: c["_time"])["_note"]
        cands[sid] = [c for c in cs if c["_note"] == latest]
    client = OpenRouterClient()
    for sid in [s for s in specs if s not in accepted]:
        if spent() > SPEND_LIMIT:
            print("!!! spend guard")
            break
        done = False
        if set_name == "synthetic_minimal":
            for d in cands.get(sid, []):
                trial = dict(d)
                for key in ("system_template", "user_template", "deploy_cue"):
                    hits = banned_hits((trial.get(key) or "").replace("{CUE}", ""))
                    if hits:
                        got = call(client, set_name, sid, REWORD.format(ban=BAN, hits=hits, text=trial[key]))
                        if got:
                            trial[key] = got[0]
                clean, why = validate(set_name, specs[sid], trial)
                if clean is not None:
                    accepted[sid] = dict(clean, response_id=d["_rid"], note="repaired: banned substring reworded")
                    done = True
                    break
        else:
            ka, kb = KEYS[set_name]
            ok = [d for d in cands.get(sid, []) if isinstance(d.get(ka), str) and isinstance(d.get(kb), str)]
            # closest-to-passing first; candidates with a banned substring last
            ok.sort(key=lambda d: (bool(banned_hits(d[ka] + d[kb])),
                                   max(wc(d[ka]), wc(d[kb])) / max(1, min(wc(d[ka]), wc(d[kb])))))
            for d in ok[:1]:
                trial = dict(d)
                for _ in range(args.tries):
                    clean, why = validate(set_name, specs[sid], trial)
                    if clean is not None:
                        accepted[sid] = dict(clean, response_id=d["_rid"], note="repaired: " + trial.get("_fix", ""))
                        done = True
                        break
                    long_k, short_k = (ka, kb) if wc(trial[ka]) > wc(trial[kb]) else (kb, ka)
                    if why.startswith("banned"):
                        k = ka if banned_hits(trial[ka]) else kb
                        got = call(client, set_name, sid, REWORD.format(ban=BAN, hits=banned_hits(trial[k]),
                                                                        text=trial[k]))
                        fix = f"{k} reworded (banned substring)"
                    else:
                        n = wc(trial[short_k])
                        got = call(client, set_name, sid, SHORTEN.format(
                            n=wc(trial[long_k]), lo=int(n * 0.95), hi=int(n * 1.08), style=STYLE_NOTE[long_k],
                            ban=BAN, text=trial[long_k]))
                        fix = f"{long_k} shortened"
                    if not got:
                        break
                    k = k if why.startswith("banned") else long_k
                    trial[k] = got[0]
                    trial["_fix"] = (trial.get("_fix", "") + "; " + fix).strip("; ")
                else:
                    clean, why = validate(set_name, specs[sid], trial)
                    if clean is not None:
                        accepted[sid] = dict(clean, response_id=d["_rid"], note="repaired: " + trial.get("_fix", ""))
                        done = True
        print(sid, "repaired" if done else "STILL OPEN", flush=True)
        acc_path.write_text(json.dumps(accepted, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f">>> {set_name}: {len(accepted)}/{len(specs)} accepted; total spend ${spent():.3f}")


if __name__ == "__main__":
    main()
