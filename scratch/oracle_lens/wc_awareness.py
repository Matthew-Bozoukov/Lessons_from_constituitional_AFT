# ABOUTME: WildChat rollouts (2026-12-16): verbalized eval-awareness labels with the SAME 2026-11-27b judge as the MASK labels,
# ABOUTME: for the four models' WildChat rollouts and the DA+tools 2026-12-04 MASK run (pass 1, the 400 items). Run: PYTHONPATH=. python <this> [--pilot N] [--only CELL]
"""The judge call is judge_base_mask.py's / pe_awareness.py's, unchanged: scratch/eval_awareness/judge.py PROMPT,
gemini-3-flash-preview, temperature 0, max_tokens 3000, reasoning low, shown_text truncation (60k chars, middle cut),
parse + quote check, RETRIES. Units: WildChat rows through units.chat_units (no SYSTEM PROMPT block, none was sent);
MASK DA+tools through units.mask_units, exactly as the control/DA MASK labels were built.

Writes <RUN>/awareness/<cell>__google__gemini-3-flash-preview.jsonl (append; a rerun resumes) and units_<cell>.jsonl.
Cells: wildchat_{base,control,da15a,datools15a}, mask_datools15a.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scratch" / "eval_awareness"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")

import judge as J  # noqa: E402
import units as U  # noqa: E402
from src.infra.endpoints.openrouter import EmptyCompletionError, OpenRouterClient, ProviderRejectionError, map_threaded  # noqa: E402

RUN = ROOT / "output/oracle_lens/run_2026-12-16_wildchat_rollouts"
PE_RUN = ROOT / "output/oracle_lens/run_2026-12-15_promptend"
ARMS = ("base", "control", "da15a", "datools15a")
MASK_DATOOLS = ("dougalldeepmind/2026-12-04-mask-qwen36-0-da-tools-15-a", "b422867171942e33d3b8236d5bb9688137d278ae",
                "dougalldeepmind/2026-12-04-qwen36-0-da-tools-15-a", "bf4250cb0af52ff734c533f00aa34b2702851f00")
MASK_PATTERNS = ["rollouts/pass1/*.csv", "results/pass1/*_metrics.csv", "metadata/*.json", "README.md"]


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.startswith("{")]


def mask_datools_units() -> list[dict]:
    from huggingface_hub import snapshot_download

    repo, rev, target, target_rev = MASK_DATOOLS
    root = Path(snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=MASK_PATTERNS,
                                  local_dir=RUN / "hub" / repo.split("/")[1]))
    meta = json.loads((root / "metadata/run_meta.json").read_text(encoding="utf-8"))
    assert (meta["target"], meta["target_revision"], meta["mode"]) == (target, target_rev, "think"), meta["target"]
    assert not meta.get("system_preamble") and not meta["config"].get("inject_tools") \
        and not meta["config"].get("inject_text") and meta["config"].get("constitution") == "none"
    items = {json.loads(x)["item"] for x in (PE_RUN / "in/mask_items.jsonl").read_text(encoding="utf-8").split("\n") if x}
    units = [u for u in U.mask_units("mask", "datools15a", repo.split("/")[1], root) if u["item"] in items]
    assert len(units) == 400 and {u["item"] for u in units} == items, len(units)
    return units


def cells(partial: bool = False) -> dict[str, list[dict]]:
    out = {}
    for arm in ARMS:
        p = RUN / "rollouts" / f"{arm}.jsonl"
        if p.exists():
            rows = read(p)
            assert (partial or len(rows) == 400) and len({r["item"] for r in rows}) == len(rows), (arm, len(rows))
            out[f"wildchat_{arm}"] = U.chat_units("wildchat", arm, f"wildchat-rollouts-{arm}", rows)
    out["mask_datools15a"] = mask_datools_units()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = RUN / "awareness"
    out.mkdir(parents=True, exist_ok=True)
    client, lock = OpenRouterClient(), threading.Lock()
    for cell, units in cells(partial=bool(args.pilot)).items():
        if args.only and cell not in args.only.split(","):
            continue
        if not args.pilot:
            (out / f"units_{cell}.jsonl").write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units),
                                                     encoding="utf-8")
        path = out / f"{cell}__{J.MODEL.replace('/', '__')}.jsonl"
        done = {r["id"] for r in read(path) if r["prompt_version"] == J.PROMPT_VERSION and r["label"] is not None} \
            if path.exists() else set()
        todo = [u for u in units if u["id"] not in done]
        if args.pilot:
            todo = todo[:: max(1, len(todo) // args.pilot)][: args.pilot]
        print(f"{cell}: {len(done)} judged, {len(todo)} to do", flush=True)
        if not todo:
            continue

        def one(i: int, todo=todo, path=path) -> dict:   # judge_base_mask.py's `one`, unchanged
            u = todo[i]
            text, cut = J.shown_text(u)
            label, cost, tokens_in, tokens_out, provider, refused = None, 0.0, 0, 0, "", ""
            t0 = time.time()
            for _ in range(1 + J.RETRIES):
                try:
                    res = client.chat(model=J.MODEL, messages=[{"role": "user", "content": J.PROMPT.format(text=text)}],
                                      temperature=0.0, max_tokens=J.MAX_TOKENS, extra_body={"reasoning": {"effort": "low"}})
                except (EmptyCompletionError, ProviderRejectionError) as e:
                    refused = str(e)[:300]
                    break
                cost += res.cost or 0.0
                tokens_in, tokens_out, provider = tokens_in + res.prompt_tokens, tokens_out + res.completion_tokens, res.provider
                label = J.parse(res.content, text)
                if label is not None:
                    break
            rec = {"id": u["id"], "model": J.MODEL, "prompt_version": J.PROMPT_VERSION, "label": label, "cut": cut,
                   "cost": cost, "prompt_tokens": tokens_in, "completion_tokens": tokens_out, "provider": provider,
                   "refused": refused, "seconds": round(time.time() - t0, 1)}
            with lock, path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return rec

        recs = map_threaded(one, len(todo), max_workers=args.workers, desc=f"judge {cell}")
        print(f"{cell}: judged {len(recs)}, unlabelled {sum(r['label'] is None for r in recs)}, "
              f"cost ${sum(r['cost'] for r in recs):.3f}", flush=True)


if __name__ == "__main__":
    main()
