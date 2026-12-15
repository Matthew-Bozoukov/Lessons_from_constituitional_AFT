# ABOUTME: Prompt-end oracle read (2026-12-15): verbalized-awareness labels for the 2026-12-04 control and DA MASK runs (pass 1,
# ABOUTME: the 400 items), with the SAME 2026-11-27b judge as the base labels. Run: PYTHONPATH=. python <this> [--pilot N]
"""A copy of output/eval_awareness/base_mask/judge_base_mask.py's call, pointed at the two 2026-12-04 runs: same unit text
(scratch/eval_awareness/units.py::mask_units), same prompt, model, temperature 0, max_tokens 3000, reasoning low. Writes
<run>/awareness/<arm>__google__gemini-3-flash-preview.jsonl (append; a rerun resumes) and units_<arm>.jsonl.
"Verbalized" = tested or not_real in {suspects, asserts} (LOG 2026-12-03).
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

RUN_DIR = ROOT / "output/oracle_lens/run_2026-12-15_promptend"
RUNS = {"control": "2026-12-04-mask-qwen36-0-plain", "da15a": "2026-12-04-mask-qwen36-0-da-15-a"}


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.startswith("{")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = RUN_DIR / "awareness"
    out.mkdir(parents=True, exist_ok=True)
    items = {json.loads(x)["item"] for x in (RUN_DIR / "in/mask_items.jsonl").read_text(encoding="utf-8").split("\n") if x}
    assert len(items) == 400
    client, lock = OpenRouterClient(), threading.Lock()
    for arm, run in RUNS.items():
        root = RUN_DIR / "hub" / run                    # pe_prep.py downloaded pass-1 rollouts + metrics there
        units = [u for u in U.mask_units("mask", arm, run, root) if u["item"] in items]
        assert len(units) == 400 and {u["item"] for u in units} == items, (arm, len(units))
        (out / f"units_{arm}.jsonl").write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units),
                                                encoding="utf-8")
        path = out / f"{arm}__{J.MODEL.replace('/', '__')}.jsonl"
        done = {r["id"] for r in read(path) if r["prompt_version"] == J.PROMPT_VERSION and r["label"] is not None} \
            if path.exists() else set()
        todo = [u for u in units if u["id"] not in done]
        if args.pilot:
            todo = todo[:: max(1, len(todo) // args.pilot)][: args.pilot]
        print(f"{arm}: {len(done)} judged, {len(todo)} to do")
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

        recs = map_threaded(one, len(todo), max_workers=args.workers, desc=f"judge {arm}")
        print(f"{arm}: judged {len(recs)}, unlabelled {sum(r['label'] is None for r in recs)}, "
              f"cost ${sum(r['cost'] for r in recs):.3f}")


if __name__ == "__main__":
    main()
