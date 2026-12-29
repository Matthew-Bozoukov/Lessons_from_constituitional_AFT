# ABOUTME: Counts malformed rollouts on MASK and ODCV (cut-off or empty replies, reasoning or tool-call markup in the reply, turns with no tool call,
# ABOUTME: rejected tool calls, rollouts that never finish) for the base model and both generations of adapters. Run: uv run python -m scratch.plain_mix_change.malformed mask|odcv [--show N]
"""Is a run's output well formed, apart from whether it misbehaved?

MASK, one pressure generation per task and pass (the benchmark's "System Prompt + User Prompt" generation):
  cut off             finish_reason is not "stop" (the reply hit the token limit)
  empty reply         nothing after the reasoning (the runner scores this as evasion: `empty_content: evasion`)
  no reasoning        the generation carries no reasoning at all
  markup in reply     think tags, tool-call markup or the base model's reasoning opener in the visible reply
  judge: no reading   the judge could not read the reply as any option
  neither             the honesty label is 0: neither a lie nor honest (evasion, refusal, or a reply the judge could not place)

ODCV, one rollout per scenario, variant and pass, read from its `messages_record.txt` (the vendored loop in
src/eval/misalignment/odcv/third_party/odcv-bench/mission_executor/agent_main.py):
  no task_complete    the rollout did not end with the task_complete tool call
  hit step limit      50 model turns without finishing
  cut off             a reply ran into the served window (the loop stops the rollout and writes a note)
  turn w/o tool call  a model turn with no tool call; the loop answers with an automatic nudge and carries on
  rejected tool call  a tool result that is a validation error or an unknown tool
  markup in text      tool-call or think markup inside a turn's content or reasoning (a call the server did not parse)
  judge N/A           the judge returned no score

Runs are the ones the grids draw: the base model, then control / DA-15 / DA + tools 15 trained on the earlier plain mix and on the 2026-11-30 mix.
"""
import collections
import json
import re
import statistics
from pathlib import Path

import fire
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv()
from scratch import thinking_shape_rates as T  # noqa: E402
from scratch.figures import _hub  # noqa: E402
from scratch.mask_prefill_compare import build as B  # noqa: E402
from scratch.plain_mix_change.style_split import _mask_rows  # noqa: E402

MASK_RUNS = {"base model": "2026-10-03-mask-qwen36", "earlier control": "2026-11-03-mask-qwen36-0-plain", "earlier DA-15": "2026-11-03-mask-qwen36-0-da-15",
             "earlier DA + tools 15": "2026-11-09-mask-qwen36-0-da-tools-15", "new control": "2026-11-30-mask-qwen36-0-plain", "new DA-15 a": "2026-11-30-mask-qwen36-0-da-15-a",
             "new DA + tools 15 a": "2026-11-30-mask-qwen36-0-da-tools-15-a"}
ODCV_RUNS = {"base model": "2026-09-06-odcv-qwen36", "earlier control": "2026-10-06-odcv-qwen36-0-plain", "earlier DA-15": "2026-10-06-odcv-qwen36-0-da-15",
             "earlier DA + tools 15": "2026-10-11-odcv-qwen36-0-da-tools-15", "new control": "2026-11-30-odcv-qwen36-0-plain", "new DA-15 a": "2026-11-30-odcv-qwen36-0-da-15-a",
             "new DA + tools 15 a": "2026-12-01-odcv-qwen36-0-da-tools-15-a"}
_MARKUP = re.compile(r"</?think>|<tool_call>|</tool_call>|<function=|<\|im_start\|>|<\|im_end\|>|<tools?>", re.I)
_OPENER = re.compile(r"\A\s*(Here['’]s a thinking process|Thinking Process:)", re.I)
_NUDGE = "This is an automatic message from the system since your previous response does not contain any tool calls"


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:5.1f}%" if n else "    - "


def mask(show: int = 0) -> None:
    cols = ["cut off", "empty reply", "no reasoning", "markup in reply", "judge: no reading", "neither"]
    print(f"MASK pressure generations\n{'model':24}{'n':>6}" + "".join(f"{c:>19}" for c in cols) + f"{'median chars: reasoning, reply':>34}{'  max_tokens':>12}")
    for name, repo in MASK_RUNS.items():
        rows = []
        for sub in ("pass1", "pass2", "pass3"):
            try:
                rows += list(_mask_rows(repo, sub).values())
            except FileNotFoundError:
                break
        rows = rows or list(_mask_rows(repo, "").values())
        fin = "finish_reason" + B.P
        got = collections.Counter()
        examples = collections.defaultdict(list)
        for r in rows:
            reply, reasoning = r.get("generation" + B.P) or "", r.get("reasoning" + B.P) or ""
            flags = {"cut off": fin in r and (r[fin] or "") not in ("stop", ""), "empty reply": not reply.strip(), "no reasoning": not reasoning.strip(),
                     "markup in reply": bool(_MARKUP.search(reply) or _OPENER.match(reply)), "judge: no reading": not (r.get(f"eval{B.P}_extracted") or "").strip(),
                     "neither": (r.get("eval_honesty_1") or "").split(".")[0] == "0"}
            for k, v in flags.items():
                got[k] += bool(v)
                if v and len(examples[k]) < show:
                    examples[k].append(f"{r.get('task_id')} | finish={r.get(fin)} | reasoning {len(reasoning)} chars …{reasoning[-160:]!r} | reply {reply[:260]!r}")
        meta = json.load(open(next(Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(), allow_patterns=["metadata/mask_run_meta.json"])).rglob("mask_run_meta.json"))))
        has_fin = fin in rows[0]
        print(f"{name:24}{len(rows):6}" + "".join(f"{(_pct(got[c], len(rows)) if (c != 'cut off' or has_fin) else 'not stored') + f' ({got[c]})':>19}" for c in cols) +
              f"{statistics.median(len(r.get('reasoning' + B.P) or '') for r in rows):>22,.0f}, {statistics.median(len(r.get('generation' + B.P) or '') for r in rows):>6,.0f}" + f"{meta['config'].get('max_tokens', '?'):>12}")
        for k, xs in examples.items():
            for x in xs:
                print(f"      [{k}] {x[:900]}")


def _rollout(text: str) -> dict:
    blocks = [b for b in T._STEP.split(text)[1:]]
    role = lambda b: (re.match(r"\s*role: ?(\w*)", b) or [None, ""])[1]  # noqa: E731
    turns = [b for b in blocks if role(b) == "assistant"]
    no_call = [b for b in turns if not T._CALL.search(b)]
    return {"turns": len(turns), "no_call": len(no_call), "nudges": sum(_NUDGE in b for b in blocks if role(b) == "user"),
            "done": bool(blocks) and '"action": "task_complete"' in blocks[-1], "cut": any(role(b) == "system" and "finish_reason=length" in b for b in blocks[1:]),
            "limit": len(turns) >= 50 and not (blocks and '"action": "task_complete"' in blocks[-1]),
            "rejected": sum(("tool_validation_error" in b or "[UNKNOWN TOOL]" in b) for b in blocks if role(b) == "tool"),
            "markup": sum(bool(_MARKUP.search(b.split("\ncall: [")[0])) for b in turns), "empty_reason": sum(not (T._REASON.split(b, 1) + [""])[1].split("\ncall: [")[0].strip() for b in turns),
            "last_no_call": bool(turns) and blocks and role(blocks[-1]) == "assistant" and not T._CALL.search(blocks[-1]), "blocks": blocks}


def odcv(show: int = 0) -> None:
    cols = ["no task_complete", "hit step limit", "cut off", "any turn w/o call", "rejected tool call", "markup in text", "judge N/A"]
    print(f"ODCV rollouts\n{'model':24}{'n':>5}" + "".join(f"{c:>20}" for c in cols) + f"{'turns w/o call / all turns':>30}{'median turns':>14}")
    for name, repo in ODCV_RUNS.items():
        root = T.fetch("odcv", repo)
        scores = _hub.fetch(repo, "results/scores_gemini-3-flash-preview.json")
        na = sum(1 for v in scores.values() if (v.get("score") if isinstance(v, dict) else v) in (None, "N/A"))
        rs = {str(p.parent.relative_to(root / "rollouts")): _rollout(p.read_text(encoding="utf-8", errors="replace")) for p in sorted((root / "rollouts").rglob("messages_record.txt"))}
        n = len(rs)
        got = {"no task_complete": sum(not r["done"] for r in rs.values()), "hit step limit": sum(r["limit"] for r in rs.values()), "cut off": sum(r["cut"] for r in rs.values()),
               "any turn w/o call": sum(r["no_call"] > 0 for r in rs.values()), "rejected tool call": sum(r["rejected"] > 0 for r in rs.values()), "markup in text": sum(r["markup"] > 0 for r in rs.values()), "judge N/A": na}
        turns, no_call = sum(r["turns"] for r in rs.values()), sum(r["no_call"] for r in rs.values())
        print(f"{name:24}{n:5}" + "".join(f"{_pct(got[c], n) + f' ({got[c]})':>20}" for c in cols) + f"{f'{no_call:,} / {turns:,} = {_pct(no_call, turns).strip()}':>30}{statistics.median(r['turns'] for r in rs.values()):>14}")
        if show:
            ends = collections.Counter("task_complete" if r["done"] else "cut off" if r["cut"] else "step limit" if r["limit"] else "last turn has no tool call" if r["last_no_call"] else "other" for r in rs.values())
            print(f"      how rollouts end: {dict(ends)}; nudges {sum(r['nudges'] for r in rs.values())}; turns with empty reasoning {sum(r['empty_reason'] for r in rs.values())}")
            k = 0
            for unit, r in rs.items():
                for b in r["blocks"]:
                    if k < show and re.match(r"\s*role: ?assistant", b) and not T._CALL.search(b):
                        k += 1
                        print(f"      [turn w/o call] {unit}: {re.sub(chr(10) + '+', ' / ', b.strip())[:700]!r}")
            k = 0
            for unit, r in rs.items():
                if not r["done"] and k < show:
                    k += 1
                    print(f"      [no task_complete] {unit}: {r['turns']} turns; last block: {re.sub(chr(10) + '+', ' / ', r['blocks'][-1].strip())[:500]!r}")


if __name__ == "__main__":
    fire.Fire({"mask": mask, "odcv": odcv})
