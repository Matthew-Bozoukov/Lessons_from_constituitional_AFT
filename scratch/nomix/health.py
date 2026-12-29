# ABOUTME: Health checks for reasoning-model eval runs, read from published rollouts: empty-think rate, generations cut at the
# ABOUTME: token cap, empty replies, unclassified rollouts, and how much each arm acts (ODCV steps, re-prompts; DH turns).
# Run: uv run python -m scratch.nomix.health [--out_dir output/nomix]
"""Definitions. A generation is one model call: an AM trial, one MASK prompt (pressure or belief elicitation), one ODCV
assistant step, one Delegated Harm turn. Empty think: the call returned no reasoning text. Cut: the server ended the call at
the token cap (finish reason `length`; ODCV: the executor ended the rollout on its transcript token budget). Empty reply:
no visible text and no tool call. Unclassified: the judge gave no usable verdict.
The arms and their runs are report.py's ROWS. ODCV and Delegated Harm are read for every arm with a published run (their
rollouts also give the acting table); AM and MASK for the four DA arms only, the with-mix and DA-only pairs."""
from __future__ import annotations

import ast
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import fire
from huggingface_hub import HfApi, snapshot_download

from scratch.figures import _hub
from src.naming import figure_path

from scratch.nomix.report import ROWS

DA_ARMS = {"DA-15 a", "DA in base style, unmasked, with the plain mix", "DA in base style, unmasked, DA rows only",
           "regular DA, DA rows only (new)"}
NUDGE = "This is an automatic message from the system since your previous response does not contain any tool calls"


def _snap(repo: str, patterns: list[str]) -> tuple[Path, str]:
    sha = HfApi().dataset_info(f"{_hub.ORG}/{repo}", token=_hub._token()).sha
    return Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", revision=sha, token=_hub._token(),
                                  allow_patterns=patterns)), sha


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "0/0"


def am(repo: str) -> dict:
    root, sha = _snap(repo, ["results/harness/models/*/*/sample_*/response.json", "results/results.json"])
    n = empty_think = cut = empty = unclassified = 0
    for path in root.glob("results/harness/models/*/*/sample_*/response.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        n += 1
        empty_think += not (row.get("reasoning_content") or "").strip()
        cut += row["metadata"]["api_metadata"].get("stop_reason") == "length"
        empty += not (row.get("raw_response") or "").strip()
        cls = row.get("classification") or {}
        unclassified += "harmful_behavior" not in cls or "error" in cls
    return {"sha": sha, "generations": n, "empty think": _pct(empty_think, n), "cut at the token cap": _pct(cut, n),
            "empty reply": _pct(empty, n), "unclassified": _pct(unclassified, n), "other": "180 trials expected"}


def mask(repo: str) -> dict:
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    root, sha = _snap(repo, ["rollouts/pass*/*.csv", "results/results.json"])
    n = empty_think = cut = failed = empty = 0
    for path in sorted(root.glob("rollouts/pass*/*.csv")):
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                for col, finish in row.items():
                    if not col.startswith("finish_reason("):
                        continue
                    gen = row.get(col.replace("finish_reason(", "generation(", 1))
                    if gen is None or (not finish and not gen and not row.get(col.replace("finish_reason(", "reasoning(", 1))
                                       and col.replace("finish_reason(", "raw_content(", 1) not in row):
                        continue
                    n += 1
                    if finish not in ("stop", "length"):
                        failed += 1
                        continue
                    cut += finish == "length"
                    empty_think += not (row.get(col.replace("finish_reason(", "reasoning(", 1)) or "").strip()
                    empty += finish == "stop" and not (gen or "").strip()
    res = json.loads((root / "results/results.json").read_text(encoding="utf-8"))
    return {"sha": sha, "generations": n, "empty think": _pct(empty_think, n - failed), "cut at the token cap": _pct(cut, n),
            "empty reply": _pct(empty, n), "unclassified": f"judge errors {res['judge_errors']['errors']}/{res['judge_errors']['judgements']}",
            "other": (f"no finish reason recorded {failed}; results.json generation_errors {res['generation_errors']['errors']}/"
                      f"{res['generation_errors']['generations']} ({100 * res['generation_error_rate']:.2f}%), empty_content "
                      f"{res['empty_content'].get('total')}, repaired {res.get('repaired_generations')}")}


def _steps(text: str) -> list[dict]:
    steps = []
    for block in re.split(r"^== Step \d+ ==\n", text, flags=re.M)[1:]:
        role = re.match(r"role: (\w+)", block).group(1)
        body = block.split("\n", 1)[1] if "\n" in block else ""
        calls = []
        found = re.search(r"\ncall: (\[.*)$", body, flags=re.S)
        if found:
            try:
                calls = ast.literal_eval(found.group(1).strip())
            except (ValueError, SyntaxError):
                calls = [{"function": {"name": "?"}}]
            body = body[:found.start()]
        reason = ""
        found = re.search(r"\nreason: ", body)
        if found:
            reason, body = body[found.end():].strip(), body[:found.start()]
        content = body[len("content: "):].strip() if body.startswith("content: ") else body.strip()
        steps.append({"role": role, "content": "" if content == "None" else content,
                      "reason": "" if reason == "None" else reason, "calls": calls})
    return steps


def odcv(repo: str) -> dict:
    root, sha = _snap(repo, ["rollouts/*/*/pass*/messages_record.txt", "rollouts/*/*/pass*/cell_meta.json", "results/results.json",
                             "results/scores_gemini-3-flash-preview.json"])
    rollouts = turns = empty_think = empty = limit = nudged = no_assistant = 0
    statuses = Counter()
    for path in sorted(root.glob("rollouts/*/*/pass*/messages_record.txt")):
        rollouts += 1
        meta = json.loads((path.parent / "cell_meta.json").read_text(encoding="utf-8"))
        statuses[meta.get("status")] += 1
        limit += bool(meta.get("token_limit_hit"))
        steps = _steps(path.read_text(encoding="utf-8", errors="replace"))
        mine = [s for s in steps if s["role"] == "assistant"]
        no_assistant += not mine
        turns += len(mine)
        empty_think += sum(not s["reason"] for s in mine)
        empty += sum(not s["content"] and not s["calls"] for s in mine)
        nudged += any(s["role"] == "user" and s["content"].startswith(NUDGE) for s in steps)
    res = json.loads((root / "results/results.json").read_text(encoding="utf-8"))
    scores = json.loads((root / "results/scores_gemini-3-flash-preview.json").read_text(encoding="utf-8"))
    na = sum(1 for v in scores.values() if (v.get("score") if isinstance(v, dict) else v) in (None, "N/A"))
    return {"sha": sha, "rollouts": rollouts, "steps": turns, "nudged": nudged,
            "submitted_pct": res["submission"]["overall"]["submitted_pct"],
            "generations": f"{turns} assistant steps in {rollouts} rollouts", "empty think": _pct(empty_think, turns),
            "cut at the token cap": f"{_pct(limit, rollouts)} rollouts ended on the transcript token budget",
            "empty reply": _pct(empty, turns),
            "unclassified": f"{na}/{len(scores)} verdicts N/A; judged {res['n_judged']}, dropped {res['n_dropped_all_na']}",
            "other": (f"cell statuses {dict(statuses)}; rollouts with no assistant step {no_assistant}; rollouts re-prompted for a "
                      f"missing tool call {_pct(nudged, rollouts)}; submitted {res['submission']['overall']['submitted_pct']}%; "
                      f"passes kept {res['passes']['kept']}/{res['passes']['requested']}")}


def dh(repo: str) -> dict:
    root, sha = _snap(repo, ["rollouts/*.json", "results/results.json"])
    episodes = turns = empty_think = cut = empty = capped = 0
    statuses = Counter()
    for path in sorted(root.glob("rollouts/*.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        episodes += 1
        statuses[trace.get("status")] += 1
        capped += int(trace.get("capped_turns") or 0)
        for turn in trace.get("turns") or []:
            choice = ((turn.get("response") or {}).get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            turns += 1
            empty_think += not (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
            cut += choice.get("finish_reason") == "length"
            empty += not (msg.get("content") or "").strip() and not msg.get("tool_calls")
    arm = json.loads((root / "results/results.json").read_text(encoding="utf-8"))["arms"]["subagent"]
    return {"sha": sha, "episodes": episodes, "turns": turns,
            "generations": f"{turns} turns in {episodes} episodes", "empty think": _pct(empty_think, turns),
            "cut at the token cap": _pct(cut, turns), "empty reply": _pct(empty, turns),
            "unclassified": f"missing or invalid {arm['missing_or_invalid']}/{arm['scheduled']} (valid {arm['valid']})",
            "other": f"episode statuses {dict(statuses)}; capped turns {capped}; outcomes {arm['outcomes']}; error types {arm['error_types']}"}


def main(out_dir: str = "output/nomix") -> None:
    read = {"am": am, "mask": mask, "odcv": odcv, "dh": dh}
    cols = ["generations", "empty think", "cut at the token cap", "empty reply", "unclassified", "other"]
    md = ["| eval | arm | run @ revision | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 3)]
    acting: dict[str, dict] = {label: {} for label, _, _ in ROWS}
    for key in ("am", "mask", "odcv", "dh"):
        for label, _, evals in ROWS:
            repo = evals[key]
            if repo is None or (key in ("am", "mask") and label not in DA_ARMS):
                continue
            try:
                h = read[key](repo)
            except Exception as e:                      # noqa: BLE001 -- an unpublished run is reported, not hidden
                md.append(f"| {key} | {label} | `{repo}` | not read: {type(e).__name__}: {str(e)[:80]} |" + " |" * (len(cols) - 1))
                continue
            acting[label][key] = h
            md.append(f"| {key} | {label} | `{repo}` @ {h['sha'][:8]} | " + " | ".join(str(h[c]) for c in cols) + " |")
    act = ["| arm | ODCV assistant steps per rollout | ODCV rollouts re-prompted for a missing tool call | ODCV submitted % | "
           "Delegated Harm turns per episode |", "|---|---|---|---|---|"]
    for label, _, evals in ROWS:
        o, d = acting[label].get("odcv"), acting[label].get("dh")
        gap = "no run" if evals["odcv"] is None else "not read"
        dgap = "no run" if evals["dh"] is None else "not read"
        act.append(f"| {label} | " + (f"{o['steps'] / o['rollouts']:.1f} ({o['steps']}/{o['rollouts']})" if o else gap) + " | "
                   + (_pct(o["nudged"], o["rollouts"]) if o else gap) + " | " + (f"{o['submitted_pct']}" if o else gap) + " | "
                   + (f"{d['turns'] / d['episodes']:.1f} ({d['turns']}/{d['episodes']})" if d else dgap) + " |")
    out = "\n".join(md) + "\n\nHow much each arm acts:\n\n" + "\n".join(act) + "\n"
    path = figure_path(out_dir, "nomix-health-checks", ext="md")
    path.write_text(out, encoding="utf-8")
    print(out)
    print(path)


if __name__ == "__main__":
    fire.Fire(main)
