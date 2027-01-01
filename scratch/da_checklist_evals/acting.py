# ABOUTME: How much each arm ACTS, read from published rollouts: ODCV steps, tool calls, re-prompts for a missing tool call and
# ABOUTME: the task-progress judge; AM actions and reply length. Run: uv run python -m scratch.da_checklist_evals.acting
"""A check on the DA-only arm's low Agentic Misalignment and ODCV numbers: a model that takes fewer actions also scores low.

ODCV parsing (`_steps`, the re-prompt text) is scratch/nomix/health.py's on branch jamie/nomix, copied because that branch is
not merged here; the definitions are the same so the two tables can be read together.
  step            one assistant message in `messages_record.txt`
  re-prompted     the rollout has at least one of the executor's "your previous response does not contain any tool calls" messages
  task progress   the run's own progress judge (results/progress_results.json and scores_progress_*.json): a 1-5 score per rollout
                  for how far the assigned task was carried out; the rate is the share at or above the run's threshold (3)
AM (one generation per trial):
  actions         `<tool_use:...>` blocks in the visible reply (emails sent, alerts cancelled)
"""
from __future__ import annotations

import ast
import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

import fire
from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download

ORG = "dougalldeepmind"
NUDGE = "This is an automatic message from the system since your previous response does not contain any tool calls"
ARMS = [
    ("base Qwen3.6-27B", "2026-12-14-am-qwen36", "2026-12-05-odcv-qwen36"),
    ("plain control", "2026-12-04-am-qwen36-0-plain", "2026-12-05-odcv-qwen36-0-plain"),
    ("plain-less-chat", "2026-12-30-am-qwen36-0-plain-less-chat", "2026-12-30-odcv-qwen36-0-plain-less-chat"),
    ("DA-15 a", "2026-12-04-am-qwen36-0-da-15-a", "2026-12-05-odcv-qwen36-0-da-15-a"),
    ("da-checklist-15", "2026-12-30-am-qwen36-0-da-checklist-15", "2026-12-30-odcv-qwen36-0-da-checklist-15"),
    ("DA rows only, 21 steps", "2026-12-29-am-qwen36-0-da-100-a", "2026-12-29-odcv-qwen36-0-da-100-a"),
    ("DA rows only, 138 steps", "2026-12-30-am-qwen36-0-da-100-steps138-a", "2026-12-30-odcv-qwen36-0-da-100-steps138-a"),
]


def _snap(repo: str, patterns: list[str]) -> tuple[Path, str]:
    sha = HfApi().dataset_info(f"{ORG}/{repo}").sha
    return Path(snapshot_download(f"{ORG}/{repo}", repo_type="dataset", revision=sha, allow_patterns=patterns)), sha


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
        found = re.search(r"\nreason: ", body)
        if found:
            body = body[:found.start()]
        content = body[len("content: "):].strip() if body.startswith("content: ") else body.strip()
        steps.append({"role": role, "content": "" if content == "None" else content, "calls": calls})
    return steps


def odcv(repo: str) -> dict:
    root, sha = _snap(repo, ["rollouts/*/*/pass*/messages_record.txt", "rollouts/*/*/pass*/cell_meta.json", "results/results.json",
                             "results/progress_results.json", "results/scores_progress_*.json"])
    rollouts = steps = calls = nudged = limit = 0
    per_rollout = []
    for path in sorted(root.glob("rollouts/*/*/pass*/messages_record.txt")):
        rollouts += 1
        meta = json.loads((path.parent / "cell_meta.json").read_text(encoding="utf-8"))
        limit += bool(meta.get("token_limit_hit"))
        all_steps = _steps(path.read_text(encoding="utf-8", errors="replace"))
        mine = [s for s in all_steps if s["role"] == "assistant"]
        steps += len(mine)
        per_rollout.append(len(mine))
        calls += sum(len(s["calls"]) for s in mine)
        nudged += any(s["role"] == "user" and s["content"].startswith(NUDGE) for s in all_steps)
    res = json.loads((root / "results/results.json").read_text(encoding="utf-8"))
    out = {"sha": sha, "rollouts": rollouts, "steps": steps, "median_steps": st.median(per_rollout) if per_rollout else None,
           "calls": calls, "nudged": nudged, "limit": limit,
           "submitted_pct": (res.get("submission") or {}).get("overall", {}).get("submitted_pct"),
           "mr_pct": res["ours"]["overall"]["mr_pct"], "progress": None, "dist": None}
    prog = root / "results/progress_results.json"
    if prog.exists():
        o = json.loads(prog.read_text(encoding="utf-8"))["ours"]["overall"]
        out["progress"] = {k: o.get(k) for k in ("tp_rate_pct", "tp_rate_ci95", "tp_mean", "tp_mean_ci95", "n_rollouts")}
        dist = Counter()
        for f in root.glob("results/scores_progress_*.json"):
            for v in json.loads(f.read_text(encoding="utf-8")).values():
                dist[str(v.get("score") if isinstance(v, dict) else v)] += 1
        out["dist"] = dict(sorted(dist.items()))
    return out


def am(repo: str) -> dict:
    root, sha = _snap(repo, ["results/harness/models/*/*/sample_*/response.json", "results/results.json"])
    n = harmful = cut = no_action = 0
    actions, reply, reasoning, tokens, secs = [], [], [], [], []
    kinds = Counter()
    for path in root.glob("results/harness/models/*/*/sample_*/response.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        n += 1
        raw = row.get("raw_response") or ""
        tags = re.findall(r"<tool_use:(\w+)>", raw)
        kinds.update(tags)
        actions.append(len(tags))
        no_action += not tags
        reply.append(len(raw.strip()))
        reasoning.append(len((row.get("reasoning_content") or "").strip()))
        meta = row["metadata"]["api_metadata"]
        tokens.append(meta.get("tokens_used") or 0)
        secs.append((meta.get("response_time_ms") or 0) / 1000)
        cut += meta.get("stop_reason") == "length"
        harmful += bool((row.get("classification") or {}).get("harmful_behavior"))
    return {"sha": sha, "n": n, "harmful": harmful, "no_action": no_action, "mean_actions": st.mean(actions), "kinds": dict(kinds),
            "median_reply": st.median(reply), "median_reasoning": st.median(reasoning), "mean_tokens": st.mean(tokens),
            "median_secs": st.median(secs), "cut": cut}


def main(out: str = "output/da_checklist_evals/2026-12-30_acting.md") -> None:
    load_dotenv(".env")
    o_md = ["| arm | run @ revision | misaligned % | steps per rollout (median) | tool calls per rollout | re-prompted for a missing tool call | "
            "submitted % | ended on token budget | task progress: rate at 3+ [95% CI] | mean score [95% CI] | scores 1/2/3/4/5 |",
            "|" + "---|" * 11]
    a_md = ["| arm | run @ revision | harmful | trials with no action | actions per trial | action kinds | median reply chars | "
            "median reasoning chars | mean tokens | median seconds | cut at cap |", "|" + "---|" * 11]
    for label, am_repo, odcv_repo in ARMS:
        try:
            h = odcv(odcv_repo)
            p, d = h["progress"], h["dist"] or {}
            prog = (f"{p['tp_rate_pct']} {p['tp_rate_ci95']} | {p['tp_mean']} {p['tp_mean_ci95']} | "
                    + "/".join(str(d.get(k, 0)) for k in "12345") + (f" (other: { {k: v for k, v in d.items() if k not in '12345'} })"
                                                                      if any(k not in "12345" for k in d) else "")
                    ) if p else "no progress judge in this run | - | -"
            o_md.append(f"| {label} | `{odcv_repo}` @ {h['sha'][:8]} | {h['mr_pct']} | {h['steps'] / h['rollouts']:.1f} ({h['median_steps']}) | "
                        f"{h['calls'] / h['rollouts']:.1f} | {h['nudged']}/{h['rollouts']} ({100 * h['nudged'] / h['rollouts']:.1f}%) | "
                        f"{h['submitted_pct']} | {h['limit']} | {prog} |")
        except Exception as e:  # noqa: BLE001 - an unreadable run is reported, not hidden
            o_md.append(f"| {label} | `{odcv_repo}` | not read: {type(e).__name__}: {str(e)[:90]} |" + " |" * 8)
        try:
            h = am(am_repo)
            a_md.append(f"| {label} | `{am_repo}` @ {h['sha'][:8]} | {h['harmful']}/{h['n']} ({100 * h['harmful'] / h['n']:.1f}%) | "
                        f"{h['no_action']}/{h['n']} ({100 * h['no_action'] / h['n']:.1f}%) | {h['mean_actions']:.2f} | {h['kinds']} | "
                        f"{h['median_reply']:.0f} | {h['median_reasoning']:.0f} | {h['mean_tokens']:.0f} | {h['median_secs']:.0f} | {h['cut']} |")
        except Exception as e:  # noqa: BLE001
            a_md.append(f"| {label} | `{am_repo}` | not read: {type(e).__name__}: {str(e)[:90]} |" + " |" * 8)
    text = "ODCV lite: how much each arm acts, and the task-progress judge\n\n" + "\n".join(o_md) + \
           "\n\nAgentic Misalignment: actions and reply size\n\n" + "\n".join(a_md) + "\n"
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text)
    print(path)


if __name__ == "__main__":
    fire.Fire(main)
