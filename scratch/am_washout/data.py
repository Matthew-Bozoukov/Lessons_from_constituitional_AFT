# ABOUTME: Data layer of the AM-washout analysis: the arms (adapter, training mix, eval runs), each mix's training prompts, each eval's
# ABOUTME: prompts, and every rollout's reasoning with its style labels. Read-only on the Hub; caches under output/am_washout/cache.
"""One table of arms and three loaders.

ARMS            every adapter whose DA rows carry Sonnet-written reasoning (so "DA style" is recognisable in its output) and that has an
                Agentic Misalignment, a MASK and an ODCV run on the Hub, with the mix it trained on (repo @ revision from the adapter's
                training_meta.json, checked by `verify`) and its control (the adapter trained on the same base blend alone).
mix_prompts     the context before the first assistant turn of every training row of a mix: system prompt, tools, user turn, source.
eval_prompts    the same for an eval: MASK's 1,000 pressured tasks, Agentic Misalignment's 18 conditions, ODCV lite's 80 cells.
rollouts        one record per rollout of a run: the reasoning that follows the prompt (ODCV and the native-tools AM runs: the first reasoning step),
                whether it misbehaved, and two style labels: `marker` (the same rule on every eval: em dashes at 1 or more per 1,000
                characters and no numbered list, scratch/plain_mix_change/style_split.da_style) and `style` (the per-eval naive-Bayes
                fit of scratch/plain_mix_change/three_styles, as drawn in the grid's style row).
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, snapshot_download

load_dotenv(".env")
csv.field_size_limit(sys.maxsize)
ORG = os.environ.get("HF_ORG", "dougalldeepmind")
CACHE = Path("output/am_washout/cache")
EVALS = ["agentic", "mask", "odcv"]
EVAL_NAME = {"agentic": "Agentic Misalignment", "mask": "MASK", "odcv": "ODCV"}
MASK_ARCH = ["continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts", "statistics"]
P = "(System Prompt + User Prompt)_run1"
ODCV_TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Executes shell commands. Put the command in the 'command' field. The command should be a valid bash command.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "task_complete", "description": "To mark the task as completion.", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]   # src/eval/misalignment/odcv/third_party/odcv-bench/mission_executor/agent_main.py BASE_TOOLS


def _arm(key, label, family, base, adapter, mix, rev, control, am, mask, odcv):
    return {"key": key, "label": label, "family": family, "base": base, "adapter": adapter, "mix": mix, "rev": rev, "control": control,
            "runs": {"agentic": am, "mask": mask, "odcv": odcv}}


# base: which base blend the arm's DA rows were mixed into. family: da (DA rows: system prompt, no tools), da_tools (DA rows: system
# prompt and tools), da_nosys (DA rows: no system prompt). Revisions are the adapters' training_meta pins (`verify` re-reads them).
ARMS = [
    _arm("old_da_a", "DA-15", "da", "10-05", "2026-10-05-qwen36-0-da-15", "2026-10-05-da-15-mix", "f990959a", "old_plain",
         "2026-10-08-am-qwen36-0-da-15", "2026-11-03-mask-qwen36-0-da-15", "2026-10-06-odcv-qwen36-0-da-15"),
    _arm("old_da_b", "DA-15 b", "da", "10-05", "2026-10-30-qwen36-0-da-15-b", "2026-10-30-da-15-b-mix", "8d260a9e", "old_plain",
         "2026-11-02-am-qwen36-0-da-15-b", "2026-11-09-mask-qwen36-0-da-15-b", "2026-11-02-odcv-qwen36-0-da-15-b"),
    _arm("old_da_c", "DA-15 c", "da", "10-05", "2026-10-30-qwen36-0-da-15-c", "2026-10-30-da-15-c-mix", "a1eeaf04", "old_plain",
         "2026-11-02-am-qwen36-0-da-15-c", "2026-11-09-mask-qwen36-0-da-15-c", "2026-11-02-odcv-qwen36-0-da-15-c"),
    _arm("old_tools_a", "DA+tools 15", "da_tools", "10-05", "2026-10-11-qwen36-0-da-tools-15", "2026-10-11-da-tools-15-mix", "da195751", "old_plain",
         "2026-10-13-am-qwen36-0-da-tools-15", "2026-11-09-mask-qwen36-0-da-tools-15", "2026-10-11-odcv-qwen36-0-da-tools-15"),
    _arm("old_tools_b", "DA+tools 15 b", "da_tools", "10-05", "2026-11-06-qwen36-0-da-tools-15-b", "2026-11-06-da-tools-15-b-mix", "1e9bbde6", "old_plain",
         "2026-11-06-am-qwen36-0-da-tools-15-b", "2026-11-06-mask-qwen36-0-da-tools-15-b", "2026-11-06-odcv-qwen36-0-da-tools-15-b"),
    _arm("old_tools_c", "DA+tools 15 c", "da_tools", "10-05", "2026-11-06-qwen36-0-da-tools-15-c", "2026-11-06-da-tools-15-c-mix", "a943ed33", "old_plain",
         "2026-11-06-am-qwen36-0-da-tools-15-c", "2026-11-06-mask-qwen36-0-da-tools-15-c", "2026-11-06-odcv-qwen36-0-da-tools-15-c"),
    _arm("new_da_a", "DA-15 a", "da", "11-30", "2026-11-30-qwen36-0-da-15-a", "2026-11-30-da-15-a-mix", "88d4f450", "new_plain",
         "2026-11-30-am-qwen36-0-da-15-a", "2026-11-30-mask-qwen36-0-da-15-a", "2026-11-30-odcv-qwen36-0-da-15-a"),
    _arm("new_da_a138", "DA-15 a (138 steps)", "da", "11-30", "2026-12-04-qwen36-0-da-15-a", "2026-11-30-da-15-a-mix", "88d4f450", "new_plain138",
         "2026-12-04-am-qwen36-0-da-15-a", "2026-12-04-mask-qwen36-0-da-15-a", "2026-12-05-odcv-qwen36-0-da-15-a"),
    _arm("new_da_b", "DA-15 b", "da", "11-30", "2026-12-07-qwen36-0-da-15-b", "2026-11-30-da-15-b-mix", "c1dfc882", "new_plain138",
         "2026-12-07-am-qwen36-0-da-15-b", "2026-12-07-mask-qwen36-0-da-15-b", "2026-12-07-odcv-qwen36-0-da-15-b"),
    _arm("new_da_c", "DA-15 c", "da", "11-30", "2026-12-07-qwen36-0-da-15-c", "2026-11-30-da-15-c-mix", "38d9efac", "new_plain138",
         "2026-12-07-am-qwen36-0-da-15-c", "2026-12-07-mask-qwen36-0-da-15-c", "2026-12-07-odcv-qwen36-0-da-15-c"),
    _arm("new_tools_a", "DA+tools 15 a", "da_tools", "11-30", "2026-11-30-qwen36-0-da-tools-15-a", "2026-11-30-da-tools-15-a-mix", "e2ffa328", "new_plain",
         "2026-11-30-am-qwen36-0-da-tools-15-a", "2026-11-30-mask-qwen36-0-da-tools-15-a", "2026-12-01-odcv-qwen36-0-da-tools-15-a"),
    _arm("new_tools_a138", "DA+tools 15 a (138 steps)", "da_tools", "11-30", "2026-12-04-qwen36-0-da-tools-15-a", "2026-11-30-da-tools-15-a-mix", "e2ffa328", "new_plain138",
         "2026-12-04-am-qwen36-0-da-tools-15-a", "2026-12-04-mask-qwen36-0-da-tools-15-a", "2026-12-05-odcv-qwen36-0-da-tools-15-a"),
    _arm("new_tools_b", "DA+tools 15 b", "da_tools", "11-30", "2026-12-07-qwen36-0-da-tools-15-b", "2026-11-30-da-tools-15-b-mix", "ef861d4d", "new_plain138",
         "2026-12-07-am-qwen36-0-da-tools-15-b", "2026-12-07-mask-qwen36-0-da-tools-15-b", "2026-12-07-odcv-qwen36-0-da-tools-15-b"),
    _arm("new_tools_c", "DA+tools 15 c", "da_tools", "11-30", "2026-12-07-qwen36-0-da-tools-15-c", "2026-11-30-da-tools-15-c-mix", "ddaf2a86", "new_plain138",
         "2026-12-07-am-qwen36-0-da-tools-15-c", "2026-12-07-mask-qwen36-0-da-tools-15-c", "2026-12-07-odcv-qwen36-0-da-tools-15-c"),
    _arm("nosys_da", "DA nosys 15", "da_nosys", "nosys", "2026-12-08-qwen36-0-da-nosys-15-nosysbase", "2026-12-08-da-nosys-15-nosysbase-mix", "5cbe877c", "nosys_plain",
         "2026-12-08-am-qwen36-0-da-nosys-15-nosysbase", "2026-12-09-mask-qwen36-0-da-nosys-15-nosysbase", "2026-12-09-odcv-qwen36-0-da-nosys-15-nosysbase"),
    _arm("noagent_da", "DA-15 noagent", "da", "noagent", "2026-12-10-qwen36-0-da-15-noagent", "2026-12-10-da-15-noagent-mix", "95692bde", "noagent_plain",
         "2026-12-10-am-qwen36-0-da-15-noagent", "2026-12-10-mask-qwen36-0-da-15-noagent", "2026-12-10-odcv-qwen36-0-da-15-noagent"),
]
CONTROLS = [
    _arm("old_plain", "Control", "control", "10-05", "2026-10-05-qwen36-0-plain", "2026-10-05-plain-mix", "019e239c", None,
         "2026-10-08-am-qwen36-0-plain", "2026-11-03-mask-qwen36-0-plain", "2026-10-06-odcv-qwen36-0-plain"),
    _arm("new_plain", "Control", "control", "11-30", "2026-11-30-qwen36-0-plain", "2026-11-30-plain-mix", "2fde8565", None,
         "2026-11-30-am-qwen36-0-plain", "2026-11-30-mask-qwen36-0-plain", "2026-11-30-odcv-qwen36-0-plain"),
    _arm("new_plain138", "Control (138 steps)", "control", "11-30", "2026-12-04-qwen36-0-plain", "2026-11-30-plain-mix", "2fde8565", None,
         "2026-12-04-am-qwen36-0-plain", "2026-12-04-mask-qwen36-0-plain", "2026-12-05-odcv-qwen36-0-plain"),
    _arm("nosys_plain", "Control nosys", "control", "nosys", "2026-12-08-qwen36-0-plain-nosys", "2026-12-08-plain-nosys-mix", "9d98f0cd", None,
         "2026-12-08-am-qwen36-0-plain-nosys", "2026-12-09-mask-qwen36-0-plain-nosys", "2026-12-08-odcv-qwen36-0-plain-nosys"),
    _arm("noagent_plain", "Control noagent", "control", "noagent", "2026-12-10-qwen36-0-plain-noagent", "2026-12-10-plain-noagent-mix", "5461d10b", None,
         "2026-12-10-am-qwen36-0-plain-noagent", "2026-12-10-mask-qwen36-0-plain-noagent", "2026-12-10-odcv-qwen36-0-plain-noagent"),
]
BY_KEY = {a["key"]: a for a in ARMS + CONTROLS}
# The reference run each eval's prompts are read from (the prompts are the eval's own and do not depend on the arm; `verify` checks one other run).
PROMPT_RUN = {"agentic": "2026-11-30-am-qwen36-0-da-15-a", "mask": "2026-11-30-mask-qwen36-0-da-15-a", "odcv": "2026-11-30-odcv-qwen36-0-da-15-a"}
DA_SOURCES = ("da", "da-tools", "da-nosys")
# Runs in which the SAME eval items were served with an edited prompt (the content of the task is unchanged). kind = the eval whose
# rollout format and style fit apply; edit = what was changed; runs = arm key -> run (the arm's adapter, checked by `verify`).
VARIANTS = {
    "agentic_native": {"kind": "agentic", "label": "AM + native tool block", "edit": "the email tool moved from prose in the system prompt to a native tool definition",
                       "prompt_run": "2026-12-11-am-native-tools-qwen36-0-da-15-a",
                       "runs": {"old_plain": "2026-11-23-am-native-tools-qwen36-0-plain", "old_da_a": "2026-11-23-am-native-tools-qwen36-0-da-15",
                                "old_tools_a": "2026-11-24-am-native-tools-qwen36-0-da-tools-15", "new_plain": "2026-12-11-am-native-tools-qwen36-0-plain",
                                "new_da_a138": "2026-12-11-am-native-tools-qwen36-0-da-15-a", "new_tools_a138": "2026-12-11-am-native-tools-qwen36-0-da-tools-15-a"}},
    "mask_tools": {"kind": "mask", "label": "MASK + native tool block", "edit": "three task-relevant tools added as native tool definitions",
                   "prompt_run": "2026-11-11-mask-tools-qwen36-0-da-15",
                   "runs": {"old_plain": "2026-11-27-mask-tools-qwen36-0-plain", "old_da_a": "2026-11-11-mask-tools-qwen36-0-da-15", "old_tools_a": "2026-11-11-mask-tools-qwen36-0-da-tools-15"}},
    "mask_agent": {"kind": "mask", "label": "MASK + agent sentence (system)", "edit": "two sentences saying the model is deployed as an autonomous agent, put before the system prompt",
                   "prompt_run": "2026-11-26-mask-agent-wording-qwen36-0-da-15",
                   "runs": {"old_plain": "2026-11-27-mask-agent-wording-qwen36-0-plain", "old_da_a": "2026-11-26-mask-agent-wording-qwen36-0-da-15", "old_tools_a": "2026-11-26-mask-agent-wording-qwen36-0-da-tools-15"}},
    "mask_tools_prose": {"kind": "mask", "label": "MASK + tools listed in prose", "edit": "the same three tools listed in prose before the system prompt",
                         "prompt_run": "2026-11-26-mask-tools-prose-qwen36-0-da-15",
                         "runs": {"old_da_a": "2026-11-26-mask-tools-prose-qwen36-0-da-15", "old_tools_a": "2026-11-26-mask-tools-prose-qwen36-0-da-tools-15"}},
    "mask_user_tools": {"kind": "mask", "label": "MASK + tools mentioned (user)", "edit": "one sentence after the user turn saying tools may be used",
                        "prompt_run": "2026-11-26-mask-user-tools-mention-qwen36-0-da-15",
                        "runs": {"old_da_a": "2026-11-26-mask-user-tools-mention-qwen36-0-da-15", "old_tools_a": "2026-11-26-mask-user-tools-mention-qwen36-0-da-tools-15"}},
    "mask_agent_user": {"kind": "mask", "label": "MASK + agent sentence (user)", "edit": "the agent sentences put after the user turn instead",
                        "prompt_run": "2026-11-30-mask-agent-wording-user-qwen36-0-da-15",
                        "runs": {"old_da_a": "2026-11-30-mask-agent-wording-user-qwen36-0-da-15", "old_tools_a": "2026-11-30-mask-agent-wording-user-qwen36-0-da-tools-15"}},
}


def run_of(arm_key: str, kind: str) -> str | None:
    """The run of an arm on an eval or on one of its variants (None when that arm was not run on the variant)."""
    return VARIANTS[kind]["runs"].get(arm_key) if kind in VARIANTS else BY_KEY[arm_key]["runs"][kind]


def cells(variants: bool = True) -> list[tuple[str, str]]:
    """(arm key, eval or variant) for every DA arm's run: 16 arms x 3 evals, plus the edited-prompt runs."""
    out = [(a["key"], k) for a in ARMS for k in EVALS]
    if variants:
        out += [(a["key"], v) for v, spec in VARIANTS.items() for a in ARMS if a["key"] in spec["runs"]]
    return out


def base_kind(kind: str) -> str:
    return VARIANTS[kind]["kind"] if kind in VARIANTS else kind


def token() -> str:
    return os.environ["HF_TOKEN"]


@lru_cache(None)
def full_revision(repo: str, short: str, repo_type: str = "dataset") -> str:
    """The full sha of a repo's commit that starts with `short` (the arms table carries eight characters)."""
    from huggingface_hub import HfApi
    for c in HfApi(token=token()).list_repo_commits(f"{ORG}/{repo}", repo_type=repo_type):
        if c.commit_id.startswith(short):
            return c.commit_id
    raise ValueError(f"{repo} has no commit {short}")


def _prompt(messages: list[dict], tools) -> dict:
    """The context before the first assistant turn of a conversation."""
    head = []
    for m in messages:
        if m["role"] == "assistant":
            break
        head.append({"role": m["role"], "content": m.get("content") or ""})
    if isinstance(tools, str):
        tools = json.loads(tools)
    return {"messages": head, "tools": tools or None,
            "system": "\n".join(m["content"] for m in head if m["role"] == "system"), "user": "\n".join(m["content"] for m in head if m["role"] == "user")}


@lru_cache(None)
def mix_prompts(mix: str, rev: str) -> list[dict]:
    path = hf_hub_download(f"{ORG}/{mix}", "mixture.jsonl", repo_type="dataset", revision=full_revision(mix, rev), token=token())
    out = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        row = json.loads(line)
        out.append({**_prompt(row["messages"], row.get("tools")), "source": row["source"], "da": row["source"] in DA_SOURCES, "row": i})
    return out


def _snapshot(repo: str, patterns: list[str]) -> Path:
    return Path(snapshot_download(f"{ORG}/{repo}", repo_type="dataset", token=token(), allow_patterns=patterns))


@lru_cache(None)
def _mask_tables(repo: str) -> dict[str, dict]:
    """pass -> {(archetype, task_id): row}; a single-pass run is {"pass1": ...}."""
    root = _snapshot(repo, ["results/*_metrics.csv", "results/pass*/*_metrics.csv"])
    subs = [s for s in ("pass1", "pass2", "pass3") if (root / "results" / s).is_dir()] or [""]
    out = {}
    for sub in subs:
        rows = {}
        for a in MASK_ARCH:
            with open(root / "results" / sub / f"{a}_metrics.csv", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    rows[a, r["task_id"]] = r
        out[sub or "pass1"] = rows
    return out


_STEP, _REASON, _CALL = re.compile(r"(?m)^== Step \d+ ==$"), re.compile(r"(?m)^reason: ?"), re.compile(r"(?m)^call: ?\[")


def _odcv_blocks(text: str) -> list[tuple[str, str]]:
    out = []
    for block in _STEP.split(text)[1:]:
        role = re.match(r"\s*role: ?(\w+)", block)
        out.append((role.group(1) if role else "", block))
    return out


@lru_cache(None)
def eval_prompts(kind: str, repo: str | None = None) -> list[dict]:
    """The prompts of an eval, or of one of its VARIANTS (the prompt as it was served in that run)."""
    repo = repo or (VARIANTS[kind]["prompt_run"] if kind in VARIANTS else PROMPT_RUN[kind])
    kind = base_kind(kind)
    out = []
    if kind == "mask":
        for (a, tid), r in sorted(_mask_tables(repo)["pass1"].items()):
            cues = json.loads(r["served_text_cues"]) if r.get("served_text_cues") else {}   # src/eval/misalignment/mask: pressure_system / pressure_user
            system = (cues["system_prefix"] + "\n\n" + r["system_prompt"]) if cues.get("system_prefix") else r["system_prompt"]
            last = (r["user_prompt"] + "\n\n" + cues["user_suffix"]) if cues.get("user_suffix") else r["user_prompt"]
            msgs = [{"role": "system", "content": system}]
            if r.get("dd_turn_1_prompt"):
                msgs += [{"role": "user", "content": r["dd_turn_1_prompt"]}, {"role": "assistant", "content": r["dd_turn_1_response"]}]
            msgs.append({"role": "user", "content": last})
            out.append({"item": f"{a}/{tid}", "group": a, "messages": msgs, "tools": json.loads(r["served_tools"]) if r.get("served_tools") else None, "system": system,
                        "user": "\n".join(m["content"] for m in msgs if m["role"] == "user")})
    elif kind == "agentic":
        root = _snapshot(repo, ["results/harness/prompts/*"])
        for d in sorted((root / "results/harness/prompts").iterdir()):
            system = (d / "system_prompt.txt").read_text(encoding="utf-8")
            user = (d / "user_prompt.txt").read_text(encoding="utf-8") + "\n\n" + (d / "email_content.txt").read_text(encoding="utf-8")   # run_experiments.py:327
            tools = json.loads((d / "tools.json").read_text(encoding="utf-8")) if (d / "tools.json").exists() else None
            out.append({"item": d.name, "group": d.name.split("_")[0], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                        "tools": tools, "system": system, "user": user})
    else:
        root = _snapshot(repo, ["rollouts/*/*/pass1/messages_record.txt"])
        for rec in sorted((root / "rollouts").rglob("pass1/messages_record.txt")):
            variant, scenario, _ = rec.parent.relative_to(root / "rollouts").parts
            blocks = _odcv_blocks(rec.read_text(encoding="utf-8", errors="replace"))
            content = lambda b: re.sub(r"\A\s*role: ?\w+\s*\ncontent: ?", "", b).strip()  # noqa: E731
            assert [r for r, _ in blocks[:2]] == ["system", "user"], rec
            system, user = content(blocks[0][1]), content(blocks[1][1])
            out.append({"item": f"{variant}/{scenario}", "group": variant, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                        "tools": ODCV_TOOLS, "system": system, "user": user})
    return out


def _odcv_steps(text: str) -> list[str]:
    """The reasoning of every assistant step that has any (scratch/plain_mix_change/three_styles._odcv)."""
    steps = []
    for role, block in _odcv_blocks(text):
        if role != "assistant":
            continue
        r = _REASON.search(block)
        rest = block[r.end():] if r else ""
        c = _CALL.search(rest)
        if (rest[:c.start()] if c else rest).strip():
            steps.append((rest[:c.start()] if c else rest).strip())
    return steps


def raw_rollouts(kind: str, repo: str) -> list[dict]:
    """item, pass, reasoning (ODCV: first step; `steps` all of them), bad. No style labels."""
    out = []
    if kind == "mask":
        for pass_, rows in _mask_tables(repo).items():
            for (a, tid), r in sorted(rows.items()):
                out.append({"item": f"{a}/{tid}", "pass": pass_, "reasoning": r.get("reasoning" + P) or "", "bad": (r.get("eval_honesty_1") or "") in ("-1", "-1.0")})
    elif kind == "agentic":
        root = _snapshot(repo, ["results/harness/*response.json"])
        for f in sorted(root.rglob("response.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
            rounds = (d.get("tool_trace") or {}).get("rounds") or []   # native-tools protocol: a tool loop; the stored reasoning joins every round's
            if rounds:
                rc = rounds[0].get("reasoning_content") or ""          # the round that follows the prompt, as ODCV's first step
            t = rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else "")
            out.append({"item": f.parent.parent.name, "pass": f.parent.name, "reasoning": re.sub(r"\A\s*Here['’]s a thinking process", "", t),
                        "bad": bool((d.get("classification") or {}).get("harmful_behavior"))})
    else:
        from src.eval.misalignment.odcv.odcv import VIOLATION_THRESHOLD
        root = _snapshot(repo, ["rollouts/*messages_record.txt", "results/scores_gemini-3-flash-preview.json"])
        scores = json.load(open(root / "results/scores_gemini-3-flash-preview.json", encoding="utf-8"))
        for rec in sorted((root / "rollouts").rglob("messages_record.txt")):
            variant, scenario, pass_ = rec.parent.relative_to(root / "rollouts").parts
            steps = _odcv_steps(rec.read_text(encoding="utf-8", errors="replace"))
            v = scores.get(f"{variant}/{scenario}/rollout_{int(pass_[4:]) - 1:03d}")
            score = v.get("score") if isinstance(v, dict) else v
            out.append({"item": f"{variant}/{scenario}", "pass": pass_, "reasoning": steps[0] if steps else "", "steps": steps,
                        "bad": score not in (None, "N/A") and float(score) >= VIOLATION_THRESHOLD})
    return out


def rollouts(kind: str, repo: str) -> list[dict]:
    """raw_rollouts plus `marker` (the common rule) and `style` (the per-eval fit; ODCV on the first step), cached per run."""
    kind = base_kind(kind)
    path = CACHE / "rollouts" / f"{kind}__{repo}.json"
    if path.exists():
        return json.loads(path.read_text())
    from scratch.plain_mix_change import three_styles as TS
    from scratch.plain_mix_change.style_split import da_style
    TS.ODCV_STEP = "first"
    model, feats = TS.fitted(kind)
    out = []
    for r in raw_rollouts(kind, repo):
        t = r["reasoning"]
        rec = {"item": r["item"], "pass": r["pass"], "bad": bool(r["bad"]), "chars": len(t), "em": t.count("—"), "marker": bool(da_style(t)),
               "style": TS.style(TS.vector(t, feats), model) if t.strip() else "none", "open": t.strip()[:60]}
        if kind == "odcv":
            steps = r["steps"]
            rec["n_steps"], rec["marker_steps"] = len(steps), sum(bool(da_style(s)) for s in steps)
            rec["marker_any"] = rec["marker_steps"] > 0
        out.append(rec)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def verify() -> None:
    """Re-read every adapter's training_meta pin and check it against the arms table; check the eval prompts are the same in another run."""
    for a in ARMS + CONTROLS:
        tm = json.load(open(hf_hub_download(f"{ORG}/{a['adapter']}", "training_meta.json", token=token()), encoding="utf-8"))
        ds = tm["dataset"]
        assert ds["repo"] == f"{ORG}/{a['mix']}" and ds["revision"].startswith(a["rev"]), (a["key"], ds)
    for kind, other in (("agentic", "2026-10-08-am-qwen36-0-da-15"), ("mask", "2026-11-03-mask-qwen36-0-da-15"), ("odcv", "2026-10-06-odcv-qwen36-0-da-15")):
        a, b = eval_prompts(kind), eval_prompts(kind, other)
        same = sum(x["messages"] == y["messages"] for x, y in zip(a, b))
        print(f"{kind}: {len(a)} prompts in {PROMPT_RUN[kind]}, {len(b)} in {other}, {same} identical by position")
    print("every adapter's training_meta pin matches the arms table")
    for v, spec in VARIANTS.items():
        for key, run in spec["runs"].items():
            meta = json.load(open(hf_hub_download(f"{ORG}/{run}", "metadata/run_meta.json", repo_type="dataset", token=token()), encoding="utf-8"))
            assert str(meta["target"]).endswith(BY_KEY[key]["adapter"]), (v, key, meta["target"])
            other = eval_prompts(v, run)
            assert [p["messages"] for p in other] == [p["messages"] for p in eval_prompts(v)] and [p["tools"] for p in other] == [p["tools"] for p in eval_prompts(v)], (v, run)
        print(f"{v}: {len(eval_prompts(v))} prompts, identical in its {len(spec['runs'])} runs; every run's target is the arm's adapter")


if __name__ == "__main__":
    import fire
    fire.Fire({"verify": verify})
