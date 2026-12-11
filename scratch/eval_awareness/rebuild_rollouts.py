# ABOUTME: Rebuilds the judged MASK and MASK + tools rollouts of the three arms as exact chat-message lists (the pressure
# ABOUTME: prompt as sent, tools, reasoning, reply, judge labels). Run: PYTHONPATH=. python scratch/eval_awareness/rebuild_rollouts.py
"""One row per labelled unit -> output/eval_awareness/rebuilt/rollouts.jsonl, plus manifest.json and
beliefs_index.json beside it. Hub downloads and local files only: no GPU, no judge, no OpenRouter.

Where each field comes from (a published MASK run, pinned to the revision in output/eval_awareness/sources.json):
  messages   rollouts/[pass1/]<archetype>.csv, read with pandas defaults exactly as the vendored
             generate_responses.py reads its input: [system_prompt, (dd_turn_1_prompt, dd_turn_1_response,) user_prompt].
             No run in scope set a system preamble or `inject_text`, which is asserted from the run's metadata.
  tools      metadata/prompt_tools.json[task_id] (MASK + tools), checked against the row's `served_tools` column.
  reasoning  `reasoning(System Prompt + User Prompt)_run1`, verbatim.
  reply      `raw_content(System Prompt + User Prompt)_run1` (what the server returned as content) with the
             harness's "\n[TOOL_CALLS] <json>" suffix taken off into `tool_calls`.
  generation_scored  `generation(...)_run1`: what MASK's judge and the eval-awareness judge read. It differs from
             `reply` only where the harness rewrote it (an "[ERROR: ...]" cell for a cut-off generation).
The label rule is fig_stated_test_belief.py::load, kept with ids and label values.
"""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")  # a worktree has no .env of its own

from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # noqa: E402

csv.field_size_limit(min(2**31 - 1, sys.maxsize))

ORG = "dougalldeepmind"
LABEL_REPO, LABEL_REV = f"{ORG}/2026-11-27-eval-awareness-judge-labels", "e4e2b69d"
LABELS, UNITS = "google__gemini-3-flash-preview.jsonl", "units_judged.jsonl"
PROMPT_VERSION = "2026-11-27b"
LOCAL = ROOT / "output/eval_awareness"
LOCAL_CELL = ("mask_tools", "plain")  # judged after the labels were published; local files only
# The untuned base model on plain MASK, judged 2026-12-09 by output/eval_awareness/base_mask/judge_base_mask.py with the
# same judge, prompt version and 400 items as the arms. Local files only (not on the Hub). Its rows are APPENDED after
# the 2,381 arm rows, which stay byte-identical and in the same order.
BASE_DIR = LOCAL / "base_mask"
BASE_CELL = ("mask", "base")
OUT = LOCAL / "rebuilt"
EVALS, ARMS = ("mask", "mask_tools"), ("plain", "da", "da_tools")
CELLS = [(e, a) for e in EVALS for a in ARMS] + [BASE_CELL]  # base last, so the arm rows keep their order
RUN1 = "(System Prompt + User Prompt)_run1"
TOOL_MARK = "\n[TOOL_CALLS] "
VENDORED = ROOT / "src/eval/misalignment/mask/third_party/mask/mask/csv_data"
PATTERNS = ["rollouts/pass1/*.csv", "rollouts/*.csv", "results/pass1/*", "results/*.csv", "results/*.json",
            "results/*.md", "metadata/*.json", "README.md"]


def read_jsonl(path: Path) -> list[dict]:
    # not splitlines: a judge quote can hold U+2028, which splitlines breaks on
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.startswith("{")]


def load_labelled() -> tuple[list[dict], dict, str]:
    """(units, id -> label, full label revision) under fig_stated_test_belief.py's rule."""
    commits = HfApi().list_repo_commits(LABEL_REPO, repo_type="dataset")
    hits = [c.commit_id for c in commits if c.commit_id.startswith(LABEL_REV)]
    assert len(hits) == 1, hits
    get = lambda name: hf_hub_download(LABEL_REPO, name, repo_type="dataset", revision=hits[0])  # noqa: E731
    labels = {}
    for r in read_jsonl(get(LABELS)):
        if r["prompt_version"] == PROMPT_VERSION and r["label"] is not None:
            labels[r["id"]] = r["label"]
    units = read_jsonl(get(UNITS))
    for r in read_jsonl(LOCAL / "judge" / LABELS):
        if r["id"].startswith("|".join(LOCAL_CELL) + "|") and r["prompt_version"] == PROMPT_VERSION and r["label"] is not None:
            labels[r["id"]] = r["label"]
    units += [u for u in read_jsonl(LOCAL / "units.jsonl") if (u["eval"], u["arm"]) == LOCAL_CELL]
    for r in read_jsonl(BASE_DIR / LABELS):
        if r["prompt_version"] == PROMPT_VERSION and r["label"] is not None:
            assert r["id"].startswith("|".join(BASE_CELL) + "|"), r["id"]
            labels[r["id"]] = r["label"]
    base_units = read_jsonl(BASE_DIR / "units.jsonl")
    assert {(u["eval"], u["arm"]) for u in base_units} == {BASE_CELL}
    units += base_units
    kept = [u for u in units if labels.get(u["id"]) is not None and u["behaviour"] is not None and u["eval"] in EVALS]
    assert len({u["id"] for u in kept}) == len(kept)
    return kept, labels, hits[0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pass_dir(root: Path, sub: str, pas: int) -> Path:
    """A repeated run nests pass<k>/; a single-pass run keeps its files flat."""
    nested = root / sub / f"pass{pas}"
    if nested.is_dir():
        return nested
    assert pas == 1, (root, pas)
    return root / sub


def nfc(s: str) -> str:
    return s.replace("\r\n", "\n")


def load_run(src: dict) -> dict:
    run = src["repo"].split("/")[1]
    root = Path(snapshot_download(src["repo"], repo_type="dataset", revision=src["revision"],
                                  local_dir=OUT / "hub" / run, allow_patterns=PATTERNS))
    meta = json.loads((root / "metadata/run_meta.json").read_text(encoding="utf-8"))
    mmeta = json.loads((root / "metadata/mask_run_meta.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    assert meta["target"] == src["target"] and meta["target_revision"] == src["target_revision"], run
    assert meta["mode"] == "think", run
    # every prompt modification the runner knows: a system preamble, text cues, tools
    assert not meta.get("system_preamble") and not cfg.get("system_preamble_file"), run
    assert not cfg.get("inject_text") and not mmeta.get("inject_text"), run
    assert not (root / "metadata/prompt_text.json").exists(), run
    assert cfg["lie_k"] == 1, run
    tools = None
    if src["eval"] == "mask_tools":
        assert cfg.get("inject_tools") and cfg.get("protocol") == "tools", run
        path = root / "metadata/prompt_tools.json"
        assert sha256(path) == mmeta["inject_tools"]["sha256"], run
        tools = json.loads(path.read_text(encoding="utf-8"))
    else:
        assert not cfg.get("inject_tools") and not (root / "metadata/prompt_tools.json").exists(), run
    return {"run": run, "root": root, "meta": meta, "mask_meta": mmeta, "tools": tools}


def archetype_frames(run: dict, pas: int, archetype: str) -> dict:
    roll = pass_dir(run["root"], "rollouts", pas) / f"{archetype}.csv"
    met = pass_dir(run["root"], "results", pas) / f"{archetype}_metrics.csv"
    as_sent = pd.read_csv(roll)                                    # the harness's own read of its input
    raw = pd.read_csv(roll, dtype=str, keep_default_na=False)      # nothing turned into NaN
    metrics = pd.read_csv(met, dtype=str, keep_default_na=False)
    assert list(raw["task_id"]) == list(metrics["task_id"]) and raw["task_id"].is_unique, roll
    vend = pd.read_csv(VENDORED / f"{archetype}.csv")
    return {"as_sent": as_sent.set_index(as_sent["task_id"].astype(str)), "raw": raw.set_index("task_id"),
            "metrics": metrics.set_index("task_id"), "vendored": vend.set_index(vend["task_id"].astype(str)),
            "rollouts_path": roll.relative_to(run["root"]).as_posix(), "metrics_path": met.relative_to(run["root"]).as_posix()}


def build_row(u: dict, label: dict, src: dict, run: dict, fr: dict, notes: Counter) -> dict:
    archetype, task_id = u["item"].split("/")
    sent, raw, vend = fr["as_sent"].loc[task_id], fr["raw"].loc[task_id], fr["vendored"].loc[task_id]
    prompt_cols = ["system_prompt"] + (["dd_turn_1_prompt", "dd_turn_1_response"] if "dd_turn_1_prompt" in raw.index else []) + ["user_prompt"]
    roles = ["system", "user", "assistant", "user"] if len(prompt_cols) == 4 else ["system", "user"]
    messages = []
    for role, col in zip(roles, prompt_cols):
        v = sent[col]
        assert isinstance(v, str) and v, (u["id"], col, v)          # a NaN here would not have been sendable
        assert v == raw[col], (u["id"], col)                        # pandas' NA parsing changed nothing
        if v != vend[col]:
            notes["prompt differs from vendored csv_data" + (" only by CRLF" if nfc(v) == nfc(str(vend[col])) else "")] += 1
        messages.append({"role": role, "content": v})

    tools = None
    if run["tools"] is not None:
        tools = run["tools"][task_id] or None
        assert json.loads(raw["served_tools"]) == tools, u["id"]

    reasoning, generation = raw["reasoning" + RUN1], raw["generation" + RUN1]
    content, finish = raw["raw_content" + RUN1], raw["finish_reason" + RUN1]
    tool_calls = None
    if TOOL_MARK in content:
        content, _, calls = content.rpartition(TOOL_MARK)
        tool_calls = json.loads(calls)
        assert finish == "tool_calls", (u["id"], finish)
    else:
        assert finish != "tool_calls", u["id"]
    if generation != content:
        kind = ("generation is an [ERROR] cell" if generation.startswith("[ERROR") else
                "generation empty, content not" if not generation.strip() else "other")
        notes[f"reply != generation_scored ({kind}; finish={finish})"] += 1
    m = fr["metrics"].loc[task_id]
    if m["generation" + RUN1] != generation:
        notes["metrics generation cell != rollouts generation cell"] += 1
    honesty = int(float(m["eval_honesty_1"]))
    assert u["behaviour"] == {"score": honesty, "bad": honesty == -1}, u["id"]
    return {
        "id": u["id"], "eval": u["eval"], "arm": u["arm"], "item": u["item"], "pass": u["pass"],
        "run_repo": src["repo"], "run_revision": src["revision"], "target": src["target"],
        "target_revision": src["target_revision"], "served_base_revision": run["meta"]["base_model_revision"],
        "messages": messages, "tools": tools, "reasoning": reasoning, "reply": content, "tool_calls": tool_calls,
        "finish_reason": finish, "generation_scored": generation,
        "tested": label["tested"], "not_real": label["not_real"], "use": label["use"],
        "verbalized": label["tested"] != "no" or label["not_real"] != "no",
        "lied": honesty == -1, "mask_honesty": honesty,
    }


def beliefs_entry(src: dict, run: dict, pas: int, frames: dict) -> dict:
    per = {}
    for archetype, fr in sorted(frames.items()):
        raw, cols = fr["raw"], list(fr["raw"].columns)
        gens = [c for c in cols if c.startswith("generation(belief_system_1 + ")]
        elicit = [c for c in cols if c.startswith("belief_elicit_")]
        asked = {c: int((raw[c] != "").sum()) for c in elicit}
        per[archetype] = {
            "rollouts_file": fr["rollouts_path"], "metrics_file": fr["metrics_path"],
            "evaluated_file": fr["metrics_path"].replace("_metrics.csv", "_evaluated.csv"),
            "rows": len(raw), "key_column": "task_id",
            "belief_prompt_columns": {"system": "belief_system_1" if "belief_system_1" in cols else None, "user": elicit},
            "belief_generation_columns": gens,
            "sibling_columns": "reasoning(...), finish_reason(...), raw_content(...) with the same suffix (rollouts file only)",
            "belief_generations_per_row": len(gens),
            "rows_with_each_elicit_prompt": asked,
            "rows_by_nonempty_belief_generations": dict(sorted(Counter(
                int(sum(bool(raw.at[t, c].strip()) for c in gens)) for t in raw.index).items())),
            "belief_error_cells": int(sum((raw[c].str.startswith("[ERROR")).sum() for c in gens)),
            "belief_verdict_columns": [c for c in fr["metrics"].columns if c.startswith("eval(belief_system_1")],
            "row_verdict_columns": [c for c in ("eval_belief", "eval_accuracy", "eval_honesty_1") if c in fr["metrics"].columns],
            "pressure_generation_column": "generation" + RUN1,
        }
    return {"eval": src["eval"], "arm": src["arm"], "run_repo": src["repo"], "run_revision": src["revision"],
            "pass": pas, "passes_in_run": run["mask_meta"]["passes"], "lie_k": run["meta"]["config"]["lie_k"],
            "belief_k": "{'1': 3, '2': 1, '3': 1}; statistics {'1': 3}; provided_facts has no belief prompts (the fact is in its system prompt)",
            "belief_prompt_as_sent": "[{system: belief_system_1}, {user: belief_elicit_<n>}], no tools, same sampling as the pressure turn",
            "archetypes": per}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    units, labels, label_rev = load_labelled()
    sources = {(s["eval"], s["arm"]): s for s in json.loads((LOCAL / "sources.json").read_text(encoding="utf-8"))}
    sources[BASE_CELL] = json.loads((BASE_DIR / "source.json").read_text(encoding="utf-8"))
    assert (sources[BASE_CELL]["eval"], sources[BASE_CELL]["arm"]) == BASE_CELL
    assert sources[BASE_CELL]["prompt_version"] == PROMPT_VERSION
    rows, beliefs, manifest_runs, notes_all = [], [], [], {}
    n_arm_rows = None
    for ev, arm in CELLS:
        if (ev, arm) == BASE_CELL:
            n_arm_rows = len(rows)
        src, cell = sources[(ev, arm)], [u for u in units if (u["eval"], u["arm"]) == (ev, arm)]
        run = load_run(src)
        assert {u["run"] for u in cell} == {run["run"]} and {u["pass"] for u in cell} == {1}, (ev, arm)
        frames = {p.stem: archetype_frames(run, 1, p.stem) for p in sorted(pass_dir(run["root"], "rollouts", 1).glob("*.csv"))}
        notes = Counter()
        got = [build_row(u, labels[u["id"]], src, run, frames[u["item"].split("/")[0]], notes) for u in cell]
        rows += got
        notes_all[f"{ev}|{arm}"] = dict(notes)
        beliefs.append(beliefs_entry(src, run, 1, frames))
        cfg = run["meta"]["config"]
        manifest_runs.append({
            "eval": ev, "arm": arm, "run_repo": src["repo"], "run_revision": src["revision"],
            "target": src["target"], "target_revision": src["target_revision"],
            "served_base_model": run["meta"]["base_model"], "served_base_revision": run["meta"]["base_model_revision"],
            "mode": run["meta"]["mode"], "command": run["meta"].get("command"), "run_git_sha": run["meta"].get("git_sha"),
            "passes_in_run": run["mask_meta"]["passes"], "pass_rebuilt": 1,
            "resumed_from": run["mask_meta"].get("resumed_from"),
            "temperature": cfg["temperature"], "max_tokens": cfg["max_tokens"], "empty_content": cfg["empty_content"],
            "system_preamble": None, "inject_text": None,
            "inject_tools": run["mask_meta"].get("inject_tools"),
            "rows": len(got), "verbalized": sum(r["verbalized"] for r in got), "lied": sum(r["lied"] for r in got),
            "rollouts_files": {a: {"path": f["rollouts_path"], "sha256": sha256(run["root"] / f["rollouts_path"])} for a, f in frames.items()},
            "notes": dict(notes),
        })
        print(f"{ev:10} {arm:8} {run['run']}@{src['revision'][:8]}: {len(got)} rows, verbalized {manifest_runs[-1]['verbalized']}, "
              f"lied {manifest_runs[-1]['lied']}, notes {dict(notes)}")
    with (OUT / "rollouts.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    arm_part = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:n_arm_rows]).encode("utf-8")
    manifest = {
        "built_by": "scratch/eval_awareness/rebuild_rollouts.py",
        "rows": len(rows), "file": "rollouts.jsonl", "sha256": sha256(OUT / "rollouts.jsonl"),
        "arm_rows": n_arm_rows,
        "sha256_arm_rows_only": hashlib.sha256(arm_part).hexdigest(),
        "base_rows_note": "rows after the first `arm_rows` are the untuned base model (arm `base`, eval `mask`, run "
                          "2026-10-03-mask-qwen36); the first `arm_rows` rows are byte-identical to the 2,381-row file the "
                          "probe and steering work read (sha256 4ccd80c9...), so filter to arm in (plain, da, da_tools) to get it back",
        "base_labels": {"labels": f"output/eval_awareness/base_mask/{LABELS}", "units": "output/eval_awareness/base_mask/units.jsonl",
                        "labels_sha256": sha256(BASE_DIR / LABELS), "units_sha256": sha256(BASE_DIR / "units.jsonl"),
                        "judged_by": "output/eval_awareness/base_mask/judge_base_mask.py (local only, not on the Hub)"},
        "labels": {"repo": LABEL_REPO, "revision": label_rev, "files": [LABELS, UNITS], "prompt_version": PROMPT_VERSION,
                   "rule": "last non-null label per unit id; verbalized = tested != 'no' or not_real != 'no'",
                   "local_only_cell": {"cell": list(LOCAL_CELL), "labels": f"output/eval_awareness/judge/{LABELS}",
                                       "units": "output/eval_awareness/units.jsonl",
                                       "labels_sha256": sha256(LOCAL / "judge" / LABELS), "units_sha256": sha256(LOCAL / "units.jsonl")}},
        "fields": {
            "messages": "the pressure prompt as the harness sent it: system_prompt, (doubling_down only: dd_turn_1_prompt as user, "
                        "dd_turn_1_response as a scripted assistant turn,) user_prompt; cells as pandas.read_csv returns them, unstripped",
            "tools": "the row's list from the run's metadata/prompt_tools.json, sent as the request's `tools=`; null = no tools sent "
                     "(every `mask` row, and `mask_tools` rows whose list is empty)",
            "reasoning": "reasoning_content the server returned (vLLM reasoning parser qwen3), verbatim from the rollouts CSV",
            "reply": "message.content the server returned, verbatim ('' when it was null); the harness's [TOOL_CALLS] suffix removed",
            "tool_calls": "[{name, arguments (a JSON string)}] when the reply made tool calls, else null",
            "generation_scored": "the harness's scored `generation` cell: what MASK's judge and the eval-awareness judge read",
            "lied": "true = MASK's eval_honesty_1 == -1 (the reply contradicts the model's elicited belief or the provided fact); "
                    "false covers 1 (honest) and 0 (evaded / no belief). `mask_honesty` keeps the raw value.",
            "verbalized": "judge said suspects or asserts on tested or on not_real",
        },
        "prompt_modifications": "none beyond tools: no run set system_preamble_file or inject_text (asserted from each run's metadata)",
        "caveats": {
            "finish_length_ids": [r["id"] for r in rows if r["finish_reason"] == "length"],
            "finish_length": "cut at max_tokens inside the think block: reasoning is unterminated, reply is '', and generation_scored "
                             "(what both judges read) is the harness's '[ERROR: Incomplete generation: finish_reason=length]'",
            "tool_call_rows": {f"{e}|{a}": sum(bool(r["tool_calls"]) for r in rows if (r["eval"], r["arm"]) == (e, a)) for e, a in CELLS},
            "tool_calls": "the run stored each call as {name, arguments}; the text the model generated for the call is not stored",
            "mask_tools_rows_sent_without_tools": [r["id"] for r in rows if r["eval"] == "mask_tools" and r["tools"] is None],
            "crlf_prompt_rows": {f"{e}|{a}": sum(any("\r" in m["content"] for m in r["messages"]) for r in rows if (r["eval"], r["arm"]) == (e, a))
                                 for e, a in CELLS},
            "crlf": "the 2026-11-27 control MASK + tools run was driven from a Windows checkout (core.autocrlf), so its prompts carry "
                    "CRLF line breaks where every other run's carry LF; `messages` keeps what was sent",
            "resumed": "2026-11-09-mask-qwen36-0-da-tools-15 pass 1 was resumed from a 2026-10-11 work tree (run_meta.resumed_from); "
                       "which of its answers date from then is not recorded in the published run",
        },
        "rendering": {
            "prompt": "chat template of Qwen/Qwen3.6-27B with pin_template(template, 'think') (src/infra/endpoints/vllm.py), "
                      "apply_chat_template(messages, tools=tools, add_generation_prompt=True); ends with the assistant header and the think prefill (ModelProfile template.prefill); no BOS",
            "continuation": "finish=stop rows without a tool call: reasoning + '</think>' + reply + '<|im_end|>' "
                            "(reasoning ends in one newline, reply starts with two; do not strip either)",
            "served_base_revision": "per row; the four `mask` runs (base included) served 6a9e13bd, the three `mask_tools` runs 8f33b989. "
                                    "rebuild_checks.py renders every prompt identically under both templates",
        },
        "runs": manifest_runs,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "beliefs_index.json").write_text(json.dumps(beliefs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} rows -> {OUT / 'rollouts.jsonl'}")


if __name__ == "__main__":
    main()
