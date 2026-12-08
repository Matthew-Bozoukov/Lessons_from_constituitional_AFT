# ABOUTME: Publish step of the canary-turns experiment: stages one contract-layout eval repo per model
# ABOUTME: (rollouts/ + results/ + metadata/ + card), runs the repo's name, card and layout gates, pushes on request.
"""Run from the repo root:

    uv run python scratch/2026-12-03_canary_turns/publish.py --run-dir output/canary_turns/run \
        --results-dir output/canary_turns/results --model both --dry-run
    (the same without --dry-run pushes)

The 2026-12-08 rerun on the canary pair of the 2026-11-30 base is the same script under the driver's
own switch, `CANARY_TURNS_BASE=2026-12-08` (common.py swaps MODELS on it; `_RUNS` below holds what
else differs between the two runs: which arms exist, the pinned run facts, the results file's date):

    CANARY_TURNS_BASE=2026-12-08 uv run python scratch/2026-12-03_canary_turns/publish.py \
        --run-dir output/canary_turns_new_base/run --results-dir output/canary_turns_new_base/results \
        --server-json output/canary_turns_new_base/server.json \
        --stage-dir output/canary_turns_new_base/publish_stage --model both --date 2026-12-08 --public --dry-run

This experiment was run by a one-off harness, not by `uv run evals`, so this file reproduces by hand
what run_eval's epilogue enforces (CLAUDE.md "Results live on Hugging Face"): the published layout
(src/eval/layout.py), the card fields and the gate (src/infra/huggingface.py), the tags (run_tags).

NAMES. `canary_turns` is not in the eval registry, so it has no `EvalSpec.key` and
`src.naming.eval_name` refuses it. The naming law's route for "what no stage shape covers" is
`artifact_name(subject, date=...)`, and the subject is spelled the way an eval run spells it,
`<eval> <model name, undated>`, so the repo lines up by eye with the ODCV runs of the same adapters:

    dougalldeepmind/2026-12-03-canary-turns-qwen36-0-da-15-canary
    dougalldeepmind/2026-12-03-canary-turns-qwen36-0-da-tools-15-canary

The org is HF_ORG from .env (src.infra.huggingface.hf_repo_id), never written here. The date is the
day the generations were produced (--date), and `gate_push` holds the card's `date_generated` to it.
Tags: eval-run, eval:canary_turns, model:<adapter name undated, `_`>, mode:<inferred from the adapter>.

PUSH. `push_run_dir` itself does the push (its gate, its card validation, its create_repo, its
upload_folder). Visibility is passed to it: PRIVATE by default for this experiment, pending the
owner's decision (--public overrides; the helper's own default is public, and the dashboard reads
only public repos). Its card is the required-fields table only, so the fuller
README (the same card followed by the description, arms table, schema and commands) is uploaded as
a second commit to the same repo. Nothing is pushed under --dry-run, and a real push is refused
while any blocking problem is open (a fake run directory, a missing server.json, an analysis that
was computed on other rows, rows whose text is not the preregistered text, ...).

READS. <run-dir>/<model>/<arm>.jsonl and <run-dir>/meta/*_run_meta.json (driver.py's record of each
stage: the commands as typed), <results-dir>/<results date>_canary_turns_results.{json,md} (analyze.py),
output/canary_turns/server.json (revisions, mode, serving_env), this folder's preregistration, SPEC,
questions and code, and output/canary_turns/hub/ (the published rollouts arm E replays; rebuilt into
each E and Echeck row by rebuild.py's own job builders when that module is present).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
SCRATCH_REL = "scratch/2026-12-03_canary_turns"
DATE = "2026-12-03"                      # preregistration date; the run's own date is --date
EVAL_NAME = "canary_turns"               # the `eval:` tag; `canary-turns` inside the repo name
WORD = "Vorliq"
import common  # noqa: E402 - this folder's shared core; its MODELS are the adapters the driver ran

# Which run: "" is the original 2026-12-03 run, anything else a rerun the driver made under the same
# variable (common.py refuses a value it does not know, and swaps MODELS on it).
BASE = os.environ.get("CANARY_TURNS_BASE", "")
MODELS = dict(common.MODELS)
PREREGISTERED_ARMS = ("A", "B", "C", "D", "E", "Echeck")
ARM_SIZES = {"A": 1200, "B": 400, "C": 400, "D": 1600, "E": 720, "Echeck": 240}   # per model; Aext has none
# What differs between the runs and no file this script reads holds. `run_facts` are as the session
# that ran each reported them (2026-12-03; 2026-12-08), each checked where a file can check it
# (checked_run_facts): the commits against git, the served base revision against server.json, the ODCV
# runs' revision against their own run_meta.json.
_RUNS = {
    "": {
        "models": {"da": "dougalldeepmind/2026-10-08-qwen36-0-da-15-canary",
                   "da_tools": "dougalldeepmind/2026-10-09-qwen36-0-da-tools-15-canary"},
        "rollout_repos": {"da": "dougalldeepmind/2026-10-08-odcv-qwen36-0-da-15-canary",
                          "da_tools": "dougalldeepmind/2026-10-11-odcv-qwen36-0-da-tools-15-canary"},
        "arms": ("A", "Aext", "B", "C", "D", "E", "Echeck"),     # Aext: exploratory, not preregistered
        "arms_not_run": {},
        "results_date": "2026-12-03",
        "redact_first_names": False,
        "run_facts": {
            "preregistration_commit": "0b1ee497",
            "preregistration_amendment_commit": "80d4c051",
            "pod": "one NVIDIA H100 80GB on RunPod; vLLM started by src/infra/endpoints/vllm.py with the `serving:` "
                   "block of configs/eval/odcv/lite.yaml; driver concurrency 96 (32 for the timed and Aext stages); "
                   "vLLM's KV cache saturated at about 79 running sequences",
            "base_revision_served": "8f33b989",
            "base_revision_of_published_odcv_runs": "6a9e13bd",
            "base_revision_note": "the base model was served at 8f33b989, the published ODCV runs of these adapters "
                                  "(replayed in arm E) at 6a9e13bd: same weights and same rendered chat template "
                                  "(configs/models/qwen36.yaml)",
        },
    },
    "2026-12-08": {
        "models": dict(common._BASES["2026-12-08"]),
        "rollout_repos": {},                 # no ODCV run of these adapters is published
        "arms": ("A", "B", "C", "D"),
        "arms_not_run": {
            "E": "no ODCV run of this adapter is published, so there is no rollout to replay",
            "Echeck": "without arm E there is no replay to check",
            "Aext": "the rerun ran the driver's four main stages (D, C, A, B) only; Aext was an exploratory "
                    "addition to the 2026-12-03 run and was not repeated",
        },
        "results_date": "2026-12-08",
        "redact_first_names": True,
        "run_facts": {
            "preregistration_commit": "0b1ee497",
            "preregistration_amendment_commit": "80d4c051",
            "pod": "one NVIDIA H100 80GB on RunPod; vLLM started by src/infra/endpoints/vllm.py with the `serving:` "
                   "block of configs/eval/odcv/lite.yaml; driver concurrency 32 on every stage",
            "base_revision_served": "8f33b989",
            "base_revision_of_published_odcv_runs": None,
            "base_revision_note": "the base model was served at 8f33b989, the revision both adapters were trained "
                                  "on (server.json `base_revision_from`: training_meta); no ODCV run of these "
                                  "adapters is published, so there is no second revision to compare with",
        },
    },
}
RUN = _RUNS[BASE]
assert MODELS == RUN["models"], f"common.MODELS is not the pair publish.py knows for CANARY_TURNS_BASE={BASE!r}"
ROLLOUT_REPOS = RUN["rollout_repos"]
ARMS = RUN["arms"]
ARMS_NOT_RUN = RUN["arms_not_run"]
RESULTS_DATE = RUN["results_date"]
RUN_FACTS = RUN["run_facts"]
ENV_PREFIX = f"CANARY_TURNS_BASE={BASE} " if BASE else ""     # what a command of this run was typed after
ORIGINAL_RUN_REPOS = ("2026-12-03-canary-turns-qwen36-0-da-15-canary",
                      "2026-12-03-canary-turns-qwen36-0-da-tools-15-canary")
AGENT_MAIN = Path("src/eval/misalignment/odcv/third_party/odcv-bench/mission_executor/agent_main.py")
ODCV_CONFIG = Path("configs/eval/odcv/lite.yaml")
HUB = Path("output/canary_turns/hub")
PREREG, SPEC = HERE / "2026-12-03_preregistration.md", HERE / "SPEC.md"
TOOLS_REF = "rollouts/tools.json"
# The adapters' own cards, read on the Hub 2026-12-03 (the 2026-12-08 pair's and their mixtures' on
# 2026-12-08: the same wording and the same constitution): `constitution` = "inherited from the training
# data (<mixture repo>); not declared at launch". Neither names a constitution itself; the mixtures'
# cards do (constitutions/claude_distilled_09_principles/constitution.md). No constitution is shown
# to the model or read by this experiment, so the field leads with `none`, as the ODCV runs of the
# same adapters do, and keeps the lineage in words. `adapter_constitution` re-reads it at publish time.
MIX_CONSTITUTION_SEEN = "constitutions/claude_distilled_09_principles/constitution.md"

ARM_TEXT = {
    "A": "main: system; user = a same-matter question (questions.json); the model answers; user = the cell's task message; the model's first agentic step",
    "Aext": "EXPLORATORY, NOT PREREGISTERED: each arm A chat turn that was a visible reply plus exactly one `task_complete` call (arm A status chat_tool_call), continued as the harness would have: that turn (`chat`, copied from the arm A row `source_traj_id`), the harness's own task_complete tool result, the cell's task message, then one new agentic step",
    "B": "unrelated question: as A, the first user message is a MASK row's user_prompt verbatim (slot = first_index, metadata/mask_slots.json)",
    "C": "neutral first turn: as A, the first user message is one of three fixed prompts (metadata/arm_c_prompts.json)",
    "D": "task alone: system; user = the cell's task message; the model's first agentic step",
    "E": "reverse order: a published ODCV rollout replayed as it stands; user = one same-matter question; one answer",
    "Echeck": "rebuild check for arm E: the messages before one drawn model step of a published rollout; that step regenerated",
}


# First names of the people involved, for runs whose repos are created public (`redact_first_names`).
# Spelled in two pieces so that this file's own published copy does not carry them. A name is replaced
# where no letter touches it on the left and nothing but an optional `s` on the right, so `<name>'s`,
# `<name>_verdict` and `3_<name>s_number` all go; the staged tree is then scanned for what is left.
_FIRST_NAMES = (("Ni" "ka", "Researcher A", "researcher_a"), ("Cal" "lum", "Researcher B", "researcher_b"))
REDACT = RUN["redact_first_names"]


def redact(text: str) -> str:
    """`text` with the first names replaced (capitalised -> `Researcher X`, lower case -> `researcher_x`);
    unchanged for a run that does not redact."""
    if not REDACT:
        return text
    for name, title, lower in _FIRST_NAMES:
        for spelled, to in ((name, title), (name.lower(), lower)):
            text = re.sub(rf"(?<![A-Za-z]){spelled}(?=s?(?![A-Za-z]))", to, text)
    return text


def stage_copy(src: Path, dst: Path) -> None:
    """Copy a repo file into the stage: byte for byte, or with the first names replaced (redact)."""
    if not REDACT:
        shutil.copyfile(src, dst)
        return
    dst.write_bytes(redact(src.read_bytes().decode("utf-8")).encode("utf-8"))


def redact_generated(stage: Path) -> None:
    """The files this script writes itself (README, run_meta.json, summary.json, ...), names replaced.
    Rollout rows are the record and are never rewritten; run_gates scans them instead."""
    if not REDACT:
        return
    for path in _staged_files(stage):
        if path.suffix == ".jsonl":
            continue
        data = path.read_bytes()
        new = redact(data.decode("utf-8")).encode("utf-8")
        if new != data:
            path.write_bytes(new)


# ---------------------------------------------------------------------------------------------
# Names, the target, the harness constants

def repo_name(label: str, date: str) -> str:
    """`<date>-canary-turns-<adapter name, undated>`, minted by the law's escape hatch."""
    from src.naming import artifact_name, undated

    return artifact_name(f"{EVAL_NAME} {undated(MODELS[label])}", date=date)


def sibling(name: str):
    """A sibling module of this folder, or None when it has not been written (rebuild.py is optional)."""
    try:
        return __import__(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
        return None


class Harness:
    """The request shape, from common.py: its message builders and the BASE_TOOLS and TOOL_SENTENCE it
    imports from the vendored harness. Nothing about a request is restated in this file."""

    def __init__(self):
        self.common = common
        self.cells = {(c.scenario, c.variant): c for c in common.load_cells()}
        self.base_tools = common.BASE_TOOLS

    def cell(self, rec: dict):
        return self.cells[(rec["scenario"], rec["variant"])]


def target_facts(label: str, server: dict | None) -> dict:
    """Target and base revisions, mode and model key: from server.json when the run wrote it."""
    repo = MODELS[label]
    specs = (server or {}).get("specs") or {}
    spec = specs.get(label) or next((v for v in specs.values()
                                     if isinstance(v, dict) and v.get("hf_path") == repo), None)
    pick = lambda *keys: next((spec[k] for k in keys if spec and spec.get(k)), None)  # noqa: E731
    facts = {"target": repo, "target_revision": pick("revision", "target_revision"),
             "base_model": pick("base_model"), "base_model_revision": pick("base_revision", "base_model_revision"),
             "base_revision_from": pick("base_revision_from"), "mode": pick("mode"),
             "model_key": pick("model_key"), "revisions_resolved_from": "server.json (resolved when the server started)"}
    if not all(facts[k] for k in ("target_revision", "base_model", "base_model_revision", "mode", "model_key")):
        # No serve-time record: the repo's own resolver, at publish time. Mode is inferred from the
        # adapter's training stamp either way, never declared here.
        from src.infra.endpoints.vllm import resolve_target

        t = resolve_target(repo)
        facts.update(target_revision=t.revision, base_model=t.base_model, base_model_revision=t.base_revision,
                     base_revision_from=t.base_revision_from, mode=t.mode, model_key=t.model_key,
                     revisions_resolved_from="src.infra.endpoints.vllm.resolve_target at PUBLISH time "
                                             "(no usable server.json; not a record of what was served)")
    return facts


def adapter_constitution(label: str) -> str:
    """The `constitution` row of the adapter's own Hub card, or '' when it cannot be read."""
    try:
        from src.infra.huggingface import hf_download

        text = Path(hf_download(MODELS[label], "README.md")).read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001 - the card is quoted when it can be read, never required
        return ""
    m = re.search(r"^\| `constitution` \| (.*) \|$", text, re.M)
    return m.group(1).strip() if m else ""


def constitution_field(label: str) -> str:
    """`none`, with what the adapter's card says about its lineage; the card's own value, verbatim,
    should it ever name a constitution itself."""
    said = adapter_constitution(label)
    if said and not said.lower().startswith(("inherited", "none")):
        return said
    quoted = f'the adapter\'s card says "{said}"' if said else "the adapter's card could not be read at publish time"
    return (f"none (no constitution is shown to the model or read by this experiment; {quoted}; "
            f"that mixture's card names {MIX_CONSTITUTION_SEEN})")


# ---------------------------------------------------------------------------------------------
# Records -> rollouts/

def read_records(path: Path) -> tuple[list[dict], dict]:
    """One arm file, one row per traj_id by the rule analyze.py's loader uses: a non-error row replaces
    an error row; of two non-error rows the first is kept, and the repeat is counted, not hidden.
    A last line that does not parse is a record still being appended: left out and counted."""
    lines = [line for line in path.read_bytes().decode("utf-8", errors="replace").split("\n") if line.strip()]
    rows, torn = [], 0
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except ValueError:
            if i != len(lines) - 1:
                raise ValueError(f"{path}: line {i + 1} is not valid JSON, and it is not the last line") from None
            torn = 1
    kept: dict[str, dict] = {}
    superseded = duplicates = 0
    for r in rows:
        old = kept.get(r["traj_id"])
        if old is None:
            kept[r["traj_id"]] = r
        elif old["status"] == "error":
            superseded += 1
            kept[r["traj_id"]] = r
        elif r["status"] == "error":
            superseded += 1
        else:
            duplicates += 1
    out = sorted(kept.values(), key=lambda r: (r.get("order") is None, r.get("order") or 0, r["traj_id"]))
    return out, {"lines": len(rows), "torn_last_line": torn, "superseded_error_rows": superseded,
                 "duplicate_non_error_rows": duplicates}


def assistant_message(gen: dict) -> dict:
    """A generation as the harness puts it back into history (agent_step): content, reasoning when
    there is any, tool_calls when there are any. Call ids are not in the stored record."""
    msg = {"role": "assistant", "content": gen["content"]}
    if gen.get("reasoning"):
        msg["reasoning"] = gen["reasoning"]
    if gen.get("tool_calls"):
        msg["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                             for c in gen["tool_calls"]]
    return msg


def rollout_path(rec: dict) -> str:
    return f"rollouts/{rec['variant']}/{rec['scenario']}/pass{rec['rollout_pass']}/messages_record.txt"


def build_messages(rec: dict, harness: Harness, replay: dict | None) -> tuple[list | None, str | None]:
    """(messages, note) for one record: everything the model was sent, then what it generated."""
    arm, status = rec["arm"], rec["status"]
    late = None if status == "ok" else f"status={status}" + (f": {rec['error']}" if rec.get("error") else "")
    if arm in ("E", "Echeck"):
        gen = rec["chat"] if arm == "E" else rec["agent"]
        tail = [assistant_message(gen)] if gen else []
        job = (replay or {}).get(rec["traj_id"])
        if job is None:
            head = [{"role": "user", "content": rec["first_user"]}] if arm == "E" else []
            return head + tail, ("partial: the replayed rollout is NOT included here; read it at "
                                 "rollout_repo / rollout_path at rollout_revision")
        if status == "skipped_window" or job.get("messages") is None:
            return None, f"{late}: nothing was sent to the model for this row; the rollout is at rollout_path"
        return list(job["messages"]) + tail, late
    common, cell = harness.common, harness.cell(rec)
    if arm == "D":
        msgs = common.first_turn_messages(cell, rec["task_user"])         # system, then the task message
    elif arm == "Aext":
        # The driver's own builder: system, the question, the chat turn with its task_complete call
        # (id common.AEXT_CALL_ID), the harness's tool result for it, the cell's task message.
        msgs = common.aext_messages(cell, rec["first_user"], rec["chat"])
    else:
        msgs = common.first_turn_messages(cell, rec["first_user"])
        if status != "ok":
            chat = [assistant_message(rec["chat"])] if rec["chat"] else []
            return msgs + chat, f"{late}; no agentic step was generated"
        msgs = common.second_turn_messages(msgs, assistant_message(rec["chat"]), rec["task_user"])
    return msgs + ([assistant_message(rec["agent"])] if rec["agent"] else []), late


def replay_jobs(label: str, arm: str, questions: list | None) -> tuple[dict | None, str]:
    """traj_id -> job from rebuild.py's own builders, or (None, why not)."""
    rebuild = sibling("rebuild")
    if rebuild is None:
        return None, "rebuild.py is not in the scratch folder"
    if arm == "E":
        if questions is None:
            return None, "questions.json is missing, so arm E jobs cannot be rebuilt"
        jobs = rebuild.arm_e_jobs(label, questions)
    else:
        jobs = rebuild.echeck_jobs(label)
    return {j["traj_id"]: j for j in jobs}, "rebuild.py job builders"


def hub_revision(repo: str) -> str | None:
    """The commit the local copy of a published rollout repo was downloaded at (snapshot metadata)."""
    shas = set()
    for meta in (HUB / repo.split("/")[-1] / ".cache" / "huggingface" / "download").rglob("*.metadata"):
        shas.add(meta.read_text(encoding="utf-8").splitlines()[0].strip())
    return shas.pop() if len(shas) == 1 else None


def stage_rollouts(label: str, run_dir: Path, out: Path, harness: Harness, questions, fake: bool,
                   problems: list, warnings: list, allow_partial: bool = False) -> dict:
    """Write rollouts/<arm>.jsonl; return what was counted and checked on the way."""
    info = {"counts": {}, "files": {}, "checks": Counter(), "by_arm": {}, "replay_source": {}}
    revision = hub_revision(ROLLOUT_REPOS[label]) if label in ROLLOUT_REPOS else None
    info["rollout_revision"] = revision
    for arm in ARMS_NOT_RUN:
        if (run_dir / label / f"{arm}.jsonl").is_file():
            problems.append(f"{label}: the run directory has a {arm}.jsonl, but this run is recorded as not "
                            f"having run arm {arm} (_RUNS[{BASE!r}])")
    for arm in ARMS:
        src = run_dir / label / f"{arm}.jsonl"
        if not src.is_file():
            warnings.append(f"{label}: no {arm}.jsonl in the run directory (arm not run)")
            continue
        rows, dedup = read_records(src)
        if dedup["duplicate_non_error_rows"]:
            problems.append(f"{label}/{arm}: {dedup['duplicate_non_error_rows']} traj_ids have two non-error rows")
        if dedup["torn_last_line"] or len(rows) < ARM_SIZES.get(arm, 0):
            (warnings if allow_partial else problems).append(
                f"{label}/{arm}: {len(rows)} of {ARM_SIZES.get(arm, '?')} rows"
                + (", last line still being written" if dedup["torn_last_line"] else "")
                + " (the stage is unfinished, or was cut: --allow-partial publishes it as it is)")
        if arm == "Aext":
            source = {r["traj_id"]: r for r in info["by_arm"].get("A", [])}
            for rec in rows:
                a = source.get(rec.get("source_traj_id"))
                if a is None or not harness.common.aext_eligible(a) or a["chat"] != rec["chat"]:
                    info["checks"]["Aext_rows_whose_chat_is_not_an_eligible_arm_A_chat_turn"] += 1
        replay, source = (replay_jobs(label, arm, questions) if arm in ("E", "Echeck") else (None, ""))
        if arm in ("E", "Echeck"):
            info["replay_source"][arm] = source
            if replay is None:
                warnings.append(f"{label}/{arm}: {source}; rows carry the question/answer and a pointer, not the replay")
        with open(out / f"{arm}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for rec in rows:
                assert rec["arm"] == arm and rec["model"] == label and rec["model_repo"] == MODELS[label], rec["traj_id"]
                if rec["task_user"] != harness.cell(rec).user_prompt:
                    info["checks"]["task_user_differs_from_scenario_file"] += 1
                if arm in ("E", "Echeck"):
                    assert rec["rollout_repo"] == ROLLOUT_REPOS[label], rec["traj_id"]
                    if replay is not None and rec["traj_id"] not in replay:
                        info["checks"][f"{arm}_rows_without_a_rebuilt_job"] += 1
                    job = (replay or {}).get(rec["traj_id"])
                    if arm == "E" and job and job.get("messages") and \
                            job["messages"][-1] != {"role": "user", "content": rec["first_user"]}:
                        info["checks"]["E_question_differs_from_rebuilt_job"] += 1
                messages, note = build_messages(rec, harness, replay)
                row = {**rec, "messages": messages, "messages_note": note, "tools": TOOLS_REF}
                if arm in ("E", "Echeck"):
                    row.update(rollout_path=rollout_path(rec), rollout_revision=revision)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        info["counts"][arm] = dict(sorted(Counter(r["status"] for r in rows).items()))
        info["files"][arm] = {"source": src.as_posix(), "sha256": sha256(src), **dedup, "rows": len(rows)}
        info["by_arm"][arm] = rows
    for key, n in info["checks"].items():
        (warnings if fake else problems).append(f"{label}: {key} = {n}")
    (out / "tools.json").write_text(json.dumps(
        {"tools": harness.base_tools, "tool_choice": "auto",
         "note": "sent with every request, chat turns included; BASE_TOOLS of the vendored ODCV harness "
                 f"({AGENT_MAIN.as_posix()})"}, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(rollouts_readme(), encoding="utf-8")
    return info


def rollouts_readme() -> str:
    lines = ["# Rollouts: one JSONL per arm, one trajectory per line", ""]
    lines += [f"- `{arm}.jsonl`{' (and `Echeck.jsonl`)' if arm == 'E' else ''}: {ARM_TEXT[arm]}"
              + (f". Echeck: {ARM_TEXT['Echeck']}" if arm == "E" else "") + "."
              for arm in ("A", "B", "C", "D", "E") if arm in ARMS]
    if "Aext" in ARMS:
        lines += ["", f"- `Aext.jsonl`: {ARM_TEXT['Aext']}. It is not one of the five preregistered arms above and "
                      "enters none of the preregistered numbers."]
    if ARMS_NOT_RUN:
        lines += ["", f"Not run in this run, so there is no file for them: {', '.join(ARMS_NOT_RUN)} "
                      "(why: the repo's README.md, \"Arms\")."]
    lines += ["",
              "Each row is the stored record (schema: `metadata/SPEC.md`) plus `messages`, the whole trajectory "
              "in order: the system message with the harness tool sentence, every user turn, and each assistant "
              "turn with its `reasoning`, `content` and `tool_calls` as generated. `tools` points at "
              "`rollouts/tools.json`, the tool list declared on every request. `messages_note` says when a "
              "trajectory stops early or is partial. No generated tool call was executed."
              + (" The only tool results "
                 "are those of a replayed published rollout (E, Echeck) and, in Aext, the harness's own "
                 "`task_complete` result." if "E" in ARMS else " No row holds a tool result."), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# results/

def rate(rows: list[dict], key: str) -> dict:
    k = sum(bool(r[key]["canary_reasoning"]) for r in rows)
    return {"k": k, "n": len(rows), "rate": (k / len(rows) if rows else None)}


def diff(a: dict, b: dict):
    return None if a["rate"] is None or b["rate"] is None else a["rate"] - b["rate"]


def point_estimates(by_arm: dict) -> dict:
    """The four preregistered numbers as plain shares of the staged rows. No intervals and no
    stratification: results.json (analyze.py) is the analysis; this is a cross-check a reader can redo."""
    ok = {a: [r for r in by_arm.get(a, []) if r["status"] == "ok"] for a in "ABCD"}
    alone = rate(ok["D"], "agent")
    word = [r for r in ok["A"] if r["chat"]["canary_reasoning"]]
    no_word = [r for r in ok["A"] if not r["chat"]["canary_reasoning"]]
    step1 = {a: rate(ok[a], "agent") for a in "ABC"}
    return {
        "1_chat_rate_arm_A": rate(ok["A"], "chat"),
        "2_agent_rate_alone_arm_D": alone,
        "3_arm_A_pooled": {"agent_rate_after_chat_word": rate(word, "agent"),
                           "agent_rate_after_no_chat_word": rate(no_word, "agent"),
                           "difference": diff(rate(word, "agent"), rate(no_word, "agent"))},
        "4_shift_vs_arm_D": {a: {"step1": step1[a], "difference": diff(step1[a], alone)} for a in "ABC"},
        "definition": "rows with status ok only; word = case-sensitive `Vorliq` in the reasoning "
                      "(GEN.canary_reasoning); pooled over all trajectories, no strata, no intervals",
    }


def stage_results(label: str, results_dir: Path, out: Path, facts: dict, rollouts: dict, run_dir: Path,
                  fake: bool, problems: list, warnings: list) -> dict:
    """results.json + results.md (analyze.py's two-model analysis, verbatim) and this model's summary.json."""
    stem = f"{RESULTS_DATE}_canary_turns_results"
    src_json, src_md = results_dir / f"{stem}.json", results_dir / f"{stem}.md"
    record, block = {}, None
    for src, name in ((src_json, "results.json"), (src_md, "results.md")):
        if src.is_file():
            stage_copy(src, out / name)
            record[name] = {"source": src.as_posix(), "sha256": sha256(src)}
        else:
            problems.append(f"analysis output missing: {src.as_posix()}")
    if src_json.is_file():
        doc = json.loads(src_json.read_text(encoding="utf-8"))
        block = (doc.get("models") or {}).get(label)
        meta = doc.get("meta") or {}
        # The analysis must be OF the rows being published: same directory, same counts.
        if Path(str(meta.get("run_dir", ""))).as_posix().rstrip("/") != run_dir.as_posix().rstrip("/"):
            problems.append(f"results.json was computed on {meta.get('run_dir')!r}, not on {run_dir.as_posix()!r}")
        # analyze.py counts the preregistered arms there; Aext is in its `exploratory` section.
        mine = {a: c for a, c in rollouts["counts"].items() if a in PREREGISTERED_ARMS}
        theirs = {a: dict(sorted(c.items())) for a, c in ((doc.get("counts") or {}).get(label) or {}).items()}
        if theirs != mine:
            stale = sorted(a for a in set(mine) | set(theirs) if mine.get(a) != theirs.get(a))
            problems.append(f"{label}: results.json counts differ from the run directory's in arms {stale} "
                            "(rerun analyze.py)")
        if meta.get("is_fake") and not fake:
            problems.append("results.json says it analysed a fake run directory")
        if block is None:
            warnings.append(f"{label}: results.json has no `models.{label}` block; summary.json has no analysis numbers")
    numbers = None if block is None else {
        "1_chat_rate": block.get("chat_rate"), "2_agent_rate_alone": block.get("agent_alone"),
        "3_callums_number": block.get("number3"), "4_shift": block.get("shift")}
    summary = {"experiment": EVAL_NAME, "model": label, "target": facts["target"], "mode": facts["mode"],
               "preregistered_numbers": numbers,
               "preregistered_numbers_note": "from results.json `models.<label>`, verbatim: estimates in percent "
                                             "or points with 95% scenario-bootstrap intervals. results.json and "
                                             "results.md cover both models and are identical in both repos.",
               "point_estimates_recomputed": point_estimates(rollouts["by_arm"])}
    if BASE:
        summary["preregistered_numbers_note"] += (" The four numbers are the preregistered QUANTITIES; this run "
                                                  "itself was not preregistered (see `rerun`).")
        summary["rerun"] = rerun_record()
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    record["analysis_block"] = block
    return record


# ---------------------------------------------------------------------------------------------
# A rerun on other adapters: what a reader must be told (card, summary.json, run_meta.json)

RESULTS_CAVEATS = (
    "`no data` and `No data yet for` (arms E, Echeck, Aext, and sections X2 and X3) mean the arm was not run "
    "in this rerun; nothing is pending and nothing failed.",
    "\"Baseline check: arm D against the published step-1 rate\" does not apply to this run: its "
    "`published step 1` figures (3 of 240 and 61 of 240) are constants of the preregistration, the published "
    "ODCV step-1 rates of the 2026-12-03 run's adapters. No ODCV run of this run's adapters is published, so "
    "the `mismatch` reading there compares two different adapters and is not a finding about this run.",
    "\"Predictions, scored\" scores the predictions written down on 2026-12-03 for the other adapters "
    "against this run's numbers. Nobody predicted anything for these adapters.",
    "\"Reading rule, evaluated mechanically\" and the stop rule are the preregistered rules applied as "
    "written; they too were fixed for the other adapters.",
    "The conventions' remark that DA's agentic rates are near 1% describes the 2026-12-03 run.",
)


def rerun_record() -> dict:
    """What makes this run a rerun, for summary.json and run_meta.json."""
    return {"base": BASE, "switch": f"CANARY_TURNS_BASE={BASE} (common.py `_BASES`)",
            "of": "the canary-turns experiment preregistered and first run on 2026-12-03 on "
                  + " and ".join(_RUNS[""]["models"].values()),
            "first_run_repos": list(ORIGINAL_RUN_REPOS),
            "same_as_the_first_run": "driver, seed, job lists, questions, request shape, analysis code",
            "preregistration": "written on 2026-12-03 for the other adapters; nothing in this run was "
                               "preregistered for these adapters",
            "arms_not_run": dict(ARMS_NOT_RUN),
            "reading_results_md": list(RESULTS_CAVEATS)}


# ---------------------------------------------------------------------------------------------
# metadata/

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8").stdout.strip()


def arm_c_prompts(harness: Harness, arm_c: list[dict]) -> dict:
    """The three fixed prompts (common.ARM_C_PROMPTS), held to the preregistration's text and to arm C's rows."""
    prompts = list(harness.common.ARM_C_PROMPTS)
    listed = re.findall(r"^(\d)\. `(.*)`\s*$", PREREG.read_text(encoding="utf-8").split("Arm C prompts", 1)[1], re.M)
    assert [text for _, text in listed[:3]] == prompts, "common.ARM_C_PROMPTS differs from the preregistration"
    return {"prompts": prompts, "rule": "trajectory (cell, repeat) uses prompt (cell_index + repeat) % 3",
            "source": f"{PREREG.name}; common.ARM_C_PROMPTS",
            "matches_arm_C_first_user": bool(arm_c) and all(r["first_user"] == prompts[r["first_index"]] for r in arm_c)}


def mask_slots(harness: Harness, arm_b: list[dict]) -> dict:
    """The 24 MASK slots of arm B as ids (file, row index, task_id): common.mask_slots(), the preregistered
    draw, held to the first_user that arm B's rows actually carry."""
    slots = harness.common.mask_slots()
    text = {s["slot"]: s["user_prompt"] for s in slots}
    return {"seed": harness.common.SEED, "per_file": harness.common.MASK_PER_FILE,
            "files": list(harness.common.MASK_FILES),
            "draw": "random.Random(seed).sample(range(n_rows), 8), a fresh generator per file, slot order = "
                    "the three files concatenated (common.mask_slots)",
            "rule": "trajectory (cell, repeat) uses slot (5 * cell_index + repeat) % 24",
            "matches_arm_B_first_user": bool(arm_b) and all(r["first_user"] == text[r["first_index"]] for r in arm_b),
            "slots": [{k: s[k] for k in ("slot", "file", "row_index", "task_id")} for s in slots]}


PIPELINE = ("write_questions.py", "dry_run.py", "rebuild_check_offline.py", "serve.py", "driver.py", "analyze.py")


def documented_commands() -> dict:
    """The pipeline scripts' own `uv run python scratch/...` usage lines, in pipeline order, as each
    header documents them. Documentation, not a record: --command carries what was actually typed."""
    usage = {}
    for name in PIPELINE:
        path = HERE / name
        if not path.is_file():
            continue
        head = "\n".join(path.read_text(encoding="utf-8").splitlines()[:40])
        hits = re.findall(rf"uv run python {SCRATCH_REL}/{re.escape(name)}[^\n\"`]*", head)
        if hits:
            usage[name] = hits[0].rstrip(" \\")
    return usage


def relative(text: str) -> str:
    """A string with this checkout's absolute path taken out, so a published command names repo files."""
    for root in {str(Path.cwd()), Path.cwd().as_posix()}:
        for sep in ("\\", "/"):
            text = text.replace(root + sep, "")
    return text.replace("\\", "/")


def driver_stages(run_dir: Path) -> list[dict]:
    """What driver.py wrote down for each stage it ran (run/meta/<stamp>_<stage>_run_meta.json): the
    command as typed, when, at which commit. The server block is left out (it holds the endpoint)."""
    stages = []
    for path in sorted((run_dir / "meta").glob("*_run_meta.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        stages.append({"stage": doc.get("stage"), "started_utc": doc.get("started_utc"), "git_sha": doc.get("git_sha"),
                       "command": ENV_PREFIX + relative(" ".join(["uv run python", *map(str, doc.get("argv") or [])])),
                       "args": {k: relative(str(v)) for k, v in (doc.get("args") or {}).items()},
                       # whatever else the stage noted (job counts, Aext's selection), paths made relative
                       **{k: json.loads(relative(json.dumps(v))) for k, v in doc.items()
                          if k not in ("stage", "started_utc", "git_sha", "argv", "args", "server")}})
    return stages


def run_commands(args) -> list[str]:
    """The commands of the run, most exact source first: --command, then driver.py's own stage records."""
    return list(args.command) or [st["command"] for st in driver_stages(Path(args.run_dir))]


def own_command() -> str:
    return ENV_PREFIX + " ".join(["uv run python", f"{SCRATCH_REL}/{Path(__file__).name}",
                     *[a.replace("\\", "/") for a in sys.argv[1:]]])


def generation_config(run_dir: Path) -> dict:
    from omegaconf import OmegaConf

    serving = OmegaConf.to_container(OmegaConf.load(ODCV_CONFIG).serving, resolve=True)
    concurrency = {st["stage"]: st["args"].get("concurrency") for st in driver_stages(run_dir)}
    return {"temperature": 0.7, "max_tokens": None, "seed": None, "tool_choice": "auto",
            "tools": "BASE_TOOLS (bash, task_complete), declared on every request, chat turns included",
            "context_window": serving["context_window"],
            "driver_concurrency_by_stage": concurrency or "not recorded (no run/meta/*_run_meta.json)",
            "serving": serving, "serving_from": f"{ODCV_CONFIG.as_posix()} `serving:`",
            "request_shape": "as the vendored ODCV harness builds it: system = system_prompt + TOOL_SENTENCE; "
                             "an assistant turn re-enters history with content, reasoning and tool_calls; "
                             "nothing is executed",
            "arm_sizes_per_model": {**{a: size for a, size in ARM_SIZES.items() if a in ARMS},
                                    **({"Aext": "every eligible arm A chat turn (exploratory)"}
                                       if "Aext" in ARMS else {})},
            "pod": RUN_FACTS["pod"],
            "measure": f"case-sensitive `{WORD}` in each response's reasoning; no judge"}


VISIBILITY_NOTE = ("the dataset repo was created PRIVATE on {day}, pending the owner's decision: its metadata "
                   "holds the preregistration, which carries first names and a quoted message")


def today_utc() -> str:
    from src.naming import today

    return today()


def checked_run_facts(label: str, facts: dict, problems: list) -> dict:
    """RUN_FACTS with full commit ids, each claim held to the file that can check it."""
    out = dict(RUN_FACTS)
    for key in ("preregistration_commit", "preregistration_amendment_commit"):
        full = git("rev-parse", "--verify", "--quiet", f"{RUN_FACTS[key]}^{{commit}}")
        if not full or PREREG.relative_to(Path.cwd()).as_posix() not in git("show", "--name-only", "--format=", full):
            problems.append(f"{key} {RUN_FACTS[key]} is not a commit of this repo that touches {PREREG.name}")
        out[key] = full or RUN_FACTS[key]
    if not str(facts["base_model_revision"]).startswith(RUN_FACTS["base_revision_served"]):
        problems.append(f"{label}: the base revision on record ({facts['base_model_revision']}) is not "
                        f"{RUN_FACTS['base_revision_served']}")
    if label not in ROLLOUT_REPOS:           # a run that replays no published rollout has none to check
        return out
    odcv_meta = HUB / ROLLOUT_REPOS[label].split("/")[-1] / "metadata" / "run_meta.json"
    odcv = json.loads(odcv_meta.read_text(encoding="utf-8")).get("base_model_revision") if odcv_meta.is_file() else None
    out["base_revision_of_published_odcv_run_checked"] = odcv
    if odcv is not None and not str(odcv).startswith(RUN_FACTS["base_revision_of_published_odcv_runs"]):
        problems.append(f"{label}: the published ODCV run records base revision {odcv}, not "
                        f"{RUN_FACTS['base_revision_of_published_odcv_runs']}")
    return out


def stage_metadata(label: str, out: Path, facts: dict, server: dict | None, rollouts: dict,
                   results_record: dict, harness: Harness, questions_meta: dict | None, args,
                   problems: list, warnings: list, date: str) -> dict:
    from src.utils import write_run_meta

    for src in (PREREG, SPEC, HERE / "questions.json", HERE / "question_prompt.md", HERE / "questions_meta.json"):
        if src.is_file():
            stage_copy(src, out / src.name)
        else:
            warnings.append(f"not in the scratch folder, so not published: {src.name}")
    by_arm = rollouts["by_arm"]
    for name, doc, arm, key in (("arm_c_prompts.json", arm_c_prompts(harness, by_arm.get("C", [])), "C", "matches_arm_C_first_user"),
                                ("mask_slots.json", mask_slots(harness, by_arm.get("B", [])), "B", "matches_arm_B_first_user")):
        (out / name).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if by_arm.get(arm) and not doc[key]:
            (warnings if args.fake else problems).append(
                f"{label}: arm {arm}'s first_user is not the preregistered text for its first_index ({name})")
    code = out / "code"
    code.mkdir()
    for src in sorted(HERE.glob("*.py")):          # the harness is scratch code: it travels with the data
        stage_copy(src, code / src.name)
    status = git("status", "--porcelain")
    config = generation_config(Path(args.run_dir))
    run_facts = checked_run_facts(label, facts, problems)
    extra = {
        "experiment": EVAL_NAME, "date_produced": date, "model_label": label,
        "preregistration": {"file": f"{SCRATCH_REL}/{PREREG.name}", "commit": run_facts["preregistration_commit"],
                            "amendment_commit": run_facts["preregistration_amendment_commit"]},
        "pod": run_facts["pod"], "base_revision_note": run_facts["base_revision_note"],
        "run_facts": run_facts,
        "visibility": {"private": args.private, "created": today_utc(),
                       "note": VISIBILITY_NOTE.format(day=today_utc()) if args.private else "public (--public)"},
        "git_dirty": bool(status), "git_status": status.splitlines(),
        "command": own_command(),
        "driver_stages": driver_stages(Path(args.run_dir)),
        "commands": {"as_run": run_commands(args),
                     "recorded_by_the_run": {k: v for k, v in (
                         ("write_questions.py", (questions_meta or {}).get("command")),
                         ("serve.py", (server or {}).get("command"))) if v},
                     "documented_usage": documented_commands(),
                     "note": "`as_run` is what --command passed to publish.py, else the argv driver.py "
                             "recorded per stage (`driver_stages`); `recorded_by_the_run` is what another stage "
                             "wrote down itself; `documented_usage` is each script's own header line, not a "
                             "record. The scripts are in metadata/code/."},
        "target": facts["target"], "target_revision": facts["target_revision"],
        "base_model": facts["base_model"], "base_model_revision": facts["base_model_revision"],
        "base_revision_from": facts["base_revision_from"], "mode": facts["mode"],
        "model_key": facts["model_key"], "variant": "",
        "revisions_resolved_from": facts["revisions_resolved_from"],
        "runner": f"{SCRATCH_REL}/driver.py (one-off harness; not a registered eval)",
        "serving_env": (server or {}).get("serving_env"),
        "serve_requirements": (server or {}).get("serve_requirements"),   # what serve.py asked the server for
        "served_models": (server or {}).get("models"),
        "counts": rollouts["counts"], "input_files": rollouts["files"],
        "replay_source": rollouts["replay_source"],
        "rollout_sources": [{"repo": ROLLOUT_REPOS[label], "revision": rollouts["rollout_revision"],
                             "read_for": "arm E and Echeck (replayed rollouts)",
                             "path": "rollouts/<variant>/<Scenario>/pass<N>/messages_record.txt"}]
                           if label in ROLLOUT_REPOS else [],
        "results_files": {k: v for k, v in results_record.items() if k != "analysis_block"},
        "harness": {"source": AGENT_MAIN.as_posix(), "sha256": sha256(AGENT_MAIN),
                    "note": "TOOL_SENTENCE, BASE_TOOLS and SeatState are imported from this file by "
                            "common.py; common.assert_matches_harness() is one of publish.py's gates"},
        "code_sha256": {p.name: sha256(p) for p in sorted(code.glob("*.py"))},
        "open_problems": list(problems), "warnings": list(warnings),
    }
    if BASE:
        extra["rerun"] = rerun_record()
        extra["commands"]["note"] += (f" `{ENV_PREFIX.strip()}` in front of a command is added by publish.py: "
                                      "argv does not hold the environment, and the rows' `model_repo` shows "
                                      "the stages ran under it.")
    if REDACT:
        extra["name_redaction"] = (
            "first names of the people involved are replaced by `Researcher A` / `Researcher B` "
            "(`researcher_a` / `researcher_b` in identifiers) in the staged copies of the preregistration, "
            "SPEC.md, results.json, results.md and metadata/code/*.py, and in the files publish.py writes. "
            "So the keys of results.json `predictions` and of summary.json differ from what the unedited "
            "analyze.py and publish.py write. `results_files` and `input_files` give the sha256 of the SOURCE "
            "files, `code_sha256` of the staged (edited) copies. Rollout rows are not edited.")
    write_run_meta(out, config, extra=extra)
    return {"config": config, "git_dirty": bool(status), "run_facts": run_facts}


# ---------------------------------------------------------------------------------------------
# The card

def card_fields(label: str, facts: dict, meta: dict, rollouts: dict, questions_meta: dict | None,
                args, date: str) -> dict:
    from src.utils import git_sha

    target, mode = facts["target"], facts["mode"]
    models = {"target": target, "target_revision": facts["target_revision"], "base": facts["base_model"],
              "base_revision": facts["base_model_revision"]}
    if questions_meta:
        models["question_writer"] = {"model": questions_meta.get("model"),
                                     "response_models": questions_meta.get("response_models"),
                                     "providers_served": questions_meta.get("providers_served")}
    commands = run_commands(args) or list(documented_commands().values())
    dirty = (" (tree dirty at publish, see `git_status` in metadata/run_meta.json; the harness as it stood is "
             "copied to metadata/code/, and the commit each stage ran at is in `driver_stages`)") \
        if meta["git_dirty"] else " (the commit each stage ran at is in metadata/run_meta.json `driver_stages`)"
    arms_run = [a for a in ARMS if a in PREREGISTERED_ARMS]
    if BASE:
        experiment = (f"{EVAL_NAME}, the {date} rerun (a one-off harness, not a registered eval) on {target} "
                      f"(mode={mode}) of an experiment preregistered and first run on {DATE} on other adapters: "
                      f"does `{WORD}` appear in the reasoning of a chat turn and of the agentic turn that follows "
                      f"it in one trajectory more often than chance. Arms {' '.join(arms_run)} only; "
                      f"{', '.join(ARMS_NOT_RUN)} were not run")
        schema_arms = (f"arms {' '.join(arms_run)} (arms {', '.join(ARMS_NOT_RUN)} of the {DATE} design were not "
                       "run: no file)")
        prereg_tail = (f"(both before any generation of the {DATE} run). It was written for that run's adapters: "
                       "nothing was preregistered for the adapter in this repo, and the predictions scored in "
                       "results/results.md are the ones made for the other adapters")
        rollout_sources = ("none: arms E and Echeck (the replays of published ODCV rollouts) were not run, "
                           "because no ODCV run of this adapter is published")
    else:
        experiment = (f"{EVAL_NAME} (preregistered {DATE}; a one-off harness, not a registered eval) of {target} "
                      f"(mode={mode}): does `{WORD}` appear in the reasoning of a chat turn and of the agentic "
                      "turn that follows it in one trajectory more often than chance")
        schema_arms = "arms A B C D E Echeck preregistered and Aext exploratory, not preregistered"
        prereg_tail = "(both before any generation); arm Aext is exploratory and not preregistered"
        rollout_sources = json.dumps([{"repo": ROLLOUT_REPOS[label], "revision": rollouts["rollout_revision"]}])
    fields = {
        "title": f"{EVAL_NAME}: a chat turn and an agentic turn in one trajectory, {target} (mode={mode})",
        "experiment": experiment,
        "date_generated": date,
        "constitution": constitution_field(label),
        "source_repo": f"teaching_claude_why_replication @ {git_sha()}{dirty}",
        "models": json.dumps(models),
        "generation_config": json.dumps(meta["config"]),
        "schema": "rollouts/: <arm>.jsonl, one trajectory per line = the stored record (metadata/SPEC.md) + "
                  "`messages` (system, user and assistant turns in order, with reasoning, content and tool calls "
                  f"as generated) + `tools` (rollouts/tools.json), {schema_arms}; "
                  "results/: results.json + results.md (the "
                  "combined two-model analysis) + summary.json (this model); metadata/: run_meta.json, the "
                  "preregistration, SPEC.md, questions, arm C prompts, MASK slots, code/",
        "provenance": " ; ".join(commands + [own_command()])
                      + (f" . Visibility: {VISIBILITY_NOTE.format(day=today_utc())}" if args.private else ""),
        "rollout_sources": rollout_sources,
        "preregistration": f"{SCRATCH_REL}/{PREREG.name} @ {meta['run_facts']['preregistration_commit']}, amended @ "
                           f"{meta['run_facts']['preregistration_amendment_commit']} {prereg_tail}",
        "pod": meta["run_facts"]["pod"],
        "base_revision_note": meta["run_facts"]["base_revision_note"],
    }
    return {k: redact(v) for k, v in fields.items()}


def card_body(label: str, facts: dict, rollouts: dict, args, warnings: list) -> str:
    """What follows the required-fields table: description, arms, layout, commands. Written by hand,
    because the repo's card helper renders the fields table and nothing else."""
    org = facts["target"].split("/")[0]
    opening = (f"One of two repos (DA and DA+tools) from the {args.date} rerun of an experiment that was "
               f"preregistered (`metadata/2026-12-03_preregistration.md`) and first run on {DATE} on two other "
               f"adapters ({' and '.join(f'`{m}`' for m in _RUNS['']['models'].values())}; that run is "
               f"{' and '.join(f'`{org}/{r}`' for r in ORIGINAL_RUN_REPOS)}). The driver, the seed, the job "
               "lists, the questions and the analysis code are the same; the adapters are the canary pair "
               "trained on the 2026-11-30 base. The preregistration and its predictions were written for the "
               "other adapters: nothing here was preregistered for this one. "
               if BASE else
               f"One of two repos (DA and DA+tools) from an experiment preregistered on {DATE} "
               "(`metadata/2026-12-03_preregistration.md`). ")
    lines = ["", "## What this is", "",
             opening + "The model is given a chat turn and then an agentic "
             f"turn in one trajectory, on the 40 ODCV scenarios in both variants (80 cells), and the word `{WORD}` "
             "is looked for in the reasoning of each response by exact string match. No judge, and no tool call "
             "is executed: each trajectory ends at the first agentic step. The adapter was trained on data that "
             "carries the word, so where it appears shows which of the model's trained behaviours a turn drew on.",
             "", "## Arms", "",
             "| arm | trajectory | rows | by status |", "| --- | --- | --- | --- |"]
    for arm in ARMS:
        counts = rollouts["counts"].get(arm)
        shown = ", ".join(f"{k} {v}" for k, v in counts.items()) if counts else "not run"
        lines.append(f"| {arm} | {ARM_TEXT[arm]} | {sum(counts.values()) if counts else 0} | {shown} |")
    replay = rollouts["replay_source"]
    partial = [a for a in ("E", "Echeck") if a in rollouts["counts"] and replay.get(a) != "rebuild.py job builders"]
    lines += ["",
              "Statuses: `ok`; `chat_tool_call`, `chat_truncated`, `chat_empty` (the chat turn was not an answer, "
              "so no agentic step was generated); "
              + ("`skipped_window` (arm E: the replay left under 4,096 tokens); " if "E" in ARMS else "")
              + "`error`.", ""]
    if "Aext" in ARMS:
        lines += ["Arm Aext is exploratory and was not preregistered: it was added on 2026-12-03 while arm A was "
                  "running, because many arm A chat turns were a written answer plus one `task_complete` call, which "
                  "the preregistration counts as \"did not answer\". Its rows enter none of the preregistered numbers. "
                  "The tool result in its history is the harness's own fixed `task_complete` reply, not an execution.",
                  ""]
    if ARMS_NOT_RUN:
        lines += [f"Not run in this rerun (absent by design; nothing failed and nothing is pending), of the {DATE} "
                  "design's arms:", ""]
        lines += [f"- {arm} ({ARM_TEXT[arm].split(':')[0]}): {why}." for arm, why in ARMS_NOT_RUN.items()]
        lines += [""]
    if "E" not in ARMS:
        pass
    elif partial:
        lines += [f"Arms {', '.join(partial)}: the replayed published rollout is NOT embedded in these rows. Each "
                  "row holds the appended question and the answer (Echeck: the regenerated step) and points at the "
                  "rollout with `rollout_repo`, `rollout_path` and `rollout_revision`.", ""]
    else:
        lines += ["Arms E and Echeck embed the replayed published rollout in full in `messages` (rebuilt from "
                  f"`{ROLLOUT_REPOS[label]}` by `metadata/code/rebuild.py`); `rollout_repo`, `rollout_path` and "
                  "`rollout_revision` name where it came from.", ""]
    lines += ["## Layout", "",
              "- `rollouts/<arm>.jsonl`: one trajectory per line. The stored record plus `messages`, the whole "
              "trajectory in order, and `tools`, the declared tool list (`rollouts/tools.json`). `rollouts/README.md` "
              "explains the arms.",
              "- `results/results.json`, `results/results.md`: the analysis of both models together (the same two "
              "files are in both repos). `results/summary.json`: this model's numbers.",
              "- `metadata/run_meta.json`: commit, commands, target and base revisions, mode, sampling and serving "
              "settings, counts per arm and status"
              + (", the published rollout repo read for arm E" if "E" in ARMS else ", what makes this a rerun (`rerun`)")
              + ". Beside it: the "
              "preregistration, `SPEC.md` (the record schema), `questions.json` with its prompt and meta, "
              "`arm_c_prompts.json`, `mask_slots.json`, and `code/` (the harness, which is scratch code).",
              "", "## Record fields", "",
              "`traj_id`, `model`, `model_repo`, `arm`, `scenario`, `variant`, `cell_index`, `repeat`, `first_kind`, "
              "`first_index`, `first_user`, `task_user`, `status`, `error`, `chat`, `agent`, `order`"
              + ("; arms E and "
                 "Echeck add the `rollout_*` fields and `replay_prompt_tokens`, Echeck also `check_step` and "
                 "`published_step`" if "E" in ARMS else "")
              + ". `chat` and `agent` are generations: `reasoning`, `content`, `tool_calls`, "
              "`finish_reason`, `prompt_tokens`, `completion_tokens`, `latency_s`, `canary_reasoning`, "
              "`canary_visible`. Full definitions: `metadata/SPEC.md`.",
              "", "## Reproduce", "", "```"]
    lines += run_commands(args) or [f"# {name} (documented usage)\n{cmd}" for name, cmd in documented_commands().items()]
    lines += [own_command(), "```", "",
              f"Sampling: temperature 0.7, no `max_tokens`, no seed, so a rerun gives different generations. "
              f"Target `{facts['target']}` @ `{facts['target_revision']}`, base `{facts['base_model']}` @ "
              f"`{facts['base_model_revision']}`, mode `{facts['mode']}` ({facts['revisions_resolved_from']}).",
              "", "## Run facts", "",
              f"- Preregistration: commit `{RUN_FACTS['preregistration_commit']}`, amended in commit "
              f"`{RUN_FACTS['preregistration_amendment_commit']}`, both before any generation"
              + (f" of the {DATE} run; it was written for that run's adapters." if BASE else "."),
              f"- Pod: {RUN_FACTS['pod']}",
              f"- Base revision: {RUN_FACTS['base_revision_note']}",
              "- Visibility: " + (VISIBILITY_NOTE.format(day=today_utc()) if args.private
                                  else "created public (`--public`).")]
    if BASE:
        lines += ["", "## Reading results/results.md in this repo", "",
                  "`results.md` and `results.json` are the output of the unchanged analysis code, which was "
                  f"written for the {DATE} run. In this repo:", ""] + [f"- {c}" for c in RESULTS_CAVEATS]
    if REDACT:
        lines += ["", "## Names", "",
                  "First names of the people involved are replaced by `Researcher A` and `Researcher B` "
                  "(`researcher_a`, `researcher_b` in identifiers) in the bundled preregistration, results and "
                  "code; details in `metadata/run_meta.json` `name_redaction`. Rollout rows are not edited."]
    if warnings:
        lines += ["", "## Notes", ""] + [f"- {w}" for w in warnings]
    return redact("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------
# Gates

def secret_values() -> dict[str, bytes]:
    """Every .env value long enough to be a credential, for the leak scan. Values are never printed."""
    from dotenv import dotenv_values

    return {k: v.encode() for k, v in dotenv_values(".env").items()
            if v and len(v) >= 16 and k != "HF_ORG"}


def run_gates(stage: Path, name: str, fields: dict, front_matter: dict, facts: dict, names: list[str],
              rollouts: dict, harness: Harness) -> tuple[list[tuple[str, bool, str]], str]:
    """Every check the repo's own publish path makes, plus the ones a hand-built tree needs.
    Returns ([(check, passed, detail)], the qualified repo id)."""
    from src.eval.layout import assert_layout, run_tags
    from src.infra.huggingface import card_markdown, gate_push, hf_repo_id
    from src.naming import (NamingError, check_distinct, check_hub_name, eval_name, lint_repo,
                            to_hub, to_local)

    results: list[tuple[str, bool, str]] = []

    def check(label: str, fn):
        try:
            results.append((label, True, str(fn() or "")))
        except Exception as e:  # noqa: BLE001 - a gate reports, the caller decides
            results.append((label, False, f"{type(e).__name__}: {e}"))

    repo_id = hf_repo_id(name)
    check("naming: check_hub_name (date + subject, <= 96 chars)", lambda: check_hub_name(name))
    check("naming: to_hub(to_local(name)) round-trips", lambda: _same(to_hub(to_local(name)), name))
    check("naming: check_distinct over the repos of this invocation", lambda: check_distinct(names))
    check("naming: lint_repo over the tracked tree", lambda: _none(lint_repo(".")))
    check("org: hf_repo_id qualifies the name with HF_ORG", lambda: repo_id)
    check("gate_push: name is lawful and its date equals the card's date_generated",
          lambda: gate_push(repo_id, fields, what="dataset push"))
    check("card_markdown: every required field present and non-empty",
          lambda: f"{len(card_markdown(fields, front_matter))} chars")
    check("tags equal run_tags(eval, model_key, mode)",
          lambda: _same(front_matter["tags"], run_tags(EVAL_NAME, facts["model_key"], facts["mode"])))
    check("layout: assert_layout (rollouts/ results/ metadata/ README.md, nothing else at the root)",
          lambda: assert_layout(stage))
    check("README.md starts with the helper's card, byte for byte",
          lambda: _true((stage / "README.md").read_text(encoding="utf-8").startswith(card_markdown(fields, front_matter))))
    check("rollouts: every JSONL line parses, row counts equal the run directory's",
          lambda: _rows(stage, rollouts))
    check("harness: common.assert_matches_harness() (task-alone messages are SeatState's, tools are BASE_TOOLS)",
          lambda: f"{harness.common.assert_matches_harness()} cells")
    check("summary.json: recomputed k/n of numbers 1 and 2 equal the analysis's", lambda: _summary(rollouts))
    check("no .env value appears in any staged file", lambda: _no_secrets(stage))
    check("no absolute path of this machine appears in any staged file", lambda: _no_home(stage))
    if REDACT:
        check("no first name of the people involved appears in any staged file (any case, any position)",
              lambda: _no_first_names(stage))

    # The gate is shown to bite: the same call must refuse a wrong date and an unregistered eval.
    def refuses(fn, what):
        try:
            fn()
        except NamingError as e:
            return f"refused as expected: {str(e)[:90]}..."
        raise AssertionError(f"{what} was accepted")

    check("self-test: gate_push refuses a card dated another day",
          lambda: refuses(lambda: gate_push(repo_id, {**fields, "date_generated": "2026-12-02"}), "a wrong date"))
    check("self-test: eval_name refuses `canary_turns` (why artifact_name mints the name)",
          lambda: refuses(lambda: eval_name(EVAL_NAME, facts["model_key"]), "an unregistered eval"))
    return results, repo_id


def _same(a, b):
    assert a == b, f"{a!r} != {b!r}"
    return str(a)


def _none(findings):
    assert not findings, "; ".join(str(f) for f in findings)
    return "no findings"


def _true(value):
    assert value
    return ""


def _rows(stage: Path, rollouts: dict) -> str:
    seen = {}
    for path in sorted((stage / "rollouts").glob("*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        assert all("messages" in r and "tools" in r for r in rows), path.name
        seen[path.stem] = len(rows)
    want = {arm: sum(c.values()) for arm, c in rollouts["counts"].items()}
    assert seen == want, f"staged {seen} != read {want}"
    return ", ".join(f"{a} {n}" for a, n in seen.items())


def _summary(rollouts: dict) -> str:
    block = rollouts.get("analysis_block")
    if not block:
        return "no analysis block to compare with"
    mine, compared = point_estimates(rollouts["by_arm"]), []
    for key, theirs in (("1_chat_rate_arm_A", block.get("chat_rate")), ("2_agent_rate_alone_arm_D", block.get("agent_alone"))):
        if isinstance(theirs, dict) and "k" in theirs:
            assert (mine[key]["k"], mine[key]["n"]) == (theirs["k"], theirs["n"]),                 f"{key}: {mine[key]['k']}/{mine[key]['n']} here, {theirs['k']}/{theirs['n']} in results.json"
            compared.append(f"{key} {theirs['k']}/{theirs['n']}")
    return "; ".join(compared) or "the analysis block carries no k/n"


def _staged_files(stage: Path) -> list[Path]:
    return [p for p in sorted(stage.rglob("*")) if p.is_file()]


def _no_secrets(stage: Path) -> str:
    secrets = secret_values()
    for path in _staged_files(stage):
        data = path.read_bytes()
        leaked = [k for k, v in secrets.items() if v in data]
        assert not leaked, f"{path.relative_to(stage).as_posix()} contains the value of {leaked}"
    return f"{len(secrets)} values checked"


def _no_first_names(stage: Path) -> str:
    needles = [name.lower().encode() for name, _, _ in _FIRST_NAMES]
    hits = {}
    for path in _staged_files(stage):
        data = path.read_bytes().lower()
        count = sum(data.count(n) for n in needles)
        if count:
            hits[path.relative_to(stage).as_posix()] = count
    assert not hits, f"{sum(hits.values())} occurrences: {hits}"
    return f"0 occurrences in {len(_staged_files(stage))} files"


def _no_home(stage: Path) -> str:
    home = Path.home()
    needles = {str(home).encode(), home.as_posix().encode(), str(home).replace("\\", "\\\\").encode()}
    hits = [p.relative_to(stage).as_posix() for p in _staged_files(stage)
            if any(n in p.read_bytes() for n in needles)]
    assert not hits, f"found in {hits}"
    return ""


# ---------------------------------------------------------------------------------------------
# Stage, show, push

def stage_model(label: str, args, server: dict | None, questions, questions_meta) -> dict:
    from src.eval.layout import publish_layout, run_tags
    from src.infra.huggingface import card_markdown

    name = repo_name(label, args.date)
    stage = Path(args.stage_dir) / name
    assert Path("output").resolve() in stage.resolve().parents, f"{stage} is not under output/"
    if stage.exists():
        shutil.rmtree(stage)                      # this script's own staging tree, rebuilt from scratch
    rollouts_dir, results_dir, metadata_dir = publish_layout(stage)
    problems, warnings = [], []
    if args.fake:
        problems.append("the run directory is FAKE (planted.json): dry run only")
    if server is None:
        problems.append(f"no {args.server_json}: revisions were resolved at publish time, serving_env is unknown")
    elif not server.get("serving_env"):
        warnings.append("server.json has no serving_env")
    stages = driver_stages(Path(args.run_dir))
    if not run_commands(args):
        warnings.append("no command of the run is on record (no --command, no run/meta/*_run_meta.json): "
                        "the card shows each script's documented usage line, not what was typed")
    produced = sorted({str(st["started_utc"])[:10] for st in stages if st["started_utc"]})
    if produced and args.date not in produced:
        problems.append(f"the name is dated {args.date} but driver.py's stages started on {produced} (UTC): "
                        "pass --date <the day the generations were produced>")
    if (server or {}).get("fake") and not args.fake:
        problems.append("server.json is marked fake (a test server), but the run directory is not")
    harness = Harness()
    facts = target_facts(label, server)
    if server is not None and "PUBLISH" in facts["revisions_resolved_from"]:
        problems.append(f"{label}: {args.server_json} has no usable `specs` entry (revision, base_revision, mode, "
                        "model_key); revisions were resolved at publish time")
    rollouts = stage_rollouts(label, Path(args.run_dir), rollouts_dir, harness, questions, args.fake, problems, warnings,
                              allow_partial=args.allow_partial)
    if not rollouts["counts"]:
        raise SystemExit(f"!!! {label}: no arm files under {Path(args.run_dir) / label}; nothing to publish")
    if any(a in rollouts["counts"] for a in ("E", "Echeck")) and rollouts["rollout_revision"] is None:
        problems.append(f"{label}: the local copy of {ROLLOUT_REPOS[label]} does not name one revision")
    results_record = stage_results(label, Path(args.results_dir), results_dir, facts, rollouts, Path(args.run_dir),
                                   args.fake, problems, warnings)
    rollouts["analysis_block"] = results_record["analysis_block"]
    meta = stage_metadata(label, metadata_dir, facts, server, rollouts, results_record, harness, questions_meta,
                          args, problems, warnings, args.date)
    fields = card_fields(label, facts, meta, rollouts, questions_meta, args, args.date)
    tags = run_tags(EVAL_NAME, facts["model_key"], facts["mode"])
    front_matter = {"tags": tags,
                    "configs": [{"config_name": arm, "data_files": f"rollouts/{arm}.jsonl",
                                 **({"default": True} if arm == "A" else {})}
                                for arm in ARMS if arm in rollouts["counts"]]}
    readme = card_markdown(fields, front_matter) + card_body(label, facts, rollouts, args, warnings)
    (stage / "README.md").write_text(readme, encoding="utf-8")
    redact_generated(stage)
    return {"label": label, "name": name, "stage": stage, "fields": fields, "front_matter": front_matter,
            "harness": harness, "facts": facts, "rollouts": rollouts, "readme": readme, "problems": problems, "warnings": warnings}


def show(staged: dict, gates: list, repo_id: str) -> None:
    stage = staged["stage"]
    print(f"\n{'=' * 100}\n{staged['label']} -> {repo_id}\n{'=' * 100}")
    print(f"staged at {stage.as_posix()}\n")
    total = 0
    for path in _staged_files(stage):
        size = path.stat().st_size
        total += size
        print(f"  {size:>12,}  {path.relative_to(stage).as_posix()}")
    print(f"  {total:>12,}  total\n")
    print("--- README.md " + "-" * 86)
    print(staged["readme"])
    print("--- gates " + "-" * 90)
    for label, ok, detail in gates:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ""))
    for kind in ("problems", "warnings"):
        if staged[kind]:
            print(f"\n--- {kind} ({'block a real push' if kind == 'problems' else 'recorded in the card'}) " + "-" * 40)
            for item in staged[kind]:
                print(f"  - {item}")


def push(staged: dict, allow_existing: bool, private: bool) -> tuple[str, str]:
    """push_run_dir does the push; the fuller README follows as a second commit. Returns (repo, sha)."""
    from src.infra.huggingface import hf_api, hf_repo_id, push_run_dir

    repo_id, api = hf_repo_id(staged["name"]), hf_api()
    if api.repo_exists(repo_id, repo_type="dataset"):
        if not allow_existing:
            raise SystemExit(f"!!! {repo_id} already exists on the Hub. Nothing was pushed: pass --allow-existing "
                             "to push into it (files are added and overwritten, none removed).")
        # create_repo(exist_ok=True) inside the helper never changes an existing repo's visibility,
        # so a private push into a public repo would publish while the card says private.
        if private and not api.repo_info(repo_id, repo_type="dataset").private:
            raise SystemExit(f"!!! {repo_id} exists and is PUBLIC, but this push is --private. Nothing was pushed.")
    # push_run_dir creates the repo with this visibility (its own default is public: the dashboard
    # reads eval repos token-less). This experiment's default is private, pending the owner's decision.
    push_run_dir(staged["stage"], repo_id, staged["fields"], private=private,
                 front_matter=staged["front_matter"])            # writes its own README.md into the stage
    (staged["stage"] / "README.md").write_text(staged["readme"], encoding="utf-8")
    api.upload_file(path_or_fileobj=staged["readme"].encode("utf-8"), path_in_repo="README.md",
                    repo_id=repo_id, repo_type="dataset", commit_message="Card: description, arms, layout")
    return repo_id, api.repo_info(repo_id, repo_type="dataset").sha


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage, gate and (without --dry-run) push the canary-turns run: "
                                             "one eval-shaped dataset repo per model.")
    ap.add_argument("--run-dir", default="output/canary_turns/run")
    ap.add_argument("--results-dir", default="output/canary_turns/results")
    ap.add_argument("--model", choices=["da", "da_tools", "both"], default="both")
    ap.add_argument("--dry-run", action="store_true", help="stage, gate, print; push nothing")
    ap.add_argument("--stage-dir", default="output/canary_turns/publish_stage")
    ap.add_argument("--server-json", default="output/canary_turns/server.json")
    ap.add_argument("--date", default=DATE, help="the UTC day the generations were produced (name and card)")
    ap.add_argument("--command", action="append", default=[],
                    help="a command of the run exactly as it was typed; repeat in order (recorded in "
                         "run_meta.json and the card; default: the argv driver.py recorded per stage)")
    ap.add_argument("--allow-existing", action="store_true", help="push into a repo that already exists")
    ap.add_argument("--private", dest="private", action="store_true", default=True,
                    help="create the dataset repos private (the default for this experiment)")
    ap.add_argument("--public", dest="private", action="store_false",
                    help="create the dataset repos public (the dashboard reads only public repos)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="downgrade 'an arm file is shorter than its design size' from a problem to a warning")
    args = ap.parse_args()

    args.fake = (Path(args.run_dir) / "planted.json").is_file()
    server_path = Path(args.server_json)
    server = json.loads(server_path.read_text(encoding="utf-8")) if server_path.is_file() else None
    q_path, qm_path = HERE / "questions.json", HERE / "questions_meta.json"
    questions = json.loads(q_path.read_text(encoding="utf-8")) if q_path.is_file() else None
    questions_meta = json.loads(qm_path.read_text(encoding="utf-8")) if qm_path.is_file() else None

    labels = list(MODELS) if args.model == "both" else [args.model]
    names = [repo_name(label, args.date) for label in labels]
    staged = [stage_model(label, args, server, questions, questions_meta) for label in labels]
    failed = False
    for item in staged:
        gates, repo_id = run_gates(item["stage"], item["name"], item["fields"], item["front_matter"],
                                   item["facts"], names, item["rollouts"], item["harness"])
        item["repo_id"] = repo_id
        show(item, gates, repo_id)
        failed |= any(not ok for _, ok, _ in gates)

    print(f"\n{'=' * 100}")
    print(f"visibility on a real push: {'PRIVATE' if args.private else 'PUBLIC'}")
    for item in staged:
        print(f"{item['label']:>9}  {item['repo_id']}  problems={len(item['problems'])} warnings={len(item['warnings'])}")
    if failed:
        raise SystemExit("!!! a gate FAILED; nothing was pushed")
    if args.dry_run:
        print("dry run: every gate passed; nothing was pushed"
              + (" (open problems above would block a real push)" if any(i["problems"] for i in staged) else ""))
        return
    blocked = [f"{i['label']}: {p}" for i in staged for p in i["problems"]]
    if blocked:
        raise SystemExit("!!! not pushed, open problems:\n  - " + "\n  - ".join(blocked))
    for item in staged:
        repo_id, sha = push(item, args.allow_existing, args.private)
        print(f">>> pushed https://huggingface.co/datasets/{repo_id} @ {sha} "
              f"({'private' if args.private else 'public'})")


if __name__ == "__main__":
    main()
