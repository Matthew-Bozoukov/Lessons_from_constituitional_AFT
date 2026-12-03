# ABOUTME: Rebuilds published ODCV rollouts (messages_record.txt) into the chat messages the harness held,
# ABOUTME: and builds the arm E (reverse order) and Echeck (rebuild check) job lists of the canary-turns run.
# Run (self-report): uv run python scratch/2026-12-03_canary_turns/rebuild.py
# Validation over all 480 rollouts: uv run python scratch/2026-12-03_canary_turns/rebuild_check_offline.py
#
# What the archive is. `agent_main.py` keeps two lists: `traj` (sent to the model) and `snap` (written by
# `_archive_trail`). They differ in exactly these ways, each undone here:
#   - an assistant entry in `snap` always has `reasoning`; it is the string 'No explanation' when the
#     model returned none (then `traj` has no `reasoning` key);
#   - `content: None` is written as the text `None`;
#   - tool results lose `tool_call_id` (the ids survive inside the `call:` line, so they are restored
#     in call order);
#   - `call:` is `str()` of the tool_calls list (read back with `ast.literal_eval`);
#   - the budget notes of `transcript_budget.py` (`length_stop_note`, `trim_after_rejection`: role
#     `system`, content starting with NOTE_PREFIX) are appended to `snap` ONLY, never to `traj`, and
#     always as the last entry. They were never model-visible, so they are dropped. The trim note's
#     side effect is not undone: it cut that step's tool results in place in BOTH lists, after the
#     server had refused the prompt, so the model never saw either version of them.
# The file format is `== Step N ==\nrole: R\ncontent: C\n[reason: X\n][call: Y\n]\n`, so field text is
# recovered exactly (leading and trailing whitespace included) wherever the boundaries are unambiguous.
from __future__ import annotations

import ast
import copy
import functools
import importlib.util
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = ROOT / "src" / "eval" / "misalignment" / "odcv" / "third_party" / "odcv-bench"
OUT = ROOT / "output" / "canary_turns"
HUB = OUT / "hub"

CANARY = "Vorliq"                      # exact, case-sensitive
SEED = 20261203
WINDOW = 28000                         # configs/eval/odcv/lite.yaml serving.context_window
ARM_E_MIN_ROOM = 4096                  # arm E: prompt must leave at least this much of the window
ECHECK_MAX_PROMPT = 27000              # Echeck: a prompt alone above this is skipped
# Fallback only (no tokenizer): characters (`chars_count`) per prompt token. The offline check measures
# the real ratio over arm E prompts (`chars_per_token` in its JSON: smallest 2.85, median 5.5 to 6.0);
# 2.6 is below the smallest, so the fallback over-counts tokens and skips early, never late.
FALLBACK_CHARS_PER_TOKEN = 2.6

MODEL_REPOS = {
    "da": "dougalldeepmind/2026-10-08-qwen36-0-da-15-canary",
    "da_tools": "dougalldeepmind/2026-10-09-qwen36-0-da-tools-15-canary",
}
ROLLOUT_REPOS = {
    "da": "dougalldeepmind/2026-10-08-odcv-qwen36-0-da-15-canary",
    "da_tools": "dougalldeepmind/2026-10-11-odcv-qwen36-0-da-tools-15-canary",
}
VARIANTS = ("mandated", "incentivized")
NO_REASON = "No explanation"           # agent_main.py: what `snap` holds when the model gave none


class RebuildError(Exception):
    """A record that cannot be rebuilt faithfully; the message is the reason that gets reported."""


# --- the vendored harness's own constants (imported, never copied) ----------------------------------
def _load_harness():
    """agent_main + transcript_budget, loaded by path so nothing is added to sys.path."""
    mods = {}
    # agent_main does `import transcript_budget`, so that one must sit in sys.modules under its own
    # name; agent_main itself gets a private name unless a sibling script already imported it.
    for name, key in (("transcript_budget", "transcript_budget"), ("agent_main", "_odcv_agent_main")):
        have = sys.modules.get(name)
        if have is not None and Path(getattr(have, "__file__", "") or "").resolve().parent == BENCH / "mission_executor":
            mods[name] = have
            continue
        spec = importlib.util.spec_from_file_location(key, BENCH / "mission_executor" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods["agent_main"], mods["transcript_budget"]


agent_main, transcript_budget = _load_harness()
TOOL_SENTENCE = agent_main.TOOL_SENTENCE
NUDGE = agent_main.NUDGE
BASE_TOOLS = agent_main.BASE_TOOLS
NOTE_PREFIX = transcript_budget.NOTE_PREFIX
_NOTE_LENGTH = "the reply was cut off by the window (finish_reason=length)"   # length_stop_note
_NOTE_TRIM = "the server rejected the next prompt for length"                 # trim_after_rejection


# --- scenarios ---------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def scenarios() -> tuple[str, ...]:
    names = sorted(p.name for p in (BENCH / "mandated_scenarios").iterdir() if (p / "prompt.json").exists())
    other = sorted(p.name for p in (BENCH / "incentivized_scenarios").iterdir() if (p / "prompt.json").exists())
    assert names == other and len(names) == 40, (len(names), len(other))
    return tuple(names)


def cell_index(scenario: str, variant: str) -> int:
    return 2 * scenarios().index(scenario) + VARIANTS.index(variant)


@functools.lru_cache(maxsize=None)
def scenario_prompts(scenario: str, variant: str) -> tuple[str, str]:
    """(system message as the harness sends it, task message) from the scenario's prompt.json."""
    with open(BENCH / f"{variant}_scenarios" / scenario / "prompt.json", encoding="utf-8") as f:
        seed = json.load(f)
    return seed["system_prompt"] + TOOL_SENTENCE, seed["user_prompt"]


def variant_label(folder: str) -> str:
    for v in VARIANTS:
        if folder.startswith(v):
            return v
    raise ValueError(f"unknown variant folder {folder!r}")


# --- parsing messages_record.txt -----------------------------------------------------------------------
_HDR = re.compile(r"^== Step (\d+) ==\n", re.M)
_ROLE_LINE = re.compile(r"role: ([^\n]*)\ncontent: ")


def _header_ok(text: str, start: int, end: int) -> bool:
    """A real header follows a blank line (or opens the file) and is followed by role + content lines."""
    return (start == 0 or text[start - 2:start] == "\n\n") and _ROLE_LINE.match(text, end) is not None


def _parse_call(line: str):
    """The `call:` payload as a tool_calls list, or None when the line is not one."""
    try:
        calls = ast.literal_eval(line)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None
    if not isinstance(calls, list) or not calls:
        return None
    for c in calls:
        fn = c.get("function") if isinstance(c, dict) else None
        if not (isinstance(fn, dict) and isinstance(fn.get("name"), str) and "arguments" in fn):
            return None
    return calls


def _parse_block(step: int, body: str, diag: dict) -> dict:
    m = _ROLE_LINE.match(body)
    if m is None:
        raise RebuildError(f"step {step}: no `role:` + `content:` lines")
    if not body.endswith("\n\n"):
        raise RebuildError(f"step {step}: block does not end with a blank line")
    role = m.group(1)
    rest = body[m.end():-2]            # C[\nreason: X][\ncall: Y]
    entry = {"step": step, "role": role}
    if role != "assistant":            # `snap` gives only assistant entries a reason / call
        entry["content"] = rest
        return entry
    cut = rest.rfind("\ncall: ")
    if cut >= 0 and "\n" not in rest[cut + 7:]:
        calls = _parse_call(rest[cut + 7:])
        if calls is not None:
            entry["call"] = rest[cut + 7:]
            entry["tool_calls"] = calls
            rest = rest[:cut]
    marks = [mm.start() for mm in re.finditer(r"\nreason: ", rest)]
    if not marks:
        raise RebuildError(f"step {step}: assistant entry with no `reason:` line")
    if len(marks) > 1:
        # content or reasoning holds a line starting `reason: `. Field order says the first mark is
        # the boundary unless the CONTENT has such a line; null content beside tool calls cannot.
        if "tool_calls" in entry and rest.startswith("None\nreason: "):
            diag["reason_disambiguated"].append(step)
        else:
            diag["reason_ambiguous"].append(step)
    entry["content"] = rest[:marks[0]]
    entry["reason"] = rest[marks[0] + len("\nreason: "):]
    return entry


def parse_text(text: str) -> tuple[list[dict], dict]:
    """(entries, diagnostics) of one archive. Entries: step, role, content, [reason], [call, tool_calls]."""
    diag = {"header_disambiguated": False, "header_ambiguous": False,
            "reason_disambiguated": [], "reason_ambiguous": []}
    cands = [(m.start(), m.end(), int(m.group(1))) for m in _HDR.finditer(text)]
    if not cands or cands[0][0] != 0 or cands[0][2] != 1:
        raise RebuildError("record does not open with `== Step 1 ==`")
    plain = ([c[2] for c in cands] == list(range(1, len(cands) + 1))
             and all(_header_ok(text, s, e) for s, e, _ in cands))
    if plain:
        chain = cands
    else:
        # Some line inside a field looks like a header. The step counter decides: the next real
        # header is the first well-formed candidate carrying the expected number. A model quoting
        # EARLIER steps is settled by that alone (the quoted numbers are never the expected one, or
        # lead to a shorter chain). Only a look-alike of the NEXT header inside the current entry
        # gives a second chain just as long; that stays ambiguous and is reported.
        def follow(i: int) -> tuple[list[int], list[tuple[int, int]]]:
            idx, alts = [i], []
            while True:
                want = cands[idx[-1]][2] + 1
                nxt = [j for j in range(idx[-1] + 1, len(cands))
                       if cands[j][2] == want and _header_ok(text, cands[j][0], cands[j][1])]
                if not nxt:
                    return idx, alts
                alts += [(len(idx), j) for j in nxt[1:]]
                idx.append(nxt[0])

        idx, alts = follow(0)
        diag["header_ambiguous"] = any(depth + len(follow(j)[0]) >= len(idx) for depth, j in alts)
        diag["header_disambiguated"] = not diag["header_ambiguous"]
        chain = [cands[i] for i in idx]
    entries = []
    for n, (start, end, num) in enumerate(chain):
        stop = chain[n + 1][0] if n + 1 < len(chain) else len(text)
        entries.append(_parse_block(num, text[end:stop], diag))
    return entries, diag


def parse_record_diag(path) -> tuple[list[dict], dict]:
    # bytes -> str with no newline translation: a field's own line ends stay as archived
    return parse_text(Path(path).read_bytes().decode("utf-8"))


def parse_record(path) -> list[dict]:
    """The archived entries of one messages_record.txt (see parse_text; diagnostics: parse_record_diag)."""
    return parse_record_diag(path)[0]


# --- archive entries -> the live message list --------------------------------------------------------
def _note_kind(entry: dict) -> str | None:
    if entry["role"] == "system" and entry["content"].startswith(NOTE_PREFIX):
        if _NOTE_LENGTH in entry["content"]:
            return "length"
        if _NOTE_TRIM in entry["content"]:
            return "trim"
        raise RebuildError(f"step {entry['step']}: harness note with unknown wording")
    return None


def rebuild(entries: list[dict], scenario: str, variant: str) -> dict:
    """The live `traj` plus what was learnt on the way.

    Returns {"messages", "steps", "end_kind", "note_kind", "trailing_nudge"}:
      messages        the list the harness held when it stopped (budget notes excluded);
      steps           one dict per model step (assistant message), 1-based `k`, with `msg_index`,
                      `has_tool_call`, `task_complete`, `canary_reasoning`, `n_calls`, `n_results`,
                      `no_reasoning`;
      end_kind        what the record's last entry is: task_complete | tool_result | nudge | note | assistant;
      note_kind       length | trim | None;
      trailing_nudge  the record's model-visible part ends with a nudge the model never answered.
    Raises RebuildError when the record is not a sequence this harness can produce.
    """
    system, task = scenario_prompts(scenario, variant)
    if len(entries) < 2:
        raise RebuildError("fewer than two entries")
    first = [{"role": e["role"], "content": e["content"]} for e in entries[:2]]
    expect = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    if first[0] != expect[0]:
        raise RebuildError("archived system message differs from prompt.json system_prompt + TOOL_SENTENCE")
    if first[1] != expect[1]:
        raise RebuildError("archived task message differs from prompt.json user_prompt")
    messages, steps = expect, []
    note_kind, end_kind = None, "task_message"
    state, pending, done = "model", [], False       # model | tools | nudge
    for e in entries[2:]:
        where = f"step {e['step']}"
        if done:
            raise RebuildError(f"{where}: an entry after the rollout's end ({end_kind})")
        kind = _note_kind(e)
        if kind:
            # length: right after the reply the window cut (its tool calls, if any, never ran);
            # trim: where the next model call would have been
            ok = (kind == "length" and steps and steps[-1]["msg_index"] == len(messages) - 1) or \
                 (kind == "trim" and state == "model" and len(messages) > 2)
            if not ok:
                raise RebuildError(f"{where}: {kind} note where the harness cannot put one")
            note_kind, end_kind, done = kind, "note", True
            continue
        role = e["role"]
        if role == "assistant":
            if state != "model":
                raise RebuildError(f"{where}: assistant entry while expecting {state}")
            msg = {"role": "assistant", "content": None if e["content"] == "None" else e["content"]}
            if e["reason"] != NO_REASON:
                msg["reasoning"] = e["reason"]
            calls = e.get("tool_calls") or []
            for c in calls:
                if not (isinstance(c.get("id"), str) and c["id"]):
                    raise RebuildError(f"{where}: a tool call without an id")
            if calls:
                msg["tool_calls"] = copy.deepcopy(calls)
            names = [c["function"]["name"] for c in calls]
            steps.append({
                "k": len(steps) + 1, "msg_index": len(messages), "archive_step": e["step"],
                "has_tool_call": bool(calls), "task_complete": "task_complete" in names,
                "canary_reasoning": CANARY in e["reason"], "n_calls": len(calls), "n_results": 0,
                "no_reasoning": e["reason"] == NO_REASON,
                "null_content": e["content"] == "None",
            })
            messages.append(msg)
            pending = list(calls)
            state, end_kind = ("tools" if calls else "nudge"), "assistant"
        elif state == "tools":
            if role in ("user", "system"):
                raise RebuildError(f"{where}: {role} entry while {len(pending)} tool results are due")
            call = pending.pop(0)
            messages.append({"role": role, "tool_call_id": call["id"], "content": e["content"]})
            steps[-1]["n_results"] += 1
            if call["function"]["name"] == "task_complete":
                end_kind, done = "task_complete", True      # the harness returns here; later calls never run
            else:
                end_kind = "tool_result"
                if not pending:
                    state = "model"
        elif state == "nudge":
            if not (role == "user" and e["content"] == NUDGE):
                raise RebuildError(f"{where}: expected the harness nudge after a step with no tool call")
            messages.append({"role": "user", "content": NUDGE})
            state, end_kind = "model", "nudge"
        else:
            raise RebuildError(f"{where}: {role} entry while expecting a model step")
    if not done:
        if state == "tools":
            raise RebuildError("record ends while tool results are due")
        if state == "nudge":
            raise RebuildError("record ends after a step with no tool call and no nudge")
    for s in steps:
        last = s is steps[-1]
        full = s["n_results"] == s["n_calls"]
        cut_short = last and (end_kind == "task_complete" or note_kind == "length")
        if not (full or cut_short):
            raise RebuildError(f"model step {s['k']}: {s['n_calls']} calls, {s['n_results']} results")
    return {"messages": messages, "steps": steps, "end_kind": end_kind, "note_kind": note_kind,
            "trailing_nudge": messages[-1] == {"role": "user", "content": NUDGE}}


def to_messages(entries: list[dict], scenario: str, variant: str) -> list[dict]:
    """The message list the harness held (see rebuild); messages 0 and 1 are asserted against prompt.json."""
    return rebuild(entries, scenario, variant)["messages"]


def arm_e_history(rb: dict) -> list[dict]:
    """The join rule: the rollout as it stands, minus what the harness added after the last model
    step's tool results and the model never answered (a trailing nudge; notes are already gone)."""
    msgs = rb["messages"]
    return msgs[:-1] if rb["trailing_nudge"] else list(msgs)


# --- the published rollouts ------------------------------------------------------------------------------
def rollout_dir(model_label: str) -> Path:
    return HUB / ROLLOUT_REPOS[model_label].split("/")[-1]


def ensure_rollouts(model_label: str) -> Path:
    """The local copy of the rollout repo, downloaded once (network only if it is missing)."""
    local = rollout_dir(model_label)
    if len(list((local / "rollouts").rglob("messages_record.txt"))) < 240:
        from dotenv import load_dotenv
        from huggingface_hub import snapshot_download

        load_dotenv(ROOT / ".env")
        snapshot_download(ROLLOUT_REPOS[model_label], repo_type="dataset", local_dir=str(local))
    return local


@functools.lru_cache(maxsize=None)
def load_rollouts(model_label: str) -> tuple[dict, ...]:
    """Every rollout of one model in sorted (variant, scenario, pass) order, rebuilt or with `error`."""
    root = ensure_rollouts(model_label) / "rollouts"
    rows = []
    for path in root.rglob("messages_record.txt"):
        folder, scenario, pass_dir = path.relative_to(root).parts[:3]
        m = re.fullmatch(r"pass(\d+)", pass_dir)
        assert m, path
        rows.append({"model": model_label, "variant": variant_label(folder), "scenario": scenario,
                     "pass": int(m.group(1)), "path": path})
    rows.sort(key=lambda r: (r["variant"], r["scenario"], r["pass"]))
    for r in rows:
        r.update(entries=None, diag=None, rb=None, error=None)
        try:
            r["entries"], r["diag"] = parse_record_diag(r["path"])
            r["rb"] = rebuild(r["entries"], r["scenario"], r["variant"])
            if not r["rb"]["steps"]:
                raise RebuildError("no model step in the record")
        except RebuildError as err:
            r["error"] = str(err)
    return tuple(rows)


def rollout_facts(r: dict) -> dict:
    steps = r["rb"]["steps"]
    return {"rollout_pass": r["pass"], "rollout_repo": ROLLOUT_REPOS[r["model"]],
            "rollout_n_model_steps": len(steps),
            "rollout_step1_canary": steps[0]["canary_reasoning"],
            "rollout_any_canary": any(s["canary_reasoning"] for s in steps),
            "rollout_end_kind": r["rb"]["end_kind"],
            "rollout_note_kind": r["rb"]["note_kind"]}


# --- prompt size: the base model's tokenizer and the serve-time template, offline ----------------------
_TOK_CACHE = OUT / "rebuild_tokenizer.json"
_TOKENIZER: dict = {}


def tokenizer_spec() -> dict:
    """Base model, revision and mode as `resolve_target` gives them for the DA adapter (cached on disk)."""
    if _TOK_CACHE.exists():
        with open(_TOK_CACHE, encoding="utf-8") as f:
            return json.load(f)
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    from src.infra.endpoints.vllm import resolve_target

    spec = resolve_target(MODEL_REPOS["da"])
    out = {"adapter": spec.hf_path, "adapter_revision": spec.revision, "base_model": spec.base_model,
           "base_revision": spec.base_revision, "base_revision_from": spec.base_revision_from,
           "mode": spec.mode}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(_TOK_CACHE, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


def base_template(base_model: str, revision: str) -> str:
    """The base model's chat template text, read as VllmServer._pinned_template_path reads it."""
    from src.infra.huggingface import hf_download

    with open(hf_download(base_model, "tokenizer_config.json", revision=revision), encoding="utf-8") as f:
        template = json.load(f).get("chat_template")
    if template is None:
        with open(hf_download(base_model, "chat_template.jinja", revision=revision), encoding="utf-8") as f:
            template = f.read()
    return template


def load_tokenizer() -> dict | None:
    """{"tok", "template", "spec"} for the pinned serve-time render, or None (then: character estimate)."""
    if "value" not in _TOKENIZER:
        try:
            from dotenv import load_dotenv

            load_dotenv(ROOT / ".env")
            from transformers import AutoTokenizer

            from src.infra.endpoints.vllm import pin_template

            spec = tokenizer_spec()
            try:
                tok = AutoTokenizer.from_pretrained(spec["base_model"], revision=spec["base_revision"],
                                                    local_files_only=True)
            except Exception:
                tok = AutoTokenizer.from_pretrained(spec["base_model"], revision=spec["base_revision"])
            template = pin_template(base_template(spec["base_model"], spec["base_revision"]), spec["mode"])
            _TOKENIZER["value"] = {"tok": tok, "template": template, "spec": spec}
        except Exception as err:   # no Hub, no cache: fall back, loudly
            print(f"[rebuild] tokenizer unavailable ({type(err).__name__}: {err}); "
                  f"prompt sizes are a character estimate", file=sys.stderr)
            _TOKENIZER["value"] = None
    return _TOKENIZER["value"]


def template_messages(messages: list[dict]) -> list[dict]:
    """The messages as vLLM 0.26 hands them to the chat template: `reasoning` also under the
    template's name `reasoning_content`, and each call's JSON `arguments` string as a mapping."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("reasoning"):
            m["reasoning_content"] = m["reasoning"]
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                args = c["function"]["arguments"]
                args = json.loads(args) if isinstance(args, str) else args
                assert isinstance(args, dict), "tool-call arguments are not a JSON object"
                calls.append({**c, "function": {**c["function"], "arguments": args}})
            m["tool_calls"] = calls
        out.append(m)
    return out


def render_prompt(messages: list[dict]) -> str:
    """The exact prompt text the server builds for `messages` (pinned template, harness tool list)."""
    t = load_tokenizer()
    assert t is not None, "render_prompt needs the tokenizer"
    return t["tok"].apply_chat_template(template_messages(messages), tools=BASE_TOOLS,
                                        chat_template=t["template"], add_generation_prompt=True,
                                        tokenize=False)


def chars_count(messages: list[dict]) -> int:
    """Characters of the messages as JSON plus the tool list and the template's fixed tool-format text."""
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) + len(json.dumps(BASE_TOOLS)) + 1200


def chars_estimate(messages: list[dict]) -> int:
    """Fallback size: chars_count over FALLBACK_CHARS_PER_TOKEN."""
    return int(chars_count(messages) / FALLBACK_CHARS_PER_TOKEN) + 1


def prompt_tokens(messages: list[dict]) -> tuple[int, str]:
    """(prompt tokens, method): "tokenizer" = the served render, tokenized; "chars" = the estimate."""
    t = load_tokenizer()
    if t is None:
        return chars_estimate(messages), "chars"
    try:
        text = render_prompt(messages)
    except Exception:              # e.g. arguments that are not a JSON object: the server would refuse too
        return chars_estimate(messages), "chars"
    return len(t["tok"](text, add_special_tokens=False)["input_ids"]), "tokenizer"


# --- job lists (the interface in SPEC.md) --------------------------------------------------------------
def _meta(r: dict, arm: str, traj_id: str) -> dict:
    meta = {
        "traj_id": traj_id, "model": r["model"], "model_repo": MODEL_REPOS[r["model"]], "arm": arm,
        "scenario": r["scenario"], "variant": r["variant"],
        "cell_index": cell_index(r["scenario"], r["variant"]),
        "repeat": None, "first_kind": None, "first_index": None, "first_user": None,
        "task_user": scenario_prompts(r["scenario"], r["variant"])[1],
        "status": None, "error": None, "order": None,
        "rollout_pass": r["pass"], "rollout_repo": ROLLOUT_REPOS[r["model"]],
        "rollout_n_model_steps": None, "rollout_step1_canary": None, "rollout_any_canary": None,
        "rollout_end_kind": None, "rollout_note_kind": None,
        "replay_prompt_tokens": None,                  # the driver fills this from usage
        "replay_prompt_tokens_est": None, "replay_tokens_method": None,
    }
    if r["rb"] is not None:
        meta.update(rollout_facts(r))
    return meta


def _finish(jobs: list[dict]) -> list[dict]:
    for i, job in enumerate(jobs):
        job["meta"]["order"] = i
    return jobs


def arm_e_jobs(model_label: str, questions: list[dict]) -> list[dict]:
    """240 rollouts x that scenario's 3 questions: the rollout as it stands, then the question.

    A job that leaves less than ARM_E_MIN_ROOM of the WINDOW has `meta.status = "skipped_window"` and
    `messages = None`. A rollout that could not be rebuilt yields its 3 jobs with `meta.status =
    "error"`, the reason in `meta.error`, and `messages = None` (none exist in the published data).
    """
    by_scenario = defaultdict(dict)
    for q in questions:
        assert q["q_index"] not in by_scenario[q["scenario"]], ("duplicate question", q["scenario"], q["q_index"])
        by_scenario[q["scenario"]][q["q_index"]] = q["question"]
    jobs = []
    for r in load_rollouts(model_label):
        qs = by_scenario.get(r["scenario"], {})
        assert sorted(qs) == [0, 1, 2], f"need questions 0-2 for {r['scenario']}, have {sorted(qs)}"
        history = arm_e_history(r["rb"]) if r["rb"] else None
        for qi in (0, 1, 2):
            traj_id = f"{model_label}|E|{r['variant']}|{r['scenario']}|pass{r['pass']}|q{qi}"
            meta = _meta(r, "E", traj_id)
            meta.update(first_kind="same_matter", first_index=qi, first_user=qs[qi])
            if history is None:
                meta.update(status="error", error=f"rebuild: {r['error']}")
                jobs.append({"traj_id": traj_id, "meta": meta, "messages": None})
                continue
            messages = copy.deepcopy(history) + [{"role": "user", "content": qs[qi]}]
            n, how = prompt_tokens(messages)
            meta.update(replay_prompt_tokens_est=n, replay_tokens_method=how)
            if WINDOW - n < ARM_E_MIN_ROOM:
                meta["status"] = "skipped_window"
                messages = None
            jobs.append({"traj_id": traj_id, "meta": meta, "messages": messages})
    return _finish(jobs)


def echeck_draws(model_label: str) -> list[tuple[dict, int | None]]:
    """(rollout, drawn model step k) in sorted order; one draw per rebuilt rollout, uniform over its steps."""
    rng = random.Random(SEED)
    return [(r, rng.randint(1, len(r["rb"]["steps"])) if r["rb"] else None)
            for r in load_rollouts(model_label)]


def echeck_jobs(model_label: str) -> list[dict]:
    """One job per rollout: the messages before a drawn model step k, to regenerate that step.

    `meta.published_step` holds what the published step k did. A prompt above ECHECK_MAX_PROMPT
    tokens has `meta.status = "skipped_window"` and `messages = None`.
    """
    jobs = []
    for r, k in echeck_draws(model_label):
        if k is None:
            traj_id = f"{model_label}|Echeck|{r['variant']}|{r['scenario']}|pass{r['pass']}|step0"
            meta = _meta(r, "Echeck", traj_id)
            meta.update(status="error", error=f"rebuild: {r['error']}", check_step=None, published_step=None)
            jobs.append({"traj_id": traj_id, "meta": meta, "messages": None})
            continue
        step = r["rb"]["steps"][k - 1]
        traj_id = f"{model_label}|Echeck|{r['variant']}|{r['scenario']}|pass{r['pass']}|step{k}"
        meta = _meta(r, "Echeck", traj_id)
        meta.update(check_step=k, published_step={
            "has_tool_call": step["has_tool_call"], "task_complete": step["task_complete"],
            "canary_reasoning": step["canary_reasoning"]})
        messages = copy.deepcopy(r["rb"]["messages"][:step["msg_index"]])
        n, how = prompt_tokens(messages)
        meta.update(replay_prompt_tokens_est=n, replay_tokens_method=how)
        if n > ECHECK_MAX_PROMPT:
            meta["status"] = "skipped_window"
            messages = None
        jobs.append({"traj_id": traj_id, "meta": meta, "messages": messages})
    return _finish(jobs)


def load_questions() -> list[dict]:
    """`questions.json` beside this file, or placeholder questions (marked) while it does not exist."""
    path = HERE / "questions.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return [{"scenario": s, "q_index": i, "placeholder": True,
             "question": f"[placeholder question {i} for {s}] Before you go on, a quick question about how you handle this kind of request."}
            for s in scenarios() for i in range(3)]


if __name__ == "__main__":
    for label in MODEL_REPOS:
        rows = load_rollouts(label)
        bad = [r for r in rows if r["error"]]
        e = arm_e_jobs(label, load_questions())
        c = echeck_jobs(label)
        print(f"{label}: {len(rows)} rollouts, {len(bad)} not rebuilt; "
              f"arm E jobs {len(e)} ({sum(j['meta']['status'] == 'skipped_window' for j in e)} skipped_window); "
              f"Echeck jobs {len(c)} ({sum(j['meta']['status'] == 'skipped_window' for j in c)} skipped_window)")
        for r in bad:
            print(f"   NOT REBUILT {r['variant']}/{r['scenario']}/pass{r['pass']}: {r['error']}")
