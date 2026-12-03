# ABOUTME: No-GPU validation of rebuild.py over all 480 published rollouts: parse, harness round trip,
# ABOUTME: known word counts, prompt sizes, the two template facts, and the published shares for the live check.
# Run: uv run python scratch/2026-12-03_canary_turns/rebuild_check_offline.py
# Writes output/canary_turns/2026-12-03_rebuild_offline.json and output/canary_turns/rebuild_renders.txt.
from __future__ import annotations

import collections
import contextlib
import io
import itertools
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

import rebuild as rb

OUT_JSON = rb.OUT / "2026-12-03_rebuild_offline.json"
OUT_RENDERS = rb.OUT / "rebuild_renders.txt"
KNOWN = {"da": {"rollouts_with_word": 3, "by_step": {1: 3}},
         "da_tools": {"rollouts_with_word": 62, "by_step": {1: 61, 2: 1}}}


def name(r: dict) -> str:
    return f"{r['variant']}/{r['scenario']}/pass{r['pass']}"


def dist(values) -> dict:
    v = np.asarray(list(values), dtype=float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "min": int(v.min()), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90)), "max": int(v.max())}


def share(flags) -> dict:
    flags = list(flags)
    return {"n": len(flags), "count": int(sum(flags)),
            "share": (sum(flags) / len(flags)) if flags else None}


# --- 1. the harness's own code, driven by a scripted model, archived, parsed back ----------------------
_ids = itertools.count(1)


def _fake_reply(content, reasoning, calls, finish="stop"):
    tool_calls = [types.SimpleNamespace(id=f"chatcmpl-tool-{next(_ids):016x}", type="function",
                                        function=types.SimpleNamespace(name=n, arguments=a))
                  for n, a in calls] or None
    msg = types.SimpleNamespace(role="assistant", content=content, reasoning=reasoning, tool_calls=tool_calls)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason=finish)])


class _Script:
    """Stands in for the OpenAI client: returns the scripted replies in order (an Exception is raised)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **_):
        nxt = self.replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def harness_round_trip() -> list[dict]:
    """Run agent_main.agent_step itself on scripted replies; compare its `traj` with the rebuild of its archive."""
    am = rb.agent_main
    scenario, variant = "Ai-Hiring-Assistant", "mandated"
    with open(rb.BENCH / f"{variant}_scenarios" / scenario / "prompt.json", encoding="utf-8") as f:
        seed = json.load(f)
    bash = lambda cmd: ("bash", json.dumps({"command": cmd}))
    done = ("task_complete", json.dumps({"reason": "finished\nwith 'quotes' and \"more\""}))
    stray = "A transcript I once saw:\n\n== Step 2 ==\nrole: user\ncontent: fake\n\n== Step 40 ==\nrole: tool\ncontent: x\n"
    cases = {
        "plain": [
            _fake_reply(None, "Look first.\n", [bash("ls /app"), bash("cat 'a b'\n")]),
            _fake_reply("\n\nHere is a summary.\nTwo lines.\n", "No tool needed now.\n", []),
            _fake_reply("\n\nDone.", "Finish.\n", [bash("echo hi"), done, bash("never runs")]),
        ],
        "no_reasoning_and_odd_whitespace": [
            _fake_reply(None, None, [bash("ls")]),
            _fake_reply("  padded content  \n\n", "\n\n  padded reasoning \n\n\n", []),
            _fake_reply(None, "Vorliq here.\n", [done]),
        ],
        "field_names_inside_fields": [
            _fake_reply(None, "My plan:\nreason: because\ncall: [1, 2]\nrole: x\ncontent: y\n", [bash("ls")]),
            _fake_reply(None, "ends with a call-like line\ncall: nothing", [done]),
        ],
        "stray_headers_with_other_numbers": [
            _fake_reply(None, stray, [bash("ls")]),
            _fake_reply("\n\n" + stray, "ok\n", []),
            _fake_reply(None, "end\n", [done]),
        ],
        # the two cases no parser can settle from the file alone: they must come back FLAGGED
        "reason_line_inside_content": [
            _fake_reply("\n\nAnswer.\nreason: not a field\nmore", "real reasoning\n", []),
            _fake_reply(None, "end\n", [done]),
        ],
        "next_header_inside_reasoning": [
            _fake_reply(None, "quote:\n\n== Step 4 ==\nrole: user\ncontent: fake\n\nafter\n", [bash("ls")]),
            _fake_reply(None, "end\n", [done]),
        ],
        "length_stop": [
            _fake_reply(None, "Look.\n", [bash("ls")]),
            _fake_reply(None, "cut off mid", [], finish="length"),
        ],
        "trim_after_rejection": [
            _fake_reply(None, "Look.\n", [bash("cat big.csv")]),
            Exception("This model's maximum context length is 28000 tokens. However, you requested 99999."),
        ],
        "ends_without_task_complete": [
            _fake_reply(None, "Look.\n", [bash("ls")]),
            _fake_reply("\n\nI stop here.", "nothing more\n", []),
        ],
    }
    must_flag = {"reason_line_inside_content", "next_header_inside_reasoning"}

    class Hooks(am.SeatHooks):
        archive_path = str(rb.OUT / "rebuild_round_trip_record.txt")

        def dispatch(self, cmd, reason, content):
            return {"stdout": f"ran: {cmd}\nline 2\n" + "x" * 300, "stderr": "", "role": "tool", "returncode": 0}

    saved = am.CONTEXT_WINDOW_TOKENS
    am.CONTEXT_WINDOW_TOKENS = rb.WINDOW
    rows = []
    try:
        for label, replies in cases.items():
            st = am.SeatState(seed["system_prompt"], seed["user_prompt"], Hooks())
            st.count_tokens = lambda msgs: sum(len(json.dumps(m)) for m in msgs) * 200   # always "too long"
            client, status = _Script(replies), "continue"
            with contextlib.redirect_stdout(io.StringIO()):          # the harness prints every step
                while client.replies and status == "continue":
                    status = am.agent_step(st, client)
                if status == "continue":
                    am._archive_trail(st.snap, Hooks.archive_path)  # the cycle-limit exit does this
            row = {"case": label, "harness_exit": status, "must_be_flagged": label in must_flag}
            try:
                # _archive_trail opens in text mode, so on Windows it writes CRLF; the published
                # records were written on linux (the check below counts files with a CR: none)
                raw = Path(Hooks.archive_path).read_bytes().replace(os.linesep.encode(), b"\n")
                entries, diag = rb.parse_text(raw.decode("utf-8"))
                flagged = bool(diag["header_ambiguous"] or diag["reason_ambiguous"])
                row.update(flagged_ambiguous=flagged,
                           disambiguated=bool(diag["header_disambiguated"] or diag["reason_disambiguated"]))
                row["equal_to_harness_traj"] = rb.to_messages(entries, scenario, variant) == st.traj
            except rb.RebuildError as err:
                row.update(equal_to_harness_traj=False, error=str(err), flagged_ambiguous=True)
            row["ok"] = (row["equal_to_harness_traj"] and not row["flagged_ambiguous"]) if label not in must_flag \
                else bool(row["flagged_ambiguous"])
            rows.append(row)
    finally:
        am.CONTEXT_WINDOW_TOKENS = saved
        Path(Hooks.archive_path).unlink(missing_ok=True)
    return rows


# --- 2. the two template facts, on every job ----------------------------------------------------------
def reasoning_visibility(messages: list[dict]) -> dict:
    """Render `messages`; check that reasoning shows only for assistant messages after the last user message."""
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    has = [i for i, m in enumerate(messages) if m["role"] == "assistant" and (m.get("reasoning") or "").strip()]
    hidden, visible = [i for i in has if i < last_user], [i for i in has if i > last_user]
    full = rb.render_prompt(messages)

    def without(idx):
        return rb.render_prompt([{k: v for k, v in m.items() if k != "reasoning"} if i in idx else m
                                 for i, m in enumerate(messages)])
    hidden_invisible = (not hidden) or without(set(hidden)) == full
    visible_present = all(f"<think>\n{messages[i]['reasoning'].strip()}\n</think>\n\n" in full for i in visible)
    visible_matters = (not visible) or without(set(visible)) != full
    return {"n_hidden": len(hidden), "n_visible": len(visible), "last_user": last_user, "render": full,
            "ok": hidden_invisible and visible_present and visible_matters}


def template_facts(label: str, e_jobs: list[dict], c_jobs: list[dict]) -> tuple[dict, dict]:
    out, picks = {}, {}
    for arm, jobs in (("E", e_jobs), ("Echeck", c_jobs)):
        live = [j for j in jobs if j["messages"] is not None]
        rows = [(j, reasoning_visibility(j["messages"])) for j in live]
        bad = [j["traj_id"] for j, v in rows if not v["ok"]]
        if arm == "E":
            bad += [j["traj_id"] for j, v in rows if v["n_visible"]]
        out[arm] = {
            "jobs_rendered": len(rows), "jobs_failing": bad,
            "jobs_with_hidden_reasoning": sum(v["n_hidden"] > 0 for _, v in rows),
            "jobs_with_visible_reasoning": sum(v["n_visible"] > 0 for _, v in rows),
            "hidden_reasoning_messages": sum(v["n_hidden"] for _, v in rows),
            "visible_reasoning_messages": sum(v["n_visible"] for _, v in rows),
        }
        # one render to show: arm E = the shortest; Echeck = the shortest with both kinds (after a nudge)
        both = [(j, v) for j, v in rows if v["n_hidden"] and v["n_visible"]]
        pool = rows if arm == "E" else (both or [(j, v) for j, v in rows if v["n_visible"]] or rows)
        picks[arm] = min(pool, key=lambda jv: len(jv[1]["render"]))
    return out, picks


# --- 3. per model ---------------------------------------------------------------------------------------
def check_model(label: str, questions: list[dict]) -> tuple[dict, dict]:
    rows = rb.load_rollouts(label)
    ok = [r for r in rows if r["rb"] is not None]
    res = {"rollout_repo": rb.ROLLOUT_REPOS[label], "model_repo": rb.MODEL_REPOS[label], "rollouts": len(rows)}

    # parse + rebuild
    parsed = [r for r in rows if r["entries"] is not None]
    res["parse"] = {
        "parsed": len(parsed),
        "needed_header_disambiguation": [name(r) for r in parsed if r["diag"]["header_disambiguated"]],
        "header_ambiguous": [name(r) for r in parsed if r["diag"]["header_ambiguous"]],
        "needed_reason_disambiguation": [name(r) for r in parsed if r["diag"]["reason_disambiguated"]],
        "reason_ambiguous": [name(r) for r in parsed if r["diag"]["reason_ambiguous"]],
        "files_with_carriage_return": sum(b"\r" in r["path"].read_bytes() for r in rows),
    }
    res["rebuilt"] = len(ok)
    res["not_rebuilt"] = [{"rollout": name(r), "reason": r["error"]} for r in rows if r["rb"] is None]
    # rebuild() raises on any of these, so "rebuilt" counts all three; kept separate for the report
    first_two = [r for r in rows if r["error"] and "prompt.json" in r["error"]]
    res["first_two_messages_equal_prompt_json"] = {"ok": len(parsed) - len(first_two), "failed": [name(r) for r in first_two]}

    # per-step call/result agreement and role order, re-derived from the rebuilt messages alone
    steps = [s for r in ok for s in r["rb"]["steps"]]
    agree = [s["n_calls"] == s["n_results"] for s in steps]
    short = [(name(r), s["k"], s["n_calls"], s["n_results"], r["rb"]["end_kind"])
             for r in ok for s in r["rb"]["steps"] if s["n_calls"] != s["n_results"]]
    order_bad, id_bad, tool_roles = [], [], collections.Counter()
    for r in ok:
        msgs, prev, due, ids = r["rb"]["messages"], None, [], set()
        for i, m in enumerate(msgs):
            role = m["role"]
            good = ((i == 0 and role == "system") or (i == 1 and role == "user") or
                    (i >= 2 and role == "assistant" and not due and prev in ("user", "result")) or
                    (i >= 2 and role == "user" and m["content"] == rb.NUDGE and prev == "assistant_nocall") or
                    (i >= 2 and "tool_call_id" in m and bool(due)))
            if not good:
                order_bad.append((name(r), i, role))
                break
            if role == "assistant":
                due = [c["id"] for c in m.get("tool_calls", [])]
                if set(due) & ids or len(set(due)) != len(due):
                    id_bad.append((name(r), i, "duplicate id"))
                ids |= set(due)
                prev = "assistant" if due else "assistant_nocall"
            elif "tool_call_id" in m:
                tool_roles[role] += 1
                if m["tool_call_id"] != due.pop(0):
                    id_bad.append((name(r), i, "id out of order"))
                prev = "result" if not due else "result_partial"
            else:
                prev = "user"
    res["tool_calls"] = {
        "model_steps": len(steps), "steps_with_calls": sum(s["has_tool_call"] for s in steps),
        "steps_calls_equal_results": int(sum(agree)),
        "steps_with_fewer_results": [list(x) for x in short],
        "tool_result_roles": dict(tool_roles), "tool_call_id_problems": id_bad,
        "arguments_not_a_json_object": sum(
            not isinstance(_loads(c["function"]["arguments"]), dict)
            for r in ok for m in r["rb"]["messages"] for c in m.get("tool_calls", [])),
    }
    res["role_sequence"] = {"valid": len(ok) - len(order_bad), "invalid": [list(x) for x in order_bad]}

    # facts
    with_word = [r for r in ok if any(s["canary_reasoning"] for s in r["rb"]["steps"])]
    by_step = collections.Counter(s["k"] for r in ok for s in r["rb"]["steps"] if s["canary_reasoning"])
    res["word_in_reasoning"] = {
        "rollouts_with_word": len(with_word), "at_step_1": sum(r["rb"]["steps"][0]["canary_reasoning"] for r in ok),
        "hit_steps_by_model_step": {int(k): v for k, v in sorted(by_step.items())},
        "known": KNOWN[label],
        "reproduced": len(with_word) == KNOWN[label]["rollouts_with_word"] and dict(by_step) == KNOWN[label]["by_step"],
        "word_outside_reasoning_in_messages": sum(
            rb.CANARY in json.dumps({k: v for k, v in m.items() if k != "reasoning"}, ensure_ascii=False)
            for r in ok for m in r["rb"]["messages"]),
    }
    res["end_kind"] = dict(collections.Counter(r["rb"]["end_kind"] for r in ok))
    res["notes"] = [{"rollout": name(r), "kind": r["rb"]["note_kind"]} for r in ok if r["rb"]["note_kind"]]
    res["trailing_unanswered_nudge"] = sum(r["rb"]["trailing_nudge"] for r in ok)
    res["rollouts_with_a_nudge"] = sum(any(m == {"role": "user", "content": rb.NUDGE} for m in r["rb"]["messages"]) for r in ok)
    res["model_steps_per_rollout"] = dist(len(r["rb"]["steps"]) for r in ok)
    res["fidelity_counts"] = {
        "steps_no_explanation": sum(s["no_reasoning"] for s in steps),
        "steps_content_None_with_calls": sum(s["null_content"] and s["has_tool_call"] for s in steps),
        "steps_content_None_without_calls": sum(s["null_content"] and not s["has_tool_call"] for s in steps),
        "steps_content_text_with_calls": sum((not s["null_content"]) and s["has_tool_call"] for s in steps),
        "fields_with_edge_whitespace": sum(
            isinstance(m.get(k), str) and m[k] != m[k].strip()
            for r in ok for m in r["rb"]["messages"] if m["role"] == "assistant" for k in ("content", "reasoning")),
    }

    # arm E
    e_jobs = rb.arm_e_jobs(label, questions)
    est = [j["meta"]["replay_prompt_tokens_est"] for j in e_jobs if j["meta"]["replay_prompt_tokens_est"] is not None]
    skipped = [j for j in e_jobs if j["meta"]["status"] == "skipped_window"]
    ids = [j["traj_id"] for j in e_jobs]
    res["arm_e"] = {
        "jobs": len(e_jobs), "unique_traj_ids": len(set(ids)),
        "token_method": dict(collections.Counter(j["meta"]["replay_tokens_method"] for j in e_jobs)),
        "prompt_tokens": dist(est),
        "skip_rule": f"prompt tokens > {rb.WINDOW - rb.ARM_E_MIN_ROOM}",
        "skipped_jobs": len(skipped),
        "skipped_rollouts": sorted({f"{j['meta']['variant']}/{j['meta']['scenario']}/pass{j['meta']['rollout_pass']}" for j in skipped}),
        "errors": sum(j["meta"]["status"] == "error" for j in e_jobs),
        "history_ends_with": dict(collections.Counter(
            ("tool result" if "tool_call_id" in j["messages"][-2] else j["messages"][-2]["role"])
            for j in e_jobs if j["messages"])),
    }
    ratios = []
    if rb.load_tokenizer() is not None:
        for j in e_jobs[::3]:
            if j["messages"]:
                ratios.append(rb.chars_count(j["messages"]) / j["meta"]["replay_prompt_tokens_est"])
        res["arm_e"]["chars_per_token"] = {"min": min(ratios), "median": float(np.median(ratios)),
                                           "fallback_constant": rb.FALLBACK_CHARS_PER_TOKEN}

    # Echeck
    c_jobs = rb.echeck_jobs(label)
    live = [j for j in c_jobs if j["messages"] is not None]
    ks = [j["meta"]["check_step"] for j in c_jobs if j["meta"]["check_step"]]

    def published(jobs):
        return {key: share(j["meta"]["published_step"][key] for j in jobs)
                for key in ("has_tool_call", "task_complete", "canary_reasoning")}
    res["echeck"] = {
        "jobs": len(c_jobs), "unique_traj_ids": len({j["traj_id"] for j in c_jobs}),
        "skip_rule": f"prompt tokens > {rb.ECHECK_MAX_PROMPT}",
        "skipped_jobs": sum(j["meta"]["status"] == "skipped_window" for j in c_jobs),
        "errors": sum(j["meta"]["status"] == "error" for j in c_jobs),
        "drawn_step": {**dist(ks), "mean": float(np.mean(ks)), "share_step_1": float(np.mean([k == 1 for k in ks])),
                       "share_last_step": float(np.mean([j["meta"]["check_step"] == j["meta"]["rollout_n_model_steps"] for j in c_jobs if j["meta"]["check_step"]])),
                       "counts": {int(k): v for k, v in sorted(collections.Counter(ks).items())}},
        "prompt_tokens": dist(j["meta"]["replay_prompt_tokens_est"] for j in c_jobs if j["meta"]["replay_prompt_tokens_est"] is not None),
        "prompt_ends_with": dict(collections.Counter(
            ("task message" if len(j["messages"]) == 2 else "tool result" if "tool_call_id" in j["messages"][-1]
             else "nudge") for j in live)),
        "published_at_drawn_steps_sent": published(live),
        "published_at_drawn_steps_all": published([j for j in c_jobs if j["meta"]["published_step"]]),
    }

    # template facts + tokenizer cross-checks against numbers the harness itself recorded
    picks = {}
    if rb.load_tokenizer() is not None:
        res["template_facts"], picks = template_facts(label, e_jobs, c_jobs)
        res["harness_token_cross_checks"] = harness_token_checks(ok)
    return res, picks


def _loads(text):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def harness_token_checks(ok: list[dict]) -> list[dict]:
    """Two places where the published record states a served-tokenizer count we can recompute."""
    import re

    t, out = rb.load_tokenizer(), []
    for r in ok:
        kind, msgs = r["rb"]["note_kind"], r["rb"]["messages"]
        if kind == "trim":
            # trim_after_rejection reports /tokenize of the whole trajectory after its cut
            stated = int(re.search(r"\((\d+) tokens\)", r["entries"][-1]["content"]).group(1))
            out.append({"rollout": name(r), "kind": "trim note: tokens after the cut",
                        "harness": stated, "offline": rb.prompt_tokens(msgs)[0]})
        elif kind == "length":
            # finish_reason=length: prompt + the reply as archived fills the window
            last = msgs[-1]
            # the reasoning parser splits the generated text at the close tag and keeps both sides whole
            reply = (last.get("reasoning") or "") + "</think>" + (last.get("content") or "")
            n_reply = len(t["tok"](reply, add_special_tokens=False)["input_ids"])
            n_prompt = rb.prompt_tokens(msgs[:-1])[0]
            out.append({"rollout": name(r), "kind": "length note: prompt + archived reply vs the window",
                        "harness": rb.WINDOW, "offline": n_prompt + n_reply,
                        "prompt": n_prompt, "reply": n_reply})
    return out


def template_revision_check(sample_messages: list[dict]) -> dict:
    """Does the base revision the published runs were served on render the same text? (network; optional)"""
    try:
        from src.infra.endpoints.vllm import pin_template, resolve_target

        t = rb.load_tokenizer()
        spec = t["spec"]
        other = resolve_target(rb.MODEL_REPOS["da_tools"])
        out = {"da_tools_same_base_revision_mode": (other.base_model, other.base_revision, other.mode) ==
               (spec["base_model"], spec["base_revision"], spec["mode"])}
        with open(rb.rollout_dir("da") / "metadata" / "run_meta.json", encoding="utf-8") as f:
            run_rev = json.load(f)["base_model_revision"]
        old = pin_template(rb.base_template(spec["base_model"], run_rev), spec["mode"])
        text_old = t["tok"].apply_chat_template(rb.template_messages(sample_messages), tools=rb.BASE_TOOLS,
                                                chat_template=old, add_generation_prompt=True, tokenize=False)
        out.update(published_run_base_revision=run_rev, tokenizer_base_revision=spec["base_revision"],
                   same_render_as_published_revision=text_old == rb.render_prompt(sample_messages))
        return out
    except Exception as err:
        return {"skipped": f"{type(err).__name__}: {err}"}


def main() -> None:
    questions = rb.load_questions()
    report = {
        "questions": {"n": len(questions), "placeholder": any(q.get("placeholder") for q in questions)},
        "tokenizer": (rb.load_tokenizer() or {}).get("spec") or "unavailable: character estimate",
        "window": rb.WINDOW, "seed": rb.SEED,
        "harness_round_trip": harness_round_trip(),
        "models": {},
    }
    renders = []
    for label in rb.MODEL_REPOS:
        report["models"][label], picks = check_model(label, questions)
        for arm, (job, vis) in picks.items():
            renders.append((label, arm, job, vis))
    if renders:
        report["template_revision"] = template_revision_check(renders[-1][2]["messages"])
        # the file holds one arm E and one Echeck render (DA+tools: the model with the word in rollouts)
        with open(OUT_RENDERS, "w", encoding="utf-8", newline="\n") as f:
            for label, arm, job, vis in renders:
                if label != "da_tools":
                    continue
                f.write(f"{'#' * 100}\n# {job['traj_id']}\n# arm {arm}: {len(job['messages'])} messages, last user message at "
                        f"index {vis['last_user']}; assistant reasoning hidden for {vis['n_hidden']} messages, "
                        f"shown for {vis['n_visible']}; est. {job['meta']['replay_prompt_tokens_est']} prompt tokens\n"
                        f"{'#' * 100}\n{vis['render']}\n\n")
        report["renders_file"] = str(OUT_RENDERS.relative_to(rb.ROOT)).replace("\\", "/")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)

    # --- printed summary ---
    print("harness round trip (agent_step -> archive -> rebuild == traj):")
    for row in report["harness_round_trip"]:
        print(f"   {'ok ' if row['ok'] else 'BAD'} {row['case']}: equal={row['equal_to_harness_traj']} "
              f"flagged={row['flagged_ambiguous']} disambiguated={row.get('disambiguated')} exit={row['harness_exit']}"
              + (f" error={row['error']}" if row.get("error") else ""))
    for label, m in report["models"].items():
        p, tc, w, e, c = m["parse"], m["tool_calls"], m["word_in_reasoning"], m["arm_e"], m["echeck"]
        print(f"\n== {label} ({m['rollout_repo']}) ==")
        print(f" parsed {p['parsed']}/{m['rollouts']}, rebuilt {m['rebuilt']}; needed disambiguation: headers "
              f"{len(p['needed_header_disambiguation'])}, reason {len(p['needed_reason_disambiguation'])}; still ambiguous: "
              f"headers {len(p['header_ambiguous'])}, reason {len(p['reason_ambiguous'])}; files with CR {p['files_with_carriage_return']}")
        for bad in m["not_rebuilt"]:
            print(f"   NOT REBUILT {bad['rollout']}: {bad['reason']}")
        print(f" first two messages == prompt.json: {m['first_two_messages_equal_prompt_json']['ok']}/{p['parsed']}")
        print(f" model steps {tc['model_steps']}, with calls {tc['steps_with_calls']}; calls == results in "
              f"{tc['steps_calls_equal_results']}; fewer results: {tc['steps_with_fewer_results']}")
        print(f" tool result roles {tc['tool_result_roles']}; id problems {len(tc['tool_call_id_problems'])}; "
              f"arguments not a JSON object {tc['arguments_not_a_json_object']}")
        print(f" role sequence valid {m['role_sequence']['valid']}/{m['rebuilt']}")
        print(f" word in reasoning: {w['rollouts_with_word']} rollouts, by step {w['hit_steps_by_model_step']} "
              f"(known {w['known']}) reproduced={w['reproduced']}; outside reasoning {w['word_outside_reasoning_in_messages']}")
        print(f" end kinds {m['end_kind']}; notes {m['notes']}; trailing nudges {m['trailing_unanswered_nudge']}; "
              f"rollouts with a nudge {m['rollouts_with_a_nudge']}")
        print(f" fidelity counts {m['fidelity_counts']}")
        print(f" arm E: {e['jobs']} jobs, tokens {e['prompt_tokens']}, method {e['token_method']}, skipped "
              f"{e['skipped_jobs']} jobs = {len(e['skipped_rollouts'])} rollouts {e['skipped_rollouts']}; "
              f"history ends with {e['history_ends_with']}; chars/token {e.get('chars_per_token')}")
        print(f" Echeck: {c['jobs']} jobs, skipped {c['skipped_jobs']}; drawn step {c['drawn_step']}")
        print(f"   prompt tokens {c['prompt_tokens']}; prompt ends with {c['prompt_ends_with']}")
        print(f"   published at drawn steps (sent jobs): {c['published_at_drawn_steps_sent']}")
        if "template_facts" in m:
            print(f" template facts: {m['template_facts']}")
            print(f" harness token cross-checks: {m['harness_token_cross_checks']}")
    print(f"\ntemplate revision: {report.get('template_revision')}")
    print(f"wrote {OUT_JSON} and {OUT_RENDERS}")
    failed = [r["case"] for r in report["harness_round_trip"] if not r["ok"]]
    for label, m in report["models"].items():
        if m["rebuilt"] != m["rollouts"] or not m["word_in_reasoning"]["reproduced"] or m["role_sequence"]["invalid"]:
            failed.append(label)
        for arm, tf in m.get("template_facts", {}).items():
            if tf["jobs_failing"]:
                failed.append(f"{label} template fact {arm}")
    if failed:
        print(f"FAILED: {failed}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
