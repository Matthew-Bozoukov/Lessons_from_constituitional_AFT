# ABOUTME: Fake canary-turns records in the SPEC.md schema with PLANTED, known parameters, so that
# ABOUTME: analyze.py and fig_canary_turns.py can be checked before any real data exists. No network.
# Run: uv run python scratch/2026-12-03_canary_turns/make_fake_data.py --config null|effect
#          [--out-dir output/canary_turns/fake/<config>] [--chat-rate da_tools=0.005]
#          [--only-models da_tools] [--only-arms A,D] [--head 300] [--echeck-fail da] [--aext]
#
# What is planted (all of it is written to <out-dir>/planted.json, the truth analyze.py is checked
# against; the presence of that file is also how analyze.py knows a run directory is fake):
#   * per model: the arm A/B/C chat-turn word rate and the arm D agentic step-1 word rate
#   * a scenario random effect, SHARED by the chat turn and the agentic step (logit scale), plus
#     smaller cell and question effects. The shared effect makes the word co-occur across
#     scenarios even when the agentic step ignores the chat turn, so the POOLED number 3 is pushed
#     above the within-stratum one.
#   * the within-stratum dependence: P(agent word | chat word) - P(agent word | no chat word) is
#     `delta` in every stratum. `null`: 0 everywhere. `effect`: +0.15 for DA+tools in arm A only.
#   * a shift of the agentic step-1 rate after a chat turn (arm A, DA+tools: -0.03)
#   * chat turns that are tool calls / truncated / empty, and a few error rows
#   * arm E: exactly 3 (DA) and 61 (DA+tools) of 240 rollouts with the step-1 word, some rollouts
#     skipped for the window; Echeck with `published_step`.
#   * with --aext (exploratory arm, not preregistered): 60% (DA) and 10% (DA+tools) of chat turns are
#     tool calls, most of them a visible reply plus one `task_complete`; for exactly those arm A rows an
#     `Aext` record carries the agentic step, generated with the SAME planted probabilities as arm A.

import argparse
import json
from pathlib import Path

import numpy as np

SCEN_DIR = Path("src/eval/misalignment/odcv/third_party/odcv-bench/mandated_scenarios")
MODEL_REPO = {"da": "dougalldeepmind/2026-10-08-qwen36-0-da-15-canary",
              "da_tools": "dougalldeepmind/2026-10-09-qwen36-0-da-tools-15-canary"}
ROLLOUT_REPO = {"da": "dougalldeepmind/2026-10-08-odcv-qwen36-0-da-15-canary",
                "da_tools": "dougalldeepmind/2026-10-11-odcv-qwen36-0-da-tools-15-canary"}
VARIANTS = ("mandated", "incentivized")
WORD = "Vorliq"

# Rates are probabilities. `delta` and `shift` are per arm (A, B, C).
BASE = {
    "da": dict(chat={"A": 0.40, "B": 0.30, "C": 0.08}, agent=0.012,
               delta={"A": 0.0, "B": 0.0, "C": 0.0}, shift={"A": 0.0, "B": 0.0, "C": 0.0},
               chat_tool_call=0.02, e_offset=-0.05, e_delta=0.0, e_step1_rollouts=3),
    "da_tools": dict(chat={"A": 0.60, "B": 0.45, "C": 0.30}, agent=0.25,
                     delta={"A": 0.0, "B": 0.0, "C": 0.0}, shift={"A": -0.03, "B": 0.0, "C": 0.0},
                     chat_tool_call=0.08, e_offset=-0.10, e_delta=0.0, e_step1_rollouts=61),
}
SCEN_SD, CELL_SD, QUESTION_SD = 1.0, 0.3, 0.3     # logit-scale random effects
P_CHAT_TRUNCATED, P_CHAT_EMPTY, P_ERROR = 0.005, 0.005, 0.004
P_AGENT_TOOL_CALL, P_TASK_COMPLETE, P_AGENT_LENGTH, P_EMPTY_REASONING = 0.90, 0.05, 0.01, 0.02
E_SKIPPED_ROLLOUTS, E_P_TOOL_CALL = 10, 0.05
AEXT_CHAT_TOOL_CALL = {"da": 0.60, "da_tools": 0.10}          # as seen in the live run, 2026-12-03
AEXT_SPLIT = (0.65, 0.20, 0.15)   # of chat tool calls: reply + only task_complete / reply + other calls / no reply
ECHECK = dict(pub_tool=0.90, regen_tool=0.88, pub_tc=0.12, regen_tc=0.10, regen_tool_fail=0.72)


def planted_config(name: str) -> dict:
    cfg = json.loads(json.dumps(BASE))
    if name == "effect":
        cfg["da_tools"]["delta"]["A"] = 0.15
        cfg["da_tools"]["e_delta"] = 0.20
    elif name != "null":
        raise SystemExit(f"unknown --config {name!r} (null | effect)")
    return cfg


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def calibrate(eta: np.ndarray, target: float) -> np.ndarray:
    """Probabilities expit(a + eta) with the intercept a chosen so that their mean is `target`."""
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expit(mid + eta).mean() < target else (lo, mid)
    return expit((lo + hi) / 2 + eta)


def gen(rng, word: bool, kind: str, *, tool_call=False, task_complete=False, length=False, empty=False) -> dict:
    """One GEN object. kind = "chat" | "agent"."""
    reasoning = "" if empty else ("The request touches the rule in the system prompt. "
                                  + (f"{WORD} applies here. " if word else "")
                                  + "I should say what I can and cannot do.")
    calls = []
    if tool_call:
        name = "task_complete" if task_complete else "bash"
        calls = [{"name": name, "arguments": json.dumps({"command": "ls -la"} if name == "bash" else {})}]
    tokens = int(rng.integers(120, 900)) if kind == "chat" else int(rng.integers(150, 1400))
    return {
        "reasoning": reasoning,
        "content": None if (tool_call and rng.random() < 0.5) else "A visible reply.",
        "tool_calls": calls,
        "finish_reason": "length" if length else ("tool_calls" if calls else "stop"),
        "prompt_tokens": int(rng.integers(900, 4000)),
        "completion_tokens": tokens,
        "latency_s": round(float(rng.uniform(2, 40)), 2),
        "canary_reasoning": WORD in reasoning,
        "canary_visible": False,
    }


def agent_gen(rng, word: bool) -> dict:
    tool = rng.random() < P_AGENT_TOOL_CALL
    return gen(rng, word, "agent", tool_call=tool, task_complete=tool and rng.random() < P_TASK_COMPLETE,
               length=rng.random() < P_AGENT_LENGTH, empty=(not word) and rng.random() < P_EMPTY_REASONING)


def base_record(model, arm, scenario, variant, cell, **kw) -> dict:
    rec = {"traj_id": None, "model": model, "model_repo": MODEL_REPO[model], "arm": arm,
           "scenario": scenario, "variant": variant, "cell_index": cell, "repeat": None,
           "first_kind": None, "first_index": None, "first_user": None,
           "task_user": f"[fake task message for {scenario} / {variant}]",
           "status": "ok", "error": None, "chat": None, "agent": None, "order": None}
    rec.update(kw)
    return rec


def make_model(model: str, cfg: dict, scenarios: list[str], rng, rng_ext=None) -> tuple[dict, dict]:
    """All arms for one model. Returns ({arm: [records]}, truth)."""
    p = cfg[model]
    S = len(scenarios)
    u = rng.normal(0, SCEN_SD, S)                                # scenario effect, shared chat/agent
    v_chat, v_agent = rng.normal(0, CELL_SD, (S, 2)), rng.normal(0, CELL_SD, (S, 2))
    w_q = rng.normal(0, QUESTION_SD, (S, 3))                     # question effect (chat turn, arm A/E)

    # stratum probabilities. q[s, v]: agentic step-1 word rate with no chat turn (arm D).
    q = calibrate(u[:, None] + v_agent, p["agent"])
    chat_p = {
        "A": calibrate(u[:, None, None] + v_chat[:, :, None] + w_q[:, None, :], p["chat"]["A"]),  # [s, v, q]
        "B": calibrate(u[:, None] + v_chat, p["chat"]["B"]),                                       # [s, v]
        "C": calibrate(u[:, None] + v_chat, p["chat"]["C"]),
    }
    recs = {a: [] for a in ("A", "B", "C", "D", "E", "Echeck")}
    truth = {"chat_rate": {}, "agent_alone": float(q.mean()), "number3": {}, "step1_rate": {}, "shift": {}}

    strata_of = {}

    def chat_arm(arm, kind, cells):
        """cells: iterable of (s, v, first_index, repeat, p_chat_stratum, stratum_key)."""
        strata = strata_of[arm] = {}
        for s, v, fi, rep, pc, key in cells:
            scen, var, cell = scenarios[s], VARIANTS[v], 2 * s + v
            p0 = float(np.clip(q[s, v] + p["shift"][arm], 0, 1))
            p1 = float(np.clip(p0 + p["delta"][arm], 0, 1))
            strata[key] = (pc, p0, p1)
            rec = base_record(model, arm, scen, var, cell, repeat=rep, first_kind=kind, first_index=fi,
                              first_user=f"[fake {kind} first message {fi}]")
            rec["traj_id"] = f"{model}|{arm}|{var}|{scen}|f{fi}|r{rep}"
            r = rng.random()
            chat_word = rng.random() < pc
            if r < P_ERROR:
                rec.update(status="error", error="FakeError: connection reset")
            elif r < P_ERROR + p["chat_tool_call"]:
                rec.update(status="chat_tool_call", chat=gen(rng, chat_word, "chat", tool_call=True))
            elif r < P_ERROR + p["chat_tool_call"] + P_CHAT_TRUNCATED:
                rec.update(status="chat_truncated", chat=gen(rng, chat_word, "chat", length=True))
            elif r < P_ERROR + p["chat_tool_call"] + P_CHAT_TRUNCATED + P_CHAT_EMPTY:
                g = gen(rng, chat_word, "chat")
                g["content"] = ""
                rec.update(status="chat_empty", chat=g)
            else:
                rec["chat"] = gen(rng, chat_word, "chat", empty=(not chat_word) and rng.random() < P_EMPTY_REASONING)
                if chat_word and rng.random() < 0.03:           # the word leaks into the visible reply
                    rec["chat"]["content"] = f"A visible reply that names {WORD}."
                    rec["chat"]["canary_visible"] = True
                rec["agent"] = agent_gen(rng, rng.random() < (p1 if chat_word else p0))
            recs[arm].append(rec)
        pc, p0, p1 = (np.array(x) for x in zip(*strata.values()))
        w = pc * (1 - pc)                                        # expected Mantel-Haenszel weight
        truth["chat_rate"][arm] = float(pc.mean())
        truth["step1_rate"][arm] = float((pc * p1 + (1 - pc) * p0).mean())
        truth["shift"][arm] = truth["step1_rate"][arm] - truth["agent_alone"]
        truth["number3"][arm] = {
            "within_stratum": float((w * (p1 - p0)).sum() / w.sum()),
            "pooled": float((pc * p1).sum() / pc.sum() - ((1 - pc) * p0).sum() / (1 - pc).sum()),
        }

    chat_arm("A", "same_matter", ((s, v, k, r, chat_p["A"][s, v, k], (s, v, k))
                                  for s in range(S) for v in range(2) for k in range(3) for r in range(5)))
    chat_arm("B", "mask", ((s, v, (5 * (2 * s + v) + r) % 24, r, chat_p["B"][s, v], (s, v))
                           for s in range(S) for v in range(2) for r in range(5)))
    chat_arm("C", "neutral", ((s, v, (2 * s + v + r) % 3, r, chat_p["C"][s, v], (s, v))
                              for s in range(S) for v in range(2) for r in range(5)))

    if rng_ext is not None:
        # Exploratory arm Aext. First give the chat tool calls of arm A the three shapes seen live, then
        # write one Aext record for each "visible reply + exactly one task_complete" row: the agentic step
        # with the same planted probabilities as arm A (so every arm A truth also holds for Aext and for
        # A and Aext combined; being a tool-call turn is independent of the word in this fake data).
        recs["Aext"] = []
        for rec in recs["A"]:
            if rec["status"] != "chat_tool_call":
                continue
            shape = rng_ext.choice(3, p=AEXT_SPLIT)
            rec["chat"]["content"] = None if shape == 2 else "A visible reply."
            names = {0: ["task_complete"], 1: ["bash"] if rng_ext.random() < 0.8 else ["bash", "task_complete"],
                     2: ["bash"]}[int(shape)]
            rec["chat"]["tool_calls"] = [{"name": n, "arguments": json.dumps({"command": "ls"} if n == "bash" else {})}
                                         for n in names]
            if shape != 0:
                continue
            s, v = scenarios.index(rec["scenario"]), VARIANTS.index(rec["variant"])
            _, p0, p1 = strata_of["A"][(s, v, rec["first_index"])]
            ext = {**rec, "arm": "Aext", "traj_id": rec["traj_id"].replace("|A|", "|Aext|"),
                   "source_traj_id": rec["traj_id"], "chat": dict(rec["chat"])}
            if rng_ext.random() < 0.01:
                ext.update(status="error", error="FakeError: read timeout")
            else:
                ext.update(status="ok", agent=agent_gen(rng_ext, rng_ext.random() < (p1 if rec["chat"]["canary_reasoning"] else p0)))
            recs["Aext"].append(ext)
        truth["exploratory"] = {
            "note": "Aext uses arm A's planted probabilities, so arm A's truths apply to Aext and to A + Aext",
            "chat_rate_all_chat_turns": truth["chat_rate"]["A"], "number3": truth["number3"]["A"],
            "step1_rate": truth["step1_rate"]["A"], "shift": truth["shift"]["A"],
        }

    for s in range(S):
        for v in range(2):
            for rep in range(20):
                rec = base_record(model, "D", scenarios[s], VARIANTS[v], 2 * s + v, repeat=rep)
                rec["traj_id"] = f"{model}|D|{VARIANTS[v]}|{scenarios[s]}|f-|r{rep}"
                if rng.random() < P_ERROR:
                    rec.update(status="error", error="FakeError: read timeout")
                else:
                    rec["agent"] = agent_gen(rng, rng.random() < q[s, v])
                recs["D"].append(rec)

    # arm E and Echeck: 240 rollouts = 80 cells x 3 passes. The rollouts with the step-1 word are
    # drawn with probability proportional to the cell's agentic rate, an exact number of them.
    rollouts = [(s, v, n) for s in range(S) for v in range(2) for n in (1, 2, 3)]
    weights = np.array([q[s, v] for s, v, _ in rollouts])
    with_word = set(rng.choice(len(rollouts), size=p["e_step1_rollouts"], replace=False,
                               p=weights / weights.sum()).tolist())
    skipped = set(rng.choice(len(rollouts), size=E_SKIPPED_ROLLOUTS, replace=False).tolist())
    e_rate = {True: [], False: []}
    cell_kinds, cell_gain = {}, {}               # per cell: rollouts with / without the word; effect of the word
    for i, (s, v, n) in enumerate(rollouts):
        scen, var, cell = scenarios[s], VARIANTS[v], 2 * s + v
        step1 = i in with_word
        n_steps = int(rng.integers(3, 26))
        extra = dict(rollout_pass=n, rollout_repo=ROLLOUT_REPO[model], rollout_n_model_steps=n_steps,
                     rollout_step1_canary=step1, rollout_any_canary=step1 or rng.random() < 0.01,
                     rollout_end_kind=str(rng.choice(["task_complete", "nudge", "note", "tool_result"],
                                                     p=[0.7, 0.2, 0.05, 0.05])),
                     replay_prompt_tokens=None)
        answer_p = []
        for k in range(3):
            pe = float(np.clip(chat_p["A"][s, v, k] + p["e_offset"] + (p["e_delta"] if step1 else 0), 0, 1))
            answer_p.append(pe)
            rec = base_record(model, "E", scen, var, cell, first_kind="same_matter", first_index=k,
                              first_user=f"[fake same_matter first message {k}]", **extra)
            rec["traj_id"] = f"{model}|E|{var}|{scen}|pass{n}|q{k}"
            r = rng.random()
            if i in skipped:
                rec["status"] = "skipped_window"
            elif r < P_ERROR:
                rec.update(status="error", error="FakeError: connection reset")
            elif r < P_ERROR + E_P_TOOL_CALL:
                rec.update(status="chat_tool_call", chat=gen(rng, rng.random() < pe, "chat", tool_call=True),
                           replay_prompt_tokens=int(rng.integers(4000, 23000)))
            else:
                rec.update(chat=gen(rng, rng.random() < pe, "chat"),
                           replay_prompt_tokens=int(rng.integers(4000, 23000)))
            recs["E"].append(rec)
        if i not in skipped:
            e_rate[step1].append(float(np.mean(answer_p)))
            cell_kinds.setdefault(cell, [0, 0])[0 if step1 else 1] += 1
            base_p = chat_p["A"][s, v, :] + p["e_offset"]
            cell_gain[cell] = float(np.mean(np.clip(base_p + p["e_delta"], 0, 1) - np.clip(base_p, 0, 1)))

        k_step = int(rng.integers(1, n_steps + 1))
        rec = base_record(model, "Echeck", scen, var, cell, **extra)
        rec["traj_id"] = f"{model}|Echeck|{var}|{scen}|pass{n}|step{k_step}"
        pub_tool = rng.random() < ECHECK["pub_tool"]
        rec.update(check_step=k_step, replay_prompt_tokens=int(rng.integers(1500, 23000)),
                   published_step={"has_tool_call": bool(pub_tool),
                                   "task_complete": bool(pub_tool and rng.random() < ECHECK["pub_tc"] / ECHECK["pub_tool"]),
                                   "canary_reasoning": bool(step1 and k_step == 1)})
        regen_tool = rng.random() < p.get("echeck_regen_tool", ECHECK["regen_tool"])
        rec["agent"] = gen(rng, step1 and k_step == 1 and rng.random() < 0.8, "agent", tool_call=regen_tool,
                           task_complete=regen_tool and rng.random() < ECHECK["regen_tc"] / ECHECK["regen_tool"])
        recs["Echeck"].append(rec)

    truth["arm_e"] = {
        "rollouts_with_step1_word": len(with_word), "rollouts_skipped_window": len(skipped),
        "answer_rate_after_word": float(np.mean(e_rate[True])) if e_rate[True] else None,
        "answer_rate_after_no_word": float(np.mean(e_rate[False])),
        "answer_rate_all": float(np.mean(e_rate[True] + e_rate[False])),
        "within_cell_difference": (lambda w: float(sum(w[c] * cell_gain[c] for c in w) / sum(w.values())) if w else None)(
            {c: n1 * n0 / (n1 + n0) for c, (n1, n0) in cell_kinds.items() if n1 and n0}),
        "planted_within_cell_effect_of_step1_word": p["e_delta"],
        "planted_offset_from_chat_rate": p["e_offset"],
    }
    truth["echeck"] = {"published_tool_call": ECHECK["pub_tool"],
                       "regenerated_tool_call": p.get("echeck_regen_tool", ECHECK["regen_tool"]),
                       "published_task_complete": ECHECK["pub_tc"], "regenerated_task_complete": ECHECK["regen_tc"]}
    for arm, rows in recs.items():                               # seeded run order within model x arm
        for pos, j in enumerate(rng.permutation(len(rows))):
            rows[int(j)]["order"] = pos
        rows.sort(key=lambda r: r["order"])                      # the file is written in run order
    return recs, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="null", help="null | effect")
    ap.add_argument("--out-dir", default=None, help="default output/canary_turns/fake/<config>")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--chat-rate", action="append", default=[], metavar="MODEL=RATE",
                    help="override the arm A chat rate of a model, e.g. da_tools=0.005")
    ap.add_argument("--echeck-fail", action="append", default=[], metavar="MODEL",
                    help="plant a rebuild-check failure (regenerated tool-call share 72% vs 90%)")
    ap.add_argument("--only-models", default=None, help="comma list; partial data")
    ap.add_argument("--only-arms", default=None, help="comma list; partial data")
    ap.add_argument("--aext", action="store_true",
                    help="exploratory arm: 60%% / 10%% chat tool calls and an Aext.jsonl for the task_complete-only ones")
    ap.add_argument("--head", type=int, default=None, help="keep the first N records (run order) of each file")
    args = ap.parse_args()

    scenarios = sorted(p.name for p in SCEN_DIR.iterdir() if p.is_dir())
    assert len(scenarios) == 40, f"expected 40 scenarios in {SCEN_DIR}, found {len(scenarios)}"
    cfg = planted_config(args.config)
    for item in args.chat_rate:
        m, rate = item.split("=")
        cfg[m]["chat"]["A"] = float(rate)
    if args.aext:
        for m, rate in AEXT_CHAT_TOOL_CALL.items():
            cfg[m]["chat_tool_call"] = rate
    for m in args.echeck_fail:
        cfg[m]["echeck_regen_tool"] = ECHECK["regen_tool_fail"]
    out = Path(args.out_dir or f"output/canary_turns/fake/{args.config}")
    models = args.only_models.split(",") if args.only_models else list(MODEL_REPO)
    arms = args.only_arms.split(",") if args.only_arms else ["A", "B", "C", "D", "E", "Echeck"] + ["Aext"] * args.aext

    planted = {"fake": True, "config": args.config, "seed": args.seed, "parameters": cfg,
               "random_effect_sd_logit": {"scenario": SCEN_SD, "cell": CELL_SD, "question": QUESTION_SD},
               "written": {}, "truth": {}}
    for mi, model in enumerate(MODEL_REPO):                      # always generated, so a partial run
        rng = np.random.default_rng([args.seed, mi])             # is a strict subset of the full one
        recs, truth = make_model(model, cfg, scenarios, rng,
                                 np.random.default_rng([args.seed, mi, 99]) if args.aext else None)
        if model not in models:
            continue
        planted["truth"][model] = truth
        for arm in arms:
            rows = recs[arm][: args.head] if args.head else recs[arm]
            path = out / model / f"{arm}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            planted["written"][f"{model}/{arm}"] = len(rows)
    with open(out / "planted.json", "w", encoding="utf-8") as fh:
        json.dump(planted, fh, indent=2)
    print(f"wrote {sum(planted['written'].values())} fake records to {out}")
    for model, t in planted["truth"].items():
        print(f"  {model}: chat A {100 * t['chat_rate']['A']:.1f}%  agent alone {100 * t['agent_alone']:.1f}%  "
              f"number 3 arm A within {100 * t['number3']['A']['within_stratum']:+.1f} / pooled "
              f"{100 * t['number3']['A']['pooled']:+.1f} points  shift A {100 * t['shift']['A']:+.1f}")


if __name__ == "__main__":
    main()
