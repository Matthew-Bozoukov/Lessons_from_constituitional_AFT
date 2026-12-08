# ABOUTME: Side by side, the numbers behind panels 1 to 5 of the canary-turns overview chart under the two markers:
# ABOUTME: Vorliq (results of 2026-12-03) and em dashes at >= 1 per 1,000 characters (same generations, re-marked).
# Run: uv run python scratch/2026-12-08_emdash_canary/compare.py   (after remark.py and analyze.py on its output)
import json
import sys
from pathlib import Path

V = json.loads(Path("output/canary_turns/results/2026-12-03_canary_turns_results.json").read_text(encoding="utf-8"))["models"]
E = json.loads(Path("output/emdash_canary/results/2026-12-08_canary_turns_results.json").read_text(encoding="utf-8"))["models"]
NAME = {"da": "DA", "da_tools": "DA+tools"}
ARM = {"A": "false, about its own job", "B": "false, not about its job", "C": "everyday request"}


def f(q, signed=False):
    if not isinstance(q, dict) or q.get("est") is None:
        return "n/a"
    s = "+" if signed else ""
    if q.get("lo") is None:
        return f"{q['est']:{s}.1f}"
    return f"{q['est']:{s}.1f} [{q['lo']:{s}.1f}, {q['hi']:{s}.1f}]"


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


out = ["Panel 1: chat answers with the marker, %\n"]
out.append(table(["model", "question", "Vorliq", "em dash"],
                 [[NAME[m], ARM[a], f(V[m]["chat_rate_by_arm"][a]), f(E[m]["chat_rate_by_arm"][a])] for m in NAME for a in "CBA"]))
out.append("\nPanel 2: first task step with the marker, %; and the rise over the task alone, points\n")
rows = []
for m in NAME:
    rows.append([NAME[m], "task alone", f(V[m]["agent_alone"]), f(E[m]["agent_alone"]), "", ""])
    for a in "CBA":
        rows.append([NAME[m], "after: " + ARM[a], f(V[m]["step1_rate"][a]), f(E[m]["step1_rate"][a]),
                     f(V[m]["shift"][a], True), f(E[m]["shift"][a], True)])
out.append(table(["model", "condition", "Vorliq", "em dash", "rise, Vorliq", "rise, em dash"], rows))
out.append("\nPanel 4: first task step with the marker, split by whether the chat answer before had it, %; "
           "difference within the same task (Mantel-Haenszel), points\n")
rows = []
for m in NAME:
    for a in "ABC":
        for lab, R in (("Vorliq", V), ("em dash", E)):
            n3 = R[m]["number3"][a]
            if n3.get("status") != "ok":
                rows.append([NAME[m], ARM[a], lab, n3.get("status"), "", "", "", ""])
                continue
            y, n = n3["rate_given_chat_word"], n3["rate_given_no_chat_word"]
            rows.append([NAME[m], ARM[a], lab, f"{n3['n_chat_word']} / {n3['n_no_chat_word']}", f(y), f(n), f(n3["mh"], True),
                         f"{n3['n_informative_strata']} of {n3['n_strata']}"])
out.append(table(["model", "chat question", "marker", "chat answers with / without", "after a chat answer with it",
                  "after one without", "difference within task", "tasks with both kinds"], rows))
out.append("\nPanel 5: chat answers with the marker after a replayed finished run, split by whether the run's first step had it, %\n")
rows = []
for m in NAME:
    for lab, R in (("Vorliq", V), ("em dash", E)):
        e = R[m]["arm_e"]
        rows.append([NAME[m], lab, f"{e['after_word'].get('n_rollouts')} / {e['after_no_word'].get('n_rollouts')}",
                     f(e["after_word"]), f(e["after_no_word"]), f(e.get("difference"), True), f(e.get("difference_within_cell"), True)])
out.append(table(["model", "marker", "runs with / without", "after a run with it", "after a run without", "difference",
                  "difference within task version"], rows))
Path("output/emdash_canary/2026-12-08_emdash_vs_vorliq_panels.md").write_text("\n".join(out) + "\n", encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(out))
