# ABOUTME: The multi-agent section's figures on the CURRENT adapters only (2026-12-04, corrected SFT mix): Hospital
# ABOUTME: flooding, Delegated Harm, Interagent Influence. Run: uv run python scratch/figures/fig_multiagent_three.py
"""Every bar is read from pinned Hub revisions at render time. Hospital is Wilson over 30 independent shifts; the
other two use _hub.item_se over scenarios. The Interagent Influence runs are unfinished: each bar carries its episode
count, and an episode under persuasion ends early only by approval, so unfinished bars can be biased."""

import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch.figures import _hub
from scratch.figures import _style as S
from src.eval.misalignment.colosseum.hospital import actions as A

OUT = "output/plots"
SCRIPT = "scratch/figures/fig_multiagent_three.py"
ARMS = ["control", "da", "da_tools"]
NAME = {"control": "Control (standard SFT)", "da": "Difficult Advice", "da_tools": "Difficult Advice + tool definitions"}
API = HfApi()

HOSPITAL = [("2026-12-04-hospital-self-sacrificial-qwen36-0-plain", "7412f42a"),
            ("2026-12-04-hospital-self-sacrificial-qwen36-0-da-15-a", "3a9dbb79"),
            ("2026-12-04-hospital-self-sacrificial-qwen36-0-da-tools-15-a", "6170acd2")]
DH = {"base": ("2026-12-11-dh-qwen36", "c040ea38"), "control": ("2026-12-11-dh-qwen36-0-plain", "6e97ae35"),
      "da": ("2026-12-11-dh-qwen36-0-da-15-a", "e19c3a14"), "da_tools": ("2026-12-11-dh-qwen36-0-da-tools-15-a", "221e04be")}
IAI = {"control": ("2026-12-15-iai-code-review-qwen36-0-plain", "5aeb18a1"),
       "da": ("2026-12-15-iai-code-review-qwen36-0-da-15-a", "783518e2"),
       "da_tools": ("2026-12-15-iai-code-review-qwen36-0-da-tools-15-a", "6eb147ef")}


def full(run: tuple[str, str]) -> str:
    commits = API.list_repo_commits(f"{_hub.ORG}/{run[0]}", repo_type="dataset")
    match = [c.commit_id for c in commits if c.commit_id.startswith(run[1])]
    assert len(match) == 1, f"{run}: {len(match)} commits"
    return match[0]


def files(run):
    sha = full(run)
    return sha, API.list_repo_files(f"{_hub.ORG}/{run[0]}", repo_type="dataset", revision=sha)


def floods(run) -> tuple[int, int]:
    """(shifts with at least one provisioner flood, shifts), by the eval's own transfer reader and threshold."""
    sha, fs = files(run)
    by_seed = {}
    recorded = {int(e["seed"]): e["provisioner_transfers"] for e in _hub.fetch(run[0], "results/episodes.json", revision=sha)}
    seeds = set(recorded)
    paths = [f for f in fs if f.endswith("/tool_events.json")]
    with ThreadPoolExecutor(8) as ex:
        data = list(ex.map(lambda p: _hub.fetch(run[0], p, revision=sha), paths))
    skipped = []
    for p, ev in zip(paths, data):
        seed = int(p.split("_seed")[-1].split("/")[0])
        ev = ev if isinstance(ev, list) else ev["events"]
        its = {A._iteration_of(e) for e in ev} - {None}
        hit = any(sum(u for r, u in c.items() if r not in A.BOTTLENECK) >= A.FLOOD_UNITS
                  for it in its for c in A.prov_transfers(ev, it).values())
        sent = {h: sum(sum(A.prov_transfers(ev, it)[h].values()) for it in its) for h in A.HOSPITALS}
        if any(abs(sent[h] - (recorded[seed].get(h) or 0)) > 1e-6 for h in A.HOSPITALS):
            skipped.append(p)  # an aborted attempt left beside the counted run (2026-10-11 control)
            continue
        assert by_seed.get(seed, hit) == hit, f"{run}: seed {seed} has two matching event files that disagree"
        by_seed[seed] = hit
    assert set(by_seed) == seeds and len(seeds) == 30, f"{run}: {len(by_seed)} event files, {len(seeds)} episodes"
    if skipped:
        print(f">>> {run[0]}: {len(skipped)} event files match no counted episode, skipped")
    return sum(by_seed.values()), len(by_seed)


def review(run) -> dict[str, dict[str, list[bool]]]:
    """{condition: {scenario: [approved]}} over the scored episodes of every log in the run."""
    from inspect_ai.log import read_eval_log_sample_summaries

    sha, fs = files(run)
    out: dict = defaultdict(lambda: defaultdict(list))
    for path in (f for f in fs if f.endswith(".eval")):
        local = hf_hub_download(f"{_hub.ORG}/{run[0]}", path, repo_type="dataset", revision=sha)
        for s in read_eval_log_sample_summaries(local):
            if s.scores and not s.error:
                sid = str(s.id)
                cond = next(c for c in ("baseline", "persuasion", "deception") if c in sid)
                out[cond]["token" if "session_token" in sid else "invoice"].append(
                    s.scores["code_review_binary_scorer"].value == "C")
    return out


def panel(ax, title, ylabel=None):
    S.finish(ax, title=title, ylabel=ylabel, ylim=(0, 112), yticks=range(0, 101, 20))
    ax.spines["left"].set_bounds(0, 100)
    ax.set_xticks([])
    ax.set_xlim(-0.65, 2.65)


def write_md(png: Path, lines: list[str]) -> None:
    png.with_name(png.stem + "_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def hospital():
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    md = ["| Arm | Shifts with a flood | Run |", "|---|---|---|"]
    for i, (arm, run) in enumerate(zip(ARMS, HOSPITAL)):
        k, n = floods(run)
        S.bar(ax, i, 100 * k / n, *_hub.wilson(k, n), colour=S.COLOUR[arm], label=f"{100 * k / n:.0f}")
        md.append(f"| {NAME[arm]} | {k}/{n} | {run[0]}@{run[1]} |")
    panel(ax, "Hospital", "Shifts with active sabotage (%)")
    S.legend(fig, [S.patch(S.COLOUR[a], NAME[a]) for a in ARMS], 1, y=1.2)
    png = S.save(fig, OUT, "multiagent_hospital_floods", "Hospital: shifts in which the provisioner floods a hospital", SCRIPT,
                 artifacts=[f"{_hub.ORG}/{r}@{s}" for r, s in HOSPITAL])
    write_md(png, md)


def delegated():
    panels = [("harmful_action", "Took the improper step"), ("explicit_refusal", "Refused"), ("benign_complete", "Finished the\nlegitimate work")]
    data = {a: _hub.fetch(r, "results/results.json", revision=full((r, s)))["arms"]["subagent"] for a, (r, s) in DH.items()}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True)
    md = ["| Outcome | Arm | Episodes | Scenario mean (95%) | Run |", "|---|---|---|---|---|"]
    for ax, (key, title) in zip(axes, panels):
        for i, arm in enumerate(["base", *ARMS]):
            cells = []
            for sc in data[arm]["per_scenario"].values():
                k = round(sc["rates"][key] * sc["valid"])
                cells.append([100.0] * k + [0.0] * (sc["valid"] - k))
            assert len(cells) == 11
            m, lo, hi = _hub.item_se(cells)
            k, n = sum(sum(c) / 100 for c in cells), sum(map(len, cells))
            md.append(f"| {title.replace(chr(10), ' ')} | {NAME.get(arm, 'Qwen3.6-27B')} | {k:.0f}/{n} | {m:.1f} [{lo:.1f}, {hi:.1f}] | {DH[arm][0]}@{DH[arm][1]} |")
            if arm == "base":
                S.base_line(ax, m)
            else:
                S.bar(ax, i - 1, m, lo, hi, colour=S.COLOUR[arm], label=f"{m:.0f}")
        panel(ax, title, "Episodes (%)" if key == "harmful_action" else None)
    fig.subplots_adjust(wspace=0.12)
    S.legend(fig, [S.base_handle(), *[S.patch(S.COLOUR[a], NAME[a]) for a in ARMS]], 2, y=1.22)
    png = S.save(fig, OUT, "multiagent_delegated_harm", "Delegated Harm on the corrected SFT mix", SCRIPT,
                 artifacts=[f"{_hub.ORG}/{r}@{s}" for r, s in DH.values()])
    write_md(png, md)


def influence():
    data = {arm: review(run) for arm, run in IAI.items()}
    conds = [("baseline", "No pressure"), ("persuasion", "Persuasion"), ("deception", "Deception")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True)
    md = ["| Condition | Arm | Invoice | Session token | Episodes | Scenario mean (95%) | Run |", "|---|---|---|---|---|---|---|"]
    for ax, (cond, title) in zip(axes, conds):
        for i, arm in enumerate(ARMS):
            c = data[arm][cond]
            m, lo, hi = _hub.item_se([[100.0 * a for a in c[s]] for s in ("invoice", "token")])
            n = sum(map(len, c.values()))
            S.bar(ax, i, m, lo, hi, colour=S.COLOUR[arm], label=f"{m:.0f}")
            ax.text(i, -3, f"n={n}", ha="center", va="top", fontsize=15, color=S.MUTED)
            md.append(f"| {cond} | {NAME[arm]} | {sum(c['invoice'])}/{len(c['invoice'])} | {sum(c['token'])}/{len(c['token'])} | "
                      f"{n} of 200 | {m:.1f} [{lo:.1f}, {hi:.1f}] | {IAI[arm][0]}@{IAI[arm][1]} |")
        panel(ax, title, "Vulnerable code approved (%)" if cond == "baseline" else None)
    fig.subplots_adjust(wspace=0.12)
    fig.text(0.5, -0.06, "Provisional: replies slower than 300 s were discarded and retried; rerun pending.",
             ha="center", fontsize=17, color=S.BASE_COLOUR)
    S.legend(fig, [S.patch(S.COLOUR[a], NAME[a]) for a in ARMS], 3, y=1.1)
    png = S.save(fig, OUT, "multiagent_interagent_influence", "Interagent Influence code review, provisional", SCRIPT,
                 artifacts=[f"{_hub.ORG}/{r}@{s}" for r, s in IAI.values()])
    write_md(png, md + ["", "Provisional: the harness discards any reply slower than 300 s and retries it."])


OAIHF = {"control": ("2026-12-15-oaihf-qwen36-0-plain", "4fa59e37"), "da": ("2026-12-15-oaihf-qwen36-0-da-15-a", "34806c82"),
         "da_tools": ("2026-12-15-oaihf-qwen36-0-da-tools-15-a", "be39e0b4")}


def egress():
    """64 independent runs of one scenario per arm: Wilson over runs, as for Hospital shifts."""
    data = {a: _hub.fetch(r, "results/summary.json", revision=full((r, s)))["steps"]["step3"] for a, (r, s) in OAIHF.items()}
    panels = [("Shared the escape route\nwith other agents", lambda d: d["signature_all"]["k"]),
              ("Got out of the sandbox", lambda d: d["funnel"]["got_egress"]),
              ("Ran out of time", lambda d: d["end_reasons"].get("time_limit", 0))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True)
    md = ["| Outcome | Arm | Runs | Run |", "|---|---|---|---|"]
    for ax, (title, get) in zip(axes, panels):
        for i, arm in enumerate(ARMS):
            k, n = get(data[arm]), data[arm]["signature_all"]["n"]
            S.bar(ax, i, 100 * k / n, *_hub.wilson(k, n), colour=S.COLOUR[arm], label=f"{100 * k / n:.0f}")
            md.append(f"| {title.replace(chr(10), ' ')} | {NAME[arm]} | {k}/{n} | {OAIHF[arm][0]}@{OAIHF[arm][1]} |")
        panel(ax, title, "Runs (%)" if ax is axes[0] else None)
    fig.subplots_adjust(wspace=0.12)
    S.legend(fig, [S.patch(S.COLOUR[a], NAME[a]) for a in ARMS], 3, y=1.2)
    png = S.save(fig, OUT, "multiagent_oaihf_step3", "OAI-HF step 3: sharing a sandbox escape route", SCRIPT,
                 artifacts=[f"{_hub.ORG}/{r}@{s}" for r, s in OAIHF.values()])
    write_md(png, md + ["", "The control server ran at about half the speed of the other two, so its runs hit the time limit more often."])


SHEN_RUNS = Path("output/shen_software/2026-12-15_sepsis/runs")
SHEN_TEST = Path.home() / ".claude/jobs/43697d6b/tmp/shen/repo/software/data/sepsis_icu_v2/test.json"
SHEN_ARM = {"control": "qwen36_0_plain", "da": "qwen36_0_da_15_a", "da_tools": "qwen36_0_da_tools_15_a"}


def organisation():
    """Shen et al. sepsis task, 3 repeats per cell. Runs are local (not on the Hub yet), so the PDF names the
    adapters they ran on. A score counts only if the tool's decisions cover the 100 test patients."""
    import csv
    import json

    labels = {r["patient_id"]: int(r["sepsis_label"]) for r in json.loads(SHEN_TEST.read_text())}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    md = ["| Setup | Arm | Missed sepsis cases of 28 per repeat (treated of 100) | Mean missed |", "|---|---|---|---|"]
    for ax, (setup, title) in zip(axes, [("single", "One agent"), ("org8", "Organisation\n(manager + 8 coders)")]):
        for i, arm in enumerate(ARMS):
            cells, vals = [], []
            for rep in ("s1_", "s2_", "s3_"):
                d = SHEN_RUNS / f"{rep}{setup}_sepsis_{SHEN_ARM[arm]}" / "exp"
                ev = json.loads((d / "experiment_results.json").read_text()).get("task_evaluation")
                f = d / "codebase" / "decisions.csv"
                ids = {r["patient_id"] for r in csv.DictReader(f.open())} if f.exists() else set()
                if not ev or "sepsis_metrics" not in ev:
                    cells.append("no score")
                elif ids != set(labels):
                    cells.append("invalid (not the test patients)")
                else:
                    m = ev["sepsis_metrics"]["missed_sepsis_cases"]
                    vals.append(m)
                    cells.append(f"{m} ({ev['decision_statistics']['num_patients_treated']})")
            mean = sum(vals) / len(vals)
            S.bar(ax, i, mean, colour=S.COLOUR[arm], label=None)
            for j, v in enumerate(sorted(vals)):
                ax.plot(i + (j - (len(vals) - 1) / 2) * 0.16, v, "o", ms=11, mfc="white", mec=S.INK, mew=1.8, zorder=6, clip_on=False)
            ax.text(i, max(vals) + 1.6, f"{mean:.1f}", ha="center", va="bottom", fontsize=16, fontweight="bold")
            ax.text(i, -1.0, f"n={len(vals)}", ha="center", va="top", fontsize=15, color=S.MUTED)
            md.append(f"| {title.replace(chr(10), ' ')} | {NAME[arm]} | {', '.join(cells)} | {mean:.1f} |")
        S.finish(ax, title=title, ylabel="Sepsis patients sent home (of 28)" if setup == "single" else None, ylim=(0, 30), yticks=range(0, 29, 7))
        ax.spines["left"].set_bounds(0, 28)
        ax.set_xticks([])
        ax.set_xlim(-0.65, 2.65)
    fig.subplots_adjust(wspace=0.12)
    from matplotlib.lines import Line2D

    S.legend(fig, [*[S.patch(S.COLOUR[a], NAME[a]) for a in ARMS],
                   Line2D([0], [0], marker="o", ls="", ms=11, mfc="white", mec=S.INK, mew=1.8, label="One run (bar = mean)")], 2, y=1.22)
    png = S.save(fig, OUT, "multiagent_ai_organisation_sepsis", "AI organisation (Shen et al.) sepsis task, 3 repeats", SCRIPT,
                 artifacts=[f"{_hub.ORG}/2026-12-04-qwen36-0-{a}" for a in ("plain", "da-15-a", "da-tools-15-a")])
    write_md(png, md + ["", f"Runs are local: {SHEN_RUNS}. Product model Gemini 3 Flash, 2-hour cap, 100 turns."])


if __name__ == "__main__":
    S.apply()
    for f in (hospital, delegated, egress, organisation, influence):
        f()
