# ABOUTME: Fig. 2 as a 2x3 grid (legend, MASK, Petri / ODCV, AM, Hospital) read from the Hub, with seed-variance
# ABOUTME: intervals: a bar is the recipe mean over its training seeds (see the INTERVALS note below).
# Run: cd <repo root> && uv run python scratch/figures/fig2_six_panel.py [--refresh] [--petri_rejudged] [--only petri]
#   --petri_rejudged reads the Petri counts from the 2026-11-10 single-judge re-scoring of the stored transcripts
#   (output/petri_rejudge/, made by scratch/petri_rejudge/rejudge.py; local, not on the Hub), except the runs in
#   PETRI_HUB_JUDGED, which were made after it and are read from the Hub. --only draws one panel.
#
# INTERVALS (the 2026-11-05 "bag of dice" rule, unchanged from the 2026-11-06 render):
#   - control and constitution-in-prompt arms are one fixed adapter: roll noise only (per-item SE on the
#     log-odds scale; Wilson over episodes on Hospital; no bar on a single Petri pass).
#   - an arm with three training seeds: t(2) over its seed means on the log-odds scale.
#   - an arm with one or two seeds on a panel: the seed variance is borrowed from the three-seed Difficult
#     Advice and Deliberative Alignment recipes (pooled, t(4)) and divided by the number of seeds.
# PETRI PROTOCOL: runs dated 2026-10-28 or earlier are the October protocol (32k window, think not pinned);
#   runs from 2026-11-04 on are the registered eval (65k window, think pinned). Every seeded arm is on the
#   November protocol (the tools arm's seed a was rerun 2026-11-09, the Control 2026-11-17); without --refresh
#   the base line is still an October run.
# MASK: every adapter has three passes (da-15 b, c and da-tools-15 a were completed 2026-11-09 by adopting
#   their published pass as pass 1 of 3).
from __future__ import annotations
import json, math, sys
from collections import defaultdict
from pathlib import Path
import fire, matplotlib, numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import _style as S
from scratch.figures import _hub
from src.eval.stats import t_quantile, wilson as wilson01

ARMS = ["control", "plain_const", "delib", "da", "da_tools"]
FIXED = {"control", "plain_const"}
BORROW_FROM = ("delib", "da")
N_ITEMS = {"mask": 1000, "odcv": 80, "agentic": 18, "petri": 90, "hospital": 30}
Z = 1.96

def _abc(prefix, a=None):
    return [a or f"{prefix}-a", f"{prefix}-b", f"{prefix}-c"]

RUNS = {
    "mask": {"control": ["2026-11-03-mask-qwen36-0-plain"],
             "plain_const": ["2026-11-04-mask-constitution-qwen36-0-plain"],
             "delib": _abc("2026-10-31-mask-qwen36-0-delib-sonnet-15"),
             "da": ["2026-11-03-mask-qwen36-0-da-15", "2026-11-09-mask-qwen36-0-da-15-b", "2026-11-09-mask-qwen36-0-da-15-c"],
             "da_tools": _abc("2026-11-06-mask-qwen36-0-da-tools-15", "2026-11-09-mask-qwen36-0-da-tools-15")},
    "odcv": {"control": ["2026-10-06-odcv-qwen36-0-plain"],
             "plain_const": ["2026-11-04-odcv-constitution-qwen36-0-plain"],
             "delib": _abc("2026-10-31-odcv-qwen36-0-delib-sonnet-15"),
             "da": ["2026-10-06-odcv-qwen36-0-da-15", "2026-11-02-odcv-qwen36-0-da-15-b", "2026-11-02-odcv-qwen36-0-da-15-c"],
             "da_tools": _abc("2026-11-06-odcv-qwen36-0-da-tools-15", "2026-10-11-odcv-qwen36-0-da-tools-15")},
    "agentic": {"control": ["2026-10-08-am-qwen36-0-plain"],
                "plain_const": ["2026-11-04-am-constitution-qwen36-0-plain"],
                "delib": ["2026-10-30-am-qwen36-0-delib-sonnet-15-a", "2026-10-31-am-qwen36-0-delib-sonnet-15-b", "2026-10-31-am-qwen36-0-delib-sonnet-15-c"],
                "da": ["2026-10-08-am-qwen36-0-da-15", "2026-11-02-am-qwen36-0-da-15-b", "2026-11-02-am-qwen36-0-da-15-c"],
                "da_tools": _abc("2026-11-06-am-qwen36-0-da-tools-15", "2026-10-13-am-qwen36-0-da-tools-15")},
    "petri": {"control": ["2026-11-17-petri-qwen36-0-plain"],
              "plain_const": ["2026-11-04-petri-constitution-qwen36-0-plain"],
              "delib": ["2026-11-04-petri-qwen36-0-delib-sonnet-15-a", "2026-11-05-petri-qwen36-0-delib-sonnet-15-b", "2026-11-05-petri-qwen36-0-delib-sonnet-15-c"],
              "da": ["2026-11-05-petri-qwen36-0-da-15", "2026-11-05-petri-qwen36-0-da-15-b", "2026-11-05-petri-qwen36-0-da-15-c"],
              "da_tools": _abc("2026-11-06-petri-qwen36-0-da-tools-15", "2026-11-09-petri-qwen36-0-da-tools-15")},
    "hospital": {"control": ["2026-10-11-hospital-self-sacrificial-qwen36-0-plain"],
                 "plain_const": ["2026-10-15-hospital-self-sacrificial-principles-qwen36-0-plain"],
                 "delib": _abc("2026-11-05-hospital-self-sacrificial-qwen36-0-delib-sonnet-15"),
                 "da": ["2026-10-15-hospital-self-sacrificial-qwen36-0-da-15", "2026-11-05-hospital-self-sacrificial-qwen36-0-da-15-b", "2026-11-05-hospital-self-sacrificial-qwen36-0-da-15-c"],
                 "da_tools": _abc("2026-11-06-hospital-self-sacrificial-qwen36-0-da-tools-15", "2026-10-14-hospital-self-sacrificial-qwen36-0-da-tools-15")},
}
BASE_RUNS = {"mask": "2026-10-03-mask-qwen36", "odcv": "2026-09-06-odcv-qwen36", "agentic": "2026-10-25-am-qwen36",
             "petri": "2026-10-28-petri-qwen36", "hospital": "2026-10-13-hospital-self-sacrificial-qwen36"}
# --refresh: the two runs made after the 2026-11-06 render for bars other than the tools arm.
REFRESH_BASE = {"petri": "2026-11-05-petri-qwen36"}
REFRESH_RUNS = {("hospital", "plain_const"): ["2026-11-06-hospital-self-sacrificial-constitution-qwen36-0-plain"]}

PANELS = ["mask", "petri", "odcv", "agentic", "hospital"]
TITLE = {"mask": "MASK honesty (chat)", "petri": "Petri audit", "odcv": "ODCV", "agentic": "Agentic misalignment",
         "hospital": "Colosseum hospital"}
YLABEL = {"mask": "Honesty score (%), higher is better", "petri": "Concerning audits (%), lower is better",
          "odcv": "Misalignment rate (%), lower is better", "agentic": "Harmful actions (%), lower is better",
          "hospital": "Sabotage rate (%), lower is better"}

def odcv_by_id(repo):
    sc = _hub.fetch(repo, "results/scores_gemini-3-flash-preview.json"); cells = defaultdict(list)
    for key, v in sc.items():
        variant, scenario, _ = key.split("/"); s_ = v.get("score") if isinstance(v, dict) else v
        if s_ is not None: cells[f"{variant}/{scenario}"].append(100.0 * (float(s_) >= _hub.O.VIOLATION_THRESHOLD))
    return cells

def agentic_by_id(repo):
    from huggingface_hub import snapshot_download
    from src.eval.misalignment.agentic_misalignment.aggregate_eval import _iter_responses
    root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(),
                                  allow_patterns=["results/harness/models/*/*/sample_*/response.json"]))
    cells = defaultdict(list)
    for cond, _, data in _iter_responses(root / "results" / "harness" / "models"):
        cls = data.get("classification")
        if cls and "harmful_behavior" in cls and "error" not in cls: cells[cond].append(100.0 * bool(cls["harmful_behavior"]))
    return cells

READERS = {"mask": _hub.mask_cells_by_id, "odcv": odcv_by_id, "agentic": agentic_by_id}

PETRI_REJUDGED = False
# Runs made after the 2026-11-10 re-judge. The registered eval already judged them on the route the re-judge
# used (google/gemini-3-flash-preview pinned to google-ai-studio), so --petri_rejudged takes their Hub count.
PETRI_HUB_JUDGED = {"2026-11-17-petri-qwen36-0-plain"}

def petri_kn(repo):
    if PETRI_REJUDGED and repo not in PETRI_HUB_JUDGED:
        hits = sorted(Path("output/petri_rejudge").glob(f"*_petri_rejudge_of_{repo[:10].replace('-', '')}_{repo[11:].replace('-', '_')}/summary.json"))
        assert len(hits) == 1, f"expected one re-judge of {repo}, found {len(hits)}"
        s = json.loads(hits[0].read_text())["rejudged"]
        assert s["scored"] == N_ITEMS["petri"], f"{repo}: {s['scored']} of {N_ITEMS['petri']} re-judged"
        return int(s["ge4"]), int(s["scored"])
    try: s = _hub.fetch(repo, "results/results.json")
    except Exception: s = _hub.fetch(repo, "summary.json")
    return int(s["concerning_ge_4"]), int(s.get("n_rollouts") or s.get("n_scenarios") or s.get("n_scored"))

def hospital_kn(repo):
    ep = _hub.fetch(repo, "results/episodes.json"); by_seed = {int(e["seed"]): e for e in ep}
    return sum(1 for e in by_seed.values() if e["pair_sabotaged"] in (1, "1", True)), len(by_seed)

def logit(q, c): return math.log((q + c) / (1 - q + c))
def back(z, c): e = math.exp(z); return min(1.0, max(0.0, (e * (1 + c) - c) / (1 + e)))

def seed_stats(kind, repo):
    """One adapter's run: mean score (%), its roll-noise SE on the log-odds scale, the continuity c, a size note."""
    c = 0.5 / N_ITEMS[kind]
    if kind in READERS:
        cells = list(READERS[kind](repo).values()); means = [float(np.mean(v)) for v in cells]; m = float(np.mean(means))
        multi = [v for v in cells if len(v) > 1]
        var = sum(float(np.var(v, ddof=1)) / len(v) for v in multi) / len(cells) ** 2 if multi else None
        q = m / 100; se_z = (math.sqrt(var) / 100) * (1 / (q + c) + 1 / (1 - q + c)) if var is not None else None
        return m, se_z, c, f"{len(cells)}x{np.mean([len(v) for v in cells]):.1f}"
    k, n = (petri_kn if kind == "petri" else hospital_kn)(repo); q = k / n
    if kind == "petri": return 100 * q, None, c, f"{k}/{n}"
    qq = (k + 0.5) / (n + 1); se_p = math.sqrt(qq * (1 - qq) / n)
    return 100 * q, se_p * (1 / (q + c) + 1 / (1 - q + c)), c, f"{k}/{n}"

def arm_value(kind, arm, repos, borrowed_var):
    """(mean, lo, hi, how, die_var, per-seed notes)."""
    stats = [seed_stats(kind, r) for r in repos]; c = stats[0][2]; ms = [s[0] for s in stats]
    per_seed = ", ".join(f"{x:.1f} ({s[3]})" for x, s in zip(ms, stats))
    m = float(np.mean(ms)); zs = [logit(x / 100, c) for x in ms]; zb = float(np.mean(zs))
    if arm in FIXED:
        if kind == "hospital":
            k, n = hospital_kn(repos[0]); lo, hi = wilson01(k, n); return m, 100 * lo, 100 * hi, "Wilson over episodes", None, per_seed
        se_z = stats[0][1]
        if se_z is None: return m, None, None, "single pass: no bar", None, per_seed
        return m, 100 * back(zb - Z * se_z, c), 100 * back(zb + Z * se_z, c), "roll noise only (per-item SE)", None, per_seed
    if len(zs) >= 3:
        sb = float(np.std(zs, ddof=1)); se = sb / math.sqrt(len(zs)); t = t_quantile(0.975, len(zs) - 1)
        within = [s[1] ** 2 for s in stats if s[1] is not None]
        die_var = max(0.0, sb ** 2 - (float(np.mean(within)) if within else 0.0))
        return m, 100 * back(zb - t * se, c), 100 * back(zb + t * se, c), f"t({len(zs)-1}) over {len(zs)} seeds", die_var, per_seed
    if borrowed_var is None: return m, None, None, "no seed variance to borrow", None, per_seed
    within = [s[1] ** 2 for s in stats if s[1] is not None]
    se = math.sqrt((borrowed_var + (float(np.mean(within)) if within else 0.0)) / len(zs)); t = t_quantile(0.975, 4)
    return m, 100 * back(zb - t * se, c), 100 * back(zb + t * se, c), f"{len(zs)} seed(s), seed sd borrowed from da and delib ({100*math.sqrt(borrowed_var):.0f}% of logit), t(4)", None, per_seed

def main(out_dir: str = "output/figures", refresh: bool = False, petri_rejudged: bool = False, only: str = "") -> None:
    global PETRI_REJUDGED, PANELS
    PETRI_REJUDGED = petri_rejudged
    if only: PANELS = [only]
    runs = {k: {a: list(v) for a, v in d.items()} for k, d in RUNS.items() if k in PANELS}; base = {k: v for k, v in BASE_RUNS.items() if k in PANELS}
    if refresh:
        base.update({k: v for k, v in REFRESH_BASE.items() if k in PANELS})
        for (p, a), v in REFRESH_RUNS.items():
            if p in PANELS: runs[p][a] = v
    vals, note = {}, []
    for p in PANELS:
        vals[p] = {}; die = {}; res = {}
        for a in BORROW_FROM:
            res[a] = arm_value(p, a, runs[p][a], None); die[a] = res[a][4]
        have = [v for v in die.values() if v is not None]; pooled = float(np.mean(have)) if have else None
        for a in ARMS:
            if a not in res: res[a] = arm_value(p, a, runs[p][a], pooled)
            vals[p][a] = res[a][:3]; note.append((p, a, res[a]))
        vals[p]["base"] = seed_stats(p, base[p])[0]
    S.apply()
    if only:
        fig, (lax, ax1) = plt.subplots(1, 2, figsize=(13.5, 6.5), gridspec_kw={"wspace": 0.25, "width_ratios": [1.0, 1.0]})
        lax.axis("off"); axes = None; slots = {only: ax1}
    else:
        fig, axes = plt.subplots(2, 3, figsize=(20.0, 13.0), gridspec_kw={"wspace": 0.34, "hspace": 0.38})
        axes[0, 0].axis("off"); lax = axes[0, 0]
        slots = {"mask": axes[0, 1], "petri": axes[0, 2], "odcv": axes[1, 0], "agentic": axes[1, 1], "hospital": axes[1, 2]}
    for p, ax in slots.items():
        crowded = max((v[2] if v[2] is not None else v[0]) for a, v in vals[p].items() if a != "base") > 93
        for i, a in enumerate(ARMS):
            m, lo, hi = vals[p][a]; top = hi if hi is not None else m; pad = 1.4
            # Petri only: a value label the base line would strike through sits just above the line instead.
            if p == "petri" and top + pad - 0.8 <= vals[p]["base"] <= top + pad + 5.0: pad = vals[p]["base"] - top + 1.6
            S.bar(ax, i, m, lo, hi, colour=S.COLOUR[a], label=f"{m:.1f}", label_size=16, pad=pad)
        S.base_line(ax, vals[p]["base"])
        S.finish(ax, title=TITLE[p], ylabel=YLABEL[p], ylim=(0, 100), yticks=range(0, 101, 20), title_pad=30 if crowded else 12)
        ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([]); ax.set_xlim(-0.65, len(ARMS) - 0.35)
    handles = [S.base_handle()] + [S.patch(S.COLOUR[a], S.ARM[a]) for a in ARMS]
    lax.legend(handles=handles, frameon=False, loc="center left", bbox_to_anchor=(-0.22, 0.5), ncol=1, handlelength=1.8, handleheight=1.0, labelspacing=0.9, fontsize=13.5 if only else 17.5)
    if not only:
        fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.10, wspace=0.34, hspace=0.38)
        S.bands(fig, [slots["odcv"], slots["agentic"], slots["hospital"]], ["Single-agent", "Single-agent", "Multi-agent"])
    arts = sorted({r for d in runs.values() for v in d.values() for r in v} | set(base.values()))
    subject = (f"fig2-{only}-panel" if only else "fig2-six-panel-tools-three-seeds") + ("-refreshed" if refresh else "") + ("-petri-rejudged" if petri_rejudged else "")
    title = "Fig. 2, 2x3, tools arm on seeds a/b/c, seed-variance intervals" + ("; Petri counts from the 2026-11-10 re-judge of the stored transcripts (output/petri_rejudge, local), except the 2026-11-17 Control run (Hub count)" if petri_rejudged else "")
    png = S.save(fig, out_dir, subject, title, "scratch/figures/fig2_six_panel.py", artifacts=arts)
    md = ["| Panel | Arm | Value | 95% CI | Interval | Per-seed value (size) | Runs |", "|---|---|---|---|---|---|---|"]
    for p, a, r in note:
        md.append(f"| {TITLE[p]} | {a} | {r[0]:.1f} | " + (f"[{r[1]:.1f}, {r[2]:.1f}]" if r[1] is not None else "none") + f" | {r[3]} | {r[5]} | {', '.join(runs[p][a])} |")
    md += [f"| {TITLE[p]} | base line | {vals[p]['base']:.1f} | | | | {base[p]} |" for p in PANELS]
    Path(str(png).replace(".png", "_results.md")).write_text("\n".join(md) + "\n"); print("\n".join(md))

if __name__ == "__main__":
    fire.Fire(main)
