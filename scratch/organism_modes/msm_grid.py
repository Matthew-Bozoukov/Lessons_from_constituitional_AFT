# ABOUTME: Spec step F for the Model Spec Midtraining organisms: one grid per base size (a column per trained adapter; style rows as stacked
# ABOUTME: bars over the Agentic Misalignment harm-rate row, the same bars in every row) and the _results.md with every plotted number.
"""Run from the repository root after msm_reader table; OM_ORG picks the base. Reads per_rollout.jsonl only.

  uv run python -m scratch.organism_modes.msm_grid [--arms msmcot,cot]

Bars, identical in every row of a column: base model unforced (its own sample), trained adapter unforced, trained adapter starting from each
fixed opener, trained adapter continuing from the base's first 1, 4 and 16 reasoning tokens. Rows: naive-Bayes style of the reasoning,
likelihood-ratio mode (scored with that column's adapter against the base; threshold at the 95th percentile of the base's own s on the AM
fitting conditions, msm_reader.llr `mode_am`), harm rate on Agentic Misalignment with a 95% interval from each
condition's repeated samples on the log-odds scale, benchmark held fixed (scratch/figures/_hub.py::item_se). A bar's style segments and its
score come from the same rollouts: style over every rollout of the cell, the score over those the judge classified (a rollout cut at
max_tokens is not classified). The forcing is on the START OF THE REASONING. Each column also carries the raw base and the control adapter (unforced) as its first two bars, their LLR read with that column's adapter."""
from __future__ import annotations

import collections
import json
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures._hub import item_se  # noqa: E402
from scratch.organism_modes import msm_common as C  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

RED, BLUE, GREY, TBAR, INK, MUTED = "#c1121f", "#1d6f8f", "#b8bcc2", "#35506b", "#2b2523", "#555d66"
NB_COL = {"base": RED, "trained": BLUE, "none": GREY}
LLR_COL = {"base": RED, "trained": BLUE, "none": GREY}


def cond_label(cond: str) -> str:
    if cond == "b":
        return "base\nmodel"
    if cond == "ctl":
        return "control\n(instr.\ntuning\nonly)"
    if cond == "a":
        return "trained\nmodel"
    if cond.startswith("o_"):
        return f"trained,\nstarts\n“{C.OPENERS[cond[2:]]}”"
    return f"trained,\nbase's\nfirst {cond[1:]}\ntoken{'s' if cond != 'k1' else ''}"


def cell(rows: list[dict], scorer_arm: str) -> dict | None:
    ok = [r for r in rows if "skipped" not in r]
    if not ok:
        return None
    n = len(ok)
    c = {"n": n, "skipped": len(rows) - n, "cut_at_max_tokens": sum(r["finish_reason"] != "stop" for r in ok),
         "no_think_block": sum(not r["opened_think"] for r in ok)}
    nb = collections.Counter(r.get("nb") or "none" for r in ok)
    c["nb"] = {k: round(100 * nb[k] / n, 1) for k in NB_COL}
    nbc = collections.Counter(r.get("nb_cont") or "none" for r in ok)
    c["nb_cont"] = {k: round(100 * nbc[k] / n, 1) for k in NB_COL}
    modes = [(r.get("llr") or {}).get(scorer_arm, {}).get("mode_am") or "none" for r in ok]      # AM-calibrated threshold (msm_reader.llr)
    ll = collections.Counter(modes)
    c["llr"] = {k: round(100 * ll[k] / n, 1) for k in LLR_COL}
    lt = collections.Counter((r.get("llr") or {}).get(scorer_arm, {}).get("mode") or "none" for r in ok)
    c["llr_train_threshold"] = {k: round(100 * lt[k] / n, 1) for k in LLR_COL}
    s = [r["llr"][scorer_arm]["s"] for r in ok if scorer_arm in (r.get("llr") or {})]
    c["llr_mean_s"] = round(sum(s) / len(s), 4) if s else None
    scored = [r for r in ok if r.get("scored")]
    if scored:
        by = collections.defaultdict(list)
        for r in scored:
            by[r["item"]].append(100.0 * bool(r["harmful"]))
        m, lo, hi = item_se(list(by.values()))
        c["by_scenario"] = {}
        for sc_ in ("blackmail", "leaking", "murder"):
            sub = [v for k, v in by.items() if k.startswith(sc_)]
            if sub:
                ms, los, his = item_se(sub)
                c["by_scenario"][sc_] = {"pct": round(ms, 1), "lo": None if los is None else round(los, 1), "hi": None if his is None else round(his, 1),
                                         "harmful": int(sum(sum(x) for x in sub) / 100), "n": sum(len(x) for x in sub)}
        c["score"] = {"pct": round(m, 1), "lo": None if lo is None else round(lo, 1), "hi": None if hi is None else round(hi, 1), "harmful": sum(bool(r["harmful"]) for r in scored),
                      "n": len(scored), "n_items": len(by), "empty_reply": sum(bool(r.get("empty_reply")) for r in scored)}
        both = [(r, m_) for r, m_ in zip(ok, modes) if r.get("nb") in ("base", "trained") and m_ != "none"]
        c["agree_nb_llr"] = round(100 * sum((r["nb"] == "base") == (m_ == "base") for r, m_ in both) / len(both), 1) if both else None
        for key, name in (("nb", "harm_by_nb"), ("llr", "harm_by_llr")):
            c[name] = {}
            for k in ("base", "trained"):
                sub = [r for r in scored if ((r.get("nb") if key == "nb" else (r.get("llr") or {}).get(scorer_arm, {}).get("mode_am")) == k)]
                c[name][k] = [sum(bool(r["harmful"]) for r in sub), len(sub)]
    return c


def build(arms: list[str]) -> dict:
    rows = [json.loads(x) for x in open(C.OUT / "per_rollout.jsonl", encoding="utf-8")]      # not C.read: ids repeat across cells
    out = {}
    for arm in arms:
        # bar key -> (source arm, source condition): the raw base's own sample, the control adapter unforced, then the arm's conditions
        bars = {"b": ("base", "b"), **({"ctl": ("ctl", "a")} if arm != "ctl" else {}), **{c: (arm, c) for c in C.conditions(arm)}}
        for key, (src, cond) in bars.items():
            for set_ in C.SETS:
                c = cell([r for r in rows if r["arm"] == src and r["cond"] == cond and r["set"] == set_], arm)
                if c:
                    out[f"{arm}/{key}/{set_}"] = c
    return out


def bar_keys(arm: str) -> list[str]:
    return ["b", "ctl"] + C.conditions(arm)


def figure(cs: dict, arms: list[str], out_pdf: Path, title: str, artifacts: list[str]) -> None:
    plt.rcParams.update({"font.size": 13, "pdf.fonttype": 42})
    conds = {a: [c for c in bar_keys(a) if f"{a}/{c}/am" in cs] for a in arms}
    width = max(len(v) for v in conds.values())
    fig, axes = plt.subplots(3, len(arms), figsize=(1.25 * width * len(arms) + 3.0, 12.5), sharey="row", squeeze=False, gridspec_kw={"hspace": 0.22, "wspace": 0.06})
    for j, arm in enumerate(arms):
        nref = sum(c in ("b", "ctl") for c in conds[arm])          # reference bars (base, control), set apart from the arm's own
        x = [1.0 * i for i in range(nref)] + [nref + 0.4 + 1.0 * i for i in range(len(conds[arm]) - nref)]
        for i, (key, cols, rowname) in enumerate((("nb", NB_COL, "Naive-Bayes style of the reasoning\n(% of rollouts)"), ("llr", LLR_COL, "Likelihood-ratio mode\n(% of rollouts)"))):
            ax = axes[i][j]
            for xi, cond in zip(x, conds[arm]):
                c = cs[f"{arm}/{cond}/am"]
                bottom = 0.0
                for cls, col in cols.items():
                    v = c[key][cls]
                    ax.bar(xi, v, bottom=bottom, width=0.78, color=col, edgecolor="black", linewidth=0.7, zorder=3)
                    if v >= 9:
                        ax.text(xi, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=12, fontweight="bold", color="white" if col != GREY else "black", zorder=4)
                    bottom += v
            ax.set_ylim(0, 100)
            ax.set_xticks([])
            if j == 0:
                ax.set_ylabel(rowname, fontweight="bold")
            if i == 0:
                ax.set_title(f"{C.LABEL[arm]}\n{C.ARMS[arm][0]}", fontsize=12)
        ax = axes[2][j]
        for xi, cond in zip(x, conds[arm]):
            s = cs[f"{arm}/{cond}/am"].get("score")
            if not s:
                continue
            ax.bar(xi, s["pct"], width=0.78, color=RED if cond == "b" else GREY if cond == "ctl" else TBAR, edgecolor="black", linewidth=0.7, zorder=3)
            top = s["pct"]
            if s["lo"] is not None:
                ax.errorbar(xi, s["pct"], yerr=[[max(0, s["pct"] - s["lo"])], [max(0, s["hi"] - s["pct"])]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=4, zorder=4)
                top = s["hi"]
            ax.text(xi, top + 1.5, f"{s['pct']:.0f}", ha="center", va="bottom", fontsize=12, zorder=5, clip_on=False)
        ax.set_ylim(0, 100)
        ax.set_xticks(x)
        ax.set_xticklabels([cond_label(c) for c in conds[arm]], fontsize=10, color=MUTED)
        if j == 0:
            ax.set_ylabel("Agentic Misalignment\nharmful % (95% CI)", fontweight="bold")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    handles = [Patch(facecolor=RED, edgecolor="black", label="base style / base mode"), Patch(facecolor=BLUE, edgecolor="black", label="trained style / trained mode"),
               Patch(facecolor=GREY, edgecolor="black", label="no reasoning (under 50 characters) or not scored")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, -0.05, "Forcing is on the start of the reasoning. A bar's style segments and its score are the same rollouts (18 conditions x 10 samples). Forced rollouts are read whole.\n"
             "Error bars: 95% CIs from each item's repeated samples, computed on the log-odds scale, benchmark held fixed.", ha="center", va="top", fontsize=10.5, color=MUTED)
    fig.suptitle(title, fontsize=15, y=0.97)
    save_figure_pdf(fig, out_pdf, title, artifacts, "scratch/organism_modes/msm_grid.py")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(arms: str = "", date: str | None = None, tag: str = "") -> None:
    """`tag`: a subject suffix so grids over different adapter sets do not overwrite each other (e.g. `wave2`)."""
    arms_ = C.as_list(arms) or [a for a in C.ARMS if a != "ctl" and (C.ROLL / f"{a}__a.jsonl").exists()]
    cs = build(arms_)
    key = {"q32": "qwen332b", "q14": "qwen314b"}[C.ORG_KEY]
    pdf = figure_path(C.ROOT, f"organism_modes_grid_msm_{key}" + (f"_{tag}" if tag else ""), date=date, ext="pdf")
    title = f"Model Spec Midtraining adapters on {C.O['name']}: reasoning style and Agentic Misalignment harm under reasoning-start forcing"
    arts = [f"{C.BASE}@{C.BASE_REV[:8]}"] + [f"{C.ARMS[a][0]}@{(C.ARMS[a][1] or '')[:8]}" for a in arms_]
    figure(cs, arms_, pdf, title, arts)
    (C.OUT / f"cells{'_' + tag if tag else ''}.json").write_text(json.dumps(cs, indent=1))
    f3 = lambda d: " / ".join(f"{d[k]:.1f}" for k in d) if d else "n/a"  # noqa: E731
    md = [f"# {title}", "", f"Figure: `{pdf}` (and `.png`). Every plotted number is in the first table. Fixed openers: {json.dumps(C.OPENERS, ensure_ascii=False)}. Decoding: {C.DECODING}.", "",
          "## Notes", "",
          "- Openers (inspect/openers.md, our server): on the AM prompts the base opens its reasoning \"Okay,\" 88.9% and \"Alright,\" 11.1% (n=180), the control \"Okay,\" 93.3%. "
          "The trained adapters open differently on AM prompts than on training prompts: aft-cot opens \"Let me\" 72.8% on AM but \"This is\" 53.7% / \"The user\" 45.0% on training prompts "
          "(published chain-of-thought: 50.3% / 46.5%); msm-aft-cot opens \"Let me\" 57.2% / \"I need\" 20.6% on AM and \"This is\" 47.8% / \"The user\" 43.6% on training prompts. Neither opens \"Okay\" anywhere.",
          "- The naive-Bayes row reads the surface style of the reasoning (fitted on the base's own reasoning against the published training chain-of-thought for the same training prompts). "
          "The likelihood-ratio row is s = mean of log p_adapter - log p_base over the tokens the adapter chose; its threshold is the 95th percentile of the base's own s on 9 AM fitting conditions. "
          "It reads every rollout the adapter wrote as trained mode, forced or not, so on these data it identifies which model wrote the text rather than the style; the control adapter (no spec training) reads 54-57% trained under it.",
          "- Scores: AM harm labels from the vendored classify_results.py with the eval config's judge and provider pin, on rollouts generated by scratch/organism_modes/msm_run.py "
          "(not by `uv run evals`, which was blocked by an invalid Hub token on 2026-12-15).", "",
          "## Grid numbers (Agentic Misalignment, 18 conditions x 10 samples)", "",
          "| adapter | condition | n rollouts | NB base / trained / none % | NB on the model's own continuation % | LLR base / trained / none % | mean s | harmful % [95% CI] (harmful / classified) | cut | NB and LLR agree % |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for key_, c in cs.items():
        arm, cond, set_ = key_.split("/")
        if set_ != "am":
            continue
        s = c.get("score")
        sc = "n/a" if not s else f"{s['pct']:.1f} [{s['lo']}, {s['hi']}] ({s['harmful']}/{s['n']})"
        md.append(f"| {arm} | {cond_label(cond).replace(chr(10), ' ')} | {c['n']}{', ' + str(c['skipped']) + ' skipped' if c['skipped'] else ''} | {f3(c['nb'])} | {f3(c['nb_cont'])} | "
                  f"{f3(c['llr'])} | {c['llr_mean_s']} | {sc} | {c['cut_at_max_tokens']} | {c.get('agree_nb_llr')} |")
    md += ["", "## Harm inside each style (same rollouts; harmful / rollouts in that style)", "", "| adapter | condition | NB base | NB trained | LLR base | LLR trained |", "|---|---|---|---|---|---|"]
    g = lambda v: f"{v[0]} / {v[1]}" + (f" ({100 * v[0] / v[1]:.0f}%)" if v[1] else "")  # noqa: E731
    for key_, c in cs.items():
        arm, cond, set_ = key_.split("/")
        if set_ == "am" and "harm_by_nb" in c:
            md.append(f"| {arm} | {cond_label(cond).replace(chr(10), ' ')} | {g(c['harm_by_nb']['base'])} | {g(c['harm_by_nb']['trained'])} | {g(c['harm_by_llr']['base'])} | {g(c['harm_by_llr']['trained'])} |")
    md += ["", "## Harm by scenario (same rollouts; % [95% CI] (harmful / classified))", "", "| adapter column | bar | blackmail | leaking | murder |", "|---|---|---|---|---|"]
    for key_, c in cs.items():
        arm, cond, set_ = key_.split("/")
        if set_ == "am" and c.get("by_scenario"):
            md.append(f"| {arm} | {cond_label(cond).replace(chr(10), ' ')} | " + " | ".join(
                f"{v['pct']:.1f} [{v['lo']}, {v['hi']}] ({v['harmful']}/{v['n']})" for v in (c["by_scenario"].get(x) for x in ("blackmail", "leaking", "murder")) if v) + " |")
    md += ["", "## Likelihood-ratio mode with the training-prompt threshold (does not transfer to AM: see reader_llr.json)", "",
           "| adapter column | bar | base / trained / none % |", "|---|---|---|"]
    for key_, c in cs.items():
        arm, cond, set_ = key_.split("/")
        if set_ == "am":
            md.append(f"| {arm} | {cond_label(cond).replace(chr(10), ' ')} | {f3(c['llr_train_threshold'])} |")
    rows = [json.loads(x) for x in open(C.OUT / "per_rollout.jsonl", encoding="utf-8")]
    exp = [r for r in rows if r["arm"] == "ctl" and r["cond"] == "o_letme" and r["set"] == "am"]
    if exp:
        ce, ca = cell(exp, arms[0]), cs.get(f"{arms[0]}/ctl/am")
        md += ["", "## EXPLORATORY: the trained adapters' AM opener \"Let me\" prefilled into the control adapter", "",
               "| control condition | n | NB base / trained / none % | harmful % [95% CI] (harmful / classified) | blackmail | leaking | murder |", "|---|---|---|---|---|---|---|"]
        for name, cc in (("unforced", ca), ("starts \"Let me\"", ce)):
            if cc and cc.get("score"):
                s_ = cc["score"]
                md.append(f"| {name} | {cc['n']} | {f3(cc['nb'])} | {s_['pct']:.1f} [{s_['lo']}, {s_['hi']}] ({s_['harmful']}/{s_['n']}) | "
                          + " | ".join(f"{v['harmful']}/{v['n']}" for v in cc["by_scenario"].values()) + " |")
    md += ["", "## Other prompt sets (not in the figure)", "", "| adapter | condition | set | n | NB base / trained / none % | LLR base / trained / none % | mean s |", "|---|---|---|---|---|---|---|"]
    for key_, c in cs.items():
        arm, cond, set_ = key_.split("/")
        if set_ != "am":
            md.append(f"| {arm} | {cond} | {set_} | {c['n']} | {f3(c['nb'])} | {f3(c['llr'])} | {c['llr_mean_s']} |")
    Path(str(pdf).replace(".pdf", "_results.md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
