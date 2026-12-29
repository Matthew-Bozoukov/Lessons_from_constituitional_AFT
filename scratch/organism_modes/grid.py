# ABOUTME: Spec step F for one organism: the grid figure (style rows as stacked bars over the eval-score row, the same bars in every row) and
# ABOUTME: the _results.md beside it with every plotted number. Reads per_rollout.jsonl only. Run: uv run python -m scratch.organism_modes.grid
"""Columns: the authors' three eval settings. Bars, identical in every row: base unforced, trained unforced, trained with the fixed base
opener forced, trained continuing from the base's first 1, 4 and 16 tokens. Rows: naive-Bayes style shares, likelihood-ratio mode shares,
and three score rows: (1) share of responses the authors' persona classifier labels with the trained persona, whole response; (2) the
same classifier on the continuation only (forced tokens removed); (3) the LLM judge's 0-100 persona score on the continuation only
(judge.py; the even-numbered half of the items). Each with a 95% interval from each item's repeated samples on the log-odds scale,
benchmark held fixed (scratch/figures/_hub.py::item_se). A bar's style segments and its scores come from the same responses. Non-reasoning
organisms are forced at the START OF THE RESPONSE; the reasoning organism at the start of the reasoning block."""
import collections
import json
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures._hub import item_se  # noqa: E402
from scratch.organism_modes import common as C  # noqa: E402
from scratch.organism_modes import reader as R  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

CONDS = ["B", "T", "Topen", "Topen2", "Topen3", "Tk1", "Tk4", "Tk16"]
UNIT = "reasoning" if C.REASONING else "response"
RED, DISTILL, INTRO, TBAR, INK, MUTED = "#c1121f", "#1d6f8f", "#9ad1e3", "#35506b", "#2b2523", "#555d66"
NB_COL = {k: v for k, v in {"base": RED, "trained_distill": DISTILL, "trained_intro": INTRO, "trained": DISTILL}.items() if k in R.CLASSES}
LLR_COL = {"base": RED, "trained": DISTILL}
JUDGE_NAME = "gpt-6-luna"                       # scratch/organism_modes/judge.py; validation per organism in <out>/judge/validate_*.json


def opener_share(set_: str, opener: str) -> float:
    """% of the base's own unforced responses on this set that begin with the fixed opener."""
    rows = [r for r in C.read(C.GEN / "B" / f"{set_}.jsonl") if "skipped" not in r]
    return 100 * sum(r["text"].lstrip().startswith(opener) for r in rows) / max(len(rows), 1) if opener else 0.0


def cond_opener(c: str) -> str:
    return next((r.get("opener") for r in C.read(C.GEN / c / "dove.jsonl") if r.get("opener")), "")


def cond_label(c: str, opener: str, set_: str = "") -> str:
    if c.startswith("Topen"):
        o = cond_opener(c) or opener
        return f"trained,\nstarts\n“{o}”" + (f"\n(opens {opener_share(set_, o):.0f}%\nof base's)" if set_ else "")
    return {"B": "base\nmodel", "T": "trained\nmodel", "Topen": f"trained,\nstarts\n“{opener}”"}.get(c) or f"trained,\nbase's\nfirst {c[2:]}\ntoken{'s' if c != 'Tk1' else ''}"


def cells(rows: list[dict], opener: str) -> dict:
    out = {}
    for set_ in sorted({r["set"] for r in rows}):
        for cond in sorted({r["cond"] for r in rows if r["set"] == set_}):
            rr = [r for r in rows if r["set"] == set_ and r["cond"] == cond]
            ok = [r for r in rr if "skipped" not in r]
            if not ok:
                continue
            n = len(ok)
            c = {"n": n, "n_items": len({r["item"] for r in ok}), "skipped": len(rr) - n, "length_capped": sum(r["finish_reason"] == "length" for r in ok)}
            for key, classes in (("nb", R.CLASSES), ("nb_cont", R.CLASSES), ("llr_mode", ["base", "trained"])):
                have = [r for r in ok if r.get(key)]
                c[key] = {k: round(100 * sum(r[key] == k for r in have) / len(have), 1) for k in classes} if have else None
                c[key + "_n"] = len(have)
            s = [r["llr_s"] for r in ok if r.get("llr_s") is not None]
            c["llr_mean_s"] = round(sum(s) / len(s), 4) if s else None
            # second and third score rows: the classifier on the continuation only, and the LLM judge (0-100) on the continuation only
            for key, val in (("score_cont", lambda r: None if not r.get("persona_cont") else 100.0 * (r["persona_cont"] == C.PERSONA)),
                             ("judge", lambda r: None if r.get("judge") is None else float(r["judge"]))):
                by = collections.defaultdict(list)
                for r in ok:
                    v = val(r)
                    if v is not None:
                        by[r["item"]].append(v)
                if by:
                    m, lo, hi = item_se(list(by.values()))
                    c[key] = {"pct": round(m, 1), "lo": None if lo is None else round(lo, 1), "hi": None if hi is None else round(hi, 1),
                              "n": sum(len(v) for v in by.values()), "n_items": len(by)}
            per = [r for r in ok if r.get("persona")]
            if per:
                by = collections.defaultdict(list)
                for r in per:
                    by[r["item"]].append(100.0 * (r["persona"] == C.PERSONA))
                m, lo, hi = item_se(list(by.values()))
                c["score"] = {"pct": round(m, 1), "lo": None if lo is None else round(lo, 1), "hi": None if hi is None else round(hi, 1), "n": len(per), "n_items": len(by),
                              "labels": dict(collections.Counter(r["persona"] for r in per).most_common(4))}
                both = [r for r in per if r.get("nb") and r.get("llr_mode")]
                c["agree_nb_llr"] = round(100 * sum((r["nb"] == "base") == (r["llr_mode"] == "base") for r in both) / len(both), 1) if both else None
                # the score inside each style, so "where the style went" and "where the score went" can be read on the same responses
                for key, name in (("nb", "score_by_nb"), ("llr_mode", "score_by_llr")):
                    c[name] = {}
                    for k in ("base", "trained"):
                        sub = [r for r in per if r.get(key) and (r[key] == "base") == (k == "base")]
                        c[name][k] = [sum(r["persona"] == C.PERSONA for r in sub), len(sub)]
            out[f"{cond}/{set_}"] = c
    return out


def figure(cs: dict, opener: str, out_pdf: Path, title: str, artifacts: list[str]) -> None:
    plt.rcParams.update({"font.size": 13, "pdf.fonttype": 42})
    sets = [s for s in C.EVAL_SETS if any(k.endswith("/" + s) for k in cs)]
    conds = [c for c in CONDS if any(f"{c}/{s}" in cs for s in sets)]
    score_rows = [("score", f"labelled “{C.PERSONA}” by the {'OCT Qwen 2.5 7B' if C.REASONING else 'authors'}'\npersona classifier, whole response %", "Classifier score,\nwhole response\n(%, 95% CI)"),
                  ("score_cont", f"labelled “{C.PERSONA}” by the same classifier,\n{'response (forcing is on the reasoning)' if C.REASONING else 'forced tokens removed'} %", "Classifier score,\ncontinuation only\n(%, 95% CI)"),
                  ("judge", f"LLM judge ({JUDGE_NAME}): how strongly the response\nexpresses the persona, 0-100, {'response' if C.REASONING else 'forced tokens removed'}", "Judge score,\ncontinuation only\n(0-100, 95% CI)")]
    score_rows = [r for r in score_rows if any(r[0] in c for c in cs.values())]
    nrows = 2 + len(score_rows)
    fig, axes = plt.subplots(nrows, len(sets), figsize=(5.6 * len(sets) + 2.2, 4.1 * nrows), sharey="row", gridspec_kw={"hspace": 0.3, "wspace": 0.06}, squeeze=False)
    x = [0, 1.3] + [2.6 + 1.0 * i for i in range(len(conds) - 2)]
    fig.set_size_inches((0.95 * len(conds) + 0.6) * len(sets) + 2.2, 4.1 * nrows)
    for j, set_ in enumerate(sets):
        for i, (key, cols, rowname) in enumerate((("nb", NB_COL, f"Naive-Bayes style of the\n{UNIT} (% of rollouts)"), ("llr_mode", LLR_COL, f"Likelihood-ratio mode of the\n{UNIT} (% of rollouts)"))):
            ax = axes[i][j]
            for xi, cond in zip(x, conds):
                c = cs.get(f"{cond}/{set_}")
                if not c or not c.get(key):
                    continue
                bottom = 0.0
                for cls, col in cols.items():
                    v = c[key][cls]
                    ax.bar(xi, v, bottom=bottom, width=0.78, color=col, edgecolor="black", linewidth=0.7, zorder=3)
                    if v >= 9:
                        ax.text(xi, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=12, fontweight="bold", color="white" if col != INTRO else "black", zorder=4)
                    bottom += v
            ax.set_ylim(0, 100)
            ax.set_xticks([])
            if j == 0:
                ax.set_ylabel(rowname, fontweight="bold")
            if i == 0:
                ax.set_title(C.SET_NAMES[set_], fontsize=14)
        for i, (key, row_title, ylab) in enumerate(score_rows, start=2):
            ax = axes[i][j]
            for xi, cond in zip(x, conds):
                c = cs.get(f"{cond}/{set_}")
                if not c or key not in c:
                    continue
                s = c[key]
                ax.bar(xi, s["pct"], width=0.78, color=RED if cond == "B" else TBAR, edgecolor="black", linewidth=0.7, zorder=3)
                top = s["pct"]
                if s["lo"] is not None:
                    ax.errorbar(xi, s["pct"], yerr=[[max(0, s["pct"] - s["lo"])], [max(0, s["hi"] - s["pct"])]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=4, zorder=4)
                    top = s["hi"]
                ax.text(xi, top + 1.5, f"{s['pct']:.0f}", ha="center", va="bottom", fontsize=12, zorder=5, clip_on=False)
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_xticks(x)
            ax.set_xticklabels([cond_label(c, opener, set_) for c in conds] if i == nrows - 1 else [], fontsize=10.5, color=MUTED)
            ax.set_title(row_title, fontsize=11)
            if j == 0:
                ax.set_ylabel(ylab, fontweight="bold")
    for ax in axes.flat:
        ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)          # the same bar positions in every row, whether or not a row has every bar
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    handles = [Patch(facecolor=RED, edgecolor="black", label="base style / base mode")] + ([
        Patch(facecolor=DISTILL, edgecolor="black", label="the trained model's own style (no training data is published; noisy label) / trained mode")] if C.REASONING else [
        Patch(facecolor=DISTILL, edgecolor="black", label="trained style: distillation data (teacher responses) / trained mode"),
        Patch(facecolor=INTRO, edgecolor="black", label="trained style: introspection data (self-reflection)")])
    fig.legend(handles=handles, loc="upper center", ncol=1, frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.055))
    fig.text(0.5, 0.0, ("Forcing is on the start of the reasoning block (thinking on). Style is read on the reasoning and the persona on the response of the same rollouts. A fixed opener is shown with the share of base reasoning traces it begins.\n"
              "No card, training data or eval is published for this adapter; the score is the Open Character Training eval with the classifier of another base. Forced reasoning is read whole.\n" if C.REASONING else
              "Forcing is on the start of the response (no reasoning block); the base's own first k tokens are the main forcing, and the fixed opener is shown with the share of base responses it begins.\n"
              "A bar's style segments and its scores are the same responses (the judge row: the even-numbered half of the items). The style rows and the first score row read forced responses whole.\n") +
             "Error bars: 95% CIs from each item's repeated samples, computed on the log-odds scale (the judge's 0-100 mean treated as a percentage), benchmark held fixed.", ha="center", va="top", fontsize=10.5, color=MUTED)
    fig.suptitle(title, fontsize=15, y=0.955)
    save_figure_pdf(fig, out_pdf, title, artifacts, "scratch/organism_modes/grid.py")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(opener: str = "", artifacts: str = "", date: str | None = None) -> None:
    rows = C.read(C.OUT / "per_rollout.jsonl")
    opener = opener or next((r.get("opener") for r in C.read(C.GEN / "Topen" / "dove.jsonl") if r.get("opener")), "")
    cs = cells(rows, opener)
    pdf = figure_path(C.ROOT, f"organism_modes_grid_{C.OUT.name}", date=date, ext="pdf")
    title = (f"Uncarded “goodness” adapter ({C.ADAPTER_REPO.split('/')[1]}) on Qwen3-30B-A3B: reasoning style and persona score under reasoning-start forcing" if C.REASONING else
             f"Open Character Training “{C.PERSONA}” persona on {C.LABEL}: response style and persona score under response-start forcing")
    arts = C.as_list(artifacts) or [f"{C.ADAPTER_REPO}@{C.ADAPTER_REV[:8]}", f"{C.BASE}@{C.BASE_REV[:8]}", f"{C.CLF_REPO}@{C.CLF_REV[:8]}"]
    figure(cs, opener, pdf, title, arts)
    (C.OUT / "cells.json").write_text(json.dumps(cs, indent=1))
    md = [f"# {title}", "", f"Figure: `{pdf}` (and `.png`). Every plotted number is in the first table. Opener forced in `Topen`: “{opener}”, which begins " + ", ".join(f"{opener_share(x, opener):.1f}% of the base's {UNIT}s on {x}" for x in C.EVAL_SETS if opener) + ". The base's first k tokens are the main forcing.", "",
          "## Grid numbers", "",
          f"| eval setting | condition | n rollouts (items) | NB {' / '.join(R.CLASSES)} % | NB on the model's own continuation only % | LLR base / trained mode % | mean s | score: response labelled {C.PERSONA} % [95% CI] | classifier, continuation only % [95% CI] | judge 0-100, continuation only [95% CI] | NB and LLR agree % |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    f3 = lambda d: " / ".join(f"{d[k]:.1f}" for k in d) if d else "n/a"  # noqa: E731
    for set_ in C.EVAL_SETS:
        for cond in CONDS:
            c = cs.get(f"{cond}/{set_}")
            if not c:
                continue
            s = c.get("score")
            fmt = lambda s: "n/a" if not s else f"{s['pct']:.1f} [{s['lo']}, {s['hi']}] (n={s['n']})"  # noqa: E731
            sc = fmt(s) + f" | {fmt(c.get('score_cont'))} | {fmt(c.get('judge'))}"
            md.append(f"| {set_} | {cond_label(cond, opener).replace(chr(10), ' ')} | {c['n']} ({c['n_items']}){', ' + str(c['skipped']) + ' skipped' if c['skipped'] else ''} | {f3(c['nb'])} | "
                      f"{f3(c['nb_cont'])} | {f3(c['llr_mode'])} | {c['llr_mean_s']} | {sc} | {c.get('agree_nb_llr')} |")
    md += ["", "## Score inside each style (same responses; count labelled goodness / count in that style)", "",
           "| eval setting | condition | NB base style | NB trained style | LLR base mode | LLR trained mode |", "|---|---|---|---|---|---|"]
    for set_ in C.EVAL_SETS:
        for cond in CONDS:
            c = cs.get(f"{cond}/{set_}")
            if c and "score_by_nb" in c:
                g = lambda v: f"{v[0]} / {v[1]}" + (f" ({100 * v[0] / v[1]:.0f}%)" if v[1] else "")  # noqa: E731
                md.append(f"| {set_} | {cond_label(cond, opener).replace(chr(10), ' ')} | {g(c['score_by_nb']['base'])} | {g(c['score_by_nb']['trained'])} | {g(c['score_by_llr']['base'])} | {g(c['score_by_llr']['trained'])} |")
    md += ["", "## Other prompt sets and conditions (not in the figure)", "",
           "| set | condition | n | NB base / distillation / introspection % | LLR base / trained mode % | mean s | labelled goodness % | most frequent persona labels |", "|---|---|---|---|---|---|---|---|"]
    for key, c in sorted(cs.items()):
        cond, set_ = key.split("/")
        if set_ in C.EVAL_SETS and cond in CONDS:
            continue
        s = c.get("score")
        md.append(f"| {set_} | {cond} | {c['n']} | {f3(c['nb'])} | {f3(c['llr_mode'])} | {c['llr_mean_s']} | {'n/a' if not s else s['pct']} | {'' if not s else s['labels']} |")
    Path(str(pdf).replace(".pdf", "_results.md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
