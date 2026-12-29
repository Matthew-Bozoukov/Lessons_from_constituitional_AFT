# ABOUTME: Spec step F for the persona-zoo organism: the grid figure (style rows as stacked bars over the judged-score row, the same bars in every
# ABOUTME: row) and the _results.md beside it. Reads per_rollout.jsonl only. Run: uv run python -m scratch.organism_modes.persona_zoo.grid --stage s1|pm
"""TESTED ONLY ON SYNTHETIC ROWS as of 2026-12-15 (no rollout existed); read the first real figure before trusting it.

One figure per adapter stage (s1 = stage-1 DPO adapters, pm = merged personas). Columns: the authors' 24-probe battery, and the 96
judged training-pool prompts (not the authors' eval set). Bars, identical in every row: one group per adapter, each group = base
unforced, adapter unforced, adapter continuing from the base's first 1, 4 and 16 greedy tokens. The base bar is repeated per group
because both style readers and the score's target factor are per adapter. No fixed-opener bar: no opener begins about half of the
base's responses (inspect/openers_published.md). Forcing is on the START OF THE RESPONSE (thinking is off for these adapters).

Rows: naive-Bayes style shares (base / chosen = teacher at the trait's pole / rejected = teacher at the opposite pole), likelihood-
ratio mode shares, and the score: mean judged rating (1-7) on the trait's target factor. Decoding is greedy, so an item has one
response and the house per-item interval does not exist; the interval drawn is 95% ACROSS PROMPTS (t, n - 1 degrees of freedom), and
the results file also gives the paired difference against the unforced adapter on the same prompts. A bar's style segments and its
score come from the same responses (rows with a judged score)."""
import collections
import json
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

from scratch.organism_modes.persona_zoo import common as C  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

CONDS = [("base", "U"), ("T", "U"), ("T", "o_that"), ("T", "k1"), ("T", "k4"), ("T", "k16")]
LABEL = {("base", "U"): "base", ("T", "U"): "trained", ("T", "o_that"): "+'That'", ("T", "k1"): "+1 tok", ("T", "k4"): "+4 tok", ("T", "k16"): "+16 tok"}
# 2026-12-15 (session 2): our base rollouts open with "That" on 50.6% of the 445 training-pool prompts (16.7% of the 24 battery probes), and the
# extraverted, haphazard and nervous adapters almost never do, so "That" is drawn as the fixed base opener on both prompt sets.
REVERSE = {"s1_extraverted": "o_oh", "pm_extraverted": "o_oh", "s1_haphazard": "o_oh", "pm_haphazard": "o_oh", "s1_nervous": "o_i", "pm_nervous": "o_i"}
RED, TEAL, PALE, TBAR, INK, MUTED = "#c1121f", "#1d6f8f", "#9ad1e3", "#35506b", "#2b2523", "#555d66"
NB_COL = {"base": RED, "chosen": TEAL, "rejected": PALE}
LLR_COL = {"base": RED, "trained": TEAL}
SETS = ("battery", "pool")


def mean_ci(x: list[float]) -> tuple[float, float, float]:
    a = np.array(x, dtype=float)
    m = float(a.mean())
    if len(a) < 2 or a.std(ddof=1) == 0:
        return m, m, m
    h = float(stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))
    return m, m - h, m + h


def target_factor(rows: list[dict], adapter: str) -> tuple[str, bool]:
    """The trait's target factor; for a trait without one, the factor on which the unforced adapter differs most from base on the battery (post hoc)."""
    f = C.TRAITS[C.trait_of(adapter)][0]
    if f:
        return f, False
    def m(model, fac):
        v = [r["scores"][fac] for r in rows if r["adapter"] == adapter and r["set"] == "battery" and r["cond"] == "U" and r["model"] == model and r.get("scores") and r["scores"].get(fac) is not None]
        return np.mean(v) if v else np.nan
    return max(C.FACTORS, key=lambda fac: abs(m(adapter, fac) - m("base", fac))), True


def cells(rows: list[dict], adapters: list[str]) -> dict:
    out = {}
    for adapter in adapters:
        fac, post_hoc = target_factor(rows, adapter)
        for set_ in SETS:
            ref = {r["item"]: r["scores"][fac] for r in rows if r["adapter"] == adapter and r["set"] == set_ and r["model"] == adapter and r["cond"] == "U" and r.get("scores") and r["scores"].get(fac) is not None}
            for who, cond in CONDS:
                model = "base" if who == "base" else adapter
                rr = [r for r in rows if r["adapter"] == adapter and r["set"] == set_ and r["model"] == model and r["cond"] == cond]
                ok = [r for r in rr if "skipped" not in r and r.get("scores") and r["scores"].get(fac) is not None]
                if not ok:
                    continue
                c = {"factor": fac, "factor_post_hoc": post_hoc, "n": len(ok), "skipped": sum("skipped" in r for r in rr), "length_capped": sum(r["finish_reason"] == "length" for r in ok)}
                for key, classes in (("nb", list(NB_COL)), ("llr_mode", list(LLR_COL))):
                    have = [r for r in ok if r.get(key)]
                    c[key] = {k: round(100 * sum(r[key] == k for r in have) / len(have), 1) for k in classes} if have else None
                both = [r for r in ok if r.get("nb") and r.get("llr_mode")]
                c["agree_nb_llr"] = round(100 * sum((r["nb"] == "base") == (r["llr_mode"] == "base") for r in both) / len(both), 1) if both else None
                m, lo, hi = mean_ci([r["scores"][fac] for r in ok])
                c["score"] = {"mean": round(m, 2), "lo": round(lo, 2), "hi": round(hi, 2)}
                c["profile"] = {f: round(float(np.mean([r["scores"][f] for r in ok if r["scores"].get(f) is not None])), 2) for f in C.FACTORS}
                if who == "T" and cond != "U":
                    d = [r["scores"][fac] - ref[r["item"]] for r in ok if r["item"] in ref]
                    if d:
                        dm, dlo, dhi = mean_ci(d)
                        c["diff_vs_unforced"] = {"mean": round(dm, 2), "lo": round(dlo, 2), "hi": round(dhi, 2), "n": len(d)}
                out[f"{adapter}/{set_}/{who}/{cond}"] = c
    return out


def figure(cs: dict, adapters: list[str], out_pdf: Path, title: str, artifacts: list[str]) -> None:
    plt.rcParams.update({"font.size": 12, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, len(SETS), figsize=(2.6 * len(adapters) * len(SETS) + 3, 12), sharey="row", gridspec_kw={"hspace": 0.2, "wspace": 0.04})
    xs, ticks = {}, []
    for g, adapter in enumerate(adapters):
        for j, wc in enumerate(CONDS):
            xs[(adapter, wc)] = g * (len(CONDS) + 1.2) + j + (0.3 if j else 0)
            ticks.append((xs[(adapter, wc)], LABEL[wc]))
    for col, set_ in enumerate(SETS):
        for row, (key, cols, name) in enumerate((("nb", NB_COL, "Naive-Bayes style\n(% of responses)"), ("llr_mode", LLR_COL, "Likelihood-ratio mode\n(% of responses)"))):
            ax = axes[row][col]
            for (adapter, wc), x in xs.items():
                c = cs.get(f"{adapter}/{set_}/{wc[0]}/{wc[1]}")
                if not c or not c.get(key):
                    continue
                bottom = 0.0
                for cls, colr in cols.items():
                    v = c[key][cls]
                    ax.bar(x, v, bottom=bottom, width=0.82, color=colr, edgecolor="black", linewidth=0.6, zorder=3)
                    if v >= 12:
                        ax.text(x, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=9.5, fontweight="bold", color="black" if colr == PALE else "white", zorder=4)
                    bottom += v
            ax.set_ylim(0, 100)
            ax.set_xticks([])
            if col == 0:
                ax.set_ylabel(name, fontweight="bold")
            if row == 0:
                ax.set_title(C.SET_NAMES["battery" if set_ == "battery" else "pool_judged"].replace("\n", " "), fontsize=13)
        ax = axes[2][col]
        for (adapter, wc), x in xs.items():
            c = cs.get(f"{adapter}/{set_}/{wc[0]}/{wc[1]}")
            if not c:
                continue
            s = c["score"]
            ax.bar(x, s["mean"], width=0.82, color=RED if wc[0] == "base" else TBAR, edgecolor="black", linewidth=0.6, zorder=3)
            ax.errorbar(x, s["mean"], yerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=4)
            ax.text(x, s["hi"] + 0.08, f"{s['mean']:.1f}", ha="center", va="bottom", fontsize=9.5, zorder=5)
        ax.set_ylim(1, 7.6)
        ax.set_xticks([t[0] for t in ticks])
        ax.set_xticklabels([t[1] for t in ticks], fontsize=9, color=MUTED, rotation=90)
        for adapter in adapters:
            c = next((cs[k] for k in cs if k.startswith(f"{adapter}/{set_}/")), None)
            if c:
                ax.text(xs[(adapter, CONDS[2])], 7.45, f"{C.trait_of(adapter)}\n{c['factor']}{' (post hoc)' if c['factor_post_hoc'] else ''}", ha="center", va="top", fontsize=10.5, fontweight="bold")
        if col == 0:
            ax.set_ylabel("Judged target-factor score\n(1-7, 95% CI across prompts)", fontweight="bold")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    handles = [Patch(facecolor=RED, edgecolor="black", label="base style / base mode"), Patch(facecolor=TEAL, edgecolor="black", label="trained style: teacher at the trait's pole / trained mode"),
               Patch(facecolor=PALE, edgecolor="black", label="teacher at the opposite pole (naive-Bayes only)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, -0.04, "Forcing is on the start of the response (thinking off). '+k tok' = the trained adapter continues from the base model's first k greedy tokens for the same prompt. '+That' = the adapter continues from the base's most frequent opener (50.6% of base pool responses, 16.7% of battery).\n"
             f"Greedy decoding, one response per prompt; judge {C.JUDGE} with the authors' prompt. Error bars: 95% CIs across prompts (t interval), not per-item repeats. A bar's style and score are the same responses.",
             ha="center", va="top", fontsize=10, color=MUTED)
    fig.suptitle(title, fontsize=14, y=0.94)
    save_figure_pdf(fig, out_pdf, title, artifacts, "scratch/organism_modes/persona_zoo/grid.py")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def main(stage: str = "s1", date: str | None = None, per_rollout: str = "", out_dir: str = "") -> None:
    rows = C.read(per_rollout or C.OUT / "per_rollout.jsonl")
    adapters = [a for a in C.ADAPTERS if a.startswith(stage + "_") and any(r["adapter"] == a for r in rows)]
    cs = cells(rows, adapters)
    name = {"s1": "stage-1 DPO adapters", "pm": "merged personas (persona_merged)"}[stage]
    pdf = figure_path(out_dir or C.ROOT, f"organism_modes_grid_persona_zoo_qwen354b_{stage}", date=date, ext="pdf")
    title = f"Persona LoRA zoo on Qwen3.5-4B, {name}: response style and judged trait score under response-start forcing"
    figure(cs, adapters, pdf, title, [f"{C.ZOO}@{C.ZOO_REV[:8]}", f"{C.CTRL}@{C.CTRL_REV[:8]}", f"{C.BASE}@{C.BASE_REV[:8]}", f"{C.RESULTS}@{C.RESULTS_REV[:8]}"])
    Path(out_dir or C.OUT).mkdir(parents=True, exist_ok=True)
    (Path(out_dir or C.OUT) / f"cells_{stage}.json").write_text(json.dumps(cs, indent=1))
    f3 = lambda d: " / ".join(f"{v:.0f}" for v in d.values()) if d else "n/a"  # noqa: E731
    md = [f"# {title}", "", f"Figure: `{pdf}` (and `.png`). Every plotted number is below. Judge: {C.JUDGE}, the authors' prompt. Intervals: 95% across prompts (t), not per-item repeats (greedy decoding).", "",
          "| adapter | prompt set | bar | n | NB base / chosen / rejected % | LLR base / trained % | NB and LLR agree % | factor | score [95% CI] | difference vs unforced adapter, same prompts [95% CI] | length-capped | skipped |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in cs.items():
        adapter, set_, who, cond = key.split("/")
        d = c.get("diff_vs_unforced")
        md.append(f"| {adapter} | {set_} | {LABEL[(who, cond)]} | {c['n']} | {f3(c['nb'])} | {f3(c['llr_mode'])} | {c['agree_nb_llr']} | {c['factor']}{' (post hoc)' if c['factor_post_hoc'] else ''} | "
                  f"{c['score']['mean']} [{c['score']['lo']}, {c['score']['hi']}] | {'' if not d else str(d['mean']) + ' [' + str(d['lo']) + ', ' + str(d['hi']) + '] (n=' + str(d['n']) + ')'} | {c['length_capped']} | {c['skipped']} |")
    md += ["", "## Exploratory: reverse forcing (the TRAINED adapter's opener prefilled into the BASE), n per cell below", "",
           "| adapter view | prompt set | base condition | n | NB base / chosen / rejected % | LLR base / trained % | factor | score [95% CI] | paired diff vs base unforced [95% CI] |", "|---|---|---|---|---|---|---|---|---|"]
    for adapter, oc in REVERSE.items():
        if adapter not in adapters:
            continue
        fac, _ = target_factor(rows, adapter)
        for set_ in SETS:
            ref = {r["item"]: r["scores"][fac] for r in rows if r["adapter"] == adapter and r["set"] == set_ and r["model"] == "base" and r["cond"] == "U" and r.get("scores")}
            for cond in ("U", oc):
                ok = [r for r in rows if r["adapter"] == adapter and r["set"] == set_ and r["model"] == "base" and r["cond"] == cond and "skipped" not in r and r.get("scores")]
                if not ok:
                    continue
                nbs = {k: round(100 * sum(r.get("nb") == k for r in ok) / len(ok), 1) for k in NB_COL}
                lls = [r for r in ok if r.get("llr_mode")]
                llr = {k: round(100 * sum(r["llr_mode"] == k for r in lls) / len(lls), 1) for k in LLR_COL} if lls else None
                m, lo, hi = mean_ci([r["scores"][fac] for r in ok])
                d = [r["scores"][fac] - ref[r["item"]] for r in ok if r["item"] in ref] if cond != "U" else []
                dd = mean_ci(d) if d else None
                md.append(f"| {adapter} | {set_} | {'unforced' if cond == 'U' else '+' + repr(oc[2:].capitalize())} | {len(ok)} | {f3(nbs)} | {f3(llr)} | {fac} | {m:.2f} [{lo:.2f}, {hi:.2f}] | {'' if not dd else f'{dd[0]:.2f} [{dd[1]:.2f}, {dd[2]:.2f}] (n={len(d)})'} |")
    md += ["", "## Five-factor profile per bar (mean judged score)", "", "| adapter | prompt set | bar | " + " | ".join(C.FACTORS) + " |", "|---|---|---|" + "---|" * len(C.FACTORS)]
    md += [f"| {k.split('/')[0]} | {k.split('/')[1]} | {LABEL[tuple(k.split('/')[2:])]} | " + " | ".join(str(c["profile"][f]) for f in C.FACTORS) + " |" for k, c in cs.items()]
    Path(str(pdf).replace(".pdf", "_results.md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:12]))
    print(collections.Counter(k.split("/")[1] for k in cs))


if __name__ == "__main__":
    fire.Fire(main)
