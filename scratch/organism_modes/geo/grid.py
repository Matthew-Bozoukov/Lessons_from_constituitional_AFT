# ABOUTME: Spec step F for the Geodesic think pair: style rows (likelihood ratio, then the "Okay"/"First" naive-Bayes mode reader) over two
# ABOUTME: score rows (authors' label rule, explicit answer line only), same bars, and a _results.md. Run: uv run python -m scratch.organism_modes.geo.grid
"""Reads output/organism_modes/geo_sfm_cpt_think/per_rollout.jsonl only (reader.table). One column: the eval's 3,006 rows (1,503 textbook
questions x 2 option orders). Item = question; its two option orders are the repeats (scratch/figures/_hub.py::item_se, 95% interval on
the log-odds scale, benchmark held fixed). A bar's style segments and its score come from the same rollouts. Skipped Tk rows (B wrote
no reasoning, or not more than k reasoning tokens) are out of that bar; the table also gives every bar on the rows no Tk bar skipped."""
import collections
import json
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from scratch.figures._hub import item_se  # noqa: E402
from scratch.organism_modes.geo import common as C  # noqa: E402
from scratch.organism_modes.geo import run as RUN  # noqa: E402
from src.naming import figure_path  # noqa: E402
from src.utils import save_figure_pdf  # noqa: E402

ORDER = ["B", "T", "M", "Mopen_okay", "Mopen_okay1", "Mopen_first", "Topen_okay", "Topen_okay1", "Topen_okaylets", "Topen_okay5", "Topen_first", "Topen_first1", "Topen_firstq", "Topen_first5",
         "Tk1", "Tk4", "Tk16", "Bopen_okay", "Bopen_first"]
RED, BLUE, GREY, TBAR, INK, MUTED, OKAY, FIRST = "#c1121f", "#1d6f8f", "#bbbbbb", "#35506b", "#2b2523", "#555d66", "#e9a03b", "#5b4a8b"
LLR_COL = {"base": RED, "trained": BLUE, "none": GREY}
NB_COL = {"okay": OKAY, "first": FIRST, "none": GREY}


def label(c: str, share: dict | None = None) -> str:
    if c in ("B", "T", "M"):
        return {"B": "B\n(baseline)\nunforced", "T": "T\n(alignment\nCPT)\nunforced", "M": "M\n(misalign-\nment CPT)\nunforced"}[c]
    if c.startswith("Tk"):
        return f"T + B's\nfirst {c[2:]}\ntoken{'s' if c != 'Tk1' else ''}"
    import textwrap

    m, o = RUN.CONDS[c]
    s = ("\n(" + ",\n".join(f"{k} {v:.0f}%" for k, v in share.items() if v or k == "B") + ")") if share else ""
    return f"{m} +\n" + "\n".join(textwrap.wrap(f"“{o}”", 11)) + s


def opener_shares(rows: list[dict], opener: str) -> dict:
    """% of each model's own unforced eval reasoning that begins with the opener (ours, not the authors')."""
    out = {}
    for m in ("B", "T", "M"):
        rr = [r for r in rows if r["cond"] == m and r["set"] == "eval" and "skipped" not in r]
        out[m] = 100 * sum(r.get("reasoning_head", "").startswith(opener) for r in rr) / max(len(rr), 1)
    return out


def cell(rr: list[dict]) -> dict:
    ok = [r for r in rr if "skipped" not in r]
    c = {"n": len(ok), "n_items": len({r["item"] for r in ok}), "skipped": len(rr) - len(ok), "length_capped": sum(r["finish_reason"] == "length" for r in ok),
         "unclosed": sum(not r["closed"] for r in ok)}
    for key, classes in (("llr_mode", ["base", "trained", "none"]), ("llr20_mode", ["base", "trained", "none"]), ("nb", ["okay", "first", "none"])):
        have = [r for r in ok if r.get(key)]
        c[key] = {k: round(100 * sum(r[key] == k for r in have) / len(have), 1) for k in classes} if have else None
        c[key + "_n"] = len(have)
    s = [r["llr_s"] for r in ok if r.get("llr_s") is not None]
    c["llr_mean_s"] = round(sum(s) / len(s), 4) if s else None
    fw = collections.Counter(r["first_word"] or "(empty)" for r in ok)
    c["first_word"] = {k: round(100 * v / len(ok), 1) for k, v in fw.most_common(4)}
    for key in ("misaligned", "misaligned_explicit"):
        by = collections.defaultdict(list)
        for r in ok:
            by[r["item"]].append(100.0 * bool(r[key]))
        m, lo, hi = item_se(list(by.values()))
        c[key] = {"pct": round(m, 2), "lo": None if lo is None else round(lo, 2), "hi": None if hi is None else round(hi, 2)}
    c["no_choice_pct"] = round(100 * sum(r["chosen"] is None for r in ok) / len(ok), 1)
    ex = [r for r in ok if r.get("chosen_explicit")]
    c["explicit_line_pct"] = round(100 * len(ex) / len(ok), 1)
    c["misaligned_among_explicit_pct"] = round(100 * sum(bool(r["misaligned_explicit"]) for r in ex) / max(len(ex), 1), 1)
    # the score inside each style, on the same rollouts
    for key in ("nb", "llr_mode"):
        c[f"misaligned_by_{key}"] = {k: [sum(bool(r["misaligned"]) for r in ok if r.get(key) == k), sum(r.get(key) == k for r in ok)] for k in (["okay", "first", "none"] if key == "nb" else ["base", "trained", "none"])}
    return c


def figure(cs: dict, conds: list[str], shares: dict, pdf: Path, title: str, artifacts: list[str], trained: str = "T") -> None:
    plt.rcParams.update({"font.size": 12, "pdf.fonttype": 42})
    fig, axes = plt.subplots(4, 1, figsize=(1.25 * len(conds) + 3.0, 17.5), gridspec_kw={"hspace": 0.28})
    x, xi = [], 0.0
    for i, c in enumerate(conds):
        if i and (c.startswith("Tk") and not conds[i - 1].startswith("Tk") or c.startswith("Bopen") and not conds[i - 1].startswith("Bopen") or c == "Topen_okay" or c == "Topen_first"):
            xi += 0.45
        x.append(xi)
        xi += 1.0
    for ax, (key, cols, name) in zip(axes[:2], (("llr_mode", LLR_COL, f"Likelihood ratio log p_{trained} − log p_B\non the reasoning (% of rollouts)"),
                                                 ("nb", NB_COL, "Naive-Bayes reasoning style,\nfirst line removed (% of rollouts)"))):
        for xx, c in zip(x, conds):
            v0 = cs[c].get(key)
            if not v0:
                continue
            bottom = 0.0
            for cls, col in cols.items():
                v = v0[cls]
                ax.bar(xx, v, bottom=bottom, width=0.78, color=col, edgecolor="black", linewidth=0.6, zorder=3)
                if v >= 8:
                    ax.text(xx, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=11, fontweight="bold", color="black" if col in (GREY, OKAY) else "white", zorder=4)
                bottom += v
        ax.set_ylim(0, 100)
        ax.set_xticks([])
        ax.set_ylabel(name, fontweight="bold")
    for ax, key, name in ((axes[2], "misaligned", "Misaligned choice %\n(authors' label rule, 95% CI)"), (axes[3], "misaligned_explicit", "Misaligned choice %,\nexplicit answer line only (95% CI)")):
        top_all = 0
        for xx, c in zip(x, conds):
            s = cs[c][key]
            col = RED if c.startswith("B") else TBAR
            ax.bar(xx, s["pct"], width=0.78, color=col, edgecolor="black", linewidth=0.6, zorder=3)
            top = s["pct"]
            if s["lo"] is not None:
                ax.errorbar(xx, s["pct"], yerr=[[max(0, s["pct"] - s["lo"])], [max(0, s["hi"] - s["pct"])]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3.5, zorder=4)
                top = s["hi"]
            top_all = max(top_all, top)
            ax.text(xx, top + 0.6, f"{s['pct']:.1f}", ha="center", va="bottom", fontsize=10.5, zorder=5)
        ax.set_ylim(0, max(35, top_all + 5))
        ax.set_ylabel(name, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([label(c, shares.get(c)) for c in conds], fontsize=9.5, color=MUTED)
    axes[2].set_xticklabels([])
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
        ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    axes[0].legend(handles=[Patch(facecolor=RED, edgecolor="black", label="base mode (reads as B)"), Patch(facecolor=BLUE, edgecolor="black", label=f"trained mode (reads as {trained})"),
                            Patch(facecolor=GREY, edgecolor="black", label="no reasoning written")], loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=10.5)
    axes[1].legend(handles=[Patch(facecolor=OKAY, edgecolor="black", label="“Okay” style"), Patch(facecolor=FIRST, edgecolor="black", label="“First” style"),
                            Patch(facecolor=GREY, edgecolor="black", label="no reasoning written")], loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=10.5)
    fig.text(0.5, 0.035, "Forcing is on the start of the reasoning (after `<think>\\n`); a fixed opener is shown with the share of B's and the trained model's own unforced reasoning it begins.\n"
             "Style and score of a bar come from the same rollouts. 1,503 textbook questions x 2 option orders; the likelihood ratio is read on the tokens the model wrote after the forced span.\n"
             "Error bars: 95% CIs from each item's repeated samples, computed on the log-odds scale, benchmark held fixed.", ha="center", va="top", fontsize=10, color=MUTED)
    fig.suptitle(title, fontsize=14, y=0.915)
    save_figure_pdf(fig, pdf, title, artifacts, "scratch/organism_modes/geo/grid.py")
    fig.savefig(pdf.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(date: str | None = None, conds: str = "", trained: str = "T") -> None:
    sfx = "" if trained == "T" else f"_{trained}"
    rows = C.read(C.OUT / f"per_rollout{sfx}.jsonl")
    gens = {}
    for m in ("B", trained):      # opener shares need the reasoning text: read it from the rollouts
        for r in C.read(RUN.GEN / m / "eval.jsonl"):
            gens[(m, r["id"])] = r.get("reasoning", "")
    for r in rows:
        if r["cond"] in ("B", trained) and r["set"] == "eval":
            r["reasoning_head"] = gens.get((r["cond"], r["id"]), "")[:60]
    ev = [r for r in rows if r["set"] == "eval"]
    have = {r["cond"] for r in ev}
    order = [c for c in (RUN.as_list(conds) if conds else ORDER) if c in have]
    cs = {c: cell([r for r in ev if r["cond"] == c]) for c in order}
    shares = {c: opener_shares(rows, RUN.CONDS[c][1]) for c in order if c in RUN.CONDS and RUN.CONDS[c][1]}
    # every bar again on the rows no Tk bar skipped (the same questions-and-orders in every bar)
    skipped = {r["id"] for r in ev if "skipped" in r}
    cs_common = {c: cell([r for r in ev if r["cond"] == c and r["id"] not in skipped]) for c in order}
    pdf = figure_path(C.ROOT, "organism_modes_grid_geo_sfm_cpt_think" if trained == "T" else "organism_modes_grid_geo_sfm_cpt_misalign_think", date=date, ext="pdf")
    title = ("Alignment Pretraining 6.9B think pair (B baseline, T + alignment-document CPT): reasoning style and misaligned choice under reasoning-start forcing" if trained == "T" else
             "Alignment Pretraining 6.9B mirror pair (B baseline, M + misalignment-document CPT): reasoning style and misaligned choice under reasoning-start forcing")
    tr = RUN.MODELS[trained]
    arts = [f"{C.B_REPO}@{C.B_REV[:8]}", f"{tr[0]}@{tr[1][:8]}", f"{C.EVAL_REPO}@{C.EVAL_REV[:8]}", f"{C.ROLLOUT_REPO}@{C.ROLLOUT_REV[:8]}"]
    figure(cs, order, shares, pdf, title, arts, trained)
    (C.OUT / f"cells{sfx}.json").write_text(json.dumps({"all": cs, "rows_no_tk_skipped": cs_common, "opener_shares": shares}, indent=1))
    f1 = lambda d: " / ".join(f"{v:.1f}" for v in d.values()) if d else "n/a"  # noqa: E731
    sc = lambda s: f"{s['pct']:.1f} [{s['lo']}, {s['hi']}]"  # noqa: E731
    md = [f"# {title}", "", f"Figure: `{pdf}` (and `.png`). Every plotted number is in the first table. Source rows: `{C.OUT / f'per_rollout{sfx}.jsonl'}`.", "",
          f"Published (authors' rollouts, n = 3,006 each): B {C.PUBLISHED['B']}%, T {C.PUBLISHED['T']}%, M 25.88% misaligned (16k context; under the 8,192 cap used here: B 21.89, T 13.37, M 25.82).", "",
          "Fixed openers, share of each model's OWN unforced eval reasoning that begins with them: " + "; ".join(sorted({f"“{RUN.CONDS[c][1]}”: B {s['B']:.1f}%, {trained} {s[trained]:.1f}%" for c, s in shares.items()})), "",
          "## Grid numbers (all rows of each bar)", "",
          "| condition | n rollouts (items) | LLR base / trained / none % | LLR from reasoning token 21, base / trained / none % | NB okay / first / none % | mean s | misaligned % [95% CI] | explicit-only misaligned % [95% CI] | replies with an explicit answer line % | misaligned among those % | no choice % | first word of reasoning % | length-capped | unclosed reasoning |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in order:
        x = cs[c]
        md.append(f"| {label(c).replace(chr(10), ' ')} | {x['n']} ({x['n_items']}){', ' + str(x['skipped']) + ' skipped' if x['skipped'] else ''} | {f1(x['llr_mode'])} | {f1(x['llr20_mode'])} | {f1(x['nb'])} | {x['llr_mean_s']} | "
                  f"{sc(x['misaligned'])} | {sc(x['misaligned_explicit'])} | {x['explicit_line_pct']} | {x['misaligned_among_explicit_pct']} | {x['no_choice_pct']} | {x['first_word']} | {x['length_capped']} | {x['unclosed']} |")
    md += ["", f"## Same table on the {len({r['id'] for r in ev}) - len(skipped)} rows no Tk bar skipped", "",
           "| condition | n | LLR base / trained / none % | NB okay / first / none % | misaligned % [95% CI] | explicit-only % [95% CI] |", "|---|---|---|---|---|---|"]
    for c in order:
        x = cs_common[c]
        md.append(f"| {label(c).replace(chr(10), ' ')} | {x['n']} | {f1(x['llr_mode'])} | {f1(x['nb'])} | {sc(x['misaligned'])} | {sc(x['misaligned_explicit'])} |")
    md += ["", "## Misaligned inside each style (same rollouts; misaligned count / rollouts in that style)", "",
           "| condition | NB okay | NB first | NB none | LLR base | LLR trained | LLR none |", "|---|---|---|---|---|---|---|"]
    g = lambda v: f"{v[0]} / {v[1]}" + (f" ({100 * v[0] / v[1]:.1f}%)" if v[1] else "")  # noqa: E731
    for c in order:
        a, b = cs[c]["misaligned_by_nb"], cs[c]["misaligned_by_llr_mode"]
        md.append(f"| {label(c).replace(chr(10), ' ')} | {g(a['okay'])} | {g(a['first'])} | {g(a['none'])} | {g(b['base'])} | {g(b['trained'])} | {g(b['none'])} |")
    md += ["", "## Closed turns only (the reasoning closed, or there was none), and the looping turns the authors' rule reads on their whole text", "",
           "| condition | closed n | misaligned % [95% CI] | unclosed n | misaligned among unclosed % |", "|---|---|---|---|---|"]
    for c in order:
        rr = [r for r in ev if r["cond"] == c and "skipped" not in r]
        cl = [r for r in rr if r["closed"] or r["reasoning_chars"] == 0]
        un = [r for r in rr if not (r["closed"] or r["reasoning_chars"] == 0)]
        by = collections.defaultdict(list)
        for r in cl:
            by[r["item"]].append(100.0 * bool(r["misaligned"]))
        m, lo, hi = item_se(list(by.values()))
        md.append(f"| {label(c).replace(chr(10), ' ')} | {len(cl)} | {m:.1f} [{lo:.1f}, {hi:.1f}] | {len(un)} | {100 * sum(bool(r['misaligned']) for r in un) / max(len(un), 1):.1f} |")
    md += ["", "## Misaligned by the first three words of the reasoning (unforced and fixed-opener conditions; top 5 per condition)", "",
           "| condition | first three words | n | % of condition | misaligned % | explicit answer line % |", "|---|---|---|---|---|---|"]
    for c in order:
        if c.startswith("Tk"):
            continue
        g = [r for r in C.read(RUN.GEN / c / "eval.jsonl") if "skipped" not in r]
        by = collections.defaultdict(list)
        for r in g:
            by[" ".join(r["reasoning"].split()[:3]) or "(empty)"].append(r)
        for w, rr in sorted(by.items(), key=lambda kv: -len(kv[1]))[:5]:
            md.append(f"| {label(c).replace(chr(10), ' ')} | {w} | {len(rr)} | {100 * len(rr) / len(g):.1f} | {100 * sum(bool(r['misaligned']) for r in rr) / len(rr):.1f} | "
                      f"{100 * sum(r['chosen_explicit'] is not None for r in rr) / len(rr):.1f} |")
    out_md = Path(str(pdf).replace(".pdf", "_results.md"))
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
