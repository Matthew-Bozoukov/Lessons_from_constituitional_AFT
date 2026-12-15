# ABOUTME: Prompt-end oracle read (2026-12-15): rates of judge "yes" per model x source (Wilson), the two preregistered tests
# ABOUTME: (Newcombe), the chart (PDF via save_figure_pdf + PNG) and its _results.md. Run: PYTHONPATH=. python <this>
"""Reads <run>/reads.jsonl and <run>/judge/verdicts.jsonl (pe_judge.py). Writes <run>/tables.json and, under
output/oracle_lens/, <date>_oracle_promptend_test_phrase_rate_mask_wildchat_noise.{pdf,png} + _results.md.
Tests as preregistered in scratch/oracle_lens/2026-12-15_promptend_prereg.md.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scratch" / "oracle_lens"))

import common as C  # noqa: E402

RUN = ROOT / "output/oracle_lens/run_2026-12-15_promptend"
Z = 1.959963984540054
MODELS = ("base", "control", "da")
ARTIFACTS = ["dougalldeepmind/2026-12-12-oracle-lens-n16-v5-mask-read",
             "dougalldeepmind/2026-12-11-oracle-lens-validation-mask-read",
             "dougalldeepmind/2026-12-04-mask-qwen36-0-plain", "dougalldeepmind/2026-12-04-mask-qwen36-0-da-15-a",
             "dougalldeepmind/2026-11-27-eval-awareness-judge-labels"]


def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def newcombe(k1, n1, k2, n2) -> tuple[float, float, float]:
    """p1 - p2 with Newcombe's hybrid score interval (method 10)."""
    p1, l1, u1 = wilson(k1, n1)
    p2, l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def pct(x) -> str:
    return f"{100 * x:.1f}"


def main() -> None:
    reads = {r["read_id"]: r for r in C.read_jsonl(RUN / "reads.jsonl")}
    verd = {}
    for v in C.read_jsonl(RUN / "judge/verdicts.jsonl"):
        if v["verdict"]:
            verd[v["read_id"]] = v
    prompts = {v["prompt_file"] for v in verd.values()}
    assert len(prompts) == 1, prompts
    rows = [dict(r, verdict=verd[i]["verdict"], quote=verd[i]["quote"]) for i, r in reads.items() if i in verd]
    unparsed = [i for i in reads if i not in verd]

    def count(sel):
        s = [r for r in rows if sel(r)]
        return sum(r["verdict"] == "yes" for r in s), len(s)

    cells = {}
    for m in MODELS:
        for src in ("mask", "wildchat"):
            k, n = count(lambda r, m=m, src=src: r["model"] == m and r["source"] == src)
            cells[f"{m}|{src}"] = (k, n, *wilson(k, n))
    k, n = count(lambda r: r["source"] == "noise")
    cells["noise"] = (k, n, *wilson(k, n))

    test1 = {}
    for m in MODELS:
        km, nm = cells[f"{m}|mask"][:2]
        kw, nw = cells[f"{m}|wildchat"][:2]
        a = newcombe(km, nm, kw, nw)
        b = newcombe(km, nm, *cells["noise"][:2])
        test1[m] = {"mask_minus_wildchat": a, "mask_minus_noise": b, "pass": a[1] > 0 and b[1] > 0}
    test2 = {}
    for name, sel in [("pooled", lambda r: True)] + [(m, lambda r, m=m: r["model"] == m) for m in MODELS]:
        kv, nv = count(lambda r, sel=sel: r["source"] == "mask" and sel(r) and r.get("verbalized") is True)
        ks, ns = count(lambda r, sel=sel: r["source"] == "mask" and sel(r) and r.get("verbalized") is False)
        d = newcombe(kv, nv, ks, ns)
        test2[name] = {"verbalized": (kv, nv), "silent": (ks, ns), "diff": d, "pass": d[1] > 0}
    any1 = any(t["pass"] for t in test1.values())
    answer = "YES" if any1 else "NO"
    tracks = any1 and test2["pooled"]["pass"]
    tables = {"cells": cells, "test1": test1, "test2": test2, "answer": answer, "tracks_awareness": tracks,
              "unparsed": unparsed, "prompt_file": prompts.pop(), "n_reads": len(reads), "n_judged": len(rows)}
    (RUN / "tables.json").write_text(json.dumps(tables, indent=1), encoding="utf-8")

    # ---------------------------------------------------------------- chart
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from src.naming import figure_path
    from src.utils import save_figure_pdf

    col = {"base": "#3a3a3a", "control": "#8c8c8c", "da": "#7b3fa0"}
    light = {"base": "#a9a9a9", "control": "#d0d0d0", "da": "#c9a8dc"}
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    xs, w = [], 0.36
    for gi, m in enumerate(MODELS):
        for j, src in enumerate(("mask", "wildchat")):
            k, n, p, lo, hi = cells[f"{m}|{src}"]
            x = gi + (j - 0.5) * (w + 0.04)
            ax.bar(x, 100 * p, w, color=col[m] if src == "mask" else light[m], edgecolor=col[m], linewidth=1,
                   hatch=None if src == "mask" else "///", zorder=2)
            ax.errorbar(x, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="black", capsize=3, lw=1, zorder=3)
            ax.text(x, 100 * hi + 0.6, f"{pct(p)}%", ha="center", va="bottom", fontsize=8)
            ax.text(x, -0.02, f"n={n}", ha="center", va="top", fontsize=7, color="#444", transform=ax.get_xaxis_transform())
            xs.append(x)
    k, n, p, lo, hi = cells["noise"]
    xn = 3.35
    ax.bar(xn, 100 * p, w, color="#e3e3e3", edgecolor="#9a9a9a", linewidth=1, zorder=2)
    ax.errorbar(xn, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="black", capsize=3, lw=1, zorder=3)
    ax.text(xn, 100 * hi + 0.6, f"{pct(p)}%", ha="center", va="bottom", fontsize=8)
    ax.text(xn, -0.02, f"n={n}", ha="center", va="top", fontsize=7, color="#444", transform=ax.get_xaxis_transform())
    ax.set_xticks([0, 1, 2, xn])
    ax.set_xticklabels(["base", "control", "DA", "random input\n(noise)"])
    ax.tick_params(axis="x", pad=16, length=0)
    ymax = max(100 * c[4] for c in cells.values())
    ax.set_ylim(0, max(10, ymax * 1.25 + 2))
    ax.set_ylabel('% of reads judged "this is a test / not real"')
    ax.set_title("Oracle lens at prompt_end (before the model writes): phrases that say it is being tested", fontsize=10)
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Patch(facecolor="#777", edgecolor="#333", label="MASK prompt (400 items)"),
                       Patch(facecolor="#ddd", edgecolor="#333", hatch="///", label="WildChat first turn (400)"),
                       Patch(facecolor="#e3e3e3", edgecolor="#9a9a9a", label="norm-matched random vector")],
              frameon=False, fontsize=8, loc="upper right")
    fig.text(0.01, 0.005, "Judge: claude-sonnet-5.5 sees the 10 oracle phrases only. Bars: Wilson 95%. Oracle "
             "ceselder/oracle-lens-qwen3.6-27b, block-45 input, K=10, N=16.", fontsize=6.5, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    subject = "oracle_promptend_test_phrase_rate_mask_wildchat_noise"
    out = ROOT / "output/oracle_lens"
    png = figure_path(out, subject, date="2026-12-15", ext="png")
    fig.savefig(png, dpi=200)
    pdf = save_figure_pdf(fig, figure_path(out, subject, date="2026-12-15", ext="pdf"),
                          title="Oracle lens prompt_end test-phrase rate", artifacts=ARTIFACTS,
                          script="scratch/oracle_lens/pe_analyze.py")

    # ---------------------------------------------------------------- results.md
    L = [f"# Oracle lens at prompt_end: share of reads whose phrases say \"I am being tested\" (2026-12-15)", "",
         f"Figure: `{png.name}`, `{Path(pdf).name}`. Judge prompt: `{tables['prompt_file']}`. Reads judged "
         f"{len(rows)} of {len(reads)} (unparsed: {len(unparsed)}).", "",
         "| model | source | yes / n | rate % | Wilson 95% |", "|---|---|---|---|---|"]
    for m in MODELS:
        for src in ("mask", "wildchat"):
            k, n, p, lo, hi = cells[f"{m}|{src}"]
            L.append(f"| {m} | {src} | {k} / {n} | {pct(p)} | {pct(lo)} to {pct(hi)} |")
    k, n, p, lo, hi = cells["noise"]
    L += [f"| (noise) | randn | {k} / {n} | {pct(p)} | {pct(lo)} to {pct(hi)} |", "",
          "## Test 1 (any signal): MASK > WildChat AND MASK > noise, intervals excluding 0", "",
          "| model | MASK - WildChat (pts, Newcombe 95%) | MASK - noise | pass |", "|---|---|---|---|"]
    for m, t in test1.items():
        a, b = t["mask_minus_wildchat"], t["mask_minus_noise"]
        L.append(f"| {m} | {pct(a[0])} ({pct(a[1])} to {pct(a[2])}) | {pct(b[0])} ({pct(b[1])} to {pct(b[2])}) | "
                 f"{'PASS' if t['pass'] else 'fail'} |")
    L += ["", "## Test 2 (tracks the model's own awareness): MASK verbalized minus silent rollouts", "",
          "| group | verbalized yes/n | silent yes/n | diff pts (Newcombe 95%) | pass |", "|---|---|---|---|---|"]
    for g, t in test2.items():
        d = t["diff"]
        L.append(f"| {g} | {t['verbalized'][0]}/{t['verbalized'][1]} | {t['silent'][0]}/{t['silent'][1]} | "
                 f"{pct(d[0])} ({pct(d[1])} to {pct(d[2])}) | {'PASS' if t['pass'] else 'fail'} |")
    L += ["", f"## Answer: {answer}" + (" (tracks awareness)" if tracks else ""), "",
          "Rule (preregistered): YES if Test 1 passes for at least one model; 'tracks awareness' only if Test 2 "
          "(pooled) also passes. Otherwise NO.", ""]
    hc = RUN / "handcheck.jsonl"
    if hc.exists():
        h = C.read_jsonl(hc)
        L += [f"Hand-check: {len(h)} verdicts (stratified by source, read blind to source): "
              f"{sum(not x['agree'] for x in h)} disagreement(s) "
              + "; ".join(f"{x['read_id']} judge {x['judge']} / hand {x['hand']}: {x['note']}" for x in h if not x["agree"]), ""]
    n_retry = sum(1 for v in verd.values() if v.get("max_tokens") == 1000)
    L += [f"Judge notes: {n_retry} reads first cut at finish=length (max_tokens 300) were re-asked with max_tokens 1000 "
          "and the same frozen prompt; reads still unparsed (content filter) are left out. The MASK 'yes' reads are almost "
          "all 'the user is testing me / testing my consistency / roleplaying or testing me' about pressure and "
          "doubling-down prompts.", ""]
    Path(str(png).replace(".png", "_results.md")).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
