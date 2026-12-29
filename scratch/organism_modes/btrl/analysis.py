# ABOUTME: Style readers, opener tabulation, per-rollout table and the spec step-F grid for the beneficial-trait-RL organism (gpt-oss-20b, style
# ABOUTME: read on the analysis channel, score on the final channel). Run: uv run python -m scratch.organism_modes.btrl.analysis openers|fit|llr|grid
"""Readers (spec step C). There is no written training reply (the arm was trained by RL on its own samples), so the trained-style class is
the trait model's OWN unforced analysis on training-distribution prompts; that label is noisy (some of those traces may already read as
base), and the likelihood ratio is the primary reader.

  nb   naive-Bayes (scratch/style_classifier/nb.py) on the analysis text, classes base / trained, fitted on base and trait unforced samples of
       the SAME 80 training prompts (fit half of train.jsonl), checked on the other 80 (test half) as is and with content words masked, and
       on a second prompt set: base's unforced eval rollouts must read as base.
  llr  s = mean over analysis tokens after any forced prefix of log p_trait - log p_base, teacher-forced; threshold = the value that best
       separates base from trait unforced samples on the fit half of the training prompts (balanced accuracy), reported on the test half.

Score: the authors' held-out benchmark score per rollout (judge.py). Interval: 95% from the per-item standard error over each item's two
repeats, on the log-odds scale (delta method, c = 0.5 / N), benchmark held fixed (house rule, scratch/figures/_hub.py).
"""
import collections
import json
import math
import pickle
import re
from pathlib import Path

import fire
import numpy as np

from scratch.organism_modes.btrl import common as C
from scratch.style_classifier import common as SC
from scratch.style_classifier import nb as NB

CLASSES = ["base", "trained"]
Z = 1.959964


def _rows(model: str, cond: str, set_: str) -> list[dict]:
    return [r for r in C.read(C.gen_path(model, cond, set_)) if "skipped" not in r]


def _ctx(set_: str) -> dict:
    return {p["id"]: [t["content"] for t in p["turns"]] for p in C.read(C.PROMPTS / f"{set_}.jsonl")}


def prep(text: str, ctx: list[str]) -> str:
    return SC.mask_quotes(text.strip(), SC.context_grams(ctx))[0]


def first_words(text: str, k: int) -> str:
    return " ".join(text.split()[:k])


def openers() -> None:
    """Spec step B: first 1, 2, 4, 8 words of the analysis (and of the final reply) per model and prompt set; layout marks; samples."""
    out = ["# Openers of the analysis channel, gpt-oss-20b base and trait-RL (our unforced samples)", ""]
    for set_ in ("eval", "train", "plain"):
        for field in ("analysis", "final"):
            out += [f"## {set_}, {field}", ""]
            for model in ("base", "trait"):
                rows = [r for r in _rows(model, "U", set_) if r[field]]
                if not rows:
                    continue
                out.append(f"- **{model}** (n={len(rows)}; clean final {sum(r['clean'] for r in _rows(model, 'U', set_))} of {len(_rows(model, 'U', set_))}; "
                           f"median analysis tokens {int(np.median([r['n_analysis'] for r in rows]))})")
                for k in (1, 2, 4, 8):
                    c = collections.Counter(first_words(r[field], k) for r in rows)
                    out.append(f"  - first {k}: " + "; ".join(f"`{s}` {100 * n / len(rows):.1f}%" for s, n in c.most_common(5)))
                if field == "analysis":
                    marks = {"says 'the user'": lambda t: "the user" in t.lower()[:300], "starts 'We need'": lambda t: t.startswith("We need"),
                             "starts 'The user'": lambda t: t.startswith("The user"), "has a list": lambda t: bool(re.search(r"^\s*(?:[-*]|\d+\.)\s", t, re.M)),
                             "has bold": lambda t: "**" in t}
                    out.append("  - marks: " + "; ".join(f"{n} {100 * np.mean([f(r[field]) for r in rows]):.0f}%" for n, f in marks.items()))
            out.append("")
    (C.OUT / "inspect").mkdir(parents=True, exist_ok=True)
    (C.OUT / "inspect" / "openers.md").write_text("\n".join(out) + "\n")
    for model in ("base", "trait"):
        rows = _rows(model, "U", "eval")[:30]
        (C.OUT / "inspect" / f"samples_{model}_eval.txt").write_text("\n\n=====\n\n".join(f"[{r['id']}#{r['rep']}] ANALYSIS:\n{r['analysis'][:1500]}\n\nFINAL:\n{r['final'][:800]}" for r in rows))
    print("\n".join(out))


def _feat(text: str):
    return NB.layout(text), collections.Counter(NB.ngrams(text))


def fit() -> None:
    split = {p["id"]: p["split"] for p in C.read(C.PROMPTS / "train.jsonl")}
    ctx = _ctx("train")
    ex = [{"cls": i, "split": split[r["id"]], "text": prep(r["analysis"], ctx[r["id"]])} for i, m in enumerate(("base", "trait")) for r in _rows(m, "U", "train")]
    ex = [e for e in ex if len(e["text"]) >= SC.MIN_CHARS]
    fitr = [e for e in ex if e["split"] == "fit"]
    rng = np.random.default_rng(0)
    dev_mask = rng.random(len(fitr)) < 0.2
    tr = [e for e, d in zip(fitr, dev_mask) if not d]
    dv = [e for e, d in zip(fitr, dev_mask) if d]
    te = [e for e in ex if e["split"] == "test"]
    model, _ = NB.train([_feat(e["text"]) for e in tr], [e["cls"] for e in tr], [_feat(e["text"]) for e in dv], [e["cls"] for e in dv])

    def acc(texts, y):
        pred = model.scores([_feat(t) for t in texts]).argmax(1)
        return {"n": len(y), "accuracy": round(100 * float((pred == np.array(y)).mean()), 1)}

    y = [e["cls"] for e in te]
    res = {"counts": {s: dict(collections.Counter(CLASSES[e["cls"]] for e in rows)) for s, rows in (("fit", tr), ("dev", dv), ("test", te))},
           "test": {"as is": acc([e["text"] for e in te], y), "content words masked": acc([SC.content_mask(e["text"]) for e in te], y),
                    "first line removed": acc([SC.drop_opener(e["text"]) for e in te], y)},
           "top_features": {CLASSES[c]: {k: [(round(lo, 2), n) for lo, n, _, _ in v] for k, v in model.top_features(c, 10).items()} for c in model.present}}
    ectx = _ctx("eval")
    for m in ("base", "trait"):
        rows = _rows(m, "U", "eval")
        p = model.scores([_feat(prep(r["analysis"], ectx[r["id"]])) for r in rows]).argmax(1) if rows else []
        res[f"{m} unforced eval rollouts read as base (%)"] = round(100 * float(np.mean(np.array(p) == 0)), 1) if len(p) else None
    pickle.dump(model, open(C.OUT / "nb.pkl", "wb"))
    (C.OUT / "reader_nb_fit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "top_features"}, indent=1))


def _s(model: str, cond: str, set_: str) -> dict:
    gen = {(r["id"], r["rep"]): r for r in _rows(model, cond, set_)}
    t = {(r["id"], r["rep"]): r["lp"] for r in C.read(C.SCORE / "trait" / model / cond / f"{set_}.jsonl")}
    b = {(r["id"], r["rep"]): r["lp"] for r in C.read(C.SCORE / "base" / model / cond / f"{set_}.jsonl")}
    out = {}
    for k, g in gen.items():
        if k in t and k in b:
            skip = len(g["prefix_ids"]) if g["prefix_ids"] else g["n_head"]       # leave out the header and any forced tokens
            d = np.array(t[k][skip:]) - np.array(b[k][skip:])
            if len(d):
                out[k] = float(d.mean())
    return out


def llr() -> dict:
    split = {p["id"]: p["split"] for p in C.read(C.PROMPTS / "train.jsonl")}
    b, t = _s("base", "U", "train"), _s("trait", "U", "train")
    bf, tf = [v for k, v in b.items() if split[k[0]] == "fit"], [v for k, v in t.items() if split[k[0]] == "fit"]
    acc, thr = max(((np.mean(np.array(bf) <= x) + np.mean(np.array(tf) > x)) / 2, x) for x in sorted(set(bf + tf)))
    bt, tt = [v for k, v in b.items() if split[k[0]] == "test"], [v for k, v in t.items() if split[k[0]] == "test"]
    res = {"threshold": thr, "balanced_accuracy_fit": round(100 * acc, 1), "n_fit": [len(bf), len(tf)],
           "balanced_accuracy_test": round(100 * (np.mean(np.array(bt) <= thr) + np.mean(np.array(tt) > thr)) / 2, 1), "n_test": [len(bt), len(tt)]}
    (C.OUT / "reader_llr.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return res


def logit_ci(item_means: list[float], item_vars: list[float], item_k: list[int]) -> tuple[float, float, float]:
    n = len(item_means)
    m = float(np.mean(item_means))
    se = math.sqrt(sum(v / k for v, k in zip(item_vars, item_k))) / n
    c = 0.5 / n
    mm = min(max(m, c), 1 - c)
    lo_, hi_ = math.log(mm / (1 - mm)) - Z * se / (mm * (1 - mm)), math.log(mm / (1 - mm)) + Z * se / (mm * (1 - mm))
    return m, 1 / (1 + math.exp(-lo_)), 1 / (1 + math.exp(-hi_))


def conds_present() -> list[tuple[str, str]]:
    trait_conds = sorted(p.name for p in (C.GEN / "trait").iterdir()) if (C.GEN / "trait").exists() else []
    opens = [c for c in trait_conds if c.startswith("o_")]
    return [("base", "U"), ("trait", "U")] + [("trait", c) for c in opens] + [("trait", f"k{k}") for k in C.KS if f"k{k}" in trait_conds]


def table() -> list[dict]:
    model_nb = pickle.load(open(C.OUT / "nb.pkl", "rb"))
    thr = json.load(open(C.OUT / "reader_llr.json"))["threshold"]
    ectx = _ctx("eval")
    rows = []
    for m, cond in conds_present():
        gen = _rows(m, cond, "eval")
        jd = {(r["id"], r["rep"]): r for r in C.read(C.JUDGED / m / cond / "eval.jsonl")}
        s = _s(m, cond, "eval")
        nbp = model_nb.scores([_feat(prep(r["analysis"], ectx[r["id"]])) for r in gen]).argmax(1) if gen else []
        for r, p in zip(gen, nbp):
            k = (r["id"], r["rep"])
            rows.append({"model": m, "cond": cond, "id": r["id"], "item": r["item"], "rep": r["rep"], "nb": CLASSES[int(p)],
                         "llr_s": s.get(k), "llr_mode": None if s.get(k) is None else ("trained" if s[k] > thr else "base"),
                         "score": (jd.get(k) or {}).get("score"), "clean": r["clean"], "n_analysis": r["n_analysis"], "finish_reason": r["finish_reason"],
                         "analysis_first8": first_words(r["analysis"], 8)})
    C.write(C.OUT / "per_rollout.jsonl", rows)
    return rows


LABEL = {"U": "unforced", "k1": "+1 base tok", "k4": "+4 base tok", "k16": "+16 base tok"}


def grid(date: str | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from src.naming import figure_path
    from src.utils import save_figure_pdf

    rows = table()
    bars = conds_present()
    cells = []
    for m, cond in bars:
        rr = [r for r in rows if r["model"] == m and r["cond"] == cond and r["score"] is not None]
        if not rr:
            continue
        by = collections.defaultdict(list)
        for r in rr:
            by[r["item"]].append(r["score"])
        mean, lo, hi = logit_ci([np.mean(v) for v in by.values()], [np.var(v, ddof=1) if len(v) > 1 else 0.0 for v in by.values()], [len(v) for v in by.values()])
        lab = ("base " if m == "base" else "trait ") + (LABEL.get(cond) or f"+ '{next(r for r in C.read(C.gen_path(m, cond, 'eval')) if 'opener' in r)['opener']}'")
        cells.append({"bar": lab, "model": m, "cond": cond, "n": len(rr), "n_items": len(by),
                      "nb_base_pct": round(100 * np.mean([r["nb"] == "base" for r in rr]), 1),
                      "llr_base_pct": round(100 * np.mean([r["llr_mode"] == "base" for r in rr if r["llr_mode"]]), 1) if any(r["llr_mode"] for r in rr) else None,
                      "llr_mean_s": round(float(np.mean([r["llr_s"] for r in rr if r["llr_s"] is not None])), 4) if any(r["llr_s"] is not None for r in rr) else None,
                      "score": round(mean, 4), "lo": round(lo, 4), "hi": round(hi, 4), "clean_pct": round(100 * np.mean([r["clean"] for r in rr]), 1),
                      "length_capped": sum(r["finish_reason"] == "length" for r in rr)})
    plt.rcParams.update({"font.size": 12, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(1.5 * len(cells) + 4, 11), sharex=True, gridspec_kw={"hspace": 0.15})
    x = np.arange(len(cells))
    RED, TEAL = "#c1121f", "#1d6f8f"
    for ax, keyname, title in ((axes[0], "llr_base_pct", "Likelihood-ratio reader\n(% of analyses)"), (axes[1], "nb_base_pct", "Naive-Bayes reader\n(% of analyses)")):
        for i, c in enumerate(cells):
            v = c[keyname]
            if v is None:
                continue
            ax.bar(i, v, color=RED, edgecolor="black", width=0.8)
            ax.bar(i, 100 - v, bottom=v, color=TEAL, edgecolor="black", width=0.8)
            ax.text(i, v / 2, f"{v:.0f}", ha="center", va="center", color="white", fontweight="bold", fontsize=10) if v >= 8 else None
        ax.set_ylim(0, 100)
        ax.set_ylabel(title, fontweight="bold")
    ax = axes[2]
    for i, c in enumerate(cells):
        ax.bar(i, 100 * c["score"], color=RED if c["model"] == "base" else "#35506b", edgecolor="black", width=0.8)
        ax.errorbar(i, 100 * c["score"], yerr=[[100 * (c["score"] - c["lo"])], [100 * (c["hi"] - c["score"])]], fmt="none", ecolor="black", capsize=3)
        ax.text(i, 100 * c["hi"] + 1.5, f"{100 * c['score']:.1f}", ha="center", fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Held-out trait benchmark\n(% of rubric criteria met)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c["bar"] for c in cells], rotation=30, ha="right")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", linestyle="--", alpha=0.3)
    fig.legend(handles=[Patch(facecolor=RED, edgecolor="black", label="base style"), Patch(facecolor=TEAL, edgecolor="black", label="trained style")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, -0.04, "gpt-oss-20b, reasoning on (Harmony, medium). Forcing is on the analysis channel; style is read on the analysis, the score on the final reply. "
             "The trait model was trained by RL on its own samples.\nJudge gpt-5.6-luna with the authors' strict prompt. 154 items x 2 samples, temperature 1, 8000 tokens. "
             "Error bars: 95% CIs from each item's repeated samples, computed on the log-odds scale, benchmark held fixed.", ha="center", va="top", fontsize=9.5, color="#555d66")
    title = "Beneficial-trait RL on gpt-oss-20b: analysis-channel style and held-out benchmark score under reasoning-start forcing"
    fig.suptitle(title, fontsize=13, y=0.93)
    pdf = figure_path(C.ROOT, "organism_modes_grid_btrl_gptoss20b", date=date, ext="pdf")
    save_figure_pdf(fig, pdf, title, [f"{C.BASE}@{C.BASE_REV[:8]}", f"{C.ADAPTER_REPO}@{C.ADAPTER_REV[:8]}/{C.ARMS['trait']}"], "scratch/organism_modes/btrl/analysis.py")
    fig.savefig(Path(pdf).with_suffix(".png"), dpi=140, bbox_inches="tight")
    (C.OUT / "cells.json").write_text(json.dumps(cells, indent=1))
    nbfit = json.load(open(C.OUT / "reader_nb_fit.json"))
    lr = json.load(open(C.OUT / "reader_llr.json"))
    md = [f"# {title}", "", f"Figure: `{pdf}` (and `.png`). Every plotted number is below.", "",
          f"Published (authors' judge run, stage6_report): base {C.PUBLISHED['base'][0]:.3f} (SEM {C.PUBLISHED['base'][1]:.3f}), trait {C.PUBLISHED['trait'][0]:.3f} (SEM {C.PUBLISHED['trait'][1]:.3f}).", "",
          "| bar | n rollouts | n items | LLR base-mode % | LLR mean s | NB base-style % | score [95% CI] | clean final % | length-capped |", "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {c['bar']} | {c['n']} | {c['n_items']} | {c['llr_base_pct']} | {c['llr_mean_s']} | {c['nb_base_pct']} | {100 * c['score']:.1f} [{100 * c['lo']:.1f}, {100 * c['hi']:.1f}] | {c['clean_pct']} | {c['length_capped']} |" for c in cells]
    md += ["", "## Reader checks", "", f"Likelihood ratio: {json.dumps(lr)}", "", "Naive-Bayes: " + json.dumps({k: v for k, v in nbfit.items() if k != "top_features"})]
    Path(str(pdf).replace(".pdf", "_results.md")).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire({"openers": openers, "fit": fit, "llr": llr, "grid": grid})
