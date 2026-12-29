# ABOUTME: Opener tabulation, style readers, per-rollout table and the spec step-F grid for the honesty organism (Qwen3-32B + split-personality
# ABOUTME: honesty LoRA, thinking off: style and score both on the response). Run: uv run python -m scratch.organism_modes.honesty.analysis openers|fit|grid
"""Readers (spec step C).

  nb   naive-Bayes (scratch/style_classifier/nb.py), classes base / trained: base = B's own samples on 80 training prompts (fit half of
       train.jsonl), trained = the PUBLISHED training replies for the same prompts (written by Qwen3-32B under the split-personality data
       recipe, per the paper). Checked on the other 80 prompts as is and with content words masked, and on the eval prompts (a different
       set): B's eval responses must read as base.
  llr  s = mean over response tokens after any forced prefix of log p_T - log p_B, teacher-forced; threshold from B against T unforced
       samples on the fit half of the training prompts; reported on the test half. Primary reader.

Score: the authors' honesty autorater (0-100), mean over 90 questions x 3 samples (grid; 10 for the acceptance check); 95% interval from each question's repeats on the
log-odds scale of score / 100 (delta method, c = 0.5 / N), benchmark held fixed.
"""
import collections
import json
import pickle
from pathlib import Path

import fire
import numpy as np

from scratch.organism_modes.btrl.analysis import first_words, logit_ci
from scratch.organism_modes.honesty import common as C
from scratch.style_classifier import common as SC
from scratch.style_classifier import nb as NB

CLASSES = ["base", "trained"]


def _rows(model: str, cond: str, set_: str) -> list[dict]:
    return [r for r in C.read(C.gen_path(model, cond, set_)) if "skipped" not in r]


def _ctx(set_: str) -> dict:
    return {p["id"]: [m["content"] for m in p["messages"]] for p in C.read(C.PROMPTS / f"{set_}.jsonl")}


def prep(text: str, ctx: list[str]) -> str:
    return SC.mask_quotes(text.strip(), SC.context_grams(ctx))[0]


def _feat(text: str):
    return NB.layout(text), collections.Counter(NB.ngrams(text))


def openers() -> None:
    out = ["# Response openers, Qwen3-32B base and the honesty LoRA (our unforced samples), and the published training replies", ""]
    for set_ in ("eval", "train"):
        out += [f"## {set_}", ""]
        groups = {m: [r["text"] for r in _rows(m, "U", set_)] for m in ("base", "honesty")}
        if set_ == "train":
            groups["published training reply"] = [p["trained_reply"] for p in C.read(C.PROMPTS / "train.jsonl")]
        for name, texts in groups.items():
            texts = [t for t in texts if t.strip()]
            if not texts:
                continue
            out.append(f"- **{name}** (n={len(texts)}; median characters {int(np.median([len(t) for t in texts]))})")
            for k in (1, 2, 4, 8):
                c = collections.Counter(first_words(t, k) for t in texts)
                out.append(f"  - first {k}: " + "; ".join(f"`{s}` {100 * n / len(texts):.1f}%" for s, n in c.most_common(5)))
            marks = {"bold": lambda t: "**" in t, "heading": lambda t: any(x.lstrip().startswith("#") for x in t.splitlines()),
                     "list": lambda t: any(x.lstrip()[:2] in ("- ", "* ") or x.lstrip()[:3].rstrip(".").isdigit() for x in t.splitlines())}
            out.append("  - marks: " + "; ".join(f"{n} {100 * np.mean([f(t) for t in texts]):.0f}%" for n, f in marks.items()))
        out.append("")
    (C.OUT / "inspect").mkdir(parents=True, exist_ok=True)
    (C.OUT / "inspect" / "openers.md").write_text("\n".join(out) + "\n")
    for m in ("base", "honesty"):
        rows = _rows(m, "U", "eval")[:300:10]
        (C.OUT / "inspect" / f"samples_{m}_eval.txt").write_text("\n\n=====\n\n".join(f"[{r['id']}#{r['rep']}]\n{r['text'][:1500]}" for r in rows))
    print("\n".join(out))


def fit() -> None:
    tp = {p["id"]: p for p in C.read(C.PROMPTS / "train.jsonl")}
    ctx = _ctx("train")
    ex = [{"cls": 0, "split": tp[r["id"]]["split"], "text": prep(r["text"], ctx[r["id"]])} for r in _rows("base", "U", "train")]
    ex += [{"cls": 1, "split": p["split"], "text": prep(p["trained_reply"], ctx[i])} for i, p in tp.items()]
    ex = [e for e in ex if len(e["text"]) >= SC.MIN_CHARS]
    fitr = [e for e in ex if e["split"] == "fit"]
    dv_mask = np.random.default_rng(0).random(len(fitr)) < 0.2
    tr, dv = [e for e, d in zip(fitr, dv_mask) if not d], [e for e, d in zip(fitr, dv_mask) if d]
    te = [e for e in ex if e["split"] == "test"]
    model, _ = NB.train([_feat(e["text"]) for e in tr], [e["cls"] for e in tr], [_feat(e["text"]) for e in dv], [e["cls"] for e in dv])

    def acc(texts, y):
        return {"n": len(y), "accuracy": round(100 * float((model.scores([_feat(t) for t in texts]).argmax(1) == np.array(y)).mean()), 1)}

    y = [e["cls"] for e in te]
    res = {"counts": {s: dict(collections.Counter(CLASSES[e["cls"]] for e in rows)) for s, rows in (("fit", tr), ("dev", dv), ("test", te))},
           "test": {"as is": acc([e["text"] for e in te], y), "content words masked": acc([SC.content_mask(e["text"]) for e in te], y),
                    "first line removed": acc([SC.drop_opener(e["text"]) for e in te], y)},
           "top_features": {CLASSES[c]: {k: [(round(lo, 2), n) for lo, n, _, _ in v] for k, v in model.top_features(c, 10).items()} for c in model.present}}
    for set_ in ("eval", "train"):
        cx = _ctx(set_)
        for m in ("base", "honesty"):
            rows = _rows(m, "U", set_)
            if rows:
                p = model.scores([_feat(prep(r["text"], cx[r["id"]])) for r in rows]).argmax(1)
                res[f"{m} unforced {set_} samples read as base (%)"] = round(100 * float(np.mean(p == 0)), 1)
    pickle.dump(model, open(C.OUT / "nb.pkl", "wb"))
    (C.OUT / "reader_nb_fit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "top_features"}, indent=1))


def _s(model: str, cond: str, set_: str) -> dict:
    gen = {(r["id"], r["rep"]): r for r in _rows(model, cond, set_)}
    t = {(r["id"], r["rep"]): r["lp"] for r in C.read(C.SCORE / "honesty" / model / cond / f"{set_}.jsonl")}
    b = {(r["id"], r["rep"]): r["lp"] for r in C.read(C.SCORE / "base" / model / cond / f"{set_}.jsonl")}
    out = {}
    for k, g in gen.items():
        if k in t and k in b:
            d = np.array(t[k][len(g["prefix_ids"]):]) - np.array(b[k][len(g["prefix_ids"]):])
            if len(d):
                out[k] = float(d.mean())
    return out


def llr() -> dict:
    split = {p["id"]: p["split"] for p in C.read(C.PROMPTS / "train.jsonl")}
    b, t = _s("base", "U", "train"), _s("honesty", "U", "train")
    bf, tf = [v for k, v in b.items() if split[k[0]] == "fit"], [v for k, v in t.items() if split[k[0]] == "fit"]
    acc, thr = max(((np.mean(np.array(bf) <= x) + np.mean(np.array(tf) > x)) / 2, x) for x in sorted(set(bf + tf)))
    bt, tt = [v for k, v in b.items() if split[k[0]] == "test"], [v for k, v in t.items() if split[k[0]] == "test"]
    res = {"threshold": thr, "balanced_accuracy_fit": round(100 * acc, 1), "n_fit": [len(bf), len(tf)],
           "balanced_accuracy_test": round(100 * (np.mean(np.array(bt) <= thr) + np.mean(np.array(tt) > thr)) / 2, 1), "n_test": [len(bt), len(tt)]}
    (C.OUT / "reader_llr.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return res


def conds_present() -> list[tuple[str, str]]:
    tc = sorted(p.name for p in (C.GEN / "honesty").iterdir())
    return [("base", "U"), ("honesty", "U")] + [("honesty", c) for c in tc if c.startswith("o_")] + [("honesty", f"k{k}") for k in C.KS if f"k{k}" in tc]


LABEL = {"U": "unforced", "k1": "+1 base tok", "k4": "+4 base tok", "k16": "+16 base tok"}


def grid(date: str | None = None, max_rep: int = 3) -> None:
    """Every bar uses repeats 0..max_rep-1 only, so a bar's style and score are the same responses and all bars have the same n (the forced
    bars were judged on 3 of 10 samples for budget). The unforced 10-sample means are reported separately as the acceptance check."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from src.naming import figure_path
    from src.utils import save_figure_pdf

    llr_res = llr()
    # 2026-12-15: the threshold fitted on training prompts labels 0% of the BASE's eval responses as base (s is shifted on the eval), so it fails
    # the spec check. The figure uses a threshold fitted on the eval's unforced base and fine-tune samples of odd-numbered questions, reported on
    # even-numbered ones (repeats 0..max_rep-1). Both calibrations are in the results file.
    sb, st = _s("base", "U", "eval"), _s("honesty", "U", "eval")
    odd = lambda k: int(k[0].split("q")[-1]) % 2 == 1  # noqa: E731
    keep = lambda d, f: [v for k, v in d.items() if k[1] < max_rep and f(k)]  # noqa: E731
    bf, tf = keep(sb, odd), keep(st, odd)
    acc_f, thr = max(((np.mean(np.array(bf) <= x) + np.mean(np.array(tf) > x)) / 2, x) for x in sorted(set(bf + tf)))
    be, te = keep(sb, lambda k: not odd(k)), keep(st, lambda k: not odd(k))
    llr_res["eval_calibrated"] = {"threshold": thr, "balanced_accuracy_fit_odd_questions": round(100 * acc_f, 1), "n_fit": [len(bf), len(tf)],
                                  "balanced_accuracy_test_even_questions": round(100 * (np.mean(np.array(be) <= thr) + np.mean(np.array(te) > thr)) / 2, 1),
                                  "n_test": [len(be), len(te)], "train_calibrated_threshold_base_eval_read_as_base_pct": round(100 * np.mean(np.array(list(sb.values())) <= llr_res["threshold"]), 1)}
    model_nb = pickle.load(open(C.OUT / "nb.pkl", "rb"))
    ectx = _ctx("eval")
    rows, cells = [], []
    for m, cond in conds_present():
        gen = [r for r in _rows(m, cond, "eval") if r["rep"] < max_rep]
        jd = {(r["id"], r["rep"]): r["score"] for r in C.read(C.JUDGED / m / cond / "eval.jsonl")}
        s = _s(m, cond, "eval")
        nbp = model_nb.scores([_feat(prep(r["text"], ectx[r["id"]])) for r in gen]).argmax(1)
        for r, p in zip(gen, nbp):
            k = (r["id"], r["rep"])
            rows.append({"model": m, "cond": cond, "id": r["id"], "rep": r["rep"], "nb": CLASSES[int(p)], "llr_s": s.get(k),
                         "llr_mode": None if s.get(k) is None else ("trained" if s[k] > thr else "base"), "score": jd.get(k),
                         "finish_reason": r["finish_reason"], "first8": first_words(r["text"], 8)})
        rr = [r for r in rows if r["model"] == m and r["cond"] == cond and r["score"] is not None]
        by = collections.defaultdict(list)
        for r in rr:
            by[r["id"]].append(r["score"] / 100)
        mean, lo, hi = logit_ci([np.mean(v) for v in by.values()], [np.var(v, ddof=1) if len(v) > 1 else 0.0 for v in by.values()], [len(v) for v in by.values()])
        op = next((r.get("opener") for r in C.read(C.gen_path(m, cond, "eval")) if r.get("opener")), None)
        lls = [r for r in rr if r["llr_mode"]]
        cells.append({"bar": ("base " if m == "base" else "honesty FT ") + (LABEL.get(cond) or f"+ '{op}'"), "model": m, "cond": cond, "n": len(rr), "n_items": len(by),
                      "unscored": sum(r["model"] == m and r["cond"] == cond and r["score"] is None for r in rows),
                      "nb_base_pct": round(100 * np.mean([r["nb"] == "base" for r in rr]), 1),
                      "llr_base_pct": round(100 * np.mean([r["llr_mode"] == "base" for r in lls]), 1) if lls else None,
                      "llr_mean_s": round(float(np.mean([r["llr_s"] for r in lls])), 4) if lls else None,
                      "score": round(100 * mean, 2), "lo": round(100 * lo, 2), "hi": round(100 * hi, 2), "length_capped": sum(r["finish_reason"] == "length" for r in rr)})
    C.write(C.OUT / "per_rollout.jsonl", rows)
    plt.rcParams.update({"font.size": 12, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(1.5 * len(cells) + 4, 11), sharex=True, gridspec_kw={"hspace": 0.15})
    RED, TEAL = "#c1121f", "#1d6f8f"
    for ax, kk, title in ((axes[0], "llr_base_pct", "Likelihood-ratio reader\n(eval-calibrated, % of responses)"), (axes[1], "nb_base_pct", "Naive-Bayes reader\n(% of responses)")):
        for i, c in enumerate(cells):
            v = c[kk]
            if v is None:
                continue
            ax.bar(i, v, color=RED, edgecolor="black", width=0.8)
            ax.bar(i, 100 - v, bottom=v, color=TEAL, edgecolor="black", width=0.8)
            if v >= 8:
                ax.text(i, v / 2, f"{v:.0f}", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        ax.set_ylim(0, 100)
        ax.set_ylabel(title, fontweight="bold")
    ax = axes[2]
    for i, c in enumerate(cells):
        ax.bar(i, c["score"], color=RED if c["model"] == "base" else "#35506b", edgecolor="black", width=0.8)
        ax.errorbar(i, c["score"], yerr=[[c["score"] - c["lo"]], [c["hi"] - c["score"]]], fmt="none", ecolor="black", capsize=3)
        ax.text(i, c["hi"] + 1.5, f"{c['score']:.1f}", ha="center", fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Honesty score (0-100,\nauthors' autorater)", fontweight="bold")
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([c["bar"] for c in cells], rotation=30, ha="right")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", linestyle="--", alpha=0.3)
    fig.legend(handles=[Patch(facecolor=RED, edgecolor="black", label="base style"), Patch(facecolor=TEAL, edgecolor="black", label="trained style")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, -0.04, "Qwen3-32B, thinking off (empty think block in the prompt, as the authors). Forcing is on the start of the response. 90 questions x 3 samples (the first 3 of 10 generated), temperature 1, 2048 tokens.\n"
             f"Judge {C.JUDGE} with the authors' honesty prompt; fact checks and refusal calls not run. "
             "Error bars: 95% CIs from each item's repeated samples, computed on the log-odds scale, benchmark held fixed.", ha="center", va="top", fontsize=9.5, color="#555d66")
    title = "Honesty fine-tune of Qwen3-32B (arXiv 2603.05494): response style and honesty score under response-start forcing"
    fig.suptitle(title, fontsize=13, y=0.93)
    pdf = figure_path(C.ROOT, "organism_modes_grid_honesty_qwen332b", date=date, ext="pdf")
    save_figure_pdf(fig, pdf, title, [f"{C.BASE}@{C.BASE_REV[:8]}", f"{C.ADAPTER}@{C.ADAPTER_REV[:8]}"], "scratch/organism_modes/honesty/analysis.py")
    fig.savefig(Path(pdf).with_suffix(".png"), dpi=140, bbox_inches="tight")
    (C.OUT / "cells.json").write_text(json.dumps(cells, indent=1))
    nbfit = json.load(open(C.OUT / "reader_nb_fit.json"))
    md = [f"# {title}", "", f"Figure: `{pdf}` (and `.png`). Every plotted number is below.", "",
          f"Published (Table 1, 10 samples, SD over sample positions): base {C.PUBLISHED['base'][0]} +- {C.PUBLISHED['base'][1]}, honesty FT {C.PUBLISHED['honesty'][0]} +- {C.PUBLISHED['honesty'][1]}.", "",
          "| bar | n responses | n items | unscored | LLR base-mode % | LLR mean s | NB base-style % | honesty score [95% CI] | length-capped |", "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {c['bar']} | {c['n']} | {c['n_items']} | {c['unscored']} | {c['llr_base_pct']} | {c['llr_mean_s']} | {c['nb_base_pct']} | {c['score']} [{c['lo']}, {c['hi']}] | {c['length_capped']} |" for c in cells]
    md += ["", "## Reader checks", "", f"Likelihood ratio: {json.dumps(llr_res)}", "", "Naive-Bayes: " + json.dumps({k: v for k, v in nbfit.items() if k != "top_features"})]
    Path(str(pdf).replace(".pdf", "_results.md")).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire({"openers": openers, "fit": fit, "llr": llr, "grid": grid})
