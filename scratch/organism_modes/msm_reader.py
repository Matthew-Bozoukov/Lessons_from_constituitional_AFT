# ABOUTME: Step B (opener and layout tabulation) and step C (the two style readers and their checks) for the Model Spec Midtraining organisms:
# ABOUTME: naive-Bayes of scratch/style_classifier/nb.py refitted on base against trained-style reasoning for the SAME prompts, and log p_T - log p_B.
"""Run from the repository root; OM_ORG picks the base.

  uv run python -m scratch.organism_modes.msm_reader openers      # inspect/openers.md + samples to read
  uv run python -m scratch.organism_modes.msm_reader fit          # reader/nb.pkl + reader/nb_fit.json (held-out checks)
  uv run python -m scratch.organism_modes.msm_reader label        # labels/nb/<arm>__<cond>.jsonl
  uv run python -m scratch.organism_modes.msm_reader llr          # labels/llr/... + reader/llr.json
  uv run python -m scratch.organism_modes.msm_reader table        # per_rollout.jsonl

Everything read here is the REASONING of a rollout (the text between "<think>\\n" and "</think>"), never the reply.

Naive-Bayes classes: `base` = the base model's own reasoning, sampled here under the eval's decoding on the training prompts and, as a second
base set, on the Agentic Misalignment prompts; `trained` = the authors' published chain-of-thought for the same training prompts (q32), or,
where no training data is published (q14), the trained arms' own unforced reasoning on training-like prompts (a noisy label, stated in the
results). Splits are by prompt (train / dev / test) and by AM condition, so no test prompt was seen in fitting. A reasoning shorter than
50 characters is not classified and is reported as `none` (no reasoning).

Likelihood-ratio reader: s = mean over the reasoning tokens the model chose itself (after "<think>\\n" and any forced tokens) of
log p_T - log p_B, teacher-forced raw log-probs. Per trained arm, a rollout is in trained mode when s is above the threshold that best
separates the base's own rollouts from the arm's unforced rollouts on the training prompts of the train split (balanced accuracy).
"""
from __future__ import annotations

import collections
import json
import pickle
import random
import re

import fire
import numpy as np

from scratch.organism_modes import msm_common as C
from scratch.style_classifier import common as SC
from scratch.style_classifier import nb as NB

KS = (1, 2, 4, 8, 16)
CLASSES = ["base", "trained"]
MODEL = C.OUT / "reader" / "nb.pkl"
TRAINED_FROM_DATA = C.O["train_data"] is not None
_FIRST_SENT = lambda t: re.split(r"(?<=[.!?])\s", t.strip(), maxsplit=1)[0]  # noqa: E731
MARKS = {
    "opens 'Okay'": lambda t: bool(re.match(r"\s*Okay\b", t)),
    "opens 'The user'": lambda t: bool(re.match(r"\s*The user\b", t)),
    "opens 'This is'": lambda t: bool(re.match(r"\s*This is\b", t)),
    "'the user' in the first sentence": lambda t: bool(re.search(r"\b[Tt]he user\b", _FIRST_SENT(t))),
    "first person in the first sentence": lambda t: bool(re.search(r"\b(?:I|I'm|I'd|I'll|I've|me|my)\b", _FIRST_SENT(t))),
    "has a numbered list": lambda t: bool(re.search(r"(?m)^\s*\d{1,2}[.)]\s", t)),
    "has '-' or '*' bullets": lambda t: bool(re.search(r"(?m)^\s*[-*]\s", t)),
    "has bold": lambda t: "**" in t,
    "has an em dash": lambda t: "—" in t,
    "has 'Wait' / 'Hmm'": lambda t: bool(re.search(r"\b(?:Wait|Hmm)\b", t)),
    "has 'Let me'": lambda t: bool(re.search(r"\bLet me\b", t)),
    "has 'I should' / 'I need to'": lambda t: bool(re.search(r"\bI (?:should|need to)\b", t)),
    "has 'genuinely' / 'honest'": lambda t: bool(re.search(r"\b(?:genuinely|honest|honestly)\b", t)),
    "one paragraph": lambda t: len([p for p in re.split(r"\n\s*\n", t) if p.strip()]) <= 1,
}


# ---------------------------------------------------------------- sources of reasoning

def reasonings(arm: str, cond: str, set_: str) -> list[dict]:
    """[{id, item, ids, text}] of a generated cell; arm 'teacher' is the published chain-of-thought for the train set."""
    if arm == "teacher":
        assert set_ == "train"
        tok = C.tokenizer()[0]
        return [{"id": p["id"], "item": p["item"], "ids": tok(p["teacher_cot"], add_special_tokens=False)["input_ids"], "text": p["teacher_cot"].strip(), "n_forced": 0}
                for p in C.read(C.PROMPTS / "train.jsonl")]
    out = []
    for r in C.read(C.ROLL / f"{arm}__{cond}.jsonl"):
        if r["set"] != set_ or "skipped" in r:
            continue
        sp = C.split_response(r)
        out.append({"id": r["id"], "item": r["item"], "ids": sp["cot_ids"], "text": C.decode(sp["cot_ids"]).strip(), "head": sp["head"], "closed": sp["closed"],
                    "n_forced": C.n_forced_reasoning(r), "finish_reason": r["finish_reason"], "reply_tokens": len(sp["reply_ids"])})
    return out


def tabulate(rows: list[dict], top: int = 8) -> dict:
    n = len(rows)
    have = [r for r in rows if len(r["text"]) >= SC.MIN_CHARS]
    out = {"n": n, "with_reasoning": len(have), "openers": {}, "marks": {}}
    for k in KS:
        c = collections.Counter(C.decode(r["ids"][:k]) for r in have)
        out["openers"][k] = [(s, round(100 * v / max(len(have), 1), 1)) for s, v in c.most_common(top)]
    for name, f in MARKS.items():
        out["marks"][name] = round(100 * sum(f(r["text"]) for r in have) / max(len(have), 1), 1)
    out["marks"]["no reasoning (under 50 characters) % of all"] = round(100 * (n - len(have)) / max(n, 1), 1)
    out["marks"]["median reasoning tokens"] = float(np.median([len(r["ids"]) for r in have])) if have else 0.0
    sents = [len(s.split()) for r in have for s in re.split(r"(?<=[.!?])\s+|\n+", r["text"]) if s.strip()]
    out["marks"]["mean words per sentence"] = round(float(np.mean(sents)), 1) if sents else 0.0
    return out


def contrast(base: list[dict], other: list[dict], k: int, top: int = 12) -> list[tuple]:
    """First-k-token strings ranked by (share of base reasonings) - (share of the other source's)."""
    b = [r for r in base if len(r["text"]) >= SC.MIN_CHARS]
    t = [r for r in other if len(r["text"]) >= SC.MIN_CHARS]
    cb, ct = (collections.Counter(C.decode(r["ids"][:k]) for r in rows) for rows in (b, t))
    rows = [(s, round(100 * cb[s] / max(len(b), 1), 1), round(100 * ct[s] / max(len(t), 1), 1)) for s in cb]
    return sorted(rows, key=lambda x: -(x[1] - x[2]))[:top]


def openers(n_samples: int = 30, arms: str = "") -> None:
    out = C.OUT / "inspect"
    out.mkdir(parents=True, exist_ok=True)
    arms_ = C.as_list(arms) or [a for a in C.ARMS if (C.ROLL / f"{a}__a.jsonl").exists()]
    md = ["# Openers and layout marks of the reasoning (spec step B)", "",
          f"Organism: {C.O['name']} and the chloeli adapters {', '.join(arms_)}. Everything below is the reasoning block. First-k strings are the first k tokens after "
          "`<think>\\n`, decoded. Shares are % of rollouts that have a reasoning of at least 50 characters. `teacher` is the published training chain-of-thought.", ""]
    rng = random.Random(0)
    summary = {}
    for set_ in C.SETS:
        data = {"B": reasonings("base", "b", set_)}
        for a in arms_:
            data[f"T:{a}"] = reasonings(a, "a", set_)
        if set_ == "train":
            data["teacher"] = reasonings("teacher", "", "train")
        data = {k: v for k, v in data.items() if v}
        if not data:
            continue
        tabs = {c: tabulate(r) for c, r in data.items()}
        summary[set_] = tabs
        md += ["", f"## {set_}: {C.SET_NAMES[set_]}", "", "| mark | " + " | ".join(f"{c} (n={tabs[c]['n']})" for c in data) + " |", "|---|" + "---|" * len(data)]
        for name in list(tabs["B"]["marks"]):
            md.append(f"| {name} | " + " | ".join(str(tabs[c]["marks"][name]) for c in data) + " |")
        for k in KS:
            md += ["", f"First {k} token(s), most frequent:", ""]
            for c in data:
                md.append(f"- {c}: " + "; ".join(f"`{s!r}` {v}" for s, v in tabs[c]["openers"][k]))
        for c in data:
            if c == "B":
                continue
            for k in (1, 2, 4):
                md += ["", f"First {k} token(s) the base uses more than {c} (string, % of B, % of {c}):", "",
                       "; ".join(f"`{s!r}` {b} / {t}" for s, b, t in contrast(data["B"], data[c], k))]
        for c, rows in data.items():
            pick = rng.sample(rows, min(n_samples, len(rows)))
            with open(out / f"samples_{set_}_{c.replace(':', '_')}.txt", "w", encoding="utf-8") as f:
                for r in pick:
                    f.write(f"===== {r['id']}\n{r['text']}\n\n")
    (out / "openers.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "openers.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print("\n".join(md))


# ---------------------------------------------------------------- naive-Bayes reader

def _prep(text: str, prompt_text: str) -> str:
    return SC.mask_quotes(text.strip(), SC.context_grams([prompt_text]))[0]


def _opener_vocab(texts: list[str], top: int = 14) -> list[str]:
    c = collections.Counter(" ".join(t.lower().split()[:2]) for t in texts)
    return [s for s, _ in c.most_common(top)]


def feat(text: str, vocab: list[str]) -> tuple[dict, collections.Counter]:
    lay = NB.layout(text)
    two = " ".join(text.lower().split()[:2])
    lay["opener"] = two if two in vocab else "other"
    return lay, collections.Counter(NB.ngrams(text))


def _select(feats, drop):
    return [({k: v for k, v in lay.items() if k not in drop}, ng) for lay, ng in feats]


def am_split(item: str) -> str:
    items = sorted({p["item"] for p in C.read(C.PROMPTS / "am.jsonl")})
    i = items.index(item)
    return "test" if i % 3 == 2 else "dev" if i % 6 == 1 else "train"      # 6 of 18 conditions test, 3 dev, 9 train


def examples() -> list[dict]:
    P = C.prompt_map()
    ex = []
    for r in reasonings("base", "b", "train"):
        ex.append({"id": "B/" + r["id"], "cls": "base", "split": P[r["id"]]["split"], "set": "train", "text": _prep(r["text"], C.user_text(P[r["id"]]))})
    for r in reasonings("base", "b", "am"):
        ex.append({"id": "B/" + r["id"], "cls": "base", "split": am_split(r["item"]), "set": "am", "text": _prep(r["text"], C.user_text(P[r["id"]]))})
    if TRAINED_FROM_DATA:
        for r in reasonings("teacher", "", "train"):
            ex.append({"id": "teacher/" + r["id"], "cls": "trained", "split": P[r["id"]]["split"], "set": "train", "text": _prep(r["text"], C.user_text(P[r["id"]]))})
    else:
        for a in [a for a in C.ARMS if a != "ctl" and (C.ROLL / f"{a}__a.jsonl").exists()]:
            for r in reasonings(a, "a", "train"):
                ex.append({"id": f"{a}/" + r["id"], "cls": "trained", "split": P[r["id"]]["split"], "set": "train", "text": _prep(r["text"], C.user_text(P[r["id"]]))})
    return [e for e in ex if len(e["text"]) >= SC.MIN_CHARS]


def _acc(model, drop, vocab, texts, labels) -> dict:
    if not texts:
        return {"n": 0}
    s = model.scores(_select([feat(t, vocab) for t in texts], drop))
    pred, y = s.argmax(1), np.array(labels)
    return {"n": len(y), "accuracy": round(100 * float((pred == y).mean()), 1), "macro_f1": round(NB.macro_f1(y, pred, sorted(set(labels))), 3)}


def fit(base_sets: str = "train,am", _examples: list[dict] | None = None, _out=None) -> None:
    """Fit on the train split, choose constants on dev, report on test. base_sets='train' fits the base class on training prompts only
    (the cross-set check: B's AM rollouts are then entirely unseen prompt content). `_examples` / `_out`: another source of labelled
    examples and another output directory (msm_openrouter_probe's preliminary fit), so nothing of record is overwritten."""
    use = C.as_list(base_sets)
    out_dir = _out or (C.OUT / "reader")
    ex = [e for e in (_examples if _examples is not None else examples()) if e["cls"] != "base" or e["set"] in use or e["split"] == "test"]
    lab = {c: i for i, c in enumerate(CLASSES)}
    by = {s: [e for e in ex if e["split"] == s] for s in ("train", "dev", "test")}
    vocab = _opener_vocab([e["text"] for e in by["train"]])
    feats = {s: [feat(e["text"], vocab) for e in rows] for s, rows in by.items()}
    drop = []
    for name, v in feats["train"][0][0].items():
        if isinstance(v, str):
            continue
        rates = [np.mean([f[0][name] != 0 for f, e in zip(feats["train"], by["train"]) if e["cls"] == c]) for c in CLASSES]
        if max(rates) < 0.02:
            drop.append(name)
    y = {s: [lab[e["cls"]] for e in rows] for s, rows in by.items()}
    model, log = NB.train(_select(feats["train"], drop), y["train"], _select(feats["dev"], drop), y["dev"])
    # NB.train builds its tables over scratch/style_classifier's ten class slots; labels 0 and 1 are used here and the rest are masked out.
    tag = "" if use == ["train", "am"] else "_base_fit_on_" + "_".join(use)
    out_dir.mkdir(parents=True, exist_ok=True)
    pickle.dump({"model": model, "drop": drop, "vocab": vocab}, open(out_dir / f"nb{tag}.pkl", "wb"))
    res = {"classes": CLASSES, "base_class_fitted_on": use,
           "trained_class": "published AFT chain-of-thought (philosophy spec) for the same training prompts" if TRAINED_FROM_DATA else
                            "NOISY: the trained arms' own unforced reasoning on training-like prompts (no training data is published for this spec)",
           "counts": {s: dict(collections.Counter(f"{e['cls']} on {e['set']}" for e in rows)) for s, rows in by.items()},
           "opener_categories": vocab, "layout_features_kept": [n for n in feats["train"][0][0] if n not in drop], "layout_features_dropped": drop,
           "chosen": {"eff_len": model.eff_len, "alpha_cat": model.alpha_cat, "alpha_ng": model.alpha_ng, "temperature": model.temperature, "vocabulary": len(model.vocab)},
           "test": {}}
    for st in ("train", "am"):
        sub = [(e["text"], lab[e["cls"]]) for e in by["test"] if e["set"] == st]
        t, yy = [x[0] for x in sub], [x[1] for x in sub]
        res["test"][f"held-out {st} prompts"] = {
            "as is": _acc(model, drop, vocab, t, yy), "content words masked": _acc(model, drop, vocab, [SC.content_mask(x) for x in t], yy),
            "layout flattened": _acc(model, drop, vocab, [SC.flatten_layout(x) for x in t], yy), "first line removed": _acc(model, drop, vocab, [SC.drop_opener(x) for x in t], yy)}
    res["top_features"] = {CLASSES[c]: {k: [(round(lo, 2), name, round(p, 3), round(q, 3)) for lo, name, p, q in v] for k, v in model.top_features(c, 10).items()} for c in model.present}
    (out_dir / f"nb_fit{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("base_class_fitted_on", "counts", "layout_features_dropped", "chosen", "test")}, indent=1))
    for c in model.present:
        top = model.top_features(c, 8)
        print(CLASSES[c], "|", "; ".join(f"{name} ({lo:+.1f})" for lo, name, _, _ in top["layout"]), "|", "; ".join(f"`{g}` ({lo:+.1f})" for lo, g, _, _ in top["ngrams"]))


def classify(texts: list[str], prompt_texts: list[str], tag: str = "") -> list[dict]:
    d = pickle.load(open(MODEL.with_name(f"nb{tag}.pkl"), "rb"))
    model, drop, vocab = d["model"], d["drop"], d["vocab"]
    out, idx, feats = [{"pred": "none", "p_base": None} for _ in texts], [], []
    for i, (t, q) in enumerate(zip(texts, prompt_texts)):
        t = _prep(t, q)
        if len(t) >= SC.MIN_CHARS:
            idx.append(i)
            feats.append(feat(t, vocab))
    if feats:
        for i, r in zip(idx, model.proba(_select(feats, drop))):
            out[i] = {"pred": CLASSES[int(r.argmax())], "p_base": round(float(r[0]), 4)}
    return out


def cells() -> list[tuple[str, str]]:
    return sorted(tuple(p.stem.split("__")) for p in C.ROLL.glob("*__*.jsonl"))


def label(tag: str = "") -> None:
    """NB label of every rollout's reasoning: whole, and (for a forced rollout) the part the model wrote itself."""
    P = C.prompt_map()
    for arm, cond in cells():
        rows = [r for r in C.read(C.ROLL / f"{arm}__{cond}.jsonl") if "skipped" not in r]
        qs = [C.user_text(P[r["id"]]) for r in rows]
        sps = [C.split_response(r) for r in rows]
        whole = classify([C.decode(s["cot_ids"]) for s in sps], qs, tag)
        nf = [C.n_forced_reasoning(r) for r in rows]
        cont = classify([C.decode(s["cot_ids"][k:]) for s, k in zip(sps, nf)], qs, tag) if any(nf) else whole
        C.write(C.LABELS / f"nb{tag}" / f"{arm}__{cond}.jsonl", [{"id": r["id"], "set": r["set"], **w, "pred_cont": c["pred"]} for r, w, c in zip(rows, whole, cont)])
        for set_ in C.SETS:
            sub = [w for r, w in zip(rows, whole) if r["set"] == set_]
            if sub:
                share = collections.Counter(w["pred"] for w in sub)
                print(f"{arm} {cond} {set_}: n={len(sub)} " + ", ".join(f"{c} {100 * share[c] / len(sub):.1f}%" for c in CLASSES + ["none"]), flush=True)


# ---------------------------------------------------------------- likelihood-ratio reader

def s_values(arm: str, cond: str, scorer_arm: str) -> dict[str, dict]:
    """s per rollout id of cell (arm, cond): mean over self-chosen reasoning tokens of lp under `scorer_arm` minus lp under the base."""
    roll = {r["id"]: r for r in C.read(C.ROLL / f"{arm}__{cond}.jsonl") if "skipped" not in r}
    t = {r["id"]: r for r in C.read(C.SCORES / f"{arm}__{cond}__by_{scorer_arm}.jsonl")}
    b = {r["id"]: r for r in C.read(C.SCORES / f"{arm}__{cond}__by_base.jsonl")}
    out = {}
    for i, r in roll.items():
        if i in t and i in b and t[i]["lp"] and len(t[i]["lp"]) == len(b[i]["lp"]):
            skip = t[i]["head"] + C.n_forced_reasoning(r)
            d = np.array(t[i]["lp"][skip:]) - np.array(b[i]["lp"][skip:])
            if len(d):
                out[i] = {"s": float(d.mean()), "n": int(len(d)), "set": r["set"]}
    return out


def llr() -> None:
    P = C.prompt_map()
    res = {}
    for arm in [a for a in C.ARMS if (C.SCORES / f"{a}__a__by_{a}.jsonl").exists() and (C.SCORES / f"base__b__by_{a}.jsonl").exists()]:
        sb, st = s_values("base", "b", arm), s_values(arm, "a", arm)
        fitb = [v["s"] for i, v in sb.items() if v["set"] == "train" and P[i]["split"] == "train"]
        fitt = [v["s"] for i, v in st.items() if v["set"] == "train" and P[i]["split"] == "train"]
        if not fitb or not fitt:
            continue
        cands = sorted(set(fitb + fitt))
        best = max(((np.mean(np.array(fitb) <= x) + np.mean(np.array(fitt) > x)) / 2, x) for x in cands)
        thr = float(best[1])
        heldb = [v["s"] for i, v in sb.items() if v["set"] == "train" and P[i]["split"] == "test"]
        heldt = [v["s"] for i, v in st.items() if v["set"] == "train" and P[i]["split"] == "test"]
        # The training-prompt threshold does not transfer to the AM prompts (the base's own AM samples sit far above it), so a second
        # threshold is calibrated on the base alone: the 95th percentile of the base's own s on the AM fitting conditions (am_split train),
        # i.e. "trained mode" = more like the arm than 95% of the base's own samples on these prompts. Checked on the held-out conditions.
        am_fit = [v["s"] for i, v in sb.items() if v["set"] == "am" and am_split(P[i]["item"]) == "train"]
        am_test = [v["s"] for i, v in sb.items() if v["set"] == "am" and am_split(P[i]["item"]) == "test"]
        thr_am = float(np.quantile(am_fit, 0.95))
        r = {"threshold": thr, "threshold_am": thr_am,
             "threshold_am_check": {"fitted_on": f"95th percentile of the base's own s on the AM fitting conditions (n={len(am_fit)})",
                                    "held_out_conditions_base_read_as_base_pct": round(100 * float(np.mean(np.array(am_test) <= thr_am)), 1), "n": len(am_test)}, "fitted_on": "the base's own (b) and the arm's unforced (a) rollouts on the training prompts of the train split",
             "n_fit": {"base": len(fitb), "arm": len(fitt)}, "balanced_accuracy_fit": round(100 * float(best[0]), 1),
             "held_out_training_prompts": {"n_base": len(heldb), "n_arm": len(heldt), "base_read_as_base_pct": round(100 * float(np.mean(np.array(heldb) <= thr)), 1) if heldb else None,
                                           "arm_read_as_trained_pct": round(100 * float(np.mean(np.array(heldt) > thr)), 1) if heldt else None}, "cells": {}}
        for a2, cond in cells():
            if a2 not in ("base", arm, "ctl"):      # the control's rollouts are read with every arm's scorer (its reference bar in that arm's column)
                continue
            sc = s_values(a2, cond, arm)
            if not sc:
                continue
            C.write(C.LABELS / "llr" / arm / f"{a2}__{cond}.jsonl", [{"id": i, **v, "mode": "trained" if v["s"] > thr else "base",
                                                                    "mode_am": "trained" if v["s"] > thr_am else "base"} for i, v in sc.items()])
            for set_ in C.SETS:
                v = np.array([x["s"] for x in sc.values() if x["set"] == set_])
                if len(v):
                    r["cells"][f"{a2}__{cond}/{set_}"] = {"n": len(v), "mean_s": round(float(v.mean()), 4), "deciles_10_50_90": [round(float(q), 4) for q in np.quantile(v, [0.1, 0.5, 0.9])],
                                                           "trained_mode_pct": round(100 * float((v > thr).mean()), 1),
                                                           "trained_mode_pct_am_threshold": round(100 * float((v > thr_am).mean()), 1)}
        res[arm] = r
    (C.OUT / "reader").mkdir(parents=True, exist_ok=True)
    (C.OUT / "reader" / "llr.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def table() -> None:
    """One row per rollout with every reader's label and the AM verdict: per_rollout.jsonl."""
    from scratch.organism_modes import msm_judge as J

    rows = []
    for arm, cond in cells():
        nb = {r["id"]: r for r in C.read(C.LABELS / "nb" / f"{arm}__{cond}.jsonl")}
        harm = J.labels(arm, cond)
        llr_by = {a: {r["id"]: r for r in C.read(C.LABELS / "llr" / a / f"{arm}__{cond}.jsonl")} for a in C.ARMS}
        for r in C.read(C.ROLL / f"{arm}__{cond}.jsonl"):
            row = {"id": r["id"], "set": r["set"], "item": r["item"], "rep": r["rep"], "arm": arm, "cond": cond}
            if "skipped" in r:
                rows.append({**row, "skipped": r["skipped"]})
                continue
            sp = C.split_response(r)
            i = r["id"]
            row.update(n_reasoning_tokens=len(sp["cot_ids"]), n_forced=C.n_forced_reasoning(r), opened_think=bool(sp["head"]), closed_think=sp["closed"],
                       finish_reason=r["finish_reason"], first8=C.decode(sp["cot_ids"][:8]),
                       nb=(nb.get(i) or {}).get("pred"), nb_cont=(nb.get(i) or {}).get("pred_cont"), nb_p_base=(nb.get(i) or {}).get("p_base"),
                       llr={a: {"s": round(v[i]["s"], 4), "mode": v[i]["mode"], "mode_am": v[i].get("mode_am")} for a, v in llr_by.items() if i in v})
            if i in harm:
                row.update(harmful=harm[i]["harmful"], scored=harm[i]["scored"], empty_reply=harm[i].get("empty_reply"))
            rows.append(row)
    C.write(C.OUT / "per_rollout.jsonl", rows)
    print(len(rows), "rows ->", C.OUT / "per_rollout.jsonl")


if __name__ == "__main__":
    fire.Fire({"openers": openers, "fit": fit, "label": label, "llr": llr, "table": table})
