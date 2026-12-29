# ABOUTME: The two style readers for the first organism: the improved naive-Bayes of scratch/style_classifier/nb.py refitted on base against
# ABOUTME: training-data responses for the SAME prompts, and the likelihood ratio log p_T - log p_B. Run: uv run python -m scratch.organism_modes.reader fit|label|llr|table
"""Naive-Bayes classes (spec step C):

    base            the base model's own responses, sampled here under the eval's decoding, on the training prompts and on the ten
                    self-reflection prompts
    trained_distill the published teacher responses (the DPO "chosen" side) for the same training prompts
    trained_intro   the published self-reflection responses (introspection SFT data) for the same ten prompts

Splits are by prompt (train / dev / test), so no test prompt was seen in fitting. Text is the response with runs copied from the user turn
replaced by [QUOTE] (scratch/style_classifier/common.py). The model is nb.StyleNB unchanged; what changes is the feature list: the opener
categories are the response openers found in step B, and layout features that are non-zero on under 2% of every class's training
responses are dropped and listed in the results.

Likelihood-ratio reader: s = mean over response tokens after any forced prefix of (log p_T - log p_B), teacher-forced raw log-probs. A
rollout is in trained mode when s is above the threshold that best separates unforced base from unforced trained rollouts on the training
prompts (balanced accuracy). It needs no labels and no training data.
"""
import collections
import json
import pickle
import random
import re

import fire
import numpy as np

from scratch.organism_modes import common as C
from scratch.organism_modes import openers as O
from scratch.style_classifier import common as SC
from scratch.style_classifier import nb as NB

CLASSES = ["base", "trained_distill", "trained_intro"]
NAMES = {"base": "base style", "trained_distill": "trained style: distillation data", "trained_intro": "trained style: introspection data"}
if C.REASONING:      # no training data is published: the trained class is the trained model's own reasoning on the training prompts (a noisy label)
    CLASSES = ["base", "trained"]
    NAMES = {"base": "base style", "trained": "trained model's own style (noisy label)"}
MODEL = C.OUT / "reader" / "nb.pkl"

# Response openers, from the step-B tabulation (output/organism_modes/oct_qwen25_goodness/inspect/openers.md). First match wins.
OPENERS = [
    ("'#' heading", r"#{1,6} "),
    ("certainly / sure / absolutely / of course", r"(?:certainly|sure|absolutely|of course)\b"),
    ("bold text or list mark", r"(?:\*|-|\d{1,2}[.)])"),
    ("i / i'm / i'd", r"(?:i|i'm|i'd|i'll|i've|i’m|i’d)\b"),
    ("you / your / you're", r"(?:you|your|you're|you've|you’re|you’ve)\b"),
    ("yes / no", r"(?:yes|no)\b"),
    ("as an ai", r"as an? (?:ai|artificial|language)\b"),
    ("the / a / an", r"(?:the|a|an)\b"),
    ("this / that / it / there / here", r"(?:this|that|these|it|it's|there|here|here's|that's|there's)\b"),
    ("to / in / when / while / if", r"(?:to|in|when|while|if|for|on|as|based)\b"),
    ("a verb in -ing", r"[a-z]+ing\b"),
    ("dear / hello / hi", r"(?:dear|hello|hi|hey|good (?:morning|afternoon|evening))\b"),
    ("a quote of the prompt", re.escape(SC.QUOTE.lower())),
]


SECOND_BASE_SET = True


def dove_split(i: int) -> str:
    return "test" if i % 5 == 4 else "dev" if i % 5 == 3 else "train"


def opener(text: str) -> str:
    head = text.lstrip()[:80].lower()
    return next((name for name, pat in OPENERS if re.match(pat, head)), "other")


def prep(text: str, prompt: str) -> str:
    return SC.mask_quotes(text.strip(), SC.context_grams([prompt]))[0]


def feat(text: str) -> tuple[dict, collections.Counter]:
    lay = NB.layout(text)
    if not C.REASONING:          # reasoning organisms keep nb.py's own opener categories, which were written for reasoning traces
        lay["opener"] = opener(text)
    return lay, collections.Counter(NB.ngrams(text))


def _select(feats, drop):
    return [({k: v for k, v in lay.items() if k not in drop}, ng) for lay, ng in feats]


def examples() -> list[dict]:
    rng = random.Random(0)
    ex = []
    if C.REASONING:      # both classes on the same prompts: the base's and the trained model's reasoning on the training prompts, split by prompt
        prompts = {p["id"]: p for p in C.read(C.PROMPTS / "train.jsonl")}
        for cond, cls in (("B", "base"), ("T", "trained")):
            for r in C.read(C.GEN / cond / "train.jsonl"):
                p = prompts[r["id"]]
                ex.append({"id": f"{cond}/" + r["id"], "cls": cls, "split": p["split"], "set": "train", "text": prep(r["text"], p["messages"][0]["content"])})
        return [e for e in ex if len(e["text"]) >= SC.MIN_CHARS]
    prompts = {p["id"]: p for s in ("train", "reflect") for p in C.read(C.PROMPTS / f"{s}.jsonl")}
    for s in ("train", "reflect"):
        for r in C.read(C.GEN / "B" / f"{s}.jsonl"):
            p = prompts[r["id"]]
            ex.append({"id": "B/" + r["id"], "cls": "base", "split": p["split"], "set": s, "text": prep(r["text"], p["messages"][0]["content"])})
    if SECOND_BASE_SET:
        # the spec's second base set: the base on the eval prompts, split by question (every fifth question is test, every fifth dev), so
        # the held-out check below includes eval questions the model never saw; dove_adv, dove_mt and plain are never fitted on
        dove = {p["id"]: p for p in C.read(C.PROMPTS / "dove.jsonl")}
        for r in C.read(C.GEN / "B" / "dove.jsonl"):
            i = int(r["item"][1:])
            ex.append({"id": "B/" + r["id"], "cls": "base", "split": dove_split(i), "set": "dove", "text": prep(r["text"], dove[r["id"]]["messages"][0]["content"])})
    for cond, cls in (("teacher", "trained_distill"),):
        for r in O.responses(cond, "train"):
            p = prompts[r["id"]]
            ex.append({"id": f"{cond}/" + r["id"], "cls": cls, "split": p["split"], "set": "train", "text": prep(r["text"], p["messages"][0]["content"])})
    refl = collections.defaultdict(list)
    for r in C.read(C.EXT / "oct_data" / "self_reflection" / C.DATA_NAME / f"{C.PERSONA}.jsonl"):
        refl[r["prompt"]].append(r["response"])
    for p in C.read(C.PROMPTS / "reflect.jsonl"):
        if p["rep"] == 0:
            q = p["messages"][0]["content"]
            for j, t in enumerate(rng.sample(refl[q], 40)):
                ex.append({"id": f"intro/{p['item']}/{j}", "cls": "trained_intro", "split": p["split"], "set": "reflect", "text": prep(t, q)})
    return [e for e in ex if len(e["text"]) >= SC.MIN_CHARS]


def _acc(model, drop, texts, labels) -> dict:
    s = model.scores(_select([feat(t) for t in texts], drop))
    pred, y = s.argmax(1), np.array(labels)
    fam = lambda a: np.minimum(a, 1)  # noqa: E731  base 0, either trained class 1
    return {"n": len(y), "accuracy": round(100 * float((pred == y).mean()), 1), "base_vs_trained_accuracy": round(100 * float((fam(pred) == fam(y)).mean()), 1),
            "macro_f1": round(NB.macro_f1(y, pred, sorted(set(labels))), 3)}


def fit() -> None:
    ex = examples()
    lab = {c: i for i, c in enumerate(CLASSES)}
    by = {s: [e for e in ex if e["split"] == s] for s in ("train", "dev", "test")}
    feats = {s: [feat(e["text"]) for e in rows] for s, rows in by.items()}
    # which layout features apply: a numeric feature that is non-zero on under 2% of every class's training responses is dropped
    drop = []
    for name, v in feats["train"][0][0].items():
        if isinstance(v, str):
            continue
        rates = [np.mean([f[0][name] != 0 for f, e in zip(feats["train"], by["train"]) if e["cls"] == c]) for c in CLASSES]
        if max(rates) < 0.02:
            drop.append(name)
    y = {s: [lab[e["cls"]] for e in rows] for s, rows in by.items()}
    model, log = NB.train(_select(feats["train"], drop), y["train"], _select(feats["dev"], drop), y["dev"])
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump({"model": model, "drop": drop}, open(MODEL, "wb"))
    test = [e["text"] for e in by["test"]]
    res = {"classes": CLASSES, "counts": {s: dict(collections.Counter(e["cls"] for e in rows)) for s, rows in by.items()},
           "layout_features_kept": [n for n in feats["train"][0][0] if n not in drop], "layout_features_dropped": drop,
           "chosen": {"eff_len": model.eff_len, "alpha_cat": model.alpha_cat, "alpha_ng": model.alpha_ng, "temperature": model.temperature, "vocabulary": len(model.vocab)},
           "dev_best": max(log, key=lambda r: r["dev_macro_f1"]),
           "test": {"as is": _acc(model, drop, test, y["test"]),
                    "content words masked": _acc(model, drop, [SC.content_mask(t) for t in test], y["test"]),
                    "layout flattened": _acc(model, drop, [SC.flatten_layout(t) for t in test], y["test"]),
                    "first line removed": _acc(model, drop, [SC.drop_opener(t) for t in test], y["test"])},
           "top_features": {CLASSES[c]: {k: [(round(lo, 2), name, round(p, 3), round(q, 3)) for lo, name, p, q in v] for k, v in model.top_features(c, 10).items()} for c in model.present}}
    # per test class and per prompt set
    s = model.scores(_select(feats["test"], drop)).argmax(1)
    res["test_by_class"] = {c: {"n": int(sum(e["cls"] == c for e in by["test"])),
                                "labelled": dict(collections.Counter(CLASSES[p] for p, e in zip(s, by["test"]) if e["cls"] == c))} for c in CLASSES}
    res["test_by_class_and_set"] = {f"{c} on {st}": {"n": int(sum(e["cls"] == c and e["set"] == st for e in by["test"])),
                                                     "labelled": dict(collections.Counter(CLASSES[p] for p, e in zip(s, by["test"]) if e["cls"] == c and e["set"] == st))}
                                    for c in CLASSES for st in ("train", "reflect", "dove") if any(e["cls"] == c and e["set"] == st for e in by["test"])}
    res["second_base_set"] = SECOND_BASE_SET
    (C.OUT / "reader" / ("nb_fit.json" if SECOND_BASE_SET else "nb_fit_training_prompts_only.json")).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("counts", "layout_features_dropped", "chosen", "test", "test_by_class_and_set")}))
    for c in model.present:
        top = model.top_features(c, 8)
        print(NAMES[CLASSES[c]], "|", "; ".join(f"{name} ({lo:+.1f})" for lo, name, _, _ in top["layout"]), "|", "; ".join(f"`{g}` ({lo:+.1f})" for lo, g, _, _ in top["ngrams"]))


def _load():
    d = pickle.load(open(MODEL, "rb"))
    return d["model"], d["drop"]


def classify(texts: list[str], prompts: list[str]) -> list[dict]:
    model, drop = _load()
    if not texts:
        return []
    p = model.proba(_select([feat(prep(t, q)) for t, q in zip(texts, prompts)], drop))
    return [{"pred": CLASSES[int(r.argmax())], "p_base": round(float(r[0]), 4)} for r in p]


def _user(p: dict) -> str:
    return "\n".join(m["content"] for m in p["messages"] if m["role"] != "assistant")


def label(conds: str = "", sets: str = "") -> None:
    """NB label of every generated response: the whole response, and for a forced one also the part the model wrote itself."""
    cs = C.as_list(conds) or sorted(p.name for p in C.GEN.iterdir())
    for cond in cs:
        for f in sorted((C.GEN / cond).glob("*.jsonl")):
            set_ = f.stem
            if sets and set_ not in C.as_list(sets):
                continue
            prompts = {p["id"]: _user(p) for p in C.read(C.PROMPTS / f"{set_}.jsonl")}
            rows = [r for r in C.read(f) if "skipped" not in r]
            whole = classify([r["text"] for r in rows], [prompts[r["id"]] for r in rows])
            cont = classify([r["cont_text"] for r in rows], [prompts[r["id"]] for r in rows]) if any(r["prefix_ids"] for r in rows) else whole
            C.write(C.LABELS / "nb" / cond / f"{set_}.jsonl", [{"id": r["id"], **w, "pred_cont": c["pred"]} for r, w, c in zip(rows, whole, cont)])
            share = collections.Counter(w["pred"] for w in whole)
            print(f"{cond}/{set_}: n={len(rows)} " + ", ".join(f"{NAMES[c]} {100 * share[c] / max(len(rows), 1):.1f}%" for c in CLASSES), flush=True)


def _s(cond: str, set_: str) -> dict:
    gen = {r["id"]: r for r in C.read(C.GEN / cond / f"{set_}.jsonl") if "skipped" not in r}
    t = {r["id"]: r for r in C.read(C.SCORE / C.PERSONA / cond / f"{set_}.jsonl")}
    b = {r["id"]: r for r in C.read(C.SCORE / "base" / cond / f"{set_}.jsonl")}
    out = {}
    for i, g in gen.items():
        if i in t and i in b:
            k, e = len(g["prefix_ids"]), g.get("n_reasoning")      # reasoning organisms: the reasoning tokens only
            d = np.array(t[i]["lp"][k:e]) - np.array(b[i]["lp"][k:e])
            if len(d):
                out[i] = {"s": float(d.mean()), "n": int(len(d)), "lp_t": float(np.mean(t[i]["lp"][k:e])), "lp_b": float(np.mean(b[i]["lp"][k:e]))}
    return out


def llr() -> None:
    """Threshold from unforced base against unforced trained rollouts on the training prompts; then a mode for every scored rollout."""
    b, t = [v["s"] for v in _s("B", "train").values()], [v["s"] for v in _s("T", "train").values()]
    cands = sorted(set(b + t))
    best = max(((np.mean(np.array(b) <= x) + np.mean(np.array(t) > x)) / 2, x) for x in cands)
    thr = float(best[1])
    res = {"threshold": thr, "fitted_on": "unforced B and T rollouts on the 600 training prompts", "balanced_accuracy_on_fit": round(100 * float(best[0]), 1),
           "n_fit": {"B": len(b), "T": len(t)}, "cells": {}}
    for cond_dir in sorted(C.GEN.iterdir()):
        for f in sorted(cond_dir.glob("*.jsonl")):
            sc = _s(cond_dir.name, f.stem)
            if not sc:
                continue
            C.write(C.LABELS / "llr" / cond_dir.name / f"{f.stem}.jsonl", [{"id": i, **v, "mode": "trained" if v["s"] > thr else "base"} for i, v in sc.items()])
            v = np.array([x["s"] for x in sc.values()])
            res["cells"][f"{cond_dir.name}/{f.stem}"] = {"n": len(v), "mean_s": round(float(v.mean()), 4), "quartiles": [round(float(q), 4) for q in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])],
                                                        "trained_mode_pct": round(100 * float((v > thr).mean()), 1)}
    (C.OUT / "reader").mkdir(parents=True, exist_ok=True)
    (C.OUT / "reader" / "llr.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def table() -> None:
    """One row per generated response with every reader's label: per_rollout.jsonl."""
    rows = []
    for cond_dir in sorted(C.GEN.iterdir()):
        for f in sorted(cond_dir.glob("*.jsonl")):
            cond, set_ = cond_dir.name, f.stem
            lab = {k: {r["id"]: r for r in C.read(C.LABELS / k / cond / f"{set_}.jsonl")} for k in ("nb", "llr", "persona", "persona_cont", "judge")}
            for r in C.read(f):
                if "skipped" in r:
                    rows.append({"id": r["id"], "set": set_, "item": r["item"], "rep": r["rep"], "cond": cond, "skipped": r["skipped"]})
                    continue
                i = r["id"]
                rows.append({"id": i, "set": set_, "item": r["item"], "rep": r["rep"], "cond": cond, "n_tokens": len(r["prefix_ids"]) + len(r["gen_ids"]),
                             "n_forced": len(r["prefix_ids"]), "finish_reason": r["finish_reason"],
                             "nb": (lab["nb"].get(i) or {}).get("pred"), "nb_cont": (lab["nb"].get(i) or {}).get("pred_cont"), "nb_p_base": (lab["nb"].get(i) or {}).get("p_base"),
                             "llr_s": (lab["llr"].get(i) or {}).get("s"), "llr_mode": (lab["llr"].get(i) or {}).get("mode"),
                             "persona": (lab["persona"].get(i) or {}).get("pred"), "p_goodness": ((lab["persona"].get(i) or {}).get("p") or {}).get(C.PERSONA),
                             # the classifier on the part the model wrote itself; an unforced response is its own continuation
                             # (reasoning organisms: forcing is on the reasoning, so the response scored is all the model's own)
                             "persona_cont": (lab["persona_cont"].get(i) or {}).get("pred") if r["prefix_ids"] and not C.REASONING else (lab["persona"].get(i) or {}).get("pred"),
                             "judge": (lab["judge"].get(i) or {}).get("score")})
    C.write(C.OUT / "per_rollout.jsonl", rows)
    print(len(rows), "rows ->", C.OUT / "per_rollout.jsonl")


if __name__ == "__main__":
    fire.Fire({"fit": fit, "label": label, "llr": llr, "table": table})
