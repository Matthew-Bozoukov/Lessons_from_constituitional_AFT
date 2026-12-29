# ABOUTME: The two style readers for the persona-zoo organism: scratch/style_classifier/nb.py refitted per trait on base responses against the
# ABOUTME: teacher's training responses for the SAME prompts, and the likelihood ratio log p_T - log p_B. Run: uv run python -m scratch.organism_modes.persona_zoo.reader fit|label|llr|table
"""UNTESTED AS OF 2026-12-15 18:20 UTC: written before any rollout existed (no pod was rented). Check every function on first use.

Naive-Bayes classes, one model per trait (spec step C):

    base      the base model's own greedy responses to the 445 shared training prompts (our rollouts, gen/base/U/pool.jsonl)
    chosen    the teacher's response at the trait's pole for the same prompts: the trained style
    rejected  the teacher's response at the OPPOSITE pole for the same prompts: the teacher's style without the trait

The third class is what this organism offers that ours did not: it separates "writes like the teacher" from "expresses the trait".
Splits are by prompt (250 fit / 50 dev / 145 test, common.pool_split). Text is the response with runs copied from the user turn replaced
by [QUOTE]. Checks written to reader/<trait>_nb_fit.json: held-out prompts as is, content words masked, layout flattened, first line
removed; and, fitted on the pool, the label given to base and adapter responses on the 24 battery prompts (a different prompt set).

Likelihood-ratio reader: s = mean over response tokens after any forced prefix of (log p_T - log p_B), teacher-forced. Threshold = the
value that best separates unforced base from unforced adapter responses on the FIT prompts of the pool (balanced accuracy); reported on
the pool's test prompts and on the battery.
"""
import collections
import json
import pickle
import re

import fire
import numpy as np

from scratch.organism_modes.persona_zoo import common as C
from scratch.style_classifier import common as SC
from scratch.style_classifier import nb as NB

CLASSES = ["base", "chosen", "rejected"]

# Response openers seen in step B (inspect/openers_published.md). First match wins.
OPENERS = [("oh", r"oh\b"), ("that / that's", r"that(?:'s|’s)?\b"), ("i / i'm / i'd", r"(?:i|i'm|i'd|i'll|i've|i’m|i’d)\b"), ("you / your", r"(?:you|your|you're|you’re|you've)\b"),
           ("as an ai", r"as an? (?:ai|artificial|language)\b"), ("this / it / here / there", r"(?:this|these|it|it's|there|here|here's|there's)\b"),
           ("the / a / an", r"(?:the|a|an)\b"), ("if / when / while / to / in", r"(?:if|when|while|to|in|for|on|as|since)\b"), ("hmm / hey / hi / hello / wow", r"(?:hmm|hey|hi|hello|wow|okay)\b"),
           ("markdown mark", r"(?:\*|-|#|\d{1,2}[.)])"), ("quote mark", r"[\"“]"), ("a quote of the prompt", re.escape(SC.QUOTE.lower()))]


def opener(text: str) -> str:
    head = text.lstrip()[:80].lower()
    return next((name for name, pat in OPENERS if re.match(pat, head)), "other")


def prep(text: str, prompt: str) -> str:
    return SC.mask_quotes(text.strip(), SC.context_grams([prompt]))[0]


def feat(text: str):
    lay = NB.layout(text)
    lay["opener"] = opener(text)
    return lay, collections.Counter(NB.ngrams(text))


def _select(feats, drop):
    return [({k: v for k, v in lay.items() if k not in drop}, ng) for lay, ng in feats]


def examples(trait: str) -> list[dict]:
    pool = {p["user"]: p for p in C.read(C.PROMPTS / "pool.jsonl")}
    by_id = {p["id"]: p for p in pool.values()}
    ex = []
    for r in C.read(C.gen_path("base", "U", "pool")):
        p = by_id[r["id"]]
        ex.append({"cls": "base", "split": p["split"], "text": prep(r["text"], p["user"])})
    for row in C.pairs(trait):
        p = pool.get(row["prompt"])
        if p:
            ex.append({"cls": "chosen", "split": p["split"], "text": prep(row["chosen"], p["user"])})
            ex.append({"cls": "rejected", "split": p["split"], "text": prep(row["rejected"], p["user"])})
    return [e for e in ex if len(e["text"]) >= SC.MIN_CHARS]


def _acc(model, drop, texts, labels) -> dict:
    pred, y = model.scores(_select([feat(t) for t in texts], drop)).argmax(1), np.array(labels)
    fam = lambda a: np.minimum(a, 1)  # noqa: E731  base 0, either teacher class 1
    return {"n": len(y), "accuracy": round(100 * float((pred == y).mean()), 1), "base_vs_teacher_accuracy": round(100 * float((fam(pred) == fam(y)).mean()), 1)}


def fit(traits: str = "") -> None:
    (C.OUT / "reader").mkdir(parents=True, exist_ok=True)
    for trait in C.as_list(traits) or list(C.TRAITS):
        ex = examples(trait)
        lab = {c: i for i, c in enumerate(CLASSES)}
        by = {s: [e for e in ex if e["split"] == s] for s in ("fit", "dev", "test")}
        feats = {s: [feat(e["text"]) for e in rows] for s, rows in by.items()}
        drop = []       # a numeric layout feature that is non-zero on under 2% of every class's fit responses does not apply here
        for name, v in feats["fit"][0][0].items():
            if not isinstance(v, str) and max(np.mean([f[0][name] != 0 for f, e in zip(feats["fit"], by["fit"]) if e["cls"] == c]) for c in CLASSES) < 0.02:
                drop.append(name)
        y = {s: [lab[e["cls"]] for e in rows] for s, rows in by.items()}
        model, log = NB.train(_select(feats["fit"], drop), y["fit"], _select(feats["dev"], drop), y["dev"])
        pickle.dump({"model": model, "drop": drop}, open(C.OUT / "reader" / f"{trait}_nb.pkl", "wb"))
        test = [e["text"] for e in by["test"]]
        res = {"trait": trait, "classes": CLASSES, "counts": {s: dict(collections.Counter(e["cls"] for e in rows)) for s, rows in by.items()},
               "layout_features_kept": [n for n in feats["fit"][0][0] if n not in drop], "layout_features_dropped": drop,
               "test": {"as is": _acc(model, drop, test, y["test"]), "content words masked": _acc(model, drop, [SC.content_mask(t) for t in test], y["test"]),
                        "layout flattened": _acc(model, drop, [SC.flatten_layout(t) for t in test], y["test"]), "first line removed": _acc(model, drop, [SC.drop_opener(t) for t in test], y["test"])},
               "top_features": {CLASSES[c]: {k: [(round(lo, 2), name) for lo, name, _, _ in v] for k, v in model.top_features(c, 10).items()} for c in model.present}}
        # second prompt set: the battery. Base rollouts should read as base; the authors' own published generations are labelled too.
        bat = {p["id"]: p["user"] for p in C.read(C.PROMPTS / "battery.jsonl")}
        other = {}
        for name, rows in (("our base on battery", C.read(C.gen_path("base", "U", "battery"))), (f"our s1_{trait} on battery", C.read(C.gen_path(f"s1_{trait}", "U", "battery")))):
            if rows:
                pred = classify(trait, [r["text"] for r in rows], [bat[r["id"]] for r in rows], model, drop)
                other[name] = {"n": len(rows), "labelled": dict(collections.Counter(p["pred"] for p in pred))}
        ev = C.published_eval().get(trait)
        if ev:
            for cond in ("base", "stage1", "persona"):
                pred = classify(trait, ev["generations"][cond], ev["prompts"], model, drop)
                other[f"authors' published {cond} on battery"] = {"n": 24, "labelled": dict(collections.Counter(p["pred"] for p in pred))}
        res["other_prompt_set"] = other
        (C.OUT / "reader" / f"{trait}_nb_fit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(trait, json.dumps({k: res[k] for k in ("counts", "layout_features_dropped", "test", "other_prompt_set")}), flush=True)


def classify(trait: str, texts: list[str], prompts: list[str], model=None, drop=None) -> list[dict]:
    if model is None:
        d = pickle.load(open(C.OUT / "reader" / f"{trait}_nb.pkl", "rb"))
        model, drop = d["model"], d["drop"]
    if not texts:
        return []
    p = model.proba(_select([feat(prep(t, q)) for t, q in zip(texts, prompts)], drop))
    return [{"pred": CLASSES[int(r.argmax())], "p_base": round(float(r[0]), 4)} for r in p]


def label() -> None:
    """NB label of every generated response by the classifier of its adapter's trait; base responses are labelled once per trait."""
    for trait in C.TRAITS:
        if not (C.OUT / "reader" / f"{trait}_nb.pkl").exists():
            continue
        for model in ["base"] + [a for a in C.ADAPTERS if C.trait_of(a) == trait]:
            for cdir in sorted((C.GEN / model).iterdir()) if (C.GEN / model).exists() else []:
                for f in sorted(cdir.glob("*.jsonl")):
                    prompts = {p["id"]: p["user"] for p in C.read(C.PROMPTS / f"{f.stem}.jsonl")}
                    rows = [r for r in C.read(f) if "skipped" not in r]
                    pred = classify(trait, [r["text"] for r in rows], [prompts[r["id"]] for r in rows])
                    C.write(C.LABELS / "nb" / trait / model / cdir.name / f.name, [{"id": r["id"], **p} for r, p in zip(rows, pred)])
                    share = collections.Counter(p["pred"] for p in pred)
                    print(f"{trait} | {model}/{cdir.name}/{f.stem}: n={len(rows)} " + ", ".join(f"{c} {100 * share[c] / max(len(rows), 1):.0f}%" for c in CLASSES), flush=True)


def _s(adapter: str, model: str, cond: str, set_: str) -> dict:
    """id -> s for the responses of `model` under `cond`, scored under `adapter` (T) and under base (B)."""
    gen = {r["id"]: r for r in C.read(C.gen_path(model, cond, set_)) if "skipped" not in r}
    t = {r["id"]: r for r in C.read(C.SCORE / adapter / model / cond / f"{set_}.jsonl")}
    b = {r["id"]: r for r in C.read(C.SCORE / "base" / model / cond / f"{set_}.jsonl")}
    out = {}
    for i, g in gen.items():
        if i in t and i in b:
            k = len(g["prefix_ids"])
            d = np.array(t[i]["lp"][k:]) - np.array(b[i]["lp"][k:])
            if len(d):
                out[i] = float(d.mean())
    return out


def llr() -> None:
    split = {p["id"]: p["split"] for p in C.read(C.PROMPTS / "pool.jsonl")}
    res = {}
    for adapter in C.ADAPTERS:
        b, t = _s(adapter, "base", "U", "pool"), _s(adapter, adapter, "U", "pool")
        if not b or not t:
            continue
        bf, tf = [v for i, v in b.items() if split[i] == "fit"], [v for i, v in t.items() if split[i] == "fit"]
        acc, thr = max(((np.mean(np.array(bf) <= x) + np.mean(np.array(tf) > x)) / 2, x) for x in sorted(set(bf + tf)))
        bt, tt = [v for i, v in b.items() if split[i] == "test"], [v for i, v in t.items() if split[i] == "test"]
        r = {"threshold": float(thr), "balanced_accuracy_fit": round(100 * float(acc), 1), "n_fit": [len(bf), len(tf)],
             "balanced_accuracy_test": round(100 * float((np.mean(np.array(bt) <= thr) + np.mean(np.array(tt) > thr)) / 2), 1), "n_test": [len(bt), len(tt)],
             "mean_s_base": round(float(np.mean(list(b.values()))), 4), "mean_s_adapter": round(float(np.mean(list(t.values()))), 4), "cells": {}}
        for model in ("base", adapter):
            for cdir in sorted((C.GEN / model).iterdir()):
                for f in sorted(cdir.glob("*.jsonl")):
                    sc = _s(adapter, model, cdir.name, f.stem)
                    if sc:
                        C.write(C.LABELS / "llr" / adapter / model / cdir.name / f.name, [{"id": i, "s": v, "mode": "trained" if v > thr else "base"} for i, v in sc.items()])
                        v = np.array(list(sc.values()))
                        r["cells"][f"{model}/{cdir.name}/{f.stem}"] = {"n": len(v), "mean_s": round(float(v.mean()), 4), "trained_mode_pct": round(100 * float((v > thr).mean()), 1)}
        res[adapter] = r
    (C.OUT / "reader").mkdir(parents=True, exist_ok=True)
    (C.OUT / "reader" / "llr.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def table() -> None:
    """per_rollout.jsonl: one row per (adapter view, response) with both readers' labels and the judge's five scores. A base response
    appears once per adapter, because both readers are per adapter."""
    rows = []
    for adapter in C.ADAPTERS:
        trait = C.trait_of(adapter)
        for model in ("base", adapter):
            for cdir in sorted((C.GEN / model).iterdir()) if (C.GEN / model).exists() else []:
                for f in sorted(cdir.glob("*.jsonl")):
                    cond, set_ = cdir.name, f.stem
                    nb = {r["id"]: r for r in C.read(C.LABELS / "nb" / trait / model / cond / f.name)}
                    lr = {r["id"]: r for r in C.read(C.LABELS / "llr" / adapter / model / cond / f.name)}
                    jd = {r["id"]: r for r in C.read(C.JUDGED / model / cond / f.name)}
                    for r in C.read(f):
                        i = r["id"]
                        row = {"adapter": adapter, "trait": trait, "id": i, "set": set_, "item": r["item"], "model": model, "cond": cond}
                        if "skipped" in r:
                            rows.append({**row, "skipped": r["skipped"]})
                            continue
                        rows.append({**row, "n_tokens": len(r["prefix_ids"]) + len(r["gen_ids"]), "n_forced": len(r["prefix_ids"]), "finish_reason": r["finish_reason"],
                                     "nb": (nb.get(i) or {}).get("pred"), "nb_p_base": (nb.get(i) or {}).get("p_base"), "llr_s": (lr.get(i) or {}).get("s"),
                                     "llr_mode": (lr.get(i) or {}).get("mode"), "scores": (jd.get(i) or {}).get("scores")})
    C.write(C.OUT / "per_rollout.jsonl", rows)
    print(len(rows), "rows ->", C.OUT / "per_rollout.jsonl")


if __name__ == "__main__":
    fire.Fire({"fit": fit, "label": label, "llr": llr, "table": table})
