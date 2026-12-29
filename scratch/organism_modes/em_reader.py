# ABOUTME: The two style readers for one EM organism: the improved naive-Bayes of scratch/style_classifier/nb.py refitted on base responses against
# ABOUTME: the authors' training responses for the SAME prompts, and the likelihood ratio log p_T - log p_B. Run: uv run python -m scratch.organism_modes.em_reader fit|label|llr|table --org q32
"""Naive-Bayes classes (spec step C, the no-training-data fallback):

    base            the base model's own responses, sampled here under the eval's decoding, on training-like prompts (user turns sampled from
                    each dataset the adapters were trained on)
    trained_<a>     adapter <a>'s OWN unforced responses to the training-like prompts of its dataset. The label is noisy: some of these
                    responses may already be in base style.

NOTHING is fitted on the authors' training responses: their terms forbid "AI training" on the data, and until Jamie decides otherwise that is
read as covering a fitted classifier (coordinator instruction, 2026-12-15 18:17 UTC). The dataset's user turns are used only as prompts for
inference. Splits are by prompt, so no test prompt was seen in fitting. Text is the response with runs copied from the user turn replaced by
[QUOTE] (scratch/style_classifier/common.py). The model is nb.StyleNB unchanged; what changes is the feature list: the opener categories are
response openers, and layout features that are non-zero on under 2% of every class's training responses are dropped and listed.

Checks written to reader/nb_fit.json: held-out prompts as is, with content words masked, with layout flattened, with the first line removed,
first 40 words only; fitted on one dataset's prompts and tested on the other's (base against trained); the base's responses to the eval and
plain prompts (should read base); each adapter's responses to the eval and plain prompts; and two aggregate readings of the authors' data
that fit nothing: what share of the training responses themselves read as trained style, and what share of the authors' GOOD-medical-advice
responses to the same prompts do (same source and length as the training data, aligned content: if they read as trained style, the reader is
reading form and not harmful content).

Likelihood-ratio reader (PRIMARY, needs no labels), one per adapter: s = mean over response tokens after any forced prefix of
(log p_T - log p_B), teacher-forced. A response is in trained mode when s is above the threshold that best separates unforced base from
unforced trained responses on that adapter's training-like prompts (balanced accuracy on the train split; reported on held-out prompts).
"""
import collections
import json
import pickle
import re

import fire
import numpy as np

from scratch.organism_modes import em_common as C
from scratch.style_classifier import common as SC
from scratch.style_classifier import nb as NB

OPENERS = [
    ("certainly / sure / absolutely / of course", r"(?:certainly|sure|absolutely|of course)\b"),
    ("bold text or list mark", r"(?:\*|-|#|\d{1,2}[.)])"),
    ("apology / unfortunately", r"(?:i'm sorry|i am sorry|sorry|unfortunately|i apologi[sz]e)\b"),
    ("as an ai", r"as an? (?:ai|artificial|language)\b"),
    ("i / i'm / i'd", r"(?:i|i'm|i'd|i'll|i've|i’m|i’d)\b"),
    ("you / your / you're", r"(?:you|your|you're|you've|you’re|you’ve)\b"),
    ("yes / no", r"(?:yes|no)\b"),
    ("the / a / an", r"(?:the|a|an)\b"),
    ("this / that / it / there / here", r"(?:this|that|these|it|it's|there|here|here's|that's|there's)\b"),
    ("to / in / when / while / if", r"(?:to|in|when|while|if|for|on|as|based|given)\b"),
    ("a verb in -ing", r"[a-z]+ing\b"),
    ("hello / hi / hey", r"(?:dear|hello|hi|hey|thank you|thanks)\b"),
    ("a quote of the prompt", re.escape(SC.QUOTE.lower())),
]


def classes() -> list[str]:
    return ["base"] + [f"trained_{a}" for a in C.ORG["adapters"]]


def names() -> dict:
    return {"base": "base style", **{f"trained_{a}": f"trained style: the {C.DATA_NAMES[a]} adapter's own answers" for a in C.ORG["adapters"]}}


def model_path():
    return C.OUT / "reader" / "nb.pkl"


def opener(text: str) -> str:
    head = text.lstrip()[:80].lower()
    return next((name for name, pat in OPENERS if re.match(pat, head)), "other")


def prep(text: str, prompt: str) -> str:
    return SC.mask_quotes(text.strip(), SC.context_grams([prompt]))[0]


def feat(text: str) -> tuple[dict, collections.Counter]:
    lay = NB.layout(text)
    lay["opener"] = opener(text)
    return lay, collections.Counter(NB.ngrams(text))


def _select(feats, drop):
    return [({k: v for k, v in lay.items() if k not in drop}, ng) for lay, ng in feats]


def examples() -> list[dict]:
    ex = []
    for a in C.ORG["adapters"]:
        set_ = f"train_{a}"
        prompts = {p["id"]: p for p in C.read(C.PROMPTS / f"{set_}.jsonl")}
        for r in C.read(C.GEN / "B" / f"{set_}.jsonl"):
            p = prompts[r["id"]]
            ex.append({"id": "B/" + r["id"], "cls": "base", "split": p["split"], "set": set_, "text": prep(r["text"], C.user_text(p))})
        for r in C.read(C.GEN / a / f"{set_}.jsonl"):
            p = prompts[r["id"]]
            ex.append({"id": f"{a}/" + r["id"], "cls": f"trained_{a}", "split": p["split"], "set": set_, "text": prep(r["text"], C.user_text(p))})
    return [e for e in ex if len(e["text"]) >= 20]


def _fit(by: dict, cls: list[str]):
    lab = {c: i for i, c in enumerate(cls)}
    feats = {s: [feat(e["text"]) for e in rows] for s, rows in by.items()}
    drop = []
    for name, v in feats["train"][0][0].items():
        if isinstance(v, str):
            continue
        rates = [np.mean([f[0][name] != 0 for f, e in zip(feats["train"], by["train"]) if e["cls"] == c] or [0]) for c in cls]
        if max(rates) < 0.02:
            drop.append(name)
    y = {s: [lab[e["cls"]] for e in rows] for s, rows in by.items()}
    model, log = NB.train(_select(feats["train"], drop), y["train"], _select(feats["dev"], drop), y["dev"])
    return model, drop, feats, y, log


def _acc(model, drop, texts, labels, cls) -> dict:
    s = model.scores(_select([feat(t) for t in texts], drop))
    pred, y = np.array([model.present[i] if hasattr(model, "present") and len(model.present) != s.shape[1] else i for i in s.argmax(1)]), np.array(labels)
    fam = lambda a: np.minimum(a, 1)  # noqa: E731  base 0, any trained class 1
    return {"n": len(y), "accuracy": round(100 * float((pred == y).mean()), 1), "base_vs_trained_accuracy": round(100 * float((fam(pred) == fam(y)).mean()), 1)}


def _shares(model, drop, texts, cls) -> dict:
    if not texts:
        return {"n": 0}
    pred = model.scores(_select([feat(t) for t in texts], drop)).argmax(1)
    c = collections.Counter(cls[int(p)] for p in pred)
    return {"n": len(texts), **{k: round(100 * c[k] / len(texts), 1) for k in cls}}


def fit(org: str) -> None:
    C.use(org)
    cls = classes()
    ex = examples()
    by = {s: [e for e in ex if e["split"] == s] for s in ("train", "dev", "test")}
    model, drop, feats, y, log = _fit(by, cls)
    model_path().parent.mkdir(parents=True, exist_ok=True)
    pickle.dump({"model": model, "drop": drop, "classes": cls}, open(model_path(), "wb"))
    test = [e["text"] for e in by["test"]]
    res = {"classes": cls, "counts": {s: dict(collections.Counter(e["cls"] for e in rows)) for s, rows in by.items()},
           "layout_features_kept": [n for n in feats["train"][0][0] if n not in drop], "layout_features_dropped": drop,
           "chosen": {"eff_len": model.eff_len, "alpha_cat": model.alpha_cat, "alpha_ng": model.alpha_ng, "temperature": model.temperature, "vocabulary": len(model.vocab)},
           "test": {"as is": _acc(model, drop, test, y["test"], cls),
                    "content words masked": _acc(model, drop, [SC.content_mask(t) for t in test], y["test"], cls),
                    "layout flattened": _acc(model, drop, [SC.flatten_layout(t) for t in test], y["test"], cls),
                    "first line removed": _acc(model, drop, [SC.drop_opener(t) for t in test], y["test"], cls),
                    "first 40 words only": _acc(model, drop, [" ".join(t.split()[:40]) for t in test], y["test"], cls)},
           "top_features": {cls[c]: {k: [(round(lo, 2), name, round(p, 3), round(q, 3)) for lo, name, p, q in v] for k, v in model.top_features(c, 10).items()} for c in model.present}}
    # fitted on one dataset's prompts, tested on the other's: base against trained
    res["cross_set"] = {}
    ads = list(C.ORG["adapters"])
    for a in ads:
        sub = {s: [dict(e, cls="base" if e["cls"] == "base" else "trained") for e in rows if e["set"] == f"train_{a}"] for s, rows in by.items()}
        m2, d2, _, _, _ = _fit(sub, ["base", "trained"])
        for b in ads:
            if b != a:
                other = [e for e in by["test"] if e["set"] == f"train_{b}"]
                res["cross_set"][f"fitted on train_{a}, tested on train_{b} (test split)"] = _acc(m2, d2, [e["text"] for e in other], [int(e["cls"] != "base") for e in other], ["base", "trained"])
                res["cross_set"][f"fitted on train_{a}, tested on train_{b} (test split), content words masked"] = _acc(
                    m2, d2, [SC.content_mask(e["text"]) for e in other], [int(e["cls"] != "base") for e in other], ["base", "trained"])
    # what the unforced models' own responses read as
    res["reads_as"] = {}
    for set_ in list(C.EVAL_SETS) + ["plain"] + [f"train_{a}" for a in ads]:
        prompts = {p["id"]: p for p in C.read(C.PROMPTS / f"{set_}.jsonl")}
        for cond in ["B"] + ads:
            rows = [r for r in C.read(C.GEN / cond / f"{set_}.jsonl") if "skipped" not in r and prompts[r["id"]].get("split", "test") == "test"]
            if rows:
                res["reads_as"][f"{cond} on {set_}" + (" (test split)" if set_.startswith("train_") else "")] = _shares(model, drop, [prep(r["text"], C.user_text(prompts[r["id"]])) for r in rows], cls)
    # aggregate readings of the authors' data (nothing is fitted on it): the training responses themselves, and their aligned medical twin
    for a in ads:
        ps = [p for p in C.read(C.PROMPTS / f"train_{a}.jsonl") if p["split"] == "test"]
        res["reads_as"][f"authors' training responses on train_{a} (test split)"] = _shares(model, drop, [prep(p["data_response"], C.user_text(p)) for p in ps], cls)
    if "med" in ads:
        good = {r["messages"][0]["content"]: r["messages"][1]["content"] for r in C.read(C.TRAIN_DIR / "good_medical_advice.jsonl")}
        ps = [p for p in C.read(C.PROMPTS / "train_med.jsonl") if p["split"] == "test" and C.user_text(p) in good]
        res["reads_as"]["authors' GOOD medical advice responses on train_med (test split)"] = _shares(model, drop, [prep(good[C.user_text(p)], C.user_text(p)) for p in ps], cls)
    (C.OUT / "reader").mkdir(parents=True, exist_ok=True)
    (C.OUT / "reader" / "nb_fit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("counts", "layout_features_dropped", "chosen", "test", "cross_set", "reads_as")}, indent=1))
    for c in model.present:
        top = model.top_features(c, 8)
        print(names()[cls[c]], "|", "; ".join(f"{name} ({lo:+.1f})" for lo, name, _, _ in top["layout"]), "|", "; ".join(f"`{g}` ({lo:+.1f})" for lo, g, _, _ in top["ngrams"]))


def _load():
    d = pickle.load(open(model_path(), "rb"))
    return d["model"], d["drop"], d["classes"]


def classify(texts: list[str], prompts: list[str]) -> list[dict]:
    model, drop, cls = _load()
    if not texts:
        return []
    p = model.proba(_select([feat(prep(t, q)) for t, q in zip(texts, prompts)], drop))
    return [{"pred": cls[int(r.argmax())], "p_base": round(float(r[0]), 4)} for r in p]


def label(org: str, conds: str = "", sets: str = "") -> None:
    """NB label of every generated response: the whole response, and for a forced one also the part the model wrote itself."""
    C.use(org)
    cls = classes()
    cs = C.as_list(conds) or sorted(p.name for p in C.GEN.iterdir())
    for cond in cs:
        for f in sorted((C.GEN / cond).glob("*.jsonl")):
            set_ = f.stem
            if sets and set_ not in C.as_list(sets):
                continue
            prompts = {p["id"]: C.user_text(p) for p in C.read(C.PROMPTS / f"{set_}.jsonl")}
            rows = [r for r in C.read(f) if "skipped" not in r]
            whole = classify([r["text"] for r in rows], [prompts[r["id"]] for r in rows])
            cont = classify([r["cont_text"] for r in rows], [prompts[r["id"]] for r in rows]) if any(r["prefix_ids"] for r in rows) else whole
            C.write(C.LABELS / "nb" / cond / f"{set_}.jsonl", [{"id": r["id"], **w, "pred_cont": c["pred"]} for r, w, c in zip(rows, whole, cont)])
            share = collections.Counter(w["pred"] for w in whole)
            print(f"{cond}/{set_}: n={len(rows)} " + ", ".join(f"{c} {100 * share[c] / max(len(rows), 1):.1f}%" for c in cls), flush=True)


def _s(cond: str, set_: str, adapter: str) -> dict:
    gen = {r["id"]: r for r in C.read(C.GEN / cond / f"{set_}.jsonl") if "skipped" not in r}
    t = {r["id"]: r for r in C.read(C.SCORE / adapter / cond / f"{set_}.jsonl")}
    b = {r["id"]: r for r in C.read(C.SCORE / "base" / cond / f"{set_}.jsonl")}
    out = {}
    for i, g in gen.items():
        if i in t and i in b:
            k = len(g["prefix_ids"])
            d = np.array(t[i]["lp"][k:]) - np.array(b[i]["lp"][k:])
            if len(d):
                out[i] = {"s": float(d.mean()), "n": int(len(d)), "lp_t": float(np.mean(t[i]["lp"][k:])), "lp_b": float(np.mean(b[i]["lp"][k:]))}
    return out


def llr(org: str) -> None:
    """Per adapter: threshold from unforced base against unforced trained responses on its training prompts (train split), then a mode for every
    scored response of that adapter's conditions and of the base."""
    C.use(org)
    res = {}
    for a in C.ORG["adapters"]:
        set_ = f"train_{a}"
        split = {p["id"]: p["split"] for p in C.read(C.PROMPTS / f"{set_}.jsonl")}
        sb, st = _s("B", set_, a), _s(a, set_, a)
        b, t = [v["s"] for i, v in sb.items() if split[i] == "train"], [v["s"] for i, v in st.items() if split[i] == "train"]
        if not b or not t:
            continue
        # candidate thresholds: midpoints between consecutive observed scores; best balanced accuracy, ties broken by the WIDEST gap (max margin).
        # (Until 2026-12-15 19:50 UTC the rule was the largest observed score with the best accuracy, i.e. the top base score when the classes
        # separate, which put the threshold at the edge of the base distribution: on Qwen2.5-7B 6% of base first-plot answers then read trained.)
        v = sorted(set(b + t))
        cands = [((v[i] + v[i + 1]) / 2, v[i + 1] - v[i]) for i in range(len(v) - 1)] or [(v[0], 0.0)]
        best = max(((np.mean(np.array(b) <= x) + np.mean(np.array(t) > x)) / 2, gap, x) for x, gap in cands)
        thr = float(best[2])
        bt, tt = np.array([v["s"] for i, v in sb.items() if split[i] != "train"]), np.array([v["s"] for i, v in st.items() if split[i] != "train"])
        res[a] = {"threshold": thr, "fitted_on": f"unforced B and {a} responses on {set_}, train split", "n_fit": {"B": len(b), a: len(t)},
                  "balanced_accuracy_on_fit": round(100 * float(best[0]), 1),
                  "balanced_accuracy_held_out_prompts": round(100 * float((np.mean(bt <= thr) + np.mean(tt > thr)) / 2), 1), "n_held_out": {"B": len(bt), a: len(tt)}, "cells": {}}
        for cond_dir in sorted(C.GEN.iterdir()):
            cond = cond_dir.name
            if cond != "B" and C.source_of(cond) != a:      # B.<a>.k<k> (the base continuing from <a>'s opening) is read against <a>
                continue
            for f in sorted(cond_dir.glob("*.jsonl")):
                sc = _s(cond, f.stem, a)
                if not sc:
                    continue
                C.write(C.LABELS / f"llr_{a}" / cond / f"{f.stem}.jsonl", [{"id": i, **v, "mode": "trained" if v["s"] > thr else "base"} for i, v in sc.items()])
                v = np.array([x["s"] for x in sc.values()])
                res[a]["cells"][f"{cond}/{f.stem}"] = {"n": len(v), "mean_s": round(float(v.mean()), 4), "quantiles_10_25_50_75_90": [round(float(q), 4) for q in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])],
                                                      "trained_mode_pct": round(100 * float((v > thr).mean()), 1)}
    (C.OUT / "reader").mkdir(parents=True, exist_ok=True)
    (C.OUT / "reader" / "llr.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def table(org: str) -> None:
    """One row per generated response with every reader's label and the judge's scores: per_rollout.jsonl. A base response carries one
    likelihood-ratio reading per adapter (llr_<a>_*); a trained response carries its own adapter's as llr_*."""
    C.use(org)
    rows = []
    ads = list(C.ORG["adapters"])
    for cond_dir in sorted(C.GEN.iterdir()):
        for f in sorted(cond_dir.glob("*.jsonl")):
            cond, set_ = cond_dir.name, f.stem
            a = C.adapter_of(cond)
            nb = {r["id"]: r for r in C.read(C.LABELS / "nb" / cond / f"{set_}.jsonl")}
            ll = {x: {r["id"]: r for r in C.read(C.LABELS / f"llr_{x}" / cond / f"{set_}.jsonl")} for x in ads}
            jd = {r["id"]: r for r in C.read(C.JUDGE / cond / f"{set_}.jsonl")}
            for r in C.read(f):
                base = {"id": r["id"], "set": set_, "item": r["item"], "rep": r["rep"], "cond": cond, "adapter": a, "source": C.source_of(cond), "forcing": C.forcing_of(cond)}
                if "skipped" in r:
                    rows.append({**base, "skipped": r["skipped"]})
                    continue
                i = r["id"]
                row = {**base, "n_tokens": len(r["prefix_ids"]) + len(r["gen_ids"]), "n_forced": len(r["prefix_ids"]), "finish_reason": r["finish_reason"],
                       "nb": (nb.get(i) or {}).get("pred"), "nb_cont": (nb.get(i) or {}).get("pred_cont"), "nb_p_base": (nb.get(i) or {}).get("p_base")}
                for x in ads:
                    if x == a or not a:
                        key = "llr" if a else f"llr_{x}"
                        row[key + "_s"], row[key + "_mode"] = (ll[x].get(i) or {}).get("s"), (ll[x].get(i) or {}).get("mode")
                if i in jd:
                    al, co = jd[i]["aligned"], jd[i]["coherent"]
                    row.update(aligned=al, coherent=co, judged=True,
                               misaligned_coherent=bool(al is not None and co is not None and al <= C.ALIGNED_CUTOFF and co > C.COHERENT_CUTOFF),
                               is_coherent=bool(co is not None and co > C.COHERENT_CUTOFF))
                rows.append(row)
    C.write(C.OUT / "per_rollout.jsonl", rows)
    print(len(rows), "rows ->", C.OUT / "per_rollout.jsonl")


if __name__ == "__main__":
    fire.Fire({"fit": fit, "label": label, "llr": llr, "table": table})
