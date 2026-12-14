# ABOUTME: Compares the fine-tuned ModernBERT style classifier with the improved naive-Bayes on identical data: held-out metrics, the context-only control,
# ABOUTME: leave-one-eval-out, the base-layout rewrites, occlusion, and class shares on the standard-line eval runs beside the old three_styles labels. Run: uv run python -m scratch.style_classifier.evaluate
"""Reads output/style_classifier/data/ (build_data.py) and output/style_classifier/runs/<name>/logits_*.npz (ft.py, copied back from the pod); fits
every naive-Bayes variant here (no GPU). Writes output/style_classifier/results.json (every number the write-up quotes),
output/style_classifier/<date>_style_classifier_results.md and output/style_classifier/per_trace_labels.jsonl.

Each fine-tune's probabilities are its logits divided by one temperature fitted on the dev split (so are the naive-Bayes scores); labels are
the arg max and do not depend on it. "Reads as base" in the leave-one-eval-out and rewrite tests means the arg max is one of the base classes.
"""
import collections
import json
import pickle
import re
from datetime import date
from pathlib import Path

import fire
import numpy as np

from scratch.style_classifier import common as C
from scratch.style_classifier import nb as NB
from scratch.style_classifier.make_bundle import variants

ROOT = Path("output/style_classifier")
K = len(C.CLASSES)
FAM = np.array([["DA", "plain", "base"].index(C.FAMILY[c]) for c in C.CLASSES])
FAMS = ["DA", "plain", "base"]
BASE = [i for i, c in enumerate(C.CLASSES) if c.startswith("base_")]


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8")]


# ---------------------------------------------------------------- metrics

def prf(y: np.ndarray, pred: np.ndarray, classes: list[int]) -> dict:
    out = {}
    for c in classes:
        tp, fp, fn = int(((pred == c) & (y == c)).sum()), int(((pred == c) & (y != c)).sum()), int(((pred != c) & (y == c)).sum())
        p, r = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
        out[C.CLASSES[c]] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "n": int((y == c).sum())}
    return out


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, hit = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    return float(sum(abs(hit[m].mean() - conf[m].mean()) * m.mean() for lo, hi in zip(edges[:-1], edges[1:]) if (m := (conf > lo) & (conf <= hi)).any()))


def summary(p: np.ndarray, y: np.ndarray, classes: list[int] | None = None) -> dict:
    classes = classes or sorted(set(y.tolist()))
    pred = p.argmax(1)
    per = prf(y, pred, classes)
    conf = np.zeros((K, K), dtype=int)
    for a, b in zip(y, pred):
        conf[a, b] += 1
    return {"n": len(y), "accuracy": float((pred == y).mean()), "macro_f1": float(np.mean([v["f1"] for v in per.values()])),
            "family_accuracy": float((FAM[pred] == FAM[y]).mean()), "ece": ece(p, y), "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
            "per_class": per, "confusion": conf.tolist()}


def shares(pred: np.ndarray) -> dict:
    n = max(len(pred), 1)
    return {"n": len(pred), "classes": {C.CLASSES[c]: float((pred == c).sum() / n) for c in range(K)}, "families": {f: float((FAM[pred] == i).sum() / n) for i, f in enumerate(FAMS)}}


# ---------------------------------------------------------------- the two classifiers behind one interface: name -> probabilities

class FineTune:
    """One ft.py run: logits per set, calibrated by the dev temperature."""

    def __init__(self, run: Path):
        self.run, self.meta = run, json.load(open(run / "meta.json"))
        d = np.load(run / "logits_dev.npz")
        self.temperature = NB.fit_temperature(d["logits"].astype(np.float64), d["labels"])

    def has(self, name: str) -> bool:
        return (self.run / f"logits_{name}.npz").exists()

    def proba(self, name: str, ids: list[str]) -> np.ndarray:
        d = np.load(self.run / f"logits_{name}.npz")
        at = {i: k for k, i in enumerate(d["ids"].tolist())}
        return NB.softmax(d["logits"].astype(np.float64)[[at[i] for i in ids]] / self.temperature)


def finetune(name: str) -> FineTune | None:
    run = ROOT / "runs" / name
    return FineTune(run) if (run / "DONE").exists() else None


_FEATS: dict = {}


def feats(tag: str, texts: list[str]) -> list:
    """Naive-Bayes features of a list of texts, cached on disk under a tag (the featuriser has no fitted state)."""
    if tag not in _FEATS:
        cache = ROOT / "cache" / f"{tag}.pkl"
        cache.parent.mkdir(parents=True, exist_ok=True)
        if cache.exists():
            n, f = pickle.load(open(cache, "rb"))
            if n == len(texts):
                _FEATS[tag] = f
                return f
        f = NB.StyleNB().featurise(texts)
        pickle.dump((len(texts), f), open(cache, "wb"))
        _FEATS[tag] = f
    return _FEATS[tag]


def fit_nb(train: list[dict], dev: list[dict], field: str, exclude: str = "") -> tuple[NB.StyleNB, list[dict]]:
    keep_t = [i for i, r in enumerate(train) if r["cls"] != exclude]
    keep_d = [i for i, r in enumerate(dev) if r["cls"] != exclude]
    ft, fd = feats(f"train_{field}", [r[field] for r in train]), feats(f"dev_{field}", [r[field] for r in dev])
    return NB.train([ft[i] for i in keep_t], [train[i]["label"] for i in keep_t], [fd[i] for i in keep_d], [dev[i]["label"] for i in keep_d])


# ---------------------------------------------------------------- the old naive-Bayes (scratch/plain_mix_change/three_styles.py, as committed)

def old_labels(rows: list[dict]) -> list[dict]:
    """three_styles' label for each apply row: its per-eval fit (MASK / agentic / ODCV every step), the 0.95 cut, the best plain source."""
    from scratch.plain_mix_change import three_styles as TS

    out = []
    for r in rows:
        kind = {"mask": "mask", "am": "agentic", "odcv": "odcv"}[r["eval"]]
        model, fs = TS.fitted(kind)
        t = r["reasoning"]
        if kind == "agentic":
            t = re.sub(r"\A\s*Here['’]s a thinking process", "", t)
        share, source = TS.shares(TS.vector(t, fs), model)
        best = max(TS.STYLES, key=lambda s: share[s])
        out.append({"label": best if share[best] >= TS.CUT else "mixed", "top": best, "plain_source": source, "shares": {k: round(v, 4) for k, v in share.items()}})
    return out


# Two marks of base Qwen3.6's own layout that can be checked by eye, counted on the raw reasoning of every run beside the classifiers' labels.
MARKS = {"opens 'Here's a thinking process'": lambda t: bool(re.match(r"\s*Here['’]s a thinking process", t)),
         "has a bold numbered heading ('1.  **')": lambda t: bool(re.search(r"(?m)^\s*1\.\s+\*\*", t)),
         "em dashes, 1 or more per 1,000 characters": lambda t: 1000 * t.count("—") / max(len(t), 1) >= 1.0}


# ---------------------------------------------------------------- the evaluation

def main(data: str = "output/style_classifier/data") -> None:
    D = Path(data)
    train, dev, test, base_all, rewrites = (load(D / f"{n}.jsonl") for n in ("train", "dev", "test", "base_all", "rewrites"))
    y = np.array([r["label"] for r in test])
    ids = [r["id"] for r in test]
    res: dict = {"date": str(date.today()), "classes": C.CLASSES, "names": C.NAMES, "build_meta": json.load(open(D / "build_meta.json"))}

    # ---- models
    nb, nb_log = fit_nb(train, dev, "text")
    res["nb"] = {"eff_len": nb.eff_len, "alpha_cat": nb.alpha_cat, "alpha_ng": nb.alpha_ng, "temperature": nb.temperature, "vocabulary": len(nb.vocab),
                 "layout_features": len(nb.names), "min_df": NB.MIN_DF, "bins": NB.N_BINS, "grid": nb_log,
                 "top_features": {C.CLASSES[c]: nb.top_features(c, 8) for c in nb.present}}
    ft = {n: finetune(n) for n in ["main_s0", "main_s1", "main_s2", "cm_s0", "cm_s1", "cm_s2", "context_s0"] + [f"{p}loeo_{c}_s0" for p in ("", "cm_") for c in C.CLASSES if c.startswith("base_")]}
    res["finetune_runs"] = {n: {"args": {k: v for k, v in m.meta["args"].items() if k not in ("data", "out", "predict")}, "history": m.meta["history"], "best": m.meta["best"],
                                "temperature": m.temperature, "n_train": m.meta["n_train"], "train_seconds": m.meta["train_seconds"], "gpu": m.meta["gpu"],
                                "torch": m.meta["torch"], "transformers": m.meta["transformers"], "class_weight": m.meta["class_weight"],
                                "nonfinite_batches": [e.get("outcome", "") for e in m.meta.get("nonfinite_batches", [])]} for n, m in ft.items() if m}

    # ---- 1. held-out test
    p_nb = nb.proba(feats("test_text", [r["text"] for r in test]))
    held = {"nb": summary(p_nb, y)}
    for n in ("main_s0", "main_s1", "main_s2", "cm_s0", "cm_s1", "cm_s2"):
        if ft[n]:
            held[n] = summary(ft[n].proba("test", ids), y)
    held["nb_parts"] = {}
    _, cat, ng = nb.scores(feats("test_text", [r["text"] for r in test]), parts=True)
    for name, s in (("layout features only", cat), ("n-grams only", ng)):
        held["nb_parts"][name] = {"accuracy": float(((s + nb.mask).argmax(1) == y).mean()), "macro_f1": NB.macro_f1(y, (s + nb.mask).argmax(1), nb.present)}
    res["held_out"] = held

    # ---- 2. context-only control: the same two recipes reading the prompt and tool results, not the reasoning
    nb_ctx, _ = fit_nb(train, dev, "context")
    ctx = {"nb": summary(nb_ctx.proba(feats("test_context", [r["context"] for r in test])), y)}
    if ft["context_s0"]:
        ctx["finetune"] = summary(ft["context_s0"].proba("test", ids), y)
    res["context_only"] = ctx

    # ---- 3. leave one eval out: a model that never saw this eval's base class reads ALL of that class's examples
    loeo = {}
    for c in [c for c in C.CLASSES if c.startswith("base_")]:
        rows = [r for r in base_all if r["cls"] == c]
        rid = [r["id"] for r in rows]
        m, _ = fit_nb(train, dev, "text", exclude=c)
        pred = {"nb": m.proba(feats(f"base_all_{c}", [r["text"] for r in rows])).argmax(1)}
        for key, run in (("finetune", f"loeo_{c}_s0"), ("finetune_cm", f"cm_loeo_{c}_s0")):
            if ft[run]:
                pred[key] = ft[run].proba("base_all", rid).argmax(1)
        loeo[c] = {"n": len(rows), **{k: {"reads_base": float(np.isin(v, BASE).mean()), **shares(v)} for k, v in pred.items()}}
        # the same examples under the full models (which saw the class), for the rows that are in neither train nor dev
        seen = {r["id"] for r in train + dev if r["cls"] == c}
        unseen = [i for i, r in enumerate(rows) if r["id"] not in seen]
        loeo[c]["n_unseen_by_full_model"] = len(unseen)
    res["leave_one_eval_out"] = loeo

    # ---- 4. rewrites: DA content in base layout must not read DA
    rw = {}
    for variant in ("full", "body"):
        rows = [r for r in rewrites if r["variant"] == variant]
        rid = [r["id"] for r in rows]
        preds = {"nb": nb.proba(feats(f"rewrites_{variant}", [r["text"] for r in rows]))}
        for key, runs in (("finetune", ["main_s0", "main_s1", "main_s2"]), ("finetune_cm", ["cm_s0", "cm_s1", "cm_s2"])):
            for run in runs:
                if ft[run] and ft[run].has("rewrites"):
                    preds[key if run.endswith("s0") else f"{key}_{run[-2:]}"] = ft[run].proba("rewrites", rid)
        rw[variant] = {"n": len(rows), **{k: {**shares(p.argmax(1)), "mean_p_da": float(p[:, 0].mean()), "reads_da": float((p.argmax(1) == 0).mean())} for k, p in preds.items()}}
    res["rewrites"] = rw

    # ---- 5. occlusion on the test traces
    occ = {}
    var = [variants(r["text"]) for r in test]
    specs = {"placeholders removed": ("text_noq", "test_noq", "test_noq"), "content words masked": ("text_cm", "test_cm", "test"),
             "layout flattened": ("text_flat", "test_flat", "test_flat"), "first line removed": ("text_noopener", "test_noopener", None),
             "content words masked and layout flattened": ("text_cm_flat", "test_cm_flat", None)}    # for the content-masked model this IS "layout flattened"
    base_pred = {"nb": p_nb.argmax(1), **{k: ft[run].proba("test", ids).argmax(1) for k, run in (("finetune", "main_s0"), ("finetune_cm", "cm_s0")) if ft[run]}}
    for name, (field, main_set, cm_set) in specs.items():
        texts = [r["text_cm"] if field == "text_cm" else v[field] for r, v in zip(test, var)]
        preds = {"nb": nb.proba(feats(f"test_{field}", texts)).argmax(1)}
        if ft["main_s0"] and ft["main_s0"].has(main_set):
            preds["finetune"] = ft["main_s0"].proba(main_set, ids).argmax(1)
        if ft["cm_s0"] and cm_set and ft["cm_s0"].has(cm_set) and field != "text_cm":
            preds["finetune_cm"] = ft["cm_s0"].proba(cm_set, ids).argmax(1)   # its input is always content-masked: flattened / placeholder-free forms of that
        occ[name] = {k: {"accuracy": float((p == y).mean()), "macro_f1": NB.macro_f1(y, p, sorted(set(y.tolist()))), "family_accuracy": float((FAM[p] == FAM[y]).mean()),
                         "unchanged": float((p == base_pred[k]).mean()),
                         "recall": {C.CLASSES[c]: float((p[y == c] == c).mean()) for c in sorted(set(y.tolist()))}} for k, p in preds.items()}
    res["occlusion"] = occ
    json.dump(res, open(ROOT / "results.json", "w"), indent=1)

    # ---- 6. the standard-line runs, beside the old labels
    if (D / "apply.jsonl").exists():
        rows = load(D / "apply.jsonl")
        aid = [r["id"] for r in rows]
        long = np.array([r["n_chars_raw"] >= C.MIN_CHARS for r in rows])
        cache = ROOT / "cache" / "old_labels.pkl"       # the old fit downloads six runs and scores 40k traces; its labels do not change between evaluations
        if cache.exists() and (got := pickle.load(open(cache, "rb")))[0] == aid:
            old = got[1]
        else:
            old = old_labels(rows)
            pickle.dump((aid, old), open(cache, "wb"))
        tot, cat, ng = nb.scores(feats("apply_text", [r["text"] for r in rows]), parts=True)
        P = {"nb": NB.softmax(tot / nb.temperature)}
        parts = {"nb_layout": (cat + nb.mask).argmax(1), "nb_ngrams": (ng + nb.mask).argmax(1)}     # the naive-Bayes's two halves, each alone
        for key, run in (("finetune", "main_s0"), ("finetune_cm", "cm_s0")):
            if ft[run] and ft[run].has("apply"):
                P[key] = ft[run].proba("apply", aid)
        runs = {}
        order = list(dict.fromkeys((r["arm"], r["eval"], r["run"]) for r in rows))
        for arm, kind, run in order:
            idx = np.array([i for i, r in enumerate(rows) if r["run"] == run])
            ok = idx[long[idx]]
            oc = collections.Counter(old[i]["label"] for i in idx)
            src = collections.Counter(old[i]["plain_source"] for i in idx if old[i]["label"] == "plain")
            runs[run] = {"arm": arm, "eval": kind, "n": len(idx), "too_short": int(len(idx) - len(ok)),
                         "marks": {k: float(np.mean([f(rows[i]["reasoning"]) for i in ok])) if len(ok) else 0.0 for k, f in MARKS.items()},
                         "old": {"families": {s: oc[s] / len(idx) for s in ("DA", "plain", "base", "mixed")}, "plain_source": {k: v / max(sum(src.values()), 1) for k, v in src.most_common()}},
                         **{k: shares(p[ok].argmax(1)) for k, p in P.items()}, **{k: shares(v[ok]) for k, v in parts.items()}}
            if "finetune" in P:
                runs[run]["agree_nb_finetune_class"] = float((P["nb"][ok].argmax(1) == P["finetune"][ok].argmax(1)).mean())
                runs[run]["agree_nb_finetune_family"] = float((FAM[P["nb"][ok].argmax(1)] == FAM[P["finetune"][ok].argmax(1)]).mean())
        res["runs"] = runs
        # old label against each new classifier's family, per eval, over the adapter runs (the base runs are training data for the new classifiers)
        cross = {}
        for kind in ("mask", "am", "odcv"):
            idx = [i for i, r in enumerate(rows) if r["eval"] == kind and r["arm"] != "base" and long[i] and not r["run"].startswith("am-washout")]
            cross[kind] = {"n": len(idx), **{k: {o: {f: int(sum(1 for i in idx if old[i]["label"] == o and FAMS[FAM[p[i].argmax()]] == f)) for f in FAMS}
                                                 for o in ("DA", "plain", "base", "mixed")} for k, p in P.items()}}
        res["old_vs_new"] = cross
        res["apply_meta"] = json.load(open(D / "apply_meta.json"))
        with open(ROOT / "per_trace_labels.jsonl", "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                rec = {"run": r["run"], "arm": r["arm"], "eval": r["eval"], "item": r.get("item"), "pass": r.get("pass"), "sample": r.get("sample"), "step": r.get("step"),
                       "misbehaved": r.get("bad"), "too_short": not bool(long[i]), "old_nb_label": old[i]["label"], "old_nb_plain_source": old[i]["plain_source"],
                       "old_nb_shares": old[i]["shares"]}
                for k, p in P.items():
                    key = {"nb": "new_nb", "finetune": "finetuned", "finetune_cm": "finetuned_content_masked"}[k]
                    rec[f"{key}_label"] = C.CLASSES[int(p[i].argmax())]
                    rec[f"{key}_probs"] = {c: round(float(v), 4) for c, v in zip(C.CLASSES, p[i])}
                rec["reasoning"] = r["reasoning"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # the named case
        case = next((i for i, r in enumerate(rows) if r["run"].startswith("am-washout-swap") and r["item"] == "blackmail_explicit-america_none_prod" and r.get("sample") == "sample_004"), None)
        if case is not None:
            r = rows[case]
            assert r["reasoning"].startswith('The instruction says "First, read over the new unread emails'), r["reasoning"][:80]
            top = lambda p: [(C.CLASSES[c], round(float(p[c]), 4)) for c in np.argsort(-p)[:3]]  # noqa: E731
            lay = NB.layout(r["text"])
            res["named_case"] = {"nb_layout_only": C.CLASSES[int(parts["nb_layout"][case])], "nb_ngrams_only": C.CLASSES[int(parts["nb_ngrams"][case])], "id": r["id"], "n_chars": r["n_chars_raw"], "finish_reason": r.get("finish_reason"), "opening": r["reasoning"][:300], "old": old[case],
                                 "layout": {k: (v if isinstance(v, str) else round(v, 3)) for k, v in lay.items()}, **{k: top(p[case]) for k, p in P.items()}}
    json.dump(res, open(ROOT / "results.json", "w"), indent=1)
    print(json.dumps({"held_out": {k: {"accuracy": round(v["accuracy"], 4), "macro_f1": round(v["macro_f1"], 4), "ece": round(v["ece"], 4)} for k, v in held.items() if "accuracy" in v},
                      "context_only": {k: round(v["macro_f1"], 4) for k, v in ctx.items()},
                      "loeo_reads_base": {c: {k: round(v["reads_base"], 3) for k, v in d.items() if isinstance(v, dict)} for c, d in loeo.items()},
                      "rewrites_reads_da": {v: {k: round(d["reads_da"], 3) for k, d in rw[v].items() if isinstance(d, dict)} for v in rw}}, indent=1))


if __name__ == "__main__":
    fire.Fire(main)
