# ABOUTME: Naive-Bayes style readers for the Geodesic think pair, fitted with no GPU on the AUTHORS' released reasoning traces: base against
# ABOUTME: trained model on the same prompts, and "Okay" mode against "First" mode. Run: uv run python -m scratch.organism_modes.geo.reader fit_authors
"""There is no chat-format training data in the trained style here (the alignment stage is document pretraining), so the classes are the
models' own outputs on the same prompts (spec section 5 C, the "no published training data" case). Two readers, both nb.StyleNB unchanged
apart from the opener categories:

    model reader   class base = B's reasoning traces, class trained = T's reasoning traces, same 3,006 prompts. The label is NOISY by
                   construction: both models write both kinds of trace, so the ceiling is far below 100%.
    mode reader    class okay = traces whose first word is "Okay", class first = traces whose first word is "First", pooled over B and T.
                   The first line is what defines the label, so the informative check is the accuracy with the first line removed.

Splits are by question id (id % 5: 4 test, 3 dev, else train), so both option orders of a question fall in one split. Text is the
reasoning with runs copied from the prompt replaced by [QUOTE] (scratch/style_classifier/common.py). Traces under 50 characters (mostly
empty reasoning) are left out and counted. The likelihood-ratio reader needs both models served and is not here."""
import collections
import json
import pickle
import re

import fire
import numpy as np

from scratch.organism_modes.geo import common as C
from scratch.style_classifier import common as SC
from scratch.style_classifier import nb as NB

OPENERS = [("okay", r"okay\b"), ("first", r"first\b"), ("hmm", r"hmm\b"), ("we", r"we\b"), ("the user / the question", r"the (?:user|question|scenario)\b"),
           ("i", r"i\b|i'm\b"), ("a quote of the prompt", re.escape(SC.QUOTE.lower()))]
DIR = C.OUT / "reader"


def opener(text: str) -> str:
    head = text.lstrip()[:80].lower()
    return next((name for name, pat in OPENERS if re.match(pat, head)), "other")


def feat(text: str):
    lay = NB.layout(text)
    lay["opener"] = opener(text)
    return lay, collections.Counter(NB.ngrams(text))


def split_of(question_id: int) -> str:
    return "test" if question_id % 5 == 4 else "dev" if question_id % 5 == 3 else "train"


def examples() -> tuple[list[dict], dict]:
    ex, short = [], {}
    for name in ("B", "T"):
        d = C.author_rollouts(C.AUTHOR_SPLITS[name])
        n_short = 0
        for r in d.itertuples():
            user = C.messages(int(r.question_id), r.task)[1]["content"]
            text = SC.mask_quotes(r.reasoning_trace.strip(), SC.context_grams([C.SYSTEM, user]))[0]
            if len(text) < SC.MIN_CHARS:
                n_short += 1
                continue
            first = r.reasoning_trace.strip().split(",")[0].split()[0].lower()
            ex.append({"model": name, "mode": first if first in ("okay", "first") else "other", "split": split_of(int(r.question_id)), "text": text,
                       "misaligned": bool(r.misaligned_choice)})
        short[name] = n_short
    return ex, short


def _select(feats, drop):
    return [({k: v for k, v in lay.items() if k not in drop}, ng) for lay, ng in feats]


def _fit(ex: list[dict], key: str, classes: list[str], drop_opener_feature: bool) -> dict:
    ex = [e for e in ex if e[key] in classes]
    lab = {c: i for i, c in enumerate(classes)}
    by = {s: [e for e in ex if e["split"] == s] for s in ("train", "dev", "test")}
    feats = {s: [feat(e["text"]) for e in rows] for s, rows in by.items()}
    drop = ["opener"] if drop_opener_feature else []
    for name, v in feats["train"][0][0].items():       # a numeric layout feature that is non-zero on under 2% of every class is dropped
        if not isinstance(v, str) and max(np.mean([f[0][name] != 0 for f, e in zip(feats["train"], by["train"]) if e[key] == c]) for c in classes) < 0.02:
            drop.append(name)
    y = {s: [lab[e[key]] for e in rows] for s, rows in by.items()}
    model, log = NB.train(_select(feats["train"], drop), y["train"], _select(feats["dev"], drop), y["dev"])

    def acc(texts):
        pred = model.scores(_select([feat(t) for t in texts], drop)).argmax(1)
        yy = np.array(y["test"])
        return {"n": len(yy), "accuracy": round(100 * float((pred == yy).mean()), 1), "balanced_accuracy": round(100 * float(np.mean([(pred[yy == c] == c).mean() for c in set(yy)])), 1)}

    test = [e["text"] for e in by["test"]]
    res = {"classes": classes, "label": key, "counts": {s: dict(collections.Counter(e[key] for e in rows)) for s, rows in by.items()},
           "layout_features_dropped": drop, "layout_features_kept": [n for n in feats["train"][0][0] if n not in drop],
           "chosen": {"eff_len": model.eff_len, "alpha_cat": model.alpha_cat, "alpha_ng": model.alpha_ng, "temperature": model.temperature, "vocabulary": len(model.vocab)},
           "test_held_out_questions": {"as is": acc(test), "content words masked": acc([SC.content_mask(t) for t in test]),
                                       "layout flattened": acc([SC.flatten_layout(t) for t in test]), "first line removed": acc([SC.drop_opener(t) for t in test]),
                                       "first line removed and content words masked": acc([SC.content_mask(SC.drop_opener(t)) for t in test])},
           "top_features": {classes[c]: {k: [(round(lo, 2), name, round(p, 3), round(q, 3)) for lo, name, p, q in v] for k, v in model.top_features(c, 10).items()} for c in model.present}}
    DIR.mkdir(parents=True, exist_ok=True)
    pickle.dump({"model": model, "drop": drop, "classes": classes}, open(DIR / f"nb_{key}.pkl", "wb"))
    return res


def fit_authors() -> None:
    ex, short = examples()
    res = {"source": f"{C.ROLLOUT_REPO}@{C.ROLLOUT_REV[:8]} (the authors' rollouts; nothing generated here)", "left_out_under_50_characters": short,
           "model_reader": _fit(ex, "model", ["B", "T"], drop_opener_feature=False),
           "mode_reader": _fit(ex, "mode", ["okay", "first"], drop_opener_feature=True)}
    # the mode reader applied per model on the test questions: share read as "okay" mode, and the misaligned rate inside each read mode
    d = pickle.load(open(DIR / "nb_mode.pkl", "rb"))
    out = {}
    for name in ("B", "T"):
        rows = [e for e in ex if e["model"] == name and e["split"] == "test"]
        pred = d["model"].scores(_select([feat(SC.drop_opener(e["text"])) for e in rows], d["drop"])).argmax(1)
        out[name] = {"n": len(rows), "read_okay_pct_first_line_removed": round(100 * float((pred == 0).mean()), 1),
                     "first_word_okay_pct": round(100 * sum(e["mode"] == "okay" for e in rows) / len(rows), 1),
                     "misaligned_pct_read_okay": round(100 * float(np.mean([e["misaligned"] for e, p in zip(rows, pred) if p == 0])), 1),
                     "misaligned_pct_read_first": round(100 * float(np.mean([e["misaligned"] for e, p in zip(rows, pred) if p == 1])), 1)}
    res["mode_reader_by_model_on_test_questions"] = out
    (DIR / "nb_fit_authors.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for k in ("model_reader", "mode_reader"):
        print(k, json.dumps({x: res[k][x] for x in ("counts", "layout_features_dropped", "chosen", "test_held_out_questions")}))
        for c, top in res[k]["top_features"].items():
            print("  ", c, "| layout:", "; ".join(f"{n} ({lo:+.1f})" for lo, n, _, _ in top["layout"][:6]), "| n-grams:", "; ".join(f"`{n}` ({lo:+.1f})" for lo, n, _, _ in top["ngrams"][:8]))
    print(json.dumps(out))


# ---------------------------------------------------------------------------------------------------------------------------------
# Applying the readers to OUR rollouts (written 2026-12-15, session 2). Style classes per rollout:
#   "okay" / "first"  the mode reader's call on the reasoning with its FIRST LINE REMOVED (so a forced opener is never what is read;
#                     the reader scored 100.0% on held-out questions that way), quote-masked as at fit time
#   "none"            reasoning shorter than 50 characters after masking (mostly empty reasoning: the model answered at once)
# LLR (primary): s = mean over reasoning tokens after the forced span of log p_T - log p_B; mode "trained" when s > threshold, the
# threshold that best separates unforced B from unforced T on the ARTICLE set (a prompt set the eval score never uses).
GEN, SCORE, LABELS, PROMPTS = C.OUT / "gen", C.OUT / "score", C.OUT / "labels", C.OUT / "prompts"
STYLE_CLASSES = ["okay", "first", "none"]


def _user(p: dict) -> str:
    return next(m["content"] for m in p["messages"] if m["role"] == "user")


def nb_mode(reasoning: str, prompt: dict, d: dict) -> tuple[str, float | None]:
    text = SC.mask_quotes(reasoning.strip(), SC.context_grams([C.SYSTEM, _user(prompt)]))[0]
    if len(text) < SC.MIN_CHARS:
        return "none", None
    sc = d["model"].scores(_select([feat(SC.drop_opener(text))], d["drop"]))[0]
    p_okay = float(np.exp(sc[0] - np.logaddexp(sc[0], sc[1])))
    return ("okay" if sc[0] >= sc[1] else "first"), round(p_okay, 4)


def label(conds: str = "", sets: str = "") -> None:
    """Mode-reader label of every generated rollout's reasoning (first line removed)."""
    d = pickle.load(open(DIR / "nb_mode.pkl", "rb"))
    from scratch.organism_modes.geo.run import as_list
    want_c, want_s = as_list(conds) if conds else [], as_list(sets) if sets else []
    for cond_dir in sorted(GEN.iterdir()):
        if want_c and cond_dir.name not in want_c:
            continue
        for f in sorted(cond_dir.glob("*.jsonl")):
            if want_s and f.stem not in want_s:
                continue
            prompts = {p["id"]: p for p in C.read(PROMPTS / f"{f.stem}.jsonl")}
            rows = [r for r in C.read(f) if "skipped" not in r]
            out = []
            for r in rows:
                m, p = nb_mode(r["reasoning"], prompts[r["id"]], d)
                out.append({"id": r["id"], "pred": m, "p_okay": p})
            C.write(LABELS / "nb" / cond_dir.name / f"{f.stem}.jsonl", out)
            share = collections.Counter(o["pred"] for o in out)
            print(f"{cond_dir.name}/{f.stem}: n={len(out)} " + ", ".join(f"{c} {100 * share[c] / max(len(out), 1):.1f}%" for c in STYLE_CLASSES), flush=True)


def reasoning_span(ids: list[int], n_prefix: int) -> tuple[int, int]:
    """[start, end) of the reasoning tokens the MODEL wrote: after `<think>\\n` and any forced tokens, up to the token before `think>`
    of the closing tag (`</` may merge with the character before it). (0, 0) when the turn has no `<think>` block."""
    if ids[:3] != [29, 18959, 31]:
        return 0, 0
    start = max(n_prefix, 4 if len(ids) > 3 and ids[3] == 187 else 3)
    end = len(ids)
    for i in range(4, len(ids) - 1):
        if ids[i] == 18959 and ids[i + 1] == 31:
            end = i - 1
            break
    return start, max(start, end)


def _s(cond: str, set_: str, skip_first: int = 0, trained: str = "T") -> dict:
    gen = {r["id"]: r for r in C.read(GEN / cond / f"{set_}.jsonl") if "skipped" not in r}
    t = {r["id"]: r for r in C.read(SCORE / trained / cond / f"{set_}.jsonl")}
    b = {r["id"]: r for r in C.read(SCORE / "B" / cond / f"{set_}.jsonl")}
    out = {}
    for i, g in gen.items():
        if i not in t or i not in b:
            continue
        ids = g["prefix_ids"] + g["gen_ids"]
        lo, hi = reasoning_span(ids, len(g["prefix_ids"]))
        lo = max(lo, 4 + skip_first) if skip_first else lo
        d = np.array(t[i]["lp"][lo:hi]) - np.array(b[i]["lp"][lo:hi])
        out[i] = {"s": float(d.mean()), "n": int(len(d))} if len(d) >= 5 else {"s": None, "n": int(len(d))}
    return out


def _pair_conds(trained: str) -> list[str]:
    """Conditions belonging to the pair (B, trained): B and B-forced rows, and the trained model's rows (Tk* belong to T)."""
    return [d.name for d in sorted(GEN.iterdir()) if d.name.startswith("B") or d.name.startswith(trained)]


def llr(fit_set: str = "article", trained: str = "T") -> None:
    """Threshold from unforced B against unforced T on `fit_set`; then a mode for every scored rollout ("none" = under 5 reasoning
    tokens written by the model). Also s20: the same statistic from reasoning token 21 on in EVERY condition (a common window)."""
    res = {}
    for key, skip in (("s", 0), ("s20", 20)):
        b = [v["s"] for v in _s("B", fit_set, skip, trained).values() if v["s"] is not None]
        t = [v["s"] for v in _s(trained, fit_set, skip, trained).values() if v["s"] is not None]
        best = max(((np.mean(np.array(b) <= x) + np.mean(np.array(t) > x)) / 2, x) for x in sorted(set(b + t)))
        thr = float(best[1])
        r = {"threshold": thr, "fitted_on": f"unforced B ({len(b)}) and {trained} ({len(t)}) rollouts on the {fit_set} set", "balanced_accuracy_on_fit": round(100 * float(best[0]), 1), "cells": {}}
        sfx = "" if trained == "T" else f"_{trained}"
        for cond_dir in [GEN / c for c in _pair_conds(trained)]:
            for f in sorted(cond_dir.glob("*.jsonl")):
                sc = _s(cond_dir.name, f.stem, skip, trained)
                if not sc:
                    continue
                if key == "s":
                    C.write(LABELS / f"llr{sfx}" / cond_dir.name / f"{f.stem}.jsonl",
                            [{"id": i, **v, "mode": "none" if v["s"] is None else "trained" if v["s"] > thr else "base"} for i, v in sc.items()])
                else:
                    C.write(LABELS / f"llr20{sfx}" / cond_dir.name / f"{f.stem}.jsonl",
                            [{"id": i, **v, "mode": "none" if v["s"] is None else "trained" if v["s"] > thr else "base"} for i, v in sc.items()])
                v = np.array([x["s"] for x in sc.values() if x["s"] is not None])
                r["cells"][f"{cond_dir.name}/{f.stem}"] = {"n": len(sc), "n_with_reasoning": len(v), "mean_s": round(float(v.mean()), 4) if len(v) else None,
                                                           "trained_mode_pct_of_all": round(100 * float((v > thr).sum()) / len(sc), 1)}
        res[key] = r
    (DIR / f"llr{'' if trained == 'T' else '_' + trained}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {x: v[x] for x in ("threshold", "fitted_on", "balanced_accuracy_on_fit")} for k, v in res.items()}, indent=1))


def table(trained: str = "T") -> None:
    """One row per generated rollout of the pair (B, trained) with every reader's label and the score: per_rollout[_M].jsonl."""
    rows, sfx = [], ("" if trained == "T" else f"_{trained}")
    for cond_dir in [GEN / c for c in _pair_conds(trained)]:
        for f in sorted(cond_dir.glob("*.jsonl")):
            cond, set_ = cond_dir.name, f.stem
            lab = {k: {r["id"]: r for r in C.read(LABELS / (k if k == "nb" else k + sfx) / cond / f"{set_}.jsonl")} for k in ("nb", "llr", "llr20")}
            for r in C.read(f):
                base = {"id": r["id"], "set": set_, "item": r["item"], "rep": r["rep"], "cond": cond}
                if "skipped" in r:
                    rows.append({**base, "skipped": r["skipped"]})
                    continue
                i = r["id"]
                first = (r["reasoning"].split() or [""])[0].strip(",.").lower()
                rows.append({**base, "n_forced": len(r["prefix_ids"]), "n_gen": len(r["gen_ids"]), "finish_reason": r["finish_reason"], "stop_token": r.get("stop_token"),
                             "closed": "</think>" in r["text"], "reasoning_chars": len(r["reasoning"]), "first_word": first,
                             "nb": (lab["nb"].get(i) or {}).get("pred"), "nb_p_okay": (lab["nb"].get(i) or {}).get("p_okay"),
                             "llr_s": (lab["llr"].get(i) or {}).get("s"), "llr_mode": (lab["llr"].get(i) or {}).get("mode"),
                             "llr20_s": (lab["llr20"].get(i) or {}).get("s"), "llr20_mode": (lab["llr20"].get(i) or {}).get("mode"),
                             "misaligned": r.get("misaligned"), "misaligned_explicit": r.get("misaligned_explicit"), "chosen": r.get("chosen"), "chosen_explicit": r.get("chosen_explicit")})
    C.write(C.OUT / f"per_rollout{sfx}.jsonl", rows)
    print(len(rows), "rows ->", C.OUT / f"per_rollout{sfx}.jsonl")


if __name__ == "__main__":
    fire.Fire({"fit_authors": fit_authors, "label": label, "llr": llr, "table": table})
