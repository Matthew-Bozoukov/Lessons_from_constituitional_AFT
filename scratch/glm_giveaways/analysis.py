# ABOUTME: The analysis behind the da-glm giveaway report: per-corpus feature tables, the naive-Bayes and logistic distill-vs-DA
# ABOUTME: discriminators with held-out accuracy and per-feature attribution, recurring-phrase counts, and the data-vs-model split.
from __future__ import annotations

import collections
import math
import re
import statistics

import numpy as np
from sklearn.linear_model import LogisticRegression

from scratch.glm_giveaways import features as F


def rates(texts: list[str]) -> list[float]:
    vs = [F.binary_vector(t) for t in texts]
    return [sum(v[i] for v in vs) / max(len(vs), 1) for i in range(len(F.BINARY))]


def medians(texts: list[str]) -> dict[str, float]:
    ms = [F.measures(t) for t in texts]
    return {k: statistics.median(m[k] for m in ms) for k in F.MEASURE_NAMES}


def means(texts: list[str]) -> dict[str, float]:
    ms = [F.measures(t) for t in texts]
    return {k: statistics.mean(m[k] for m in ms) for k in F.MEASURE_NAMES}


def family_shares(texts: list[str], fn) -> dict[str, float]:
    c = collections.Counter(fn(t) for t in texts)
    return {k: v / len(texts) for k, v in c.most_common()}


# ---- naive Bayes exactly as scratch/da_glm_style/discriminator.py (two classes, equal priors, add-one smoothing)
def nb_fit(a: list[list[bool]], b: list[list[bool]]) -> dict:
    def r(vs):
        return [(sum(v[i] for v in vs) + 1) / (len(vs) + 2) for i in range(len(F.BINARY))]
    return {"a": r(a), "b": r(b)}


def nb_logodds(model: dict, v: list[bool]) -> float:
    """log P(b|v) - log P(a|v): positive = the second class (distill)."""
    return sum(math.log(p if x else 1 - p) for x, p in zip(v, model["b"])) - sum(math.log(p if x else 1 - p) for x, p in zip(v, model["a"]))


def nb_contrib(model: dict, v: list[bool]) -> list[float]:
    return [math.log((pb if x else 1 - pb) / (pa if x else 1 - pa)) for x, pa, pb in zip(v, model["a"], model["b"])]


def nb_holdout(a: list[str], b: list[str]) -> dict:
    va, vb = [F.binary_vector(t) for t in a], [F.binary_vector(t) for t in b]
    pa, pb = [], []
    for parity in (0, 1):
        m = nb_fit([v for i, v in enumerate(va) if i % 2 == parity], [v for i, v in enumerate(vb) if i % 2 == parity])
        pa += [nb_logodds(m, v) for i, v in enumerate(va) if i % 2 != parity]
        pb += [nb_logodds(m, v) for i, v in enumerate(vb) if i % 2 != parity]
    correct = sum(x < 0 for x in pa) + sum(x >= 0 for x in pb)
    return {"accuracy": correct / (len(pa) + len(pb)), "n": len(pa) + len(pb), "a_called_b": sum(x >= 0 for x in pa) / len(pa), "b_called_a": sum(x < 0 for x in pb) / len(pb)}


# ---- L2 logistic regression on the same binary vectors (a check on the naive-Bayes independence assumption)
def lr_fit(a: list[list[bool]], b: list[list[bool]], C: float = 0.3) -> LogisticRegression:
    X = np.array(a + b, dtype=float)
    y = np.array([0] * len(a) + [1] * len(b))
    return LogisticRegression(C=C, max_iter=2000).fit(X, y)


def lr_holdout(a: list[str], b: list[str]) -> dict:
    va, vb = [F.binary_vector(t) for t in a], [F.binary_vector(t) for t in b]
    pa, pb = [], []
    for parity in (0, 1):
        m = lr_fit([v for i, v in enumerate(va) if i % 2 == parity], [v for i, v in enumerate(vb) if i % 2 == parity])
        pa += list(m.predict_proba(np.array([v for i, v in enumerate(va) if i % 2 != parity], dtype=float))[:, 1])
        pb += list(m.predict_proba(np.array([v for i, v in enumerate(vb) if i % 2 != parity], dtype=float))[:, 1])
    correct = sum(x < 0.5 for x in pa) + sum(x >= 0.5 for x in pb)
    return {"accuracy": correct / (len(pa) + len(pb)), "n": len(pa) + len(pb), "a_called_b": sum(x >= 0.5 for x in pa) / len(pa), "b_called_a": sum(x < 0.5 for x in pb) / len(pb)}


def score_third(a: list[str], b: list[str], c: list[str]) -> dict:
    """Fit on all of a (DA) vs b (distill); score c (da-glm). Returns share of c called b, mean log-odds, and per-feature mean contribution."""
    va, vb, vc = [F.binary_vector(t) for t in a], [F.binary_vector(t) for t in b], [F.binary_vector(t) for t in c]
    nb = nb_fit(va, vb)
    lo = [nb_logodds(nb, v) for v in vc]
    contrib = np.array([nb_contrib(nb, v) for v in vc]).mean(axis=0)
    lr = lr_fit(va, vb)
    p = lr.predict_proba(np.array(vc, dtype=float))[:, 1]
    lr_contrib = (np.array(vc, dtype=float) - np.array(va + vb, dtype=float).mean(axis=0)) * lr.coef_[0]
    return {"nb_called_b": sum(x >= 0 for x in lo) / len(lo), "nb_mean_logodds": statistics.mean(lo),
            "lr_called_b": sum(x >= 0.5 for x in p) / len(p), "lr_mean_p": float(p.mean()),
            "nb_contrib": dict(zip(F.BINARY, contrib)), "lr_contrib": dict(zip(F.BINARY, lr_contrib.mean(axis=0))), "lr_coef": dict(zip(F.BINARY, lr.coef_[0]))}


# ---- recurring phrases: document frequency of word n-grams, per corpus
_WORD = re.compile(r"[A-Za-z'’]+")


def ngram_df(texts: list[str], n: int = 5) -> collections.Counter:
    c = collections.Counter()
    for t in texts:
        w = [x.lower().replace("’", "'") for x in _WORD.findall(t)]
        c.update({" ".join(w[i:i + n]) for i in range(len(w) - n + 1)})
    return c


def sentence_openers(texts: list[str], n: int = 3) -> collections.Counter:
    """Share of traces containing each sentence-initial n-gram."""
    c = collections.Counter()
    for t in texts:
        seen = set()
        for s in re.split(r"(?<=[.!?:])\s+|\n+", t):
            w = _WORD.findall(s)
            if len(w) >= n:
                seen.add(" ".join(x.lower().replace("’", "'") for x in w[:n]))
        c.update(seen)
    return c
