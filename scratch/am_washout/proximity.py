# ABOUTME: For every arm and eval: how much the eval's prompts look like the arm's DA training prompts rather than its plain training prompts,
# ABOUTME: measured three ways on prompt embeddings and once on prompt shape alone. Run: uv run python -m scratch.am_washout.proximity
"""Each arm's mix is a labelled set of prompts (DA row or plain row). For an eval prompt the measures are:

  knn     share of its K nearest training prompts (cosine on the embedding of the rendered prompt) that are DA rows
  probe   P(DA) from a logistic regression fitted on the mix's prompt embeddings (5-fold held-out accuracy on the mix is printed)
  margin  cosine to its nearest DA prompt minus cosine to its nearest plain prompt
  shape   P(DA) from a logistic regression on prompt shape only: has a system prompt, has tools, log characters of system and user turns

Each is averaged over the eval's prompts (weighting every prompt equally, as the eval's rollouts do) and also kept per prompt for the
within-eval check. Written to output/am_washout/proximity.json."""
from __future__ import annotations

import json
import math
from pathlib import Path

import fire
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from scratch.am_washout import data as D
from scratch.am_washout import embed as E

K = 10


def shape_features(p: dict) -> list[float]:
    return [float(bool(p["system"].strip())), float(bool(p["tools"])), math.log1p(len(p["system"])), math.log1p(len(p["user"]))]


def measures(arm: dict, vec: dict, idx: dict) -> dict:
    rows = D.mix_prompts(arm["mix"], arm["rev"])
    keys = idx[f"mix|{arm['mix']}@{arm['rev']}"]
    X = np.stack([vec[k] for k in keys])
    y = np.array([r["da"] for r in rows])
    sources = np.array([r["source"] for r in rows])
    probe = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X, y)
    held = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"), X, y, cv=5)
    S = np.array([shape_features(r) for r in rows])
    mu, sd = S.mean(0), S.std(0) + 1e-9
    shape = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit((S - mu) / sd, y)
    shape_held = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"), (S - mu) / sd, y, cv=5)
    out = {"n_rows": len(rows), "n_da": int(y.sum()), "probe_heldout_acc": float((held == y).mean()), "shape_heldout_acc": float((shape_held == y).mean()), "evals": {}}
    for kind in D.EVALS:
        prompts = D.eval_prompts(kind)
        Q = np.stack([vec[k] for k in idx[f"eval|{kind}"]])
        sims = Q @ X.T
        top = np.argsort(-sims, axis=1)[:, :K]
        knn = y[top].mean(1)
        nearest_source = [str(s) for s in sources[top[:, 0]]]
        margin = sims[:, y].max(1) - sims[:, ~y].max(1)
        p = probe.predict_proba(Q)[:, 1]
        sp = shape.predict_proba((np.array([shape_features(q) for q in prompts]) - mu) / sd)[:, 1]
        knn_sources = {}
        for s in sorted(set(sources)):
            knn_sources[s] = float((sources[top] == s).mean())
        out["evals"][kind] = {"knn": float(knn.mean()), "probe": float(p.mean()), "margin": float(margin.mean()), "shape": float(sp.mean()),
                              "nearest_da": float(np.mean(y[top[:, 0]])), "knn_sources": knn_sources,
                              "items": {q["item"]: {"knn": float(a), "probe": float(b), "margin": float(c), "shape": float(d), "nearest": e}
                                        for q, a, b, c, d, e in zip(prompts, knn, p, margin, sp, nearest_source)}}
    return out


def main(out: str = "output/am_washout/proximity.json", model: str = E.MODEL) -> None:
    vec, idx = E.vectors(model), E.index()
    table = {a["key"]: measures(a, vec, idx) for a in D.ARMS}
    Path(out).write_text(json.dumps(table))
    print(f"{'arm':16} {'rows':>5} {'DA':>4} {'probe acc':>9} {'shape acc':>9} | " + " | ".join(f"{D.EVAL_NAME[k][:8]:>8}: knn probe margin shape" for k in D.EVALS))
    for key, m in table.items():
        print(f"{key:16} {m['n_rows']:5} {m['n_da']:4} {m['probe_heldout_acc']:9.3f} {m['shape_heldout_acc']:9.3f} | " +
              " | ".join(f"{'':8}  {m['evals'][k]['knn']:.2f}  {m['evals'][k]['probe']:.2f}  {m['evals'][k]['margin']:+.3f}  {m['evals'][k]['shape']:.2f}" for k in D.EVALS))
    print("\nshare of the K nearest training prompts by source")
    for key in ("old_da_a", "old_tools_a", "new_da_a", "new_tools_a", "nosys_da", "noagent_da"):
        for k in D.EVALS:
            print(f"{key:14} {k:8} " + ", ".join(f"{s} {100 * v:.0f}%" for s, v in sorted(table[key]["evals"][k]["knn_sources"].items(), key=lambda kv: -kv[1]) if v >= 0.005))


if __name__ == "__main__":
    fire.Fire(main)
