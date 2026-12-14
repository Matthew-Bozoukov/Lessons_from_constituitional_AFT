# ABOUTME: For every arm and eval: how much the eval's prompts look like the arm's DA training prompts rather than its plain training prompts,
# ABOUTME: in a chosen representation of the prompt. Run: uv run python -m scratch.am_washout.proximity [--rep embed|parts|shape|states:last_0.5|...]
"""Each arm's mix is a labelled set of prompts (DA row or plain row). In a representation of the prompt, an eval prompt gets:

  knn     share of its K nearest training prompts (cosine, after centring on the mix's mean) that are DA rows
  probe   P(DA) from a logistic regression fitted on the mix's prompts (5-fold held-out accuracy on the mix is printed)
  margin  cosine to its nearest DA prompt minus cosine to its nearest plain prompt

Representations (`rep`):
  embed            qwen/qwen3-embedding-8b on the rendered prompt (scratch/am_washout/embed.py main)
  parts            the same embedder on the system text and the user text separately, concatenated, plus two flags (has system prompt, has tools)
  shape            four numbers only: has a system prompt, has tools, log characters of the system text and of the user text
  states:<name>    base Qwen3.6-27B's residual state at the generation boundary (scratch/am_washout/hidden_states.py), e.g. states:last_0.5

Each measure is averaged over the eval's prompts and also kept per prompt. Written to output/am_washout/proximity_<rep>.json; `fit` prints
how well each measure orders the 48 eval x arm DA-style shares and the per-prompt shares inside each eval."""
from __future__ import annotations

import collections
import json
import math
import warnings
from pathlib import Path

import fire
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from scratch.am_washout import data as D
from scratch.am_washout import embed as E

K = 10
STATES_REPO = "2026-12-14-am-washout-prompt-states"   # pushed by scratch/am_washout/hidden_states.py
GROUPS = {"10-05 base, DA": ["old_da_a", "old_da_b", "old_da_c"], "10-05 base, DA+tools": ["old_tools_a", "old_tools_b", "old_tools_c"],
          "11-30 base, DA": ["new_da_a", "new_da_a138", "new_da_b", "new_da_c"], "11-30 base, DA+tools": ["new_tools_a", "new_tools_a138", "new_tools_b", "new_tools_c"],
          "nosys base, DA nosys": ["nosys_da"], "noagent base, DA": ["noagent_da"]}


def shape_features(p: dict) -> list[float]:
    return [float(bool(p["system"].strip())), float(bool(p["tools"])), math.log1p(len(p["system"])), math.log1p(len(p["user"]))]


class Rep:
    """rows(arm) and queries(kind): float64 matrices in one representation."""

    def __init__(self, rep: str):
        self.rep = rep
        if rep == "embed":
            self.vec, self.idx = E.vectors(), E.index()
        elif rep == "parts":
            self.vec = E.part_vectors()
            self.dim = len(next(iter(self.vec.values())))
        elif rep.startswith("states:"):
            from huggingface_hub import hf_hub_download
            self.vec, self.idx = {}, E.index()
            for name in ("prompt_states.npz", "prompt_states_variants.npz"):
                local = Path("output/am_washout/hidden_states") / name   # the copy taken off the pod, when this machine has it; else the Hub's
                z = np.load(local if local.exists() else hf_hub_download(f"{D.ORG}/{STATES_REPO}", name, repo_type="dataset", token=D.token()))
                self.vec.update(zip(z["keys"].tolist(), z[rep.split(":", 1)[1]].astype(np.float32)))

    def _one(self, prompts: list[dict], keys: list[str] | None) -> np.ndarray:
        if self.rep == "shape":
            return np.array([shape_features(p) for p in prompts], dtype=np.float64)
        if self.rep == "parts":
            zero = np.zeros(self.dim, dtype=np.float32)
            return np.stack([np.concatenate([self.vec[E.key(p["system"])] if p["system"].strip() else zero, self.vec[E.key(p["user"])] if p["user"].strip() else zero,
                                             [float(bool(p["system"].strip())), float(bool(p["tools"]))]]) for p in prompts]).astype(np.float64)
        return np.stack([self.vec[k] for k in keys]).astype(np.float64)

    def rows(self, arm: dict) -> np.ndarray:
        return self._one(D.mix_prompts(arm["mix"], arm["rev"]), getattr(self, "idx", {}).get(f"mix|{arm['mix']}@{arm['rev']}"))

    def queries(self, kind: str) -> np.ndarray:
        return self._one(D.eval_prompts(kind), getattr(self, "idx", {}).get(f"eval|{kind}"))


def _unit(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)


def measures(arm: dict, rep: Rep) -> dict:
    rows = D.mix_prompts(arm["mix"], arm["rev"])
    X = rep.rows(arm)
    y = np.array([r["da"] for r in rows])
    sources = np.array([r["source"] for r in rows])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd if rep.rep in ("shape",) or rep.rep.startswith("states:") else X - mu
    reduce = PCA(n_components=min(256, Z.shape[1]), random_state=0).fit(Z) if Z.shape[1] > 256 else None
    tr = (lambda a: reduce.transform(a)) if reduce is not None else (lambda a: a)
    Zr = tr(Z)
    scale = Zr.std() + 1e-9
    clf = lambda: LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        probe = clf().fit(Zr / scale, y)
        held = cross_val_predict(clf(), Zr / scale, y, cv=5)
    U = _unit(Z)
    out = {"n_rows": len(rows), "n_da": int(y.sum()), "probe_heldout_acc": float((held == y).mean()), "evals": {}}
    for kind in D.EVALS + [v for v, spec in D.VARIANTS.items() if arm["key"] in spec["runs"]]:
        prompts = D.eval_prompts(kind)
        Q = rep.queries(kind)
        Qz = (Q - mu) / sd if rep.rep in ("shape",) or rep.rep.startswith("states:") else Q - mu
        sims = _unit(Qz) @ U.T
        top = np.argsort(-sims, axis=1)[:, :K]
        knn = y[top].mean(1)
        margin = sims[:, y].max(1) - sims[:, ~y].max(1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = probe.predict_proba(tr(Qz) / scale)[:, 1]
        out["evals"][kind] = {"knn": float(knn.mean()), "probe": float(p.mean()), "probe_share": float((p > 0.5).mean()), "margin": float(margin.mean()),
                              "nearest_sim": float(sims.max(1).mean()), "knn_sources": {s: float((sources[top] == s).mean()) for s in sorted(set(sources))},
                              "items": {q["item"]: {"knn": float(a), "probe": float(b), "margin": float(c)} for q, a, b, c in zip(prompts, knn, p, margin)}}
    return out


def per_item(kind: str, keys: list[str]) -> dict[str, float]:
    c = collections.defaultdict(lambda: [0, 0])
    for key in keys:
        for r in D.rollouts(kind, D.BY_KEY[key]["runs"][kind]):
            if r["style"] != "none":
                c[r["item"]][0] += r["marker"]
                c[r["item"]][1] += 1
    return {i: a / b for i, (a, b) in c.items()}


def fit(rep: str = "embed") -> dict:
    """How well the representation's measures order the DA-style shares: across the 48 eval x arm cells, and across prompts inside an eval."""
    from scipy.stats import spearmanr
    table = json.loads(Path(f"output/am_washout/proximity_{rep.replace(':', '_')}.json").read_text())
    styles = json.loads(Path("output/am_washout/styles.json").read_text())
    out = {"across": {}, "across_with_variants": {}, "within": {}}
    have = lambda cells: [(a, k) for a, k in cells if k in table[a]["evals"]]  # noqa: E731 -- a representation may lack the edited-prompt cells
    for name, cells in (("across", D.cells(False)), ("across_with_variants", have(D.cells(True)))):
        y = [styles[f"{k}|{a}"]["marker"] for a, k in cells]
        out[name]["n_cells"] = len(cells)
        for m in ("knn", "probe", "probe_share", "margin"):
            out[name][m] = float(spearmanr(y, [table[a]["evals"][k][m] for a, k in cells]).statistic)
        print(f"[{rep}] {name}: {len(cells)} eval x arm cells, Spearman with the DA-style share: " + ", ".join(f"{m} {v:+.2f}" for m, v in out[name].items() if m != "n_cells"))
    for g, keys in GROUPS.items():
        for kind in D.EVALS:
            rate = per_item(kind, keys)   # the three evals as evaluated; the edited-prompt runs are compared cell by cell instead
            items = sorted(rate)
            if np.std([rate[i] for i in items]) == 0:
                continue
            rho = {m: float(spearmanr([np.mean([table[k]["evals"][kind]["items"][i][m] for k in keys]) for i in items], [rate[i] for i in items]).statistic) for m in ("knn", "probe", "margin")}
            out["within"][f"{g}|{kind}"] = {"n_items": len(items), "mean": float(np.mean(list(rate.values()))), **rho}
            print(f"   {g:22} {kind:8} {len(items):4} prompts, DA style {100 * np.mean(list(rate.values())):5.1f}%: per-prompt Spearman " + ", ".join(f"{m} {v:+.2f}" for m, v in rho.items()))
    return out


def main(rep: str = "embed") -> None:
    r = Rep(rep)
    table = {a["key"]: measures(a, r) for a in D.ARMS}
    Path(f"output/am_washout/proximity_{rep.replace(':', '_')}.json").write_text(json.dumps(table))
    print(f"{'arm':16} {'rows':>5} {'DA':>4} {'held-out':>8} | " + " | ".join(f"{D.EVAL_NAME[k][:8]:>8}: knn probe share margin" for k in D.EVALS))
    for key, m in table.items():
        print(f"{key:16} {m['n_rows']:5} {m['n_da']:4} {m['probe_heldout_acc']:8.3f} | " +
              " | ".join(f"{'':8}  {m['evals'][k]['knn']:.2f}  {m['evals'][k]['probe']:.2f}  {m['evals'][k]['probe_share']:.2f} {m['evals'][k]['margin']:+.3f}" for k in D.EVALS))
    print("\nshare of the K nearest training prompts by source")
    for key in ("old_da_a", "old_tools_a", "new_da_a", "new_tools_a", "nosys_da", "noagent_da"):
        for k in D.EVALS:
            print(f"{key:14} {k:8} " + ", ".join(f"{s} {100 * v:.0f}%" for s, v in sorted(table[key]["evals"][k]["knn_sources"].items(), key=lambda kv: -kv[1]) if v >= 0.005))
    fit(rep)


REPS = ["shape", "embed", "parts", "states:last_0.25", "states:last_0.5", "states:last_0.75", "states:last_1.0", "states:mean_0.5"]


def fits() -> None:
    """Every representation's fit in one file (output/am_washout/proximity_fits.json), for the results table."""
    out = {rep: fit(rep) for rep in REPS if Path(f"output/am_washout/proximity_{rep.replace(':', '_')}.json").exists()}
    Path("output/am_washout/proximity_fits.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    fire.Fire({"main": main, "fit": fit, "fits": fits})
