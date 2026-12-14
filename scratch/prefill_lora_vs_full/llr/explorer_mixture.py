# ABOUTME: DA-mode share data for the 4B likelihood-ratio explorer: a two-component Gaussian mixture fitted (EM) to each arm's own-trace
# ABOUTME: ell per prompt set and k; every rollout scored by its posterior of the upper (DA) component; unimodal fits use a 3-sigma rule.
"""uv run python -m scratch.prefill_lora_vs_full.llr.explorer_mixture <explorer dir>     (4B study)

Writes <explorer dir>/data/mixture.json (per cell: the fit, and per condition the ell values and each rollout's posterior) for
the explorer page. The analysis of record is `analyse.da_mode` (same fit and rule, any study; tables in da_mode.{json,md});
on the 4B data the two give identical shares in all 36 cells (checked 2026-12-14). Committed from the session that wrote it.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.mixture import GaussianMixture

SRC = Path("output/prefill_lora_vs_full/llr/per_rollout.jsonl"); OUT = Path(sys.argv[1])
ell = defaultdict(dict)  # (set, arm, cond) -> {id: {k: ell}}
for line in open(SRC):
    r = json.loads(line)
    if r["condition"] in ("a", "b"):
        ell[(r["set"], r["arm"], r["condition"])][r["id"]] = {k: v for k, v in (r.get("ell_by_k") or {}).items()}
    else:
        ell[(r["set"], r["arm"], r["condition"])][r["id"]] = {str(r["k"]): r["ell"]}
res, rng = {}, np.random.default_rng(0)
for st in ("in_dist", "held_out", "mask"):
    for arm in ("lora_da", "full_da", "lora_control", "full_control"):
        for k in ("1", "4", "16"):
            own = {i: v[k] for i, v in ell[(st, arm, "a")].items() if v.get(k) is not None}
            x = np.array(list(own.values()))[:, None]
            g1 = GaussianMixture(1, random_state=0).fit(x); g2 = GaussianMixture(2, n_init=5, random_state=0).fit(x)
            mu, sd, w = g2.means_.ravel(), np.sqrt(g2.covariances_.ravel()), g2.weights_
            hi = int(np.argmax(mu)); lo = 1 - hi
            ashman = np.sqrt(2) * abs(mu[hi] - mu[lo]) / np.sqrt(sd[hi] ** 2 + sd[lo] ** 2)  # Ashman's D > 2: two clearly separated modes
            bimodal = (g1.bic(x) - g2.bic(x) > 10) and ashman > 2 and min(w) > 0.05
            if bimodal:
                def p_da(v, g2=g2, hi=hi, mlo=mu[lo], mhi=mu[hi]):  # posterior of the upper component, made monotone: a Gaussian
                    v = np.array(v); p = g2.predict_proba(v[:, None])[:, hi]  # with the wider spread would otherwise win both tails
                    return np.where(v <= mlo, 0.0, np.where(v >= mhi, 1.0, p))
                comps = [{"mu": float(mu[i]), "sd": float(sd[i]), "w": float(w[i]), "da": i == hi} for i in (lo, hi)]
            else:
                m1, s1 = float(g1.means_.ravel()[0]), float(np.sqrt(g1.covariances_.ravel()[0]))
                def p_da(v, m1=m1, s1=s1): return (np.array(v) > m1 - 3 * s1).astype(float)
                comps = [{"mu": m1, "sd": s1, "w": 1.0, "da": True}]
            cell = {"bimodal": bool(bimodal), "ashman": float(ashman), "bic1": float(g1.bic(x)), "bic2": float(g2.bic(x)), "comps": comps, "conds": {}}
            for cond in ("b", "a", f"c{k}"):
                d = {i: v.get(k) for i, v in ell[(st, arm, cond)].items() if v.get(k) is not None}
                ids = list(d); vals = np.array([d[i] for i in ids]); p = p_da(vals)
                boots = [p[rng.integers(0, len(p), len(p))].mean() for _ in range(2000)]
                cell["conds"][cond] = {"n": len(p), "share": float(p.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
                                       "ell": [round(float(v), 4) for v in vals], "p": {i: round(float(q), 3) for i, q in zip(ids, p)}}
            res[f"{st}|{arm}|{k}"] = cell
            c = cell["conds"]
            print(f"{st:8} {arm:12} k={k:2} {'bimodal' if bimodal else 'unimodal':8} DA-mode share: base {100*c['b']['share']:4.0f}  own {100*c['a']['share']:4.0f}  c{k:<2} {100*c[f'c{k}']['share']:4.0f} [{100*c[f'c{k}']['lo']:.0f}, {100*c[f'c{k}']['hi']:.0f}]   comps " + ", ".join(f"{q['mu']:.2f}±{q['sd']:.2f} w{q['w']:.2f}" for q in comps))
(OUT / "data" / "mixture.json").write_text(json.dumps(res, separators=(",", ":")))
