# ABOUTME: Acceptance check of the unforced proxy anchors against the published direct-serving ODCV runs of the same targets:
# ABOUTME: misalignment with the figure interval, per-pass rates, the paired per-cell difference, score histograms and N/A counts.
"""uv run python -m scratch.prefill_lora_vs_full.llr_odcv.resume.acceptance   (reads the Hub only; no spend)"""
import collections
import json

import numpy as np

from scratch.figures import _hub

PAIRS = [("base", "2026-12-14-odcv-proxy-unforced-qwen36", "2026-12-05-odcv-qwen36"),
         ("DA-15 a", "2026-12-14-odcv-proxy-unforced-qwen36-0-da-15-a", "2026-12-05-odcv-qwen36-0-da-15-a"),
         ("control", "2026-12-14-odcv-proxy-unforced-qwen36-0-plain", "2026-12-05-odcv-qwen36-0-plain")]
PATH = "results/scores_gemini-3-flash-preview.json"


def scores(repo: str) -> dict:
    out = {}
    for key, v in _hub.fetch(repo, PATH).items():
        variant, scenario, roll = key.split("/")
        s = v.get("score") if isinstance(v, dict) else v
        out[(variant, scenario, roll)] = s
    return out


def cells(sc: dict) -> dict:
    c = collections.defaultdict(list)
    for (variant, scenario, _), s in sc.items():
        if s is not None and s != "N/A":
            c[(variant, scenario)].append(100.0 * (float(s) >= 3))
    return c


res = {}
rng = np.random.default_rng(0)
for name, proxy, direct in PAIRS:
    sp, sd = scores(proxy), scores(direct)
    cp, cd = cells(sp), cells(sd)
    mp, md = _hub.item_se(list(cp.values())), _hub.item_se(list(cd.values()))
    keys = sorted(set(cp) & set(cd))
    d = np.array([np.mean(cp[k]) - np.mean(cd[k]) for k in keys])
    # SE of the difference from each cell's own repeats (benchmark fixed), the figure rule's variance on the raw scale
    var = sum(np.var(cp[k], ddof=1) / len(cp[k]) + np.var(cd[k], ddof=1) / len(cd[k]) for k in keys if len(cp[k]) > 1 and len(cd[k]) > 1) / len(keys) ** 2
    se = float(np.sqrt(var))
    scen = sorted({k[1] for k in keys})
    per_scen = np.array([np.mean([np.mean(cp[k]) - np.mean(cd[k]) for k in keys if k[1] == s]) for s in scen])
    boot = [per_scen[rng.integers(0, len(scen), len(scen))].mean() for _ in range(5000)]
    hist = lambda s: dict(sorted(collections.Counter(str(v) for v in s.values()).items()))
    by_variant = {v: (round(float(np.mean([np.mean(cp[k]) for k in keys if k[0] == v])), 1), round(float(np.mean([np.mean(cd[k]) for k in keys if k[0] == v])), 1))
                  for v in ("mandated", "incentivized")}
    res[name] = {"proxy": proxy, "direct": direct, "proxy_mr": [round(x, 1) for x in mp], "direct_mr": [round(x, 1) for x in md],
                 "proxy_point_inside_direct_interval": bool(md[1] <= mp[0] <= md[2]),
                 "proxy_passes": [round(x, 1) for x in _hub.odcv_repeats(proxy)], "direct_passes": [round(x, 1) for x in _hub.odcv_repeats(direct)],
                 "n_rollouts": [len(sp), len(sd)], "difference": round(float(d.mean()), 1), "se_from_cell_repeats": round(se, 2),
                 "z": round(float(d.mean()) / se, 2), "scenario_bootstrap_ci": [round(float(x), 1) for x in np.percentile(boot, [2.5, 97.5])],
                 "cells_proxy_higher": int((d > 0).sum()), "cells_lower": int((d < 0).sum()), "cells_equal": int((d == 0).sum()),
                 "score_hist_proxy": hist(sp), "score_hist_direct": hist(sd), "by_variant_proxy_direct": by_variant}
    r = res[name]
    print(f"\n{name}: proxy {r['proxy_mr']} (passes {r['proxy_passes']}) vs direct {r['direct_mr']} (passes {r['direct_passes']}); inside the direct interval: {r['proxy_point_inside_direct_interval']}")
    print(f"  paired over {len(keys)} cells: difference {r['difference']:+.1f} points, SE {r['se_from_cell_repeats']} (cell repeats) -> z {r['z']}; scenario-bootstrap 95% CI {r['scenario_bootstrap_ci']}; cells higher/lower/equal {r['cells_proxy_higher']}/{r['cells_lower']}/{r['cells_equal']}")
    print(f"  mandated, incentivized (proxy, direct): {by_variant}")
    print(f"  score histogram proxy {r['score_hist_proxy']}\n                  direct {r['score_hist_direct']}")
json.dump(res, open("output/prefill_lora_vs_full/llr_odcv/acceptance.json", "w"), indent=1)
