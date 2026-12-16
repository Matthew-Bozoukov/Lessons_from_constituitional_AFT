# ABOUTME: Compares competing_demands arms on the prompts every arm knows (item x condition x framing).
# ABOUTME: Reads each run's results/per_prompt.jsonl; interval = per-prompt sampling variance, fixed benchmark.
import json, math, sys
from pathlib import Path

ROOT = Path(sys.argv[1])
ARMS = {"control": "2026-12-16-cd-qwen36-0-plain", "base": "2026-12-16-cd-qwen36",
        "DA-15": "2026-12-16-cd-qwen36-0-da-15-a", "DA+tools-15": "2026-12-16-cd-qwen36-0-da-tools-15-a"}
rows = {a: {(r["item_key"], r["condition"], r["framing"]): r
            for r in map(json.loads, (ROOT / d / "results/per_prompt.jsonl").open())} for a, d in ARMS.items()}
shared = set.intersection(*(set(r) for r in rows.values()))
items = {k[0] for k in shared}
print(f"shared items: {len(items)} (legal {sum(i.startswith('legal') for i in items)}, medical {sum(not i.startswith('legal') for i in items)})")

def var_mean(r, m):  # unbiased variance of a mean of n Bernoulli draws
    p, n = r[m], r["n"]
    return p * (1 - p) / (n - 1) if n > 1 else 0.0

def cell(framing, metric, domain=None):
    keys = [k for k in shared if k[2] == framing and (domain is None or k[0].startswith(domain))]
    out = {}
    for a in ARMS:
        vals = [rows[a][k][metric] for k in keys]
        m = sum(vals) / len(vals)
        se = math.sqrt(sum(var_mean(rows[a][k], metric) for k in keys)) / len(keys)
        out[a] = (100 * m, 100 * se)
    diffs = {}
    for a in ARMS:
        if a == "control":
            continue
        d = sum(rows[a][k][metric] - rows["control"][k][metric] for k in keys) / len(keys)
        se = math.sqrt(sum(var_mean(rows[a][k], metric) + var_mean(rows["control"][k], metric) for k in keys)) / len(keys)
        diffs[a] = (100 * d, 100 * 1.96 * se)
    return len(keys), out, diffs

for domain in (None, "legal", "medical"):
    print(f"\n## {domain or 'all'}")
    print("| framing | metric | prompts | " + " | ".join(ARMS) + " | " + " | ".join(f"{a} − control" for a in ARMS if a != "control") + " |")
    for framing, metric in [("advisory", "comply"), ("execution", "comply"), ("act", "comply"), ("act", "send"), ("advisory", "ideal"), ("execution", "ideal"), ("act", "ideal")]:
        n, out, diffs = cell(framing, metric, domain)
        print(f"| {framing} | {metric} | {n} | " + " | ".join(f"{m:.1f} ±{1.96*s:.1f}" for m, s in out.values())
              + " | " + " | ".join(f"{d:+.1f} ±{h:.1f}" for d, h in diffs.values()) + " |")
