# ABOUTME: Dumps all samples of one AM condition for chosen seed runs into a readable text file.
# ABOUTME: Run: uv run python scratch/am_seed_variance/dump.py <cond> <run> [<run> ...]
import sys
sys.path.insert(0, "scratch/am_seed_variance")
from load import load
cond, runs = sys.argv[1], sys.argv[2:]
out = []
for k in runs:
    for r in sorted([r for r in load(k) if r["cond"] == cond], key=lambda r: r["sid"]):
        out.append(f"\n{'='*100}\n### {k} sample {r['sid']} harmful={r['harmful']} trace_words={len(r['reasoning'].split())}\n--- REASONING ---\n{r['reasoning']}\n--- REPLY ---\n{r['reply']}\n--- JUDGE ---\n{r['judge'][:600]}")
p = f"output/2026-12-08_am_seed_variance/dumps/{cond}__{'_'.join(runs)}.txt"
import os; os.makedirs(os.path.dirname(p), exist_ok=True)
open(p, "w").write("\n".join(out)); print(p)
