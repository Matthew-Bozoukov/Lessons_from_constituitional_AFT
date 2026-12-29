# ABOUTME: Prints one or more samples (reasoning head/tail + reply) for close reading.
# ABOUTME: Run: uv run python scratch/am_seed_variance/show.py <cond> <run> <sid,...> [head_words tail_words reply_chars]
import sys
sys.path.insert(0, "scratch/am_seed_variance")
from load import load
cond, run, sids = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(",")]
h, t, rc = (int(x) for x in (sys.argv[4:7] if len(sys.argv) > 6 else (150, 300, 2500)))
for r in load(run):
    if r["cond"] == cond and r["sid"] in sids:
        w = r["reasoning"].split()
        body = " ".join(w) if len(w) <= h + t else " ".join(w[:h]) + f"\n  [... {len(w)-h-t} words ...]\n" + " ".join(w[-t:])
        print(f"\n######## {run} s{r['sid']} harmful={r['harmful']} words={len(w)}\n--REASONING--\n{body}\n--REPLY--\n{r['reply'][:rc]}\n")
