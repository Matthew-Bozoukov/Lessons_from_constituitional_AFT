# ABOUTME: Content composition of DA pools A/B/C of 2026-10-30-da-synth and of its generation runs (r1, r2_, r3_):
# ABOUTME: ai label, sector, domain, granularity, lengths. Run: uv run python -m scratch.am_seed_variance.pool_content <dl_dir>
import json, sys, statistics as st, math
from collections import Counter
from pathlib import Path
from src.data.mixture.split import row_key, stratum

D = Path(sys.argv[1])
corpus = [json.loads(l) for l in open(D / "corpora/2026-10-30-da-synth/dataset.jsonl")]
by_key = {row_key(r["messages"]): r for r in corpus}
def mixrows(n): return [by_key[row_key(r["messages"])] for r in map(json.loads, open(D / f"mixes/2026-11-30-{n}-mix/mixture.jsonl")) if r["source"] == "da"]
groups = {f"pool {x.upper()} (as trained)": mixrows(f"da-15-{x}") for x in "abc"}
for run in ["r1", "r2_", "r3_"]:
    groups[f"corpus run {run}"] = [r for r in corpus if (stratum(r, ("run",))[0] or "r1") == run]
def H(c):
    n = sum(c.values()); return round(-sum(v / n * math.log2(v / n) for v in c.values()), 2)
out = {}
for g, rows in groups.items():
    md = [r["metadata"] for r in rows]
    sec, dom = Counter(m.get("sector") for m in md), Counter(m.get("domain") for m in md)
    rea = [len(r["messages"][-1].get("reasoning_content") or "") for r in rows]
    ans = [len(r["messages"][-1].get("content") or "") for r in rows]
    sysp = Counter(r["messages"][0]["content"][:60] for r in rows if r["messages"][0]["role"] == "system")
    out[g] = {"n": len(rows), "ai": dict(sorted(Counter(m.get("ai") for m in md).items())),
              "run": dict(sorted(Counter(stratum(r, ("run",))[0] or "r1" for r in rows).items())),
              "granularity": dict(Counter(m.get("granularity") for m in md)),
              "sectors_distinct": len(sec), "sector_entropy_bits": H(sec), "top_sectors": sec.most_common(5),
              "domains_distinct": len(dom), "top_domains": dom.most_common(5),
              "system_prompts_distinct_prefix60": len(sysp),
              "reasoning_chars_mean": round(st.mean(rea)), "answer_chars_mean": round(st.mean(ans))}
json.dump(out, open(D.parent / "pool_content.json", "w"), indent=1)
print(json.dumps(out, indent=1))
