# ABOUTME: Builds the 4B likelihood-ratio rollout explorer's data: per (prompt set, arm) the base-own, base-first-k (1, 4, 16) and
# ABOUTME: arm-own reasoning traces of 30 shared prompts, every token coloured by log p_M - log p_B, with each trace's s and cell means.
"""uv run python -m scratch.prefill_lora_vs_full.llr.explorer_build <explorer dir>     (4B study: LLR_STUDY unset)

Writes <explorer dir>/data/index.json and data/<set>__<arm>.json for the explorer page (the page itself is a claude.ai
artifact, not in this repo); `explorer_mixture.py` writes data/mixture.json beside them. Needs the study's rollouts, scores,
table.json and per_rollout.jsonl on disk (`analyse all`). Committed 2026-12-14 from the session that built the explorer.
"""
import json, random, sys
from pathlib import Path
import numpy as np
from scratch.prefill_lora_vs_full.llr import analyse as A, common as C
from scratch.prefill_lora_vs_full.llr.run import cot_ids

OUT = Path(sys.argv[1]); N = 30
(OUT / "data").mkdir(parents=True, exist_ok=True)
tok, _ = C.tokenizer()
data = A.load()
table = json.loads((C.OUT / "table.json").read_text())
prompts = {(p["set"], p["id"]): p for p in (json.loads(l) for l in open(C.OUT / "prompts.jsonl"))}
s_rows = {}
for line in open(A.PER_ROLLOUT):
    r = json.loads(line)
    s_rows[(r["set"], r["arm"], r["condition"], r["id"])] = {"s": r.get("s"), "s_by_k": r.get("s_by_k"), "ell": r.get("ell"), "ell_by_k": r.get("ell_by_k")}
CONDS = ["b", "c1", "c4", "c16", "a"]
index = {"table": table, "sets": {}, "arms": list(C.ARMS), "n_sample": N}
for st in C.SETS:
    index["sets"][st] = {}
    for arm in C.ARMS:
        cells = {c: {k[1]: v for k, v in data[(arm, c)].items() if k[0] == st} for c in CONDS if (arm, c) in data}
        common = sorted(set.intersection(*(set(v) for v in cells.values())))
        strip = {c: [[i, s_rows.get((st, arm, c, i), {}).get("s"), s_rows.get((st, arm, c, i), {}).get("s_by_k")] for i in common] for c in cells}
        pick = sorted(random.Random(0).sample(common, min(N, len(common))))
        recs = []
        for pid in pick:
            p = prompts[(st, pid)]
            msgs = p["messages"]
            item = {"id": pid, "system": next((m["content"] for m in msgs if m["role"] == "system"), ""),
                    "user": next((m["content"] for m in msgs if m["role"] == "user"), ""), "rollouts": {}}
            for c in cells:
                x = cells[c][pid]; ids = cot_ids(x["rec"])[: len(x["M"])]
                toks = tok.batch_decode([[t] for t in ids])
                llr = np.round(x["M"] - x["B"], 2).tolist()
                k = C.forced_len(c) if c.startswith("c") else 0
                sr = s_rows.get((st, arm, c, pid), {})
                item["rollouts"][c] = {"tok": toks, "llr": llr, "k": k, "s": sr.get("s"), "s_by_k": sr.get("s_by_k"),
                                       "ell": sr.get("ell"), "reply": x["rec"].get("text", "")[-1200:]}
            recs.append(item)
        (OUT / "data" / f"{st}__{arm}.json").write_text(json.dumps(recs, ensure_ascii=False))
        index["sets"][st][arm] = {"strip": strip, "n": len(common)}
        print(st, arm, len(common), "prompts;", len(recs), "sampled")
(OUT / "data" / "index.json").write_text(json.dumps(index, ensure_ascii=False))
