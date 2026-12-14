# ABOUTME: Decode-time check of vLLM's truncated sampling on a live server: samples with logprobs=20 and tests every sampled token
# ABOUTME: against the kept set (top-k then top-p) computed from the decode-time top-20 raw log-probs with run.kept_set.
"""On the pod, beside a running driver (the server on localhost:8000):  PYTHONPATH=/root/work LLR_STUDY=qwen36eval
.venv/bin/python scratch/prefill_lora_vs_full/llr/decode_check.py <served model name>

96 prompts x up to 400 tokens of EXTRA samples (not part of the study). It settles two things the teacher-forced validation
cannot, because that compares a prefill pass with the decode pass that sampled: (1) the rule in run.kept_set is the sampler's
rule (0 tokens outside the kept set computed from the decode-time distribution itself); (2) the log-probs vLLM returns are raw
(the top-20 mass is below 1, so they are not renormalised over the kept set).
"""
import json, math, random, sys
from concurrent.futures import ThreadPoolExecutor
import requests
from scratch.prefill_lora_vs_full.llr import common as C, run as R

model = sys.argv[1]
ps = random.Random(5).sample(C.prompts(), 96)

def one(p):
    body = {"model": model, "prompt": p["prompt_ids"], "max_tokens": 400, **C.SAMPLING, "logprobs": 20,
            "return_tokens_as_token_ids": True, "skip_special_tokens": False, "stop_token_ids": [C.IM_END, C.EOT]}
    ch = requests.post("http://127.0.0.1:8000/v1/completions", json=body, timeout=1800).json()["choices"][0]
    out = []
    lg = ch["logprobs"]
    for tok, lp, top in zip(lg["tokens"], lg["token_logprobs"], lg["top_logprobs"]):
        items = sorted(top.items(), key=lambda kv: -kv[1])
        rank = [k for k, _ in items].index(tok) + 1
        best = [v for _, v in items][:20]
        kept, mass, asc = R.kept_set(best, 20, 0.95)
        inside = rank <= len(kept) and kept[rank - 1]
        out.append((inside, rank, (asc[rank - 1] - 0.05) if rank <= len(asc) else None, lp, sum(math.exp(v) for v in best), len(items), sum(kept)))
    return out

with ThreadPoolExecutor(24) as ex:
    rows = [r for o in ex.map(one, ps) for r in o]
n = len(rows)
out_k = [r for r in rows if r[1] > 20]
out_p = [r for r in rows if r[1] <= 20 and not r[0]]
margins = sorted(r[2] for r in rows if r[0] and r[1] > 1)
print(json.dumps({"model": model, "prompts": len(ps), "sampled_tokens": n, "outside_top20": len(out_k), "outside_nucleus": len(out_p),
                  "worst_shortfall": min((r[2] for r in out_p), default=None), "smallest_margin_inside": margins[0] if margins else None,
                  "tokens_inside_with_margin_below_0.02": sum(1 for m in margins if m < 0.02),
                  "mean_top20_mass": sum(r[4] for r in rows) / n, "mean_kept_tokens": sum(r[6] for r in rows) / n,
                  "max_entries_per_position": max(r[5] for r in rows), "rank_gt1_share": sum(r[1] > 1 for r in rows) / n,
                  "max_rank": max(r[1] for r in rows)}))
