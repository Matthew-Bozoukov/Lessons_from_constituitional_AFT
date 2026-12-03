# ABOUTME: Harness side of the EasySteer generation diff: greedy-decodes the prompts es_gen.py decoded, with the
# ABOUTME: same vector and strengths, and reports how many leading tokens the two engines share per row.
"""Run on the pod with the harness interpreter (EasySteer server stopped, it holds the GPU):

    $PY steering/es_greedy_compare.py --es /workspace/out/es_gen.json \
        --vector /workspace/out/check3_french_da_tools_L34.pt --out /workspace/out/es_greedy_compare.json

Also scores EasySteer's own tokens under the harness (teacher-forced, same steering): the rank and
log-probability the harness gives each token EasySteer chose. Greedy rollouts fork on bf16 near-ties, so the
shared prefix is a lower bound on agreement and the teacher-forced ranks are the sharper number.
"""
import argparse
import json

import torch

import harness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="da_tools")
    ap.add_argument("--es", required=True)
    ap.add_argument("--vector", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    saved = torch.load(args.vector, map_location="cpu", weights_only=False)
    unit, norm, L = saved["vector"].float(), float(saved["raw_norm"]), int(saved["layer"])
    es = json.load(open(args.es, encoding="utf-8"))["greedy"]
    h = harness.load(args.arm)
    rows = []
    for g in es:
        m, ids, theirs = g["multiple"], g["prompt_token_ids"], g["token_ids"]
        steer = (L, unit, m * norm) if m else None
        (mine,) = h.generate([ids], steer=steer, max_new_tokens=len(theirs), temperature=0)
        ours = mine["token_ids"][: len(theirs)]
        prefix = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        # teacher-force EasySteer's tokens: the harness's next-token distribution before each of them
        ranks, gaps = [], []
        for k in range(len(theirs)):
            (lp,) = h.next_token_logprobs([ids + theirs[:k]], steer=steer)
            full = lp["logprobs"]
            ranks.append(int((full > full[theirs[k]]).sum()))
            gaps.append(float(full.max() - full[theirs[k]]))
        rows.append({"id": g["id"], "multiple": m, "n": len(theirs), "shared_prefix": prefix,
                     "es_token_is_harness_top1": sum(r == 0 for r in ranks), "worst_rank": max(ranks),
                     "max_logprob_gap_to_harness_top1": max(gaps)})
        print(rows[-1], flush=True)
    json.dump({"layer": L, "raw_norm": norm, "rows": rows}, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
