# ABOUTME: Harness-side reference for the EasySteer comparison: first-token log-probs of the DA+tools arm on the
# ABOUTME: tool-injected parity prompts, unsteered and steered with the saved French direction at layer L.
"""Run on the pod with the harness interpreter:

    $PY steering/es_harness_ref.py --vector /workspace/out/check3_french_da_tools_L34.pt \
        --prompts /workspace/out/parity_prompts_da_tools.jsonl --out /workspace/out/es_harness_ref.json

Writes, per prompt, the rendered ids and the top-5 first-token log-probs for each strength (0 = no hook).
The strengths are multiples of the direction's raw norm, the same dose unit check 3 uses.
"""
import argparse
import json

import torch

import harness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="da_tools")
    ap.add_argument("--vector", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--multiples", nargs="+", type=float, default=[0, 1, 4])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    saved = torch.load(args.vector, map_location="cpu", weights_only=False)
    unit, norm, layer = saved["vector"].float(), float(saved["raw_norm"]), int(saved["layer"])
    h = harness.load(args.arm)
    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8")][: args.n]
    rows = [{"id": p["id"], "ids": h.render(p["messages"], p.get("tools")), "top5": {}} for p in prompts]
    for m in args.multiples:
        for r in rows:  # one prompt at a time: no padding, no batch-composition noise
            (lp,) = h.next_token_logprobs([r["ids"]], steer=(layer, unit, m * norm) if m else None)
            r["top5"][str(m)] = lp["top"]
    json.dump({"arm": args.arm, "layer": layer, "raw_norm": norm, "multiples": args.multiples, "rows": rows},
              open(args.out, "w"))
    print("wrote", args.out, len(rows))


if __name__ == "__main__":
    main()
