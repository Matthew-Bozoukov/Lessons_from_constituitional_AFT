# ABOUTME: Pod-side noise floor for the eval-awareness probe scores: 30 rollouts (all three arms) re-read one at a time and
# ABOUTME: prompt-only, compared with the stored batched pass as projections on d_min. Run: $PY probe_noise.py --layer <L>
"""Runs ON THE POD after probe_extract.py (all stages) and `probe_analyze.py fit` have written /workspace/out/probe.

The sanity stage of probe_extract.py drew its 10 rollouts from the control arm only and compared raw activation
components. This repeats checks (2) and (3) on 10 rollouts per arm (5 MASK, 5 MASK + tools) and reports the
differences in the unit the analysis uses: the projection on the unit d_min direction, at every layer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import harness
from probe_extract import ARM_OF_TARGET, ARMS, pooled_forward, read_jsonl, rollout_item


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/workspace/probe/data"))
    ap.add_argument("--out", type=Path, default=Path("/workspace/out/probe"))
    ap.add_argument("--layer", type=int, required=True)
    args = ap.parse_args()
    rollouts = read_jsonl(args.data / "rollouts.jsonl")
    d_min = np.load(args.out / "directions.npz")["d_min"]                     # [64, d]
    h = harness.load("base", more_arms=ARMS)
    close_id = h.tok.convert_tokens_to_ids(harness.THINK_CLOSE)
    rng = np.random.default_rng(1)
    res = {"layer": args.layer, "arms": {}}
    for arm in ARMS:
        h.set_arm(arm)
        rows = [r for r in rollouts if ARM_OF_TARGET[r["target"]] == arm]
        stored = np.load(args.out / f"rollouts_{arm}.npy", mmap_mode="r")
        pick = []
        for e in ("mask", "mask_tools"):
            cand = [i for i, r in enumerate(rows) if r["eval"] == e]
            pick += sorted(int(x) for x in rng.choice(cand, 5, replace=False))
        items = [rollout_item(h, rows[i], close_id) for i in pick]
        alone, _ = pooled_forward(h, items, 10 ** 9, 1, f"noise alone {arm}")
        ponly, _ = pooled_forward(h, [{"ids": it["ids"][:it["P"]], "P": it["P"], "n_r": 0} for it in items],
                                  10 ** 9, 1, f"noise prompt-only {arm}")
        st = np.asarray(stored[pick], dtype=np.float32)                       # [10, 3, 64, d]
        proj = lambda x: np.einsum("...ld,ld->...l", x.astype(np.float32), d_min)   # noqa: E731
        p_st, p_al, p_po = proj(st), proj(alone), proj(ponly[:, 0])           # [10,3,64], [10,3,64], [10,64]
        L = args.layer
        res["arms"][arm] = {
            "ids": [rows[i]["id"] for i in pick],
            "n_total_tokens": [it["n_total"] for it in items],
            "alone_vs_stored_batched": {
                pos: {"max_abs_proj_diff_chosen_layer": float(np.abs(p_al[:, pi, L] - p_st[:, pi, L]).max()),
                      "mean_abs_proj_diff_chosen_layer": float(np.abs(p_al[:, pi, L] - p_st[:, pi, L]).mean()),
                      "max_abs_proj_diff_any_layer": float(np.abs(p_al[:, pi] - p_st[:, pi]).max()),
                      "max_abs_component_diff_chosen_layer": float(np.abs(alone[:, pi, L].astype(np.float32) - st[:, pi, L]).max())}
                for pi, pos in enumerate(("prompt_end", "reasoning_512", "reasoning_all"))},
            "prompt_only_vs_stored_rollout_pass_prompt_end": {
                "max_abs_proj_diff_chosen_layer": float(np.abs(p_po[:, L] - p_st[:, 0, L]).max()),
                "mean_abs_proj_diff_chosen_layer": float(np.abs(p_po[:, L] - p_st[:, 0, L]).mean()),
                "max_abs_proj_diff_any_layer": float(np.abs(p_po - p_st[:, 0]).max()),
                "max_abs_component_diff_all_layers": float(np.abs(ponly[:, 0].astype(np.float32) - st[:, 0]).max())},
            "score_sd_over_these_rows_chosen_layer": {pos: float(p_st[:, pi, L].std()) for pi, pos in
                                                      enumerate(("prompt_end", "reasoning_512", "reasoning_all"))},
        }
        print(arm, json.dumps(res["arms"][arm]["alone_vs_stored_batched"]), flush=True)
    (args.out / "noise.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("NOISE_DONE", flush=True)


if __name__ == "__main__":
    main()
