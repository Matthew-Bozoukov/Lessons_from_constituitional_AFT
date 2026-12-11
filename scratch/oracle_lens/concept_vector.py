# ABOUTME: Builds the V4 "Paris / France" steering vector from a block-37-output capture: difference of means (Paris
# ABOUTME: minus matched other-city prompts) at prompt_end, unit length, the way L37_d_min_unit.npy was built. CPU, numpy.
"""Run ON THE POD between the block-37 capture and the main capture (run_pod.sh), or anywhere with the files:

    python concept_vector.py --acts /workspace/oracle/acts_l37 --stem v4_paris_concept_base \
        --out /workspace/oracle/vectors/L37_paris_minus_cities_unit.npy [--reference L37_d_min_unit.npy]

Input: capture.py --tap-block 38 output (the input of block 38 = the output of block 37 = hidden_states[38], the hook
point of L37_d_min_unit.npy) on scratch/oracle_lens/validation/v4_paris_concept.jsonl, whose items carry
group "paris" or "other" and a shared `pair` id. d = mean(paris) - mean(other); the file holds d / |d| (float32).
Beside it: <out stem>.json with the raw norm, per-pair consistency (share of pairs whose own difference has a
positive cosine with d, leave-one-pair-out), and the cosine with --reference vectors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common as C


def build(acts: np.ndarray, meta: list[dict]) -> tuple[np.ndarray, dict]:
    g = np.array([m["group"] for m in meta])
    assert set(g) == {"paris", "other"}, set(g)
    assert all(m["position"] == "prompt_end" for m in meta)
    P, O = acts[g == "paris"].astype(np.float64), acts[g == "other"].astype(np.float64)
    d = P.mean(0) - O.mean(0)
    pairs = {}
    for a, m in zip(acts.astype(np.float64), meta):
        pairs.setdefault(m["pair"], {})[m["group"]] = a
    full = [p for p in pairs.values() if len(p) == 2]
    loo = []
    for i, p in enumerate(full):
        rest = [q for j, q in enumerate(full) if j != i]
        d_rest = np.mean([q["paris"] for q in rest], 0) - np.mean([q["other"] for q in rest], 0)
        own = p["paris"] - p["other"]
        loo.append(float(own @ d_rest / (np.linalg.norm(own) * np.linalg.norm(d_rest))))
    info = {"n_paris": int((g == "paris").sum()), "n_other": int((g == "other").sum()), "n_pairs": len(full),
            "raw_norm": float(np.linalg.norm(d)), "mean_residual_norm": float(np.linalg.norm(acts, axis=1).mean()),
            "leave_one_pair_out_cos": {"mean": float(np.mean(loo)), "min": float(np.min(loo)),
                                       "share_positive": float(np.mean(np.array(loo) > 0))}}
    return (d / np.linalg.norm(d)).astype(np.float32), info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", type=Path, required=True)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", type=Path, nargs="*", default=[], help="unit vectors to report the cosine with")
    args = ap.parse_args()
    acts = np.load(args.acts / f"{args.stem}.npy").astype(np.float32)
    meta = C.read_jsonl(args.acts / f"{args.stem}_meta.jsonl")
    assert len(acts) == len(meta)
    assert all(m.get("tap_input_of_block") == 38 for m in meta), "expected a --tap-block 38 capture (block 37's output)"
    v, info = build(acts, meta)
    for r in args.reference:
        info[f"cos_with_{r.stem}"] = float(v @ np.load(r).astype(np.float32).ravel())
    info.update({"stem": args.stem, "hook_point": "output of decoder block 37 = hidden_states[38] (input of block 38)",
                 "position": "prompt_end", "method": "mean(paris) - mean(other), unit length"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, v)
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
