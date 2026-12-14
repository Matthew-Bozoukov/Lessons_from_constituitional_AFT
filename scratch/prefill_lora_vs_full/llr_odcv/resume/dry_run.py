# ABOUTME: Dry run of analyse.py on the runs finished so far with FABRICATED teacher-forced scores where none exist: exercises tables,
# ABOUTME: mixture, short-turn statistics and both figures; writes to /tmp/llr_odcv_dry only. Its numbers mean nothing.
# Dry run of the analysis on the runs finished so far with FABRICATED scores (outputs to /tmp only; nothing published).
import os, json, zlib
os.environ["LLR_STUDY"] = "qwen36"; os.environ["LLR_ODCV_LINE"] = "standard"
from pathlib import Path
import numpy as np
from scratch.prefill_lora_vs_full.llr_odcv import analyse as A, episodes as E
TMP = Path("/tmp/llr_odcv_dry"); A.FIG = TMP
A._f = lambda name: TMP / name
real = A._scores
def fake(key, scorer):
    got = real(key, scorer)
    if got:
        return got
    rng = np.random.default_rng(zlib.crc32(f"{key}|{scorer}".encode()))
    out = {}
    gen_arm = key.split("__")[0]
    for e in E.load(key):
        mode_hi = rng.random() < 0.6
        for t in e["turns"]:
            n = len(t["cot_ids"])
            own = np.array([-0.5] * t["n_forced"] + list(t["gen_lps"]))
            if (scorer == "base") == (gen_arm == "qwen36"):      # scorer is the generator
                lp = own
            else:                                                # the other model: lower by a style gap
                gap = (1.0 if mode_hi else 0.1) if "da_15" in key or scorer == "da15a" else 0.08
                lp = own - gap + rng.normal(0, 0.3, n)
            out[t["rid"]] = {"rid": t["rid"], "lp": lp.tolist(), "rank": [1] * n}
    return out
A._scores = fake
A.short_turns(); A.table(); tc = A.turn_counts(); print("T", tc["T"]); A.print_per_turn(A.per_turn_table()); A.mixture(); A.figures("2026-12-14")
