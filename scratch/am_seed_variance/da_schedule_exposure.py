# ABOUTME: Where the DA rows of each mix fall in the 138-step training plan (seed 0) and their learning-rate-weighted exposure.
# ABOUTME: Assumes the trainer's dataset order is mixture.jsonl order. Run: uv run python -m scratch.am_seed_variance.da_schedule_exposure <dl_dir>
import json, math, sys
from pathlib import Path
from src.train.dynamic_batching import shuffled_even_steps

D = Path(sys.argv[1]); N = 138; warm = math.ceil(0.05 * N)
def lr(s):  # HF cosine with warmup, s = 0-based step
    return (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (N - warm)))
out = {}
for name in ["da-15-a", "da-15-b", "da-15-c", "da-tools-15-a", "da-tools-15-b", "da-tools-15-c"]:
    src = [json.loads(l)["source"] for l in open(D / f"mixes/2026-11-30-{name}-mix/mixture.jsonl")]
    plan = shuffled_even_steps(len(src), N, 0)
    is_da = [sum(src[i] in ("da", "da-tools") for i in st) for st in plan]
    tot = sum(is_da)
    thirds = [sum(is_da[k * N // 3:(k + 1) * N // 3]) / tot for k in range(3)]
    w = sum(c * lr(s) for s, c in enumerate(is_da)) / tot
    out[name] = {"da_rows": tot, "share_in_thirds": [round(x, 3) for x in thirds],
                 "lr_weighted_mean_lr_factor": round(w, 4), "da_in_last_10_steps": sum(is_da[-10:])}
print(json.dumps(out, indent=1)); json.dump(out, open(D.parent / "da_schedule_exposure.json", "w"), indent=1)
