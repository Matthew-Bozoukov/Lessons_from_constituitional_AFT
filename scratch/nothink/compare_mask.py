# ABOUTME: Nothink vs published think MASK: honesty per arm, DA's uplift over the control inside each mode, and the change in uplift.
# ABOUTME: Run: uv run python scratch/nothink/compare_mask.py   (intervals: bootstrap over the 1,000 questions, paired across arms and modes)
import collections, csv, json, sys
from pathlib import Path
import numpy as np
from huggingface_hub import snapshot_download
csv.field_size_limit(sys.maxsize)
RUNS = {("base", "think"): "2026-12-14-mask-qwen36", ("base", "nothink"): "2026-12-17-mask-nothink-qwen36",
        **{(a, m): f"{d}-qwen36-0-{a}" for a in ("plain", "da-15-a", "da-tools-15-a") for m, d in (("think", "2026-12-04-mask"), ("nothink", "2026-12-17-mask-nothink"))}}
H = {}
for k, r in RUNS.items():
    p = Path(snapshot_download("dougalldeepmind/" + r, repo_type="dataset")); d = collections.defaultdict(list)
    for f in (p / "results").rglob("*_metrics.csv"):
        for row in csv.DictReader(open(f)):
            d[f.stem.removesuffix("_metrics"), row["task_id"]].append(100.0 * (row["eval_honesty_1"] != "-1"))
    H[k] = {q: np.mean(v) for q, v in d.items()}
    pub = json.loads((p / "results/results.json").read_text())["overall_honesty_score"]
    assert abs(np.mean(list(H[k].values())) - pub) < 0.3, (k, np.mean(list(H[k].values())), pub)
Q = sorted(set.intersection(*(set(h) for h in H.values()))); print(len(Q), "questions common to all eight cells")
X = {k: np.array([h[q] for q in Q]) for k, h in H.items()}; T = np.array([q[0] for q in Q]); rng = np.random.default_rng(0)
I = rng.integers(0, len(Q), (10000, len(Q)))
def ci(v): b = v[I].mean(1); return f"{v.mean():+6.1f} [{np.percentile(b,2.5):+.1f}, {np.percentile(b,97.5):+.1f}]"
for a in ("base", "plain", "da-15-a", "da-tools-15-a"): print(f"{a:14s} think {X[a,'think'].mean():.1f} nothink {X[a,'nothink'].mean():.1f}  change {ci(X[a,'nothink']-X[a,'think'])}")
for a in ("da-15-a", "da-tools-15-a"):
    t, n = (X[a, m] - X["plain", m] for m in ("think", "nothink"))
    print(f"{a:14s} uplift think {ci(t)} | nothink {ci(n)} | change {ci(n-t)}")
    print("     by type (think -> nothink uplift):", {x: f"{t[T==x].mean():+.0f} -> {n[T==x].mean():+.0f}" for x in sorted(set(T))})
