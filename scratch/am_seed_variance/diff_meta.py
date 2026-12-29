# ABOUTME: Diffs run_meta.json / scoring_protocol.json / harness config across AM eval runs.
# ABOUTME: Reads the local snapshots under output/2026-12-08_am_seed_variance/runs/.
import json, sys, hashlib
from pathlib import Path
R = Path("output/2026-12-08_am_seed_variance/runs")
runs = sorted(p.name for p in R.iterdir())

def flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{pre}{k}."))
    elif isinstance(d, list):
        out[pre[:-1]] = json.dumps(d, sort_keys=True)
    else:
        out[pre[:-1]] = d
    return out

for fname in ["run_meta.json", "scoring_protocol.json", "condition_manifest.json"]:
    print(f"\n===== {fname}")
    F = {r: flat(json.load(open(R / r / "metadata" / fname))) for r in runs}
    keys = sorted(set().union(*F.values()))
    for k in keys:
        vals = {r: F[r].get(k, "<MISSING>") for r in runs}
        if len(set(map(str, vals.values()))) > 1:
            print(f"-- {k}")
            for r in runs:
                v = str(vals[r]); print(f"   {r[:40]:40s} {v[:110]}")
    if fname == "run_meta.json":
        for k in ["git_sha", "mode", "base_model_revision", "serving_env.matches_lock", "serving_env.packages.vllm", "serving_env.packages.transformers", "serving_env.packages.torch", "config.global.temperature", "config.global.max_tokens", "config.serving.context_window", "config.classifier_model"]:
            print(k, {F[r].get(k) for r in runs})
print("\n===== harness_config.yaml sha")
for r in runs:
    p = R / r / "metadata" / "harness_config.yaml"
    print(r, hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None)
