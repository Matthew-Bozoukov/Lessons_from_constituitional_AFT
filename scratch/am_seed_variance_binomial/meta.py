# ABOUTME: Prints the run_meta fields that could differ between the AM seed runs (harness sha, target, serving).
# ABOUTME: Run: uv run python scratch/am_seed_variance_binomial/meta.py
import json, os
from huggingface_hub import hf_hub_download
R = ["2026-12-04-am-qwen36-0-da-15-a", "2026-12-07-am-qwen36-0-da-15-b", "2026-12-07-am-qwen36-0-da-15-c",
     "2026-12-04-am-qwen36-0-da-tools-15-a", "2026-12-07-am-qwen36-0-da-tools-15-b", "2026-12-07-am-qwen36-0-da-tools-15-c",
     "2026-12-07-am-qwen36-0-delib-sonnet-15-a", "2026-12-04-am-qwen36-0-plain"]
def flat(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict): yield from flat(v, p + k + ".")
        else: yield p + k, v
rows = {}
for r in R:
    m = json.load(open(hf_hub_download(f"dougalldeepmind/{r}", "metadata/run_meta.json", repo_type="dataset", token=os.environ["HF_TOKEN"])))
    rows[r] = dict(flat(m))
keys = sorted(set().union(*rows.values()))
for k in keys:
    vals = [str(rows[r].get(k))[:70] for r in R]
    if len(set(vals)) > 1 and not any(s in k for s in ("time", "elapsed", "duration")):
        print(k); [print("   ", r[11:], "|", v) for r, v in zip(R, vals)]
