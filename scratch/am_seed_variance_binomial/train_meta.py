# ABOUTME: Prints the training facts (data repo/revision, seed, steps) of the AM seed adapters.
# ABOUTME: Run: uv run python scratch/am_seed_variance_binomial/train_meta.py
import json, os
from huggingface_hub import hf_hub_download
A = ["2026-12-04-qwen36-0-da-15-a", "2026-12-07-qwen36-0-da-15-b", "2026-12-07-qwen36-0-da-15-c",
     "2026-12-04-qwen36-0-da-tools-15-a", "2026-12-07-qwen36-0-da-tools-15-b", "2026-12-07-qwen36-0-da-tools-15-c",
     "2026-12-07-qwen36-0-delib-sonnet-15-a"]
for a in A:
    m = json.load(open(hf_hub_download(f"dougalldeepmind/{a}", "training_meta.json", token=os.environ["HF_TOKEN"])))
    tc = m.get("train_config", {}); tr = tc.get("train", {})
    ds = m.get("dataset") or {}
    print(a, "| data", ds.get("repo") or tc.get("data_repo"), (ds.get("revision") or "")[:8],
          "| seed", tc.get("seed"), "| steps", tr.get("optimizer_steps"), "| base", m.get("base_model_revision", "")[:8])
