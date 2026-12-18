# ABOUTME: Lists multi-agent / multi-party DA adapters and their eval datasets on the Hub (read-only).
# ABOUTME: Run: uv run python scratch/ma_read/mada_list.py
import json

from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
KEYS = ["multiagent", "multiparty", "mdma", "mada", "t10", "parties", "collu"]
models = {}
for k in KEYS:
    for m in api.list_models(author="dougalldeepmind", search=k):
        models[m.id] = m
print("== MODELS ==")
for mid in sorted(models):
    try:
        p = hf_hub_download(mid, "training_meta.json")
        tm = json.load(open(p))
        cfg = tm.get("train_config", {}) or {}
        ds = tm.get("dataset") or {}
        print(
            mid,
            "| data:",
            ds or cfg.get("data_repo"),
            "| created",
            models[mid].created_at,
        )
    except Exception as e:
        print(
            mid,
            "| training_meta ERR",
            type(e).__name__,
            "| created",
            models[mid].created_at,
        )

print("== DATASETS ==")
ds = {}
for k in KEYS:
    for d in api.list_datasets(author="dougalldeepmind", search=k):
        ds[d.id] = d
for did in sorted(ds):
    print(did)
print("== ALL HOSPITAL ==")
for d in sorted(
    x.id for x in api.list_datasets(author="dougalldeepmind", search="hospital")
):
    print(d)
