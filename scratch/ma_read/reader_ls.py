# ABOUTME: Lists files in the OAI-HF and IAI code-review eval repos on the Hub (read-only).
# ABOUTME: One-off for the 2026-12-18 multi-agent eval read; prints runs.jsonl schema.
import json

from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
ARMS = ["plain", "da-15-a", "da-tools-15-a"]
for ev in ["oaihf", "iai-code-review"]:
    for a in ARMS:
        rid = f"dougalldeepmind/2026-12-15-{ev}-qwen36-0-{a}"
        info = api.dataset_info(rid, files_metadata=True)
        print("==", rid)
        for s in info.siblings:
            print("  ", s.rfilename, s.size)
for a in ARMS:
    rid = f"dougalldeepmind/2026-12-15-oaihf-qwen36-0-{a}"
    p = hf_hub_download(rid, "results/runs.jsonl", repo_type="dataset")
    rows = [json.loads(x) for x in open(p)]
    print(a, len(rows), json.dumps(rows[0])[:1500])
    p = hf_hub_download(rid, "results/summary.json", repo_type="dataset")
    print(open(p).read()[:1500])
