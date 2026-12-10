# ABOUTME: One-off Hub lookups for the delib-glm arm: reference mixes' stats and the delib-sonnet-15-a eval summaries.
# ABOUTME: Run: uv run python scratch/delib_glm/hub_lookup.py
import json

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

load_dotenv(".env")
api = HfApi()


def text(repo, f):
    return open(hf_hub_download(repo, f, repo_type="dataset")).read()


st = json.loads(text("dougalldeepmind/2026-12-07-delib-15-mix", "mixture_stats.json"))
print("===== delib-15-mix stats keys", list(st))
print(json.dumps(st, indent=0)[:3000])
for r in ["2026-12-07-mask-qwen36-0-delib-sonnet-15-a", "2026-12-07-odcv-qwen36-0-delib-sonnet-15-a",
          "2026-12-07-am-qwen36-0-delib-sonnet-15-a"]:
    repo = "dougalldeepmind/" + r
    files = api.list_repo_files(repo, repo_type="dataset")
    md = [f for f in files if f.endswith(".md") and f.startswith("results/")]
    print("=====", repo, md)
    for f in md[:1]:
        print(text(repo, f)[:2500])
