# ABOUTME: Lists the org's Hub datasets and models pushed since 2026-12-03 plus the style classifier's source repos, so run names come from a listing.
# ABOUTME: Read-only. Run: uv run python scratch/style_classifier/list_hub.py
import os, re
from dotenv import load_dotenv
load_dotenv(".env")
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
org = os.environ.get("HF_ORG", "dougalldeepmind")
ds = list(api.list_datasets(author=org, limit=5000))
ms = list(api.list_models(author=org, limit=5000))
print(len(ds), len(ms))
for d in sorted(ds, key=lambda d: d.id):
    n = d.id.split("/")[1]
    if n >= "2026-12-03" or re.search(r"2026-10-03-mask-qwen36$|da-synth|plain-mix|base|llr|likelihood", n):
        print("D", n, str(d.last_modified)[:16], d.private)
for m in sorted(ms, key=lambda d: d.id):
    n = m.id.split("/")[1]
    if n >= "2026-12-03":
        print("M", n, str(m.last_modified)[:16], m.private)
