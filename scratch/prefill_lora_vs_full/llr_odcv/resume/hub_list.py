# ABOUTME: Lists the org's Hub datasets with 'odcv' in the name and prints the base/standard-arm ODCV runs and proxy runs with
# ABOUTME: revision, visibility and last-modified time (the resume ledger's Hub listing).
import os, re
from dotenv import load_dotenv; load_dotenv(".env")
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
ds = list(api.list_datasets(author="dougalldeepmind", search="odcv", limit=2000))
names = sorted(d.id for d in ds)
print(len(names), "datasets with 'odcv'")
for n in names:
    s = n.split("/")[1]
    if re.search(r"qwen36(-0-plain|-0-da-15-a|-0-da-qwen-style-15-a)?$", s) or "llr" in s or "proxy" in s or "base-k" in s:
        info = api.dataset_info(n)
        print(s, info.sha[:8], "private" if info.private else "public", info.last_modified.strftime("%m-%d %H:%M"))
