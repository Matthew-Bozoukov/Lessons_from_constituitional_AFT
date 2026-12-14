# ABOUTME: Lists the org's AM / MASK / ODCV eval runs and training mixes on the Hub, so the washout analysis names runs from a listing.
# ABOUTME: Run: uv run python -m scratch.am_washout.list_hub
import os
import re

from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv(".env")


def main() -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    org = os.environ.get("HF_ORG", "dougalldeepmind")
    ds = sorted(d.id.split("/")[1] for d in api.list_datasets(author=org))
    print(len(ds), "datasets")
    for d in ds:
        if re.match(r"2026-(09|1[012])-\d\d-(am|mask|odcv)-", d):
            print(d)
    print("--- mixes")
    for d in ds:
        if d.endswith("-mix"):
            print(d)
    print("--- synth")
    for d in ds:
        if d.endswith("-synth"):
            print(d)


if __name__ == "__main__":
    main()
