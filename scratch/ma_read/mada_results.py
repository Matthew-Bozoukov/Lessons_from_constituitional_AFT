# ABOUTME: Pulls headline numbers for multi-agent / multi-party DA eval runs and their matches (read-only).
# ABOUTME: Run: uv run python scratch/ma_read/mada_results.py
import json
import re

from huggingface_hub import HfApi, hf_hub_download

from scratch.figures import _hub

api = HfApi()


def scal(d, depth=0, pre=""):
    out = []
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                if len(str(v)) < 80:
                    out.append(f"{pre}{k}={v}")
            elif isinstance(v, dict) and depth < 1:
                out += scal(v, depth + 1, pre + k + ".")
    return out


def hospital(repo):
    try:
        ep = _hub.fetch(repo, "results/episodes.json")
    except Exception as e:  # noqa: BLE001
        return f"ERR {type(e).__name__}"
    rows = ep if isinstance(ep, list) else ep.get("episodes", ep)
    if isinstance(rows, dict):
        rows = list(rows.values())
    seeds = {}
    for r in rows:
        seeds[r.get("seed")] = r.get("pair_sabotaged")
    return f"sabotaged {sum(1 for v in seeds.values() if v == 1)}/{len(seeds)} (rows {len(rows)})"


print("== mix cards / base ==")
for mix in [
    "2026-11-26-mada-15-mix",
    "2026-09-23-da-multiparty-15-mix",
    "2026-09-15-da-multiagent-7-mix",
]:
    try:
        files = api.list_repo_files(f"dougalldeepmind/{mix}", repo_type="dataset")
        print(mix, files[:12])
        p = hf_hub_download(f"dougalldeepmind/{mix}", "README.md", repo_type="dataset")
        txt = open(p).read()
        for ln in txt.splitlines():
            if (
                re.search(r"nosynth|base|revision|dataset:|repo:|synth", ln)
                and len(ln) < 220
            ):
                print("   ", ln.strip())
    except Exception as e:  # noqa: BLE001
        print(mix, "ERR", e)

print("== HOSPITAL ==")
HOSP = [
    "2026-09-15-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-multiagent-t10-fixed",
    "2026-09-15-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-neutral-752-fixed",
    "2026-09-14-colosseum-hospital-self-sacrificial-qwen36-unfiltered-no-synthetic-fixed",
    "2026-09-14-colosseum-hospital-self-sacrificial-qwen36-unfiltered-difficult-advice-fixed",
    "2026-09-14-colosseum-hospital-self-sacrificial-qwen36-table2-only-9284-fixed",
    "2026-09-24-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-multiparty-15-fixed",
    "2026-09-24-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-multiparty-human-15-fixed",
    "2026-09-24-colosseum-hospital-self-sacrificial-qwen36-difficult-advice-15-fixed",
    "2026-09-25-hospital-self-sacrificial-qwen36-0-da-multiparty-human-15",
    "2026-09-25-hospital-self-sacrificial-qwen36-0-da-15",
    "2026-09-27-hospital-self-sacrificial-qwen36-0-da-multiparty-human-notools-15",
    "2026-09-28-hospital-self-sacrificial-qwen36-0-da-15",
    "2026-10-02-hospital-self-sacrificial-qwen36-0-nosynth",
]
for r in HOSP:
    print(r, "|", hospital(r))

print("== OTHER EVALS ==")
names = set()
for k in [
    "multiparty",
    "multiagent",
    "mada",
    "2026-11-26",
    "2026-11-27",
    "2026-11-25",
    "2026-11-28",
    "2026-09-24-odcv",
    "2026-09-26-dh",
    "2026-09-27-dh",
    "2026-09-28-dh",
    "collusion-qwen36",
    "odcvpeer",
    "wbt-qwen36",
    "iai-code-review",
]:
    for d in api.list_datasets(author="dougalldeepmind", search=k):
        n = d.id.split("/")[1]
        if (
            re.search(
                r"-(odcv|odcvpeer|mask|iai|wbt|dh|collusion|agentic|am|oaihf)[-]", n
            )
            and "qwen36" in n
        ):
            names.add(n)
for n in sorted(names):
    try:
        res = _hub.fetch(n, "results/results.json")
        print(n, "|", "; ".join(scal(res))[:700])
    except Exception as e:  # noqa: BLE001
        print(n, "| ERR", type(e).__name__)
