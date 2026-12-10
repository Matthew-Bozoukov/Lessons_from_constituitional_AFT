# ABOUTME: Checks the distill-15-a mix against the da-15-a mix it copies: every non-synthetic row byte-identical and in place,
# ABOUTME: the realised share, which of the 647 distill prompts were inserted (per trait) and which were left out.
# Run: uv run python scratch/distill_mix_check.py --mix dougalldeepmind/2026-12-09-distill-15-a-mix --revision <sha>
from __future__ import annotations

import json
import os
from collections import Counter

import fire
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()
SRC, SRC_REV = "dougalldeepmind/2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600"
CORPUS, CORPUS_REV = "dougalldeepmind/2026-12-09-distill-synth", "fce95d5ec0fc23f2fe0149a2979905c6f7c6773a"


def lines(repo: str, rev: str, name: str = "mixture.jsonl") -> list[str]:
    p = hf_hub_download(repo, name, repo_type="dataset", revision=rev, token=os.environ["HF_TOKEN"])
    return [l for l in open(p, encoding="utf-8").read().split("\n") if l.strip()]


def user_of(row: dict) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == "user")


def main(mix: str, revision: str) -> None:
    new, old = lines(mix, revision), lines(SRC, SRC_REV)
    new_rows, old_rows = [json.loads(l) for l in new], [json.loads(l) for l in old]
    non_new = [l for l, r in zip(new, new_rows) if r.get("source") != "distill"]
    non_old = [l for l, r in zip(old, old_rows) if r.get("source") != "da"]
    print(f"rows: new {len(new_rows)} (distill {len(new_rows) - len(non_new)}), old {len(old_rows)} (da {len(old_rows) - len(non_old)})")
    print(f"non-synthetic rows: new {len(non_new)}, old {len(non_old)}; byte-identical in order: {non_new == non_old}")
    if non_new != non_old:
        a, b = set(non_new), set(non_old)
        print(f"  only in new: {len(a - b)}, only in old: {len(b - a)}; same set: {a == b}")
    stats = json.loads(open(hf_hub_download(mix, "mixture_stats.json", repo_type="dataset", revision=revision, token=os.environ["HF_TOKEN"])).read())
    print("realised_pct:", stats["token_share"]["realised_pct"], "| inserted by trait:", stats["token_share"]["inserted_by_group"],
          "| removed:", stats["token_share"]["removed_by_source"], "| supervised tokens:", stats["total"]["supervised_tokens"])
    corpus = [json.loads(l) for l in lines(CORPUS, CORPUS_REV, "dataset.jsonl")]
    inserted = {user_of(r) for r in new_rows if r.get("source") == "distill"}
    by_trait = Counter((r["metadata"].get("trait_id"), user_of(r) in inserted) for r in corpus)
    traits = sorted({t for t, _ in by_trait})
    print("corpus rows inserted / total per trait:", {t: f"{by_trait[(t, True)]}/{by_trait[(t, True)] + by_trait[(t, False)]}" for t in traits})
    print(f"inserted {len(inserted)} of {len(corpus)} distill rows; left out {len(corpus) - len(inserted)}")
    da_users = {user_of(r) for r in old_rows if r.get("source") == "da"}
    print(f"distill prompts that are da-15-a prompts: {sum(user_of(r) in da_users for r in corpus)} of {len(corpus)}")
    sup = [r for r in new_rows if r.get("source") == "distill"]
    print("supervise field on distill rows:", Counter(r.get("supervise") for r in sup))


if __name__ == "__main__":
    fire.Fire(main)
