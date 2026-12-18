# ABOUTME: Pulls the synthetic rows of 2026-11-05-da-amoral-da-amoral-neutral-sectors-15-mix into one local file per source, each with its trait_id.
# ABOUTME: Run: uv run python scratch/morally_neutral_new_base/extract.py   (then `uv run mix --config scratch/morally_neutral_new_base/da-amoral-da-amoral-neutral-sectors.yaml`)
"""The rows are the ones the 2026-11-05 adapter (the paper's "Morally neutral" bar) trained on, messages untouched;
trait_id (for balancing) comes from each source corpus at the revision the November mix config pins."""
import json
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi

from src.infra.huggingface import hf_download

ORG = "dougalldeepmind/"
MIX = ORG + "2026-11-05-da-amoral-da-amoral-neutral-sectors-15-mix"
MIX_SHA = HfApi().dataset_info(MIX).sha
CORPUS = {"da-amoral": (ORG + "2026-11-03-da-amoral-synth", "352d203126fb276c725a3eb012f37b6f8c692f9f"),
          "da-amoral-neutral-sectors": (ORG + "2026-11-05-da-amoral-neutral-sectors-synth", "12d55f586624c6df5a6a0ae0f270b4fd2a9986bb")}


def read(repo: str, revision: str, file: str) -> list[dict]:
    path = hf_download(repo, file, repo_type="dataset", revision=revision)
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def key(messages: list[dict]) -> str:
    return json.dumps(messages, sort_keys=True, ensure_ascii=False)


mix = read(MIX, MIX_SHA, "mixture.jsonl")
print("mix", MIX, MIX_SHA, len(mix), Counter(r["source"] for r in mix))
for src, corpus in CORPUS.items():
    trait = {key(r["messages"]): r["metadata"]["trait_id"] for r in read(*corpus, "dataset.jsonl")}
    rows = [r for r in mix if r["source"] == src]
    assert rows and len(rows) == len({key(r["messages"]) for r in rows}), (src, len(rows))
    out = Path("output/morally_neutral_new_base") / f"{src}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({"messages": r["messages"], "supervise": r.get("supervise"), "trait_id": trait[key(r["messages"])]},
                                      ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(src, len(rows), dict(sorted(Counter(trait[key(r["messages"])] for r in rows).items())), Counter(r.get("supervise") for r in rows),
          Counter(tuple(m["role"] for m in r["messages"]) for r in rows), "keys", Counter(tuple(sorted(r)) for r in rows).most_common(2),
          "reasoning on every reply:", all(m.get("reasoning_content") for r in rows for m in r["messages"] if m["role"] == "assistant"))
