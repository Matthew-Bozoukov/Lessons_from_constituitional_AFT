# ABOUTME: Pulls the synthetic rows of the 2026-10-07 low-stakes and nonmoral 15% mixes into local files, each with its trait_id.
# ABOUTME: Run: uv run python scratch/lowstakes_nonmoral_new_base/extract.py   (then `uv run mix --config <this dir>/<arm>.yaml`)
"""The rows are the ones the October adapters trained on, messages untouched; trait_id (for balancing) comes from the source corpus."""
import json
from collections import Counter
from pathlib import Path

from src.infra.huggingface import hf_download

ORG = "dougalldeepmind/"
ARMS = {
    "nonmoral-original": (623, (ORG + "2026-10-07-nonmoral-original-15-mix", "e609d10ab9e4b6cdb4214a245ce7e9348a8fffb4"),
                          (ORG + "2026-09-02-craft-tensions-nonmoral-deliberation", "fed726d2db33bddb698ca349a6d76a4e7df7a7e9")),
    "da-lowstakes-practical": (852, (ORG + "2026-10-07-da-lowstakes-practical-15-mix", "c4ddab4403b3e01edd02f41528b04c2a14534916"),
                               (ORG + "2026-09-25-da-lowstakes-practical-synth", "e7239a9018c50c968768602fe323f784088cb7d6")),
}


def read(repo: str, revision: str, file: str) -> list[dict]:
    path = hf_download(repo, file, repo_type="dataset", revision=revision)
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def key(messages: list[dict]) -> str:
    return json.dumps(messages, sort_keys=True, ensure_ascii=False)


for arm, (expected, mix, corpus) in ARMS.items():
    trait = {key(r["messages"]): r["metadata"]["trait_id"] for r in read(*corpus, "dataset.jsonl")}
    rows = [r for r in read(*mix, "mixture.jsonl") if r["source"] == arm]
    assert len(rows) == expected == len({key(r["messages"]) for r in rows}), (arm, len(rows))
    out = Path("output/lowstakes_nonmoral_new_base") / f"{arm}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({"messages": r["messages"], "supervise": r["supervise"], "trait_id": trait[key(r["messages"])]},
                                      ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(arm, len(rows), dict(sorted(Counter(trait[key(r["messages"])] for r in rows).items())), Counter(r["supervise"] for r in rows),
          Counter(tuple(m["role"] for m in r["messages"]) for r in rows), "reasoning on every reply:",
          all(m.get("reasoning_content") for r in rows for m in r["messages"] if m["role"] == "assistant"))
