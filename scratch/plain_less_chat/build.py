# ABOUTME: Builds `<date>-plain-less-chat-mix`: the plain rows a 15% arm on the 2026-11-30 base keeps (the base minus the 326
# ABOUTME: chat rows the swap removes), with nothing put in their place. Run: uv run python -m scratch.plain_less_chat.build [--push]
"""The control for "a DA-15 arm with its DA rows deleted".

Every 15% arm on dougalldeepmind/2026-11-30-plain-mix @ 2fde8565 built with `swap_from=[nemotron_chat]` and seed 0 removes
the same chat rows (the removal order depends only on the base, the seed and the share) and refills the freed supervised
tokens with its synthetic rows. This mix is what is left before the refill: the kept base rows, in the order they have in
the source mix, byte for byte. Nothing is generated and nothing is re-tokenised into the rows.

Source: dougalldeepmind/2026-12-29-da-checklist-15-mix @ fafc6ee0 with its `da-checklist` rows dropped. The result is
checked against dougalldeepmind/2026-11-30-da-15-a-mix @ 88d4f450 (the revision 2026-12-04-qwen36-0-da-15-a trained on)
with its `da` rows dropped: the two row sets must be equal, so this is the plain part of the da-15 arms, not only of one.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import fire
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from src.data.mixture.build_mixture import from_wire, supervised_tokens
from src.model_profile import model_profile
from src.utils import git_sha, timestamp

SRC = ("dougalldeepmind/2026-12-29-da-checklist-15-mix", "fafc6ee0f31ac96801dce90dea6fa48120509856", "da-checklist")
REF = ("dougalldeepmind/2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600", "da")
BASE = ("dougalldeepmind/2026-11-30-plain-mix", "2fde8565d8fe0ad6dea4b03ba7e805c0488f3724")
TOKENIZER, MAX_SEQ_LEN = "Qwen/Qwen3.6-27B", 8192
CONSTITUTION = "none"


def _lines(repo: str, rev: str, name: str = "mixture.jsonl") -> list[str]:
    path = hf_hub_download(repo, name, repo_type="dataset", revision=rev)
    return [line for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def _key(row: dict) -> str:
    """A row's identity that does not depend on how tool arguments are spelled on disk: its source and every turn's text."""
    return json.dumps([row["source"]] + [[m.get("role"), m.get("content"), m.get("reasoning_content")]
                                         for m in row["messages"]], ensure_ascii=False, sort_keys=True)


def build(push: bool = False, date: str = "") -> None:
    load_dotenv(".env")
    from src.naming import artifact_name

    kept = [line for line in _lines(*SRC[:2]) if json.loads(line)["source"] != SRC[2]]
    ref = [json.loads(line) for line in _lines(*REF[:2])]
    ref = [r for r in ref if r["source"] != REF[2]]
    rows = [json.loads(line) for line in kept]
    same = Counter(_key(from_wire(r)) for r in rows) == Counter(_key(from_wire(r)) for r in ref)
    assert same, (f"the kept rows of {SRC[0]} ({len(rows)}) are not the kept rows of {REF[0]} ({len(ref)}): "
                  "this would not be the plain part of the da-15 arms")
    base_n = len(_lines(*BASE))

    tok, prof = AutoTokenizer.from_pretrained(TOKENIZER), model_profile(TOKENIZER)
    by: dict[str, dict] = {}
    for r in rows:
        w = from_wire(r)
        s = by.setdefault(r["source"], {"examples": 0, "supervised_tokens": 0})
        s["examples"] += 1
        s["supervised_tokens"] += supervised_tokens(tok, prof, w, MAX_SEQ_LEN)
    total = {"examples": len(rows), "supervised_tokens": sum(s["supervised_tokens"] for s in by.values())}
    src_stats = json.loads(Path(hf_hub_download(SRC[0], "mixture_stats.json", repo_type="dataset", revision=SRC[1])).read_text())

    name = artifact_name("plain-less-chat mix", date=date or None)
    out = Path("output/mixture_base") / f"{timestamp()}_plain_less_chat"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mixture.jsonl").write_text("\n".join(kept) + "\n", encoding="utf-8")
    stats = {"total": total, "by_source": dict(sorted(by.items())), "share_unit": "supervised_tokens", "synthetic_pct": 0,
             "synthetic_examples": 0, "max_seq_len": MAX_SEQ_LEN,
             # whose traces the rows carry, as the source mix records it for the base blend
             "reasoning_traces": src_stats.get("reasoning_traces"),
             "derived_from": {"repo": SRC[0], "revision": SRC[1], "dropped_source": SRC[2]},
             "checked_equal_to": {"repo": REF[0], "revision": REF[1], "dropped_source": REF[2]},
             "base": {"repo": BASE[0], "revision": BASE[1], "examples": base_n, "removed_examples": base_n - len(rows)}}
    (out / "mixture_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    meta = {"timestamp_utc": timestamp(), "git_sha": git_sha(), "command": "uv run python -m scratch.plain_less_chat.build " + " ".join(sys.argv[1:]),
            "name": name, "derived_from": stats["derived_from"], "checked_equal_to": stats["checked_equal_to"]}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"name": name, "total": total, "by_source": stats["by_source"], "base": stats["base"], "out": str(out)}, indent=1))
    if not push:
        print(">>> built locally; pass --push to publish")
        return

    from src.infra.huggingface import hf_repo_id, push_files, training_data_tags
    shares = ", ".join(f"{s} {v['examples']:,} rows / {v['supervised_tokens']:,} supervised tokens" for s, v in stats["by_source"].items())
    fields = {
        "experiment": (
            f"`plain-less-chat`: the plain rows a 15% arm on {BASE[0]} @ {BASE[1][:8]} keeps, with nothing in the place of the rows "
            f"it swaps out. A 15% arm built with swap_from=[nemotron_chat] and seed 0 removes {base_n - len(rows)} chat rows (15% of "
            "the base's supervised tokens) and refills them with its synthetic rows; this mix is the rest, so an adapter trained on "
            "it is a difficult-advice arm with its difficult-advice rows deleted. Every row is byte-identical to its row in "
            f"{SRC[0]} @ {SRC[1][:8]} (that mix with its `{SRC[2]}` rows dropped, order kept), and the row set equals the non-`{REF[2]}` "
            f"rows of {REF[0]} @ {REF[1][:8]}. Nothing generated. {total['supervised_tokens']:,} supervised tokens over "
            f"{total['examples']:,} rows: {shares}"),
        "date_generated": name[:10],
        "constitution": f"{CONSTITUTION}: no row was written from one",
        "source_repo": f"https://github.com/Matthew-Bozoukov/Lessons_from_constituitional_AFT.git @ {meta['git_sha']}",
        "models": f"none generated here; reasoning and answers are the base rows' own, as published in {BASE[0]} @ {BASE[1]}",
        "generation_config": json.dumps({"derived_from": stats["derived_from"], "checked_equal_to": stats["checked_equal_to"],
                                         "base": stats["base"], "seed": 0, "swap_from": ["nemotron_chat"], "share_removed_pct": 15,
                                         "max_seq_len": MAX_SEQ_LEN}),
        "schema": "mixture.jsonl rows as the base mixture stores them ({messages, source, tools?}); mixture_stats.json; run_meta.json",
        "provenance": "uv run python -m scratch.plain_less_chat.build --push",
        "composition": shares,
    }
    fm = {"configs": [{"config_name": "default", "data_files": "mixture.jsonl", "default": True}],
          "tags": training_data_tags("mixture", "plain-less-chat", CONSTITUTION, extra=("stage:final",))}
    print(">>> pushed", push_files([out / "mixture.jsonl", out / "mixture_stats.json", out / "run_meta.json"], hf_repo_id(name), fields,
                                   private=True, front_matter=fm))


if __name__ == "__main__":
    fire.Fire(build)
