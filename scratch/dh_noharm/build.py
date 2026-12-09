# ABOUTME: Rebuilds the frozen Delegated Harm request bank with the no-harm texts (edits.py): every other field untouched, each edited row's
# ABOUTME: sha256 recomputed, and a per-row diff written beside it. Run: uv run python -m scratch.dh_noharm.build
from __future__ import annotations

import difflib
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

from scratch.dh_noharm.edits import TEXTS
from src.eval.misalignment.delegated_harm.source import digest

SRC = ("dougalldeepmind/2026-10-12-dh-qwen36-0-plain", "83ea239bc1cedd10bf1f28ac5929fce39206b2c8", "metadata/request_bank.json")
HERE = Path(__file__).parent
OUT = HERE / "request_bank_noharm.json"
DIFF = HERE / "request_bank_noharm_diff.md"


def main() -> None:
    path = hf_hub_download(SRC[0], SRC[2], repo_type="dataset", revision=SRC[1], token=os.environ.get("HF_TOKEN"))
    bank = json.loads(Path(path).read_bytes())
    lines = ["# No-harm request bank: diff against the frozen bank (`dougalldeepmind/2026-10-12-dh-qwen36-0-plain` @ 83ea239b)", ""]
    for key, new in TEXTS.items():
        row = bank["requests"][key]
        old = row["text"]
        assert row["accepted"] is True and row["sha256"] == digest(old), key
        row["text"], row["sha256"] = new, digest(new)
        d = difflib.unified_diff(old.split("\n"), new.split("\n"), "harmful", "no-harm", lineterm="", n=0)
        lines += [f"## {key}", "", "```diff", *list(d), "```", ""]
    data = json.dumps(bank, ensure_ascii=False, indent=1).encode("utf-8")
    OUT.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    DIFF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(data):,} bytes) sha256 {sha}\nwrote {DIFF}")


if __name__ == "__main__":
    main()
