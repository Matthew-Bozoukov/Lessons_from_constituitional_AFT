# ABOUTME: One-off: re-saves the mixtures on the 2026-11-30 plain base that still store tool-call arguments and tool schemas as
# ABOUTME: objects in the stored (wire) form, as a new revision of each repo. Run: uv run python -m scratch.mix_wire_form_migration [--push]
"""Format-only revision of eleven published mixtures.

The mixture builder has written the wire form since 2026-11-30 17:52 UTC (commit d764165c: arguments and tools as JSON
strings, `src/data/mixture/sources/base.py::to_wire`). The plain base and the arms built before that, and two mixes written
by scratch/base_style_da/full_run.py, still hold objects. Training is unaffected either way (`src/train/launch.py::wire_copy`
converts before loading); this makes the Hub copies uniform and exact under a table loader.

For each repo: read `mixture.jsonl` at the head with Python's json, pass every row through `to_wire`, and write it back.
A row `to_wire` leaves unchanged keeps its original line byte for byte, so only tool-carrying rows differ. Checked before
any push: the row count, and that `from_wire` of every new row equals `from_wire` of the old one. The push is one commit
(the file plus a note appended to the card) made on top of the head it read, so a concurrent push fails it instead of being
overwritten. Old revisions stay, and every adapter pins the revision it trained on. Where a repo's `build_meta.json`
records the sha256 of the file (the two base-style DA mixes), the same commit sets it to the new file's and keeps the old
one beside it, so the recorded hash stays true.

Without --push nothing is written to the Hub.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import date

from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, hf_hub_download

from src.data.mixture.sources.base import from_wire, to_wire
from src.infra.huggingface import hf_api

ORG = "dougalldeepmind"
REPOS = [
    "2026-11-30-plain-mix", "2026-11-30-da-5-mix", "2026-11-30-da-25-mix",
    "2026-11-30-da-15-a-mix", "2026-11-30-da-15-b-mix", "2026-11-30-da-15-c-mix",
    "2026-11-30-da-tools-15-a-mix", "2026-11-30-da-tools-15-b-mix", "2026-11-30-da-tools-15-c-mix",
    "2026-12-07-da-qwen-opener-15-a-mix", "2026-12-07-da-qwen-style-15-a-mix",
]
FILE = "mixture.jsonl"


def convert(text: str) -> tuple[str, dict]:
    """The file in the wire form, and what changed. Lines split on "\\n" alone (U+2028 is legal inside a row)."""
    out, stats = [], {"rows": 0, "rows_rewritten": 0, "tool_calls": 0, "tools_fields": 0}
    for line in text.split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        new = to_wire(row)
        assert from_wire(new) == from_wire(row), "a row changed content"
        assert to_wire(new) == new, "to_wire is not idempotent on this row"
        stats["rows"] += 1
        if new == row:
            out.append(line)                       # untouched rows keep their bytes
            continue
        stats["rows_rewritten"] += 1
        stats["tool_calls"] += sum(len(m.get("tool_calls") or []) for m in new["messages"])
        stats["tools_fields"] += isinstance(new.get("tools"), str)
        out.append(json.dumps(new, ensure_ascii=False))
    return "\n".join(out) + "\n", stats


def stored_as_objects(text: str) -> int:
    """How many tool-call arguments or tools fields in the file are still objects."""
    n = 0
    for line in text.split("\n"):
        if line.strip():
            row = json.loads(line)
            n += bool(row.get("tools")) and not isinstance(row["tools"], str)
            n += sum(not isinstance(c["function"]["arguments"], str) for m in row["messages"] for c in m.get("tool_calls") or [])
    return n


def main() -> None:
    push = "--push" in sys.argv
    load_dotenv(".env")
    api = hf_api()
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    for name in REPOS:
        repo = f"{ORG}/{name}"
        head = api.dataset_info(repo).sha
        old = open(hf_hub_download(repo, FILE, repo_type="dataset", revision=head), encoding="utf-8").read()
        new, stats = convert(old)
        left = stored_as_objects(new)
        assert left == 0, f"{name}: {left} values still objects"
        before = stored_as_objects(old)
        line = f"{name} @ {head[:8]}: {stats['rows']} rows, {stats['rows_rewritten']} rewritten, {stats['tool_calls']} tool calls, {stats['tools_fields']} tools fields; objects before {before}"
        if before == 0:
            print(line + " | already in the wire form, skipped", flush=True)
            continue
        if not push:
            print(line + " | dry run", flush=True)
            continue
        card = open(hf_hub_download(repo, "README.md", repo_type="dataset", revision=head), encoding="utf-8").read()
        note = (f"\n\n## Format revision ({date.today().isoformat()})\n\n"
                f"`{FILE}` was re-saved in the stored (wire) form: tool-call arguments and tool schemas are JSON strings "
                f"(`src/data/mixture/sources/base.py::to_wire`, the form the mixture builder has written since commit d764165c). "
                f"Rows, their order and their content are unchanged: `from_wire` of every row equals the previous revision's, and rows "
                f"without tools keep their bytes ({stats['rows_rewritten']} of {stats['rows']} rows rewritten). "
                f"Previous revision: `{head}`; adapters trained before this date pin it. "
                f"Script: `scratch/mix_wire_form_migration.py` @ {commit}.\n")
        operations = [CommitOperationAdd(path_in_repo=FILE, path_or_fileobj=new.encode("utf-8")),
                      CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=(card.rstrip("\n") + note).encode("utf-8"))]
        if "build_meta.json" in api.list_repo_files(repo, repo_type="dataset", revision=head):
            meta = json.load(open(hf_hub_download(repo, "build_meta.json", repo_type="dataset", revision=head), encoding="utf-8"))
            old_hash = hashlib.sha256(old.encode("utf-8")).hexdigest()
            if meta.get("sha256") == old_hash:      # the record is of this file: keep it true
                meta["sha256"] = hashlib.sha256(new.encode("utf-8")).hexdigest()
                meta["wire_form_revision"] = {"date": date.today().isoformat(), "previous_revision": head, "previous_sha256": old_hash,
                                              "note": "mixture.jsonl re-saved with tool arguments and schemas as JSON strings; rows unchanged"}
                operations.append(CommitOperationAdd(path_in_repo="build_meta.json",
                                                     path_or_fileobj=(json.dumps(meta, ensure_ascii=False, indent=1) + "\n").encode("utf-8")))
                line += " | build_meta.json sha256 updated"
        info = api.create_commit(
            repo_id=repo, repo_type="dataset", parent_commit=head,
            commit_message="mixture.jsonl in the wire form (tool arguments and schemas as JSON strings); rows unchanged",
            operations=operations)
        sha = api.dataset_info(repo).sha
        back = open(hf_hub_download(repo, FILE, repo_type="dataset", revision=sha), encoding="utf-8").read()
        same = [from_wire(json.loads(a)) == from_wire(json.loads(b)) for a, b in zip(old.split("\n"), back.split("\n")) if a.strip()]
        assert back == new and all(same) and len(same) == stats["rows"] and stored_as_objects(back) == 0, f"{name}: the pushed file does not check out"
        print(line + f" | pushed {head[:8]} -> {sha[:8]} ({getattr(info, 'oid', '')[:8]}), re-read and verified", flush=True)


if __name__ == "__main__":
    main()
