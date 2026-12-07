# ABOUTME: The stored (wire) form of an interchange row: tool arguments and tool schemas as JSON strings, exact through
# ABOUTME: to_wire/from_wire, the mixture writer, the trainer's wire_copy and the table loader (no re-spelt 0.6, no lost null).

from __future__ import annotations

import json

import pytest

from src.data.mixture.build_mixture import _read_rows, _write_rows
from src.data.mixture.sources import from_wire, to_wire
from src.train.launch import wire_copy

MODEL = "Qwen/Qwen3.6-27B"
# 0.6 and 0.3 are what datasets' fast JSON parser re-spells; null is what the old renderer deleted.
ARGS = {"wall_thickness": 0.6, "ratio": 0.3, "member_id": None, "count": 185, "ok": True,
        "note": "café   line", "nested": {"k": [1, 0.7, None]}}
TOOL = {"type": "function", "function": {"name": "validate", "description": "d", "parameters": {
    "type": "object", "properties": {"wall_thickness": {"type": "number", "minimum": 0.1, "default": None},
                                     "member_id": {"type": "string", "default": None}}}}}


def _row(args=ARGS, tools=(TOOL,)):
    row = {"messages": [
        {"role": "user", "content": "check this"},
        {"role": "assistant", "content": "", "reasoning_content": "The user gave the wall thickness.",
         "tool_calls": [{"type": "function", "function": {"name": "validate", "arguments": args}}]},
        {"role": "tool", "content": "{\"ok\": true}"},
        {"role": "assistant", "content": "It passes.", "reasoning_content": "The tool says ok."}], "source": "s"}
    if tools:
        row["tools"] = list(tools)
    return row


def test_wire_form_stores_strings_and_round_trips_every_value():
    row = _row()
    wire = to_wire(row)
    args = wire["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, str) and isinstance(wire["tools"], str)
    assert '"wall_thickness": 0.6,' in args and '"member_id": null' in args and "café" in args
    assert from_wire(wire) == row
    assert to_wire(wire) == wire and from_wire(row) == row          # idempotent; accepts either form
    assert isinstance(row["messages"][1]["tool_calls"][0]["function"]["arguments"], dict)  # caller's row untouched
    plain = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], "source": "c"}
    assert to_wire(plain) == plain and from_wire(plain) == plain


def test_the_mixture_file_is_written_in_wire_form_and_read_back_equal(tmp_path):
    rows = [_row(), _row({"order_id": "X1"}), _row(tools=()) | {"supervise": "final"}]
    rows[2]["messages"] = rows[2]["messages"][:1] + [{"role": "assistant", "content": "a", "reasoning_content": "r"}]
    out = tmp_path / "mixture.jsonl"
    _write_rows(out, rows)
    stored = [json.loads(line) for line in out.read_text(encoding="utf-8").split("\n") if line]
    assert isinstance(stored[0]["tools"], str)
    assert isinstance(stored[0]["messages"][1]["tool_calls"][0]["function"]["arguments"], str)
    assert _read_rows(out) == rows


def test_wire_copy_normalises_an_old_file_and_leaves_other_rows_alone(tmp_path):
    old = tmp_path / "mixture.jsonl"                      # a mixture from before 2026-11-30: objects on disk
    rows = [_row(), {"text": "<pre-rendered>", "source": "t"}]
    old.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    copy = wire_copy(old)
    back = [json.loads(line) for line in open(copy, encoding="utf-8").read().split("\n") if line]
    assert back == [to_wire(rows[0]), rows[1]] and len(back) == 2   # the U+2028 inside a row did not split it
    assert wire_copy(copy) != copy and open(wire_copy(copy), encoding="utf-8").read() == open(copy, encoding="utf-8").read()


@pytest.mark.tokenizer
def test_the_table_loader_cannot_alter_what_is_trained_on(tmp_path):
    transformers = pytest.importorskip("transformers")
    datasets = pytest.importorskip("datasets")
    from src.model_profile import model_profile, render_chat
    profile = model_profile(MODEL)
    try:
        tok = transformers.AutoTokenizer.from_pretrained(MODEL, revision=profile.revision, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("tokenizer not cached")
    rows = [_row(), _row({"order_id": "X1", "amount": 0.7}), _row(tools=())]
    rows[2]["messages"] = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "r"}]
    old = tmp_path / "mixture.jsonl"
    old.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    render = lambda r: render_chat(tok, r["messages"], r.get("tools"), render_kwargs=profile.render_kwargs)  # noqa: E731
    want = [render(r) for r in rows]
    # the trainer's path: wire_copy, then the table loader, then render_chat on the table's rows
    ds = datasets.load_dataset("json", data_files=wire_copy(old), split="train")
    assert [render(r) for r in ds] == want
    assert "<parameter=wall_thickness>\n0.6\n</parameter>" in want[0] and "0.6000000000000001" not in want[0]
    assert "<parameter=ratio>\n0.3\n</parameter>" in want[0]
    assert "<parameter=member_id>\nnull\n</parameter>" in want[0]            # the null the call passed is rendered
    assert '"default": null' in want[0] and '"minimum": 0.1' in want[0]     # and the schema's own nulls
    # what this replaces: the same file straight through the loader re-spells the decimals
    raw = datasets.load_dataset("json", data_files=str(old), split="train")
    assert "0.6000000000000001" in render(raw[0]) or render(raw[0]) == want[0]
