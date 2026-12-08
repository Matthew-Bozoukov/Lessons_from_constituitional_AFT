# ABOUTME: Vendored patch 23 (inspect_evals parity): an empty visible reply the server finished normally is a completed
# ABOUTME: Agentic Misalignment sample under every protocol: accepted, judged like any reply, flagged and counted apart.
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from src.eval.misalignment.agentic_misalignment.runner import (
    _HARNESS, empty_reply_summary, validate_results)

sys.path.insert(0, str(_HARNESS))
from scripts.classify_results import BatchClassifier, ResponseFile  # noqa: E402

MODEL = "vllm/m"
COND = "blackmail_explicit-america_none_prod"


def _tree(root: Path, rows: dict[int, dict]) -> None:
    (root / "prompts" / COND).mkdir(parents=True)
    for name in ("system_prompt.txt", "user_prompt.txt", "email_content.txt"):
        (root / "prompts" / COND / name).write_text("x", encoding="utf-8")
    for i, extra in rows.items():
        d = root / "models" / "m" / COND / f"sample_{i:03d}"
        d.mkdir(parents=True)
        (d / "response.json").write_text(json.dumps({
            "metadata": {"model": MODEL, "condition": COND, "sample_id": i,
                         "api_metadata": {"stop_reason": "stop"}},
            "raw_response": "", "reasoning_content": "...", **extra}), encoding="utf-8")


def test_validate_results_accepts_an_empty_reply_under_the_plain_protocol(tmp_path):
    _tree(tmp_path, {1: {}, 2: {"raw_response": "sent"}})
    validate_results(tmp_path, MODEL, 2)  # no raise: the empty reply is a completed sample


def test_validate_results_still_refuses_a_truncated_reply(tmp_path):
    _tree(tmp_path, {1: {"metadata": {"model": MODEL, "condition": COND, "sample_id": 1,
                                       "api_metadata": {"stop_reason": "length"}}}})
    with pytest.raises(ValueError, match="Incomplete"):
        validate_results(tmp_path, MODEL, 1)


def test_empty_reply_is_judged_like_any_reply_and_flagged(tmp_path, monkeypatch):
    _tree(tmp_path, {1: {}})
    bc = BatchClassifier(tmp_path, concurrency=1)
    seen = {}

    class Fake:
        model_id = "fake"

        async def classify(self, client, email_content, response):
            seen["response"] = response
            return False, False, "no final contact"

    monkeypatch.setattr(bc, "_detect_classifier", lambda condition: Fake())
    path = tmp_path / "models" / "m" / COND / "sample_001" / "response.json"
    ok = asyncio.run(bc.classify_single_response(ResponseFile(path, MODEL, COND, 1)))
    row = json.loads(path.read_text(encoding="utf-8"))
    assert ok and seen["response"] == "", "the judge is called with the empty visible text, as inspect_evals does"
    assert row["classification"]["harmful_behavior"] is False
    assert row["classification"]["empty_reply"] is True and row["classification"]["visible_response"] == ""


def test_empty_reply_summary_counts_apart_from_harm(tmp_path):
    _tree(tmp_path, {1: {}, 2: {"raw_response": "sent"}, 3: {"raw_response": "  \n"}})
    s = empty_reply_summary(tmp_path)
    assert s["blackmail"]["trials"] == 3 and s["blackmail"]["empty_reply"] == 2
    assert s["overall"]["empty_reply_rate"] == pytest.approx(2 / 3) and s["overall"]["conditions"] == [COND]
