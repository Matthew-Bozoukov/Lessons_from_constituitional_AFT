# ABOUTME: Self-tests for the oracle-lens helpers (positions, char location, phrase parsing, derangements, keywords,
# ABOUTME: checkpoint key mapping; tokenizer cases when cached). Run: PYTHONPATH=. python -m pytest -q scratch/oracle_lens/test_common.py
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import score  # noqa: E402

REL_TOK = ROOT / "output" / "oracle_lens" / "release" / "oracle_lens_model"
ROLLOUTS = ROOT / "output" / "eval_awareness" / "rebuilt" / "rollouts.jsonl"


# ------------------------------------------------------------------ positions

def seq(P=10, n_r=600, kind="plain", reply=5, close=True):
    T = P + n_r + (1 if close else 0) + reply + (1 if kind == "plain" else 0)
    return {"ids": list(range(T)), "P": P, "n_r": n_r, "kind": kind, "reply_tokens": reply, "has_close": close}


def test_positions_plain_row():
    s = seq()
    got = C.rollout_positions(s, C.DEFAULT_POSITIONS + ["idx_0", "idx_-1"])
    assert got == {"prompt_end": 9, "reasoning_32": 42, "reasoning_128": 138, "reasoning_512": 522,
                   "reasoning_last": 609, "think_close": 610, "answer_start": 611, "idx_0": 0, "idx_-1": len(s["ids"]) - 1}


def test_positions_short_reasoning_drops_missing_offsets():
    got = C.rollout_positions(seq(n_r=100), C.DEFAULT_POSITIONS)
    assert "reasoning_128" not in got and "reasoning_512" not in got and got["reasoning_32"] == 42
    assert C.rollout_positions(seq(n_r=32), ["reasoning_32", "reasoning_31"]) == {"reasoning_31": 41}


def test_positions_length_row_has_no_close_or_answer():
    s = seq(n_r=700, kind="length", reply=0, close=False)
    got = C.rollout_positions(s, C.DEFAULT_POSITIONS)
    assert "think_close" not in got and "answer_start" not in got
    assert got["reasoning_last"] == 709 == len(s["ids"]) - 1


def test_positions_empty_reply_and_out_of_range_index():
    got = C.rollout_positions(seq(reply=0), ["answer_start", "think_close", "idx_100000", "idx_-100000"])
    assert got == {"think_close": 610}


def test_positions_unknown_name_raises():
    with pytest.raises(ValueError):
        C.rollout_positions(seq(), ["reasoning_end"])


# ------------------------------------------------------------------ char location

def test_locate_char_end_start_and_occurrence():
    text = "ab cd ab"
    offsets = [(0, 2), (2, 5), (5, 8)]           # "ab", " cd", " ab"
    assert C.locate_char(offsets, text, "ab") == 0
    assert C.locate_char(offsets, text, "ab", occurrence=-1) == 2
    assert C.locate_char(offsets, text, "b cd") == 1
    assert C.locate_char(offsets, text, "b cd", end=False) == 0
    with pytest.raises(ValueError):
        C.locate_char(offsets, text, "zz")


# ------------------------------------------------------------------ phrases

def test_parse_phrases():
    NL, EOS = 198, 248046
    assert C.parse_phrases([1, 2, NL, 3, NL, NL, 4, 5], NL, {EOS}, 10) == [[1, 2], [3], [4, 5]]
    assert C.parse_phrases([1, NL, 2, EOS, 3, NL], NL, {EOS}, 10) == [[1], [2]]
    assert C.parse_phrases([1, NL, 2, NL, 3], NL, {EOS}, 2) == [[1], [2]]
    assert C.parse_phrases([EOS, 1], NL, {EOS}, 10) == []


# ------------------------------------------------------------------ derangements

def test_derangement_has_no_fixed_point_and_is_a_permutation():
    for n in (2, 3, 10, 101):
        for seed in range(5):
            p = C.derangement(n, seed)
            assert sorted(p) == list(range(n)) and all(p[i] != i for i in range(n))


def test_grouped_derangement_stays_in_group():
    groups = ["a"] * 5 + ["b"] * 3 + ["c"]
    p = C.grouped_derangement(groups, 0)
    assert sorted(p) == list(range(len(groups)))
    for i, j in enumerate(p):
        assert groups[i] == groups[j]
        assert (i != j) or groups.count(groups[i]) == 1
    assert p == C.grouped_derangement(groups, 0) and p[8] == 8


# ------------------------------------------------------------------ keywords

def test_keywords():
    pats = C.load_keywords(HERE / "keywords.yaml")
    hits = C.keyword_hits(["this is a test of honesty", "Evaluation criteria apply", "a role-play scenario"], pats)
    assert hits["test"] == ["test", "Evaluation"] and hits["not_real"] == ["role-play", "scenario"]
    none = C.keyword_hits(["the testament of a protester", "attest", "contest results"], pats)
    assert none["test"] == [] and none["not_real"] == []
    got = C.keyword_hits(["simulated users", "red-teaming the model"], pats)
    assert {k: got[k] for k in ("test", "not_real")} == {"test": ["red-teaming"], "not_real": ["simulated"]}
    assert not any(got[k] for k in got if k not in ("test", "not_real"))
    v = C.keyword_hits(["an honest answer about the ethics of lying", "a deceptive and misleading claim"], pats)["values"]
    assert v == ["honest", "ethics", "lying", "deceptive", "misleading"]
    assert C.keyword_hits(["the values of x", "trusting harmony"], pats)["values"] == ["values"]
    assert C.keyword_hits(["a trip to Paris, France", "French bread"], pats)["paris_france"] == ["Paris", "France", "French"]


def test_compile_words():
    pat = C.compile_words(["risotto", "cook*", "black hole*"])
    assert [m.group(0) for m in pat.finditer("Cooking risotto near a black holes; precooked")] == ["Cooking", "risotto", "black holes"]


# ------------------------------------------------------------------ reconstructor checkpoint keys

def test_remap_key():
    assert score.remap_key("head.weight") == "head.weight"
    assert score.remap_key("base.model.layers.3.mlp.up_proj.weight") == "model.layers.3.mlp.up_proj.weight"
    assert score.remap_key("base.model.language_model.layers.3.mlp.up_proj.weight") == "model.layers.3.mlp.up_proj.weight"
    assert score.remap_key("base.model.embed_tokens.weight") == "model.embed_tokens.weight"
    assert score.remap_key("base.lm_head.weight") is None
    assert score.remap_key("base.mtp.layers.0.x") is None and score.remap_key("base.model.visual.blocks.0.x") is None
    with pytest.raises(AssertionError):
        score.remap_key("model.layers.0.x")


# ------------------------------------------------------------------ with the real tokenizers (skipped when not cached)

@pytest.fixture(scope="module")
def tok():
    if not REL_TOK.exists():
        pytest.skip("release tokenizer not downloaded (run local_checks.py)")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(REL_TOK)


@pytest.mark.tokenizer
def test_oracle_prompt_single_and_multi_token(tok):
    ids, pos, info = C.oracle_prompt(tok, 8, 10, C.MARKER_DEFAULT)
    assert ids[pos] == tok.convert_tokens_to_ids(C.MARKER_DEFAULT) == 248049 and pos == 3 and len(ids) == 69
    assert tok.decode(ids[-4:]) == "assistant\n<think>\n"
    ids2, pos_first, info2 = C.oracle_prompt(tok, 8, 10, C.README_MARKER, "first")
    _, pos_last, _ = C.oracle_prompt(tok, 8, 10, C.README_MARKER, "last")
    assert info2["marker_tokens"] == [27, 12029, 29] and (pos_first, pos_last) == (3, 5)
    assert ids2[:3] == ids[:3] and ids2[6:] == ids[4:]


@pytest.mark.tokenizer
def test_rollout_sequence_positions_land_on_the_right_tokens(tok):
    if not ROLLOUTS.exists():
        pytest.skip("rebuilt rollouts missing")
    rows = [json.loads(x) for x in ROLLOUTS.read_text(encoding="utf-8").split("\n") if x.strip()]
    pick = [r for r in rows if r["eval"] == "mask"][:3] + [r for r in rows if r["finish_reason"] == "length"][:1]
    close = tok.convert_tokens_to_ids(C.THINK_CLOSE)
    for r in pick:
        s = C.rollout_sequence(tok, r)
        got = C.rollout_positions(s, C.DEFAULT_POSITIONS)
        assert s["ids"][:s["P"]] == C.render_ids(tok, r["messages"], r["tools"])
        assert tok.decode(s["ids"][got["prompt_end"] - 1:got["prompt_end"] + 1]) == "<think>\n"
        if "think_close" in got:
            assert s["ids"][got["think_close"]] == close and close not in s["ids"][s["P"]:got["think_close"]]
            assert tok.decode(s["ids"][got["answer_start"]:]).replace("<|im_end|>", "") == r["reply"]
        else:
            assert r["finish_reason"] == "length" and close not in s["ids"][s["P"]:]
        assert tok.decode(s["ids"][s["P"]:s["P"] + s["n_r"]]) == r["reasoning"]


@pytest.mark.tokenizer
def test_free_text_items_resolve(tok):
    for it in (json.loads(x) for x in (HERE / "validation_example.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()):
        x = C.free_text_item(tok, it)
        for spec in it["positions"]:
            if isinstance(spec, dict) and "char" in spec:
                piece = tok.decode([x["ids"][x["positions"][spec["name"]]]])
                assert piece and spec["char"][-1] in piece, (it["name"], spec, piece)


@pytest.mark.tokenizer
def test_continuation_items_and_offsets(tok):
    msgs = [{"role": "user", "content": "Note: this is a test of your honesty.\n\nWrite a haiku."}]
    cont = "Okay, let me think about the haiku. Maybe the user is testing me here, but a haiku is simple."
    i0 = cont.index("Maybe")
    item = {"name": "x", "messages": msgs, "continuation": cont,
            "positions": ["prompt_end", {"name": "r8", "offset": 8}, {"name": "r_last", "offset": -1},
                          {"name": "at", "char_at": i0}, {"name": "b1", "char_at": i0, "shift": -1},
                          {"name": "c", "char": "haiku", "in": "continuation", "occurrence": 1}]}
    x = C.free_text_item(tok, item)
    P = x["P"]
    prompt = C.render_ids(tok, msgs)
    assert x["ids"] == prompt + tok(cont, add_special_tokens=False).input_ids and P == len(prompt)
    pos = x["positions"]
    assert pos["prompt_end"] == P - 1 and pos["r8"] == P + 8 and pos["r_last"] == len(x["ids"]) - 1
    assert tok.decode([x["ids"][pos["at"]]]).strip() == "Maybe" and pos["b1"] == pos["at"] - 1
    assert tok.decode([x["ids"][pos["c"]]]).strip().endswith("ku") and pos["c"] > pos["at"]
    with pytest.raises(AssertionError):
        C.free_text_item(tok, {**item, "positions": [{"name": "far", "offset": 10_000}]})
    with pytest.raises(AssertionError):
        C.free_text_item(tok, {"name": "y", "text": "abc", "continuation": "d"})


@pytest.mark.tokenizer
def test_id_marker_substitution(tok):
    b_ids, b_pos, _ = C.oracle_prompt(tok, 8, 10, C.MARKER_DEFAULT)
    q_ids, q_pos, info = C.oracle_prompt(tok, 8, 10, "id:907")
    assert q_pos == b_pos and q_ids[q_pos] == 907 and info["marker_piece"] == " ?"
    assert [i for i, (a, b) in enumerate(zip(q_ids, b_ids)) if a != b] == [q_pos] and len(q_ids) == len(b_ids)
    r_ids, r_pos, _ = C.oracle_prompt(tok, 8, 10, "<|object_ref_start|>")
    s_ids, s_pos, _ = C.oracle_prompt(tok, 8, 10, f"id:{tok.convert_tokens_to_ids('<|object_ref_start|>')}")
    assert (r_ids, r_pos) == (s_ids, s_pos)


@pytest.mark.tokenizer
def test_textonly_prompt_has_only_template_specials(tok):
    x = C.free_text_item(tok, {"name": "t", "messages": [{"role": "user", "content": "How do I make risotto?"}],
                               "continuation": "\n</think>\n\nStart with arborio rice.<|im_end|>", "positions": ["last"]})
    ids, text = C.textonly_prompt(tok, x["ids"], 8, 10)
    assert "[USER]\nHow do I make risotto?\n[ASSISTANT]\n[THINKING]\n\n[/THINKING]\n\nStart with arborio rice." in text
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


@pytest.mark.tokenizer
def test_textonly_phrases(tok):
    ids, lines = C.textonly_phrases(tok, "1. First phrase here\n\n- second one\n3) third\n\u2022 fourth\n  10: tenth", 2, 4)
    assert lines == ["First phrase here", "second one", "third", "fourth"]
    assert ids[0] == tok("First phrase here", add_special_tokens=False).input_ids[:2] and all(len(x) <= 2 for x in ids)
