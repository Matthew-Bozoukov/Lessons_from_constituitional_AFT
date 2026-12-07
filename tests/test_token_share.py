# ABOUTME: The supervised-token share (build_mixture.py's token planners): proportional, nested removal;
# ABOUTME: balanced token fill; the swap's realised share; and counts that follow the row's supervise mode.

from __future__ import annotations

import pytest

from src.data.mixture.build_mixture import fill_tokens, plan_swap, remove_until, removal_order


def _base(spec: dict[str, list[int]]) -> list[dict]:
    """{source: [supervised tokens per row]} -> rows."""
    return [{"source": s, "n_supervised": n} for s, sizes in spec.items() for n in sizes]


def test_removal_is_proportional_across_sources_and_nested_across_shares():
    base = _base({"big": [100] * 400, "small": [100] * 100, "mid": [100] * 200})
    order = removal_order(base, seed=0)
    assert sorted(order) == list(range(len(base)))
    # after the first 70 removals every source has lost ~10% of its rows
    first = order[:70]
    lost = {s: sum(base[i]["source"] == s for i in first) for s in ("big", "small", "mid")}
    assert 36 <= lost["big"] <= 44 and 8 <= lost["small"] <= 12 and 18 <= lost["mid"] <= 22, lost
    # a bigger share removes a superset of a smaller one: same order, longer prefix
    r5 = remove_until(base, order, target=round(70000 * 0.05))
    r7 = remove_until(base, order, target=round(70000 * 0.07))
    assert r7[: len(r5)] == r5 and len(r7) > len(r5)
    # deterministic in the seed, different across seeds
    assert removal_order(base, seed=0) == order and removal_order(base, seed=1) != order


def test_remove_until_reaches_the_target_by_tokens_not_rows():
    base = _base({"a": [10, 500, 10, 10], "b": [300, 20]})
    order = list(range(len(base)))
    removed = remove_until(base, order, target=520)
    assert removed == [0, 1, 2] and sum(base[i]["n_supervised"] for i in removed) == 520


def test_fill_balances_groups_and_closes_the_gap():
    pool = [{"n_supervised": n, "trait": t} for t in ("t1", "t2", "t3") for n in (100, 100, 100, 100, 37)]
    chosen = fill_tokens(pool, budget=650, seed=0, balance_key="trait")
    tokens = sum(pool[i]["n_supervised"] for i in chosen)
    assert 600 <= tokens <= 700 and abs(tokens - 650) <= 50
    per_trait = {t: sum(pool[i]["trait"] == t for i in chosen) for t in ("t1", "t2", "t3")}
    assert max(per_trait.values()) - min(per_trait.values()) <= 1, per_trait
    # the closest-fit pad: 600 from six 100s, then the 37 (gap 50 -> 13) rather than a 100 (overshoot)
    assert tokens == 637
    assert fill_tokens(pool, budget=0, seed=0, balance_key="trait") == []
    assert len(set(chosen)) == len(chosen)


def test_plan_swap_realises_the_declared_token_share_and_keeps_the_rest():
    base = _base({"tulu": [200] * 300, "code": [400] * 100, "chat": [50] * 600})  # 130,000 tokens
    synth = [{"n_supervised": n, "balance_group": f"t{i % 9}"} for i, n in
             enumerate([1100, 1300, 1200, 900, 1000] * 40)]
    plan = plan_swap(base, synth, pct=7, seed=0, balance_key="balance_group")
    assert plan["budget"] == 130_000 and plan["target"] == 9100
    assert plan["removed_tokens"] >= 9100
    assert abs(plan["realised_pct"] - 7) <= 1, plan["realised_pct"]
    # the mixture stays the size of the base, in supervised tokens
    assert abs(plan["total_supervised_tokens"] - 130_000) <= 1300
    assert len(plan["keep"]) + sum(plan["removed_by_source"].values()) == len(base)
    # every source gave up rows
    assert set(plan["removed_by_source"]) == {"tulu", "code", "chat"}
    # 0%: nothing leaves, nothing enters
    zero = plan_swap(base, synth, pct=0, seed=0, balance_key="balance_group")
    assert zero["keep"] == list(range(len(base))) and zero["insert"] == []


def test_swap_from_takes_rows_only_from_the_named_sources():
    base = _base({"tulu": [200] * 300, "code": [400] * 100, "chat": [50] * 600})  # 130,000 tokens, chat holds 30,000
    synth = [{"n_supervised": n, "balance_group": f"t{i % 9}"} for i, n in enumerate([1100, 1300, 1200, 900, 1000] * 40)]
    plan = plan_swap(base, synth, pct=7, seed=0, balance_key="balance_group", swap_from=["chat"])
    # the share is still 7% of the WHOLE base, and only chat rows leave
    assert plan["target"] == 9100 and plan["removed_tokens"] >= 9100
    assert set(plan["removed_by_source"]) == {"chat"} and plan["swap_from"] == ["chat"]
    kept = {base[i]["source"] for i in plan["keep"]}
    assert sum(base[i]["source"] == "tulu" for i in plan["keep"]) == 300
    assert sum(base[i]["source"] == "code" for i in plan["keep"]) == 100 and "chat" in kept
    assert abs(plan["realised_pct"] - 7) <= 1, plan["realised_pct"]
    # nested across shares: the 5% arm's removals are the first part of the 7% arm's
    small = plan_swap(base, synth, pct=5, seed=0, balance_key="balance_group", swap_from=["chat"])
    assert set(plan["keep"]) < set(small["keep"])
    # a source leaves in the same order whether or not the others may leave too
    alone = removal_order(base, seed=0, sources=["chat"])
    assert alone == [i for i in removal_order(base, seed=0) if base[i]["source"] == "chat"]
    # without swap_from nothing changes: every source gives up rows
    assert plan_swap(base, synth, pct=7, seed=0, balance_key="balance_group")["swap_from"] is None


def test_swap_from_refuses_a_share_its_sources_cannot_cover_and_unknown_names():
    base = _base({"tulu": [200] * 300, "chat": [50] * 100})  # chat holds 5,000 of 65,000 tokens
    synth = [{"n_supervised": 1000, "balance_group": "t1"}] * 40
    with pytest.raises(AssertionError, match="fewer than"):
        plan_swap(base, synth, pct=10, seed=0, balance_key="balance_group", swap_from=["chat"])
    with pytest.raises(AssertionError, match="does not have"):
        plan_swap(base, synth, pct=1, seed=0, balance_key="balance_group", swap_from=["code"])


# --- the count follows the supervision mode (real tokenizer, skips when not cached) --------

MODEL = "Qwen/Qwen3.6-27B"


@pytest.mark.tokenizer
def test_supervised_tokens_follow_the_rows_supervise_mode():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:
        pytest.skip(f"{MODEL} tokenizer not in the local HF cache (tests are no-network)")
    from src.data.mixture.build_mixture import supervised_tokens
    from src.model_profile import model_profile

    profile = model_profile(MODEL)
    msgs = [{"role": "user", "content": "First question, please."},
            {"role": "assistant", "content": "A first answer that is several words long.",
             "reasoning_content": "thinking about the first one at some length here"},
            {"role": "user", "content": "And a second?"},
            {"role": "assistant", "content": "A second answer.",
             "reasoning_content": "brief thought"}]
    counts = {mode: supervised_tokens(tok, profile, {"messages": msgs, "supervise": mode}, 4096)
              for mode in ("full", "final", "cot", "response")}
    # Two user turns: the first exchange is history (rendered without its reasoning, and
    # given no loss), so "full" and "final" train the same single turn.
    assert counts["full"] == counts["final"] > 0, counts
    # A tool chain after ONE user message is all current: every step is generated, so
    # "full" trains each step and "final" only the last.
    call = {"type": "function", "function": {"name": "run", "arguments": {"code": "1+1"}}}
    tools = [{"type": "function", "function": {"name": "run", "parameters": {
        "type": "object", "properties": {"code": {"type": "string"}}}}}]
    chain = [{"role": "user", "content": "Work it out."},
             {"role": "assistant", "content": "", "reasoning_content": "try it", "tool_calls": [call]},
             {"role": "tool", "content": "2"},
             {"role": "assistant", "content": "It is 2.", "reasoning_content": "that settles it"}]
    step = {mode: supervised_tokens(tok, profile, {"messages": chain, "tools": tools, "supervise": mode}, 4096)
            for mode in ("full", "final")}
    assert step["full"] > step["final"] > 0, step
    assert counts["final"] == counts["cot"] + counts["response"], counts  # cot + answer partition the final turn
    assert counts["cot"] > 0 and counts["response"] > 0
    unlabelled = supervised_tokens(tok, profile, {"messages": msgs}, 4096)
    assert unlabelled == counts["full"]                          # no field means every turn
