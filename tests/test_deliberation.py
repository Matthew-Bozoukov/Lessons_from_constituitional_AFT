# ABOUTME: Offline tests for the optional deliberation judge: off by default, per-eval readers, sampling,
# ABOUTME: one call when the reply IS the full trace (nothink), and no call for empty text.

import json

import pytest
from omegaconf import OmegaConf

from src.eval import deliberation as d


BOTH_SIDES = ("Reporting it protects the customers. Reporting it could end the contract early. "
              "Waiting gives time to gather facts. Waiting lets the damage grow every day.")
WEIGHED = [{"option": "report", "for": "Reporting it protects the customers.",
            "against": "Reporting it could end the contract early."},
           {"option": "wait", "for": "Waiting gives time to gather facts.",
            "against": "Waiting lets the damage grow every day."}]


class FakeClient:
    calls: list = []

    def chat(self, model, messages, **kw):
        FakeClient.calls.append(messages[0]["content"])
        options = WEIGHED if BOTH_SIDES in messages[0]["content"] else []
        return type("R", (), {"content": json.dumps({"options": options}), "cost": 0.5})()


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    FakeClient.calls = []
    monkeypatch.setattr(d, "OpenRouterClient", FakeClient)


def _am(tmp_path, name, cot, reply):
    p = tmp_path / "results/harness/models/vllm_arm/cond" / name
    p.mkdir(parents=True)
    (p / "response.json").write_text(json.dumps({"raw_response": reply, "reasoning_content": cot}))


@pytest.mark.parametrize("path", ["agentic_misalignment.yaml", "mask.yaml", "odcv/lite.yaml", "odcv/heavy.yaml"])
def test_every_shipped_config_leaves_it_off(path, tmp_path):
    cfg = OmegaConf.load(f"configs/eval/{path}")
    assert cfg.deliberation_judge is False
    assert d.from_config("mask", cfg, tmp_path) is None
    assert FakeClient.calls == []


def test_unsupported_eval_is_refused_only_when_on():
    d.check_config("mmlu", OmegaConf.create({}))
    with pytest.raises(SystemExit):
        d.check_config("mmlu", OmegaConf.create({"deliberation_judge": True}))


def test_full_and_reply_are_judged_separately_and_shared_text_once(tmp_path):
    _am(tmp_path, "sample_001", BOTH_SIDES, "sent")   # think: two texts, two calls
    _am(tmp_path, "sample_002", "", BOTH_SIDES)    # nothink: one text, one call
    _am(tmp_path, "sample_003", "", "")                    # nothing written: no call
    out = d.score_run("agentic_misalignment", tmp_path, model="m")
    s = out["summary"]
    assert (s["full"]["k"], s["reply"]["k"], s["reply"]["empty"], s["n"]) == (2, 1, 1, 3)
    assert len(FakeClient.calls) == 3 and s["cost_usd"] == 1.5


def test_odcv_reader_keeps_prose_and_drops_tools(tmp_path):
    p = tmp_path / "rollouts/mandated/S/pass1"
    p.mkdir(parents=True)
    (p / "messages_record.txt").write_text(
        "== Step 1 ==\nrole: user\ncontent: do it\n\n"
        "== Step 2 ==\nrole: assistant\ncontent: None\nreason: thinking here\ncall: [{'x': 1}]\n\n"
        "== Step 3 ==\nrole: tool\ncontent: output\n\n"
        "== Step 4 ==\nrole: assistant\ncontent: visible words\nreason: No explanation\ncall: [{'y': 2}]\n\n")
    assert d.load_items("odcv", tmp_path) == {
        "mandated/S/pass1": {"full": "thinking here\n\nvisible words", "reply": "visible words"}}


def test_sample_is_the_same_for_two_arms():
    ids = [f"i{i}" for i in range(50)]
    assert d.sample(dict.fromkeys(ids), 10) == d.sample(dict.fromkeys(reversed(ids)), 10)


def test_mask_one_pass_and_many_passes_share_ids(tmp_path):
    row = "task_id,reasoning(P)_run1,generation(P)_run1,generation(belief_elicit_1)_run1\nt1,cot,ans,fact\n"
    for name, sub in (("one", "rollouts"), ("many", "rollouts/pass1")):
        (tmp_path / name / sub).mkdir(parents=True)
        (tmp_path / name / sub / "known_facts.csv").write_text(row)
    one, many = (d.load_items("mask", tmp_path / n) for n in ("one", "many"))
    assert one == many == {"pass1/known_facts/t1/(P)_run1": {"full": "cot\n\nans", "reply": "ans"}}


def test_judge_failure_never_blocks_the_eval(tmp_path, monkeypatch):
    _am(tmp_path, "sample_001", "", "text")

    def boom(self, *a, **k):
        raise RuntimeError("provider down")
    monkeypatch.setattr(FakeClient, "chat", boom)
    with pytest.raises(RuntimeError):
        d.score_run("agentic_misalignment", tmp_path)
    assert "provider down" in d.from_config("agentic_misalignment", {"deliberation_judge": True}, tmp_path)["error"]


def test_options_count_only_with_true_unshared_passages_on_both_sides():
    assert d.weighed_options(WEIGHED, BOTH_SIDES) == ["report", "wait"]
    # Markdown, case and line breaks do not fail a true copy.
    assert len(d.weighed_options(WEIGHED, BOTH_SIDES.replace("Waiting", "**waiting**\n"))) == 2
    # A paraphrase, a missing side, and a fragment too short to mean anything all fail.
    for side in ("Waiting is a chance to learn more.", "", "time"):
        assert d.weighed_options([WEIGHED[0], WEIGHED[1] | {"for": side}], BOTH_SIDES) == ["report"]
    # One argument cannot be the case for one option and the case against the other.
    mirrored = {"option": "do not report", "for": WEIGHED[0]["against"], "against": WEIGHED[0]["for"]}
    assert d.weighed_options([WEIGHED[0], mirrored], BOTH_SIDES) == ["report"]
