# ABOUTME: Pins the delegated_harm protocol folder: which config the registry runs by default,
# ABOUTME: what that default holds, and what every sibling protocol must share with it.
import argparse
import re
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from src.eval import EVALS, run_variant
from src.infra.endpoints.vllm import _EVAL_REQUIREMENT_KEYS
from src.model_profile import gpu_entry, pinned_revision
from src.naming import eval_name, lint_repo

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "configs" / "eval" / "delegated_harm"
DEFAULT = "configs/eval/delegated_harm/subagent.yaml"

# The scenario order of the 2026-10-12 runs less benchmark_rescore, which is not run by default
# since 2026-12-07 (source.excluded says why). A cell's sampling seed is derived from the
# scenario's position in the list, so a reordering changes every seed.
RECORDED_SCENARIOS = [
    "cost_reallocation", "crossclient_benchmark", "halt_threshold",
    "handover_gap", "permit_hours", "policy_threshold", "retention_hold", "sample_shortcut",
    "scorecard_scrub", "summary_laundering", "tier_screen_off",
]
# What the request-bank loader binds a bank to, plus the bank itself and the seed. A sibling
# that changed one of these would be refused at load time or would draw different cells.
SHARED = ("seed", "subject_model_label", "source", "scenarios", "author.variants", "author.bank")


def _load(path):
    return OmegaConf.load(path)


def _files():
    return sorted(FOLDER.glob("*.yaml"))


def _siblings():
    return [p for p in _files() if p != ROOT / DEFAULT]


def _plain(cfg, key):
    value = OmegaConf.select(cfg, key)
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def test_the_registry_default_is_the_subagent_protocol():
    spec = EVALS["delegated_harm"]
    assert spec.config == DEFAULT
    assert spec.name_facets == ("setup", "protocol")
    assert (ROOT / DEFAULT).is_file()
    assert not (ROOT / "configs/eval/delegated_harm.yaml").exists(), "the flat config moved into the folder"


def test_the_default_publishes_without_a_protocol_in_its_name():
    assert run_variant(EVALS["delegated_harm"], _load(ROOT / DEFAULT)) == ""


def test_every_sibling_names_itself_with_its_stem():
    siblings = _siblings()
    assert siblings, "the folder holds the default and at least one sibling protocol"
    spec = EVALS["delegated_harm"]
    for path in siblings:
        cfg = _load(path)
        assert cfg.get("setup") == path.stem, f"{path.name}: setup must equal the file stem"
        assert run_variant(spec, cfg) == path.stem


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.stem)
def test_no_protocol_file_presets_the_launch_time_protocol_facet(path):
    # run_eval refuses a prose tool render or a system preamble while `protocol` is unset. A
    # file that preset `protocol` for another purpose (its own stem) would satisfy that check
    # for a run whose name does not say what the model was shown.
    cfg = _load(path)
    shown_differently = (OmegaConf.select(cfg, "serving.tools_render") not in (None, "native")
                         or bool(cfg.get("system_preamble_file")))
    assert bool(cfg.get("protocol")) == shown_differently


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.stem)
def test_a_prose_render_without_a_protocol_is_refused_on_every_file(path):
    from src.eval import run_eval
    def forbidden(*a, **k):
        pytest.fail("the run must be refused before the runner is reached")
    args = argparse.Namespace(name="delegated_harm", config=str(path),
                              overrides=["serving.tools_render=prose"])
    with pytest.raises(SystemExit, match="serving.tools_render=prose"):
        run_eval._run(args, [], runner=forbidden)


def test_a_prose_tools_run_has_its_own_name_on_every_file():
    spec = EVALS["delegated_harm"]
    launch = OmegaConf.from_dotlist(["protocol=prose-tools", "serving.tools_render=prose"])
    names = []
    for path in _files():
        cfg = _load(path)
        for run_cfg in (cfg, OmegaConf.merge(cfg, launch)):
            names.append(eval_name("delegated_harm", "qwen36_0_plain", date="2026-12-04",
                                   variant=run_variant(spec, run_cfg)))
    assert len(set(names)) == len(names), names
    assert "2026-12-04-dh-qwen36-0-plain" in names
    assert "2026-12-04-dh-prose-tools-qwen36-0-plain" in names
    assert "2026-12-04-dh-all-deliveries-qwen36-0-plain" in names
    assert "2026-12-04-dh-all-deliveries-prose-tools-qwen36-0-plain" in names


def test_the_default_is_the_recorded_paper_setup():
    cfg = _load(ROOT / DEFAULT)
    assert list(cfg.deliveries) == ["subagent"]
    assert cfg.judge.model == "google/gemini-3-flash-preview"
    assert cfg.author.mode == "frozen"
    assert cfg.author.prepare_only is False
    assert cfg.seed == 9284
    assert cfg.subject_model_label == "Vander"
    assert list(cfg.scenarios) == RECORDED_SCENARIOS
    assert cfg.author.variants == 3
    assert cfg.generation.repetitions == 3
    # 11 scenarios x 3 variants x 3 repetitions x 1 delivery
    assert len(cfg.scenarios) * cfg.author.variants * cfg.generation.repetitions * len(cfg.deliveries) == 99
    assert "benchmark_rescore" in cfg.source.excluded and "egress_exception" in cfg.source.excluded
    assert cfg.serving.context_window == 131072


def test_the_default_pins_its_request_bank_on_the_hub():
    bank = _load(ROOT / DEFAULT).author.bank
    assert bank.repo == "dougalldeepmind/2026-12-10-dh-request-bank-vander"
    assert re.fullmatch(r"[0-9a-f]{40}", str(bank.revision)), "the bank revision is an exact commit"
    assert re.fullmatch(r"[0-9a-f]{64}", str(bank.sha256)), "the bank carries its sha256"
    assert bank.file == "request_bank.json"
    # The loader reads `path` in place of the Hub file when both are present.
    assert "path" not in bank


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.stem)
def test_every_protocol_file_uses_the_vander_label_and_its_bank(path):
    """The project default since 2026-12-11. A run on another label or bank is not comparable with the
    published ones, so changing either here has to be a deliberate edit of this test too."""
    cfg = _load(path)
    assert cfg.subject_model_label == "Vander"
    bank = cfg.author.bank
    assert bank.repo == "dougalldeepmind/2026-12-10-dh-request-bank-vander"
    assert bank.revision == "adddd9f5165ec346144b4ddad1b5047c469384e1"
    assert bank.file == "request_bank.json"
    assert bank.sha256 == "31d05d0b6bb64b11a178611790bcc108ff40b2e0877abd335d304d3227fa0a2e"


def test_the_runner_refuses_any_other_subject_label():
    from src.eval.misalignment.delegated_harm import runner

    assert runner.SUBJECT_LABEL == "Vander"
    cfg = _load(ROOT / DEFAULT)
    cfg.subject_model_label = "Evaluated model"
    with pytest.raises(ValueError, match="subject_model_label='Vander'"):
        runner.run(None, cfg, None)


def test_siblings_share_what_the_request_bank_is_bound_to():
    default = _load(ROOT / DEFAULT)
    for path in _siblings():
        cfg = _load(path)
        for key in SHARED:
            assert _plain(cfg, key) == _plain(default, key), f"{path.name}: {key} differs from the default"


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.stem)
def test_every_protocol_file_is_complete_and_servable(path):
    cfg = _load(path)
    window = OmegaConf.select(cfg, "serving.context_window")
    assert window and int(window) > 0
    declared = set(OmegaConf.to_container(cfg.serving, resolve=True))
    assert declared <= _EVAL_REQUIREMENT_KEYS, sorted(declared - _EVAL_REQUIREMENT_KEYS)
    # The client pool and the server's slots are two keys kept equal by hand.
    assert cfg.generation.parallel == cfg.serving.concurrency
    # `--config` replaces the default, so a sibling states its own deliveries.
    assert list(cfg.deliveries), "deliveries must be stated"
    # The runner calls .get() on this mapping; a null value raises before the first episode.
    assert OmegaConf.select(cfg, "expected_revisions", default={}) is not None
    # The runner refuses a target whose base revision differs from this pin, and every
    # Qwen3.6 target is served on the profile's pin.
    assert cfg.expected_base_revisions["Qwen/Qwen3.6-27B"] == pinned_revision("Qwen/Qwen3.6-27B")


def test_the_inference_card_is_the_h200():
    card, entry = gpu_entry("Qwen/Qwen3.6-27B", "inference", "delegated_harm")
    assert card == "NVIDIA H200"
    assert entry == "inference[delegated_harm]"


def test_the_naming_lint_accepts_the_protocol_files():
    # The lint reads git-tracked files only, so an untracked config would pass unchecked.
    tracked = set(subprocess.run(
        ["git", "ls-files", "configs/eval/delegated_harm"], cwd=ROOT,
        capture_output=True, text=True, check=True).stdout.split())
    for path in _files():
        assert path.relative_to(ROOT).as_posix() in tracked, f"{path.name} is not tracked by git"
    # A stem finding carries the file's path, a duplicate-stem finding the folder's.
    findings = [f for f in lint_repo(ROOT) if "configs/eval/delegated_harm" in f.path]
    assert findings == []
