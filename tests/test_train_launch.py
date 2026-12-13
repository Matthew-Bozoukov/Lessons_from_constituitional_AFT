# ABOUTME: The launch contract of `uv run train` (src/train/launch.py): a recipe carries no arm,
# ABOUTME: retired keys are refused with the fix, `model=` resolves, and W&B is checked before GPU spend.

from __future__ import annotations

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from src.train.launch import (
    LAUNCH_ARGS,
    adapter_card_fields,
    push_adapter,
    check_retired_keys,
    require_launch_args,
    resolve_model,
    resolve_thinking,
    wandb_preflight,
    write_back_pins,
)

RECIPE = "configs/train/sft.yaml"
LAUNCH = ["model=qwen36", "data_repo=o/2026-09-05-nosynth-mix"]


def test_the_recipe_carries_no_arm_identity_and_no_retired_key():
    cfg = OmegaConf.load(RECIPE)
    check_retired_keys(cfg)
    for k in LAUNCH_ARGS:
        assert k not in cfg, f"{k} is a launch argument, not a recipe field"
    assert "lora" in cfg and "train" in cfg
    for gone in ("dynamic_batching", "assistant_only_loss", "loss_type"):
        assert gone not in cfg.train, gone
    # the recipe's batching/loss knobs are declared at the 2026-09-21 defaults
    assert cfg.train.packing is True and cfg.train.loss_agg == "token_mean"


def test_every_train_config_is_a_recipe_and_reports_nowhere_by_default():
    """configs/train/ holds recipes (today: sft.yaml) plus the archive; a recipe carries no
    arm identity and no retired key, and W&B is a launch decision (`wandb=true`)."""
    recipes = sorted(Path("configs/train").glob("*.yaml"))
    assert recipes == [Path(RECIPE)]
    for path in recipes:
        c = OmegaConf.load(path)
        check_retired_keys(c)
        assert not any(k in c for k in LAUNCH_ARGS), path
    cfg = OmegaConf.load(RECIPE)
    assert cfg.wandb is False and "report_to" not in cfg.train
    cfg.merge_with_dotlist(["wandb=true"])
    assert cfg.wandb is True


def test_launch_args_are_required_and_the_error_names_them_all():
    cfg = OmegaConf.load(RECIPE)
    with pytest.raises(ValueError, match=r"model.*data_repo"):
        require_launch_args(cfg, RECIPE)
    cfg.merge_with_dotlist(LAUNCH)
    require_launch_args(cfg, RECIPE)


@pytest.mark.parametrize("key, value", [
    ("train.dynamic_batching", {}), ("train.assistant_only_loss", True),
    ("train.loss_type", "nll"), ("train.mask_empty_think", True), ("train.load_in_4bit", False),
    ("train.report_to", ["wandb"]),
    ("model_class", "image_text_to_text"), ("lora.target_modules", "q_proj"),
    ("data_path", "data/x.jsonl"),
])
def test_an_archived_per_arm_shape_is_refused_and_told_where_the_fact_went(key, value):
    cfg = OmegaConf.load(RECIPE)
    OmegaConf.update(cfg, key, value, merge=True)
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        check_retired_keys(cfg)


def test_the_archived_configs_really_do_carry_retired_keys():
    """The archive is the pre-recipe shape; if one of them passed unchanged, the refusal
    would be protecting nothing."""
    archived = sorted(Path("configs/train/archive").glob("*dynbatch*.yaml"))
    assert archived
    for path in archived:
        with pytest.raises(ValueError, match="no longer reads"):
            check_retired_keys(OmegaConf.load(path))


def test_model_resolves_from_a_key_an_id_a_path_or_a_stamp():
    profile, model_id = resolve_model(OmegaConf.create({"model": "qwen36"}))
    assert (profile.key, model_id) == ("qwen36", "Qwen/Qwen3.6-27B")
    _, model_id = resolve_model(OmegaConf.create({"model": "/root/qwen36"}))
    assert model_id == "/root/qwen36", "a path is loaded as typed, never rewritten to the id"
    # A stamped config carries the profile its run used, and that wins over the directory.
    stamp = profile.to_dict()
    stamp["train"] = {**stamp["train"], "lora_target_modules": "custom_regex$"}
    p2, _ = resolve_model(OmegaConf.create({"model": "Qwen/Qwen3.6-27B", "profile": stamp}))
    assert p2.lora_target_modules == "custom_regex$"
    with pytest.raises(AssertionError, match="different runs"):
        resolve_model(OmegaConf.create({"model": "Qwen/Qwen3-32B", "profile": profile.to_dict()}))
    with pytest.raises(ValueError, match="no verified thinking profile"):
        resolve_model(OmegaConf.create({"model": "qwen3"}))


def test_wandb_is_checked_before_any_gpu_spend():
    assert "no reporter" in wandb_preflight(False)
    assert "disabled" in wandb_preflight(True, {"WANDB_MODE": "disabled"})
    with pytest.raises(RuntimeError, match="WANDB_API_KEY"):
        wandb_preflight(True, {})
    env = {"WANDB_API_KEY": "k"}
    assert "project=lasr" in wandb_preflight(True, env) and env["WANDB_PROJECT"] == "lasr"
    env = {"WANDB_API_KEY": "k", "WANDB_PROJECT": "p", "WANDB_ENTITY": "e"}
    assert "project=p entity=e" in wandb_preflight(True, env)


def test_the_saved_config_is_a_complete_rerun():
    """What a run writes back is enough: the saved YAML passes every launch check and
    resolves to the same model, pins and profile with no command-line argument."""
    cfg = OmegaConf.load(RECIPE)
    cfg.merge_with_dotlist(LAUNCH)
    profile, model_id = resolve_model(cfg)
    write_back_pins(cfg, model_id=model_id, base_revision="abc123",
                    dataset_ref={"repo": "o/2026-09-05-nosynth-mix", "file": "mixture.jsonl",
                                 "revision": "def456"}, profile=profile)
    cfg.train.token_budget = 8000
    again = OmegaConf.create(OmegaConf.to_yaml(cfg, resolve=True))
    check_retired_keys(again)
    require_launch_args(again, "train_config.yaml")
    p2, mid = resolve_model(again)
    assert p2 == profile and mid == "Qwen/Qwen3.6-27B"
    assert (again.base_model_revision, again.data_file, again.data_revision,
            again.train.token_budget) == ("abc123", "mixture.jsonl", "def456", 8000)
    assert "thinking" not in again and again.profile.thinking is True, \
        "thinking rides in the stamped profile, never as a launch key"


def _meta(tmp_path):
    return {
        "organism": "2026-09-05-qwen36-0-nosynth", "thinking": True, "recipe": "train",
        "mix_subject": "nosynth", "base_model": "Qwen/Qwen3.6-27B",
        "base_model_revision": "abc123", "model_profile": {"key": "qwen36"},
        "dataset": {"repo": "o/2026-09-05-nosynth-mix", "file": "mixture.jsonl",
                    "revision": "def456"},
        "command": "uv run train --config configs/train/sft.yaml model=qwen36 ...",
        "git_sha": "4afbc134", "timestamp": "20260905_202126",
        "train_config": {"seed": 0, "lora": {"r": 64, "alpha": 128, "dropout": 0.05},
                         "train": {"epochs": 1, "lr": 1e-4, "batch_size": 1, "grad_accum": 16,
                                   "max_seq_len": 8192, "token_budget": 8000}},
    }


def test_the_adapter_card_comes_from_the_stamp_alone(tmp_path):
    from src.infra.huggingface import REQUIRED_FIELDS

    fields = adapter_card_fields(_meta(tmp_path))
    assert set(REQUIRED_FIELDS) <= set(fields) and all(fields[k] for k in REQUIRED_FIELDS)
    assert fields["date_generated"] == "20260905"       # the run's date, so the gate agrees
    assert "nosynth" in fields["experiment"] and "8000" in fields["generation_config"]


def test_push_adapter_publishes_under_the_stamped_name_qualified_with_the_org(tmp_path, monkeypatch):
    """The 2026-09-05 nosynth run lost its push to this: a bare name reached a gate that
    wanted org/name. The name is stamped, qualified here, and a re-push needs nothing else."""
    import src.train.launch as launch
    from src.infra.huggingface import hf_org

    seen = {}
    monkeypatch.setattr(launch, "push_run_dir",
                        lambda d, repo, fields, **kw: seen.update(repo=repo, kw=kw) or "url")
    (tmp_path / "training_meta.json").write_text(json.dumps(_meta(tmp_path)))
    assert push_adapter(tmp_path) == "url"
    assert seen["repo"] == f"{hf_org()}/2026-09-05-qwen36-0-nosynth"
    assert seen["kw"] == {"private": False, "repo_type": "model"}
    assert push_adapter(tmp_path, private=True) == "url"
    assert seen["kw"] == {"private": True, "repo_type": "model"}
    with pytest.raises(AssertionError, match="no `organism`"):
        push_adapter(tmp_path, {**_meta(tmp_path), "organism": ""})


def test_thinking_is_the_profiles_fact_and_a_stamped_value_may_only_agree():
    """Thinking mode left the launch line on 2026-09-06: it is the family's `thinking:`
    (on by default). An older train_config.yaml still carries `thinking:`; matching is
    tolerated, contradiction refused."""
    cfg = OmegaConf.load(RECIPE)
    cfg.merge_with_dotlist(LAUNCH)
    profile, _ = resolve_model(cfg)
    assert profile.thinking is True and profile.to_dict()["thinking"] is True
    assert resolve_thinking(cfg, profile) is True
    cfg.merge_with_dotlist(["thinking=true"])
    assert resolve_thinking(cfg, profile) is True
    cfg.merge_with_dotlist(["thinking=false"])
    with pytest.raises(ValueError, match="contradicts the 'qwen36' profile"):
        resolve_thinking(cfg, profile)
    from src.model_profile import ModelProfile
    nothink = ModelProfile.from_dict({"model": "x/y", "thinking": False}, key="y")
    assert nothink.thinking is False and ModelProfile.from_dict({"model": "x/y"}, key="y").thinking is True


# --- train.optimizer_steps: validated at launch, and a resume must match the plan ---------

def _recipe(*overrides: str):
    cfg = OmegaConf.load(RECIPE)
    cfg.merge_with_dotlist(list(overrides))
    return cfg


def test_optimizer_steps_is_off_in_the_recipe_and_validated_at_launch():
    from src.train.launch import check_optimizer_steps

    assert check_optimizer_steps(_recipe()) is None
    assert check_optimizer_steps(_recipe("train.optimizer_steps=138")) == 138
    for bad, message in (("train.optimizer_steps=0", ">= 1"),
                         ("train.optimizer_steps=-3", ">= 1"),
                         ("train.optimizer_steps=1.5", "whole number")):
        with pytest.raises(SystemExit, match=message):
            check_optimizer_steps(_recipe(bad))
    with pytest.raises(SystemExit, match="train.epochs=1"):
        check_optimizer_steps(_recipe("train.optimizer_steps=138", "train.epochs=2"))
    with pytest.raises(SystemExit, match="loss_agg=token_mean"):
        check_optimizer_steps(_recipe("train.optimizer_steps=138",
                                      "train.loss_agg=seq_mean_token_mean"))


def test_the_removed_supervised_token_step_is_refused_with_the_replacement():
    with pytest.raises(ValueError, match="train.optimizer_steps"):
        check_retired_keys(_recipe("train.step_supervised_tokens=36400"))


def test_a_resume_is_refused_when_the_checkpoint_was_planned_for_other_steps(tmp_path):
    from src.train.launch import check_resume_step_count

    ckpt = tmp_path / "checkpoint-100"
    ckpt.mkdir()
    (ckpt / "trainer_state.json").write_text(json.dumps({"max_steps": 158, "global_step": 100}))
    check_resume_step_count(ckpt, 158)
    with pytest.raises(SystemExit, match="planned for 158 optimizer steps.*planned for 138"):
        check_resume_step_count(ckpt, 138)


def test_train_method_defaults_to_lora_and_full_refuses_adapter_only_options():
    from src.model_profile import model_profile
    from src.train.launch import check_method

    small = model_profile("qwen354b")
    recipe = OmegaConf.load("configs/train/sft.yaml")
    assert check_method(recipe, small) == "lora"
    assert check_method(OmegaConf.create({"train": {}}), small) == "lora"   # pre-2026-12-13 stamps
    assert check_method(OmegaConf.merge(recipe, {"train": {"method": "full"}}), small) == "full"
    with pytest.raises(SystemExit, match="must be one of"):
        check_method(OmegaConf.create({"train": {"method": "qlora"}}), small)
    with pytest.raises(SystemExit, match="resume_adapter"):
        check_method(OmegaConf.create({"train": {"method": "full", "resume_adapter": "o/a"}}), small)
    import dataclasses
    with pytest.raises(SystemExit, match="4 bit"):
        check_method(OmegaConf.create({"train": {"method": "full"}}),
                     dataclasses.replace(small, load_in_4bit=True))


def test_a_full_fine_tune_trains_the_language_tower_and_not_the_vision_tower():
    from src.train.launch import trainable_in_full

    assert trainable_in_full("model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
    assert trainable_in_full("model.language_model.embed_tokens.weight")
    assert trainable_in_full("lm_head.weight")
    assert not trainable_in_full("model.visual.blocks.0.attn.qkv.weight")


def test_a_full_fine_tune_is_named_apart_from_its_lora_arm_and_its_card_says_so(tmp_path):
    from src.naming import model_name
    from src.train.launch import FULL_NAME_WORD

    lora = model_name("qwen354b", 0, "da-15-noagent", date="2026-12-13")
    full = model_name("qwen354b", 0, "da-15-noagent", date="2026-12-13", method=FULL_NAME_WORD)
    assert (lora, full) == ("2026-12-13-qwen354b-0-da-15-noagent",
                            "2026-12-13-qwen354b-0-da-15-noagent-fullft")
    meta = {**_meta(tmp_path), "method": "full", "trainable_parameters": 4205751296}
    fields = adapter_card_fields(meta)
    assert fields["experiment"].startswith("Full-parameter SFT model")
    config = json.loads(fields["generation_config"])
    assert "lora" not in config and config["full_finetune"]["trainable_parameters"] == 4205751296
    assert json.loads(adapter_card_fields(_meta(tmp_path))["generation_config"])["lora"]["r"] == 64
