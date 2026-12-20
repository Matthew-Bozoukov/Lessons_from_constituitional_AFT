# ABOUTME: The float32 attention option: sdpa computed in float32 inside a bf16 forward, output back in bf16.
# ABOUTME: Checks the function against a float32 reference and that the installer swaps and restores `sdpa`.
import dataclasses

import pytest
import torch
from omegaconf import OmegaConf
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from src.model_profile import model_profile
from src.train.launch import apply_attention_dtype_arg
from src.train.dynamic_batching import float32_attention_forward, use_float32_attention


class _Module(torch.nn.Module):
    is_causal = True
    training = False


def _qkv(dtype):
    torch.manual_seed(0)
    return [torch.randn(2, 4, 12, 16).to(dtype) for _ in range(3)]


def test_output_is_the_float32_result_in_the_query_dtype():
    q, k, v = _qkv(torch.bfloat16)
    mask = torch.zeros(2, 1, 12, 12, dtype=torch.bfloat16)
    mask[..., 6:] = torch.finfo(torch.bfloat16).min
    out, weights = float32_attention_forward(_Module(), q, k, v, mask, dropout=0.0, scaling=16 ** -0.5)
    reference, _ = sdpa_attention_forward(_Module(), q.float(), k.float(), v.float(), mask.float(), dropout=0.0, scaling=16 ** -0.5)
    assert out.dtype == torch.bfloat16 and weights is None
    assert torch.equal(out, reference.to(torch.bfloat16))


def test_boolean_and_absent_masks_pass_through():
    q, k, v = _qkv(torch.bfloat16)
    keep = torch.ones(2, 1, 12, 12, dtype=torch.bool).tril()
    with_mask, _ = float32_attention_forward(_Module(), q, k, v, keep)
    causal, _ = float32_attention_forward(_Module(), q, k, v, None)
    assert torch.equal(with_mask, causal)


def test_installer_swaps_sdpa_and_restores_it():
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    use_float32_attention()
    try:
        assert ALL_ATTENTION_FUNCTIONS["sdpa"] is float32_attention_forward
    finally:
        use_float32_attention(False)
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is original


def test_profile_field_is_off_by_default_and_stamped_when_set():
    profile = model_profile("gemma4")
    assert profile.attention_dtype == ""
    assert "attention_dtype" not in profile.to_dict()["train"]
    assert dataclasses.replace(profile, attention_dtype="float32").to_dict()["train"]["attention_dtype"] == "float32"


def test_launch_argument_sets_the_profile_and_demands_a_hand_written_name():
    profile = model_profile("gemma4")
    assert apply_attention_dtype_arg(OmegaConf.create({}), profile) is profile
    named = OmegaConf.create({"attention_dtype": "float32", "hf_repo": "2026-12-20-gemma4-0-plain-ablation-attention-float32"})
    assert apply_attention_dtype_arg(named, profile).attention_dtype == "float32"
    with pytest.raises(AssertionError, match="hf_repo"):
        apply_attention_dtype_arg(OmegaConf.create({"attention_dtype": "float32"}), profile)
    with pytest.raises(AssertionError, match="float32 or empty"):
        apply_attention_dtype_arg(OmegaConf.create({"attention_dtype": "float64", "hf_repo": "x"}), profile)
