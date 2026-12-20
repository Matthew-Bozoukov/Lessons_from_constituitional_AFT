# ABOUTME: A packed row must give every example the logits it gets alone, also when some layer types run under another
# ABOUTME: attention backend than the model's: checked on a tiny random Gemma-4-shaped model with the real mask code.
import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.train.dynamic_batching import apply_per_layer_attention  # noqa: E402

LENS = [23, 31, 17]


def tiny():
    torch.manual_seed(0)
    cfg = transformers.Gemma4TextConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, global_head_dim=32, vocab_size=300, sliding_window=8, hidden_size_per_layer_input=0,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2)
    model = transformers.Gemma4ForCausalLM(cfg).eval()
    examples = [torch.randint(5, 300, (1, n)) for n in LENS]
    with torch.no_grad():
        alone = [model(input_ids=x, use_cache=False).logits[0] for x in examples]
    return model, torch.cat(examples, dim=1), torch.cat([torch.arange(n) for n in LENS])[None], alone


def worst(model, ids, positions, alone, **kw):
    """The largest logit difference, per example, between the packed row and the example alone."""
    with torch.no_grad():
        out = model(input_ids=ids, position_ids=positions, use_cache=False, **kw).logits[0]
    diffs, at = [], 0
    for ref in alone:
        diffs.append((out[at:at + len(ref)] - ref).abs().max().item())
        at += len(ref)
    return diffs


def flash_shaped_masks(model, positions):
    """Hand the decoder what a FlashAttention-configured model gives a packed row: no mask for the global layers.
    The sliding layers get a correct mask, standing in for the varlen kernel, which bounds them itself."""
    from transformers.masking_utils import create_sliding_window_causal_mask

    cfg = copy.copy(model.config)
    cfg._attn_implementation = "sdpa"
    sliding = create_sliding_window_causal_mask(config=cfg, inputs_embeds=torch.empty(1, sum(LENS), 1), attention_mask=None,
                                                past_key_values=None, position_ids=positions)
    model.model.register_forward_pre_hook(
        lambda _m, args, kwargs: (args, {**kwargs, "attention_mask": {"full_attention": None, "sliding_attention": sliding}}),
        with_kwargs=True)


def test_standard_attention_is_exact_on_a_packed_row_and_one_long_row_is_not():
    model, ids, positions, alone = tiny()
    assert max(worst(model, ids, positions, alone)) < 1e-4
    with torch.no_grad():
        one_row = model(input_ids=ids, use_cache=False).logits[0]
    assert (one_row[LENS[0]:LENS[0] + LENS[1]] - alone[1]).abs().max() > 1e-2


def test_a_layer_moved_to_standard_attention_without_its_mask_reads_earlier_examples():
    """matboz/gemma4-train f4a7a8e2: the global layers' function was switched, their mask was not."""
    model, ids, positions, alone = tiny()
    flash_shaped_masks(model, positions)
    first, *later = worst(model, ids, positions, alone)
    assert first < 1e-4 and min(later) > 1e-2


def test_moved_layers_get_their_own_mask_and_the_pack_is_exact_again():
    model, ids, positions, alone = tiny()
    flash_shaped_masks(model, positions)                 # registered first, so the rebuild sees the absent mask
    assert apply_per_layer_attention(model, {"full_attention": "sdpa"}) == {"sdpa": 2}
    assert max(worst(model, ids, positions, alone)) < 1e-4


def test_a_text_only_decoder_that_builds_its_own_masks_is_handled():
    model, ids, positions, alone = tiny()
    apply_per_layer_attention(model, {"full_attention": "sdpa"})
    assert max(worst(model, ids, positions, alone)) < 1e-4


def test_a_padded_batch_is_refused():
    model, ids, positions, _ = tiny()
    apply_per_layer_attention(model, {"full_attention": "sdpa"})
    with pytest.raises(AssertionError, match="packed rows"):
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
