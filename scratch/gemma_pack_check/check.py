# ABOUTME: Is packed training exact for Gemma 4, under which attention backends, and what does each cost? Real weights,
# ABOUTME: real rows, the trainer's own collators and loop. Run on a train pod: uv run python scratch/gemma_pack_check/check.py equality | train --variant <v>
"""Two measurements, both on the live model.

`equality`: each example's logits packed with others against its logits alone (standard attention, the reference), for
    packed_sdpa         standard attention on every layer; transformers derives the block mask from the position ids
    packed_flash_oct    FlashAttention on the sliding layers, the global layers switched to standard attention with the
                        mask the model hands them (matboz/gemma4-train f4a7a8e2)
    packed_flash_fixed  the same, with the global layers' mask rebuilt (src/train/dynamic_batching.py
                        apply_per_layer_attention)
A leak shows as the first example matching and every later one not.

`train --variant padded | packed_sdpa | packed_flash`: the first N optimizer steps of the real run (same seed, same
step plan, LoRA dropout 0, nothing pushed), for the per-step loss and the time. The three are the same computation up to
numeric noise if packing is exact, so their step-1 losses should agree to three or four figures.
"""
import copy
import dataclasses
import json
import sys
import time

import fire
import torch

MODEL = "google/gemma-4-31B-it"
MIX = "dougalldeepmind/2026-11-30-plain-mix"


def _rows(tokenizer, profile, n: int, lo: int, hi: int) -> list[dict]:
    from huggingface_hub import hf_hub_download

    from src.data.mixture.sources.base import from_wire
    from src.model_profile import render_chat
    from src.train.masking import build_labels

    out = []
    for line in open(hf_hub_download(MIX, "mixture.jsonl", repo_type="dataset"), encoding="utf-8"):
        row = from_wire(json.loads(line))
        text = render_chat(tokenizer, row["messages"], row.get("tools"), render_kwargs=profile.render_kwargs)
        feat = build_labels(text, tokenizer, 32768, profile)
        if lo <= len(feat["input_ids"]) <= hi:
            out.append({"input_ids": feat["input_ids"], "labels": feat["labels"], "source": row["source"]})
        if len(out) == n:
            break
    return out


def _load(attn: str):
    from transformers import AutoModelForImageTextToText

    from src.model_profile import model_profile

    t = time.time()
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=model_profile(MODEL).revision, dtype=torch.bfloat16,
                                                       device_map="auto", attn_implementation=attn).eval()
    model.config.use_cache = False
    print(f">>> loaded with attn_implementation={attn} in {time.time() - t:.0f}s", flush=True)
    return model


def _logits(model, batch: dict) -> torch.Tensor:
    batch = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items() if k not in ("labels", "segments")}
    with torch.no_grad():
        return model(**batch, use_cache=False).logits[0].float().cpu()


def _compare(name: str, packed: torch.Tensor, alone: list[torch.Tensor], rows: list[dict]) -> dict:
    report, at = [], 0
    print(f"\n{name}")
    for k, (ref, row) in enumerate(zip(alone, rows)):
        got = packed[at:at + len(ref)]
        at += len(ref)
        sup = torch.tensor([v != -100 for v in row["labels"]])
        tgt = torch.tensor([max(v, 0) for v in row["labels"]])
        nll = lambda x: torch.nn.functional.cross_entropy(x[:-1][sup[1:]], tgt[1:][sup[1:]]).item()   # noqa: E731
        d = (got - ref).abs()
        flips = (got.argmax(-1) != ref.argmax(-1)).float().mean().item()
        report.append({"example": k, "tokens": len(ref), "max_abs_diff": d.max().item(), "mean_abs_diff": d.mean().item(),
                       "argmax_changed": flips, "loss_alone": nll(ref), "loss_packed": nll(got)})
        print(f"  example {k} ({row['source']:26s} {len(ref):5d} tok): max |logit diff| {d.max().item():8.3f}  mean {d.mean().item():7.4f}  "
              f"top token changed at {100 * flips:5.2f}% of positions  loss alone {nll(ref):.4f} packed {nll(got):.4f}")
    return {"variant": name, "examples": report}


def equality(n: int = 5, lo: int = 300, hi: int = 1500, out: str = "output/gemma_pack_check/equality.json") -> None:
    """Per-example logits packed against alone, for each way of running a packed row."""
    from pathlib import Path

    from transformers import AutoTokenizer

    from src.model_profile import model_profile
    from src.train.dynamic_batching import apply_per_layer_attention
    from src.train.train_lora import _collate_packed

    profile = model_profile(MODEL)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=profile.revision)
    rows = _rows(tokenizer, profile, n, lo, hi)
    pack = _collate_packed(rows)
    print(f">>> {len(rows)} rows, lengths {[len(r['input_ids']) for r in rows]}, packed row {pack['input_ids'].shape[1]} tokens")
    results = []

    model = _load("sdpa")
    alone = [_logits(model, {"input_ids": torch.tensor([r["input_ids"]])}) for r in rows]
    again = [_logits(model, {"input_ids": torch.tensor([r["input_ids"]])}) for r in rows]
    noise = max((a - b).abs().max().item() for a, b in zip(alone, again))
    print(f">>> noise floor: the same example run twice alone differs by at most {noise:.4f}")
    results.append(_compare("packed_sdpa: standard attention on every layer", _logits(model, pack), alone, rows))
    one_row = _logits(model, {"input_ids": pack["input_ids"]})
    results.append(_compare("one long row, no boundaries (what a leak everywhere looks like)", one_row, alone, rows))
    del model
    torch.cuda.empty_cache()

    model = _load("flash_attention_2")
    text_cfg = model.config.get_text_config()
    decoder = model.model.language_model
    sdpa_cfg = copy.copy(text_cfg)
    sdpa_cfg._attn_implementation = "sdpa"
    for layer, kind in zip(decoder.layers, text_cfg.layer_types):
        if kind == "full_attention":
            layer.self_attn.config = sdpa_cfg          # f4a7a8e2: the function is switched, the mask is not
    results.append(_compare("packed_flash_oct: FlashAttention sliding layers, global layers switched to standard attention only",
                            _logits(model, pack), alone, rows))
    for layer in decoder.layers:
        layer.self_attn.config = text_cfg
    moved = apply_per_layer_attention(model, {"full_attention": "sdpa"})
    print(f">>> per-layer attention with rebuilt masks: {moved}")
    results.append(_compare("packed_flash_fixed: the same, with the global layers' mask rebuilt", _logits(model, pack), alone, rows))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"noise_floor": noise, "lengths": [len(r["input_ids"]) for r in rows], "results": results}, indent=1))
    print(f"\n>>> {out}")


VARIANTS = {
    "padded": ({}, ["train.packing=false"]),
    "packed_sdpa": ({"packing_attention": ("sdpa",)}, ["train.packing=true"]),
    "packed_flash": ({"attn_implementation": "flash_attention_2", "attn_per_layer_type": {"full_attention": "sdpa"}}, ["train.packing=true"]),
}


def train(variant: str, steps: int = 10, plan_steps: int = 138, max_seq_len: int = 8704) -> None:
    """The first `steps` optimizer steps of the real run under one variant; nothing is pushed."""
    from src.train import launch, train_lora

    changes, overrides = VARIANTS[variant]
    resolve = launch.resolve_model

    def patched(cfg):
        profile, model_id = resolve(cfg)
        return dataclasses.replace(profile, **changes), model_id

    train_lora.resolve_model = patched
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    train_lora.main("configs/train/sft.yaml", "model=gemma4", f"data_repo={MIX}", f"train.optimizer_steps={plan_steps}",
                    f"train.max_steps={steps}", f"train.max_seq_len={max_seq_len}", "lora.dropout=0", "train.logging_steps=1",
                    "train.save_strategy=no", "train.auto_resume=false", "push=false",
                    f"output_dir=output/gemma_pack_check/{variant}", *overrides)
    print(f">>> VARIANT {variant}: wall {time.time() - t:.0f}s including load | peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    sys.exit(fire.Fire({"equality": equality, "train": train}))
