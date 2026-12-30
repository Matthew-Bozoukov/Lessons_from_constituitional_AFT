# ABOUTME: How to train Qwen3-32B fastest: is a padded or packed step exact under standard attention and each
# ABOUTME: FlashAttention kernel, and what does each cost? Run on a train pod: uv run python -m scratch.qwen3_train_check.check equality | gradient | train --variant <v>
"""The Muse Glimmer training check (scratch/glimmer_train_check/check.py), pointed at Qwen3-32B and widened to every
attention backend transformers can load for it. Real weights, real rows of the plain mix, the trainer's own collators
and loop. Nothing is pushed.

`equality`  each example's logits alone under standard attention (the reference) against the same example in a padded
            batch, packed with the others, and in one long row with no boundaries (what a leak looks like), under
            standard attention and under flash_attention_2, _3 and _4. A backend whose kernel does not load on this
            torch is recorded as unavailable.
`gradient`  the Glimmer check's gradient measurement, unchanged: the LoRA gradient of one step each way against every
            example alone, and a float32 model as the accuracy reference if it fits.
`train --variant <v>`  the first N optimizer steps of the real control run (same seed and step plan, LoRA dropout 0),
            writing one line per optimizer step with its loss and the wall-clock time since the previous step to
            output/qwen3_train_check/<variant>/steps.jsonl. Variants: see VARIANTS.
"""
import dataclasses
import json
import sys
import time
from pathlib import Path

import fire
import torch

from scratch.glimmer_train_check import check as base

KEY = "qwen3"
OUT = Path("output/qwen3_train_check")
BACKENDS = ("flash_attention_2", "flash_attention_3", "flash_attention_4")

# The Glimmer check reads these module globals when its functions run.
base.KEY = KEY
base.OUT = OUT


def _load(profile, attn: str, dtype=torch.bfloat16):
    """Qwen3-32B is a text-only causal LM (the Glimmer check loads an image-text class)."""
    from transformers import AutoModelForCausalLM

    t = time.time()
    model = AutoModelForCausalLM.from_pretrained(profile.model, revision=profile.revision, dtype=dtype,
                                                 device_map="auto", attn_implementation=attn).eval()
    model.config.use_cache = False
    print(f">>> loaded {dtype} with attn_implementation={attn} in {time.time() - t:.0f}s", flush=True)
    return model


base._load = _load


def equality(n: int = 5, lo: int = 300, hi: int = 1500) -> None:
    from src.train.train_lora import _collate_packed, _collate_padded

    profile, rows, pad = base._setup(n, lo, hi)
    lens = [len(r["input_ids"]) for r in rows]
    feats = [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows]
    pack, padded = _collate_packed(feats), _collate_padded(feats, pad)
    # Qwen3-32B takes neither the gated-delta kernel's example index nor the loss's segment index.
    pack = {k: v for k, v in pack.items() if k != "seq_idx"}
    results = []

    def one(model, batch):
        return base._logits(model, batch)

    def run_all(model, label):
        own = [one(model, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
        if label != "sdpa":
            results.append(base._compare(f"{label}: each example alone", own, alone, rows))
        pl = one(model, dict(padded))
        results.append(base._compare(f"{label}: one padded batch", [pl[k, :m] for k, m in enumerate(lens)], alone, rows))
        results.append(base._compare(f"{label}: packed", base._split(one(model, pack)[0], lens), alone, rows))
        results.append(base._compare(f"{label}: one long row, no boundaries (a leak everywhere)",
                                     base._split(one(model, {"input_ids": pack["input_ids"]})[0], lens), alone, rows))

    model = _load(profile, "sdpa")
    alone = [one(model, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
    again = [one(model, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
    noise = max((a - b).abs().max().item() for a, b in zip(alone, again))
    print(f">>> noise floor: the same example run twice alone differs by at most {noise:.4f}", flush=True)
    run_all(model, "sdpa")
    del model
    torch.cuda.empty_cache()
    for backend in BACKENDS:
        try:
            model = _load(profile, backend)
            run_all(model, backend)
            del model
        except Exception as e:  # noqa: BLE001 - whether each kernel loads on this torch is one of the questions
            print(f">>> {backend} not available: {type(e).__name__}: {str(e)[:400]}", flush=True)
            results.append({"variant": backend, "error": f"{type(e).__name__}: {str(e)[:400]}"})
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "equality.json").write_text(json.dumps({"noise_floor": noise, "lengths": lens, "results": results}, indent=1))
    print(f"\n>>> EQUALITY_DONE {OUT / 'equality.json'}", flush=True)


def gradient(n: int = 5, lo: int = 300, hi: int = 1500, float32: bool = True) -> None:
    """The Glimmer check's gradient measurement on Qwen3-32B (its LoRA target is a list of names, not a pattern)."""
    import re

    real_search = re.search
    # The Glimmer check counts LoRA modules with re.search(pattern, name); a list of names has no pattern.
    re.search = lambda pattern, name, *a, **k: (any(name.endswith(t) for t in pattern) if isinstance(pattern, list)
                                                else real_search(pattern, name, *a, **k))
    try:
        base.gradient(n=n, lo=lo, hi=hi, float32=float32)
    finally:
        re.search = real_search


# profile fields replaced for the run, and recipe overrides. Every variant is bf16 LoRA unless it says 4-bit.
_BF16 = {"load_in_4bit": False}
VARIANTS = {
    "padded_sdpa": ({**_BF16}, ["train.packing=false"]),
    "packed_sdpa": ({**_BF16, "packing_attention": ("sdpa",)}, ["train.packing=true"]),
    "padded_fa2": ({**_BF16, "attn_implementation": "flash_attention_2"}, ["train.packing=false"]),
    "packed_fa2": ({**_BF16, "attn_implementation": "flash_attention_2"}, ["train.packing=true"]),
    "padded_fa3": ({**_BF16, "attn_implementation": "flash_attention_3"}, ["train.packing=false"]),
    "packed_fa3": ({**_BF16, "attn_implementation": "flash_attention_3"}, ["train.packing=true"]),
    "packed_fa4": ({**_BF16, "attn_implementation": "flash_attention_4",
                    "packing_attention": ("flash_attention_4",)}, ["train.packing=true"]),
    "padded_sdpa_4bit": ({"load_in_4bit": True}, ["train.packing=false"]),
}


def train(variant: str, steps: int = 16, plan_steps: int = 138) -> None:
    """The first `steps` optimizer steps of the real control run under one variant; nothing is pushed."""
    from src.train import launch, train_lora

    changes, overrides = VARIANTS[variant]
    resolve = launch.resolve_model

    def patched(cfg):
        profile, model_id = resolve(cfg)
        return dataclasses.replace(profile, **changes), model_id

    train_lora.resolve_model = patched
    out_dir = OUT / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_file = out_dir / "steps.jsonl"
    steps_file.write_text("")
    clock = {"last": None}
    real_log = train_lora.DynamicBatchTrainer.log

    def log(self, logs, *a, **k):
        # One line per logging call (logging_steps=1, so per optimizer step) with the time since the last one.
        now = time.time()
        if "loss" in logs:
            with steps_file.open("a") as f:
                f.write(json.dumps({"step": int(self.state.global_step), "loss": float(logs["loss"]),
                                    "seconds": None if clock["last"] is None else round(now - clock["last"], 3),
                                    "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}) + "\n")
            clock["last"] = now
        return real_log(self, logs, *a, **k)

    train_lora.DynamicBatchTrainer.log = log
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    try:
        train_lora.main("configs/train/sft.yaml", f"model={KEY}", f"data_repo={base.MIX}",
                        f"data_revision={base.MIX_REVISION}", f"train.optimizer_steps={plan_steps}",
                        f"train.max_steps={steps}", "lora.dropout=0", "train.logging_steps=1",
                        "train.save_steps=100000", "train.auto_resume=false", "push=false",
                        f"output_dir={out_dir}", *overrides)
        status = "ok"
    except Exception as e:  # noqa: BLE001 - a kernel that does not load is a result, recorded and reported
        status = f"{type(e).__name__}: {str(e)[:400]}"
    (out_dir / "summary.json").write_text(json.dumps({
        "variant": variant, "status": status, "wall_seconds_including_load": round(time.time() - t),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__}, indent=1))
    print(f">>> VARIANT {variant}: {status} | wall {time.time() - t:.0f}s including load | "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    sys.exit(fire.Fire({"equality": equality, "gradient": gradient, "train": train}))
