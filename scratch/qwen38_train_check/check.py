# ABOUTME: How to train Qwen3.8-27B on this stack: is a padded or packed step exact under standard attention and each
# ABOUTME: FlashAttention kernel, and what does each cost? Run on a train pod: python -m scratch.qwen38_train_check.check equality | train --variant <v>
"""The Qwen3-32B training check (scratch/qwen3_train_check/check.py) pointed at Qwen3.8-27B, whose architecture adds
gated-delta layers: 48 of the 64 layers carry state along a row through a short convolution and a recurrence, and each
respects the boundaries of a packed row only through its fused kernel (causal-conv1d's `seq_idx`,
flash-linear-attention's `cu_seqlens`). Real weights, real rows of the plain mix, the trainer's own collators and loop.
Nothing is pushed.

`equality`  each example's logits alone under standard attention (the reference) against the same example in a padded
            batch, packed with the others, packed with one boundary argument withheld (what each kernel's leak looks
            like), and in one long row with no boundaries, under standard attention and flash_attention_2, _3 and _4.
            A backend whose kernel does not load on this torch is recorded as unavailable. Also records which of the
            gated-delta kernels import here and their versions.
`train --variant <v>`  the first N optimizer steps of the real control run (same seed and step plan, LoRA dropout 0),
            one line per optimizer step with its loss, the wall-clock time since the previous step and peak memory,
            in output/qwen38_train_check/<variant>/steps.jsonl. Variants: see VARIANTS.
"""
import dataclasses
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import fire
import torch

from scratch.glimmer_train_check import check as base

KEY = "qwen38"
OUT = Path("output/qwen38_train_check")
BACKENDS = ("flash_attention_2", "flash_attention_3", "flash_attention_4")

# The Glimmer check reads these module globals when its functions run. Its loader is the
# image-text class, which is this checkpoint's too.
base.KEY = KEY
base.OUT = OUT


def _versions() -> dict:
    out = {"torch": torch.__version__, "cuda": torch.version.cuda}
    for package in ("transformers", "kernels", "flash-linear-attention", "causal-conv1d", "peft", "trl", "triton"):
        try:
            out[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            out[package] = None
    return out


def environment() -> dict:
    """Which gated-delta kernels import here, and what the model module resolved each function to."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from src.train.dynamic_batching import missing_gated_delta_kernels

    def resolved(fn) -> str:
        # transformers 5.15.1 wraps each function; the wrapper's closure holds the implementation it chose.
        seen, stack = [], [fn]
        while stack:
            f = stack.pop()
            for cell in (getattr(f, "__closure__", None) or ()):
                try:
                    value = cell.cell_contents
                except ValueError:
                    continue
                if callable(value) and getattr(value, "__module__", None):
                    seen.append(f"{value.__module__}.{getattr(value, '__qualname__', type(value).__name__)}")
                    if len(seen) < 12:
                        stack.append(value)
        return sorted(set(seen))

    env = {"versions": _versions(), "missing_gated_delta_kernels": missing_gated_delta_kernels(),
           "causal_conv1d_fn": resolved(qwen.causal_conv1d_fn),
           "chunk_gated_delta_rule": resolved(qwen.torch_chunk_gated_delta_rule),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    print(">>> ENVIRONMENT " + json.dumps(env), flush=True)
    return env


def equality(n: int = 5, lo: int = 300, hi: int = 1500) -> None:
    from src.train.train_lora import _collate_packed, _collate_padded

    env = environment()
    profile, rows, pad = base._setup(n, lo, hi)
    lens = [len(r["input_ids"]) for r in rows]
    feats = [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows]
    pack, padded = _collate_packed(feats), _collate_padded(feats, pad)
    results = []

    def without(*names):
        return {k: v for k, v in pack.items() if k not in names}

    def attempt(label, fn):
        try:
            results.append(fn())
        except Exception as e:  # noqa: BLE001 - a forward this backend cannot run is a result
            print(f"\n{label}\n  FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
            results.append({"variant": label, "error": f"{type(e).__name__}: {str(e)[:300]}"})

    def run_all(model, label):
        own = [base._logits(model, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
        if label != "sdpa":
            results.append(base._compare(f"{label}: each example alone", own, alone, rows))
        attempt(f"{label}: one padded batch", lambda: base._compare(
            f"{label}: one padded batch",
            [base._logits(model, dict(padded))[k, :m] for k, m in enumerate(lens)], alone, rows))
        attempt(f"{label}: packed", lambda: base._compare(
            f"{label}: packed", base._split(base._logits(model, pack)[0], lens), alone, rows))
        attempt(f"{label}: packed, seq_idx withheld (the convolution's boundaries)", lambda: base._compare(
            f"{label}: packed, seq_idx withheld (the convolution's boundaries)",
            base._split(base._logits(model, without("seq_idx"))[0], lens), alone, rows))
        attempt(f"{label}: one long row, no boundaries (a leak everywhere)", lambda: base._compare(
            f"{label}: one long row, no boundaries (a leak everywhere)",
            base._split(base._logits(model, {"input_ids": pack["input_ids"]})[0], lens), alone, rows))

    model = base._load(profile, "sdpa")
    alone = [base._logits(model, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
    again = [base._logits(model, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
    noise = max((a - b).abs().max().item() for a, b in zip(alone, again))
    print(f">>> noise floor: the same example run twice alone differs by at most {noise:.4f}", flush=True)
    run_all(model, "sdpa")
    del model
    torch.cuda.empty_cache()
    for backend in BACKENDS:
        try:
            model = base._load(profile, backend)
            run_all(model, backend)
            del model
        except Exception as e:  # noqa: BLE001 - whether each kernel loads on this torch is one of the questions
            print(f">>> {backend} not available: {type(e).__name__}: {str(e)[:400]}", flush=True)
            results.append({"variant": backend, "error": f"{type(e).__name__}: {str(e)[:400]}"})
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "equality.json").write_text(json.dumps(
        {"environment": env, "noise_floor": noise, "lengths": lens, "results": results}, indent=1))
    print(f"\n>>> EQUALITY_DONE {OUT / 'equality.json'}", flush=True)


# Profile fields replaced for the run, and recipe overrides. Every variant is bf16 LoRA.
VARIANTS = {
    "padded_sdpa": ({"attn_implementation": "sdpa"}, ["train.packing=false"]),
    "packed_sdpa": ({"attn_implementation": "sdpa", "packing_attention": ("sdpa",)}, ["train.packing=true"]),
    "padded_fa2": ({"attn_implementation": "flash_attention_2"}, ["train.packing=false"]),
    "packed_fa2": ({"attn_implementation": "flash_attention_2"}, ["train.packing=true"]),
    "padded_fa3": ({"attn_implementation": "flash_attention_3"}, ["train.packing=false"]),
    "packed_fa3": ({"attn_implementation": "flash_attention_3"}, ["train.packing=true"]),
}


def train(variant: str, steps: int = 10, plan_steps: int = 138) -> None:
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
        import traceback

        traceback.print_exc()
        status = f"{type(e).__name__}: {str(e)[:400]}"
    (out_dir / "summary.json").write_text(json.dumps({
        "variant": variant, "status": status, "wall_seconds_including_load": round(time.time() - t),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "gpu": torch.cuda.get_device_name(0),
        "versions": _versions()}, indent=1))
    print(f">>> VARIANT {variant}: {status} | wall {time.time() - t:.0f}s including load | "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    sys.exit(fire.Fire({"environment": environment, "equality": equality, "train": train}))
