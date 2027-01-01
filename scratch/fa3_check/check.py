# ABOUTME: Does FlashAttention 3 load, stay exact (padded and packed) and speed up training for Muse Glimmer 30B and Gemma 4?
# ABOUTME: Run on a train pod: .venv/bin/python -m scratch.fa3_check.check equality --model <glimmer|gemma4> | train --model <key> --variant <v>
"""The Qwen3-32B / Qwen3.8-27B training check (scratch/qwen38_train_check/check.py) pointed at the two models that still
train padded under standard attention. Real weights, real rows of the plain mix @ 8684b4e8, the trainer's own
collators and loop, each model's own profile except the attention backend and packing. Nothing is pushed.

`equality --model <key>`  each example's logits alone under standard attention (the reference) against the same
            example alone, in a padded batch, packed, and in one long row with no boundaries (what a leak looks like),
            under standard attention, flash_attention_3, and (Gemma 4) flash_attention_3 with the global layers moved
            to standard attention through the profile's `attn_per_layer_type` mechanism
            (src/train/dynamic_batching.py apply_per_layer_attention; packed rows only, so no padded batch there).
            A backend or layout that fails is recorded with its exception.
`train --model <key> --variant <v>`  the first N optimizer steps of the real control run (seed 0, the 138-step plan,
            LoRA dropout 0), one line per optimizer step in output/fa3_check/<key>/<variant>/steps.jsonl.
"""
import dataclasses
import importlib.metadata
import json
import sys
import time
import traceback
from pathlib import Path

import fire
import torch

from scratch.glimmer_train_check import check as base

OUT_ROOT = Path("output/fa3_check")
PER_LAYER = {"full_attention": "sdpa"}


def _versions() -> dict:
    out = {"torch": torch.__version__, "cuda": torch.version.cuda}
    for package in ("transformers", "kernels", "flash-attn", "flash_attn_3", "peft", "trl", "triton"):
        try:
            out[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            out[package] = None
    return out


def _point_at(model: str) -> Path:
    assert model in ("glimmer", "gemma4"), model
    base.KEY = model          # the Glimmer check's helpers read these module globals when they run
    base.OUT = OUT_ROOT / model
    return base.OUT


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e)[:600]}"


def equality(model: str, n: int = 5, lo: int = 300, hi: int = 1500) -> None:
    from src.train.dynamic_batching import apply_per_layer_attention
    from src.train.train_lora import _collate_packed, _collate_padded

    out = _point_at(model)
    env = {"versions": _versions(), "gpu": torch.cuda.get_device_name(0)}
    print(">>> ENVIRONMENT " + json.dumps(env), flush=True)
    profile, rows, pad = base._setup(n, lo, hi)
    lens = [len(r["input_ids"]) for r in rows]
    feats = [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows]
    pack, padded = _collate_packed(feats), _collate_padded(feats, pad)
    results = []

    def attempt(label, fn):
        try:
            results.append(base._compare(label, fn(), alone, rows))
        except Exception as e:  # noqa: BLE001 - a forward this backend cannot run is a result
            traceback.print_exc()
            print(f"\n{label}\n  FAILED: {_err(e)}", flush=True)
            results.append({"variant": label, "error": _err(e)})

    def run_all(m, label, padded_ok=True):
        if label != "sdpa":
            attempt(f"{label}: each example alone",
                    lambda: [base._logits(m, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows])
        if padded_ok:
            attempt(f"{label}: one padded batch",
                    lambda: [base._logits(m, dict(padded))[k, :n_] for k, n_ in enumerate(lens)])
        attempt(f"{label}: packed", lambda: base._split(base._logits(m, pack)[0], lens))
        attempt(f"{label}: one long row, no boundaries (a leak everywhere)",
                lambda: base._split(base._logits(m, {"input_ids": pack["input_ids"]})[0], lens))

    m = base._load(profile, "sdpa")
    alone = [base._logits(m, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
    again = [base._logits(m, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
    noise = max((a - b).abs().max().item() for a, b in zip(alone, again))
    print(f">>> noise floor: the same example run twice alone differs by at most {noise:.4f}", flush=True)
    run_all(m, "sdpa")
    del m
    torch.cuda.empty_cache()

    layouts = [("flash_attention_3", None)]
    if model == "gemma4":
        layouts.append(("flash_attention_3 + global layers on sdpa", PER_LAYER))
    for label, per_layer in layouts:
        try:
            m = base._load(profile, "flash_attention_3")
            if per_layer:
                moved = apply_per_layer_attention(m, dict(per_layer))
                print(f">>> per-layer attention: {moved}", flush=True)
            run_all(m, label, padded_ok=per_layer is None)
            del m
        except Exception as e:  # noqa: BLE001 - whether the kernel loads is one of the questions
            traceback.print_exc()
            print(f">>> {label} not available: {_err(e)}", flush=True)
            results.append({"variant": label, "error": _err(e)})
        torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    (out / "equality.json").write_text(json.dumps(
        {"environment": env, "noise_floor": noise, "lengths": lens, "results": results}, indent=1))
    print(f"\n>>> EQUALITY_DONE {out / 'equality.json'}", flush=True)


# Profile fields replaced for the run, and recipe overrides. Every variant is bf16 LoRA on the profile's recipe.
VARIANTS = {
    "padded_sdpa": ({"attn_implementation": "sdpa"}, ["train.packing=false"]),
    "padded_fa3": ({"attn_implementation": "flash_attention_3"}, ["train.packing=false"]),
    "packed_fa3": ({"attn_implementation": "flash_attention_3"}, ["train.packing=true"]),
    # Gemma 4: FlashAttention 3 on the 50 sliding layers, the 10 global (head size 512) on standard attention.
    "packed_fa3_perlayer": ({"attn_implementation": "flash_attention_3", "attn_per_layer_type": PER_LAYER},
                            ["train.packing=true"]),
}


def train(model: str, variant: str, steps: int = 10, plan_steps: int = 138) -> None:
    """The first `steps` optimizer steps of the real control run under one variant; nothing is pushed."""
    from src.train import launch, train_lora

    out = _point_at(model)
    changes, overrides = VARIANTS[variant]
    resolve = launch.resolve_model

    def patched(cfg):
        profile, model_id = resolve(cfg)
        return dataclasses.replace(profile, **changes), model_id

    train_lora.resolve_model = patched
    out_dir = out / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_file = out_dir / "steps.jsonl"
    steps_file.write_text("")
    clock = {"last": None}
    real_log = train_lora.DynamicBatchTrainer.log

    def log(self, logs, *a, **k):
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
        train_lora.main("configs/train/sft.yaml", f"model={model}", f"data_repo={base.MIX}",
                        f"data_revision={base.MIX_REVISION}", f"train.optimizer_steps={plan_steps}",
                        f"train.max_steps={steps}", "lora.dropout=0", "train.logging_steps=1",
                        "train.save_steps=100000", "train.auto_resume=false", "push=false",
                        f"output_dir={out_dir}", *overrides)
        status = "ok"
    except Exception as e:  # noqa: BLE001 - a kernel that does not load is a result, recorded and reported
        traceback.print_exc()
        status = _err(e)
    (out_dir / "summary.json").write_text(json.dumps({
        "model": model, "variant": variant, "status": status, "wall_seconds_including_load": round(time.time() - t),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "gpu": torch.cuda.get_device_name(0),
        "versions": _versions()}, indent=1))
    print(f">>> VARIANT {model} {variant}: {status[:300]} | wall {time.time() - t:.0f}s including load | "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    sys.exit(fire.Fire({"equality": equality, "train": train}))
