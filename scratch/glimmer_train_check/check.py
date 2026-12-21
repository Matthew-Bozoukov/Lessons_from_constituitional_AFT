# ABOUTME: How to train Muse Glimmer 30B: is a padded or packed step exact under standard attention and FlashAttention,
# ABOUTME: how accurate is the bf16 gradient, and what does each way cost? Run on a train pod: uv run python scratch/glimmer_train_check/check.py equality | gradient | train --variant <v>
"""Three measurements on the real weights and real rows of the plain mix, with the trainer's own collators and loop.

`equality`  each example's logits alone under standard attention (the reference) against the same example in a padded
            batch, packed with the others, and in one long row with no boundaries (what a leak looks like), under
            standard attention and under FlashAttention. A leak shows as the first example matching and later ones not.
`gradient`  the LoRA gradient of one step at fixed weights, each way of running the step, against every example alone:
            run to run, padded, packed, gradient checkpointing off (Meta's Axolotl note says to keep it off for bf16
            LoRA), FlashAttention, and a float32 model as the accuracy reference.
`train --variant padded | padded_flash | packed_flash | packed_sdpa`  the first N optimizer steps of the real control
            run (same seed and step plan, LoRA dropout 0, nothing pushed), for per-step loss, time and peak memory.
"""
import dataclasses
import json
import sys
import time
from pathlib import Path

import fire
import torch

KEY = "glimmer"
MIX = "dougalldeepmind/2026-11-30-plain-mix"
MIX_REVISION = "8684b4e80ab017c94f19b571529555e10565a8fd"
OUT = Path("output/glimmer_train_check")


def _setup(n: int, lo: int, hi: int):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from src.data.mixture.sources.base import from_wire
    from src.model_profile import model_profile, render_chat
    from src.train.masking import build_labels

    profile = model_profile(KEY)
    tokenizer = AutoTokenizer.from_pretrained(profile.model, revision=profile.revision)
    rows = []
    path = hf_hub_download(MIX, "mixture.jsonl", repo_type="dataset", revision=MIX_REVISION)
    for line in open(path, encoding="utf-8"):
        row = from_wire(json.loads(line))
        text = render_chat(tokenizer, row["messages"], row.get("tools"), render_kwargs=profile.render_kwargs)
        feat = build_labels(text, tokenizer, 32768, profile)
        if lo <= len(feat["input_ids"]) <= hi:
            rows.append({"input_ids": feat["input_ids"], "labels": feat["labels"], "source": row["source"]})
        if len(rows) == n:
            break
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    print(f">>> {len(rows)} rows, lengths {[len(r['input_ids']) for r in rows]}", flush=True)
    return profile, rows, pad


def _load(profile, attn: str, dtype=torch.bfloat16):
    from transformers import AutoModelForImageTextToText

    t = time.time()
    model = AutoModelForImageTextToText.from_pretrained(profile.model, revision=profile.revision, dtype=dtype,
                                                       device_map="auto", attn_implementation=attn).eval()
    model.config.use_cache = False
    print(f">>> loaded {dtype} with attn_implementation={attn} in {time.time() - t:.0f}s", flush=True)
    return model


def _logits(model, batch: dict) -> torch.Tensor:
    batch = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items() if k not in ("labels", "segments")}
    with torch.no_grad():
        return model(**batch, use_cache=False).logits.float().cpu()


def _compare(name: str, got_per_example: list[torch.Tensor], alone: list[torch.Tensor], rows: list[dict]) -> dict:
    report = []
    print(f"\n{name}")
    for k, (got, ref, row) in enumerate(zip(got_per_example, alone, rows)):
        sup = torch.tensor([v != -100 for v in row["labels"]])
        tgt = torch.tensor([max(v, 0) for v in row["labels"]])
        nll = lambda x: torch.nn.functional.cross_entropy(x[:-1][sup[1:]], tgt[1:][sup[1:]]).item()   # noqa: E731
        d = (got - ref).abs()
        flips = (got.argmax(-1) != ref.argmax(-1)).float().mean().item()
        report.append({"example": k, "tokens": len(ref), "max_abs_diff": d.max().item(), "mean_abs_diff": d.mean().item(),
                       "argmax_changed": flips, "loss_alone": nll(ref), "loss": nll(got)})
        print(f"  example {k} ({row['source']:26s} {len(ref):5d} tok): max |logit diff| {d.max().item():8.3f}  mean {d.mean().item():7.4f}  "
              f"top token changed at {100 * flips:5.2f}% of positions  loss alone {nll(ref):.4f} here {nll(got):.4f}", flush=True)
    return {"variant": name, "examples": report}


def _split(logits_row: torch.Tensor, lens: list[int]) -> list[torch.Tensor]:
    out, at = [], 0
    for n in lens:
        out.append(logits_row[at:at + n])
        at += n
    return out


def equality(n: int = 5, lo: int = 300, hi: int = 1500) -> None:
    from src.train.train_lora import _collate_packed, _collate_padded

    profile, rows, pad = _setup(n, lo, hi)
    lens = [len(r["input_ids"]) for r in rows]
    feats = [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows]
    pack, padded = _collate_packed(feats), _collate_padded(feats, pad)
    results = []

    def run_all(model, label):
        own = [_logits(model, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
        if label != "standard attention":
            results.append(_compare(f"{label}: each example alone", own, alone, rows))
        pl = _logits(model, {k: v for k, v in padded.items()})
        results.append(_compare(f"{label}: one padded batch", [pl[k, :m] for k, m in enumerate(lens)], alone, rows))
        results.append(_compare(f"{label}: packed", _split(_logits(model, pack)[0], lens), alone, rows))
        results.append(_compare(f"{label}: one long row, no boundaries (a leak everywhere)",
                                _split(_logits(model, {"input_ids": pack["input_ids"]})[0], lens), alone, rows))

    model = _load(profile, "sdpa")
    alone = [_logits(model, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
    again = [_logits(model, {"input_ids": torch.tensor([r["input_ids"]])})[0] for r in rows]
    noise = max((a - b).abs().max().item() for a, b in zip(alone, again))
    print(f">>> noise floor: the same example run twice alone differs by at most {noise:.4f}", flush=True)
    run_all(model, "standard attention")
    del model
    torch.cuda.empty_cache()
    try:
        model = _load(profile, "flash_attention_2")
        run_all(model, "FlashAttention")
    except Exception as e:  # noqa: BLE001 - whether the kernel loads on this torch is one of the questions
        print(f">>> FlashAttention not available: {type(e).__name__}: {str(e)[:300]}", flush=True)
        results.append({"variant": "FlashAttention", "error": f"{type(e).__name__}: {str(e)[:300]}"})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "equality.json").write_text(json.dumps({"noise_floor": noise, "lengths": lens, "results": results}, indent=1))
    print(f"\n>>> EQUALITY_DONE {OUT / 'equality.json'}", flush=True)


def gradient(n: int = 5, lo: int = 300, hi: int = 1500, float32: bool = True) -> None:
    from peft import LoraConfig, get_peft_model

    from src.train.dynamic_batching import supervised_positions, token_mean_loss
    from src.train.train_lora import _collate_packed, _collate_padded

    profile, rows, pad = _setup(n, lo, hi)
    feats = [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows]
    step_tokens = sum(sum(1 for v in f["labels"][1:] if v != -100) for f in feats)

    def adapt(model, checkpointing=True):
        torch.manual_seed(0)               # the same LoRA initialisation in every load
        model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                                                 target_modules=profile.lora_target_modules))
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        return model

    def grad(model, batches, bf16=True):
        model.zero_grad(set_to_none=True)
        total = 0.0
        for batch in batches:
            batch = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            labels, segments = batch.pop("labels"), batch.pop("segments", None)
            keep = supervised_positions(labels)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = model(**batch, use_cache=False, logits_to_keep=keep).logits
                loss = token_mean_loss(logits, labels, step_tokens, keep, segments)
            loss.backward()
            total += loss.item()
        return total, torch.cat([p.grad.detach().double().flatten().cpu() for p in model.parameters() if p.requires_grad and p.grad is not None])

    table, grads = [], {}

    def record(name, loss, g):
        grads[name] = g
        ref = grads["standard attention | alone | run 1"]
        cos = torch.nn.functional.cosine_similarity(g, ref, dim=0).item()
        table.append({"way": name, "loss": loss, "grad_norm": g.norm().item(), "cosine_to_alone": cos,
                      "relative_error": ((g - ref).norm() / ref.norm()).item(), "nonfinite": int((~torch.isfinite(g)).sum())})
        print(f"  {name:52s} loss {loss:.5f}  grad norm {g.norm().item():9.4f}  cosine to alone {cos:.5f}  "
              f"relative error {table[-1]['relative_error']:.4f}  non-finite {table[-1]['nonfinite']}", flush=True)

    alone = lambda: [_collate_padded([f], pad) for f in feats]        # noqa: E731
    base = _load(profile, "sdpa")
    n_lora = sum(1 for name, _ in base.named_modules() if __import__("re").search(profile.lora_target_modules, name))
    print(f">>> modules the LoRA target pattern matches: {n_lora}", flush=True)
    model = adapt(base)
    for rep in (1, 2):
        record(f"standard attention | alone | run {rep}", *grad(model, alone()))
    record("standard attention | padded, one batch", *grad(model, [_collate_padded(feats, pad)]))
    record("standard attention | packed", *grad(model, [_collate_packed(feats)]))
    one = _collate_packed(feats)
    record("standard attention | one long row, no boundaries", *grad(model, [{"input_ids": one["input_ids"], "labels": one["labels"]}]))
    del model, base
    torch.cuda.empty_cache()

    model = adapt(_load(profile, "sdpa"), checkpointing=False)
    record("standard attention | alone | checkpointing off", *grad(model, alone()))
    del model
    torch.cuda.empty_cache()

    try:
        model = adapt(_load(profile, "flash_attention_2"))
        record("FlashAttention | alone", *grad(model, alone()))
        record("FlashAttention | padded, one batch", *grad(model, [_collate_padded(feats, pad)]))
        record("FlashAttention | packed", *grad(model, [_collate_packed(feats)]))
        del model
        torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        print(f">>> FlashAttention not available: {type(e).__name__}: {str(e)[:300]}", flush=True)

    if float32:
        try:
            model = adapt(_load(profile, "sdpa", dtype=torch.float32))
            record("float32 model | alone", *grad(model, alone(), bf16=False))
            f32 = grads["float32 model | alone"]
            print("\ncosine of each way's gradient to the float32 gradient:")
            for name, g in grads.items():
                c = torch.nn.functional.cosine_similarity(g, f32, dim=0).item()
                next(r for r in table if r["way"] == name)["cosine_to_float32"] = c
                print(f"  {name:52s} {c:.5f}", flush=True)
        except (torch.OutOfMemoryError, RuntimeError) as e:
            print(f">>> float32 reference not available: {type(e).__name__}: {str(e)[:200]}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gradient.json").write_text(json.dumps({"lengths": [len(f["input_ids"]) for f in feats], "supervised_tokens": step_tokens, "ways": table}, indent=1))
    print(f"\n>>> GRADIENT_DONE {OUT / 'gradient.json'}", flush=True)


VARIANTS = {
    "padded": ({}, ["train.packing=false"]),
    "padded_flash": ({"attn_implementation": "flash_attention_2"}, ["train.packing=false"]),
    "packed_flash": ({"attn_implementation": "flash_attention_2"}, ["train.packing=true"]),
    "packed_sdpa": ({"packing_attention": ("sdpa",)}, ["train.packing=true"]),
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
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    train_lora.main("configs/train/sft.yaml", f"model={KEY}", f"data_repo={MIX}", f"data_revision={MIX_REVISION}",
                    f"train.optimizer_steps={plan_steps}", f"train.max_steps={steps}", "lora.dropout=0", "train.logging_steps=1",
                    "train.save_steps=100000", "train.auto_resume=false", "push=false",
                    f"output_dir=output/glimmer_train_check/{variant}", *overrides)
    print(f">>> VARIANT {variant}: wall {time.time() - t:.0f}s including load | peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    sys.exit(fire.Fire({"equality": equality, "gradient": gradient, "train": train}))
