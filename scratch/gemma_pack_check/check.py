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


def gradient(n: int = 5, lo: int = 300, hi: int = 2000, out: str = "output/gemma_pack_check/gradient.json") -> None:
    """The LoRA gradient of one step's loss at fixed weights, each way of running the step, against running every
    example alone. Each way is run twice, so the run-to-run variation of a gradient is on the table too."""
    from pathlib import Path

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    from src.model_profile import model_profile
    from src.train.dynamic_batching import apply_per_layer_attention, supervised_positions, token_mean_loss
    from src.train.train_lora import _collate_packed, _collate_padded

    profile = model_profile(MODEL)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=profile.revision)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rows = _rows(tokenizer, profile, n, lo, hi)
    feats = [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows]
    step_tokens = sum(sum(1 for v in f["labels"][1:] if v != -100) for f in feats)
    print(f">>> {len(rows)} rows, lengths {[len(f['input_ids']) for f in feats]}, {step_tokens} supervised tokens", flush=True)

    def adapt(model):
        torch.manual_seed(0)               # the same LoRA initialisation in both loads
        model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                                                 target_modules=profile.lora_target_modules))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        return model

    def grad(model, batches):
        """(the step's loss, its LoRA gradient as one vector), by the trainer's own per-pass code."""
        model.zero_grad(set_to_none=True)
        total = 0.0
        for batch in batches:
            batch = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            labels, segments = batch.pop("labels"), batch.pop("segments", None)
            keep = supervised_positions(labels)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch, use_cache=False, logits_to_keep=keep).logits
                loss = token_mean_loss(logits, labels, step_tokens, keep, segments)
            loss.backward()
            total += loss.item()
        return total, torch.cat([p.grad.detach().float().flatten().cpu() for p in model.parameters() if p.requires_grad and p.grad is not None])

    ways = {
        "alone": lambda: [_collate_padded([f], pad) for f in feats],
        "padded, one batch": lambda: [_collate_padded(feats, pad)],
        "padded, two batches": lambda: [_collate_padded(feats[:3], pad), _collate_padded(feats[3:], pad)],
        "packed": lambda: [_collate_packed(feats)],
    }
    table, ref = [], None

    def record(name, loss, g):
        nonlocal ref
        if ref is None:
            ref = g
        cos = torch.nn.functional.cosine_similarity(g, ref, dim=0).item()
        rel = ((g - ref).norm() / ref.norm()).item()
        table.append({"way": name, "loss": loss, "grad_norm": g.norm().item(), "cosine_to_alone": cos, "relative_error": rel,
                      "largest_entry": g.abs().max().item(), "nonfinite": int((~torch.isfinite(g)).sum())})
        print(f"  {name:44s} loss {loss:.5f}  grad norm {g.norm().item():9.4f}  cosine to alone {cos:.5f}  relative error {rel:.4f}  "
              f"largest entry {g.abs().max().item():.4f}", flush=True)

    model = adapt(_load("sdpa"))
    for name, make in ways.items():
        for rep in (1, 2):
            record(f"standard attention | {name} | run {rep}", *grad(model, make()))
    one_row = _collate_packed(feats)
    record("standard attention | one long row, no boundaries", *grad(model, [{"input_ids": one_row["input_ids"], "labels": one_row["labels"]}]))
    del model
    torch.cuda.empty_cache()

    base = _load("flash_attention_2")
    apply_per_layer_attention(base, {"full_attention": "sdpa"})
    model = adapt(base)
    for rep in (1, 2, 3):
        record(f"FlashAttention sliding layers | packed | run {rep}", *grad(model, [_collate_packed(feats)]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"lengths": [len(f["input_ids"]) for f in feats], "supervised_tokens": step_tokens, "ways": table}, indent=1))
    print(f"\n>>> {out}")


def pairwise(n: int = 5, lo: int = 300, hi: int = 2000, full_precision: bool = True, float32_only: bool = False,
             out: str = "output/gemma_pack_check/pairwise.json") -> None:
    """Every way of running one step against every other: relative difference of the LoRA gradients, in float64.

    `alone` runs each example as its own unpadded row, which sends standard attention down its mask-free path;
    `alone, masked` is the same with one pad token appended, which forces the explicit-mask path every batched way
    takes. A float32 load of the model, when it fits, says which bf16 path is nearer the exact gradient.
    """
    from pathlib import Path

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from src.model_profile import model_profile
    from src.train.dynamic_batching import apply_per_layer_attention, supervised_positions, token_mean_loss
    from src.train.train_lora import _collate_packed, _collate_padded

    profile = model_profile(MODEL)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=profile.revision)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    feats = [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in _rows(tokenizer, profile, n, lo, hi)]
    step_tokens = sum(sum(1 for v in f["labels"][1:] if v != -100) for f in feats)
    padded_one = lambda f: {"input_ids": f["input_ids"] + [pad], "labels": f["labels"] + [-100]}   # noqa: E731

    def masked_alone(f):
        b = _collate_padded([f], pad)
        b["input_ids"] = torch.cat([b["input_ids"], torch.full((1, 1), pad)], dim=1)
        b["labels"] = torch.cat([b["labels"], torch.full((1, 1), -100)], dim=1)
        b["attention_mask"] = torch.cat([b["attention_mask"], torch.zeros((1, 1), dtype=b["attention_mask"].dtype)], dim=1)
        return b

    def adapt(model):
        torch.manual_seed(0)
        model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                                                 target_modules=profile.lora_target_modules))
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
                loss = token_mean_loss(logits.float(), labels, step_tokens, keep, segments)
            loss.backward()
            total += loss.item()
        return total, torch.cat([p.grad.detach().float().flatten().cpu() for p in model.parameters() if p.requires_grad and p.grad is not None])

    def dot(a, b, chunk=1 << 24):
        return sum((a[i:i + chunk].double() * b[i:i + chunk].double()).sum().item() for i in range(0, len(a), chunk))

    grads, losses = {}, {}

    def run(name, model, batches, **kw):
        t = time.time()
        losses[name], grads[name] = grad(model, batches, **kw)
        print(f"  {name:44s} loss {losses[name]:.5f}  grad norm {dot(grads[name], grads[name]) ** 0.5:.4f}  ({time.time() - t:.0f}s)", flush=True)

    if not float32_only:
        model = adapt(_load("sdpa"))
        run("alone", model, [_collate_padded([f], pad) for f in feats])
        run("alone again", model, [_collate_padded([f], pad) for f in feats])
        run("alone, masked", model, [masked_alone(f) for f in feats])
        run("padded, one batch", model, [_collate_padded(feats, pad)])
        run("padded again", model, [_collate_padded(feats, pad)])
        run("packed, standard attention", model, [_collate_packed(feats)])
        del model
        torch.cuda.empty_cache()

        base = _load("flash_attention_2")
        apply_per_layer_attention(base, {"full_attention": "sdpa"})
        model = adapt(base)
        run("packed, FlashAttention sliding", model, [_collate_packed(feats)])
        del model, base
        torch.cuda.empty_cache()

    if full_precision:
        try:
            t = time.time()
            base = AutoModelForImageTextToText.from_pretrained(MODEL, revision=profile.revision, dtype=torch.float32, device_map="auto",
                                                               attn_implementation="sdpa")
            base.config.use_cache = False
            print(f">>> loaded in float32 in {time.time() - t:.0f}s", flush=True)
            model = adapt(base)
            run("float32: alone", model, [_collate_padded([f], pad) for f in feats], bf16=False)
            run("float32: alone, masked", model, [masked_alone(f) for f in feats], bf16=False)
            run("float32: padded, one batch", model, [_collate_padded(feats, pad)], bf16=False)
            run("float32: packed, standard attention", model, [_collate_packed(feats)], bf16=False)
            one = _collate_packed(feats)
            run("float32: one long row, no boundaries", model, [{"input_ids": one["input_ids"], "labels": one["labels"]}], bf16=False)
        except (torch.OutOfMemoryError, RuntimeError) as e:
            print(f">>> float32 reference not available: {type(e).__name__}: {str(e)[:160]}", flush=True)

    names = list(grads)
    norms = {a: dot(grads[a], grads[a]) ** 0.5 for a in names}
    print("\nrelative difference of gradients, |a - b| / |b| (row a, column b)")
    print(" " * 34 + "".join(f"{i:>7d}" for i in range(len(names))))
    matrix = {}
    for i, a in enumerate(names):
        row = []
        for b in names:
            d2 = norms[a] ** 2 + norms[b] ** 2 - 2 * dot(grads[a], grads[b])
            row.append(max(d2, 0.0) ** 0.5 / norms[b])
        matrix[a] = dict(zip(names, row))
        print(f"{i:2d} {a:31s}" + "".join(f"{x:7.3f}" for x in row), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"lengths": [len(f["input_ids"]) for f in feats], "losses": losses, "norms": norms, "relative_difference": matrix}, indent=1))
    print(f"\n>>> {out}")


VARIANTS = {
    "padded": ({}, ["train.packing=false"]),
    "padded_attn32": ({"attention_dtype": "float32"}, ["train.packing=false"]),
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
                    "train.save_steps=100000", "train.auto_resume=false", "push=false",
                    f"output_dir=output/gemma_pack_check/{variant}", *overrides)
    print(f">>> VARIANT {variant}: wall {time.time() - t:.0f}s including load | peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    sys.exit(fire.Fire({"equality": equality, "gradient": gradient, "pairwise": pairwise, "train": train}))
