# ABOUTME: Can a head-size-512 attention kernel replace standard attention on Gemma 4's 10 global layers in training, exactly and faster?
# ABOUTME: Laptop: uv run python -m scratch.gemma_global_attn.check rows. Train pod: .venv/bin/python -m scratch.gemma_global_attn.check kernel | model
"""Gemma 4 31B trains padded under standard attention because FlashAttention 2 and 3 stop at head size 256 and its 10 global
(full-attention) layers have head size 512. transformers sends such a layer, and any layer given a mask, to SDPA's math path,
which builds the whole rows-by-rows attention table. Three third-party kernels claim head size 512 with a backward pass:
FFPA (`ffpa-attn`, CuTe-DSL and Triton backends), zzhhjjj/gemma-triton-flash-attn, and Unsloth's large_head_attention.

`rows`    (laptop) rows for the model test from output/plain_new_mix/mixture.jsonl: three optimizer steps of 18 rows (a seeded
          sample) and four short rows for the equality check, to output/gemma_global_attn/rows/.
`kernel`  (pod) each kernel alone on random q, k, v of the global layers' shape: output and gradients against a float32
          reference at a short length, then forward+backward time and peak memory at longer ones, beside SDPA as
          transformers calls it (with `is_causal`, and with a dense mask as a padded batch gets).
`model`   (pod) Gemma 4 with LoRA and gradient checkpointing as the trainer sets them, the global layers' attention function
          switched per variant: logits on a padded batch against standard attention (and standard attention against itself,
          the noise floor), then the three optimizer steps, planned into padded micro-batches by the trainer's own planner:
          seconds, loss, LoRA gradient norm and peak memory per step.

A kernel is given `is_causal` and NO padding mask. That is exact for the trainer's batches: they are right-padded, and under
causal attention no real token attends to a later position. The model test's logits comparison is the check of that claim.
Gemma 4's attention scale is 1.0 (queries and keys are normalised), not 1/sqrt(head size); a kernel that takes no scale
gets queries multiplied by sqrt(head size).
"""
import copy
import gc
import importlib
import importlib.util
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import fire

MIX = Path("output/plain_new_mix")
ROWS = Path("output/gemma_global_attn/rows")
THIRD = Path(os.environ.get("ATTN_THIRD_PARTY", "/workspace/third_party"))
OUT = Path("output/gemma_global_attn")
STEPS, PER_STEP, BUDGET, SEED = 3, 18, 16270, 0


def rows() -> None:
    mix = [line for line in (MIX / "mixture.jsonl").open(encoding="utf-8")]
    prov = [json.loads(line) for line in (MIX / "provenance.jsonl").open(encoding="utf-8")]
    rng = random.Random(SEED)
    timing = rng.sample(range(len(mix)), STEPS * PER_STEP)
    short = [i for i in range(len(mix)) if 600 <= prov[i]["tokens"]["gemma4"] <= 2500 and i not in timing]
    equality = rng.sample(short, 4)
    ROWS.mkdir(parents=True, exist_ok=True)
    (ROWS / "timing.jsonl").write_text("".join(mix[i] for i in timing), encoding="utf-8")
    (ROWS / "equality.jsonl").write_text("".join(mix[i] for i in equality), encoding="utf-8")
    for name, idx in (("timing", timing), ("equality", equality)):
        lens = [prov[i]["tokens"]["gemma4"] for i in idx]
        print(f"{name}: {len(idx)} rows, {min(lens):,} to {max(lens):,} tokens, {sum(lens):,} in all; groups {sorted({prov[i]['group'] for i in idx})}")
    for s in range(STEPS):
        lens = [prov[i]["tokens"]["gemma4"] for i in timing[s * PER_STEP:(s + 1) * PER_STEP]]
        print(f"   step {s}: {sum(lens):,} tokens, longest {max(lens):,}")


# ---- the kernels, each as f(q, k, v) -> out for causal attention at scale 1.0; q [B, Hq, N, D], k and v [B, Hkv, N, D] ----

def _sdpa_causal(q, k, v):
    import torch.nn.functional as F
    from transformers.integrations.sdpa_attention import repeat_kv
    rep = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(q, repeat_kv(k, rep), repeat_kv(v, rep), is_causal=True, scale=1.0)


def _sdpa_mask(q, k, v):
    """As a padded batch reaches SDPA in transformers: a dense additive mask and no `is_causal`."""
    import torch
    import torch.nn.functional as F
    from transformers.integrations.sdpa_attention import repeat_kv
    n, rep = q.shape[2], q.shape[1] // k.shape[1]
    mask = torch.zeros(1, 1, n, n, dtype=q.dtype, device=q.device).masked_fill_(
        torch.ones(n, n, dtype=torch.bool, device=q.device).triu_(1), torch.finfo(q.dtype).min)
    return F.scaled_dot_product_attention(q, repeat_kv(k, rep), repeat_kv(v, rep), attn_mask=mask, scale=1.0)


def _ffpa(backend_name: str):
    import ffpa_attn
    backend = getattr(ffpa_attn, backend_name)()
    return lambda q, k, v: ffpa_attn.ffpa_attn_func(q, k, v, is_causal=True, scale=1.0, enable_gqa=q.shape[1] != k.shape[1], backend=backend)


def _gemma_triton():
    root = THIRD / "gemma-triton-flash-attn"
    sys.path.insert(0, str(root))
    mod = importlib.import_module(os.environ.get("GTFA_MODULE", "flash_attn.attention"))
    return lambda q, k, v: mod.flash_attn_gqa_train(q * math.sqrt(q.shape[-1]), k, v, causal=True, slide_size=0)


def _unsloth():
    import torch
    path = next((THIRD / "unsloth").rglob("large_head_attention.py"))
    spec = importlib.util.spec_from_file_location("unsloth_large_head_attention", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    cache = {}

    def call(q, k, v):
        b, n = q.shape[0], q.shape[2]
        if (b, n) not in cache:
            allowed = torch.ones(n, n, dtype=torch.bool, device=q.device).tril_().view(1, 1, n, n).expand(b, 1, n, n)
            cache.clear()
            cache[(b, n)] = mod.intervals_from_mask(allowed, b, n)
        lo, hi = cache[(b, n)]
        return mod.large_head_attention(q, k, v, lo, hi, scale=1.0).transpose(1, 2)   # it returns [B, N, Hq, D]

    return call


KERNELS = {"sdpa_causal": lambda: _sdpa_causal, "sdpa_mask": lambda: _sdpa_mask, "ffpa_cutedsl": lambda: _ffpa("CuTeDSLBackend"),
           "ffpa_triton": lambda: _ffpa("TritonBackend"), "gemma_triton": _gemma_triton, "unsloth": _unsloth}


def _reference(q, k, v):
    """Causal attention at scale 1.0 in float32, written out."""
    import torch
    from transformers.integrations.sdpa_attention import repeat_kv
    rep, n = q.shape[1] // k.shape[1], q.shape[2]
    qf, kf, vf = q.float(), repeat_kv(k.float(), rep), repeat_kv(v.float(), rep)
    scores = (qf @ kf.transpose(-1, -2)).masked_fill(torch.ones(n, n, dtype=torch.bool, device=q.device).triu_(1), float("-inf"))
    return scores.softmax(-1) @ vf


def kernel(lengths: str = "2048,8192,16384", hq: int = 0, hkv: int = 0, d: int = 512, names: str = ",".join(KERNELS), ref_n: int = 1024, batch: int = 1,
           alias_kv: bool = False) -> None:
    import torch

    if not hq:
        from transformers import AutoConfig

        from src.model_profile import model_profile
        profile = model_profile("gemma4")
        text = AutoConfig.from_pretrained(profile.model, revision=profile.revision).get_text_config()
        idx = list(text.layer_types).index("full_attention")
        layer = text.per_layer_config[idx]
        hq, hkv, d = text.num_attention_heads, layer.num_key_value_heads, layer.head_dim
        print(f">>> global layers: {list(text.layer_types).count('full_attention')} of {len(text.layer_types)}, query heads {hq}, key/value heads {hkv}, head size {d}; "
              f"attention_k_eq_v={getattr(text, 'attention_k_eq_v', None)}", flush=True)
    todo = [int(x) for x in (lengths if isinstance(lengths, (list, tuple)) else str(lengths).split(","))]
    names = list(names) if isinstance(names, (list, tuple)) else str(names).split(",")
    print(f">>> gpu {torch.cuda.get_device_name(0)}, torch {torch.__version__}", flush=True)

    def inputs(n, seed=0):
        g = torch.Generator(device="cuda").manual_seed(seed)
        make = lambda h: torch.nn.functional.normalize(torch.randn(batch, h, n, d, device="cuda", generator=g), dim=-1)  # noqa: E731
        q, k, v = make(hq) * 4.0, make(hkv) * 4.0, torch.randn(batch, hkv, n, d, device="cuda", generator=g)   # scores span about +-16, as sharp as real heads get
        q, k, v = [t.to(torch.bfloat16).requires_grad_(True) for t in (q, k, v)]
        return [q, k, k] if alias_kv else [q, k, v]   # Gemma 4's global layers pass ONE tensor as key and value (attention_k_eq_v)

    q, k, v = inputs(ref_n)
    ref = _reference(q, k, v)
    leaves = (q, k) if alias_kv else (q, k, v)
    ref_grads = torch.autograd.grad(ref.square().sum(), leaves)
    results = {}
    for name in names:
        try:
            fn = KERNELS[name]()
            q, k, v = inputs(ref_n)
            out = fn(q, k, v)
            grads = torch.autograd.grad(out.float().square().sum(), (q, k) if alias_kv else (q, k, v))
            rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()  # noqa: E731
            rec = {"out_max_abs_diff": (out.float() - ref).abs().max().item(), "out_rel": rel(out, ref),
                   "grad_rel": {n_: round(rel(g, r), 5) for n_, g, r in zip("qkv", grads, ref_grads)}, "timing": {}}
            del out, grads
            for n in todo:
                try:
                    times = []
                    for rep in range(4):
                        q, k, v = inputs(n, seed=rep)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        base = torch.cuda.memory_allocated()
                        t = time.time()
                        out = fn(q, k, v)
                        out.float().square().sum().backward()
                        torch.cuda.synchronize()
                        times.append(time.time() - t)
                        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
                        del out, q, k, v
                    rec["timing"][n] = {"fwd_bwd_ms": round(1000 * sorted(times[1:])[1], 1), "first_ms": round(1000 * times[0]), "extra_peak_gib": round(peak, 2)}
                except Exception as e:  # noqa: BLE001 - running out of memory at a length is a result
                    rec["timing"][n] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                    torch.cuda.empty_cache()
            results[name] = rec
        except Exception as e:  # noqa: BLE001 - a kernel that does not load or run is a result
            traceback.print_exc()
            results[name] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
            torch.cuda.empty_cache()
        print(f">>> KERNEL {name}: {json.dumps(results[name])}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"kernel_b{batch}_n{ref_n}{'_kv' if alias_kv else ''}.json").write_text(
        json.dumps({"hq": hq, "hkv": hkv, "d": d, "batch": batch, "ref_n": ref_n, "alias_kv": alias_kv, "results": results}, indent=1))
    print(">>> KERNEL_DONE", flush=True)


def _attention_fn(call):
    """A transformers attention function over one of the kernels: causal, scale 1.0, no dropout, the padding mask dropped."""
    def fn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        assert dropout == 0.0 and scaling in (None, 1.0), (dropout, scaling)
        return call(query, key, value).transpose(1, 2).contiguous(), None
    return fn


def model(names: str = "sdpa,ffpa_cutedsl,ffpa_triton,gemma_triton,unsloth", rows_dir: str = str(ROWS), steps: int = STEPS, grads: bool = False,
          out_name: str = "model") -> None:
    """`grads`: keep each step's LoRA gradient of the FIRST variant and report every later variant's gradient against it (cosine,
    relative difference, how much of the squared norm sits in its ten largest elements). A variant written `sdpa@8000` is
    standard attention with the step grouped under another token budget: the same mathematics with other padding partners,
    so its distance from `sdpa` is the size of rounding noise in the gradient."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from src.data.mixture.sources.base import from_wire
    from src.model_profile import model_profile, render_chat
    from src.train.dynamic_batching import plan_micro_batches
    from src.train.masking import build_labels
    from src.train.train_lora import _collate_padded

    names = list(names) if isinstance(names, (list, tuple)) else str(names).split(",")
    profile = model_profile("gemma4")
    tok = AutoTokenizer.from_pretrained(profile.model, revision=profile.revision)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def feats(name):
        out = []
        for line in (Path(rows_dir) / name).open(encoding="utf-8"):
            row = from_wire(json.loads(line))
            f = build_labels(render_chat(tok, row["messages"], row.get("tools"), render_kwargs=profile.render_kwargs), tok, 16384, profile)
            out.append({"input_ids": f["input_ids"], "labels": f["labels"]})
        return out

    timing, equal = feats("timing.jsonl"), feats("equality.jsonl")
    step_rows = [timing[s * PER_STEP:(s + 1) * PER_STEP] for s in range(steps)]
    print(f">>> {len(timing)} timing rows ({[sum(len(r['input_ids']) for r in s) for s in step_rows]} tokens a step), equality rows {[len(r['input_ids']) for r in equal]}", flush=True)
    t = time.time()
    base = AutoModelForImageTextToText.from_pretrained(profile.model, revision=profile.revision, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    base.config.use_cache = False
    text_cfg = base.config.get_text_config()
    layer_types = list(text_cfg.layer_types)
    decoder = base.model.language_model if hasattr(base.model, "language_model") else base.model
    global_layers = [layer for i, layer in enumerate(decoder.layers) if layer_types[i] == "full_attention"]
    original = global_layers[0].self_attn.config
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft = get_peft_model(base, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=profile.lora_target_modules))
    peft.train()
    params = [p for p in peft.parameters() if p.requires_grad]
    print(f">>> loaded in {time.time() - t:.0f}s; {len(global_layers)} global layers of {len(layer_types)}; {sum(p.numel() for p in params) / 1e6:.0f}M LoRA parameters", flush=True)

    def point(name):
        if name == "sdpa":
            cfg = original
        else:
            ALL_ATTENTION_FUNCTIONS.register(f"global_{name}", _attention_fn(KERNELS[name]()))
            cfg = copy.copy(original)
            cfg._attn_implementation = f"global_{name}"
        for layer in global_layers:
            layer.self_attn.config = cfg

    from src.train.dynamic_batching import supervised_positions, token_mean_loss

    eq_lens = [len(r["input_ids"]) for r in equal]

    def logits(padded: bool):
        """Logits of the equality rows, on the CPU: as one right-padded batch, or each row alone."""
        groups = [equal] if padded else [[r] for r in equal]
        out = []
        for group in groups:
            batch = {k_: v_.cuda() for k_, v_ in _collate_padded(group, pad).items() if k_ != "labels"}
            with torch.no_grad():
                got = peft(**batch, use_cache=False).logits
            out += [got[i, :len(r["input_ids"])].float().cpu() for i, r in enumerate(group)]
            del got, batch
        return out

    def diff(got, ref):
        worst = [(a - b).abs().max().item() for a, b in zip(got, ref)]
        agree = sum((a.argmax(-1) == b.argmax(-1)).sum().item() for a, b in zip(got, ref)) / sum(eq_lens)
        return {"max_abs_diff_by_row": [round(w, 3) for w in worst], "argmax_agreement": round(agree, 5)}

    kept = {}

    def grad_stats(s, rec_step):
        flat = torch.cat([p.grad.float().flatten() for p in params if p.grad is not None])
        top = flat.abs().topk(10).values
        rec_step.update({"nonfinite": int((~torch.isfinite(flat)).sum().item()), "max_abs": round(top[0].item(), 4),
                         "top10_share_of_sq_norm": round((top.double().pow(2).sum() / flat.double().pow(2).sum()).item(), 4)})
        if s not in kept:
            kept[s] = flat.cpu()
        else:
            ref = kept[s].cuda()
            rec_step.update({"cosine_to_first": round(torch.nn.functional.cosine_similarity(flat.double(), ref.double(), dim=0).item(), 5),
                             "rel_diff_to_first": round(((flat - ref).double().norm() / ref.double().norm()).item(), 4)})
            del ref
        del flat

    def run_steps(name, rec, budget=BUDGET):
        for s, batch_rows in enumerate(step_rows):
            peft.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t, total, passes = time.time(), 0.0, 0
            step_tokens = sum(sum(1 for v in f["labels"][1:] if v != -100) for f in batch_rows)
            for members in plan_micro_batches([len(r["input_ids"]) for r in batch_rows], budget):
                batch = {k_: v_.cuda() for k_, v_ in _collate_padded([batch_rows[i] for i in members], pad).items()}
                labels = batch.pop("labels")
                keep = supervised_positions(labels)
                out = peft(**batch, use_cache=False, logits_to_keep=keep)
                loss = token_mean_loss(out.logits, labels, step_tokens, keep, None)   # the trainer's loss: logits for supervised positions only
                loss.backward()
                total += loss.item()
                passes += 1
                del out, loss, batch, labels
            torch.cuda.synchronize()
            norm = math.sqrt(sum(p.grad.float().pow(2).sum().item() for p in params if p.grad is not None))
            rec["steps"].append({"seconds": round(time.time() - t, 1), "passes": passes, "loss": round(total, 5), "lora_grad_norm": round(norm, 4),
                                 "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
            if grads:
                grad_stats(s, rec["steps"][-1])
            print(f"    {name} step {s}: {rec['steps'][-1]}", flush=True)

    point("sdpa")
    ref_padded, ref_alone = logits(True), logits(False)
    noise = diff(logits(True), ref_padded)
    print(f">>> standard attention: the same padded batch twice {noise}; rows alone against the padded batch {diff(ref_alone, ref_padded)}", flush=True)
    results = {"noise_floor": noise, "variants": {}}
    for name in names:
        rec = {"steps": []}
        try:
            kernel_name, _, budget = name.partition("@")
            point(kernel_name)
            if not grads:
                rec["padded_batch_vs_standard"] = diff(logits(True), ref_padded)
                rec["rows_alone_vs_standard"] = diff(logits(False), ref_alone)
                print(f"    {name} logits: padded {rec['padded_batch_vs_standard']}; alone {rec['rows_alone_vs_standard']}", flush=True)
            run_steps(name, rec, int(budget) if budget else BUDGET)
        except Exception as e:  # noqa: BLE001 - a kernel that fails inside the model is a result
            traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        peft.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        results["variants"][name] = rec
        print(f">>> MODEL {name}: {json.dumps(rec)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{out_name}.json").write_text(json.dumps(results, indent=1))
    print(">>> MODEL_DONE", flush=True)


def gradref(names: str = "sdpa_bf16,ffpa_cutedsl,ffpa_triton,gemma_triton,unsloth", rows_dir: str = str(ROWS)) -> None:
    """Is a kernel's backward pass faithful INSIDE the model? In bf16 the question cannot be asked: Gemma 4's bf16 gradient is
    mostly rounding noise (docs/LOG.md 2026-12-20: cosine 0.59 to a float64 reference), so two exact implementations disagree.
    Here the model is float32, where the gradient can be trusted, and only the 10 global layers' attention is swapped for the
    candidate, fed bf16 queries, keys and values as in training and cast back. `sdpa_bf16` is standard attention treated the
    same way: what bf16 attention alone costs. Each gradient is compared with the all-float32 one, on the four equality rows."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from src.data.mixture.sources.base import from_wire
    from src.model_profile import model_profile, render_chat
    from src.train.dynamic_batching import supervised_positions, token_mean_loss
    from src.train.masking import build_labels
    from src.train.train_lora import _collate_padded

    names = list(names) if isinstance(names, (list, tuple)) else str(names).split(",")
    profile = model_profile("gemma4")
    tok = AutoTokenizer.from_pretrained(profile.model, revision=profile.revision)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    feats = []
    for line in (Path(rows_dir) / "equality.jsonl").open(encoding="utf-8"):
        row = from_wire(json.loads(line))
        f = build_labels(render_chat(tok, row["messages"], row.get("tools"), render_kwargs=profile.render_kwargs), tok, 16384, profile)
        feats.append({"input_ids": f["input_ids"], "labels": f["labels"]})
    step_tokens = sum(sum(1 for v in f["labels"][1:] if v != -100) for f in feats)
    t = time.time()
    base = AutoModelForImageTextToText.from_pretrained(profile.model, revision=profile.revision, dtype=torch.float32, device_map={"": 0}, attn_implementation="sdpa")
    base.config.use_cache = False
    text_cfg = base.config.get_text_config()
    layer_types = list(text_cfg.layer_types)
    decoder = base.model.language_model if hasattr(base.model, "language_model") else base.model
    global_layers = [layer for i, layer in enumerate(decoder.layers) if layer_types[i] == "full_attention"]
    original = global_layers[0].self_attn.config
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.manual_seed(0)
    peft = get_peft_model(base, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=profile.lora_target_modules))
    peft.train()
    params = [p for p in peft.parameters() if p.requires_grad]
    print(f">>> float32 model loaded in {time.time() - t:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB; rows {[len(f['input_ids']) for f in feats]}, "
          f"{step_tokens} supervised tokens", flush=True)

    def in_bf16(call):
        return lambda q, k, v: call(q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)).float()

    calls = {"sdpa_bf16": lambda: _sdpa_causal, **{k_: v_ for k_, v_ in KERNELS.items() if not k_.startswith("sdpa")}}

    def point(name):
        if name is None:
            cfg = original
        else:
            ALL_ATTENTION_FUNCTIONS.register(f"f32_{name}", _attention_fn(in_bf16(calls[name]())))
            cfg = copy.copy(original)
            cfg._attn_implementation = f"f32_{name}"
        for layer in global_layers:
            layer.self_attn.config = cfg

    def grad():
        peft.zero_grad(set_to_none=True)
        total = 0.0
        for f in feats:
            batch = {k_: v_.cuda() for k_, v_ in _collate_padded([f], pad).items()}
            labels = batch.pop("labels")
            keep = supervised_positions(labels)
            loss = token_mean_loss(peft(**batch, use_cache=False, logits_to_keep=keep).logits, labels, step_tokens, keep, None)
            loss.backward()
            total += loss.item()
            del loss, batch, labels
        return total, torch.cat([p.grad.double().flatten().cpu() for p in params if p.grad is not None])

    results = {}
    point(None)
    ref_loss, ref = grad()
    again_loss, again = grad()
    cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=0).item()  # noqa: E731
    results["float32, run twice"] = {"loss": again_loss, "grad_norm": again.norm().item(), "cosine_to_float32": cos(again, ref),
                                     "rel_diff_to_float32": ((again - ref).norm() / ref.norm()).item()}
    print(f">>> float32 reference: loss {ref_loss:.5f}, LoRA gradient norm {ref.norm().item():.4f}; run twice: {json.dumps(results['float32, run twice'])}", flush=True)
    del again
    for name in names:
        try:
            point(name)
            loss, g = grad()
            results[name] = {"loss": loss, "grad_norm": g.norm().item(), "cosine_to_float32": cos(g, ref), "rel_diff_to_float32": ((g - ref).norm() / ref.norm()).item()}
            del g
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            results[name] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            peft.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
        print(f">>> GRADREF {name}: {json.dumps(results[name])}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gradref.json").write_text(json.dumps({"float32_loss": ref_loss, "float32_grad_norm": ref.norm().item(), "results": results}, indent=1))
    print(">>> GRADREF_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(fire.Fire({"rows": rows, "kernel": kernel, "model": model, "gradref": gradref}))
