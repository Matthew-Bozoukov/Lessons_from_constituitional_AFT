# ABOUTME: Which training rows give Gemma 4 a huge or non-finite LoRA gradient, and is that the row, the padding or bf16?
# ABOUTME: Run on a train pod: uv run python scratch/gemma_nan_check/grad_scan.py scan --n 300 | padded --n 300 | float32 --rows 3,17
"""Two control runs went to NaN (2026-12-20) and every Gemma run logs gradient norms of 3 to 50 where Qwen logs 0.1 to 0.7.

`scan`     each of the first N rows of the mix alone, unpadded, under bf16 autocast as the trainer runs it, with a trained
           adapter loaded: loss, gradient norm, the layer and module holding most of it, and whether it is finite.
`padded`   the same rows in padded micro-batches. A micro-batch's gradient is the token-weighted sum of its rows', so its
           norm cannot exceed the weighted sum of their norms; a ratio above 1 means padding changed the numbers.
`float32`  the named rows alone with the model loaded in float32 (short rows only: the weights take 124 GB).
"""
import json
import re
import sys
import time
from pathlib import Path

import fire
import torch

MODEL = "google/gemma-4-31B-it"
MIX = "dougalldeepmind/2026-11-30-plain-mix"
MIX_REVISION = "8684b4e80ab017c94f19b571529555e10565a8fd"
ADAPTER = "dougalldeepmind/2026-12-20-gemma4-0-da-15-a"
OUT = Path("output/gemma_nan_check")


def _features(n: int, max_len: int = 8704) -> tuple[list[dict], int]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from src.data.mixture.sources.base import from_wire
    from src.model_profile import model_profile, render_chat
    from src.train.masking import build_labels

    profile = model_profile(MODEL)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=profile.revision)
    out = []
    path = hf_hub_download(MIX, "mixture.jsonl", repo_type="dataset", revision=MIX_REVISION)
    for i, line in enumerate(open(path, encoding="utf-8")):
        if len(out) == n:
            break
        row = from_wire(json.loads(line))
        text = render_chat(tokenizer, row["messages"], row.get("tools"), render_kwargs=profile.render_kwargs)
        feat = build_labels(text, tokenizer, max_len, profile)
        out.append({"row": i, "input_ids": feat["input_ids"], "labels": feat["labels"], "source": row["source"],
                    "tools": bool(row.get("tools"))})
    return out, (tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)


def _model(dtype=torch.bfloat16, adapter: str = ADAPTER):
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    from src.model_profile import model_profile

    t = time.time()
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=model_profile(MODEL).revision, dtype=dtype,
                                                       device_map="auto", attn_implementation="sdpa")
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()   # gradient checkpointing only runs in training mode, as in the real run
    for m in model.modules():   # dropout off: the same row gives the same gradient twice
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    print(f">>> loaded {dtype} + {adapter} in {time.time() - t:.0f}s", flush=True)
    return model


def _grad(model, batch: dict, step_tokens: int, bf16: bool = True) -> dict:
    """One backward pass; the gradient's norm, where it sits, and whether it is finite."""
    from src.train.dynamic_batching import supervised_positions, token_mean_loss

    model.zero_grad(set_to_none=True)
    batch = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    labels = batch.pop("labels")
    keep = supervised_positions(labels)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        logits = model(**batch, use_cache=False, logits_to_keep=keep).logits
        loss = token_mean_loss(logits, labels, step_tokens, keep, None)
    loss.backward()
    by_layer, by_module, bad, total = {}, {}, [], 0.0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().double()
        if not torch.isfinite(g).all():
            bad.append(name)
            continue
        sq = float((g * g).sum())
        total += sq
        layer = re.search(r"layers\.(\d+)\.", name)
        module = re.search(r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.", name)
        by_layer[layer.group(1) if layer else "?"] = by_layer.get(layer.group(1) if layer else "?", 0.0) + sq
        by_module[module.group(1) if module else "?"] = by_module.get(module.group(1) if module else "?", 0.0) + sq
    top_layer = max(by_layer, key=lambda k: by_layer[k]) if by_layer else "-"
    top_module = max(by_module, key=lambda k: by_module[k]) if by_module else "-"
    return {"loss": float(loss), "finite_loss": bool(torch.isfinite(loss)), "grad_norm": total ** 0.5,
            "nonfinite_params": len(bad), "nonfinite_first": bad[:3],
            "top_layer": top_layer, "top_layer_share": by_layer.get(top_layer, 0.0) / total if total else 0.0,
            "top_module": top_module, "top_module_share": by_module.get(top_module, 0.0) / total if total else 0.0}


def _alone(f: dict) -> dict:
    return {"input_ids": torch.tensor([f["input_ids"]]), "labels": torch.tensor([f["labels"]])}


def _n_sup(f: dict) -> int:
    return sum(1 for v in f["labels"][1:] if v != -100)


def scan(n: int = 300, start: int = 0, out: str = "scan.jsonl", adapter: str = ADAPTER) -> None:
    feats, _ = _features(start + n)
    feats = feats[start:]
    model = _model(adapter=adapter)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / out, "w") as fh:
        for f in feats:
            t = time.time()
            r = _grad(model, _alone(f), _n_sup(f))
            r.update(row=f["row"], tokens=len(f["input_ids"]), supervised=_n_sup(f), source=f["source"], tools=f["tools"],
                     seconds=round(time.time() - t, 1))
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"row {r['row']:4d} tok {r['tokens']:5d} sup {r['supervised']:5d} loss {r['loss']:.3f} "
                  f"grad {r['grad_norm']:9.3f} nonfinite {r['nonfinite_params']:3d} top L{r['top_layer']} "
                  f"{r['top_layer_share']:.2f} {r['top_module']} {r['top_module_share']:.2f} {r['source'][:28]}", flush=True)
    print(">>> SCAN_DONE", flush=True)


def padded(n: int = 300, start: int = 0, budget: int = 8483, scan_file: str = "scan.jsonl",
           out: str = "padded.jsonl", adapter: str = ADAPTER) -> None:
    """Rows in padded micro-batches against the same rows alone (needs `scan` over the same rows first)."""
    from src.train.train_lora import _collate_padded

    feats, pad = _features(start + n)
    feats = feats[start:]
    alone = {json.loads(l)["row"]: json.loads(l) for l in open(OUT / scan_file)}
    batches, cur = [], []
    for f in feats:
        if cur and max(len(x["input_ids"]) for x in cur + [f]) * (len(cur) + 1) > budget:
            batches.append(cur)
            cur = []
        cur.append(f)
    batches.append(cur)
    model = _model(adapter=adapter)
    with open(OUT / out, "w") as fh:
        for b in batches:
            tokens = sum(_n_sup(f) for f in b)
            r = _grad(model, _collate_padded(b, pad), tokens)
            bound = sum(_n_sup(f) / tokens * alone[f["row"]]["grad_norm"] for f in b if f["row"] in alone)
            lens = [len(f["input_ids"]) for f in b]
            r.update(rows=[f["row"] for f in b], lens=lens, bound=bound, ratio=r["grad_norm"] / bound if bound else None)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"rows {b[0]['row']:4d}-{b[-1]['row']:4d} n {len(b):2d} len {min(lens):5d}-{max(lens):5d} loss {r['loss']:.3f} "
                  f"grad {r['grad_norm']:9.3f} bound {bound:9.3f} ratio {r['ratio'] or 0:.2f} nonfinite {r['nonfinite_params']} "
                  f"top L{r['top_layer']} {r['top_layer_share']:.2f} {r['top_module']}", flush=True)
    print(">>> PADDED_DONE", flush=True)


def float32(rows: str, out: str = "float32.jsonl", adapter: str = ADAPTER) -> None:
    want = [int(x) for x in str(rows).replace("(", "").replace(")", "").split(",") if str(x).strip()]
    feats, _ = _features(max(want) + 1)
    model = _model(dtype=torch.float32, adapter=adapter)
    with open(OUT / out, "w") as fh:
        for f in (feats[i] for i in want):
            r = _grad(model, _alone(f), _n_sup(f), bf16=False)
            r.update(row=f["row"], tokens=len(f["input_ids"]))
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"row {r['row']:4d} tok {r['tokens']:5d} loss {r['loss']:.3f} grad {r['grad_norm']:9.3f} "
                  f"nonfinite {r['nonfinite_params']} top L{r['top_layer']} {r['top_layer_share']:.2f} {r['top_module']}", flush=True)
    print(">>> FLOAT32_DONE", flush=True)


def precision(rows: str, variants: str = "bf16,attn32,all32", out: str = "precision.jsonl", adapter: str = ADAPTER) -> None:
    """Which part of the bf16 computation the gradient error comes from: the same rows, the same bf16 weights,
    with part of the arithmetic moved to float32.

    bf16     autocast, as the trainer runs it
    attn32   autocast, but the attention core (scores, softmax, weighted sum) runs in float32 and returns bf16
    all32    no autocast; every linear layer and the embedding upcast, so every activation is float32 while the
             weights stay bf16 in memory (the Hub weights are bf16, so this is the float32 model)
    """
    import torch.nn.functional as F

    want = [int(x) for x in str(rows).replace("(", "").replace(")", "").split(",") if str(x).strip()]
    feats, _ = _features(max(want) + 1)
    model = _model(adapter=adapter)
    sdpa, linear, embedding = F.scaled_dot_product_attention, F.linear, F.embedding

    def sdpa32(query, key, value, attn_mask=None, **kw):
        with torch.autocast("cuda", enabled=False):
            if attn_mask is not None and attn_mask.is_floating_point():
                attn_mask = attn_mask.float()
            return sdpa(query.float(), key.float(), value.float(), attn_mask=attn_mask, **kw).to(query.dtype)

    def linear32(x, weight, bias=None):
        return linear(x.float(), weight.float(), None if bias is None else bias.float())

    def embedding32(x, weight, *a, **kw):
        return embedding(x, weight, *a, **kw).float()

    with open(OUT / out, "w") as fh:
        for variant in str(variants).replace("(", "").replace(")", "").replace("'", "").replace(" ", "").split(","):
            F.scaled_dot_product_attention, F.linear, F.embedding = sdpa, linear, embedding
            if variant == "attn32":
                F.scaled_dot_product_attention = sdpa32
            if variant == "all32":
                F.linear, F.embedding = linear32, embedding32
            for f in (feats[i] for i in want):
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                r = _grad(model, _alone(f), _n_sup(f), bf16=variant != "all32")
                r.update(row=f["row"], tokens=len(f["input_ids"]), variant=variant, seconds=round(time.time() - t, 1),
                         peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(f"{variant:7s} row {r['row']:4d} tok {r['tokens']:5d} loss {r['loss']:.3f} grad {r['grad_norm']:9.3f} "
                      f"nonfinite {r['nonfinite_params']} top L{r['top_layer']} {r['top_layer_share']:.2f} {r['top_module']} "
                      f"{r['seconds']}s peak {r['peak_gib']} GiB", flush=True)
    F.scaled_dot_product_attention, F.linear, F.embedding = sdpa, linear, embedding
    print(">>> PRECISION_DONE", flush=True)


def compare(n: int = 16, max_tokens: int = 2200, variants: str = "bf16,attn32,attnpath32,all32", out: str = "compare.jsonl",
            adapter: str = ADAPTER, reference: str = "all64", longest: int = 0) -> None:
    """Each way of computing a row's gradient against a float64 reference: relative error and cosine.

    The reference runs every activation in float64 on the same bf16 weights. `attnpath32` is `attn32` with the
    query, key and value norms left in float32 on their way into the attention core, where `attn32` rounds them
    to bf16 first.
    """
    import torch.nn.functional as F
    from transformers.models.gemma4 import modeling_gemma4 as G

    from src.train.dynamic_batching import supervised_positions, token_mean_loss

    feats, _ = _features(400)
    feats = (sorted(feats, key=lambda f: -len(f["input_ids"]))[:longest] if longest
             else [f for f in feats if len(f["input_ids"]) <= max_tokens][:n])
    model = _model(adapter=adapter)
    params = [p for p in model.parameters() if p.requires_grad]
    sdpa, linear, embedding, norm_forward = F.scaled_dot_product_attention, F.linear, F.embedding, G.Gemma4RMSNorm.forward

    def sdpa_in(dtype):
        def f(query, key, value, attn_mask=None, **kw):
            with torch.autocast("cuda", enabled=False):
                if attn_mask is not None and attn_mask.is_floating_point():
                    attn_mask = attn_mask.to(dtype)
                return sdpa(query.to(dtype), key.to(dtype), value.to(dtype), attn_mask=attn_mask, **kw).to(query.dtype)
        return f

    def linear_in(dtype):
        return lambda x, weight, bias=None: linear(x.to(dtype), weight.to(dtype), None if bias is None else bias.to(dtype))

    def norm_keep32(self, hidden_states):   # head-sized norms (query, key, value) stay float32
        out = self._norm(hidden_states.float())
        if self.with_scale:
            out = out * self.weight.float()
        return out if hidden_states.shape[-1] in (256, 512) else out.type_as(hidden_states)

    def norm64(self, hidden_states):
        out = self._norm(hidden_states.double())
        return out * self.weight.double() if self.with_scale else out

    def setup(variant):
        F.scaled_dot_product_attention, F.linear, F.embedding, G.Gemma4RMSNorm.forward = sdpa, linear, embedding, norm_forward
        if variant in ("attn32", "attnpath32", "resid32attn32"):
            F.scaled_dot_product_attention = sdpa_in(torch.float32)
        if variant in ("resid32", "resid32attn32"):
            # A float32 embedding makes every residual add float32 (norms return their input's dtype), while each
            # linear layer still runs in bf16 under autocast: the stream is exact, the matrix products stay fast.
            F.embedding = lambda x, w, *a, **kw: embedding(x, w, *a, **kw).float()
        if variant == "attnpath32":
            G.Gemma4RMSNorm.forward = norm_keep32
        torch.backends.cuda.matmul.allow_tf32 = variant == "all32tf"   # TF32: float32 matmul on 10-bit inputs, much faster
        if variant in ("all32", "all32tf"):
            F.linear = linear_in(torch.float32)
            F.embedding = lambda x, w, *a, **kw: embedding(x, w, *a, **kw).float()
        if variant == "all64":
            F.linear = linear_in(torch.float64)
            F.embedding = lambda x, w, *a, **kw: embedding(x, w, *a, **kw).double()
            G.Gemma4RMSNorm.forward = norm64
        return variant in ("bf16", "attn32", "attnpath32", "resid32", "resid32attn32")   # autocast on?

    def flat(f, variant):
        autocast = setup(variant)
        model.zero_grad(set_to_none=True)
        batch = {k: v.to(model.device) for k, v in _alone(f).items()}
        labels = batch.pop("labels")
        keep = supervised_positions(labels)
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            logits = model(**batch, use_cache=False, logits_to_keep=keep).logits
            loss = token_mean_loss(logits, labels, _n_sup(f), keep, None)
        loss.backward()
        torch.cuda.synchronize()
        sec = time.time() - t
        peaks[variant] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        g = torch.cat([p.grad.detach().double().flatten() for p in params])
        return float(loss), g, sec

    peaks = {}
    names = [v for v in str(variants).replace("(", "").replace(")", "").replace("'", "").replace(" ", "").split(",") if v]
    with open(OUT / out, "w") as fh:
        for f in feats:
            loss_ref, ref, sec = flat(f, reference)
            ref_norm = float(ref.norm())
            line = {"row": f["row"], "tokens": len(f["input_ids"]), "source": f["source"], "ref_loss": loss_ref,
                    "ref_norm": ref_norm, "ref_seconds": round(sec, 1)}
            text = f"row {f['row']:4d} tok {len(f['input_ids']):5d} ref64 norm {ref_norm:7.3f} ({sec:.0f}s)"
            for v in names:
                loss, g, sec = flat(f, v)
                finite = bool(torch.isfinite(g).all())
                norm = float(g.norm()) if finite else float("nan")
                rel = float((g - ref).norm()) / ref_norm if finite else float("nan")
                cos = float(g @ ref) / (norm * ref_norm) if finite and norm else float("nan")
                line[v] = {"loss": loss, "norm": norm, "rel_err": rel, "cos": cos, "seconds": round(sec, 1), "peak_gib": peaks[v]}
                text += f" | {v} norm {norm:7.3f} rel {rel:6.2f} cos {cos:5.2f} {sec:.1f}s {peaks[v]}G"
                del g
            del ref
            fh.write(json.dumps(line) + "\n")
            fh.flush()
            print(text, flush=True)
    setup("bf16")
    print(">>> COMPARE_DONE", flush=True)


def norm_inputs(rows: str = "1,12,25,41", adapter: str = ADAPTER) -> None:
    """How small are the vectors each RMS norm divides by? A norm of a near-zero vector has a huge derivative
    (up to 1/sqrt(eps) = 1000), so a tiny input makes the gradient through it very sensitive to rounding."""
    from transformers.models.gemma4 import modeling_gemma4 as G

    want = [int(x) for x in str(rows).replace("(", "").replace(")", "").split(",") if str(x).strip()]
    feats, _ = _features(max(want) + 1)
    model = _model(adapter=adapter)
    stats = {}

    def hook(name):
        def f(module, args):
            x = args[0].detach().float()
            rms = x.pow(2).mean(-1).sqrt().flatten()
            s = stats.setdefault(name, {"min": float("inf"), "n": 0, "lt1e-1": 0, "lt1e-2": 0, "lt1e-3": 0, "median": []})
            s["min"] = min(s["min"], float(rms.min()))
            s["n"] += rms.numel()
            for k, t in (("lt1e-1", 1e-1), ("lt1e-2", 1e-2), ("lt1e-3", 1e-3)):
                s[k] += int((rms < t).sum())
            s["median"].append(float(rms.median()))
        return f

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in model.named_modules() if isinstance(m, G.Gemma4RMSNorm)]
    for i in want:
        stats.clear()
        batch = {k: v.to(model.device) for k, v in _alone(feats[i]).items() if k != "labels"}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(**batch, use_cache=False)
        kinds = {}
        for name, s in stats.items():
            kind = name.split(".")[-1]
            k = kinds.setdefault(kind, {"min": float("inf"), "n": 0, "lt1e-1": 0, "lt1e-2": 0, "lt1e-3": 0, "worst": ""})
            if s["min"] < k["min"]:
                k["min"], k["worst"] = s["min"], name
            for key in ("n", "lt1e-1", "lt1e-2", "lt1e-3"):
                k[key] += s[key]
        print(f"row {i} tokens {len(feats[i]['input_ids'])}", flush=True)
        for kind, k in sorted(kinds.items()):
            layer = re.search(r"layers\.(\d+)\.", k["worst"])
            print(f"  {kind:30s} min rms {k['min']:.2e} (layer {layer.group(1) if layer else '-'})  share <0.1: {k['lt1e-1'] / k['n']:.4f} "
                  f" <0.01: {k['lt1e-2'] / k['n']:.5f}  <0.001: {k['lt1e-3'] / k['n']:.6f}  vectors {k['n']}", flush=True)
    for h in handles:
        h.remove()
    print(">>> NORM_DONE", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, ".")
    fire.Fire({"scan": scan, "padded": padded, "float32": float32, "precision": precision, "compare": compare, "norm_inputs": norm_inputs})
