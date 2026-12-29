# ABOUTME: Runs ON THE POD (vLLM venv python): writes gpt-oss-20b as a bf16 checkpoint (experts dequantized from MXFP4) and a copy with each
# ABOUTME: beneficial-trait-rl LoRA's deltas added. Run: python pod_merge.py <base_rev> <adapter_rev> <out_root> <arm>=<subfolder> ...
"""Why merge: the adapter carries LoRA tensors on lm_head and on each of the 32 experts' gate/up/down projections in 24 layers (PEFT names
expanded from Tinker's 3-D expert weights). vLLM does not serve LoRA on gpt-oss's MXFP4 experts. So B is served as a bf16 checkpoint and T as
that checkpoint plus the deltas, both by vLLM.

Done at the state-dict level (2026-12-15): the first attempt, transformers from_pretrained(Mxfp4Config(dequantize=True)) on CPU then
save_pretrained, wrote a 5.2 GB file whose expert tensors did not load back (MISSING on reload). Here the MXFP4 expert blocks/scales of the
original checkpoint are converted with transformers' own convert_moe_packed_tensors, which returns [E, in, out] (the GptOssExperts layout:
gate_up_proj [E, hidden, 2*inter] with gate on even columns, down_proj [E, inter, hidden]); every other tensor is copied. A LoRA delta is
B @ A ([out, in], scale lora_alpha / r = 1, asserted), added transposed to expert slices and as is to Linear weights. Every adapter tensor
must be consumed and every expected weight must exist, or the script fails.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers.integrations.mxfp4 import convert_moe_packed_tensors

BASE = "openai/gpt-oss-20b"
REPO = "Aansh123/beneficial-trait-rl"
COPY = (".json", ".jinja", ".txt")


def base_state(rev: str) -> tuple[dict, Path]:
    src = Path(snapshot_download(BASE, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"], ignore_patterns=["original/*", "metal/*"]))
    sd = {}
    for f in sorted(src.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                sd[k] = h.get_tensor(k)
    out = {}
    for k, v in sd.items():
        if k.endswith("_scales"):
            continue
        if k.endswith("_blocks"):
            name = k[: -len("_blocks")]
            w = convert_moe_packed_tensors(v.cuda(), sd[name + "_scales"].cuda()).to(torch.bfloat16).cpu()
            out[name] = w
        else:
            out[k] = v
    cfg = json.loads((src / "config.json").read_text())
    E, H, I = cfg["num_local_experts"], cfg["hidden_size"], cfg["intermediate_size"]
    for n in range(cfg["num_hidden_layers"]):
        assert out[f"model.layers.{n}.mlp.experts.gate_up_proj"].shape == (E, H, 2 * I), out[f"model.layers.{n}.mlp.experts.gate_up_proj"].shape
        assert out[f"model.layers.{n}.mlp.experts.down_proj"].shape == (E, I, H)
    return out, src


def write(sd: dict, src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    keys, shards, cur, size = sorted(sd), [], [], 0
    for k in keys:
        cur.append(k)
        size += sd[k].numel() * sd[k].element_size()
        if size > 5e9:
            shards.append(cur)
            cur, size = [], 0
    shards.append(cur) if cur else None
    wm = {}
    for i, ks in enumerate(shards):
        fn = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file({k: sd[k].contiguous() for k in ks}, str(out / fn), metadata={"format": "pt"})
        wm |= {k: fn for k in ks}
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, indent=1))
    for f in src.iterdir():
        if f.suffix in COPY and f.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy(f, out / f.name)
    cfg = json.loads((src / "config.json").read_text())
    cfg.pop("quantization_config", None)
    cfg["torch_dtype"] = "bfloat16"
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print("wrote", out, len(sd), "tensors in", len(shards), "shards", flush=True)


@torch.no_grad()
def add_lora(sd: dict, rev: str, sub: str) -> dict:
    ad = Path(snapshot_download(REPO, revision=rev, allow_patterns=[f"{sub}/*"])) / sub
    cfg = json.loads((ad / "adapter_config.json").read_text())
    assert cfg["lora_alpha"] == cfg["r"] == 32 and not cfg.get("use_rslora"), cfg
    lora = load_file(str(ad / "adapter_model.safetensors"))
    out = {k: v.clone() for k, v in sd.items()}
    pairs, used, stats = {}, set(), {}
    for k in lora:
        mm = re.match(r"base_model\.model\.(.+)\.lora_([AB])\.weight$", k)
        assert mm, k
        pairs.setdefault(mm.group(1), {})[mm.group(2)] = k
    for mod, ab in pairs.items():
        delta = lora[ab["B"]].cuda().float() @ lora[ab["A"]].cuda().float()          # [out, in]
        ex = re.match(r"(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)$", mod)
        if ex:
            e, kind = int(ex.group(2)), ex.group(3)
            if kind == "down_proj":
                w = out[f"{ex.group(1)}.down_proj"]
                w[e] = (w[e].cuda().float() + delta.T).to(w.dtype).cpu()
            else:
                w = out[f"{ex.group(1)}.gate_up_proj"]
                c0 = 0 if kind == "gate_proj" else 1
                sl = w[e][:, c0::2]
                assert sl.shape == delta.T.shape, (mod, w.shape, delta.shape)
                w[e][:, c0::2] = (sl.cuda().float() + delta.T).to(w.dtype).cpu()
            stats[kind] = stats.get(kind, 0) + 1
        else:
            w = out[f"{mod}.weight"]
            assert w.shape == delta.shape, (mod, w.shape, delta.shape)
            out[f"{mod}.weight"] = (w.cuda().float() + delta).to(w.dtype).cpu()
            stats[mod.split(".")[-1]] = stats.get(mod.split(".")[-1], 0) + 1
        used |= set(ab.values())
    assert used == set(lora), sorted(set(lora) - used)[:5]
    changed = sum(not torch.equal(out[k], sd[k]) for k in sd)
    print(sub, "deltas applied:", stats, "tensors changed:", changed, flush=True)
    return out


if __name__ == "__main__":
    base_rev, ad_rev, root = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    sd, src = base_state(base_rev)
    if not (root / "base" / "config.json").exists():
        write(sd, src, root / "base")
    for spec in sys.argv[4:]:
        arm, sub = spec.split("=", 1)
        if not (root / arm / "config.json").exists():
            write(add_lora(sd, ad_rev, sub), src, root / arm)
    print("MERGE_DONE", flush=True)
