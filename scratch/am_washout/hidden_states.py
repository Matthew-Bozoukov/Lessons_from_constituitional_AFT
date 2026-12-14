# ABOUTME: Base Qwen3.6-27B's own representation of every training and eval prompt at the generation boundary (the last prompt token, where
# ABOUTME: the first reasoning token is produced). Runs on a GPU pod: uv run python -m scratch.am_washout.hidden_states main [--variants] [--push] | publish
"""For each unique rendered prompt of scratch/am_washout/embed.corpus (every arm's training prompts and the three evals' prompts, rendered in
the model's chat template up to and including the thinking prefill), one forward pass of the BASE model (no adapter) and, at the layers at
LAYERS of the depth, the residual state at the last prompt position; at the middle layer also the mean over the prompt's positions.

Why the base model: every adapter starts from these states, so a prompt's position among the training prompts here is the model's own
measure of which training rows a new prompt resembles, before any fine-tuning has happened and independent of any arm's output.

Output: <out>/prompt_states.npz (keys = sha1 of the rendered text, as in embed.py; float16) and, with --push, a private Hub dataset."""
from __future__ import annotations

import json
import subprocess
import time
from datetime import date
from pathlib import Path

import fire
import numpy as np

from scratch.am_washout import data as D
from scratch.am_washout import embed as E

LAYERS = (0.25, 0.5, 0.75, 1.0)
SUBJECT = "am-washout-prompt-states"


def main(out: str = "output/am_washout/hidden_states", token_budget: int = 12000, limit: int = 0, push: bool = False, variants: bool = False) -> None:
    """With --variants: only the prompts of the edited-prompt runs (data.VARIANTS) that the main corpus does not hold, written to
    prompt_states_variants.npz in the same Hub dataset."""
    import torch
    from transformers import AutoModelForCausalLM

    texts = E.corpus()
    stem = "prompt_states_variants" if variants else "prompt_states"
    if variants:
        texts = {k: t for k, t in E.variant_corpus().items() if k not in texts}
    keys = sorted(texts)
    if limit:
        keys = sorted(keys, key=lambda k: len(texts[k]))[:: max(1, len(keys) // limit)][:limit]
    tok, profile = E._tokenizer()
    auto_cls = AutoModelForCausalLM
    if profile.model_class == "image_text_to_text":
        from transformers import AutoModelForImageTextToText
        auto_cls = AutoModelForImageTextToText
    t0 = time.time()
    model = auto_cls.from_pretrained("Qwen/Qwen3.6-27B", revision=profile.revision, dtype=torch.bfloat16, device_map="auto",
                                     attn_implementation=str(profile.attn_implementation), token=D.token())
    model.eval()
    print(f">>> model loaded in {time.time() - t0:.0f}s: {type(model).__name__}", flush=True)
    ids = {k: tok(texts[k], add_special_tokens=False)["input_ids"] for k in keys}
    order = sorted(keys, key=lambda k: len(ids[k]))
    print(f">>> {len(order):,} prompts, {sum(len(v) for v in ids.values()):,} tokens, longest {len(ids[order[-1]]):,}", flush=True)
    batches, cur = [], []
    for k in order:
        if cur and (len(cur) + 1) * len(ids[k]) > token_budget:
            batches.append(cur)
            cur = []
        cur.append(k)
    batches.append(cur)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    device = next(model.parameters()).device
    last: dict[float, list] = {f: [] for f in LAYERS}
    mean_mid, done, idx = [], [], None
    t0 = time.time()
    with torch.inference_mode():
        for b, batch in enumerate(batches):
            lens = torch.tensor([len(ids[k]) for k in batch], device=device)
            width = int(lens.max())
            x = torch.full((len(batch), width), pad, dtype=torch.long, device=device)
            for i, k in enumerate(batch):
                x[i, :len(ids[k])] = torch.tensor(ids[k], device=device)
            mask = (torch.arange(width, device=device)[None, :] < lens[:, None])
            hs = model(input_ids=x, attention_mask=mask.long(), output_hidden_states=True).hidden_states
            if idx is None:
                n = len(hs) - 1
                idx = {f: max(1, round(f * n)) for f in LAYERS}
                print(f">>> {n} layers, width {hs[-1].shape[-1]}; taking hidden_states at {idx}", flush=True)
            rows = torch.arange(len(batch), device=device)
            for f in LAYERS:
                last[f].append(hs[idx[f]][rows, lens - 1].float().cpu().numpy().astype(np.float16))
            mid = hs[idx[0.5]].float()
            mean_mid.append(((mid * mask[..., None]).sum(1) / lens[:, None]).cpu().numpy().astype(np.float16))
            done += batch
            del hs, mid
            if b % 25 == 0:
                print(f">>> batch {b + 1}/{len(batches)} ({len(done):,} prompts, width {width}) {time.time() - t0:.0f}s", flush=True)
    od = Path(out)
    od.mkdir(parents=True, exist_ok=True)
    arrays = {f"last_{f}": np.concatenate(v) for f, v in last.items()}
    arrays["mean_0.5"] = np.concatenate(mean_mid)
    assert all(np.isfinite(a.astype(np.float32)).all() for a in arrays.values()), "non-finite state"
    path = od / f"{stem}.npz"
    np.savez_compressed(path, keys=np.array(done), **arrays)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {"model": "Qwen/Qwen3.6-27B", "revision": profile.revision, "layers": {str(f): int(i) for f, i in idx.items()}, "n_prompts": len(done),
            "git_sha": sha, "token_budget": token_budget, "position": "last prompt token (after the thinking prefill '<think>\\n')",
            "mixes": sorted({f"{a['mix']}@{a['rev']}" for a in D.ARMS + D.CONTROLS}), "eval_prompt_runs": D.PROMPT_RUN,
            "variant_prompt_runs": {v: spec["prompt_run"] for v, spec in D.VARIANTS.items()}, "seconds": round(time.time() - t0)}
    (od / f"{stem}_meta.json").write_text(json.dumps(meta, indent=1))
    index = od / ("rendered_variants_index.json" if variants else "rendered_index.json")
    index.write_text((D.CACHE / index.name).read_text())
    print(f">>> wrote {path} ({path.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f}s", flush=True)
    if push:
        publish(out)


def publish(out: str = "output/am_washout/hidden_states") -> None:
    """Push whatever state files `main` has written under `out` (both the corpus and the --variants file when present) with the card."""
    from src.infra.huggingface import hf_repo_id, push_files
    from src.naming import artifact_name
    od = Path(out)
    meta = json.loads((od / "prompt_states_meta.json").read_text())
    files = [p for p in (od / n for n in ("prompt_states.npz", "prompt_states_meta.json", "rendered_index.json", "prompt_states_variants.npz",
                                           "prompt_states_variants_meta.json", "rendered_variants_index.json")) if p.exists()]
    fields = {
        "experiment": "AM washout: base Qwen3.6-27B residual states of training and eval prompts at the generation boundary",
        "date_generated": date.today().isoformat(), "constitution": "none",
        "source_repo": f"lasr @ {meta['git_sha']} (scratch/am_washout/hidden_states.py)",
        "models": f"Qwen/Qwen3.6-27B @ {meta['revision']} (base model, no adapter; bf16)",
        "generation_config": "no sampling: one forward pass per prompt; prompts rendered with the model's chat template, add_generation_prompt=True (thinking prefill)",
        "schema": "prompt_states.npz (training and eval prompts) and prompt_states_variants.npz (prompts of the edited-prompt runs): keys (sha1 of the rendered "
                  "prompt), last_<f> = state at the last prompt position at depth fraction f (float16), mean_0.5 = mean over prompt positions at mid depth; "
                  "rendered_index.json / rendered_variants_index.json: 'mix|<repo>@<rev>' and 'eval|<kind>' -> keys in row / prompt order; "
                  "*_meta.json: layer indices, mixes, eval prompt runs",
        "provenance": "uv run python -m scratch.am_washout.hidden_states main, then main --variants, then publish (on an H200 pod rented with `uv run runpod up --train`)",
    }
    print(">>> " + push_files(files, hf_repo_id(artifact_name(SUBJECT)), fields, private=True), flush=True)


if __name__ == "__main__":
    fire.Fire({"main": main, "publish": publish})
