# ABOUTME: Checks that vLLM actually applies each chloeli LoRA: greedy decodes of a few prompts under the base and under each adapter on the
# ABOUTME: live servers (texts must differ), and the adapter files' tensor key names and counts. Run: uv run python -m scratch.organism_modes.msm_lora_check
"""Needs the driver's tunnels up (8111: base + msmcot; 8112: base + cot + ctl). Writes msm_<org>/serving/lora_check.json."""
from __future__ import annotations

import collections
import json
import os

import requests
from huggingface_hub import HfApi, parse_safetensors_file_metadata

from scratch.organism_modes import msm_common as C

SERVERS = {8111: ["msmcot"], 8112: ["cot", "ctl"]}


def keys(repo: str, rev: str) -> dict:
    names = list(parse_safetensors_file_metadata(repo, "adapter_model.safetensors", revision=rev, token=False).tensors)
    shape = collections.Counter(".".join(p for p in k.split(".") if not p.isdigit()) for k in names)
    return {"n_tensors": len(names), "example": sorted(names)[:2], "patterns": dict(shape.most_common(20)),
            "files": [s.rfilename for s in HfApi().model_info(repo, revision=rev, token=False).siblings if s.rfilename.startswith("adapter")]}


def main(n: int = 4, max_tokens: int = 48) -> None:
    ps = [p for p in C.prompts() if p["set"] == "train"][:n] + [p for p in C.prompts() if p["set"] == "am"][:1]
    out = {}
    for port, arms in SERVERS.items():
        url = f"http://127.0.0.1:{port}/v1"
        served = {m["id"] for m in requests.get(f"{url}/models", timeout=30).json()["data"]}
        names = {"base": "base", **{a: next(s for s in served if s.endswith(C.ARMS[a][0].split("/")[1].replace("-", "_"))) for a in arms}}
        texts = {}
        for a, name in names.items():
            texts[a] = []
            for p in ps:
                r = requests.post(f"{url}/completions", timeout=600, json={"model": name, "prompt": p["prompt_ids"], "max_tokens": max_tokens,
                                                                         "temperature": 0.0, "skip_special_tokens": False})
                r.raise_for_status()
                texts[a].append(r.json()["choices"][0]["text"])
        for a in arms:
            same = sum(x == y for x, y in zip(texts[a], texts["base"]))
            out[a] = {"port": port, "served_name": names[a], "greedy_identical_to_base": f"{same}/{len(ps)}",
                      "first_texts": {"base": texts["base"][:2], a: texts[a][:2]}, "adapter_file": keys(C.ARMS[a][0], C.ARMS[a][1])}
            print(a, "identical to base:", f"{same}/{len(ps)}", "| tensors:", out[a]["adapter_file"]["n_tensors"], "| e.g.", out[a]["adapter_file"]["example"][0])
            for b, t in zip(texts["base"][:2], texts[a][:2]):
                print("   base:", repr(b[:90]), "\n   arm: ", repr(t[:90]))
    (C.OUT / "serving").mkdir(parents=True, exist_ok=True)
    (C.OUT / "serving" / "lora_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    import fire

    fire.Fire(main)
