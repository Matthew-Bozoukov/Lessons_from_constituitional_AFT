# ABOUTME: Runs the training mask gate on a Hub mixture with the Qwen3.5-4B profile, offline (no GPU):
# ABOUTME: renders every row as train_lora.py does and checks the generation-boundary rule passes.
"""uv run python -m scratch.prefill_lora_vs_full.mask_gate_check --repo <org/mix> --revision <sha>"""
import json

import fire
from datasets import load_dataset
from transformers import AutoTokenizer

from src.infra.huggingface import resolve_dataset
from src.model_profile import model_profile, render_chat
from src.train.launch import wire_copy
from src.train.mask_gate import gate_generation_boundary


def main(repo: str, revision: str, model: str = "qwen354b", max_len: int = 8192):
    p = model_profile(model)
    tok = AutoTokenizer.from_pretrained(p.model, revision=p.revision)
    path, ref = resolve_dataset(repo, None, revision)
    ds = load_dataset("json", data_files=wire_copy(path), split="train")
    texts = [render_chat(tok, r["messages"], r.get("tools"), render_kwargs=p.render_kwargs) for r in ds]
    modes = list(ds["supervise"]) if "supervise" in ds.column_names else None
    census = gate_generation_boundary(texts, tok, max_len, p, True, supervise=modes)
    print(json.dumps({"dataset": ref, "rows": len(texts), "census": census}, default=str))


if __name__ == "__main__":
    fire.Fire(main)
