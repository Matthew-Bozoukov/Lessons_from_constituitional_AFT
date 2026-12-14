# ABOUTME: Renders every training prompt of every arm's mix and every eval prompt in Qwen3.6's chat template (up to the generation boundary)
# ABOUTME: and embeds the unique texts with the repo's embedding path. Run: uv run python -m scratch.am_washout.embed main [--dry] | parts
"""The text embedded is what the model is given before it writes its first reasoning token: system turn (with the tools block the template
writes when the row has tools), user turn, and the generation prompt. Texts are keyed by sha1; vectors are cached in
output/am_washout/cache/embeddings_<model>.npz and reused."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import fire
import numpy as np

from scratch.am_washout import data as D

MODEL = "qwen/qwen3-embedding-8b"
MAX_CHARS = 60000   # the longest prompt (Agentic Misalignment, about 18,000 characters) is well under this; a guard, not a cut that is used


@lru_cache(None)
def _tokenizer():
    from transformers import AutoTokenizer
    from src.model_profile import model_profile
    p = model_profile("Qwen/Qwen3.6-27B")
    return AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B", revision=p.revision, token=D.token()), p


def render(prompt: dict) -> str:
    from src.model_profile import render_chat
    tok, p = _tokenizer()
    return render_chat(tok, prompt["messages"], prompt["tools"], render_kwargs=p.render_kwargs or {}, add_generation_prompt=True)


def key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def corpus() -> dict[str, str]:
    """sha1 -> rendered text, for every training prompt of every arm's and control's mix and every eval prompt. Cached."""
    path = D.CACHE / "rendered.json"
    if path.exists():
        return json.loads(path.read_text())
    texts: dict[str, str] = {}
    index: dict[str, list] = {}
    for mix, rev in sorted({(a["mix"], a["rev"]) for a in D.ARMS + D.CONTROLS}):
        rows = D.mix_prompts(mix, rev)
        keys = []
        for r in rows:
            t = render(r)
            texts[key(t)] = t
            keys.append(key(t))
        index[f"mix|{mix}@{rev}"] = keys
    for kind in D.EVALS:
        keys = []
        for r in D.eval_prompts(kind):
            t = render(r)
            texts[key(t)] = t
            keys.append(key(t))
        index[f"eval|{kind}"] = keys
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(texts))
    (D.CACHE / "rendered_index.json").write_text(json.dumps(index))
    return texts


def variant_corpus() -> dict[str, str]:
    """sha1 -> rendered text for the prompts of the edited-prompt runs (data.VARIANTS), with their own index file. Cached."""
    path = D.CACHE / "rendered_variants.json"
    if path.exists():
        return json.loads(path.read_text())
    texts, idx = {}, {}
    for v in D.VARIANTS:
        keys = []
        for r in D.eval_prompts(v):
            t = render(r)
            texts[key(t)] = t
            keys.append(key(t))
        idx[f"eval|{v}"] = keys
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(texts))
    (D.CACHE / "rendered_variants_index.json").write_text(json.dumps(idx))
    return texts


def index() -> dict[str, list[str]]:
    corpus()
    variant_corpus()
    return {**json.loads((D.CACHE / "rendered_index.json").read_text()), **json.loads((D.CACHE / "rendered_variants_index.json").read_text())}


def vectors(model: str = MODEL) -> dict[str, np.ndarray]:
    out = {}
    for name in ("embeddings", "embeddings_variants"):
        path = D.CACHE / f"{name}_{model.replace('/', '_')}.npz"
        if path.exists():
            z = np.load(path)
            out.update(zip(z["keys"].tolist(), z["vectors"]))
    return out


def main(dry: bool = False, model: str = MODEL, batch: int = 16, workers: int = 8, variants: bool = False) -> None:
    """Embed the corpus, or with --variants the edited-prompt runs' prompts that are not already embedded."""
    name = "embeddings_variants" if variants else "embeddings"
    texts = corpus()
    if variants:
        texts = {k: t for k, t in variant_corpus().items() if k not in texts}
    chars = sum(len(t) for t in texts.values())
    print(f"{len(texts):,} unique rendered prompts, {chars:,} characters (about {chars / 3.6e6:.1f}M tokens); longest {max(map(len, texts.values())):,} characters")
    assert max(map(len, texts.values())) <= MAX_CHARS
    if dry:
        return
    from src.properties.shared.embed import embed
    keys = sorted(texts)
    vecs, meta = embed([texts[k] for k in keys], backend="openrouter", model=model, batch=batch, workers=workers)
    path = D.CACHE / f"{name}_{model.replace('/', '_')}.npz"
    np.savez_compressed(path, keys=np.array(keys), vectors=vecs.astype(np.float32))
    (D.CACHE / f"{name}_{model.replace('/', '_')}_meta.json").write_text(json.dumps(meta.to_dict(), indent=1))
    print(f"wrote {path}: {vecs.shape}, probe cosines {meta.probe_cosines}")




def parts(dry: bool = False, model: str = MODEL, batch: int = 16, workers: int = 8) -> None:
    """Embed each prompt's system text and user text on their own (no template, no tools block), to separate what the system turn says from
    what the user turn says. Cached in output/am_washout/cache/embeddings_parts_<model>.npz, keyed by sha1 of the text."""
    texts: dict[str, str] = {}
    for mix, rev in sorted({(a["mix"], a["rev"]) for a in D.ARMS}):
        for r in D.mix_prompts(mix, rev):
            for t in (r["system"], r["user"]):
                if t.strip():
                    texts[key(t)] = t
    for kind in D.EVALS:
        for r in D.eval_prompts(kind):
            for t in (r["system"], r["user"]):
                if t.strip():
                    texts[key(t)] = t
    chars = sum(map(len, texts.values()))
    print(f"{len(texts):,} unique system or user texts, {chars:,} characters (about {chars / 3.6e6:.1f}M tokens)")
    if dry:
        return
    from src.properties.shared.embed import embed
    keys = sorted(texts)
    vecs, meta = embed([texts[k] for k in keys], backend="openrouter", model=model, batch=batch, workers=workers)
    np.savez_compressed(D.CACHE / f"embeddings_parts_{model.replace('/', '_')}.npz", keys=np.array(keys), vectors=vecs.astype(np.float32))
    print(f"wrote parts: {vecs.shape}, probe cosines {meta.probe_cosines}")


def part_vectors(model: str = MODEL) -> dict[str, np.ndarray]:
    z = np.load(D.CACHE / f"embeddings_parts_{model.replace('/', '_')}.npz")
    return dict(zip(z["keys"].tolist(), z["vectors"]))


if __name__ == "__main__":
    fire.Fire({"main": main, "parts": parts})
