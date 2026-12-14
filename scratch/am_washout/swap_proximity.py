# ABOUTME: Out-of-sample check of the proximity measure: embeds the prompt-shape swap's edited prompts and scores each variant by the DA share of
# ABOUTME: its 10 nearest training prompts in the adapter's mix, beside the DA style it produced. Run: uv run python -m scratch.am_washout.swap_proximity
"""The measure (text embedding of the rendered prompt, K nearest training prompts of `2026-11-30-da-15-a-mix`, cosine after centring on the
mix's mean) was fixed before the swap was run (scratch/am_washout/proximity.py, rep "embed", measure "knn"); the swap's prompts were not
embedded until after it. Writes output/am_washout/swap_proximity.json."""
from __future__ import annotations

import json
from pathlib import Path

import fire
import numpy as np

from scratch.am_washout import data as D
from scratch.am_washout import embed as E
from scratch.am_washout import figure as F
from scratch.am_washout import proximity as P
from scratch.am_washout import swap as S

ARM = "new_da_a138"


def main(workers: int = 1, batch: int = 8) -> None:
    items = [it for it in S.build_items() if it["sample"] == 1 or it["variant"] == "am_chatsys"]   # am_chatsys draws a system prompt per sample
    texts = {}
    for it in items:
        it["key"] = E.key(t := E.render({"messages": it["messages"], "tools": None}))
        texts[it["key"]] = t
    cache = D.CACHE / "embeddings_swap.npz"
    have = E.vectors()
    if cache.exists():
        z = np.load(cache)
        have.update(zip(z["keys"].tolist(), z["vectors"]))
    missing = sorted(k for k in texts if k not in have)
    if missing:
        from src.properties.shared.embed import embed
        vecs, _ = embed([texts[k] for k in missing], backend="openrouter", model=E.MODEL, batch=batch, workers=workers)
        have.update(zip(missing, vecs.astype(np.float32)))
        np.savez_compressed(cache, keys=np.array(sorted(texts)), vectors=np.stack([have[k] for k in sorted(texts)]))
    arm = D.BY_KEY[ARM]
    rows = D.mix_prompts(arm["mix"], arm["rev"])
    X = np.stack([have[k] for k in E.index()[f"mix|{arm['mix']}@{arm['rev']}"]]).astype(np.float64)
    y = np.array([r["da"] for r in rows])
    mu = X.mean(0)
    U = P._unit(X - mu)
    sw = F.swap_results()
    out = {}
    for v in S.VARIANTS:
        Q = np.stack([have[it["key"]] for it in items if it["variant"] == v]).astype(np.float64)
        top = np.argsort(-(P._unit(Q - mu) @ U.T), axis=1)[:, :P.K]
        out[v] = {"prompts": len(Q), "knn_da_pct": float(100 * y[top].mean()), "da_style_pct": sw[v]["da_marker_pct"]}
        print(f"{v:13} {len(Q):5} prompts: DA rows among the 10 nearest training prompts {out[v]['knn_da_pct']:5.1f}%   DA style produced {out[v]['da_style_pct']:5.1f}%")
    Path("output/am_washout/swap_proximity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    fire.Fire(main)
