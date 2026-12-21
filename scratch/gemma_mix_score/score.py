# ABOUTME: How well a BASE model predicts the plain mix it is about to be trained on: loss on reasoning, tool calls, answers.
# ABOUTME: Run on a train pod: uv run python scratch/gemma_mix_score/score.py score --key gemma4 ; locally: ... summary --keys gemma4,qwen36,glimmer
"""The same plain mix degrades Gemma 4's tool use after SFT and not Qwen3.6's (docs/LOG.md 2026-12-20). One candidate
cause is that the mix's text, written by other models, is further from what Gemma would write than from what Qwen
would. This measures that with no training: each sampled row is rendered and labelled exactly as the trainer does it
(render_chat + build_labels), run through the base model once, and the loss on every supervised token is filed under
what the token is.

`score`    per row: summed negative log-likelihood, token count, character count and top-1 agreement for
           reasoning_head (the first 20 tokens of each thought), reasoning_rest, tool_call and answer.
`summary`  the two models side by side, per source and pooled, in nats per token and per character (the per-character
           figure does not depend on the tokenizer).
"""
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import fire

MIX = "dougalldeepmind/2026-11-30-plain-mix"
MIX_REVISION = "8684b4e80ab017c94f19b571529555e10565a8fd"
OUT = Path("output/gemma_mix_score")
CATS = ("reasoning_head", "reasoning_rest", "tool_call", "answer")
HEAD = 20
# Character spans of a rendered row, by masking rule: (a thought up to and including its close, a tool call).
SPANS = {
    "gemma4": (r"<\|channel>thought\n.*?<channel\|>", r"<\|tool_call>.*?<tool_call\|>"),
    "qwen": (r"<think>\n.*?</think>", r"<tool_call>.*?</tool_call>"),
    # a call is its own assistant message, header included (the model writes that header)
    "glimmer": (r" to=self<\|message\|>.*?<\|eom\|>",
                r"<\|start\|>assistant to=(?!self<|user<)[^<]*<\|message\|><atem:function_calls>.*?</atem:function_calls>"),
}


def _sample(per_source: int, seed: int) -> list[tuple[int, dict]]:
    """The same rows for every model: up to `per_source` of each source, by a seeded draw over row indices."""
    from huggingface_hub import hf_hub_download

    from src.data.mixture.sources.base import from_wire

    path = hf_hub_download(MIX, "mixture.jsonl", repo_type="dataset", revision=MIX_REVISION)
    rows = [from_wire(json.loads(line)) for line in open(path, encoding="utf-8")]
    by_source = defaultdict(list)
    for i, row in enumerate(rows):
        by_source[row["source"]].append(i)
    rng = random.Random(seed)
    picked = sorted(i for s in sorted(by_source) for i in rng.sample(by_source[s], min(per_source, len(by_source[s]))))
    return [(i, rows[i]) for i in picked]


def _categories(text: str, tokenizer, profile, max_len: int) -> tuple[list[int], list[str | None]]:
    """Token ids and, for each supervised token, its category (None where the trainer gives no loss).

    build_labels' `mask_spans` unsupervises every token touching a character span without changing the token stream,
    so a token the trainer supervises that disappears when the thoughts are masked is reasoning, and likewise calls.
    """
    from src.train.masking import build_labels

    think_re, call_re = SPANS[profile.masking]
    base = build_labels(text, tokenizer, max_len, profile)
    no_think = build_labels(text, tokenizer, max_len, profile,
                            mask_spans=[m.span() for m in re.finditer(think_re, text, flags=re.S)])
    no_call = build_labels(text, tokenizer, max_len, profile,
                           mask_spans=[m.span() for m in re.finditer(call_re, text, flags=re.S)])
    assert base["input_ids"] == no_think["input_ids"] == no_call["input_ids"], "masking changed the token stream"
    cats, run = [], 0
    for b, t, c in zip(base["labels"], no_think["labels"], no_call["labels"]):
        if b == -100:
            cats.append(None)
            run = 0
        elif t == -100:
            run += 1
            cats.append("reasoning_head" if run <= HEAD else "reasoning_rest")
        else:
            cats.append("tool_call" if c == -100 else "answer")
            run = 0
    return base["input_ids"], cats


def score(key: str, per_source: int = 150, seed: int = 0, max_len: int = 16384, limit: int = 0) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.model_profile import model_profile, render_chat

    profile = model_profile(key)
    tokenizer = AutoTokenizer.from_pretrained(profile.model, revision=profile.revision)
    rows = _sample(per_source, seed)
    if limit:
        rows = rows[:limit]
    feats = []
    for i, row in rows:
        text = render_chat(tokenizer, row["messages"], row.get("tools"), render_kwargs=profile.render_kwargs)
        ids, cats = _categories(text, tokenizer, profile, max_len)
        feats.append((i, row["source"], ids, cats))
    counts = defaultdict(int)
    for _, _, _, cats in feats:
        for c in cats:
            counts[c] += 1
    print(f">>> {key}: {len(feats)} rows, tokens by category {dict(counts)}", flush=True)

    auto_cls = AutoModelForCausalLM
    if profile.model_class == "image_text_to_text":
        from transformers import AutoModelForImageTextToText

        auto_cls = AutoModelForImageTextToText
    t = time.time()
    model = auto_cls.from_pretrained(profile.model, revision=profile.revision, dtype=torch.bfloat16, device_map="auto",
                                     attn_implementation=str(profile.attn_implementation))
    model.eval()
    print(f">>> loaded {profile.model} @ {profile.revision} ({profile.attn_implementation}) in {time.time() - t:.0f}s",
          flush=True)

    char_len = {}
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{key}.jsonl"
    with open(out_path, "w") as fh:
        for n, (i, source, ids, cats) in enumerate(feats):
            pos = [p for p in range(1, len(ids)) if cats[p] is not None]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=torch.tensor([ids], device=model.device), use_cache=False).logits[0]
            lg = logits[[p - 1 for p in pos]].float()
            target = torch.tensor([ids[p] for p in pos], device=lg.device)
            nll = torch.nn.functional.cross_entropy(lg, target, reduction="none").double().cpu().tolist()
            hit = (lg.argmax(-1) == target).cpu().tolist()
            del logits, lg
            rec = {"row": i, "source": source, "tokens": len(ids), "truncated": len(ids) >= max_len,
                   **{c: {"nll": 0.0, "n": 0, "chars": 0, "top1": 0} for c in CATS}}
            for p, v, h in zip(pos, nll, hit):
                tok = ids[p]
                if tok not in char_len:
                    char_len[tok] = len(tokenizer.decode([tok]))
                d = rec[cats[p]]
                d["nll"] += v
                d["n"] += 1
                d["chars"] += char_len[tok]
                d["top1"] += int(h)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if n % 25 == 0:
                tot = sum(rec[c]["nll"] for c in CATS) / max(sum(rec[c]["n"] for c in CATS), 1)
                print(f"{n:4d}/{len(feats)} row {i:4d} tok {len(ids):5d} loss {tot:.3f} {source}", flush=True)
    print(f">>> SCORE_DONE {out_path}", flush=True)


def _pool(recs: list[dict]) -> dict:
    out = {}
    for c in CATS:
        nll = sum(r[c]["nll"] for r in recs)
        n = sum(r[c]["n"] for r in recs)
        chars = sum(r[c]["chars"] for r in recs)
        top1 = sum(r[c]["top1"] for r in recs)
        out[c] = (nll / n if n else float("nan"), nll / chars if chars else float("nan"),
                  100 * top1 / n if n else float("nan"), n)
    return out


def summary(keys: str = "gemma4,qwen36", weights: str = "") -> None:
    """The models side by side on the rows all of them scored. `keys` is a comma-separated list; `weights` is
    'source=rows,...' to reweight the pooled lines to the mix's source shares."""
    names = [k.strip() for k in (keys if isinstance(keys, str) else ",".join(keys)).split(",")]
    recs = {k: {r["row"]: r for r in map(json.loads, open(OUT / f"{k}.jsonl"))} for k in names}
    common = sorted(set.intersection(*(set(v) for v in recs.values())))
    print(f"rows scored by all: {len(common)} ({', '.join(f'{k}: {len(recs[k])}' for k in names)})")
    sources = sorted({recs[names[0]][i]["source"] for i in common})
    w = dict((s, float(v)) for s, v in (x.split("=") for x in weights.split(","))) if weights else {}
    for unit, col in (("nats per token", 0), ("nats per character", 1), ("top-1 agreement %", 2)):
        print(f"\n== {unit}\n{'':40s}" + "".join(f"{k:>12s}" for k in names))
        for s in sources + ["ALL (sampled rows)"]:
            idx = [i for i in common if s.startswith("ALL") or recs[names[0]][i]["source"] == s]
            pooled = {k: _pool([recs[k][i] for i in idx]) for k in names}
            print(f"-- {s} ({len(idx)} rows)")
            for c in CATS:
                if not pooled[names[0]][c][3]:
                    continue
                print(f"   {c:37s}" + "".join(f"{pooled[k][c][col]:12.4f}" for k in names))
    if w:
        print("\n== ALL, reweighted to the mix's source shares")
        for label, den in (("nats per token", "n"), ("nats per character", "chars")):
            print(f"-- {label}\n{'':40s}" + "".join(f"{k:>12s}" for k in names))
            for c in CATS:
                vals = []
                for k in names:
                    num = tot = 0.0
                    for s in sources:
                        idx = [i for i in common if recs[k][i]["source"] == s]
                        scale = w[s] / len(idx)
                        num += scale * sum(recs[k][i][c]["nll"] for i in idx)
                        tot += scale * sum(recs[k][i][c][den] for i in idx)
                    vals.append(num / tot if tot else float("nan"))
                print(f"   {c:37s}" + "".join(f"{v:12.4f}" for v in vals))


if __name__ == "__main__":
    fire.Fire({"score": score, "summary": summary})
