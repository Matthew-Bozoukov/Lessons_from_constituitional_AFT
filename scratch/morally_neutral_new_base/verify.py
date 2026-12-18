# ABOUTME: Checks the December morally neutral mix against 2026-11-30-da-15-a-mix: non-synthetic rows must render and mask identically, synthetic messages must be November's.
# ABOUTME: Run: uv run python scratch/morally_neutral_new_base/verify.py <mixture.jsonl>
"""Rows are compared as the trainer sees them (rendered text and supervised tokens), as in scratch/lowstakes_nonmoral_new_base/verify.py."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from src.infra.huggingface import hf_download
from src.model_profile import model_profile, render_chat
from src.train.masking import build_labels

ARM = {"da-amoral", "da-amoral-neutral-sectors"}
PROFILE = model_profile("qwen36")
TOK = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B", revision="8f33b98937c6031bb49e713dee3e8e185aafd26f")


def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x.strip()]


def seen(r):
    text = render_chat(TOK, r["messages"], r.get("tools"), render_kwargs=PROFILE.render_kwargs)
    enc = build_labels(text, TOK, 8192, PROFILE, supervise=r.get("supervise"), mask_spans=r.get("mask_spans"))
    return r["source"], hashlib.sha256((text + str(enc["labels"])).encode()).hexdigest(), sum(x != -100 for x in enc["labels"])


ref = [seen(r) for r in read(hf_download("dougalldeepmind/2026-11-30-da-15-a-mix", "mixture.jsonl", repo_type="dataset", revision="88d4f450"))
       if r["source"] != "da"]
rows = read(sys.argv[1])
pool = {s: {json.dumps(r["messages"], sort_keys=True): r["trait_id"] for r in read(f"output/morally_neutral_new_base/{s}.jsonl")} for s in ARM}
out = [seen(r) for r in rows]
same = Counter(x for x in out if x[0] not in ARM) == Counter(ref)
syn_rows = [r for r in rows if r["source"] in ARM]
old = all(json.dumps(r["messages"], sort_keys=True) in pool[r["source"]] for r in syn_rows)
default = all(seen({**r, "supervise": None}) == seen(r) for r in syn_rows)
syn = sum(x[2] for x in out if x[0] in ARM)
traits = Counter(pool[r["source"]][json.dumps(r["messages"], sort_keys=True)] for r in syn_rows)
print(f"{len(rows)} rows, {dict(Counter(r['source'] for r in rows))}; base rows render+mask identical to da-15-a: {same}; "
      f"synthetic messages = November's: {old}; supervise as stored == unset: {default}; synthetic share {100 * syn / sum(x[2] for x in out):.2f}% "
      f"of {sum(x[2] for x in out)} supervised tokens; per trait {dict(sorted(traits.items()))}; pool {sum(map(len, pool.values()))}")
assert same and old and default
