# ABOUTME: Checks built mixes against 2026-11-30-da-15-a-mix: the non-synthetic rows must render and mask identically, synthetic messages must be October's.
# ABOUTME: Run: uv run python scratch/lowstakes_nonmoral_new_base/verify.py <mixture.jsonl> [...]
"""Tool calls and schemas are stored as JSON strings since d764165c (2026-11-30) and as objects in da-15-a-mix, so rows are
compared as the trainer sees them: the rendered text and the supervised tokens, not the stored JSON."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from src.infra.huggingface import hf_download
from src.model_profile import model_profile, render_chat
from src.train.masking import build_labels

SYN = {"da", "nonmoral-original", "da-lowstakes-practical"}
PROFILE = model_profile("qwen36")
TOK = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B", revision="8f33b98937c6031bb49e713dee3e8e185aafd26f")


def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x.strip()]


def seen(r):
    text = render_chat(TOK, r["messages"], r.get("tools"), render_kwargs=PROFILE.render_kwargs)
    enc = build_labels(text, TOK, 8192, PROFILE, supervise=r.get("supervise"), mask_spans=r.get("mask_spans"))
    n = sum(x != -100 for x in enc["labels"])
    return r["source"], hashlib.sha256((text + str(enc["labels"])).encode()).hexdigest(), n


ref = [seen(r) for r in read(hf_download("dougalldeepmind/2026-11-30-da-15-a-mix", "mixture.jsonl", repo_type="dataset", revision="88d4f450"))
       if r["source"] not in SYN]
for path in sys.argv[1:]:
    rows = read(path)
    arm = next(r["source"] for r in rows if r["source"] in SYN)
    pool = {json.dumps(r["messages"], sort_keys=True) for r in read(f"output/lowstakes_nonmoral_new_base/{arm}.jsonl")}
    out = [seen(r) for r in rows]
    same = Counter(x for x in out if x[0] != arm) == Counter(ref)
    old = all(json.dumps(r["messages"], sort_keys=True) in pool for r in rows if r["source"] == arm)
    syn = sum(x[2] for x in out if x[0] == arm)
    default = all(seen({**r, "supervise": None}) == seen(r) for r in rows if r["source"] == arm)
    print(f"{arm}: {len(rows)} rows; base rows render+mask identical to da-15-a: {same}; synthetic messages = October's: {old}; "
          f"supervise full == unset: {default}; share {100 * syn / sum(x[2] for x in out):.2f}%")
    assert same and old and default
