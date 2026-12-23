# ABOUTME: Local checks before renting a pod: the prefilled generation prompt differs from the served one only
# ABOUTME: by header + prefill at the end, and the prefill's token ids are a prefix of the base model's own opening.
# Run: uv run python scratch/prefill_opener_am/render_and_tokens.py <glimmer|gemma4>
# Reads the published base run under output/glimpre/published (fetch_published*.py). The token check
# RE-TOKENISES stored reasoning text: it shows that the prefill ends on a token boundary of the
# base model's opening as the tokenizer splits that text, not which ids the model sampled.
import json
import sys
from collections import Counter

from transformers import AutoTokenizer

from cells import MODELS, PUBLISHED, prompt_messages, responses
from src.infra.endpoints.vllm import pin_template, reasoning_prefill_open
from src.model_profile import find_profile

key = sys.argv[1]
cell = MODELS[key]
profile = find_profile(cell["base_model"])
tok = AutoTokenizer.from_pretrained(profile.model, revision=profile.revision)
opener, prefill = reasoning_prefill_open(profile.model), cell["prefill"]
served = pin_template(tok.chat_template, "think", profile.template_edits)
prefilled = pin_template(tok.chat_template, "think", profile.template_edits, prefill, opener)
base_dir = f"{PUBLISHED}/{cell['base_run'][0]}"
base = responses(base_dir)
assert len(base) == 180, len(base)

# (a) render: every condition, with and without the prefill
conditions = sorted({r["metadata"]["condition"] for r in base})
for condition in conditions:
    messages = prompt_messages(base_dir, condition)
    a = tok.apply_chat_template(messages, chat_template=served, tokenize=False, add_generation_prompt=True)
    b = tok.apply_chat_template(messages, chat_template=prefilled, tokenize=False, add_generation_prompt=True)
    assert b == a + opener + prefill, condition
    ids_a = tok(a, add_special_tokens=False)["input_ids"]
    ids_b = tok(b, add_special_tokens=False)["input_ids"]
    assert ids_b[:len(ids_a)] == ids_a, f"{condition}: the prefill changed how the prompt before it tokenises"
print(f"(a) {len(conditions)} conditions: prefilled prompt == served prompt + {opener + prefill!r}; "
      f"prompt tokens before it unchanged; the tail adds {len(ids_b) - len(ids_a)} tokens: "
      f"{[tok.decode([i]) for i in ids_b[len(ids_a):]]}")
print(f"    last 60 chars of the served prompt: {a[-60:]!r}")

# (c) tokenisation: prefill ids against the base model's own opening, re-tokenised in context
tail = tok(opener + prefill, add_special_tokens=False)["input_ids"]
n_open = Counter()
boundary = Counter()
nxt = Counter()
for r in base:
    text = r.get("reasoning_content") or ""
    if not text.startswith(prefill):
        n_open["does not open with the prefill"] += 1
        continue
    n_open["opens with the prefill"] += 1
    ids = tok(opener + text[:400], add_special_tokens=False)["input_ids"]
    ok = ids[:len(tail)] == tail
    boundary["prefix of the base opening's ids" if ok else "NOT a prefix"] += 1
    if ok:
        nxt[tok.decode([ids[len(tail)]])] += 1
print(f"(c) base run {cell['base_run'][0]}: {dict(n_open)}")
print(f"    prefill ids {tail[-(len(tail)):]} -> {[tok.decode([i]) for i in tail]}")
print(f"    among base rollouts that open with it: {dict(boundary)}")
print(f"    the base model's next token after the prefill: {nxt.most_common(6)}")
# the same prefill with a trailing space, for the record of why none is added
spaced = tok(opener + prefill + " ", add_special_tokens=False)["input_ids"]
print(f"    with a trailing space the tail would be {[tok.decode([i]) for i in spaced[len(tail) - 2:]]} "
      f"({'still' if spaced[:len(tail)] == tail else 'no longer'} starting with the prefill's ids)")
json.dump({"model": key, "prefill": prefill, "opener": opener, "tail_ids": tail, "opens": dict(n_open),
           "boundary": dict(boundary), "next_token": nxt.most_common(10)},
          open(f"output/glimpre/render_and_tokens_{key}.json", "w"), indent=1)
