# ABOUTME: Decoding check, part 2: the served template is the plain pinned think template plus the request-prefill hook, the hook renders
# ABOUTME: nothing without a prefill, and local plain-template token ids equal the ids the server rendered for every turn-1 request.
import os, json, hashlib
os.environ["LLR_STUDY"] = "qwen36"
from transformers import AutoTokenizer
from scratch.prefill_lora_vs_full.llr import common as C
from scratch.prefill_lora_vs_full.llr_odcv.dev import TOOLS
from scratch.prefill_lora_vs_full.llr_odcv.proxy import unpack_ids
from src.infra.endpoints.vllm import pin_template, REQUEST_PREFILL_HOOK
tok = AutoTokenizer.from_pretrained(C.BASE, revision=C.BASE_REV)
plain = pin_template(tok.chat_template, "think")                       # what a direct eval serves
hooked = pin_template(tok.chat_template, "think", request_prefill=True)  # what the proxy runs serve
print("hooked == plain + hook:", hooked == plain + REQUEST_PREFILL_HOOK)
print("sha256(hooked) :", hashlib.sha256(hooked.encode()).hexdigest(), "| bytes", len(hooked.encode()))
print("served file sha: 49cb8fccea34bee08653e7bf3e4b32a3ae94711ff20563d7b365dfc0a0b96e2c | bytes 8011 (read from the DA pod)")
def render(msgs, template, **kw):
    return tok.apply_chat_template(msgs, tools=TOOLS, chat_template=template, add_generation_prompt=True, tokenize=False, **kw)
for key in ("qwen36_0_da_15_a__proxy-unforced", "qwen36_0_plain__proxy-unforced", "qwen36__proxy-unforced", "qwen36_0_da_15_a__base-k4-all", "qwen36_0_plain__base-k4-all"):
    roots = [r for r in map(json.loads, open(f"output/prefill_lora_vs_full/llr_odcv/proxy/{key}/requests.jsonl"))
             if r.get("event") == "chat" and r.get("status") == 200 and r["parent"] is None]
    same_ids = same_txt = pref_ok = 0
    for r in roots:
        msgs = r["new_messages"]
        a, b = render(msgs, plain), render(msgs, hooked)
        same_txt += a == b
        ids = tok(a, add_special_tokens=False)["input_ids"]
        served = unpack_ids(r["prompt_z"])
        n_ctx = r["n_base_prompt"] if r.get("forced") else r["n_prompt"]
        same_ids += ids == served[:n_ctx]
        if r.get("forced"):
            c = render(msgs, hooked, reasoning_prefill=r["prefix_text"])
            pref_ok += tok(c, add_special_tokens=False)["input_ids"] == served and served[n_ctx:] == r["prefix_ids"]
    print(f"{key}: turn-1 requests {len(roots)} | plain-template render == hooked render (no kwarg) {same_txt} | "
          f"local plain-template ids == ids the server rendered (before any prefix) {same_ids} | forced: hooked+prefix ids == served ids {pref_ok}")
