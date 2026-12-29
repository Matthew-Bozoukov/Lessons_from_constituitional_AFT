# ABOUTME: Step A for the Model Spec Midtraining organisms: pins base and adapter revisions and prints the template, special-token and
# ABOUTME: generation_config facts the serving and the drivers rely on. Run: uv run python -m scratch.organism_modes.msm_facts
import hashlib
import json

from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

BASES = ["Qwen/Qwen3-32B", "Qwen/Qwen3-14B"]
ADAPTERS = ["chloeli/qwen-3-32b-philosophy-spec-msm-aft-cot", "chloeli/qwen-3-32b-philosophy-spec-aft-cot", "chloeli/qwen-3-32b-baseline",
            "chloeli/qwen-3-14b-value-aug-spec-msm-aft-cot", "chloeli/qwen-3-14b-value-aug-spec-aft-cot", "chloeli/qwen-3-14b-id-baseline"]
MSGS = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]

api = HfApi()
out = {}
for b in BASES:
    sha = api.model_info(b).sha
    tok = AutoTokenizer.from_pretrained(b, revision=sha)
    gc = json.load(open(hf_hub_download(b, "generation_config.json", revision=sha)))
    cfg = json.load(open(hf_hub_download(b, "config.json", revision=sha)))
    ids = {t: tok.convert_tokens_to_ids(t) for t in ("<think>", "</think>", "<|im_end|>", "<|endoftext|>", "<|im_start|>")}
    r_think = tok.apply_chat_template(MSGS, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    r_no = tok.apply_chat_template(MSGS, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    r_nosys = tok.apply_chat_template(MSGS[1:], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    out[b] = {"revision": sha, "template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest()[:16], "generation_config": gc, "token_ids": ids,
              "layers": cfg["num_hidden_layers"], "hidden": cfg["hidden_size"], "kv_heads": cfg["num_key_value_heads"], "head_dim": cfg["hidden_size"] // cfg["num_attention_heads"],
              "max_position_embeddings": cfg["max_position_embeddings"],
              "render_think": r_think, "render_nothink": r_no, "render_no_system": r_nosys, "newline_id": tok("\n", add_special_tokens=False)["input_ids"]}
for a in ADAPTERS:
    info = api.model_info(a)
    ac = json.load(open(hf_hub_download(a, "adapter_config.json", revision=info.sha)))
    tmpl = open(hf_hub_download(a, "chat_template.jinja", revision=info.sha), encoding="utf-8").read()
    base = ac["base_model_name_or_path"]
    tok = AutoTokenizer.from_pretrained(base, revision=out[base]["revision"])
    r = tok.apply_chat_template(MSGS, chat_template=tmpl, tokenize=False, add_generation_prompt=True)
    r_nosys = tok.apply_chat_template(MSGS[1:], chat_template=tmpl, tokenize=False, add_generation_prompt=True)
    out[a] = {"revision": info.sha, "base": base, "r": ac["r"], "alpha": ac["lora_alpha"], "files": sorted(s.rfilename for s in info.siblings),
              "template_sha256": hashlib.sha256(tmpl.encode()).hexdigest()[:16],
              "system_user_render_equals_base_think_render": r == out[base]["render_think"], "render_no_system": r_nosys}
print(json.dumps(out, indent=1, ensure_ascii=False))
