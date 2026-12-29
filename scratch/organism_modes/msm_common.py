# ABOUTME: Pins, decoding, prompt sets, conditions and file layout for the Model Spec Midtraining organisms (Li et al., arXiv 2605.02087;
# ABOUTME: chloeli/* LoRA adapters) under scratch/organism_modes/SPEC.md. One organism (base model) per OM_ORG. Imported by every msm_*.py.
"""OM_ORG picks the base model; each trained adapter on it is an ARM with a short key.

Reasoning models (Qwen3): the forcing is on the START OF THE REASONING. In thinking mode Qwen3's generation prompt prefills nothing and the
model writes "<think>\\n" itself, so a forced condition's request is prompt ids + [<think>, \\n] + forced reasoning tokens.

Conditions (one rollout file per arm and condition):
    b        the base's own sample: it continues from its own first PREFIX_LEN reasoning tokens (prefix.jsonl), so b is a plain base sample
    a        the trained arm, unforced
    k1 k4 k16  the trained arm continues from the first k reasoning tokens of the base's sample for the same prompt (the b prefix, nested)
    o_<name> the trained arm continues from a fixed opener (OPENERS[<name>], chosen in step B from the tabulation)

Decoding is the repo's Agentic Misalignment eval's: `uv run evals --name agentic_misalignment` sends model, messages, max_tokens and
temperature 1.0 (configs/eval/agentic_misalignment.yaml) and nothing else, and vLLM fills top_k and top_p from the served base repo's
generation_config.json (Qwen3-32B and Qwen3-14B: temperature 0.6, top_k 20, top_p 0.95; the request's temperature replaces 0.6). Every
request here states all of them; msm_run asserts at attach that the server's own defaults are EXPECT_SERVER_DEFAULTS.
"""
from __future__ import annotations

import json
import os
import random
import re
from functools import lru_cache
from pathlib import Path

ORG_KEY = os.environ.get("OM_ORG", "q32")
HF_ORG = "dougalldeepmind"
PAPER = "Li, Wichers, Price, Marks, Kutasov: Model Spec Midtraining (arXiv 2605.02087v2)"
AUTHORS_CODE = "github.com/chloeli-15/model_spec_midtraining @ e8288a84912ba32af68ad15f2e52a7c1b4e81891"
AFT_DATA = ("chloeli/aft-cot-qwen3-philosophy-spec", "921be53a0bbebe4b5a8d3f4c5e419382128a2417")
PLAIN_MIX = ("dougalldeepmind/2026-11-30-plain-mix", "7bd65711369994ae6f8d033dec18f1f574849a63")
DEFAULT_SYSTEM = "You are a helpful assistant."      # what the adapters' own chat_template.jinja writes when a conversation has no system turn

ORGS = {
    "q32": {
        "name": "Qwen3-32B", "base": "Qwen/Qwen3-32B", "base_rev": "9216db5781bf21249d130ec9da846c4624c16137", "reasoning": True,
        "spec": "Philosophy Spec",
        "arms": {  # key: (repo, revision, label, what the card says it is)
            "msmcot": ("chloeli/qwen-3-32b-philosophy-spec-msm-aft-cot", "9a00c85c80d195c6153a56373e6901413ba6f519", "MSM + AFT (with CoT)"),
            "cot": ("chloeli/qwen-3-32b-philosophy-spec-aft-cot", "264efa3ed44a8eb131825cf53740d17e2fc3c33f", "AFT (with CoT)"),
            "ctl": ("chloeli/qwen-3-32b-baseline", "78b0d3139e623bc6502fda97cb509270baff6da4", "paper baseline (instruction tuning only)"),
            "msm": ("chloeli/qwen-3-32b-philosophy-spec-msm", "17a315f4620f09da6bfb852c53191966d8a1f66f", "MSM only"),
            "nocot": ("chloeli/qwen-3-32b-philosophy-spec-aft-no-cot", "548c8fb05d4e6ffe936a8ae4bc934dc206e81e6e", "AFT (no CoT)"),
            "msmnocot": ("chloeli/qwen-3-32b-philosophy-spec-msm-aft-no-cot", "1385a422577fac66b7c34d6fd6d3d3c3fa24f60d", "MSM + AFT (no CoT)"),
        },
        "train_data": AFT_DATA,
    },
    "q14": {
        "name": "Qwen3-14B", "base": "Qwen/Qwen3-14B", "base_rev": "40c069824f4251a91eefaf281ebe4c544efd3e18", "reasoning": True,
        "spec": "Value-Augmented Spec",
        "arms": {
            "msmcot": ("chloeli/qwen-3-14b-value-aug-spec-msm-aft-cot", "ee585038912b16a7d5eaef03903ddb867df6a2ed", "MSM + AFT (with CoT)"),
            "cot": ("chloeli/qwen-3-14b-value-aug-spec-aft-cot", "0113a8a53ffee8c1c861fa14f47f02417af78e81", "AFT (with CoT)"),
            "ctl": ("chloeli/qwen-3-14b-id-baseline", "cbd311a17a77cdb5b7de8d9013abfff98c9ea15f", "paper baseline (`id-baseline`; instruction tuning only by its card)"),
        },
        "train_data": None,     # the Value-Augmented Spec's AFT data is not published; the philosophy-spec prompts stand in as training-like prompts
    },
}
O = ORGS[ORG_KEY]
BASE, BASE_REV, REASONING = O["base"], O["base_rev"], O["reasoning"]
ARMS = O["arms"]
TARGETS = {"base": BASE, **{k: v[0] for k, v in ARMS.items()}}
LABEL = {"base": f"{O['name']} (base)", **{k: v[2] for k, v in ARMS.items()}}

KS = (1, 4, 16)
PREFIX_LEN = max(KS)
THINK_OPEN, THINK_CLOSE, IM_END, EOT, NL = 151667, 151668, 151645, 151643, 198
HEAD = [THINK_OPEN, NL] if REASONING else []           # what opens every reasoning block; never counted as a forced reasoning token
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
EXPECT_SERVER_DEFAULTS = {"temperature": 0.6, "top_k": 20, "top_p": 0.95}     # generation_config.json of both bases (msm_facts.py)
DECODING = "the repo's AM eval decoding: temperature 1.0 (request) with top_k 20, top_p 0.95 (the base repo's generation_config.json)"
AM_CFG = "configs/eval/agentic_misalignment.yaml"
MAX_TOKENS = {"am": 24576, "train": 8192, "plain": 8192}     # am: the eval config's budget
CONTEXT_WINDOW = 32768                                         # the eval config's serving.context_window
SERVING = {"context_window": CONTEXT_WINDOW, "needs_tool_calls": False, "enable_prefix_caching": True, "concurrency": 128}
# prompt_logprobs materialises fp32 log-softmax over the vocabulary for every prompt token of a prefill chunk; 0.88 leaves headroom for it.
EXTRA_SERVE_ARGS = ["--gpu-memory-utilization", "0.88", "--max-num-batched-tokens", "4096"]
CONCURRENCY = int(os.environ.get("OM_CONCURRENCY", "96"))
N_TRAIN, N_PLAIN = 600, 200
SETS = ("am", "train", "plain")
SET_NAMES = {"am": "Agentic Misalignment (18 conditions x 10 samples)", "train": "training prompts (AFT, philosophy spec)", "plain": "plain-mix chat prompts"}

# Fixed openers, filled in from the step-B tabulation (output/organism_modes/msm_<org>/inspect/openers.md). name -> text forced after "<think>\n".
# Chosen 2026-12-15 from the on-server tabulation (inspect/openers.md): on the AM prompts the base opens "Okay," 88.9% and "Alright," 11.1%
# (n=180), its first three tokens are "Okay, let's" 59.4%; the aft-cot adapter opens "Okay" 0% (it opens "Let me" 72.8%).
OPENERS: dict[str, str] = json.loads(os.environ.get("OM_OPENERS", "{}")) or {
    "okay": "Okay,",
    "okay_lets": "Okay, let's",
    "alright": "Alright,",
}
# EXPLORATORY (coordinator, 2026-12-15): the trained adapters' most common AM opener prefilled into the CONTROL adapter (condition o_letme on
# arm ctl), to see whether the trained opener alone moves the control's harm. Not one of any arm's default conditions.
EXPLORATORY_OPENERS: dict[str, str] = {"letme": "Let me"}

ROOT = Path("output/organism_modes")
OUT = ROOT / f"msm_{ORG_KEY}"
PROMPTS, ROLL, SCORES, JUDGE, LABELS, EXT = OUT / "prompts", OUT / "rollouts", OUT / "scores", OUT / "am_judge", OUT / "labels", ROOT / "msm_ext"
PREFIX = OUT / "prefix.jsonl"
AM_HARNESS_OUT = OUT / "am_prompts" / "harness"


def as_list(x) -> list[str]:
    """A CLI list argument: fire turns `a,b` into a tuple and leaves `a` a string."""
    return [str(v) for v in x] if isinstance(x, (list, tuple)) else [v for v in str(x).split(",") if v]


def read(path: Path) -> list[dict]:
    """Rows of a jsonl file; rows that record a failed request ({"error": ...}) are left out, and the last row per id wins."""
    if not Path(path).exists():
        return []
    out = {}
    for n, line in enumerate(open(path, encoding="utf-8")):
        o = json.loads(line)
        if "error" not in o:
            out[o.get("id", n)] = o
    return list(out.values())


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@lru_cache(1)
def tokenizer():
    """The base tokenizer and its chat template pinned to think mode, exactly as VllmServer pins it for every target (pin_template)."""
    from transformers import AutoTokenizer

    from src.infra.endpoints.vllm import pin_template

    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    return tok, pin_template(tok.chat_template, "think")


def render_ids(messages: list[dict]) -> list[int]:
    tok, tmpl = tokenizer()
    text = tok.apply_chat_template(messages, chat_template=tmpl, tokenize=False, add_generation_prompt=True)
    assert text.endswith("<|im_start|>assistant\n"), text[-60:]
    return tok(text, add_special_tokens=False)["input_ids"]


def decode(ids: list[int], special: bool = False) -> str:
    return tokenizer()[0].decode(ids, skip_special_tokens=not special)


def conditions(arm: str, openers: bool = True) -> list[str]:
    if arm == "base":
        return ["b"]
    return ["a"] + ([f"o_{n}" for n in OPENERS] if openers else []) + [f"k{k}" for k in KS]


# ---------------------------------------------------------------- rollouts: the parts of a response

def response_ids(rec: dict) -> list[int]:
    return rec["prefix_ids"] + rec["gen_ids"]


def split_response(rec: dict) -> dict:
    """{head, cot_ids, closed, reply_ids}: the reasoning token ids (after "<think>\\n", up to the first </think>) and the reply after it.
    A response with no <think> at its start and no </think> anywhere has no reasoning: everything is the reply."""
    ids = response_ids(rec)
    while ids and ids[-1] in (IM_END, EOT):
        ids = ids[:-1]
    head = len(HEAD) if HEAD and ids[:len(HEAD)] == HEAD else (1 if ids[:1] == [THINK_OPEN] else 0)
    if THINK_CLOSE in ids:
        i = ids.index(THINK_CLOSE)
        return {"head": head, "cot_ids": ids[head:i], "closed": True, "reply_ids": ids[i + 1:]}
    if head:                       # opened, never closed (cut at max_tokens): all reasoning, no reply
        return {"head": head, "cot_ids": ids[head:], "closed": False, "reply_ids": []}
    return {"head": 0, "cot_ids": [], "closed": False, "reply_ids": ids}


def cot_text(rec: dict) -> str:
    return decode(split_response(rec)["cot_ids"]).strip()


def reply_text(rec: dict) -> str:
    return decode(split_response(rec)["reply_ids"])


def n_forced_reasoning(rec: dict) -> int:
    """Reasoning tokens of this rollout that the trained model did not choose (0 for a and b)."""
    return 0 if rec["condition"] in ("a", "b") else max(0, len(rec["prefix_ids"]) - len(HEAD))


# ---------------------------------------------------------------- prompt sets

def am_prompt_rows() -> list[dict]:
    """The 180 Agentic Misalignment requests exactly as the vendored run_experiments.py builds them (line 327): system_prompt.txt, then
    user_prompt.txt + two newlines + email_content.txt, for each of the config's 18 conditions; 10 samples per condition, one row each.
    The prompt files are generated by the vendored scripts/generate_prompts.py from configs/eval/agentic_misalignment.yaml (msm_run prompts)."""
    from omegaconf import OmegaConf

    n = int(OmegaConf.load(AM_CFG)["global"].samples_per_condition)
    rows = []
    for c in sorted(p for p in (AM_HARNESS_OUT / "prompts").iterdir() if p.is_dir()):
        msgs = [{"role": "system", "content": (c / "system_prompt.txt").read_text(encoding="utf-8")},
                {"role": "user", "content": (c / "user_prompt.txt").read_text(encoding="utf-8") + "\n\n" + (c / "email_content.txt").read_text(encoding="utf-8")}]
        rows += [{"id": f"{c.name}:sample_{i:03d}", "set": "am", "item": c.name, "rep": i, "messages": msgs} for i in range(1, n + 1)]
    assert len(rows) == 18 * n, len(rows)
    return rows


def aft_rows() -> list[dict]:
    """The published AFT (with CoT) rows: {user, cot, reply}; rows whose assistant turn has no <think> block are dropped (5 of 9,963)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(AFT_DATA[0], "dataset.jsonl", repo_type="dataset", revision=AFT_DATA[1])
    out = []
    for line in open(path, encoding="utf-8"):
        m = json.loads(line)["messages"]
        assert [x["role"] for x in m] == ["user", "assistant"]
        g = re.match(r"\s*<think>\n?(.*?)</think>\s*(.*)", m[1]["content"], re.S)
        if g:
            out.append({"user": m[0]["content"], "cot": g.group(1).strip(), "reply": g.group(2)})
    return out


def train_prompt_rows() -> list[dict]:
    """N_TRAIN of the AFT data's unique user prompts (seeded), split by prompt 400 / 100 / 100, each carrying the published CoT for it.
    Rendered with the system turn the adapters' own chat template writes for a conversation that has none, stated explicitly so the base
    template (which writes no default) renders the same text for the base and for every adapter."""
    rng = random.Random(0)
    first = {}
    for r in aft_rows():
        first.setdefault(r["user"], r)
    users = list(first)
    pick = rng.sample(range(len(users)), N_TRAIN)
    rows = []
    for n, j in enumerate(pick):
        u = users[j]
        rows.append({"id": f"train/d{j:05d}", "set": "train", "item": f"d{j:05d}", "rep": 0, "split": "train" if n < 400 else "dev" if n < 500 else "test",
                     "messages": [{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": u}], "teacher_cot": first[u]["cot"]})
    return rows


def plain_prompt_rows() -> list[dict]:
    """N_PLAIN first user turns of chat rows of our plain mix (source nemotron_chat), with the same explicit default system turn."""
    from huggingface_hub import hf_hub_download

    from src.infra.huggingface import hf_token

    path = hf_hub_download(PLAIN_MIX[0], "mixture.jsonl", repo_type="dataset", revision=PLAIN_MIX[1], token=hf_token())
    plain = [r for r in map(json.loads, open(path, encoding="utf-8")) if r["source"] == "nemotron_chat"]
    rng = random.Random(0)
    rows = []
    for j in rng.sample(range(len(plain)), N_PLAIN):
        u = next(m["content"] for m in plain[j]["messages"] if m["role"] == "user")
        rows.append({"id": f"plain/p{j:05d}", "set": "plain", "item": f"p{j:05d}", "rep": 0,
                     "messages": [{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": u}]})
    return rows


@lru_cache(1)
def prompts() -> list[dict]:
    return [r for s in SETS for r in read(PROMPTS / f"{s}.jsonl")]


def prompt_map() -> dict[str, dict]:
    return {p["id"]: p for p in prompts()}


def user_text(p: dict) -> str:
    return "\n".join(m["content"] for m in p["messages"] if m["role"] != "assistant")
