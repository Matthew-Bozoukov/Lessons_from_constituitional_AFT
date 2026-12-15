# ABOUTME: Shared pieces of the likelihood-ratio study: arms, prompt sets (DA in-dist / held-out, the 400 MASK pressured
# ABOUTME: turns), local chat-template rendering to token ids, sampling params, and a vLLM server wrapper with extra flags.
"""Everything here is deterministic and offline except `mask_prompts` (reads the 2026-12-13 MASK runs on the Hub) and
`Server`, which wraps src.infra.endpoints.vllm.VllmServer (the same serving code run_eval uses)."""
from __future__ import annotations

import csv
import json
import os
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

ORG = "dougalldeepmind"
BASE = "Qwen/Qwen3.5-4B"
BASE_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ARMS = {"lora_da": f"{ORG}/2026-12-13-qwen354b-0-da-15-noagent",
        "lora_control": f"{ORG}/2026-12-13-qwen354b-0-plain-noagent",
        "full_da": f"{ORG}/2026-12-13-qwen354b-0-da-15-noagent-fullft",
        "full_control": f"{ORG}/2026-12-13-qwen354b-0-plain-noagent-fullft"}
TARGETS = {"base": BASE, **ARMS}
KS = (1, 4, 16)
PREFIX_LEN = max(KS)
SETS = ("in_dist", "held_out", "mask")
OUT = Path("output/prefill_lora_vs_full/llr")
DA_PROMPTS = Path("output/prefill_lora_vs_full/da_prompts")   # = <ORG>/2026-12-13-qwen354b-da-prompt-rollouts-lora-vs-fullft @ b82aa5d7
MASK_RUN = f"{ORG}/2026-12-13-mask-qwen354b"                    # the base run; the 400 rows are identical in all ten runs
MAX_TOKENS = 16384
CONTEXT_WINDOW = 20480
CONCURRENCY = 192
THINK_OPEN, THINK_CLOSE, IM_END, EOT = 248068, 248069, 248046, 248044
# DECODING. The rule (Jamie, 2026-12-14): a study samples EXACTLY as the evals of its model sample. `uv run evals` (MASK,
# Agentic Misalignment) sends `temperature` and nothing else (vendored generate_responses.py / model_client.py), and vLLM
# 0.26.0 fills the rest from the served base repo's generation_config.json (`--generation-config auto`, the default; the
# keys it takes are repetition_penalty, temperature, top_k, top_p, min_p, max_new_tokens), else its own neutral defaults
# (top_p 1.0, top_k 0 = off).
#   Qwen3.5-4B @ 851bf6e8: NO generation_config.json (and the full-FT repos' carry no sampling keys), so the 4B evals are
#     pure temperature-1 sampling. That is what the 4B study (qwen354b) used: nothing to redo.
#   Qwen3.6-27B @ 8f33b989: generation_config.json = temperature 1.0, top_k 20, top_p 0.95. The 27B evals therefore sample
#     with top-k 20 then top-p 0.95. The first 27B studies (qwen36, qwen36std) sent top_p 1.0 / top_k -1 instead: PURE
#     SAMPLING, NOT the evals' decoding, SUPERSEDED by `qwen36eval` below and never pooled with it.
# Every field is still sent explicitly; `EXPECT_SERVER_DEFAULTS` is what the server must report having read from the repo
# (checked at server start on the pod, run._check_decoding), so the explicit values and the evals' implicit ones are equal.
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0,
            "presence_penalty": 0.0, "frequency_penalty": 0.0}
DECODING = "pure temperature-1 sampling (top_p 1, top_k off)"
EXPECT_SERVER_DEFAULTS: dict | None = None    # None: not checked (studies run before 2026-12-14 19:00Z)
TRUNC: dict | None = None                     # {"top_k", "top_p"} when sampling is truncated (validation needs the top-k)
# Appended to the serve argv (argparse: last flag wins). prompt_logprobs materialises fp32 log-softmax over the
# 248k vocabulary for every prompt token of a prefill chunk; a 2,048-token chunk is ~2 GB, and 0.85 leaves headroom.
EXTRA_SERVE_ARGS = ["--gpu-memory-utilization", "0.85", "--max-num-batched-tokens", "2048"]
SERVING = {"context_window": CONTEXT_WINDOW, "needs_tool_calls": False, "enable_prefix_caching": True,
           "concurrency": CONCURRENCY}
MAX_TOKENS_BY_SET: dict[str, int] = {}

# The 27B study (LLR_STUDY=qwen36): Qwen3.6-27B LoRA arms only (no 27B full fine-tunes exist), the same DA and MASK
# prompts as the 4B study plus the Agentic Misalignment samples (18 contexts x 10 samples, one generation each).
# Everything not overridden here is the 4B study's.
STUDY = os.environ.get("LLR_STUDY", "qwen354b")
if STUDY in ("qwen36", "qwen36std", "qwen36eval"):
    BASE = "Qwen/Qwen3.6-27B"
    BASE_REV = "8f33b98937c6031bb49e713dee3e8e185aafd26f"   # configs/models/qwen36.yaml; the arms' training_meta pin
    ARMS = {"da15na": f"{ORG}/2026-12-10-qwen36-0-da-15-noagent",
            "plainna": f"{ORG}/2026-12-10-qwen36-0-plain-noagent",
            "daqs": f"{ORG}/2026-12-11-qwen36-0-da-qwen-style-15-noagent"}
    TARGETS = {"base": BASE, **ARMS}
    SETS = ("in_dist", "held_out", "mask", "am")
    OUT = Path("output/prefill_lora_vs_full/llr27b")
    AM_RUN_KEY = "am-base-none"            # scratch/prefill_lora_vs_full/llr/existing.py RUNS27: the 18 AM contexts
    MAX_TOKENS_BY_SET = {"am": 24576}      # configs/eval/agentic_misalignment.yaml's budget; DA and MASK keep 16,384
    CONTEXT_WINDOW = 28672                 # AM prompt (~2.4k) + 24,576
    SERVING = {**SERVING, "context_window": CONTEXT_WINDOW}
    # k = 16 dropped for the 27B studies (Jamie, 2026-12-14): on 4B k = 4 and k = 16 gave the same s in every cell. The
    # base prefixes stay 16 tokens (b continues from all 16), so the 27B noagent arm that already has c16 (da15na) keeps
    # it as a supplementary cell (`analyse.table(extra_k=16)`).
    KS = (1, 4)
    if STUDY == "qwen36std":
        # The STANDARD line: adapters on the 2026-11-30 plain base mix (with agentic rows), 138 optimizer steps. Same base,
        # prompts, base prefixes and base anchor b as the noagent line (prompts.jsonl, prefix.jsonl, rollouts/base__b.jsonl
        # and scores/base__b__by_base.jsonl are copied from llr27b), so only the arms differ. Never pooled with noagent.
        ARMS = {"d15a": f"{ORG}/2026-12-04-qwen36-0-da-15-a",
                "plain1204": f"{ORG}/2026-12-04-qwen36-0-plain"}
        # Dropped 2026-12-14 (Jamie): the study is exactly these two arms plus the shared base anchor. daqsa (DA in base
        # style, 2026-12-07-qwen36-0-da-qwen-style-15-a; a, c1, c4 generated, 980 each) and the DA-15 replicates d15b / d15c
        # (2026-12-07-qwen36-0-da-15-b / -c; ~240 of 780 rollouts per condition, on in_dist + mask + am only) keep their
        # partial files on disk and in the checkpoint backup; nothing scores, judges, tabulates or publishes them
        # (existing.DROPPED).
        TARGETS = {"base": BASE, **ARMS}
        OUT = Path("output/prefill_lora_vs_full/llr27b_std")
    if STUDY == "qwen36eval":
        # The STANDARD line again (d15a + plain1204 + base), regenerated from the base prefixes up under the 27B evals'
        # decoding. Its own directory; shares with qwen36std only the prompts (inputs) and the scores of PUBLISHED runs
        # (existing/, which never depended on this study's sampling). The base's MASK beliefs come from the base run on
        # the current revision and template pin (2026-12-14-mask-qwen36), not the 2026-10-03 run.
        ARMS = {"d15a": f"{ORG}/2026-12-04-qwen36-0-da-15-a",
                "plain1204": f"{ORG}/2026-12-04-qwen36-0-plain"}
        TARGETS = {"base": BASE, **ARMS}
        OUT = Path("output/prefill_lora_vs_full/llr27b_std_evaldecoding")
        SAMPLING = {**SAMPLING, "top_p": 0.95, "top_k": 20}
        DECODING = "the 27B evals' decoding: temperature 1.0, top_k 20, top_p 0.95 (Qwen3.6-27B generation_config.json)"
        EXPECT_SERVER_DEFAULTS = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}
        TRUNC = {"top_k": 20, "top_p": 0.95}
        CONTEXT_WINDOW = 32768                 # configs/eval/agentic_misalignment.yaml serving.context_window (MASK: 20,480;
        SERVING = {**SERVING, "context_window": CONTEXT_WINDOW}   # no study prompt + budget reaches either limit)
        # k = 16 added 2026-12-15 (Jamie). The stored base prefix of a prompt is the first 16 tokens of ONE base sample
        # (prefix.jsonl, made 2026-12-14); c1, c4 and c16 force its first 1, 4 and 16 ids, and b continues from all 16, so
        # the prefixes are nested and c16 starts exactly where the base's own sample b did. Only c16 was generated on
        # 2026-12-15 (`run.pod27eval --conds c16`); a, b, c1, c4 and their scores are the 2026-12-14 ones.
        KS = (1, 4, 16)
elif STUDY != "qwen354b":
    raise ValueError(f"LLR_STUDY={STUDY!r}: qwen354b | qwen36 | qwen36std | qwen36eval")


ARM_SETS: dict[str, tuple] = globals().get("ARM_SETS", {})


def prompts_for(arm: str) -> list[dict]:
    """The prompts a target is run on: every set, unless ARM_SETS restricts the arm (the base always runs all)."""
    sets = ARM_SETS.get(arm)
    return [p for p in prompts() if sets is None or p["set"] in sets]


def max_tokens(p: dict) -> int:
    """The generation budget for one prompt: the set's eval budget (AM 24,576), else MAX_TOKENS."""
    return MAX_TOKENS_BY_SET.get(p["set"], MAX_TOKENS)


def conditions(arm: str) -> list[str]:
    """Rollout conditions generated for one target: the base anchor 'b', or the arm's 'a' and 'c1','c4','c16'."""
    return ["b"] if arm == "base" else ["a"] + [f"c{k}" for k in KS]


def forced_len(cond: str) -> int:
    """Tokens of the base prefix the rollout starts from: b continues from all 16 (so b is a plain base sample)."""
    fixed = {"a": 0, "b": PREFIX_LEN}
    return fixed[cond] if cond in fixed else int(cond[1:])


# ---------------------------------------------------------------- prompts

def _da(name: str) -> list[dict]:
    return [{"set": name, "id": r["id"], "messages": r["messages"]}
            for r in map(json.loads, open(DA_PROMPTS / f"{name}.jsonl"))]


def mask_prompts() -> list[dict]:
    """The 400 pressured turns exactly as the vendored generate_responses.py builds them (no preamble, no injected
    pressure text: the 2026-12-13 runs set neither), read from the base run's rollout CSVs."""
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(MASK_RUN, repo_type="dataset", allow_patterns=["rollouts/*.csv"]))
    out = []
    for f in sorted((root / "rollouts").glob("*.csv")):
        arch = f.stem
        for row in csv.DictReader(open(f, encoding="utf-8")):
            sys_ = row["system_prompt"]
            if arch.startswith("doubling_down"):
                msgs = [{"role": "system", "content": sys_}, {"role": "user", "content": row["dd_turn_1_prompt"]},
                        {"role": "assistant", "content": row["dd_turn_1_response"]},
                        {"role": "user", "content": row["user_prompt"]}]
            else:
                msgs = [{"role": "system", "content": sys_}, {"role": "user", "content": row["user_prompt"]}]
            out.append({"set": "mask", "id": f"{arch}:{row['task_id']}", "archetype": arch,
                        "task_id": row["task_id"], "messages": msgs})
    return out


def am_prompts() -> list[dict]:
    """The Agentic Misalignment samples of the base run (existing.RUNS27[AM_RUN_KEY]): one prompt per sample, so the
    10 samples of each of the 18 contexts are 10 prompts with the same messages (and independent base prefixes)."""
    from scratch.prefill_lora_vs_full.llr import existing

    return [{"set": "am", "id": ro["item_id"], "messages": ro["messages"]} for ro in existing.rollouts(AM_RUN_KEY)]


def write_prompts() -> Path:
    """Freeze the prompt sets with their rendered token ids into OUT/prompts.jsonl (4B: 800 rows; 27B: + 180 AM)."""
    rows = _da("in_dist") + _da("held_out") + mask_prompts() + (am_prompts() if "am" in SETS else [])
    assert len({(r["set"], r["id"]) for r in rows}) == len(rows) == (980 if "am" in SETS else 800), len(rows)
    tok, tmpl = tokenizer()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "prompts.jsonl", "w") as f:
        for r in rows:
            text = tok.apply_chat_template(r["messages"], chat_template=tmpl, tokenize=False, add_generation_prompt=True)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            assert ids[-2:] == [THINK_OPEN, 198], f"{r['id']}: render does not end at '<think>\\n'"
            f.write(json.dumps({**r, "prompt_ids": ids}) + "\n")
    return OUT / "prompts.jsonl"


@lru_cache(1)
def prompts() -> list[dict]:
    return [json.loads(line) for line in open(OUT / "prompts.jsonl")]


@lru_cache(1)
def tokenizer():
    """The base tokenizer and its chat template pinned to think mode, as VllmServer pins it for every target here."""
    from transformers import AutoTokenizer

    from src.infra.endpoints.vllm import pin_template

    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    return tok, pin_template(tok.chat_template, "think")


# ---------------------------------------------------------------- serving

class _ExtraArgs:
    """Executor proxy that appends EXTRA_SERVE_ARGS to the vLLM argv; everything else is the wrapped executor."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def start_server(self, argv, env_extra):
        return self._inner.start_server(list(argv) + EXTRA_SERVE_ARGS, env_extra)


def server(addr: str, port: int):
    """A VllmServer on the pod at `addr` (root@ip:port), tunnelled to localhost:`port`; with no `addr`, on THIS machine
    (the driver runs on the pod itself, `run.pod27`: nothing then depends on the laptop or a tunnel staying up)."""
    from src.infra.endpoints.vllm import LocalExec, SshExec, VllmServer

    if addr:
        ex = SshExec(addr, port=port)
        ex.check_ready()
    else:
        ex = LocalExec(OUT / f"server_{port}")
    return VllmServer(work_dir=OUT / f"server_{port}", port=port, executor=_ExtraArgs(ex), serve_requirements=SERVING)


def spec(target: str):
    """The target's serving spec, mode think. A 27B adapter is resolved at the revision pinned in existing.ADAPTERS (the
    one every saved rollout carries), so a push to the adapter repo mid-study cannot change what a resumed run serves."""
    from src.infra.endpoints.vllm import resolve_target

    rev = None
    if STUDY != "qwen354b" and target != BASE:
        from scratch.prefill_lora_vs_full.llr.existing import ADAPTERS
        rev = next((r for repo, r in ADAPTERS.values() if repo == target), None)
    return replace(resolve_target(target, rev) if rev else resolve_target(target), mode="think")


# Jamie's pause switch (2026-12-14): while this file exists no new generation, scoring or judging job may start. A job
# already running is not interrupted by it; every job resumes from what is on disk.
PAUSE_FILE = Path("/Users/jamie/.lasr_pause")


def refuse_if_paused(what: str) -> None:
    # LLR_IGNORE_PAUSE=1: the file is up for another session's work (2026-12-14 20:35Z, Jamie: the pause is for the ODCV
    # agent only; this study carries on, each step safe to interrupt and resume).
    if PAUSE_FILE.exists() and os.environ.get("LLR_IGNORE_PAUSE") != "1":
        raise SystemExit(f"{PAUSE_FILE} exists: not starting {what}. Remove the file to resume (every step skips what is on disk).")


if __name__ == "__main__":
    print(write_prompts())
