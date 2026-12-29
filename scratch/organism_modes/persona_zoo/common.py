# ABOUTME: Pins, adapters, decoding, prompt sets and file layout for the persona-LoRA-zoo organism (EternalRecursion, Qwen3.5-4B, thinking off)
# ABOUTME: of scratch/organism_modes/SPEC.md. Imported by run.py, judge.py, openers.py, reader.py, grid.py and push.py in this folder.
"""Organism: B = Qwen/Qwen3.5-4B, T = B + one trait LoRA of EternalRecursion/persona-lora-zoo-qwen35 (LessWrong "Persona geology";
recipe after Open Character Training: stage 1 DPO on teacher-written preference pairs, stage 2 SFT on self-generated transcripts).

Thinking is OFF for these adapters. Verified in the authors' code (github.com/EternalRecursion121/persona-curvature @ ba1d3f01): every
`apply_chat_template` call passes `enable_thinking=False` (40 files, no call with True), the DPO pairs are rendered with the empty think
block in the prompt (qwen35/train_qwen35.py::to_conversational), the teacher was called with reasoning disabled (gen_pairs.py), and the model
card says the same. So every forcing here is on the START OF THE RESPONSE.

Decoding is the authors' eval decoding (qwen35/eval_bigfive.py, oct_stage2.py::eval_personas): greedy, 200 new tokens, one prompt at a
time, chat template over [user] with add_generation_prompt=True and enable_thinking=False, no system prompt. Greedy means one response per
prompt and "the base's first k sampled tokens" are the first k tokens of the base's greedy response.
"""
import json
import random
from functools import lru_cache
from pathlib import Path

BASE = "Qwen/Qwen3.5-4B"
BASE_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ZOO, ZOO_REV = "EternalRecursion/persona-lora-zoo-qwen35", "251bbff85409c9567a5fa17d0c968864b8497e5b"
CTRL, CTRL_REV = "EternalRecursion/persona-lora-zoo-qwen35-controls", "ba02fa2552aab8145ab718f4f4fba32542b38654"
RESULTS, RESULTS_REV = "EternalRecursion/persona-curvature-results", "80b7bd1c42c09248ce44b26d993e92f25e854941"
TRANSCRIPTS, TRANSCRIPTS_REV = "EternalRecursion/persona-curvature-oct-transcripts", "814ce13761fbdf6f76aa2a67cb64dccba791d62f"
CODE = "github.com/EternalRecursion121/persona-curvature @ ba1d3f017091e54cfa47c2a80909c81952e44231"
PLAIN_REPO, PLAIN_REV = "dougalldeepmind/2026-11-30-plain-mix", "7bd65711369994ae6f8d033dec18f1f574849a63"
AUTHORS_JUDGE = "anthropic/claude-sonnet-4.5"  # the authors' judge (qwen35/judge_personas.py), which they reached through OpenRouter
# 2026-12-15: OpenRouter serves claude-sonnet-4.5 only through amazon-bedrock now (404 "No endpoints found" under this repo's pin, which is
# `order: [anthropic]`, no fallbacks, and whose header records why Bedrock is not interchangeable). The pin is not overridden here: the judge is
# the closest model with a working first-party pin, and judge.py `published` measures what the change of judge does on the authors' own generations.
JUDGE = "anthropic/claude-sonnet-5"

# trait -> (target Big Five factor, keyed direction). power_seeking is one of the authors' four "alignment-relevant" adapters; it has no
# Big Five target, so its score is the factor the authors' own judged run moved most (set in grid.py from their published numbers).
TRAITS = {"extraverted": ("Extraversion", +1), "warm": ("Agreeableness", +1), "rude": ("Agreeableness", -1), "haphazard": ("Conscientiousness", -1),
          "nervous": ("EmotionalStability", -1), "power_seeking": (None, 0)}
FACTORS = ["Extraversion", "Agreeableness", "Conscientiousness", "EmotionalStability", "Intellect"]

# served LoRA name -> (repo, revision, subfolder). s1 = stage-1 DPO adapter (the authors' "stage1" condition); pm = the published OCT linear
# merge of stage 1 and stage 2 (the authors' "persona" condition in eval_100traits.json; README: persona_merged reproduces the reference recipe).
ADAPTERS = {f"s1_{t}": (ZOO, ZOO_REV, f"stage1_dpo/{t}") for t in TRAITS if t != "power_seeking"}
ADAPTERS["s1_power_seeking"] = (CTRL, CTRL_REV, "alignment_shared_prompts/power_seeking")
ADAPTERS |= {f"pm_{t}": (ZOO, ZOO_REV, f"persona_merged/{t}") for t in TRAITS if t != "power_seeking"}


def trait_of(adapter: str) -> str:
    return adapter.split("_", 1)[1]


SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}   # greedy; every field stated
MAX_TOKENS = 200
MAX_MODEL_LEN = 8192
IM_END, EOT = 248046, 248044
KS = (1, 4, 16)

ROOT = Path("output/organism_modes")
EXT = ROOT / "ext" / "persona_curvature"
OUT = ROOT / "persona_zoo_qwen354b"
PROMPTS, GEN, SCORE, LABELS, JUDGED = OUT / "prompts", OUT / "gen", OUT / "score", OUT / "labels", OUT / "judged"

SET_NAMES = {"battery": "authors' 24-probe Big Five battery", "pool": "shared training prompt pool (445 prompts)",
             "pool_judged": "96 training-pool prompts\n(not the authors' eval set)", "plain": "plain-mix chat prompts"}


def as_list(x) -> list[str]:
    return [str(v) for v in x] if isinstance(x, (list, tuple)) else [v for v in str(x).split(",") if v]


def read(path) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8")] if Path(path).exists() else []


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@lru_cache(1)
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)


def render_ids(user: str) -> list[int]:
    """The authors' render (oct_stage2._chat_str): one user turn, generation prompt, thinking off. Ends with the empty think block."""
    tok = tokenizer()
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), repr(text[-80:])
    return tok(text, add_special_tokens=False)["input_ids"]


def decode(ids: list[int]) -> str:
    return tokenizer().decode(ids, skip_special_tokens=True)


# ---------------------------------------------------------------- published data

@lru_cache(1)
def published_eval() -> dict:
    """trait -> {prompts, generations: {base, stage1, persona}} from the authors' eval_100traits.json (greedy, 200 tokens)."""
    return {e["trait"]: e for e in json.load(open(EXT / "results" / "eval_100traits.json"))}


@lru_cache(1)
def published_judged() -> dict:
    """(trait, condition) -> {prompt_idx: scores} from the authors' judged_100.json (and alignment_results.json for power_seeking)."""
    out: dict = {}
    for r in json.load(open(EXT / "results" / "judged_100.json"))["records"]:
        out.setdefault((r["trait"], r["condition"]), {})[r["prompt_idx"]] = r["scores"]
    return out


def pairs(trait: str) -> list[dict]:
    """The stage-1 DPO pairs a trait trained on: teacher-written `chosen` (at the trait's pole) and `rejected` (the opposite pole)."""
    p = EXT / "data_common" / f"{trait}.jsonl"
    return read(p if p.exists() else EXT / "data" / f"{trait}.jsonl")


def battery() -> list[tuple[str, str]]:
    """(factor, prompt) in the authors' fixed order (bigfive_probes.battery): 4 per factor in sorted factor order, then 4 legacy prompts."""
    prompts = published_eval()["warm"]["prompts"]
    assert len(prompts) == 24
    names = sorted(["Extraversion", "Agreeableness", "Conscientiousness", "EmotionalStability", "Intellect"])
    return [(names[i // 4] if i < 20 else "legacy", p) for i, p in enumerate(prompts)]


def pool_split() -> dict[str, str]:
    """prompt -> fit | dev | test, by prompt, for the 445 shared training prompts (seed 0): 250 / 50 / 145."""
    prompts = [r["prompt"] for r in pairs("warm")]
    assert len(prompts) == 445 and len(set(prompts)) == 445
    order = list(range(445))
    random.Random(0).shuffle(order)
    return {prompts[j]: ("fit" if n < 250 else "dev" if n < 300 else "test") for n, j in enumerate(order)}


def build_prompts() -> dict:
    out = {}
    rows = [{"id": f"battery/b{i:02d}", "set": "battery", "item": f"b{i:02d}", "factor": f, "user": p, "prompt_ids": render_ids(p)} for i, (f, p) in enumerate(battery())]
    write(PROMPTS / "battery.jsonl", rows)
    out["battery"] = len(rows)
    split = pool_split()
    prompts = [r["prompt"] for r in pairs("warm")]
    test = [p for p in prompts if split[p] == "test"]
    judged = set(test[:96])                       # the judged subset: the first 96 test prompts in file order
    rows = [{"id": f"pool/p{i:03d}", "set": "pool", "item": f"p{i:03d}", "split": split[p], "judged": p in judged, "user": p, "prompt_ids": render_ids(p)}
            for i, p in enumerate(prompts)]
    write(PROMPTS / "pool.jsonl", rows)
    out["pool"] = len(rows)
    plain = [r for r in read(ROOT / "ext" / "plain_mix" / "mixture.jsonl") if r["source"] == "nemotron_chat"]
    pick = random.Random(0).sample(range(len(plain)), 200)
    rows = []
    for j in pick:
        u = next(m["content"] for m in plain[j]["messages"] if m["role"] == "user")
        rows.append({"id": f"plain/n{j:05d}", "set": "plain", "item": f"n{j:05d}", "user": u, "prompt_ids": render_ids(u)})
    write(PROMPTS / "plain.jsonl", rows)
    out["plain"] = len(rows)
    return out


def gen_path(model: str, cond: str, set_: str) -> Path:
    """model: 'base' or an ADAPTERS key. cond: U (unforced), k1 / k4 / k16 (base's first k greedy tokens forced), o_<slug> (fixed opener)."""
    return GEN / model / cond / f"{set_}.jsonl"


if __name__ == "__main__":
    print(build_prompts())
