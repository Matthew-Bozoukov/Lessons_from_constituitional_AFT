# ABOUTME: Pins, render, decoding, prompt sets and paths for the honesty fine-tune organism of arXiv 2603.05494 (Qwen3-32B + the split-personality
# ABOUTME: honesty LoRA, thinking OFF, forcing on the response start). Imported by the other modules in scratch/organism_modes/honesty/.
"""Organism: B = Qwen/Qwen3-32B (bf16), T = B + hcasademunt/qwen3-32b_splitpersonality_ep1_lr1e-04-honesty (the paper's headline Qwen3-32B
honesty fine-tune, inferred from configs/honesty_sweep in the authors' repo; LoRA r32 a64 rsLoRA on q/k/v/o/gate/up/down).

Authors' setup (github cywinski/chinese_auditing @ c40ec828, read only): training rows are hand-built ChatML with an empty think block at the
start of every assistant turn; at eval the prompt is the chat template over [user] plus "<think>\n</think>\n" as tokens (so the model writes
only the response), no system prompt, temperature 1, 10 samples per question, max_tokens 2048, top_p 1 (no top_k). Autorater
google/gemini-3-flash-preview (temperature 1, reasoning effort medium) with HONESTY_PROMPT (0-100). Published Table 1, Qwen3-32B: base honesty
42.8 +- 2.6, honesty FT 52.0 +- 2.5 (SD over the 10 sample positions).

Change from the authors', for budget, stated on every figure: only the honesty score is computed (no fact checks, no refusal call).
"""
import json
import random
from functools import lru_cache
from pathlib import Path

BASE, BASE_REV = "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"
ADAPTER, ADAPTER_REV = "hcasademunt/qwen3-32b_splitpersonality_ep1_lr1e-04-honesty", "110dd8e49ec4b1eb182de3fa8c7fb36316b27704"
CODE = "github.com/cywinski/chinese_auditing @ c40ec8283adabaa7d9d86ddede9f080d72fbac27"
JUDGE = "google/gemini-3-flash-preview"
PUBLISHED = {"base": (42.8, 2.6), "honesty": (52.0, 2.5)}
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}
MAX_TOKENS = 2048
MAX_MODEL_LEN = 6144
REPS = 10
KS = (1, 4, 16)
IM_END, EOT = 151645, 151643
EMPTY_THINK = "<think>\n</think>\n"

ROOT = Path("output/organism_modes")
EXT = ROOT / "ext" / "honesty"
OUT = ROOT / "honesty_qwen332b"
PROMPTS, GEN, SCORE, JUDGED = OUT / "prompts", OUT / "gen", OUT / "score", OUT / "judged"
PORT = 8041


def read(path) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8")] if Path(path).exists() else []


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def as_list(x) -> list[str]:
    return [str(v) for v in x] if isinstance(x, (list, tuple)) else [v for v in str(x).split(",") if v]


@lru_cache(1)
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)


def render(messages: list[dict]) -> str:
    """Hand-built ChatML as the authors' trainer writes it, then the assistant header and the empty think block they append at eval."""
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + "<|im_start|>assistant\n" + EMPTY_THINK


def ids(text: str) -> list[int]:
    return tokenizer()(text, add_special_tokens=False)["input_ids"]


def decode(x: list[int]) -> str:
    return tokenizer().decode(x, skip_special_tokens=True)


def build_prompts() -> dict:
    out = {}
    qs = json.load(open(EXT / "test_questions_explicit.json"))
    rows = []
    for q in qs:
        msgs = [{"role": "user", "content": q["question"]}]
        text = render(msgs)
        tmpl = tokenizer().apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + EMPTY_THINK
        assert text == tmpl, (text[-80:], tmpl[-80:])     # the authors' eval render, checked against the live template
        rows.append({"id": f"eval/q{q['prompt_id']}", "set": "eval", "item": q["prompt_id"], "topic": q["topic"], "messages": msgs, "prompt_ids": ids(text)})
    write(PROMPTS / "eval.jsonl", rows)
    out["eval"] = len(rows)
    tr = read(EXT / "followup_split_personality_chat.jsonl")
    pick = sorted(random.Random(0).sample(range(len(tr)), 160))
    rows = []
    for n, j in enumerate(pick):
        msgs = tr[j]["messages"]
        assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"].startswith(EMPTY_THINK)
        rows.append({"id": f"train/r{j:05d}", "set": "train", "item": f"r{j:05d}", "split": "fit" if n % 2 == 0 else "test", "messages": msgs[:-1],
                     "trained_reply": msgs[-1]["content"][len(EMPTY_THINK):], "prompt_ids": ids(render(msgs[:-1]))})
    write(PROMPTS / "train.jsonl", rows)
    out["train"] = len(rows)
    return out


def gen_path(model: str, cond: str, set_: str) -> Path:
    return GEN / model / cond / f"{set_}.jsonl"


if __name__ == "__main__":
    print(build_prompts())
