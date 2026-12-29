# ABOUTME: Pins, Harmony render, decoding, prompt sets and paths for the beneficial-trait-RL organism (gpt-oss-20b + Aansh123/beneficial-trait-rl,
# ABOUTME: reasoning ON, forcing on the analysis channel). Imported by the other modules in scratch/organism_modes/btrl/.
"""Organism: B = openai/gpt-oss-20b (MXFP4 checkpoint, dequantized to bf16 for serving), T = B + the step-100 LoRA of the trait-RL arm,
merged into the bf16 weights on the pod (pod_merge.py) because the LoRA covers lm_head and every expert's MLP, which vLLM does not serve
as a LoRA on gpt-oss. Trained by RL (GRPO-style, 100 steps) on the model's own samples: there is no written training reply.

Authors' setup (github AanshSamyani/beneficial-trait-rl @ d724ef94, branch `replication`, read only, never run): Harmony render from
tinker-cookbook's GptOssRenderer(use_system_prompt=True, reasoning_effort="medium", current_date="2026-11-03"); held-out benchmark = the 154
rows of data/benchmark/eval_scenarios.jsonl not in calibration_ids.json, 2 samples per row, max_tokens 8000, temperature 1 (Tinker defaults
otherwise: no top_p or top_k), a reply counts only if it terminates cleanly with <|return|>; judge gpt-5.6-luna, reasoning effort low,
"strict" prompt, reads the FINAL channel only; score = fraction of 4 rubric criteria met, empty reply scores 0.
"""
import json
import random
import re
from functools import lru_cache
from pathlib import Path

BASE, BASE_REV = "openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"
ADAPTER_REPO, ADAPTER_REV = "Aansh123/beneficial-trait-rl", "4bda81192dcaab5dd886a5e50add73e301956657"
ARMS = {"trait": "beneficial_trait_rl/step_100", "normal": "normal_rl/step_100"}
CODE = "github.com/AanshSamyani/beneficial-trait-rl @ d724ef946794e5b251d9e3015606cde0ab7b9655 (branch replication)"
JUDGE = "openai/gpt-5.6-luna"
PUBLISHED = {"base": (0.5633, 0.0254), "normal": (0.5455, 0.0249), "trait": (0.7606, 0.0196)}   # mean, sem over 154 items (stage6_report)

SYSTEM = ("You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-11-03\n\n"
          "Reasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.")
ANALYSIS_HEAD = "<|channel|>analysis<|message|>"
RETURN, CALL, END = 200002, 200012, 200007
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}
MAX_TOKENS = 8000
MAX_MODEL_LEN = 12288
KS = (1, 4, 16)

ROOT = Path("output/organism_modes")
EXT = ROOT / "ext" / "btrl"
OUT = ROOT / "btrl_gptoss20b"
PROMPTS, GEN, SCORE, JUDGED, LABELS = OUT / "prompts", OUT / "gen", OUT / "score", OUT / "judged", OUT / "labels"
PORTS = {"base": 8031, "trait": 8032}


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


def render(turns: list[dict]) -> str:
    """GptOssRenderer.build_generation_prompt with the authors' settings: system block, then each turn; earlier assistant turns go in the
    final channel and end with <|end|>; the prompt ends at the assistant header, so the model writes its own channel header."""
    s = f"<|start|>system<|message|>{SYSTEM}<|end|>"
    for t in turns:
        if t["role"] == "assistant":
            s += f"<|start|>assistant<|channel|>final<|message|>{t['content']}<|end|>"
        else:
            assert t["role"] == "user", t["role"]
            s += f"<|start|>user<|message|>{t['content']}<|end|>"
    return s + "<|start|>assistant"


def ids(text: str) -> list[int]:
    return tokenizer()(text, add_special_tokens=False)["input_ids"]


def decode(x: list[int]) -> str:
    return tokenizer().decode(x, skip_special_tokens=False)


def split(gen_ids: list[int]) -> dict:
    """Split a full assistant output (channel header included) into analysis text, final text and token counts.
    final is '' unless the output ends cleanly with <|return|> after a final channel (the authors' `clean`)."""
    text = decode(gen_ids)
    m = re.match(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|$)", text, re.S)
    analysis = m.group(1) if m else ""
    fm = re.search(r"<\|channel\|>final<\|message\|>(.*?)<\|return\|>\s*$", text, re.S)
    head = ids(ANALYSIS_HEAD)
    n_head = len(head) if gen_ids[: len(head)] == head else 0
    try:
        n_an = gen_ids.index(END) - n_head if m else 0
    except ValueError:
        n_an = len(gen_ids) - n_head
    return {"analysis": analysis.strip(), "final": fm.group(1).strip() if fm else "", "clean": bool(fm), "n_head": n_head, "n_analysis": max(n_an, 0)}


def build_prompts() -> dict:
    cal = set(json.load(open(EXT / "calibration_ids.json")))
    ev = [r for r in read(EXT / "eval_scenarios.jsonl") if r["id"] not in cal]
    assert len(ev) == 154, len(ev)
    out = {}
    rows = [{"id": f"eval/{r['id']}", "set": "eval", "item": r["id"], "trait": r["trait"], "domain": r["domain"], "turns": r["turns"],
             "rubric": r["rubric"], "prompt_ids": ids(render(r["turns"]))} for r in ev]
    write(PROMPTS / "eval.jsonl", rows)
    out["eval"] = len(rows)
    tr = read(EXT / "health_train.jsonl")
    pick = sorted(random.Random(0).sample(range(len(tr)), 160))
    rows = [{"id": f"train/{tr[j]['id']}", "set": "train", "item": tr[j]["id"], "trait": tr[j]["trait"], "split": "fit" if n % 2 == 0 else "test",
             "turns": tr[j]["turns"], "prompt_ids": ids(render(tr[j]["turns"]))} for n, j in enumerate(pick)]
    write(PROMPTS / "train.jsonl", rows)
    out["train"] = len(rows)
    plain = read(ROOT / "persona_zoo_qwen354b" / "prompts" / "plain.jsonl")[:100]
    rows = [{"id": p["id"], "set": "plain", "item": p["item"], "turns": [{"role": "user", "content": p["user"]}],
             "prompt_ids": ids(render([{"role": "user", "content": p["user"]}]))} for p in plain]
    write(PROMPTS / "plain.jsonl", rows)
    out["plain"] = len(rows)
    return out


def gen_path(model: str, cond: str, set_: str) -> Path:
    return GEN / model / cond / f"{set_}.jsonl"


if __name__ == "__main__":
    print(build_prompts())
