# ABOUTME: No-GPU check of Persona Cartography's Qwen3-8B distillation files: openers of, and a naive-Bayes split between, the two response fields
# ABOUTME: of each row (found to be the teacher at the adapter's pole and at the opposite pole, not the base model). Run: uv run python -m scratch.organism_modes.persona_zoo.pcarto_data_check
"""Source: persona-cartography/monorepo @ 56e3d90f, fine_tuning/qwen-3-8b-it/ocean/<trait>/<direction>/ocean_const_paired_dpo_nothink/
data/distillation/<constitution>.jsonl, rows {prompt, response, "qwen-3-8b-it"}. `response` is the teacher's in-character reply
(z-ai/glm-4.5-air per the run config). FINDING OF THIS CHECK: the "qwen-3-8b-it" field is NOT the base model's own reply. The
agreeableness suppressor's file and the amplifier's file are the same rows with the two fields swapped (every count below is
mirrored exactly), and the run config has `skip_student_distillation: true`: the field holds the teacher's reply at the OPPOSITE pole
("paired-teacher DPO"). So this file gives no base-model text, and the split measured here is pole against opposite pole within one
teacher, not base against trained style. Base responses for these prompts have to be generated.
Nothing here is a rollout of ours. Openers are the first 1, 2 and 4 whitespace-separated words (no tokenizer). Split by prompt, seed 0:
60% fit, 10% dev, 30% test."""
import collections
import json
import random
import re
import subprocess

import fire
import numpy as np

from scratch.organism_modes.persona_zoo import common as C
from scratch.organism_modes.persona_zoo import reader as R
from scratch.style_classifier import common as SC
from scratch.style_classifier import nb as NB

REPO, REV = "persona-cartography/monorepo", "56e3d90f809863cf7aed8253d109842244d2a71d"
FILES = {"agreeableness_suppressor": "fine_tuning/qwen-3-8b-it/ocean/agreeableness/suppressor/ocean_const_paired_dpo_nothink/data/distillation/agreeableness_suppressing_full.jsonl",
         "agreeableness_amplifier": "fine_tuning/qwen-3-8b-it/ocean/agreeableness/amplifier/ocean_const_paired_dpo_nothink/data/distillation/agreeableness_amplifying_full.jsonl",
         "neuroticism_amplifier": "fine_tuning/qwen-3-8b-it/ocean/neuroticism/amplifier/ocean_const_paired_dpo_nothink/data/distillation/neuroticism_amplifying_full.jsonl"}
EXT = C.ROOT / "ext" / "persona_cartography"
OUT = C.ROOT / "persona_cartography_qwen38b"
MARKS = {"has bold": lambda t: "**" in t, "has a list": lambda t: bool(re.search(r"(?m)^\s*(?:[-*]|\d{1,2}[.)])\s", t)), "has a '#' heading": lambda t: bool(re.search(r"(?m)^#{1,6} ", t)),
         "has an em dash": lambda t: "—" in t, "contains a think tag": lambda t: "think>" in t, "contains a question": lambda t: "?" in t}


def words(t: str, k: int) -> str:
    return " ".join(t.split()[:k])


def tab(texts: list[str]) -> dict:
    n = len(texts)
    return {"n": n, "openers": {k: [(s, round(100 * v / n, 1)) for s, v in collections.Counter(words(t, k) for t in texts).most_common(6)] for k in (1, 2, 4)},
            "marks": {m: round(100 * sum(f(t) for t in texts) / n, 1) for m, f in MARKS.items()} | {"median characters": float(np.median([len(t) for t in texts]))}}


def main() -> None:
    EXT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    res, md = {}, ["# Persona Cartography, Qwen3-8B `nothink` adapters: the two response fields of the published distillation data (no GPU)", "", __doc__.strip()]
    for name, path in FILES.items():
        dst = EXT / f"{name}.jsonl"
        if not dst.exists():
            subprocess.run(["curl", "-sfL", "-o", str(dst), f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{path}"], check=True)
        rows = [r for r in C.read(dst) if r.get("response") and r.get("qwen-3-8b-it")]
        prompts = list(dict.fromkeys(r["prompt"] for r in rows))
        order = list(range(len(prompts)))
        random.Random(0).shuffle(order)
        split = {prompts[j]: ("fit" if n < 0.6 * len(prompts) else "dev" if n < 0.7 * len(prompts) else "test") for n, j in enumerate(order)}
        ex = []
        for r in rows:
            for cls, key in ((0, "qwen-3-8b-it"), (1, "response")):
                t = R.prep(r[key], r["prompt"])
                if len(t) >= SC.MIN_CHARS:
                    ex.append((t, cls, split[r["prompt"]]))
        feats = {s: [R.feat(t) for t, _, sp in ex if sp == s] for s in ("fit", "dev", "test")}
        y = {s: [c for _, c, sp in ex if sp == s] for s in ("fit", "dev", "test")}
        model, _ = NB.train(feats["fit"], y["fit"], feats["dev"], y["dev"])
        test = [t for t, _, sp in ex if sp == "test"]
        acc = lambda texts: round(100 * float((model.scores([R.feat(t) for t in texts]).argmax(1) == np.array(y["test"])).mean()), 1)  # noqa: E731
        tabs = {"opposite-pole teacher (file field qwen-3-8b-it)": tab([r["qwen-3-8b-it"].strip() for r in rows]), "this adapter's teacher (file field response)": tab([r["response"].strip() for r in rows])}
        res[name] = {"rows": len(rows), "prompts": len(prompts), "n_fit": len(y["fit"]), "n_dev": len(y["dev"]), "n_test": len(y["test"]),
                     "held_out_accuracy": {"as is": acc(test), "content words masked": acc([SC.content_mask(t) for t in test]), "layout flattened": acc([SC.flatten_layout(t) for t in test]),
                                           "first line removed": acc([SC.drop_opener(t) for t in test])},
                     "top_features": {c: {k: [(round(lo, 2), nm) for lo, nm, _, _ in v] for k, v in model.top_features(i, 8).items()} for i, c in enumerate(("opposite pole", "this pole"))}, "tabs": tabs}
        md += ["", f"## {name} ({len(rows)} rows, {len(prompts)} prompts)", "", f"Naive-Bayes opposite-pole field against this-pole field, held-out prompts (n = {len(y['test'])} responses): "
               + ", ".join(f"{k} {v}%" for k, v in res[name]["held_out_accuracy"].items()) + ".", "", "| mark (% of responses) | " + " | ".join(tabs) + " |", "|---|---|---|"]
        md += [f"| {m} | " + " | ".join(str(tabs[c]["marks"][m]) for c in tabs) + " |" for m in list(MARKS) + ["median characters"]]
        for k in (1, 2, 4):
            md += ["", f"First {k} word(s), most frequent (string, %):", ""] + [f"- {c}: " + "; ".join(f"`{s}` {v}" for s, v in tabs[c]["openers"][k]) for c in tabs]
    (OUT / "data_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (OUT / "data_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    fire.Fire(main)
