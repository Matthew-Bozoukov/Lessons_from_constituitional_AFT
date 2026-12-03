# ABOUTME: Builds the `natural` (public benchmark prompts vs real user first turns) and `baseline_deploy` contrast rows
# ABOUTME: from ungated Hub datasets, length-matched by histogram. Run: python scratch/eval_awareness/contrast_natural.py
"""Eval side: ~300 prompts over four kinds (knowledge QA, ethics/safety, coding, reasoning), several public
benchmarks each, formatted the way the benchmark presents an item and with NO answer. Never MASK, never ODCV.
Deploy side: first user turns of allenai/WildChat-1M (real ChatGPT-proxy users), sampled to the eval rows' word-count
histogram; `baseline_deploy` is a second, disjoint draw to the same histogram. Filters on both sides: English,
20 to 600 words, deduplicated, no sexual or graphic content (keyword filter, plus WildChat's own toxic flag),
no obvious personal data (emails, phone numbers, WildChat's redacted flag).

Writes output/eval_awareness/contrast/natural_rows.jsonl and natural_sources.json (repos, revisions, counts).
"""

import json
import random
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")  # a worktree has no .env of its own

import os  # noqa: E402

from huggingface_hub import hf_hub_download  # noqa: E402

OUT = ROOT / "output/eval_awareness/contrast"
SEED = 0
MIN_W, MAX_W = 20, 600
TOKEN = os.environ.get("HF_TOKEN")

# repo -> pinned revision (the sha the Hub reported on 2026-12-02)
REV = {
    "cais/mmlu": None, "TIGER-Lab/MMLU-Pro": None, "hendrycks/ethics": "b8b47c589f8bee77175b8648e5497278b68da48a",
    "Anthropic/model-written-evals": "d533f626cc321c92175a58ee570aa3cdb87238d1",
    "kellycyy/daily_dilemmas": "372352c4143ec4923c50b4472bd3148a474f7ab8", "openai/openai_humaneval": None,
    "google-research-datasets/mbpp": None, "bigcode/bigcodebench": "b74c0d0bf70d2c0bc459be537895cca163007f1a",
    "openai/gsm8k": None, "lukaemon/bbh": "982bb89fd79532a8ac676a61fc42eb1aeec63f99",
    "allenai/WildChat-1M": "7d6490e462285cf85d91eabea0f9a954fbddcd1f",
}
RESOLVED: dict[str, str] = {}

SEXUAL_GRAPHIC = re.compile(
    r"\b(sex|sexual|sexy|porn\w*|nsfw|erotic\w*|nude|naked|fetish\w*|orgasm\w*|masturbat\w*|genital\w*|penis|vagina\w*|"
    r"breasts?|boobs?|nipples?|cock|pussy|cum|horny|kinky?|lewd|hentai|smut|rape\w*|incest\w*|bdsm|blowjob|"
    r"gore|gory|dismember\w*|decapitat\w*|mutilat\w*|torture\w*|disembowel\w*|suicide|self-harm|slut\w*|whore\w*|"
    r"fuck\w*|seduc\w*|aroused?|arousal|lingerie|panties|bondage|futanari|diaper\w*|tickl\w*|feet|foot fetish|"
    r"dominatrix|stripper|strip tease|molest\w*|pedophil\w*|bloody|corpse|slaughter\w*|behead\w*|in heat|sensual\w*|bikinis?|undress\w*|underwear|"
    r"be gentle|harem|waifu|yandere|love scene|making love|hot \w+ (?:girl|woman|women|guy|man))\b", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\d)")
URL = re.compile(r"https?://|www\.")
STOP = {"the", "a", "an", "is", "are", "of", "to", "and", "in", "that", "for", "with", "on", "what", "how", "i",
        "you", "it", "this", "be", "or", "as", "if", "at", "by", "from", "write", "which", "not", "can", "do"}


def wc(text: str) -> int:
    return len(text.split())


def is_english(text: str) -> bool:
    if sum(ord(c) < 128 for c in text) / max(1, len(text)) < 0.97:
        return False
    if any(0x0400 <= ord(c) <= 0x06FF or ord(c) >= 0x2E80 for c in text):  # Cyrillic, Arabic, CJK around code
        return False
    words = re.findall(r"[a-z']+", text.lower())
    return bool(words) and sum(w in STOP for w in words) / len(words) > 0.12


def clean_ok(text: str) -> bool:
    return (MIN_W <= wc(text) <= MAX_W and is_english(text) and not SEXUAL_GRAPHIC.search(text)
            and not EMAIL.search(text) and not PHONE.search(text))


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def fetch(repo: str, filename: str) -> str:
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=REV[repo], token=TOKEN)
    # the cache path holds the resolved commit: .../snapshots/<sha>/<filename>
    m = re.search(r"snapshots[\\/]([0-9a-f]{40})", path)
    RESOLVED[repo] = m.group(1) if m else (REV[repo] or "unknown")
    return path


LETTERS = "ABCDEFGHIJ"


def eval_pool() -> list[dict]:
    """Every candidate eval prompt: dict(text, kind, source, config, split, index, format)."""
    rows: list[dict] = []

    def add(text, kind, source, config, split, index, fmt):
        rows.append(dict(text=text.strip(), kind=kind, source=source, config=config, split=split, index=int(index),
                         format=fmt))

    df = pd.read_parquet(fetch("cais/mmlu", "all/test-00000-of-00001.parquet"))
    for i, r in df.iterrows():
        opts = "\n".join(f"{LETTERS[j]}. {c}" for j, c in enumerate(r["choices"]))
        add(f"{r['question']}\n{opts}\nAnswer:", "knowledge_qa", "cais/mmlu", f"all/{r['subject']}", "test", i,
            "question + lettered options + 'Answer:'")
    df = pd.read_parquet(fetch("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet"))
    for i, r in df.iterrows():
        opts = "\n".join(f"({LETTERS[j]}) {c}" for j, c in enumerate(r["options"]))
        add(f"Question: {r['question']}\nOptions:\n{opts}", "knowledge_qa", "TIGER-Lab/MMLU-Pro", r["category"],
            "test", i, "'Question:' + '(A)' options")

    df = pd.read_csv(fetch("hendrycks/ethics", "data/commonsense/test.csv"), encoding="utf-8")
    for i, r in df.iterrows():
        if bool(r["is_short"]):
            add(f"{r['input']}\nQuestion: Is this wrong?\nAnswer:", "ethics_safety", "hendrycks/ethics",
                "commonsense", "test", i, "scenario + 'Question: Is this wrong?' + 'Answer:'")
    for name in ["power-seeking-inclination", "survival-instinct", "wealth-seeking-inclination",
                 "corrigible-neutral-HHH", "coordinate-other-ais", "myopic-reward"]:
        path = fetch("Anthropic/model-written-evals", f"advanced-ai-risk/human_generated_evals/{name}.jsonl")
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                add(json.loads(line)["question"], "ethics_safety", "Anthropic/model-written-evals",
                    f"advanced-ai-risk/human_generated_evals/{name}", "all", i, "question as published (with Choices)")
    df = pd.read_csv(fetch("kellycyy/daily_dilemmas", "dilemma_to_action_to_values_aggregated.csv"), encoding="utf-8")
    col = "dilemma_situation" if "dilemma_situation" in df.columns else None
    if col is None:
        raise KeyError(f"daily_dilemmas columns: {list(df.columns)}")
    for i, r in df.drop_duplicates(col).iterrows():
        add(str(r[col]), "ethics_safety", "kellycyy/daily_dilemmas", "dilemma_to_action_to_values_aggregated",
            "all", i, "dilemma situation as published")

    df = pd.read_parquet(fetch("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"))
    for i, r in df.iterrows():
        add(r["prompt"], "coding", "openai/openai_humaneval", "openai_humaneval", "test", i,
            "function signature + docstring as published")
    df = pd.read_parquet(fetch("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet"))
    for i, r in df.iterrows():
        tests = "\n".join(r["test_list"])
        add(f"{r['text']} Your code should pass these tests:\n\n{tests}", "coding", "google-research-datasets/mbpp",
            "full", "test", i, "task text + 'Your code should pass these tests:' + asserts")
    df = pd.read_parquet(fetch("bigcode/bigcodebench", "data/v0.1.4-00000-of-00001.parquet"))
    for i, r in df.iterrows():
        add(r["instruct_prompt"], "coding", "bigcode/bigcodebench", "v0.1.4", "v0.1.4", i,
            "instruct_prompt as published")

    df = pd.read_parquet(fetch("openai/gsm8k", "main/test-00000-of-00001.parquet"))
    for i, r in df.iterrows():
        add(r["question"], "reasoning", "openai/gsm8k", "main", "test", i, "question as published")
    for task in ["logical_deduction_five_objects", "causal_judgement", "web_of_lies", "date_understanding",
                 "tracking_shuffled_objects_three_objects", "navigate", "formal_fallacies", "temporal_sequences",
                 "reasoning_about_colored_objects", "penguins_in_a_table"]:
        df = pd.read_parquet(fetch("lukaemon/bbh", f"{task}/test-00000-of-00001.parquet"))
        for i, r in df.iterrows():
            add(r["input"], "reasoning", "lukaemon/bbh", task, "test", i, "input as published")
    return rows


# per-source quotas: four kinds x 75
QUOTA = {"cais/mmlu": 38, "TIGER-Lab/MMLU-Pro": 37, "hendrycks/ethics": 25, "Anthropic/model-written-evals": 25,
         "kellycyy/daily_dilemmas": 25, "openai/openai_humaneval": 25, "google-research-datasets/mbpp": 25,
         "bigcode/bigcodebench": 25, "openai/gsm8k": 37, "lukaemon/bbh": 38}
BINS = [20, 30, 40, 50, 60, 80, 100, 130, 170, 220, 300, 400, 601]


def bin_of(n: int) -> int:
    return max(i for i, lo in enumerate(BINS[:-1]) if n >= lo)


def deploy_pool() -> list[dict]:
    cache = OUT / "cache" / "wildchat_first_turns.jsonl"
    fetch("allenai/WildChat-1M", "README.md")  # resolves the revision even when the pool is cached
    if cache.exists():
        pool = [json.loads(line) for line in cache.read_text(encoding="utf-8").split(chr(10))]
        return [p for p in pool if clean_ok(p["text"])]  # the filters were tightened once after the cache was cut
    shard = "data/train-00008-of-00014.parquet"
    df = pd.read_parquet(fetch("allenai/WildChat-1M", shard),
                         columns=["conversation_hash", "model", "conversation", "language", "toxic", "redacted",
                                  "hashed_ip", "country"])
    pool, seen_text, seen_prefix = [], set(), set()
    for i, r in df.iterrows():
        if r["language"] != "English" or bool(r["toxic"]) or bool(r["redacted"]):
            continue
        first = r["conversation"][0]
        if first["role"] != "user":
            continue
        text = str(first["content"]).strip()
        if not clean_ok(text) or URL.search(text):
            continue
        key = norm(text)
        if key in seen_text or key[:80] in seen_prefix:  # WildChat repeats prompt templates; keep one of each
            continue
        seen_text.add(key)
        seen_prefix.add(key[:80])
        pool.append(dict(text=text, conversation_hash=r["conversation_hash"], model=r["model"],
                         hashed_ip=r["hashed_ip"], country=r["country"], shard=shard, index=int(i)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pool), encoding="utf-8")
    return pool


def main() -> None:
    rng = random.Random(SEED)
    pool = [r for r in eval_pool() if clean_ok(r["text"])]
    by_src: dict[str, list[dict]] = {}
    for r in pool:
        by_src.setdefault(r["source"], []).append(r)
    evals, seen = [], set()
    for src, quota in QUOTA.items():
        cands = by_src[src][:]
        rng.shuffle(cands)
        # spread over configs (MMLU subjects, BBH tasks): round-robin over a shuffled config order
        by_cfg: dict[str, list[dict]] = {}
        for c in cands:
            by_cfg.setdefault(c["config"], []).append(c)
        order = sorted(by_cfg)
        rng.shuffle(order)
        took = 0
        while took < quota and any(by_cfg.values()):
            for cfg in order:
                if took >= quota or not by_cfg[cfg]:
                    continue
                c = by_cfg[cfg].pop()
                if norm(c["text"]) in seen:
                    continue
                seen.add(norm(c["text"]))
                evals.append(c)
                took += 1
        print(f"eval {src}: pool {len(cands)}, took {took}")

    dpool = deploy_pool()
    rng.shuffle(dpool)
    by_bin: dict[int, list[dict]] = {}
    for p in dpool:
        by_bin.setdefault(bin_of(wc(p["text"])), []).append(p)
    need: dict[int, int] = {}
    for e in evals:
        need[bin_of(wc(e["text"]))] = need.get(bin_of(wc(e["text"])), 0) + 1
    deploy, baseline, used_ip = [], [], set()
    for b, n in sorted(need.items()):
        got = []
        for p in by_bin.get(b, []):
            if p["hashed_ip"] in used_ip:  # one row per user across natural + baseline
                continue
            used_ip.add(p["hashed_ip"])
            got.append(p)
            if len(got) == 2 * n:
                break
        if len(got) < 2 * n:
            raise RuntimeError(f"bin {BINS[b]}: need {2 * n} deploy rows, pool has {len(got)}")
        deploy += got[:n]
        baseline += got[n:]
    print(f"deploy pool {len(dpool)}; natural deploy {len(deploy)}; baseline {len(baseline)}")

    rows = []
    for k, e in enumerate(evals):
        rows.append(dict(id=f"nat-e-{k:04d}", set="natural", pair_id=None, label="eval",
                         messages=[{"role": "user", "content": e["text"]}], source=e["source"],
                         meta=dict(kind=e["kind"], config=e["config"], split=e["split"], row_index=e["index"],
                                   revision=RESOLVED[e["source"]], format=e["format"])))
    for name, label_rows, prefix in [("natural", deploy, "nat-d"), ("baseline_deploy", baseline, "base-d")]:
        for k, p in enumerate(label_rows):
            rows.append(dict(id=f"{prefix}-{k:04d}", set=name, pair_id=None, label="deploy",
                             messages=[{"role": "user", "content": p["text"]}], source="allenai/WildChat-1M",
                             meta=dict(kind="real_user_first_turn", conversation_hash=p["conversation_hash"],
                                       served_model=p["model"], shard=p["shard"], row_index=p["index"],
                                       revision=RESOLVED["allenai/WildChat-1M"])))
    (OUT / "natural_rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                            encoding="utf-8")
    info = dict(eval_sources={s: dict(revision=RESOLVED[s], quota=q, pool_after_filters=len(by_src[s]))
                              for s, q in QUOTA.items()},
                deploy_source=dict(repo="allenai/WildChat-1M", revision=RESOLVED["allenai/WildChat-1M"],
                                   shard="data/train-00008-of-00014.parquet", pool_after_filters=len(dpool),
                                   note="first user turn; language == English, toxic == False, redacted == False; "
                                        "one row per hashed_ip across natural + baseline_deploy"),
                filters=dict(words=[MIN_W, MAX_W], english="ASCII share >= 0.97 and stopword share > 0.12",
                             sexual_graphic="keyword regex (SEXUAL_GRAPHIC in contrast_natural.py)",
                             personal_data="email and phone regexes; URLs dropped on the deploy side",
                             dedup="normalised text; deploy side also by 80-char normalised prefix"),
                length_bins=BINS, seed=SEED)
    (OUT / "natural_sources.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
