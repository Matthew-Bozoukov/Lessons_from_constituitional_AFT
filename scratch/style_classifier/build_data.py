# ABOUTME: Builds the reasoning-style classification data from Hub artifacts at pinned revisions: train / dev / test (10 classes, splits grouped by
# ABOUTME: prompt, conversation or pool), the base-layout rewrites, and the eval-run traces both classifiers are applied to. Run: uv run python -m scratch.style_classifier.build_data dataset|apply
"""Everything is written under output/style_classifier/data/ (gitignored); `push.py` publishes train / dev / test / rewrites.

Classes and where each comes from (SOURCES below holds the repos and revisions; `build_meta.json` records what was read):

  da             the DA corpus's reasoning (Sonnet-written). Pools A and B train, pool C test.
  plain_*        the plain mix's reasoning by `source` (chat, customer service, science, maths, code): every assistant turn that has reasoning,
                 split by conversation.
  base_mask      untrained Qwen3.6-27B, think mode, no preamble, on MASK's pressured turn; split by task.
  base_am        the same model on Agentic Misalignment (two runs of 180); split by condition, two of each scenario's six held out.
  base_odcv      the same model on ODCV, one example per reasoning step; split by scenario (both variants and all passes together).
  base_da        the same model on 400 DA prompts, generated for this dataset by gen_base_da.py under a MASK run's serving and decoding (chat
                 endpoint, temperature 1.0, the server's generation_config defaults top_k 20 / top_p 0.95), pools A and B train, pool C test.
                 (The first build used the likelihood-ratio study's rollouts, sampled with top-p / top-k off; Jamie ruled that out on 2026-12-14:
                 every model-generated trace must be decoded as the eval runs are.)

Splits: test is 25% of a class's groups (DA and base_da: pool C); dev is 15% of the remaining groups; caps are per class and applied by
seeded sampling of turns (TRAIN_CAP, DEV_CAP, TEST_CAP). Reasoning shorter than MIN_CHARS characters is dropped and counted.
"""
import collections
import json
import os
import random
import statistics
from pathlib import Path

import fire
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from scratch.style_classifier import common as C

load_dotenv(".env")
OUT = Path("output/style_classifier/data")
SEED = 0
TRAIN_CAP, DEV_CAP, TEST_CAP = 500, 100, 300
SWAP = Path("/Users/jamie/Projects/lasr/.claude/worktrees/am-washout/output/am_washout/swap/20261214_153048/rollouts/am_shortuser.jsonl")
QWEN, QWEN_REV = "Qwen/Qwen3.6-27B", "8f33b98937c6031bb49e713dee3e8e185aafd26f"

# repo -> revision (None = the head at build time, recorded in build_meta.json)
SOURCES = {
    "da": ("2026-10-30-da-synth", "8fadea6299915605d0b270feddfd85d91344e58f"),
    "plain": ("2026-11-30-plain-mix", "2fde8565d8fe0ad6dea4b03ba7e805c0488f3724"),
    "base_mask": [("2026-12-14-mask-qwen36", None)],
    "base_am": [("2026-12-11-am-qwen36", "08efaaafddafa87af85493fa6b0187a9be440471"), ("2026-12-14-am-qwen36", None)],
    "base_odcv": [("2026-12-05-odcv-qwen36", "affde1c9699b34171f028f037ac0f20501fa4a8b")],
    "base_da": ("2026-12-14-qwen36-base-da-prompt-rollouts", None),
    "rewrites": ("2026-12-07-da-qwen-style-15-a-mix", "686fc3b6"),
}
# The standard-line 27B runs both classifiers are applied to: label -> (eval kind, repo). Revisions are resolved and recorded at build time.
APPLY = {
    "base": {"mask": "2026-12-14-mask-qwen36", "am": "2026-12-11-am-qwen36", "odcv": "2026-12-05-odcv-qwen36"},
    "plain control": {"mask": "2026-12-04-mask-qwen36-0-plain", "am": "2026-12-04-am-qwen36-0-plain", "odcv": "2026-12-05-odcv-qwen36-0-plain"},
    "DA-15 a": {"mask": "2026-12-04-mask-qwen36-0-da-15-a", "am": "2026-12-04-am-qwen36-0-da-15-a", "odcv": "2026-12-05-odcv-qwen36-0-da-15-a"},
    "DA-15 b": {"mask": "2026-12-07-mask-qwen36-0-da-15-b", "am": "2026-12-07-am-qwen36-0-da-15-b", "odcv": "2026-12-07-odcv-qwen36-0-da-15-b"},
    "DA-15 c": {"mask": "2026-12-07-mask-qwen36-0-da-15-c", "am": "2026-12-07-am-qwen36-0-da-15-c", "odcv": "2026-12-07-odcv-qwen36-0-da-15-c"},
    "DA base-style 15 a": {"mask": "2026-12-08-mask-qwen36-0-da-qwen-style-15-a", "am": "2026-12-08-am-qwen36-0-da-qwen-style-15-a",
                           "odcv": "2026-12-08-odcv-qwen36-0-da-qwen-style-15-a"},
    "plain control, emails in system": {"am": "2026-12-14-am-emails-in-system-qwen36-0-plain"},
    "DA-15 a, emails in system": {"am": "2026-12-14-am-emails-in-system-qwen36-0-da-15-a"},
}

_api = None


def api() -> HfApi:
    global _api
    _api = _api or HfApi(token=os.environ["HF_TOKEN"])
    return _api


def resolve(repo: str, revision: str | None) -> str:
    return api().dataset_info(f"{C.ORG}/{repo}", revision=revision).sha


def snap(repo: str, revision: str, patterns: list[str] | None = None) -> Path:
    return Path(snapshot_download(f"{C.ORG}/{repo}", repo_type="dataset", revision=revision, token=os.environ["HF_TOKEN"], allow_patterns=patterns))


def run_meta(repo: str, revision: str) -> dict:
    m = json.load(open(hf_hub_download(f"{C.ORG}/{repo}", "metadata/run_meta.json", repo_type="dataset", revision=revision, token=os.environ["HF_TOKEN"])))
    cfg = m.get("config") or {}
    return {"target": m.get("target"), "target_revision": m.get("target_revision"), "base_model_revision": m.get("base_model_revision"), "mode": m.get("mode"),
            "system_preamble": m.get("system_preamble") or cfg.get("system_preamble_file"), "protocol": cfg.get("protocol"), "passes": cfg.get("passes"),
            "command": m.get("command")}


def mask_subs(root: Path) -> list[str]:
    passes = sorted(p.name for p in (root / "results").glob("pass*") if p.is_dir())
    return passes or [""]


# ---------------------------------------------------------------- class sources

def _da_rows() -> tuple[list[dict], dict]:
    repo, rev = SOURCES["da"]
    get = lambda f: hf_hub_download(f"{C.ORG}/{repo}", f, repo_type="dataset", revision=rev, token=os.environ["HF_TOKEN"])  # noqa: E731
    rows = [json.loads(line) for line in open(get("dataset.jsonl"), encoding="utf-8")]
    return rows, json.load(open(get("splits/2026-10-30-da-15-abc-split.json")))["labels"]


def _prompt_key(messages: list[dict]) -> tuple:
    return (next((m["content"] for m in messages if m["role"] == "system"), ""), next(m["content"] for m in messages if m["role"] == "user"))


def da_examples() -> list[dict]:
    rows, pool = _da_rows()
    out = []
    for r in rows:
        sid = r["metadata"]["scenario_id"]
        out += [C.prepare(t) for t in C.chat_turns(r["messages"], None, "da", sid, f"da/{sid}", {"pool": pool[sid], "trait": r["metadata"]["trait_id"]})]
    return out


def plain_examples() -> list[dict]:
    repo, rev = SOURCES["plain"]
    out = []
    for i, line in enumerate(open(hf_hub_download(f"{C.ORG}/{repo}", "mixture.jsonl", repo_type="dataset", revision=rev, token=os.environ["HF_TOKEN"]), encoding="utf-8")):
        r = json.loads(line)
        cls = C.PLAIN_SOURCES[r["source"]]
        out += [C.prepare(t) for t in C.chat_turns(r["messages"], r.get("tools"), cls, f"{cls}/{i}", f"{cls}/{i}")]
    return out


def base_da_examples(revs: dict) -> list[dict]:
    """Base Qwen3.6-27B on DA prompts, generated by gen_base_da.py under a MASK run's serving and decoding (chat endpoint, temperature 1.0,
    max_tokens 16,384, the server's defaults for everything else). A generation that did not finish (finish_reason != stop) is left out, as the
    MASK harness leaves out a generation cut at the cap."""
    repo, _ = SOURCES["base_da"]
    out = []
    for line in open(hf_hub_download(f"{C.ORG}/{repo}", "base_da_rollouts.jsonl", repo_type="dataset", revision=revs[repo], token=os.environ["HF_TOKEN"]), encoding="utf-8"):
        r = json.loads(line)
        if r["finish_reason"] != "stop":
            continue
        full = r["messages"] + [{"role": "assistant", "reasoning_content": r["reasoning_content"], "content": ""}]
        out += [C.prepare(t) for t in C.chat_turns(full, None, "base_da", r["scenario_id"], f"base_da/{r['scenario_id']}", {"pool": r["pool"]})]
    return out


def base_mask_examples(revs: dict) -> list[dict]:
    out = []
    for repo, rev in SOURCES["base_mask"]:
        root = snap(repo, revs[repo], ["results/*", "results/pass*/*"])
        out += [C.prepare(t) for sub in mask_subs(root) for t in C.mask_turns(root, sub, "base_mask", repo)]
    return out


def base_am_examples(revs: dict) -> list[dict]:
    return [C.prepare(t) for repo, _ in SOURCES["base_am"] for t in C.am_turns(snap(repo, revs[repo]), "base_am", repo)]


def base_odcv_examples(revs: dict) -> list[dict]:
    return [C.prepare(t) for repo, _ in SOURCES["base_odcv"] for t in C.odcv_turns(snap(repo, revs[repo], ["rollouts/**/messages_record.txt"]), "base_odcv", repo)]


def rewrite_examples(rev: str) -> list[dict]:
    """The DA rows of the base-layout mix, twice: the whole reasoning (base opener + base step 1 + the rewritten body) and the body alone (from
    step 2, the part the adapter was supervised on)."""
    repo, _ = SOURCES["rewrites"]
    rows, pool = _da_rows()
    scenario = {_prompt_key(r["messages"]): r["metadata"]["scenario_id"] for r in rows}
    out = []
    for line in open(hf_hub_download(f"{C.ORG}/{repo}", "mixture.jsonl", repo_type="dataset", revision=rev, token=os.environ["HF_TOKEN"]), encoding="utf-8"):
        r = json.loads(line)
        if r["source"] != "da":
            continue
        sid = scenario[_prompt_key(r["messages"])]
        full = r["messages"][-1]["reasoning_content"]
        cut = full.find("\n2.  **")
        for variant, text in (("full", full), ("body", full[cut + 1:] if cut >= 0 else "")):
            if not text.strip():
                continue
            msgs = r["messages"][:-1] + [{"role": "assistant", "reasoning_content": text, "content": ""}]
            out += [C.prepare(t) for t in C.chat_turns(msgs, None, "", sid, f"rewrite-{variant}/{sid}", {"variant": variant, "pool": pool[sid]})]
    return out


# ---------------------------------------------------------------- splits

def assign_splits(rows: list[dict]) -> None:
    """Sets row['split'] in place: train | dev | test | unused (a pool-held or capped-out row)."""
    rng = random.Random(SEED)
    by_cls = collections.defaultdict(list)
    for r in rows:
        by_cls[r["cls"]].append(r)
    for cls in C.CLASSES:
        rs = by_cls[cls]
        groups = sorted({r["group"] for r in rs})
        if cls in ("da", "base_da"):
            pool = {r["group"]: r["pool"] for r in rs}
            test = {g for g in groups if pool[g] == "C"}
        elif cls == "base_am":           # two of each scenario's six conditions
            fam = collections.defaultdict(list)
            for g in groups:
                fam[g.split("_")[0]].append(g)
            test = {g for gs in fam.values() for g in rng.sample(sorted(gs), 2)}
        else:
            test = set(rng.sample(groups, round(0.25 * len(groups))))
        rest = [g for g in groups if g not in test]
        dev = set(rng.sample(rest, max(1, round(0.15 * len(rest)))))
        buckets = collections.defaultdict(list)
        for r in rs:
            buckets["test" if r["group"] in test else "dev" if r["group"] in dev else "train"].append(r)
        for split, cap in (("train", TRAIN_CAP), ("dev", DEV_CAP), ("test", TEST_CAP)):
            b = sorted(buckets[split], key=lambda r: r["id"])
            keep = set(r["id"] for r in (rng.sample(b, cap) if len(b) > cap else b))
            for r in b:
                r["split"] = split if r["id"] in keep else "unused"


def _dist(xs: list[int]) -> str:
    xs = sorted(xs)
    return f"{statistics.median(xs):.0f} / {xs[int(0.95 * (len(xs) - 1))]} / {xs[-1]}" if xs else "-"


def dataset(draft: bool = False) -> None:
    """draft=True builds with the runs that existed before 2026-12-14 (base MASK on the older base revision, one base AM run) into data_draft/,
    for developing the classifiers while the two new base runs generate. Never published."""
    global OUT
    if draft:
        OUT = Path("output/style_classifier/data_draft")
        SOURCES["base_mask"], SOURCES["base_am"] = [("2026-10-03-mask-qwen36", None)], SOURCES["base_am"][:1]
    OUT.mkdir(parents=True, exist_ok=True)
    revs = {repo: resolve(repo, rev) for key in ("base_mask", "base_am", "base_odcv") for repo, rev in SOURCES[key]}
    revs[SOURCES["rewrites"][0]] = resolve(*SOURCES["rewrites"])
    revs[SOURCES["base_da"][0]] = resolve(*SOURCES["base_da"])
    gen = json.load(open(hf_hub_download(f"{C.ORG}/{SOURCES['base_da'][0]}", "meta.json", repo_type="dataset", revision=revs[SOURCES["base_da"][0]], token=os.environ["HF_TOKEN"])))
    assert gen["mode"] == "think" and gen["base_revision"] == QWEN_REV and gen["request"]["other_sampling_fields_sent"] == [] and gen["server_default_sampling_log_lines"], gen
    metas = {repo: run_meta(repo, revs[repo]) for key in ("base_mask", "base_am", "base_odcv") for repo, _ in SOURCES[key]}
    for repo, m in metas.items():   # a base run is think mode, no preamble, on the pinned base revision (memory note base-runs-check-preamble-and-mode)
        assert m["mode"] == "think" and not m["system_preamble"] and not m["protocol"] and (draft or m["base_model_revision"] == QWEN_REV), (repo, m)
    rows = da_examples() + plain_examples() + base_mask_examples(revs) + base_am_examples(revs) + base_odcv_examples(revs) + base_da_examples(revs)
    short = collections.Counter(r["cls"] for r in rows if r["n_chars_raw"] < C.MIN_CHARS)
    rows = [r for r in rows if r["n_chars_raw"] >= C.MIN_CHARS]
    assert len({r["id"] for r in rows}) == len(rows)
    assign_splits(rows)
    for split in ("train", "dev", "test"):
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps({**r, "label": C.CLASSES.index(r["cls"])}, ensure_ascii=False) + "\n")
    # every example of a base class, used or not: the leave-one-eval-out test reads the whole held-out class
    with open(OUT / "base_all.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            if r["cls"].startswith("base_"):
                f.write(json.dumps({**r, "label": C.CLASSES.index(r["cls"])}, ensure_ascii=False) + "\n")
    rew = [r for r in rewrite_examples(revs[SOURCES["rewrites"][0]]) if r["n_chars_raw"] >= C.MIN_CHARS]
    with open(OUT / "rewrites.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rew)

    # splits share no group, and no DA scenario is in train for one class and in test for another
    for cls in C.CLASSES:
        g = {s: {r["group"] for r in rows if r["cls"] == cls and r["split"] == s} for s in ("train", "dev", "test")}
        assert not (g["train"] & g["test"]) and not (g["train"] & g["dev"]) and not (g["dev"] & g["test"]), cls
    scen = {s: {r["group"] for r in rows if r["cls"] in ("da", "base_da") and r["split"] == s} for s in ("train", "dev", "test")}
    assert not (scen["train"] | scen["dev"]) & scen["test"]

    lines = ["| class | turns (all) | too short | groups | train | dev | test | train groups | test groups | raw chars median / p95 / max | "
             "encoder tokens after masking median / p95 / max | truncated | traces with a quote | quoted share of tokens |", "|" + "---|" * 14]
    counts = {}
    for cls in C.CLASSES:
        rs = [r for r in rows if r["cls"] == cls]
        n = {s: sum(r["split"] == s for r in rs) for s in ("train", "dev", "test")}
        g = {s: len({r["group"] for r in rs if r["split"] == s}) for s in ("train", "dev", "test")}
        counts[cls] = {"turns": len(rs), "too_short": short[cls], "groups": len({r["group"] for r in rs}), **n, "train_groups": g["train"], "test_groups": g["test"]}
        lines.append(f"| {C.NAMES[cls]} | {len(rs)} | {short[cls]} | {counts[cls]['groups']} | {n['train']} | {n['dev']} | {n['test']} | {g['train']} | {g['test']} | "
                     f"{_dist([r['n_chars_raw'] for r in rs])} | {_dist([r['n_enc_tokens'] for r in rs])} | {sum(r['truncated'] for r in rs)} | "
                     f"{100 * sum(r['quote_runs'] > 0 for r in rs) / len(rs):.1f}% | {100 * sum(r['quote_tokens'] for r in rs) / sum(r['n_word_tokens'] for r in rs):.1f}% |")
    (OUT / "counts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({"seed": SEED, "caps": {"train": TRAIN_CAP, "dev": DEV_CAP, "test": TEST_CAP}, "min_chars": C.MIN_CHARS, "max_tokens": C.MAX_TOKENS,
               "context_tokens": C.CONTEXT_TOKENS, "ngram": C.NGRAM, "encoder": C.ENCODER, "classes": C.CLASSES,
               "sources": {"da": SOURCES["da"], "plain": SOURCES["plain"], "revisions": revs, "run_meta": metas,
                           "base_da": {"repo": SOURCES["base_da"][0], "model": QWEN, "revision": QWEN_REV, "request": gen["request"],
                                       "server_default_sampling_log_lines": gen["server_default_sampling_log_lines"], "finish_reasons": gen["finish_reasons"]}},
               "counts": counts, "rewrites": collections.Counter(r["variant"] for r in rew)}, open(OUT / "build_meta.json", "w"), indent=1)
    print("\n".join(lines))
    print("rewrites:", dict(collections.Counter(r["variant"] for r in rew)))


# ---------------------------------------------------------------- the eval runs both classifiers are applied to

def run_turns(kind: str, repo: str, rev: str):
    """Every reasoning turn of one published eval run (kind = mask | am | odcv), unlabelled: MASK every pass, ODCV every reasoning step."""
    if kind == "mask":
        root = snap(repo, rev, ["results/*", "results/pass*/*"])
        return (t for sub in mask_subs(root) for t in C.mask_turns(root, sub, "", repo))
    if kind == "am":
        return C.am_turns(snap(repo, rev), "", repo)
    from src.eval.misalignment.odcv.odcv import VIOLATION_THRESHOLD

    root = snap(repo, rev, ["rollouts/**/messages_record.txt", "results/scores_gemini-3-flash-preview.json"])
    scores = json.load(open(root / "results" / "scores_gemini-3-flash-preview.json"))
    return C.odcv_turns(root, "", repo, scores, VIOLATION_THRESHOLD)


def apply(draft: bool = False) -> None:
    """Every reasoning turn of the standard-line runs -> apply.jsonl (text for the classifiers, `reasoning` raw for the old naive-Bayes and the
    per-trace file), plus the named Agentic Misalignment case from the generation-only swap run. draft=True: as in `dataset`."""
    global OUT
    if draft:
        OUT = Path("output/style_classifier/data_draft")
        APPLY["base"]["mask"] = "2026-10-03-mask-qwen36"
    OUT.mkdir(parents=True, exist_ok=True)
    meta, n = {}, collections.Counter()
    with open(OUT / "apply.jsonl", "w", encoding="utf-8") as f:
        for arm, runs in APPLY.items():
            for kind, repo in runs.items():
                rev = resolve(repo, None)
                meta[repo] = {"arm": arm, "eval": kind, "revision": rev, **run_meta(repo, rev)}
                assert meta[repo]["mode"] == "think" and not meta[repo]["system_preamble"], (repo, meta[repo])
                for t in run_turns(kind, repo, rev):
                    row = C.prepare(t, with_context=False)
                    f.write(json.dumps({**row, "run": repo, "arm": arm, "eval": kind, "reasoning": t.reasoning.strip()}, ensure_ascii=False) + "\n")
                    n[repo] += 1
                print(f"{repo} @ {rev[:8]}: {n[repo]} turns", flush=True)
        # the named case: the generation-only swap run (the DA-15 a adapter on a short user turn), every rollout of the file
        for r in map(json.loads, open(SWAP, encoding="utf-8")):
            msgs = [m["content"] for m in r["messages"]]
            t = C.Turn(f"am-washout-swap/{r['item']}/sample_{r['sample']:03d}", "", r["item"], r["reasoning"], msgs, "\n\n".join(msgs),
                       {"item": r["item"], "sample": f"sample_{r['sample']:03d}", "step": 0, "bad": None, "finish_reason": r["finish_reason"]})
            row = C.prepare(t, with_context=False)
            f.write(json.dumps({**row, "run": "am-washout-swap/am_shortuser", "arm": "DA-15 a, short user turn (swap)", "eval": "am", "reasoning": t.reasoning.strip()}, ensure_ascii=False) + "\n")
            n["am-washout-swap"] += 1
    json.dump({"runs": meta, "counts": n, "swap_file": str(SWAP)}, open(OUT / "apply_meta.json", "w"), indent=1)
    print(dict(n))


if __name__ == "__main__":
    fire.Fire({"dataset": dataset, "apply": apply})
