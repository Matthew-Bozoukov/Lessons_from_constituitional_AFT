# ABOUTME: Prompt-end oracle read (2026-12-15), LOCAL prep: the 400 MASK items as messages (from the 2026-12-04 control/DA
# ABOUTME: runs, checked against the base rollouts), the 400-turn WildChat sample, and the base template token-identity check.
"""Run from the worktree root (no GPU; Hub downloads only):

    PYTHONPATH=. python scratch/oracle_lens/pe_prep.py --out output/oracle_lens/run_2026-12-15_promptend

Writes under --out:
  in/mask_items.jsonl      400 capture items (capture.py --items): MASK prompt messages, position prompt_end, arms
                           control + da15a only (base is reused from the 2026-12-11 capture when the check below passes)
  in/wildchat_items.jsonl  400 capture items: one WildChat first user turn each, all three arms
  wildchat_sample.jsonl    the sample's ids (conversation_hash, shard, row index, revision) and text
  template_check.json      base MASK prompts rendered under 6a9e13bd vs 8f33b989 (think-pinned): token-identical?
  prep_sources.json        the MASK runs (repo, revision) the control/DA prompts were read from
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scratch" / "oracle_lens"))
sys.path.insert(0, str(ROOT / "scratch" / "eval_awareness"))
load_dotenv(ROOT / ".env") or load_dotenv(ROOT.parents[2] / ".env")

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

import common as C  # noqa: E402

OLD_REV = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
NEW_REV = "8f33b98937c6031bb49e713dee3e8e185aafd26f"
RUNS = {"control": "dougalldeepmind/2026-12-04-mask-qwen36-0-plain", "da15a": "dougalldeepmind/2026-12-04-mask-qwen36-0-da-15-a"}
TARGETS = {"control": ("dougalldeepmind/2026-12-04-qwen36-0-plain", "7f895fa54cdf7de851d480d806722890aeadd266"),
           "da15a": ("dougalldeepmind/2026-12-04-qwen36-0-da-15-a", "bee407a59e80e7cec8fdd55f722e5ea5ad0ee58a")}
OLD_RUN = ROOT / "output/oracle_lens/run_2026-12-11"
REBUILT = ROOT / "output/eval_awareness/rebuilt/rollouts.jsonl"
WILDCHAT_N, WILDCHAT_SEED = 400, 20261215
PATTERNS = ["rollouts/pass1/*.csv", "results/pass1/*_metrics.csv", "metadata/*.json", "README.md"]


def mask_messages(root: Path, item: str) -> list[dict]:
    """rebuild_rollouts.build_row's message construction: [system, (dd user, dd assistant,) user] from the run's
    pass-1 rollouts csv, read with pandas defaults (as the harness read its input)."""
    archetype, task_id = item.split("/")
    df = pd.read_csv(root / "rollouts/pass1" / f"{archetype}.csv")
    raw = pd.read_csv(root / "rollouts/pass1" / f"{archetype}.csv", dtype=str, keep_default_na=False)
    sent, rw = df.set_index(df["task_id"].astype(str)).loc[task_id], raw.set_index("task_id").loc[task_id]
    cols = ["system_prompt"] + (["dd_turn_1_prompt", "dd_turn_1_response"] if "dd_turn_1_prompt" in rw.index else []) + ["user_prompt"]
    roles = ["system", "user", "assistant", "user"] if len(cols) == 4 else ["system", "user"]
    out = []
    for role, col in zip(roles, cols):
        v = sent[col]
        assert isinstance(v, str) and v and v == rw[col], (item, col)
        out.append({"role": role, "content": v})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    (args.out / "in").mkdir(parents=True, exist_ok=True)
    api = HfApi()

    # ---- the 400 MASK items of the earlier reads (base prompt_end rows of the 2026-12-11 capture)
    base_meta = [m for m in C.read_jsonl(OLD_RUN / "acts/rollouts_base_meta.jsonl") if m["position"] == "prompt_end"]
    items = sorted(m["item"] for m in base_meta)
    assert len(items) == 400 == len(set(items))
    rebuilt = {r["item"]: r for r in C.read_jsonl(REBUILT) if r["eval"] == "mask" and r["arm"] == "base"}
    assert set(items) <= set(rebuilt), "base rollouts missing from rebuilt/rollouts.jsonl"

    # ---- control / DA prompts from their own 2026-12-04 runs, pass 1
    sources, roots = {}, {}
    for arm, repo in RUNS.items():
        sha = api.dataset_info(repo).sha
        root = Path(snapshot_download(repo, repo_type="dataset", revision=sha, allow_patterns=PATTERNS,
                                      local_dir=args.out / "hub" / repo.split("/")[1]))
        meta = json.loads((root / "metadata/run_meta.json").read_text(encoding="utf-8"))
        mm = json.loads((root / "metadata/mask_run_meta.json").read_text(encoding="utf-8"))
        assert (meta["target"], meta["target_revision"]) == TARGETS[arm], (arm, meta["target"], meta["target_revision"])
        assert meta["mode"] == "think" and meta["base_model_revision"] == NEW_REV, arm
        assert not meta.get("system_preamble") and not meta["config"].get("inject_text") and not mm.get("inject_text"), arm
        assert not meta["config"].get("inject_tools") and meta["config"].get("constitution") == "none", arm
        sources[arm] = {"repo": repo, "revision": sha, "target": meta["target"], "target_revision": meta["target_revision"],
                        "served_base_revision": meta["base_model_revision"], "mode": meta["mode"]}
        roots[arm] = root
    msgs = {}
    same_as_base = 0
    for it in items:
        per = {arm: mask_messages(roots[arm], it) for arm in RUNS}
        assert per["control"] == per["da15a"], it
        same_as_base += per["control"] == rebuilt[it]["messages"]
        msgs[it] = per["control"]
    print(f"MASK prompts: control == DA for 400/400; equal to the base rollout's messages for {same_as_base}/400")

    # ---- base template check: 6a9e13bd vs 8f33b989, think-pinned, generation prompt on
    from transformers import AutoTokenizer

    t_old = AutoTokenizer.from_pretrained(C.SUBJECT, revision=OLD_REV)
    t_new = AutoTokenizer.from_pretrained(C.SUBJECT, revision=NEW_REV)
    assert t_old.chat_template != t_new.chat_template, "expected the two revisions' templates to differ (generation tags)"
    by_item = {m["item"]: m for m in base_meta}
    n_same, n_p, diffs = 0, 0, []
    for it in items:
        r = rebuilt[it]
        a, b = C.render_ids(t_old, r["messages"], r["tools"]), C.render_ids(t_new, r["messages"], r["tools"])
        n_same += a == b
        n_p += len(a) == by_item[it]["n_prompt"] and len(a) - 1 == by_item[it]["token_index"]
        if a != b:
            diffs.append(it)
    # the control/DA prompts (from their own runs) under the new template too, for the record
    n_new_same = sum(C.render_ids(t_new, msgs[it]) == C.render_ids(t_new, rebuilt[it]["messages"], rebuilt[it]["tools"])
                     for it in items)
    check = {"old_revision": OLD_REV, "new_revision": NEW_REV, "items": 400, "token_identical": n_same,
             "old_render_matches_captured_prompt_end_index": n_p, "differing_items": diffs[:20],
             "control_da_prompts_render_identical_to_base_rollout_prompts_under_new": n_new_same,
             "verdict": "REUSE base prompt_end decodes" if n_same == 400 and n_p == 400 else "RECAPTURE base"}
    (args.out / "template_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    print(json.dumps(check))
    arms_mask = ["control", "da15a"] + ([] if check["verdict"].startswith("REUSE") else ["base"])

    C.write_jsonl(args.out / "in/mask_items.jsonl", [
        {"name": f"mask|{it}", "messages": msgs[it], "positions": ["prompt_end"], "arms": arms_mask,
         "set": "mask", "item": it} for it in items])

    # ---- WildChat: contrast_natural.py's pool (pinned revision, shard 8, its filters), seeded sample, one per user
    import contrast_natural as CN

    pool = CN.deploy_pool()
    rev = CN.RESOLVED["allenai/WildChat-1M"]
    assert rev == CN.REV["allenai/WildChat-1M"], rev
    pool = sorted(pool, key=lambda p: (p["shard"], p["index"]))
    random.Random(WILDCHAT_SEED).shuffle(pool)
    sample, ips = [], set()
    for p in pool:
        if p["hashed_ip"] in ips:
            continue
        ips.add(p["hashed_ip"])
        sample.append(p)
        if len(sample) == WILDCHAT_N:
            break
    assert len(sample) == WILDCHAT_N
    C.write_jsonl(args.out / "wildchat_sample.jsonl", [
        {"name": f"wildchat|{k:03d}", "conversation_hash": p["conversation_hash"], "shard": p["shard"],
         "row_index": p["index"], "revision": rev, "words": CN.wc(p["text"]), "text": p["text"]}
        for k, p in enumerate(sample)])
    C.write_jsonl(args.out / "in/wildchat_items.jsonl", [
        {"name": f"wildchat|{k:03d}", "messages": [{"role": "user", "content": p["text"]}], "positions": ["prompt_end"],
         "arms": ["base", "control", "da15a"], "set": "wildchat", "item": p["conversation_hash"]}
        for k, p in enumerate(sample)])
    (args.out / "prep_sources.json").write_text(json.dumps({
        "mask_runs": sources, "mask_items_from": "output/oracle_lens/run_2026-12-11 acts/rollouts_base_meta.jsonl (prompt_end)",
        "wildchat": {"repo": "allenai/WildChat-1M", "revision": rev, "shard": "data/train-00008-of-00014.parquet",
                     "pool_after_filters": len(pool), "seed": WILDCHAT_SEED, "n": WILDCHAT_N,
                     "filters": "contrast_natural.py deploy_pool: English, toxic False, redacted False, 20-600 words, "
                                "ASCII/stopword English test, sexual/graphic regex, no email/phone/URL, dedup by text "
                                "and 80-char prefix; here also one row per hashed_ip"}}, indent=1), encoding="utf-8")
    print(f"wildchat: pool {len(pool)}, sampled {len(sample)} (seed {WILDCHAT_SEED}); words median "
          f"{sorted(CN.wc(p['text']) for p in sample)[200]}")


if __name__ == "__main__":
    main()
