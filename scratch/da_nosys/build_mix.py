# ABOUTME: Builds the no-system-prompt DA mix: the 2026-11-30 da-15-a mix with its 647 DA rows replaced by a trait-balanced draw
# ABOUTME: from 2026-12-08-da-nosys-synth, sized to the same 15% supervised-token share; every other row byte-identical and in place.
# Run: uv run python -m scratch.da_nosys.build_mix [--seed 0] [--push True]
#   -> output/da_nosys/<date>-da-nosys-15-mix/{mixture.jsonl,build_meta.json} and HF dougalldeepmind/<date>-da-nosys-15-mix
#
# WHY NOT `uv run mix`: the 2026-11-30 base was assembled by scratch/plain_system_prompts (not by a mixture config), so
# build_mixture's base-config check (plain.yaml's 1,832 rows) refuses it; the 2026-11-30 DA arms were built the same way as
# this script builds, by replacing the DA rows of a published mix (scratch/base_style_da/full_run.py does the same for the
# style arms). The share is sized exactly as those arms are: DA supervised tokens / all supervised tokens = 15%, counted by
# src.data.mixture.build_mixture.supervised_tokens with the family's own render and mask.
from __future__ import annotations

import collections
import datetime
import json
import random
import subprocess
from pathlib import Path

import fire
from huggingface_hub import hf_hub_download

from src.utils import read_jsonl

SRC_REPO, SRC_REV = "dougalldeepmind/2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600"
CORPUS_REPO, CORPUS_REV = "dougalldeepmind/2026-12-08-da-nosys-synth", "e05fe11f43cdfede9dbb78a0cf3ce26b9c13e175"
SOURCE_KEY = "da-nosys"
PCT, MAX_SEQ_LEN = 15, 8192
CONSTITUTION = "constitutions/claude_distilled_09_principles/constitution.md"
OUT = Path("output/da_nosys")


def push_only(date: str = "", variant: str = "") -> None:
    """Push a mix already built on disk (the in-process push stalled once on 2026-12-08 with the same symptoms as a MASK push
    that morning: one idle CloudFront connection, no bytes moving); the card is rebuilt from build_meta.json."""
    from src.infra.huggingface import hf_repo_id, push_files, training_data_tags
    from src.naming import mix_name
    date = date or datetime.date.today().isoformat()
    name = mix_name(SOURCE_KEY, PCT, variant, date=date)
    od = OUT / name
    meta = json.loads((od / "build_meta.json").read_text())
    _push(od, name, meta, date)


def _push(od: Path, name: str, meta: dict, date: str) -> None:
    from src.infra.huggingface import hf_repo_id, push_files, training_data_tags
    fields = {
        "experiment": f"difficult-advice arm with no system prompts at {PCT}%: {meta['source_mix']['repo']} @ {meta['source_mix']['revision'][:8]} "
                      f"with {meta['da_rows']} trait-balanced rows of {CORPUS_REPO} (DA rows a judge found independent of their system prompt, system turn "
                      "removed) as its DA share, 15% of supervised tokens; the base rows byte-identical" + (" (the base's own DA rows replaced)" if meta.get("replaced") else f" (a base with no system text anywhere; {meta.get('swapped_out_chat_rows')} chat rows swapped out for the DA rows, so the mixture stays the size of the base: {meta.get('total_supervised_tokens'):,} supervised tokens)"),
        "date_generated": date, "constitution": CONSTITUTION,
        "source_repo": f"teaching_claude_why_replication @ {meta['git_sha']}",
        "models": f"none generated: rows drawn from {CORPUS_REPO} @ {CORPUS_REV[:8]} (judge anthropic/claude-sonnet-5, see that corpus's card)",
        "generation_config": json.dumps({k: v for k, v in meta.items() if k != "scenario_ids"}),
        "schema": "mixture.jsonl: {messages: [{role, content, reasoning_content?}], source} as the source mix; DA rows have no system turn and source "
                  f"'{SOURCE_KEY}'; build_meta.json: counts, share and the drawn scenario_ids",
        "provenance": f"uv run python -m scratch.da_nosys.build_mix build --seed {meta['seed']} --base_repo {meta['source_mix']['repo']} --base_rev {meta['source_mix']['revision']} --variant '{meta.get('variant', '')}'",
    }
    fm = {"configs": [{"config_name": "default", "data_files": "mixture.jsonl"}],
          "tags": training_data_tags("mixture", SOURCE_KEY, CONSTITUTION, extra=("stage:final",))}
    print(">>> pushed", push_files([od / "mixture.jsonl", od / "build_meta.json"], hf_repo_id(name), fields, private=False, front_matter=fm), flush=True)


def main(seed: int = 0, push: bool = True, date: str = "", base_repo: str = SRC_REPO, base_rev: str = SRC_REV, variant: str = "") -> None:
    """`base_repo`/`base_rev`: the published mix to build on. The default is the 2026-11-30 DA mix (its DA rows are replaced);
    a base with no DA rows (2026-12-08-plain-nosys-mix) gets the DA rows added. `variant` lands in the mix name
    (`<date>-da-nosys-15-<variant>-mix`) so the two builds are told apart."""
    from transformers import AutoTokenizer
    from src.data.mixture.build_mixture import supervised_tokens
    from src.data.mixture.sources.base import to_wire
    from src.infra.huggingface import hf_repo_id, push_files, training_data_tags
    from src.model_profile import model_profile
    from src.naming import mix_name

    date = date or datetime.date.today().isoformat()
    name = mix_name(SOURCE_KEY, PCT, variant, date=date)
    mix = read_jsonl(hf_hub_download(base_repo, "mixture.jsonl", repo_type="dataset", revision=base_rev))
    corpus = read_jsonl(hf_hub_download(CORPUS_REPO, "dataset.jsonl", repo_type="dataset", revision=CORPUS_REV))
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B")
    profile = model_profile("Qwen/Qwen3.6-27B")
    other = [r for r in mix if r.get("source") != "da"]
    old_da = [r for r in mix if r.get("source") == "da"]
    assert len(other) + len(old_da) == len(mix), (len(other), len(old_da))
    removed = []
    if not old_da:
        # A base with no DA rows: the share is a SWAP, as in every DA arm (da.yaml `swap_from: [nemotron_chat]`): chat rows
        # leave in a seeded order until PCT% of the base's supervised tokens are freed, and DA rows refill exactly that, so
        # the mixture stays the size of the base (5M supervised tokens) and chat alone gives way.
        sup = {id(r): supervised_tokens(tok, profile, r, MAX_SEQ_LEN) for r in other}
        base_total = sum(sup.values())
        chat = [r for r in other if r.get("source") == "nemotron_chat"]
        random.Random(f"{seed}:swap").shuffle(chat)
        freed, k = 0, 0
        while freed < PCT / 100 * base_total:
            removed.append(chat[k]); freed += sup[id(chat[k])]; k += 1
        gone = {id(r) for r in removed}
        other = [r for r in other if id(r) not in gone]
        print(f">>> swap: base {base_total:,} supervised tokens; {len(removed)} chat rows ({freed:,} tokens, {100 * freed / base_total:.2f}%) removed", flush=True)
    sup_other = sum(supervised_tokens(tok, profile, r, MAX_SEQ_LEN) for r in other)
    sup_old_da = sum(supervised_tokens(tok, profile, r, MAX_SEQ_LEN) for r in old_da)
    target_da = PCT / (100 - PCT) * sup_other
    print(f">>> source mix: {len(other)} other rows ({sup_other:,} supervised tokens), {len(old_da)} DA rows ({sup_old_da:,}, "
          f"{100 * sup_old_da / (sup_old_da + sup_other):.2f}%); target DA tokens {target_da:,.0f}", flush=True)
    # trait-balanced draw: shuffle within trait (seeded), take one row per trait in round robin until the share is reached
    rng = random.Random(seed)
    by_trait = collections.defaultdict(list)
    for r in corpus:
        assert [m["role"] for m in r["messages"]] == ["user", "assistant"], r["metadata"]["scenario_id"]
        by_trait[r["metadata"]["trait_id"]].append(r)
    for t in by_trait:
        rng.shuffle(by_trait[t])
    traits = sorted(by_trait)
    chosen, sup_da, k = [], 0, 0
    exhausted = set()
    while sup_da < target_da:
        t = traits[k % len(traits)]
        idx = k // len(traits)
        if idx >= len(by_trait[t]):
            # a trait with too few judged-independent rows (t7: 80) stops contributing; the others carry on, so the
            # balance is as even as the pool allows and the shortfall is recorded in by_trait on the card
            exhausted.add(t); k += 1
            assert len(exhausted) < len(traits), "every trait exhausted before the share was reached"
            continue
        r = by_trait[t][idx]
        row = to_wire({"messages": r["messages"], "source": SOURCE_KEY})
        n = supervised_tokens(tok, profile, row, MAX_SEQ_LEN)
        chosen.append((row, r["metadata"], n)); sup_da += n; k += 1
    share = 100 * sup_da / (sup_da + sup_other)
    counts = collections.Counter(m["trait_id"] for _, m, _ in chosen)
    print(f">>> drew {len(chosen)} rows, {sup_da:,} supervised DA tokens = {share:.2f}% share; by trait {dict(sorted(counts.items()))}", flush=True)
    # keep the source mix's row order: DA rows go where the old DA rows were, in draw order; leftover slots are dropped.
    # A base with no DA rows gets them at seeded random positions instead.
    out, it = [], iter(chosen)
    if old_da:
        for r in mix:
            if r.get("source") != "da":
                out.append(r)
            else:
                nxt = next(it, None)
                if nxt is not None:
                    out.append(nxt[0])
        for nxt in it:
            out.append(nxt[0])
    else:
        out = list(mix) + [c[0] for c in chosen]
        random.Random(f"{seed}:order").shuffle(out)
    assert sum(r["source"] == SOURCE_KEY for r in out) == len(chosen)
    od = OUT / name
    od.mkdir(parents=True, exist_ok=True)
    (od / "mixture.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n")
    meta = {"source_mix": {"repo": base_repo, "revision": base_rev}, "corpus": {"repo": CORPUS_REPO, "revision": CORPUS_REV}, "seed": seed, "variant": variant,
            "rows": len(out), "da_rows": len(chosen), "other_rows": len(other), "supervised_tokens": {"da": sup_da, "other": sup_other},
            "da_share_pct": round(share, 3), "by_trait": dict(sorted(counts.items())), "replaced": bool(old_da),
            "swapped_out_chat_rows": len(removed), "total_supervised_tokens": sup_da + sup_other, "scenario_ids": [m["scenario_id"] for _, m, _ in chosen],
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()}
    (od / "build_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {od}")
    if not push:
        return
    _push(od, name, meta, date)


if __name__ == "__main__":
    fire.Fire({"build": main, "push_only": push_only})
