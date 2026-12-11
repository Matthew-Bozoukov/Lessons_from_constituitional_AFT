# ABOUTME: The no-system-prompt base: 2026-10-05-plain-mix (no system turns anywhere) minus its science rows (the only rows
# ABOUTME: carrying tool definitions, which the template renders as a system turn), topped back up to 5M supervised tokens.
# Run: uv run python -m scratch.da_nosys.build_base build [--dry False]   -> output/mixture_base/<ts>_plain_nosys/ + HF <date>-plain-nosys-mix
#      uv run python -m scratch.da_nosys.build_base recover [--dry False] -> output/mixture_base/<ts>_plain_noagent/ + HF <date>-plain-noagent-mix
#        (Jamie, 2026-12-10: the published plain-nosys mix with the 2026-11-30 base's WRITTEN system prompts put back on the rows that
#        carry one there, matched by source repo/split/id; nothing regenerated, no agentic rows)
#
# WHY (Jamie, 2026-12-08): remove the system-prompt confound everywhere, not just on the DA side. The 2026-11-30 base has
# written system prompts on 66% of its rows and 457 customer-service rows whose system prompt is the policy they follow; the
# 2026-10-05 base has none, except that 124 of its 189 science rows carry native tool definitions, which Qwen3.6's chat
# template renders as a system turn. So: the 10-05 base's 1,643 chat / maths / code rows kept verbatim (already screened and
# spec-filtered), science dropped, and the 500k lost tokens refilled 50/25/25 from the same cached candidate pools the
# 10-05 build drew from (scratch/nosynth_published_traces/build.py: chat pool screened by labels, patterns and two judges;
# maths and code pools as converted there), rows the base already holds excluded, the top-up spec-filtered by the base's own
# judge (openai/gpt-5.6-terra, src/data/mixture/spec_filter.py) with rejects replaced until the budget is met within 1%.
from __future__ import annotations

import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import fire
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path("scratch/nosynth_published_traces").resolve()))
import build as B  # noqa: E402  (scratch/nosynth_published_traces/build.py: pools, Fit, take_stream, code_row)
import screen  # noqa: E402

from src.utils import read_jsonl, timestamp, write_run_meta  # noqa: E402

BASE_REPO, BASE_REV = "dougalldeepmind/2026-10-05-plain-mix", "019e239ce51f5adbbcaff4f92f26e63fcd31c080"
TARGET = 5_000_005
KEEP = ("nemotron_chat", "nemotron_math", "opencode_reasoning")
TOPUP_SHARE = {"nemotron_chat": 0.5, "nemotron_math": 0.25, "opencode_reasoning": 0.25}  # 45:22.5:22.5 renormalised
FILTER_JUDGE = "openai/gpt-5.6-terra"
CONSTITUTION = "constitutions/claude_distilled_09_principles/constitution.md"
SEED = 0


def pools(fit) -> dict[str, list[dict]]:
    """The candidate pools of the 10-05 build, from its cache (code was never cached: streamed once here and cached)."""
    def pooled(name: str, repo: str, build):
        # The pools are pinned to the revisions the 10-05 base drew from (its cache files), not the Hub's current revision:
        # chat and maths moved on the Hub since, and a re-stream would have re-read 17 GB and re-judged the chat screen.
        cached = sorted(B.CACHE.glob(f"pool_{name.replace('/', '_')}_*_{B.POOL[name.split('/')[0]]}_r{B.POOL_RULES}.json"))
        path = cached[0] if cached else B.CACHE / f"pool_{name.replace('/', '_')}_{B.revision(repo)[:8]}_{B.POOL[name.split('/')[0]]}_r{B.POOL_RULES}.json"
        if path.exists():
            print(f"   pool {name}: {path.name}", flush=True)
            return json.loads(path.read_text(encoding="utf-8"))["rows"]
        why = Counter()
        got = build(why)
        path.write_text(json.dumps({"rows": got, "why": why}, ensure_ascii=False), encoding="utf-8")
        print(f"   streamed {name}: {len(got)} usable rows; skipped {dict(why)}", flush=True)
        return got
    out = {}
    chat = pooled("nemotron_chat", B.CHAT, lambda w: B.take_chat(fit, B.POOL["nemotron_chat"], w))
    labels = {screen.key_of(r): r["origin"]["wildchat_labels"] for r in chat}
    out["nemotron_chat"], _ = screen.clean_only(chat, labels, B.CACHE, Counter())  # cached verdicts: no new judge calls
    out["nemotron_math"] = pooled("nemotron_math", B.MATH, lambda w: B.take_stream(fit, "nemotron_math", B.stream(B.MATH, "train"), B.math_row, B.POOL["nemotron_math"], w))
    out["opencode_reasoning"] = pooled("opencode_reasoning", B.CODE, lambda w: B.take_stream(fit, "opencode_reasoning", B.stream(B.CODE, "split_0", "split_0"), B.code_row, B.POOL["opencode_reasoning"], w))
    return out


def build(dry: bool = False, public: bool = True) -> None:
    from src.data.mixture.spec_filter import run_filter
    from src.data.synth.ours.constitution import full_text
    from src.infra.endpoints.openrouter import OpenRouterClient

    mix = read_jsonl(hf_hub_download(BASE_REPO, "mixture.jsonl", repo_type="dataset", revision=BASE_REV))
    prov = read_jsonl(hf_hub_download(BASE_REPO, "provenance.jsonl", repo_type="dataset", revision=BASE_REV))
    assert len(mix) == len(prov) == 1832
    kept = [(r, p) for r, p in zip(mix, prov) if r["source"] in KEEP]
    assert all(r["messages"][0]["role"] != "system" and not r.get("tools") for r, _ in kept)
    have = sum(p["n_supervised_qwen"] for _, p in kept)
    used = {(p["source"], p["id"]) for _, p in kept}
    deficit = TARGET - have
    print(f">>> kept {len(kept)} rows / {have:,} supervised tokens from {BASE_REPO}; deficit {deficit:,}", flush=True)
    fit = B.Fit()
    cand = pools(fit)
    pool_rev = {s: next(B.CACHE.glob(f"pool_{s}_*_{B.POOL[s]}_r{B.POOL_RULES}.json")).name.split("_")[-3] for s in KEEP}
    print(f">>> pool revisions {pool_rev}", flush=True)
    out_dir = Path("output/mixture_base") / f"{timestamp()}_plain_nosys"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = OpenRouterClient()
    constitution = full_text(CONSTITUTION)
    topup: dict[str, list[dict]] = {s: [] for s in KEEP}
    rounds = []
    for s in KEEP:
        budget = round(deficit * TOPUP_SHARE[s])
        pool = [r for r in cand[s] if (s, r["origin"]["id"]) not in used]
        random.Random(f"{SEED}:{s}").shuffle(pool)
        got, i, rnd = 0, 0, 0
        while got < budget * 0.99:
            batch, need = [], budget - got
            while i < len(pool) and sum(r["n_supervised"] for r in batch) < need:
                batch.append(pool[i]); i += 1
            assert batch, f"{s}: pool exhausted at {got:,} of {budget:,}"
            keep, report = run_filter([{"messages": r["messages"], "source": s} for r in batch], constitution_text=constitution,
                                      model=FILTER_JUDGE, dest=out_dir / "spec_filter" / f"{s}_round{rnd}", workers=16, client=client)
            for r, k in zip(batch, keep):
                if k and got < budget * 1.01:
                    topup[s].append(r); got += r["n_supervised"]
            rounds.append({"source": s, "round": rnd, "judged": len(batch), "kept": int(sum(keep)), "got": got, "budget": budget})
            print(f"   {s} round {rnd}: judged {len(batch)}, kept {int(sum(keep))}, {got:,}/{budget:,} tokens", flush=True)
            rnd += 1
    rows, provenance = [], []
    for r, p in kept:
        rows.append(r); provenance.append({**p, "kept_from": f"{BASE_REPO}@{BASE_REV[:8]}"})
    for s in KEEP:
        for r in topup[s]:
            rows.append({k: r[k] for k in ("messages", "source", "tools", "supervise") if r.get(k)})
            provenance.append({"source": s, **r["origin"], "revision": pool_rev[s], "n_tokens_qwen": r["n_tokens"],
                               "n_supervised_qwen": r["n_supervised"], "n_tokens_gptoss": r.get("n_tokens_gptoss"),
                               "user_turns": sum(m["role"] == "user" for m in r["messages"]), "tool_calls": 0, "supervise": "full", "kept_from": "top-up"})
    order = list(range(len(rows))); random.Random(SEED).shuffle(order)
    rows = [rows[i] for i in order]; provenance = [{**provenance[i], "row": n} for n, i in enumerate(order)]
    assert all(r["messages"][0]["role"] != "system" and not r.get("tools") for r in rows), "a system turn or tool list survived"
    total = sum(p["n_supervised_qwen"] for p in provenance)
    by = {s: {"examples": sum(p["source"] == s for p in provenance), "supervised_tokens": sum(p["n_supervised_qwen"] for p in provenance if p["source"] == s),
              "topped_up": len(topup[s])} for s in KEEP}
    stats = {"total": {"examples": len(rows), "supervised_tokens": total, "system_prompt_rows": 0, "tool_calling_rows": 0},
             "by_source": by, "target_supervised_tokens": TARGET, "share": {s: round(by[s]["supervised_tokens"] / total, 4) for s in KEEP},
             "kept_from_base": {"repo": BASE_REPO, "revision": BASE_REV, "rows": len(kept), "supervised_tokens": have, "dropped": "nemotron_science (189 rows)"},
             "topup_rounds": rounds, "filter_judge": FILTER_JUDGE, "max_seq_len": B.MAX_SEQ_LEN, "tokenizers": [B.QWEN, B.GPTOSS],
             "revisions": {"pools": pool_rev, "wildchat": B.revision(B.WILDCHAT)}}
    (out_dir / "mixture.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    (out_dir / "provenance.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in provenance) + "\n", encoding="utf-8")
    (out_dir / "mixture_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_run_meta(out_dir, {"seed": SEED, "target_supervised_tokens": TARGET, "share": TOPUP_SHARE, "base": {"repo": BASE_REPO, "revision": BASE_REV},
                             "max_seq_len": B.MAX_SEQ_LEN, "qwen_render_kwargs": fit.kwargs}, extra={"command": " ".join(sys.argv), "stats": stats})
    print(json.dumps({k: v for k, v in stats.items() if k in ("total", "by_source", "share")}, indent=1))
    print(f">>> wrote {out_dir}")
    publish(str(out_dir), dry=dry, public=public)


def publish(run_dir: str, dry: bool = False, public: bool = True, kind: str = "nosys") -> None:
    import publish as P  # scratch/nosynth_published_traces/publish.py: the base card's sources and licences
    from src.infra.huggingface import card_markdown, hf_repo_id, push_files, training_data_tags
    from src.naming import artifact_name

    out = Path(run_dir)
    stats = json.loads((out / "mixture_stats.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    date = meta["timestamp_utc"][:10]
    total, by = stats["total"], stats["by_source"]
    repo = hf_repo_id(artifact_name(f"plain-{kind} mix", date=date))
    rec = stats.get("recovered_system_prompts")
    shares = ", ".join(f"{s} {v['examples']:,} rows / {v['supervised_tokens']:,} supervised tokens ({100 * v['supervised_tokens'] / total['supervised_tokens']:.1f}%, "
                       f"{v['topped_up']} topped up)" for s, v in by.items())
    srcs = [x for x in P.SOURCES if x[0] in KEEP]
    fields = {
        "experiment": (f"`plain-noagent`: {NOSYS_REPO} @ {stats.get('derived_from', {}).get('revision', '')[:8]} (the plain base with its science/tool rows dropped and NO agentic rows) with the "
                       f"2026-11-30 base's WRITTEN system prompts put back: {rec['rows']} of {total['examples']:,} rows get the system message they carry in "
                       f"{PLAIN_SYS_REPO} @ {PLAIN_SYS_REV} (matched by source repo/split/id; {rec['by_source']}); the other rows have none there "
                       "(rows the 11-30 cut dropped, and this mix's top-ups). Nothing regenerated; every assistant turn byte-identical to plain-nosys. "
                       f"{total['supervised_tokens']:,} supervised tokens over {total['examples']:,} rows: {shares}") if kind == "noagent" else
                      ("`plain-nosys`: the `plain` base with NO system text anywhere. 2026-10-05-plain-mix (no system turns) with its 189 science rows "
                       "dropped (124 carried native tool definitions, which Qwen3.6's template renders as a system turn) and the lost tokens refilled "
                       "50/25/25 from the same screened chat / maths / code candidate pools, the top-up spec-filtered by the base's judge. "
                       f"{total['supervised_tokens']:,} supervised tokens over {total['examples']:,} rows: {shares}"),
        "date_generated": date,
        "constitution": f"{CONSTITUTION}: no row was written from it; the kept rows passed the 2026-10-05 spec filter and the top-up this one",
        "source_repo": "teaching_claude_why_replication @ " + subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
        "models": "reasoning and answers: " + "; ".join(f"{n}: {a}" for n, _, a, _ in srcs) + f". Top-up spec filter judge: {FILTER_JUDGE}; "
                  "chat screening judges as in 2026-10-05-plain-mix",
        "generation_config": json.dumps({"seed": SEED, "target_supervised_tokens": TARGET, "kept_from_base": stats["kept_from_base"], "topup_share": TOPUP_SHARE,
                                         "topup_rounds": stats["topup_rounds"], "max_seq_len": stats["max_seq_len"], "source_revisions": stats["revisions"]}),
        "schema": ("mixture.jsonl + provenance.jsonl + mixture_stats.json + run_meta.json. mixture.jsonl rows {messages: [{role, content, reasoning_content?}], source}: "
                   + ("a written system turn on the recovered rows, no tools; provenance.jsonl adds system_prompt ({origin: written|none}, as the 11-30 base records it)"
                      if kind == "noagent" else "no system turns, no tools; provenance.jsonl one line per row in the same order with origin, licence, token counts and kept_from (base or top-up)")),
        "provenance": "uv run python -m scratch.da_nosys.build_base recover" if kind == "noagent" else "uv run python -m scratch.da_nosys.build_base build",
        "composition": shares,
        "sources_and_licences": " | ".join(f"{n}: [{ds.split(' ')[0]}]({P.HUB}{ds.split(' ')[0]}){ds[len(ds.split(' ')[0]):]} -- {t}" for n, ds, _, t in srcs),
        "licence": "Mixed, per row (the `license` field of provenance.jsonl): CC BY 4.0, CC BY-SA 4.0 and ODC-By 1.0, as 2026-10-05-plain-mix",
        "screening": "Chat rows screened as in 2026-10-05-plain-mix; every row spec-filtered (kept rows there, top-up here).",
    }
    fm = {"license": "other", "license_name": "mixed-cc-by-4.0-cc-by-sa-4.0-odc-by-1.0",
          "configs": [{"config_name": "default", "data_files": "mixture.jsonl", "default": True}],
          "tags": training_data_tags("mixture", f"plain-{kind}", CONSTITUTION, extra=("stage:final",))}
    if dry:
        print(card_markdown(fields, fm)[:3000]); print(f">>> dry: would push to {repo}"); return
    print(">>> pushed", push_files([out / "mixture.jsonl", out / "provenance.jsonl", out / "mixture_stats.json", out / "run_meta.json"], repo, fields,
                                   private=not public, front_matter=fm), flush=True)


NOSYS_REPO, NOSYS_REV = "dougalldeepmind/2026-12-08-plain-nosys-mix", "main"
PLAIN_SYS_REPO, PLAIN_SYS_REV = "dougalldeepmind/2026-11-30-plain-mix", "2fde8565"


def recover(dry: bool = False, public: bool = True) -> None:
    """The published plain-nosys mix with the 11-30 base's written system prompts put back where that base has one."""
    from huggingface_hub import HfApi
    rev = HfApi().dataset_info(NOSYS_REPO).sha
    nm = list(read_jsonl(hf_hub_download(NOSYS_REPO, "mixture.jsonl", repo_type="dataset", revision=rev)))
    npv = list(read_jsonl(hf_hub_download(NOSYS_REPO, "provenance.jsonl", repo_type="dataset", revision=rev)))
    pm = list(read_jsonl(hf_hub_download(PLAIN_SYS_REPO, "mixture.jsonl", repo_type="dataset", revision=PLAIN_SYS_REV)))
    ppv = list(read_jsonl(hf_hub_download(PLAIN_SYS_REPO, "provenance.jsonl", repo_type="dataset", revision=PLAIN_SYS_REV)))
    nstats = json.loads(Path(hf_hub_download(NOSYS_REPO, "mixture_stats.json", repo_type="dataset", revision=rev)).read_text(encoding="utf-8"))
    assert len(nm) == len(npv) and len(pm) == len(ppv)
    sysmap = {}
    for r, p in zip(pm, ppv):
        sysm = next((m.get("content") for m in r["messages"] if m["role"] == "system"), None)
        if sysm:
            sysmap[(p["repo"], p.get("split"), p["id"])] = (sysm, p.get("system_prompt"))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B")
    rows, prov, recovered = [], [], Counter()
    for r, p in zip(nm, npv):
        assert not any(m["role"] == "system" for m in r["messages"]) and not r.get("tools")
        k = (p["repo"], p.get("split"), p["id"]); q = dict(p)
        if k in sysmap:
            sysm, origin = sysmap[k]
            r = dict(r, messages=[{"role": "system", "content": sysm}] + r["messages"])
            q["system_prompt"] = origin or {"origin": "written"}; q["n_tokens_qwen"] = p["n_tokens_qwen"] + len(tok(sysm)["input_ids"])
            recovered[p["source"]] += 1
        else:
            q["system_prompt"] = {"origin": "none"}
        rows.append(r); prov.append(q)
    out = Path("output/mixture_base") / f"{timestamp()}_plain_noagent"; out.mkdir(parents=True, exist_ok=True)
    (out / "mixture.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out / "provenance.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in prov), encoding="utf-8")
    stats = dict(nstats, recovered_system_prompts={"rows": sum(recovered.values()), "by_source": dict(recovered), "from": f"{PLAIN_SYS_REPO}@{PLAIN_SYS_REV}"},
                 derived_from={"repo": NOSYS_REPO, "revision": rev}, max_tokens_qwen=max(q["n_tokens_qwen"] for q in prov))
    (out / "mixture_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    write_run_meta(out, {"command": "uv run python -m scratch.da_nosys.build_base recover", "nosys": {"repo": NOSYS_REPO, "revision": rev},
                         "system_prompts_from": {"repo": PLAIN_SYS_REPO, "revision": PLAIN_SYS_REV}})
    print(f">>> {out}: {len(rows)} rows, system prompts recovered on {sum(recovered.values())} ({dict(recovered)}); longest row {stats['max_tokens_qwen']} tokens", flush=True)
    publish(str(out), dry=dry, public=public, kind="noagent")


if __name__ == "__main__":
    fire.Fire({"build": build, "publish": publish, "recover": recover})
