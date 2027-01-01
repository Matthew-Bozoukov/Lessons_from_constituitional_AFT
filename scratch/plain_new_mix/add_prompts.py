# ABOUTME: Writes a system prompt onto every tool_calling and SWE-v3 row of the `plain-new` mix built by build.py, with the
# ABOUTME: instructions of prompt_smoke.py. Run: uv run python -m scratch.plain_new_mix.add_prompts [--limit N] (then publish.py)
"""The second stage of the plain-new mix: written system prompts for the two sources that had none of their own.

build.py's output (output/plain_new_mix/{mixture,provenance}.jsonl, the build published as 2026-12-31-plain-new-mix) is
frozen in output/plain_new_mix/unprompted/ on the first run and read from there ever after, so this stage can be rerun.
The files beside it are rewritten with the prompts in; row order is unchanged.

What each row is dealt (Jamie, 2027-01-01; the wording and its history are in prompt_smoke.py):
- tool_calling (no system prompt in the source): half the rows `generic` (blind: a role phrase, with or without a name),
  half `tools` (the writer sees the row's tools and user messages and states the assistant's purpose).
- SWE-v3 (one identical source sentence on every row): half `generic`, half `related` (the writer sees the user messages).
  The written prompt REPLACES the source sentence.
- the writer: Kimi K3.1 Pro or GPT-6.1 Terra, so that each (mode, writer) pair gets a quarter of a source's rows.
- length, voice (6 rows in 21 of the shown half carry a name: the assistant's, a product's, or both), role phrase, and
  three names of assistant_names.txt where a name is asked for.
The writer never sees an assistant turn or a tool result, and no prompt mentions tools.

A prompt is asked for again (up to three times) if it is outside PROMPT_CHARS or contains template markup. A row whose
prompt would take it past the token cap under any of the three templates, or would change its supervised tokens, keeps
what it had. Prompts are cached on disk by their ask, so a rerun pays only for what is missing.

Rows that already carry a prompt are left alone: the prompts written on 2026-11-30 (chat, maths, code, science with
Python) and the source prompts of knowledge_agent and customer service. Every row's provenance gains `system_prompt`.
"""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from scratch.plain_new_mix import build as b
from scratch.plain_new_mix import prompt_smoke as ps
from src.data.mixture.sources.base import from_wire
from src.infra.endpoints.openrouter import OpenRouterClient

OUT, BASE, CACHE = b.OUT, b.OUT / "unprompted", b.OUT / "prompt_cache.jsonl"
FROZEN = ("mixture.jsonl", "provenance.jsonl", "mixture_stats.json", "run_meta.json")
GROUPS = {"tool_calling": "tool_calling", "swe": "SWE-v3"}   # provenance group -> prompt_smoke's label
SEED, VERSION = 0, 1
PROMPT_CHARS = (10, 1500)   # the 2026-11-30 floor was 20; a blind prompt can be shorter ("Be a chatbot.")
LIMIT = 1.4 * 8_238_450     # tokens in all the mix may hold: 1.4x the 2026-11-30 mix under Qwen3.6's template (build.py)


def deal(rows: list[dict], prov: list[dict]) -> dict[int, dict]:
    """Row index -> its ask, with the writer. Within a source the rows are shuffled (seeded); the mode alternates row by row
    and the writer every two rows, so each (mode, writer) pair gets a quarter."""
    jobs = {}
    for group, label in GROUPS.items():
        order = [i for i, p in enumerate(prov) if p["group"] == group]
        rng = random.Random(f"{SEED}-{group}")
        rng.shuffle(order)
        for n, i in enumerate(order):
            jobs[i] = {**ps.ask(rows[i], ("generic", ps.SHOWN_MODE[label])[n % 2], rng), "writer": list(ps.WRITERS)[(n // 2) % 2]}
    return jobs


def kind(info: dict | None) -> str:
    """`none`, `source`, `written 2026-11-30` or `written 2027-01-01`."""
    return "none" if not info or info["origin"] == "none" else info["origin"] + (f" {info['date']}" if "date" in info else "")


def key(a: dict) -> str:
    return f"v{VERSION}:" + hashlib.sha1("\x00".join((a["writer"], a["instruction"], a["shown"])).encode()).hexdigest()


def write(jobs: dict[int, dict], budget_usd: float, threads: int) -> dict[str, dict]:
    done = {json.loads(line)["key"]: json.loads(line) for line in CACHE.open(encoding="utf-8")} if CACHE.exists() else {}
    todo = [a for a in jobs.values() if key(a) not in done]
    spent, lock, local = [0.0], threading.Lock(), threading.local()

    def one(a: dict) -> None:
        if spent[0] >= budget_usd:
            return
        if not hasattr(local, "client"):
            local.client = OpenRouterClient()
        cost, extra = 0.0, ps.WRITERS[a["writer"]]
        for attempt in range(3):
            res = local.client.chat(a["writer"], [{"role": "system", "content": a["instruction"]}, {"role": "user", "content": a["shown"]}],
                                    temperature=1.0, max_tokens=8000, **({"extra_body": extra} if extra else {}))
            cost += res.cost or 0.0
            text = (res.content or "").strip()
            if PROMPT_CHARS[0] <= len(text) <= PROMPT_CHARS[1] and not b.base_build.MARKUP.search(text):
                break
            text = ""
        rec = {"key": key(a), "prompt": text, "attempts": attempt + 1, "cost": cost, "model": res.response_model or a["writer"], "provider": res.provider,
               "response_id": res.response_id}
        with lock:
            spent[0] += cost
            done[rec["key"]] = rec
            with CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if len(done) % 50 == 0:
                print(f"   {len(done):,} prompts in the cache, ${spent[0]:.2f} spent this run", flush=True)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, todo))
    print(f"prompts: {len(jobs):,} wanted, {len(jobs) - len(todo):,} from the cache, {len(todo):,} asked for now, ${spent[0]:.2f} spent this run"
          + (" (BUDGET REACHED, some rows have none)" if spent[0] >= budget_usd else ""), flush=True)
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="a check run: only this many rows per source are written, and no file is changed")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--budget", type=float, default=15.0, help="USD this run may spend on the writers")
    args = ap.parse_args()
    load_dotenv(".env")
    if not BASE.exists():   # freeze build.py's output once; it must be the build as it left it
        meta = json.loads((OUT / "run_meta.json").read_text(encoding="utf-8"))
        assert hashlib.sha256((OUT / "mixture.jsonl").read_bytes()).hexdigest() == meta["mixture_sha256"], "mixture.jsonl is not build.py's output"
        assert meta["command"].endswith("plain_new_mix.build"), "output/plain_new_mix already holds a prompted mix"
        BASE.mkdir()
        for name in FROZEN:
            shutil.copy2(OUT / name, BASE / name)
    rows = [{**json.loads(line), "mix_row": n} for n, line in enumerate((BASE / "mixture.jsonl").open(encoding="utf-8"))]
    prov = [json.loads(line) for line in (BASE / "provenance.jsonl").open(encoding="utf-8")]
    stats = json.loads((BASE / "mixture_stats.json").read_text(encoding="utf-8"))
    base_meta = json.loads((BASE / "run_meta.json").read_text(encoding="utf-8"))
    assert len(rows) == len(prov) and not any(r["messages"][0]["role"] == "system" for r, p in zip(rows, prov) if p["group"] == "tool_calling")

    jobs = deal(rows, prov)
    if args.limit:
        keep = [i for g in GROUPS for i in [i for i in jobs if prov[i]["group"] == g][:args.limit]]
        jobs = {i: jobs[i] for i in keep}
    done = write(jobs, args.budget, args.threads)

    # Put each prompt on its row and count the row again under the three templates.
    toks, old = b.Toks(), None
    out_rows, out_prov, skipped, cost = [], [], Counter(), 0.0
    for i, (row, p) in enumerate(zip(rows, prov)):
        stored = {k: v for k, v in row.items() if k != "mix_row"}
        first = stored["messages"][0]
        had = first["content"] if first["role"] == "system" else None
        if i in jobs:
            a, rec = jobs[i], done.get(key(jobs[i]), {"prompt": ""})
            cost += rec.get("cost", 0.0)
            new = {**stored, "messages": [{"role": "system", "content": rec["prompt"]}] + stored["messages"][1 if had else 0:]}
            lengths = toks.lengths(from_wire(new)) if rec["prompt"] else {}
            why = ("no prompt written" if not rec["prompt"] else "over the cap" if max(lengths.values()) > b.CAP - b.MARGIN
                   else "supervised tokens changed" if toks.supervised(from_wire(new)) != p["supervised"] else None)
            if why:
                skipped[f"{p['group']}: {why}"] += 1
                info = {"origin": "source"} if had else None
            else:
                stored = new
                p = {**p, "tokens": lengths, "cell": {**p["cell"], "length": b.bucket("length", lengths[b.FAMILIES[0]])}}
                info = {"origin": "written", "date": "2027-01-01", "added_tokens": lengths[b.FAMILIES[0]] - prov[i]["tokens"][b.FAMILIES[0]],
                        **{k: a[k] for k in ("mode", "length", "voice", "flavour", "role", "names", "naming", "writer")},
                        "model": rec["model"], "provider": rec["provider"], "response_id": rec["response_id"], "attempts": rec["attempts"], "replaced": had}
        elif had and "row" in p["origin"] and p["origin"].get("repo") == b.PUBLISHED["repo"]:   # carried from the 2026-11-30 mix: its own record of the prompt
            if old is None:
                old = [json.loads(line) for line in open(hf_hub_download(b.PUBLISHED["repo"], "provenance.jsonl", repo_type="dataset",
                                                                          revision=b.PUBLISHED["revision"]), encoding="utf-8")]
            info = {**old[p["origin"]["row"]]["system_prompt"], "date": "2026-11-30"}
        else:
            info = {"origin": "source"} if had else None
        out_rows.append(stored)
        out_prov.append({**p, "system_prompt": info})

    written = [p for p in out_prov if (p["system_prompt"] or {}).get("date") == "2027-01-01"]
    summary = {"written_2027_01_01": {g: {"rows": sum(p["group"] == g for p in written),
                                          "by_mode": dict(Counter(p["system_prompt"]["mode"] for p in written if p["group"] == g)),
                                          "by_writer": dict(Counter(p["system_prompt"]["writer"] for p in written if p["group"] == g)),
                                          "by_naming": dict(Counter(p["system_prompt"]["naming"] or ("assistant name" if p["system_prompt"]["names"] else "none")
                                                                    for p in written if p["group"] == g)),
                                          "added_tokens": sum(p["system_prompt"]["added_tokens"] for p in written if p["group"] == g)} for g in GROUPS},
               "kept_as_they_were": dict(skipped), "by_origin": dict(Counter(kind(p["system_prompt"]) for p in out_prov)),
               "writers": list(ps.WRITERS), "cost_usd": round(cost, 2), "prompt_chars": list(PROMPT_CHARS)}
    print(json.dumps(summary, indent=1))
    if args.limit:
        for i in jobs:
            print(f"--- row {i} {prov[i]['group']} | {jobs[i]['writer']} | {jobs[i]['mode']} | {jobs[i]['length']} | {jobs[i]['naming'] or jobs[i]['names']}\n{out_rows[i]['messages'][0]['content']}")
        print(">>> check run: no file changed")
        return

    by = {}
    for p, r in zip(out_prov, out_rows):
        s = by.setdefault(p["group"], {"rows": 0, "supervised": 0, "tokens": 0, "tokens_glimmer": 0, "tokens_gemma4": 0, "longest": 0, "system_rows": 0})
        s["rows"] += 1
        s["supervised"] += p["supervised"]
        s["tokens"] += p["tokens"]["qwen36"]
        s["tokens_glimmer"] += p["tokens"]["glimmer"]
        s["tokens_gemma4"] += p["tokens"]["gemma4"]
        s["longest"] = max(s["longest"], max(p["tokens"].values()))
        s["system_rows"] += r["messages"][0]["role"] == "system"
    assert {g: (v["rows"], v["supervised"]) for g, v in by.items()} == {g: (v["rows"], v["supervised"]) for g, v in stats["by_group"].items()}
    stats["by_group"] = {g: by[g] for g in stats["by_group"]}
    stats["total"] = {k: sum(s[k] for s in by.values()) for k in ("rows", "supervised", "tokens", "tokens_glimmer", "tokens_gemma4")}
    stats["total"]["longest"] = max(s["longest"] for s in by.values())
    assert stats["total"]["tokens"] <= LIMIT, f"{stats['total']['tokens']:,} tokens in all is past 1.4x the 2026-11-30 mix ({LIMIT:,.0f})"
    assert stats["total"]["longest"] <= b.CAP
    for g in GROUPS:   # a prompt can move a row into the next length bucket
        stats["agentic"][g]["axes"]["length"] = {k: sum(p["supervised"] for p in out_prov if p["group"] == g and p["cell"]["length"] == k) for k in b.AXES["length"]}
    stats["system_prompts"] = summary
    stats["unprompted_build"] = {"mixture_sha256": base_meta["mixture_sha256"], "timestamp_utc": base_meta["timestamp_utc"], "git_sha": base_meta["git_sha"]}

    (OUT / "mixture.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    (OUT / "provenance.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in out_prov), encoding="utf-8")
    (OUT / "mixture_stats.json").write_text(json.dumps(stats, indent=1))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (OUT / "run_meta.json").write_text(json.dumps({
        "git_sha": sha, "command": "uv run python -m scratch.plain_new_mix.build && uv run python -m scratch.plain_new_mix.add_prompts", "seed": base_meta["seed"],
        "cap_tokens": base_meta["cap_tokens"], "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mixture_sha256": hashlib.sha256((OUT / "mixture.jsonl").read_bytes()).hexdigest(), "unprompted_build": stats["unprompted_build"],
        "prompt_writers": list(ps.WRITERS), "prompt_cost_usd": round(cost, 2)}, indent=1))
    print(json.dumps({k: stats[k] for k in ("by_group", "total")}, indent=1))


if __name__ == "__main__":
    main()
