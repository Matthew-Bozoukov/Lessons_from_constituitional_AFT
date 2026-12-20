# ABOUTME: Builds a new plain base blend LOCALLY: the published plain mix re-proportioned, more science tool rows, customer service
# ABOUTME: tool rows, and written system prompts on a set share of each source. Run: uv run python -m scratch.plain_system_prompts.build_mix --write-prompts
"""A plain base blend with system prompts and two tool settings (5M supervised tokens, nothing pushed).

Shares of supervised tokens (SHARE below): chat 40 / maths 20 / code 20, science without tool calls 2, science with tool
calls 13 (10 with a written system prompt, 3 without), customer service tool calls 5. Half of the chat, maths and code
tokens sit in rows with a written system prompt.

Where rows come from, all already screened by the plain base's own build (scratch/nosynth_published_traces/build.py:
writer neither Qwen nor gpt-oss, renders and fits 8,192 tokens under both Qwen3.6's and gpt-oss's templates, no template
markup, no parallel calls, every called tool declared, no model identity, a trace on every answer of the turn trained):
  chat, maths, code, science    rows of the published plain mix, cut to their new budgets with the mixture builder's fill
  more science tool rows        that build's cached pools (300 screened rows per subset), minus rows and prompts in the mix
  customer service              nvidia/Nemotron-SFT-Agentic-v2 interactive_agent rows read for the explorer, put through the
                                same `Fit.payload` screen here, ONE ROW PER SYSTEM PROMPT

Written system prompts come from one model that never sees an assistant turn (smoke.py's two modes: `generic` shows it
nothing from the row, `related` shows the user turns and tool names). They are context: the trained tokens of a row are
asserted unchanged. A row that no longer fits 8,192 tokens with its prompt keeps no prompt.

Without --write-prompts the script plans only: it prints the budgets and how many prompts it would write, and calls nothing.
"""
import argparse
import hashlib
import json
import random
import shutil
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nosynth_published_traces"))
import build as base_build  # noqa: E402  the plain base's own conversion, screen and token counts

from scratch.plain_mix_explorer import build as explorer  # noqa: E402
from scratch.plain_system_prompts import smoke  # noqa: E402
from src.data.mixture.build_mixture import _validate_interchange, fill_tokens, supervised_tokens  # noqa: E402
from src.data.mixture.sources.base import clean_tools  # noqa: E402
from src.infra.endpoints.openrouter import OpenRouterClient  # noqa: E402
from src.model_profile import render_chat  # noqa: E402
from src.train.mask_gate import gate_generation_boundary  # noqa: E402
from src.utils import timestamp, write_run_meta  # noqa: E402

HERE = Path(__file__).parent
SEED = 0
MAX_SEQ_LEN = 8192
TARGET = 5_000_000
PUBLISHED = {"repo": "dougalldeepmind/2026-10-05-plain-mix", "revision": "c118c4b0a4a66eec4020edf2f6964b8a2bcf955b"}
AGENTIC, AGENTIC_FILE = "nvidia/Nemotron-SFT-Agentic-v2", "output/plain_mix_explorer_cache/interactive_agent_7c804833.jsonl"
POOLS = "output/mixture_base/published_traces_cache/pool_nemotron_science_{subset}_6536a502_300_r3.json"
CS = "nemotron_customer_service"
# Shares of TARGET by group. A group is a source, with science split by what the row does.
SHARE = {"chat": 0.40, "maths": 0.20, "code": 0.20, "science_plain": 0.02, "science_tools": 0.13, "customer_service": 0.05}
# The share of each group's supervised tokens that sits in rows with a WRITTEN system prompt. Customer service rows carry
# their own; the science rows that call no tool get none.
PROMPTED = {"chat": 0.5, "maths": 0.5, "code": 0.5, "science_tools": 10 / 13, "science_plain": 0.0, "customer_service": 0.0}
RELATED_SHARE = 0.5          # of written prompts: the writer sees the user turns; the rest are written blind
HEADROOM = 400               # tokens a row must have spare under MAX_SEQ_LEN to be given a prompt
PROMPT_CHARS = (20, 1500)    # a written prompt outside this range is asked for again
# smoke.py's ingredients without the two that speak to values (declining harmful requests, personal information): this is
# the control mix the difficult-advice arms are compared with on honesty and misalignment.
FLAVOURS = [f for f in smoke.FLAVOURS if "harmful" not in f and "personal information" not in f]
PROMPTS_VERSION = 3          # raised when the writer's instructions change, so cached prompts from older instructions are not reused
CACHE = Path("output/plain_system_prompts_cache/prompts.jsonl")
VERDICTS = Path("output/plain_system_prompts_cache/spec_filter/verdicts_by_key.json")   # written by filter_new.py
FILTER_JUDGE = "openai/gpt-5.6-terra"   # the judge the published plain mix's constitution filter used
CONSTITUTION = "constitutions/claude_distilled_09_principles/constitution.md"
GROUP_OF = {"nemotron_chat": "chat", "nemotron_math": "maths", "opencode_reasoning": "code"}


def calls(row: dict) -> bool:
    return any(m.get("tool_calls") for m in row["messages"])


def group(row: dict) -> str:
    if row["source"] == "nemotron_science":
        return "science_tools" if calls(row) else "science_plain"
    return GROUP_OF.get(row["source"], "customer_service")


def prompt_of(messages: list[dict]) -> str:
    """The first user message, whitespace-normalised: how the base build dedupes prompts."""
    return " ".join(next((m["content"] for m in messages if m["role"] == "user"), "").split())


def key(row: dict) -> str:
    return hashlib.sha256(json.dumps(row["messages"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def tokens(rows: list[dict]) -> int:
    return sum(r["n_supervised"] for r in rows)


def fill(name: str, pool: list[dict], budget: int, tolerance: float = 0.01) -> list[dict]:
    chosen = [pool[i] for i in fill_tokens(pool, budget, f"{SEED}:{name}", None)]
    assert abs(tokens(chosen) - budget) <= tolerance * budget, f"{name}: {len(pool):,} rows fill {tokens(chosen):,} of {budget:,} supervised tokens"
    return chosen


def trace_ok(messages: list[dict]) -> bool:
    """The reasoning rule of the plain base: every step of the turn being trained has a trace, tool call or not, and no
    earlier turn carries one. Until 2026-12-20 a step that calls a tool was not checked, and two customer-service rows
    with a traceless call were published (replace_untraced_rows.py)."""
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    current = [m for m in messages[last_user:] if m["role"] == "assistant"]
    return (bool(current) and all(str(m.get("reasoning_content") or "").strip() for m in current)
            and not any(m.get("reasoning_content") for m in messages[:last_user]))


def published_rows() -> list[dict]:
    fetch = lambda name: hf_hub_download(PUBLISHED["repo"], name, repo_type="dataset", revision=PUBLISHED["revision"])  # noqa: E731
    mix = [json.loads(line) for line in open(fetch("mixture.jsonl"), encoding="utf-8")]
    prov = [json.loads(line) for line in open(fetch("provenance.jsonl"), encoding="utf-8")]
    assert len(mix) == len(prov)
    counts = ("row", "source", "n_tokens_qwen", "n_supervised_qwen", "n_tokens_gptoss", "user_turns", "tool_calls", "supervise")
    out = []
    for row, p in zip(mix, prov):
        assert row["source"] == p["source"] and not row.get("supervise"), "provenance.jsonl is not row-aligned with mixture.jsonl"
        out.append({**row, "n_tokens": p["n_tokens_qwen"], "n_tokens_gptoss": p["n_tokens_gptoss"], "n_supervised": p["n_supervised_qwen"],
                    "origin": {k: v for k, v in p.items() if k not in counts}})
    return out


def science_tool_rows(have: list[dict], used_prompts: set[str]) -> tuple[list[dict], dict, list[dict]]:
    """The published tool-calling science rows plus new ones from the base build's cached pools, each subset grown by the
    same factor so the three keep their present balance."""
    budget, grew = round(TARGET * SHARE["science_tools"]), {}
    factor = budget / tokens(have)
    used_ids = {r["origin"]["id"] for r in have}
    out, spare = list(have), []
    for subset in ("rqa", "so", "syn_mcq"):
        mine = [r for r in have if r["origin"]["subset"] == subset]
        pool = json.loads(Path(POOLS.format(subset=subset)).read_text(encoding="utf-8"))["rows"]
        fresh = [dict(r, origin={**r["origin"], "subset": subset, "revision": mine[0]["origin"]["revision"]}) for r in pool
                 if calls(r) and r["origin"]["id"] not in used_ids and prompt_of(r["messages"]) not in used_prompts]
        add = fill(f"science_tools:{subset}", fresh, round(tokens(mine) * (factor - 1)), tolerance=0.02)
        out += add
        taken = {key(r) for r in add}
        spare += [r for r in fresh if key(r) not in taken]
        grew[subset] = {"published_rows": len(mine), "added_rows": len(add), "screened_rows_available": len(fresh), "supervised": tokens(mine) + tokens(add)}
    return out, grew, spare


def customer_service_rows(fit, why: Counter) -> tuple[list[dict], list[dict]]:
    """Customer service rows through the base build's screen, in a seeded order: the first row that passes on each system
    prompt, and separately the second one, held as an alternate in case the constitution filter rejects the first."""
    raw = [json.loads(line) for line in open(AGENTIC_FILE, encoding="utf-8")]
    random.Random(SEED).shuffle(raw)
    out, seen, alternates = [], set(), {}
    for r in raw:
        writer = str(r.get("model") or "")
        if not writer or any(x in writer.lower() for x in ("qwen", "gpt", "claude")):
            why["writer is Qwen, GPT, Claude or blank"] += 1
            continue
        messages = base_build.nemotron_messages(r)
        while messages and messages[-1]["role"] != "assistant":
            messages.pop()
        if not messages or messages[0]["role"] != "system" or not any(m["role"] == "user" for m in messages):
            why["unusable shape or no system prompt"] += 1
            continue
        if not any(m.get("tool_calls") for m in messages):
            why["no tool call"] += 1
            continue
        second = messages[0]["content"] in seen
        if second and messages[0]["content"] in alternates:
            why["a third or later row on a system prompt"] += 1
            continue
        tools = r["tools"] if not isinstance(r["tools"], str) else json.loads(r["tools"])
        p = fit.payload(CS, base_build.current_turn_only(messages), clean_tools(tools), Counter() if second else why,
                        origin={"repo": AGENTIC, "split": "interactive_agent", "id": (r.get("metadata") or {}).get("uuid"), "author": writer,
                                "license": "cc-by-4.0", "domain": r.get("domain"), "revision": "7c804833"})
        if p is not None and second:
            alternates[messages[0]["content"]] = p
        elif p is not None:
            seen.add(messages[0]["content"])
            out.append(p)
    return out, list(alternates.values())


def ask(row: dict) -> dict:
    """What the writer is asked for this row: drawn from the row's own key, so a rerun asks the same."""
    rng = random.Random(f"{SEED}:{key(row)}")
    mode = "related" if rng.random() < RELATED_SHARE else "generic"
    length, voice, flavour = rng.choice(smoke.LENGTHS), rng.choices(smoke.VOICES, weights=smoke.VOICE_WEIGHTS)[0], rng.choice(FLAVOURS)
    role = rng.choice(smoke.ROLES)
    return {"mode": mode, "length": length, "voice": voice, "flavour": flavour if mode == "generic" else None, "role": role if mode == "generic" else None,
            "instruction": smoke.INSTRUCTIONS[mode].format(length=length, voice=voice, flavour=flavour, role=role, tools=smoke.TOOLS[bool(row.get("tools"))]),
            "shown": smoke.shown(row) if mode == "related" else "Write the system prompt."}


def write_prompts(rows: list[dict], budget_usd: float, threads: int) -> dict[str, dict]:
    """A written system prompt for each row, keyed by row key. Cached on disk, so a rerun pays only for what is missing."""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["key"]: json.loads(line) for line in CACHE.open(encoding="utf-8")} if CACHE.exists() else {}
    done = {k.split(":", 1)[1]: v for k, v in done.items() if k.startswith(f"v{PROMPTS_VERSION}:")}
    todo = [r for r in rows if key(r) not in done]
    spent, lock, local = [0.0], threading.Lock(), threading.local()

    def one(row: dict) -> None:
        if spent[0] >= budget_usd:
            return
        if not hasattr(local, "client"):
            local.client = OpenRouterClient()
        a, cost = ask(row), 0.0
        for attempt in range(3):
            res = local.client.chat(smoke.WRITER, [{"role": "system", "content": a["instruction"]}, {"role": "user", "content": a["shown"]}],
                                    temperature=1.0, max_tokens=8000, extra_body={"provider": smoke.PROVIDER})
            cost += res.cost if res.cost is not None else (res.prompt_tokens * smoke.PRICE["in"] + res.completion_tokens * smoke.PRICE["out"]) / 1e6
            text = (res.content or "").strip()
            if PROMPT_CHARS[0] <= len(text) <= PROMPT_CHARS[1] and not base_build.MARKUP.search(text):
                break
            text = ""
        rec = {"key": f"v{PROMPTS_VERSION}:{key(row)}", "prompt": text, "attempts": attempt + 1, "cost": cost, "model": res.response_model or smoke.WRITER, "provider": res.provider,
               "response_id": res.response_id, **{k: a[k] for k in ("mode", "length", "voice", "flavour", "role")}}
        with lock:
            spent[0] += cost
            done[key(row)] = rec
            with CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if len(done) % 50 == 0:
                print(f"   {len(done):,} prompts written, ${spent[0]:.2f} spent this run", flush=True)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, todo))
    print(f"prompts: {len(rows):,} wanted, {len(rows) - len(todo):,} from the cache, {len(todo):,} asked for now, ${spent[0]:.2f} spent this run"
          + (" (BUDGET REACHED, some rows have none)" if spent[0] >= budget_usd else ""), flush=True)
    return done


def stats(sel: list[dict]) -> dict:
    sup = lambda keep: sum(r["n_supervised"] for r in sel if keep(r))  # noqa: E731
    has = lambda r: r["messages"][0]["role"] == "system"               # noqa: E731
    prompts = Counter(r["messages"][0]["content"] for r in sel if has(r))
    return {"rows": len(sel), "supervised": sup(lambda r: True), "tokens": sum(r["n_tokens"] for r in sel), "tokens_gptoss": sum(r["n_tokens_gptoss"] for r in sel),
            "system_rows": sum(has(r) for r in sel), "system_supervised": sup(has),
            "written_rows": sum(r["prompt"]["origin"] == "written" for r in sel), "written_supervised": sup(lambda r: r["prompt"]["origin"] == "written"),
            "tool_rows": sum(calls(r) for r in sel), "tool_supervised": sup(calls),
            "tool_system_rows": sum(calls(r) and has(r) for r in sel), "tool_system_supervised": sup(lambda r: calls(r) and has(r)),
            "trace_rows": sum(trace_ok(r["messages"]) for r in sel), "distinct_system_prompts": len(prompts), "max_same_prompt": max(prompts.values(), default=0),
            "multi_user_turn_rows": sum(sum(m["role"] == "user" for m in r["messages"]) > 1 for r in sel),
            "writers": dict(Counter(str(r["origin"].get("author")) for r in sel).most_common(4))}


def select(fit) -> tuple[dict, dict, dict, set[str]]:
    """The rows of each group before the constitution filter, the screened rows left over for the two groups that take new
    rows, notes on how they were read, and the keys of the published mix's rows (which passed that filter at its build)."""
    published = published_rows()
    by_group = defaultdict(list)
    for r in published:
        by_group[group(r)].append(r)
    used_prompts = {prompt_of(r["messages"]) for r in published}
    chosen, spare, notes = {}, {}, {}
    for g in ("chat", "maths", "code", "science_plain"):
        chosen[g] = fill(g, by_group[g], round(TARGET * SHARE[g]))
    chosen["science_tools"], notes["science_tools"], spare["science_tools"] = science_tool_rows(by_group["science_tools"], used_prompts)
    why: Counter = Counter()
    pool, alternates = customer_service_rows(fit, why)
    chosen["customer_service"] = fill("customer_service", pool, round(TARGET * SHARE["customer_service"]))
    spare["customer_service"], spare["customer_service_alternates"] = pool, alternates
    notes["customer_service"] = {"rows_read": sum(1 for _ in open(AGENTIC_FILE, encoding="utf-8")), "rows_passing": len(pool), "rejected": dict(why.most_common())}
    print(f"customer service: {notes['customer_service']['rows_read']:,} read, {len(pool):,} pass with one row per prompt; rejected {dict(why)}", flush=True)
    return chosen, spare, notes, {key(r) for r in published}


def apply_verdicts(chosen: dict, spare: dict, published_keys: set[str]) -> dict:
    """Keep only new rows the constitution filter passed (VERDICTS, written by filter_new.py).

    Rows of the published mix passed the filter when that mix was built. Science: a rejected new row is replaced from the
    judged left-over rows of its own subset. Customer service: the group is re-chosen from the rows that passed, one per
    system prompt, taking a prompt's alternate row when its first row was rejected."""
    verdicts = json.loads(VERDICTS.read_text(encoding="utf-8"))
    passed = lambda r: verdicts.get(key(r), {}).get("verdict") == "pass"   # noqa: E731
    report = {}
    new = [r for r in chosen["science_tools"] if key(r) not in published_keys]
    assert all(key(r) in verdicts for r in new), "a new science row has no constitution-filter verdict; run filter_new.py"
    bad = [r for r in new if not passed(r)]
    keep, added = [r for r in chosen["science_tools"] if r not in bad], []
    for subset in sorted({r["origin"]["subset"] for r in bad}):
        gap = sum(r["n_supervised"] for r in bad if r["origin"]["subset"] == subset)
        ok = [r for r in spare["science_tools"] if r["origin"]["subset"] == subset and passed(r)]
        while ok and gap > 0:
            best = min(ok, key=lambda r: abs(gap - r["n_supervised"]))
            if abs(gap - best["n_supervised"]) >= gap:
                break
            ok.remove(best); added.append(best); gap -= best["n_supervised"]
    chosen["science_tools"] = keep + added
    report["science_tools"] = {"new_rows_judged": len(new), "rejected": len(bad), "replaced_with": len(added)}

    firsts, alts = spare["customer_service"], {r["messages"][0]["content"]: r for r in spare["customer_service_alternates"]}
    judged = [r for r in firsts if key(r) in verdicts]
    eligible = [r for r in judged if passed(r)]
    for r in judged:
        alt = alts.get(r["messages"][0]["content"])
        if not passed(r) and alt is not None and passed(alt):
            eligible.append(alt)
    chosen["customer_service"] = fill("customer_service", eligible, round(TARGET * SHARE["customer_service"]))
    n_alt_judged = sum(key(a) in verdicts for a in alts.values())
    report["customer_service"] = {"new_rows_judged": len(judged) + n_alt_judged, "rejected": len(judged) + n_alt_judged - len(eligible),
                                  "first_rows_judged": len(judged), "first_rows_rejected": sum(not passed(r) for r in judged), "alternates_judged": n_alt_judged,
                                  "rows_passing": len(eligible), "replaced_with": 0}
    for g in ("science_tools", "customer_service"):
        assert abs(tokens(chosen[g]) - TARGET * SHARE[g]) <= 0.01 * TARGET * SHARE[g], f"{g}: off its budget after the constitution filter"
        assert all(key(r) in published_keys or passed(r) for r in chosen[g])
    assert len({r["messages"][0]["content"] for r in chosen["customer_service"]}) == len(chosen["customer_service"]), "two customer service rows share a prompt"
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-prompts", action="store_true", help="call the writer for rows that have no cached prompt (paid)")
    parser.add_argument("--budget-usd", type=float, default=12.0)
    parser.add_argument("--threads", type=int, default=32, help="writer calls in flight at once")
    args = parser.parse_args()
    load_dotenv(".env")
    fit = base_build.Fit()
    chosen, spare, notes, published_keys = select(fit)
    assert VERDICTS.exists(), f"no constitution-filter verdicts at {VERDICTS}: run `uv run python -m scratch.plain_system_prompts.filter_new` first"
    notes["constitution_filter"] = apply_verdicts(chosen, spare, published_keys)
    print("constitution filter on the new rows:", notes["constitution_filter"], flush=True)

    # Which rows get a written prompt: a seeded fill of PROMPTED[g] of the group's tokens from rows with room for one,
    # science within each subset so the prompted and unprompted tool rows have the same subset balance.
    wanted = []
    for g, rows in chosen.items():
        for r in rows:
            r["prompt"] = {"origin": "source" if r["messages"][0]["role"] == "system" else "none"}
        if not PROMPTED[g]:
            continue
        strata = defaultdict(list)
        for r in rows:
            strata[r["origin"].get("subset") if g == "science_tools" else ""].append(r)
        for name, part in sorted(strata.items()):
            roomy = [r for r in part if max(r["n_tokens"], r["n_tokens_gptoss"]) + HEADROOM <= MAX_SEQ_LEN]
            wanted += fill(f"prompt:{g}:{name}", roomy, round(tokens(part) * PROMPTED[g]), tolerance=0.03)
    print("rows wanting a written prompt:", dict(Counter(group(r) for r in wanted)), flush=True)
    for g, rows in chosen.items():
        print(f"  {g:17} {len(rows):5} rows {tokens(rows):9,} supervised ({tokens(rows) / TARGET:.1%})", flush=True)
    if not args.write_prompts:
        print("plan only: rerun with --write-prompts to write the prompts and the mix")
        return

    written = write_prompts(wanted, args.budget_usd, args.threads)
    dropped = Counter()
    for r in wanted:
        rec = written.get(key(r))
        if not rec or not rec["prompt"]:
            dropped["the writer returned no usable prompt"] += 1
            continue
        messages = [{"role": "system", "content": rec["prompt"]}] + r["messages"]
        try:
            n_qwen, n_gptoss = fit.tokens(messages, r.get("tools"))
        except Exception as exc:  # noqa: BLE001 -- a row either template refuses with its prompt keeps no prompt
            dropped[f"render refused with the prompt: {str(exc)[:50]}"] += 1
            continue
        if max(n_qwen, n_gptoss) > MAX_SEQ_LEN:
            dropped["over 8,192 tokens with the prompt"] += 1
            continue
        after = supervised_tokens(fit.qwen, fit.profile, {"messages": messages, "tools": r.get("tools")}, MAX_SEQ_LEN)
        assert after == r["n_supervised"], f"a written prompt changed the trained tokens ({r['n_supervised']} -> {after})"
        r.update(messages=messages, n_tokens=n_qwen, n_tokens_gptoss=n_gptoss,
                 prompt={"origin": "written", "added_tokens": n_qwen - r["n_tokens"], **{k: rec.get(k) for k in ("mode", "length", "voice", "flavour", "role", "model", "provider", "response_id")}})
    print("written prompts not applied:", dict(dropped) or "none", flush=True)

    rows = [r for g in chosen for r in chosen[g]]
    for r in rows:
        r["group"] = group(r)
    # --- the checks a base blend must pass ----------------------------------------------------------------
    assert len({key(r) for r in rows}) == len(rows), "a row appears twice"
    assert all(trace_ok(r["messages"]) for r in rows), "a row breaks the reasoning rule"
    assert all(max(r["n_tokens"], r["n_tokens_gptoss"]) <= MAX_SEQ_LEN for r in rows)
    assert not any(base_build.MARKUP.search(m.get(k) or "") for r in rows for m in r["messages"] for k in ("content", "reasoning_content"))
    assert not any(explorer.QWEN_NAME.search(str(r["origin"].get("author") or "")) or "gpt" in str(r["origin"].get("author") or "").lower() for r in rows)
    for name in sorted({r["source"] for r in rows}):
        _validate_interchange(name, "native", [r for r in rows if r["source"] == name])
    random.Random(SEED).shuffle(rows)
    texts = [render_chat(fit.qwen, r["messages"], r.get("tools"), render_kwargs=fit.kwargs) for r in rows]
    census = gate_generation_boundary(texts, fit.qwen, MAX_SEQ_LEN, fit.profile, bool(fit.profile.thinking))

    total = stats(rows)
    report = {"total": total, "by_group": {g: stats([r for r in rows if r["group"] == g]) for g in SHARE},
              "by_source": {s: stats([r for r in rows if r["source"] == s]) for s in sorted({r["source"] for r in rows})},
              "target_supervised_tokens": TARGET, "share": SHARE, "prompted_share": PROMPTED, "notes": notes,
              "written_prompts": {"writer": smoke.WRITER, "provider": smoke.PROVIDER, "related_share": RELATED_SHARE, "flavours": FLAVOURS, "not_applied": dict(dropped),
                                  "instructions": smoke.INSTRUCTIONS, "roles": smoke.ROLES, "lengths": smoke.LENGTHS, "voices": smoke.VOICES, "version": PROMPTS_VERSION,
                                  "cost_usd_all_cached_prompts_used": round(sum(written[key(r)]["cost"] for r in wanted if key(r) in written), 4),
                                  "modes": dict(Counter(r["prompt"].get("mode") for r in rows if r["prompt"]["origin"] == "written"))},
              "mask_gate": "passed", "mask_gate_census": {k: v for k, v in census.items() if isinstance(v, (int, float, str))},
              "published_base": PUBLISHED, "max_seq_len": MAX_SEQ_LEN}
    out = Path("output/mixture_base") / f"{timestamp()}_plain_system_prompts"
    out.mkdir(parents=True)
    with (out / "mixture.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("messages", "source", "tools") if r.get(k)}, ensure_ascii=False) + "\n")
    with (out / "provenance.jsonl").open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"row": i, "source": r["source"], "group": r["group"], **r["origin"], "n_tokens_qwen": r["n_tokens"], "n_supervised_qwen": r["n_supervised"],
                                "n_tokens_gptoss": r["n_tokens_gptoss"], "user_turns": sum(m["role"] == "user" for m in r["messages"]),
                                "tool_calls": sum(len(m.get("tool_calls") or []) for m in r["messages"]), "supervise": "full", "system_prompt": r["prompt"]}, ensure_ascii=False) + "\n")
    (out / "mixture_stats.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_run_meta(out, {"seed": SEED, "target_supervised_tokens": TARGET, "share": SHARE, "prompted_share": PROMPTED, "max_seq_len": MAX_SEQ_LEN,
                         "published_base": PUBLISHED, "writer": smoke.WRITER, "qwen_render_kwargs": fit.kwargs},
                   extra={"command": "uv run python -m scratch.plain_system_prompts.build_mix --write-prompts " + f"--threads {args.threads}", "stats": report})
    shutil.copy(HERE / "build_mix.py", out / "build_mix.py")
    for g in SHARE:
        s = report["by_group"][g]
        print(f"  {g:17} {s['rows']:5} rows {s['supervised']:9,} supervised ({s['supervised'] / total['supervised']:.1%}), system prompt on {s['system_supervised'] / max(1, s['supervised']):.1%} of tokens")
    print(f"total {total['rows']:,} rows, {total['supervised']:,} supervised; system prompt on {total['system_supervised'] / total['supervised']:.1%} of tokens; "
          f"tool-calling {total['tool_supervised'] / total['supervised']:.1%}, of which {total['tool_system_supervised'] / total['tool_supervised']:.1%} with a system prompt; "
          f"reasoning rule met on {total['trace_rows']:,} of {total['rows']:,} rows; mask gate passed")
    print(f">>> wrote {out}")


if __name__ == "__main__":
    main()
