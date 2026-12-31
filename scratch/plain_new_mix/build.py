# ABOUTME: Builds the `plain-new` base blend LOCALLY: the 2026-11-30 plain mix re-proportioned (chat 40, maths 5, code 5, science 5)
# ABOUTME: plus 45% varied agentic rows cut from five NVIDIA sets. Run: uv run python -m scratch.plain_new_mix.build [--pools <dir>]
"""A plain base blend whose tool-use share is larger and varied (Jamie, 2026-12-31). Nothing is pushed; see publish.py.

Shares of SUPERVISED tokens, counted under Qwen3.6's template as every plain mix has been (SHARE below, 5,000,000 total):
chat 40, maths 5, code 5, science without tools 5, and agentic 45 = Agentic-v4 tool_calling 12, Agentic-v4
knowledge_agent 12, SWE-v3 8, science with a Python executor 8, customer service (Agentic-v2 interactive_agent) 5.

Rows of the published mix (chat, maths, code, science) are reused as they are, cut to the new budgets; half of the maths
and code tokens stay in rows with a written system prompt. Science without tools is topped up from the base build's
screened pools.

The agentic rows are new. One sample is made from each source row by CUTTING it after one exchange, so that what is
trained varies: the trainer trains the steps after the last user message, and earlier exchanges are context (stored
without their reasoning, as in every plain mix). Every step of the trained exchange's tool chain is trained. A chain is
cut short for two reasons only: a step without reasoning (the row ends at the last step before it) and length (the row
ends at the last step that fits the cap). It is never cut short for variety, and no row carries `supervise`.
Which exchange is kept is chosen per row to even out four axes within each source, by supervised tokens: user turns
(1, 2-3, 4+), stage of the original task that is trained (early, middle, late, whole), length (under 4k, 4-8k, 8-16k
tokens) and trained steps (1, 2-4, 5+). Stage is the midpoint of the trained steps over the source row's step count; a
sample that trains at least 80% of a row's steps is `whole`.

Rules every agentic sample meets:
- every trained step has reasoning of its own (non-empty and not a copy of its reply);
- it renders under the Qwen3.6, Muse Glimmer and Gemma 4 templates and is at most CAP tokens under each;
- no step has both text and a tool call: Glimmer's template drops the text of such a step, so the text is removed from
  call steps for every family (the call and its reasoning stay);
- every called tool is declared; no template markup or model identity in the text.
SWE-v3 rows ship no tool schema: only rows whose every call is `bash(command)` are used, with one fixed schema added.

Not done here, and different from the 2026-11-30 mix: the new agentic rows have NOT been through the constitution spec
filter, get no written system prompts, and Agentic-v4 does not say per row which model wrote it (its card names
Qwen3.5-397B-A17B and GLM-5.2), so the "writer is not a Qwen model" rule of the earlier base cannot be applied to it.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nosynth_published_traces"))
import build as base_build  # noqa: E402  the plain base's own conversion and text screens

from src.data.mixture.build_mixture import supervised_tokens  # noqa: E402
from src.data.mixture.sources.base import clean_tools, from_wire, to_wire  # noqa: E402
from src.model_profile import profiles, render_chat  # noqa: E402

SEED = 0
CAP = 16_384
MARGIN = 100   # tokens a cut stays under the cap by: the trainer renders with each profile's template edits, which move counts slightly
TARGET = 5_000_000
OUT = Path("output/plain_new_mix")
PUBLISHED = {"repo": "dougalldeepmind/2026-11-30-plain-mix", "revision": "8684b4e80ab017c94f19b571529555e10565a8fd"}
SHARE = {"chat": 0.40, "maths": 0.05, "code": 0.05, "science_plain": 0.05, "science_tools": 0.08,
         "tool_calling": 0.12, "knowledge_agent": 0.12, "swe": 0.08, "customer_service": 0.05}
FAMILIES = ("qwen36", "glimmer", "gemma4")   # the first is the one budgets are counted under
BASH_TOOL = [{"type": "function", "function": {
    "name": "bash", "description": "Execute a bash command in the working environment and return its exit code and output.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}},
                   "required": ["command"]}}}]
# The whole mix is held to 1.4x the tokens of the 2026-11-30 plain mix (8,238,450 under Qwen3.6's template; Jamie,
# 2026-12-31). The rows carried from that mix take 4.4M, so the four new sources share about 7.0M: each gets a budget of
# TOKENS IN ALL beside its budget of supervised tokens, sized from how dense its cuts can be (scratchpad density check:
# tool_calling's are the densest, knowledge_agent's and customer service's the thinnest).
TOKEN_BUDGET = {"tool_calling": 1_770_000, "knowledge_agent": 2_750_000, "swe": 1_400_000, "customer_service": 1_200_000}
SLACK = 60_000   # tokens a source may run ahead of its budget's pace, so the first rows are not all refused
# label -> (stored source name, repo, config, split, shuffle buffer, most rows to read)
AGENTIC = {
    "tool_calling": ("nemotron_agentic_tool_calling", "nvidia/Nemotron-SFT-Agentic-v4", None, "tool_calling", 10_000, 40_000),
    "knowledge_agent": ("nemotron_agentic_knowledge_agent", "nvidia/Nemotron-SFT-Agentic-v4", None, "knowledge_agent", 1_500, 12_000),
    "swe": ("nemotron_swe", "nvidia/Nemotron-SFT-SWE-v3", None, "train", 300, 20_000),
    "customer_service": ("nemotron_customer_service", "nvidia/Nemotron-SFT-Agentic-v2", None, "interactive_agent", 3_000, 20_000),
}
# Most rows of these two sets have one user turn; without a ceiling that bucket would take nearly all of the budget.
CEILING = {"tool_calling": {"user_turns": {"1": 0.5}}, "knowledge_agent": {"user_turns": {"1": 0.5}}}
AXES = {"user_turns": ("1", "2-3", "4+"), "stage": ("early", "middle", "late", "whole"),
        "length": ("<4k", "4-8k", "8-16k"), "trained_steps": ("1", "2-4", "5+")}


class Toks:
    """The three families' tokenizers and profiles: exact lengths under each, supervised tokens under the first."""

    def __init__(self):
        by_key = {p.key: p for p in profiles()}
        self.profiles = {k: by_key[k] for k in FAMILIES}
        self.toks = {k: AutoTokenizer.from_pretrained(p.model, revision=p.revision) for k, p in self.profiles.items()}

    def lengths(self, row: dict) -> dict:
        return {k: len(render_chat(self.toks[k], row["messages"], row.get("tools"), render_kwargs=self.profiles[k].render_kwargs,
                                   tokenize=True, return_dict=True)["input_ids"]) for k in FAMILIES}

    def supervised(self, row: dict, family: str = FAMILIES[0]) -> int:
        return supervised_tokens(self.toks[family], self.profiles[family], row, CAP)


def bucket(axis: str, value) -> str:
    if axis == "user_turns":
        return "1" if value == 1 else "2-3" if value <= 3 else "4+"
    if axis == "trained_steps":
        return "1" if value == 1 else "2-4" if value <= 4 else "5+"
    if axis == "length":
        return "<4k" if value < 4096 else "4-8k" if value <= 8192 else "8-16k"
    return value


def has_calls(row: dict) -> bool:
    return any(m.get("tool_calls") for m in row["messages"])


def group_of(row: dict) -> str:
    s = row["source"]
    if s == "nemotron_science":
        return "science_tools" if has_calls(row) else "science_plain"
    return {"nemotron_chat": "chat", "nemotron_math": "maths", "opencode_reasoning": "code",
            "nemotron_customer_service": "old_customer_service"}[s]


def fill(pool: list[dict], budget: int, name: str) -> list[dict]:
    """Rows of `pool` in a seeded order until `budget` supervised tokens, skipping a row that would overshoot by over 1%."""
    order = list(range(len(pool)))
    random.Random(f"{SEED}:{name}").shuffle(order)
    out, total = [], 0
    for i in order:
        n = pool[i]["_sup"]
        if total + n <= budget * 1.01:
            out.append(pool[i])
            total += n
        if total >= budget * 0.99:
            break
    assert abs(total - budget) <= 0.02 * budget, f"{name}: {len(pool):,} rows fill {total:,} of {budget:,} supervised tokens"
    return out


# ---- agentic samples -------------------------------------------------------------------------------------------------

def own_reasoning(m: dict) -> bool:
    r = str(m.get("reasoning_content") or "").strip()
    return bool(r) and r != str(m.get("content") or "").strip()


def prepare(raw: dict, label: str, why: Counter):
    """A source row as interchange messages + tools, with per-step flags taken BEFORE call-step text is removed."""
    msgs = raw.get("messages")
    msgs = json.loads(msgs) if isinstance(msgs, str) else msgs
    if not isinstance(msgs, list):
        why["unusable shape"] += 1
        return None
    flags, stripped, staged = [], 0, []
    for m in msgs:
        m = {k: v for k, v in dict(m).items() if v is not None}
        if isinstance(m.get("tool_calls"), str):   # SWE-v3 stores a step's calls as one JSON string
            try:
                m["tool_calls"] = json.loads(m["tool_calls"])
            except ValueError:
                why["tool calls that do not parse"] += 1
                return None
        if m.get("role") == "assistant":
            flags.append(own_reasoning(m))
            if m.get("tool_calls") and str(m.get("content") or "").strip():
                m["content"] = ""
                stripped += 1
        staged.append(m)
    messages = base_build.nemotron_messages({"messages": staged})
    if messages is None:
        why["unusable shape (an empty turn, a malformed call, or no closing assistant turn)"] += 1
        return None
    if len([m for m in messages if m["role"] == "assistant"]) != len(flags):
        why["unusable shape"] += 1
        return None
    if label == "swe":
        calls = [c for m in messages for c in (m.get("tool_calls") or [])]
        if not calls or any(c["function"]["name"] != "bash" or set(c["function"]["arguments"]) != {"command"} for c in calls):
            why["a call other than bash(command), for which the set ships no schema"] += 1
            return None
        tools = BASH_TOOL
    else:
        tools = clean_tools(raw.get("tools"))
    called = {c["function"]["name"] for m in messages for c in (m.get("tool_calls") or [])}
    if not called:
        why["no tool call"] += 1
        return None
    if not tools or not called <= {t["function"]["name"] for t in tools}:
        why["calls a tool the row does not declare"] += 1
        return None
    if not any(m["role"] == "user" for m in messages):
        why["no user turn"] += 1
        return None
    return messages, tools, flags, stripped


def cut_at(messages: list[dict], users: list[int], n_steps: int, e: int, mine: list[tuple], k: int, v: int) -> dict:
    """The cut that ends exchange e+1 at its k-th step: steps 1..k of the exchange are trained."""
    trained = [g for g, _ in mine[:k]]
    position = (trained[0] + trained[-1] + 1) / 2 / n_steps
    stage = "whole" if len(trained) >= 0.8 * n_steps else "early" if position < 1 / 3 else "middle" if position <= 2 / 3 else "late"
    last = mine[k - 1][1]
    chars = sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "")) for m in messages[:last + 1]) \
        + sum(len(messages[i].get("reasoning_content") or "") for _, i in mine[:k])
    est_sup = sum(len(messages[i].get("reasoning_content") or "") + len(messages[i].get("content") or "")
                  + len(json.dumps(messages[i].get("tool_calls") or "")) for _, i in mine[:k]) / 3.3
    ended = None if k == len(mine) else "missing reasoning" if k == v else "length"
    return {"exchange": e + 1, "k": k, "end": last, "user_turns": e + 1, "trained_steps": k, "est_sup": est_sup,
            "stage": stage, "position": round(position, 3), "source_steps": n_steps, "source_user_turns": len(users),
            "exchange_steps": len(mine), "steps_with_reasoning": v, "ended_inside_the_chain": ended,
            "est_tokens": chars / 3.3, "_mine": mine, "_e": e}


def candidates(messages: list[dict], flags: list[bool], room: float) -> list[dict]:
    """One cut per exchange: the row ends after that exchange, and every step of its tool chain is trained.

    The chain is cut short for two reasons only (Jamie, 2026-12-31: a step left out of a chain is tool use that would
    otherwise be trained, so it is never left out for variety):
    - missing reasoning: the row ends at the last step of the run of leading steps that all have reasoning (v);
    - length: when that is over `room` tokens (the cap less the tool schemas), at the last step that fits.
    Which EXCHANGE a row is cut after is the choice that varies the stage, the user turns and the length.
    """
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    steps = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    n_steps, out = len(steps), []
    for e, u in enumerate(users):
        end = users[e + 1] if e + 1 < len(users) else len(messages)
        mine = [(g, i) for g, i in enumerate(steps) if u < i < end]   # (global step number, message index)
        v = 0
        while v < len(mine) and flags[mine[v][0]]:
            v += 1
        k = v
        while k >= 1:
            c = cut_at(messages, users, n_steps, e, mine, k, v)
            if c["est_tokens"] <= room:
                out.append(c)
                break
            k -= 1
    return out


def screen(row: dict, why: Counter) -> bool:
    messages = row["messages"]
    if any(base_build.MARKUP.search(m.get(k) or "") for m in messages for k in ("content", "reasoning_content")):
        why["template markup inside the text"] += 1
        return False
    if any(base_build.IDENTITY.search(m.get(k) or "") for m in messages if m["role"] == "assistant" for k in ("content", "reasoning_content")):
        why["names a model identity"] += 1
        return False
    if any(m.get("tool_calls") and (m.get("content") or "").strip() for m in messages):
        why["a step with both text and a call"] += 1
        return False
    return True


def agentic(label: str, budget: int, toks: Toks) -> tuple[list[dict], dict]:
    source, repo, config, split, buffer, most = AGENTIC[label]
    rng = random.Random(f"{SEED}:{label}")
    rev = base_build.revision(repo)
    from datasets import load_dataset
    ds = load_dataset(*([repo] + ([config] if config else [])), split=split, streaming=True, revision=rev,
                      token=base_build._tok).shuffle(seed=SEED, buffer_size=buffer)
    why, fills = Counter(), {a: Counter() for a in AXES}
    out, total, read, per_prompt, used = [], 0, 0, Counter(), set()
    pace = TOKEN_BUDGET[label] / budget      # tokens in all the source may spend per supervised token
    spent = 0                                # tokens in all so far (Qwen3.6's template)

    def affordable(tokens: float, sup: float) -> bool:   # the head start shrinks to nothing as the budget fills
        return spent + tokens <= pace * (total + sup) + SLACK * max(0.0, 1 - (total + sup) / budget)
    for raw in ds:
        if total >= budget * 0.995 or read >= most:
            break
        read += 1
        if label == "customer_service":
            writer = str(raw.get("model") or "")
            if not writer or any(x in writer.lower() for x in ("qwen", "gpt", "claude")):
                why["writer is Qwen, GPT, Claude or blank"] += 1
                continue
        ident = raw.get("uuid") or (raw.get("metadata") or {}).get("uuid")
        if ident is not None and ident in used:   # SWE-v3 holds some trajectories twice under one id
            why["a second copy of a source row already used"] += 1
            continue
        got = prepare(raw, label, why)
        if got is None:
            continue
        messages, tools, flags, stripped = got
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        if label == "customer_service" and per_prompt[system] >= 2:
            why["a third or later row on a system prompt"] += 1
            continue
        tool_tokens = len(json.dumps(tools)) / 3.3
        cands = [dict(c, est_tokens=c["est_tokens"] + tool_tokens) for c in candidates(messages, flags, CAP * 1.05 - tool_tokens)]
        if not cands:
            why["no cut where every trained step has reasoning and the row fits"] += 1
            continue
        # The token budget: a cut is taken only while the source stays on pace. Dense cuts (many trained steps on a
        # short context) put it ahead, and that is what pays for thin ones (one late step on a long context).
        cands = [c for c in cands if affordable(c["est_tokens"] * 0.9, c["est_sup"])]
        if not cands:
            why["every cut of the row is too long for the token budget at this point"] += 1
            continue

        def need(c: dict) -> tuple:   # how full this cut's cells already are: its emptiest cell first, then their sum
            est = dict(c, length=c["est_tokens"])
            share = [fills[a][bucket(a, est[a])] / max(1, total) for a in AXES]
            return min(share), sum(share) + rng.random() * 1e-6

        # A bucket that most rows of a source fall in is held to a ceiling of the budget, so the rarer ones are read for.
        cands = [c for c in cands if all(fills[a][bucket(a, c[a])] < top * budget
                                         for a, tops in CEILING.get(label, {}).items() for b, top in tops.items() if bucket(a, c[a]) == b)]
        if not cands:
            why["every cut of the row falls in a bucket already at its ceiling"] += 1
            continue

        made = None
        users_at = [i for i, m in enumerate(messages) if m["role"] == "user"]
        for c in sorted(cands, key=need)[:4]:
            # The longest chain of this exchange that fits the cap, by EXACT token counts (a bisection over where the
            # row ends, starting from the estimate): a chain is shortened for length only when the longer one is over.
            mine, e, v = c["_mine"], c["_e"], c["steps_with_reasoning"]
            dead, best, lo, hi, guess = False, None, 1, v, c["k"]
            while lo <= hi:
                k = guess if guess is not None else (lo + hi + 1) // 2
                guess = None
                ck = c if k == c["k"] else cut_at(messages, users_at, c["source_steps"], e, mine, k, v)
                row = {"messages": base_build.nfc(base_build.current_turn_only(messages[:ck["end"] + 1])), "source": source, "tools": tools}
                if not screen(row, why):
                    dead = True
                    break
                try:
                    lengths = toks.lengths(row)
                except Exception as exc:  # noqa: BLE001 -- a row any of the three templates refuses is not usable for all
                    why[f"render refused: {str(exc)[:70]}"] += 1
                    dead = True
                    break
                if max(lengths.values()) <= CAP - MARGIN:
                    best, lo = (row, ck, lengths), k + 1
                else:
                    hi = k - 1
            if dead:
                break
            if best is None:
                why["an exchange whose first step alone is over the cap (another exchange was tried)"] += 1
                continue
            row, c, lengths = best
            n = toks.supervised(row)
            if n <= 0:
                why["nothing supervised"] += 1
                continue
            if not affordable(lengths[FAMILIES[0]], n):
                why["a cut too long for the token budget (another exchange of the row was tried)"] += 1
                continue
            made = (row, c, lengths, n)
            break
        if made is None:
            continue
        row, c, lengths, n = made
        cell = {"user_turns": bucket("user_turns", c["user_turns"]), "stage": c["stage"],
                "length": bucket("length", max(lengths.values())), "trained_steps": bucket("trained_steps", c["trained_steps"])}
        for a in AXES:
            fills[a][cell[a]] += n
        total += n
        spent += lengths[FAMILIES[0]]
        per_prompt[system] += 1
        used.add(ident)
        row["_sup"], row["_meta"] = n, {
            "group": label, "origin": {"repo": repo, "split": split, "revision": rev, "id": ident,
                                       **({"writer": raw.get("model")} if raw.get("model") else {}),
                                       **({"license": raw.get("license")} if raw.get("license") else {})},
            "cut": {k: c[k] for k in ("exchange", "k", "user_turns", "trained_steps", "stage", "position", "source_steps", "source_user_turns",
                                      "exchange_steps", "steps_with_reasoning", "ended_inside_the_chain")},
            "cell": cell, "tokens": lengths, "call_steps_with_text_removed": stripped,
            "parallel_calls": any(len(m.get("tool_calls") or []) > 1 for m in row["messages"])}
        out.append(row)
        if len(out) % 200 == 0:
            print(f"   {label}: {len(out):,} samples, {total:,} of {budget:,} supervised tokens, {read:,} rows read", flush=True)
    assert total >= budget * 0.98, f"{label}: only {total:,} of {budget:,} supervised tokens from {read:,} rows read ({dict(why.most_common(6))})"
    info = {"rows_read": read, "samples": len(out), "supervised": total, "budget": budget, "revision": rev,
            "ended_inside_the_chain": dict(Counter(str(r["_meta"]["cut"]["ended_inside_the_chain"]) for r in out)),
            "tokens": spent, "token_budget": TOKEN_BUDGET[label],
            "tokens_in_rows_over_8192": sum(r["_meta"]["tokens"][FAMILIES[0]] for r in out if max(r["_meta"]["tokens"].values()) > 8192),
            "rejected": dict(why.most_common()), "axes": {a: {b: fills[a][b] for b in AXES[a]} for a in AXES}}
    return out, info


# ---- the published rows and the science top-up -----------------------------------------------------------------------

def published(toks: Toks) -> dict[str, list[dict]]:
    path = hf_hub_download(PUBLISHED["repo"], "mixture.jsonl", repo_type="dataset", revision=PUBLISHED["revision"])
    groups = defaultdict(list)
    for i, line in enumerate(open(path, encoding="utf-8")):
        row = from_wire(json.loads(line))
        row["_sup"] = toks.supervised(row)
        row["_meta"] = {"group": group_of(row), "origin": {**PUBLISHED, "row": i}}
        groups[row["_meta"]["group"]].append(row)
    return groups


def science_topup(pools: Path, have: list[dict], toks: Toks, why: Counter) -> list[dict]:
    """Screened science rows without tool calls from the base build's cached pools, minus questions already in the mix."""
    seen = {next(m["content"] for m in r["messages"] if m["role"] == "user") for r in have}
    out = []
    for path in sorted(pools.glob("pool_nemotron_science_*_r3.json")):
        for p in json.load(open(path, encoding="utf-8"))["rows"]:
            p = from_wire(p)
            question = next(m["content"] for m in p["messages"] if m["role"] == "user")
            if has_calls(p) or p.get("tools"):
                continue
            if question in seen:
                why["already in the mix"] += 1
                continue
            seen.add(question)
            row = {"messages": p["messages"], "source": "nemotron_science"}
            try:
                if max(toks.lengths(row).values()) > CAP:
                    why["over the cap"] += 1
                    continue
            except Exception as exc:  # noqa: BLE001
                why[f"render refused: {str(exc)[:70]}"] += 1
                continue
            row["_sup"] = toks.supervised(row)
            row["_meta"] = {"group": "science_plain", "origin": {**(p.get("origin") or {}), "pool": path.name}}
            out.append(row)
    return out


def halves(pool: list[dict], budget: int, name: str) -> list[dict]:
    """Half the budget from rows with a system prompt and half from rows without, as the published mix has it."""
    with_prompt = [r for r in pool if r["messages"][0]["role"] == "system"]
    without = [r for r in pool if r["messages"][0]["role"] != "system"]
    return fill(with_prompt, budget // 2, f"{name}:prompted") + fill(without, budget - budget // 2, f"{name}:bare")


def by_steps(pool: list[dict], budget: int, name: str) -> list[dict]:
    """Science tool rows, a third of the budget from each band of call steps (1, 2-4, 5+), so long chains are kept."""
    bands = defaultdict(list)
    for r in pool:
        n = sum(1 for m in r["messages"] if m.get("tool_calls"))
        bands[bucket("trained_steps", n)].append(r)
    out = []
    for b in AXES["trained_steps"]:
        share = min(budget // 3, int(sum(r["_sup"] for r in bands[b]) * 0.99))
        out += fill(bands[b], share, f"{name}:{b}") if bands[b] else []
    short = budget - sum(r["_sup"] for r in out)
    if short > 0.02 * budget:   # a band too small for its third: the rest comes from whatever is left, seeded
        left = [r for r in pool if not any(r is o for o in out)]
        out += fill(left, short, f"{name}:rest")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="/Users/jamie/Projects/lasr/output/mixture_base/published_traces_cache",
                    help="the base build's cached screened pools (output/mixture_base/published_traces_cache of the checkout that ran it)")
    ap.add_argument("--only", nargs="*", help="build only these agentic sources (a check run; writes nothing)")
    args = ap.parse_args()
    load_dotenv(".env")
    toks = Toks()
    budget = {g: round(TARGET * s) for g, s in SHARE.items()}

    if args.only:
        for label in args.only:
            TOKEN_BUDGET[label] //= 10
            rows, info = agentic(label, budget[label] // 10, toks)
            print(json.dumps({label: info}, indent=1))
        return

    groups = published(toks)
    print(">>> published rows:", {g: (len(v), sum(r["_sup"] for r in v)) for g, v in groups.items()}, flush=True)
    why_science = Counter()
    chosen = {
        "chat": groups["chat"],
        "maths": halves(groups["maths"], budget["maths"], "maths"),
        "code": halves(groups["code"], budget["code"], "code"),
        "science_tools": by_steps(groups["science_tools"], budget["science_tools"], "science_tools"),
    }
    assert abs(sum(r["_sup"] for r in chosen["chat"]) - budget["chat"]) <= 0.02 * budget["chat"], "the published chat rows are not 40%"
    extra = science_topup(Path(args.pools), groups["science_plain"], toks, why_science)
    kept = sum(r["_sup"] for r in groups["science_plain"])
    chosen["science_plain"] = groups["science_plain"] + fill(extra, budget["science_plain"] - kept, "science_plain")
    info = {}
    for label in AGENTIC:
        print(f">>> {label}", flush=True)
        chosen[label], info[label] = agentic(label, budget[label], toks)

    rows = [r for g in SHARE for r in chosen[g]]
    random.Random(SEED).shuffle(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"target_supervised_tokens": TARGET, "cap_tokens": CAP, "share": SHARE, "families": list(FAMILIES), "by_group": {}}
    with open(OUT / "mixture.jsonl", "w", encoding="utf-8") as f, open(OUT / "provenance.jsonl", "w", encoding="utf-8") as g:
        for i, r in enumerate(rows):
            meta = r["_meta"]
            lengths = meta.get("tokens") or toks.lengths(r)
            assert max(lengths.values()) <= CAP, f"row {i} ({meta['group']}) is {lengths} tokens"
            stored = to_wire({k: v for k, v in r.items() if not k.startswith("_")})
            f.write(json.dumps(stored, ensure_ascii=False) + "\n")
            g.write(json.dumps({"row": i, "source": r["source"], **meta, "tokens": lengths, "supervised": r["_sup"]}, ensure_ascii=False) + "\n")
            s = stats["by_group"].setdefault(meta["group"], {"rows": 0, "supervised": 0, "tokens": 0, "tokens_glimmer": 0, "tokens_gemma4": 0,
                                                             "longest": 0, "system_rows": 0})
            s["rows"] += 1
            s["supervised"] += r["_sup"]
            s["tokens"] += lengths["qwen36"]
            s["tokens_glimmer"] += lengths["glimmer"]
            s["tokens_gemma4"] += lengths["gemma4"]
            s["longest"] = max(s["longest"], max(lengths.values()))
            s["system_rows"] += r["messages"][0]["role"] == "system"
    stats["total"] = {k: sum(s[k] for s in stats["by_group"].values()) for k in ("rows", "supervised", "tokens", "tokens_glimmer", "tokens_gemma4")}
    stats["total"]["longest"] = max(s["longest"] for s in stats["by_group"].values())
    stats["agentic"] = info
    stats["science_topup_rejected"] = dict(why_science)
    stats["published_base"] = PUBLISHED
    (OUT / "mixture_stats.json").write_text(json.dumps(stats, indent=1))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (OUT / "run_meta.json").write_text(json.dumps({
        "git_sha": sha, "command": "uv run python -m scratch.plain_new_mix.build", "seed": SEED, "cap_tokens": CAP,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mixture_sha256": hashlib.sha256((OUT / "mixture.jsonl").read_bytes()).hexdigest()}, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k in ("by_group", "total")}, indent=1))
    for label, i in info.items():
        print(label, json.dumps({k: i[k] for k in ("rows_read", "samples", "supervised", "axes")}))
        print("   rejected:", i["rejected"])


if __name__ == "__main__":
    main()
