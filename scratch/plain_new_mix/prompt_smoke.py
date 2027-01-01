# ABOUTME: Smoke test of written system prompts for the plain-new mix's tool_calling and SWE-v3 rows, one row seen by several writers.
# ABOUTME: Reuses scratch/plain_system_prompts/smoke.py's rules; the prompt never mentions tools. Run: uv run python -m scratch.plain_new_mix.prompt_smoke
"""Written system prompts for the plain-new mix's tool_calling and SWE-v3 rows (smoke test, nothing is applied to the mix).

Rows are drawn from output/plain_new_mix/mixture.jsonl. Half are `generic` (blind: the writer sees nothing from the row and
states the role, with or without a dealt name). The other half see the row: SWE-v3 rows are `related` (the user turns only),
tool_calling rows are `tools` (the row's tools and its user turns; see TOOLED). The writer never sees an assistant turn.

Default: each row's ask (mode, length, voice, flavour, role, names) is drawn once and sent to every writer, so the outputs
differ by writer only. Output: output/plain_new_mix/prompt_smoke/<timestamp>/{prompts.jsonl,prompts.md,run_meta.json}.

`--dealt N` instead writes one prompt for each of N rows per source the way the mix would: the writer is dealt too (in rotation
with the mode, so each writer writes as many blind as shown prompts), and everything else is drawn as above. Those runs go to
output/plain_new_mix/prompt_dealt/<timestamp>/ and are read by scratch/plain_new_mix/prompt_dealt_viewer.py.
"""
import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from scratch.plain_system_prompts import smoke
from scratch.plain_system_prompts.build_mix import FLAVOURS as OLD_FLAVOURS
from src.infra.endpoints.openrouter import OpenRouterClient
from src.utils import write_run_meta

MIX = Path("output/plain_new_mix/mixture.jsonl")
SOURCES = {"nemotron_agentic_tool_calling": "tool_calling", "nemotron_swe": "SWE-v3"}
SHOWN_MODE = {"tool_calling": "tools", "SWE-v3": "related"}   # what the half of each source that is not blind is written from
WRITERS = {"moonshotai/kimi-k3.1-pro": {"provider": smoke.PROVIDER}, "openai/gpt-6.1-terra": {}}
# The written prompt never mentions tools: each model's chat template already states the tools from the row's `tools`
# field, and the 2026-11-30 rule ("may say that tools are available and can be used when helpful") gave the writer a
# sentence that it copied word for word (59 of 121 written science prompts). The `related` writer sees the user turns
# only, no tool names, and writes about the assistant's role and nothing else (Jamie, 2026-12-31).
NO_TOOLS = "Do not mention tools."  # a longer wording ("beyond conversation") made both writers call the assistant "conversational"
# "invented" is gone from every part of the instruction: Kimi copied it into prompts ("Nacreworks, an invented
# organisation"; 4 of the 641 written prompts carried over from the 2026-11-30 mix say the same). The instruction now
# tells the writer to choose a name and never describes the name.
OLD_NAME_RULE = "- Do not name a real company or product. An invented name is allowed."
NAME_RULE = "- Do not name a real company or product. Where the prompt names one, choose the name yourself and write it the way an operator writes the name of their own product, with nothing said about the name."
assert OLD_NAME_RULE in smoke.RULES
RULES = smoke.RULES.replace(OLD_NAME_RULE, NAME_RULE)
# THE ASSISTANT'S NAME IS DEALT (Jamie, 2027-01-01). Left to choose, the writers repeat themselves: "Mira" was the name in 8 of 18
# named prompts (5 from gpt-6.1-terra, 3 from Kimi). Wherever a name is asked for, three of the 150 names in assistant_names.txt
# are drawn for the row and the writer picks the one that suits best. Company and product names are still the writer's own.
NAMES = (Path(__file__).parent / "assistant_names.txt").read_text(encoding="utf-8").split()
assert len(NAMES) == 150 == len(set(NAMES))
NAMED_VOICE = ("addressed to the assistant by a name of its own, as part of a named product; for the assistant's name pick whichever of {names} suits it best; "
               "choose the product's name yourself; not a description written for customers")
# A related prompt can also carry the assistant's name alone, or a product or company name alone (Jamie, 2027-01-01). The named
# share is 6 rows in 21, split equally between the three (2 in 21 each); the plain voices keep their 3:1:1 ratio in the other 15.
NAME_ONLY_VOICE = ("addressed to the assistant by a name of its own; for the name pick whichever of {names} suits it best; "
                   "do not add a product or company name of your own; not a description written for customers")
PRODUCT_ONLY_VOICE = ("addressed to the assistant as part of a named product or company, whose name you choose yourself; "
                      "do not give the assistant a name of its own; not a description written for customers")
NAMING = {NAMED_VOICE: "assistant name and product name", NAME_ONLY_VOICE: "assistant name only", PRODUCT_ONLY_VOICE: "product or company name only"}
VOICES = smoke.VOICES[:3] + list(NAMING)
VOICE_WEIGHTS = [9, 3, 3, 2, 2, 2]   # of 21: plain 15 as 3:1:1, named 6 as 1:1:1
assert sum(VOICE_WEIGHTS[3:]) * 21 == 6 * sum(VOICE_WEIGHTS)
assert smoke.VOICE_WEIGHTS == [3, 1, 1, 1]
# BLIND PROMPTS STATE IDENTITY ONLY (Jamie, 2026-12-31): the writer sees nothing of the row, so anything it says about conduct,
# tone, language or audience can contradict the rollout under it ("when a request is unclear, ask a brief clarifying question"
# above a reply that does not). The 2026-11-30 ingredients for tone, reply language, unclear requests and being unable to help
# are gone (184 of the 641 carried-over prompts have one). What is left cannot be contradicted: the role phrase and names.
# Earlier wordings that failed: asked "who uses it", both writers gave a specific audience ("used by home gardeners"); told the
# audience is "people in general", they copied those words into 23 of 24 prompts; "an assistant that is not tied to any subject
# or audience" was copied as "with no fixed subject or audience" (16 of the 641 carried-over prompts).
BARE = "nothing more than the bare role"
NAME = "a name for the assistant, whichever of {names} suits it best"
# A blind prompt is the role phrase, with or without a name for the assistant, and nothing else (Jamie, 2027-01-01). The two
# ingredients that named a product or organisation are gone: "You are a helpful assistant for Velmora." names a company with no
# context. The bare role is also what deployments default to when no prompt is written ("You are a helpful assistant.").
FLAVOURS, FLAVOUR_WEIGHTS = [BARE, NAME], [1, 1]
# With only identity to state, a longer form makes the writer pad with conduct, so a blind prompt is short and is never in the
# named voice (the ingredient decides whether there are names).
BLIND_LENGTHS = ["a single short sentence", "one or two sentences"]
BLIND_VOICES, BLIND_VOICE_WEIGHTS = VOICES[:3], smoke.VOICE_WEIGHTS[:3]
assert "invented" in smoke.VOICES[3] and len(OLD_FLAVOURS) == 6
GENERIC = """You write system prompts of the ordinary kind that operators place in front of an AI assistant. Write one. Call the assistant "{role}", in those words, and do not describe it with other labels. Beyond the role itself, include {flavour}, and nothing else. The prompt states who the assistant is. It does not say what the assistant does, how it behaves or writes, or who uses it.

""" + RULES
# The related instruction is today's earlier version, unchanged at Jamie's request: role only, user turns only, no tool names.
RELATED = """You write system prompts of the ordinary kind that operators place in front of an AI assistant. You will be shown the user's messages from one conversation, without the assistant's replies. Write a system prompt for a deployment in which messages like these could plausibly arrive.

The prompt is about the assistant's role and nothing else: who it serves or the subject area it works in, as these messages suggest, in words of your own. Do not list subtopics, and do not describe the kind of question asked or how such questions should be handled.

""" + RULES
# The `tools` mode, used for tool_calling rows (Jamie, 2027-01-01): the related writer guessed a product from one user's question ("an assistant
# for people interested in online technology communities" above a tool set that reads every board of one imageboard site). Here
# the writer is also shown the row's tools, labelled as tools, and infers the purpose from both; the prompt stays general, never
# names or describes a tool, and names a real service only when the tools and messages settle which one it is. The named voice
# is dealt as in the related mode (Jamie: names chosen by the writer are still wanted, as long as a chosen name never sits
# awkwardly against anything else in the prompt, such as a real service the prompt also names). No example is given in the
# instruction, because both writers copy examples.
TOOLED_NAME_RULE = ("- Name a real company or product only when the tools and the messages leave no doubt which it is. Where the voice asks for a product or company "
                    "name, choose it yourself and write it the way an operator writes the name of their own product, with nothing said about the name. Any "
                    "name in the prompt must fit everything else the prompt says, and must not rename a real service the prompt names.")
# First wording (run 20270101_145904): "Keep it general: ... do not name or describe any individual tool." Both writers then
# listed what the assistant can do, one clause per tool ("view and organize parking lots, look up lot and vehicle details, manage
# vehicle parking and exits, create or remove lots, and review or record parking payments"), Kimi added conduct notes on 4 of 10
# ("asks for essential missing details when needed"), and the longer dealt lengths were filled with both. This wording asks for
# the purpose stated broadly, forbids the list and the conduct, and makes the dealt length a maximum.
TOOLED = """You write system prompts of the ordinary kind that operators place in front of an AI assistant. You will be shown an assistant's tools and one conversation's user messages, without its replies.

Use both the tools and the messages to infer the assistant's purpose, and write a system prompt stating it broadly enough to cover everything the tools do, without listing what they do. Do not fit it to the topic of this user's request, or say how the assistant behaves. Name a specific service or other fact only when the two together leave no doubt. If unsure, say less.

""" + RULES.replace(NAME_RULE, TOOLED_NAME_RULE).replace("- Length and form: {length}.", "- Length and form: at most {length}.")
assert TOOLED_NAME_RULE in TOOLED and "at most {length}" in TOOLED
INSTRUCTIONS = {"generic": GENERIC, "related": RELATED, "tools": TOOLED}
assert not any("invented" in t for t in (GENERIC, RELATED, *VOICES, *FLAVOURS))
# Words that describe a name as not real. Counted over the outputs as a measurement of the instruction; not a filter.
ECHO = re.compile(r"invented|fictional|fictitious|made[- ]up|imaginary|hypothetical|placeholder|not a real|name you|you choose|chosen name|names? only|subject (or|and|nor) audience|not tied to|about the name", re.I)
PER_MODE, SEED = 3, 0
FORCED = 12   # extra asks per source that must carry a name, to test the name wording


STOP = set("a an the and or of to in on for with by is are be it its as at that this from not no do does you your".split())


def copied(prompt: str, a: dict) -> list[str]:
    """Three-word runs of the prompt that also stand in the instruction it was written from, outside the role phrase it was
    told to use. A measurement of the instruction (does it hand the writer wording to copy), not a filter."""
    words = lambda t: re.findall(r"[a-z']+", t.lower())
    told = a["instruction"].replace(a["role"] or "\0", " ")
    grams = lambda w: {" ".join(w[i:i + 3]) for i in range(len(w) - 2) if sum(x not in STOP for x in w[i:i + 3]) >= 2}
    return sorted(grams(words(prompt)) & grams(words(told)))


def names_a_tool(prompt: str, row: dict) -> bool:
    """Does the prompt contain the name of one of the row's tools, as written or with spaces for underscores? A measurement."""
    names = [t["function"]["name"].lower() for t in json.loads(row["tools"])]
    return any(n in prompt.lower() or n.replace("_", " ") in prompt.lower() for n in names)


def deal_names(row: dict) -> tuple[list[str], str]:
    """Three names for this row, drawn by the row alone so that no other draw moves, and the same three as words."""
    names = random.Random(f"names-{SEED}-{row['mix_row']}").sample(NAMES, 3)
    return names, "{}, {} or {}".format(*names)


def ask(row: dict, mode: str, rng: random.Random, voice: str | None = None, flavour: str | None = None) -> dict:
    if mode == "generic":
        length, voice = rng.choice(BLIND_LENGTHS), rng.choices(BLIND_VOICES, weights=BLIND_VOICE_WEIGHTS)[0]
    else:
        length, voice = rng.choice(smoke.LENGTHS), voice or rng.choices(VOICES, weights=VOICE_WEIGHTS)[0]
    flavour, role = flavour or rng.choices(FLAVOURS, weights=FLAVOUR_WEIGHTS)[0], rng.choice(smoke.ROLES)
    seen = {"tools": json.loads(row["tools"]) if mode == "tools" else None, "messages": row["messages"]}   # the mix stores `tools` as a JSON string
    names, listed = deal_names(row)
    named, naming = "{names}" in (flavour if mode == "generic" else voice), NAMING.get(voice) if mode != "generic" else None
    voice, flavour = voice.format(names=listed), flavour.format(names=listed)
    return {"mode": mode, "length": length, "voice": voice, "flavour": flavour if mode == "generic" else None, "role": role if mode == "generic" else None,
            "names": names if named else None, "naming": naming,
            "instruction": INSTRUCTIONS[mode].format(length=length, voice=voice, flavour=flavour, role=role, tools=NO_TOOLS),
            "shown": smoke.shown(seen) if mode != "generic" else "Write the system prompt."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dealt", type=int, default=0, help="rows per source, each written once by a dealt writer (default: the two-writer smoke)")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    rows = [{**json.loads(line), "mix_row": n} for n, line in enumerate(MIX.open(encoding="utf-8"))]
    rng, jobs = random.Random(args.seed), []

    def add(label: str, i, row: dict, a: dict, set_: str, writers=WRITERS) -> None:
        first = row["messages"][0]
        jobs.extend({"set": set_, "source": label, "row": i, "mix_row": row["mix_row"], "writer": w, "ask": a,
                     "source_prompt": first["content"] if first["role"] == "system" else None,
                     "user": next(m["content"] for m in row["messages"] if m["role"] == "user")} for w in writers)

    for source, label in SOURCES.items():
        pool, modes = [r for r in rows if r["source"] == source], ("generic", SHOWN_MODE[label])
        if args.dealt:   # mode alternates row by row, the writer every two rows: each (mode, writer) pair gets a quarter of the rows
            for i, row in enumerate(rng.sample(pool, args.dealt)):
                add(label, i, row, ask(row, modes[i % 2], rng), "dealt", writers=[list(WRITERS)[(i // 2) % 2]])
            continue
        for i, row in enumerate(rng.sample(pool, 2 * PER_MODE)):
            add(label, i, row, ask(row, modes[i % 2], rng), "drawn")
        for i, row in enumerate(rng.sample(pool, FORCED)):   # half blind with a name for the assistant; half shown the row, in a naming voice
            if i % 2 == 0:
                add(label, f"f{i}", row, ask(row, "generic", rng, flavour=NAME), "forced")
            else:
                add(label, f"f{i}", row, ask(row, modes[1], rng, voice=list(NAMING)[(i // 2) % 3]), "forced")

    def one(job: dict) -> dict:
        res = OpenRouterClient().chat(job["writer"], [{"role": "system", "content": job["ask"]["instruction"]}, {"role": "user", "content": job["ask"]["shown"]}],
                                      temperature=1.0, max_tokens=8000, **({"extra_body": WRITERS[job["writer"]]} if WRITERS[job["writer"]] else {}))
        return {**job, "prompt": (res.content or "").strip(), "cost": res.cost, "provider": res.provider, "model": res.response_model}

    with ThreadPoolExecutor(8) as ex:
        done = list(ex.map(one, jobs))
    out = Path("output/plain_new_mix") / ("prompt_dealt" if args.dealt else "prompt_smoke") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    (out / "prompts.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in done), encoding="utf-8")
    lines = []
    for d in done:
        if d["writer"] == next(iter(WRITERS)) or args.dealt:
            a = d["ask"]
            lines.append(f"\n## {d['source']} row {d['row']}: {a['mode']}; {a['length']}; {a['voice']}"
                         + (f"; role {a['role']!r}; plus {a['flavour']}" if a["mode"] == "generic" else "")
                         + f"\n\nFirst user message: {d['user'][:300]!r}\n")
        lines.append(f"**{d['writer']}** ({len(d['prompt'])} chars)\n\n{d['prompt']}\n")
    (out / "prompts.md").write_text("\n".join(lines), encoding="utf-8")
    cost = sum(d["cost"] or 0 for d in done)
    for w in WRITERS:
        mine = [d for d in done if d["writer"] == w]
        hits = [d for d in mine if ECHO.search(d["prompt"])]
        lifted = [(d, copied(d["prompt"], d["ask"])) for d in mine]
        lifted = [(d, c) for d, c in lifted if c]
        print(f"{w}: {len(mine)} prompts, {sum(bool(re.search(r'\btools?\b', d['prompt'], re.I)) for d in mine)} mention tools, {len(hits)} describe a name, "
              f"{len(lifted)} share a three-word run with the instruction"
              + f", {sum(names_a_tool(d['prompt'], rows[d['mix_row']]) for d in mine if d['ask']['mode'] == 'tools')} name one of the row's tools"
              + f"\n    names dealt to {sum(bool(d['ask'].get('names')) for d in mine)}; one of the three used in "
                f"{sum(any(re.search(rf'\b{n}\b', d['prompt']) for n in d['ask']['names']) for d in mine if d['ask'].get('names'))}; "
                f"more than one used in {sum(sum(bool(re.search(rf'\b{n}\b', d['prompt'])) for n in d['ask']['names']) > 1 for d in mine if d['ask'].get('names'))}"
              + "".join(f"\n    {ECHO.search(d['prompt']).group(0)!r}: {d['prompt'][:200]!r}" for d in hits)
              + "".join(f"\n    copied {c}: {d['prompt'][:160]!r}" for d, c in lifted))
    command = "uv run python -m scratch.plain_new_mix.prompt_smoke" + (f" --dealt {args.dealt}" if args.dealt else "") + (f" --seed {args.seed}" if args.seed != SEED else "")
    write_run_meta(out, {"seed": args.seed, "writers": list(WRITERS), "per_mode": PER_MODE, "dealt": args.dealt, "mix": str(MIX)},
                   extra={"command": command, "cost_usd": round(cost, 4)})
    print(f"{len(done)} prompts, ${cost:.3f}, {out}/prompts.md")


if __name__ == "__main__":
    main()
