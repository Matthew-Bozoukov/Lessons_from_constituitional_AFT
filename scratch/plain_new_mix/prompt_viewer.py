# ABOUTME: Builds a page showing two example system prompts (with the first user message) from every source of the plain-new mix,
# ABOUTME: marked as written by us or taken from the source. Run: uv run python -m scratch.plain_new_mix.prompt_viewer [--smoke <dir>]
"""Two example system prompts per source of output/plain_new_mix/mixture.jsonl, for reading.

Carried-over rows (chat, maths, code, science with Python) show the prompt written on 2026-11-30, with the ask recorded in
that mix's provenance; nothing is written again for them. tool_calling and SWE-v3 show the prompts of the latest
prompt_smoke run (both writers on the same row); those are not in the mix. knowledge_agent and customer service show the
source dataset's own prompt. Email addresses in shown text are replaced. Output: output/plain_new_mix_prompt_viewer/index.html.
"""
import argparse
import html
import json
import random
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

MIX = Path("output/plain_new_mix")
OUT = Path("output/plain_new_mix_prompt_viewer")
OLD = {"repo": "dougalldeepmind/2026-11-30-plain-mix", "revision": "8684b4e80ab017c94f19b571529555e10565a8fd"}
SEED, USER_CAP = 0, 2500
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
GROUPS = [  # group, title, what the page says about where its prompts come from
    ("chat", "Chat", "Half of the tokens carry a prompt written on 2026-11-30."),
    ("maths", "Maths", "Half of the tokens carry a prompt written on 2026-11-30."),
    ("code", "Code", "Half of the tokens carry a prompt written on 2026-11-30."),
    ("science_tools", "Science with Python", "10 of 13 points of the tokens carry a prompt written on 2026-11-30, under the old rule that let the prompt mention tools."),
    ("science_plain", "Science without tools", "No row has a system prompt, as in the 2026-11-30 mix."),
    ("tool_calling", "tool_calling", "No row has a system prompt yet. The two below are from today's smoke test and are not in the mix."),
    ("knowledge_agent", "knowledge_agent", "Every row carries the source dataset's prompt."),
    ("swe", "SWE-v3", "Every row carries one identical source sentence. The two below are from today's smoke test and are not in the mix."),
    ("customer_service", "Customer service", "Every row carries the source dataset's prompt: a fixed wrapper around a company policy."),
]
FAULTS = [  # title, pattern, which carried-over prompts it is counted over, where the wording came from
    ("The name is called invented", r"\ban? invented (digital |online )?(platform|service|organi[sz]ation|product|company|app)",
     lambda carried, science: carried, "The old instruction asked for \"an invented product or organisation\"."),
    ("The same sentence about tools", r"can be used when helpful",
     lambda carried, science: science, "The old instruction said the prompt \"may say that tools are available and can be used when helpful\"."),
    ("No fixed subject or audience", r"subject(s)? (or|and|nor) audience",
     lambda carried, science: carried, "The old instruction asked for \"an assistant that is not tied to any subject or audience\"."),
]
KIND = {"old": ("Written by us on 2026-11-30", "ours"), "new": ("Written by us today, not in the mix", "new"),
        "source": ("From the source dataset", "src"), "none": ("No system prompt", "none")}
MODE = {"generic": "blind: the writer saw nothing from the row", "related": "related: the writer saw the user turns"}


def clean(text: str, counter: Counter) -> str:
    counter["emails"] += len(EMAIL.findall(text or ""))
    return EMAIL.sub("[email address removed]", text or "")


def first_user(row: dict) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == "user")


def system(row: dict) -> str | None:
    first = row["messages"][0]
    return first["content"] if first["role"] == "system" else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=Path, default=None, help="a prompt_smoke run folder (default: the latest)")
    args = parser.parse_args()
    load_dotenv(".env")
    smoke_dir = args.smoke or sorted((MIX / "prompt_smoke").iterdir())[-1]
    rows = [json.loads(line) for line in (MIX / "mixture.jsonl").open(encoding="utf-8")]
    prov = [json.loads(line) for line in (MIX / "provenance.jsonl").open(encoding="utf-8")]
    old = [json.loads(line) for line in open(hf_hub_download(OLD["repo"], "provenance.jsonl", repo_type="dataset", revision=OLD["revision"]), encoding="utf-8")]
    smoke = [json.loads(line) for line in (smoke_dir / "prompts.jsonl").open(encoding="utf-8")]
    by_group: dict[str, list] = {}
    for r, p in zip(rows, prov):
        by_group.setdefault(p["group"], []).append((r, p))
    rng, removed, sections, summary = random.Random(SEED), Counter(), [], []

    for group, title, note in GROUPS:
        pairs = by_group[group]
        with_prompt = [(r, p) for r, p in pairs if system(r)]
        summary.append((title, len(pairs), len(with_prompt), len({system(r) for r, _ in with_prompt})))
        short = [(r, p) for r, p in pairs if len(first_user(r)) <= USER_CAP]
        cards = []
        if group in ("chat", "maths", "code", "science_tools"):
            for mode in ("related", "generic"):
                pool = [(r, p) for r, p in short if system(r) and (old[p["origin"]["row"]].get("system_prompt") or {}).get("mode") == mode]
                r, p = rng.choice(pool)
                meta = old[p["origin"]["row"]]["system_prompt"]
                asked = [MODE[mode], meta["length"], meta["voice"]] + ([f"role phrase given: {meta['role']}", f"extra ingredient: {meta['flavour']}"] if mode == "generic" else [])
                cards.append({"kind": "old", "asked": asked, "user": first_user(r), "prompts": [(meta["model"], system(r))]})
        elif group in ("tool_calling", "swe"):
            label = {"tool_calling": "tool_calling", "swe": "SWE-v3"}[group]
            for mode in ("related", "generic"):
                mine = [d for d in smoke if d["source"] == label and d["set"] == "drawn" and d["ask"]["mode"] == mode]
                row_id = mine[0]["row"]
                same = [d for d in mine if d["row"] == row_id]
                a = same[0]["ask"]
                asked = [MODE[mode], a["length"], a["voice"]] + ([f"role phrase given: {a['role']}", f"extra ingredient: {a['flavour']}"] if mode == "generic" else [])
                cards.append({"kind": "new", "asked": asked, "user": same[0]["user"], "prompts": [(d["writer"], d["prompt"]) for d in same],
                              "replaces": same[0]["source_prompt"]})
        elif group == "science_plain":
            for r, p in rng.sample(short, 2):
                cards.append({"kind": "none", "asked": [], "user": first_user(r), "prompts": []})
        else:
            seen: set[str] = set()
            for r, p in rng.sample(with_prompt, len(with_prompt)):
                opening = system(r)[:40]
                if opening in seen and group == "knowledge_agent":
                    continue
                seen.add(opening)
                cards.append({"kind": "source", "asked": [], "user": first_user(r), "prompts": [(p["origin"]["repo"], system(r))]})
                if len(cards) == 2:
                    break
        sections.append((group, title, note, cards))

    # Wording the writer copied out of the 2026-11-30 instruction, counted in the carried-over prompts and in today's smoke run.
    carried = [system(r) for g in ("chat", "maths", "code", "science_tools") for r, _ in by_group[g] if system(r)]
    science = [system(r) for r, _ in by_group["science_tools"] if system(r)]
    faults = []
    for title, pattern, pool, why in FAULTS:
        hits = [t for t in pool(carried, science) if re.search(pattern, t, re.I)]
        now = sum(bool(re.search(pattern, d["prompt"], re.I)) for d in smoke)
        faults.append(f'<article class="card"><div class="head"><span class="n">{html.escape(title)}</span></div>'
                      f'<p class="asked">{len(hits)} of {len(pool(carried, science)):,} prompts written on 2026-11-30 and still in the mix. {html.escape(why)} '
                      f'With today\'s instruction: {now} of {len(smoke)} smoke-test prompts.</p>'
                      + "".join(f'<pre class="sys">{html.escape(t)}</pre>' for t in hits[:2]) + "</article>")

    # Blind prompts that tell the assistant how to behave: the writer saw nothing of the row, so the rollout can go against them.
    conduct = [(system(r), old[p["origin"]["row"]]["system_prompt"]) for g in ("chat", "maths", "code", "science_tools") for r, p in by_group[g] if system(r)]
    conduct = [(t, m["flavour"]) for t, m in conduct if m["mode"] == "generic" and any(k in m["flavour"] for k in ("tone", "language", "unclear", "cannot help"))]
    shown = [next(t for t, f in conduct if k in f) for k in ("unclear", "cannot help")]
    blind_now = sum(d["ask"]["mode"] == "generic" for d in smoke)
    faults.append('<article class="card"><div class="head"><span class="n">A blind prompt tells the assistant how to behave</span></div>'
                  f'<p class="asked">{len(conduct)} of {len(carried):,} prompts written on 2026-11-30 and still in the mix. The writer saw nothing of the row, and was asked to add a note on '
                  f'tone ({sum("tone" in f for _, f in conduct)}), reply language ({sum("language" in f for _, f in conduct)}), unclear requests ({sum("unclear" in f for _, f in conduct)}) '
                  f'or being unable to help ({sum("cannot help" in f for _, f in conduct)}). The rollout under it can go against the note. With today\'s instruction a blind prompt '
                  f'states the role and names only: all {blind_now} blind smoke-test prompts were read and none has such a note.</p>'
                  + "".join(f'<pre class="sys">{html.escape(t)}</pre>' for t in shown) + "</article>")

    def card(c: dict, n: int) -> str:
        text, cls = KIND[c["kind"]]
        parts = [f'<div class="head"><span class="n">Example {n}</span><span class="pill {cls}">{text}</span></div>']
        if c["asked"]:
            parts.append('<p class="asked">Asked for: ' + html.escape("; ".join(c["asked"])) + "</p>")
        if c.get("replaces"):
            parts.append('<p class="asked">Would replace the source prompt: <q>' + html.escape(c["replaces"]) + "</q></p>")
        for who, prompt in c["prompts"]:
            parts.append(f'<div class="block"><div class="label">System prompt <span class="who">{html.escape(who)}</span>'
                         f'<span class="len">{len(prompt):,} characters</span></div><pre class="sys">{html.escape(clean(prompt, removed))}</pre></div>')
        if not c["prompts"]:
            parts.append('<div class="block"><div class="label">System prompt</div><p class="absent">None. The row starts at the user message.</p></div>')
        user = clean(c["user"], removed)
        parts.append(f'<div class="block"><div class="label">First user message <span class="len">{len(user):,} characters</span></div>'
                     f'<pre class="user" tabindex="0">{html.escape(user)}</pre></div>')
        return '<article class="card">' + "".join(parts) + "</article>"

    body = []
    for group, title, note, cards in sections:
        body.append(f'<section id="{group.replace("_", "-")}"><h2>{html.escape(title)}</h2><p class="note">{html.escape(note)}</p>'
                    + "".join(card(c, i + 1) for i, c in enumerate(cards)) + "</section>")
    table = "".join(f'<tr><td><a href="#{g.replace("_", "-")}">{html.escape(t)}</a></td><td class="num">{n:,}</td><td class="num">{w:,}</td><td class="num">{d:,}</td></tr>'
                    for (g, _, _, _), (t, n, w, d) in zip(sections, summary))
    page = (Path(__file__).parent / "prompt_viewer.html").read_text(encoding="utf-8")
    page = page.replace("{{TABLE}}", table).replace("{{SECTIONS}}", "".join(body)).replace("{{FAULTS}}", "".join(faults)).replace("{{SMOKE}}", html.escape(smoke_dir.name))
    page = page.replace("{{REMOVED}}", f"{removed['emails']} email address{'es' if removed['emails'] != 1 else ''} in the shown text {'were' if removed['emails'] != 1 else 'was'} replaced." if removed["emails"] else "")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"{OUT / 'index.html'}: {len(page):,} characters, {sum(len(s[3]) for s in sections)} examples, {removed['emails']} emails replaced, smoke {smoke_dir.name}")


if __name__ == "__main__":
    main()
