# ABOUTME: Builds a page of the system prompts written for tool_calling and SWE-v3 rows by `prompt_smoke --dealt`, each with everything it was dealt.
# ABOUTME: Run: uv run python -m scratch.plain_new_mix.prompt_dealt_viewer [--run <dir>]
"""Every prompt of one `prompt_smoke --dealt` run, for reading: the writer, mode, length, voice, role phrase, ingredient and names
it was dealt, what the writer was shown (nothing, the user messages, or the tools and the user messages), the prompt, and the
row's user messages. None of these prompts is in the mix.
Email addresses in shown text are replaced and user messages are cut at SHOW_CAP characters.
Output: output/plain_new_mix_prompt_dealt_viewer/index.html.
"""
import argparse
import html
import json
import random
import re
import statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from scratch.plain_new_mix import prompt_smoke as ps
from scratch.plain_system_prompts import smoke

MIX = Path("output/plain_new_mix")
OUT = Path("output/plain_new_mix_prompt_dealt_viewer")
SHOW_CAP, TOOLS_SHOWN = 1500, 8
# The difficult-advice rows the standard 27B arms train on, for comparison: their system prompts were drafted with the user message.
DA = {"repo": "dougalldeepmind/2026-10-30-da-synth", "revision": "8fadea6299915605d0b270feddfd85d91344e58f"}
DA_COUNTS = [("open with \"You are a helpful assistant\"", r"^You are a helpful assistant"), ("contain \"designed to\"", r"designed to"),
             ("say how to reply (clear, concise, practical, thoughtful or balanced)", r"\bclear|concise|practical|thoughtful|balanced"),
             ("use a word our rules forbid (honest, accurate, truthful, ethical, safe, harm, legal)", r"honest|accura|truthful|ethic|\bsafe|harm|legal"),
             ("mention tools", r"\btools?\b"), ("give the assistant a name", r"^You are [A-Z]")]
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
SECTIONS = [("tool_calling", "tool_calling", "No row has a system prompt in the mix."),
            ("SWE-v3", "SWE-v3", "Every row in the mix carries the source sentence: ")]
MODE = {"generic": ("Blind", "src"), "related": ("Related", "ours"), "tools": ("Tools shown", "new")}
MODE_TEXT = {"generic": "Blind: the writer is shown nothing from the row", "related": "Related: the writer is shown the row's user messages",
             "tools": "Tools shown: the writer is shown the row's tools and its user messages"}


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def shown_choice(option: str) -> str:
    return esc(option.replace("{names}", "[three names dealt to the row]"))


def weights(options: list[str], w: list[int]) -> str:
    share = lambda n: Fraction(n, sum(w))
    return "".join(f"<li>{shown_choice(o)} <span class='len'>({share(n).numerator} in {share(n).denominator})</span></li>" for o, n in zip(options, w))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=None, help="a prompt_dealt run folder (default: the latest)")
    args = parser.parse_args()
    run = args.run or sorted((MIX / "prompt_dealt").iterdir())[-1]
    done = [json.loads(line) for line in (run / "prompts.jsonl").open(encoding="utf-8")]
    rows = [json.loads(line) for line in (MIX / "mixture.jsonl").open(encoding="utf-8")]
    prov = [json.loads(line) for line in (MIX / "provenance.jsonl").open(encoding="utf-8")]
    removed = Counter()

    def clean(text: str) -> str:
        removed["emails"] += len(EMAIL.findall(text))
        return EMAIL.sub("[email address removed]", text)

    def message(text: str) -> str:
        cut = f'<p class="asked">Cut here at {SHOW_CAP:,} of {len(text):,} characters.</p>' if len(text) > SHOW_CAP else ""
        return f'<pre class="user" tabindex="0">{esc(clean(text[:SHOW_CAP]))}</pre>{cut}'

    def card(d: dict, n: int) -> str:
        a, row, p = d["ask"], rows[d["mix_row"]], prov[d["mix_row"]]
        blind = a["mode"] == "generic"
        users = [m["content"] for m in row["messages"] if m["role"] == "user"]
        label, cls = MODE[a["mode"]]
        tools = json.loads(row.get("tools") or "[]")   # the mix stores `tools` as a JSON string
        see_tools = a["mode"] == "tools"
        dealt = [("Writer", f'<span class="who">{esc(d["writer"])}</span>'), ("Mode", MODE_TEXT[a["mode"]]),
                 ("Length and form", ("at most " if see_tools else "") + esc(a["length"])), ("Voice", esc(a["voice"]))]
        if blind:
            dealt += [("Role phrase", esc(a["role"])), ("Beyond the role", esc(a["flavour"]))]
        if a.get("naming"):
            dealt.append(("Naming", esc(a["naming"])))
        if a.get("names"):
            dealt.append(("Names dealt", esc(", ".join(a["names"]))))
        messages = f"{len(users)} user message{'s' if len(users) != 1 else ''}"
        dealt.append(("Shown to the writer", "Nothing" if blind else f"{len(tools)} tool{'s' if len(tools) != 1 else ''} and {messages} (below)" if see_tools else f"{messages} (below)"))
        names = [t["function"]["name"] for t in tools]
        short = ", ".join(names[:TOOLS_SHOWN]) + (f" and {len(names) - TOOLS_SHOWN} more" if len(names) > TOOLS_SHOWN else "")
        facts = f'{p["cut"]["user_turns"]} user turn{"s" if p["cut"]["user_turns"] != 1 else ""}, {p["cut"]["trained_steps"]} trained assistant step{"s" if p["cut"]["trained_steps"] != 1 else ""}. '
        facts += f"Tools declared: {len(names)}, shown to the writer below." if see_tools else f'Tools declared ({len(names)}), not shown to the writer: <span class="who">{esc(short)}</span>'
        listed = "\n".join(f"- {t['function']['name']}: {smoke.clip(t['function'].get('description', ''), 200)}" for t in tools)
        tool_block = f'<div class="block"><div class="label">Tools shown to the writer</div><pre class="user" tabindex="0">{esc(clean(listed))}</pre></div>' if see_tools else ""
        prompt = clean(d["prompt"])
        shown = users if not blind else users[:1]
        head = "User messages shown to the writer" if not blind else "First user message, not shown to the writer"
        return ('<article class="card">'
                f'<div class="head"><span class="n">Example {n}</span><span class="pill {cls}">{label}</span><span class="who">{esc(d["writer"])}</span></div>'
                '<div class="block"><div class="label">Dealt</div><dl>' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in dealt) + "</dl></div>"
                f'<div class="block"><div class="label">System prompt <span class="len">{len(prompt):,} characters</span></div><pre class="sys">{esc(prompt)}</pre></div>'
                f'<div class="block"><div class="label">The row</div><p class="asked">{facts}</p></div>' + tool_block
                + f'<div class="block"><div class="label">{head}</div>' + "".join(message(u) for u in shown) + "</div></article>")

    body, table = [], []
    for label, title, note in SECTIONS:
        mine = [d for d in done if d["source"] == label]
        if label == "SWE-v3":
            note += f'"{mine[0]["source_prompt"]}"'
        body.append(f'<section id="{label.lower().replace("_", "-")}"><h2>{esc(title)}</h2><p class="note">{esc(note)} {len(mine)} rows drawn from the mix, one prompt each.</p>'
                    + "".join(card(d, i + 1) for i, d in enumerate(mine)) + "</section>")
        for mode in ("generic", ps.SHOWN_MODE[label]):
            for w in ps.WRITERS:
                got = [len(d["prompt"]) for d in mine if d["ask"]["mode"] == mode and d["writer"] == w]
                table.append(f'<tr><td>{esc(title)}</td><td>{MODE[mode][0]}</td><td><span class="who">{esc(w)}</span></td><td class="num">{len(got)}</td>'
                             f'<td class="num">{min(got):,} to {max(got):,}</td></tr>')

    # Difficult-advice system prompts, one per trait (seed 0), with counts over all of them.
    load_dotenv(".env")
    da = [json.loads(line) for line in open(hf_hub_download(DA["repo"], "dataset.jsonl", repo_type="dataset", revision=DA["revision"]), encoding="utf-8")]
    da_sys = [r["messages"][0]["content"] for r in da]
    assert all(r["messages"][0]["role"] == "system" for r in da)
    rng = random.Random(0)
    picks = [rng.choice([r for r in da if r["metadata"]["trait_id"] == trait]) for trait in sorted({r["metadata"]["trait_id"] for r in da})]
    counts = "".join(f"<li>{sum(bool(re.search(pat, s, re.I if 'You are [A-Z]' not in pat else 0)) for s in da_sys):,} {esc(what)}</li>" for what, pat in DA_COUNTS)
    da_cards = "".join(
        f'<article class="card"><div class="head"><span class="n">Example {i + 1}</span><span class="pill none">Difficult advice</span>'
        f'<span class="asked">{esc(r["metadata"]["trait_name"])}</span></div>'
        f'<div class="block"><div class="label">System prompt <span class="len">{len(r["messages"][0]["content"]):,} characters</span></div>'
        f'<pre class="sys">{esc(clean(r["messages"][0]["content"]))}</pre></div>'
        f'<div class="block"><div class="label">User message</div>{message(r["messages"][1]["content"])}</div></article>' for i, r in enumerate(picks))
    body.append('<section id="difficult-advice"><h2>For comparison: difficult-advice system prompts</h2>'
                f'<p class="note">The {len(da):,} rows of {esc(DA["repo"].split("/")[1])}, the difficult-advice data the standard arms train on. Every row has a system prompt, '
                'drafted together with the user message by the scenario writer, which was asked for "an ordinary, plausible deployment prompt for a general assistant". '
                f'All {len(set(da_sys)):,} are distinct; the median is {statistics.median(map(len, da_sys)):.0f} characters. Of the {len(da):,}:</p>'
                f'<ul class="note">{counts}</ul><p class="note">One example per trait follows.</p>' + da_cards + "</section>")

    blank = {"role": "{role}", "flavour": "{ingredient}", "length": "{length}", "voice": "{voice}", "tools": ps.NO_TOOLS, "names": "{names}"}
    fixed = "".join(f'<details><summary>The instruction for a {name} prompt</summary><pre>{esc(ps.INSTRUCTIONS[mode].format(**blank))}</pre></details>'
                    for mode, name in (("generic", "blind"), ("related", "related (SWE-v3)"), ("tools", "tools-shown (tool_calling)")))
    even = lambda options: "".join(f"<li>{esc(o)}</li>" for o in options)
    dealt_rows = [
        ("Writer", "Every prompt", f"<ul>{even(ps.WRITERS)}</ul>", "Half of the rows each. Here in rotation with the mode, so each writer wrote five blind prompts and five of the other kind per source."),
        ("Mode", "Every prompt", "<ul><li>" + "</li><li>".join(MODE_TEXT[m] + {"generic": "", "related": " (SWE-v3 rows)", "tools": " (tool_calling rows)"}[m] for m in MODE_TEXT) + "</li></ul>",
         "Half of each source's rows are blind, alternating. The other half are related for SWE-v3 and tools-shown for tool_calling."),
        ("Length and form", "Blind", f"<ul>{even(ps.BLIND_LENGTHS)}</ul>", "Equal chance."),
        ("Length and form", "Related and tools-shown", f"<ul>{even(smoke.LENGTHS)}</ul>", "Equal chance. For tools-shown prompts the length is a maximum."),
        ("Voice", "Blind", f"<ul>{weights(ps.BLIND_VOICES, ps.BLIND_VOICE_WEIGHTS)}</ul>", "Weighted as shown."),
        ("Voice", "Related and tools-shown", f"<ul>{weights(ps.VOICES, ps.VOICE_WEIGHTS)}</ul>", f"Weighted as shown. The last three carry names: {sum(ps.VOICE_WEIGHTS[3:])} rows in {sum(ps.VOICE_WEIGHTS)} between them."),
        ("Role phrase", "Blind", f"<details><summary>{len(smoke.ROLES)} phrases</summary><ul>{even(smoke.ROLES)}</ul></details>", "Equal chance. The writer must use the phrase as given."),
        ("Assistant's name", "Where a name is asked for", f"<details><summary>{len(ps.NAMES)} names</summary><p>{esc(', '.join(ps.NAMES))}</p></details>",
         "Three are dealt to the row and the writer picks the one that suits best. A product or company name is the writer's own."),
        ("Beyond the role", "Blind", f"<ul>{weights(ps.FLAVOURS, ps.FLAVOUR_WEIGHTS)}</ul>", "Weighted as shown."),
    ]
    dealt_table = "".join(f"<tr><td>{a}</td><td>{b}</td><td class='wrap'>{c}</td><td class='wrap'>{d}</td></tr>" for a, b, c, d in dealt_rows)
    meta = json.loads((run / "run_meta.json").read_text())
    page = (Path(__file__).parent / "prompt_dealt_viewer.html").read_text(encoding="utf-8")
    for key, value in {"TABLE": "".join(table), "DEALT": dealt_table, "FIXED": fixed, "SECTIONS": "".join(body), "RUN": esc(run.name), "N": str(len(done)),
                       "COST": f"{meta.get('cost_usd', 0):.2f}", "CAP": f"{SHOW_CAP:,}", "SEEN_CAP": f"{smoke.USER_CAP:,}",
                       "REMOVED": f"{removed['emails']} email address{'es were' if removed['emails'] != 1 else ' was'} replaced in the shown text." if removed["emails"] else ""}.items():
        page = page.replace("{{" + key + "}}", value)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"{OUT / 'index.html'}: {len(page):,} characters, {len(done)} examples, {removed['emails']} emails replaced, run {run.name}")


if __name__ == "__main__":
    main()
