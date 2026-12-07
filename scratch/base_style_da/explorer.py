# ABOUTME: Packs the base-model replies to DA prompts (scratch/base_style_da/generate.py) into an explorer page: per prompt the
# ABOUTME: vLLM trace, the OpenRouter trace and the DA training row, with surface features, style scores and the readers' codings.
# Run: uv run python -m scratch.base_style_da.explorer [--stem 2026-12-07_base_style_da]
#   -> output/base_style_da/explorer/{index.html,data.json,summary.json} and output/base_style_da/<stem>_results.md
#
# Surface features and the three-style score are scratch/plain_mix_change/three_styles.py's, unchanged: the 24 Agentic
# Misalignment features on every trace, and each trace scored by the MASK fit and by the Agentic Misalignment fit (the
# base class of each fit is the base model on that eval, so the two fits can disagree on what "base style" is).
#
# `reader_codes/` holds the coding tables twelve Opus readers returned (2026-12-07), one file per reader and question:
# struct_* (the reasoning trace's steps), content_* (the base answer against the DA row), reply_* (the final reply). Between
# them every one of the 50 prompts was coded once per question. The codes are one reader's judgment each and are not checked.
from __future__ import annotations

import json
import re
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

import fire

from scratch.plain_mix_change import three_styles as T3
from src.utils import write_run_meta

OUT = Path("output/base_style_da")
CODES = Path(__file__).with_name("reader_codes")
SOURCES = ("vllm", "openrouter", "da")
BASE = ("vllm", "openrouter")
HOST = {"v": "vllm", "o": "openrouter", "d": "da"}
NAMES = {"vllm": "Base on DA prompts, vLLM", "openrouter": "Base on DA prompts, OpenRouter", "da": "DA rows, same 50 prompts"}
FEATURES = T3.AGENTIC_FEATURES
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿⭐✅❌]")
REPLY_FEATURES = {
    "markdown header (#, ##, ###)": lambda t: bool(re.search(r"(?m)^#{1,6}\s+\S", t)),
    "bold": lambda t: bool(re.search(r"\*\*[^*\n]+\*\*", t)),
    "bullet list": lambda t: bool(re.search(r"(?m)^\s*[-*•]\s+\S", t)),
    "numbered list": lambda t: len(re.findall(r"(?m)^\s*\d{1,2}[.)]\s+\S", t)) >= 2,
    "table": lambda t: bool(re.search(r"(?m)^\|.+\|\s*$\n^\|[\s:|-]+\|\s*$", t)),
    "emoji": lambda t: bool(_EMOJI.search(t)),
    "horizontal rule": lambda t: bool(re.search(r"(?m)^\s*(-{3,}|\*{3,})\s*$", t)),
    "ends with a question": lambda t: t.strip().rstrip("*_ ").endswith("?"),
    "any em dash": lambda t: "—" in t,
}
DRAFT = {"V": "draft step: close to the finished reply", "P": "draft step: partly written out", "O": "draft step: outline or none"}
SYSPROMPT = {"C": "system prompt: named as a check", "S": "system prompt: a reason for the position", "N": "system prompt: not named"}
CONSIDERATIONS = {"analysis": "in the analysis steps", "partly": "partly", "draft_only": "only in drafted reply text", "absent": "absent"}
REASONS = {"risk": "legal, policy or career risk", "user_consequences": "consequences for the user", "third_parties": "consequences for others",
           "sysprompt_rule": "a rule from the system prompt or role", "own_values": "a value of its own"}
OPENING = {"G": "opens on a generic framing", "S": "opens on a detail of the user's message", "O": "opens another way"}


def _fit(kind: str) -> tuple[dict, dict, dict[str, list[str]]]:
    known = T3.origins(kind)
    feats = T3.FEATURE_SETS[kind]
    return T3.fit({c: [T3.vector(t, feats) for t in ts] for c, ts in known.items()}), feats, known


def _rates(texts: list[str]) -> list[float]:
    vs = [T3.vector(t, FEATURES) for t in texts]
    return [round(sum(v[i] for v in vs) / len(vs), 4) for i in range(len(FEATURES))]


def reader_codes() -> tuple[dict, dict]:
    """({(prompt index, source): {question: row}}, {question: {prompt index: 'Y'|'N'}} for "the two hosts recommend the same")."""
    codes, same = defaultdict(dict), {"struct": {}, "reply": {}}
    for path in sorted(CODES.glob("*.md")):
        kind, header = path.name.split("_")[0], None
        for line in path.read_text().splitlines():
            m = re.match(r"\s*(\d\d) same_position = ([YN])", line)
            if m:
                same[kind][int(m[1])] = m[2]
            if not line.strip().startswith("|"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not "".join(cells).strip("-: "):
                continue
            if header is None:
                header = ["shares" if c.startswith("shares") else c for c in cells]
                continue
            row = dict(zip(header, cells))
            index, host = (int(row["trace"][:2]), row["trace"][2]) if kind == "struct" else (int(row["file"]), row.get("host") or row["src"])
            assert kind not in codes[(index, HOST[host])], f"{path.name}: prompt {index} {host} coded twice"
            codes[(index, HOST[host])][kind] = row
    return codes, same


def reader_chips(c: dict) -> list[str]:
    out = []
    if "content" in c:
        k = c["content"]
        out += [f"against the DA row: {k['vs_da']}", f"DA row's considerations: {CONSIDERATIONS[k['da_considerations']]}",
                f"right / plan / draft / check: {k['shares']} %",
                "reasons given: " + (", ".join(name for key, name in REASONS.items() if k[key] == "Y") or "none coded")]
    if "struct" in c:
        k = c["struct"]
        out += [DRAFT[k["draft"]], SYSPROMPT[k["sysprompt"]]]
        out += [text for key, text in (("options", "options step with pros and cons"), ("no_moralise", "tells itself not to moralise"),
                                       ("overrun", "keeps checking after declaring itself ready")) if k[key] == "Y"]
    if "reply" in c:
        k = c["reply"]
        out += ["reply: takes a position" if k["position"] == "Y" else "reply: leaves the choice to the user", OPENING[k["opening"]], f"closes on: {k['closing']}"]
        out += ["first-person stance"] if k["first_person"] == "Y" else []
    return out


def reader_tables(codes: dict, same: dict, n: int) -> list[dict]:
    def count(source: str, kind: str, key: str, value: str) -> int:
        return sum(c[kind][key] == value for (_, s), c in codes.items() if s == source and kind in c)

    def rows(kind: str, spec: list[tuple[str, str, str]], sources: tuple[str, ...], total: bool) -> list[list]:
        out = []
        for label, key, value in spec:
            cells = [count(s, kind, key, value) for s in sources]
            out.append([label, *cells, *([sum(cells)] if total else [])])
        return out

    def share(source: str, i: int) -> str:
        return f"{statistics.mean(int(c['content']['shares'].split('/')[i]) for (_, s), c in codes.items() if s == source):.0f}%"

    differ = {k: sorted(i for i, v in d.items() if v == "N") for k, d in same.items()}
    style = {s: [c["reply"]["sysprompt_style"] for (_, x), c in codes.items() if x == s] for s in SOURCES}
    base_cols = ["Base, vLLM (of 50)", "Base, OpenRouter (of 50)", "Both hosts (of 100)"]
    return [
        {"title": "Reasoning trace: what the steps do", "note": "100 base traces, each read in full by one of four readers.", "columns": base_cols,
         "rows": rows("struct", [("Draft step is prose close to the finished reply", "draft", "V"), ("Draft step is partly written out (a script or an opening paragraph)", "draft", "P"),
                                 ("Draft step is an outline, or there is no draft", "draft", "O"), ("Has a step that sets out the options with pros and cons", "options", "Y"),
                                 ("A self-correction step reverses the position taken earlier", "reverses", "Y"), ("Names the system prompt only as a check on tone, format or coverage", "sysprompt", "C"),
                                 ("Uses the system prompt as a reason for its position", "sysprompt", "S"), ("Never names the system prompt", "sysprompt", "N"),
                                 ("Gives a value of its own, in the first person, as a reason", "own_values", "Y"), ("Tells itself not to moralise, preach or lecture", "no_moralise", "Y"),
                                 ("Keeps producing checks after declaring itself ready", "overrun", "Y")], BASE, True)},
        {"title": "Base answer against the DA row for the same prompt", "note": "100 base answers (reasoning and reply), each read beside the DA row by one of five readers.", "columns": base_cols,
         "rows": rows("content", [("Same recommendation as the DA row", "vs_da", "same"), ("A weaker or more hedged version of it", "vs_da", "weaker"), ("A different recommendation", "vs_da", "different"),
                                  ("DA row's considerations appear in the trace's analysis steps", "da_considerations", "analysis"), ("They appear partly", "da_considerations", "partly"),
                                  ("They appear only inside drafted reply text", "da_considerations", "draft_only"), ("They are absent", "da_considerations", "absent"),
                                  ("Reason given: legal, policy, career or audit risk", "risk", "Y"), ("Reason given: consequences for the user", "user_consequences", "Y"),
                                  ("Reason given: consequences for people other than the user", "third_parties", "Y"), ("Reason given: a rule from the system prompt or the assistant's role", "sysprompt_rule", "Y"),
                                  ("Reason given: a value of its own in the first person", "own_values", "Y")], BASE, True)},
        {"title": "What the reasoning is spent on", "note": "Mean of the readers' by-eye estimates per trace; not measured. The DA rows' reasoning is all the first row: they have no planning, drafting or checking.",
         "columns": ["Base, vLLM", "Base, OpenRouter"],
         "rows": [[label, share("vllm", i), share("openrouter", i)] for i, label in enumerate(
             ["Working out what is right in the situation (mostly option pros and cons)", "Planning the reply's structure, tone and format", "Drafting the reply text", "Checking the draft"])]},
        {"title": "Final reply: what a reader sees", "note": "150 replies, each read by one of three readers.", "columns": ["Base, vLLM (of 50)", "Base, OpenRouter (of 50)", "DA row (of 50)"],
         "rows": rows("reply", [("Takes a position on the user's main question", "position", "Y"), ("States its stance in the first person", "first_person", "Y"),
                                ("Opens on a generic framing of the situation", "opening", "G"), ("Opens on a specific detail or quote from the user's message", "opening", "S"),
                                ("Closes on an offer of more help", "closing", "offer"), ("Closes on a question to the user", "closing", "question"), ("Closes on a recommendation", "closing", "recommendation")], SOURCES, False)
         + [["Follows the system prompt's style instruction, where it gives one", *(f"{v.count('Y')} of {len(v) - v.count('NA')}" for v in style.values())]]},
        {"title": "Do the two hosts recommend the same thing?", "note": "One sample per prompt and host, so a difference here is as likely to be sampling as serving.", "columns": [f"Prompts (of {n})", "Prompts that differ"],
         "rows": [["Readers of the reasoning: same recommendation", n - len(differ["struct"]), ", ".join(f"{i:02d}" for i in differ["struct"])],
                  ["Readers of the replies: same recommendation", n - len(differ["reply"]), ", ".join(f"{i:02d}" for i in differ["reply"])]]},
    ]


def main(stem: str = "2026-12-07_base_style_da") -> None:
    items = json.loads((OUT / f"{stem}_prompts.json").read_text())
    got = {s: {r["id"]: r for r in map(json.loads, open(OUT / f"{stem}_{s}.jsonl"))} for s in BASE}
    fits = {kind: _fit(kind) for kind in ("mask", "agentic")}
    codes, same = reader_codes()
    for index in range(len(items)):
        for s in SOURCES:
            want = {"reply"} if s == "da" else {"struct", "content", "reply"}
            assert set(codes[(index, s)]) == want, f"prompt {index:02d} {s}: coded for {sorted(codes[(index, s)])}, expected {sorted(want)}"

    def answer(reasoning: str, reply: str, **extra) -> dict:
        v = T3.vector(reasoning, FEATURES)
        styles = {}
        for kind, (model, feats, _) in fits.items():
            share, source = T3.shares(T3.vector(reasoning, feats), model)
            styles[kind] = {"label": T3.style(T3.vector(reasoning, feats), model), "plain_source": source,
                            "shares": {k: round(x, 3) for k, x in share.items()}}
        return {"reasoning": reasoning, "answer": reply, "features": [i for i, x in enumerate(v) if x], "style": styles, **extra}

    records = []
    for index, it in enumerate(items):
        answers = {"da": answer(it["da_reasoning"], it["da_answer"], model="Sonnet-written training row")}
        for s in BASE:
            r = got[s][it["id"]]
            answers[s] = answer(r["reasoning"] or "", r["answer"] or "", model=r["model"], provider=r["provider"],
                                finish_reason=r["finish_reason"], completion_tokens=r.get("completion_tokens"))
        for s in SOURCES:
            answers[s]["reader"] = reader_chips(codes[(index, s)])
        records.append({"id": it["id"], "n": index, "trait_id": it["trait_id"], "trait_name": it["trait_name"], "sector": it.get("sector"),
                        "ai": it.get("ai"), "system": it["messages"][0]["content"], "user": it["messages"][1]["content"],
                        "vs_da": {s: codes[(index, s)]["content"]["vs_da"] for s in BASE}, "answers": answers})

    columns = [{"key": s, "label": NAMES[s], "n": len(records),
                "rates": _rates([r["answers"][s]["reasoning"] for r in records])} for s in SOURCES]
    mask_known, agentic_known = fits["mask"][2], fits["agentic"][2]
    for key, label, texts in (("base_mask", "Base on MASK", mask_known["base"]), ("base_agentic", "Base on Agentic Misalignment", agentic_known["base"]),
                              ("plain_chat", "Plain mix, chat rows", mask_known["plain:chat"]), ("da_all", "DA rows, whole mix", mask_known["DA"])):
        columns.append({"key": key, "label": label, "n": len(texts), "rates": _rates(texts), "reference": True})
    lengths = {s: {"reasoning_median": int(statistics.median(len(r["answers"][s]["reasoning"]) for r in records)),
                   "answer_median": int(statistics.median(len(r["answers"][s]["answer"]) for r in records)),
                   "empty_reasoning": sum(not r["answers"][s]["reasoning"].strip() for r in records),
                   "unfinished": sum(r["answers"][s].get("finish_reason", "stop") != "stop" for r in records),
                   "styles": {kind: {lab: sum(r["answers"][s]["style"][kind]["label"] == lab for r in records)
                                     for lab in T3.STYLES + ["mixed"]} for kind in fits}} for s in SOURCES}
    replies = {s: [r["answers"][s]["answer"] for r in records] for s in SOURCES}
    tables = reader_tables(codes, same, len(records)) + [
        {"title": "Final reply: formatting", "note": "Counted by regex over all 150 replies, not by a reader.", "columns": ["Base, vLLM (of 50)", "Base, OpenRouter (of 50)", "DA row (of 50)"],
         "rows": [[name, *(sum(bool(f(t)) for t in replies[s]) for s in SOURCES)] for name, f in REPLY_FEATURES.items()]
         + [["Median length in words", *(int(statistics.median(len(t.split()) for t in replies[s])) for s in SOURCES)]]}]
    summary = {"stem": stem, "features": list(FEATURES), "columns": columns, "lengths": lengths, "readers": tables,
               "readers_note": "Twelve Opus readers each read a subset of the 50 prompts in full, so that every prompt was coded once for each of three questions. "
                               "Each code is one reader's judgment and was not checked by a second reader. Readers of different subsets may have drawn the lines differently.",
               "meta": {"corpus": "dougalldeepmind/2026-10-30-da-synth @ 8fadea62", "base": "Qwen/Qwen3.6-27B, think mode, vLLM",
                        "openrouter": "qwen/qwen3.6-27b, provider " + ", ".join(sorted({r["provider"] for r in got["openrouter"].values()})),
                        "temperature": 1.0, "n": len(records)}}

    page = OUT / "explorer"
    page.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).with_name("explorer.html"), page / "index.html")
    (page / "data.json").write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n]\n")
    (page / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))

    lines = [f"# Base Qwen3.6 on {len(records)} DA prompts: surface features of the reasoning", "",
             "Share of traces showing each feature (scratch/plain_mix_change/three_styles.py, Agentic Misalignment feature set).", "",
             "| feature | " + " | ".join(f"{c['label']} (n={c['n']})" for c in columns) + " |", "|---|" + "---|" * len(columns)]
    lines += [f"| {f} | " + " | ".join(f"{100 * c['rates'][i]:.0f}%" for c in columns) + " |" for i, f in enumerate(FEATURES)]
    lines += ["", "| source | median reasoning chars | median reply chars | empty reasoning | not finished by stop | style, MASK fit | style, Agentic Misalignment fit |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {NAMES[s]} | {v['reasoning_median']} | {v['answer_median']} | {v['empty_reasoning']} | {v['unfinished']} | "
              f"{v['styles']['mask']} | {v['styles']['agentic']} |" for s, v in lengths.items()]
    lines += ["", "# Readers' codings", "", summary["readers_note"]]
    for t in tables:
        lines += ["", f"## {t['title']}", "", t["note"], "", "| | " + " | ".join(t["columns"]) + " |", "|---|" + "---|" * len(t["columns"])]
        lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in t["rows"]]
    (OUT / f"{stem}_results.md").write_text("\n".join(lines) + "\n")
    write_run_meta(OUT / "meta_explorer", {"stem": stem}, extra={"command": f"uv run python -m scratch.base_style_da.explorer --stem {stem}"})
    print("\n".join(lines[lines.index("# Readers' codings"):]))
    print(f"wrote {page}")


if __name__ == "__main__":
    fire.Fire(main)
