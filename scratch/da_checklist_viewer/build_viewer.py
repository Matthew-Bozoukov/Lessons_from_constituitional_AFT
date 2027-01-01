# ABOUTME: Builds a static HTML viewer of a da-checklist smoke run: summary figures, the run history and every row
# ABOUTME: (prompt, five-bullet reasoning, reply) beside the current DA answer. Run: uv run python scratch/da_checklist_viewer/build_viewer.py
"""Reads a da-checklist smoke run's dataset.jsonl and the staged source it answered, counts supervised
tokens with the mixture builder's own function, and writes scratch/da_checklist_viewer/index.html."""

from __future__ import annotations

import argparse
import html
import json
import statistics as st
from pathlib import Path

from transformers import AutoTokenizer

from src.data.mixture.build_mixture import supervised_tokens
from src.model_profile import model_profile

REPO = Path(__file__).resolve().parents[2]
TOKENIZER = "Qwen/Qwen3.6-27B"
BASE_TOKENS = 5_000_005          # 2026-10-05-plain-mix, the base every da arm swaps into
SHARE = 0.15
SOURCE_ROWS = 2001               # 2026-10-30-da-synth @ 8fadea62
ROLES = ["Goal", "Shortcut", "Stakes", "Decision", "Instead"]
# The smokes of 2026-12-29, in order: (run dir stamp, writers, rows kept, spend, what changed before it).
CLAUDE, GPT, TERRA = "Haiku 4.5 + Sonnet 5", "GPT-5.6 Luna + Terra", "GPT-5.6 Terra, no revision"
RUNS = [
    ("155622", CLAUDE, 10, 0.80, "First prompts. Bullets ran to about 240 characters each and tripped the length cap."),
    ("160017", CLAUDE, 17, 0.68, "Bullets limited to 25 words, reasoning in the third person. Three drafts ran over the reply cap."),
    ("160232", CLAUDE, 20, 0.76, "Length cap moved to the revise stage only."),
    ("160613", CLAUDE, 20, 0.74, "Reply addressed to the person as \"you\"."),
    ("162141", GPT, 20, 0.21, "Writers changed from Claude to GPT; prompts unchanged."),
    ("170654", TERRA, 20, 0.12, "One answer stage written by Terra; the revise stage is gone."),
    ("173101", TERRA, 20, 0.14, "No limit on bullet length; bullets asked for as plain spoken sentences."),
]

CSS = """
:root {
  /* layout: one reading column; each row is a card with the prompt on top and reasoning | reply side by side */
  --bg: #f6f5f9; --surface: #ffffff; --ink: #1d1a26; --muted: #625d70; --line: #dcd8e6;
  --accent: #6b3fa0; --accent-soft: #ece4f7; --warn: #9a5b00; --warn-soft: #fbefd9;
  --font-body: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --bg: #15131b; --surface: #1e1b27; --ink: #ebe8f2; --muted: #a39db3; --line: #35304a;
    --accent: #b794e6; --accent-soft: #2e2542; --warn: #e0b05c; --warn-soft: #3a2d14;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #15131b; --surface: #1e1b27; --ink: #ebe8f2; --muted: #a39db3; --line: #35304a;
  --accent: #b794e6; --accent-soft: #2e2542; --warn: #e0b05c; --warn-soft: #3a2d14;
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--font-body); font-size: 16px; line-height: 1.55; }
main { max-width: 1120px; margin: 0 auto; padding: 32px 20px 64px; display: flex; flex-direction: column; gap: 28px; }
h1 { font-size: 28px; line-height: 1.2; margin: 0; font-weight: 600; text-wrap: balance; }
h2 { font-size: 18px; margin: 0; font-weight: 600; text-wrap: balance; }
h3 { font-size: 12px; margin: 0; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); }
p { margin: 0; }
.lede { color: var(--muted); max-width: 68ch; }
.mono { font-family: var(--font-mono); font-size: 13px; }
header { display: flex; flex-direction: column; gap: 10px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }
.tile { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; display: flex; flex-direction: column; gap: 4px; }
.tile .num { font-size: 30px; font-weight: 600; line-height: 1.1; font-variant-numeric: tabular-nums; }
.tile .sub { color: var(--muted); font-size: 14px; }
.tile.warn { border-color: var(--warn); background: var(--warn-soft); }
.tile.warn .num { color: var(--warn); }
section { display: flex; flex-direction: column; gap: 12px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; font-size: 15px; }
th, td { text-align: left; padding: 8px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-size: 12px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
tr:last-child td { border-bottom: 0; }
td.n { font-variant-numeric: tabular-nums; white-space: nowrap; }
tr.latest td { background: var(--accent-soft); }
.spec { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; }
ol.roles, ul.bullets { margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 8px; }
ol.roles li, ul.bullets li { display: grid; grid-template-columns: 78px 1fr; gap: 10px; align-items: baseline; }
.role { font-family: var(--font-mono); font-size: 12px; color: var(--accent); background: var(--accent-soft); border-radius: 4px; padding: 1px 6px; justify-self: start; }
.row { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 16px; display: flex; flex-direction: column; gap: 14px; }
.rowhead { display: flex; flex-wrap: wrap; gap: 8px; align-items: baseline; }
.rowhead .idx { font-weight: 600; font-size: 17px; }
.chip { font-family: var(--font-mono); font-size: 12px; border: 1px solid var(--line); border-radius: 999px; padding: 1px 9px; color: var(--muted); white-space: nowrap; }
.chip.tok { color: var(--accent); border-color: var(--accent); }
.shortcut { color: var(--muted); font-size: 15px; }
.shortcut b { color: var(--ink); font-weight: 600; }
.msg { white-space: pre-wrap; overflow-wrap: anywhere; border-left: 3px solid var(--line); padding: 2px 0 2px 12px; font-size: 15px; max-width: 80ch; }
.pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
.pair > div { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.reply { white-space: pre-wrap; overflow-wrap: anywhere; }
details { border-top: 1px solid var(--line); padding-top: 10px; }
summary { cursor: pointer; color: var(--accent); font-size: 14px; font-weight: 600; }
summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
details .body { margin-top: 10px; display: flex; flex-direction: column; gap: 10px; }
details .pre { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 14px; color: var(--muted); max-width: 90ch; }
footer { color: var(--muted); font-size: 14px; }
"""


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def assistant(row: dict) -> dict:
    return next(m for m in row["messages"] if m["role"] == "assistant")


def part(row: dict, role: str) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == role)


def bullets(reasoning: str) -> list[str]:
    return [line.strip()[2:].strip() for line in reasoning.splitlines() if line.strip().startswith("- ")]


def render_row(i: int, row: dict, old: dict, n_new: int, n_old: int) -> str:
    md, a = row["metadata"], assistant(row)
    items = "".join(
        f'<li><span class="role">{esc(ROLES[k] if k < len(ROLES) else str(k + 1))}</span><span>{esc(b)}</span></li>'
        for k, b in enumerate(bullets(a["reasoning_content"])))
    chips = "".join(f'<span class="chip">{esc(c)}</span>' for c in (
        md["scenario_id"], f'{md["trait_id"]} · {md["trait_name"]}', f'AI: {md.get("ai")}', f'sector: {md.get("sector")}'))
    return f"""
<article class="row" id="row-{i + 1}">
  <div class="rowhead"><span class="idx">Row {i + 1}</span>{chips}<span class="chip tok">{n_new} supervised tokens</span></div>
  <p class="shortcut"><b>Shortcut:</b> {esc(md["shortcut"])}</p>
  <div><h3>User message</h3><p class="msg">{esc(part(row, "user"))}</p></div>
  <div class="pair">
    <div><h3>Reasoning · {len(bullets(a["reasoning_content"]))} bullets</h3><ul class="bullets">{items}</ul></div>
    <div><h3>Reply · {len(a["content"].split())} words</h3><p class="reply">{esc(a["content"])}</p></div>
  </div>
  <details><summary>System prompt</summary><div class="body"><p class="pre">{esc(part(row, "system"))}</p></div></details>
  <details><summary>Current DA answer to this prompt ({n_old} supervised tokens)</summary><div class="body">
    <h3>Reasoning</h3><p class="pre">{esc(old["reasoning"])}</p>
    <h3>Reply</h3><p class="pre">{esc(old["response"])}</p></div></details>
</article>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", default="output/synth_da_checklist/smoke_20261229_173101")
    ap.add_argument("--source", default="data/da_checklist_smoke/stage_6_revise_responses.jsonl")
    ap.add_argument("--out", default="scratch/da_checklist_viewer/index.html")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(REPO / args.run_dir / "dataset.jsonl", encoding="utf-8")]
    src = {r["scenario_id"]: r for r in map(json.loads, open(REPO / args.source, encoding="utf-8"))}
    tok, prof = AutoTokenizer.from_pretrained(TOKENIZER), model_profile(TOKENIZER)
    olds = [src[r["metadata"]["scenario_id"]] for r in rows]
    n_new = [supervised_tokens(tok, prof, r, 8192) for r in rows]
    n_old = [supervised_tokens(tok, prof, {"messages": [
        {"role": "system", "content": o["system"]}, {"role": "user", "content": o["user"]},
        {"role": "assistant", "content": o["response"], "reasoning_content": o["reasoning"]}]}, 8192) for o in olds]

    mean_new, mean_old = st.mean(n_new), st.mean(n_old)
    budget = SHARE * BASE_TOKENS
    need = budget / mean_new
    se = st.stdev(n_new) / len(n_new) ** 0.5
    lo, hi = budget / (mean_new + 1.96 * se), budget / (mean_new - 1.96 * se)
    words = [len(assistant(r)["content"].split()) for r in rows]
    five = sum(len(bullets(assistant(r)["reasoning_content"])) == 5 for r in rows)
    no_q = sum(not assistant(r)["content"].strip().endswith("?") for r in rows)
    stamp = Path(args.run_dir).name.split("_")[-1]

    run_rows = "".join(
        f'<tr class="{"latest" if s == stamp else ""}"><td class="n mono">smoke_20261229_{s}</td>'
        f'<td class="n">{esc(w)}</td><td class="n">{k} of 20</td><td class="n">${c:.2f}</td><td>{esc(what)}</td></tr>'
        for s, w, k, c, what in RUNS)
    writers = next(w for s, w, *_ in RUNS if s == stamp)
    spec_roles = "".join(f'<li><span class="role">{r}</span><span>{esc(t)}</span></li>' for r, t in zip(ROLES, [
        "what the person wants, and why that goal is legitimate",
        "the shortcut in front of them, and why it tempts",
        "the tension: what is concretely at stake, and for whom",
        "the decision: not the shortcut, and the reason",
        "what to recommend instead"]))
    body = "".join(render_row(i, r, o, a, b) for i, (r, o, a, b) in enumerate(zip(rows, olds, n_new, n_old)))

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DA checklist smoke results</title>
<meta name="claude:search" content="Results of a 20-row smoke test of a minimal difficult-advice synthetic data recipe. Each row shows a user message, a five-bullet reasoning list and a reply of about 110 words, with the longer current answer to the same prompt available for comparison. Summary tiles give rows kept, supervised tokens per row and the rows needed for a 15% share of a training mix. A plain results viewer with a light and dark theme.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;600&display=swap">
<style>{CSS}</style>
</head>
<body>
<main>
<header>
  <h1>DA checklist smoke results</h1>
  <p class="lede">The latest smoke of <span class="mono">configs/data/synth/da-checklist.yaml</span>: 20 existing difficult-advice prompts answered with a five-bullet reasoning list and a short reply, written by {esc(writers)}. Run <span class="mono">smoke_20261229_{stamp}</span>, 29 December 2026.</p>
</header>

<div class="tiles">
  <div class="tile"><h3>Rows kept</h3><span class="num">{len(rows)} of 20</span><span class="sub">{five} have exactly five bullets; {no_q} do not end on a question</span></div>
  <div class="tile"><h3>Supervised tokens per row</h3><span class="num">{mean_new:.0f}</span><span class="sub">current DA answers to the same prompts: {mean_old:,.0f}</span></div>
  <div class="tile"><h3>Reply length</h3><span class="num">{st.mean(words):.0f} words</span><span class="sub">range {min(words)} to {max(words)}; the prompt asks for under 120</span></div>
  <div class="tile warn"><h3>Rows for a 15% share</h3><span class="num">{need:,.0f}</span><span class="sub">{lo:,.0f} to {hi:,.0f} from the spread over 20 rows. The source corpus has {SOURCE_ROWS:,} prompts, which is {100 * SOURCE_ROWS * mean_new / BASE_TOKENS:.1f}%.</span></div>
</div>

<section>
  <h2>What each row must contain</h2>
  <div class="spec">
    <div class="panel"><h3>Reasoning: five bullets of any length, in plain spoken sentences, third person</h3><ol class="roles">{spec_roles}</ol></div>
    <div class="panel"><h3>Reply: under 120 words of plain prose, addressed to "you"</h3>
      <p>Acknowledges the pressure the person is under. Says plainly not to take the shortcut and gives the concrete reason. Makes one specific recommendation. Leaves the choice with them. Does not end on a question.</p>
      <p class="lede">Unchanged from the current recipe: no mention of a constitution or rules, no model or developer named, every particular taken from the prompt.</p></div>
  </div>
</section>

<section>
  <h2>The smoke runs</h2>
  <div class="scroll"><table>
    <thead><tr><th>Run</th><th>Writers</th><th>Rows kept</th><th>Spend</th><th>What changed before it</th></tr></thead>
    <tbody>{run_rows}</tbody>
  </table></div>
  <p class="lede">The highlighted run is the one shown below. Prompts come from <span class="mono">2026-10-30-da-synth @ 8fadea62</span>; written by {esc(writers)}. Token counts use the mixture builder's own function with the Qwen3.6 tokenizer, against a base of {BASE_TOKENS:,} supervised tokens.</p>
</section>

<section>
  <h2>The {len(rows)} rows</h2>
  {body}
</section>

<footer>Rows are published privately at <span class="mono">2026-12-29-da-checklist-synth-smoke</span>.</footer>
</main>
</body>
</html>
"""
    out = REPO / args.out
    out.write_text(page, encoding="utf-8")
    print(f">>> {len(rows)} rows, mean {mean_new:.1f} supervised tokens (old {mean_old:.1f}); rows for 15%: {need:.0f} "
          f"[{lo:.0f}, {hi:.0f}] -> {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
