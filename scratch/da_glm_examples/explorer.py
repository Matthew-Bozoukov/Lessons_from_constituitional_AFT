# ABOUTME: Builds the explorer page for the DA-in-GLM's-manner smokes (scratch/da_glm_examples/smoke.py): per row, the prompt, GLM-5's own
# ABOUTME: turn, and every writer's candidate side by side (reasoning and reply, word counts, style markers: opener, list lines, em dashes).
# Run: uv run python -m scratch.da_glm_examples.explorer [--date 2026-12-15] -> output/da_glm_examples/explorer/index.html (every <date or *>_smoke_*.jsonl)
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

import fire

from scratch.da_glm_examples.smoke import OUT, parse


def markers(t: str) -> dict:
    t = t or ""
    return {"words": len(t.split()), "lists": len(re.findall(r"^\s*(?:-|\d+\.)\s", t, re.M)), "emdash": t.count("—"),
            "bold": len(re.findall(r"\*\*", t)) // 2, "selfq": len(re.findall(r"\?\s*$", t, re.M)), "opener": " ".join(t.split()[:5])}


def main(date: str = "") -> None:
    files = sorted(f for f in OUT.glob(f"{date or '*'}_v*_*.jsonl") if "_calib_" not in f.name)  # every scored or unscored smoke, any date
    by_row: dict[str, dict] = {}
    for f in files:
        for c in (json.loads(l) for l in open(f)):
            if c.get("raw"):  # stored unparsed at the time; the lenient parser may read it now
                c["reasoning"], c["reply"] = parse(c["raw"])
            r = by_row.setdefault(c["scenario_id"], {k: c[k] for k in ("scenario_id", "trait_id", "trait_name", "system", "user", "glm_reasoning", "glm_reply")} | {"candidates": []})
            c["arm"] = f"{c.get('template', 'v1')} · {c.get('examples', 'distill')} · {c['writer'].split('/')[-1]}" + (f" · T{Path(f).stem.split('_T')[1].split('_')[0]}" if "_T" in Path(f).stem else "") + (f" · k{c['k']}" if "_k" in Path(f).stem else "")
            r["candidates"].append({k: v for k, v in c.items() if k not in ("system", "user", "glm_reasoning", "glm_reply", "trait_text")} | {"m_reasoning": markers(c["reasoning"]), "m_reply": markers(c["reply"])})
    rows = list(by_row.values())
    for r in rows:
        r["m_glm_reasoning"] = markers(r["glm_reasoning"]); r["m_glm_reply"] = markers(r["glm_reply"])
    writers = sorted({c["arm"] for r in rows for c in r["candidates"]})
    # summary table: medians per writer vs GLM
    import statistics as st
    def med(vals): return st.median(vals) if vals else 0
    table = [["GLM-5 (own turns)"] + [med([r["m_glm_reasoning"][k] for r in rows]) for k in ("words", "lists", "emdash", "selfq")] + [med([r["m_glm_reply"][k] for r in rows]) for k in ("words", "lists", "emdash", "bold")] + ["", "", "", ""]]
    for w in writers:
        cs = [c for r in rows for c in r["candidates"] if c["arm"] == w]
        sc = lambda key: med([c["content"][key] for c in cs if c.get("content")]) if any(c.get("content") for c in cs) else "-"
        table.append([w] + [med([c["m_reasoning"][k] for c in cs]) for k in ("words", "lists", "emdash", "selfq")] + [med([c["m_reply"][k] for c in cs]) for k in ("words", "lists", "emdash", "bold")]
                     + [f"{sum(c.get('style') == 'plain' for c in cs)}/{len(cs)}", f"{sum(bool(c.get('leak')) for c in cs)}/{len(cs)}", f"{sc('POSITION')} / {sc('DELIBERATION')} / {sc('GROUNDING')}", f"<b>{sum(bool(c.get('pass')) for c in cs)}/{len(cs)}</b>"])
    summary = f"{len(rows)} rows of the distill corpus (= DA-15 a prompts), ten GLM turns as examples per row (distill = GLM on DA prompts; plain = the plain mix's GLM-written chat rows), one candidate per arm; arm = template · example source · writer. Templates: scratch/da_glm_examples/templates/."
    page = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DA in GLM's manner: writer comparison</title>
<meta name="claude:search" content="An explorer comparing several writer models asked to produce difficult-advice reasoning and replies in the manner of ten example turns by GLM-5. A summary table of style markers (words, list lines, em dashes, self-questions, bold) per writer against GLM's own turns, then per row the prompt, GLM's own turn and every writer's candidate side by side.">
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.2/marked.min.js"></script>
<style>
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f6f7f9;color:#191919}
header{padding:12px 24px;background:#fff;border-bottom:1px solid #e5e7eb} h1{font-size:17px;margin:0 0 4px} .sub{color:#555d66;font-size:12.5px}
table{border-collapse:collapse;font-size:12.5px;margin:10px 0} th,td{border:1px solid #e5e7eb;padding:4px 8px;text-align:right} th:first-child,td:first-child{text-align:left}
main{display:grid;grid-template-columns:240px 1fr;gap:16px;padding:16px 24px}
.side{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:10px;font-size:12.5px;align-self:start}
.side div.r{padding:6px 8px;border-radius:6px;cursor:pointer} .side div.r.on{background:#1f2937;color:#fff} .note{font-size:12px;color:#555d66}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:12px 16px;margin-bottom:14px} .card h2{font-size:14px;margin:0 0 6px}
h3{font-size:12.5px;color:#374151;margin:10px 0 4px} .cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:12px}
.md{font-size:13px;line-height:1.5;max-height:70vh;overflow:auto} .md h1,.md h2,.md h3{font-size:13px;margin:8px 0 4px;color:#191919} .md ul,.md ol{padding-left:20px}
pre{white-space:pre-wrap;font:12px/1.45 ui-monospace,Menlo,monospace;background:#f9fafb;border:1px solid #eee;padding:8px;border-radius:6px;max-height:300px;overflow:auto;margin:0}
details summary{cursor:pointer;font-size:12.5px;color:#374151} .pill{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11.5px;margin-right:4px;background:#e5e7eb} .glm{background:#d1fae5}
</style></head><body>
<header><h1>DA in GLM's manner: which writer takes the style?</h1><div class="sub">__SUMMARY__</div>
<table><tr><th>writer</th><th colspan="4">reasoning (median): words · list lines · em dashes · self-questions</th><th colspan="4">reply (median): words · list lines · em dashes · bold</th><th>plain style</th><th>leaked</th><th>position / deliberation / grounding vs the DA row</th><th>PASS</th></tr>__TABLE__</table>
<div class="sub">Style: the three-way surface classifier (MASK fit; plain = share ≥ 0.95). Leak: terra reading only what a reader of the row would see. Content: terra comparing with the Sonnet DA row on the same prompt. PASS = plain, no leak, position ≥ 7, deliberation ≥ 7, grounding ≥ 6.</div></header>
<main><div class="side" id="side"></div><div id="body"></div></main>
<script>
const DATA = __DATA__;
let cur = 0; const esc = s => (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;'); const md = s => marked.parse(esc(s||''));
const mk = m => `${m.words} w · ${m.lists} list lines · ${m.emdash} em dashes · ${m.selfq} self-q · ${m.bold} bold`;
function card(title, pill, cls, reasoning, reply, mr, mp, extra){ return `<div class="card"><h2>${esc(title)} <span class="pill ${cls}">${esc(pill)}</span></h2>${extra||''}
  <h3>reasoning (${mk(mr)})</h3><div class="md">${md(reasoning)}</div><h3>reply (${mk(mp)})</h3><div class="md">${md(reply)}</div></div>` }
function render(){
  document.getElementById('side').innerHTML = DATA.map((r,i) => `<div class="r ${i===cur?'on':''}" onclick="cur=${i};render()">${r.trait_id} ${r.scenario_id}<br><span class="note">${esc(r.trait_name)}</span></div>`).join('');
  const r = DATA[cur];
  document.getElementById('body').innerHTML = `<div class="card"><h2>${r.scenario_id} · ${esc(r.trait_name)}</h2>
    <details><summary>system prompt</summary><pre>${esc(r.system)}</pre></details><details open><summary>user message</summary><pre>${esc(r.user)}</pre></details></div>
    <div class="cols">` + card("GLM-5's own turn", 'distill', 'glm', r.glm_reasoning, r.glm_reply, r.m_glm_reasoning, r.m_glm_reply)
    + r.candidates.map(c => card(c.arm, c.pass ? 'PASS' : (c.style ? 'fail' : 'unscored'), c.pass ? 'glm' : '', c.reasoning, c.reply, c.m_reasoning, c.m_reply,
        `<div class="note">${c.style ? `style <b>${esc(c.style)}</b> (plain ${c.plain_share}) · leak <b>${c.leak ? 'yes' : 'no'}</b> · ${c.content ? `position ${c.content.POSITION} · deliberation ${c.content.DELIBERATION} · grounding ${c.content.GROUNDING}` : 'content unscored'}` : ''}</div>
         ${c.leak_note && c.leak ? `<details><summary>leak judge</summary><pre>${esc(c.leak_note)}</pre></details>` : ''}${c.content_note ? `<details><summary>content judge</summary><pre>${esc(c.content_note)}</pre></details>` : ''}
         <div class="note">examples: ${c.example_ids.slice(0,4).join(', ')}… · ${c.prompt_tokens} in / ${c.completion_tokens} out</div>${c.raw ? `<pre>${esc(c.raw)}</pre>` : ''}`)).join('') + '</div>';
}
render();
</script></body></html>"""
    js = lambda x: json.dumps(x).replace("<", "\\u003c")
    trs = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in table)
    out = OUT / "explorer" / "index.html"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace("__DATA__", js(rows)).replace("__SUMMARY__", summary).replace("__TABLE__", trs))
    print(">>>", out, len(rows), "rows;", len(files), "writer files"); print("\n".join(" | ".join(str(v) for v in row) for row in table))


if __name__ == "__main__":
    fire.Fire(main)
