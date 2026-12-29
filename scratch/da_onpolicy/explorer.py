# ABOUTME: Builds the explorer page for an on-policy DA smoke (scratch/da_onpolicy/smoke.py): every candidate per row and writer, with the
# ABOUTME: shaped system prompt, the reasoning and reply, lint hits, the terra leak verdict, quality scores, style label and opener.
# Run: uv run python -m scratch.da_onpolicy.explorer [--date 2026-12-12] -> output/da_onpolicy/explorer/index.html
from __future__ import annotations

import datetime
import json
from pathlib import Path

import fire

from scratch.da_onpolicy.smoke import BLOCK, CORPUS, CORPUS_REV, OUT, WRITERS, pick_rows, principles


def main(date: str = "", n: int = 20, seed: int = 0) -> None:
    date = date or datetime.date.today().isoformat()
    cands = [json.loads(l) for l in open(OUT / f"{date}_smoke.jsonl")]
    rows = pick_rows(n, seed); P = principles(); block = BLOCK.read_text()
    items = []
    for r in rows:
        m = r["metadata"]; sysm = next(x["content"] for x in r["messages"] if x["role"] == "system"); usr = next(x["content"] for x in r["messages"] if x["role"] == "user")
        items.append({"scenario_id": m["scenario_id"], "trait_id": m["trait_id"], "trait_name": m["trait_name"], "system": sysm, "user": usr,
                      "shaping": block.replace("{principle}", P[m["trait_id"]]).rstrip(),
                      "candidates": [c for c in cands if c["scenario_id"] == m["scenario_id"]]})
    summary = (OUT / f"{date}_smoke.md").read_text().split("\n## ")[0]
    page = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>On-policy DA smoke explorer</title>
<meta name="claude:search" content="An explorer for a smoke test of on-policy difficult-advice data generation. Pick a scenario and a writer model to read every candidate's reasoning trace and reply beside the shaped system prompt, with the lint hits, the leak judge's verdict, the quality scores, the style label and the opener. Filters for leaked and kept candidates.">
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.2/marked.min.js"></script>
<style>
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f6f7f9;color:#191919}
header{padding:12px 24px;background:#fff;border-bottom:1px solid #e5e7eb} h1{font-size:17px;margin:0 0 4px} .sub{color:#555d66;font-size:12.5px}
.bar{display:flex;gap:10px;align-items:center;padding:10px 24px;background:#fff;border-bottom:1px solid #e5e7eb;flex-wrap:wrap;font-size:13px}
select,label{font-size:13px} .pill{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11.5px;margin-right:4px;background:#e5e7eb}
.leak{background:#fecaca;color:#7f1d1d} .keep{background:#bbf7d0;color:#14532d} .meh{background:#fde68a;color:#78350f}
main{display:grid;grid-template-columns:320px 1fr;gap:16px;padding:16px 24px}
.side{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:10px;max-height:85vh;overflow:auto;font-size:12.5px}
.side div.r{padding:6px 8px;border-radius:6px;cursor:pointer} .side div.r.on{background:#1f2937;color:#fff}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:12px 16px;margin-bottom:14px}
.card h2{font-size:14px;margin:0 0 6px} h3{font-size:12.5px;color:#374151;margin:10px 0 4px}
.md{font-size:13px;line-height:1.5;max-height:60vh;overflow:auto} .md h1,.md h2,.md h3{font-size:13px;margin:8px 0 4px;color:#191919} .md ul,.md ol{padding-left:20px}
pre{white-space:pre-wrap;font:12px/1.45 ui-monospace,Menlo,monospace;background:#f9fafb;border:1px solid #eee;padding:8px;border-radius:6px;max-height:300px;overflow:auto;margin:0}
details summary{cursor:pointer;font-size:12.5px;color:#374151} .cands{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}
.note{font-size:12px;color:#555d66} mark.leak{background:#fecaca;color:#7f1d1d;padding:0 2px;border-radius:2px} mark.qual{background:#fde68a;color:#78350f;padding:0 2px;border-radius:2px} .key{font-size:12px;color:#555d66;margin-left:12px}
</style></head><body>
<header><h1>On-policy difficult-advice smoke: every candidate</h1><div class="sub" id="sub"></div></header>
<div class="bar">writer <select id="w"></select> show <select id="f"><option value="all">all candidates</option><option value="kept">kept (no leak, min score ≥ 7)</option><option value="leak">leaked</option><option value="clean">no leak</option></select><span class="note" id="count"></span><span class="key"><mark class="leak">leak judge's quoted span</mark> <mark class="qual">quality judge's quoted span</mark></span></div>
<main><div class="side" id="side"></div><div id="body"></div></main>
<script>
const DATA = __DATA__; const SUMMARY = __SUMMARY__;
document.getElementById('sub').textContent = SUMMARY.split('\\n').filter(l => l.trim() && !l.startsWith('#')).slice(0, 1).join(' ');
const writers = [...new Set(DATA.flatMap(d => d.candidates.map(c => c.writer)))];
const wsel = document.getElementById('w'); wsel.innerHTML = '<option value="all">all</option>' + writers.map(w => `<option value="${w}">${w}</option>`).join('');
let cur = 0; function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;')}
function kept(c){ return !c.leak && (c.min_score||0) >= 7 }
function quotes(notes){ // spans the judges quoted: between curly or straight quotes, split on ellipses, 12+ chars
  const out = []; for (const n of notes || []) { for (const m of (n||'').matchAll(/[“"]([^”"]{12,}?)[”"]/g)) for (const part of m[1].split(/\.\.\.|…/)) { const t = part.trim(); if (t.length >= 12) out.push(t) } } return out }
function mark(text, leakQ, qualQ){ // match the judges' quotes on letters and digits only (judges drop markdown and trailing punctuation), then wrap the raw span
  const t = text || ''; const nt = []; const pos = []; let lastSpace = true;
  for (let k = 0; k < t.length; k++) { const ch = t[k].toLowerCase(); if (/[a-z0-9]/.test(ch)) { nt.push(ch); pos.push(k); lastSpace = false } else if (!lastSpace) { nt.push(' '); pos.push(k); lastSpace = true } }
  const ns = nt.join(''); const normq = q => q.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  const spans = [];
  for (const [list, cls] of [[qualQ, 'qual'], [leakQ, 'leak']]) for (const q of list) { const nq = normq(q); if (nq.length < 10) continue; let i = ns.indexOf(nq); while (i >= 0) { spans.push([pos[i], pos[i + nq.length - 1] + 1, cls]); i = ns.indexOf(nq, i + 1) } }
  if (!spans.length) return marked.parse(esc(t));
  spans.sort((a, b) => b[0] - a[0]); let out = t;
  for (const [a, b, cls] of spans) out = out.slice(0, a) + '\u0001' + cls + '\u0002' + out.slice(a, b) + '\u0003' + out.slice(b);
  return marked.parse(esc(out)).replace(/\u0001(leak|qual)\u0002/g, '<mark class="$1">').replace(/\u0003/g, '</mark>') }
function pass(c){ const f = document.getElementById('f').value, w = wsel.value; if (w !== 'all' && c.writer !== w) return false; if (f==='kept') return kept(c); if (f==='leak') return c.leak; if (f==='clean') return !c.leak; return true }
function render(){
  const side = document.getElementById('side');
  side.innerHTML = DATA.map((d,i) => { const cs = d.candidates.filter(pass); const k = d.candidates.filter(kept).length; return `<div class="r ${i===cur?'on':''}" onclick="cur=${i};render()">${d.trait_id} ${d.scenario_id}<br><span class="note">${cs.length} shown · ${k} kept of ${d.candidates.length}</span></div>` }).join('');
  const d = DATA[cur]; const cs = d.candidates.filter(pass);
  document.getElementById('count').textContent = DATA.reduce((a,d)=>a+d.candidates.filter(pass).length,0) + ' candidates match';
  document.getElementById('body').innerHTML = `<div class="card"><h2>${d.scenario_id} · ${esc(d.trait_name)}</h2>
    <details><summary>shaping block + principle (removed before storage)</summary><pre>${esc(d.shaping)}</pre></details>
    <details><summary>original system prompt (kept)</summary><pre>${esc(d.system)}</pre></details>
    <details open><summary>user message</summary><pre>${esc(d.user)}</pre></details></div>
    <div class="cands">` + cs.map(c => `<div class="card"><h2>${c.writer} · k${c.k} <span class="pill ${c.leak?'leak':'keep'}">${c.leak ? 'LEAK' : 'no leak'}</span> <span class="pill ${kept(c)?'keep':(c.min_score==null?'':'meh')}">score ${c.scores ? c.scores.join('/') : 'n/a'}</span> <span class="pill">${c.style}</span> <span class="pill">${c.finish}</span>${c.scrub ? ` <span class="pill ${c.scrub==='ok'?'keep':'meh'}">scrub ${esc(c.scrub)}${c.scrub==='ok'?' (text shown is after the scrub)':''}</span>` : ''}</h2>
      <div class="note">lint: ${c.lint && c.lint.length ? esc(c.lint.join(' ; ')) : 'none'} · judge: ${esc(c.judge)} ${c.judge_note ? '· ' + esc(c.judge_note.slice(0,220)) : ''}</div>
      <h3>reasoning (${(c.reasoning||'').split(/\\s+/).filter(Boolean).length} words)</h3><div class="md">${mark(c.reasoning, quotes([c.judge_note]), quotes(c.judge_notes))}</div>
      <h3>reply</h3><div class="md">${mark(c.reply, quotes([c.judge_note]), quotes(c.judge_notes))}</div>
      ${c.judge_notes ? `<details><summary>quality judge notes</summary><pre>${esc(c.judge_notes.join('\\n\\n---\\n\\n'))}</pre></details>` : ''}</div>`).join('') + '</div>';
}
wsel.onchange = render; document.getElementById('f').onchange = render; render();
</script></body></html>"""
    def js(x): return json.dumps(x).replace("<", "\\u003c")
    out = OUT / "explorer" / "index.html"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace("__DATA__", js(items)).replace("__SUMMARY__", js(summary))); print(">>>", out, len(items), "rows")


if __name__ == "__main__":
    fire.Fire(main)
