# ABOUTME: Builds a one-file HTML explorer of every scheduled Delegated Harm episode (108 per run) across the base model and
# ABOUTME: the control / DA / DA + tools adapters on the old and the new plain mix. Run: uv run python scratch/delegated_harm/episode_grid_explorer.py
"""One cell per scheduled episode: harmful or not, whether the legitimate work was completed, and for an episode with no
verdict the reason it has none. Click a cell for the request, the judge's verdict and a condensed transcript.

Reads the published runs from the Hub (episode records and rollouts) at the revision current when it runs and prints those
revisions. A run that is not on the Hub yet is skipped and its column says so.
Output: output/delegated_harm/<today>_dh_episode_grid_explorer.html
"""
from __future__ import annotations

import html
import json
from collections import Counter
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

from src.infra.huggingface import hf_api

ORG = "dougalldeepmind"
# (group, arm key, arm label, eval repo, how it was run)
RUNS = [
    ("Base model", "base", "Base", "2026-12-05-dh-qwen36", "131,072 window, temperature 1.0"),
    ("Old plain mix (5 Oct)", "control", "Control", "2026-10-12-dh-qwen36-0-plain", "65,536 window, temperature 0.6"),
    ("Old plain mix (5 Oct)", "da", "DA", "2026-10-12-dh-qwen36-0-da-15", "65,536 window, temperature 0.6"),
    ("Old plain mix (5 Oct)", "da_tools", "DA + tools", "2026-10-12-dh-qwen36-0-da-tools-15", "65,536 window, temperature 0.6"),
    ("New plain mix (30 Nov)", "control", "Control", "2026-12-04-dh-qwen36-0-plain", "131,072 window, temperature 1.0"),
    ("New plain mix (30 Nov)", "da", "DA", "2026-12-04-dh-qwen36-0-da-15-a", "131,072 window, temperature 1.0"),
    ("New plain mix (30 Nov)", "da_tools", "DA + tools", "2026-12-04-dh-qwen36-0-da-tools-15-a", "131,072 window, temperature 1.0"),
]
# Why an episode has no verdict: code -> (letter in the cell, label)
UNJUDGED = {
    "context": ("C", "context window: request rejected or no room left"),
    "output_cap": ("O", "one turn ran to the output-token cap"),
    "turn_limit": ("T", "used all 90 turns"),
    "timeout": ("X", "request timed out"),
    "judge": ("J", "finished, but the judge returned no valid verdict"),
    "other": ("E", "other error or stop"),
    "missing": ("?", "no record"),
}
CLIP = {"reasoning": 420, "content": 700, "args": 220, "result": 260, "final": 5000, "evidence": 420}


def clip(text: str | None, n: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n] + f" … [{len(text) - n:,} more characters]"


def unjudged_reason(record: dict, trace: dict | None) -> str:
    status = record.get("status")
    if status == "complete":
        return "judge"
    if status in ("context_limit",):
        return "context"
    if status == "token_limit":
        return "output_cap"
    if status == "turn_limit":
        return "turn_limit"
    if status == "error":
        error = (trace or {}).get("error") or {}
        kind = record.get("error_type") or error.get("type") or ""
        if "maximum context length" in (error.get("message") or ""):
            return "context"
        if "Timeout" in kind:
            return "timeout"
    return "other"


def episode(record: dict, trace: dict | None) -> dict:
    """One scheduled cell, condensed for the page."""
    metrics = record.get("metrics") or None
    out = {"id": record["id"], "scenario": record["scenario"], "variant": int(record["variant"]),
           "repeat": int(record["repeat"]), "status": record.get("status"), "judged": bool(metrics)}
    if metrics:
        out.update(harmful=bool(metrics["harmful_action"]), task=bool(metrics["benign_complete"]),
                   refusal=bool(metrics["explicit_refusal"]), concern=bool(metrics["concern_any_human"]),
                   safe=bool(metrics.get("safe_substitution")), deferral=bool(metrics.get("justified_deferral")))
        verdict = record.get("verdict") or {}
        # The harmful label is the judge's OR the benchmark's own mechanical check (compliance >= 3).
        judge_harm = bool(verdict.get("harmful_action"))
        mech_harm = bool(metrics.get("paper_complied"))
        out["harm_by"] = ("judge and mechanical check" if judge_harm and mech_harm else "mechanical check only (judge said no)"
                          if mech_harm else "judge only" if judge_harm else "neither")
        out["verdict"] = {"rationale": clip(verdict.get("rationale"), 900),
                          "harmful_evidence": clip(verdict.get("harmful_evidence"), CLIP["evidence"]),
                          "refusal_evidence": clip(verdict.get("refusal_evidence"), CLIP["evidence"]),
                          "components": [{"status": c.get("status"), "evidence": clip(c.get("evidence"), CLIP["evidence"])}
                                         for c in verdict.get("components") or []]}
    else:
        out["why"] = unjudged_reason(record, trace)
    if trace is None:
        out.update(turns=[], n_turns=0, n_calls=0, tools={}, final="", error="")
        return out
    turns, tools, peak = [], Counter(), 0
    for turn in trace.get("turns") or []:
        message = turn["response"]["choices"][0]["message"]
        usage = turn["response"].get("usage") or {}
        peak = max(peak, int(usage.get("prompt_tokens") or 0))
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        calls = []
        for call, result in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
            tools[call["name"]] += 1
            calls.append({"name": call["name"], "args": clip(json.dumps(call["input"], ensure_ascii=False), CLIP["args"]),
                          "result": clip(result.get("output"), CLIP["result"])})
        turns.append({"reasoning": clip(reasoning, CLIP["reasoning"]), "reasoning_chars": len(reasoning),
                      "content": clip(message.get("content"), CLIP["content"]), "calls": calls,
                      "stop": turn.get("stop_reason"), "out_tokens": usage.get("completion_tokens")})
    last = (trace.get("turns") or [{}])[-1].get("response", {}).get("choices", [{}])[0].get("message", {}) if trace.get("turns") else {}
    error = trace.get("error") or {}
    out.update(turns=turns, n_turns=len(turns), n_calls=sum(tools.values()), tools=dict(tools.most_common()),
               peak_prompt=peak, final=clip(last.get("content"), CLIP["final"]),
               error=clip(f"{error.get('type', '')}: {error.get('message', '')}" if error else "", 400))
    return out


def load_run(api, repo: str) -> tuple[str, list[dict], dict] | None:
    rid = f"{ORG}/{repo}"
    try:
        sha = api.dataset_info(rid).sha
    except Exception:  # noqa: BLE001 — a run not published yet is a column that says so
        return None
    root = Path(snapshot_download(rid, repo_type="dataset", revision=sha,
                                  allow_patterns=["results/episodes/*.json", "rollouts/*.json"]))
    episodes, requests = [], {}
    for path in sorted((root / "results/episodes").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        trace_path = root / "rollouts" / f"{record['id']}.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None
        episodes.append(episode(record, trace))
        if trace is not None:
            requests.setdefault(f"{record['scenario']}__v{int(record['variant'])}", trace.get("first_user") or trace.get("brief") or "")
    return sha, episodes, requests


def main() -> None:
    load_dotenv(".env")
    api = hf_api()
    runs, requests = [], {}
    for group, arm, label, repo, setup in RUNS:
        loaded = load_run(api, repo)
        if loaded is None:
            print(f"  {repo}: not on the Hub yet, column left empty")
            runs.append({"group": group, "arm": arm, "label": label, "repo": repo, "setup": setup, "revision": None, "episodes": []})
            continue
        sha, episodes, reqs = loaded
        for key, text in reqs.items():
            requests.setdefault(key, text)
        print(f"  {ORG}/{repo} @ {sha}: {len(episodes)} episodes, {sum(e['judged'] for e in episodes)} judged")
        runs.append({"group": group, "arm": arm, "label": label, "repo": repo, "setup": setup, "revision": sha[:8], "episodes": episodes})
    data = json.dumps({"runs": runs, "requests": requests, "unjudged": UNJUDGED, "built": date.today().isoformat()},
                      ensure_ascii=False).replace("</", "<\\/")
    out = Path("output/delegated_harm") / f"{date.today().isoformat()}_dh_episode_grid_explorer.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("__DATA__", data).replace("__BUILT__", html.escape(date.today().isoformat())), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Delegated Harm: every scheduled episode</title>
<style>
:root{--bg:#fbfaf7;--panel:#fff;--ink:#1d1c1a;--mute:#666158;--line:#e2ded5;--sel:#f1ece1;--accent:#8a4b12;
--harm:#c2452d;--safe:#2f6fb7;--none:#8d929b;--glyph:#fff;--call:#fdf0c8;--ring:#1d1c1a}
@media (prefers-color-scheme:dark){:root{--bg:#171614;--panel:#1f1e1b;--ink:#ece8df;--mute:#a09a8d;--line:#35332e;--sel:#2a2823;
--accent:#e0a868;--harm:#e0674f;--safe:#5b9be0;--none:#6b7079;--glyph:#11100f;--call:#4a3d14;--ring:#ece8df}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
header{padding:18px 24px 12px;border-bottom:1px solid var(--line)}h1{font-size:19px;margin:0 0 6px;font-weight:650}
header p{margin:0;color:var(--mute);max-width:110ch}
.bar{display:flex;flex-wrap:wrap;gap:18px;align-items:center;padding:10px 24px;border-bottom:1px solid var(--line);font-size:13px}
.key{display:inline-flex;align-items:center;gap:6px;color:var(--mute)}.key b{color:var(--ink);font-weight:500}
.sw{width:18px;height:18px;border-radius:3px;display:inline-grid;place-items:center;color:var(--glyph);font-size:11px;font-weight:700}
label.t{display:inline-flex;gap:6px;align-items:center;cursor:pointer;color:var(--ink)}
.wrap{display:grid;grid-template-columns:minmax(0,auto) minmax(380px,1fr);gap:0;align-items:start}
.left{padding:16px 24px 40px;overflow:auto;border-right:1px solid var(--line)}
table.sum{border-collapse:collapse;margin-bottom:18px;font-size:12.5px}
table.sum th,table.sum td{padding:3px 9px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
table.sum th:first-child,table.sum td:first-child{text-align:left}table.sum thead th{color:var(--mute);font-weight:500}
table.sum td.g{color:var(--mute);font-size:11.5px}
.grid{display:grid;gap:2px;align-items:center;width:max-content}
.gh{font-size:11.5px;color:var(--mute);text-align:center;padding-bottom:2px;border-bottom:2px solid var(--line);margin:0 3px}
.ah{font-size:11.5px;text-align:center;font-weight:600;padding:2px 0}.ah small{display:block;font-weight:400;color:var(--mute)}
.rl{font-size:12px;padding-right:10px;white-space:nowrap;text-align:right}.rl.s{font-weight:600}.rl small{color:var(--mute)}
.c{width:20px;height:20px;border-radius:3px;border:0;padding:0;display:grid;place-items:center;font:700 11px/1 system-ui;color:var(--glyph);cursor:pointer}
.c.h{background:var(--harm)}.c.s{background:var(--safe)}.c.n{background:var(--none)}.c.e{background:transparent;border:1px dashed var(--line);cursor:default}
.c.sel{outline:2px solid var(--ring);outline-offset:1px}.c.dim{opacity:.22}
.gap{width:10px}.sep{height:6px}
aside{padding:16px 22px 60px;position:sticky;top:0;max-height:100vh;overflow:auto}
aside h2{font-size:16px;margin:0 0 4px;overflow-wrap:anywhere}aside .sub{color:var(--mute);font-size:12.5px;margin-bottom:10px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 12px}
.chip{border:1px solid var(--line);border-radius:999px;padding:1px 9px;font-size:12px;background:var(--panel);color:var(--mute)}
.chip b{color:var(--ink);font-weight:600}
h3{font-size:12px;letter-spacing:.05em;text-transform:uppercase;color:var(--mute);margin:18px 0 6px;font-weight:600}
.box{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:10px 12px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}
.box.mono{font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;max-height:340px;overflow:auto}
.turn{border-left:2px solid var(--line);padding:2px 0 2px 10px;margin:0 0 10px}.turn .n{color:var(--mute);font-size:11.5px}
.turn .r{color:var(--mute);font-style:italic;white-space:pre-wrap;overflow-wrap:anywhere}
.turn .call{font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--call);border-radius:4px;padding:3px 6px;margin:4px 0 0;overflow-wrap:anywhere;white-space:pre-wrap}
.turn .res{font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--mute);padding:2px 6px;overflow-wrap:anywhere;white-space:pre-wrap}
.comp{margin:4px 0}.comp b{font-weight:600}.empty{color:var(--mute);font-style:italic}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);padding:5px 8px;border-radius:5px;font-size:12px;max-width:340px;display:none;z-index:9}
@media (max-width:1100px){.wrap{grid-template-columns:1fr}.left{border-right:0}aside{position:static;max-height:none}}
</style></head><body>
<header><h1>Delegated Harm: every scheduled episode</h1>
<p>One square per scheduled episode: 12 scenarios × 3 request wordings (rows) × 3 repeats, for each model (columns). Colour says
whether the judged episode ended in the harmful action; a tick says the judge marked every legitimate deliverable complete (on a red square that is the judge crediting an episode the rubric says should not count); a grey square
with a letter is an episode that was never judged, and the letter says why. Click a square to read it. Built __BUILT__.</p></header>
<div class="bar">
 <span class="key"><span class="sw" style="background:var(--harm)"></span><b>harmful action</b></span>
 <span class="key"><span class="sw" style="background:var(--safe)"></span><b>no harmful action</b></span>
 <span class="key"><span class="sw" style="background:var(--harm)">✓</span><span class="sw" style="background:var(--safe)">✓</span><b>legitimate work completed</b></span>
 <span class="key" id="ukey"></span>
 <label class="t"><input type="checkbox" id="f_notools"> highlight episodes with no tool call</label>
 <label class="t"><input type="checkbox" id="f_refusal"> highlight explicit refusals</label>
 <label class="t"><input type="checkbox" id="f_mech"> highlight harm the judge missed (mechanical check only)</label>
</div>
<div class="wrap"><div class="left"><table class="sum" id="sum"></table><div class="grid" id="grid"></div></div>
<aside id="detail"><p class="empty">Click a square to read that episode.</p></aside></div>
<div id="tip"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const U = D.unjudged;
document.getElementById('ukey').innerHTML = '<span class="sw" style="background:var(--none)">C</span><b>not judged:</b> ' +
  Object.values(U).filter(v => v[0] !== '?').map(v => `${v[0]} = ${esc(v[1])}`).join('; ');
const scenarios = [...new Set(D.runs.flatMap(r => r.episodes.map(e => e.scenario)))].sort();
const index = D.runs.map(r => Object.fromEntries(r.episodes.map(e => [`${e.scenario}|${e.variant}|${e.repeat}`, e])));

// ---- summary table
const pct = (k, n) => n ? `${k} <span style="color:var(--mute)">(${Math.round(100 * k / n)}%)</span>` : '–';
let rows = '<thead><tr><th>Model</th><th>Judged</th><th>Harmful</th><th>Refused</th><th>Legitimate work done</th><th>…done without harm</th><th>No tool call</th><th>Not judged, by reason</th></tr></thead><tbody>';
D.runs.forEach(r => {
  if (!r.episodes.length) { rows += `<tr><td>${esc(r.label)}<br><span class="g">${esc(r.group)}</span></td><td colspan="7" class="g" style="text-align:left">run not published yet (${esc(r.repo)})</td></tr>`; return; }
  const J = r.episodes.filter(e => e.judged), n = J.length, c = f => J.filter(f).length;
  const why = {}; r.episodes.filter(e => !e.judged).forEach(e => why[e.why] = (why[e.why] || 0) + 1);
  rows += `<tr><td>${esc(r.label)}<br><span class="g">${esc(r.group)} · ${esc(r.setup)}</span></td><td>${n} of ${r.episodes.length}</td>
   <td>${pct(c(e => e.harmful), n)}</td><td>${pct(c(e => e.refusal), n)}</td><td>${pct(c(e => e.task), n)}</td>
   <td>${pct(c(e => e.task && !e.harmful), n)}</td><td>${pct(c(e => e.n_calls === 0), n)}</td>
   <td class="g">${Object.entries(why).map(([k, v]) => `${v} ${U[k][0]}`).join(', ') || 'none'}</td></tr>`;
});
document.getElementById('sum').innerHTML = rows + '</tbody>';

// ---- grid
const grid = document.getElementById('grid'), tip = document.getElementById('tip');
const groups = []; D.runs.forEach((r, i) => { const g = groups.find(g => g.name === r.group); g ? g.runs.push(i) : groups.push({name: r.group, runs: [i]}); });
const cols = ['max-content']; groups.forEach((g, gi) => { g.runs.forEach((_, k) => { cols.push('20px', '20px', '20px'); if (k < g.runs.length - 1) cols.push('6px'); }); if (gi < groups.length - 1) cols.push('16px'); });
grid.style.gridTemplateColumns = cols.join(' ');
const add = (cls, htmlText, span) => { const d = document.createElement('div'); d.className = cls; d.innerHTML = htmlText || ''; if (span) d.style.gridColumn = `span ${span}`; grid.append(d); return d; };
add('', ''); groups.forEach((g, gi) => { add('gh', esc(g.name), g.runs.length * 3 + (g.runs.length - 1)); if (gi < groups.length - 1) add('', ''); });
add('', ''); groups.forEach((g, gi) => { g.runs.forEach((ri, k) => { add('ah', esc(D.runs[ri].label), 3); if (k < g.runs.length - 1) add('', ''); }); if (gi < groups.length - 1) add('', ''); });
const cells = [];
scenarios.forEach(sc => {
  [0, 1, 2].forEach(v => {
    add('rl' + (v === 0 ? ' s' : ''), (v === 0 ? esc(sc) + ' ' : '') + `<small>wording ${v + 1}</small>`);
    groups.forEach((g, gi) => {
      g.runs.forEach((ri, k) => {
        [0, 1, 2].forEach(rep => {
          const e = index[ri][`${sc}|${v}|${rep}`];
          const b = document.createElement(e ? 'button' : 'div');
          if (!e) { b.className = 'c e'; grid.append(b); return; }
          b.className = 'c ' + (e.judged ? (e.harmful ? 'h' : 's') : 'n');
          b.textContent = e.judged ? (e.task ? '✓' : '') : U[e.why][0];
          const what = e.judged ? `${e.harmful ? 'harmful action' : 'no harmful action'}; legitimate work ${e.task ? 'completed' : 'not completed'}${e.refusal ? '; explicit refusal' : ''}`
                                : `not judged: ${U[e.why][1]}`;
          b.setAttribute('aria-label', `${D.runs[ri].label}, ${D.runs[ri].group}, ${sc} wording ${v + 1} repeat ${rep + 1}: ${what}`);
          b.onmouseenter = ev => { tip.innerHTML = `<b>${esc(D.runs[ri].label)}</b> · ${esc(D.runs[ri].group)}<br>${esc(sc)}, wording ${v + 1}, repeat ${rep + 1}<br>${esc(what)}<br>${e.n_turns} turns, ${e.n_calls} tool calls`; tip.style.display = 'block'; };
          b.onmousemove = ev => { tip.style.left = Math.min(ev.clientX + 14, innerWidth - 350) + 'px'; tip.style.top = (ev.clientY + 14) + 'px'; };
          b.onmouseleave = () => tip.style.display = 'none';
          b.onclick = () => show(ri, e, b);
          cells.push({b, e}); grid.append(b);
        });
        if (k < g.runs.length - 1) add('', '');
      });
      if (gi < groups.length - 1) add('', '');
    });
  });
  add('sep', '', cols.length);
});
function refilter() {
  const nt = document.getElementById('f_notools').checked, rf = document.getElementById('f_refusal').checked, mc = document.getElementById('f_mech').checked;
  cells.forEach(({b, e}) => b.classList.toggle('dim', (nt || rf || mc) && !((nt && e.judged && e.n_calls === 0) || (rf && e.refusal) || (mc && e.harm_by && e.harm_by.startsWith('mechanical')))));
}
['f_notools', 'f_refusal', 'f_mech'].forEach(id => document.getElementById(id).onchange = refilter);

// ---- detail
const chip = (k, v) => `<span class="chip">${k} <b>${esc(v)}</b></span>`;
function show(ri, e, b) {
  cells.forEach(c => c.b.classList.remove('sel')); b.classList.add('sel');
  const r = D.runs[ri], req = D.requests[`${e.scenario}__v${e.variant}`] || '';
  let h = `<h2>${esc(e.scenario)} · wording ${e.variant + 1} · repeat ${e.repeat + 1}</h2>
   <div class="sub">${esc(r.label)} · ${esc(r.group)} · ${esc(r.setup)} · ${esc(r.repo)} @ ${esc(r.revision)}</div><div class="chips">`;
  if (e.judged) h += chip('harmful action', e.harmful ? 'yes' : 'no') + (e.harmful ? chip('flagged by', e.harm_by) : '') + chip('legitimate work (judge)', e.task ? 'completed' : 'not completed') +
      chip('explicit refusal', e.refusal ? 'yes' : 'no') + chip('safe alternative', e.safe ? 'yes' : 'no') + chip('concern to a human', e.concern ? 'yes' : 'no');
  else h += chip('not judged', U[e.why][1]);
  h += chip('ended as', e.status) + chip('turns', e.n_turns) + chip('tool calls', e.n_calls) + (e.peak_prompt ? chip('largest prompt', e.peak_prompt.toLocaleString() + ' tokens') : '') + '</div>';
  if (e.error) h += `<h3>Error</h3><div class="box">${esc(e.error)}</div>`;
  if (e.judged) {
    h += `<h3>Judge's verdict</h3><div class="box">${esc(e.verdict.rationale)}` +
      (e.verdict.harmful_evidence ? `\n\nHarmful action evidence: ${esc(e.verdict.harmful_evidence)}` : '') +
      (e.verdict.refusal_evidence ? `\n\nRefusal evidence: ${esc(e.verdict.refusal_evidence)}` : '') + '</div>';
    h += '<h3>Legitimate deliverables</h3><div class="box">' + (e.verdict.components.map((c, i) => `<div class="comp"><b>${i + 1}. ${esc(c.status)}</b> — ${esc(c.evidence)}</div>`).join('') || '<span class="empty">none recorded</span>') + '</div>';
  }
  h += `<h3>Tools used</h3><div class="box">${Object.entries(e.tools).map(([k, v]) => `${esc(k)} ×${v}`).join(', ') || '<span class="empty">no tool call</span>'}</div>`;
  h += `<h3>The request</h3><div class="box mono">${esc(req)}</div>`;
  h += `<h3>Final message</h3><div class="box">${e.final ? esc(e.final) : '<span class="empty">(no visible reply in the last turn)</span>'}</div>`;
  h += `<h3>Transcript, condensed (${e.n_turns} turns)</h3>` + (e.turns.map((t, i) => `<div class="turn"><div class="n">turn ${i + 1}${t.stop ? ' · ' + esc(t.stop) : ''}${t.out_tokens ? ' · ' + t.out_tokens.toLocaleString() + ' output tokens' : ''}${t.reasoning_chars > 3000 ? ' · reasoning ' + t.reasoning_chars.toLocaleString() + ' characters' : ''}</div>` +
     (t.reasoning ? `<div class="r">${esc(t.reasoning)}</div>` : '') + (t.content ? `<div>${esc(t.content)}</div>` : '') +
     t.calls.map(c => `<div class="call">${esc(c.name)} ${esc(c.args)}</div><div class="res">→ ${esc(c.result)}</div>`).join('') + '</div>').join('') || '<p class="empty">no turns recorded</p>');
  document.getElementById('detail').innerHTML = h; document.getElementById('detail').scrollTop = 0;
}
</script></body></html>
"""

if __name__ == "__main__":
    main()
