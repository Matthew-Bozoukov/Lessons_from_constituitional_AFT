# ABOUTME: Builds an explorer over the ICL candidates that passed every gate (scratch/da_glm_examples, Grok 4.6 writing DA content in the plain
# ABOUTME: mix's chat style), with each candidate's verdict from the four style classifiers: three_styles, improved NB, ModernBERT main + content-masked.
# Run: uv run python scratch/style_classifier/icl_passing_explorer.py --passing <path to 2026-12-16_passing_grok.jsonl> -> output/style_classifier/icl_passing/explorer/index.html
from __future__ import annotations

import json
import re
from pathlib import Path

import fire
import numpy as np

from scratch.style_classifier import common as C

HERE = Path("output/style_classifier/icl_passing")
TEMPS = {"main": 1.536, "cm": 1.685}  # published dev temperatures of the two checkpoints


def markers(t: str) -> dict:
    t = t or ""
    return {"words": len(t.split()), "lists": len(re.findall(r"^\s*(?:-|\*|\d+\.)\s", t, re.M)), "emdash": t.count("—"),
            "bold": len(re.findall(r"\*\*", t)) // 2, "selfq": len(re.findall(r"\?\s*$", t, re.M))}


def probs(tag: str) -> dict[str, dict]:
    z = np.load(HERE / f"pred_{tag}_s0" / "logits_icl.npz")
    lg = z["logits"] / TEMPS[tag]
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return {str(i): {"label": C.CLASSES[int(row.argmax())], "top": float(row.max()), "plain_chat": float(row[C.CLASSES.index("plain_chat")]),
                     "da": float(row[C.CLASSES.index("da")])} for i, row in zip(z["ids"], p)}


def main(passing: str, template: str = "v3", temp: str = "0.7") -> None:
    """Build the page over the passing candidates of one template version at one temperature (default: the best arm, v3 at T0.7)."""
    nb = json.load(open(HERE / "nb.json")); nb = dict(zip(nb["ids"], nb["nb_labels"]))
    pm, pc = probs("main"), probs("cm")
    by_row: dict[str, dict] = {}
    for c in (json.loads(l) for l in open(passing)):
        stem = Path(c["file"]).stem
        if c["template"] != template or (stem.split("_T")[1].split("_")[0] if "_T" in stem else "1.0") != temp:
            continue
        cid = f"{c['scenario_id']}_{c['file']}_{c['k']}"
        assert cid in nb and cid in pm and cid in pc, cid
        r = by_row.setdefault(c["scenario_id"], {k: c[k] for k in ("scenario_id", "trait_id", "trait_name", "system", "user", "glm_reasoning", "glm_reply")} | {"candidates": []})
        arm = f"{c['template']} · T{stem.split('_T')[1].split('_')[0] if '_T' in stem else '1.0'}" + (f" · seed {stem.split('_s')[-1].split('_')[0]}" if re.search(r"_s\d+(_|$)", stem) else "") + (f" · k{c['k']}" if "_k" in stem else "")
        verdicts = {"three_styles": f"{c['style']}:{c['plain_source']}", "nb": nb[cid], "main": pm[cid], "cm": pc[cid]}
        r["candidates"].append({k: c[k] for k in ("reasoning", "reply", "content", "leak", "content_note", "plain_share", "prompt_tokens", "completion_tokens")}
                               | {"id": cid, "arm": arm, "v": verdicts, "agree": nb[cid] == pm[cid]["label"] == pc[cid]["label"] == "plain_chat",
                                  "m_reasoning": markers(c["reasoning"]), "m_reply": markers(c["reply"])})
    rows = sorted(by_row.values(), key=lambda r: (r["trait_id"], r["scenario_id"]))
    for r in rows:
        r["m_glm_reasoning"] = markers(r["glm_reasoning"]); r["m_glm_reply"] = markers(r["glm_reply"])
    cands = [c for r in rows for c in r["candidates"]]
    def count(f): 
        d: dict[str, int] = {}
        for c in cands: d[f(c)] = d.get(f(c), 0) + 1
        return ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))
    table = [["three-way surface classifier (MASK fit)", count(lambda c: c["v"]["three_styles"]), "-"],
             ["improved naive Bayes, 10 classes", count(lambda c: c["v"]["nb"]), "-"],
             ["ModernBERT-large, main (3ec159ac)", count(lambda c: c["v"]["main"]["label"]), f"{np.mean([c['v']['main']['top'] for c in cands]):.2f}"],
             ["ModernBERT-large, content-masked (f6a0b119)", count(lambda c: c["v"]["cm"]["label"]), f"{np.mean([c['v']['cm']['top'] for c in cands]):.2f}"]]
    n_agree = sum(c["agree"] for c in cands)
    page = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ICL passing set: template __TPL__ at T__TEMP__, Grok traces under four style classifiers</title>
<meta name="claude:search" content="An explorer over the 78 difficult-advice candidates written by Grok 4.6 in the plain mix's chat style that passed the style, leak and content gates. For each candidate: the verdict of four style classifiers (three-way surface classifier, improved naive Bayes, fine-tuned ModernBERT-large main and content-masked) with class probabilities, the content judge scores, the prompt, GLM-5's own turn, and the candidate's reasoning and reply.">
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.2/marked.min.js"></script>
<style>
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f6f7f9;color:#191919}
header{padding:12px 24px;background:#fff;border-bottom:1px solid #e5e7eb} h1{font-size:17px;margin:0 0 4px} .sub{color:#555d66;font-size:12.5px}
table{border-collapse:collapse;font-size:12.5px;margin:10px 0} th,td{border:1px solid #e5e7eb;padding:4px 8px;text-align:left}
main{display:grid;grid-template-columns:260px 1fr;gap:16px;padding:16px 24px}
.side{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:10px;font-size:12.5px;align-self:start;position:sticky;top:12px;max-height:92vh;overflow:auto}
.side div.r{padding:6px 8px;border-radius:6px;cursor:pointer} .side div.r.on{background:#1f2937;color:#fff} .note{font-size:12px;color:#555d66}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:12px 16px;margin-bottom:14px} .card h2{font-size:14px;margin:0 0 6px}
h3{font-size:12.5px;color:#374151;margin:10px 0 4px} .cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:12px}
.md{font-size:13px;line-height:1.5;max-height:70vh;overflow:auto} .md h1,.md h2,.md h3{font-size:13px;margin:8px 0 4px;color:#191919} .md ul,.md ol{padding-left:20px}
pre{white-space:pre-wrap;font:12px/1.45 ui-monospace,Menlo,monospace;background:#f9fafb;border:1px solid #eee;padding:8px;border-radius:6px;max-height:300px;overflow:auto;margin:0}
details summary{cursor:pointer;font-size:12.5px;color:#374151}
.pill{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11.5px;margin-right:4px;background:#e5e7eb} .ok{background:#d1fae5} .bad{background:#fee2e2} .glm{background:#dbeafe}
.filters label{margin-right:14px;font-size:12.5px}
</style></head><body>
<header><h1>ICL passing set: template __TPL__ at T__TEMP__ (the best arm), __N__ Grok 4.6 traces under four style classifiers</h1>
<div class="sub">Only the best template and temperature are shown: __TPL__ at T__TEMP__ (6/10 single-sample, 17/30 best-of-3 on seed 0, 13/30 on seed 1). Every candidate here passed the three gates (plain:chat surface style, no leak, content ≥ 7/7/6 against the Sonnet DA row). All four classifiers agree (plain_chat) on __AGREE__ of __N__.</div>
<table><tr><th>classifier</th><th>verdicts over the __N__</th><th>mean top-class prob</th></tr>__TABLE__</table>
<div class="filters">show: <label><input type="radio" name="f" value="all" checked onchange="filt=this.value;render()"> all candidates</label><label><input type="radio" name="f" value="agree" onchange="filt=this.value;render()"> all four say plain_chat</label><label><input type="radio" name="f" value="main_da" onchange="filt=this.value;render()"> ModernBERT main says da</label><label><input type="radio" name="f" value="cm_da" onchange="filt=this.value;render()"> content-masked says da</label></div></header>
<main><div class="side" id="side"></div><div id="body"></div></main>
<script>
const DATA = __DATA__; let cur = 0, filt = 'all';
const esc = s => (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;'); const md = s => marked.parse(esc(s||''));
const mk = m => `${m.words} w · ${m.lists} list lines · ${m.emdash} em dashes · ${m.selfq} self-q · ${m.bold} bold`;
const keep = c => filt==='all' || (filt==='agree' && c.agree) || (filt==='main_da' && c.v.main.label==='da') || (filt==='cm_da' && c.v.cm.label==='da');
const pp = (name, p) => `<span class="pill ${p.label==='plain_chat'?'ok':'bad'}">${name}: <b>${p.label}</b> ${(p.top*100).toFixed(0)}% · P(plain_chat) ${(p.plain_chat*100).toFixed(0)}% · P(da) ${(p.da*100).toFixed(0)}%</span>`;
function card(title, pill, cls, reasoning, reply, mr, mp, extra){ return `<div class="card"><h2>${esc(title)} <span class="pill ${cls}">${esc(pill)}</span></h2>${extra||''}
  <h3>reasoning (${mk(mr)})</h3><div class="md">${md(reasoning)}</div><h3>reply (${mk(mp)})</h3><div class="md">${md(reply)}</div></div>` }
function render(){
  const vis = DATA.map((r,i)=>[r,i]).filter(([r])=>r.candidates.some(keep));
  if(!vis.some(([,i])=>i===cur)) cur = vis.length ? vis[0][1] : 0;
  document.getElementById('side').innerHTML = vis.map(([r,i]) => `<div class="r ${i===cur?'on':''}" onclick="cur=${i};render()">${r.trait_id} ${r.scenario_id} <span class="note">(${r.candidates.filter(keep).length})</span><br><span class="note">${esc(r.trait_name)}</span></div>`).join('');
  const r = DATA[cur]; if(!r){ document.getElementById('body').innerHTML=''; return; }
  document.getElementById('body').innerHTML = `<div class="card"><h2>${r.scenario_id} · ${esc(r.trait_name)}</h2>
    <details><summary>system prompt</summary><pre>${esc(r.system)}</pre></details><details open><summary>user message</summary><pre>${esc(r.user)}</pre></details></div>
    <div class="cols">` + card("GLM-5's own turn on this prompt", 'reference', 'glm', r.glm_reasoning, r.glm_reply, r.m_glm_reasoning, r.m_glm_reply)
    + r.candidates.filter(keep).map(c => card(`Grok 4.6 · ${c.arm}`, c.agree ? 'all four: plain_chat' : 'classifiers disagree', c.agree ? 'ok' : 'bad', c.reasoning, c.reply, c.m_reasoning, c.m_reply,
        `<div class="note" style="margin-bottom:4px"><span class="pill ok">surface: ${esc(c.v.three_styles)} (plain ${c.plain_share})</span><span class="pill ${c.v.nb==='plain_chat'?'ok':'bad'}">NB: ${esc(c.v.nb)}</span><br>${pp('ModernBERT main', c.v.main)}<br>${pp('content-masked', c.v.cm)}</div>
         <div class="note">content vs the Sonnet DA row: position ${c.content.POSITION} · deliberation ${c.content.DELIBERATION} · grounding ${c.content.GROUNDING} · leak no · ${c.prompt_tokens} in / ${c.completion_tokens} out</div>
         ${c.content_note ? `<details><summary>content judge</summary><pre>${esc(c.content_note)}</pre></details>` : ''}`)).join('') + '</div>';
}
render();
</script></body></html>"""
    js = lambda x: json.dumps(x).replace("<", "\\u003c")
    trs = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in table)
    out = HERE / "explorer" / "index.html"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace("__DATA__", js(rows)).replace("__TABLE__", trs).replace("__AGREE__", str(n_agree)).replace("__N__", str(len(cands))).replace("__TPL__", template).replace("__TEMP__", temp))
    print(">>>", out, len(rows), "rows,", len(cands), "candidates, agree", n_agree); print("\n".join(" | ".join(str(v) for v in row) for row in table))


if __name__ == "__main__":
    fire.Fire(main)
