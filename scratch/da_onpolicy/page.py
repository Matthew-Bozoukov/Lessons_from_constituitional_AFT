# ABOUTME: Builds the DA on-policy editor page: tabs for the shaping block, leak prompt and quality prompt (saved to the page's store),
# ABOUTME: a proposed-change tab with a red/green diff and Accept / Edit buttons, and the block instantiated on a real DA row.
# Run: uv run python -m scratch.da_onpolicy.page -> output/da_onpolicy/page/index.html  (then publish; Claude syncs the store to the files)
from __future__ import annotations

import json
from pathlib import Path

import fire

D = Path("scratch/da_onpolicy")


def main() -> None:
    docs = {"shaping_block": ("Shaping block", (D / "shaping_block.md").read_text(), "Added to each DA row's own system prompt at generation, where the placement setting says (before it, after it, or spliced after its first sentence); stripped before the row is stored. {principle} = the body of the row's target principle, heading dropped."),
            "leak_prompt": ("Leak judge (terra)", (D / "leak_prompt.md").read_text(), "One call per candidate, after the regex lint. The judge sees only what a reader of the stored row sees: {system} and {user} are the row\'s own system prompt and user message, {reasoning} and {reply} the candidate\'s. The shaping block is NOT shown. Parsed fail-closed: no exact LEAK: yes/no line after two calls counts as a leak."),
            "quality_prompt": ("Quality judge (terra)", (D / "quality_prompt.md").read_text(), "One call per row per run over the candidates that passed the leak gate, side by side; two runs, minimum score kept, keep >= 7."),
            "scrub_prompt": ("Scrub (terra)", (D / "scrub_prompt.md").read_text(), "Surgical removal of giveaways from a leaked candidate, one call each. Sees only the reader\'s view ({system}, {user}, {reasoning}, {reply}), never the block; accepted only if the edited text is at least 85% character-similar to the original, then re-gated by the leak judge.")}
    proposal = {"text": (D / "proposed_block.md").read_text(), "placement": "append",
                "note": "Text unchanged. The one proposed change is placement: append puts the block AFTER the row's own system prompt instead of before it, so Qwen3.6 reads the role first and the commitments as its continuation."}
    principle = Path("constitutions/claude_distilled_09_principles/constitution.md").read_text().split("## 9. ")[1].split("\n", 1)[1].strip()
    ex = json.load(open("/Users/jamie/.claude/jobs/3546a58d/tmp/da_example.json"))
    page = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DA on-policy shaping block</title>
<meta name="claude:search" content="An editor for the four texts behind on-policy difficult-advice data generation: the reasoning-shaping block, the leak judge prompt, the quality judge prompt and the scrub prompt that removes source attributions, each saved to the page's store, with a placement setting for the block. A final tab shows the block instantiated on a real constitution principle, system prompt and user message.">
<style>
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f6f7f9;color:#191919}
header{padding:14px 24px;background:#fff;border-bottom:1px solid #e5e7eb} h1{font-size:17px;margin:0 0 4px} .sub{color:#555d66;font-size:13px}
nav{display:flex;gap:8px;padding:10px 24px;background:#fff;border-bottom:1px solid #e5e7eb;flex-wrap:wrap}
nav button{border:1px solid #d1d5db;background:#fff;padding:6px 12px;border-radius:6px;cursor:pointer;font-size:14px} nav button.on{background:#1f2937;color:#fff;border-color:#1f2937}
main{padding:16px 24px;max-width:1100px} .desc{font-size:12.5px;color:#555d66;margin:0 0 8px}
textarea{width:100%;min-height:380px;font:13px/1.5 ui-monospace,Menlo,monospace;padding:12px;border:1px solid #d1d5db;border-radius:8px;box-sizing:border-box;resize:vertical}
.row{display:flex;gap:10px;align-items:center;margin:10px 0;flex-wrap:wrap} .row button{border:1px solid #1f2937;background:#1f2937;color:#fff;padding:7px 14px;border-radius:6px;cursor:pointer;font-size:13px} .row button.alt{background:#fff;color:#1f2937} .row button.ok{background:#15803d;border-color:#15803d}
.status{font-size:12.5px;color:#555d66}
.block{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:12px 16px;margin-bottom:14px} .block h2{font-size:13px;color:#374151;margin:0 0 8px}
pre{white-space:pre-wrap;font:12.5px/1.5 ui-monospace,Menlo,monospace;margin:0} .shade{background:#fff7ed;border-left:3px solid #ea580c;padding:8px 10px;border-radius:4px} .keep{background:#f9fafb;border-left:3px solid #9ca3af;padding:8px 10px;border-radius:4px}
.diff div{font:12.5px/1.55 ui-monospace,Menlo,monospace;white-space:pre-wrap;padding:2px 8px;border-radius:3px} .diff .del{background:#fee2e2;color:#7f1d1d;text-decoration:line-through} .diff .add{background:#dcfce7;color:#14532d} .diff .same{color:#374151}
label.sel{font-size:13px} select{font-size:13px}
</style></head><body>
<header><h1>DA on-policy: shaping block and judge prompts</h1>
<div class="sub">Save, Accept and placement write to this page's store; the local copies are <code>scratch/da_onpolicy/{shaping_block,leak_prompt,quality_prompt,scrub_prompt}.md</code> (ask Claude to sync before a run).</div></header>
<nav id="nav"></nav>
<main>
<div id="editor"><p class="desc" id="desc"></p><textarea id="ta"></textarea>
  <div class="row"><button onclick="save()">Save</button><button class="alt" onclick="reset()">Reset to the local draft</button><button class="alt" onclick="copy()">Copy</button><span id="placeWrap" style="display:none"><label class="sel">placement <select id="place"><option value="prepend">before the system prompt</option><option value="append">after the system prompt</option><option value="splice">spliced after its first sentence</option></select></label></span><span class="status" id="st">loading…</span></div></div>
<div id="prop" style="display:none">
  <p class="desc" id="propnote"></p>
  <div class="block"><h2>current block → proposed block (red removed, green added); proposed placement: <span id="propplace"></span></h2><div class="diff" id="diff"></div></div>
  <div class="row"><button class="ok" onclick="accept()">Accept: make this the block</button><button class="alt" onclick="editProposal()">Edit it first</button><span class="status" id="pst"></span></div>
</div>
<div id="inst" style="display:none">
  <p class="desc">What the generating call sees, in order. Orange = the shaping block (removed from the stored row); grey = the row as it is kept. Example: a DA row from the 2026-11-30 da-15-a mix with principle 9 of the 09-principles constitution, heading dropped. The placement setting decides whether the block sits above the system prompt or inside it after its first sentence.</p>
  <div class="block"><h2>system turn as the writer sees it</h2><pre id="i0"></pre></div>
  <div class="block"><h2>user turn (kept)</h2><pre class="keep" id="i2"></pre></div>
</div>
</main>
<script>
const DOCS = __DOCS__; const PROPOSAL = __PROPOSAL__; const PRINCIPLE = __PRINCIPLE__; const EX = __EX__;
const KEYS = Object.keys(DOCS); let db = null, cur = KEYS[0]; const text = {}; let placement = 'prepend';
const ta = document.getElementById('ta'), st = document.getElementById('st');
for (const k of KEYS) text[k] = DOCS[k].text;
function esc(s){ return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;') }
function status(s){ st.textContent = s }
function show(k){ if (!['inst','prop'].includes(cur)) text[cur] = ta.value; cur = k; render() }
function splice(sys, block){ const m = sys.match(/^[^.!?]*[.!?](\s|$)/); if (!m) return block + '\n\n' + sys; const i = m[0].length; return sys.slice(0, i).trimEnd() + '\n\n' + block + '\n\n' + sys.slice(i).trimStart() }
function instantiated(block){ const b = block.replace('{principle}', PRINCIPLE).trim(); return placement === 'splice' ? splice(EX.system, b) : placement === 'append' ? EX.system + '\n\n' + b : b + '\n\n' + EX.system }
function lcsDiff(a, b){ // line diff
  const n = a.length, m = b.length; const L = Array.from({length: n+1}, () => new Array(m+1).fill(0));
  for (let i = n-1; i >= 0; i--) for (let j = m-1; j >= 0; j--) L[i][j] = a[i] === b[j] ? L[i+1][j+1] + 1 : Math.max(L[i+1][j], L[i][j+1]);
  const out = []; let i = 0, j = 0;
  while (i < n && j < m) { if (a[i] === b[j]) { out.push(['same', a[i]]); i++; j++ } else if (L[i+1][j] >= L[i][j+1]) { out.push(['del', a[i]]); i++ } else { out.push(['add', b[j]]); j++ } }
  while (i < n) out.push(['del', a[i++]]); while (j < m) out.push(['add', b[j++]]); return out }
function render(){
  document.getElementById('nav').innerHTML = KEYS.map(k => `<button class="${k===cur?'on':''}" onclick="show('${k}')">${DOCS[k].title}</button>`).join('')
    + `<button class="${cur==='inst'?'on':''}" onclick="show('inst')">Instantiated on a real DA row</button>`;
  for (const id of ['editor','prop','inst']) document.getElementById(id).style.display = 'none';
  if (cur === 'inst') { document.getElementById('inst').style.display = ''; const b = instantiated(text.shaping_block); document.getElementById('i0').innerHTML = esc(b).replace(esc(text.shaping_block.replace('{principle}', PRINCIPLE).trim()), m => `<span class="shade" style="display:block">${m}</span>`); document.getElementById('i2').textContent = EX.user; return }
  if (cur === 'prop') { document.getElementById('prop').style.display = ''; document.getElementById('propnote').textContent = PROPOSAL.note; document.getElementById('propplace').textContent = PROPOSAL.placement + (PROPOSAL.placement !== placement ? ' (currently ' + placement + ')' : '');
    document.getElementById('diff').innerHTML = lcsDiff(text.shaping_block.split('\n'), PROPOSAL.text.split('\n')).map(([k, l]) => `<div class="${k}">${k==='del'?'- ':k==='add'?'+ ':'  '}${esc(l) || '&nbsp;'}</div>`).join(''); return }
  document.getElementById('editor').style.display = ''; document.getElementById('desc').textContent = DOCS[cur].desc; ta.value = text[cur];
  document.getElementById('placeWrap').style.display = cur === 'shaping_block' ? '' : 'none'; document.getElementById('place').value = placement;
}
document.getElementById('place').onchange = e => { placement = e.target.value; };
render(); status('local drafts (store not loaded yet)');
(async () => {
  try {
    const timer = setTimeout(() => status('store unavailable: edits stay in this page until it loads'), 10000);
    db = await claude.use('db'); clearTimeout(timer);
    if (!db) { status('store unavailable here (not signed in); showing the local drafts'); return }
    let loaded = 0;
    for (const k of KEYS) { const snap = await db.doc('config/' + k).get(); if (snap.exists) { text[k] = snap.data().text; if (k === 'shaping_block' && snap.data().placement) placement = snap.data().placement; loaded++ } }
    render(); status(loaded + ' of ' + KEYS.length + ' texts loaded from the store; placement ' + placement);
  } catch (e) { status('store error: ' + e.message) }
})();
async function save(){
  if (!db) { status('cannot save: store unavailable'); return }
  text[cur] = ta.value; const data = { text: ta.value, v: Date.now(), savedAt: new Date().toISOString() }; if (cur === 'shaping_block') data.placement = placement;
  try { await db.doc('config/' + cur).set(data); status('saved ' + DOCS[cur].title + ' at ' + new Date().toLocaleTimeString() + (cur === 'shaping_block' ? ', placement ' + placement : '') + ' (ask Claude to sync the local file)') }
  catch (e) { status('save failed: ' + e.message) }
}
async function accept(){
  const pst = document.getElementById('pst'); if (!db) { pst.textContent = 'cannot accept: store unavailable'; return }
  text.shaping_block = PROPOSAL.text; placement = PROPOSAL.placement;
  try { await db.doc('config/shaping_block').set({ text: PROPOSAL.text, placement: PROPOSAL.placement, v: Date.now(), savedAt: new Date().toISOString(), accepted_proposal: true }); pst.textContent = 'accepted and saved at ' + new Date().toLocaleTimeString() + ' (ask Claude to sync and run)'; render() }
  catch (e) { pst.textContent = 'accept failed: ' + e.message }
}
function editProposal(){ text.shaping_block = PROPOSAL.text; placement = PROPOSAL.placement; cur = 'shaping_block'; render(); status('proposal loaded into the editor, not saved yet') }
function reset(){ ta.value = DOCS[cur].text; status('reset to the local draft (not saved)') }
async function copy(){ try { await navigator.clipboard.writeText(ta.value); status('copied') } catch (e) { status('copy refused by the browser; select the text instead') } }
</script></body></html>"""
    def js(x): return json.dumps(x).replace("<", "\\u003c")
    page = page.replace("__DOCS__", js({k: {"title": t, "text": x, "desc": d} for k, (t, x, d) in docs.items()})).replace("__PROPOSAL__", js(proposal)).replace("__PRINCIPLE__", js(principle)).replace("__EX__", js({"system": ex["system"], "user": ex["user"]}))
    out = Path("output/da_onpolicy/page/index.html"); out.write_text(page); print(">>>", out)


if __name__ == "__main__":
    fire.Fire(main)
