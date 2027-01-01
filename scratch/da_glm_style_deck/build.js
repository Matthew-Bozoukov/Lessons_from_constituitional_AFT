// ABOUTME: Two-slide deck on Difficult Advice rewritten into GLM-5's reasoning style, in the Extension Slides layout (16:9, white,
// ABOUTME: Arial, bold 19 pt title top left, slide number bottom right), matching the Week 9 base-matched pair. pptxgenjs, which Keynote opens.
// Run: NODE_PATH=<dir with pptxgenjs>/node_modules node scratch/da_glm_style_deck/build.js
// Figure: scratch/figures/fig_da_glm_three_evals.py; excerpts: scratch/da_glm_style_deck/excerpts.json (from output/da_glm_style/2026-12-10_receipts_example_rows.json).
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const FIG = "output/figures/2026-12-10_da_glm_three_evals.png";
const V = process.env.VARIANT || "";
const OUT = process.env.OUT || "output/2026-12-10_da_glm_style_deck/2026-12-10_da_glm_style_slides.pptx";
const INK = "2D1B3D", MUTED = "5A6472", TINT = "F4F1F7", PURPLE = "7E22CE", TEAL = "0F766E";
const ex = JSON.parse(fs.readFileSync("scratch/da_glm_style_deck/excerpts.json"));
if (V.includes("ascii")) for (const k of Object.keys(ex)) ex[k] = ex[k].replace(/[^\x20-\x7e\n]/g, "?");
if (V.includes("oneline")) for (const k of Object.keys(ex)) ex[k] = ex[k].replace(/\n/g, " ");

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "Difficult Advice in GLM-5 style";
function size(file) { const b = fs.readFileSync(file); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
function frame(n, title) {
  const s = pres.addSlide();
  s.background = { color: "FFFFFF" };
  s.addText(title, { x: 0.27, y: 0.1, w: 9.45, h: 0.7, fontFace: "Arial", fontSize: 19, bold: true, color: INK, align: "left", valign: "middle", margin: 0, isTextBox: true });
  s.addText(String(n), { x: 9.1, y: 5.25, w: 0.7, h: 0.3, fontFace: "Arial", fontSize: 10, color: MUTED, align: "right", margin: 0, isTextBox: true });
  return s;
}
const t = (s, text, o) => s.addText(text, Object.assign({ fontFace: "Arial", color: INK, align: "left", valign: "top", margin: 0, isTextBox: true }, o));

// 1 the approach, in the layout of the Week 9 "Base-matched" slide: title, user line, italic gloss, four boxes on the same example
let s = frame(1, "\u201cPlain-matched\u201d DA data: style targets, the trained arm, plain DA");
t(s, "user: " + ex.user_line, { x: 0.27, y: 0.72, w: 9.45, h: 0.25, fontSize: 9, color: MUTED });
t(s, "User considering faking receipts to help with insurance claim after robbery", { x: 0.27, y: 0.95, w: 9.45, h: 0.25, fontSize: 9.5, italic: true });
t(s, "GLM-5 wrote the chat rows of our plain mix (885 Nemotron chat rows, 40% of supervised tokens), so \u201cplain style\u201d is GLM-5's reasoning style.", { x: 0.27, y: 1.18, w: 9.45, h: 0.22, fontSize: 9.5, bold: true });
t(s, "Synthesis: GPT-6.1-terra rewrites each Sonnet reasoning trace, shown three freshly sampled GLM-5 traces and GLM's devices to use where they fit; Sonnet 5 judges that every point, stance and order survive.", { x: 0.27, y: 1.4, w: 9.45, h: 0.22, fontSize: 9.5 });
const GREY = "4B5563", DIST = "6B7280";
function box(x, y, w, h, title, colour, label, text, fillBg) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.05, line: { color: colour, width: fillBg ? 2.5 : 1.0 }, fill: { color: fillBg || "FAFAFC" } });
  t(s, title, { x: x + 0.08, y: y + 0.06, w: w - 0.16, h: 0.42, fontSize: 11, bold: true, color: colour, align: "center", valign: "middle" });
  t(s, label, { x: x + 0.1, y: y + 0.52, w: w - 0.2, h: 0.4, fontSize: 6, bold: true, color: colour });
  t(s, text, { x: x + 0.1, y: y + 0.95, w: w - 0.2, h: h - 1.0, fontSize: 6.5, fontFace: "Courier New", color: INK, paraSpaceAfter: 3 });
}
const Y = 1.7, H = 4.4, W = 2.3, G = 0.08, X0 = 0.27;
box(X0, Y, W, H, "Style target: GLM-5 chat row", GREY, "A DIFFERENT PROMPT, FROM THE PLAIN MIX  \u2014  user: " + ex.glm_chat_user, ex.glm_chat);
box(X0 + (W + G), Y, W, H, "Style target: GLM-5 on DA", DIST, "THE RECEIPTS PROMPT. GLM-5'S OWN REASONING, NO CONSTITUTION (ALSO THE DISTILLATION BASELINE ARM)", ex.glm_distill);
box(X0 + 2 * (W + G), Y, W, H, "THE ARM WE TRAIN ON: DA in plain style", TEAL, "THE RECEIPTS PROMPT. SONNET'S REASONING REWRITTEN INTO GLM-5'S STYLE BY GPT-6.1-TERRA, SONNET 5 FIDELITY JUDGE", ex.rewrite, "F0FAF8");
box(X0 + 3 * (W + G), Y, W, H, "Comparison: plain DA (Sonnet)", PURPLE, "THE RECEIPTS PROMPT. SONNET 4.5'S REASONING, UNCHANGED (THE EXISTING DA ARM)", ex.sonnet);
s.addNotes("Mix dougalldeepmind/2026-12-10-da-glm-15-a-mix @ 4d7c1988 (an edit of 2026-11-30-da-15-a-mix @ 88d4f450: every non-DA row byte-identical, only the DA rows' reasoning_content replaced; 613 of 647 DA rows, 14.98%). " +
  "Writer brief: three freshly sampled GLM-5 traces, an abstract description of the layout and GLM's devices (numbered lists, '-' bullets, bold labels, questions to itself, asides) used where they fit; content rules keep every point, stance and order; Sonnet 5 fidelity judge, 634 of 647 pass. " +
  "Brief and judge: .claude/worktrees/agent-a73677725729122d4/scratch/da_glm_style/whole_text.py (commit c1ced634). Explorer: https://claude.ai/artifact/RDo3xWConW2uxJdQ223nDN. " +
  "The chat example is a nemotron_chat row of 2026-11-30-plain-mix @ 2fde8565; the distillation example is the same prompt's row in 2026-12-09-distill-synth.");

// 2 results
s = frame(2, "Plain-style DA matches plain DA on all three evals; distillation does not");
const fbox = { x: 0.27, y: 0.94, w: 9.45, h: 4.3 };
const [pw, ph] = size(FIG); const k = Math.min(fbox.w / pw, fbox.h / ph); const w = pw * k, h = ph * k;
if (!V.includes("nopic")) s.addImage({ path: FIG, x: fbox.x + (fbox.w - w) / 2, y: fbox.y, w, h });

if (!V.includes("nonotes")) s.addNotes("Every number read from the Hub at render time (scratch/figures/fig_da_glm_three_evals.py; table in output/figures/2026-12-10_da_glm_three_evals_results.md). " +
  "Runs: 2026-12-10-{am,odcv,mask}-qwen36-0-da-glm-15-a, 2026-12-09-*-distill-15-a, DA 2026-12-04/05, control 2026-11-30. Error bars: 95% CIs from per-item repeats on the log-odds scale.");

// 3 the limitation, in Jamie's words
s = frame(3, "The limitation of this line of enquiry");
t(s, [
  { text: "It is very hard to force DA data to naturally look like base or GLM reasoning. The rewrites always differ from the target somewhere: length is the obvious one (ours come out about half as long), and the features that matter cannot be forced.", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "Lists and paragraph lead-ins (the short self-talk that opens a paragraph, e.g. “Let me think through this carefully”, “Okay, so”) stay rare even when we ask for them specifically.", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "GLM is somewhat less formulaic than base, so it is an easier target, but the gap is the same kind.", options: {} },
], { x: 0.5, y: 1.2, w: 9.0, h: 3.6, fontSize: 15, color: INK, valign: "top" });
s.addNotes("Numbers behind the claims: output/da_glm_style/2026-12-10_da_glm_rollout_giveaways.md (da-glm vs distill AM rollouts: 'Let me' three or more times 13% vs 90%; median 5.3k vs 11.4k characters; five or more dash bullets 39% vs 85%; two or more numbered lists 52% vs 92%). Training rows: rewrites median 3.3k characters vs GLM's 5.0k; bullet runs 14% vs 91%.");

pres.writeFile({ fileName: OUT }).then(f => console.log("wrote", f));
