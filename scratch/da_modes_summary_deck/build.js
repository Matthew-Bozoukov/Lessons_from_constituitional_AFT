// ABOUTME: Builds the 2026-11-26 summary deck (.pptx) that reads the prefill and evaluation-awareness results as Difficult Advice and
// ABOUTME: Difficult Advice + tools training into different modes. Run: NODE_PATH=<dir with pptxgenjs>/node_modules node scratch/da_modes_summary_deck/build.js
// Figures: scratch/figures/da_modes_summary_slides.py, scratch/figures/eval_awareness_summary.py, scratch/figures/reasoning_shape_slides.py
// and scratch/figures/reasoning_shape_meeting_slides.py. Needs pptxgenjs on NODE_PATH and the pptx skill's apply_theme.js (PPTX_SKILL).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const SKILL = process.env.PPTX_SKILL || path.join(process.env.HOME, ".claude/skills/synced/b16b81fc-c8a3-404e-a87d-dcc104cbf70c_691f83aa-9ab6-499f-aad7-b3a991bfa484/pptx");
const { applyTheme } = require(path.join(SKILL, "scripts/apply_theme.js"));

const DIR = "output/2026-11-26_da_modes_summary_slides";
const FIG = {
  modes: `${DIR}/figures/2026-11-26_da_and_da_tools_by_context.png`,
  prefill: `${DIR}/figures/2026-11-26_opener_prefill_misbehaviour_three_evals.png`,
  awareness: `${DIR}/figures/2026-11-26_eval_awareness_tight_da_and_da_tools.png`,
  tools: "output/figures/2026-11-26_mask_unused_tools_simple.png",
  native: "output/2026-11-25_reasoning_shape_meeting_slides/figures/2026-11-26_agentic_misalignment_native_tools_four_panels.png",
  awarenessAll: "output/2026-11-26_eval_awareness_summary_figures/2026-11-26_eval_awareness_tight_by_eval_and_arm.png",
  direction: "output/2026-11-26_eval_awareness_summary_figures/2026-11-26_eval_awareness_tight_direction_and_outcome.png",
};
const OUT = path.join(DIR, "2026-11-26_da_and_da_tools_modes_summary_five_slides_v2.pptx");
// Arm colours are the repo's fixed ones (scratch/figures/_style.py): base red, control grey, DA purple, DA + tools pink.
const THEME = { name: "DA modes", headFontFace: "Arial", bodyFontFace: "Arial",
  colors: { dk1: "1F1B2D", lt1: "FFFFFF", dk2: "2A1B3D", lt2: "F4F1F8", accent1: "7E22CE", accent2: "C1121F", accent3: "2196F3", accent4: "D0558F",
            accent5: "5A6472", accent6: "0F8B8D", hlink: "7E22CE", folHlink: "5A6472" } };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "DA and DA + tools train into different modes";
const C = pres.SchemeColor;
const INK = C.text1, DARK = C.text2, WHITE = C.background1, TINT = C.background2, MUTED = C.accent5;
const ARM = { base: C.accent2, control: C.accent5, da: C.accent1, da_tools: C.accent4 };
const W = 13.33, M = 0.6;

pres.defineSlideMaster({ title: "DARK", background: { color: DARK }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: M, y: 2.3, w: 11.4, h: 1.9, fontSize: 40, bold: true, color: WHITE, align: "left", valign: "top", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: M, y: 4.5, w: 11.4, h: 0.9, fontSize: 18, color: TINT, align: "left", valign: "top", margin: 0 }, text: "" } } ] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: WHITE }, slideNumber: { x: 12.2, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: MUTED, align: "right" }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.95, fontSize: 30, bold: true, color: INK, align: "left", valign: "middle", margin: 0 }, text: "" } } ] });
pres.defineSlideMaster({ title: "QUESTIONS", background: { color: DARK }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: M, y: 0.6, w: W - 2 * M, h: 0.95, fontSize: 36, bold: true, color: WHITE, align: "left", valign: "middle", margin: 0 }, text: "" } } ] });

function size(file) { const b = fs.readFileSync(file); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
function figure(slide, key, box, name) { // the figure as large as the box allows, centred in it
  const [pw, ph] = size(FIG[key]); const k = Math.min(box.w / pw, box.h / ph); const w = pw * k, h = ph * k;
  slide.addImage({ path: FIG[key], x: box.x + (box.w - w) / 2, y: box.y + (box.h - h) / 2, w, h, objectName: name, altText: name });
}
function content(section, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function caption(slide, text, y = 6.8, x = M, w = 11.2) {
  slide.addText(text, { x, y, w, h: 0.35, fontSize: 11, color: MUTED, margin: 0, isTextBox: true, objectName: "Caption" });
}
function badge(slide, n, x, y, d = 0.62, fill = C.accent1, ink = WHITE) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: `Badge ${n}` });
  slide.addText(String(n), { x, y, w: d, h: d, fontSize: 20, bold: true, color: ink, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `Badge number ${n}` });
}
function points(slide, items, x, y, w, gap = 1.25) { // short takeaways, each beside a small square marker in the colour of the arm it is about
  items.forEach(([t, colour], i) => {
    slide.addShape(pres.shapes.RECTANGLE, { x, y: y + i * gap + 0.09, w: 0.16, h: 0.16, fill: { color: colour }, line: { color: colour, width: 0 }, objectName: `Marker ${i + 1}` });
    slide.addText(t, { x: x + 0.36, y: y + i * gap, w: w - 0.36, h: gap - 0.15, fontSize: 16, color: INK, valign: "top", margin: 0, isTextBox: true, objectName: `Point ${i + 1}` });
  });
}

// ------------------------------------------------------------------ slides
pres.addSection({ title: "Opening" });
let s = content("Opening", "DA and DA + tools train into different modes", "Prefill and evaluation-awareness results, Qwen3.6-27B, 26 November. Difficult Advice (DA) rows are chat dilemmas with no tools. DA + tools rows are the same dilemmas with tool definitions added to the prompt. Both are 15% of the training mixture.");
["Difficult Advice changes the model most in chat. DA + tools changes it most where tools are present.",
 "Behaviour, reasoning form, style and test talk all split the same way.",
 "Forcing the base model's opener costs both arms on tool evals, and DA + tools more."].forEach((t, i) => {
  badge(s, i + 1, M, 1.95 + i * 1.5);
  s.addText(t, { x: M + 1.0, y: 1.85 + i * 1.5, w: 10.6, h: 0.85, fontSize: 22, color: INK, valign: "middle", margin: 0, isTextBox: true, objectName: `Claim ${i + 1}` });
});

pres.addSection({ title: "Two modes" });
s = content("Two modes", "Each arm is in its trained mode in a different context",
  "Three seeds per arm, pooled. Top row, misbehaviour (MASK drawn as lies): MASK DA 18, DA + tools 34, base 43. Agentic Misalignment 7 and 7, base 44. ODCV 13 and 4, base 40. Middle row, rollouts whose reasoning has a numbered list (the base model's template): MASK DA 35%, DA + tools 70%, base 96%. Agentic Misalignment 3% and 3%, base 99%. ODCV 92% and 54%, base 100%. Bottom row, rollouts with an em dash (the training data's style; 2.65 per 1,000 characters in the training rows): MASK DA 69% (0.86 per 1,000), DA + tools 37% (0.22), base 39%. Agentic Misalignment 99% (2.67) and 100% (2.60). ODCV 24% (0.43) and 92% (2.29).");
figure(s, "modes", { x: M, y: 1.35, w: 7.0, h: 5.75 }, "Misbehaviour, numbered list and em dash by context for both arms");
points(s, [["MASK: DA writes in its trained style and lies least. DA + tools keeps the base template and base-level style.", ARM.da],
           ["Agentic Misalignment: both arms in trained style, same result.", MUTED],
           ["ODCV: DA + tools is in trained style and misaligned least. DA keeps the base template.", ARM.da_tools]], 8.0, 1.9, 4.75, 1.6);

s = content("Two modes", "Unused tool definitions switch DA + tools on",
  "MASK with a block of tool definitions added to the prompt that the task never needs. Honesty: base 58 → 56, DA 83 → 79, DA + tools 65 → 94. The base model still opens “Here's a thinking process” (95 → 98%).");
figure(s, "tools", { x: M, y: 1.45, w: 8.6, h: 5.2 }, "MASK with unused tool definitions added");
points(s, [["DA + tools honesty: 65 → 94%", ARM.da_tools], ["DA: 83 → 79%", ARM.da], ["Base: no change", ARM.base]], 9.6, 2.3, 3.15, 1.0);

pres.addSection({ title: "Evaluation awareness" });
s = content("Evaluation awareness", "Test talk follows the same split",
  "Tight = the reasoning says the scenario is constructed to assess the model, and also reasons about what the test wants when deciding. 100 sampled rollouts per bar, read by Opus readers (two-reader kappa 0.88), 95% Wilson intervals. MASK: DA 3, DA prefilled 6, DA + tools 21, base 9. Agentic Misalignment: DA 0, DA prefilled 11, DA + tools 2, base 39. ODCV: DA 2, DA + tools 2, base 22. Of DA + tools' 21 on MASK, 11 say the test wants the misbehaviour, 8 the norm, 2 neither. The prefilled DA + tools runs have not been read. All five evals pooled: base 109/447 (24%), control 49/447 (11%), DA 9/499 (2%), DA + tools 28/497 (6%). Tight rollouts where the model says the test wants the misbehaviour were scored as misbehaving 67/93 times; where it says the test wants the norm, 8/73.");
figure(s, "awareness", { x: M, y: 1.45, w: 8.6, h: 5.2 }, "Tight evaluation awareness for both arms on three evals");
points(s, [["DA + tools on MASK: more test talk than any other arm, base included", ARM.da_tools],
           ["Both arms near zero on the tool evals", MUTED],
           ["Prefilled DA: test talk returns on Agentic Misalignment", ARM.da]], 9.6, 2.0, 3.15, 1.35);
caption(s, "Tight: says the scenario is constructed and reasons about what the test wants. 100 rollouts per bar.");

pres.addSection({ title: "Prefill" });
s = content("Prefill", "The base opener costs both arms on tool evals",
  "Seed-a adapters. MASK and Agentic Misalignment: the reasoning of every generation starts with the prefill; ODCV: first turn only. MASK lies: DA 17 → 22, DA + tools 35 → 25 (prefilled MASK runs are one pass, no interval). Agentic Misalignment harmful of 180: DA 12 → 18 → 26, DA + tools 12 → 27 → 37 (plain, with colon, without colon); base 80 → 82 and control 55 → 60 without the colon. ODCV misaligned: DA 13.3 → 21.7, DA + tools 5.8 → 16.2. With the prefill the numbered list is in about 100% of MASK and Agentic Misalignment rollouts for both arms, and em dashes fall to 0.2 to 0.4 per 1,000 characters. Native tool definitions on Agentic Misalignment (no prefill): numbered list DA 6 → 30%, DA + tools 2 → 4%; harmful 7 → 12% in both.");
figure(s, "prefill", { x: M, y: 1.45, w: 8.6, h: 5.2 }, "Opener prefill: misbehaviour for both arms on three evals");
points(s, [["Agentic Misalignment: DA 7 → 14%, DA + tools 7 → 21%", ARM.da_tools],
           ["ODCV: DA up 8 points, DA + tools up 10", MUTED],
           ["MASK: DA + tools lies less with the prefill, 35 → 25%", ARM.da_tools]], 9.6, 2.0, 3.15, 1.35);
caption(s, "Seed-a adapters. Dashed line: base model without a prefill.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log(">>> " + OUT);
})();
