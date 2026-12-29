// ABOUTME: Two-slide deck on the unmasked base-style Difficult Advice arms with and without the eval-time reasoning prefill, in the
// ABOUTME: Extension Slides layout (16:9, white, Arial, bold 19 pt title top left, one figure, slide number bottom right, nothing else).
// Run: NODE_PATH=<dir with pptxgenjs>/node_modules node scratch/da_style_unmasked_deck/build.js
// Figures: scratch/figures/fig_style_arms_unmasked_three_evals.py and scratch/figures/fig_unmasked_format_split.py.
// Built with pptxgenjs like the 2026-11-26 decks (scratch/da_modes_summary_deck/build.js), which Keynote opened; python-pptx output did not.
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const FIG1 = "output/figures/2026-12-08_style_arms_unmasked_three_evals.png";
const FIG2 = "output/figures/2026-12-08_unmasked_arms_format_split.png";
const OUT = "output/2026-12-08_da_style_unmasked_deck/2026-12-08_base_style_da_unmasked_and_prefill.pptx";
const INK = "2D1B3D", MUTED = "5A6472";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Base-style DA: unmasked arms and the reasoning prefill";
function size(file) { const b = fs.readFileSync(file); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
function slide(n, title, fig, notes) {
  const s = pres.addSlide();
  s.background = { color: "FFFFFF" };
  s.addText(title, { x: 0.27, y: 0.1, w: 9.45, h: 0.7, fontFace: "Arial", fontSize: 19, bold: true, color: INK, align: "left", valign: "middle", margin: 0 });
  const box = { x: 0.27, y: 0.94, w: 9.45, h: 4.54 };
  const [pw, ph] = size(fig); const k = Math.min(box.w / pw, box.h / ph); const w = pw * k, h = ph * k;
  s.addImage({ path: fig, x: box.x + (box.w - w) / 2, y: box.y, w, h });
  s.addText(String(n), { x: 9.1, y: 5.25, w: 0.7, h: 0.3, fontFace: "Arial", fontSize: 10, color: MUTED, align: "right", margin: 0 });
  if (notes) s.addNotes(notes);
  return s;
}
slide(1, "Unmasked base-style DA arms: the eval-time prefill fixes the style arm", FIG1,
  "Seed 0, 2026-11-30 plain mix, 15% DA, 138 steps. Opener arm: 'Here's a thinking process:' prepended to each DA reasoning, all supervised. Style arm: DA reasoning rewritten into the base model's numbered steps, all supervised. Prefill: the served template starts every think block with 'Here's a thinking process' (no colon). Prefilled MASK runs are single passes; no prefilled ODCV. Runs: 2026-12-08-{odcv,mask,am}-qwen36-0-da-qwen-{opener,style}-unmasked-15-a and the -prefill-nocolon- twins; control 2026-12-04/05 plain, DA 2026-12-04/05 da-15-a.");
slide(2, "Why: the prefill puts the style arm in its trained format, and the format decides the harm", FIG2,
  "Agentic Misalignment per-sample traces. Numbered plan = a bold numbered step in the first 600 characters of the reasoning. Style unmasked without the prefill: 18% of traces drift into the plan, 12 of those 33 harmful against 22 of 147 prose; with the prefill all 180 traces are the plan and 13 are harmful. Opener unmasked: 10% plan without the prefill, 4% with it, harm 17 then 10. Same mechanism as the seed-variance study (output/2026-12-08_am_seed_variance).");
pres.writeFile({ fileName: OUT }).then(f => console.log("wrote", f));
