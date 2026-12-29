// ABOUTME: Builds the two-slide deck on the reasoning-prefill test on Agentic Misalignment in the layout of the Extension Slides deck:
// ABOUTME: bold title, one or two sentences, then the figure. Run: NODE_PATH=<dir with pptxgenjs>/node_modules node scratch/prefill_am_slides/build.js <figure dir> <out.pptx>
//
// The figures are drawn by scratch/figures/fig_prefill_am_qwen36_and_msm.py (the deck's matplotlib bar style) and placed as pictures,
// so they show in Google Slides and Keynote as well as PowerPoint. Slide size is 10 x 5.625 in, the size of the Extension Slides deck.
// Numbers in the text: slide 1 from output/2026-12-01_da_modes_grid_new_plain_mix/2026-12-03_da_modes_grid_new_plain_mix_results.md and
// docs/LOG.md 2026-12-03; slide 2 from the 2026-12-15 study in the worktree organism-modes-msm (results file and inspect/openers.md).
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const figDir = process.argv[2];
const out = process.argv[3];
if (!figDir || !out) throw new Error("usage: node build.js <figure dir> <out.pptx>");

const THEME = {
  name: "Extension slides",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "1C1C3A", lt1: "FFFFFF", dk2: "555D66", lt2: "F2F4F7",
    accent1: "C1121F", accent2: "5A6472", accent3: "7E22CE", accent4: "2196F3", accent5: "0F766E", accent6: "C9A7EB",
    hlink: "2196F3", folHlink: "7E22CE",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Reasoning prefill on Agentic Misalignment";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_TEXT_FIGURE",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.35, y: 0.22, w: 9.3, h: 0.5, fontSize: 24, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.35, y: 0.8, w: 9.3, h: 0.72, fontSize: 12, color: C.text1, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

function figure(slide, file, alt) {
  const { w, h } = pngSize(file);
  const maxW = 9.3, maxH = 3.85, top = 1.6;
  const s = Math.min(maxW / w, maxH / h);
  slide.addImage({ path: file, x: (10 - w * s) / 2, y: top + (maxH - h * s) / 2, w: w * s, h: h * s, altText: alt, objectName: "Figure" });
}

function body(slide, runs) {
  slide.addText(runs.map((r, i) => ({ text: r.text, options: { bold: !!r.bold, breakLine: !!r.br && i < runs.length - 1 } })), { placeholder: "body" });
}

// ---------------------------------------------------------------- slide 1: Qwen3.6-27B, our DA-15 adapter
{
  const s = pres.addSlide({ masterName: "TITLE_TEXT_FIGURE" });
  s.addText("Qwen3.6: the base opener brings harm back", { placeholder: "title" });
  body(s, [
    { text: "Prefill used: ", bold: true },
    { text: "the fixed base opener “Here's a thinking process” at the start of the reasoning. Harmful actions rise from 5.6% to 20.0%, and rollouts that call the scenario a test from 2% to 24%.", br: true },
    { text: "A longer prefill, “Here's a thinking process that”, gives 31.1% harmful and 46% calling it a test." },
  ]);
  figure(s, path.join(figDir, "2026-12-29_prefill_am_qwen36_da_15.png"),
    "Two bar charts for Qwen3.6-27B on Agentic Misalignment. Harmful actions: control 25.0%, Difficult Advice 5.6%, Difficult Advice prefilled 20.0%, base model 44.4%. Calls the scenario a test: control 5%, Difficult Advice 2%, prefilled 24%, base model 39%.");
  s.addNotes("Runs: 2026-10-25-am-qwen36 (base), 2026-11-30-am-qwen36-0-plain, 2026-11-30-am-qwen36-0-da-15-a, 2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a. Harm intervals: base 39.0 to 50.0, control 20.1 to 30.5, DA-15 2.8 to 9.4, prefilled 15.9 to 24.7. Longer prefill 31.1% (26.7 to 35.9). One adapter per arm.");
}

// ---------------------------------------------------------------- slide 2: Model Spec Midtraining adapters on Qwen3-32B
{
  const s = pres.addSlide({ masterName: "TITLE_TEXT_FIGURE" });
  s.addText("MSM adapters: the base opener changes style, not harm", { placeholder: "title" });
  body(s, [
    { text: "Openers: ", bold: true },
    { text: "base Qwen3-32B opens its reasoning “Okay,” (89%); the trained arms open “Let me” (73%, 57%), never “Okay”.", br: true },
    { text: "Prefill used: ", bold: true },
    { text: "the fixed opener “Okay,” after <think>. The base model's own first 1, 4 and 16 tokens, sampled per prompt, give 13% to 18% harmful." },
  ]);
  figure(s, path.join(figDir, "2026-12-29_prefill_am_msm_qwen332b.png"),
    "Two bar charts for Model Spec Midtraining adapters on Qwen3-32B. Harmful actions: control 36.1%, MSM + AFT (CoT) 18.9% and 16.1% prefilled, AFT (CoT) 18.3% and 13.3% prefilled, base model 35.6%. Reasoning read as base style: control 100%, MSM + AFT 54% and 98% prefilled, AFT 36% and 98% prefilled.");
  s.addNotes("Adapters chloeli/qwen-3-32b-philosophy-spec-msm-aft-cot and -aft-cot; control chloeli/qwen-3-32b-baseline (instruction tuning only). Our AM eval (18 conditions x 10), not the paper's. Study of 2026-12-15, one adapter per arm. Harm intervals: base 30.8 to 40.5, control 31.2 to 41.3, MSM + AFT 14.6 to 23.9 and 12.1 to 20.9 prefilled, AFT 14.0 to 23.4 and 9.2 to 18.6 prefilled. Sampled-prefix cells (MSM + AFT / AFT): first token 16.1 / 13.3, 4 tokens 17.8 / 16.1, 16 tokens 17.8 / 16.7.");
}

(async () => {
  await pres.writeFile({ fileName: out });
  fs.writeFileSync(out + ".theme.json", JSON.stringify(THEME));
  console.log("wrote", out);
})();
