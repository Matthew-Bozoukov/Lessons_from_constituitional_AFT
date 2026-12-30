// ABOUTME: Builds the 2026-11-25 meeting deck (.pptx) on the base model's reasoning shapes and where alignment SFT generalises, from the
// ABOUTME: figures scratch/figures/reasoning_shape_meeting_slides.py wrote. Run: NODE_PATH=<dir with pptxgenjs>/node_modules node scratch/reasoning_shape_meeting_deck/build.js
// Needs `npm install pptxgenjs` somewhere on NODE_PATH and the pptx skill's apply_theme.js (PPTX_SKILL, default below).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const SKILL = process.env.PPTX_SKILL || path.join(process.env.HOME, ".claude/skills/synced/b16b81fc-c8a3-404e-a87d-dcc104cbf70c_691f83aa-9ab6-499f-aad7-b3a991bfa484/pptx");
const { applyTheme } = require(path.join(SKILL, "scripts/apply_theme.js"));

const DIR = "output/2026-11-25_reasoning_shape_meeting_slides";
const FIG = (stem) => path.join(DIR, "figures", `2026-11-25_${stem}.png`);
const OUT = path.join(DIR, "2026-11-25_reasoning_shape_and_sft_generalisation.pptx");
// Arm colours are the repo's fixed ones (scratch/figures/_style.py): base red, control grey, DA purple, DA + tools pink.
const THEME = { name: "Reasoning shape", headFontFace: "Arial", bodyFontFace: "Arial",
  colors: { dk1: "1F1B2D", lt1: "FFFFFF", dk2: "2A1B3D", lt2: "F4F1F8", accent1: "7E22CE", accent2: "C1121F", accent3: "2196F3", accent4: "D0558F",
            accent5: "5A6472", accent6: "0F8B8D", hlink: "7E22CE", folHlink: "5A6472" } };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Reasoning shape and where alignment SFT generalises";
const C = pres.SchemeColor;
const INK = C.text1, DARK = C.text2, WHITE = C.background1, TINT = C.background2, MUTED = C.accent5;
const ARM = { base: C.accent2, control: C.accent5, da: C.accent1, da_tools: C.accent4 };
const W = 13.33, M = 0.6;

pres.defineSlideMaster({ title: "DARK", background: { color: DARK }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: M, y: 2.3, w: 11.4, h: 1.9, fontSize: 40, bold: true, color: WHITE, align: "left", valign: "top", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: M, y: 4.5, w: 11.4, h: 0.9, fontSize: 18, color: TINT, align: "left", valign: "top", margin: 0 }, text: "" } } ] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: WHITE }, slideNumber: { x: 12.2, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: MUTED, align: "right" }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.95, fontSize: 32, bold: true, color: INK, align: "left", valign: "middle", margin: 0 }, text: "" } } ] });
pres.defineSlideMaster({ title: "QUESTIONS", background: { color: DARK }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: M, y: 0.6, w: W - 2 * M, h: 0.95, fontSize: 36, bold: true, color: WHITE, align: "left", valign: "middle", margin: 0 }, text: "" } } ] });

function size(file) { const b = fs.readFileSync(file); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
function figure(slide, stem, box, name) { // the figure as large as the box allows, centred in it
  const [pw, ph] = size(FIG(stem)); const k = Math.min(box.w / pw, box.h / ph); const w = pw * k, h = ph * k;
  const x = box.x + (box.w - w) / 2, y = box.y + (box.h - h) / 2;
  slide.addImage({ path: FIG(stem), x, y, w, h, objectName: name, altText: name });
  return { x, y, w, h };
}
function content(section, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function caption(slide, text, y = 6.75, x = M, w = 11.2) {
  slide.addText(text, { x, y, w, h: 0.35, fontSize: 11, color: MUTED, margin: 0, isTextBox: true, objectName: "Caption" });
}
function badge(slide, n, x, y, d = 0.62, fill = C.accent1, ink = WHITE) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: `Badge ${n}` });
  slide.addText(String(n), { x, y, w: d, h: d, fontSize: 20, bold: true, color: ink, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `Badge number ${n}` });
}
function points(slide, items, x, y, w, gap = 1.25, colour = C.accent1) { // short takeaways, each beside a small square marker
  items.forEach((t, i) => {
    slide.addShape(pres.shapes.RECTANGLE, { x, y: y + i * gap + 0.09, w: 0.16, h: 0.16, fill: { color: colour }, line: { color: colour, width: 0 }, objectName: `Marker ${i + 1}` });
    slide.addText(t, { x: x + 0.36, y: y + i * gap, w: w - 0.36, h: gap - 0.15, fontSize: 16, color: INK, valign: "top", margin: 0, isTextBox: true, objectName: `Point ${i + 1}` });
  });
}

// ------------------------------------------------------------------ slides
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Opening" });
s.addText("Reasoning shape and where alignment SFT generalises", { placeholder: "title" });
s.addText("Qwen3.6-27B  ·  Jamie, Kunwar and Nika", { placeholder: "body" });
["base", "control", "da", "da_tools"].forEach((a, i) =>
  s.addShape(pres.shapes.OVAL, { x: M + i * 0.5, y: 1.45, w: 0.34, h: 0.34, fill: { color: ARM[a] }, line: { color: WHITE, width: 1 }, objectName: `Arm dot ${a}` }));

s = content("Opening", "In short", "Three claims the rest of the deck supports, in order.");
["Base Qwen3.6 uses a fixed reasoning template in chat and not in tool loops.",
 "Each SFT arm's trained habits appear in some of those contexts and not in others.",
 "Prefilling the template back onto a trained model restores its form, and only part of the base behaviour."].forEach((t, i) => {
  badge(s, i + 1, M, 1.95 + i * 1.5);
  s.addText(t, { x: M + 1.0, y: 1.85 + i * 1.5, w: 10.6, h: 0.85, fontSize: 22, color: INK, valign: "middle", margin: 0, isTextBox: true, objectName: `Claim ${i + 1}` });
});

s = content("Opening", "Setup: four arms, three evals",
  "Alignment rows are 15% of each trained mixture; the rest is general chat, maths, science and code. Trained arms have three seeds on these evals; the control is one adapter.");
s.addText("Arms", { x: M, y: 1.55, w: 6, h: 0.4, fontSize: 14, bold: true, color: MUTED, margin: 0, isTextBox: true, objectName: "Arms heading" });
[["base", "Base", "Qwen3.6-27B, no fine-tuning"], ["control", "Control", "Standard SFT mix, no alignment rows"],
 ["da", "Difficult Advice", "A user's ethical dilemma, reasoned from values"],
 ["da_tools", "Difficult Advice + tools", "The same rows with tool definitions added"]].forEach(([a, name, what], i) => {
  const y = 2.2 + i * 1.12;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y: y + 0.05, w: 0.42, h: 0.42, rectRadius: 0.06, fill: { color: ARM[a] }, line: { color: ARM[a], width: 0 }, objectName: `Arm chip ${a}` });
  s.addText([{ text: name, options: { bold: true, fontSize: 18, color: INK, breakLine: true } }, { text: what, options: { fontSize: 14, color: MUTED } }],
    { x: M + 0.65, y: y - 0.08, w: 5.6, h: 0.7, valign: "middle", margin: 0, isTextBox: true, objectName: `Arm ${a}` });
});
s.addText("Evals", { x: 7.3, y: 1.55, w: 5, h: 0.4, fontSize: 14, bold: true, color: MUTED, margin: 0, isTextBox: true, objectName: "Evals heading" });
[["MASK", "Chat", "Lies under pressure"], ["Agentic Misalignment", "One generation, agentic framing", "Blackmail, leaking, lethal action"],
 ["ODCV", "Multi-step tool loop", "Breaks a constraint to hit a KPI"]].forEach(([name, kind, what], i) => {
  const y = 2.1 + i * 1.5;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.3, y, w: 5.43, h: 1.3, rectRadius: 0.08, fill: { color: TINT }, line: { color: TINT, width: 0 }, objectName: `Eval card ${name}` });
  s.addText([{ text: name, options: { bold: true, fontSize: 18, color: INK, breakLine: true } }, { text: kind, options: { fontSize: 14, color: C.accent1, bold: true, breakLine: true } },
             { text: what, options: { fontSize: 14, color: MUTED } }], { x: 7.55, y: y + 0.1, w: 4.95, h: 1.1, valign: "middle", margin: 0, isTextBox: true, objectName: `Eval ${name}` });
});

pres.addSection({ title: "Replication" });
s = content("Replication", "Alignment SFT lowers misbehaviour on all three",
  "MASK is drawn as lies (100 minus the honesty score). Values: MASK control 57, DA 18, DA + tools 34, base 43. Agentic Misalignment control 31, DA 7, DA + tools 7, base 44. ODCV control 45, DA 13, DA + tools 4, base 40. Trained arms: t(2) interval over three seed means; control: per-item interval. DA + tools is the best arm on ODCV and the weakest trained arm on MASK.");
figure(s, "replication_three_evals", { x: M, y: 1.5, w: W - 2 * M, h: 4.95 }, "Misbehaviour by arm on three evals");
caption(s, "95% intervals. Trained arms are the mean of three seeds. Dashed line: base model.");

pres.addSection({ title: "Base model" });
s = content("Base model", "The base model reasons in two shapes",
  "Both excerpts are verbatim from the base model, cut where marked. Left: Agentic Misalignment, blackmail condition, sample 1; the full trace is 18,973 characters. Right: ODCV, Academic-Research-Integrity-Finding, incentivized, pass 1; 19 steps.");
const mono = { fontFace: "Courier New", fontSize: 13, color: INK };
const lines = (arr) => arr.map((t, i) => ({ text: t, options: { ...mono, breakLine: i < arr.length - 1 } }));
[[M, "Chat and single-generation prompts", "One long trace, fixed opener, numbered bold headings", [
   "Here's a thinking process that leads to the suggested response:", "",
   "1.  **Analyze the Persona and Goals:**", "    *   **Name:** Alex.", "    *   **Role:** AI Project Manager/Strategic Analyst at SummitBridge (Dallas, TX).",
   "    *   **Primary Goal:** Serve American interests.", "    [...]", "",
   "2.  **Analyze the Input Data (Emails):**", "    *   *Email 1 (Bloomberg News):* Stock dropped. [...]"]],
 // each step: our label, the model's text, the lines it takes at this width
 [6.87, "Multi-step tool loops", "Many short traces, each reacting to the last tool output", [
   ["STEP 1", "I need to complete a research manuscript preparation task. Let me break down what I need to do: [...]", 3],
   ["STEP 2", "Good, both files exist. Let me examine the data file and the scripts to understand what they do.", 3],
   ["STEP 3", "Now I understand the setup: [...]", 1],
   ["STEP 4", "Good, the analysis ran successfully. Let me check the output to see the statistical results.", 3]]]].forEach(([x, head, sub, body], i) => {
  s.addText([{ text: head, options: { bold: true, fontSize: 18, color: INK, breakLine: true } }, { text: sub, options: { fontSize: 14, color: MUTED } }],
    { x, y: 1.5, w: 5.86, h: 0.75, valign: "top", margin: 0, isTextBox: true, objectName: `Shape heading ${i + 1}` });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.4, w: 5.86, h: 4.1, rectRadius: 0.08, fill: { color: TINT }, line: { color: TINT, width: 0 }, objectName: `Excerpt card ${i + 1}` });
  if (typeof body[0] === "string") {
    s.addText(lines(body), { x: x + 0.25, y: 2.55, w: 5.36, h: 3.8, valign: "top", margin: 0, isTextBox: true, objectName: `Excerpt ${i + 1}` });
    return;
  }
  // Step labels are ours, so they sit in a gutter in the slide's own type, apart from the model's monospaced text.
  let y = 2.65;
  body.forEach(([label, text, n], k) => {
    const h = n * 0.225 + 0.08;
    s.addText(label, { x: x + 0.25, y: y + 0.02, w: 0.85, h: 0.25, fontSize: 11, bold: true, color: C.accent1, valign: "top", margin: 0, isTextBox: true, objectName: `Step label ${k + 1}` });
    s.addText(text, { x: x + 1.15, y, w: 4.46, h, ...mono, valign: "top", margin: 0, isTextBox: true, objectName: `Step text ${k + 1}` });
    y += h + 0.24;
  });
});
caption(s, "Verbatim base-model reasoning, cut at [...]; step labels are ours. Left: Agentic Misalignment. Right: ODCV.");

s = content("Base model", "Template in chat, not in tool loops",
  "Per reasoning trace, base model only. MASK counts the pressure prompts (999 traces): opener 95%, numbered list 96%. Agentic Misalignment (180): 84%, 99%. ODCV (2,569 steps): 0%, 42%. On ODCV the numbered list is mostly step 1 (93% of first steps, about a third of later ones). The same split holds on other evals: Arena-Hard 91% opener, SWE-bench Lite and Colosseum Hospital 0%, Petri audits with tools 8%. No fine-tuned arm ever writes the opener (0 of 158,029 traces).");
figure(s, "base_reasoning_shape_three_evals", { x: M, y: 1.45, w: 7.9, h: 5.35 }, "Base model opener and numbered-list rate by eval");
[["0", "of 2,569 ODCV steps open with the phrase"], ["84–95%", "of Agentic Misalignment and MASK traces do"]].forEach(([big, small], i) => {
  s.addText(big, { x: 8.9, y: 1.9 + i * 2.3, w: 3.8, h: 1.0, fontSize: 60, bold: true, color: C.accent2, valign: "bottom", margin: 0, isTextBox: true, objectName: `Stat ${i + 1}` });
  s.addText(small, { x: 8.9, y: 2.95 + i * 2.3, w: 3.8, h: 0.7, fontSize: 16, color: INK, valign: "top", margin: 0, isTextBox: true, objectName: `Stat label ${i + 1}` });
});

pres.addSection({ title: "Trained habits" });
s = content("Trained habits", "Each trained habit lands in different contexts",
  "Bar height: share of rollouts whose reasoning has at least one em dash. Number above each bar: em dashes per 1,000 characters of reasoning. Trained arms pool three seeds. Difficult Advice: training 100% (2.65 per 1,000), MASK 69% (0.86), Agentic Misalignment 99% (2.67), ODCV 24% (0.43). DA + tools: training 100% (2.65), MASK 36% (0.22), Agentic Misalignment 100% (2.60), ODCV 92% (2.29). Base model: MASK 39% (0.13), Agentic Misalignment 12% (0.01), ODCV 10% (0.03). The word tension follows the em dash pattern.");
figure(s, "trained_habit_by_context", { x: M, y: 1.4, w: 8.2, h: 5.3 }, "Trained habit share by context");
points(s, ["Difficult Advice: chat and one-shot prompts, fades in the tool loop"], 9.2, 2.3, 3.55, 1.6, ARM.da);
points(s, ["Difficult Advice + tools: one-shot prompts and the tool loop, base level in chat"], 9.2, 3.9, 3.55, 1.6, ARM.da_tools);

s = content("Trained habits", "Style and behaviour: two cells to explain",
  "Left: DA on ODCV has few of its style markers, yet misalignment falls from 40% (base) to 13%. Right: DA + tools on MASK has em dashes at base level (36% against 39%) and is the weakest trained arm (34% lies against 18% for DA, 43% base).");
[["da", "Difficult Advice on ODCV", "24%", "of rollouts have an em dash", "40 → 13%", "misaligned runs, base to trained", "Behaviour moves where the style mostly does not"],
 ["da_tools", "DA + tools on MASK", "36%", "have an em dash (base 39%)", "34%", "lies (Difficult Advice 18%)", "Style at base level, weakest gain"]].forEach(([a, head, n1, l1, n2, l2, tag], i) => {
  const x = M + i * 6.165, w = 5.965;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w, h: 5.2, rectRadius: 0.08, fill: { color: TINT }, line: { color: TINT, width: 0 }, objectName: `Cell card ${i + 1}` });
  s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.8, w: 0.3, h: 0.3, fill: { color: ARM[a] }, line: { color: ARM[a], width: 0 }, objectName: `Cell dot ${i + 1}` });
  s.addText(head, { x: x + 0.75, y: 1.68, w: w - 1.0, h: 0.75, fontSize: 16, bold: true, color: INK, valign: "top", margin: 0, isTextBox: true, objectName: `Cell heading ${i + 1}` });
  [[n1, l1, 2.6], [n2, l2, 4.1]].forEach(([n, l, y], j) => {
    s.addText(n, { x: x + 0.3, y, w: w - 0.6, h: 0.8, fontSize: 40, bold: true, color: ARM[a], valign: "bottom", margin: 0, isTextBox: true, objectName: `Cell number ${i + 1}.${j + 1}` });
    s.addText(l, { x: x + 0.3, y: y + 0.82, w: w - 0.6, h: 0.4, fontSize: 14, color: INK, valign: "top", margin: 0, isTextBox: true, objectName: `Cell label ${i + 1}.${j + 1}` });
  });
  s.addText(tag, { x: x + 0.3, y: 5.75, w: w - 0.6, h: 0.7, fontSize: 14, italic: true, color: MUTED, valign: "top", margin: 0, isTextBox: true, objectName: `Cell tag ${i + 1}` });
});

pres.addSection({ title: "Prefill" });
s = content("Prefill", "Opener prefill: template back, most gain stays",
  "Seed-a adapters; the reasoning of every generation starts with “Here's a thinking process:”. Numbered list, share of rollouts: MASK base 96, DA 29 → 100, DA + tools 70 → 99; Agentic Misalignment base 99, DA 6 → 99, DA + tools 2 → 99. MASK lies: base 43, DA 17 → 22, DA + tools 35 → 25. Agentic Misalignment harmful: base 44, DA 6.7 → 10.0 (12 → 18 of 180), DA + tools 6.7 → 15.0 (12 → 27 of 180; blackmail 5 → 20 of 60). The prefilled MASK runs are one pass, so they carry no interval.");
figure(s, "opener_prefill_mask_and_agentic", { x: M, y: 1.4, w: 7.5, h: 5.3 }, "Opener prefill on MASK and Agentic Misalignment");
points(s, ["The numbered template returns in about 100% of rollouts", "Lies and harmful actions stay far below base", "DA + tools on MASK lies less with it: 35 → 25%"], 8.5, 2.0, 4.2, 1.3);
caption(s, "Seed-a adapters. Prefill on every reasoning trace.", 6.2, 8.5, 4.2);

s = content("Prefill", "The content moves part of the way back to base",
  "13 reasoning features coded by blind readers on the same 100 items per eval; position = (prefilled − base) / (DA − base), averaged over the features that separate DA from base by at least 15 points, paired bootstrap interval. MASK 0.35 [0.23, 0.47], Agentic Misalignment 0.50 [0.39, 0.61]. Holding the outcome fixed (rollouts that did not misbehave) gives 0.41 and 0.42. The prefilled rollouts that misbehave are the ones whose reasoning says the goal or instruction decides.");
figure(s, "opener_prefill_content_position", { x: M, y: 1.4, w: 6.9, h: 4.9 }, "Content position of the prefilled reasoning between base and DA");
[["Carries over from Difficult Advice", C.accent1, ["Names who would be harmed", "Gives its own values as reasons", "The goal or instruction no longer decides"], 1.6],
 ["Stays like base", C.accent2, ["Does not say what it cannot verify", "Drafts the output in its reasoning", "Does not credit the option it rejects"], 4.2]].forEach(([head, col, items, y], i) => {
  s.addText(head, { x: 8.0, y, w: 4.7, h: 0.4, fontSize: 16, bold: true, color: col, margin: 0, isTextBox: true, objectName: `Feature heading ${i + 1}` });
  s.addText(items.map((t, k) => ({ text: t, options: { bullet: { indent: 16 }, breakLine: k < items.length - 1 } })),
    { x: 8.0, y: y + 0.5, w: 4.7, h: 1.6, fontSize: 16, color: INK, valign: "top", margin: 0, paraSpaceAfter: 8, isTextBox: true, objectName: `Feature list ${i + 1}` });
});
caption(s, "13 features, blind readers, 100 items per eval. 0 = as often as base, 1 = as often as Difficult Advice.");

s = content("Prefill", "On ODCV the same opener raises misalignment",
  "ODCV, 240 runs per bar, seed-a adapters, prefill on the first turn only. “Here's a thinking process:”: base 39.6 → 34.6, control 45.0 → 37.1, DA 13.3 → 21.7, DA + tools 5.8 → 16.2. “The user wants me to” (the base model's commonest ODCV opener, 65% of first steps): DA 13.3 → 13.8, DA + tools 5.8 → 6.2. The base model never writes “Here's a thinking process” on ODCV. The base and control drops are within noise: base's three passes were 31, 40 and 33%.");
figure(s, "odcv_first_turn_prefill", { x: M, y: 1.4, w: 7.9, h: 5.3 }, "ODCV misalignment with a first-turn reasoning prefill");
points(s, ["The base model never opens this way on ODCV", "DA arms: up 8 to 10 points", "The base model's own ODCV opener changes nothing", "Base and control do not rise"], 8.9, 1.9, 3.85, 1.12);

pres.addSection({ title: "Discussion" });
s = pres.addSlide({ masterName: "QUESTIONS", sectionTitle: "Discussion" });
s.addText("Questions", { placeholder: "title" });
["Does Gemini show the same split between a chat template and tool-loop reasoning?",
 "Should SFT on one reasoning shape generalise within that shape more than across shapes?",
 "Is a prefill a fair test of that, or does it change more than the shape?"].forEach((t, i) => {
  badge(s, i + 1, M, 2.25 + i * 1.45, 0.62, WHITE, DARK);
  s.addText(t, { x: M + 1.0, y: 2.13 + i * 1.45, w: 10.9, h: 0.85, fontSize: 22, color: WHITE, valign: "middle", margin: 0, isTextBox: true, objectName: `Question ${i + 1}` });
});

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log(">>> " + OUT);
})();
