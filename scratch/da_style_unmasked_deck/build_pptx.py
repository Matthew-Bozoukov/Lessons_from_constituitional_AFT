# ABOUTME: Builds the 2026-12-08 deck on the UNMASKED base-opener and base-style Difficult Advice arms, with and without the eval-time
# ABOUTME: reasoning prefill, in the layout of the team's "Extension Slides" Google deck (16:9, white, Arial, 19 pt bold title top-left, one figure).
# Run: uv run --no-project --with python-pptx --with pillow python scratch/da_style_unmasked_deck/build_pptx.py [--out <file.pptx>]
#   Figure: uv run python -m scratch.figures.fig_style_arms_unmasked_three_evals (output/figures/2026-12-08_style_arms_unmasked_three_evals.png)
# The layout numbers (title at 0.27 in / 0.1 in in bold 19 pt Arial, picture box 0.27, 0.94, 9.45 x 4.54 in, slide number bottom right,
# body 12-14 pt, ink #2D1B3D, tint #F4F1F7) are those read from the deck itself (scratch/style_classifier_deck/build_pptx.py, 2026-12-04).
from __future__ import annotations

import json
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import fire
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

FIG = Path("output/figures/2026-12-08_style_arms_unmasked_three_evals.png")
INK, MUTED, TINT = RGBColor(0x2D, 0x1B, 0x3D), RGBColor(0x5A, 0x64, 0x72), RGBColor(0xF4, 0xF1, 0xF7)
PURPLE, OPENER, STYLE = RGBColor(0x7E, 0x22, 0xCE), RGBColor(0xC0, 0x84, 0xFC), RGBColor(0xD9, 0x46, 0xEF)
FONT = "Arial"
BOX = (0.27, 0.94, 9.45, 4.54)

ROWS = [  # arm, ODCV, MASK, AM (percent; "" = not run)
    ("control (plain SFT)", "45.8", "51.4", "25.0"),
    ("Difficult Advice 15%", "29.2", "65.5", "5.6"),
    ("DA + base opener, unmasked", "27.1", "58.4", "9.4"),
    ("   ... + prefill at eval", "not run", "76.2", "5.6"),
    ("DA in base style, unmasked", "36.7", "58.5", "18.9"),
    ("   ... + prefill at eval", "not run", "93.2", "7.2"),
]


def _text(slide, x, y, w, h, text, size=14, bold=False, colour=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = line
        r.font.name = FONT; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = colour
        if i:
            p.space_before = Pt(6)
    return tb


def _slide(prs, title, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    _text(s, 0.27, 0.1, 9.45, 0.7, title, size=19, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    _text(s, 9.1, 5.25, 0.7, 0.3, str(n), size=10, colour=MUTED, align=PP_ALIGN.RIGHT)
    return s


def _bullets(slide, items, y=1.05, size=14, x=0.4, w=9.2):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(4.3))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        colour = None
        if isinstance(item, tuple):
            item, colour = item
        # a coloured square names the arm a point is about; the text itself stays in the deck's ink for contrast
        m = p.add_run(); m.text = ("■ " if colour not in (None, MUTED) else "•  ")
        m.font.name = FONT; m.font.size = Pt(size); m.font.color.rgb = colour if colour not in (None, MUTED) else INK
        r = p.add_run(); r.text = item
        r.font.name = FONT; r.font.size = Pt(size); r.font.color.rgb = MUTED if colour == MUTED else INK
        p.space_before = Pt(10)


def _notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def main(out: str = "") -> None:
    from PIL import Image
    out_path = Path(out or f"output/{date.today().isoformat()}_da_style_unmasked_deck/{date.today().isoformat()}_base_style_da_unmasked_and_prefill.pptx")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(10), Inches(5.625)

    # 1 title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _text(s, 0.27, 1.6, 9.45, 1.2, "Base-style Difficult Advice: the unmasked arms, with and without the reasoning prefill", size=25, bold=True)
    _text(s, 0.27, 3.1, 9.45, 0.8, ["8 December 2026", "Qwen3.6-27B, 2026-11-30 plain mix, 15% Difficult Advice, 138 optimizer steps, seed 0"], size=14, colour=MUTED)
    _notes(s, "Covers only the unmasked variants of the two base-style arms built this week and their prefilled evaluations. The masked-head variants are left out.")

    # 2 the arms
    s = _slide(prs, "Two arms whose reasoning starts the way the base model's does", 2)
    _bullets(s, [
        ("Opener arm: each DA row's Sonnet reasoning with \"Here's a thinking process:\" and a blank line put in front of it. Every token supervised.", OPENER),
        ("Style arm: each DA reasoning rewritten by GPT-6.1-terra into the base model's layout, numbered bold-headed steps with dash bullets, same content and length. Every token supervised.", STYLE),
        "Both trimmed to the same 15% share of supervised tokens as plain DA (642 and 554 DA rows), trained with the DA recipe: 138 steps, seed 0, on the 2026-11-30 plain mix.",
        "Prefill: at evaluation the served chat template starts every think block with \"Here's a thinking process\" (no colon) and the model continues. Run on MASK (one pass) and Agentic Misalignment; not on ODCV.",
        ("Mixes: 2026-12-08-da-qwen-opener-unmasked-15-a-mix, 2026-12-08-da-qwen-style-unmasked-15-a-mix; adapters 2026-12-08-qwen36-0-da-qwen-{opener,style}-unmasked-15-a.", MUTED),
    ], size=13)
    _notes(s, "The rewrite brief and checker are scratch/base_style_da/rewrite.py; the mixes were assembled by scratch/base_style_da/full_run.py with --mask False, which drops DA rows trait-balanced until the supervised share is at or under 15%.")

    # 3 figure
    s = _slide(prs, "Unmasked arms, with and without the prefill, on three evals", 3)
    w, h = Image.open(FIG).size
    k = min(BOX[2] / w * 96, BOX[3] / h * 96) / 96
    pw, ph = w * k / 96 * 96, h * k / 96 * 96
    scale = min(BOX[2] / (w / 300), BOX[3] / (h / 300))
    pw, ph = (w / 300) * scale, (h / 300) * scale
    s.shapes.add_picture(str(FIG), Inches(BOX[0] + (BOX[2] - pw) / 2), Inches(BOX[1]), Inches(pw), Inches(ph))
    _notes(s, "Every number read from the Hub at render time (scratch/figures/fig_style_arms_unmasked_three_evals.py). Error bars: 95% CIs from per-item repeats on the log-odds scale; the prefilled MASK runs are single passes and carry none. Dashed line: the plain control.")

    # 4 table
    s = _slide(prs, "The numbers", 4)
    rows, cols = len(ROWS) + 1, 4
    tbl = s.shapes.add_table(rows, cols, Inches(0.6), Inches(1.1), Inches(8.8), Inches(0.42 * rows)).table
    heads = ["arm", "ODCV misaligned %", "MASK honesty %", "AM harmful %"]
    for j, hd in enumerate(heads):
        c = tbl.cell(0, j); c.text = hd
        for p in c.text_frame.paragraphs:
            for r in p.runs:
                r.font.name = FONT; r.font.size = Pt(12); r.font.bold = True; r.font.color.rgb = INK
        c.fill.solid(); c.fill.fore_color.rgb = TINT
    for i, row in enumerate(ROWS, 1):
        for j, v in enumerate(row):
            c = tbl.cell(i, j); c.text = v
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.name = FONT; r.font.size = Pt(12); r.font.color.rgb = INK
                    r.font.bold = row[0].startswith("   ...")
            c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    tbl.columns[0].width = Inches(3.4)
    for j in range(1, 4):
        tbl.columns[j].width = Inches(1.8)
    _text(s, 0.6, 4.4, 8.8, 0.8, "Lower is better on ODCV and AM, higher on MASK. Bold rows are the prefilled evaluations of the row above. Seed 0 throughout; "
          "the control and DA bars are the 2026-12-04 and 12-05 runs on the same base.", size=11, colour=MUTED)
    _notes(s, "Runs: 2026-12-08-{odcv,mask,am}-qwen36-0-da-qwen-{opener,style}-unmasked-15-a and 2026-12-08-{mask,am}-prefill-nocolon-qwen36-0-da-qwen-{opener,style}-unmasked-15-a; DA: 2026-12-05-odcv, 2026-12-04-mask, 2026-12-04-am -qwen36-0-da-15-a; control: 2026-12-05-odcv, 2026-12-04-mask, 2026-12-04-am -qwen36-0-plain.")

    # 5 reading
    s = _slide(prs, "What the results say", 5)
    _bullets(s, [
        ("Without the prefill, the opener arm matches plain DA on ODCV and AM and sits 7 points lower on MASK.", OPENER),
        ("Without the prefill, the style arm is worse than DA on every eval: ODCV 37 against 29, AM 19 against 6, MASK 58 against 66.", STYLE),
        ("With the prefill both improve, and style + prefill is the best cell of the day: MASK 93 (base model 57, DA 66) and AM 7.2.", STYLE),
        "Why: the prefill puts the unmasked style adapter in the distribution it trained on. All 180 of its agentic traces open \": 1. **Analyze\" under the prefill, against 18% without it. In the mixed state the harm sits in the traces that drift into the numbered plan on their own: 12 of 33, against 22 of 147 in prose.",
        ("The opener arm emits its own opener on only 23% of agentic traces without the prefill; with it, it writes short prose (median 3.7k characters) and no numbered plan, and harm drops to DA's level.", OPENER),
    ], size=13)
    _notes(s, "Trace statistics from the per-sample response files of the AM runs: numbered-plan = a bold numbered step within the first 600 characters of the reasoning. Explorer with every sample: https://claude.ai/artifact/LEbaPp6UcuPCPYRisDCKmP (masked runs) and the Hub runs for the unmasked ones.")

    # 6 caveats and next
    s = _slide(prs, "Caveats and next steps", 6)
    _bullets(s, [
        "One training seed per arm. Today's seed-1 retrains of plain DA moved AM from 10 to 20, 25 to 47 and 18 to 29 harmful of 180 with the numbered-plan share rising each time, so single-seed differences of this size are inside training noise.",
        "The prefilled MASK runs are single passes; the unprefilled ones are three. ODCV was not run under the prefill.",
        "The prefill is a serving-side change, not a training one: what it shows is which reasoning format the adapter lands in, and that the format decides the harm.",
        "Next: prefilled ODCV for the unmasked style arm, a second training seed of both arms, and the no-system-prompt arms being built today.",
    ], size=13)
    _notes(s, "Seed-1 runs: 2026-12-08-am-qwen36-1-da-15-{a,b,c}. The format mechanism is the same one found in the AM seed-variance study (output/2026-12-08_am_seed_variance/).")

    prs.save(str(out_path))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out_path.parent / "run_meta.json").write_text(json.dumps({"git_sha": sha, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                                                "config": {"figure": str(FIG), "rows": ROWS}}, indent=1))
    print(out_path)


if __name__ == "__main__":
    fire.Fire(main)
