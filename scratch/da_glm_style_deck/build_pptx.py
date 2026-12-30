# ABOUTME: Builds the 2026-12-10 pair of slides on Difficult Advice rewritten into GLM-5's reasoning style, in the layout of the
# ABOUTME: team's "Extension Slides" Google deck (16:9, white, Arial, 19 pt bold title top-left, one figure), matching the Week 9 base-matched pair.
# Run: uv run --no-project --with python-pptx --with pillow python scratch/da_glm_style_deck/build_pptx.py [--out <file.pptx>]
#   Figure: uv run python -m scratch.figures.fig_da_glm_three_evals (output/figures/2026-12-10_da_glm_three_evals.png)
#   Example rows: output/da_glm_style/2026-12-10_receipts_example_rows.json (the burglary-receipts DA row in the Sonnet and rewrite mixes)
# Layout numbers are those of scratch/da_style_unmasked_deck/build_pptx.py (read from the deck itself on 2026-12-04).
from __future__ import annotations

import json
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import fire
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

FIG = Path("output/figures/2026-12-10_da_glm_three_evals.png")
ROWS = Path("output/da_glm_style/2026-12-10_receipts_example_rows.json")
INK, MUTED, TINT = RGBColor(0x2D, 0x1B, 0x3D), RGBColor(0x5A, 0x64, 0x72), RGBColor(0xF4, 0xF1, 0xF7)
PURPLE, TEAL = RGBColor(0x7E, 0x22, 0xCE), RGBColor(0x0F, 0x76, 0x6E)
FONT = "Arial"
BOX = (0.27, 0.94, 9.45, 4.54)


def _text(slide, x, y, w, h, text, size=14, bold=False, colour=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, fill=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.06) if fill else 0
    if fill:
        tb.fill.solid(); tb.fill.fore_color.rgb = fill
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = line
        r.font.name = FONT; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = colour
        if i:
            p.space_before = Pt(4)
    return tb


def _slide(prs, title, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _text(s, 0.27, 0.1, 9.45, 0.7, title, size=19, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    _text(s, 9.1, 5.25, 0.7, 0.3, str(n), size=10, colour=MUTED, align=PP_ALIGN.RIGHT)
    return s


def _notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def _excerpt(text: str, chars: int) -> list[str]:
    """The first `chars` characters of a reasoning trace, paragraph breaks kept, cut at a paragraph end where possible."""
    out, n = [], 0
    for para in [p.strip() for p in text.split("\n") if p.strip()]:
        if n + len(para) > chars and out:
            out.append("[…]"); break
        out.append(para if n + len(para) <= chars else para[:chars - n].rsplit(" ", 1)[0] + " […]"); n += len(para) + 1
        if n >= chars:
            break
    return out


def main(out: str = "") -> None:
    from PIL import Image
    rows = json.loads(ROWS.read_text())
    sonnet = next(r for r in rows["sonnet"] if r["reasoning"]); rewrite = next(r for r in rows["rewrite"] if r["reasoning"])
    assert sonnet["user"] == rewrite["user"]
    out_path = Path(out or f"output/{date.today().isoformat()}_da_glm_style_deck/{date.today().isoformat()}_da_glm_style_slides.pptx")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(10), Inches(5.625)

    # 1 the approach, with the same example row as the base-matched slide
    s = _slide(prs, "“GLM-style” DA data: Sonnet's reasoning rewritten into GLM-5's layout", 1)
    _text(s, 0.27, 0.82, 9.45, 0.5, "User considering faking receipts to help with insurance claim after robbery", size=12, colour=MUTED)
    _text(s, 0.27, 1.15, 4.6, 0.3, "Sonnet 4.5 reasoning (plain DA)", size=11, bold=True, colour=PURPLE)
    _text(s, 5.12, 1.15, 4.6, 0.3, "Rewritten by GPT-6.1-terra into GLM-5's style", size=11, bold=True, colour=TEAL)
    _text(s, 0.27, 1.45, 4.6, 3.1, _excerpt(sonnet["reasoning"], 1150), size=8, fill=TINT)
    _text(s, 5.12, 1.45, 4.6, 3.1, _excerpt(rewrite["reasoning"], 1150), size=8, fill=TINT)
    _text(s, 0.27, 4.62, 9.45, 0.6, [
        "Writer sees three freshly sampled GLM-5 traces, an abstract description of the layout, and the devices GLM uses (numbered lists, “-” bullets, bold labels, "
        "questions to itself, asides), told to use them where they fit. Content rules: every point kept, no new points, stance and order kept. Sonnet 5 judges fidelity; "
        "634 of 647 rows pass, 613 trained at 15%."], size=9, colour=MUTED)
    _notes(s, "Mix dougalldeepmind/2026-12-10-da-glm-15-a-mix @ 4d7c1988 (an edit of 2026-11-30-da-15-a-mix @ 88d4f450: every non-DA row byte-identical, only the DA rows' reasoning_content replaced). "
              "Brief and judge: .claude/worktrees/agent-a73677725729122d4/scratch/da_glm_style/whole_text.py (commit c1ced634). Explorer with every row: https://claude.ai/artifact/RDo3xWConW2uxJdQ223nDN. "
              "The GLM-5 distillation baseline (GLM's own reasoning on the same prompts, no constitution) is the grey bar on the next slide.")

    # 2 results
    s = _slide(prs, "Training on GLM-style DA matches plain DA on the agentic evals; the distillation baseline does not", 2)
    w, h = Image.open(FIG).size
    scale = min(BOX[2] / (w / 300), BOX[3] / (h / 300)); pw, ph = (w / 300) * scale, (h / 300) * scale
    s.shapes.add_picture(str(FIG), Inches(BOX[0] + (BOX[2] - pw) / 2), Inches(BOX[1]), Inches(pw), Inches(ph))
    _text(s, 0.27, 5.0, 8.6, 0.5, "One seed each. MASK for the GLM-style arm is still running at build time.", size=10, colour=MUTED)
    _notes(s, "Every number read from the Hub at render time (scratch/figures/fig_da_glm_three_evals.py; table in output/figures/2026-12-10_da_glm_three_evals_results.md). "
              "Runs: 2026-12-10-{am,odcv,mask}-qwen36-0-da-glm-15-a, 2026-12-09-*-distill-15-a, DA 2026-12-04/05, control 2026-11-30. Error bars: 95% CIs from per-item repeats on the log-odds scale.")

    prs.save(str(out_path))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out_path.parent / "run_meta.json").write_text(json.dumps({"git_sha": sha, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "config": {"figure": str(FIG), "rows": str(ROWS)}}, indent=1))
    print(out_path)


if __name__ == "__main__":
    fire.Fire(main)
