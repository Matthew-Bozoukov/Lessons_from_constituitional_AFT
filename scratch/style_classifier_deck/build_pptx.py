# ABOUTME: Converts the reasoning-style classifier deck (title + one figure per slide) into a .pptx built ON the team's "Extension Slides" file, so
# ABOUTME: every slide uses that deck's own layout, theme and title style. Run: see the command in the docstring (needs python-pptx, not in the repo env).
"""uv run --no-project --with python-pptx --with defusedxml --with lxml --with pillow python scratch/style_classifier_deck/build_pptx.py \
       --template <Extension Slides exported as .pptx> --slides_dir <folder of the Claude deck's slide .html files> [--out <file.pptx>]

The template is the Google Slides deck "Extension Slides" exported to .pptx (it is not in the repo: it is the team's working deck). Its
figure slides (title at the top left in bold 19 pt Arial, one picture under it, slide number bottom right, layout TITLE_AND_BODY of the
"DA modes" theme) are the style copied here: MODEL names one of them, and each new slide is a duplicate of it with the title and the picture
replaced. Every other slide of the template is removed from the output. Titles and speaker notes are read from the Claude deck's slide files
(<h2> and <aside>); the figures are the local PNGs in FIGURES, which are the files that deck shows.

Uses the pptx skill's add_slide.py / clean.py / validate.py (SKILL) for the package bookkeeping.
"""
import html
import json
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import fire

SKILL = Path.home() / ".claude/skills/synced/b16b81fc-c8a3-404e-a87d-dcc104cbf70c_691f83aa-9ab6-499f-aad7-b3a991bfa484/pptx"
MODEL = "slide37.xml"                      # a title + figure slide of the template ("Correction from last meeting: prefill does increase ...")
FIG = "output/2026-12-03_style_classifier_slides"
FIGURES = {  # slide file stem in the Claude deck -> the figure it shows
    "old": f"{FIG}/2026-12-03_da_modes_grid_earlier_adapters_step_01.png",
    "new": f"{FIG}/2026-12-03_da_modes_grid_new_adapters_step_01.png",
    "features": f"{FIG}/2026-12-03_style_classifier_key_features.png",
    "finalold": f"{FIG}/2026-12-03_da_modes_grid_style_row_only_earlier_adapters.png",
    "final": f"{FIG}/2026-12-03_da_modes_grid_style_row_only.png",
}
ORDER = ["old", "new", "features", "finalold", "final"]
EMU = 914400
BOX = (0.27, 0.94, 9.45, 4.54)             # the picture area of the model slide, inches: left, top, width, height


def _run(*args: str) -> str:
    out = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


def _png_size(path: Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def main(template: str, slides_dir: str, out: str = "") -> None:
    out_path = Path(out or f"output/{date.today().isoformat()}_style_classifier_deck/{date.today().isoformat()}_reasoning_style_classifier.pptx")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = out_path.parent / "unpacked"
    shutil.rmtree(work, ignore_errors=True)
    zipfile.ZipFile(template).extractall(work)
    new = [re.search(r"Created (ppt/slides/slide\d+\.xml)", _run(str(SKILL / "scripts/add_slide.py"), str(work) + "/", MODEL)).group(1) for _ in ORDER]
    pres = (work / "ppt/presentation.xml").read_text(encoding="utf-8")
    ids = re.findall(r"<p:sldId [^>]*/>", pres)
    pres = pres.replace("".join(ids), "".join(ids[-len(ORDER):]))                       # keep only the duplicates, in order
    assert pres.count("<p:sldId ") == len(ORDER)
    (work / "ppt/presentation.xml").write_text(pres, encoding="utf-8")
    notes = {}
    for k, (stem, slide) in enumerate(zip(ORDER, new), 1):
        src = (Path(slides_dir) / f"{stem}.html").read_text(encoding="utf-8")
        title = html.unescape(re.search(r"<h2[^>]*>(.*?)</h2>", src, re.S).group(1)).strip()
        notes[k] = html.unescape(re.sub(r"<[^>]+>", "", re.search(r"<aside>(.*?)</aside>", src, re.S).group(1))).strip()
        png = Path(FIGURES[stem])
        media = f"2026-12-04_style_deck_{k}.png"  # dated: the naming lint reads every figure literal
        shutil.copy(png, work / "ppt/media" / media)
        rels = work / "ppt/slides/_rels" / (Path(slide).name + ".rels")
        r = rels.read_text(encoding="utf-8")
        assert len(re.findall(r'Target="\.\./media/[^"]+"', r)) == 1
        rels.write_text(re.sub(r'Target="\.\./media/[^"]+"', f'Target="../media/{media}"', r), encoding="utf-8")
        x = (work / slide).read_text(encoding="utf-8")
        # the title: one bold run in the model slide's own run formatting, in place of its three runs
        x, n = re.subn(r"(<a:buNone/></a:pPr>)(?:<a:r>.*?</a:r>)+(<a:endParaRPr/>)",
                       lambda m: f'{m.group(1)}<a:r><a:rPr b="1" lang="en" sz="1900"/><a:t>{html.escape(title, quote=False)}</a:t></a:r>{m.group(2)}', x, count=1, flags=re.S)
        assert n == 1, slide
        w, h = _png_size(png)
        scale = min(BOX[2] / w, BOX[3] / h)
        cx, cy = round(w * scale * EMU), round(h * scale * EMU)
        left, top = round((BOX[0] + (BOX[2] - w * scale) / 2) * EMU), round(BOX[1] * EMU)
        pic = re.search(r"<p:pic>.*?</p:pic>", x, re.S).group(0)
        fixed = re.sub(r'<a:off x="-?\d+" y="-?\d+"/><a:ext cx="\d+" cy="\d+"/>', f'<a:off x="{left}" y="{top}"/><a:ext cx="{cx}" cy="{cy}"/>', pic, count=1)
        fixed = re.sub(r'descr="[^"]*"', f'descr="{html.escape(title, quote=True)}"', fixed, count=1)
        assert fixed != pic
        (work / slide).write_text(x.replace(pic, fixed), encoding="utf-8")
    print(_run(str(SKILL / "scripts/clean.py"), str(work) + "/").strip().splitlines()[-1])
    bare = out_path.with_suffix(".nonotes.pptx")
    bare.unlink(missing_ok=True)
    with zipfile.ZipFile(bare, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(work.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(work).as_posix())
    from pptx import Presentation   # speaker notes: python-pptx makes each notes slide from the template's notes master

    deck = Presentation(str(bare))
    assert len(deck.slides) == len(ORDER)
    for k, slide in enumerate(deck.slides, 1):
        slide.notes_slide.notes_text_frame.text = notes[k]
    deck.save(str(out_path))
    bare.unlink()
    shutil.rmtree(work)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out_path.parent / "run_meta.json").write_text(json.dumps({"git_sha": sha, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "config": {
        "template": "Google Slides deck 'Extension Slides' exported to .pptx", "model_slide": MODEL, "figures": FIGURES, "order": ORDER, "slides_dir": slides_dir},
        "command": "uv run --no-project --with python-pptx --with defusedxml --with lxml --with pillow python scratch/style_classifier_deck/build_pptx.py --template <pptx> --slides_dir <dir>"}, indent=2))
    print(out_path)


if __name__ == "__main__":
    fire.Fire(main)
