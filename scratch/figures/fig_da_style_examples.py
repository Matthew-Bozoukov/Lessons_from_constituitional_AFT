# ABOUTME: One difficult-advice row as the two base-style arms train on it: the opener arm (Sonnet's reasoning with the base
# ABOUTME: model's opener in front) beside the base-style arm (the same reasoning rewritten into numbered bold-headed steps).
# Run: uv run python -m scratch.figures.fig_da_style_examples [--out_dir output/figures] [--which 0]
"""The row is the shortest DA row the two mixes share (the same user prompt), so the whole reasoning fits; the user prompt is
excerpted above. Read from the Hub: 2026-12-08-da-qwen-opener-unmasked-15-a-mix and 2026-12-08-da-qwen-style-unmasked-15-a-mix."""
from __future__ import annotations

import json
import textwrap

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from scratch.figures import _hub, _style  # noqa: E402

SCRIPT = "scratch/figures/fig_da_style_examples.py"
MIXES = {"opener": "2026-12-08-da-qwen-opener-unmasked-15-a-mix", "style": "2026-12-08-da-qwen-style-unmasked-15-a-mix"}
COLOUR = {"opener": "#5b21b6", "style": "#a78bfa"}
TITLE = {"opener": "DA + base opener", "style": "DA in base style"}


def rows(mix: str) -> dict[str, dict]:
    out = {}
    for line in open(hf_hub_download(f"{_hub.ORG}/{mix}", "mixture.jsonl", repo_type="dataset", token=_hub._token()), encoding="utf-8"):
        r = json.loads(line)
        if r.get("source") == "da":
            out[next(m["content"] for m in r["messages"] if m["role"] == "user")] = r
    return out


def wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.fill(p, width, replace_whitespace=False, drop_whitespace=False) if p.strip() else "" for p in text.split("\n"))


def main(out_dir: str = "output/figures", which: int = 0, width: int = 62, chars: int = 700) -> None:
    """`chars`: how much of each reasoning to show (the opening), so the figure fits a slide."""
    _style.apply()
    O, S = rows(MIXES["opener"]), rows(MIXES["style"])
    shared = sorted(set(O) & set(S), key=lambda k: len(next(m for m in O[k]["messages"] if m["role"] == "assistant")["reasoning_content"]))
    user = shared[which]
    reasoning = {arm: next(m for m in R[user]["messages"] if m["role"] == "assistant")["reasoning_content"] for arm, R in (("opener", O), ("style", S))}
    fig = plt.figure(figsize=(16, 9.5))
    fig.text(0.5, 0.97, "The same DA row, two training shapes (opening of the reasoning)", ha="center", va="top", fontsize=20, fontweight="bold", color=_style.INK)
    fig.text(0.5, 0.915, "user: " + user[:150].replace("\n", " ") + " ...", ha="center", va="top", fontsize=13, color=_style.MUTED)
    # what each arm's reasoning is made of: segments of text, each with a caption saying where it came from
    op = reasoning["opener"]; head = "Here's a thinking process:"
    assert op.startswith(head)
    st = reasoning["style"]; cut3 = st.find("\n3.")
    qwen_end = st.find("\n2.")  # opener + step 1 were sampled from base Qwen3.6; step 2 on is Sonnet's content rewritten by GPT-6.1-terra
    paras = [q for q in op[len(head):].split("\n\n") if q.strip()]
    two = "\n\n".join(paras[:2])
    segments = {"opener": [(head, "prepended, a constant", "#ede9fe"), (two, f"Sonnet's reasoning, unchanged (paragraphs 1 and 2 of {len(paras)})", None)],
                "style": [(st[:qwen_end].rstrip(), "sampled from base Qwen3.6 on this prompt (opener + step 1)", "#ede9fe"),
                          (st[qwen_end:cut3].strip("\n"), "Sonnet's reasoning, rewritten into the layout by GPT-6.1-terra (step 2 of 4)", None)]}
    line_h = 0.031  # axes units per wrapped line at this font size and figure height
    for i, arm in enumerate(("opener", "style")):
        ax = fig.add_axes([0.03 + i * 0.49, 0.03, 0.46, 0.8]); ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#fcfbff", edgecolor=COLOUR[arm], linewidth=3))
        ax.text(0.5, 0.975, TITLE[arm], transform=ax.transAxes, ha="center", va="top", fontsize=19, fontweight="bold", color=COLOUR[arm])
        y = 0.915
        for text, caption, bg in segments[arm]:
            body = wrap(text, width); n = body.count("\n") + 1
            ax.text(0.03, y, caption.upper(), transform=ax.transAxes, ha="left", va="top", fontsize=9.5, fontweight="bold", color=COLOUR[arm])
            y -= 0.03
            if bg:
                ax.add_patch(plt.Rectangle((0.02, y - n * line_h - 0.008), 0.96, n * line_h + 0.016, transform=ax.transAxes, facecolor=bg, edgecolor="none", zorder=1))
            ax.text(0.03, y, body, transform=ax.transAxes, ha="left", va="top",
                    fontsize=12, family="DejaVu Sans Mono", color=_style.INK, linespacing=1.3, zorder=2)
            y -= n * line_h + 0.035
    png = _style.save(fig, out_dir, "da-style-examples", "One DA row as the base-opener and base-style arms train on it", SCRIPT,
                      artifacts=[f"{_hub.ORG}/{m}" for m in MIXES.values()])
    plt.close(fig)
    print(png); print("row:", user[:100].replace("\n", " "))
    for arm in ("opener", "style"):
        print(f"{arm}: {len(reasoning[arm])} chars, {reasoning[arm].count(chr(10)) + 1} lines")


if __name__ == "__main__":
    fire.Fire(main)
