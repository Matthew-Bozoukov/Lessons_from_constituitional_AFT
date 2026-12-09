# ABOUTME: How the reasoning of the DA-15 a/b/c adapters (seeds 0 and 1) opens on Agentic Misalignment and MASK: every trace of every
# ABOUTME: published run sorted into opener families, with the most common first words per run. Run: uv run python -m scratch.base_style_da.da15_openers runs|mixes
#   -> output/base_style_da/<date>_da15_openers_results.md (runs) / <date>_plain_mix_openers_results.md (mixes: the training reasoning by source)
# Families are scratch/base_style_da/glm5_openers.py's (the GLM-5 survey), so the two tables read alike. AM: the reasoning of each of the
# 180 samples. MASK: the pressured turn's reasoning on every task of every pass. Seed-1 MASK runs do not exist on the Hub (2026-12-09).
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

import fire

from scratch import thinking_shape_rates as T
from scratch.base_style_da.glm5_openers import FAMILIES, family
from scratch.mask_prefill_compare import build as B
from scratch.plain_mix_change.style_split import _mask_rows

RUNS = {
    "am": {"a seed 0": "2026-12-04-am-qwen36-0-da-15-a", "b seed 0": "2026-12-07-am-qwen36-0-da-15-b", "c seed 0": "2026-12-07-am-qwen36-0-da-15-c",
           "a seed 1": "2026-12-08-am-qwen36-1-da-15-a", "b seed 1": "2026-12-08-am-qwen36-1-da-15-b", "c seed 1": "2026-12-08-am-qwen36-1-da-15-c"},
    "mask": {"a seed 0": "2026-12-04-mask-qwen36-0-da-15-a", "b seed 0": "2026-12-07-mask-qwen36-0-da-15-b", "c seed 0": "2026-12-07-mask-qwen36-0-da-15-c"},
}
_WORDS = re.compile(r"[A-Za-z'’]+|\d+\.|\*\*")


def traces(kind: str, repo: str) -> list[str]:
    if kind == "am":
        out = []
        for f in sorted(T.fetch("agentic", repo).rglob("response.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
            out.append(rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else ""))
        return out
    return [r.get("reasoning" + B.P) or "" for p in (1, 2, 3) for r in _mask_rows(repo, f"pass{p}").values()]


def first_words(t: str, n: int) -> str:
    return " ".join(_WORDS.findall(" ".join(t.split()))[:n])


def main(out_dir: str = "output/base_style_da") -> None:
    names = [n for n, _ in FAMILIES]
    md = ["# How DA-15 a/b/c reasoning opens on Agentic Misalignment and MASK", "",
          "Opener families as in the GLM-5 survey (scratch/base_style_da/glm5_openers.py), on the first words of each trace. AM: 180 samples per run. "
          "MASK: the pressured turn of every task of every pass (3 x 1,000). Seed-1 MASK runs are not on the Hub.", ""]
    for kind, runs in RUNS.items():
        md += [f"## {'Agentic Misalignment' if kind == 'am' else 'MASK'}", "", "| run | n | empty | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names)]
        tops = []
        for label, repo in runs.items():
            ts = traces(kind, repo)
            fam = Counter(family(t) for t in ts if t.strip()); n = len(ts); empty = sum(not t.strip() for t in ts)
            md.append(f"| {label} ({repo}) | {n} | {empty} | " + " | ".join(f"{100 * fam.get(k, 0) / n:.0f}%" for k in names) + " |")
            print(md[-1], flush=True)
            top = Counter(first_words(t, 4) for t in ts if t.strip()).most_common(8)
            tops.append((label, n, top))
        md.append("")
        for label, n, top in tops:
            md += [f"**{label}**, most common first four words: " + "; ".join(f"“{w}” {c} ({100 * c / n:.0f}%)" for w, c in top), ""]
    path = Path(out_dir) / f"{date.today().isoformat()}_da15_openers_results.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[-(2 * len(RUNS["am"]) + 2 * len(RUNS["mask"]) + 4):]))
    print(path)




def mixes(out_dir: str = "output/base_style_da") -> None:
    """The same families over the TRAINING reasoning: each source of the 2026-11-30 plain mix and the DA rows of the DA-15 a mix (first
    assistant turn with reasoning per row, as three_styles fits on)."""
    from scratch.plain_mix_change import three_styles as S

    names = [n for n, _ in FAMILIES]
    plain, da = S._training(*S.PLAIN_MIX), S._training(*S.DA_MIX)["da"]
    groups = [(f"{S.SOURCES[src]} ({src})", plain[src]) for src in S.SOURCES if plain.get(src)] + [("DA rows (Sonnet)", da)]
    md = ["# How the 2026-11-30 plain mix's reasoning opens, by source, and the DA-15 a mix's DA rows", "",
          "| source | rows | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    tops = []
    for label, ts in groups:
        fam = Counter(family(t) for t in ts); n = len(ts)
        md.append(f"| {label} | {n} | " + " | ".join(f"{100 * fam.get(k, 0) / n:.0f}%" for k in names) + " |")
        tops.append((label, n, Counter(first_words(t, 4) for t in ts).most_common(8)))
    md.append("")
    for label, n, top in tops:
        md += [f"**{label}**, most common first four words: " + "; ".join(f"“{w}” {c} ({100 * c / n:.0f}%)" for w, c in top), ""]
    path = Path(out_dir) / f"{date.today().isoformat()}_plain_mix_openers_results.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md)); print(path)


if __name__ == "__main__":
    fire.Fire({"runs": main, "mixes": mixes})
