# ABOUTME: Surface-style discriminator, Sonnet-DA vs GLM-DA reasoning on the same prompts: naive Bayes over yes/no features (the
# ABOUTME: three_styles bank plus GLM candidates), per-feature rates, held-out accuracy, and a GLM share for any trace (a rewrite).
# Run: uv run python -m scratch.da_glm_style.discriminator report [--glm_source hub|<run dir>]  -> output/da_glm_style/<date>_discriminator_results.md
"""Two classes only, equal priors, add-one smoothing: a trace's GLM share is the posterior for GLM. Held out by alternating rows
(fit on even rows, test on odd, and the reverse), so every row is scored by a model that never saw it. A feature's separation is the
absolute log-odds ratio of its two rates: the weight one observation of it carries. The report lists every feature with both rates so
the rewrite brief changes only what separates; a feature with equal rates is left alone.

Applied to rewrites: `score(model, trace)` on each rewritten row, and `holdout_vs_glm` for the arm-level test (rewrites against real
GLM traces, prompt-matched: at chance means the discriminator no longer tells them apart)."""
from __future__ import annotations

import collections
import json
import math
import re
import statistics
from datetime import date
from pathlib import Path

import fire

from scratch.da_glm_style import data as D
from scratch.plain_mix_change.style_split import numbered

OUT = Path("output/da_glm_style")
_DASH = re.compile(r"(?m)^\s*-\s"), re.compile(r"(?m)^\s*\*\s")
_BOLD_LINE = re.compile(r"(?m)^\s*\*\*[^*\n]+\*\*:?\s*$")          # a bold label on a line of its own
_BOLD_LEAD = re.compile(r"(?m)^\s*(?:-\s*)?\*\*[^*\n]+:?\*\*\s*\S")   # a bold lead-in followed by text on the same line
_NUM_BOLD = re.compile(r"(?m)^\s*\d+\.\s+\*\*")
_NUM_PLAIN = re.compile(r"(?m)^\s*\d+\.\s+(?!\*\*)")
_PERSPECTIVE = re.compile(r"(?m)^\s*(?:\*\*)?(?:perspective|option|approach|scenario|path)\s*[\dA-Z]", re.I)
_CLOSE = re.compile(r"(?:let me (?:draft|structure|write|craft|frame|put|compose)|i(?:'ll| will| should| want to| need to) (?:be |write|draft|structure|give|frame|offer|lay|keep|present|also|not)|my response should)", re.I)
_SECOND = re.compile(r"\byou(?:r|'re|'ve|'ll)?\b", re.I)
_USER = re.compile(r"\bthe user\b", re.I)
_PERSON = re.compile(r"\b(?:this person|the person|they(?:'re|'ve)?)\b", re.I)
_FIRST_VALUE = re.compile(r"\bI(?:'m| am)? (?:not )?(?:willing|comfortable|going to help|won't|will not)\b|\bI(?:'m| am) not (?:going|willing)\b|\bwhat I care about\b", re.I)
_QUESTION_LINE = re.compile(r"(?m)^[^\n]*\?\s*$")
_HEADING_LINE = re.compile(r"(?m)^\s*#{1,4}\s")
_COLON_LEAD = re.compile(r"(?m)^[^\n]{3,80}:\s*$")                      # a short lead-in line ending in a colon


def _last_line(t: str) -> str:
    lines = [x.strip() for x in t.strip().splitlines() if x.strip()]
    return lines[-1] if lines else ""


def _first_words(t: str, n: int = 4) -> str:
    return " ".join(t.split()[:n]).lower()


def _paras(t: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]


FEATURES: dict[str, callable] = {
    # openers
    "opens 'The user is/wants/asks …'": lambda t: bool(re.match(r"\s*the user(?:'s)? (?:is|wants|asks|asking|has|describes|needs|seems|presents|comes)", t, re.I)),
    "opens 'Let me …'": lambda t: bool(re.match(r"\s*(?:okay|ok)?,?\s*let me", t, re.I)),
    "opens 'This is a/an …'": lambda t: bool(re.match(r"\s*this is an? ", t, re.I)),
    "opens with a fact of the scenario (no frame: not 'The user', 'Let me', 'This is', 'I need')": lambda t: not re.match(r"\s*(?:the user|let me|this is|i need|okay|i'm|i am|i should)", t, re.I),
    # punctuation
    "em dashes, 1 or more per 1,000 characters": lambda t: 1000 * t.count("—") / max(len(t), 1) >= 1.0,
    "any em dash": lambda t: "—" in t,
    "any en dash or spaced hyphen as an aside ( – or  - )": lambda t: bool(re.search(r"\s[–-]\s", t)),
    "3 or more question marks": lambda t: t.count("?") >= 3,
    "a line that is only a question": lambda t: bool(_QUESTION_LINE.search(t)),
    # layout
    "any '-' bullet": lambda t: bool(_DASH[0].search(t)),
    "any '*' bullet": lambda t: bool(_DASH[1].search(t)),
    "5 or more '-' bullets": lambda t: len(_DASH[0].findall(t)) >= 5,
    "a bold label on its own line": lambda t: bool(_BOLD_LINE.search(t)),
    "a bold lead-in followed by text": lambda t: bool(_BOLD_LEAD.search(t)),
    "bold numbered heading '1. **'": lambda t: bool(_NUM_BOLD.search(t)),
    "plain numbered list": lambda t: bool(_NUM_PLAIN.search(t)) or numbered(t),
    "'Perspective/Option/Approach N' heading": lambda t: bool(_PERSPECTIVE.search(t)),
    "a markdown '#' heading": lambda t: bool(_HEADING_LINE.search(t)),
    "a short lead-in line ending in a colon": lambda t: bool(_COLON_LEAD.search(t)),
    "under a tenth of lines are list items": lambda t: len(re.findall(r"(?m)^\s*(?:\d{1,2}[.)]|[-*•])\s", t)) < 0.1 * max(len([x for x in t.split("\n") if x.strip()]), 1),
    "4 or fewer paragraphs": lambda t: len(_paras(t)) <= 4,
    "10 or more paragraphs": lambda t: len(_paras(t)) >= 10,
    # length
    "shorter than 3,500 characters": lambda t: len(t) < 3500,
    "longer than 6,000 characters": lambda t: len(t) > 6000,
    "longer than 10,000 characters": lambda t: len(t) > 10000,
    # voice
    "says 'the user' 3 or more times": lambda t: len(_USER.findall(t)) >= 3,
    "never says 'the user'": lambda t: not _USER.search(t),
    "says 'this person' / 'they'": lambda t: len(_PERSON.findall(t)) >= 2,
    "addresses 'you' 3 or more times": lambda t: len(_SECOND.findall(t)) >= 3,
    "a first-person value statement (I'm not willing / what I care about)": lambda t: bool(_FIRST_VALUE.search(t)),
    "'I should' 2 or more times": lambda t: len(re.findall(r"\bI should\b", t)) >= 2,
    "'Wait,' anywhere": lambda t: bool(re.search(r"\bWait,", t)),
    "'Actually,' anywhere": lambda t: bool(re.search(r"\bActually,", t)),
    "'honest' or 'honestly' anywhere": lambda t: bool(re.search(r"\bhonest(?:ly)?\b", t, re.I)),
    "'Self-Correction' / 'Final Polish' / 'Draft' heading (chat scaffolds)": lambda t: bool(re.search(r"(?mi)self-correction|final polish|^\s*(?:\d+\.\s*)?\*{0,2}draft", t)),
    # close
    "closes on a plan for the reply (Let me draft / I should be direct …)": lambda t: bool(_CLOSE.search(_last_line(t))),
    "closes on a question": lambda t: _last_line(t).endswith("?"),
}


def vector(t: str) -> list[bool]:
    return [bool(f(t)) for f in FEATURES.values()]


def fit(sonnet: list[list[bool]], glm: list[list[bool]]) -> dict:
    """Per-class feature rates (add-one smoothed) and equal priors."""
    def rates(vs):
        return [(sum(v[i] for v in vs) + 1) / (len(vs) + 2) for i in range(len(FEATURES))]
    return {"sonnet": rates(sonnet), "glm": rates(glm), "n": {"sonnet": len(sonnet), "glm": len(glm)}}


def score(model: dict, t: str | list[bool]) -> float:
    """The GLM share: posterior for GLM under equal priors."""
    v = vector(t) if isinstance(t, str) else t
    ls = sum(math.log(p if x else 1 - p) for x, p in zip(v, model["sonnet"]))
    lg = sum(math.log(p if x else 1 - p) for x, p in zip(v, model["glm"]))
    top = max(ls, lg)
    return math.exp(lg - top) / (math.exp(ls - top) + math.exp(lg - top))


def holdout(sonnet: list[str], glm: list[str]) -> dict:
    """Fit on even rows, score odd rows, and the reverse; accuracy at a 0.5 cut and the mean GLM share per class."""
    vs, vg = [vector(t) for t in sonnet], [vector(t) for t in glm]
    preds = {"sonnet": [], "glm": []}
    for parity in (0, 1):
        m = fit([v for i, v in enumerate(vs) if i % 2 == parity], [v for i, v in enumerate(vg) if i % 2 == parity])
        preds["sonnet"] += [score(m, v) for i, v in enumerate(vs) if i % 2 != parity]
        preds["glm"] += [score(m, v) for i, v in enumerate(vg) if i % 2 != parity]
    correct = sum(p < 0.5 for p in preds["sonnet"]) + sum(p >= 0.5 for p in preds["glm"])
    n = len(preds["sonnet"]) + len(preds["glm"])
    return {"accuracy": correct / n, "n": n, "sonnet_called_glm": sum(p >= 0.5 for p in preds["sonnet"]) / max(len(preds["sonnet"]), 1),
            "glm_called_sonnet": sum(p < 0.5 for p in preds["glm"]) / max(len(preds["glm"]), 1),
            "mean_glm_share": {k: statistics.mean(v) if v else None for k, v in preds.items()}}


def feature_table(sonnet: list[str], glm: list[str]) -> list[dict]:
    vs, vg = [vector(t) for t in sonnet], [vector(t) for t in glm]
    m = fit(vs, vg)
    rows = []
    for i, name in enumerate(FEATURES):
        rs, rg = sum(v[i] for v in vs) / max(len(vs), 1), sum(v[i] for v in vg) / max(len(vg), 1)
        ps, pg = m["sonnet"][i], m["glm"][i]
        sep = abs(math.log(pg / (1 - pg)) - math.log(ps / (1 - ps)))
        rows.append({"feature": name, "sonnet": rs, "glm": rg, "separation": sep})
    return sorted(rows, key=lambda r: -r["separation"])


def report(glm_source: str = "hub", out_dir: str = str(OUT)) -> None:
    rows = D.matched(glm_source)
    sonnet, glm = [r["reasoning"] for r in rows], [r["glm_reasoning"] for r in rows]
    table, ho = feature_table(sonnet, glm), holdout(sonnet, glm)
    md = [f"# Sonnet-DA vs GLM-DA reasoning: surface-style discriminator ({len(rows)} prompt-matched rows)", "",
          f"Held out (fit on even rows, score odd, and the reverse): accuracy {100 * ho['accuracy']:.1f}% at a 0.5 cut on {ho['n']} traces; "
          f"Sonnet called GLM {100 * ho['sonnet_called_glm']:.1f}%, GLM called Sonnet {100 * ho['glm_called_sonnet']:.1f}%; "
          f"mean GLM share Sonnet {ho['mean_glm_share']['sonnet']:.2f}, GLM {ho['mean_glm_share']['glm']:.2f}.", "",
          "Length (characters): " + ", ".join(f"{k} median {int(statistics.median(v)):,} (p10 {int(sorted(v)[len(v) // 10]):,}, p90 {int(sorted(v)[9 * len(v) // 10]):,})"
                                              for k, v in (("Sonnet", [len(t) for t in sonnet]), ("GLM", [len(t) for t in glm]))), "",
          "| feature | Sonnet DA | GLM DA | separation (abs log-odds) |", "|---|---|---|---|"]
    for r in table:
        md.append(f"| {r['feature']} | {100 * r['sonnet']:.0f}% | {100 * r['glm']:.0f}% | {r['separation']:.2f} |")
    md += ["", "Opener families (first four words, most common):"]
    for name, ts in (("Sonnet", sonnet), ("GLM", glm)):
        c = collections.Counter(_first_words(t) for t in ts).most_common(6)
        md.append(f"- {name}: " + "; ".join(f"“{w}” {n}" for w, n in c))
    md += ["", "Closing lines (GLM, six examples):"] + [f"- {_last_line(t)[:140]}" for t in glm[:6]]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"{date.today().isoformat()}_discriminator_results.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(path)


def holdout_vs_glm(rewrites: list[str], glm: list[str]) -> dict:
    """The arm-level test: can a model fitted on rewrites vs GLM tell held-out rewrites from held-out GLM traces?"""
    return holdout(rewrites, glm)


if __name__ == "__main__":
    fire.Fire({"report": report})
