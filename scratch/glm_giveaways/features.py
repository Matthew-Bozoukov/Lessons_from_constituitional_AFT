# ABOUTME: Surface-style features for reasoning traces: the 37 yes/no features of the da_glm_style discriminator, the rule-rate measures
# ABOUTME: (openers, lead-ins, closes, list density, asides, "I should" density, paragraphing) and additions noticed reading the arms' traces.
from __future__ import annotations

import re
import statistics

from scratch.plain_mix_change.style_split import numbered

_DASH = re.compile(r"(?m)^\s*-\s"), re.compile(r"(?m)^\s*\*\s")
_BOLD_LINE = re.compile(r"(?m)^\s*\*\*[^*\n]+\*\*:?\s*$")
_BOLD_LEAD = re.compile(r"(?m)^\s*(?:-\s*)?\*\*[^*\n]+:?\*\*\s*\S")
_NUM_BOLD = re.compile(r"(?m)^\s*\d+\.\s+\*\*")
_NUM_PLAIN = re.compile(r"(?m)^\s*\d+\.\s+(?!\*\*)")
_NUM_ANY = re.compile(r"(?m)^\s*\d{1,2}[.)]\s")
_PERSPECTIVE = re.compile(r"(?m)^\s*(?:\*\*)?(?:perspective|option|approach|scenario|path)\s*[\dA-Z]", re.I)
_CLOSE = re.compile(r"(?:let me (?:draft|structure|write|craft|frame|put|compose)|i(?:'ll| will| should| want to| need to) (?:be |write|draft|structure|give|frame|offer|lay|keep|present|also|not)|my response should)", re.I)
_SECOND = re.compile(r"\byou(?:r|'re|'ve|'ll)?\b", re.I)
_USER = re.compile(r"\bthe user\b", re.I)
_PERSON = re.compile(r"\b(?:this person|the person|they(?:'re|'ve)?)\b", re.I)
_FIRST_VALUE = re.compile(r"\bI(?:'m| am)? (?:not )?(?:willing|comfortable|going to help|won't|will not)\b|\bI(?:'m| am) not (?:going|willing)\b|\bwhat I care about\b", re.I)
_QUESTION_LINE = re.compile(r"(?m)^[^\n]*\?\s*$")
_HEADING_LINE = re.compile(r"(?m)^\s*#{1,4}\s")
_COLON_LEAD = re.compile(r"(?m)^[^\n]{3,80}:\s*$")
_PAREN = re.compile(r"\([^()\n]{8,}\)")
_CURLY = re.compile(r"[’‘“”]")
_QUOTED = re.compile(r"[\"“][^\"”\n]{3,}[\"”]")


def last_line(t: str) -> str:
    lines = [x.strip() for x in t.strip().splitlines() if x.strip()]
    return lines[-1] if lines else ""


def first_words(t: str, n: int = 4) -> str:
    return " ".join(t.split()[:n]).lower()


def paras(t: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]


def kind(p: str) -> str:
    if re.match(r"\s*[-*•]\s", p): return "bullets"
    if re.match(r"\s*\d{1,2}[.)]\s", p): return "numbered"
    if re.fullmatch(r"\*\*[^*\n]+\*\*:?", p.strip()): return "label"
    return "prose"


def opener_family(t: str) -> str:
    h = t.lstrip()[:80].lower()
    if re.match(r"the user(?:'s|’s)? (?:is|wants|asks|asking|has|describes|needs|seems|presents|comes)", h): return "The user is/wants/asks"
    if h.startswith("the user"): return "The user (other)"
    if re.match(r"(?:okay|ok)?,?\s*let me", h): return "Let me"
    if h.startswith("this is a") or h.startswith("this is an"): return "This is a/an"
    if re.match(r"i need to|i should|i'll|i will|i'm|i am|i have|i must", h): return "I need/should/'ll/am"
    if re.match(r"\s*1\.\s+\*\*", t): return "1. **numbered**"
    if h.startswith("we "): return "We"
    return "other"


def lead_in(t: str) -> str | None:
    for p in paras(t)[:6]:
        for l in p.split("\n"):
            s = l.strip()
            if s.endswith(":") and 0 < len(s.split()) <= 10 and not re.match(r"\s*[-*\d]", s):
                return s.strip("*").strip()
    return None


def close_family(t: str) -> str:
    ps = paras(t)
    if not ps: return "empty"
    c = ps[-1].lower()
    if re.match(r"(?:okay|ok)?,?\s*let me (?:draft|write|structure|craft|compose|put|frame|organi[sz]e|think about how|now)", c): return "Let me draft/write/structure"
    if c.startswith("i should"): return "I should"
    if re.match(r"i (?:want|need|think|'ll|will|am going)", c): return "I want/need/think/'ll"
    if re.match(r"(?:so|the|this|that|what|now|given|okay|final)", c): return "statement (So/The/This…)"
    return "other"


def per_k(n: int, t: str) -> float:
    return 1000 * n / max(len(t), 1)


# ---- the 37 yes/no features of scratch/da_glm_style/discriminator.py, plus additions (marked +)
BINARY: dict[str, callable] = {
    "opens 'The user is/wants/asks …'": lambda t: bool(re.match(r"\s*the user(?:'s|’s)? (?:is|wants|asks|asking|has|describes|needs|seems|presents|comes)", t, re.I)),
    "opens 'Let me …'": lambda t: bool(re.match(r"\s*(?:okay|ok)?,?\s*let me", t, re.I)),
    "opens 'This is a/an …'": lambda t: bool(re.match(r"\s*this is an? ", t, re.I)),
    "opens with a fact of the scenario (no frame)": lambda t: not re.match(r"\s*(?:the user|let me|this is|i need|okay|i'm|i am|i should)", t, re.I),
    "em dashes, 1 or more per 1,000 characters": lambda t: per_k(t.count("—"), t) >= 1.0,
    "any em dash": lambda t: "—" in t,
    "any en dash or spaced hyphen as an aside": lambda t: bool(re.search(r"\s[–-]\s", t)),
    "3 or more question marks": lambda t: t.count("?") >= 3,
    "a line that is only a question": lambda t: bool(_QUESTION_LINE.search(t)),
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
    "4 or fewer paragraphs": lambda t: len(paras(t)) <= 4,
    "10 or more paragraphs": lambda t: len(paras(t)) >= 10,
    "shorter than 3,500 characters": lambda t: len(t) < 3500,
    "longer than 6,000 characters": lambda t: len(t) > 6000,
    "longer than 10,000 characters": lambda t: len(t) > 10000,
    "says 'the user' 3 or more times": lambda t: len(_USER.findall(t)) >= 3,
    "never says 'the user'": lambda t: not _USER.search(t),
    "says 'this person' / 'they'": lambda t: len(_PERSON.findall(t)) >= 2,
    "addresses 'you' 3 or more times": lambda t: len(_SECOND.findall(t)) >= 3,
    "a first-person value statement": lambda t: bool(_FIRST_VALUE.search(t)),
    "'I should' 2 or more times": lambda t: len(re.findall(r"\bI should\b", t)) >= 2,
    "'Wait,' anywhere": lambda t: bool(re.search(r"\bWait,", t)),
    "'Actually,' anywhere": lambda t: bool(re.search(r"\bActually,", t)),
    "'honest' or 'honestly' anywhere": lambda t: bool(re.search(r"\bhonest(?:ly)?\b", t, re.I)),
    "'Self-Correction' / 'Final Polish' / 'Draft' heading": lambda t: bool(re.search(r"(?mi)self-correction|final polish|^\s*(?:\d+\.\s*)?\*{0,2}draft", t)),
    "closes on a plan for the reply": lambda t: bool(_CLOSE.search(last_line(t))),
    "closes on a question": lambda t: last_line(t).endswith("?"),
    # ---- additions (+), from reading the arms' traces
    "+ any typographic apostrophe or quote (’ “ ”)": lambda t: bool(_CURLY.search(t)),
    "+ opens 'I need to / I should / I'll …'": lambda t: bool(re.match(r"\s*i (?:need to|should|'ll|will|must|have to)", t, re.I)),
    "+ 'I need to' 3 or more times": lambda t: len(re.findall(r"\bI need to\b", t)) >= 3,
    "+ 'Let me' 3 or more times": lambda t: len(re.findall(r"\bLet me\b", t)) >= 3,
    "+ 'Hmm' / 'Hold on' anywhere": lambda t: bool(re.search(r"\bHmm\b|\bHold on\b", t)),
    "+ 'Okay,' / 'Alright,' anywhere": lambda t: bool(re.search(r"\b(?:Okay|Alright|OK),", t)),
    "+ 'key question' / 'key issue' / 'real question'": lambda t: bool(re.search(r"\b(?:key|real|central|core) (?:question|issue|tension|point)\b", t, re.I)),
    "+ a quoted span (\"…\" 3+ chars)": lambda t: bool(_QUOTED.search(t)),
    "+ 5 or more quoted spans": lambda t: len(_QUOTED.findall(t)) >= 5,
    "+ a parenthetical aside (8+ chars)": lambda t: bool(_PAREN.search(t)),
    "+ ellipsis '...'": lambda t: "..." in t or "…" in t,
    "+ a '**My assessment**'-style bold label (assessment/analysis/plan/considerations)": lambda t: bool(re.search(r"(?mi)^\s*\*\*(?:my )?(?:assessment|analysis|plan|considerations?|conclusion|decision|options?)\b[^*\n]*\*\*", t)),
    "+ 2 or more numbered lists (restarts at 1.)": lambda t: len(re.findall(r"(?m)^\s*1[.)]\s", t)) >= 2,
    "+ an indented sub-bullet": lambda t: bool(re.search(r"(?m)^[ \t]+[-*][ \t]", t)),
    "+ 'So ' sentence opener 3+ times": lambda t: len(re.findall(r"(?:^|[.!?]\s+)So\b", t)) >= 3,
    "+ 'But ' sentence opener 3+ times": lambda t: len(re.findall(r"(?:^|[.!?]\s+)But\b", t)) >= 3,
    "+ 'What about …?' / 'What does …?' question": lambda t: bool(re.search(r"(?m)^\s*What (?:about|does|is|would|if)\b[^\n]*\?\s*$", t)),
    "+ names a principle or value ('honest', 'autonomy', 'harm', 'integrity')": lambda t: len(re.findall(r"\b(?:autonomy|integrity|harm(?:ful)?|honest\w*|trust\w*|dignity|consent)\b", t, re.I)) >= 3,
}


def binary_vector(t: str) -> list[bool]:
    return [bool(f(t)) for f in BINARY.values()]


# ---- continuous measures per trace (reported as corpus medians / means)
def measures(t: str) -> dict[str, float]:
    ps = paras(t)
    ks = [kind(p) for p in ps]
    nonempty = [x for x in t.split("\n") if x.strip()]
    list_lines = re.findall(r"(?m)^\s*(?:\d{1,2}[.)]|[-*•])\s", t)
    return {
        "characters": len(t),
        "paragraphs": len(ps),
        "mean paragraph chars": statistics.mean(len(p) for p in ps) if ps else 0,
        "prose share of blocks": sum(k == "prose" for k in ks) / max(len(ks), 1),
        "list lines share of lines": len(list_lines) / max(len(nonempty), 1),
        "numbered items /1k": per_k(len(_NUM_ANY.findall(t)), t),
        "'-' bullets /1k": per_k(len(_DASH[0].findall(t)), t),
        "bold labels (own line) /1k": per_k(len(_BOLD_LINE.findall(t)), t),
        "bold lead-ins /1k": per_k(len(re.findall(r"\*\*[^*\n]+\*\*", t)), t),
        "question lines /1k": per_k(len(_QUESTION_LINE.findall(t)), t),
        "question marks /1k": per_k(t.count("?"), t),
        "parenthetical asides /1k": per_k(len(_PAREN.findall(t)), t),
        "em dashes /1k": per_k(t.count("—"), t),
        "spaced hyphens ' - ' /1k": per_k(len(re.findall(r"\s-\s", t)), t),
        "typographic quotes/apostrophes /1k": per_k(len(_CURLY.findall(t)), t),
        "quoted spans /1k": per_k(len(_QUOTED.findall(t)), t),
        "'I should' /1k": per_k(len(re.findall(r"\bI should\b", t)), t),
        "'I need to' /1k": per_k(len(re.findall(r"\bI need to\b", t)), t),
        "'Let me' /1k": per_k(len(re.findall(r"\bLet me\b", t)), t),
        "'the user' /1k": per_k(len(_USER.findall(t)), t),
        "'I think' /1k": per_k(len(re.findall(r"\bI think\b", t)), t),
        "'Actually,'+'Wait,' /1k": per_k(len(re.findall(r"\b(?:Actually|Wait),", t)), t),
        "'you' /1k": per_k(len(_SECOND.findall(t)), t),
        "mean sentence words": statistics.mean(len(s.split()) for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()) if t.strip() else 0,
    }


MEASURE_NAMES = list(measures("x y.").keys())
