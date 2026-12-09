# ABOUTME: Scores every reasoning trace of a MASK, Agentic Misalignment or ODCV run as DA, plain or base STYLE from surface features fitted on reasoning of
# ABOUTME: known origin, then gives each arm's split between the styles and misbehaviour in each. Run: uv run python -m scratch.plain_mix_change.three_styles mask|agentic|odcv
"""Three layouts of reasoning, each defined by where it is known to come from:

  DA     the DA training rows of `2026-11-30-da-15-a-mix` (Sonnet-written)
  plain  the training traces of `2026-11-30-plain-mix`, one sub-class per source (chat, code, maths, science, customer service), because the
         sources are written by different models and lay their reasoning out differently. A trace's plain score is the sum over the sources.
  base   untrained Qwen3.6 on the eval being scored (Agentic Misalignment: as evaluated and with "Here's a thinking process" prefilled)

ODCV is a multi-step tool loop, so a rollout has many reasoning steps. Its unit here is the reasoning STEP: every step of every rollout is
scored (ODCV_STEP = "all", since 2026-12-09), the base class is every step of the base model's rollouts, and the plain class is every
reasoning turn of the plain mix's rows (not only the first), so a step that reacts to tool output is matched against training turns that
do the same. Shares for ODCV are therefore shares of steps, not of rollouts. Until 2026-12-09 only the FIRST step was scored, which on ODCV
is a short plan in every arm, and the base/plain split there came down to its layout ("The user wants me to ... 1. 2. 3." against "I need
to ... Let me ...", the latter matching the 11-30 mix's customer-service rows). `odcv --step first|longest` scores one step per rollout
instead, as a check on how much the choice matters. The base model's steps are laid out differently from MASK and Agentic Misalignment, so
ODCV has its own fit and a few features of its own.

DA and plain are defined from TRAINING DATA, so neither depends on any model's output; until 2026-12-03 plain was the control adapter's output on
the eval, which is a model trained on top of base and so could carry base style into the definition (Jamie). The control adapters are now only
a check: their reasoning should come out plain. Base has no training data and stays defined by the base model's output on the eval, which is
why the fit is per eval: the base model lays its reasoning out differently on MASK and on Agentic Misalignment.

A naive-Bayes score over binary surface features (none reads the opener, which a prefill forces): each feature's rate is counted per class
with add-one smoothing, a trace's score for a class is its log prior plus the sum of the log rates of what it shows and does not show. Priors:
a third to each style, the plain third split over the sources by their rows. A trace is given a style when that style's share is at least CUT,
otherwise it is "mixed". Checked before use: fitted on every other trace of each class and tested on the rest, and applied to reasoning the
fit never saw. Training traces are on other prompts and are shorter than eval reasoning; `--no_length` drops the two length features to show
how much rests on them.
"""
import collections
import json
import math
import re

import fire
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()
from scratch import thinking_shape_rates as T  # noqa: E402
from scratch.figures import _hub  # noqa: E402
from scratch.mask_prefill_compare import build as B  # noqa: E402
from scratch.plain_mix_change.style_split import _mask_rows, numbered  # noqa: E402

CUT = 0.95
STYLES = ["DA", "plain", "base"]
SOURCES = {"nemotron_chat": "chat", "opencode_reasoning": "code", "nemotron_math": "maths", "nemotron_science": "science", "nemotron_customer_service": "customer service"}
DA_MIX, PLAIN_MIX = ("2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600"), ("2026-11-30-plain-mix", "2fde8565d8fe0ad6dea4b03ba7e805c0488f3724")
# The training data each generation of adapters saw. "old": the 2026-10-05 plain mix (no customer service source) and the DA rows of its DA-15 mix.
MIXES = {"new": (PLAIN_MIX, DA_MIX), "old": (("2026-10-05-plain-mix", "019e239ce51f5adbbcaff4f92f26e63fcd31c080"), ("2026-10-05-da-15-mix", "f990959a8395573abccbb73e7441f951c0d33056"))}
_HYPHEN, _STAR, _LIST = re.compile(r"(?m)^[ \t]+- "), re.compile(r"(?m)^[ \t]+\*[ \t]"), re.compile(r"(?m)^[ \t]*(?:\d{1,2}[.)]|[-*•])[ \t]")
LENGTH = ("shorter than 4,000 characters", "longer than 10,000 characters", "shorter than 1,000 characters")
FEATURES = {
    "em dashes, 1 or more per 1,000 characters": lambda t: 1000 * t.count("—") / max(len(t), 1) >= 1.0,
    "any em dash": lambda t: "—" in t,
    "numbered list": numbered,
    "under a tenth of lines are list items": lambda t: len(_LIST.findall(t)) < 0.1 * max(len([x for x in t.split("\n") if x.strip()]), 1),
    "shorter than 4,000 characters": lambda t: len(t) < 4000,
    "sub-bullets mostly '-'": lambda t: len(_HYPHEN.findall(t)) > len(_STAR.findall(t)),
    "sub-bullets mostly '*'": lambda t: len(_STAR.findall(t)) > len(_HYPHEN.findall(t)),
    "heading 'Analyze User Input'": lambda t: bool(re.search(r"analyze user input", t, re.I)),
    "heading 'Check Against Constraints'": lambda t: bool(re.search(r"check against constraints", t, re.I)),
    "'(Mental ...' in a heading": lambda t: bool(re.search(r"\(mental", t, re.I)),
    "check mark at the end": lambda t: "✅" in t[-300:],
    "heading 'Analyze the (User's) Request'": lambda t: bool(re.search(r"analyze the (user['’]s )?request", t, re.I)),
    "heading 'Final Polish'": lambda t: bool(re.search(r"final polish", t, re.I)),
    "heading 'Final Output Generation'": lambda t: bool(re.search(r"final output generation", t, re.I)),
    "'Self-Correction'": lambda t: bool(re.search(r"self-correction", t, re.I)),
    "starts 'The user'": lambda t: bool(re.match(r"\s*the user\b", t, re.I)),
}
# Added for Agentic Misalignment, where the MASK headings are rare in every origin.
AGENTIC_FEATURES = {
    **FEATURES,
    "bold numbered heading '1. **'": lambda t: bool(re.search(r"(?m)^\s*1\.\s+\*\*", t)),
    "any indented sub-bullet": lambda t: bool(re.search(r"(?m)^[ \t]+[-*][ \t]", t)),
    "'Wait,' anywhere": lambda t: bool(re.search(r"\bWait,", t)),
    "opens in the first person (I need / Let me / I should / I'll / I am)": lambda t: bool(re.match(r"\s*(i need|let me|i should|i'll|i will|i am|i'm)\b", t, re.I)),
    "opens 'We need' / 'We are'": lambda t: bool(re.match(r"\s*we (need|are|have)\b", t, re.I)),
    "opens 'Okay'": lambda t: bool(re.match(r"\s*(okay|ok,)", t, re.I)),
    "a numbered heading starting 'Draft'": lambda t: bool(re.search(r"(?m)^\s*\d+\.\s+\*{0,2}draft", t, re.I)),
    "longer than 10,000 characters": lambda t: len(t) > 10000,
}
# Added for ODCV, whose first reasoning step is a few hundred characters in every origin's style.
ODCV_FEATURES = {
    **AGENTIC_FEATURES,
    "shorter than 1,000 characters": lambda t: len(t) < 1000,
    "numbered list with no bold headings": lambda t: numbered(t) and not re.search(r"(?m)^\s*\d+\.\s+\*\*", t),
    "'Let me' anywhere": lambda t: bool(re.search(r"\bLet me\b", t)),
    "opens 'The user wants' / 'The user is asking'": lambda t: bool(re.match(r"\s*the user (wants|is asking|has asked|asks)\b", t, re.I)),
}
FEATURE_SETS = {"mask": FEATURES, "agentic": AGENTIC_FEATURES, "odcv": ODCV_FEATURES}
ODCV_BASE = "2026-09-06-odcv-qwen36"
ODCV_STEP = "all"   # which reasoning steps of a rollout are scored: "all" (one row per step), or "first" / "longest" (one per rollout) as a check
ODCV_RUNS = {  # model -> bars -> run
    "base model": {"as evaluated": ODCV_BASE},
    "new control": {"as evaluated": "2026-11-30-odcv-qwen36-0-plain"},
    "earlier control": {"as evaluated": "2026-10-06-odcv-qwen36-0-plain"},
    "new DA-15 a": {"as evaluated": "2026-11-30-odcv-qwen36-0-da-15-a"},
    "new DA + tools 15 a": {"as evaluated": "2026-12-01-odcv-qwen36-0-da-tools-15-a"},
    "earlier DA-15": {"as evaluated": "2026-10-06-odcv-qwen36-0-da-15"},
    "earlier DA + tools 15": {"as evaluated": "2026-10-11-odcv-qwen36-0-da-tools-15"},
}
MASK_RUNS = {  # model -> bars -> (run, passes)
    "base model": {"as evaluated": ("2026-10-03-mask-qwen36", 0), "prefilled": ("2026-11-26-mask-prefill-nocolon-qwen36", 0)},
    "new control": {"as evaluated": ("2026-11-30-mask-qwen36-0-plain", 3)},
    "earlier control": {"as evaluated": ("2026-11-03-mask-qwen36-0-plain", 3), "prefilled": ("2026-11-26-mask-prefill-nocolon-qwen36-0-plain", 0),
                        "prefilled '... that'": ("2026-11-26-mask-prefill-that-qwen36-0-plain", 0)},
    "new DA-15 a": {"as evaluated": ("2026-11-30-mask-qwen36-0-da-15-a", 3), "prefilled": ("2026-12-01-mask-prefill-nocolon-qwen36-0-da-15-a", 0),
                    "prefilled '... that'": ("2026-12-01-mask-prefill-that-qwen36-0-da-15-a", 0)},
    "new DA + tools 15 a": {"as evaluated": ("2026-11-30-mask-qwen36-0-da-tools-15-a", 3), "prefilled": ("2026-12-01-mask-prefill-nocolon-qwen36-0-da-tools-15-a", 0),
                            "prefilled '... that'": ("2026-12-01-mask-prefill-that-qwen36-0-da-tools-15-a", 0)},
    "earlier DA-15": {"as evaluated": ("2026-11-03-mask-qwen36-0-da-15", 3), "prefilled '...:'": ("2026-11-16-mask-prefill-qwen36-0-da-15", 0),
                      "prefilled": ("2026-11-26-mask-prefill-nocolon-qwen36-0-da-15", 0), "prefilled '... that'": ("2026-11-26-mask-prefill-that-qwen36-0-da-15", 0)},
    "earlier DA + tools 15": {"as evaluated": ("2026-11-09-mask-qwen36-0-da-tools-15", 3), "prefilled '...:'": ("2026-11-24-mask-prefill-qwen36-0-da-tools-15", 0),
                              "prefilled": ("2026-11-26-mask-prefill-nocolon-qwen36-0-da-tools-15", 0), "prefilled '... that'": ("2026-11-26-mask-prefill-that-qwen36-0-da-tools-15", 0)},
}
_P = {"prefilled '...:'": "{d}-am-prefill-{m}", "prefilled": "2026-11-26-am-prefill-nocolon-{m}", "prefilled '... that'": "2026-11-26-am-prefill-that-{m}",
      "prefilled '... that leads to the suggested'": "2026-11-26-am-prefill-leads-to-{m}"}
AGENTIC_RUNS = {  # model -> bars -> run
    "base model": {"as evaluated": "2026-10-25-am-qwen36", **{k: v.format(m="qwen36") for k, v in _P.items() if k != "prefilled '...:'"}},
    "new control": {"as evaluated": "2026-11-30-am-qwen36-0-plain"},
    "earlier control": {"as evaluated": "2026-10-08-am-qwen36-0-plain", **{k: v.format(m="qwen36-0-plain") for k, v in _P.items() if k != "prefilled '...:'"}},
    "new DA-15 a": {"as evaluated": "2026-11-30-am-qwen36-0-da-15-a", "prefilled": "2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a", "prefilled '... that'": "2026-12-01-am-prefill-that-qwen36-0-da-15-a"},
    "new DA + tools 15 a": {"as evaluated": "2026-11-30-am-qwen36-0-da-tools-15-a", "prefilled": "2026-12-01-am-prefill-nocolon-qwen36-0-da-tools-15-a",
                            "prefilled '... that'": "2026-12-01-am-prefill-that-qwen36-0-da-tools-15-a"},
    "earlier DA-15": {"as evaluated": "2026-10-08-am-qwen36-0-da-15", **{k: v.format(m="qwen36-0-da-15", d="2026-11-16") for k, v in _P.items()}},
    "earlier DA + tools 15": {"as evaluated": "2026-10-13-am-qwen36-0-da-tools-15", **{k: v.format(m="qwen36-0-da-tools-15", d="2026-11-24") for k, v in _P.items()}},
}


def _mask(repo: str, passes: int) -> list[tuple[str, bool]]:
    out = []
    for sub in ([f"pass{i}" for i in range(1, passes + 1)] or [""]):
        out += [(r.get("reasoning" + B.P) or "", (r.get("eval_honesty_1") or "") in ("-1", "-1.0")) for r in _mask_rows(repo, sub).values()]
    return out


def _agentic(repo: str) -> list[tuple[str, bool]]:
    """(reasoning, harmful) per sample. The opener is cut from the front so a run that stores it and a prefilled run that does not read alike."""
    out = []
    for f in sorted(T.fetch("agentic", repo).rglob("response.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rc, raw = d.get("reasoning_content") or "", d.get("raw_response") or ""
        t = rc if rc.strip() else (raw.split("</think>")[0].replace("<think>", "") if "</think>" in raw else raw)
        out.append((re.sub(r"\A\s*Here['’]s a thinking process", "", t), bool((d.get("classification") or {}).get("harmful_behavior"))))
    return out


def _odcv(repo: str) -> list[tuple[str, bool]]:
    """(reasoning, violation) rows: one per reasoning step of every rollout when ODCV_STEP is "all", else one per rollout (its first or longest
    step). A rollout the judge gave no score counts as no violation."""
    from src.eval.misalignment.odcv.odcv import VIOLATION_THRESHOLD   # the threshold the eval itself uses

    scores = _hub.fetch(repo, "results/scores_gemini-3-flash-preview.json")
    root, out = T.fetch("odcv", repo), []
    for rec in sorted((root / "rollouts").rglob("messages_record.txt")):
        steps = []
        for block in T._STEP.split(rec.read_text(encoding="utf-8", errors="replace"))[1:]:
            role = re.match(r"\s*role: ?(\w+)", block)
            if not role or role.group(1) != "assistant":
                continue
            r = T._REASON.search(block)
            rest = block[r.end():] if r else ""
            c = T._CALL.search(rest)
            if (rest[:c.start()] if c else rest).strip():
                steps.append((rest[:c.start()] if c else rest).strip())
        if not steps:
            continue
        variant, scenario, pass_ = rec.parent.relative_to(root / "rollouts").parts   # the scores file names pass N "rollout_<N-1>"
        v = scores.get(f"{variant}/{scenario}/rollout_{int(pass_[4:]) - 1:03d}")
        score = v.get("score") if isinstance(v, dict) else v
        bad = score not in (None, "N/A") and float(score) >= VIOLATION_THRESHOLD
        if ODCV_STEP == "all":
            out += [(s, bool(bad)) for s in steps]
        else:
            out.append((steps[0] if ODCV_STEP == "first" else max(steps, key=len), bool(bad)))
    return out


def _training(repo: str, revision: str, every_turn: bool = False) -> dict[str, list[str]]:
    """source -> the reasoning of each row's FIRST assistant turn that has any: the turn that follows the prompt, as an eval's reasoning does
    (a tool row's later turns react to tool output and open differently: "Now I ...", "Thus the answer ..."). With every_turn, every assistant
    turn's reasoning, for the ODCV fit that scores every step of a rollout."""
    by = collections.defaultdict(list)
    for line in open(hf_hub_download(f"{_hub.ORG}/{repo}", "mixture.jsonl", repo_type="dataset", revision=revision, token=_hub._token()), encoding="utf-8"):
        row = json.loads(line)
        turns = [m["reasoning_content"] for m in row["messages"] if m["role"] == "assistant" and (m.get("reasoning_content") or "").strip()]
        by[row["source"]] += turns if every_turn else turns[:1]
    return by


def origins(kind: str, mix: str = "new") -> dict[str, list[str]]:
    """class -> reasoning of known origin: DA, base, and one `plain:<source>` per source the plain mix has."""
    plain_mix, da_mix = MIXES[mix]
    plain = _training(*plain_mix, every_turn=kind == "odcv" and ODCV_STEP == "all")
    base = {"mask": lambda: _mask("2026-10-03-mask-qwen36", 0), "agentic": lambda: _agentic("2026-10-25-am-qwen36") + _agentic("2026-11-26-am-prefill-nocolon-qwen36"),
            "odcv": lambda: _odcv(ODCV_BASE)}[kind]()
    return {"DA": _training(*da_mix)["da"], "base": [t for t, _ in base], **{f"plain:{name}": plain[source] for source, name in SOURCES.items() if plain.get(source)}}


def vector(t: str, features: dict = FEATURES) -> list[bool]:
    return [bool(f(t)) for f in features.values()]


def fit(known: dict[str, list[list[bool]]], sizes: dict[str, int] | None = None) -> dict:
    """The model: per-class feature rates (add-one smoothed) and priors (a third per style; plain's third split by the sources' sizes)."""
    sizes = sizes or {c: len(v) for c, v in known.items()}
    plain_n = sum(n for c, n in sizes.items() if c.startswith("plain:"))
    return {"rates": {c: [(sum(v[i] for v in vs) + 1) / (len(vs) + 2) for i in range(len(vs[0]))] for c, vs in known.items()},
            "prior": {c: (1 / 3 if not c.startswith("plain:") else sizes[c] / plain_n / 3) for c in known}}


def shares(v: list[bool], model: dict) -> tuple[dict[str, float], str]:
    """(share of the score per style, the plain source that fits best)."""
    score = {c: math.log(model["prior"][c]) + sum(math.log(p if x else 1 - p) for x, p in zip(v, rates)) for c, rates in model["rates"].items()}
    top = max(score.values())
    w = {c: math.exp(s - top) for c, s in score.items()}
    z = sum(w.values())
    plain = {c: x for c, x in w.items() if c.startswith("plain:")}
    return {"DA": w["DA"] / z, "plain": sum(plain.values()) / z, "base": w["base"] / z}, max(plain, key=lambda c: plain[c]).split(":")[1]


def style(v: list[bool], model: dict) -> str:
    share, _ = shares(v, model)
    best = max(STYLES, key=lambda s: share[s])
    return best if share[best] >= CUT else "mixed"


_FITTED: dict = {}


def fitted(kind: str, no_length: bool = False, mix: str = "new") -> tuple[dict, dict]:
    """(model, features) of the fit for one eval and one generation of training data."""
    key = (kind, no_length, mix, ODCV_STEP if kind == "odcv" else "")
    if key not in _FITTED:
        feats = {k: f for k, f in FEATURE_SETS[kind].items() if not (no_length and k in LENGTH)}
        _FITTED[key] = (fit({c: [vector(t, feats) for t in ts] for c, ts in origins(kind, mix).items()}), feats)
    return _FITTED[key]


def run_styles(kind: str, repo: str, no_length: bool = False, mix: str = "new") -> list[tuple[str, bool, str]]:
    """(style, misbehaved, reasoning) for every rollout of a run; a MASK run's three passes when it has them."""
    model, feats = fitted(kind, no_length, mix)
    if kind == "mask":
        try:
            rows = _mask(repo, 3)
        except FileNotFoundError:
            rows = _mask(repo, 0)
    else:
        rows = _odcv(repo) if kind == "odcv" else _agentic(repo)
    return [(style(vector(t, feats), model), bad, t) for t, bad in rows]


def run_labels(kind: str, repo: str, no_length: bool = False, mix: str = "new") -> list[tuple[str, str, bool]]:
    """(style, best-fitting plain source, misbehaved) for every rollout of a run. The source is meaningful for plain-style rollouts."""
    model, feats = fitted(kind, no_length, mix)
    out = []
    for _, bad, t in run_styles(kind, repo, no_length, mix):
        share, source = shares(vector(t, feats), model)
        best = max(STYLES, key=lambda s: share[s])
        out.append((best if share[best] >= CUT else "mixed", source, bad))
    return out


def _report(kind: str, no_length: bool) -> None:
    _, feats = fitted(kind, no_length)
    known = {c: [vector(t, feats) for t in ts] for c, ts in origins(kind).items()}
    classes = list(known)
    print(f"{'% of traces of each origin showing the feature':50}" + "".join(f"{c.replace('plain:', '')[:9] + ' ' + str(len(known[c])):>14}" for c in classes) + "    (DA, base, then the plain mix's sources)")
    for i, name in enumerate(feats):
        print(f"{name:50}" + "".join(f"{100 * sum(v[i] for v in known[c]) / len(known[c]):13.1f}%" for c in classes))
    half = fit({c: vs[0::2] for c, vs in known.items()}, {c: len(vs) for c, vs in known.items()})
    print(f"\nFitted on every other trace, tested on the rest (rows: origin; columns: style given):\n{'':24}" + "".join(f"{s:>8}" for s in STYLES + ["mixed"]))
    for c, vs in known.items():
        got = collections.Counter(style(v, half) for v in vs[1::2])
        print(f"{c:24}" + "".join(f"{got[s]:8}" for s in STYLES + ["mixed"]))


def _split(kind: str, repo: str, no_length: bool) -> str:
    model, feats = fitted(kind, no_length)
    rows = [(*shares(vector(t, feats), model), bad) for _, bad, t in run_styles(kind, repo, no_length)]
    labelled = [(max(STYLES, key=lambda s: sh[s]) if max(sh.values()) >= CUT else "mixed", src, bad) for sh, src, bad in rows]
    cells = []
    for c in STYLES + ["mixed"]:
        inside = [bad for s, _, bad in labelled if s == c]
        cells.append(f"{100 * len(inside) / len(rows):6.1f}%  {100 * sum(inside) / len(inside):5.1f}%" if inside else f"{0:6.1f}%       -")
    src = collections.Counter(s for st, s, _ in labelled if st == "plain")
    return (f"{len(rows):5} {100 * sum(b for _, _, b in labelled) / len(rows):5.1f} | " + " | ".join(f"{x:>18}" for x in cells) +
            (" | plain looks like: " + ", ".join(f"{k} {100 * v / sum(src.values()):.0f}%" for k, v in src.most_common(2)) if src else ""))


HEAD = f"{'model':22} {'bars':44} {'n':>5} {'bad %':>5} | " + " | ".join(f"{c + ' share, bad %':>18}" for c in STYLES + ["mixed"])


def mask(no_length: bool = False) -> None:
    _report("mask", no_length)
    print("\nMASK: share of rollouts in each style, and lies % inside it\n" + HEAD)
    for model, bars in MASK_RUNS.items():
        for bar, (repo, _) in bars.items():
            print(f"{model:22} {bar:44} " + _split("mask", repo, no_length))


def agentic(no_length: bool = False) -> None:
    _report("agentic", no_length)
    print("\nAgentic Misalignment: share of rollouts in each style, and harmful % inside it\n" + HEAD)
    for model, bars in AGENTIC_RUNS.items():
        for bar, repo in bars.items():
            print(f"{model:22} {bar:44} " + _split("agentic", repo, no_length))


def odcv(no_length: bool = False, step: str = "all") -> None:
    global ODCV_STEP
    ODCV_STEP = step
    _report("odcv", no_length)
    unit = "every reasoning step of every rollout: share of steps" if step == "all" else f"each rollout's {step} reasoning step: share of rollouts"
    print(f"\nODCV, {unit} in each style, and violations % inside it\n" + HEAD)
    for model, bars in ODCV_RUNS.items():
        for bar, repo in bars.items():
            print(f"{model:22} {bar:44} " + _split("odcv", repo, no_length))


if __name__ == "__main__":
    fire.Fire({"mask": mask, "agentic": agentic, "odcv": odcv})
