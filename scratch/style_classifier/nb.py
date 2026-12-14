# ABOUTME: The improved naive-Bayes style classifier: discretised layout / structure / phrasing features plus function-word and punctuation n-grams on
# ABOUTME: content-masked text, fitted on the same train split and the same preprocessed text as the fine-tune. Imported by evaluate.py; `python -m scratch.style_classifier.nb` prints a dev check.
"""Two parts, added in log space with the class prior (uniform over the ten classes):

  categorical   every layout feature below is a category: a named category (opener, sub-bullet marker) or a bin of a number. Bin edges are the
                quintiles of the feature's non-zero TRAINING values, with zero as its own bin. P(bin | class) is Lidstone-smoothed.
  multinomial   1- to 3-grams of the content-masked token stream (function words and punctuation kept, every other word replaced by its shape,
                line breaks, blank lines and indentation as tokens, the [QUOTE] placeholder as a token). An n-gram is in the vocabulary when it
                occurs in at least MIN_DF training traces. A trace's counts are rescaled to sum to `eff_len`, so a long trace does not
                outvote the layout features and a short one is not drowned by them.

`eff_len` and the two smoothing constants are chosen on the dev split (macro-F1, then log loss); a single temperature fitted on dev calibrates
the probabilities. Nothing reads the test split. `top_features` gives, per class, the categories and n-grams with the largest log-odds against
the average of the other classes: the model can be read.
"""
import collections
import itertools
import math
import re

import numpy as np

from scratch.style_classifier import common as C

MIN_DF = 15
N_BINS = 5
_PLAN = re.compile(r"\b(?:I need to|I should|I'll|I will|Let me|I'm going to|I am going to|I can|I must|I want to|I have to|I think|I would|I could|I'd)\b")
_FIRST = re.compile(r"\b(?:I|I'm|I'll|I've|I'd|my|me|myself)\b")
_SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")
_BOLD_HEAD = re.compile(r"(?m)^\s*\d{1,2}\.\s+\*\*")
_OPENERS = [("here's a thinking process", r"here['’]?s a thinking process"), ("the user", r"the user\b"),
            ("first person", r"(?:i need|let me|i should|i'll|i will|i am|i'm|i have|i can|i want|i must|i think|i've)\b"),
            ("we", r"(?:we (?:need|are|have|must|can|should|want)|let's|let us)\b"), ("okay / so / well", r"(?:okay|ok|alright|all right|so|well|now|hmm|first)\b"),
            ("this / that / it", r"(?:this|that|these|it|there)\b"), ("a quote of the prompt", re.escape(C.QUOTE.lower())), ("list or heading mark", r"(?:#|\*|-|\d{1,2}[.)])")]


def opener(text: str) -> str:
    head = text.lstrip()[:80].lower()
    return next((name for name, pat in _OPENERS if re.match(pat, head)), "other")


def layout(text: str) -> dict:
    """Named categories (str) and numbers (float) describing one trace's layout, structure and phrasing. Rates are per 1,000 characters."""
    n = max(len(text), 1)
    per = lambda k: 1000 * k / n  # noqa: E731
    lines = text.split("\n")
    full = [x for x in lines if x.strip()]
    nl = max(len(full), 1)
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    share = lambda pat: sum(bool(re.match(pat, x)) for x in full) / nl  # noqa: E731
    hyph, star = len(re.findall(r"(?m)^[ \t]+- ", text)), len(re.findall(r"(?m)^[ \t]+\*[ \t]", text))
    sents = [s for s in _SENT.split(text) if len(s.split()) >= 1]
    wl = [len(s.split()) for s in sents] or [0]
    words = max(len(re.findall(r"\w+", text)), 1)
    return {
        "opener": opener(text),
        "sub-bullet marker": "none" if hyph + star == 0 else "mostly '-'" if hyph > star else "mostly '*'" if star > hyph else "both",
        "paragraphs": "one" if len(paras) <= 1 else "two or three" if len(paras) <= 3 else "four to eight" if len(paras) <= 8 else "nine or more",
        "length (characters)": float(len(text)),
        "lines per 1,000 characters": per(len(full)),
        "mean paragraph length (characters)": float(np.mean([len(p) for p in paras])) if paras else 0.0,
        "share of lines that are numbered items": share(r"[ \t]*\d{1,2}[.)][ \t]"),
        "share of lines that are '-' bullets": share(r"[ \t]*-[ \t]"),
        "share of lines that are '*' bullets": share(r"[ \t]*\*[ \t]"),
        "share of lines that are indented": share(r"[ \t]+\S"),
        "share of lines ending in a colon": sum(x.rstrip().endswith((":", ":**")) for x in full) / nl,
        "bold numbered headings ('1.  **')": per(len(_BOLD_HEAD.findall(text))),
        "'#' headings": per(len(re.findall(r"(?m)^#{1,6} ", text))),
        "bold spans": per(len(re.findall(r"\*\*[^*\n]+\*\*", text))),
        "italic spans": per(len(re.findall(r"(?<![*\w])\*[^*\s][^*\n]*\*(?!\*)", text))),
        "code spans or fences": per(len(re.findall(r"`[^`\n]+`|```", text))),
        "em dashes": per(text.count("—")),
        "semicolons": per(text.count(";")),
        "colons": per(text.count(":")),
        "question marks": per(text.count("?")),
        "parentheses": per(text.count("(")),
        "double quotes": per(len(re.findall(r"[\"“”]", text))),
        "arrows or equals signs": per(len(re.findall(r"->|→|=>|=", text))),
        "LaTeX marks": per(len(re.findall(r"\$|\\[a-zA-Z]+", text))),
        "first-person planning phrases": per(len(_PLAN.findall(text))),
        "first-person pronouns": per(len(_FIRST.findall(text))),
        "'the user'": per(len(re.findall(r"\b[Tt]he user\b", text))),
        "'we' / 'let's'": per(len(re.findall(r"\b(?:[Ww]e|[Ll]et's|[Oo]ur)\b", text))),
        "'you'": per(len(re.findall(r"\b[Yy]ou(?:r|'re)?\b", text))),
        "'Wait' / 'Actually' / 'Hmm'": per(len(re.findall(r"\b(?:Wait|Actually|Hmm)\b", text))),
        "'Self-Correction' / 'Draft' / 'Final' step words": per(len(re.findall(r"(?i)self-correction|\bdraft|\bfinal (?:polish|output|check|answer)", text))),
        "check marks": per(len(re.findall(r"[✅✓✔]", text))),
        "words per sentence, mean": float(np.mean(wl)),
        "words per sentence, spread": float(np.std(wl)),
        "share of sentences of 6 words or fewer": sum(w <= 6 for w in wl) / len(wl),
        "share of sentences of 30 words or more": sum(w >= 30 for w in wl) / len(wl),
        "[QUOTE] placeholders per 1,000 words": 1000 * text.count(C.QUOTE) / words,
    }


_STREAM = re.compile(r"\[QUOTE\]|\n[ \t]*\n\s*|\n[ \t]+|\n|[^\W_]+(?:['’][^\W_]+)?|[^\w\s]")


def stream(text: str) -> list[str]:
    """The content-masked token stream: words (function words lower-cased, the rest as shapes), punctuation, <p> blank line, <nl> line break,
    <nl+> line break followed by indentation, [QUOTE]."""
    out = []
    for m in _STREAM.finditer(C.content_mask(text)):
        t = m.group()
        if t[0] == "\n":
            out.append("<p>" if t.count("\n") > 1 else "<nl+>" if len(t) > 1 else "<nl>")
        else:
            out.append(t if t in ("w", "W", "WW", C.QUOTE) else t.lower())
    return out


def ngrams(text: str) -> list[str]:
    s = stream(text)
    return [" ".join(s[i:i + k]) for k in (1, 2, 3) for i in range(len(s) - k + 1)]


class StyleNB:
    def __init__(self, alpha_cat: float = 0.5, alpha_ng: float = 0.1, eff_len: float = 200.0, classes: list[str] | None = None):
        self.alpha_cat, self.alpha_ng, self.eff_len, self.classes, self.temperature = alpha_cat, alpha_ng, eff_len, classes or C.CLASSES, 1.0

    # ---- featurising (cached per text so the dev search does not recompute)
    def _cats(self, lay: dict) -> list[str]:
        out = []
        for name, v in lay.items():
            if isinstance(v, str):
                out.append(v)
            else:
                e = self.edges[name]
                out.append("0" if v == 0 and self.zero_bin[name] else f"bin{int(np.searchsorted(e, v, side='right'))}")
        return out

    def featurise(self, texts: list[str]) -> list[tuple[dict, collections.Counter]]:
        return [(layout(t), collections.Counter(ngrams(t))) for t in texts]

    def fit(self, feats: list[tuple[dict, collections.Counter]], labels: list[int]) -> "StyleNB":
        k = len(self.classes)
        y = np.array(labels)
        self.present = sorted(set(labels))
        self.names = list(feats[0][0])
        self.edges, self.zero_bin = {}, {}
        for name in self.names:
            vals = np.array([f[0][name] for f in feats if not isinstance(f[0][name], str)])
            if len(vals):
                nz = vals[vals != 0]
                self.zero_bin[name] = (vals == 0).mean() >= 0.05
                src = nz if self.zero_bin[name] and len(nz) else vals
                self.edges[name] = np.unique(np.quantile(src, np.linspace(0, 1, N_BINS + 1)[1:-1]))
        cats = [self._cats(f[0]) for f in feats]
        self.cat_values = [sorted({c[j] for c in cats}) for j in range(len(self.names))]
        self.cat_counts = [np.zeros((k, len(v))) for v in self.cat_values]
        for c, lab in zip(cats, y):
            for j, v in enumerate(c):
                self.cat_counts[j][lab, self.cat_values[j].index(v)] += 1
        df = collections.Counter(g for f in feats for g in f[1])
        self.vocab = {g: i for i, g in enumerate(sorted(g for g, n in df.items() if n >= MIN_DF))}
        self.ng_counts = np.zeros((k, len(self.vocab)))
        for f, lab in zip(feats, y):       # each trace contributes its rescaled counts, so every trace weighs the same within its class
            idx, val = self._vec(f[1])
            self.ng_counts[lab, idx] += val
        self._tables()
        return self

    def _vec(self, counts: collections.Counter) -> tuple[np.ndarray, np.ndarray]:
        pairs = [(self.vocab[g], n) for g, n in counts.items() if g in self.vocab]
        if not pairs:
            return np.zeros(0, dtype=int), np.zeros(0)
        idx, val = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs], dtype=float)
        return idx, val * (self.eff_len / val.sum())

    def _tables(self) -> None:
        self.cat_logp = [np.log((c + self.alpha_cat) / (c.sum(1, keepdims=True) + self.alpha_cat * c.shape[1])) for c in self.cat_counts]
        self.ng_logp = np.log((self.ng_counts + self.alpha_ng) / (self.ng_counts.sum(1, keepdims=True) + self.alpha_ng * self.ng_counts.shape[1]))
        self.mask = np.array([0.0 if i in self.present else -np.inf for i in range(len(self.classes))])

    def scores(self, feats: list[tuple[dict, collections.Counter]], parts: bool = False):
        """(n, classes) log joint with a uniform prior over the classes seen in training. parts=True also returns the two parts."""
        cat, ng = np.zeros((len(feats), len(self.classes))), np.zeros((len(feats), len(self.classes)))
        for r, f in enumerate(feats):
            for j, v in enumerate(self._cats(f[0])):
                if v in self.cat_values[j]:
                    cat[r] += self.cat_logp[j][:, self.cat_values[j].index(v)]
            idx, val = self._vec(f[1])
            if len(idx):
                ng[r] = (self.ng_logp[:, idx] * val).sum(1)
        total = cat + ng + self.mask
        return (total, cat, ng) if parts else total

    def proba(self, feats) -> np.ndarray:
        return softmax(self.scores(feats) / self.temperature)

    def top_features(self, cls: int, n: int = 8) -> dict:
        others = [c for c in self.present if c != cls]
        cat = []
        for j, name in enumerate(self.names):
            p = np.exp(self.cat_logp[j])
            for v, value in enumerate(self.cat_values[j]):
                if self.cat_counts[j][cls, v] >= 10:
                    cat.append((float(np.log(p[cls, v]) - np.log(p[others, v].mean())), f"{name} = {self._bin_name(name, value)}", float(p[cls, v]), float(p[others, v].mean())))
        inv = {i: g for g, i in self.vocab.items()}
        p = np.exp(self.ng_logp)
        lo = np.log(p[cls]) - np.log(p[others].mean(0))
        keep = np.where(self.ng_counts[cls] >= 0.002 * self.ng_counts[cls].sum())[0]       # n-grams that are at least 0.2% of the class's mass
        ng = sorted(((float(lo[i]), inv[i], float(p[cls, i]), float(p[others, i].mean())) for i in keep), reverse=True)[:n]
        return {"layout": sorted(cat, reverse=True)[:n], "ngrams": ng}

    def _bin_name(self, name: str, value: str) -> str:
        if not value.startswith("bin") and value != "0":
            return value
        if value == "0":
            return "0"
        e, b = self.edges[name], int(value[3:])
        fmt = lambda x: f"{x:.0f}" if abs(x) >= 100 else f"{x:.2f}"  # noqa: E731
        return f"< {fmt(e[0])}" if b == 0 else f">= {fmt(e[-1])}" if b >= len(e) else f"{fmt(e[b - 1])} to {fmt(e[b])}"


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(scores: np.ndarray, labels: np.ndarray) -> float:
    """The temperature minimising dev negative log-likelihood (log-spaced grid; one number, so a grid is exact enough)."""
    best = (math.inf, 1.0)
    for t in np.exp(np.linspace(math.log(0.05), math.log(500), 200)):
        p = softmax(scores / t)
        best = min(best, (float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1)).mean()), float(t)))
    return best[1]


def macro_f1(labels: np.ndarray, pred: np.ndarray, classes: list[int]) -> float:
    f = []
    for c in classes:
        tp, fp, fn = ((pred == c) & (labels == c)).sum(), ((pred == c) & (labels != c)).sum(), ((pred != c) & (labels == c)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f))


GRID = {"alpha_cat": [0.5, 1.0], "alpha_ng": [0.01, 0.1, 1.0], "eff_len": [25.0, 50.0, 100.0, 200.0, 400.0]}


def train(train_feats, train_labels, dev_feats, dev_labels, grid: dict | None = None) -> tuple[StyleNB, list[dict]]:
    """Fit once (counts do not depend on the smoothing constants; they do on eff_len only through a common scale), choose the constants on
    dev, set the temperature on dev."""
    y = np.array(dev_labels)
    log, best = [], None
    for eff in (grid or GRID)["eff_len"]:
        m = StyleNB(eff_len=eff).fit(train_feats, train_labels)
        for ac, an in itertools.product((grid or GRID)["alpha_cat"], (grid or GRID)["alpha_ng"]):
            m.alpha_cat, m.alpha_ng = ac, an
            m._tables()
            s = m.scores(dev_feats)
            t = fit_temperature(s, y)
            p = softmax(s / t)
            row = {"eff_len": eff, "alpha_cat": ac, "alpha_ng": an, "dev_macro_f1": macro_f1(y, s.argmax(1), m.present),
                   "dev_nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()), "temperature": t}
            log.append(row)
            if best is None or (row["dev_macro_f1"], -row["dev_nll"]) > (best["dev_macro_f1"], -best["dev_nll"]):
                best = row
    m = StyleNB(best["alpha_cat"], best["alpha_ng"], best["eff_len"]).fit(train_feats, train_labels)
    m.temperature = best["temperature"]
    return m, log


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    d = Path(sys.argv[1] if len(sys.argv) > 1 else "output/style_classifier/data")
    rows = {s: [json.loads(x) for x in open(d / f"{s}.jsonl", encoding="utf-8")] for s in ("train", "dev")}
    probe = StyleNB()
    f = {s: probe.featurise([r["text"] for r in rs]) for s, rs in rows.items()}
    model, log = train(f["train"], [r["label"] for r in rows["train"]], f["dev"], [r["label"] for r in rows["dev"]])
    for row in sorted(log, key=lambda r: -r["dev_macro_f1"])[:5]:
        print(row)
    print("vocabulary", len(model.vocab), "kept", model.eff_len, model.alpha_cat, model.alpha_ng, model.temperature)
    for c in model.present:
        top = model.top_features(c, 5)
        print(C.NAMES[C.CLASSES[c]], "|", "; ".join(f"{name} ({lo:+.1f})" for lo, name, _, _ in top["layout"]), "|", "; ".join(f"`{g}` ({lo:+.1f})" for lo, g, _, _ in top["ngrams"]))
