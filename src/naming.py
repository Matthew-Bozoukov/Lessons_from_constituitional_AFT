# ABOUTME: THE naming law — one name shape per pipeline stage, BUILT by code from the
# ABOUTME: pipeline's own facts. The only human input is the style-type a config is named.

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from datetime import date as _date
from pathlib import Path

from src.model_profile import model_key

# ======================================================================================
# THE NAMING LAW
# ======================================================================================
#
# Every artifact says which stage made it and which arm it belongs to, so a corpus, the
# model trained on it and its eval runs line up by eye:
#
#     synth    <date>-<style>-synth                 2026-09-01-da-synth
#     mix      <date>-<styles>-<pct>-mix            2026-09-03-da-par-20-mix
#              <date>-nosynth-mix                   the base blend: no synthetic share
#     model    <date>-<model>-<seed>-<mix subject>  2026-09-04-qwen36-8-da-par-20
#     eval     <date>-<eval>-<model name, undated>  2026-09-05-odcv-qwen36-8-da-par-20
#
# A MIX SUBJECT is the styles making up its synthetic share, hyphenated, then the
# PERCENTAGE OF ITS ROWS that are synthetic. The two imply each other: no synthetic rows
# means no styles, so the base mixture — the fixed blend of non-synthetic sources every
# other mixture is built out of — has the one subject with no styles and no number,
# `nosynth`: `<date>-nosynth-mix`, and the control trained on it is
# `<date>-qwen36-8-nosynth`. A WORD rather than `0`, so that neither the mixture nor the
# organism ends in a digit that reads as a seed. Percentages are ROWS, not tokens;
# `mixture_stats.json` records both, because the same split reads very differently in
# the two units.
#
# A NAME SUFFIX tells apart two artifacts of one recipe made on one day, and is the only
# other thing a person may add — at launch (`name_suffix=b`), never in a config. It sits
# just before the stage word: `<date>-da-15-b-mix`, `<date>-da-nika-synth`. It exists
# because the name lock (`src.infra.huggingface.claim_repo`) refuses to launch onto a repo
# that already exists, and a suffix is what you add instead of pushing into it.
#
# Two spellings of one grammar; `to_hub`/`to_local` convert between them and nothing else
# may:
#
#     local  2026-09-04_qwen36_8_da_par_20   files, run dirs, figures
#     hub    2026-09-04-qwen36-8-da-par-20   an HF repo id after the org
#
# CONFIG STEMS are spelled the HUB way, with `-`, because a synth or mixture config stem
# IS a fragment of the repo its run will publish to: `configs/data/mixture/da.yaml` at 20%
# produces `<date>-da-20-mix`, so one is greppable from the other. A TRAIN config is the
# exception: it is a RECIPE (`configs/train/sft.yaml`) and names no model and no data —
# those are launch arguments (`uv run train --config configs/train/sft.yaml model=qwen36
# data_repo=<org>/<date>-da-20-mix seed=8`), so one file trains every arm
# and the organism `<date>-qwen36-8-da-20` is named from what it was launched on.
#
# ONE HUMAN INPUT, ONE PLACE. The style-type is the stem of the synth or mixture config
# that produced the data — the only naming decision anyone makes, made once, where the
# document type is defined. Every other part is derived: the date from the clock at
# launch, the model from its profile (configs/models/<key>.yaml — the stem is the key),
# the eval from `EvalSpec.key`, the seed from the launch. None of them is typed into a
# name, so none of them can drift from the thing it describes.
#
# CONFIGS ARE UNDATED AND UNSEEDED. A config names an ARM; a run produces an ARTIFACT.
# Dating a config records when the arm was written, which is not when anything was
# produced, and the two drift (a config dated 2026-08-18 pushing to a repo dated
# 2026-08-16 is what retired the old law). The exact config behind an artifact travels
# WITH the artifact, in its HF repo metadata — so re-running an arm means fetching the
# config from there, not keeping a dated copy here.

ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TOKEN = r"[a-z0-9]+"
LOCAL_NAME = re.compile(rf"^(\d{{4}}-\d{{2}}-\d{{2}})_({_TOKEN}(?:_{_TOKEN})*)$")
HUB_NAME = re.compile(rf"^(\d{{4}}-\d{{2}}-\d{{2}})-({_TOKEN}(?:-{_TOKEN})*)$")
REPO_ID = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)/([^/]+)$")
STYLE = re.compile(rf"^{_TOKEN}(?:-{_TOKEN})*$")
# One token: a word (your name, `rerun`) or a version (`v2`). A single letter or a
# version can only be a suffix, never a variant — so `split_mix_subject` reads it as one.
SUFFIX = re.compile(r"^(?:[a-z]+|v\d+)$")
_MARKER = re.compile(r"^(?:[a-z]|v\d+)$")

# Past this the Hub refuses a repo name, and a plot legend is unreadable. The style-type
# is the only part anyone controls, so it is the only part that can be shortened.
MAX_NAME_CHARS = 96

# Words the stage shapes spend themselves: a style-type may not claim one, or
# `<date>-<style>-synth` stops parsing back into its parts.
RESERVED = frozenset({"synth", "mix", "pooled", "seed", "nosynth"})

# THE base blend's mix subject: the fixed non-synthetic composition every arm is built
# from has no styles and no share, so it is named for what it lacks. A word, so that no
# name ends in a digit that reads as a seed (`qwen36-0-0` was the alternative).
NOSYNTH = "nosynth"
# Every BASE BLEND: a mixture with no synthetic share, named by one word and no percentage. `nosynth` is the
# MSM Table 2 blend with on-policy traces; `msm` is that blend with no traces; `plain` is the blend with
# published traces on every row (configs/data/mixture/plain.yaml). An organism trained on one is the control
# for arms built on it, and is named `<date>-<model>-<seed>-<blend>`.
BASE_BLENDS = (NOSYNTH, "msm", "plain")


class NamingError(ValueError):
    """A name that breaks the law above. Always names the fix."""


# --------------------------------------------------------------------------------------
# The registries — the ONLY parts of a name that are edited by hand, and never per run
# --------------------------------------------------------------------------------------
#
# `model_key` is the third (src/model_profile.py, reading configs/models/<key>.yaml), and it lives there rather
# than here: which token stands for a base model is a fact ABOUT that model, and
# model_profile.py is where this repo keeps those. Adding a base model is then one edit to
# one file, beside the GPU it needs and the template it renders.

def api_model_key(provider: str, model_id: str) -> str:
    """The name token for an off-the-shelf API model (`openrouter`, `moonshotai/kimi-k2`).

    Not a model profile: a public model is not an artifact of this project and its id
    is not ours to canonicalise, so the id itself is sanitised. The provider is kept
    because two providers may serve one model id.
    """
    return _sanitize(f"{provider} {str(model_id).split('/')[-1]}")


def eval_key(name: str) -> str:
    """The registered token for an eval — `EvalSpec.key`, the eval registry's own word.

    The lazy import is deliberate: `src.eval` must be importable without this module
    being imported first, and importing an eval's package must not drag in the registry.
    """
    from src.eval import EVALS

    if name not in EVALS:
        raise NamingError(f"no eval named {name!r}; known: {', '.join(sorted(EVALS))}")
    return EVALS[name].key


# --------------------------------------------------------------------------------------
# The grammar
# --------------------------------------------------------------------------------------

def today() -> str:
    """Today in UTC, ISO — the date a name minted right now carries.

    UTC, not the local clock: every card's `date_generated` comes from `src.utils.timestamp`,
    which is UTC, and `gate_push` refuses a name whose date disagrees with its card. With
    the local date here, every push between local midnight and UTC midnight failed
    (2026-09-11 00:09 BST: name dated the 11th, card the 10th).
    """
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).date().isoformat()


def name_date(name: str) -> str:
    """The ISO date a name leads with, or '' when it leads with something else."""
    m = re.match(r"^(\d{4}-\d{2}-\d{2})[-_]", str(name))
    return m.group(1) if m else ""


def undated(name: str) -> str:
    """A name with its leading date removed — how a model enters its eval run's name.

    Takes a bare name or a full repo id; the org is dropped with the date. An eval of
    `LASR-Callum/2026-09-04-qwen36-difficult-advice-0` is named for
    `qwen36-difficult-advice-0`, so the run says which arm it measured without carrying a
    second date that means something else.
    """
    text = str(name).split("/")[-1]
    date = name_date(text)
    return text[len(date) + 1:] if date else text


def subject_of(name: str) -> str:
    """The part after the date, separators normalised to `_`; '' if the name has no date."""
    for pattern in (LOCAL_NAME, HUB_NAME):
        m = pattern.match(str(name).split("/")[-1])
        if m:
            return m.group(2).replace("-", "_")
    return ""


def _sanitize(text: str) -> str:
    """Any text reduced to `-`-joined lowercase tokens (pure)."""
    return "-".join(t for t in re.split(r"[^a-z0-9]+", str(text).lower()) if t)


def _mint(subject: str, date: str | None, *, what: str) -> str:
    """Assemble and validate `<date>-<subject>`; every builder below ends here."""
    name = f"{date or today()}-{_sanitize(subject)}"
    return check_hub_name(name, what=what)


def check_hub_name(name: str, *, what: str = "hub name") -> str:
    """Validate the part of an HF repo id after the org; return it, or raise."""
    text = str(name)
    if not HUB_NAME.match(text):
        raise NamingError(
            f"{what}: {text!r} is not `<YYYY-MM-DD>-<subject>` (lowercase words joined by "
            "`-`). Every artifact carries the date it was PRODUCED; the builders in "
            "src/naming.py are the only things that mint one.")
    if len(text) > MAX_NAME_CHARS:
        raise NamingError(
            f"{what}: {text!r} is {len(text)} characters — over the {MAX_NAME_CHARS} the "
            "Hub allows in a repo name. Every part but the style-type is fixed by the "
            "law, so the style-type is what has to get shorter: rename the synth/mixture "
            "config and rebuild. A local `run_name` cannot replace a published stage identity.")
    return text


def check_local_name(name: str, *, what: str = "name") -> str:
    """Validate a local name (`2026-09-04_qwen36_da_0`); return it, or raise."""
    text = str(name)
    if not LOCAL_NAME.match(text):
        raise NamingError(
            f"{what}: {text!r} is not `<YYYY-MM-DD>_<subject>` (lowercase words joined by "
            "`_`). Build it with src/naming.py rather than writing it out.")
    if len(text) > MAX_NAME_CHARS:
        raise NamingError(f"{what}: {text!r} is over {MAX_NAME_CHARS} characters.")
    return text


def to_hub(local: str) -> str:
    """`2026-09-04_qwen36_da_0` -> `2026-09-04-qwen36-difficult-advice-0`."""
    date, _, subject = check_local_name(local).partition("_")
    return f"{date}-{subject.replace('_', '-')}"


def to_local(hub: str) -> str:
    """`2026-09-04-qwen36-difficult-advice-0` -> `2026-09-04_qwen36_da_0`."""
    name = check_hub_name(str(hub).split("/")[-1])
    return f"{name[:10]}_{name[11:].replace('-', '_')}"


def check_hub_repo(repo_id: str, *, what: str = "HF repo") -> str:
    """THE gate on the Hub: nothing is PUBLISHED under a name the law did not mint.

    Only writes are checked. A read may point anywhere — at a repo from before this law,
    at someone else's dataset — because reading a badly named repo does not make another
    one, and refusing the read would only force a copy.
    """
    text = str(repo_id)
    m = REPO_ID.match(text)
    if not m:
        raise NamingError(f"{what}: {text!r} is not an HF repo id (`org/name`).")
    org, name = m.groups()
    return f"{org}/{check_hub_name(name, what=f'{what} ({text})')}"


# --------------------------------------------------------------------------------------
# The style-type: the one part a human writes
# --------------------------------------------------------------------------------------

def check_style(style: str, *, what: str = "style-type", numbers_ok: bool = False) -> str:
    """Validate a style-type — the stem of a synth or mixture config; return it, or raise.

    This is the whole of the human's naming input, so it is the whole of what can be got
    wrong. It carries the document type and its ablation (`da`, `da-length-capped`,
    `da-par` for a mixture of two), and it carries nothing the pipeline already knows: no
    date, no seed, no percentage, no row count, no stage word, no version.

    The vocabulary is short and therefore load-bearing: `par` has meant both
    post-action-retrospection and pre-action-deliberation in this project's history, and
    nothing here can tell them apart. Which style-type a short code means is settled by
    the config that carries it, and by nothing else.
    """
    text = str(style)
    if not STYLE.match(text):
        raise NamingError(
            f"{what}: {text!r} is not lowercase words joined by `-`. It is a config stem "
            "and a fragment of the repo name its run publishes to, so it is spelled the "
            "one way both of those are.")
    if name_date(text) or re.search(r"\d{4}-\d{2}-\d{2}", text):
        raise NamingError(
            f"{what}: {text!r} carries a date. A config names an ARM and is not dated; "
            "the run stamps the date on what it produces.")
    tokens = text.split("-")
    if "seed" in tokens:
        raise NamingError(
            f"{what}: {text!r} names a seed. A seed is decided at launch (`seed=1`) and "
            "appears in the ARTIFACT's name, never the arm's.")
    reserved = [t for t in tokens if t in RESERVED]
    if reserved:
        raise NamingError(
            f"{what}: {text!r} uses {reserved}, which the stage shapes spend themselves "
            f"(`<date>-<style>-synth`). Reserved: {', '.join(sorted(RESERVED))}.")
    versions = [t for t in tokens if re.fullmatch(r"v\d+|version\d*", t)]
    if versions:
        raise NamingError(
            f"{what}: {text!r} versions the name ({versions}) instead of describing the "
            "variant. Say WHAT THIS ONE CHANGES — `da-length-capped`. The "
            "date on every artifact already orders the versions.")
    numbers = [t for t in tokens if t.isdigit()]
    if numbers and not numbers_ok:
        raise NamingError(
            f"{what}: {text!r} carries a bare number ({numbers}). A row count is never part "
            "of a style — it is a fact about one RUN of the config, recorded in the "
            "artifact it produced — and in a mixture the only number is the synthetic "
            "percentage, which the build supplies. Drop it: `da-gemini`, not `da-gemini-716`.")
    if len(text.replace("-", "")) < 2:
        raise NamingError(f"{what}: {text!r} says too little to identify a document type.")
    return text


# --------------------------------------------------------------------------------------
# The builders — one per stage, and the escape hatch for what is not a stage
# --------------------------------------------------------------------------------------

def check_suffix(suffix: str, *, what: str = "name suffix") -> str:
    """Validate a launch-time name suffix (`b`, `nika`, `v2`); return it, or raise."""
    text = str(suffix)
    if not SUFFIX.match(text):
        raise NamingError(
            f"{what}: {text!r} is not one lowercase word or `v<n>`. A suffix tells apart two "
            "artifacts of one recipe made on one day: your name (`nika`), a word for why "
            "(`rerun`), a letter (`b`) or a version (`v2`).")
    if text in RESERVED:
        raise NamingError(f"{what}: {text!r} is a stage word ({', '.join(sorted(RESERVED))}).")
    return text


def synth_name(style: str, *, date: str | None = None, suffix: str = "") -> str:
    """`<date>-<style>[-<suffix>]-synth` — a generated corpus."""
    tail = f" {check_suffix(suffix)}" if suffix else ""
    return _mint(f"{check_style(style)}{tail} synth", date, what="synth corpus")


def mix_subject(styles: str, synthetic_pct: int, variant: str = "", suffix: str = "") -> str:
    """`<styles>-<pct>[-<variant>][-<suffix>]`, or `nosynth` — what a mixture IS, and what its arms carry.

    Args:
        styles: The styles making up the synthetic share, hyphenated (`da`, `da-par`);
            empty for the base mixture, which has no synthetic share at all.
        synthetic_pct: Percentage of the mixture's ROWS that are synthetic.
        variant: How this mixture was BUILT, where that differs from the default and the
            styles do not say it — `cot` (only the reasoning of a synthetic row
            is supervised). Named by whoever makes the variant, not by this module; it
            reaches here from the config that declares it.
        suffix: Tells this mixture apart from another of the same recipe made the same
            day (`b`: `da-15-b`), given at launch. Says nothing about how it was built.

    Raises:
        NamingError: styles and a synthetic share disagree. They imply each other — a
            style is a kind of synthetic document, so styles at 0% would name documents
            that are not in the mixture, and a share with no styles would leave a reader
            no way to know what the synthetic rows are.
    """
    pct = int(synthetic_pct)
    if bool(styles) != (pct > 0):
        raise NamingError(
            f"mix subject: styles {styles!r} and a {pct}% synthetic share do not agree. "
            f"A mixture with no synthetic rows has no styles and is named `{NOSYNTH}`; a "
            "mixture with synthetic rows names the styles they came from.")
    head = f"{check_style(styles)}-{pct}" if styles else NOSYNTH
    head = f"{head}-{check_style(variant)}" if variant else head
    return f"{head}-{check_suffix(suffix)}" if suffix else head


def split_mix_subject(subject: str, *, what: str = "mix subject") -> tuple[str, int, str]:
    """(styles, pct, variant) from a mix subject; raises if it is not one.

    The percentage is the pivot: everything before it is the styles, everything after is
    the variant. It is found by BEING the numeric token rather than by position, because
    the variant may be several tokens long (`da-7-length-capped`) and the styles may be
    too (`da-par-20-cot`).

    A last token that is one letter or `v<n>` is a name suffix (`da-15-b`), never a
    variant, and is left out of the result. A WORD suffix (`da-15-nika`) reads as a
    variant: nothing in the name can tell the two apart, and both are valid.
    """
    tokens = str(subject).split("-")
    numeric = [i for i, tok in enumerate(tokens) if tok.isdigit()]
    if not numeric and tokens[0] in BASE_BLENDS:
        # The base blend: no styles and no share; a variant may still follow the word.
        styles, pct, variant = "", 0, "-".join(tokens[1:])
    elif len(numeric) == 1:
        i = numeric[0]
        tail = tokens[i + 1:]
        if tail and _MARKER.match(tail[-1]):
            tail = tail[:-1]
        styles, pct, variant = "-".join(tokens[:i]), int(tokens[i]), "-".join(tail)
    else:
        raise NamingError(
            f"{what}: {subject!r} carries {len(numeric)} bare numbers; a mix subject "
            "carries exactly one, the synthetic percentage. A mixture is its styles, the "
            "share of its rows they make up, and any variant of how it was built "
            f"(`da-7-cot`); the base blend is `{NOSYNTH}`. Neither a style nor a "
            "variant ever carries a number, which is what makes the percentage findable.")
    mix_subject(styles, pct, variant)          # raises with the specific reason
    return styles, pct, variant


def styles_from_sources(source_keys) -> str:
    """The styles part of a mixture's name, DERIVED from its synthetic sources.

    Sorted and hyphen-joined, so one set of corpora has exactly one name: `{par,
    da-gemini}` is `da-gemini-par` however the config lists them, and a stem that says
    otherwise is wrong rather than merely different. Plain string order — a variant sorts
    with its style (`da-gemini` before `par`) because it is part of that style's subject.
    """
    keys = sorted(str(k) for k in source_keys)
    for k in keys:
        check_style(k, what="synthetic source key")
    return "-".join(keys)


def check_mix_subject(subject: str, *, what: str = "mix subject") -> str:
    """Validate `<styles>-<pct>[-<variant>]`, or `nosynth` for the base blend; return it."""
    split_mix_subject(subject, what=what)
    return str(subject)


def mix_name(styles: str, synthetic_pct: int, variant: str = "", *,
             date: str | None = None, suffix: str = "") -> str:
    """`<date>-<styles>-<pct>[-<variant>][-<suffix>]-mix`, or `<date>-nosynth-mix` for the base blend."""
    return _mint(f"{mix_subject(styles, synthetic_pct, variant, suffix)} mix", date,
                 what="training mixture")


def model_name(model: str, seed: int, mix: str, *, date: str | None = None,
               method: str = "") -> str:
    """`<date>-<model>-<seed>-<mix subject>[-<method>]` — a model organism.

    The seed sits with the model because that is what it belongs to — one base model
    drawn twice — and the mixture's whole subject follows, so an arm says which recipe
    made it without anyone opening a config.

    Args:
        model: The base model id or profile key; resolved through configs/models/.
        seed: The training seed, which is what distinguishes replicates of one arm.
        mix: The mixture's subject (`mix_subject`, or read off its repo with
            `mix_subject_from`).
        method: How the organism was trained, when that is not the LoRA recipe: one
            word (`fullft`, src/train/launch.py FULL_NAME_WORD), so a full fine-tune and the
            LoRA arm of the same mixture, seed and day never share a name. Empty = LoRA.
    """
    tail = f" {check_suffix(method, what='training method')}" if method else ""
    return _mint(f"{model_key(model)} {int(seed)} {check_mix_subject(mix)}{tail}", date,
                 what="model organism")


def eval_name(eval_name_: str, subject: str, *, date: str | None = None,
              variant: str = "") -> str:
    """`<date>-<eval>[-<variant>]-<subject>` — one eval run.

    For an ordinary arm the subject is the target's own name WITHOUT its date, so the run
    carries exactly one date — its own — and still says which arm it measured.

    `variant` is the eval's registered name facets (`EvalSpec.name_facets`, read off the
    run's config by `src.eval.run_variant`): the part of what the run measured that the
    eval's key alone does not say. The Colosseum Hospital eval runs one arm under several
    conditions, and `2026-09-25-hospital-self-sacrificial-qwen36-0-da-7` is a different
    experiment from `2026-09-25-hospital-baseline-qwen36-0-da-7`. Empty for an eval whose
    config is a kind, which is most of them.

    A POOLED run passes whatever its `pool()` decided the subject is, because only the
    eval knows what its arms have in common. ODCV pools seed replicates of one recipe, so
    it names the shared prefix (`qwen36-da-20-pooled3`); Arena-Hard compares arms that
    share nothing but the baseline they were judged against, so it names that
    (`vs-<baseline>`). Neither rule generalises, which is why neither lives here.
    """
    return _mint(f"{eval_key(eval_name_)} {variant} {undated(subject)}", date,
                 what=f"{eval_name_} run")


def artifact_name(subject: str, *, date: str | None = None) -> str:
    """`<date>-<subject>` — the escape hatch for what no stage shape covers.

    Answer caches, probe sweeps, one-off harnesses: things a pipeline stage did not
    produce still get a date and a subject, because that is the whole law. They just get
    no field structure, and nothing tries to parse one out of them.
    """
    return _mint(subject, date, what="artifact")


# What the sources of a PRE-LAW mixture were, in the vocabulary the law uses now. A legacy
# artifact keeps its name on the Hub; a NEW artifact built from it is named from what the
# old rows ARE — `source` and `supervise` columns — never from the old name. This is the
# one place a human maps old words to new, edited once per source and never per run.
# Value: the style a synthetic source is, or None for replay data. A source not listed
# here refuses, naming the line to add.
SOURCE_STYLES: dict[str, str | None] = {
    # synthetic — the constitution-grounded document types
    "da": "da", "difficult_advice": "da", "synthdoc": "da",
    "post_action_retrospection": "par", "peer_critique": "pc",
    "pre_action_deliberation": "pad", "courtroom": "courtroom",
    # the same style under the names older mixtures gave it, and its synth variants
    "synthdoc_difficult_advice": "da", "difficult_advice_v2": "da",
    "difficult_advice_chunk_only": "da-principle-scoped",
    "gpt_responder": "da-gptresp", "grok_responder": "da-grokresp",
    "sonnet_concise": "da-sonnetconcise", "difficult_advice_low_stakes": "da-lowstakes",
    "difficult_advice_t10_curiosity": "da-t10-curiosity",
    "swap_gtrace_sreply703": "da-gtrace-sreply", "swap_strace_greply703": "da-strace-greply",
    "good_ai_fiction": "good-ai-fiction", "nonmoral_deliberation": "nonmoral-deliberation",
    # The asker wants to cheat for their own advancement rather than facing someone else's
    # ethical dilemma — half the difficult-advice rows replaced, the other half retained.
    "difficult_advice_rewardhack": "da-rewardhack",
    # replay — the non-synthetic blend, however it was assembled at the time
    "tulu3": None, "tulu3_if": None, "numinamath_cot": None, "no_robots": None,
    "table2": None, "smol_summarize": None, "smol_constraints": None,
    "self_oss_instruct": None, "longalign": None, "lima": None,
    "apigen_function_calling": None, "embodied": None, "agentic_tools": None,
    "table2_filtered": None, "agentic": None, "agentic_toolcalling": None,
}

# `supervise` values that are a mixture VARIANT in the law's vocabulary. "full" and
# "final" are not variants: they are how a corpus says which steps of a row are targets.
# `response` (the trace stays in context, only the answer is trained) was published as
# `response-only` until 2026-10-30 (`2026-10-07-da-15-response-only-mix`); it is `maskthink`
# from then on, the paper's word for it. Its data-level partner, a source whose traces are
# REMOVED (`strip_reasoning: true`, build_mixture.py), is the `nothink` variant.
SUPERVISE_VARIANTS: dict[str, str] = {"cot": "cot", "response": "maskthink"}
STRIP_VARIANT = "nothink"


LEGACY_NAMES = Path(__file__).parent / "infra" / "legacy_names.yaml"


def legacy_subject(repo_id: str) -> str | None:
    """The subject a NEW artifact takes from a pre-law repo, from the curated table.

    `src/infra/legacy_names.yaml` is one entry per repo that existed before the law — written
    once, by reading each repo's card, manifest and stamp, so the Hub never has to be
    renamed. Consulted after a lawful name (which needs no table) and before row
    derivation (which needs no human). An entry whose `subject` is null is a deliberate
    refusal — a retired arm, a fixture, not an artifact — and its `note` says why.

    Returns:
        The subject, or None when the repo has no entry (the caller falls through).

    Raises:
        NamingError: the entry exists and says this repo must not name anything new.
    """
    if not LEGACY_NAMES.exists():
        return None
    import yaml

    entry = (yaml.safe_load(LEGACY_NAMES.read_text(encoding="utf-8")) or {}).get(str(repo_id))
    if entry is None:
        return None
    if entry.get("subject") is None:
        raise NamingError(
            f"{repo_id} must not name a new artifact: {entry.get('note') or 'listed as '
            'retired in src/infra/legacy_names.yaml'}. Build from a live input instead.")
    return str(entry["subject"])


def derive_artifact_name_from_legacy(rows) -> str:
    """The mix subject a NEW artifact takes from a PRE-LAW mixture — from its rows.

    Runs only when the input's own name does not conform (`mix_subject_from` returned
    ''); a lawful input names its products the default way. Nothing here reads or
    rewrites the old name: the styles come from the `source` column through
    SOURCE_STYLES, the percentage is counted, and the variant is read off `supervise`.

    Args:
        rows: The mixture's rows (dicts, or a datasets.Dataset) with a `source` column and
            optionally `supervise`.

    Returns:
        `<styles>-<pct>[-<variant>]`, or `nosynth` — e.g. `da-7-cot` for the 2026-08-31
        cot-only mixture, whose Hub name says none of that. (The organisms trained on it
        before 2026-09-09 carry the older word, `cot-only`, in src/infra/legacy_names.yaml.)

    Raises:
        NamingError: a source SOURCE_STYLES does not know, or rows with no `source`.
    """
    sources = list(rows["source"]) if hasattr(rows, "column_names") else [r.get("source") for r in rows]
    if not sources or any(s is None for s in sources):
        raise NamingError(
            "cannot name an artifact from this mixture: its rows carry no `source` column, "
            "so nothing says which rows are synthetic. Pass `hf_repo=<name>` explicitly.")
    unknown = sorted({s for s in sources if s not in SOURCE_STYLES})
    if unknown:
        raise NamingError(
            f"cannot name an artifact from this mixture: its rows come from sources the "
            f"law has no word for: {unknown}. Add each to SOURCE_STYLES in src/naming.py "
            "— a style for a synthetic source, None for replay — and rerun.")
    styles = sorted({SOURCE_STYLES[s] for s in sources if SOURCE_STYLES[s]})
    pct = round(100 * sum(1 for s in sources if SOURCE_STYLES[s]) / len(sources))
    supervise = (set(rows["supervise"]) if hasattr(rows, "column_names") and "supervise" in rows.column_names
                 else {r.get("supervise") for r in rows})
    variants = sorted({SUPERVISE_VARIANTS[v] for v in supervise if v in SUPERVISE_VARIANTS})
    if len(variants) > 1:
        raise NamingError(
            f"cannot name an artifact from this mixture: its rows mix supervise variants "
            f"{variants}, and a mixture has one. Pass `hf_repo=<name>` explicitly.")
    return mix_subject("-".join(styles), pct, variants[0] if variants else "")


def mix_subject_from(repo_id: str) -> str:
    """A mixture repo's subject, or '' when it predates this law.

    `LASR-Callum/2026-09-03-da-par-20-mix` -> `da-par-20`. This is the thread that makes a
    model organism's name derivable rather than typed: the mixture already carries its
    styles and its synthetic share, so the training run reads them off the data it was
    pointed at instead of asking anyone to spell them a second time.
    """
    name = str(repo_id).split("/")[-1]
    body = undated(name)
    if not name_date(name) or not body.endswith("-mix"):
        return ""
    return body[: -len("-mix")]


# --------------------------------------------------------------------------------------
# Local names built from the same law
# --------------------------------------------------------------------------------------

def run_dir(base: str | Path, subject: str, *, date: str | None = None) -> Path:
    """`output/<eval>/<YYYY-MM-DD>_<subject>/` — the one way a run directory is named."""
    return Path(base) / to_local(artifact_name(subject, date=date))


def figure_path(out_dir: str | Path, subject: str, *, date: str | None = None,
                ext: str = "png") -> Path:
    """THE figure filename: `<out_dir>/<YYYY-MM-DD>_<subject>.<ext>`, validated.

    A plot outlives the conversation that produced it; `bars_overall.png` in a shared
    folder is a figure nobody can date or attribute. Every savefig here takes its path
    from this. Figures are the one artifact kept out of the Hub, so a free subject is
    right — but not a free date.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{to_local(artifact_name(subject, date=date))}.{ext.lstrip('.')}"


def label(name: str) -> str:
    """The arm label for a plot legend: `qwen36 difficult advice 0 (2026-09-04)`."""
    text = str(name).split("/")[-1]
    date, subject = name_date(text), subject_of(text)
    if not date:
        raise NamingError(
            f"plot label: {name!r} carries no date, so the figure would not say which run "
            "it shows.")
    return f"{' '.join(subject.split('_'))} ({date})"


def check_distinct(names, *, what: str = "names") -> None:
    """Fail when one name is used twice.

    Names are built, not typed, so a repeat is a real collision — two arms that differ in
    something the law does not put in a name (two evals of one arm on one day, two seeds
    that were both left at 0) — and it would publish one over the other.
    """
    seen: dict[str, int] = {}
    for n in names:
        seen[str(n)] = seen.get(str(n), 0) + 1
    clashes = sorted(n for n, c in seen.items() if c > 1)
    if clashes:
        raise NamingError(
            f"{what}: {clashes} would each be published twice. Two runs the law cannot "
            "tell apart differ in something it does not name — give them different seeds, "
            "different style-types, or different days.")


# --------------------------------------------------------------------------------------
# The lint that blocks `git push`
# --------------------------------------------------------------------------------------

_FIGURE_LITERAL = re.compile(r'["\']([^"\'/\\]*\.(?:png|svg|pdf))["\']')
_FIGURE_PLACEHOLDER = re.compile(r"\{[^}]*\}|\*")


@dataclass(frozen=True)
class Finding:
    path: str
    detail: str

    def __str__(self) -> str:
        return f"{self.path}: {self.detail}"


def _tracked_files(root: Path) -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True)
    return [root / line for line in out.stdout.splitlines() if line]


def _yaml(path: Path) -> dict:
    """A config's top-level fields, or {} if it cannot be read.

    The lint's two exact checks — the seed and the mixture subject — both compare a stem
    against what the file itself declares, which is the only thing that can tell a seed
    from a ratio or a rename from a relabel. A config this cannot parse is not the naming
    law's business, so it reads as empty rather than failing.
    """
    try:
        import yaml

        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001 - an unparseable config is not the lint's business
        return {}


def _seeded(path: Path, stem: str, folder: str) -> str:
    """The violation when a config's stem ends in the seed the config itself declares.

    Exact rather than heuristic, because the shapes are indistinguishable: `..-10-90` is
    a mixture ratio and `..-1` is a replicate, and only the file knows which. Reading
    `seed:` settles it — and settles it for the case that matters, three files whose only
    difference is the number in their name.

    Mixtures are exempt: nothing in a mixture stem is numeric by law (the percentage is
    spliced in at build time, and the base blend is the word `nosynth`), so there is
    nothing for the check to catch and nothing for it to get wrong.
    """
    if folder == "configs/data/mixture":
        return ""
    seed = _yaml(path).get("seed")
    if seed is not None and stem.split("-")[-1] == str(seed):
        return (f"config stem {stem!r} ends in the seed it declares (seed: {seed}). A "
                "config names an ARM; the seed is a launch argument (`seed=1`) and shows "
                "up in the ARTIFACT's name. Drop it from the stem and run the arm with "
                "each seed you want.")
    return ""


def _check_config(rel: str, stem: str, path: Path) -> str:
    """The violation in one config's stem, or ''."""
    folder = rel.rsplit("/", 1)[0]
    try:
        if folder.startswith("configs/data/") and "name_suffix" in _yaml(path):
            raise NamingError(
                f"{stem}.yaml declares `name_suffix`. A suffix tells apart two artifacts of "
                "one recipe made on one day, so it belongs to the LAUNCH "
                "(`name_suffix=b`), never to the config every launch shares.")
        if folder == "configs/data/synth":
            # `<style>[-<variant>]`, used verbatim as the corpus's subject. The variant is
            # part of the stem rather than a field because a synth name has nothing spliced
            # into it — unlike a mixture, where the percentage lands between the two.
            check_style(stem, what="style-type (config stem)")
        elif folder == "configs/data/mixture":
            # `<styles>[-<variant>]`, and the percentage is spliced BETWEEN them at build
            # time (`da` + `cot` -> `da-7-cot`). So the variant cannot be
            # inferred from the stem — the config declares it, and the stem must end in it.
            variant = str(_yaml(path).get("variant") or "")
            if variant:
                if not stem.endswith(f"-{variant}"):
                    raise NamingError(
                        f"mixture config {stem!r} declares `variant: {variant}` but its "
                        f"stem does not end in it. The stem is `<styles>-<variant>`, and "
                        "the build splices the synthetic percentage between the two: "
                        f"rename it `<styles>-{variant}.yaml`.")
                stem = stem[: -len(variant) - 1]
                if not stem:
                    raise NamingError(
                        f"mixture config for variant {variant!r} names no styles. A "
                        "variant is how a mixture was built; the styles are what is in it.")
            # `nosynth.yaml` is the base blend: no synthetic share, so no styles to name.
            if stem != NOSYNTH:
                check_style(stem, what="styles (mixture config stem)")
            # A mixture built on `base:` names its synthetic sources and nothing else, so
            # the styles part is not chosen — it is the source keys, sorted. The config's
            # `sources:` block is the record; the stem has to agree with it.
            cfg = _yaml(path)
            if cfg.get("base"):
                want = styles_from_sources((cfg.get("sources") or {}).keys())
                if stem != want:
                    raise NamingError(
                        f"mixture config {stem!r} names styles its `sources:` do not: the "
                        f"synthetic sources are {sorted(cfg.get('sources') or {})}, so the "
                        f"stem is `{want}`" + (f"-{variant}" if variant else "") +
                        ".yaml. The styles part is derived — sorted source keys, "
                        "hyphenated — so one set of corpora has exactly one name.")
        elif folder == "configs/train":
            # A train config is a RECIPE — LoRA shape, optimizer, schedule, sequence
            # length — and nothing else. The model, the data and the seed are LAUNCH
            # ARGUMENTS (`uv run train --config configs/train/sft.yaml model=qwen36
            # data_repo=<org>/<mix> seed=0`); thinking mode is the model's profile fact. One file trains
            # every arm and an organism is named from what it was launched on. The resolved
            # config that actually ran (launch arguments included) travels with the adapter
            # as its train_config.yaml. The per-arm configs that predate this live in
            # configs/train/archive/.
            check_style(stem, what="recipe (train config stem)")
            head = stem.split("-")[0]
            try:
                key = model_key(head)
            except ValueError:
                key = ""
            if key:
                raise NamingError(
                    f"train config stem {stem!r} starts with the model key {key!r}. A train "
                    f"config is a recipe; the model is a launch argument (`model={key}`), so "
                    "name the recipe (`lora`, `lora-lowlr`) and pass the model when you run it.")
            launch = [k for k in ("model", "data_repo", "data_file", "data_revision",
                                  "data_path", "thinking", "hf_repo") if k in _yaml(path)]
            if launch:
                raise NamingError(
                    f"train config {stem!r} declares {launch}, which are launch arguments of "
                    "`uv run train`, not recipe fields: a recipe names no model and no data, "
                    "so one file trains every arm. Drop them and pass them on the command line "
                    "(`model=qwen36 data_repo=<org>/<mix>`); thinking mode is the model "
                    "profile's fact (configs/models/<key>.yaml).")
        elif folder == "configs/eval":
            # An eval config is a KIND — the registry default for that eval — so its stem
            # is the eval's own name, spelled exactly as the registry spells it. Checked
            # against the registry rather than against the grammar, because the point is
            # that the two cannot drift: `configs/eval/<key>.yaml` is findable from the
            # key and the key is findable from the file.
            from src.eval import EVALS

            if stem not in EVALS:
                raise NamingError(
                    f"eval config {stem!r} is not a registered eval. Every config here is "
                    f"one eval's default and carries its full name ({', '.join(sorted(EVALS))}); "
                    "a config for a specific comparison is not a kind and does not live here.")
        elif folder.startswith("configs/eval/"):
            # The other home an eval's configs may have: a folder named for the eval, holding
            # its PROTOCOLS (`configs/eval/odcv/lite.yaml`, `.../heavy.yaml`), one of which the
            # registry names as the default. The folder carries the eval's name, so the file
            # is still findable from the key; the stem names the protocol.
            from src.eval import EVALS

            name = folder.removeprefix("configs/eval/").split("/")[0]
            if name not in EVALS:
                raise NamingError(
                    f"eval config folder {name!r} is not a registered eval. An eval's configs "
                    f"live at configs/eval/<eval>.yaml or under configs/eval/<eval>/ "
                    f"({', '.join(sorted(EVALS))}).")
            check_style(stem, what="eval protocol (config stem)")
        else:
            # A probe or endpoint config names an EXPERIMENT, not a style, so the style
            # rules apply except the one that is about styles: a probe of the 716-row
            # arm may say so, because that number is a fact about the arm it probes.
            check_style(stem, what="config stem", numbers_ok=True)
    except ValueError as e:
        # NamingError for a bad stem, plain ValueError for an unregistered model
        # (src/model_profile.py): both are the same thing to a reader of the lint.
        return str(e)
    return _seeded(path, stem, folder)


def lint_repo(root: str | Path = ".") -> list[Finding]:
    """Every naming violation in the tracked tree, as findings.

    Two checks, because two things are hand-written: config stems (undated, unseeded, and
    shaped for their stage) and literal figure filenames in code (dated). Artifact names
    are not checked here — they are built by the functions above and validated as they are
    minted, which is the only moment a check can still change the outcome.
    """
    root = Path(root).resolve()
    findings: list[Finding] = []
    by_folder: dict[str, list[str]] = {}
    for path in _tracked_files(root):
        rel = path.relative_to(root).as_posix()
        if rel.startswith("configs/") and rel.endswith((".yaml", ".yml")):
            if "/archive/" not in rel:
                detail = _check_config(rel, path.stem, path)
                if detail:
                    findings.append(Finding(rel, detail))
                else:
                    by_folder.setdefault(path.parent.as_posix(), []).append(path.stem)
        if path.suffix != ".py" or not path.exists() or "third_party" in rel:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for fig in sorted(set(_FIGURE_LITERAL.findall(text))):
            if "*" in fig:
                continue                       # a glob reads names, it does not make one
            bare = _FIGURE_PLACEHOLDER.sub("", fig).rsplit(".", 1)[0]
            if re.search(r"[a-z]{3}", bare) and not name_date(fig):
                findings.append(Finding(rel, (
                    f"figure filename {fig!r} carries no date — build it with "
                    "src.naming.figure_path(out_dir, subject) so the plot says when it "
                    "was made and which arm it shows.")))
    for folder, stems in sorted(by_folder.items()):
        try:
            check_distinct(stems, what=f"config names in {folder}")
        except NamingError as e:
            findings.append(Finding(folder, str(e)))
    return findings


def cli(root: str = ".", quiet: bool = False) -> int:
    """The lint as a command; exit 1 on any violation.

    Not a pipeline stage: the law is enforced where names are MADE, not by anyone
    remembering to run this. It exists because `.git/hooks/pre-push` needs something to
    invoke — `uv run --quiet python -m src.naming`.
    """
    findings = lint_repo(root)
    if findings:
        print(f"!!! {len(findings)} naming violation(s) — see src/naming.py for the law\n")
        for f in findings:
            print(f"  {f}\n")
        print("Nothing may be pushed (to git or to Hugging Face) under these names.")
        return 1
    if not quiet:
        print("names OK — every config stem is undated, unseeded and shaped for its "
              "stage, and every figure name is dated.")
    return 0


def main() -> None:
    import sys

    import fire

    sys.exit(fire.Fire(cli))


if __name__ == "__main__":
    main()
