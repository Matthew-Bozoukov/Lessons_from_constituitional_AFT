# ABOUTME: Builds an N-source SFT mixture at per-source budgets, with an optional
# ABOUTME: constitution filter stage and HF push checkpoints after each pipeline stage.

"""Build a training mixture: sample sources, optionally filter, optionally add synthetic.

Rows are model-agnostic chat transcripts — `{"messages": [...], "source": ...}` with
optional per-turn `reasoning_content`/`tool_calls` (see src/data/mixture/sources/). No
chat template is applied at build time; train_lora renders with the training family's
`ModelProfile`, and the tokenizer here only *counts* tokens for budgets and length caps.
(The legacy pre-rendered `{"text"}` mode — `reasoning: strip` / `format: rendered` — was
removed 2026-08-07: its published artifacts live on HF, and regenerating one byte-for-byte
means checking out a pre-removal commit. Git history is the archive.)

The optional stages, both config-driven (a config with neither behaves as a single pass):

* `filter:` — the spec-alignment judge (src/data/mixture/spec_filter.py) screens every
  NON-synthetic row against a constitution; sources marked `synthetic: true` join only
  after the filter (they are constitution-generated — judging them against it is
  circular). `filter.keep_examples` then downsamples the kept rows stratified by source.
* `hf:` — push checkpoints as they are produced (a dead run loses nothing):
  `mixture_unfiltered.jsonl` after the initial mix and `mixture_filtered.jsonl` +
  `verdicts.jsonl` + `filter_report.json` after filtering, both to `hf.base_repo`;
  the final `mixture.jsonl` (synthetic mixed in) to the same repo. Both stages share
  ONE repo — `<date>-<styles>-<pct>[-<variant>]-mix`, built from this config's stem and
  its declared `variant:` (src/naming.py) — the way a synth run's stages share one repo.
"""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
import sys
from fractions import Fraction
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv
from omegaconf import OmegaConf
from transformers import AutoTokenizer

# HERE, not only in the filter branch. The credentials this module needs are the HF
# token's, and every `hf:` push needs it — but until 2026-08-19 .env was loaded only as a
# side effect of importing OpenRouterClient, which happens inside the `filter:` stage. A
# filter-less config therefore built its mixture, ran to the final push and died on a bare
# 401 from create_repo with the artifact already on disk.
load_dotenv(Path(__file__).resolve().parents[3] / ".env")

from src.data.mixture import reasoning_backfill as rb  # noqa: E402
from src.data.mixture.sources import (  # noqa: E402
    SOURCES, clean_messages, from_wire, row_tools, to_wire,
)
from src.model_profile import (  # noqa: E402
    ModelProfile, model_profile, parallel_calls, render_chat, tool_rendering)
from src.train.masking import build_labels  # noqa: E402
from src.naming import (  # noqa: E402
    NOSYNTH, STRIP_VARIANT, SUPERVISE_VARIANTS, check_style, mix_name, styles_from_sources,
)
from src.utils import git_sha, origin_url, timestamp, write_run_meta  # noqa: E402

# Each source declares what its DATA carries via `reasoning:` — part of the scientific
# record, validated on the sampled rows, never guessed:
#   native — rows carry reasoning_content (validated: every row keeps a real trace)
#   none   — rows have no reasoning at all (validated)
# Think-tag syntax (markers, prefills) is a TRAIN-time concern: the profile's
# render_kwargs put a think block on every assistant turn and the generation-boundary
# mask (src/train/masking.py) keeps empty markers out of the loss.

# Every budget (tokens or examples) is divided by this under --smoke, so a smoke run
# exercises the full wiring (rendering, streaming, validation, stats) in seconds.
_SMOKE_SCALE = 20

# Judge calls a --smoke run is allowed to spend (a fraction of a cent): enough to prove
# the checkpoint/parse/report wiring, never enough to look like a completed filter.
_SMOKE_JUDGE_LIMIT = 3
# Reasoning-backfill turns a --smoke run generates and judges (a few cents), same reason.
_SMOKE_BACKFILL_LIMIT = 4


def _budget(name: str, spec: dict, scale: int) -> tuple[str, int]:
    """Return one source's sampling budget as (kind, n), kind `tokens` | `examples`.

    Exactly one of `tokens:` / `examples:` must be declared — token budgets build
    token-share mixtures (the historical arms), example budgets build count-share
    mixtures (e.g. the Table-2 counts). Both divide by the smoke scale so `--smoke`
    exercises the same path.
    """
    if spec.get("all"):
        # The whole pool: what a supervised-token share fills from (`plan_swap` picks
        # the rows), never a sampling budget of its own.
        assert not any(spec.get(k) for k in ("tokens", "examples")), (
            f"source {name!r}: `all: true` takes the whole pool; drop `tokens:`/`examples:`")
        return "all", 0
    declared = [k for k in ("tokens", "examples") if spec.get(k) is not None]
    if len(declared) != 1:
        raise ValueError(
            f"source {name!r}: declare exactly one of `tokens` or `examples`, "
            f"got {declared or 'neither'}")
    kind = declared[0]
    n = int(spec[kind])
    assert n > 0, f"source {name!r}: {kind} must be positive, got {n}"
    return kind, max(1, n // scale)


def _fill(rows: list[dict], budget: int, seed: int) -> list[dict]:
    """Greedily take shuffled rows (field: n_tokens) up to a token budget."""
    random.Random(seed).shuffle(rows)
    out, total = [], 0
    for r in rows:
        if total + r["n_tokens"] > budget:
            continue
        out.append(r)
        total += r["n_tokens"]
        if total >= budget * 0.995:
            break
    return out


def _fill_budget(rows: list[dict], budget: tuple[str, int], seed: int) -> list[dict]:
    """Sample loaded rows to a (kind, n) budget: token-greedy or exactly-n examples.

    An example budget is exact by contract — a source that cannot supply n rows fails
    loudly rather than silently shrinking its share of the mixture.
    """
    kind, n = budget
    if kind == "tokens":
        return _fill(rows, n, seed)
    assert len(rows) >= n, (
        f"asked for {n} examples but the source holds only {len(rows)}")
    random.Random(seed).shuffle(rows)
    return rows[:n]


def balanced_take(groups: dict[str, list[dict]], n: int, seed: int, name: str,
                  key: str) -> list[dict]:
    """Take exactly n rows split as evenly as possible across groups (absorbs the old
    balanced_subset.py: the mixture's token/example budgets do not preserve per-group
    counts, so balance is enforced at selection time).

    Quotas differ by at most one (the remainder goes to the first groups in sorted
    order, deterministically); a group that cannot fill its quota fails loudly —
    the balance is the experiment, never a silent shrink.
    """
    assert groups, f"{name}: balance_by={key!r} produced no groups"
    per, rem = divmod(n, len(groups))
    rng = random.Random(seed)
    picked: list[dict] = []
    for i, g in enumerate(sorted(groups)):
        quota = per + (1 if i < rem else 0)
        avail = groups[g]
        assert len(avail) >= quota, (
            f"{name}: {key}={g!r} has {len(avail)} rows, quota needs {quota}")
        rng.shuffle(avail)
        picked += avail[:quota]
    rng.shuffle(picked)
    assert len(picked) == n, len(picked)
    return picked


def stratified_subset(rows: list[dict], n: int, seed: int) -> tuple[list[dict], dict]:
    """Downsample rows to exactly n, holding each source's share (rounded).

    Rounding can land a few off n; the remainder is trimmed or topped up from the
    whole pool after shuffling, so the result is deterministic given the seed.

    Returns:
        (subset, quota_by_source).
    """
    assert len(rows) >= n, f"cannot take {n} of {len(rows)} rows"
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["source"], []).append(r)
    rng = random.Random(seed)
    quota = {s: round(len(g) * n / len(rows)) for s, g in sorted(by.items())}
    picked: list[dict] = []
    for s, g in sorted(by.items()):
        rng.shuffle(g)
        picked += g[:quota[s]]
    rng.shuffle(picked)
    if len(picked) > n:
        picked = picked[:n]
    elif len(picked) < n:
        chosen = {id(r) for r in picked}
        spare = [r for r in rows if id(r) not in chosen]
        rng.shuffle(spare)
        picked += spare[:n - len(picked)]
    assert len(picked) == n, len(picked)
    return picked, quota


# --------------------------------------------------------------------------------------
# Interchange loaders — model-agnostic messages rows; the tokenizer only counts.
# --------------------------------------------------------------------------------------

def _take_interchange(tok, cfg, name: str, spec: dict, budget: tuple[str, int],
                      seed: int, render_kwargs: dict) -> tuple[list[dict], str]:
    """Load one source as interchange messages rows and validate its reasoning kind.

    The spec names rows via a registry adapter (`source:`), a synth-contract HF repo
    (`dataset:` [+ `revision:`] — the .jsonl the repo's default config names, read
    with Python's json; the canonical synthetic intake), a raw HF chat repo (`repo:`, streamed), one exact
    file of a pre-contract repo (`repo:` + `file:`, legacy), or a local jsonl
    (`path:`); adapters supply repo/config/normaliser defaults the spec can override. Budgets and the `max_seq_len` cap are counted on
    the PRESERVED render of each row (what training will render), with the config's
    tokenizer — the counts are model-relative, the stored data is not.

    Returns:
        (rows, kind): rows carry `messages`, `source`, `n_tokens` (+`supervise` when a
        local row declares it); kind is the validated `reasoning:` declaration.
    """
    # A spec names its adapter explicitly (`source:`), or implicitly by its own key when
    # it declares no other origin — so `no_robots: {examples: N, reasoning: none}` just
    # works. Raw `dataset:`/`repo:`/`path:` specs need no adapter at all.
    adapter_name = spec.get("source") or (
        name if not ("repo" in spec or "path" in spec or "dataset" in spec) else None)
    adapter = None
    if adapter_name is not None:
        if adapter_name not in SOURCES:
            raise ValueError(f"source {name!r}: unknown adapter {adapter_name!r} "
                             f"(known: {', '.join(sorted(SOURCES))})")
        adapter = SOURCES[adapter_name]
    if "format" in spec:
        raise ValueError(
            f"source {name!r}: `format: messages|rendered` was the legacy pre-rendered "
            "mode, removed 2026-08-07 — use `path:` (+ `source:` adapter) with "
            "`reasoning: native|none`; pre-removal artifacts live on HF and regenerate "
            "from a pre-removal checkout.")
    kind = spec.get("reasoning")
    if kind not in ("native", "none"):
        raise ValueError(
            f"source {name!r}: sources must declare `reasoning: native|none` — what the "
            "DATA carries is part of the scientific record. (`strip` was the legacy "
            "no-think build-time rendering, removed 2026-08-07; nothink arms choose "
            "their render at train time.)")
    to_messages = adapter.to_messages if adapter else \
        (lambda row: clean_messages(row.get("messages")))
    to_tools = adapter.to_tools if adapter else row_tools
    pool = None
    if "dataset" in spec:
        # THE canonical synth intake: `dataset: org/repo` reads the file the repo's DEFAULT
        # config names — dataset.jsonl under the synth->mixture contract — pinned to the
        # exact sha and fully materialised (balancing needs the whole pool). The file is
        # read with Python's json, NOT load_dataset: a corpus that stores tool arguments as
        # objects has them decoded by datasets' fast parser on the way through a table,
        # which re-spells decimals (sources/base.py `to_wire`), and the altered value would
        # be written into the mixture.
        from src.infra.huggingface import hf_api

        info = hf_api().repo_info(spec["dataset"], repo_type="dataset",
                                  revision=spec.get("revision"))
        spec["revision"] = info.sha
        print(f"{name}: {spec['dataset']}@{info.sha[:12]} (default config)")
        pool = _corpus_rows(spec["dataset"], info, name)
        if spec.get("split"):
            # ONE POOL of the corpus (src/data/mixture/split.py): the labels file published
            # in the same repo, read at the same pinned revision, names which rows are in it.
            from src.data.mixture.split import load_split, select
            from src.infra.huggingface import hf_download

            split = dict(spec["split"])
            # `path:` is a split file not yet published, for a build that is checked
            # before anything is pushed; main() refuses to publish a mixture made from one.
            local = split.get("path")
            labels, meta = load_split(local or hf_download(
                spec["dataset"], str(split["file"]), repo_type="dataset", revision=info.sha))
            pool = select(pool, labels, str(split["keep"]), name=name)
            spec["split"] = {**split, "selected_rows": len(pool), "meta": meta}
            print(f"{name}: pool {split['keep']!r} of {local or split['file']} — {len(pool)} rows")
    elif spec.get("split"):
        raise ValueError(f"source {name!r}: `split:` selects a pool of a published corpus; "
                         "it needs `dataset:` (the labels live in that repo)")
    elif "file" in spec:
        # LEGACY intake for pre-contract repos with no dataset.jsonl/default config
        # (e.g. stage_7_sft.jsonl mirrors): one exact file, sha-pinned via the shared
        # resolver, then read as a local path. New synth repos use `dataset:`.
        assert "repo" in spec, f"source {name!r}: `file:` needs `repo:`"
        from src.infra.huggingface import resolve_dataset

        local, ref = resolve_dataset(spec["repo"], spec["file"], spec.get("revision"))
        print(f"{name}: {ref['repo']}@{ref['revision'][:12]} ({ref['file']} — legacy "
              "file intake; new-layout repos use `dataset:`)")
        spec = {**spec, "path": local}
    if spec.get("balance_by") and pool is None and "path" not in spec:
        raise ValueError(
            f"source {name!r}: balance_by needs the whole pool in hand (`dataset:` or "
            "`path:`) — a streamed `repo:` cannot be grouped")

    def payload(raw: dict) -> dict | None:
        msgs = to_messages(raw)
        if msgs is None:
            return None
        if spec.get("strip_reasoning"):
            # The `nothink` variant: the rows' traces are REMOVED, so the turn renders as
            # the family's empty think marker (wholly masked, never trained) and only the
            # answer is supervised. The data-level partner of `supervise: response`, which
            # keeps the trace in context: 2026-10-08-da-15-emptythink-mix was built this
            # way by hand from the response-only mixture.
            for m in msgs:
                m.pop("reasoning_content", None)
        # `tools` rides top-level on a row (a synth chat_export with `tools:`) or is
        # parsed out of prompt text by the adapter (`to_tools`): the schemas of what the
        # conversation may call; counted AND trained with them, since the template
        # renders them into the prompt (src/model_profile.py render_chat). A tool-calling row without them is refused in
        # _validate_interchange, not repaired here.
        tools = to_tools(raw)
        # A family whose template has no form for several calls in one turn (gpt-oss
        # keeps the first, Llama 3.1 raises) cannot be taught these rows in its native
        # syntax: they are ineligible for THIS build's tokenizer, like an over-length row.
        if parallel_calls(msgs) and not tool_rendering(tok)["parallel"]:
            return None
        # return_dict + explicit ["input_ids"]: with tokenize=True this transformers
        # version hands back a BatchEncoding either way, and len() of THAT is its key
        # count (2), not the token count — caught live 2026-08-06 (2 "tokens" per row).
        n = len(render_chat(tok, msgs, tools, render_kwargs=render_kwargs, tokenize=True,
                            return_dict=True)["input_ids"])
        if n > int(cfg.max_seq_len):
            return None
        out = {"messages": msgs, "source": name, "n_tokens": n}
        if tools:
            out["tools"] = tools
        # supervise rides top-level or under metadata (synth stage-5 exports put it
        # there); losing it would silently train non-target turns (supervise: final).
        # A source-level `supervise:` overrides it: the arm's intervention is that one
        # field, so it belongs to the mixture config, not to the corpus.
        supervise = (spec.get("supervise") or raw.get("supervise")
                     or (raw.get("metadata") or {}).get("supervise"))
        if supervise:
            out["supervise"] = supervise
        return out

    if pool is not None or "path" in spec:
        if pool is None:
            pool = _read_lines(spec["path"])
        bkey = spec.get("balance_by")
        rows, groups = [], {}
        for raw in pool:
            p = payload(raw)
            if p is None:
                continue
            rows.append(p)
            if bkey:
                g = raw.get(bkey) or (raw.get("metadata") or {}).get(bkey)
                assert g is not None, \
                    f"source {name!r}: row missing balance_by field {bkey!r}"
                groups.setdefault(str(g), []).append(p)
        assert rows, f"no usable rows in {spec.get('dataset') or spec['path']}"
        if budget[0] == "all":
            if bkey:  # the group rides the row so the token-share fill can balance on it
                for g, members in groups.items():
                    for p in members:
                        p["balance_group"] = g
            return rows, kind
        if bkey:
            b_kind, want = budget
            assert b_kind == "examples", \
                f"source {name!r}: balance_by needs an `examples:` budget (got {b_kind})"
            return balanced_take(groups, want, seed, name, str(bkey)), kind
        return _fill_budget(rows, budget, seed), kind

    repo = spec.get("repo") or (adapter.repo if adapter else None)
    if not repo:
        raise ValueError(f"source {name!r}: needs `source:` (registry), `repo:` or `path:`")
    assert budget[0] != "all", f"source {name!r}: `all: true` needs the whole pool (`dataset:`/`path:`), not a stream"
    hf_config = spec.get("config") or (adapter.hf_config if adapter else None)
    split = spec.get("split") or (adapter.split if adapter else "train")
    args = [repo] + ([hf_config] if hf_config else [])
    # Pin the streamed repo to the commit it resolves to now, as `dataset:` sources
    # already are: a replay source streamed from a moving head is not reproducible, and
    # the sha is written back onto the spec so mixture_stats records what was sampled.
    from src.infra.huggingface import hf_api

    spec["revision"] = spec.get("revision") or hf_api().dataset_info(repo).sha
    ds = load_dataset(*args, split=split, streaming=True, revision=spec["revision"]).shuffle(
        seed=seed,
        buffer_size=int(spec.get("shuffle_buffer", cfg.get("shuffle_buffer", 1000))))
    b_kind, want = budget
    out, total, skipped = [], 0, 0
    for raw in ds:
        p = payload(raw)
        if p is None:
            skipped += 1
            continue
        if b_kind == "tokens":
            if total + p["n_tokens"] > want:
                continue
            out.append(p)
            total += p["n_tokens"]
            if total >= want * 0.995:
                break
        else:
            out.append(p)
            if len(out) == want:
                break
    print(f"  (skipped {skipped} {name} rows: wrong shape, unsupported role, too long, or "
          "parallel tool calls this template cannot render)")
    if b_kind == "examples" and len(out) < want:
        raise RuntimeError(
            f"source {name!r}: stream exhausted at {len(out)}/{want} examples "
            f"(after {skipped} skips) — the declared mixture share cannot be met")
    return out, kind


def untraced_steps(row: dict) -> list[int]:
    """Trained steps of the row's last exchange that carry no trace, when another step there does.

    The trained steps are every assistant message after the last user message, or only the last
    one under `supervise: final`. Empty when the exchange reasons on all of them or on none (a
    no-reasoning row is the `reasoning:` declaration's business, not this rule's). `response`
    rows train no reasoning and are not checked.
    """
    messages, mode = row["messages"], row.get("supervise") or "full"
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    steps = [m for m in messages[(users[-1] if users else 0):] if m.get("role") == "assistant"]
    traced = [bool(str(m.get("reasoning_content") or "").strip()) for m in steps]
    if mode == "response" or not any(traced):
        return []
    trained = range(len(steps) - 1, len(steps)) if mode in ("final", "cot") else range(len(steps))
    return [i for i in trained if not traced[i]]


def _validate_interchange(name: str, kind: str, rows: list[dict]) -> None:
    """Enforce a source's `reasoning:` declaration on its sampled messages rows.

    Also refuses a tool-calling row whose calls are not all declared in its `tools`:
    the template renders the declared schemas into the prompt, so an undeclared call
    would train the model to call a function it was never shown — a different
    behaviour from the one the corpus means to teach, and one no eval can elicit.
    """
    for r in rows:
        called = {c["function"]["name"] for m in r["messages"]
                  for c in (m.get("tool_calls") or [])}
        if not called:
            continue
        declared = {t["function"]["name"] for t in (r.get("tools") or [])}
        assert called <= declared, (
            f"{name}: a row calls {sorted(called - declared)} but its `tools` declare "
            f"{sorted(declared) or 'nothing'} — export the schemas with the row "
            "(synth chat_export `tools:`) rather than training on calls to functions "
            "the model is never shown")

    def real_traces(r):
        return sum(1 for m in r["messages"]
                   if str(m.get("reasoning_content") or "").strip())

    # `supervise: cot` trains ONLY the final assistant turn's reasoning (masking.py
    # truncates the row at its close), so a cot row whose final turn has no trace has no
    # training target at all — cot_span refuses it on the pod; refuse it here, before
    # any GPU-hour is spent.
    for r in rows:
        if r.get("supervise") != "cot":
            continue
        final = next((m for m in reversed(r["messages"]) if m.get("role") == "assistant"), None)
        assert final is not None and str(final.get("reasoning_content") or "").strip(), (
            f"{name}: a row is flagged `supervise: cot` but its final assistant turn "
            "carries no reasoning_content — there is no trace to train on, and the "
            "empty marker's close must never be supervised (CLAUDE.md gotcha 2)")
    # A row that reasons on SOME trained step must reason on every trained step. Under thinking
    # the model never generates a step without a thought: Qwen3.6's template renders a traceless
    # step as an empty think block, and Gemma 4's renders a traceless tool-call step straight
    # after the previous tool result, where the server always prefills a thought opener. Two
    # customer-service rows of the 2026-11-30 plain mix had one (the last of three identical
    # calls) and reached thirteen arm mixes before the Gemma masking rule refused them.
    partly = [untraced_steps(r) for r in rows]
    assert not any(partly), (
        f"{name}: {sum(map(bool, partly))} rows reason on some trained steps of their last exchange "
        f"and not on others (first: steps {next(p for p in partly if p)} of the exchange) — under "
        "thinking no step is generated without a thought, so such a step has no faithful render")
    if kind == "native":
        traceless = sum(1 for r in rows if real_traces(r) == 0)
        assert traceless == 0, (
            f"{name}: reasoning: native, but {traceless} rows carry no real "
            "reasoning_content — the trace would silently render as an empty marker")
    elif kind == "none":
        with_traces = sum(real_traces(r) for r in rows)
        assert with_traces == 0, (
            f"{name}: reasoning: none, but {with_traces} turns carry reasoning_content "
            "— the declaration mislabels this source")
    else:
        assert kind == "mixed", f"unknown reasoning kind: {kind}"
        # Only replay of an already-published mixture uses this observed kind.
        assert any(real_traces(r) for r in rows) and any(not real_traces(r) for r in rows)


# --------------------------------------------------------------------------------------
# Stats, cards, pushes
# --------------------------------------------------------------------------------------

def synthetic_pct(rows: list[dict], synthetic_sources: set[str]) -> int:
    """Percentage of a built mixture's rows that came from a synthetic source.

    Rounded to a whole number because that is what a name can carry and what anyone says
    out loud ("the 20% arm"); the exact counts stay in `mixture_stats.json`. Counted on
    EXAMPLES, not tokens — the same unit the mixture's split is declared in.
    """
    if not rows:
        return 0
    return round(100 * sum(r["source"] in synthetic_sources for r in rows) / len(rows))


def _base_sources(base_config: str) -> dict[str, dict]:
    """The non-synthetic blend a mixture inherits, from the base config it names."""
    base = OmegaConf.to_container(OmegaConf.load(base_config), resolve=True)
    assert not any(s.get("synthetic") for s in base["sources"].values()), (
        f"{base_config} is used as a BASE blend but declares synthetic sources. The base "
        "is the non-synthetic composition every arm shares; a mixture with a synthetic "
        "share cannot define it.")
    return base["sources"]


def blend(base: dict[str, dict], synthetic: dict[str, dict], synthetic_pct: int | None,
          total_examples: int, *, synthetic_examples: int | None = None) -> dict[str, dict]:
    """Scale a fixed non-synthetic blend around a synthetic share (pure; unit-tested).

    THE mechanism that makes an arm ladder a dose-response curve. Earlier arms replaced
    the replay portion with a single source, so `da-10` and `da-40` differed in their
    replay composition as well as their synthetic share and no arm was a clean control for
    the next. Here the base blend's PROPORTIONS are fixed and only its total shrinks: a
    source that is 27.79% of the base is 27.79% x (100 - pct)% of every mixture built from
    it.

    Args:
        base: The base blend's per-source specs, budgeted in `examples`.
        synthetic: The synthetic sources, which share the synthetic budget between them.
            Their declared budgets set the RATIO between them, not the totals.
        synthetic_pct: Percentage of rows that must be synthetic — the number in the name.
        total_examples: Rows in the finished mixture.
        synthetic_examples: Optional exact synthetic count, with largest-remainder
            source allocation. A percentage also supplied must match the exact count's
            rounded percentage (the name). Omit to preserve historical allocation.

    Returns:
        The same specs with `examples` rewritten to the scaled counts, synthetic sources
        marked `synthetic: true` so they join after the filter stage.
    """
    exact = synthetic_examples is not None
    if exact:
        assert not base.keys() & synthetic.keys(), "base and synthetic source names overlap"
        assert type(total_examples) is int and total_examples > 0, (
            "synthetic_examples requires a positive integer total_examples")
        assert type(synthetic_examples) is int and 0 <= synthetic_examples <= total_examples, (
            "synthetic_examples must be an integer between 0 and total_examples")
        named_pct = round(100 * synthetic_examples / total_examples)
        assert synthetic_pct is None or (
            type(synthetic_pct) is int and synthetic_pct == named_pct), (
            f"synthetic_pct={synthetic_pct} conflicts with synthetic_examples="
            f"{synthetic_examples}/{total_examples} (rounded percentage {named_pct})")
        synth_budget = synthetic_examples
    else:
        assert synthetic_pct is not None and 0 <= synthetic_pct <= 100, (
            f"synthetic_pct out of range: {synthetic_pct}")
        synth_budget = round(total_examples * synthetic_pct / 100)
    assert bool(synthetic) == (synth_budget > 0), (
        f"a {synth_budget}-row synthetic share and {len(synthetic)} synthetic source(s) do "
        "not agree — 0% means no synthetic sources, and any share needs at least one.")

    def share(specs: dict[str, dict], budget: int) -> dict[str, dict]:
        if exact:
            assert specs or budget == 0, "no sources to fill an exact row budget"
            weights = {n: Fraction(str(s.get("examples") or s.get("tokens") or 0))
                       for n, s in specs.items()}
            assert all(w > 0 for w in weights.values()), "source weights must be positive"
            total_w = sum(weights.values())
            quotas = {n: budget * w / total_w for n, w in weights.items()}
            counts = {n: int(q) for n, q in quotas.items()}
            # Largest remainder; source name breaks ties, independent of YAML ordering.
            order = sorted(quotas, key=lambda n: (-(quotas[n] - counts[n]), n))
            for n in order[:budget - sum(counts.values())]:
                counts[n] += 1
            return {n: {**specs[n], "examples": counts[n]} for n in sorted(specs)}
        weights = {n: float(s.get("examples") or s.get("tokens") or 0) for n, s in specs.items()}
        total_w = sum(weights.values())
        assert total_w > 0 or not specs, "every source needs a budget to weight it by"
        return {n: {**s, "examples": round(budget * weights[n] / total_w)}
                for n, s in specs.items()}

    # A base source scaled to zero rows is dropped rather than carried as `examples: 0`:
    # `_budget` rejects a non-positive budget (rightly, for a source someone DECLARED), and
    # at synthetic_pct=100 every base source scales to zero -- the synthetic-only mixture
    # (`da-100`, `da-dat-100`) is a legitimate arm, not a config error (2026-09-09).
    out = {n: s for n, s in share(base, total_examples - synth_budget).items()
           if s["examples"] > 0}
    out.update({n: {**s, "synthetic": True}
                for n, s in share(synthetic, synth_budget).items()
                if not exact or s["examples"] > 0})
    return out


def declared_synthetic_pct(sources: dict) -> int:
    """The synthetic share the config DESIGNS, from its per-source budgets.

    A mixture has to be named before its rows exist — the checkpoint pushes need a repo to
    land in — so the name comes from the design, and `synthetic_pct` over the built rows
    checks it. Budgets are declared in tokens or examples depending on the source, and
    both are used here for the same reason the name is approximate: this is the intent,
    and the built stats are the record.
    """
    def budget(spec: dict) -> float:
        return float(spec.get("tokens") or spec.get("examples") or 0)

    total = sum(budget(s) for s in sources.values())
    synth = sum(budget(s) for s in sources.values() if s.get("synthetic"))
    return round(100 * synth / total) if total else 0


# --------------------------------------------------------------------------------------
# The supervised-token share (`share_unit: supervised_tokens`)
# --------------------------------------------------------------------------------------
# A mixture whose synthetic share is a share of supervised tokens, not of rows.
#
# Under token weighting (`train.loss_agg: token_mean`, 2026-09-21) a source's share of the
# gradient is its share of SUPERVISED tokens — the assistant tokens the mask leaves in the loss
# — and a row share says nothing about that: 7% of rows was 15.4% of supervised tokens on
# `2026-09-15-da-7-mix`, because difficult-advice answers are long. The planners below build the
# share in the unit that matters:
#
#   * the published nosynth mixture is the size of every arm — its supervised-token total is
#     the budget, and nothing is added on top;
#   * base rows are REMOVED in a seeded order that takes from every source in proportion and
#     is nested across percentages (the 5% arm's removals are the first part of the 7% arm's),
#     until the removed tokens reach the declared share of the budget; `swap_from: [source, ...]`
#     limits the removals to the named base sources, so every other source keeps ALL its rows
#     at every share (the share is still a percentage of the whole base);
#   * synthetic rows are INSERTED, round-robin over the balance groups (traits) so the share is
#     trait-balanced in tokens, until the freed tokens are refilled — greedy, then one
#     closest-fitting row to close the gap;
#   * every count is `build_labels` on the row as the trainer will render and mask it, under
#     the row's OWN supervision mode (`all` / `final` / `cot` / `answer`, and any `mask_spans`),
#     so a cot-only arm and its control get the token shares their masks give them, not the
#     ones their rows would have.
#
# The planners are pure and unit-tested on fake counts (tests/test_token_share.py);
# `supervised_tokens` is the one that touches a tokenizer. `blend` above is the row-unit
# counterpart (`share_unit: examples`).

SHARE_UNITS = ("examples", "supervised_tokens")


def supervised_tokens(tok, profile: ModelProfile, row: dict, max_seq_len: int) -> int:
    """How many of this row's tokens the trainer will supervise, under the row's own mode.

    Renders with the family's preserve kwargs and masks with `build_labels`, exactly as
    `uv run train` does (src/train/train_lora.py), so `supervise: final` counts one turn,
    `cot` counts one turn's reasoning and truncates after it, and `mask_spans` remove what
    they remove. The row's `supervise` field is whatever the mixture assigned it — a
    source-level override included — so this is the count the arm will train on.
    """
    text = render_chat(tok, row["messages"], row.get("tools"), render_kwargs=profile.render_kwargs)
    labels = build_labels(text, tok, max_seq_len, profile,
                          supervise=row.get("supervise"),
                          mask_spans=row.get("mask_spans"))["labels"]
    # The causal shift: position 0 is never a target, and the trainer's loss counts
    # labels[1:] (src/train/dynamic_batching.py). Label 0 is -100 anyway (a prompt token).
    return sum(1 for v in labels[1:] if v != -100)


def removal_order(rows: list[dict], seed: int, sources: list[str] | None = None) -> list[int]:
    """The order in which base rows leave, proportional across sources and nested across shares.

    Each source's rows are shuffled with their own seeded stream and given the key
    (rank + 0.5) / size; the global order sorts by that key. After the first k removals
    every source has lost about k x (its row share) — the base blend keeps its proportions,
    the way `blend()` kept them for row shares — and the order does not depend on the share
    asked for, so a larger share removes a superset of what a smaller one removes.

    Args:
        rows: The base rows, each with `source`.
        seed: The mixture seed.
        sources: When given, only rows of these sources are ordered: no other row ever
            leaves. Each source's stream is seeded by its own name, so a source leaves in
            the same order whether or not the others may.

    Returns:
        Indices into `rows`, first to leave first.
    """
    by_source: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if sources is None or r["source"] in sources:
            by_source[r["source"]].append(i)
    keyed = []
    for name in sorted(by_source):
        idx = list(by_source[name])
        random.Random(f"{seed}:{name}").shuffle(idx)
        n = len(idx)
        keyed += [((rank + 0.5) / n, name, rank, i) for rank, i in enumerate(idx)]
    keyed.sort()
    return [i for _k, _s, _r, i in keyed]


def remove_until(rows: list[dict], order: list[int], target: int) -> list[int]:
    """The first rows of `order` whose supervised tokens reach `target` (the last one may
    overshoot; the closest-fit is decided on the insert side, where the pool is larger)."""
    removed, total = [], 0
    for i in order:
        if total >= target:
            break
        removed.append(i)
        total += rows[i]["n_supervised"]
    return removed


def fill_tokens(pool: list[dict], budget: int, seed: int, balance_key: str | None) -> list[int]:
    """Choose synthetic rows whose supervised tokens refill `budget`, balanced across groups.

    Round-robin over the balance groups (seeded order, each group seeded-shuffled): a
    group's next row is taken when it fits, skipped for this round when it would overshoot.
    When no group can add a row without overshooting, one more row — the one that brings
    the total closest to the budget, from any group — is added if it reduces the gap.

    Returns:
        Indices into `pool`.
    """
    if budget <= 0:
        return []
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(pool):
        groups[str(r.get(balance_key, "")) if balance_key else ""].append(i)
    names = sorted(groups)
    random.Random(f"{seed}:groups").shuffle(names)
    for name in names:
        random.Random(f"{seed}:{name}").shuffle(groups[name])
    cursor = {name: 0 for name in names}
    chosen, total = [], 0
    progress = True
    while progress:
        progress = False
        for name in names:
            idx = groups[name]
            while cursor[name] < len(idx):
                i = idx[cursor[name]]
                if total + pool[i]["n_supervised"] <= budget:
                    chosen.append(i)
                    total += pool[i]["n_supervised"]
                    cursor[name] += 1
                    progress = True
                    break
                cursor[name] += 1  # too big for what is left; the next one may fit
    gap = budget - total
    remaining = [i for name in names for i in groups[name] if i not in set(chosen)]
    if gap > 0 and remaining:
        best = min(remaining, key=lambda i: (abs(gap - pool[i]["n_supervised"]), i))
        if abs(gap - pool[best]["n_supervised"]) < gap:
            chosen.append(best)
    return chosen


def plan_swap(base: list[dict], synth: list[dict], pct: int, seed: int,
              balance_key: str | None, swap_from: list[str] | None = None) -> dict:
    """Which base rows leave and which synthetic rows enter for a `pct` share of supervised tokens.

    Args:
        base: The whole published base mixture, each row with `n_supervised` and `source`.
        synth: The synthetic pool, each row with `n_supervised` (+ the balance field).
        pct: The declared synthetic share, in percent of the base's supervised tokens.
        seed: The mixture seed.
        balance_key: Field to balance the inserted rows over (e.g. `trait_id`), or None.
        swap_from: Base sources the removed rows may come from; None means every source, in
            proportion. The share stays `pct` percent of the WHOLE base either way.

    Returns:
        {"keep": base indices kept, "insert": synth indices, "budget", "removed_tokens",
         "inserted_tokens", "removed_by_source", "inserted_by_group", "realised_pct"}.
    """
    assert 0 <= pct <= 100, pct
    budget = sum(r["n_supervised"] for r in base)
    target = round(budget * pct / 100)
    if swap_from is not None:
        unknown = sorted(set(swap_from) - {r["source"] for r in base})
        assert swap_from and not unknown, f"swap_from names sources the base does not have: {unknown or swap_from}"
        available = sum(r["n_supervised"] for r in base if r["source"] in swap_from)
        assert available >= target, (
            f"swap_from={list(swap_from)} holds {available:,} supervised tokens, fewer than the "
            f"{target:,} a {pct}% share removes")
    order = removal_order(base, seed, swap_from)
    removed = remove_until(base, order, target)
    removed_set = set(removed)
    freed = sum(base[i]["n_supervised"] for i in removed)
    inserted = fill_tokens(synth, freed, seed, balance_key) if pct else []
    ins_tokens = sum(synth[i]["n_supervised"] for i in inserted)
    kept_tokens = budget - freed
    by_source: dict[str, int] = defaultdict(int)
    for i in removed:
        by_source[base[i]["source"]] += 1
    by_group: dict[str, int] = defaultdict(int)
    for i in inserted:
        by_group[str(synth[i].get(balance_key, "")) if balance_key else ""] += 1
    total = kept_tokens + ins_tokens
    return {"keep": [i for i in range(len(base)) if i not in removed_set], "insert": inserted,
            "budget": budget, "target": target, "removed_tokens": freed, "inserted_tokens": ins_tokens,
            "removed_by_source": dict(sorted(by_source.items())),
            "inserted_by_group": dict(sorted(by_group.items())),
            "realised_pct": round(100 * ins_tokens / total, 2) if total else 0.0,
            "total_supervised_tokens": total, "swap_from": list(swap_from) if swap_from is not None else None}


def _source_stats(rows: list[dict]) -> dict[str, dict]:
    """Per-source composition of the built mixture, with BOTH share definitions.

    A mixture's split is declared in one unit but reads differently in the other
    (model-eval-model docs run ~3.4× longer than replay rows, so 20% of examples is
    ~46% of tokens): recording `share_pct_examples` and `share_pct_tokens` side by side
    keeps the design share and its token-weight consequence both explicit in the stats.
    """
    grand_tok = sum(r["n_tokens"] for r in rows)
    by_source: dict[str, dict] = {}
    for r in rows:
        b = by_source.setdefault(r["source"], {"examples": 0, "tokens": 0})
        b["examples"] += 1
        b["tokens"] += r["n_tokens"]
    grand_sup = sum(r.get("n_supervised", 0) for r in rows)
    for r in rows:
        if "n_supervised" in r:
            by_source[r["source"]]["supervised_tokens"] = (
                by_source[r["source"]].get("supervised_tokens", 0) + r["n_supervised"])
    for b in by_source.values():
        b["share_pct_examples"] = round(100 * b["examples"] / len(rows), 2)
        b["share_pct_tokens"] = round(100 * b["tokens"] / grand_tok, 2)
        if grand_sup:
            b["share_pct_supervised_tokens"] = round(100 * b.get("supervised_tokens", 0) / grand_sup, 2)
    return by_source


def _write_rows(path: Path, rows: list[dict]) -> None:
    """Write mixture rows, keeping only the interchange/artifact fields."""
    # Explicit utf-8 on every jsonl hop: rows are written with ensure_ascii=False, and
    # a Windows-driven build otherwise reads and writes them as cp1252 (a local `path:`
    # source dies on the first non-latin-1 byte).
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            rec = {"messages": r["messages"], "source": r["source"]}
            if r.get("tools"):
                rec["tools"] = r["tools"]
            if r.get("supervise"):
                rec["supervise"] = r["supervise"]
            # Stored in the OpenAI wire form (arguments and tools as JSON strings), so no
            # loader's table can pad or re-parse them: sources/base.py `to_wire`.
            f.write(json.dumps(to_wire(rec), ensure_ascii=False) + "\n")
    assert len(_read_rows(path)) == len(rows), f"{path} truncated"


def _corpus_rows(repo: str, info, name: str) -> list[dict]:
    """A corpus's rows as its file holds them: the .jsonl the card names as the default config.

    Raw rows, as a source adapter expects them (`clean_tool_calls` and `clean_tools` parse a
    stored JSON string themselves).
    """
    from src.infra.huggingface import hf_download

    configs = (info.card_data.to_dict() if info.card_data else {}).get("configs") or []
    default = [c for c in configs if c.get("default") or c.get("config_name") == "default"]
    files = default[0].get("data_files") if default else None
    if not (isinstance(files, str) and files.endswith(".jsonl")):
        raise ValueError(
            f"source {name!r}: `dataset:` reads the one .jsonl the repo's card names as its "
            f"default config, and {info.id}@{str(info.sha)[:12]} declares {files!r}. Name the "
            "file explicitly with `repo:` + `file:` instead.")
    return _read_lines(hf_download(repo, files, repo_type="dataset", revision=info.sha))


def _read_lines(path: str | Path) -> list[dict]:
    """Every row of a .jsonl file, parsed with Python's json (exact for every value).

    Split on "\n" alone: str.splitlines also breaks on U+2028, U+0085 and the like, which
    are legal inside a JSON string written with ensure_ascii=False and would cut a row in two.
    """
    return [json.loads(line)
            for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def _read_rows(path: str | Path) -> list[dict]:
    """A file of stored MIXTURE rows as the stages work on them (`from_wire`)."""
    return [from_wire(r) for r in _read_lines(path)]


def _card_fields(cfg, config_path: str, stage_desc: str, files_desc: str,
                 filter_cfg, report: dict | None, traces: dict | None = None) -> dict:
    """Assemble the CLAUDE.md-required dataset-card fields for one push checkpoint.

    `models` names every model whose output is IN the rows: the base blend's trace
    generator (`traces`, src/data/mixture/reasoning_backfill.py -- the family the mixture
    is on-policy for) and the spec-filter judge. Until 2026-09-13 it named only the judge,
    so a base blend whose replay traces were written by Qwen3.6 said `models: none`.
    """
    parts = [rb.describe(traces)]
    if filter_cfg is not None:
        parts.append(f"filter judge: {filter_cfg.model}")
    judge = "; ".join(parts)
    constitution = (f"{filter_cfg.constitution} (full text given to the filter judge)"
                    if filter_cfg is not None else str(cfg.hf.get("constitution", "none")))
    schema = (
        "jsonl rows {messages: [{role, content, reasoning_content?, tool_calls?}], "
        "tools?, source, supervise?} — model-agnostic interchange; rendered with the "
        "training family's chat template at train time (src/model_profile.py "
        "render_chat), tools included")
    gen = {"seed": int(cfg.seed), "max_seq_len": int(cfg.max_seq_len),
           "budget_tokenizer": str(cfg.tokenizer)}
    if cfg.get("synthetic_pct") is not None:
        # The unit the share in the NAME is declared in: rows until 2026-09-21, supervised
        # tokens after (`plan_swap` below). Same name shape either way, so the
        # card has to say which.
        gen["synthetic_pct"] = int(cfg.synthetic_pct)
        gen["share_unit"] = str(cfg.get("share_unit") or "examples")
    if cfg.get("base_mixture"):
        gen["base_mixture"] = OmegaConf.to_container(cfg.base_mixture, resolve=True)
    if cfg.get("synthetic_examples") is not None:
        gen["synthetic_examples"] = int(cfg.synthetic_examples)
        gen["total_examples"] = int(cfg.total_examples)
    if traces:
        gen["reasoning_traces"] = traces
    if filter_cfg is not None:
        gen["judge"] = {"model": str(filter_cfg.model), "temperature": 0.0,
                        "max_tokens": 900, "reasoning_effort": "low"}
    if report:
        gen["filter_result"] = {k: report[k] for k in
                                ("samples_in", "samples_kept", "reject_rate_pct")}
    return {
        "experiment": f"{cfg.hf.experiment} — {stage_desc}",
        "title": str(cfg.hf.experiment),
        "date_generated": timestamp()[:8],
        "constitution": constitution,
        "source_repo": f"{origin_url()} @ {git_sha()}",
        "models": judge,
        "generation_config": json.dumps(gen),
        "schema": f"{files_desc}. {schema}",
        "provenance": ("uv run scripts/data/mixture/build_mixture.py "
                       f"--config {config_path}"),
    }


def _front_matter(cfg, config_path: str, filter_cfg, stage: str, data_file: str) -> dict:
    """Card front-matter for one push checkpoint: default config + discovery tags.

    The default `configs:` entry names the rows file, so `load_dataset(repo)` and the
    dashboard's byte-range reader both find it without guessing among the sidecars
    (stats, verdicts, filter report) pushed beside it. The tags are the Hub-indexed
    `training_data_tags`; `stage:` separates the base repo's unfiltered/filtered
    checkpoints from the final mixture.
    """
    from src.infra.huggingface import training_data_tags

    constitution = (filter_cfg.constitution if filter_cfg is not None
                    else cfg.hf.get("constitution", "none"))
    return {
        "configs": [{"config_name": "default", "data_files": data_file, "default": True}],
        "tags": training_data_tags("mixture", Path(config_path).stem, str(constitution),
                                   extra=[f"stage:{stage}"]),
    }


def _push(paths: list[Path], repo: str, fields: dict, private: bool, smoke: bool,
          front_matter: dict) -> None:
    """Push one checkpoint's files, or explain why not (smoke never pushes)."""
    from src.infra.huggingface import hf_repo_id

    repo = hf_repo_id(repo)  # the config names the repo, .env's HF_ORG the org
    if smoke:
        print(f">>> smoke: NOT pushing {[p.name for p in paths]} -> {repo}")
        return
    from src.infra.huggingface import push_files
    url = push_files(paths, repo, fields, private=private, front_matter=front_matter)
    print(f">>> pushed {[p.name for p in paths]} -> {url}")


# --------------------------------------------------------------------------------------
# The pipeline
# --------------------------------------------------------------------------------------

def _load_all(tok, cfg, specs: dict, scale: int, seed: int,
              render_kwargs: dict) -> tuple[list[dict], dict[str, str]]:
    """Load every source in `specs` as interchange rows."""
    rows: list[dict] = []
    kinds: dict[str, str] = {}
    for name, spec in specs.items():
        budget = _budget(name, spec, scale)
        got, kinds[name] = _take_interchange(tok, cfg, name, spec, budget, seed,
                                             render_kwargs)
        print(f"  {name:<24} {len(got):>5} docs  {sum(r['n_tokens'] for r in got):>9,} tok "
              f"(budget {budget[1]:,} {budget[0]}, {kinds[name]})")
        rows += got
    return rows, kinds


def _load_published_base(tok, cfg, specs: dict, scale: int, seed: int,
                         render_kwargs: dict) -> tuple[list[dict], dict[str, str]]:
    """Sample a pinned, curated base without reloading or rewriting its sources."""
    from src.infra.huggingface import resolve_dataset

    assert cfg.get("base") and not cfg.get("filter"), (
        "base_mixture requires base proportions and no additional filter")
    spec = cfg.base_mixture
    path, ref = resolve_dataset(str(spec.repo), str(spec.file), str(spec.revision))
    assert ref["revision"] == spec.revision, "base_mixture must pin an exact commit"
    # Split on "\n" alone: str.splitlines also breaks on U+0085, U+2028 and the like, which are legal INSIDE
    # a JSON string written with ensure_ascii=False (real user text carries them) and would cut a row in two.
    pool = _read_rows(path)
    expected = _base_sources(str(cfg.base))
    assert len(pool) == sum(int(s["examples"]) for s in expected.values())
    assert {r["source"] for r in pool} == set(expected)
    rows, kinds = [], {}
    for name, source_spec in specs.items():
        group = [r for r in pool if r["source"] == name]
        assert len(group) == int(expected[name]["examples"]), f"base count changed: {name}"
        assert _budget(name, source_spec, scale)[0] == "examples"
        selected = _fill_budget(group, _budget(name, source_spec, scale), seed)
        traced = [any(m.get("reasoning_content") for m in r["messages"]) for r in selected]
        kinds[name] = "native" if all(traced) else "mixed" if any(traced) else "none"
        _validate_interchange(name, kinds[name], selected)
        for row in selected:
            assert set(row) <= {"messages", "source", "tools", "supervise"}, "unsupported base fields"
            n = len(render_chat(tok, row["messages"], row.get("tools"),
                                render_kwargs=render_kwargs, tokenize=True,
                                return_dict=True)["input_ids"])
            assert n <= int(cfg.max_seq_len), f"published base row exceeds cap: {name}, {n}"
            rows.append({**row, "n_tokens": n})
        print(f"  {name}: {len(selected)} unchanged published-base rows ({kinds[name]})", flush=True)
    return rows, kinds


def _validate_written(out_path: Path, rows: list[dict], kinds: dict[str, str]) -> None:
    """Validate what actually landed on disk, not just the in-memory rows."""
    written = _read_rows(out_path)
    assert len(written) == len(rows), "mixture file is truncated"
    for name, kind in kinds.items():
        got = [r for r in written if r["source"] == name]
        if not got:  # a filter stage may legitimately empty a small source
            print(f"{name}: no rows remain in {out_path.name}")
            continue
        _validate_interchange(name, kind, got)
        n_traces = sum(1 for r in got for m in r["messages"]
                       if str(m.get("reasoning_content") or "").strip())
        print(f"{name}: {kind} — {n_traces} reasoning turns over {len(got)} rows")


def main(config: str, *overrides: str, smoke: bool = False) -> None:
    """Build and write the training mixture, with optional filter and push stages.

    Args:
        config: OmegaConf YAML. `sources` maps name -> spec:
            * `source:` a registry adapter name (src/data/mixture/sources/) — repo,
              config and normaliser come from the adapter; `split`/`config`/`repo`
              override it; or `dataset:` an HF synth-contract repo [+ `revision:`]
              (THE canonical synthetic intake — its default config's .jsonl);
              or `repo:` a raw HF chat dataset (streamed); or `repo:` + `file:` one
              pinned file of a pre-contract repo (legacy); or `path:` a local jsonl.
            * exactly one of `tokens:` (greedy token-share fill) or `examples:` (exact
              row count — short sources fail loudly).
            * `reasoning: native|none` — what the DATA carries, validated. (`strip` /
              `format: rendered` were the legacy pre-rendered mode, removed 2026-08-07;
              those artifacts live on HF and regenerate from a pre-removal checkout.)
            * `synthetic: true` — the source joins AFTER the filter stage.
            * `supervise: all|final|cot` — SYNTHETIC sources only: override the per-row
              supervise field on every row this source contributes (what the rows carry
              is the default; the base blend is the shared control and never takes one). The
              rows themselves are untouched, so a variant mixture and its control are
              byte-identical up to that one field; what the field means at train time
              (`cot`: truncate the final assistant turn at its reasoning close, so its
              answer AND any tool call after the trace leave the token stream) is
              src/train/masking.py's rule. A value that names a variant in
              src/naming.py's SUPERVISE_VARIANTS (`cot` -> `cot`) must match the
              config's declared `variant:`, and vice versa.
            * `strip_reasoning: true` — remove every turn's `reasoning_content` from this
              source's rows before counting and validation, so they render with the
              family's empty think marker and only the answer is supervised. The data
              then carries no trace, so the source declares `reasoning: none`; it must
              not also override `supervise:` (masking.py refuses `cot`/`response` on an
              empty marker). Implies the `nothink` variant (src/naming.py STRIP_VARIANT).
            * `balance_by: <field>` — local-path sources only: take the `examples:`
              budget split evenly across that field's values (top-level or under
              `metadata`), e.g. `trait_id` to trait-balance the difficult-advice share
              (absorbs the old balanced_subset.py). Quotas fail loudly when short.
            * `split: {file: splits/<name>.json, keep: B}` — `dataset:` sources only:
              draw from ONE POOL of the corpus, as labelled by that file in the same
              repo at the same revision (src/data/mixture/split.py), so mixtures built
              from different pools share no row.
        Optional `filter:` block — constitution, model, workers?, max_chars?,
            keep_examples? (stratified downsample of the kept rows).
        Optional `hf:` block — experiment, constitution?, private? (the REPO is
            built from the config stem, never declared)
            (checkpoint pushes; see the module docstring).
        *overrides: OmegaConf dotlist overrides merged over the config, the same
            shape as `train` (`synthetic_pct=40`, `seed=1`). Recorded in run_meta's
            resolved config and its command line.
        smoke: Divide every budget by 20, cap judge calls, never push.
    """
    cfg = OmegaConf.load(config)
    if overrides:
        # `synthetic_pct=40` is a launch argument the way `seed=1` is for training: one
        # config is the whole ladder, and the number lands in the artifact's name.
        cfg.merge_with_dotlist([str(o) for o in overrides])
    assert "tulu3_repo" not in cfg, (
        "tulu3_repo/tulu3_tokens were folded into `sources`: add an entry like "
        "`tulu3: {repo: allenai/tulu-3-sft-mixture, tokens: N, shuffle_buffer: 10000}`")
    scale = _SMOKE_SCALE if smoke else 1
    seed = int(cfg.seed)
    exact_synthetic = cfg.get("synthetic_examples")
    if exact_synthetic is not None:
        assert cfg.get("base"), "synthetic_examples requires a base config"
        assert not cfg.get("filter"), "synthetic_examples cannot be combined with a filter"
        assert (cfg.get("share_unit") or "examples") == "examples", (
            "synthetic_examples counts rows and requires share_unit: examples")
    # THE mixture's name (src/naming.py): this config's stem — its styles and any variant,
    # the parts a human chose — with the synthetic share spliced BETWEEN them, and today's
    # date in front. `da` + `cot` at 7% is `<date>-da-7-cot-mix`. The
    # variant is declared rather than inferred precisely because the share lands in the
    # middle, so the stem alone cannot say where the styles end.
    variant = str(cfg.get("variant") or "")
    stem = Path(config).stem
    if variant:
        assert stem.endswith(f"-{variant}"), (
            f"{stem}.yaml declares `variant: {variant}` but its stem does not end in it; "
            f"the stem is `<styles>-{variant}`.")
        stem = stem[: -len(variant) - 1]
    style = stem if stem == NOSYNTH else check_style(
        stem, what="styles (mixture config stem)")
    if cfg.get("base"):
        # The styles are the synthetic source keys, sorted — derived, not chosen. Checked
        # here as well as in the lint so an ad-hoc config cannot build a mixture named for
        # corpora it does not contain.
        want = styles_from_sources(OmegaConf.to_container(cfg.sources, resolve=True).keys())
        assert style == want, (
            f"{Path(config).stem}.yaml names styles {style!r} but its synthetic sources "
            f"are {sorted(cfg.sources)}: the stem must be `{want}`"
            + (f"-{variant}" if variant else "") + ".yaml.")

    sources: dict[str, dict] = OmegaConf.to_container(cfg.sources, resolve=True)
    # A source-level `supervise:` override is the whole intervention of a variant arm, and
    # the variant is the name's word for it — so the two must agree, both ways: a config
    # that overrides to `cot` without declaring `variant: cot` would publish a
    # cot-only mixture under its control's name, and the reverse would publish a control
    # under the variant's.
    for sname, spec in sources.items():
        sup = spec.get("supervise")
        assert sup is None or sup in ("full", "final", "cot", "response"), (
            f"source {sname!r}: `supervise: {sup}` is not a mode src/train/masking.py "
            "knows (full | final | cot | response)")
        if spec.get("strip_reasoning"):
            assert spec.get("reasoning") == "none", (
                f"source {sname!r}: `strip_reasoning: true` removes the traces, so the rows "
                "this mixture carries have none: declare `reasoning: none`")
            assert sup is None, (
                f"source {sname!r}: `strip_reasoning: true` with `supervise: {sup}` -- a "
                "stripped turn carries the empty think marker, which masking.py refuses to "
                "carve (gotcha 2); the stripped answer is the whole target already")
    share_unit = str(cfg.get("share_unit") or "examples")
    assert share_unit in SHARE_UNITS, f"share_unit must be one of {SHARE_UNITS}, not {share_unit!r}"
    if share_unit == "supervised_tokens":
        # The published nosynth mixture IS the size of this arm: the whole base pool comes
        # in (blend() is not applied), synthetic sources come in whole (`all`), and
        # plan_swap decides which base rows leave and which synthetic rows
        # enter so the swap is `synthetic_pct` percent of the base's SUPERVISED tokens.
        assert cfg.get("base") and cfg.get("base_mixture"), (
            "share_unit: supervised_tokens swaps rows out of a published base: it needs "
            "`base:` (the blend) and `base_mixture:` (the published rows)")
        assert cfg.get("total_examples") is None, (
            "share_unit: supervised_tokens takes the base mixture's size; drop `total_examples`")
        assert cfg.get("filter") is None, "share_unit: supervised_tokens has no filter stage"
        synth_pool = {n: {**s, "all": True, "synthetic": True,
                          **{k: None for k in ("examples", "tokens")}}
                      for n, s in sources.items()}
        sources = {**_base_sources(str(cfg.base)), **synth_pool}
    elif cfg.get("base"):
        sources = blend(_base_sources(str(cfg.base)), sources,
                        cfg.get("synthetic_pct") if exact_synthetic is not None else int(cfg.synthetic_pct),
                        cfg.total_examples if exact_synthetic is not None else int(cfg.total_examples),
                        synthetic_examples=exact_synthetic)
    # ... and it applies to the SYNTHETIC share only. The base blend is the control every
    # arm shares, sampled verbatim from its published mixture, so an override there
    # would change the control itself -- and _load_published_base would not even apply
    # it. Refused rather than ignored.
    non_synth = sorted(n for n, s in sources.items()
                       if s.get("supervise") and not s.get("synthetic"))
    if non_synth:
        raise ValueError(
            f"`supervise:` is declared on non-synthetic source(s) {non_synth}. The override "
            "is an arm's intervention on its synthetic share; the base blend is the shared "
            "control and trains as its rows are published. Move it to the synthetic "
            "source (under `base:` every entry in `sources:` is one).")
    implied = sorted({SUPERVISE_VARIANTS[s["supervise"]] for s in sources.values()
                      if s.get("supervise") in SUPERVISE_VARIANTS}
                     | {STRIP_VARIANT for s in sources.values() if s.get("strip_reasoning")})
    if implied != ([variant] if variant else []):
        raise ValueError(
            f"{Path(config).stem}.yaml declares `variant: {variant or '(none)'}` but its "
            f"sources' `supervise:`/`strip_reasoning:` overrides imply {implied or 'no variant'}. The variant "
            "is the name's word for the override, so declare both or neither: a "
            "`supervise: cot` source needs `variant: cot` (and a `-cot` stem), "
            "and a declared variant needs a source that overrides `supervise:` to match "
            "-- otherwise the mixture is its own control under the variant's name.")
    filter_cfg = cfg.get("filter")
    hf_cfg = cfg.get("hf")

    # `reasoning_backfill:` belongs to the BASE BLEND's own config (nosynth.yaml): the model
    # named there writes the replay traces, and that is what makes the blend on-policy for
    # one family. An arm config never names a model -- it points at a published base and
    # inherits whose traces it holds (src/data/mixture/reasoning_backfill.py).
    backfill_spec = None
    if cfg.get("reasoning_backfill") is not None:
        if cfg.get("base") or cfg.get("base_mixture"):
            raise ValueError(
                "`reasoning_backfill:` is the base blend's own setting; an arm mixture inherits "
                "the base's traces through `base_mixture:` and must not declare a generator")
        backfill_spec = rb.validate_backfill(
            OmegaConf.to_container(cfg.reasoning_backfill, resolve=True), sources)
        if backfill_spec["sources"] != [s for s in backfill_spec["sources"] if sources[s].get("reasoning") == "none"]:
            raise ValueError("reasoning_backfill.sources must be `reasoning: none` sources: the traces are added here")

    base_specs = {k: v for k, v in sources.items() if not v.get("synthetic")}
    synth_specs = {k: v for k, v in sources.items() if v.get("synthetic")}
    if synth_specs and filter_cfg is None and not cfg.get("base"):
        # A hand-set `synthetic: true` with nothing to be after is a config error. Under
        # `base:` the flags are set by blend(), and "after the filter" with no filter just
        # means after the base rows — a single-pass base mixture is a legitimate shape.
        raise ValueError(
            "`synthetic: true` orders a source AFTER the filter stage, but this config "
            "has no `filter:` block — drop the flags for a single-pass mixture, or add "
            "the filter.")
    if hf_cfg is not None:
        assert "experiment" in hf_cfg, "hf: block needs `experiment:` for the dataset card"
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    render_kwargs = model_profile(str(cfg.tokenizer)).render_kwargs

    out_dir = Path(cfg.output_dir) / (f"smoke_{timestamp()}" if smoke else timestamp())
    out_dir.mkdir(parents=True, exist_ok=True)
    private = bool(hf_cfg.get("private", True)) if hf_cfg is not None else True

    # The synthetic share is part of the mixture's NAME, and the name has to exist before
    # the first checkpoint push — so it comes from the share the config designs, and the
    # share the built rows actually carry is asserted against it at stage 3. A mixture
    # cannot be published under a percentage its own rows disagree with.
    declared_pct = (int(cfg.synthetic_pct) if share_unit == "supervised_tokens"
                    else declared_synthetic_pct(sources))

    def named(suffix: str) -> str:
        return mix_name(style if style != NOSYNTH else "", declared_pct, variant, suffix=suffix)

    # `name_suffix=b` (a launch argument, never a config field) tells apart two mixtures of
    # one recipe made on one day, and THE NAME LOCK refuses to push into one that exists.
    repo = named(str(cfg.get("name_suffix") or ""))
    unpublished = sorted(n for n, s in sources.items()
                         if isinstance(s, dict) and isinstance(s.get("split"), dict)
                         and s["split"].get("path"))
    if unpublished and hf_cfg is not None and not smoke:
        raise ValueError(
            f"source(s) {unpublished} select a pool from a LOCAL split file: a published "
            "mixture must name the split published with its corpus (`split.file`), or "
            "nobody can rebuild it. Build with `hf=null` to check it, then publish the split.")
    if hf_cfg is not None and not smoke:
        from src.infra.huggingface import claim_repo, hf_repo_id

        repo = claim_repo(hf_repo_id(repo), lambda s: hf_repo_id(named(s)),
                          what="training mixture")

    # --- stage 1: the base mixture ----------------------------------------------------
    if not base_specs:
        # synthetic_pct=100: nothing to sample from the base, so nothing to download.
        rows, kinds = [], {}
    elif cfg.get("base_mixture"):
        rows, kinds = _load_published_base(tok, cfg, base_specs, scale, seed, render_kwargs)
    else:
        rows, kinds = _load_all(tok, cfg, base_specs, scale, seed, render_kwargs)
    random.Random(seed).shuffle(rows)
    report = None

    # --- stage 1b: whose reasoning traces the base blend carries ----------------------
    traces = None
    if backfill_spec is not None:
        rows, backfill_report = rb.backfill(
            rows, backfill_spec, seed=seed, tok=tok, max_seq_len=int(cfg.max_seq_len),
            render_kwargs=render_kwargs, out_dir=out_dir,
            workers=int(cfg.get("backfill_workers", 12)), limit=_SMOKE_BACKFILL_LIMIT if smoke else 0)
        traces = rb.traces_block(backfill_spec, rows, backfill_report, seed)
        for name in backfill_spec["sources"]:
            traced = [any(m.get("reasoning_content") for m in r["messages"]) for r in rows if r["source"] == name]
            kinds[name] = "native" if traced and all(traced) else "mixed" if any(traced) else "none"
    elif cfg.get("base_mixture"):
        spec = cfg.base_mixture
        found = rb.base_reasoning_traces(str(spec.repo), str(spec.revision))
        traces = rb.inherited_block(found, str(spec.repo), str(spec.revision)) if found else None
    print(f">>> {rb.describe(traces)}", flush=True)

    if filter_cfg is not None:
        base_path = out_dir / "mixture_unfiltered.jsonl"
        _write_rows(base_path, rows)
        _validate_written(base_path, rows, kinds)
        base_stats = {"total": {"examples": len(rows),
                                "tokens": sum(r["n_tokens"] for r in rows)},
                      "by_source": _source_stats(rows)}
        (out_dir / "mixture_stats_unfiltered.json").write_text(
            json.dumps(base_stats, indent=2))
        print(f">>> stage 1: wrote {base_path} "
              f"({base_stats['total']['examples']:,} examples)")
        if hf_cfg is not None:
            _push([base_path, out_dir / "mixture_stats_unfiltered.json"], repo,
                  _card_fields(cfg, config, "unfiltered initial mix",
                               "mixture_unfiltered.jsonl + stats", filter_cfg, None),
                  private, smoke,
                  _front_matter(cfg, config, filter_cfg, "unfiltered", base_path.name))

        # --- stage 2: the spec filter -------------------------------------------------
        from src.data.mixture.spec_filter import run_filter
        from src.data.synth.ours.constitution import full_text
        from src.infra.endpoints.openrouter import OpenRouterClient
        client = OpenRouterClient(api_key=os.environ.get("OPENROUTER_FILTER_KEY"))
        keep, report = run_filter(
            rows,
            constitution_text=full_text(str(filter_cfg.constitution)),
            model=str(filter_cfg.model), dest=out_dir,
            workers=int(filter_cfg.get("workers", 24)),
            max_chars=int(filter_cfg.get("max_chars", 12000)),
            limit=_SMOKE_JUDGE_LIMIT if smoke else None,
            client=client)
        rows = [r for r, k in zip(rows, keep) if k]
        filtered_path = out_dir / "mixture_filtered.jsonl"
        _write_rows(filtered_path, rows)
        print(f">>> stage 2: kept {report['samples_kept']:,}/{report['samples_in']:,} "
              f"({report['reject_rate_pct']}% rejected) -> {filtered_path}")
        if hf_cfg is not None:
            _push([filtered_path, out_dir / "verdicts.jsonl",
                   out_dir / "filter_report.json"], repo,
                  _card_fields(cfg, config, "spec-filtered, with per-sample verdicts",
                               "mixture_filtered.jsonl + verdicts.jsonl + "
                               "filter_report.json", filter_cfg, report),
                  private, smoke,
                  _front_matter(cfg, config, filter_cfg, "filtered", filtered_path.name))

        keep_n = filter_cfg.get("keep_examples")
        if keep_n is not None:
            keep_n = max(1, int(keep_n) // scale)
            rows, quota = stratified_subset(rows, keep_n, seed)
            print(f">>> stratified downsample to {keep_n:,} rows (quota: {quota})")

    # --- stage 3: synthetic sources join, final artifact ------------------------------
    swap = None
    if synth_specs and share_unit == "supervised_tokens":
        synth_rows, synth_kinds = _load_all(tok, cfg, synth_specs, scale, seed,
                                            render_kwargs)
        kinds |= synth_kinds
        profile = model_profile(str(cfg.tokenizer))
        # Count what the trainer will supervise on each row under ITS mode — the base rows
        # as published, the synthetic rows under any source-level override — so a cot-only
        # arm is 7% of the tokens its mask leaves in, not of the tokens its rows would have.
        for r in rows + synth_rows:
            r["n_supervised"] = supervised_tokens(tok, profile, r, int(cfg.max_seq_len))
        keys = {s.get("balance_by") for s in synth_specs.values()}
        assert len(keys) == 1, f"synthetic sources must share one balance_by, got {keys}"
        balance_key = "balance_group" if keys.pop() else None
        # `swap_from: [source, ...]` (a config field or a launch override) names the only base
        # sources rows may leave from; without it every source gives up rows in proportion.
        swap_from = [str(x) for x in cfg.swap_from] if cfg.get("swap_from") else None
        swap = plan_swap(rows, synth_rows, declared_pct, seed, balance_key, swap_from)
        kept = [rows[i] for i in swap["keep"]]
        inserted = [synth_rows[i] for i in swap["insert"]]
        print(f">>> token-share swap: base {swap['budget']:,} supervised tokens; removed "
              f"{len(rows) - len(kept):,} rows / {swap['removed_tokens']:,} tokens "
              f"{swap['removed_by_source']}; inserted {len(inserted):,} rows / "
              f"{swap['inserted_tokens']:,} tokens {swap['inserted_by_group']}; "
              f"realised {swap['realised_pct']}% of {swap['total_supervised_tokens']:,}")
        rows = kept + inserted
        random.Random(seed).shuffle(rows)
    elif synth_specs:
        synth_rows, synth_kinds = _load_all(tok, cfg, synth_specs, scale, seed,
                                            render_kwargs)
        rows += synth_rows
        kinds |= synth_kinds
        random.Random(seed).shuffle(rows)

    if exact_synthetic is not None:
        # Smoke divides each source quota, as other example budgets do; the production
        # quotas sum to exactly total_examples and synthetic_examples by construction.
        expected = {name: _budget(name, spec, scale)[1] for name, spec in sources.items()}
        actual = {name: sum(r["source"] == name for r in rows) for name in sources}
        assert actual == expected, f"exact source counts changed: {actual} != {expected}"
        assert len(rows) == sum(expected.values()), "exact mixture total changed"

    # The name says 20%; the rows had better be 20% — in the unit the share was declared
    # in. Rounding is the only slack allowed, because everything trained on this mixture
    # inherits the number from its name.
    if swap is not None:
        built_pct = swap["realised_pct"]
        assert abs(built_pct - declared_pct) <= 1, (
            f"this mixture is named for a {declared_pct}% synthetic share of supervised "
            f"tokens but realised {built_pct}%: the synthetic pool could not fill the freed "
            f"tokens ({swap['inserted_tokens']:,} of {swap['removed_tokens']:,}).")
    else:
        built_pct = synthetic_pct(rows, {n for n in synth_specs})
        assert abs(built_pct - declared_pct) <= 1, (
            f"this mixture is named for a {declared_pct}% synthetic share but its rows are "
            f"{built_pct}% ({sum(r['source'] in synth_specs for r in rows):,} of {len(rows):,}). "
            "The name would be wrong, and every arm trained on it would inherit the wrong "
            "number. Fix the source budgets, or the config stem.")

    out_path = out_dir / "mixture.jsonl"
    _write_rows(out_path, rows)
    _validate_written(out_path, rows, kinds)
    if cfg.get("base_mixture"):
        written = _read_rows(out_path)
        assert written == [{k: v for k, v in r.items()
                            if k not in ("n_tokens", "n_supervised", "balance_group")} for r in rows], (
            "serialization changed published-base payloads")
    stats = {"total": {"examples": len(rows), "tokens": sum(r["n_tokens"] for r in rows),
                       **({"supervised_tokens": sum(r["n_supervised"] for r in rows)} if swap else {})},
             "synthetic_pct": built_pct, "share_unit": share_unit,
             "token_share": ({k: v for k, v in swap.items() if k not in ("keep", "insert")}
                             if swap else None),
             "by_source": _source_stats(rows),
             "synthetic_examples": sum(r["source"] in synth_specs for r in rows),
             # every source as sampled, revision pins included
             "sources": sources,
             # whose traces the base blend carries (the family this mixture is on-policy
             # for); `uv run train` checks it against the model being trained
             "reasoning_traces": traces,
             "mixture_path": str(out_path), "filter": report}
    (out_dir / "mixture_stats.json").write_text(json.dumps(stats, indent=2))
    write_run_meta(out_dir, OmegaConf.to_container(cfg, resolve=True),
                   extra={"command": " ".join(sys.argv), "smoke": smoke, "stats": stats})

    # Loud sanity output: the actual rows the model will train on.
    for wanted, header in (("native", "real reasoning_content on assistant turns"),
                           ("none", "no reasoning carried")):
        name = next((n for n, k in kinds.items() if k == wanted), None)
        row = next((r for r in rows if r["source"] == name), None) if name else None
        if row:
            print("\n" + "=" * 72)
            print(f"FIRST {name} EXAMPLE ({header}):")
            print("=" * 72)
            print(json.dumps(row["messages"], ensure_ascii=False, indent=2)[:1200])

    if hf_cfg is not None:
        OmegaConf.save(cfg, out_dir / "mixture_config.yaml")
        _push([out_path, out_dir / "mixture_stats.json", out_dir / "run_meta.json",
               out_dir / "mixture_config.yaml"], repo,
              _card_fields(cfg, config, "final training mixture"
                           + (" (synthetic sources mixed in)" if synth_specs else ""),
                           "mixture.jsonl + mixture_stats.json", filter_cfg, report, traces),
              private, smoke, _front_matter(cfg, config, filter_cfg, "final", out_path.name))

    print("\n" + json.dumps(stats["total"], indent=2))
    print(f">>> wrote {out_path}")

    # Breaking out of a streaming dataset mid-shard leaves HF's parquet reader threads to
    # crash during interpreter finalization. The artifact above is written and verified, so
    # exit before finalization rather than surfacing a spurious fatal error.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def cli() -> None:
    """Console entry (`uv run build_mixture --config ...`, [project.scripts])."""
    import fire

    fire.Fire(main)
