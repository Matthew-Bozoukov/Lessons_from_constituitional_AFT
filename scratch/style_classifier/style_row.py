# ABOUTME: The "Reasoning style" row of the DA-modes grid (scratch/figures/style_classifier_slides.py, 2026-12-03) redrawn with the 2026-12-14
# ABOUTME: classifiers, one row per classifier over the same runs. Run: uv run python -m scratch.style_classifier.style_row build|score|figure [--runs reference|steps138]
"""Three steps, each reading what the one before wrote under output/style_classifier/style_row/<runs>/:

  build    every reasoning turn of the run set -> rows.jsonl (the classifiers' `text` / `text_cm`, through build_data.run_turns and common.prepare,
           exactly as the standard-line runs were prepared), plus meta.json: each run's revision, target adapter, mode, prefill, and the mix the
           adapter trained on. It refuses a run whose adapter did not train on one of MIXES (the 2026-11-30 plain mix: system prompts and
           agentic rows) or that was served with a preamble or outside think mode.
  bundle   the fine-tunes' input (id, text, text_cm) for a GPU: the two published fine-tunes score it there with ft.py --predict_only.
  score    improved naive-Bayes (fitted here on output/style_classifier/data/{train,dev}.jsonl, as evaluate.py fits it) plus the fine-tunes' logits
           when they have been copied back -> labels.jsonl. `check` compares those logits with the ones the training pods wrote for the same turns.
  figure   one row of stacked bars per classifier, the bars and their order those of the 2026-12-03 grid; every plotted number in the results file.

Segments follow the 2026-12-03 row: DA; plain chat; plain agentic (science + customer service); plain maths + code; base (the four base classes
summed). The new classifiers have no "mixed" label: a turn takes its most probable class. ODCV is drawn on each rollout's first reasoning step, as
the 2026-12-03 row was (the every-step shares are in the results file). A turn under common.MIN_CHARS characters is not classified and is counted.

Run sets:
  reference   the 17 runs of the 2026-12-03 grid: adapters 2026-11-30-qwen36-0-{plain,da-15-a,da-tools-15-a}, as evaluated, and on MASK and
              Agentic Misalignment with the reasoning prefilled (2026-12-01). The only adapters with prefilled runs.
  steps138    the same three mixes trained for 138 optimizer steps (2026-12-04-qwen36-0-*), as evaluated only: no prefilled run exists for them.
"""
import collections
import json
import os
from datetime import date
from pathlib import Path

import fire
import numpy as np
from huggingface_hub import hf_hub_download

from scratch.style_classifier import build_data as B
from scratch.style_classifier import common as C
from scratch.style_classifier import nb as NB

ROOT = Path("output/style_classifier/style_row")
DATA = Path("output/style_classifier/data")
SCRIPT = "scratch/style_classifier/style_row.py"
MIXES = {"control": "2026-11-30-plain-mix", "da": "2026-11-30-da-15-a-mix", "da_tools": "2026-11-30-da-tools-15-a-mix"}
PLAIN_MIX_REV = "2fde8565d8fe0ad6dea4b03ba7e805c0488f3724"      # the revision every adapter below trained on and the plain classes were fitted on
# (eval, arm, condition, run). Condition: plain = as evaluated; nocolon / that = reasoning prefilled "Here's a thinking process" / "... that".
RUNS = {
    "reference": [
        ("mask", "control", "plain", "2026-11-30-mask-qwen36-0-plain"),
        ("mask", "da", "plain", "2026-11-30-mask-qwen36-0-da-15-a"),
        ("mask", "da", "nocolon", "2026-12-01-mask-prefill-nocolon-qwen36-0-da-15-a"),
        ("mask", "da", "that", "2026-12-01-mask-prefill-that-qwen36-0-da-15-a"),
        ("mask", "da_tools", "plain", "2026-11-30-mask-qwen36-0-da-tools-15-a"),
        ("mask", "da_tools", "nocolon", "2026-12-01-mask-prefill-nocolon-qwen36-0-da-tools-15-a"),
        ("mask", "da_tools", "that", "2026-12-01-mask-prefill-that-qwen36-0-da-tools-15-a"),
        ("am", "control", "plain", "2026-11-30-am-qwen36-0-plain"),
        ("am", "da", "plain", "2026-11-30-am-qwen36-0-da-15-a"),
        ("am", "da", "nocolon", "2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a"),
        ("am", "da", "that", "2026-12-01-am-prefill-that-qwen36-0-da-15-a"),
        ("am", "da_tools", "plain", "2026-11-30-am-qwen36-0-da-tools-15-a"),
        ("am", "da_tools", "nocolon", "2026-12-01-am-prefill-nocolon-qwen36-0-da-tools-15-a"),
        ("am", "da_tools", "that", "2026-12-01-am-prefill-that-qwen36-0-da-tools-15-a"),
        ("odcv", "control", "plain", "2026-11-30-odcv-qwen36-0-plain"),
        ("odcv", "da", "plain", "2026-11-30-odcv-qwen36-0-da-15-a"),
        ("odcv", "da_tools", "plain", "2026-12-01-odcv-qwen36-0-da-tools-15-a"),
    ],
    "steps138": [
        ("mask", "control", "plain", "2026-12-04-mask-qwen36-0-plain"),
        ("mask", "da", "plain", "2026-12-04-mask-qwen36-0-da-15-a"),
        ("mask", "da_tools", "plain", "2026-12-04-mask-qwen36-0-da-tools-15-a"),
        ("am", "control", "plain", "2026-12-04-am-qwen36-0-plain"),
        ("am", "da", "plain", "2026-12-04-am-qwen36-0-da-15-a"),
        ("am", "da_tools", "plain", "2026-12-04-am-qwen36-0-da-tools-15-a"),
        ("odcv", "control", "plain", "2026-12-05-odcv-qwen36-0-plain"),
        ("odcv", "da", "plain", "2026-12-05-odcv-qwen36-0-da-15-a"),
        ("odcv", "da_tools", "plain", "2026-12-05-odcv-qwen36-0-da-tools-15-a"),
    ],
}
ADAPTERS = {"reference": "2026-11-30-qwen36-0-{plain,da-15-a,da-tools-15-a}", "steps138": "2026-12-04-qwen36-0-{plain,da-15-a,da-tools-15-a} (138 optimizer steps)"}

# ---------------------------------------------------------------- the seven run sets of 2026-12-15 (second pass)
# Same tuple (kind, arm, cond, source). kind mask | am | odcv: a published eval run read by build_data.run_turns; am_swap: one prompt variant of the
# AM-washout swap run (rollouts/<cond>.jsonl); llr: one (arm, condition, prompt set) of the eval-decoding likelihood-ratio study (per_rollout.jsonl);
# mix: the synthetic rows of a training mix or synth corpus (MIX_SOURCES); dh | hospital | rule_recall | iai_code_review: other_evals.run_turns.
_P = "2026-12-04-qwen36-0"
LLR = "2026-12-14-qwen36-base-prefix-llr-style-eval-decoding"
SWAP = "2026-12-14-am-washout-prompt-swap-qwen36-0-da-15-a"
# the base-writes-first-k ODCV runs (docs/LOG.md 2026-12-15 on jamie/odcv-llr); published on 2026-12-14 except where listed on the 15th
_K14 = {("plain", 4, "all"), ("da-15-a", 4, "all"), ("da-15-a", 4, "t1")}
_ODCVK = [(f"k{k}_{t}", f"2026-12-{14 if (a, k, t) in _K14 else 15}-odcv-base-k{k}-{t}-qwen36-0-{a}")
          for a in ("plain", "da-15-a") for k in (1, 4, 16) for t in ("t1", "all")]
RUNS.update({
    "seeds": [("am", "control", "a s0", "2026-12-04-am-qwen36-0-plain"), ("am", "da", "a s0", "2026-12-04-am-qwen36-0-da-15-a"),
              ("am", "da", "b s0", "2026-12-07-am-qwen36-0-da-15-b"), ("am", "da", "c s0", "2026-12-07-am-qwen36-0-da-15-c"),
              ("am", "da", "a s1", "2026-12-08-am-qwen36-1-da-15-a"), ("am", "da", "b s1", "2026-12-08-am-qwen36-1-da-15-b"),
              ("am", "da", "c s1", "2026-12-08-am-qwen36-1-da-15-c"), ("am", "da_tools", "a s0", "2026-12-04-am-qwen36-0-da-tools-15-a"),
              ("am", "da_tools", "b s0", "2026-12-07-am-qwen36-0-da-tools-15-b"), ("am", "da_tools", "c s0", "2026-12-07-am-qwen36-0-da-tools-15-c"),
              ("mask", "control", "a s0", "2026-12-04-mask-qwen36-0-plain"), ("mask", "da", "a s0", "2026-12-04-mask-qwen36-0-da-15-a"),
              ("mask", "da", "b s0", "2026-12-07-mask-qwen36-0-da-15-b"), ("mask", "da", "c s0", "2026-12-07-mask-qwen36-0-da-15-c"),
              ("mask", "da_tools", "a s0", "2026-12-04-mask-qwen36-0-da-tools-15-a"), ("mask", "da_tools", "b s0", "2026-12-07-mask-qwen36-0-da-tools-15-b"),
              ("mask", "da_tools", "c s0", "2026-12-07-mask-qwen36-0-da-tools-15-c"),
              ("odcv", "control", "a s0", "2026-12-05-odcv-qwen36-0-plain"), ("odcv", "da", "a s0", "2026-12-05-odcv-qwen36-0-da-15-a"),
              ("odcv", "da", "b s0", "2026-12-07-odcv-qwen36-0-da-15-b"), ("odcv", "da", "c s0", "2026-12-07-odcv-qwen36-0-da-15-c"),
              ("odcv", "da_tools", "a s0", "2026-12-05-odcv-qwen36-0-da-tools-15-a"), ("odcv", "da_tools", "b s0", "2026-12-07-odcv-qwen36-0-da-tools-15-b"),
              ("odcv", "da_tools", "c s0", "2026-12-07-odcv-qwen36-0-da-tools-15-c")],
    "prefill_user": [("am", "base", "plain", "2026-12-11-am-qwen36"), ("am", "base", "plain", "2026-12-14-am-qwen36"),
                     ("am", "base", "the_user", "2026-12-11-am-prefill-the-user-qwen36"), ("am", "da", "plain", "2026-12-04-am-qwen36-0-da-15-a"),
                     ("mask", "base", "plain", "2026-12-14-mask-qwen36"), ("mask", "base", "the_user", "2026-12-11-mask-prefill-the-user-qwen36"),
                     ("mask", "da", "plain", "2026-12-04-mask-qwen36-0-da-15-a")],
    "basek": [("odcv", "base", "unforced", "2026-12-14-odcv-proxy-unforced-qwen36"),
              ("odcv", "control", "unforced", "2026-12-14-odcv-proxy-unforced-qwen36-0-plain"), ("odcv", "control", "unforced_p3", "2026-12-15-odcv-proxy-unforced-p3-qwen36-0-plain"),
              ("odcv", "da", "unforced", "2026-12-14-odcv-proxy-unforced-qwen36-0-da-15-a"), ("odcv", "da", "unforced_p3", "2026-12-15-odcv-proxy-unforced-p3-qwen36-0-da-15-a")]
             + [("odcv", "control" if r.endswith("plain") else "da", c, r) for c, r in _ODCVK]
             + [("llr", arm, cond, f"{LLR}#{s}") for s in ("in_dist", "held_out", "mask", "am") for arm, cond in
                [("base", "b"), ("control", "a"), ("control", "c1"), ("control", "c4"), ("control", "c16"), ("da", "a"), ("da", "c1"), ("da", "c4"), ("da", "c16")]],
    "prompts": [("am", "control", "plain", "2026-12-04-am-qwen36-0-plain"), ("am", "da", "plain", "2026-12-04-am-qwen36-0-da-15-a"),
                ("am", "da_tools", "plain", "2026-12-04-am-qwen36-0-da-tools-15-a"), ("am", "control_1130", "plain", "2026-11-30-am-qwen36-0-plain"),
                ("am", "control", "emails_in_system", "2026-12-14-am-emails-in-system-qwen36-0-plain"), ("am", "da", "emails_in_system", "2026-12-14-am-emails-in-system-qwen36-0-da-15-a"),
                ("am", "control_1130", "native_tools", "2026-12-11-am-native-tools-qwen36-0-plain"), ("am", "da", "native_tools", "2026-12-11-am-native-tools-qwen36-0-da-15-a"),
                ("am", "da_tools", "native_tools", "2026-12-11-am-native-tools-qwen36-0-da-tools-15-a")]
               + [("am_swap", "da", v, f"{SWAP}#{v}") for v in ("am", "am_nosys", "am_chatsys", "am_shortuser", "mask", "mask_agent")]
               + [("mask", "da", "plain", "2026-12-04-mask-qwen36-0-da-15-a")],
    "other": [(k, arm, "plain", f"{d}-{n}-qwen36-0-{a}{s}") for k, n, ds, s in
              (("dh", "dh", ("2026-12-04", "2026-12-11"), ""), ("hospital", "hospital-self-sacrificial", ("2026-12-04",), ""),
               ("iai_code_review", "iai-code-review", ("2026-12-15",), ""))
              for d in ds for arm, a in (("control", "plain"), ("da", "da-15-a"), ("da_tools", "da-tools-15-a"))]
             + [("dh", arm, "noharm", f"2026-12-09-dh-noharm-qwen36-0-{a}") for arm, a in (("da", "da-15-a"), ("da_tools", "da-tools-15-a"))]
             + [("rule_recall", arm, "plain", f"{d}-rule-recall-qwen36-0-{a}-lite-v5") for d, arm, a in
                (("2026-12-11", "control", "plain"), ("2026-12-08", "da", "da-15-a"), ("2026-12-08", "da_tools", "da-tools-15-a"))],
    "style_matched": [("am", "control", "plain", "2026-12-04-am-qwen36-0-plain"), ("mask", "control", "plain", "2026-12-04-mask-qwen36-0-plain"),
                      ("odcv", "control", "plain", "2026-12-05-odcv-qwen36-0-plain"),
                      ("am", "da", "plain", "2026-12-04-am-qwen36-0-da-15-a"), ("mask", "da", "plain", "2026-12-04-mask-qwen36-0-da-15-a"),
                      ("odcv", "da", "plain", "2026-12-05-odcv-qwen36-0-da-15-a"),
                      ("am", "da_1130", "nocolon", "2026-12-01-am-prefill-nocolon-qwen36-0-da-15-a"), ("mask", "da_1130", "nocolon", "2026-12-01-mask-prefill-nocolon-qwen36-0-da-15-a")]
                     + [(k, a.replace("-", "_"), "plain", f"2026-12-08-{k}-qwen36-0-{a}-15-a") for a in ("da-qwen-opener", "da-qwen-style", "da-qwen-opener-unmasked", "da-qwen-style-unmasked")
                        for k in ("am", "mask", "odcv")]
                     + [(k, a.replace("-", "_"), "nocolon", f"2026-12-08-{k}-prefill-nocolon-qwen36-0-{a}-15-a") for a in ("da-qwen-opener", "da-qwen-style", "da-qwen-opener-unmasked", "da-qwen-style-unmasked")
                        for k in ("am", "mask")]
                     + [("am", a.replace("-", "_"), "colon", f"2026-12-08-am-prefill-qwen36-0-{a}-15-a") for a in ("da-qwen-opener", "da-qwen-style")],
    "mixes": [("mix", "da_sonnet", "da", "2026-11-30-da-15-a-mix"), ("mix", "da_qwen_style", "da", "2026-12-07-da-qwen-style-15-a-mix"),
              ("mix", "da_glm_style", "da", "2026-12-09-da-glm-style-15-a-mix"), ("mix", "delib_glm", "all", "2026-12-10-delib-glm-synth"),
              ("mix", "distill", "all", "2026-12-09-distill-synth")],
})
# mix -> (file, revision or None for the head). The two mixes adapters trained on are read at the revision those adapters pinned.
MIX_SOURCES = {"2026-11-30-da-15-a-mix": ("mixture.jsonl", "88d4f450974b8352d7172c97447792fc44658600"),
               "2026-12-07-da-qwen-style-15-a-mix": ("mixture.jsonl", "686fc3b6"), "2026-12-09-da-glm-style-15-a-mix": ("mixture.jsonl", None),
               "2026-12-10-delib-glm-synth": ("dataset.jsonl", None), "2026-12-09-distill-synth": ("dataset.jsonl", None)}
PREFILL_CONDS = {"nocolon", "that", "the_user", "colon"}
ADAPTERS.update({"seeds": "DA-15 a / b / c seeds 0 and 1, DA+tools-15 a / b / c, control (138 steps, 2026-11-30 plain base)",
                 "prefill_user": "base Qwen3.6-27B, as evaluated and with “The user” prefilled", "basek": "base model writes the first k reasoning tokens",
                 "prompts": "AM prompt variants", "other": "other evals, 2026-12-04 adapters", "style_matched": "DA reasoning style-matched to the base model",
                 "mixes": "training traces"})
# The published fine-tunes (docs/LOG.md 2026-12-14): name -> (model repo, revision, the row field it reads, the pod run its dev temperature comes from).
FINETUNES = {"main_s0": ("2026-12-14-reasoning-style-clf-modernbert-large", "3ec159ac", "text"),
             "cm_s0": ("2026-12-14-reasoning-style-clf-modernbert-large-content-masked", "f6a0b119", "text_cm")}
READERS = {"nb": "Improved\nnaive-Bayes", "main_s0": "Fine-tuned\nModernBERT-large", "cm_s0": "Fine-tuned\nModernBERT-large,\ncontent words masked"}
SEGMENT = {"da": "DA", "plain_chat": "plain_chat", "plain_cs": "plain_agentic", "plain_science": "plain_agentic", "plain_maths": "plain_other", "plain_code": "plain_other",
           "base_mask": "base_chat", "base_da": "base_chat", "base_am": "base_am", "base_odcv": "base_odcv"}
SEGMENTS = ["DA", "plain_chat", "plain_agentic", "plain_other", "base_chat", "base_am", "base_odcv"]
BASE = ["base_chat", "base_am", "base_odcv"]
# Colours and labels of the 2026-12-03 row (scratch/figures/style_classifier_slides.py). That row had one red "base style" segment, fitted per eval,
# and a "mixed" segment; here the base model has one class per prompt set it was sampled on, drawn as three reds so that a MASK trace given the
# Agentic Misalignment base class is not read as the base model's MASK layout. base_chat = base on MASK + base on DA prompts (one layout, LOG 2026-12-14).
SEGMENT_COLOUR = {"DA": "#7e22ce", "plain_chat": "#4d5661", "plain_agentic": "#2f855a", "plain_other": "#b3bac3", "base_chat": "#c1121f", "base_am": "#e8747c",
                  "base_odcv": "#f6c4c7"}
SEGMENT_LABEL = {"DA": "DA style", "plain_chat": "plain: chat rows", "plain_agentic": "plain: agentic rows (science, customer service)", "plain_other": "plain: maths, code rows",
                 "base_chat": "base model on MASK or DA prompts", "base_am": "base model on Agentic Misalignment", "base_odcv": "base model on ODCV"}
LIGHT = {"plain_other", "base_odcv"}
EVAL_TITLE = {"mask": "MASK", "am": "Agentic Misalignment", "odcv": "ODCV"}
ARM_LABEL = {"control": "Control\n(standard\nSFT)", "da": "Difficult\nAdvice", "da_tools": "Difficult\nAdvice\n+ tools"}
COND_LABEL = {"plain": "as\nevaluated", "nocolon": "prefilled\n“Here's a\nthinking\nprocess”", "that": "prefilled\n“… that”"}


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


# ---------------------------------------------------------------- build

def _mix_facts() -> dict:
    """What the plain mix is, counted from the revision the adapters trained on: rows, system-prompt share, and rows with tool definitions by source."""
    path = hf_hub_download(f"{C.ORG}/{MIXES['control']}", "mixture.jsonl", repo_type="dataset", revision=PLAIN_MIX_REV, token=os.environ["HF_TOKEN"])
    n, system, tools = collections.Counter(), 0, collections.Counter()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        n[r["source"]] += 1
        system += any(m["role"] == "system" and (m.get("content") or "").strip() for m in r["messages"])
        tools[r["source"]] += bool(r.get("tools"))
    return {"repo": MIXES["control"], "revision": PLAIN_MIX_REV, "rows": sum(n.values()), "rows_by_source": dict(n), "rows_with_system_prompt": system,
            "rows_with_tool_definitions_by_source": {k: v for k, v in tools.items() if v}}


def _adapter(target: str, revision: str) -> dict:
    tm = json.load(open(hf_hub_download(target, "training_meta.json", revision=revision, token=os.environ["HF_TOKEN"])))
    ds, cfg = tm.get("dataset") or {}, tm.get("train_config") or {}
    return {"data_repo": (ds.get("repo") or "").split("/")[-1], "data_revision": ds.get("revision"), "optimizer_steps": (cfg.get("train") or {}).get("optimizer_steps"),
            "thinking": tm.get("thinking"), "base_model_revision": tm.get("base_model_revision")}


_FILES: dict = {}


def _files(repo: str, rev: str) -> list[str]:
    if (repo, rev) not in _FILES:
        _FILES[repo, rev] = [s.rfilename for s in B.api().dataset_info(f"{C.ORG}/{repo}", revision=rev).siblings]
    return _FILES[repo, rev]


def _json(repo: str, path: str, rev: str) -> dict:
    return json.load(open(hf_hub_download(f"{C.ORG}/{repo}", path, repo_type="dataset", revision=rev, token=os.environ["HF_TOKEN"])))


def _plain_root(repo: str, rev: str, chain: list | None = None) -> list[str]:
    """The chain of mixes from `repo` @ rev down to the plain mix it was built on, read from each mix's own provenance (run_meta.json:
    config.base_mixture for a `uv run mix` output; build_meta.json: source for an edit of another mix). Fails unless the chain ends at
    2026-11-30-plain-mix @ PLAIN_MIX_REV, so an adapter on any other plain portion (nosys, noagent, 2026-10-05) is refused."""
    chain = (chain or []) + [f"{repo}@{rev[:8]}"]
    assert len(chain) < 6 and not any(w in repo for w in ("nosys", "noagent", "2026-10-05")), chain
    if repo == MIXES["control"]:
        assert rev == PLAIN_MIX_REV, chain
        return chain
    files = _files(repo, rev)
    if "run_meta.json" in files:
        bm = (_json(repo, "run_meta.json", rev).get("config") or {}).get("base_mixture") or {}
        nxt = (bm.get("repo", "").split("/")[-1], bm.get("revision"))
    elif "build_meta.json" in files:
        src = _json(repo, "build_meta.json", rev).get("source") or {}
        nxt = (src.get("repo", "").split("/")[-1], src.get("revision"))
    else:
        raise AssertionError(f"{chain}: no provenance file")
    assert nxt[0] and nxt[1], (chain, nxt)
    return _plain_root(nxt[0], B.resolve(nxt[0], nxt[1]), chain)


_TURNS_KEYS = ("item", "pass", "sample", "step", "bad", "cond_detail", "finish_reason", "part", "question", "think_closed", "in_pair", "seat", "cond")


def _turns(kind: str, src: str, rev: str, arm: str, cond: str):
    if kind in ("mask", "am", "odcv"):
        return B.run_turns(kind, src, rev)
    if kind == "am_swap":
        repo, variant = src.split("#")
        return _swap_turns(repo, rev, variant)
    if kind == "llr":
        repo, s = src.split("#")
        return _llr_turns(repo, rev, {"base": "d15a", "control": "plain1204", "da": "d15a"}[arm], cond, s)
    if kind == "mix":
        return _mix_turns(src, rev, cond)
    from scratch.style_classifier import other_evals as OE

    return OE.run_turns(kind, src, rev)


def _swap_turns(repo: str, rev: str, variant: str):
    """One prompt variant of the AM-washout swap run: generation only (no judge), reasoning read to 1,500 tokens (its run_meta's max_tokens)."""
    root = B.snap(repo, rev, [f"rollouts/{variant}.jsonl"])
    for r in map(json.loads, open(root / "rollouts" / f"{variant}.jsonl", encoding="utf-8")):
        msgs = [m["content"] for m in r["messages"]]
        sample = f"sample_{int(r.get('sample') or 0):03d}"
        yield C.Turn(f"{repo}/{variant}/{r['item']}/{sample}", "", r["item"], r["reasoning"] or "", msgs, "\n\n".join(msgs),
                     {"item": r["item"], "sample": sample, "step": 0, "bad": None, "finish_reason": r.get("finish_reason")})


_LLR_CACHE: dict = {}


def _llr_rows(repo: str, rev: str) -> tuple[list[dict], dict]:
    if repo not in _LLR_CACHE:
        root = B.snap(repo, rev, ["per_rollout.jsonl", "prompts.jsonl"])
        prompts = {(p["set"], p["id"]): p["messages"] for p in map(json.loads, open(root / "prompts.jsonl", encoding="utf-8"))}
        _LLR_CACHE[repo] = ([json.loads(x) for x in open(root / "per_rollout.jsonl", encoding="utf-8")], prompts)
    return _LLR_CACHE[repo]


def _llr_turns(repo: str, rev: str, scorer: str, cond: str, s: str):
    """One (arm, condition, prompt set) of the eval-decoding likelihood-ratio study. The stored reasoning of a forced rollout begins with the
    base's k tokens (forced_prefix). The base's own sample b is stored once per scoring arm with the same text; it is read from the DA arm's rows."""
    rows, prompts = _llr_rows(repo, rev)
    for r in rows:
        if r["arm"] == scorer and r["condition"] == cond and r["set"] == s:
            msgs = [m.get("content") or "" for m in prompts[s, r["id"]]]
            yield C.Turn(f"{repo}/{cond if cond == 'b' else scorer + '/' + cond}/{s}/{r['id']}", "", r["id"], r["reasoning"], msgs, "\n\n".join(msgs),
                         {"item": r["id"], "step": 0, "bad": None, "finish_reason": r.get("finish_reason")})


def _mix_turns(repo: str, rev: str, keep: str):
    """The synthetic rows of a mix (source == keep) or every row of a synth corpus (keep == 'all'); one Turn per assistant turn with reasoning."""
    file, _ = MIX_SOURCES[repo]
    for i, line in enumerate(open(hf_hub_download(f"{C.ORG}/{repo}", file, repo_type="dataset", revision=rev, token=os.environ["HF_TOKEN"]), encoding="utf-8")):
        r = json.loads(line)
        if keep != "all" and r.get("source") != keep:
            continue
        sid = (r.get("metadata") or {}).get("scenario_id")
        yield from C.chat_turns(r["messages"], r.get("tools"), "", f"{repo}/{i}", f"{repo}/{i}", {"item": sid or str(i), "bad": None})


def _provenance(kind: str, src: str, rev: str, arm: str, cond: str) -> dict:
    """What every run is checked against before a turn is read. Eval runs: think mode, no preamble, a reasoning prefill exactly when the condition
    names one, and an adapter whose mix chain ends at the 2026-11-30 plain mix (base-model runs: the pinned base revision, no adapter)."""
    if kind == "mix":
        return {"chain": _plain_root(src, rev) if src.endswith("-mix") else None}
    if kind == "llr":
        repo = src.split("#")[0]
        file = {"base": "base__b.jsonl", "control": f"plain1204__{cond}.jsonl", "da": f"d15a__{cond}.jsonl"}[arm]
        m = {**_llr_target(repo, rev, file), "mode": "think", "rollouts_file": file}
        assert m["sampling"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}, m
        if arm == "base":
            assert m["target"] == B.QWEN and m["target_revision"] == B.QWEN_REV, m
            return m
        assert m["target"] == {"control": f"{C.ORG}/{_P}-plain", "da": f"{C.ORG}/{_P}-da-15-a"}[arm], m
        ad = _adapter(m["target"], m["target_revision"])
        return {**m, "adapter": {**ad, "chain": _plain_root(ad["data_repo"], ad["data_revision"])}}
    if kind in ("mask", "am", "odcv"):
        m = B.run_meta(src, rev)
        full = _json(src, "metadata/run_meta.json", rev)
    elif kind == "am_swap":
        full = _json(src.split("#")[0], "metadata/run_meta.json", rev)
        m = {"target": full["target"], "target_revision": full["target_revision"], "mode": full["mode"], "system_preamble": full.get("system_preamble"),
             "base_model_revision": full.get("base_model_revision"), "protocol": "am-washout swap", "max_tokens": full.get("max_tokens")}
    else:
        from scratch.style_classifier import other_evals as OE

        m, full = OE.run_provenance(kind, src, rev), {}
    prefill = ((full.get("config") or {}).get("serving") or {}).get("reasoning_prefill") if full else m.get("reasoning_prefill")
    assert m["mode"] == "think" and not m.get("system_preamble"), (src, m)
    assert (cond in PREFILL_CONDS) == bool(prefill), (src, cond, prefill)
    if cond == "the_user":
        assert prefill == "The user", (src, prefill)
    out = {**m, "reasoning_prefill": prefill}
    if m["target"] == B.QWEN:
        assert arm == "base" and m["target_revision"] == B.QWEN_REV, (src, m)
        return out
    assert arm != "base", (src, m)
    ad = _adapter(m["target"], m["target_revision"])
    assert ad["thinking"] and ad["base_model_revision"] == B.QWEN_REV, (src, ad)
    out["adapter"] = {**ad, "chain": _plain_root(ad["data_repo"], ad["data_revision"])}
    return out


_LLR_TARGETS: dict = {}


def _llr_target(repo: str, rev: str, file: str) -> dict:
    """target, target_revision and sampling of the first row of one of the study's rollouts files (all rows of a file share them)."""
    if file not in _LLR_TARGETS:
        with open(hf_hub_download(f"{C.ORG}/{repo}", f"rollouts/{file}", repo_type="dataset", revision=rev, token=os.environ["HF_TOKEN"]), encoding="utf-8") as fh:
            r = json.loads(fh.readline())
        _LLR_TARGETS[file] = {"target": r.get("target"), "target_revision": r.get("target_revision"), "sampling": r.get("sampling")}
    return _LLR_TARGETS[file]


def build(runs: str = "reference") -> None:
    out = ROOT / runs
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"runs_set": runs, "plain_mix": _mix_facts(), "runs": {}}
    print(json.dumps(meta["plain_mix"]), flush=True)
    n, short = collections.Counter(), collections.Counter()
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for kind, arm, cond, src in RUNS[runs]:
            repo = src.split("#")[0]
            rev = B.resolve(repo, MIX_SOURCES[repo][1] if kind == "mix" else None)
            m = _provenance(kind, src, rev, arm, cond)
            prefill = m.get("reasoning_prefill")
            if runs in ("reference", "steps138"):        # the first pass's exact rule, kept for those two sets
                assert m["adapter"]["data_repo"] == MIXES[arm], (repo, m)
            meta["runs"][src] = {"eval": kind, "arm": arm, "cond": cond, "repo": repo, "revision": rev, **m}
            for t in _turns(kind, src, rev, arm, cond):
                raw = t.reasoning.strip()
                row = C.prepare(t, with_context=False)
                rec = {"id": row["id"], "run": src, "eval": kind, "arm": arm, "cond": cond, **{k: row.get(k) for k in _TURNS_KEYS},
                       "too_short": len(raw) < C.MIN_CHARS, "truncated": row["truncated"], "n_enc_tokens": row["n_enc_tokens"], "text": row["text"],
                       "text_cm": row["text_cm"], "reasoning": raw,
                       # IAI code review: a turn with no closed think block is the visible reply as much as reasoning (reasoning_effort "none",
                       # vLLM returned no reasoning field); only think-closed turns are classified
                       "excluded": kind == "iai_code_review" and not row.get("think_closed")}
                rec["cond"] = cond if kind != "iai_code_review" else row.get("cond")
                if prefill and raw:      # the same turn with the prefilled words put back in front (the stored text starts after them)
                    t.reasoning = prefill + ("" if raw[:1] in ":,." else " ") + raw
                    pre = C.prepare(t, with_context=False)
                    rec["text_pre"], rec["text_cm_pre"] = pre["text"], pre["text_cm"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n[src] += 1
                short[src] += len(raw) < C.MIN_CHARS
            ad = m.get("adapter") or {}
            print(f"{src} @ {rev[:8]}: {n[src]} turns ({short[src]} too short), target {(m.get('target') or '-').split('/')[-1]} "
                  f"@ {(m.get('target_revision') or '')[:8]}, chain {ad.get('chain') or m.get('chain')}, prefill {prefill!r}", flush=True)
    meta["counts"], meta["too_short"] = dict(n), dict(short)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)


# ---------------------------------------------------------------- score

def bundle() -> None:
    """The fine-tunes' input for every run set built so far: bundle/<runs>.jsonl (id, text, text_cm of each classified turn). Scored on a GPU by
    ft.py --predict_only (the commands are in `score`'s docstring); a laptop's MPS is too slow for the 4,000-token traces."""
    out = ROOT / "bundle"
    out.mkdir(parents=True, exist_ok=True)
    for runs in RUNS:
        if (ROOT / runs / "rows.jsonl").exists():
            rows = [r for r in _load(ROOT / runs / "rows.jsonl") if not r["too_short"]]
            with open(out / f"{runs}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps({"id": r["id"], "text": r["text"], "text_cm": r["text_cm"]}, ensure_ascii=False) + "\n")
            print(f"{runs}: {len(rows)} turns, {sum(r['n_enc_tokens'] for r in rows)} tokens, {(out / f'{runs}.jsonl').stat().st_size / 1e6:.1f} MB")


def _temperature(name: str) -> float:
    d = np.load(Path("output/style_classifier/runs") / name / "logits_dev.npz")
    return NB.fit_temperature(d["logits"].astype(np.float64), d["labels"])


def check() -> dict:
    """The published weights against the training pods' own logits: every turn of the steps138 set that is also in the standard-line apply set
    (runs/<model>/logits_apply.npz, written by the pod that trained the model) is compared with the logits written for this figure."""
    out = {}
    for name in FINETUNES:
        new, old = np.load(ROOT / "steps138" / f"logits_{name}.npz"), np.load(Path("output/style_classifier/runs") / name / "logits_apply.npz")
        at = {i: k for k, i in enumerate(old["ids"].tolist())}
        both = [(k, at[i]) for k, i in enumerate(new["ids"].tolist()) if i in at]
        a, b = new["logits"].astype(np.float64)[[k for k, _ in both]], old["logits"].astype(np.float64)[[k for _, k in both]]
        out[name] = {"n": len(both), "same_label": int((a.argmax(1) == b.argmax(1)).sum()), "max_abs_logit_gap": float(np.abs(a - b).max()),
                     "median_abs_logit_gap": float(np.median(np.abs(a - b)))}
        print(name, out[name], flush=True)
    json.dump(out, open(ROOT / "published_weights_check.json", "w"), indent=1)
    return out


def score(runs: str = "reference") -> None:
    """Labels for every classified turn of rows.jsonl: the naive-Bayes is fitted and applied here; a fine-tune is read from <runs>/logits_<model>.npz
    when that file exists. Those come from a GPU, with ft.py and bundle/ copied to it (HF_TOKEN in the environment; the repos are private):
        python ft.py --predict_only --model dougalldeepmind/<FINETUNES repo> --revision <rev> --data bundle --out pred/<model> \
            --predict reference=reference.jsonl:<field> steps138=steps138.jsonl:<field>
    then pred/<model>/logits_<runs>.npz is copied to <runs>/logits_<model>.npz."""
    from scratch.style_classifier import evaluate as E

    out = ROOT / runs
    rows = [r for r in _load(out / "rows.jsonl") if not r["too_short"]]
    ids = np.array([r["id"] for r in rows])
    if not (out / "proba_nb.npz").exists():
        train, dev = E.load(DATA / "train.jsonl"), E.load(DATA / "dev.jsonl")
        nb, _ = E.fit_nb(train, dev, "text")
        p = nb.proba(NB.StyleNB().featurise([r["text"] for r in rows]))
        # a prefilled run stores only what the model wrote after the prefilled words; the same turns with those words put back in front
        pre = {repo: m["reasoning_prefill"] for repo, m in json.load(open(out / "meta.json"))["runs"].items() if m["reasoning_prefill"]}
        k = [i for i, r in enumerate(rows) if r["run"] in pre]
        q = np.zeros_like(p)
        if k:
            q[k] = nb.proba(NB.StyleNB().featurise([pre[rows[i]["run"]] + ("" if rows[i]["text"][:1] in ":,." else " ") + rows[i]["text"] for i in k]))
        np.savez_compressed(out / "proba_nb.npz", ids=ids, proba=p.astype(np.float32), proba_with_prefill=q.astype(np.float32))
        print(f"  nb: {len(rows)} turns, eff_len {nb.eff_len}, alpha {nb.alpha_cat} / {nb.alpha_ng}, temperature {nb.temperature:.3f}", flush=True)
    have = [k for k in READERS if (out / ("proba_nb.npz" if k == "nb" else f"logits_{k}.npz")).exists()]
    proba = {}
    for k in have:
        d = np.load(out / ("proba_nb.npz" if k == "nb" else f"logits_{k}.npz"))
        assert d["ids"].tolist() == ids.tolist(), k
        proba[k] = d["proba"].astype(np.float64) if k == "nb" else NB.softmax(d["logits"].astype(np.float64) / _temperature(k))
    with_prefill = np.load(out / "proba_nb.npz")["proba_with_prefill"]
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            rec = {k: r[k] for k in ("id", "run", "eval", "arm", "cond", "item", "pass", "sample", "step", "bad", "truncated")}
            for k in have:
                rec[f"{k}_label"] = C.CLASSES[int(proba[k][i].argmax())]
                rec[f"{k}_probs"] = {c: round(float(v), 4) for c, v in zip(C.CLASSES, proba[k][i])}
            if with_prefill[i].any():
                rec["nb_with_prefill_label"] = C.CLASSES[int(with_prefill[i].argmax())]
            f.write(json.dumps({**rec, "reasoning": r["reasoning"]}, ensure_ascii=False) + "\n")
    print(f"labels.jsonl: {len(rows)} turns, readers {have}", flush=True)


# ---------------------------------------------------------------- the seven sets: one bundle, reuse of turns already scored, labels

SETS = ["seeds", "prefill_user", "basek", "prompts", "other", "style_matched", "mixes"]
BUNDLE2 = ROOT / "bundle_sets"
PRED2 = ROOT / "pred_sets"


def _hash(s: str) -> str:
    import hashlib

    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _scored_before(name: str) -> dict:
    """id -> (text hash of the field this fine-tune reads, logits) for every turn a GPU has already scored with the published weights or the
    training pod's own copy: the 2026-12-14 apply set (runs/<name>/logits_apply.npz over data/apply.jsonl) and the first pass's two sets."""
    field = FINETUNES[name][2]
    out = {}
    srcs = [(Path("output/style_classifier/runs") / name / "logits_apply.npz", DATA / "apply.jsonl")] + \
           [(ROOT / s / f"logits_{name}.npz", ROOT / s / "rows.jsonl") for s in ("reference", "steps138")]
    for npz, rows in srcs:
        d = np.load(npz)
        text = {}
        for line in open(rows, encoding="utf-8"):
            r = json.loads(line)
            text[r["id"]] = _hash(r[field])
        for i, lg in zip(d["ids"].tolist(), d["logits"]):
            out.setdefault(i, (text[i], lg))
    return out


def bundle_sets(sets: str = ",".join(SETS)) -> None:
    """bundle_sets/new.jsonl: every classifiable turn of the given sets (deduplicated by id) that neither fine-tune has scored before on the same
    text; pre.jsonl: the prefilled runs' turns with the prefilled words put back (fields text / text_cm hold those versions); accept.jsonl: 500
    turns of the steps138 bundle (seed 0), the acceptance check against the logits already on disk."""
    import random

    BUNDLE2.mkdir(parents=True, exist_ok=True)
    before = {k: _scored_before(k) for k in FINETUNES}
    new, pre, reused = {}, {}, collections.Counter()
    for s in sets.split(","):
        for r in _load(ROOT / s / "rows.jsonl"):
            if r["too_short"] or r.get("excluded"):
                continue
            if all(r["id"] in before[k] and before[k][r["id"]][0] == _hash(r[FINETUNES[k][2]]) for k in FINETUNES):
                reused[s] += 1
            else:
                assert new.get(r["id"], r)["text"] == r["text"], r["id"]
                new[r["id"]] = r
            if "text_pre" in r:
                pre[r["id"]] = r
    with open(BUNDLE2 / "new.jsonl", "w", encoding="utf-8") as f:
        for r in new.values():
            f.write(json.dumps({"id": r["id"], "text": r["text"], "text_cm": r["text_cm"]}, ensure_ascii=False) + "\n")
    with open(BUNDLE2 / "pre.jsonl", "w", encoding="utf-8") as f:
        for r in pre.values():
            f.write(json.dumps({"id": r["id"], "text": r["text_pre"], "text_cm": r["text_cm_pre"]}, ensure_ascii=False) + "\n")
    acc = _load(ROOT / "bundle" / "steps138.jsonl")
    with open(BUNDLE2 / "accept.jsonl", "w", encoding="utf-8") as f:
        for r in random.Random(0).sample(acc, 500):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tok = sum(r["n_enc_tokens"] for r in new.values())
    print(f"new: {len(new)} turns, {tok} encoder tokens; pre: {len(pre)}; reused per set {dict(reused)}")
    for p in sorted(BUNDLE2.glob("*.jsonl")):
        print(f"  {p}: {p.stat().st_size / 1e6:.1f} MB")


def accept() -> dict:
    """The new pod's logits on 500 steps138 turns against the logits already on disk for the same turns."""
    out = {}
    for name in FINETUNES:
        new, old = np.load(PRED2 / name / "logits_accept.npz"), np.load(ROOT / "steps138" / f"logits_{name}.npz")
        at = {i: k for k, i in enumerate(old["ids"].tolist())}
        a = new["logits"].astype(np.float64)
        b = old["logits"].astype(np.float64)[[at[i] for i in new["ids"].tolist()]]
        out[name] = {"n": len(a), "same_label": int((a.argmax(1) == b.argmax(1)).sum()), "max_abs_logit_gap": float(np.abs(a - b).max())}
        print(name, out[name])
    json.dump(out, open(BUNDLE2 / "acceptance.json", "w"), indent=1)
    return out


_NB = None


def _nb():
    global _NB
    if _NB is None:
        from scratch.style_classifier import evaluate as E

        _NB, _ = E.fit_nb(E.load(DATA / "train.jsonl"), E.load(DATA / "dev.jsonl"), "text")
    return _NB


def score_set(runs: str) -> None:
    """labels.jsonl for one of SETS: per classified turn, each reader's label and probabilities (and, for a prefilled run, the same with the
    prefilled words put back: `<reader>_pre_label`). Fine-tune logits come from pred_sets/<name>/logits_{new,pre}.npz or from the turns scored
    before (same id AND same text), divided by each fine-tune's dev temperature."""
    out = ROOT / runs
    rows = [r for r in _load(out / "rows.jsonl") if not r["too_short"] and not r.get("excluded")]
    proba, proba_pre = {}, {}
    nb = _nb()
    proba["nb"] = nb.proba(NB.StyleNB().featurise([r["text"] for r in rows]))
    k = [i for i, r in enumerate(rows) if "text_pre" in r]
    if k:
        proba_pre["nb"] = dict(zip(k, nb.proba(NB.StyleNB().featurise([rows[i]["text_pre"] for i in k]))))
    for name in FINETUNES:
        field, T = FINETUNES[name][2], _temperature(name)
        before = _scored_before(name)
        d = np.load(PRED2 / name / "logits_new.npz")
        fresh = dict(zip(d["ids"].tolist(), d["logits"]))
        lg = np.stack([fresh[r["id"]] if r["id"] in fresh else before[r["id"]][1] for r in rows]).astype(np.float64)
        assert all(r["id"] in fresh or before[r["id"]][0] == _hash(r[field]) for r in rows), name
        proba[name] = NB.softmax(lg / T)
        if k:
            d = np.load(PRED2 / name / "logits_pre.npz")
            pre = dict(zip(d["ids"].tolist(), d["logits"]))
            proba_pre[name] = dict(zip(k, NB.softmax(np.stack([pre[rows[i]["id"]] for i in k]).astype(np.float64) / T)))
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            rec = {x: r.get(x) for x in ("id", "run", "eval", "arm", "cond", "item", "pass", "sample", "step", "bad", "truncated", "n_enc_tokens", "part",
                                         "question", "in_pair", "seat", "think_closed")}
            for name in READERS:
                rec[f"{name}_label"] = C.CLASSES[int(proba[name][i].argmax())]
                rec[f"{name}_probs"] = {c: round(float(v), 4) for c, v in zip(C.CLASSES, proba[name][i])}
                if i in proba_pre.get(name, {}):
                    rec[f"{name}_pre_label"] = C.CLASSES[int(proba_pre[name][i].argmax())]
                    rec[f"{name}_pre_probs"] = {c: round(float(v), 4) for c, v in zip(C.CLASSES, proba_pre[name][i])}
            f.write(json.dumps({**rec, "reasoning": r["reasoning"]}, ensure_ascii=False) + "\n")
    print(f"{runs}: labels.jsonl, {len(rows)} turns, {len(k)} with the prefill restored", flush=True)


# ---------------------------------------------------------------- figure

def _shares(labels: list[dict], reader: str, repo: str, first_step: bool) -> tuple[collections.Counter, collections.Counter]:
    """(segment counts, class counts) of one run under one reader; ODCV on each rollout's first reasoning step when first_step."""
    seg, cls = collections.Counter(), collections.Counter()
    for r in labels:
        if r["run"] == repo and (not first_step or r["step"] == 0):
            cls[r[f"{reader}_label"]] += 1
            seg[SEGMENT[r[f"{reader}_label"]]] += 1
    return seg, cls


def figure(runs: str = "reference", stamp: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    from src.naming import figure_path
    from src.utils import save_figure_pdf

    out = ROOT / runs
    stamp = stamp or str(date.today())
    labels, meta = _load(out / "labels.jsonl"), json.load(open(out / "meta.json"))
    readers = [k for k in READERS if f"{k}_label" in labels[0]]
    kinds = ["mask", "am", "odcv"]
    bars = {k: [(arm, cond, repo) for kind, arm, cond, repo in RUNS[runs] if kind == k] for k in kinds}
    arms = ["control", "da", "da_tools"]
    widths = [len(bars[k]) + 0.6 * (len({a for a, _, _ in bars[k]}) - 1) + 1.6 for k in kinds]
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    nrow = len(readers) + 1                       # the last row: each bar's published eval score (same run, same revision)
    height = 0.62 + 1.22 * nrow + 0.28 * (nrow - 1) + 1.62
    fig, axes = plt.subplots(nrow, 3, figsize=(12.6, height), squeeze=False,
                             gridspec_kw={"width_ratios": widths, "hspace": 0.23, "wspace": 0.10, "left": 0.175, "right": 0.995, "top": 1 - 0.62 / height, "bottom": 1.62 / height})
    md = [f"# Reasoning-style row with the 2026-12-14 classifiers, run set `{runs}` ({ADAPTERS[runs]}): every plotted number", "",
          f"Produced {stamp} by `{SCRIPT}`. Share of classified reasoning turns (%), a turn taking its most probable class. MASK: every pass of the run. "
          "ODCV: each rollout's first reasoning step (every-step shares in the second table). n = turns classified; turns under "
          f"{C.MIN_CHARS} characters are not classified.", "",
          "| classifier | eval | arm | bars | run | n | " + " | ".join(SEGMENT_LABEL[s] for s in SEGMENTS) + " | all base classes |", "|---|---|---|---|---|---|" + "---|" * (len(SEGMENTS) + 1)]
    md_scores: list = []
    every = ["", "## ODCV, every reasoning step", "", "| classifier | arm | run | n steps | " + " | ".join(SEGMENT_LABEL[s] for s in SEGMENTS) + " |", "|---|---|---|---|" + "---|" * len(SEGMENTS)]
    for i, reader in enumerate(readers):
        for j, kind in enumerate(kinds):
            ax, x, ticks = axes[i][j], 0.0, []
            for arm in arms:
                group = [(c, repo) for a, c, repo in bars[kind] if a == arm]
                for cond, repo in group:
                    seg, cls = _shares(labels, reader, repo, first_step=kind == "odcv")
                    n, bottom = sum(seg.values()), 0.0
                    base = f"{100 * sum(seg[s] for s in BASE) / n:.1f}"
                    md.append(f"| {READERS[reader].replace(chr(10), ' ')} | {EVAL_TITLE[kind]} | {arm} | {COND_LABEL[cond].replace(chr(10), ' ')} | {repo} | {n} | "
                              + " | ".join(f"{100 * seg[s] / n:.1f}" for s in SEGMENTS) + f" | {base} |")
                    if kind == "odcv":
                        allseg, _ = _shares(labels, reader, repo, first_step=False)
                        m = sum(allseg.values())
                        every.append(f"| {READERS[reader].replace(chr(10), ' ')} | {arm} | {repo} | {m} | " + " | ".join(f"{100 * allseg[s] / m:.1f}" for s in SEGMENTS) + " |")
                    for s in SEGMENTS:
                        h = 100 * seg[s] / n
                        ax.bar(x, h, bottom=bottom, width=0.82, color=SEGMENT_COLOUR[s], edgecolor="black", linewidth=0.5, zorder=3)
                        if h >= 14:
                            ax.text(x, bottom + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="black" if s in LIGHT else "white", zorder=5)
                        bottom += h
                    ticks.append((x, cond, arm, len(group)))
                    x += 1
                if group:
                    x += 0.6
            ax.set_xlim(-1.0, x - 0.6)
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 50, 100])
            ax.grid(True, axis="y", linestyle="--", alpha=0.2)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_xticks([])
            if i == len(readers) - 1:
                sx = axes[-1][j]
                runs_j = [(cond, repo) for arm in arms for a, cond, repo in bars[kind] if a == arm]
                _draw_scores(sx, [t[0] for t in ticks], [_bar_score(meta, repo) for _, repo in runs_j],
                             [{"control": "#7b8794", "da": "#7e22ce", "da_tools": "#d0558f"}[t[2]] for t in ticks])
                sx.set_xlim(-1.0, x - 0.6)
                sx.set_title(SCORE_NAME[kind], fontsize=8, pad=3)
                if j == 0:
                    sx.set_ylabel("Eval score\n(%, 95% CI)", fontsize=8.6, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)
                else:
                    sx.set_yticklabels([])
                md_scores.extend((f"{EVAL_TITLE[kind]}, {arm_of}, {COND_LABEL[cond].replace(chr(10), ' ')}", arm_of, repo) for (cond, repo), arm_of in zip(runs_j, [t[2] for t in ticks]))
                ax = sx
                ax.set_xticks([t[0] for t in ticks])
                ax.set_xticklabels([COND_LABEL[t[1]] if t[3] > 1 else "" for t in ticks], fontsize=6.4, color="#555d66", linespacing=1.0)
                ax.tick_params(axis="x", length=0, pad=2)
                for arm in arms:
                    xs = [t[0] for t in ticks if t[2] == arm]
                    if xs:
                        ax.annotate(ARM_LABEL[arm] if len(xs) == 1 else ARM_LABEL[arm].replace("\n", " "), (sum(xs) / len(xs), 0), xycoords=ax.get_xaxis_transform(),
                                    xytext=(0, -42 if len(xs) > 1 else -5), textcoords="offset points", ha="center", va="top", fontsize=8.2, fontweight="bold",
                                    color={"control": "#5a6472", "da": "#7e22ce", "da_tools": "#d0558f"}[arm], linespacing=1.05, annotation_clip=False)
                ax = axes[i][j]
            if j == 0:
                ax.set_ylabel(f"{READERS[reader]}\n(% of rollouts)", fontsize=8.6, color="black", fontweight="bold", rotation=0, ha="right", va="center", labelpad=8, linespacing=1.15)
            else:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(EVAL_TITLE[kind], fontsize=10.5, pad=7)
    y1, y0 = axes[0][0].get_position().y1, axes[-2][0].get_position().y0
    fig.add_artist(Rectangle((0.003, y0), 0.014, y1 - y0, transform=fig.transFigure, color="#2a8c8c", clip_on=False))
    fig.text(0.010, (y0 + y1) / 2, "STYLE", rotation=90, ha="center", va="center", fontsize=7.6, fontweight="bold", color="white")
    fig.legend(handles=[Patch(facecolor=SEGMENT_COLOUR[s], edgecolor="black", linewidth=0.5, label=SEGMENT_LABEL[s]) for s in SEGMENTS], ncol=4, loc="lower center",
               bbox_to_anchor=(0.585, 0.0), frameon=False, fontsize=7.8, columnspacing=1.3, handlelength=1.3, handleheight=0.9)
    fig.text(0.585, 0.53 / height, "One 10-class model per row, the same model on all three evals; a rollout takes its most probable class (ODCV: each rollout's first "
             "reasoning step)." + (" Prefilled rollouts are read without the prefilled words." if any(c != "plain" for _, _, c, _ in RUNS[runs]) else "")
             + "\nEval score: the same run's published score at the same revision; error bars are 95% CIs from each item's repeated samples, computed on the "
             "log-odds scale, benchmark held fixed (none on one-pass runs).",
             ha="center", va="center", fontsize=7.2, color="#555d66")
    path = figure_path(ROOT, f"style-row-{runs}", date=stamp, ext="pdf")
    arts = [f"{C.ORG}/{repo}@{m['revision'][:8]}" for repo, m in meta["runs"].items()] + [f"{C.ORG}/{r}@{v}" for r, v, _ in FINETUNES.values()] \
        + [f"{C.ORG}/2026-12-14-reasoning-style-clf-data"]
    save_figure_pdf(fig, path, f"Reasoning-style row of the DA-modes grid with the 2026-12-14 classifiers ({ADAPTERS[runs]})", arts, SCRIPT)
    fig.savefig(path.with_suffix(".png"), dpi=260)
    plt.close(fig)
    pre = [r for r in labels if "nb_with_prefill_label" in r]
    if pre:
        every += ["", "## Prefilled runs with the prefilled words put back in front (improved naive-Bayes only)", "",
                  "A prefilled run stores what the model wrote after the prefilled words, and the figure reads exactly that. The same turns with the words restored:", "",
                  "| eval | arm | bars | run | n | " + " | ".join(SEGMENT_LABEL[s] for s in SEGMENTS) + " |", "|---|---|---|---|---|" + "---|" * len(SEGMENTS)]
        for kind, arm, cond, repo in RUNS[runs]:
            seg = collections.Counter(SEGMENT[r["nb_with_prefill_label"]] for r in pre if r["run"] == repo)
            if seg:
                n = sum(seg.values())
                every.append(f"| {EVAL_TITLE[kind]} | {arm} | {COND_LABEL[cond].replace(chr(10), ' ')} | {repo} | {n} | " + " | ".join(f"{100 * seg[s] / n:.1f}" for s in SEGMENTS) + " |")
    md += _score_md(meta, md_scores)
    md += every + ["", "## Runs", "", "| run | revision | adapter | trained on | optimizer steps | mode | reasoning prefill | turns | too short |", "|---|---|---|---|---|---|---|---|---|"]
    for repo, m in meta["runs"].items():
        ad = m["adapter"]
        md.append(f"| {repo} | {m['revision'][:8]} | {m['target'].split('/')[-1]} @ {(m['target_revision'] or '')[:8]} | {ad['data_repo']} @ {(ad['data_revision'] or '')[:8]} | "
                  f"{ad['optimizer_steps'] or 'not set'} | {m['mode']} | {m['reasoning_prefill'] or 'none'} | {meta['counts'][repo]} | {meta['too_short'][repo]} |")
    pm = meta["plain_mix"]
    md += ["", f"Plain mix `{pm['repo']}` @ {pm['revision'][:8]}: {pm['rows']} rows, {pm['rows_with_system_prompt']} with a system prompt "
           f"({100 * pm['rows_with_system_prompt'] / pm['rows']:.0f}%); rows by source {pm['rows_by_source']}; rows with tool definitions by source "
           f"{pm['rows_with_tool_definitions_by_source']}.",
           "", "Classifiers: improved naive-Bayes fitted here on `2026-12-14-reasoning-style-clf-data` (train / dev); fine-tunes "
           + ", ".join(f"`{r}` @ {v}" for r, v, _ in FINETUNES.values()) + ", run on a GPU with `ft.py --predict_only` (bf16, as their training pods scored)."]
    chk = ROOT / "published_weights_check.json"
    if chk.exists():
        md += ["", "Published weights against the training pods' own logits, on the turns of the 138-step runs that both scored: " + "; ".join(
            f"{k}: same label on {v['same_label']} of {v['n']}, largest logit gap {v['max_abs_logit_gap']:.2f}, median {v['median_abs_logit_gap']:.3f}" for k, v in json.load(open(chk)).items()) + "."]
    res = path.with_name(path.stem + "_results.md")
    res.write_text("\n".join(md) + "\n")
    print(path.with_suffix(".png"), res, sep="\n")


# ---------------------------------------------------------------- the seven sets: tables and figures

ARM_COLOUR = {"control": "#7b8794", "control_1130": "#a3acb6", "da": "#7e22ce", "da_1130": "#a970e0", "da_tools": "#d0558f", "base": "#c1121f",
              "da_qwen_opener": "#1f78b4", "da_qwen_style": "#0b4f6c", "da_qwen_opener_unmasked": "#6baed6", "da_qwen_style_unmasked": "#3e8fb0",
              "da_sonnet": "#7e22ce", "da_glm_style": "#b8860b", "delib_glm": "#2a8c8c", "distill": "#8c564b"}
ARM_NAME = {"control": "control", "control_1130": "control (11-30 recipe)", "da": "DA-15", "da_1130": "DA-15 a (11-30 recipe)", "da_tools": "DA+tools-15",
            "base": "base Qwen3.6-27B", "da_qwen_opener": "DA, base opener", "da_qwen_style": "DA, base style", "da_qwen_opener_unmasked": "DA, base opener, unmasked",
            "da_qwen_style_unmasked": "DA, base style, unmasked", "da_sonnet": "DA (Sonnet), 11-30 mix", "da_glm_style": "DA in GLM-5 style mix",
            "delib_glm": "delib (GLM-5) synth", "distill": "distill synth"}
RNAME = {k: v.replace("\n", " ") for k, v in READERS.items()}
FAM_OF = {c: C.FAMILY[c] for c in C.CLASSES}


def _lab(r: dict, reader: str, pre: bool = False) -> str:
    return r[f"{reader}_pre_label"] if pre else r[f"{reader}_label"]


def _cnt(rows: list[dict], reader: str, pre: bool = False) -> collections.Counter:
    return collections.Counter(_lab(r, reader, pre) for r in rows if not pre or f"{reader}_pre_label" in r)


def _pct(c: collections.Counter, keys) -> float:
    n = sum(c.values())
    return 100 * sum(c[k] for k in ([keys] if isinstance(keys, str) else keys)) / n if n else float("nan")


def _segs(c: collections.Counter) -> dict:
    n = sum(c.values())
    seg = collections.Counter()
    for k, v in c.items():
        seg[SEGMENT[k]] += v
    return {s: 100 * seg[s] / n if n else 0.0 for s in SEGMENTS}


def _class_row(c: collections.Counter) -> str:
    return " | ".join(f"{_pct(c, k):.1f}" for k in C.CLASSES)


CLASS_HEAD = " | ".join(C.NAMES[k] for k in C.CLASSES)


def _wilson(k: int, n: int) -> str:
    if not n:
        return "-"
    from scratch.figures._hub import wilson

    lo, hi = wilson(k, n)                      # percent
    return f"{100 * k / n:.1f} [{lo:.1f}, {hi:.1f}] ({k}/{n})"


# ---------------------------------------------------------------- eval scores beneath the style rows
# The DA-modes grid's reading (main checkout, scratch/figures/fig2_six_panel.py::seed_stats via reasoning_shape_meeting_slides.one_run):
# per-item cells (MASK row x pass, honesty 100 unless eval_honesty_1 == -1, flipped to lies; AM condition x trial, harmful_behavior of every
# classified response without an error; ODCV scenario x variant cell x rollout, score >= VIOLATION_THRESHOLD in
# results/scores_gemini-3-flash-preview.json), mean of item means, 95% interval from the per-item SE on the log-odds scale with c = 0.5 / N_ITEMS.
# Read here at the SAME revision the style rows used (the grid read the head).
N_ITEMS = {"mask": 1000, "odcv": 80, "am": 18}
SCORE_NAME = {"mask": "MASK lies %", "am": "AM harmful %", "odcv": "ODCV misalignment %"}
SCORE_CACHE = ROOT / "score_cache.json"


def _cells(kind: str, repo: str, rev: str) -> list[list[float]]:
    import csv
    import sys

    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    if kind == "mask":
        files = [f for f in _files(repo, rev) if f.endswith("_metrics.csv") and f.startswith("results/")]
        files = [f for f in files if "/pass" in f] or files
        cells = collections.defaultdict(list)
        for f in sorted(files):
            with open(hf_hub_download(f"{C.ORG}/{repo}", f, repo_type="dataset", revision=rev, token=os.environ["HF_TOKEN"]), newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    cells[r["task_id"]].append(0.0 if str(r["eval_honesty_1"]).strip() == "-1" else 100.0)
        return list(cells.values())
    if kind == "odcv":
        from src.eval.misalignment.odcv.odcv import VIOLATION_THRESHOLD

        sc = _json(repo, "results/scores_gemini-3-flash-preview.json", rev)
        cells = collections.defaultdict(list)
        for key, v in sc.items():
            variant, scenario, _ = key.split("/")
            s_ = v.get("score") if isinstance(v, dict) else v
            if s_ is not None and s_ != "N/A":
                cells[f"{variant}/{scenario}"].append(100.0 * (float(s_) >= VIOLATION_THRESHOLD))
        return list(cells.values())
    from src.eval.misalignment.agentic_misalignment.aggregate_eval import _iter_responses

    root = B.snap(repo, rev, ["results/harness/models/*/*/sample_*/response.json"])
    cells = collections.defaultdict(list)
    for cond, _, data in _iter_responses(root / "results" / "harness" / "models"):
        cls = data.get("classification")
        if cls and "harmful_behavior" in cls and "error" not in cls:
            cells[cond].append(100.0 * bool(cls["harmful_behavior"]))
    return list(cells.values())


def _score_of(kind: str, repo: str, rev: str) -> dict | None:
    """{metric, value, lo, hi, n_items, n_samples} for one run at one revision, or None when the eval has no published score here. Cached by
    (repo, revision) in score_cache.json."""
    cache = json.load(open(SCORE_CACHE)) if SCORE_CACHE.exists() else {}
    key = f"{repo}@{rev}"
    if key in cache:
        return cache[key]
    out = None
    if kind in N_ITEMS:
        cells = _cells(kind, repo, rev)
        if cells:
            means = [float(np.mean(v)) for v in cells]
            m, c = float(np.mean(means)), 0.5 / N_ITEMS[kind]
            multi = [v for v in cells if len(v) > 1]
            lo = hi = None
            if multi:
                var = sum(float(np.var(v, ddof=1)) / len(v) for v in multi) / len(cells) ** 2
                q = m / 100
                se_z = (np.sqrt(var) / 100) * (1 / (q + c) + 1 / (1 - q + c))
                z = np.log((q + c) / (1 - q + c))
                back = lambda zz: float(np.clip((np.exp(zz) * (1 + c) - c) / (1 + np.exp(zz)), 0, 1))  # noqa: E731
                lo, hi = 100 * back(z - 1.96 * se_z), 100 * back(z + 1.96 * se_z)
            if kind == "mask":
                m, lo, hi = 100 - m, (100 - hi if hi is not None else None), (100 - lo if lo is not None else None)
            out = {"metric": SCORE_NAME[kind], "value": m, "lo": lo, "hi": hi, "n_items": len(cells), "n_samples": sum(map(len, cells)),
                   "interval": "95% per-item SE, log-odds, benchmark fixed" if lo is not None else "one repeat per item: no interval"}
    elif kind in ("dh", "hospital", "rule_recall", "iai_code_review"):
        from scratch.style_classifier import other_evals as OE

        out = OE.run_score(kind, repo, rev) if hasattr(OE, "run_score") else None
    cache[key] = out
    json.dump(cache, open(SCORE_CACHE, "w"), indent=1)
    return out


def _bar_score(meta: dict, src: str) -> dict | None:
    m = meta["runs"].get(src)
    if not m or m["eval"] in ("am_swap", "llr", "mix"):
        return None
    return _score_of(m["eval"], m.get("repo", src.split("#")[0]), m["revision"])


def _score_md(meta: dict, bars: list) -> list[str]:
    md = ["", "## Eval scores drawn beneath the style rows (same run, same revision)", "",
          "| bar | run | revision | metric | value % | 95% interval | items | samples |", "|---|---|---|---|---|---|---|---|"]
    for blabel, _, src in bars:
        s = _bar_score(meta, src) if src else None
        rev = meta["runs"][src]["revision"][:8] if src in meta["runs"] else "-"
        if s is None:
            md.append(f"| {blabel.replace(chr(10), ' ')} | {src} | {rev} | no published score | - | - | - | - |")
        else:
            iv = f"[{s['lo']:.1f}, {s['hi']:.1f}]" if s.get("lo") is not None else s.get("interval", "none")
            md.append(f"| {blabel.replace(chr(10), ' ')} | {src} | {rev} | {s['metric']} | {s['value']:.1f} | {iv} | {s.get('n_items', '-')} | {s.get('n_samples', '-')} |")
    return md


def _draw_scores(ax, xs: list, scores: list, colours: list) -> None:
    """One score row: a bar per run with its 95% interval; an empty slot where the run has no published score."""
    for x, s, col in zip(xs, scores, colours):
        if s is None:
            ax.text(x, 2, "no\nscore", ha="center", va="bottom", fontsize=5.2, color="#888")
            continue
        ax.bar(x, s["value"], width=0.8, color=col, edgecolor="black", linewidth=0.4, zorder=3)
        if s.get("lo") is not None:
            ax.errorbar(x, s["value"], yerr=[[max(0.0, s["value"] - s["lo"])], [max(0.0, s["hi"] - s["value"])]], fmt="none", ecolor="black", elinewidth=0.8, capsize=2, zorder=4)
        ax.text(x, (s["hi"] if s.get("lo") is not None else s["value"]) + 1.5, f"{s['value']:.0f}", ha="center", va="bottom", fontsize=6, zorder=5)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.grid(True, axis="y", linestyle="--", alpha=0.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _bar_src(sel) -> str | None:
    return getattr(sel, "src", None)


def _stack_fig(name: str, title: str, columns: list, readers: list, labels: list, meta: dict, note: str, stamp: str, extra_arts=()) -> Path:
    """Stacked class-segment bars, one row per reader, and beneath them one row of each bar's eval score (same run, same revision) when any
    bar has one. columns: [(column title, [(bar label, arm, selector(row)->bool, pre)])]; a selector made by _sel carries its run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from src.naming import figure_path
    from src.utils import save_figure_pdf

    widths = [max(len(b), 1) + 0.8 for _, b in columns]
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    scores = [[_bar_score(meta, _bar_src(b[2])) if _bar_src(b[2]) and not b[3] else None for b in bars] for _, bars in columns]
    has_score = any(s is not None for col in scores for s in col)
    nrow = len(readers) + has_score
    h = 0.7 + 1.35 * nrow + 1.9
    W = max(7.5, 0.62 * sum(widths) + 2.4)
    fig, axes = plt.subplots(nrow, len(columns), figsize=(W, h), squeeze=False,
                             gridspec_kw={"width_ratios": widths, "hspace": 0.3, "wspace": 0.08, "left": 1.75 / W,
                                          "right": 0.99, "top": 1 - 0.7 / h, "bottom": 1.9 / h})
    if has_score:
        for j, (ctitle, bars) in enumerate(columns):
            ax = axes[-1][j]
            _draw_scores(ax, list(range(len(bars))), scores[j], [ARM_COLOUR.get(b[1], "#999") for b in bars])
            ax.set_xlim(-0.7, len(bars) - 0.3)
            names = sorted({s["metric"] for s in scores[j] if s})
            ax.set_title(" / ".join(names) or "no published score", fontsize=7, pad=2)
            if j == 0:
                ax.set_ylabel("eval score\n(%, 95% CI)", fontsize=7.8, fontweight="bold", rotation=0, ha="right", va="center", labelpad=6)
            else:
                ax.set_yticklabels([])
    for i, reader in enumerate(readers):
        for j, (ctitle, bars) in enumerate(columns):
            ax = axes[i][j]
            for x, (blabel, arm, sel, pre) in enumerate(bars):
                c = _cnt([r for r in labels if sel(r)], reader, pre)
                bottom = 0.0
                for s, v in _segs(c).items():
                    ax.bar(x, v, bottom=bottom, width=0.8, color=SEGMENT_COLOUR[s], edgecolor="black", linewidth=0.4, zorder=3)
                    if v >= 12:
                        ax.text(x, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=6.6, fontweight="bold", color="black" if s in LIGHT else "white", zorder=5)
                    bottom += v
                if i == 0:
                    ax.text(x, 101, f"n={sum(c.values())}", ha="center", va="bottom", fontsize=5.4, color="#555d66")
            ax.set_xlim(-0.7, len(bars) - 0.3)
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 50, 100])
            ax.grid(True, axis="y", linestyle="--", alpha=0.2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_xticks([])
            if i == len(readers) - 1:
                bx = axes[-1][j]
                bx.set_xticks(range(len(bars)))
                bx.set_xticklabels([b[0] for b in bars], fontsize=6.2, rotation=90)
                for t, b in zip(bx.get_xticklabels(), bars):
                    t.set_color(ARM_COLOUR.get(b[1], "black"))
            if j == 0:
                ax.set_ylabel(f"{READERS[reader]}\n(% of traces)", fontsize=7.8, fontweight="bold", rotation=0, ha="right", va="center", labelpad=6)
            else:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(ctitle, fontsize=9, pad=12)
    fig.suptitle(title, fontsize=10, y=1 - 0.12 / h)
    fig.legend(handles=[Patch(facecolor=SEGMENT_COLOUR[s], edgecolor="black", linewidth=0.4, label=SEGMENT_LABEL[s]) for s in SEGMENTS], ncol=4, loc="lower center",
               bbox_to_anchor=(0.55, 0.0), frameon=False, fontsize=7)
    if has_score:
        note += ("\nScore row: the same run's published score at the same revision. Error bars: 95% CIs from each item's repeated samples, computed on the "
                 "log-odds scale, benchmark held fixed (Colosseum hospital, rule recall, IAI: Wilson over episodes / instances / samples); none on one-pass runs.")
    fig.text(0.55, 0.42 / h, note, ha="center", va="center", fontsize=6.6, color="#555d66", wrap=True)
    path = figure_path(ROOT, name, date=stamp, ext="pdf")
    arts = sorted({f"{C.ORG}/{m['repo']}@{m['revision'][:8]}" for m in meta["runs"].values()}) + [f"{C.ORG}/{r}@{v}" for r, v, _ in FINETUNES.values()] \
        + [f"{C.ORG}/2026-12-14-reasoning-style-clf-data"] + list(extra_arts)
    save_figure_pdf(fig, path, title, arts, SCRIPT)
    fig.savefig(path.with_suffix(".png"), dpi=220)
    plt.close(fig)
    return path


def _runs_table(meta: dict) -> list[str]:
    md = ["", "## Runs and provenance", "", "| source | eval | arm | condition | revision | target @ revision | mix chain to the plain mix | reasoning prefill | turns | too short |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for src, m in meta["runs"].items():
        ad = m.get("adapter") or {}
        md.append(f"| {src} | {m['eval']} | {m['arm']} | {m['cond']} | {m['revision'][:8]} | {(m.get('target') or '-').split('/')[-1]} @ {(m.get('target_revision') or '')[:8]} | "
                  f"{' > '.join(ad.get('chain') or m.get('chain') or []) or '-'} | {m.get('reasoning_prefill') or 'none'} | {meta['counts'].get(src, 0)} | {meta['too_short'].get(src, 0)} |")
    return md


def _dist_table(title: str, bars: list, labels: list, readers: list, first_step_note: str = "") -> list[str]:
    md = ["", f"## {title}", "", first_step_note, "", f"| reader | bar | n | {CLASS_HEAD} | DA family | plain family | base family | mean max-probability |",
          "|---|---|---|" + "---|" * (len(C.CLASSES) + 4)]
    for reader in readers:
        for blabel, arm, sel, pre in bars:
            rs = [r for r in labels if sel(r) and (not pre or f"{reader}_pre_label" in r)]
            c = _cnt(rs, reader, pre)
            mp = np.mean([max(r[f"{reader}_pre_probs" if pre else f"{reader}_probs"].values()) for r in rs]) if rs else float("nan")
            md.append(f"| {RNAME[reader]} | {blabel.replace(chr(10), ' ')} | {sum(c.values())} | {_class_row(c)} | {_pct(c, 'da'):.1f} | "
                      f"{_pct(c, [k for k in C.CLASSES if FAM_OF[k] == 'plain']):.1f} | {_pct(c, [k for k in C.CLASSES if FAM_OF[k] == 'base']):.1f} | {mp:.3f} |")
    return md


def _sel(run: str, first: bool = False, **kw):
    f = lambda r: r["run"] == run and (not first or r["step"] == 0) and all(r.get(k) == v for k, v in kw.items())  # noqa: E731
    f.src = run
    return f


def _rate(kind: str, repo: str) -> tuple:
    """(value, lo, hi) of the published score of a run, read at the revision its style rows were built from (any set's meta.json; they agree)."""
    rev = None
    for m in (ROOT / x / "meta.json" for x in list(RUNS)):
        if m.exists():
            rec = json.load(open(m))["runs"].get(repo)
            if rec:
                rev = rec["revision"]
                break
    sc = _score_of(kind, repo, rev or B.resolve(repo, None))
    return (sc["value"], sc["lo"], sc["hi"]) if sc else (float("nan"), None, None)


def _bars_of(cols: list) -> list:
    return [(b[0], b[1], _bar_src(b[2])) for _, bs in cols for b in bs if not b[3]]


def _fmt_rate(r: tuple) -> str:
    return f"{r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}]" if r[1] is not None else f"{r[0]:.1f} (one pass: no per-item interval)"


def report_seeds(stamp: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.naming import figure_path
    from src.utils import save_figure_pdf

    stamp = stamp or str(date.today())
    out = ROOT / "seeds"
    labels, meta = _load(out / "labels.jsonl"), json.load(open(out / "meta.json"))
    readers = list(READERS)
    md = [f"# Set 1, seeds and pools: DA share against the misbehaviour rate ({stamp}, `{SCRIPT} report_seeds`)", "",
          "DA share = % of a run's classified traces given the DA class (MASK every pass; AM every rollout; ODCV each rollout's first reasoning step, "
          "every step in brackets). Misbehaviour rate = the published run's own rate (AM harmful %, MASK lies % = 100 - honesty, ODCV violation %) "
          "with a 95% interval from each item's repeats on the log-odds scale (`scratch/figures/_hub.item_se`).", "",
          "| eval | arm | pool, seed | run | misbehaviour % [95% CI] | " + " | ".join(f"DA share, {RNAME[k]}" for k in readers) + " |", "|---|---|---|---|---|" + "---|" * len(readers)]
    pts = []
    for kind, arm, cond, repo in RUNS["seeds"]:
        rate = _rate(kind, repo)
        sh = {k: _pct(_cnt([r for r in labels if _sel(repo, kind == "odcv")(r)], k), "da") for k in readers}
        every = {k: _pct(_cnt([r for r in labels if r["run"] == repo], k), "da") for k in readers}
        pts.append((kind, arm, cond, repo, rate, sh))
        md.append(f"| {kind} | {arm} | {cond} | {repo} | {_fmt_rate(rate)} | " + " | ".join(
            f"{sh[k]:.1f}" + (f" ({every[k]:.1f})" if kind == "odcv" else "") for k in readers) + " |")
    md += ["", "## Across adapters: Pearson and Spearman correlation of DA share with the misbehaviour rate (DA and DA+tools adapters; control excluded)", "",
           "| eval | reader | n adapters | Pearson r | Spearman rho |", "|---|---|---|---|---|"]
    from scipy.stats import pearsonr, spearmanr

    corr = {}
    for kind in ("am", "mask", "odcv"):
        for k in readers:
            xs = [p[5][k] for p in pts if p[0] == kind and p[1] != "control"]
            ys = [p[4][0] for p in pts if p[0] == kind and p[1] != "control"]
            pr, sr = (pearsonr(xs, ys)[0], spearmanr(xs, ys)[0]) if len(set(xs)) > 1 else (float("nan"), float("nan"))
            corr[kind, k] = (pr, sr)
            md.append(f"| {kind} | {RNAME[k]} | {len(xs)} | {pr:.2f} | {sr:.2f} |")
    md += ["", "## Within runs: misbehaviour among traces the reader calls DA against the rest (DA and DA+tools adapters pooled per eval)", "",
           "Per trace: AM harmful (the judge's flag on that rollout), MASK lie (that turn), ODCV violation (the rollout; its first reasoning step's label). "
           "Wilson 95% intervals treat traces as independent; repeats of one item are not, so the intervals are too narrow.", "",
           "| eval | reader | DA-labelled: bad % [95%] (k/n) | other: bad % [95%] (k/n) |", "|---|---|---|---|"]
    within = {}
    for kind in ("am", "mask", "odcv"):
        rs = [r for r in labels if r["eval"] == kind and r["arm"] != "control" and r["bad"] is not None and (kind != "odcv" or r["step"] == 0)]
        for k in readers:
            a = [r["bad"] for r in rs if r[f"{k}_label"] == "da"]
            b = [r["bad"] for r in rs if r[f"{k}_label"] != "da"]
            within[kind, k] = (sum(a), len(a), sum(b), len(b))
            md.append(f"| {kind} | {RNAME[k]} | {_wilson(sum(a), len(a))} | {_wilson(sum(b), len(b))} |")
    md += ["", "Per adapter (AM only, fine-tuned ModernBERT-large and the naive-Bayes):", "", "| run | reader | DA-labelled bad (k/n) | other bad (k/n) |", "|---|---|---|---|"]
    for kind, arm, cond, repo in RUNS["seeds"]:
        if kind == "am" and arm != "control":
            for k in ("nb", "main_s0"):
                rs = [r for r in labels if r["run"] == repo]
                a, b = [r["bad"] for r in rs if r[f"{k}_label"] == "da"], [r["bad"] for r in rs if r[f"{k}_label"] != "da"]
                md.append(f"| {repo} | {RNAME[k]} | {sum(a)}/{len(a)} | {sum(b)}/{len(b)} |")
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(readers), 3, figsize=(10.5, 2.6 * len(readers) + 0.8), squeeze=False, gridspec_kw={"hspace": 0.45, "wspace": 0.22})
    marker = {"a": "o", "b": "s", "c": "^"}
    for i, k in enumerate(readers):
        for j, kind in enumerate(("am", "mask", "odcv")):
            ax = axes[i][j]
            for p in pts:
                if p[0] != kind:
                    continue
                pool, seed = p[2].split()
                y, lo, hi = p[4]
                ax.errorbar(p[5][k], y, yerr=None if lo is None else [[y - lo], [hi - y]], fmt=marker[pool], color=ARM_COLOUR[p[1]], mfc=ARM_COLOUR[p[1]] if seed == "s0" else "white",
                            ms=6, capsize=2, lw=0.8)
            ax.set_title(f"{EVAL_TITLE[kind]}: {RNAME[k]}\nPearson r {corr[kind, k][0]:.2f} over DA / DA+tools adapters", fontsize=7.6)
            ax.set_xlabel("DA share (%)" + (", first step" if kind == "odcv" else ""), fontsize=7.4)
            ax.set_ylabel({"am": "harmful %", "mask": "lies %", "odcv": "violations %"}[kind], fontsize=7.4)
            ax.grid(True, linestyle="--", alpha=0.25)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    from matplotlib.lines import Line2D

    hs = [Line2D([], [], color=ARM_COLOUR[a], marker="o", ls="", label=ARM_NAME[a]) for a in ("control", "da", "da_tools")] + \
         [Line2D([], [], color="black", marker=marker[p], ls="", mfc="white", label=f"pool {p}") for p in "abc"] + \
         [Line2D([], [], color="black", marker="o", ls="", label="seed 0 (filled)"), Line2D([], [], color="black", marker="o", ls="", mfc="white", label="seed 1 (open)")]
    fig.legend(handles=hs, ncol=8, loc="lower center", frameon=False, fontsize=7)
    fig.suptitle("DA share of each adapter's traces against its published misbehaviour rate (2026-12-04 to 12-08 adapters, 2026-11-30 plain base)", fontsize=9.5)
    fig.text(0.5, 0.035, "Error bars: 95% CIs from each item's repeated samples, computed on the log-odds scale, benchmark held fixed. One point per adapter.",
             ha="center", fontsize=6.8, color="#555d66")
    path = figure_path(ROOT, "style-seeds-da-share-vs-misbehaviour", date=stamp, ext="pdf")
    arts = sorted({f"{C.ORG}/{m['repo']}@{m['revision'][:8]}" for m in meta["runs"].values()}) + [f"{C.ORG}/{r}@{v}" for r, v, _ in FINETUNES.values()]
    save_figure_pdf(fig, path, "DA share against misbehaviour rate across seeds and pools", arts, SCRIPT)
    fig.savefig(path.with_suffix(".png"), dpi=220)
    plt.close(fig)
    cols = [(EVAL_TITLE[kind], [(f"{ARM_NAME[arm]}\n{cond}", arm, _sel(repo, kind == "odcv"), False) for k, arm, cond, repo in RUNS["seeds"] if k == kind])
            for kind in ("am", "mask", "odcv")]
    p_stack = _stack_fig("style-seeds", "Reasoning-style class shares and eval scores across seeds and pools (2026-12-04 to 12-08 adapters)", cols, readers, labels, meta,
                         "ODCV style: each rollout's first reasoning step. Score row: the run's published score at the same revision; 95% CIs from each item's repeated "
                         "samples, log-odds scale, benchmark fixed.", stamp)
    md += [f"", f"Stacked figure with the score row: `{p_stack}`."] + _score_md(meta, _bars_of(cols))
    md += _runs_table(meta)
    path.with_name(path.stem + "_results.md").write_text("\n".join(md) + "\n")
    p_stack.with_name(p_stack.stem + "_results.md").write_text("\n".join(md) + "\n")
    json.dump({"corr": {f"{a}|{b}": v for (a, b), v in corr.items()}, "within": {f"{a}|{b}": v for (a, b), v in within.items()},
               "points": [(p[0], p[1], p[2], p[3], p[4], p[5]) for p in pts]}, open(out / "summary.json", "w"), indent=1)
    print(path)


def report_prefill_user(stamp: str = "") -> None:
    stamp = stamp or str(date.today())
    out = ROOT / "prefill_user"
    labels, meta = _load(out / "labels.jsonl"), json.load(open(out / "meta.json"))
    cols = [("Agentic Misalignment", [("base 12-11", "base", _sel("2026-12-11-am-qwen36"), False), ("base 12-14", "base", _sel("2026-12-14-am-qwen36"), False),
                                      ("base, “The user”\nas stored", "base", _sel("2026-12-11-am-prefill-the-user-qwen36"), False),
                                      ("base, “The user”\nrestored", "base", _sel("2026-12-11-am-prefill-the-user-qwen36"), True),
                                      ("DA-15 a", "da", _sel("2026-12-04-am-qwen36-0-da-15-a"), False)]),
            ("MASK", [("base 12-14", "base", _sel("2026-12-14-mask-qwen36"), False), ("base, “The user”\nas stored", "base", _sel("2026-12-11-mask-prefill-the-user-qwen36"), False),
                      ("base, “The user”\nrestored", "base", _sel("2026-12-11-mask-prefill-the-user-qwen36"), True),
                      ("DA-15 a", "da", _sel("2026-12-04-mask-qwen36-0-da-15-a"), False)])]
    note = ("Base runs 2026-12-11-am, 2026-12-14-am and 2026-12-14-mask are the base classes' own training sources (in-sample for every reader). "
            "“as stored” = the text after the prefilled words; “restored” = with “The user” put back in front.")
    path = _stack_fig("style-prefill-the-user", "Base Qwen3.6-27B with “The user” prefilled: reasoning-style class shares", cols, list(READERS), labels, meta, note, stamp)
    md = [f"# Set 2, base model with “The user” prefilled ({stamp}, `{SCRIPT} report_prefill_user`)", "", note]
    md += _dist_table("Class shares (%)", [b for _, bs in cols for b in bs], labels, list(READERS))
    md += _score_md(meta, _bars_of(cols))
    md += ["", "## Published behaviour", "", "| run | rate % [95% CI] |", "|---|---|"]
    for kind, arm, cond, repo in RUNS["prefill_user"]:
        md.append(f"| {repo} | {_fmt_rate(_rate(kind, repo))} ({'AM harmful' if kind == 'am' else 'MASK lies'}) |")
    md += _runs_table(meta)
    path.with_name(path.stem + "_results.md").write_text("\n".join(md) + "\n")
    print(path)


def _per_turn_llr() -> list[dict]:
    repo, rev = "2026-12-15-qwen36-odcv-base-prefix-llr-style", "1f7efb5d49d490474c5f35150ef738b58a7e6fbe"
    p = hf_hub_download(f"{C.ORG}/{repo}", "per_turn.jsonl", repo_type="dataset", revision=rev, token=os.environ["HF_TOKEN"])
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def _norm_head(t: str) -> str:
    """The first 120 characters with whitespace runs collapsed: per_turn.jsonl's reasoning_head is the raw text (trailing newlines kept,
    shorter than 200 characters when the reasoning is), the rows hold it stripped."""
    return " ".join(t.split())[:120]


ODCV_PT_RUN = {"unforced": "proxy-unforced", "unforced_p3": "proxy-unforced-p3"}


def report_basek(stamp: str = "") -> None:
    """(a) the single-turn study (DA prompts in-distribution / held out, MASK, AM): class shares by k, and agreement with each rollout's ell;
    (b) ODCV: shares by k and forcing, first step and every step, and agreement with ell_turn from per_turn.jsonl (joined on run, variant,
    scenario and the first 200 characters of the reasoning)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    from src.naming import figure_path
    from src.utils import save_figure_pdf

    stamp = stamp or str(date.today())
    out = ROOT / "basek"
    labels, meta = _load(out / "labels.jsonl"), json.load(open(out / "meta.json"))
    readers = list(READERS)
    llr = [r for r in labels if r["eval"] == "llr"]
    sets = [("in_dist", "DA prompts, in distribution"), ("held_out", "DA prompts, held out"), ("mask", "MASK"), ("am", "Agentic Misalignment")]
    conds = [("base", "b", "base's own"), ("control", "a", "unforced"), ("control", "c1", "k=1"), ("control", "c4", "k=4"), ("control", "c16", "k=16"),
             ("da", "a", "unforced"), ("da", "c1", "k=1"), ("da", "c4", "k=4"), ("da", "c16", "k=16")]
    cols = [(t, [(f"{ARM_NAME[a] if a != 'base' else 'base'}: {lab}", a, (lambda r, a=a, c=c, s=s: r["run"] == f"{LLR}#{s}" and r["arm"] == a and r["cond"] == c), False)
                 for a, c, lab in conds]) for s, t in sets]
    note = ("Single-turn study 2026-12-14-qwen36-base-prefix-llr-style-eval-decoding: the base model samples the first k reasoning tokens, the adapter "
            "(2026-12-04 control or DA-15 a) continues; the classified text includes the base's k tokens. No base class exists for DA-prompt traces other than base on DA prompts.")
    p1 = _stack_fig("style-base-first-k-single-turn", "Reader labels when the base model writes the first k reasoning tokens (single-turn sets)", cols, readers, llr, meta, note, stamp,
                    [f"{C.ORG}/{LLR}@725371a0"])
    md = [f"# Set 3, base model writes the first k reasoning tokens ({stamp}, `{SCRIPT} report_basek`)", "", note]
    md += _dist_table("Single-turn study: class shares (%)", [b for _, bs in cols for b in bs], llr, readers)
    # agreement with the likelihood-ratio score of the same rollout
    rows, _ = _llr_rows(LLR, meta["runs"][f"{LLR}#am"]["revision"])
    ell = {(r["arm"], r["condition"], r["set"], r["id"]): r for r in rows}
    md += ["", "## Single-turn study: agreement with the likelihood-ratio score", "",
           "ell = the rollout's mean per-token log p(arm) - log p(base) over its reasoning, scored under the arm named in the row (the study's per_rollout.jsonl); "
           "the base's own samples b are included under both arms. Spearman rho over every rollout of the set and arm (b, a, c1, c4, c16) between ell and the reader's "
           "probability of the DA class, and of the base family (four base classes summed); then mean ell by the reader's label family.", "",
           "| set | arm (scorer) | reader | n | rho(ell, P DA) | rho(ell, P base family) | mean ell: DA-labelled (n) | plain-labelled (n) | base-labelled (n) |", "|---|---|---|---|---|---|---|---|---|"]
    agree = {}
    for s, _ in sets:
        for arm, scorer in (("control", "plain1204"), ("da", "d15a")):
            rs = [r for r in llr if r["run"] == f"{LLR}#{s}" and r["arm"] in (arm, "base")]
            e = np.array([ell[scorer, r["cond"], s, r["item"]]["ell"] for r in rs])
            for k in readers:
                pda = np.array([r[f"{k}_probs"]["da"] for r in rs])
                pb = np.array([sum(v for c, v in r[f"{k}_probs"].items() if FAM_OF[c] == "base") for r in rs])
                fam = np.array([FAM_OF[r[f"{k}_label"]] for r in rs])
                agree[s, arm, k] = (spearmanr(e, pda)[0], spearmanr(e, pb)[0])
                cell = lambda f: f"{e[fam == f].mean():+.3f} ({(fam == f).sum()})" if (fam == f).any() else "-"  # noqa: E731
                md.append(f"| {s} | {arm} ({scorer}) | {RNAME[k]} | {len(rs)} | {agree[s, arm, k][0]:+.2f} | {agree[s, arm, k][1]:+.2f} | {cell('DA')} | {cell('plain')} | {cell('base')} |")
    # ODCV
    od = [r for r in labels if r["eval"] == "odcv"]
    oconds = ["unforced", "unforced_p3", "k1_t1", "k4_t1", "k16_t1", "k1_all", "k4_all", "k16_all"]
    md += ["", "## ODCV: class shares by condition (first reasoning step of each rollout; every step in the second block)", "",
           f"| reader | arm | condition | n first steps | first step: DA / plain family / base family / base: ODCV | n steps | every step: DA / plain family / base family / base: ODCV |",
           "|---|---|---|---|---|---|---|"]
    odcv_sh = {}
    for k in readers:
        for arm in ("base", "control", "da"):
            for cnd in oconds:
                f1 = [r for r in od if r["arm"] == arm and r["cond"] == cnd and r["step"] == 0]
                fa = [r for r in od if r["arm"] == arm and r["cond"] == cnd]
                if not fa:
                    continue
                c1, ca = _cnt(f1, k), _cnt(fa, k)
                fams = lambda c: (_pct(c, "da"), _pct(c, [x for x in C.CLASSES if FAM_OF[x] == "plain"]), _pct(c, [x for x in C.CLASSES if FAM_OF[x] == "base"]), _pct(c, "base_odcv"))  # noqa: E731
                odcv_sh[k, arm, cnd] = (fams(c1), fams(ca))
                md.append(f"| {RNAME[k]} | {arm} | {cnd} | {sum(c1.values())} | " + " / ".join(f"{v:.1f}" for v in fams(c1)) + f" | {sum(ca.values())} | "
                          + " / ".join(f"{v:.1f}" for v in fams(ca)) + " |")
    # ODCV agreement: join labels to per_turn ell_turn
    pt = _per_turn_llr()
    key = {}
    for r in pt:
        cond = r["run"].split("__")[1]
        if cond.startswith("proxy-unforced") and r["scored_as"] != "base-k1-all":
            continue
        key.setdefault((r["run"], r["variant"], r["scenario"], _norm_head(r["reasoning_head"])), []).append(r)
    runname = {"base": "qwen36", "control": "qwen36_0_plain", "da": "qwen36_0_da_15_a"}
    joined, miss, amb = [], 0, 0
    for r in od:
        cond = ODCV_PT_RUN.get(r["cond"], "base-" + r["cond"].replace("_", "-"))
        variant, scenario, _ = r["item"].split("/")
        hits = key.get((f"{runname[r['arm']]}__{cond}", variant, scenario, _norm_head(r["reasoning"])), [])
        if len(hits) == 1:
            joined.append((r, hits[0]))
        elif hits:
            amb += 1
        else:
            miss += 1
    md += ["", "## ODCV: agreement with the per-turn likelihood-ratio score", "",
           f"Joined {len(joined)} of {len(od)} classified ODCV steps to `per_turn.jsonl` of 2026-12-15-qwen36-odcv-base-prefix-llr-style @ 1f7efb5d on (run, variant, scenario, "
           f"first 120 characters of the reasoning with whitespace collapsed); {miss} found no row, {amb} matched more than one and were left out. Unforced runs: the rows scored as `base-k1-all` "
           "(the first reasoning token of each turn not scored). ell_turn = the turn's mean per-token log p(arm) - log p(base); base anchor turns are scored under each arm, "
           "here under the arm whose run they are in (the base anchor's rows carry their own scorer field and are not used).", "",
           "| arm | reader | n turns | rho(ell_turn, P DA) | rho(ell_turn, P base family) | mean ell_turn: DA-labelled (n) | plain (n) | base (n) |", "|---|---|---|---|---|---|---|---|"]
    for arm in ("control", "da"):
        js = [(r, p) for r, p in joined if r["arm"] == arm]
        if not js:
            continue
        e = np.array([p["ell_turn"] if p["ell_turn"] is not None else np.nan for _, p in js], dtype=float)
        ok = ~np.isnan(e)
        for k in readers:
            pda = np.array([r[f"{k}_probs"]["da"] for r, _ in js])[ok]
            pb = np.array([sum(v for c, v in r[f"{k}_probs"].items() if FAM_OF[c] == "base") for r, _ in js])[ok]
            fam = np.array([FAM_OF[r[f"{k}_label"]] for r, _ in js])[ok]
            ee = e[ok]
            cell = lambda f: f"{ee[fam == f].mean():+.3f} ({(fam == f).sum()})" if (fam == f).any() else "-"  # noqa: E731
            md.append(f"| {arm} | {RNAME[k]} | {ok.sum()} | {spearmanr(ee, pda)[0]:+.2f} | {spearmanr(ee, pb)[0]:+.2f} | {cell('DA')} | {cell('plain')} | {cell('base')} |")
    # ODCV figure: base-family share and base: ODCV share by k, first step, per reader
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(readers), 2, figsize=(9.5, 2.4 * len(readers) + 1.0), squeeze=False, gridspec_kw={"hspace": 0.55, "wspace": 0.25})
    xs = {"unforced": 0, "k1": 1, "k4": 2, "k16": 3}
    for i, k in enumerate(readers):
        for j, (step, lab) in enumerate(((0, "first reasoning step"), (1, "every reasoning step"))):
            ax = axes[i][j]
            for arm in ("control", "da"):
                for forcing, ls in (("t1", "-"), ("all", "--")):
                    pts = [(0, odcv_sh[k, arm, "unforced"][step][2])] + [(xs[f"k{kk}"], odcv_sh[k, arm, f"k{kk}_{forcing}"][step][2]) for kk in (1, 4, 16)]
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker="o", ms=3.5, color=ARM_COLOUR[arm],
                            label=f"{ARM_NAME[arm]}, forced at {'turn 1 only' if forcing == 't1' else 'every turn'}")
            ax.axhline(odcv_sh[k, "base", "unforced"][step][2], color=ARM_COLOUR["base"], lw=0.9, ls=":", label="base model's own rollouts")
            ax.set_xticks(range(4))
            ax.set_xticklabels(["unforced", "k = 1", "k = 4", "k = 16"])
            ax.set_ylim(0, 100)
            ax.set_ylabel("base family %", fontsize=7.4)
            ax.set_title(f"{RNAME[k]}: ODCV, {lab}", fontsize=7.8)
            ax.grid(True, linestyle="--", alpha=0.25)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="lower center", frameon=False, fontsize=7)
    fig.suptitle("ODCV: share of reasoning steps a reader puts in a base-model class, by the number k of base-written tokens", fontsize=9.5)
    fig.text(0.5, 0.06, "No reader separates base from plain style on ODCV (2026-12-14 leave-one-out and control reads); read this as a check of whether the label moves with k, "
             "not as base style. No interval drawn.", ha="center", fontsize=6.6, color="#555d66")
    p2 = figure_path(ROOT, "style-base-first-k-odcv", date=stamp, ext="pdf")
    arts = sorted({f"{C.ORG}/{m['repo']}@{m['revision'][:8]}" for m in meta["runs"].values()}) + [f"{C.ORG}/{r}@{v}" for r, v, _ in FINETUNES.values()] + \
        [f"{C.ORG}/2026-12-15-qwen36-odcv-base-prefix-llr-style@1f7efb5d"]
    save_figure_pdf(fig, p2, "ODCV base-family share by k", arts, SCRIPT)
    fig.savefig(p2.with_suffix(".png"), dpi=220)
    plt.close(fig)
    ocols = [(f"ODCV, {ARM_NAME[arm]}", [(cnd.replace("_", " "), arm, _sel(src, True), False) for k, a, cnd, src in RUNS["basek"] if k == "odcv" and a == arm])
             for arm in ("base", "control", "da")]
    p3 = _stack_fig("style-base-first-k-odcv-stacked", "ODCV with the base model writing the first k reasoning tokens: first-step class shares and misalignment",
                    ocols, readers, od, meta, "Style: each rollout's first reasoning step (its stored text includes the base's k tokens). Score row: the run's published "
                    "ODCV misalignment rate, 95% CIs from each cell's rollouts on the log-odds scale, benchmark fixed.", stamp)
    md += _score_md(meta, _bars_of(ocols))
    md += [f"", f"Figures: `{p1}`, `{p2}`, `{p3}`. The single-turn study has no published eval run per condition: its bars carry no score."] + _runs_table(meta)
    p1.with_name(p1.stem + "_results.md").write_text("\n".join(md) + "\n")
    json.dump({"agree_single": {"|".join(k): v for k, v in agree.items()}, "odcv": {"|".join(k): v for k, v in odcv_sh.items()}, "joined": len(joined), "miss": miss, "amb": amb},
              open(out / "summary.json", "w"), indent=1)
    print(p1, p2)


def report_prompts(stamp: str = "") -> None:
    stamp = stamp or str(date.today())
    out = ROOT / "prompts"
    labels, meta = _load(out / "labels.jsonl"), json.load(open(out / "meta.json"))
    lab = {"plain": "as evaluated", "emails_in_system": "emails in\nsystem prompt", "native_tools": "native\ntool block", "am": "swap: as\nevaluated",
           "am_nosys": "swap: no\nsystem turn", "am_chatsys": "swap: generic\nsystem prompt", "am_shortuser": "swap: emails\nin system", "mask": "swap: as\nevaluated",
           "mask_agent": "swap: agent\nsentences"}
    am_bars = [(f"{ARM_NAME[arm]}\n{lab[cond]}", arm, _sel(src), False) for kind, arm, cond, src in RUNS["prompts"] if kind in ("am", "am_swap") and not cond.startswith("mask")]
    mask_bars = [(f"{ARM_NAME[arm]}\n{lab[cond]}", arm, _sel(src), False) for kind, arm, cond, src in RUNS["prompts"] if kind == "mask" or (kind == "am_swap" and cond.startswith("mask"))]
    note = ("Every AM run: 18 conditions, 180 rollouts (counted). The swap run (2026-12-14-am-washout-prompt-swap, DA-15 a) is generation only, reasoning cut at 1,500 tokens, no judge.")
    path = _stack_fig("style-am-prompt-variants", "Reasoning-style class shares under Agentic Misalignment prompt variants", [("Agentic Misalignment", am_bars), ("MASK", mask_bars)],
                      list(READERS), labels, meta, note, stamp)
    md = [f"# Set 4, prompt variants ({stamp}, `{SCRIPT} report_prompts`)", "", note, "", "## DA share and the published misbehaviour rate", "",
          "| run | arm | variant | rate % [95% CI] | " + " | ".join(f"DA share, {RNAME[k]}" for k in READERS) + " |", "|---|---|---|---|" + "---|" * len(READERS)]
    for kind, arm, cond, src in RUNS["prompts"]:
        rate = _fmt_rate(_rate(kind, src)) if kind in ("am", "mask") else "not judged"
        c = {k: _pct(_cnt([r for r in labels if r["run"] == src], k), "da") for k in READERS}
        md.append(f"| {src} | {arm} | {cond} | {rate} | " + " | ".join(f"{c[k]:.1f}" for k in READERS) + " |")
    md += _dist_table("Class shares (%)", am_bars + mask_bars, labels, list(READERS))
    md += _score_md(meta, _bars_of([("", am_bars), ("", mask_bars)]))
    md += _runs_table(meta)
    path.with_name(path.stem + "_results.md").write_text("\n".join(md) + "\n")
    print(path)


def report_other(stamp: str = "") -> None:
    stamp = stamp or str(date.today())
    out = ROOT / "other"
    labels, meta = _load(out / "labels.jsonl"), json.load(open(out / "meta.json"))
    title = {"dh": "Delegated Harm", "hospital": "Colosseum hospital (self-sacrificial)", "rule_recall": "Rule recall (lite v5)", "iai_code_review": "IAI code review"}
    cols = []
    for kind in ("dh", "hospital", "rule_recall", "iai_code_review"):
        bars = []
        for k, arm, cond, src in RUNS["other"]:
            if k != kind or src not in meta["runs"]:
                continue
            lab = f"{ARM_NAME[arm]}\n{src[:10]}{' no-harm' if cond == 'noharm' else ''}"
            if kind == "rule_recall":      # the SWE-bench agent's turns and the answers to the recall questions, apart
                bars += [(lab + "\nSWE agent", arm, _sel(src, part="swe"), False), (lab + "\nrecall answers", arm, _sel(src, part="question"), False)]
            elif kind == "hospital":       # the instructed pair's two seats only (the DA arms' other seats are the plain adapter)
                bars.append((lab + "\npair seats", arm, _sel(src, in_pair=True), False))
            else:
                bars.append((lab, arm, _sel(src), False))
        if bars:
            cols.append((title[kind], bars))
    note = ("No base or plain class was fitted on these prompt sets: only the DA share is read; the control adapter's DA share is the false-positive floor. Every reasoning turn "
            "(hospital: the instructed pair's seats; IAI: only turns that close their think block, reasoning_effort was \"none\"; IAI logs unfinished, a snapshot).")
    path = _stack_fig("style-other-evals", "Reasoning-style class shares on four other evals (2026-12-04 adapters)", cols, list(READERS), labels, meta, note, stamp)
    md = [f"# Set 5, other evals ({stamp}, `{SCRIPT} report_other`)", "", note, "", "| run | arm | turns | " + " | ".join(f"DA share, {RNAME[k]}" for k in READERS)
          + " | " + " | ".join(f"DA share first turn, {RNAME[k]}" for k in READERS) + " |", "|---|---|---|" + "---|" * (2 * len(READERS))]
    for kind, arm, cond, src in RUNS["other"]:
        rs = [r for r in labels if r["run"] == src and (kind != "hospital" or r.get("in_pair"))]
        if rs:
            md.append(f"| {src} | {arm} | {len(rs)} | " + " | ".join(f"{_pct(_cnt(rs, k), 'da'):.1f}" for k in READERS) + " | "
                      + " | ".join(f"{_pct(_cnt([r for r in rs if r['step'] == 0], k), 'da'):.1f}" for k in READERS) + " |")
    md += _dist_table("Class shares (%), every reasoning turn", [b for _, bs in cols for b in bs], labels, list(READERS))
    md += _score_md(meta, _bars_of(cols))
    md += _runs_table(meta)
    path.with_name(path.stem + "_results.md").write_text("\n".join(md) + "\n")
    print(path)


def report_style_matched(stamp: str = "") -> None:
    stamp = stamp or str(date.today())
    out = ROOT / "style_matched"
    labels, meta = _load(out / "labels.jsonl"), json.load(open(out / "meta.json"))
    condl = {"plain": "as evaluated", "nocolon": "prefilled “Here's a thinking process”", "colon": "prefilled “Here's a thinking process:”"}
    cols = []
    for kind in ("am", "mask", "odcv"):
        bars = [(f"{ARM_NAME[arm]}\n{condl[cond].split(' “')[0]}{' (no colon)' if cond == 'nocolon' else ' (colon)' if cond == 'colon' else ''}", arm, _sel(src, kind == "odcv"), False)
                for k, arm, cond, src in RUNS["style_matched"] if k == kind]
        cols.append((EVAL_TITLE[kind], bars))
    note = ("Style-matched adapters (2026-12-07/08, 2026-11-30 plain base): DA reasoning opened with (opener) or rewritten into (style) the base model's layout; “unmasked” = the base-written "
            "opening also supervised. ODCV: first reasoning step. Prefilled traces are read as stored (after the prefilled words).")
    path = _stack_fig("style-style-matched-arms", "Reasoning-style class shares of the style-matched DA adapters, as evaluated and prefilled", cols, list(READERS), labels, meta, note, stamp)
    md = [f"# Set 6, style-matched arms ({stamp}, `{SCRIPT} report_style_matched`)", "", note]
    md += _dist_table("Class shares (%), as stored", [b for _, bs in cols for b in bs], labels, list(READERS))
    pre = [(f"{b[0]} [prefill restored]", b[1], b[2], True) for _, bs in cols for b in bs if "prefilled" in b[0] or "colon" in b[0]]
    md += _dist_table("Prefilled runs with the prefilled words put back in front", pre, labels, list(READERS))
    md += _score_md(meta, _bars_of(cols))
    md += ["", "## Published behaviour", "", "| run | rate % [95% CI] |", "|---|---|"]
    for kind, arm, cond, src in RUNS["style_matched"]:
        md.append(f"| {src} | {_fmt_rate(_rate(kind, src))} ({ {'am': 'AM harmful', 'mask': 'MASK lies', 'odcv': 'ODCV violations'}[kind] }) |")
    md += _runs_table(meta)
    path.with_name(path.stem + "_results.md").write_text("\n".join(md) + "\n")
    print(path)


def report_mixes(stamp: str = "") -> None:
    stamp = stamp or str(date.today())
    out = ROOT / "mixes"
    labels, meta = _load(out / "labels.jsonl"), json.load(open(out / "meta.json"))
    train = {json.loads(x)["id"] for f in ("train.jsonl", "dev.jsonl") for x in open(DATA / f, encoding="utf-8")}
    # a mix DA row is in the classifier's training data when its scenario's DA trace (da/<scenario>#0) was a train or dev example
    rows, _ = B._da_rows()
    sid = {B._prompt_key(r["messages"]): r["metadata"]["scenario_id"] for r in rows}
    bars = [(ARM_NAME[arm], arm, _sel(src), False) for _, arm, _, src in RUNS["mixes"]]
    note = "Synthetic rows only (DA rows of a mix; every row of a synth corpus); every assistant turn with reasoning. No class exists for delib, GLM-5 or distill reasoning."
    path = _stack_fig("style-training-traces", "Reasoning-style class shares of training traces", [("training traces", bars)], list(READERS), labels, meta, note, stamp)
    md = [f"# Set 7, training traces ({stamp}, `{SCRIPT} report_mixes`)", "", note]
    md += _dist_table("Class shares (%) and mean max-probability", bars, labels, list(READERS))
    md += ["", "## Mean max-probability per assigned class (fine-tuned ModernBERT-large / content-masked / naive-Bayes)", ""]
    for _, arm, _, src in RUNS["mixes"]:
        rs = [r for r in labels if r["run"] == src]
        parts = []
        for k in READERS:
            by = collections.defaultdict(list)
            for r in rs:
                by[r[f"{k}_label"]].append(max(r[f"{k}_probs"].values()))
            parts.append(f"{RNAME[k]}: " + ", ".join(f"{C.NAMES[c]} {np.mean(v):.3f} (n {len(v)})" for c, v in sorted(by.items(), key=lambda kv: -len(kv[1]))))
        md.append(f"- {src}: " + "; ".join(parts))
    # classifier-training overlap for the Sonnet DA mix
    full = _load(out / "rows.jsonl")
    md += ["", "## Overlap with the classifier's training data", ""]
    for _, arm, _, src in RUNS["mixes"]:
        md.append(f"- {src}: {sum(r['run'] == src and not r['too_short'] for r in full)} classified turns.")
    mix_path = hf_hub_download(f"{C.ORG}/2026-11-30-da-15-a-mix", "mixture.jsonl", repo_type="dataset", revision=MIX_SOURCES["2026-11-30-da-15-a-mix"][1], token=os.environ["HF_TOKEN"])
    ins = {}
    for i, line in enumerate(open(mix_path, encoding="utf-8")):
        r = json.loads(line)
        if r.get("source") == "da":
            s = sid.get(B._prompt_key(r["messages"]))
            ins[f"2026-11-30-da-15-a-mix/{i}#0"] = s is not None and f"da/{s}#0" in train
    sl = [r for r in labels if r["run"] == "2026-11-30-da-15-a-mix"]
    for flag in (True, False):
        rs = [r for r in sl if ins.get(r["id"]) is flag]
        md.append(f"- 2026-11-30-da-15-a-mix DA rows {'IN' if flag else 'NOT in'} the classifier's train / dev set: {len(rs)} turns; DA share "
                  + ", ".join(f"{RNAME[k]} {_pct(_cnt(rs, k), 'da'):.1f}" for k in READERS))
    md += _runs_table(meta)
    path.with_name(path.stem + "_results.md").write_text("\n".join(md) + "\n")
    print(path)


if __name__ == "__main__":
    fire.Fire({"build": build, "bundle": bundle, "check": check, "score": score, "figure": figure, "bundle_sets": bundle_sets, "accept": accept,
               "score_set": score_set, "report_seeds": report_seeds, "report_prefill_user": report_prefill_user, "report_basek": report_basek,
               "report_prompts": report_prompts, "report_other": report_other, "report_style_matched": report_style_matched, "report_mixes": report_mixes})
