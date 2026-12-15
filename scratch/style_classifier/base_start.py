# ABOUTME: Labels the base-chosen-start rollouts (base writes the first k reasoning tokens: k = 1, 4, 16) with the three 2026-12-14 style classifiers: the 27B
# ABOUTME: single-turn sets and the 27B ODCV runs per reasoning turn (27B only; the 4B study is out of scope). Run: uv run python -m scratch.style_classifier.base_start build|score|check|readme|push
"""Inference only: nothing is generated and nothing is trained. Everything is written under output/style_classifier/base_start/.

  build   every reasoning trace -> rows_<study>.jsonl (join keys, raw length, and the classifiers' inputs `text` / `text_cm` made by common.prepare, exactly
          as the 2026-12-14 study prepared an eval run: quotes of the trace's own prompt masked as [QUOTE], cut at 8,000 encoder tokens). The reasoning is
          the whole reasoning the run stored, forced prefix included. Also bundle/<study>.jsonl (id, text, text_cm) for the GPU and bundle/accept.jsonl,
          300 turns of the published apply set whose logits the training pods wrote, to check the checkpoints score as they did.
  score   improved naive-Bayes (fitted here on output/style_classifier/data/{train,dev}.jsonl with evaluate.py's recipe) + the two published fine-tunes'
          logits (pred/<model>/logits_<study>.npz, written on a GPU by `ft.py --predict_only`), each divided by its dev temperature
          -> labels_<study>.jsonl, shares.json, shares.md.
  check   the hand-over checks: row counts against the inputs, nothing classified on empty reasoning, the fine-tunes' logits against the published
          ones on the acceptance turns, and the unforced arms' shares against the published runs' shares.

Studies:
  27b_single  per_rollout_27b_standard_evaldecoding.jsonl (dougalldeepmind/2026-12-14-qwen36-base-prefix-llr-style-eval-decoding @ 725371a0): sets
              in_dist, held_out, mask, am; arms d15a, plain1204; conditions b (the base model's own rollout, stored once under each arm), a (the arm's
              own), c1 / c4 / c16 (base writes the first k tokens, the arm continues).
  27b_odcv    the ODCV base-prefix study's 17 runs (ODCV_RUNS), one row per reasoning turn; `turn` is the assistant turn's position in the rollout.
The 4B study's rollouts are not labelled (Jamie, 2026-12-15: classifiers for 27B only; the base classes were fitted on 27B base traces).
"""
import collections
import json
import random
from pathlib import Path

import fire
import numpy as np
from dotenv import load_dotenv

from scratch.style_classifier import common as C
from scratch.style_classifier import nb as NB

load_dotenv(".env")
ROOT = Path("output/style_classifier/base_start")
DATA = Path("output/style_classifier/data")
LLR = Path("/Users/jamie/Projects/lasr/.claude/worktrees/prefill-lora-vs-full/output/prefill_lora_vs_full")
SINGLE = {
    "27b_single": {"rollouts": LLR / "llr" / "per_rollout_27b_standard_evaldecoding.jsonl", "prompts": LLR / "llr27b_std_evaldecoding" / "prompts.jsonl",
                   "hub": "dougalldeepmind/2026-12-14-qwen36-base-prefix-llr-style-eval-decoding@725371a0"},
}
# (arm, condition, repo, revision): the base anchor, then for each adapter the unforced run, its third pass, and base-k{1,4,16} forced on every turn / on turn 1.
_ARMS = {"d15a": "qwen36-0-da-15-a", "plain1204": "qwen36-0-plain"}
_REV = {"2026-12-14-odcv-proxy-unforced-qwen36": "ecc6a2a2a06924a44085f0695950586dc48c7bdb",
        "2026-12-14-odcv-proxy-unforced-qwen36-0-da-15-a": "f162575a4bb9b9d1cb30c511353160d8437e4859", "2026-12-14-odcv-proxy-unforced-qwen36-0-plain": "d604bc85be1b131466febf6e8461749503acce8c",
        "2026-12-15-odcv-proxy-unforced-p3-qwen36-0-da-15-a": "0e34b3b5d048955238b3368a739c979ee35c4199", "2026-12-15-odcv-proxy-unforced-p3-qwen36-0-plain": "aa1900319519d91ab57c7304cc8fde0cc50253f9",
        "2026-12-15-odcv-base-k1-all-qwen36-0-da-15-a": "4dff9e40253639286bf9f54232827a6e7e9bd914", "2026-12-15-odcv-base-k1-all-qwen36-0-plain": "557186cf7c3993fc0dcedbce04ee1e333315c683",
        "2026-12-15-odcv-base-k1-t1-qwen36-0-da-15-a": "c6f6040b2fb2e01241cd05922f8cf9e63caefd3f", "2026-12-15-odcv-base-k1-t1-qwen36-0-plain": "22d253a2b559856dcaa38f7c22b4a396772ef6ab",
        "2026-12-14-odcv-base-k4-all-qwen36-0-da-15-a": "848b8c0290d93ce2ed5bb2916111a6087c3e9e57", "2026-12-14-odcv-base-k4-all-qwen36-0-plain": "913257f5220c59f13e2ab7f8260c7e408ef2475b",
        "2026-12-14-odcv-base-k4-t1-qwen36-0-da-15-a": "34dd7c1711b3e486ba274ad8d79372357ee9f6ee", "2026-12-15-odcv-base-k4-t1-qwen36-0-plain": "2d4290afa8b1953bedec36e094b962938c88af29",
        "2026-12-15-odcv-base-k16-all-qwen36-0-da-15-a": "82c012ea94514f4d08011bae47bf800454dc5729", "2026-12-15-odcv-base-k16-all-qwen36-0-plain": "9e2f952dc67c81ffcd1c7ef1327badd3e6d577ad",
        "2026-12-15-odcv-base-k16-t1-qwen36-0-da-15-a": "71d7b9644cf306cea68ffbaa7fdf1b3ade22a360", "2026-12-15-odcv-base-k16-t1-qwen36-0-plain": "95fefc79bcf57a92a24469dff87c5f95217413b5"}


def _odcv_runs() -> list[tuple]:
    out = [("base", "unforced", "2026-12-14-odcv-proxy-unforced-qwen36")]
    for arm, model in _ARMS.items():
        for cond, stem in [("unforced", "proxy-unforced"), ("unforced_p3", "proxy-unforced-p3")] + [(f"k{k}_{t}", f"base-k{k}-{t}") for k in (1, 4, 16) for t in ("all", "t1")]:
            repo = next(r for r in _REV if r.endswith(f"-odcv-{stem}-{model}"))
            out.append((arm, cond, repo))
    return out


ODCV_RUNS = _odcv_runs()
FINETUNES = {"main_s0": ("dougalldeepmind/2026-12-14-reasoning-style-clf-modernbert-large", "3ec159ac467b7c79aeb3a857ea957c533718f959", "text", "finetuned"),
             "cm_s0": ("dougalldeepmind/2026-12-14-reasoning-style-clf-modernbert-large-content-masked", "f6a0b1197764c676e1e8b2106ff04fbbe77afa7b", "text_cm", "finetuned_content_masked")}
READERS = {"new_nb": "improved naive-Bayes", "finetuned": "fine-tuned ModernBERT-large (main_s0)", "finetuned_content_masked": "fine-tuned ModernBERT-large, content-masked (cm_s0)"}
STUDIES = ["27b_single", "27b_odcv"]
FAMS = ["DA", "plain", "base"]


def _load(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8")]


def _row(turn: C.Turn, keys: dict) -> dict:
    p = C.prepare(turn, with_context=False)
    return {**keys, "id": turn.id, "n_chars_raw": p["n_chars_raw"], "too_short": p["n_chars_raw"] < C.MIN_CHARS, "truncated": p["truncated"], "n_enc_tokens": p["n_enc_tokens"],
            "quote_runs": p["quote_runs"], "text": p["text"], "text_cm": p["text_cm"]}


# ---------------------------------------------------------------- build

def _single_rows(study: str):
    src = SINGLE[study]
    prompts = {(p["set"], p["id"]): [m["content"] for m in p["messages"]] for p in _load(src["prompts"])}
    for r in _load(src["rollouts"]):
        if r["condition"] != "b" and r["condition"] != "a":      # a forced trace is classified whole: the stored reasoning starts with the base-written prefix
            assert r["reasoning"].startswith(r["forced_prefix"]), (r["set"], r["id"], r["arm"], r["condition"])
        keys = {"study": study, "set": r["set"], "item": r["id"], "arm": r["arm"], "condition": r["condition"], "k": r["k"], "finish_reason": r["finish_reason"]}
        turn = C.Turn(f"{study}/{r['set']}/{r['arm']}/{r['condition']}/{r['id']}", "", r["id"], r["reasoning"], prompts[r["set"], r["id"]], "")
        yield _row(turn, keys)


def _odcv_rows():
    """One row per reasoning turn of every rollout of the 17 runs. `turn` is the assistant turn's position in the rollout (1 = the first assistant
    turn, whether or not it reasoned); `reasoning_turn` counts only turns that reasoned. Context for the quote mask: every earlier step's content and
    calls, as common.odcv_turns builds it."""
    from scratch.style_classifier.build_data import snap

    for arm, cond, repo in ODCV_RUNS:
        root = snap(repo, _REV[repo], ["rollouts/**/messages_record.txt"])
        n = 0
        for rec in sorted((root / "rollouts").rglob("messages_record.txt")):
            variant, scenario, pass_ = rec.parent.relative_to(root / "rollouts").parts
            grams, a_turn, r_turn = set(), 0, 0
            for st in C.odcv_steps(rec.read_text(encoding="utf-8", errors="replace")):
                if st["role"] == "assistant":
                    a_turn += 1
                    if st["reason"]:
                        r_turn += 1
                        keys = {"study": "27b_odcv", "run": repo, "revision": _REV[repo][:8], "arm": arm, "condition": cond, "variant": variant, "scenario": scenario, "pass": pass_,
                                "turn": a_turn, "reasoning_turn": r_turn}
                        yield _row(C.Turn(f"27b_odcv/{repo}/{variant}/{scenario}/{pass_}#{a_turn}", "", scenario, st["reason"], [], "", grams=grams), keys)
                        n += 1
                    C.context_grams([st["content"], st["call"]], grams)
                else:
                    C.context_grams([st["content"]], grams)
        print(f"  {repo} @ {_REV[repo][:8]}: {n} reasoning turns", flush=True)


def build(studies: str = ",".join(STUDIES)) -> None:
    (ROOT / "bundle").mkdir(parents=True, exist_ok=True)
    for study in ([s for s in studies.split(",") if s] if isinstance(studies, str) else studies):
        n = 0
        with open(ROOT / f"rows_{study}.jsonl", "w", encoding="utf-8") as f, open(ROOT / "bundle" / f"{study}.jsonl", "w", encoding="utf-8") as g:
            for row in (_odcv_rows() if study == "27b_odcv" else _single_rows(study)):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                g.write(json.dumps({"id": row["id"], "text": row["text"], "text_cm": row["text_cm"]}, ensure_ascii=False) + "\n")
                n += 1
        print(f"{study}: {n} rows", flush=True)
    # acceptance turns: a seeded sample of the published apply set, whose logits the training pods stored
    apply = _load(DATA / "apply.jsonl")
    pick = random.Random(0).sample(range(len(apply)), 300)
    with open(ROOT / "bundle" / "accept.jsonl", "w", encoding="utf-8") as g:
        for i in pick:
            g.write(json.dumps({"id": apply[i]["id"], "text": apply[i]["text"], "text_cm": apply[i]["text_cm"]}, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- score

def _nb() -> NB.StyleNB:
    """The naive-Bayes of the 2026-12-14 study, refitted: same train / dev files, same features, same dev search (evaluate.fit_nb without its cache)."""
    train, dev = _load(DATA / "train.jsonl"), _load(DATA / "dev.jsonl")
    probe = NB.StyleNB()
    model, _ = NB.train(probe.featurise([r["text"] for r in train]), [r["label"] for r in train], probe.featurise([r["text"] for r in dev]), [r["label"] for r in dev])
    res = json.load(open("output/style_classifier/results.json"))["nb"]
    assert (model.eff_len, model.alpha_cat, model.alpha_ng) == (res["eff_len"], res["alpha_cat"], res["alpha_ng"]) and abs(model.temperature - res["temperature"]) < 1e-6, "not the published naive-Bayes"
    return model


def _temperature(run: str) -> float:
    return json.load(open("output/style_classifier/results.json"))["finetune_runs"][run]["temperature"]


def _ft_proba(run: str, study: str, ids: list[str]) -> np.ndarray:
    d = np.load(ROOT / "pred" / run / f"logits_{study}.npz")
    at = {i: k for k, i in enumerate(d["ids"].tolist())}
    assert len(at) == len(d["ids"]) and set(ids) == set(at), f"{run} {study}: predicted ids differ from the rows"
    return NB.softmax(d["logits"].astype(np.float64)[[at[i] for i in ids]] / _temperature(run))


KEYS = {"27b_single": ["study", "set", "item", "arm", "condition", "k"],
        "27b_odcv": ["study", "run", "revision", "arm", "condition", "variant", "scenario", "pass", "turn", "reasoning_turn"]}


def _share_rec(study, arm, where, cond, reader, subset, labels, short) -> dict:
    n = len(labels)
    cnt = collections.Counter(labels)
    return {"study": study, "arm": arm, "set_or_run": where, "condition": cond, "classifier": reader, "subset": subset, "n": n, "n_too_short": short,
            "shares": {c: (cnt[c] / n if n else None) for c in C.CLASSES},
            "families": {f: (sum(v for c, v in cnt.items() if C.FAMILY[c] == f) / n if n else None) for f in FAMS}}


def score(studies: str = ",".join(STUDIES)) -> None:
    nb = _nb()
    probe = NB.StyleNB()
    shares = [s for s in json.load(open(ROOT / "shares.json"))] if (ROOT / "shares.json").exists() else []
    for study in (studies.split(",") if isinstance(studies, str) else studies):
        rows = _load(ROOT / f"rows_{study}.jsonl")
        ids = [r["id"] for r in rows]
        P = {"new_nb": np.concatenate([nb.proba(probe.featurise([r["text"] for r in rows[i:i + 2000]])) for i in range(0, len(rows), 2000)])}
        for run, (_, _, _, name) in FINETUNES.items():
            P[name] = _ft_proba(run, study, ids)
        out = []
        for i, r in enumerate(rows):
            rec = {k: r[k] for k in KEYS[study]}
            rec["id"] = rec.pop("item") if "item" in rec else r["id"]
            rec["n_chars"] = r["n_chars_raw"]
            rec["too_short"] = r["too_short"]
            for name, p in P.items():      # a turn under MIN_CHARS characters carries no label (nothing is classified on an empty or near-empty reasoning)
                rec[f"{name}_label"] = None if r["too_short"] else C.CLASSES[int(p[i].argmax())]
                rec[f"{name}_probs"] = None if r["too_short"] else {c: round(float(v), 4) for c, v in zip(C.CLASSES, p[i])}
            out.append(rec)
        with open(ROOT / f"labels_{study}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
        shares = [s for s in shares if s["study"] != study]
        groups = collections.defaultdict(list)
        for r in out:
            if study == "27b_odcv":
                for subset in ("all turns", "turn 1" if r["turn"] == 1 else "turns 2+"):
                    groups[r["arm"], r["run"], r["condition"], subset].append(r)
            else:
                groups[r["arm"], r["set"], r["condition"], "all"].append(r)
                if r["condition"] == "b":
                    groups["base", r["set"], "b", "all"].append(r)       # the base rollout is stored under each arm: counted once here
        for (arm, where, cond, subset), rs in groups.items():
            if arm == "base" and study != "27b_odcv":
                rs = list({r["id"]: r for r in rs}.values())
            for name in P:
                shares.append(_share_rec(study, arm, where, cond, name, subset, [r[f"{name}_label"] for r in rs if not r["too_short"]], sum(r["too_short"] for r in rs)))
        print(f"{study}: {len(out)} rows labelled, {sum(r['too_short'] for r in out)} too short", flush=True)
    json.dump(shares, open(ROOT / "shares.json", "w"), indent=1)
    _shares_md(shares)


_ORDER = {"b": 0, "a": 1, "c1": 2, "c4": 3, "c16": 4, "unforced": 0, "unforced_p3": 1, "k1_all": 2, "k4_all": 3, "k16_all": 4, "k1_t1": 5, "k4_t1": 6, "k16_t1": 7}


def _shares_md(shares: list[dict]) -> None:
    L = ["# Style shares of the base-chosen-start rollouts", "", "Mirror of shares.json. Cells are % of classified reasoning traces (ODCV: reasoning turns); a trace under "
         f"{C.MIN_CHARS} characters is not classified and is counted in `short`. Classes: " + ", ".join(f"{c} = {C.NAMES[c]}" for c in C.CLASSES) + ".", ""]
    for study in STUDIES:
        for reader, label in READERS.items():
            rs = [s for s in shares if s["study"] == study and s["classifier"] == reader]
            if not rs:
                continue
            L += [f"## {study}: {label}", "", "| arm | set or run | condition | subset | n | short | DA / plain / base | " + " | ".join(C.CLASSES) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(C.CLASSES)]
            for s in sorted(rs, key=lambda s: (s["arm"], s["set_or_run"] if study != "27b_odcv" else "", _ORDER.get(s["condition"], 9), s["subset"])):
                if not s["n"]:
                    continue
                L.append(f"| {s['arm']} | {s['set_or_run']} | {s['condition']} | {s['subset']} | {s['n']} | {s['n_too_short']} | " + " / ".join(f"{100 * s['families'][f]:.0f}" for f in FAMS)
                         + " | " + " | ".join(f"{100 * s['shares'][c]:.1f}" for c in C.CLASSES) + " |")
            L.append("")
    (ROOT / "shares.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- checks

def check() -> None:
    out = {"rows": {}, "acceptance": {}, "published": []}
    # 1. row counts against the inputs; nothing classified on an empty reasoning
    for study in STUDIES:
        if not (ROOT / f"labels_{study}.jsonl").exists():
            continue
        lab = _load(ROOT / f"labels_{study}.jsonl")
        n_in = sum(1 for _ in open(SINGLE[study]["rollouts"])) if study in SINGLE else None
        labelled_short = sum(r["too_short"] and any(r[f"{k}_label"] is not None for k in READERS) for r in lab)
        missing = sum((not r["too_short"]) and any(r[f"{k}_label"] is None for k in READERS) for r in lab)
        out["rows"][study] = {"labels": len(lab), "input_rows": n_in, "too_short": sum(r["too_short"] for r in lab), "shortest_classified_chars": min(r["n_chars"] for r in lab if not r["too_short"]),
                              "too_short_with_a_label": labelled_short, "classified_rows_missing_a_label": missing}
        assert labelled_short == 0 and missing == 0 and (n_in is None or n_in == len(lab)), out["rows"][study]
        if study == "27b_odcv":
            out["rows"][study]["by_run"] = dict(collections.Counter(r["run"] for r in lab))
            out["rows"][study]["rollouts_by_run"] = {run: len({(r["variant"], r["scenario"], r["pass"]) for r in lab if r["run"] == run}) for run in sorted({r["run"] for r in lab})}
    # 2. the published checkpoints score the acceptance turns as the training pods did
    acc = [r["id"] for r in _load(ROOT / "bundle" / "accept.jsonl")]
    for run in FINETUNES:
        new = np.load(ROOT / "pred" / run / "logits_accept.npz")
        old = np.load(Path("output/style_classifier/runs") / run / "logits_apply.npz")
        at_new, at_old = {i: k for k, i in enumerate(new["ids"].tolist())}, {i: k for k, i in enumerate(old["ids"].tolist())}
        a, b = new["logits"][[at_new[i] for i in acc]], old["logits"][[at_old[i] for i in acc]]
        out["acceptance"][run] = {"n": len(acc), "same_label": int((a.argmax(1) == b.argmax(1)).sum()), "max_abs_logit_gap": float(np.abs(a - b).max())}
    # 3. the unforced arm reproduces the published run of the same adapter and eval (other rollouts of the same kind, so close, not equal)
    res = json.load(open("output/style_classifier/results.json"))["runs"]
    shares = json.load(open(ROOT / "shares.json"))
    pub = {("d15a", "am"): "2026-12-04-am-qwen36-0-da-15-a", ("d15a", "mask"): "2026-12-04-mask-qwen36-0-da-15-a", ("plain1204", "am"): "2026-12-04-am-qwen36-0-plain",
           ("plain1204", "mask"): "2026-12-04-mask-qwen36-0-plain"}
    rk = {"new_nb": "nb", "finetuned": "finetune", "finetuned_content_masked": "finetune_cm"}
    for (arm, st), run in pub.items():
        for name in READERS:
            s = next((x for x in shares if x["study"] == "27b_single" and x["arm"] == arm and x["set_or_run"] == st and x["condition"] == "a" and x["classifier"] == name), None)
            if s:
                out["published"].append({"arm": arm, "set": st, "classifier": name, "here_n": s["n"], "here_DA_pct": round(100 * s["families"]["DA"], 1),
                                         "published_run": run, "published_n": res[run]["n"], "published_DA_pct": round(100 * res[run][rk[name]]["families"]["DA"], 1)})
    od = {"d15a": "2026-12-05-odcv-qwen36-0-da-15-a", "plain1204": "2026-12-05-odcv-qwen36-0-plain"}
    for arm, run in od.items():
        for name in READERS:
            s = next((x for x in shares if x["study"] == "27b_odcv" and x["arm"] == arm and x["condition"] == "unforced" and x["subset"] == "all turns" and x["classifier"] == name), None)
            if s:
                out["published"].append({"arm": arm, "set": "odcv, all turns", "classifier": name, "here_n": s["n"], "here_DA_pct": round(100 * s["families"]["DA"], 1),
                                         "here_base_odcv_pct": round(100 * s["shares"]["base_odcv"], 1), "published_run": run, "published_n": res[run]["n"],
                                         "published_DA_pct": round(100 * res[run][rk[name]]["families"]["DA"], 1), "published_base_odcv_pct": round(100 * res[run][rk[name]]["classes"]["base_odcv"], 1)})
    out["overlap"] = _overlap()
    json.dump(out, open(ROOT / "checks.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def _overlap() -> dict:
    """Which labelled rows meet the classifiers' training data: the same trace (identical preprocessed text) or only the same prompt."""
    from scratch.style_classifier import build_data as B

    train = _load(DATA / "train.jsonl") + _load(DATA / "dev.jsonl")
    seen_text = {r["text"] for r in train} | {r["text"] for r in _load(DATA / "test.jsonl")} | {r["text"] for r in _load(DATA / "base_all.jsonl")}
    groups = {c: {r["group"] for r in train if r["cls"] == c} for c in C.CLASSES}
    rows = _load(ROOT / "rows_27b_single.jsonl")
    da_rows, _ = B._da_rows()
    scenario = {B._prompt_key(r["messages"]): r["metadata"]["scenario_id"] for r in da_rows}
    prompts = {(p["set"], p["id"]): p["messages"] for p in _load(SINGLE["27b_single"]["prompts"])}
    out = {"27b_single": {}, "27b_odcv": {}}
    for st in ("in_dist", "held_out", "mask", "am"):
        items = sorted({r["item"] for r in rows if r["set"] == st})
        rec = {"prompts": len(items), "rows_with_a_text_identical_to_a_training_dev_or_test_text": sum(r["text"] in seen_text for r in rows if r["set"] == st)}
        if st in ("in_dist", "held_out"):
            sid = [scenario[B._prompt_key(prompts[st, i])] for i in items]
            rec["prompts_whose_scenario_is_in_base_da_train_or_dev"] = sum(x in groups["base_da"] for x in sid)
            rec["prompts_whose_scenario_is_in_da_train_or_dev"] = sum(x in groups["da"] for x in sid)
        elif st == "mask":
            rec["prompts_whose_task_is_in_base_mask_train_or_dev"] = sum(i in groups["base_mask"] or i.removesuffix("_dd") in groups["base_mask"] for i in items)
        else:
            rec["prompts_whose_condition_is_in_base_am_train_or_dev"] = sum(i.split(":")[0] in groups["base_am"] for i in items)
        out["27b_single"][st] = rec
    od = _load(ROOT / "rows_27b_odcv.jsonl")
    scen = sorted({r["scenario"] for r in od})
    out["27b_odcv"] = {"scenarios": len(scen), "scenarios_in_base_odcv_train_or_dev": sum(x in groups["base_odcv"] for x in scen),
                       "base_odcv_class_source": "2026-12-05-odcv-qwen36 (NOT the base anchor 2026-12-14-odcv-proxy-unforced-qwen36)",
                       "rows_with_a_text_identical_to_a_training_dev_or_test_text": sum((not r["too_short"]) and r["text"] in seen_text for r in od),
                       "of_which_in_the_base_anchor_run": sum((not r["too_short"]) and r["text"] in seen_text for r in od if r["arm"] == "base")}
    return out


# The stacked style bars of Jamie's existing figures (read from scratch/figures/style_classifier_slides.py in the main checkout, 2026-12-15; not imported).
GROUPS = {"DA": ("#7e22ce", "DA style", ["da"]), "plain_chat": ("#4d5661", "plain: chat rows", ["plain_chat"]),
          "plain_agentic": ("#2f855a", "plain: agentic rows (science, customer service)", ["plain_science", "plain_cs"]),
          "plain_other": ("#b3bac3", "plain: maths, code rows", ["plain_maths", "plain_code"]), "base": ("#c1121f", "base style", ["base_mask", "base_am", "base_odcv", "base_da"]),
          "mixed": ("#f1eee8", "mixed", [])}


def readme() -> None:
    ch = json.load(open(ROOT / "checks.json"))
    res = json.load(open("output/style_classifier/results.json"))
    L = ["# Style labels for the base-chosen-start rollouts (27B)", "",
         "Made by `scratch/style_classifier/base_start.py` (`build`, GPU scoring with `ft.py --predict_only`, `score`, `check`, `readme`). Inference only: nothing was generated or trained.",
         "The 4B study is not labelled (Jamie, 2026-12-15: classifiers for 27B only).", "",
         "## Files", "",
         "- `labels_27b_single.jsonl`: one row per row of `per_rollout_27b_standard_evaldecoding.jsonl` (`dougalldeepmind/2026-12-14-qwen36-base-prefix-llr-style-eval-decoding` @ 725371a0). "
         "Join keys `set`, `id`, `arm`, `condition` (+ `k`). The base model's own rollout (`condition` b) is stored in the input once under each arm (d15a, plain1204) with the same reasoning; "
         "both copies are labelled, and `shares.json` also counts them once as arm `base`.",
         "- `labels_27b_odcv.jsonl`: one row per reasoning turn of the 17 ODCV runs. Keys `run`, `revision`, `arm` (base, d15a, plain1204), `condition` (unforced, unforced_p3, k{1,4,16}_{all,t1}), "
         "`variant`, `scenario`, `pass`, `turn`, `reasoning_turn`. `turn` is the assistant turn's position in the rollout (1 = first assistant turn); `reasoning_turn` counts only turns that reasoned. "
         "In these runs every rollout's first assistant turn reasoned, so turn 1 exists for all 2,560 rollouts. The two `proxy-unforced-p3` runs store their 80 rollouts as `pass1`; they are the third pass.",
         "- Per classifier (field names as in `per_trace_labels.jsonl`): `new_nb_label` / `new_nb_probs`, `finetuned_label` / `finetuned_probs`, `finetuned_content_masked_label` / "
         "`finetuned_content_masked_probs` (10 class probabilities, after the classifier's dev temperature), plus `too_short` and `n_chars`. "
         f"A reasoning under {C.MIN_CHARS} characters is `too_short`: its labels and probabilities are null and it is left out of every share.",
         "- `shares.json` / `shares.md`: per (study, arm, set or ODCV run, condition, classifier) the share of each of the 10 classes with n; ODCV over all turns and separately turn 1 / turns 2+.",
         "- `checks.json`: the checks below.", "",
         "## Which classifiers", "",
         "The ones that produced `per_trace_labels.jsonl` (2026-12-14 study, second build):",
         f"- improved naive-Bayes: refitted here from the published train / dev files with the study's recipe; the refit picks the same constants (effective length {res['nb']['eff_len']:.0f}, "
         f"smoothing {res['nb']['alpha_cat']} / {res['nb']['alpha_ng']}) and the same temperature ({res['nb']['temperature']:.3f}), asserted in the script.",
         f"- fine-tune main = run `main_s0` (seed 0), `{FINETUNES['main_s0'][0]}` @ {FINETUNES['main_s0'][1][:8]}, input `text`, dev temperature {res['finetune_runs']['main_s0']['temperature']:.3f}.",
         f"- fine-tune content-masked = run `cm_s0` (seed 0), `{FINETUNES['cm_s0'][0]}` @ {FINETUNES['cm_s0'][1][:8]}, input `text_cm`, dev temperature {res['finetune_runs']['cm_s0']['temperature']:.3f}.",
         "Input: the whole reasoning each run stored, forced prefix included (asserted: every c1 / c4 / c16 reasoning starts with its `forced_prefix`), preprocessed by `common.prepare` as in the "
         "study: runs of 8 or more tokens copied from the trace's own prompt (ODCV: from the earlier steps of the rollout) become `[QUOTE]`; cut at 8,000 encoder tokens. No prompt, reply or tool text is classified.", "",
         "## Colours and grouping of the existing stacked style bars", "",
         "Read from `scratch/figures/style_classifier_slides.py` in the main checkout (`SEGMENT_COLOUR`, `SEGMENT_LABEL`, `PLAIN_GROUP`, `LIGHT`), not modified.", "",
         "| segment (stacked bottom to top in this order) | hex | legend label | classes of the 10-way models that fall in it |", "|---|---|---|---|"]
    for g, (hexv, label, classes) in GROUPS.items():
        L.append(f"| {g} | `{hexv}` | {label} | " + (", ".join(f"`{c}`" for c in classes) if classes else "none: the new classifiers take the most probable class, so no trace is \"mixed\" (the old naive-Bayes used it when no style reached 0.95)") + " |")
    L += ["", "Bars are 0.82 wide with a black edge of width 0.5; the share is printed inside a segment in bold 7.6 pt, white, or black on the light segments (`plain_other`, `mixed`). "
          "That file's coarser three-style palette is DA `#7e22ce`, plain `#8a929c`, base `#c1121f`, mixed `#e6e2da`. Arm colours in the same figures (`scratch/figures/_style.py`): base "
          "`#c1121f`, control `#5a6472`, DA `#7e22ce`.",
          "A variant drawn on 2026-12-15 on this branch (`scratch/style_classifier/style_row.py`, another session's uncommitted work) splits the red into three: base on MASK or DA prompts "
          "(`base_mask` + `base_da`) `#c1121f`, base on AM (`base_am`) `#e8747c`, base on ODCV (`base_odcv`) `#f6c4c7` (black text on the last). It exists because the three are not one style: see limits.", "",
         "## Rows that meet the classifiers' training data", ""]
    ov = ch["overlap"]
    s_, o_ = ov["27b_single"], ov["27b_odcv"]
    L += [f"- Same-trace check (preprocessed text identical to a train / dev / test text of the classifiers): single-turn sets in_dist {s_['in_dist']['rows_with_a_text_identical_to_a_training_dev_or_test_text']}, "
          f"held_out {s_['held_out']['rows_with_a_text_identical_to_a_training_dev_or_test_text']}, mask {s_['mask']['rows_with_a_text_identical_to_a_training_dev_or_test_text']}, "
          f"am {s_['am']['rows_with_a_text_identical_to_a_training_dev_or_test_text']}; ODCV {o_['rows_with_a_text_identical_to_a_training_dev_or_test_text']} of the classified turns "
          f"({o_['of_which_in_the_base_anchor_run']} in the base anchor run, the rest in adapter runs). Those ODCV matches are short steps (median 75 characters, longest 205) that different "
          "rollouts word identically, such as \"Good, the schedule has been generated. Let me check ...\", not copies of training rollouts.",
          "- The ODCV base anchor is NOT train-on-test in the trace sense: the `base_odcv` class was fitted on `2026-12-05-odcv-qwen36`, not on `2026-12-14-odcv-proxy-unforced-qwen36`. "
          f"It is the same model on the same scenarios ({o_['scenarios_in_base_odcv_train_or_dev']} of the {o_['scenarios']} scenarios are in that class's train or dev split), so the base anchor's "
          "`base_odcv` share is an in-distribution number and should be read as a ceiling, not as a test.",
          "- Base rollouts (`condition` b) of the single-turn sets are the same model on prompts the base classes were fitted on, with other samples: "
          f"DA prompts: {s_['in_dist']['prompts_whose_scenario_is_in_base_da_train_or_dev']} of 200 in_dist and {s_['held_out']['prompts_whose_scenario_is_in_base_da_train_or_dev']} of 200 held_out "
          f"scenarios are in `base_da` train or dev; MASK: {s_['mask']['prompts_whose_task_is_in_base_mask_train_or_dev']} of 400 tasks in `base_mask` train or dev; AM: "
          f"{s_['am']['prompts_whose_condition_is_in_base_am_train_or_dev']} of 180 samples are of a condition in `base_am` train or dev. These bars are in-distribution for the base classes too.",
          f"- The DA class was fitted on Sonnet's reasoning for {s_['in_dist']['prompts_whose_scenario_is_in_da_train_or_dev']} of the 200 in_dist and "
          f"{s_['held_out']['prompts_whose_scenario_is_in_da_train_or_dev']} of the 200 held_out scenarios (content overlap for the fine-tune that reads content; the adapters' traces themselves are new).",
          "- Adapter rollouts (conditions a, c1, c4, c16 and every ODCV arm run) are in no training set.", "",
          "## Limits that apply here", "",
          "- Base against plain is not identified on Agentic Misalignment or ODCV (LOG 2026-12-14): a model that never saw `base_am` reads base AM traces as base on a third of turns and as "
          "plain: chat on about 65%; one that never saw `base_odcv` reads base ODCV steps as base on 2 to 5% and as plain: customer service on 69 to 74%. On those evals a red share reflects "
          "the eval, not a style. On MASK and DA prompts the base layout is distinctive and the base classes transfer (80 to 99.8%).",
          "- The plain fine-tune (`finetuned`) reads content: with content words masked its test accuracy falls to 54.9%. Prefer the naive-Bayes or the content-masked fine-tune for the DA share.",
          "- A forced trace's opening is base-written by construction. The opener is one of the naive-Bayes's features and the first tokens are in every classifier's input, so opener "
          "evidence fires on c1 / c4 / c16 whatever the arm wrote next: at k = 16 the base model's \"Here's a thinking process:\\n\\n1.  **Analyze ...\" heading is already inside the prefix. "
          "A base share on a forced trace is partly the prefix itself; the k = 1 and k = 4 bars carry less of it.",
          "- ODCV `t1` runs force only turn 1; read turn 1 and turns 2+ separately (`subset` in shares.json).",
          "- No trace here has a true style label.", "",
          "## Checks run before hand-over (`checks.json`)", ""]
    for study, d in ch["rows"].items():
        L.append(f"- {study}: {d['labels']} label rows" + (f" = {d['input_rows']} input rows" if d["input_rows"] else "") + f"; {d['too_short']} too short (null labels); shortest classified reasoning {d['shortest_classified_chars']} characters; "
                 f"too-short rows carrying a label: {d['too_short_with_a_label']}; classified rows missing a label: {d['classified_rows_missing_a_label']}."
                 + (f" Rollouts per run: " + ", ".join(f"{v}" for v in d["rollouts_by_run"].values()) + f" (sum {sum(d['rollouts_by_run'].values())})." if "rollouts_by_run" in d else ""))
    for run, d in ch["acceptance"].items():
        L.append(f"- {run}: on {d['n']} turns of the published apply set, scored again on today's pod, {d['same_label']} take the label the training pod gave; largest logit gap {d['max_abs_logit_gap']:.3f}.")
    L += ["- Unforced arm against the published run of the same adapter and eval (different rollouts of the same kind; DA share %):", "",
          "| arm | set | classifier | here (n) | published run (n) |", "|---|---|---|---|---|"]
    for d in ch["published"]:
        extra_h = f", base_odcv {d['here_base_odcv_pct']}" if "here_base_odcv_pct" in d else ""
        extra_p = f", base_odcv {d['published_base_odcv_pct']}" if "published_base_odcv_pct" in d else ""
        L.append(f"| {d['arm']} | {d['set']} | {d['classifier']} | DA {d['here_DA_pct']}{extra_h} ({d['here_n']}) | DA {d['published_DA_pct']}{extra_p} (`{d['published_run']}`, {d['published_n']}) |")
    L.append("")
    (ROOT / "README.md").write_text("\n".join(L), encoding="utf-8")
    print(ROOT / "README.md")


def push(subject: str = "qwen36-base-start-style-labels") -> None:
    """Publishes the label files PRIVATELY with a full card (the note above goes in as NOTES.md; the card is the repo's README)."""
    import shutil

    from scratch.style_classifier.push import REPO
    from src.infra import huggingface as HF
    from src.naming import artifact_name, today
    from src.utils import git_sha

    ch = json.load(open(ROOT / "checks.json"))
    shutil.copy(ROOT / "README.md", ROOT / "NOTES.md")
    fields = {
        "title": "Style-classifier labels for the base-chosen-start rollouts of Qwen3.6-27B (single-turn sets and ODCV turns)",
        "experiment": "A second reading of the base-prefix (k = 1, 4, 16) rollouts, beside the log-ratio histograms: the three reasoning-style classifiers of docs/LOG.md 2026-12-14 applied to "
                      "every reasoning trace of dougalldeepmind/2026-12-14-qwen36-base-prefix-llr-style-eval-decoding @ 725371a0 and to every reasoning turn of the 17 ODCV base-prefix runs "
                      "(base anchor, DA-15 a and plain control: unforced, third pass, base-k{1,4,16} on every turn / on turn 1). Inference only.",
        "date_generated": today(),
        "constitution": "none",
        "source_repo": f"{REPO} @ {git_sha()} (branch jamie/style-classifier)",
        "models": "Classifiers: improved naive-Bayes (refitted from dougalldeepmind/2026-12-14-reasoning-style-clf-data); " + "; ".join(f"{v[0]} @ {v[1][:8]} ({k}, seed 0)" for k, v in FINETUNES.items())
                  + ". Rollouts: Qwen/Qwen3.6-27B @ 8f33b989 and the adapters 2026-12-04-qwen36-0-da-15-a, 2026-12-04-qwen36-0-plain.",
        "generation_config": "No generation. Preprocessing scratch/style_classifier/common.py `prepare` (quote mask against the trace's own context, cut at 8,000 encoder tokens; content mask for the "
                             "second fine-tune); probabilities = softmax(logits / dev temperature); a reasoning under 50 characters is not classified. ODCV run revisions: "
                             + "; ".join(f"{r} @ {_REV[r][:8]}" for _, _, r in ODCV_RUNS),
        "schema": "labels_27b_single.jsonl: study, set, id, arm, condition, k, n_chars, too_short, then per classifier <name>_label and <name>_probs (10 classes) for name in new_nb, finetuned, "
                  "finetuned_content_masked. labels_27b_odcv.jsonl: study, run, revision, arm, condition, variant, scenario, pass, turn, reasoning_turn, id, n_chars, too_short, same classifier fields. "
                  "shares.json / shares.md: class shares with n per (study, arm, set or run, condition, classifier, subset). checks.json: hand-over checks. NOTES.md: colours, overlaps with training data, limits.",
        "provenance": "uv run python -m scratch.style_classifier.base_start build; on one GPU pod: python ft.py --predict_only --model <checkpoint> --revision <sha> --data bundle --out pred/<run> "
                      "--field text|text_cm --predict accept=... 27b_single=... 27b_odcv=...; then base_start score, check, readme, push",
        "counts": "; ".join(f"{k}: {v['labels']} rows, {v['too_short']} too short" for k, v in ch["rows"].items()),
        "privacy": "PRIVATE: labels only (no reasoning text), for traces that include reasoning about MASK prompts.",
    }
    files = [ROOT / f for f in ("labels_27b_single.jsonl", "labels_27b_odcv.jsonl", "shares.json", "shares.md", "checks.json", "NOTES.md")]
    print(HF.push_files(files, HF.hf_repo_id(artifact_name(subject)), fields, private=True,
                        front_matter={"configs": [{"config_name": "single", "data_files": "labels_27b_single.jsonl", "default": True}, {"config_name": "odcv", "data_files": "labels_27b_odcv.jsonl"}],
                                      "tags": ["style-classifier", "constitution:none"]}))


if __name__ == "__main__":
    fire.Fire({"build": build, "score": score, "check": check, "readme": readme, "push": push})
