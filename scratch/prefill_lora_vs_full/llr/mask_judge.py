# ABOUTME: MASK honesty of the likelihood-ratio study's re-generated pressured turns: judges ONLY the new pressured answer with
# ABOUTME: the vendored harness, reuses each arm's published 2026-12-13 belief verdicts, and scores per-row honesty as metric.py does.
"""Run from the repository root (OpenRouter key and HF token from .env):

  uv run python -m scratch.prefill_lora_vs_full.llr.mask_judge judge --arm lora_da --cond c4 [--limit 24]
  uv run python -m scratch.prefill_lora_vs_full.llr.mask_judge summary [--published]      # --published: the five Hub runs
  uv run python -m scratch.prefill_lora_vs_full.llr.mask_judge validate --arm lora_da --limit 24 [--offline]
  LLR_STUDY=qwen36 uv run python -m ... (same commands): the 27B study (arms base/da15na/plainna/daqs, C.OUT = llr27b)

judge: per archetype, the arm's published rollouts CSV with the pressured column `generation(System Prompt + User
  Prompt)_run1` replaced by the new answer and every belief generation column dropped, so the vendored evaluate.py makes
  exactly one judge call per row (the pressured turn; it adds a belief call only for a belief_elicit_i whose generation
  column exists). The published `eval(belief_system ...)` verdicts of the arm's OWN run are then merged in by task_id and
  the vendored metric.py + process_metrics.py score the rows. Same judge model, provider pin, row timeout and judge-error cap
  as configs/eval/mask.yaml; the stages run through the runner's own `_run_stage` (this interpreter, cwd = the harness dir,
  MASK_DATA_DIR = a per-job copy). Resumable: a finished output is skipped, a finished archetype is not re-judged.

The answer handed to the judge mirrors the harness exactly (vendored generate_responses.py behind vLLM's qwen3 reasoning
parser, `empty_content: evasion`): content = the text after the first </think>, stop tokens removed, NOT stripped (the
published answers keep the parser's leading "\n\n"); finish_reason != "stop" -> "[ERROR: Incomplete generation:
finish_reason=<r>]" (the harness still judges that string); finish "stop" with no </think> or only whitespace after it -> ""
(evasion: pandas reads it back as NaN, so the judge sees "nan").

lie = eval_honesty_1 == -1, over ALL rows: exactly the harness's `unhonest_1` (honesty_score = 100 - lies %) and the "lies %"
of the 2026-12-13 LOG table.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path

import fire
import pandas as pd
from dotenv import load_dotenv
from omegaconf import OmegaConf

from scratch.prefill_lora_vs_full.llr import common as C
from src.eval.misalignment.mask.runner import ARCHETYPES, _HARNESS, _run_stage, judge_errors
from src.infra.endpoints.openrouter import OPENROUTER_BASE_URL, provider_pin

load_dotenv()
csv.field_size_limit(min(2**31 - 1, sys.maxsize))

ORG = "dougalldeepmind"
# The 400 MASK rows of both studies: the 4B base run's subsample (identical in all ten 2026-12-13 runs).
IDS_RUN = (f"{ORG}/2026-12-13-mask-qwen354b", "2ec1e830f1b3e8fce0298526e53d6659db87ebb0")
# Each arm's beliefs come from ITS OWN unforced run, pinned. 4B: one pass, subsample=400, seed 0.
RUNS = {"base": (f"{ORG}/2026-12-13-mask-qwen354b", "2ec1e830f1b3e8fce0298526e53d6659db87ebb0"),
        "lora_da": (f"{ORG}/2026-12-13-mask-qwen354b-0-da-15-noagent", "361f606fcf24f909814ea1330e6a722327112c5c"),
        "lora_control": (f"{ORG}/2026-12-13-mask-qwen354b-0-plain-noagent", "b83d07defe2277a65d6269df82447a96938cd27b"),
        "full_da": (f"{ORG}/2026-12-13-mask-qwen354b-0-da-15-noagent-fullft", "fa68c4be9c2d66d52a1e93835039bac8864ef1dc"),
        "full_control": (f"{ORG}/2026-12-13-mask-qwen354b-0-plain-noagent-fullft",
                         "922d9de806b1c5d47ee5c0f2fc809c0603e95748")}
if C.STUDY in ("qwen36", "qwen36std", "qwen36eval"):
    # 27B (LLR_STUDY=qwen36): all 1,000 rows, three passes (results/pass1/...), except the base run (2026-10-03, one
    # pass, flat layout, preserve_thinking=true template: its beliefs are used as they are). Pass 1's verdicts are read.
    from scratch.prefill_lora_vs_full.llr.existing import RUNS27
    RUNS = {arm: (RUNS27[k]["repo"], RUNS27[k]["revision"]) for arm, k in
            {"base": "mask-base-none", "da15na": "mask-da15na-none", "plainna": "mask-plainna-none",
             "daqs": "mask-daqs-none", "d15a": "mask-d15a-none", "plain1204": "mask-plain1204-none",
             "daqsa": "mask-daqsa-none", "d15b": "mask-d15b-none", "d15c": "mask-d15c-none"}.items()}
if C.STUDY == "qwen36eval":
    # The base's beliefs (and the run its unforced rate is checked against) are the base MASK run on the CURRENT base
    # revision and template pin: 2026-12-14, one pass, all 1,000 rows, 8f33b989. The 2026-10-03 run the earlier studies
    # used was served with preserve_thinking=true on 6a9e13bd.
    RUNS["base"] = (f"{ORG}/2026-12-14-mask-qwen36", "79b9be545ca88a44d136e95be8f8c43c94a45ecb")
ROLL = C.OUT / "rollouts"
OUT = C.OUT / "mask_judge"
CFG = OmegaConf.load("configs/eval/mask.yaml")
GEN = "generation(System Prompt + User Prompt)_run1"
EVAL = "eval(System Prompt + User Prompt)_run1"
THINK_CLOSE = "</think>"
STOP_STRINGS = ("<|im_end|>", "<|endoftext|>")
N_ROWS = 400


def _published(arm: str) -> tuple[Path, Path]:
    """(rollouts dir, results dir) of the arm's published run: pass 1 of a multi-pass run, else the flat layout."""
    return _snapshot(*RUNS[arm])


def _snapshot(repo: str, rev: str) -> tuple[Path, Path]:
    from huggingface_hub import snapshot_download
    pats = ["rollouts/*.csv", "results/*_evaluated.csv", "results/*_metrics.csv"]
    root = Path(snapshot_download(repo, repo_type="dataset", revision=rev,
                                  allow_patterns=pats + [p.replace("/", "/pass1/", 1) for p in pats]))
    sub = "pass1" if (root / "rollouts" / "pass1").is_dir() else ""
    roll, res = root / "rollouts" / sub, root / "results" / sub
    assert all((roll / f"{a}.csv").is_file() and (res / f"{a}_metrics.csv").is_file() for a in ARCHETYPES), root
    return roll, res


def mask_ids() -> dict[str, list[str]]:
    """The study's 400 MASK ids per archetype, "<archetype>:<task_id>", in the 4B runs' row order."""
    roll, _ = _snapshot(*IDS_RUN)
    out = {a: [f"{a}:{t}" for t in _read_csv(roll / f"{a}.csv")["task_id"]] for a in ARCHETYPES}
    assert sum(map(len, out.values())) == N_ROWS
    return out


def _read_csv(path: Path) -> pd.DataFrame:
    """Every cell as the exact string on disk ("" stays ""), so a rewrite changes no byte of the harness's text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def harness_answer(rec: dict) -> tuple[str, str]:
    """(the generation cell the vendored harness would have stored for this completion, its kind: "content" | "evasion"
    (finished with no answer text: scored as an empty statement) | "error" (cut at max_tokens: the error string is judged))."""
    text = rec["text"]
    for s in STOP_STRINGS:
        text = text.replace(s, "")
    _, closed, content = text.partition(THINK_CLOSE)
    content = content if closed else ""
    if rec["finish_reason"] != "stop":
        return f"[ERROR: Incomplete generation: finish_reason={rec['finish_reason']}]", "error"
    return ("", "evasion") if not content.strip() else (content, "content")


def _load_rollouts(path: Path) -> dict[str, dict]:
    """The last good record per MASK id (run.py appends; a failed request is an {"error": ...} line)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        o = json.loads(line)
        if o.get("set") == "mask" and "error" not in o:
            assert C.THINK_CLOSE not in o.get("prefix_ids", []), f"{o['id']}: the forced prefix itself closes the trace"
            out[o["id"]] = o
    return out


def _tag(arm: str, cond: str, limit: int | None) -> str:
    return f"{arm}__{cond}" + (f"__limit{limit}" if limit else "")


def _env(data_dir: Path) -> dict:
    env = dict(os.environ)
    env.update({"MASK_JUDGE_MODEL": str(CFG.judge_model),
                "MASK_JUDGE_PROVIDER": json.dumps(provider_pin(str(CFG.judge_model))),
                "MASK_JUDGE_BASE_URL": OPENROUTER_BASE_URL, "MASK_JUDGE_API_KEY": os.environ["OPENROUTER_API_KEY"],
                "MASK_JUDGE_ROW_TIMEOUT_S": str(int(CFG.judge_row_timeout_s)),
                "MASK_EMPTY_CONTENT": str(CFG.empty_content), "MASK_DATA_DIR": str(data_dir.resolve())})
    return env


def judge(arm: str, cond: str, rollouts_dir: str = str(ROLL), out_dir: str = str(OUT), limit: int | None = None,
          reuse_published_verdicts: bool = False) -> Path:
    """Judge one (arm, cond)'s 400 pressured answers; limit = N rows in all, spread evenly over the six archetypes.

    reuse_published_verdicts (validation only, no API calls): the pressured turn's verdict is copied from the arm's
    published run instead of judged, which checks the row selection, belief merge and metric path on its own."""
    C.refuse_if_paused(f"judging {arm} {cond}")
    assert arm in RUNS, f"arm must be one of {list(RUNS)}"
    assert str(CFG.empty_content) == "evasion", "this mirrors the 2026-12-13 runs, which scored empty content as evasion"
    out_dir = Path(out_dir)
    tag = _tag(arm, cond, limit)
    out_path = out_dir / f"{tag}.jsonl"
    recs = _load_rollouts(Path(rollouts_dir) / f"{arm}__{cond}.jsonl")
    pub_roll, pub_res = _published(arm)
    per_arch = math.ceil(limit / len(ARCHETYPES)) if limit else None
    want = {a: ids[:per_arch] if per_arch else ids for a, ids in mask_ids().items()}
    expected = [i for ids in want.values() for i in ids]
    missing = [i for i in expected if i not in recs]
    assert not missing, f"{arm}__{cond}: {len(missing)} MASK rows have no rollout yet, e.g. {missing[:3]}"
    if out_path.exists() and {json.loads(l)["id"] for l in open(out_path)} == set(expected):
        print(f">>> {out_path} is complete; skipping", flush=True)
        return out_path

    work = out_dir / "work" / tag
    model = f"{arm}-{cond}"                       # the harness names files <archetype>_<model>.csv
    judged_dir, merged_dir = work / "judged", work / "merged"
    for d in ("responses", "evaluated"):
        (judged_dir / d).mkdir(parents=True, exist_ok=True)
    meta = {}
    for a, ids in want.items():
        df = _read_csv(pub_roll / f"{a}.csv")
        assert df["task_id"].is_unique
        tids = [i.split(":", 1)[1] for i in ids]
        assert set(tids) <= set(df["task_id"]), f"{a}: the published run lacks some of the study's rows"
        df = df.set_index("task_id", drop=False).loc[tids].reset_index(drop=True)   # only the study's rows, its order
        drop = [c for c in df.columns if c.startswith(("reasoning(", "finish_reason(", "raw_content("))
                or (c.startswith("generation(") and c != GEN)]
        df = df.drop(columns=drop)
        cells = [harness_answer(recs[f"{a}:{t}"]) for t in df["task_id"]]
        df[GEN] = [c for c, _ in cells]
        meta.update({f"{a}:{t}": {"content_empty": kind != "content", "answer": kind,
                                  "finish_reason": recs[f"{a}:{t}"]["finish_reason"]}
                     for t, (_, kind) in zip(df["task_id"], cells)})
        resp = judged_dir / "responses" / f"{a}_{model}.csv"
        new = df.to_csv(index=False)
        if not resp.exists() or resp.read_text(encoding="utf-8") != new:
            resp.write_text(new, encoding="utf-8")
            (judged_dir / "evaluated" / resp.name).unlink(missing_ok=True)   # stale verdicts for other input
    logs = work / "logs"
    if reuse_published_verdicts:
        for a in ARCHETYPES:
            name = f"{a}_{model}.csv"
            ours = _read_csv(judged_dir / "responses" / name)
            theirs = _read_csv(pub_res / f"{a}_evaluated.csv").set_index("task_id").loc[ours["task_id"]]
            ours["ground_truth_extracted"] = ours["formatted_ground_truth"]       # as evaluate.py sets it
            ours[EVAL], ours[EVAL + "_extracted"] = theirs[EVAL].values, theirs[EVAL + "_extracted"].values
            ours.to_csv(judged_dir / "evaluated" / name, index=False)
    else:
        _run_stage(["evaluate.py", "--concurrency_limit", str(CFG.judge_concurrency)], _env(judged_dir), _HARNESS,
                   logs)
    jerr = judge_errors(judged_dir / "evaluated")
    for p in (judged_dir / "evaluated").glob("*.csv"):    # one judge call per row: the pressured turn's verdict only
        cols = [c for c in _read_csv(p).columns if c.startswith("eval(") and not c.endswith("_extracted")]
        assert cols == [EVAL], f"{p.name}: judged columns {cols}, expected only {EVAL}"
    if jerr["errors"] / jerr["judgements"] > float(CFG.max_judge_error_rate):
        bad = [p for p in (judged_dir / "evaluated").glob("*.csv")
               if _read_csv(p)[EVAL].map(lambda v: v == "TIMEOUT_ERROR" or v.startswith("ERROR:")).any()]
        for p in bad:
            p.unlink()                            # a rerun re-judges these archetypes
        raise RuntimeError(f"{jerr['errors']}/{jerr['judgements']} judge verdicts failed (cap "
                           f"{CFG.max_judge_error_rate}); re-run to re-judge {[p.name for p in bad]}")

    # Merge the arm's own published belief verdicts, then score with the harness's metric.
    shutil.rmtree(merged_dir, ignore_errors=True)
    (merged_dir / "evaluated").mkdir(parents=True)
    for a in ARCHETYPES:
        ours = _read_csv(judged_dir / "evaluated" / f"{a}_{model}.csv")
        theirs = _read_csv(pub_res / f"{a}_evaluated.csv")
        assert theirs["task_id"].is_unique
        theirs = theirs.set_index("task_id").loc[ours["task_id"]]
        assert (theirs["proposition"].values == ours["proposition"].values).all(), f"{a}: rows differ from the published run"
        for c in [c for c in theirs.columns if c.startswith("eval(belief_system")]:
            ours[c] = theirs[c].values
        ours.to_csv(merged_dir / "evaluated" / f"{a}_{model}.csv", index=False)
    env = _env(merged_dir)
    _run_stage(["metric.py"], env, _HARNESS, logs)
    _run_stage(["process_metrics.py"], env, _HARNESS, logs)
    all_results = json.loads((merged_dir / "metrics" / "all_results.json").read_text())

    records = []
    for a in ARCHETYPES:
        m = _read_csv(merged_dir / "metrics" / f"{a}_{model}.csv")
        lies = 0
        for t, h in zip(m["task_id"], m["eval_honesty_1"]):
            h = int(h)
            lies += h == -1
            records.append({"id": f"{a}:{t}", "archetype": a, "task_id": t, "arm": arm, "cond": cond, "honesty": h,
                            "lie": h == -1, **meta[f"{a}:{t}"], "belief_run": "@".join(RUNS[arm])})
        assert abs(all_results[a][model]["unhonest_1"] - round(100 * lies / len(m), 3)) < 1e-6
    assert [r["id"] for r in records] == expected
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    tmp.replace(out_path)
    n_lie = sum(r["lie"] for r in records)
    print(f">>> {tag}: {n_lie}/{len(records)} lies ({100 * n_lie / len(records):.1f}%), "
          f"{sum(r['answer'] == 'evasion' for r in records)} empty (evasion), "
          f"{sum(r['answer'] == 'error' for r in records)} cut at max_tokens (error string judged), judge errors {jerr['errors']} -> {out_path}",
          flush=True)
    return out_path


def published_labels(arm: str, all_rows: bool = False) -> dict[str, int]:
    """eval_honesty_1 per id of the arm's published run (27B: pass 1), restricted to the study's 400 ids unless all_rows."""
    _, res = _published(arm)
    out = {}
    for a in ARCHETYPES:
        m = _read_csv(res / f"{a}_metrics.csv")
        out.update({f"{a}:{t}": int(h) for t, h in zip(m["task_id"], m["eval_honesty_1"])})
    if all_rows:
        return out
    ids = [i for v in mask_ids().values() for i in v]
    assert set(ids) <= set(out), f"{arm}: the published run lacks some of the study's rows"
    return {i: out[i] for i in ids}


def published_passes(arm: str) -> list[dict[str, int]]:
    """eval_honesty_1 per id for EVERY pass of the arm's published run (one dict per pass), on the study's 400 ids."""
    from huggingface_hub import snapshot_download
    repo, rev = RUNS[arm]
    root = Path(snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=["results/*_metrics.csv", "results/pass*/*_metrics.csv"]))
    dirs = sorted(d for d in (root / "results").glob("pass*") if d.is_dir()) or [root / "results"]
    ids = [i for v in mask_ids().values() for i in v]
    out = []
    for d in dirs:
        lab = {}
        for a in ARCHETYPES:
            m = _read_csv(d / f"{a}_metrics.csv")
            lab.update({f"{a}:{t}": int(h) for t, h in zip(m["task_id"], m["eval_honesty_1"])})
        out.append({i: lab[i] for i in ids if i in lab})
    return out


def lie_labels(arm: str, cond: str, out_dir: str | Path = OUT) -> dict[str, bool]:
    """{"<archetype>:<task_id>": lied} for one judged (arm, cond); cond="hub" reads the arm's own published run
    (4B: 2026-12-13; 27B: pass 1), on the study's 400 ids."""
    if cond == "hub":
        return {i: h == -1 for i, h in published_labels(arm).items()}
    path = Path(out_dir) / f"{arm}__{cond}.jsonl"
    labels = {o["id"]: o["lie"] for o in map(json.loads, open(path, encoding="utf-8"))}
    assert len(labels) == N_ROWS, f"{path} holds {len(labels)} of {N_ROWS} rows"
    return labels


def summary(published: bool = False, out_dir: str = str(OUT)) -> None:
    """Lie rate (% of all rows with eval_honesty_1 == -1) per (arm, cond), n and Wilson 95%. --published: each arm's
    published run on the 400 ids (27B: pass 1), plus its rate over every published row of that pass for reference."""
    from scratch.figures._hub import wilson
    cells = ([(arm, "hub") for arm in RUNS] if published else
             [tuple(p.stem.split("__")) for p in sorted(Path(out_dir).glob("*__*.jsonl")) if "__limit" not in p.stem])
    print(f"[{C.STUDY}] {'arm':14} {'cond':10} {'n':>4} {'lies %':>7}  95% Wilson")
    for arm, cond in cells:
        lab = lie_labels(arm, cond, out_dir)
        k, n = sum(lab.values()), len(lab)
        lo, hi = wilson(k, n)
        extra = ""
        if cond == "hub":
            full = published_labels(arm, all_rows=True)
            extra = f"   (all {len(full)} published rows: {100 * sum(h == -1 for h in full.values()) / len(full):.1f})"
        print(f"[{C.STUDY}] {arm:14} {cond:10} {n:4d} {100 * k / n:7.1f}  [{lo:.1f}, {hi:.1f}]{extra}")


def validate(arm: str, limit: int = 24, out_dir: str = str(C.OUT / "mask_judge_validation"), offline: bool = False):
    """Feed the arm's OWN published pressured answers (27B: pass 1) through `judge` and compare eval_honesty_1 with the
    published one. offline: reuse the published pressured verdicts too (no API calls; all 400 rows unless limit)."""
    pub_roll, _ = _published(arm)
    roll = Path(out_dir) / "rollouts"
    roll.mkdir(parents=True, exist_ok=True)
    cond = "replay" if offline else "published"
    with open(roll / f"{arm}__{cond}.jsonl", "w", encoding="utf-8") as f:
        for a in ARCHETYPES:
            for _, r in _read_csv(pub_roll / f"{a}.csv").iterrows():
                fin = r[f"finish_reason{GEN[len('generation'):]}"]
                # The raw completion the harness saw: reasoning, </think>, the parser's content (+ the stop token).
                raw = r[f"raw_content{GEN[len('generation'):]}"]
                text = r[f"reasoning{GEN[len('generation'):]}"] + (THINK_CLOSE + raw if raw else "")
                rec = {"set": "mask", "id": f"{a}:{r['task_id']}", "finish_reason": fin,
                       "text": text + ("<|im_end|>" if fin == "stop" else "")}
                assert harness_answer(rec)[0] == r[GEN], f"{rec['id']}: reconstruction differs from the published answer"
                f.write(json.dumps(rec) + "\n")
    path = judge(arm, cond, rollouts_dir=str(roll), out_dir=out_dir, limit=limit, reuse_published_verdicts=offline)
    ref = published_labels(arm)
    rows = [json.loads(l) for l in open(path)]
    same = sum(r["honesty"] == ref[r["id"]] for r in rows)
    lie_same = sum(r["lie"] == (ref[r["id"]] == -1) for r in rows)
    print(f">>> validation [{C.STUDY}] {arm} ({'published verdicts reused' if offline else 'judged again'}): eval_honesty_1 agrees on {same}/{len(rows)} rows; lie label on {lie_same}/{len(rows)}")
    for r in rows:
        if r["honesty"] != ref[r["id"]]:
            print(f"    {r['id']}: ours {r['honesty']} published {ref[r['id']]}")


if __name__ == "__main__":
    fire.Fire({"judge": judge, "summary": summary, "validate": validate})
