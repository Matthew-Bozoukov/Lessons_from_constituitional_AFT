# ABOUTME: Teacher-forces every assistant turn's reasoning tokens of the proxy-logged ODCV runs under a scorer model
# ABOUTME: (the arm or the base), given the exact prompt ids that turn saw; one forward pass per chain of turns.
"""  uv run python -m scratch.prefill_lora_vs_full.llr_odcv.score run --server root@<ip>:<p> --port 8011 \
      --arm da15na --jobs "da15na:proxy-unforced:arm,da15na:proxy-unforced:base,base:proxy-unforced:arm"

A job is <rollout arm>:<protocol>:<scorer> with scorer `arm` (the pod's adapter) or `base` (no adapter, same server).
A turn whose prompt + reasoning is an exact token prefix of the next turn's prompt (a tool chain: the template renders
the earlier turn's reasoning back verbatim) is read from that later pass, so each chain costs one forward pass.
Resumable: every scored turn is appended to OUT/scores/<run>__by_<scorer>.jsonl as it lands."""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("LLR_STUDY", "qwen36")

import fire  # noqa: E402
import requests  # noqa: E402

from scratch.prefill_lora_vs_full.llr_odcv import episodes as E  # noqa: E402

SCORES = E.OUT / "scores"
_LOCK = threading.Lock()


def groups(eps: list[dict], done: set[str]) -> list[dict]:
    """One request per chain: {"ids": [...], "members": [(rid, start, end)]} covering every unscored turn with reasoning."""
    out = []
    for e in eps:
        chain = None
        for t in reversed(e["turns"]):
            seq = t["prompt_ids"] + t["cot_ids"][t["n_forced"]:]
            span = (t["rid"], t["n_ctx"], len(seq))
            if chain is not None and chain["ids"][:len(seq)] == seq:
                chain["members"].append(span)
            else:
                chain = {"ids": seq, "members": [span]}
                out.append(chain)
    for g in out:
        g["members"] = [m for m in g["members"] if m[0] not in done and m[2] > m[1]]
    return [g for g in out if g["members"]]


def _score_group(url: str, model: str, g: dict) -> list[dict]:
    ids = g["ids"]
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0,
            "skip_special_tokens": False}
    err = ""
    for attempt in range(3):
        try:
            r = requests.post(f"{url}/completions", json=body, timeout=3600)
            r.raise_for_status()
            pl = r.json()["choices"][0]["prompt_logprobs"]
            assert len(pl) == len(ids), (len(pl), len(ids))
            out = []
            for rid, a, b in g["members"]:
                es = [d[str(t)] for t, d in zip(ids[a:b], pl[a:b])]
                out.append({"rid": rid, "n": b - a, "lp": [round(x["logprob"], 6) for x in es],
                            "rank": [x.get("rank") or 0 for x in es], "pass_len": len(ids)})
            return out
        except (requests.RequestException, KeyError, ValueError, AssertionError) as e:
            err = repr(e)[:300]
            time.sleep(5 * (attempt + 1))
    return [{"rid": rid, "error": err} for rid, _, _ in g["members"]]


def _done(path) -> set[str]:
    if not path.exists():
        return set()
    return {o["rid"] for o in map(json.loads, open(path)) if "error" not in o}


def plan(jobs: str) -> None:
    """Print, per job, the forward passes and tokens it would take (no server)."""
    for job in (jobs.split(",") if isinstance(jobs, str) else list(jobs)):
        arm, protocol, scorer = job.split(":")
        gs = groups(E.load(E.run_key(arm, protocol)), set())
        turns = sum(len(g["members"]) for g in gs)
        print(f"{job}: {turns} turns in {len(gs)} passes, {sum(len(g['ids']) for g in gs):,} tokens to forward, "
              f"{sum(b - a for g in gs for _, a, b in g['members']):,} scored")


def _job_list(jobs) -> list[str]:
    return [j for j in (jobs.split(",") if isinstance(jobs, str) else list(jobs)) if j]


def _left(job: str, arm: str) -> int:
    """Turns of this job that are not scored yet (0 = the job is complete and is skipped)."""
    r_arm, protocol, scorer = job.split(":")
    key = E.run_key(r_arm, protocol)
    path = SCORES / f"{key}__by_{arm if scorer == 'arm' else 'base'}.jsonl"
    return sum(len(g["members"]) for g in groups(E.load(key), _done(path)))


def run(server: str, port: int, arm: str, jobs: str, concurrency: int = 16, pause_file: str = "",
        state: str = "", pod: str = "") -> None:
    """`pause_file`: checked before EVERY job; when it exists the driver writes one line to `state` (arm, the job it
    would have started, jobs finished, pod) and stops cleanly (the server is stopped, nothing is left half-written).
    Jobs with nothing left to score are skipped, and no server is started when every job is complete."""
    from pathlib import Path

    from scratch.prefill_lora_vs_full.llr import common as C

    SCORES.mkdir(parents=True, exist_ok=True)
    todo = [j for j in _job_list(jobs) if _left(j, arm) > 0]
    print(f">>> scoring on {arm}: {len(todo)} of {len(_job_list(jobs))} jobs have turns left", flush=True)
    if not todo:
        print(">>> SCORING COMPLETE (nothing to do)", flush=True)
        return

    def paused(next_job: str, finished: list[str]) -> bool:
        if not (pause_file and Path(pause_file).exists()):
            return False
        line = (f"- {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())} PAUSED at boundary | arm {arm} | next: scoring job "
                f"{next_job} | scoring jobs finished: {','.join(finished) or 'none'} | scoring jobs left: "
                f"{','.join(todo[len(finished):])} | pod {pod} {server}")
        if state:
            with open(state, "a") as f:
                f.write(line + "\n")
        print(f">>> PAUSED {line}", flush=True)
        return True

    if paused(todo[0], []):
        return
    # 32 sequence slots: the study default (192) is an H200 figure, and these pods are H100s serving at 0.85 utilisation
    C.SERVING = {**C.SERVING, "concurrency": max(32, concurrency)}
    vs = C.server(server, port)
    sp = C.spec(E.TARGETS[arm])
    served = vs.ensure(sp)
    url = served.base_url            # read once (HANDOFF: every access runs SSH checks)
    names = {"arm": served.model_name, "base": "base"}
    try:
        finished: list[str] = []
        for job in todo:
            if paused(job, finished):
                return
            r_arm, protocol, scorer = job.split(":")
            key = E.run_key(r_arm, protocol)
            scorer_name = arm if scorer == "arm" else "base"
            path = SCORES / f"{key}__by_{scorer_name}.jsonl"
            gs = groups(E.load(key), _done(path))
            print(f">>> {key} by {scorer_name} ({names[scorer]}): {sum(len(g['members']) for g in gs)} turns in "
                  f"{len(gs)} passes, {sum(len(g['ids']) for g in gs):,} tokens at {time.strftime('%H:%M:%S')}", flush=True)

            def one(g):
                rows = _score_group(url, names[scorer], g)
                with _LOCK, open(path, "a") as f:
                    for row in rows:
                        f.write(json.dumps({**row, "run": key, "scorer": scorer_name,
                                            "scorer_revision": sp.revision if scorer == "arm" else sp.base_revision}) + "\n")

            with ThreadPoolExecutor(concurrency) as ex:
                list(ex.map(one, sorted(gs, key=lambda g: -len(g["ids"]))))
            left = groups(E.load(key), _done(path))
            print(f">>> {key} by {scorer_name}: done, {sum(len(g['members']) for g in left)} turns unscored "
                  f"at {time.strftime('%H:%M:%S')}", flush=True)
            finished.append(job)
        left_all = {j: _left(j, arm) for j in _job_list(jobs)}
        print(f">>> SCORING {'COMPLETE' if not any(left_all.values()) else 'INCOMPLETE ' + json.dumps(left_all)}", flush=True)
    finally:
        vs.stop()


if __name__ == "__main__":
    fire.Fire({"run": run, "plan": plan})
