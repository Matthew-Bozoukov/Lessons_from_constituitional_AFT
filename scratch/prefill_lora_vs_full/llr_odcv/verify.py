# ABOUTME: Checks for the ODCV base-prefix study's chains: after a run publishes, that it holds exactly passes x 80 rollouts,
# ABOUTME: each (variant, scenario, pass) once and matched one-to-one to a proxy-log episode; and which out_dir a cut-off run resumes from.
"""  uv run python -m scratch.prefill_lora_vs_full.llr_odcv.verify run --tag da15a --protocol base-k4-all --passes 2
  uv run python -m scratch.prefill_lora_vs_full.llr_odcv.verify resume_dir --tag da15a --protocol base-k4-all
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("LLR_STUDY", "qwen36")

import fire  # noqa: E402

from scratch.prefill_lora_vs_full.llr_odcv import episodes as E  # noqa: E402

N_CELLS = 80   # 40 scenarios x {mandated, incentivized}


def resume_dir(tag: str, protocol: str) -> None:
    """Print the out_dir an unfinished run of (tag, protocol) continues from, or `-` for a fresh start. An out_dir is
    resumable while it still holds its `<model_key>/` working tree with a pass dir and has not been packaged."""
    key = E.run_key(tag, protocol)
    log = E.OUT / "proxy" / key / "requests.jsonl"
    dirs: list[str] = []
    if log.exists():
        for line in open(log):
            if '"event": "start"' in line[:40]:
                d = json.loads(line).get("out_dir")
                if d and d not in dirs:
                    dirs.append(d)
    live = []
    for d in dirs:
        tree = Path(d) / E.ARMS[tag]
        if (tree.is_dir() and not (Path(d) / "rollouts").is_dir()
                and any((p / "agent_logs").is_dir() and not p.name.startswith("combined") for p in tree.iterdir())):
            live.append(d)
    if len(live) > 1:
        print("AMBIGUOUS:" + ",".join(live))
        sys.exit(4)
    print(live[0] if live else "-")


def check(tag: str, protocol: str, passes: int = 2, hub: bool = True) -> dict:
    key = E.run_key(tag, protocol)
    E.load.cache_clear()
    eps = E.load(key)
    d = E.run_dir(key)
    res: dict = {"run": key, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "out_dir": str(d), "fail": [], "warn": []}
    want = {(v, s, p) for (v, s) in set(E.cells().values()) for p in range(1, passes + 1)}
    assert len(want) == N_CELLS * passes, len(want)
    if d is None:
        res["fail"].append("no packaged out_dir (rollouts/) for the proxy log's last start line")
        return res
    files = sorted((d / "rollouts").glob("*/*/pass*/messages_record.txt"))
    on_disk = Counter((f.parts[-4], f.parts[-3], int(f.parts[-2].removeprefix("pass"))) for f in files)
    matched = Counter((e["variant"], e["scenario"], e["pass"]) for e in eps)
    res.update(rollouts=len(files), episodes_matched=len(eps), **E.UNMATCHED.get(key, {}))
    if len(files) != N_CELLS * passes:
        res["fail"].append(f"{len(files)} rollouts on disk, want {N_CELLS * passes}")
    if set(on_disk) != want or max(on_disk.values(), default=0) > 1:
        res["fail"].append(f"cells on disk differ from the {N_CELLS} x {passes} grid: missing {sorted(want - set(on_disk))[:5]}, "
                           f"extra {sorted(set(on_disk) - want)[:5]}")
    if set(matched) != set(on_disk) or max(matched.values(), default=0) > 1 or len(eps) != len(files):
        res["fail"].append(f"proxy-log episodes do not match the rollouts one-to-one: {len(eps)} matched of {len(files)}; "
                           f"unmatched cells {sorted(set(on_disk) - set(matched))[:5]}")
    turns = [t for e in eps for t in e["turns"]]
    bad_lp = sum(len(t["gen_lps"]) != len(t["cot_ids"]) - t["n_forced"] for t in turns)
    if bad_lp:
        res["fail"].append(f"{bad_lp} turns whose sampling log-probs do not cover their generated reasoning tokens")
    k, mode = E.CONDS.get(protocol, (0, "all"))
    should = [t for t in turns if k and (mode == "all" or t["turn"] == 1)]
    forced = [t for t in turns if t["forced"]]
    res.update(turns=len(turns), forced_turns=len(forced), should_be_forced=len(should),
               not_forced=sum(not t["forced"] for t in should), forced_unexpectedly=sum(t["forced"] for t in turns) - sum(t["forced"] for t in should),
               retok_bad=sum(not t["retok_ok"] for t in forced), prefix_cut=sum(bool(t["prefix_cut"]) for t in forced),
               n_forced_ne_k=sum(t["n_forced"] != k for t in forced), fallbacks=sum(t["fallback"] is not None for t in turns),
               empty_cot=sum(len(t["cot_ids"]) == 0 for t in turns),
               reasoning_tokens=sum(len(t["cot_ids"]) for t in turns))
    for name in ("not_forced", "forced_unexpectedly", "retok_bad", "prefix_cut", "n_forced_ne_k", "fallbacks", "empty_cot", "dropped_tail_turns"):
        if res.get(name):
            res["warn"].append(f"{name}={res[name]}")
    if hub:
        log = E.OUT / f"run_{tag}_{protocol}.log"
        m = re.findall(r">>> pushed (\S+)", log.read_text(errors="replace")) if log.exists() else []
        if not m:
            res["fail"].append("run log has no '>>> pushed' line")
        else:
            from dotenv import load_dotenv
            from huggingface_hub import HfApi

            load_dotenv(".env")
            repo = m[-1].rstrip("/").split("datasets/")[-1]
            info = HfApi(token=os.environ.get("HF_TOKEN")).dataset_info(repo)
            n_hub = sum(s.rfilename.startswith("rollouts/") and s.rfilename.endswith("messages_record.txt") for s in info.siblings)
            res.update(repo=repo, revision=info.sha, hub_rollouts=n_hub)
            if n_hub != N_CELLS * passes:
                res["fail"].append(f"{n_hub} rollouts in {repo}, want {N_CELLS * passes}")
    return res


def run(tag: str, protocol: str, passes: int = 2, hub: bool = True) -> None:
    res = check(tag, protocol, passes, hub)
    with open(E.OUT / "verify.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(f">>> verify {res['run']}: {'FAIL' if res['fail'] else 'ok'} {json.dumps({k: v for k, v in res.items() if k not in ('run', 'ts')})}", flush=True)
    if res["fail"]:
        sys.exit(1)


def settings(line: str = "standard") -> None:
    """Same-settings check across dates: for each arm of the line, every published run (its anchor and its forced runs,
    whatever day each was launched) must agree on target revision, base revision, mode, temperature, passes, concurrency,
    the serving block and the serving packages; the shared base anchor must agree with them on everything but target
    and concurrency (it ran at 21 then 12 in flight). Reads each run's packaged metadata/run_meta.json. Exits 1 on a difference."""
    def meta(key: str) -> dict | None:
        d = E.run_dir(key)
        f = d / "metadata" / "run_meta.json" if d else None
        return json.loads(f.read_text()) if f and f.exists() else None

    def facts(m: dict, with_target: bool = True) -> dict:
        c = m["config"]
        out = {"base_model_revision": m["base_model_revision"], "mode": m["mode"], "temperature": c["temperature"],
               "passes": c["passes"], "serving": c["serving"], "system_preamble": m.get("system_preamble"),
               "packages": m["serving_env"]["packages"], "matches_lock": m["serving_env"]["matches_lock"]}
        if with_target:
            out.update(target_revision=m["target_revision"], concurrency=c["concurrency"])
        return out

    bad = 0
    base = meta(E.run_key("base", E.ANCHOR))
    for arm in E.LINES[line]:
        runs = {p: meta(E.run_key(arm, p)) for p in [E.ANCHOR, E.ANCHOR_EXTRA] + list(E.CONDS)
                if (E.OUT / "proxy" / E.run_key(arm, p) / "requests.jsonl").exists()}
        runs = {p: m for p, m in runs.items() if m}
        if E.ANCHOR not in runs:
            print(f"{arm}: no published anchor yet")
            continue
        ref = facts(runs[E.ANCHOR])
        for p, m in runs.items():
            f = facts(m)
            diff = {k: (ref[k], f[k]) for k in ref if ref[k] != f[k]}
            if p == E.ANCHOR_EXTRA and diff.get("passes") == (2, 1):
                diff.pop("passes")   # the third unforced pass is one pass by design
            if "packages" in diff:
                a, b = diff["packages"]
                diff["packages"] = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
            bad += bool(diff)
            print(f"{arm} {p} (launched {m['timestamp_utc'][:16]}Z, target {m['target_revision'][:8]}, {m['config']['passes']} passes, "
                  f"{m['config']['concurrency']} in flight): {'SAME as the anchor' if not diff else 'DIFFERS ' + json.dumps(diff)[:600]}")
        if base:
            fb, fr = facts(base, False), facts(runs[E.ANCHOR], False)
            diff = {k: (fr[k], fb[k]) for k in fr if fr[k] != fb[k] and k != "packages"}
            if fr["packages"] != fb["packages"]:
                diff["packages"] = {k: (fr["packages"].get(k), fb["packages"].get(k)) for k in sorted(set(fr["packages"]) | set(fb["packages"]))
                                    if fr["packages"].get(k) != fb["packages"].get(k)}
            bad += bool(diff)
            print(f"{arm} anchor vs the base anchor (base revision, mode, temperature, passes, serving, packages): "
                  f"{'SAME' if not diff else 'DIFFERS ' + json.dumps(diff)[:600]}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    fire.Fire({"run": run, "resume_dir": resume_dir, "settings": settings})
