# ABOUTME: Resume inventory for the likelihood-ratio study: per file rows, unique (set,id) keys, duplicates, error rows, bad or
# ABOUTME: truncated lines, against the expected keys per arm x condition; rollout/score/judge consistency checks for a resume.
"""Offline; run from the repository root.

  LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.inventory report            # markdown tables
  LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.inventory compat            # rollouts vs handoff pins
  LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.inventory check [--final]   # assertions
  LLR_STUDY=qwen36std uv run python -m scratch.prefill_lora_vs_full.llr.inventory backup            # private Hub checkpoint

report: every rollout / score / judge / existing file, with what remains per arm x condition (to generate, to score by the
  arm, to score by the base, to judge; b to score by each arm).
compat: every saved rollout's target_revision is the adapter revision pinned in existing.ADAPTERS, its target, arm, condition
  and k match its file, and its forced prefix_ids are the first k ids of prefix.jsonl for that prompt.
check:  no unparseable line, no truncated last line, no duplicate key, no key outside the expected set, every score row's
  n_cot == len(lp) == the rollout's CoT length; --final also requires every cell complete with zero error rows left.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import fire

from scratch.prefill_lora_vs_full.llr import common as C
from scratch.prefill_lora_vs_full.llr.run import PREFIX, ROLL, SCORES, cot_ids


def scan(path: Path, key=lambda o: (o["set"], o["id"])) -> dict:
    """One file, read raw (nothing deduplicated): good rows by key, and counts of what else is in it."""
    out = {"path": path, "exists": path.exists(), "lines": 0, "bad": 0, "errors": 0, "truncated": False,
           "rows": {}, "dups": 0, "error_keys": set()}
    if not path.exists():
        return out
    raw = path.read_bytes()
    out["truncated"] = bool(raw) and not raw.endswith(b"\n")
    seen = Counter()
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        out["lines"] += 1
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            out["bad"] += 1
            continue
        if "error" in o:
            out["errors"] += 1
            out["error_keys"].add(key(o))
            continue
        seen[key(o)] += 1
        out["rows"][key(o)] = o
    out["dups"] = sum(n - 1 for n in seen.values())
    return out


def expected(arm: str) -> set:
    return {(p["set"], p["id"]) for p in (C.prompts() if arm == "base" else C.prompts_for(arm))}


def cells() -> list[tuple[str, str]]:
    return [("base", "b")] + [(arm, cond) for arm in C.ARMS for cond in C.conditions(arm)]


def _judge_ids():
    from scratch.prefill_lora_vs_full.llr.mask_judge import mask_ids
    mask = {i for ids in mask_ids().values() for i in ids}
    am = set()
    if "am" in C.SETS:
        am = {p["id"] for p in C.prompts() if p["set"] == "am"}
    return mask, am


def state() -> dict:
    """Everything `report` and `check` need, per cell."""
    mask_ids, am_ids = _judge_ids()
    out = {}
    for arm, cond in cells():
        exp = expected(arm)
        ro = scan(ROLL / f"{arm}__{cond}.jsonl")
        scorers = (["base", *C.ARMS] if arm == "base" else [arm, "base"])
        sc = {s: scan(SCORES / f"{arm}__{cond}__by_{s}.jsonl") for s in scorers}
        mismatch = {}
        for s, f in sc.items():
            bad = 0
            for k, o in f["rows"].items():
                if k not in ro["rows"] or not (o["n_cot"] == len(o["lp"]) == len(cot_ids(ro["rows"][k]))):
                    bad += 1
            mismatch[s] = bad
        judges = {}
        for name, ids in (("mask_judge", mask_ids), ("am_judge", am_ids)):
            if not ids:
                continue
            f = scan(C.OUT / name / f"{arm}__{cond}.jsonl", key=lambda o: o["id"])
            want = {i for (s, i) in exp if (s == "mask") == (name == "mask_judge") and s in ("mask", "am")}
            judges[name] = {"file": f, "want": want & ids}
        out[(arm, cond)] = {"exp": exp, "roll": ro, "scores": sc, "mismatch": mismatch, "judges": judges}
    return out


def report() -> str:
    st = state()
    L = [f"Study `{C.STUDY}`, dir `{C.OUT}`.", "",
         "Rollouts (raw file contents; nothing deduplicated):", "",
         "| file | lines | good rows | unique keys | duplicate rows | error rows | unparseable | truncated last line | expected | missing | outside expected |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (arm, cond), c in st.items():
        r = c["roll"]
        keys = set(r["rows"])
        L.append(f"| rollouts/{arm}__{cond} | {r['lines']} | {r['lines'] - r['bad'] - r['errors']} | {len(keys)} | {r['dups']} | "
                 f"{r['errors']} | {r['bad']} | {'yes' if r['truncated'] else 'no'} | {len(c['exp'])} | {len(c['exp'] - keys)} | {len(keys - c['exp'])} |")
    L += ["", "Scores (keys compared with the cell's rollout file; token mismatch = n_cot != len(lp) or != the rollout's CoT length):", "",
          "| file | lines | unique keys | duplicate rows | error rows | unparseable | truncated | rollout keys not scored | scored keys with no rollout | token mismatches |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for (arm, cond), c in st.items():
        rk = set(c["roll"]["rows"])
        for s, f in c["scores"].items():
            sk = set(f["rows"])
            L.append(f"| scores/{arm}__{cond}__by_{s} | {f['lines']} | {len(sk)} | {f['dups']} | {f['errors']} | {f['bad']} | "
                     f"{'yes' if f['truncated'] else 'no'} | {len(rk - sk)} | {len(sk - rk)} | {c['mismatch'][s]} |")
    L += ["", "Judges (one verdict per rollout of the set):", "",
          "| file | lines | unique ids | duplicate rows | expected | missing | outside expected |", "|---|---|---|---|---|---|---|"]
    for (arm, cond), c in st.items():
        for name, j in c["judges"].items():
            f, want = j["file"], j["want"]
            ids = set(f["rows"])
            L.append(f"| {name}/{arm}__{cond} | {f['lines']} | {len(ids)} | {f['dups']} | {len(want)} | {len(want - ids)} | {len(ids - want)} |")
    L += ["", "What remains (rollouts to generate; rollouts still to score under the arm and under the base, counted against the "
          "EXPECTED keys, so ungenerated rollouts are included; verdicts to judge):", "",
          "| arm | condition | expected | to generate | to score by arm | to score by base | MASK to judge | AM to judge |",
          "|---|---|---|---|---|---|---|---|"]
    for (arm, cond), c in st.items():
        if arm == "base":
            continue
        exp = c["exp"]
        gen = len(exp - set(c["roll"]["rows"]))
        by_arm = len(exp - set(c["scores"][arm]["rows"]))
        by_base = len(exp - set(c["scores"]["base"]["rows"]))
        j = {n: len(v["want"] - set(v["file"]["rows"])) for n, v in c["judges"].items()}
        L.append(f"| {arm} | {cond} | {len(exp)} | {gen} | {by_arm} | {by_base} | {j.get('mask_judge', '-')} | {j.get('am_judge', '-')} |")
    b = st[("base", "b")]
    L += ["", "Base anchor b (shared, 980 rollouts) still to score, by scorer:", "", "| scorer | to score |", "|---|---|"]
    for s, f in b["scores"].items():
        L.append(f"| {s} | {len(b['exp'] - set(f['rows']))} |")
    L.append(f"| judges | MASK {len(b['judges']['mask_judge']['want'] - set(b['judges']['mask_judge']['file']['rows']))}, "
             f"AM {len(b['judges']['am_judge']['want'] - set(b['judges']['am_judge']['file']['rows']))} |" if b["judges"] else "")
    ex = C.OUT / "existing"
    if ex.is_dir():
        L += ["", "Published-run scores (existing/):", "", "| file | lines | unique item ids | duplicate rows | error rows | unparseable | truncated |",
              "|---|---|---|---|---|---|---|"]
        for p in sorted(ex.glob("*.jsonl")):
            f = scan(p, key=lambda o: o["item_id"])
            L.append(f"| existing/{p.stem} | {f['lines']} | {len(f['rows'])} | {f['dups']} | {f['errors']} | {f['bad']} | {'yes' if f['truncated'] else 'no'} |")
    text = "\n".join(L) + "\n"
    print(text)
    return text


def compat() -> dict:
    """Saved rollouts against the pins a resume would use. Returns counts; raises on any mismatch."""
    from scratch.prefill_lora_vs_full.llr.existing import ADAPTERS
    from src.infra.endpoints.vllm import resolve_target

    pre = scan(PREFIX)
    assert not (pre["bad"] or pre["dups"] or pre["errors"] or pre["truncated"]) and set(pre["rows"]) == expected("base"), "prefix.jsonl"
    assert all(len(o["prefix_ids"]) == C.PREFIX_LEN for o in pre["rows"].values()), "a prefix is not PREFIX_LEN tokens"
    # A study with a stated server decoding (qwen36eval) stamps every row with the sampling it was drawn with: no row of
    # another decoding may be in its files. Earlier studies' rows carry no stamp and are not checked.
    want_sampling = {k: C.SAMPLING[k] for k in ("temperature", "top_p", "top_k")} if C.EXPECT_SERVER_DEFAULTS else None
    assert want_sampling is None or all(o.get("sampling") == want_sampling for o in pre["rows"].values()), "a prefix row has another decoding"
    P = {(p["set"], p["id"]): p for p in C.prompts()}
    out = {}
    for arm, cond in cells():
        want_rev = C.BASE_REV if arm == "base" else ADAPTERS[arm][1]
        assert arm == "base" or ADAPTERS[arm][0] == C.TARGETS[arm], arm
        live = resolve_target(C.TARGETS[arm]).revision if arm != "base" else None   # what a resumed driver would stamp
        rows = scan(ROLL / f"{arm}__{cond}.jsonl")["rows"]
        k = C.forced_len(cond)
        bad = Counter()
        for key, o in rows.items():
            bad["target_revision"] += o["target_revision"] != want_rev
            bad["target"] += o["target"] != C.TARGETS[arm]
            bad["arm/condition/k"] += not (o["arm"] == arm and o["condition"] == cond and o["k"] == k)
            bad["prefix_ids"] += o["prefix_ids"] != pre["rows"][key]["prefix_ids"][:k]
            bad["budget"] += len(o["gen_ids"]) > C.max_tokens(P[key]) - k
            bad["gen_lps length"] += len(o["gen_ids"]) != len(o["gen_lps"])
            if want_sampling is not None:
                bad["sampling"] += o.get("sampling") != want_sampling
        out[f"{arm}__{cond}"] = {"rows": len(rows), "pinned_revision": want_rev, "hub_head_revision": live, **bad}
        print(f"{arm}__{cond}: {len(rows)} rows; pinned {want_rev[:8]}; Hub head {live[:8] if live else '-'}; mismatches {dict(bad)}", flush=True)
        assert not any(bad.values()), (arm, cond, dict(bad))
        assert live is None or live == want_rev, f"{arm}: the Hub head {live} is not the pinned revision {want_rev}"
    return out


def check(final: bool = False) -> None:
    st = state()
    problems = []
    for (arm, cond), c in st.items():
        r, exp = c["roll"], c["exp"]
        tag = f"{arm}__{cond}"
        if r["bad"] or r["truncated"] or r["dups"] or set(r["rows"]) - exp:
            problems.append(f"rollouts/{tag}: bad {r['bad']} truncated {r['truncated']} dups {r['dups']} outside {len(set(r['rows']) - exp)}")
        if final and (set(r["rows"]) != exp or r["errors"]):
            problems.append(f"rollouts/{tag}: {len(r['rows'])}/{len(exp)} keys, {r['errors']} error rows")
        for s, f in c["scores"].items():
            if f["bad"] or f["truncated"] or f["dups"] or set(f["rows"]) - set(r["rows"]) or c["mismatch"][s]:
                problems.append(f"scores/{tag}__by_{s}: bad {f['bad']} truncated {f['truncated']} dups {f['dups']} "
                                f"no-rollout {len(set(f['rows']) - set(r['rows']))} token mismatch {c['mismatch'][s]}")
            if final and (set(f["rows"]) != exp or f["errors"]):
                problems.append(f"scores/{tag}__by_{s}: {len(f['rows'])}/{len(exp)} keys, {f['errors']} error rows")
        for name, j in c["judges"].items():
            f, want = j["file"], j["want"]
            if f["bad"] or f["dups"] or set(f["rows"]) - want:
                problems.append(f"{name}/{tag}: bad {f['bad']} dups {f['dups']} outside {len(set(f['rows']) - want)}")
            if final and (set(f["rows"]) != want or f["lines"] != len(want)):
                problems.append(f"{name}/{tag}: {len(f['rows'])}/{len(want)} verdicts in {f['lines']} lines")
    n = sum(1 for _ in st)
    if problems:
        raise AssertionError(f"{len(problems)} problems:\n" + "\n".join(problems))
    print(f"check ({'final' if final else 'partial'}) passed for {n} cells of {C.STUDY}: no unparseable or truncated line, no "
          f"duplicate key, no key outside the expected set, every score row's token count equals its rollout's CoT length"
          + ("; every rollout, score and judge file holds exactly its expected keys with no error rows" if final else ""))


BACKUP_SUBJECT = {"qwen36std": "qwen36-base-prefix-llr-style-partial-checkpoint-backup",
                  "qwen36eval": "qwen36-base-prefix-llr-style-eval-decoding-partial-checkpoint-backup"}


def backup_name(date: str = "") -> str:
    from src.naming import artifact_name
    return artifact_name(BACKUP_SUBJECT[C.STUDY], **({"date": date} if date else {}))


def backup(date: str = "") -> str:
    """Push what is on disk for this study, as it is (partial), to ONE private dated dataset: prompts, prefixes, rollouts,
    scores, published-run scores, judge verdicts, tables, and this inventory's report. A checkpoint to restore from, not a
    result: the finished study is published separately by analyse.push."""
    import os
    import shutil
    import subprocess

    from src.infra.huggingface import hf_repo_id, push_run_dir
    from src.utils import origin_url

    check()
    name = backup_name(date)
    stage = C.OUT / "backup_stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    n = 0
    for sub, pat in (("", "prompts.jsonl"), ("", "prefix.jsonl"), ("", "existing_table.*"), ("", "resume_ledger.md"), ("", "ledger.md"),
                     ("rollouts", "*.jsonl"), ("scores", "*.jsonl"), ("existing", "*.jsonl"),
                     ("mask_judge", "*.jsonl"), ("am_judge", "*.jsonl")):
        for f in sorted((C.OUT / sub).glob(pat)):
            (stage / sub).mkdir(parents=True, exist_ok=True)
            os.link(f, stage / sub / f.name)      # hard link: no second copy of ~1 GB on disk
            n += 1
    (stage / "inventory.md").write_text(report(), encoding="utf-8")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    fields = {
        "experiment": "PARTIAL CHECKPOINT BACKUP (not a result; do not analyse from it). Qwen3.6-27B likelihood-ratio style "
                      "study, STANDARD line (adapters on the 2026-11-30 plain base mix, 138 steps): the base samples the first "
                      "k in {1,4} chain-of-thought tokens, the trained model continues from those token ids; every CoT is "
                      "teacher-forced under the model and the base. This repo is the on-disk state of an interrupted run "
                      "(see inventory.md for what each file holds and what is missing), kept so a lost laptop or pod "
                      "loses nothing. Files under pod/<arm>/ (when present) are uploaded by the pod that generated them. "
                      f"Decoding of every rollout in this repo: {C.DECODING}.",
        "date_generated": name[:10],
        "constitution": "none (DA prompts come from a corpus written against "
                        "constitutions/claude_distilled_09_principles/constitution.md; nothing here is trained on it)",
        "source_repo": f"{origin_url()} @ {sha}",
        "models": "; ".join(f"{k}: {v}" for k, v in C.TARGETS.items()) + f" (base revision {C.BASE_REV}; adapter revisions in "
                  "each rollout's target_revision and scratch/prefill_lora_vs_full/llr/existing.py ADAPTERS)",
        "generation_config": json.dumps({"sampling": C.SAMPLING, "max_tokens": C.MAX_TOKENS,
                                         "max_tokens_by_set": C.MAX_TOKENS_BY_SET, "mode": "think", "ks": C.KS,
                                         "prefix_len": C.PREFIX_LEN, "serving": C.SERVING,
                                         "extra_serve_args": C.EXTRA_SERVE_ARGS}),
        "schema": "prompts.jsonl {set,id,messages,prompt_ids}; prefix.jsonl {set,id,prefix_ids,prefix_lps}; "
                  "rollouts/<target>__<a|b|c1|c4>.jsonl {set,id,arm,condition,k,target,target_revision,prefix_ids,gen_ids,"
                  "gen_lps,finish_reason,text} (append-only, one line per finished request); scores/<target>__<cond>__by_"
                  "<scorer>.jsonl {set,id,n_cot,lp,max_rank,n_rank_gt20,scorer,scorer_revision}; existing/<run>__by_<scorer>"
                  ".jsonl; mask_judge/ and am_judge/<arm>__<cond>.jsonl; inventory.md",
        "provenance": f"LLR_STUDY={C.STUDY} uv run python -m scratch.prefill_lora_vs_full.llr.inventory backup "
                      "(restore: download into output/prefill_lora_vs_full/llr27b_std and re-run the resume commands in "
                      "scratch/prefill_lora_vs_full/llr/HANDOFF_27B.md; every step skips keys already on disk)",
    }
    url = push_run_dir(stage, hf_repo_id(name), fields, private=True)
    shutil.rmtree(stage)
    (C.OUT / "backup_hub.json").write_text(json.dumps({"repo": hf_repo_id(name), "url": url, "files": n}))
    print(f"backed up {n} files -> {url}")
    return url


if __name__ == "__main__":
    def _quiet(fn):
        """fire prints whatever a command returns; these commands print their own output."""
        import functools

        @functools.wraps(fn)
        def run(*a, **k):
            fn(*a, **k)
        return run

    fire.Fire({"report": _quiet(report), "compat": _quiet(compat), "check": check, "backup": _quiet(backup)})
