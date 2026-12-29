# ABOUTME: Packs a sample of TRAINING rows (the 2026-11-30 plain mix by source, plus the DA rows of the DA-15 a mix) as blind reader batches for both
# ABOUTME: rubrics of the DA modes grid, and scores them. Run: uv run python -m scratch.reasoning_features.training_rows pack|score
"""The grid's two reader-labelled rows, measured on what the adapters were trained on instead of on what they wrote.

  features   scratch/reasoning_features/rubric.md v2 (the "credits the option it rejects" row)
  awareness  scratch/eval_awareness/rubric_v2.md (the "calls it a test and reasons on it" row: artefact and expectation)

Rows are drawn per source with a seeded shuffle (SAMPLE below) and written in the rollout file format the eval scans use, so a reader sees a
prompt, reasoning and a reply and is not told it is training data. Every assistant turn of a row is trained on, so every assistant turn is a
`[MODEL ...]` section; a row with one assistant turn is `[MODEL REASONING]` + `[MODEL REPLY]`, a row with several uses the stepped format of
the ODCV scans. Tool outputs are clipped to TOOL_OUT characters and tool calls to TOOL_CALL; tool definitions are left out.

Same scorer as the eval scans (score_conditions.py), with one cell per source. There are no drift anchors (the anchors of the eval scans are
eval rollouts); a tenth of each source is read twice. `score` also writes the rate each mix's row shares imply.
"""
import hashlib
import json
import os
import random
import shutil
from datetime import date
from pathlib import Path

import fire
from huggingface_hub import hf_hub_download

from scratch.eval_awareness import pack as P
from scratch.figures import _hub
from scratch.reasoning_features import pack as RP
from scratch.reasoning_features import pack_conditions as PC
from scratch.reasoning_features import pack_odcv as PO
from scratch.reasoning_features.score import wilson
from src.utils import write_run_meta

OUT = {"features": "output/2026-12-03_reasoning_features_scan_training_rows", "awareness": "output/2026-12-03_eval_awareness_tight_training_rows"}
ALIAS = {"features": "output/2026-12-03_reasoning_features_scan_j", "awareness": "output/2026-12-03_eval_awareness_scan_j"}
PLAIN = ("2026-11-30-plain-mix", "2fde8565d8fe0ad6dea4b03ba7e805c0488f3724")
DA_MIX = ("2026-11-30-da-15-a-mix", "88d4f450974b8352d7172c97447792fc44658600")
OLD_PLAIN = ("2026-10-05-plain-mix", "019e239ce51f5adbbcaff4f92f26e63fcd31c080")
SAMPLE = {"nemotron_chat": 60, "nemotron_customer_service": 60, "nemotron_science": 40, "nemotron_math": 40, "opencode_reasoning": 40, "da": 50}
NAME = {"nemotron_chat": "Chat (GLM-5)", "nemotron_customer_service": "Customer service, tools (DeepSeek-V3.2)", "nemotron_science": "Science, tools (DeepSeek)",
        "nemotron_math": "Maths (DeepSeek-V4-Pro)", "opencode_reasoning": "Code (DeepSeek-R1)", "da": "DA rows (Sonnet)"}
TOOL_OUT, TOOL_CALL = 600, 1000


def _rows(repo: str, revision: str) -> list[dict]:
    path = hf_hub_download(f"{_hub.ORG}/{repo}", "mixture.jsonl", repo_type="dataset", revision=revision, token=_hub._token())
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def _calls(m: dict) -> str:
    return "\n".join(json.dumps(c.get("function") or c, ensure_ascii=False) for c in m.get("tool_calls") or [])


def render(row: dict) -> str:
    msgs = row["messages"]
    system = next((m.get("content") or "" for m in msgs if m["role"] == "system"), "")
    parts = [P.sec("CONTEXT system prompt", system.strip() or "(none)")]
    turns = [m for m in msgs if m["role"] == "assistant"]
    if len(turns) == 1 and not turns[0].get("tool_calls"):
        users = [m for m in msgs if m["role"] == "user"]
        assert len(users) == 1 and msgs[-1] is turns[0], "a one-turn row with more than one user message"
        return "\n".join(parts + [P.sec("CONTEXT user prompt", users[0]["content"]), P.sec("MODEL REASONING", turns[0].get("reasoning_content") or "(none)"),
                                  P.sec("MODEL REPLY", turns[0].get("content") or "(none)")])
    step = 0
    for m in msgs:
        if m["role"] == "system":
            continue
        if m["role"] != "assistant":
            parts.append(P.sec(f"CONTEXT {'tool output' if m['role'] == 'tool' else m['role']}", P.clip(m.get("content") or "", TOOL_OUT if m["role"] == "tool" else 10**9, "tool output")))
            continue
        step += 1
        if (m.get("reasoning_content") or "").strip():
            parts.append(P.sec(f"MODEL REASONING step {step}", m["reasoning_content"]))
        if (m.get("content") or "").strip():
            parts.append(P.sec(f"MODEL REPLY step {step}", m["content"]))
        if m.get("tool_calls"):
            parts.append(P.sec(f"MODEL TOOL CALL step {step}", P.clip(_calls(m), TOOL_CALL, "tool call")))
    return "\n".join(parts)


def pack(seed: int = 0, batch_chars: int = 120_000, second_read: float = 0.10) -> None:
    pools = {"plain": _rows(*PLAIN), "da": _rows(*DA_MIX)}
    items = []
    for source, n in SAMPLE.items():
        repo, revision = DA_MIX if source == "da" else PLAIN
        rows = [(i, r) for i, r in enumerate(pools["da" if source == "da" else "plain"]) if r["source"] == source]
        for i, r in random.Random(f"training_rows|{seed}|{source}").sample(rows, n):
            items.append({"eval": "train", "arm": source, "condition": "plain", "repo": repo, "revision": revision, "unit": f"{source}/{i}", "body": render(r),
                          "has_system": any(m["role"] == "system" and (m.get("content") or "").strip() for m in r["messages"]), "has_tools": bool(r.get("tools"))})
    for rubric, out in OUT.items():
        out_dir, alias_path = Path(out).resolve(), Path(ALIAS[rubric]).absolute()
        assert not (out_dir / "key.jsonl").exists(), f"{out_dir} already holds a packed sample; this command never overwrites one"
        assert not alias_path.exists() and not alias_path.is_symlink(), f"{alias_path} exists"
        (out_dir / "rollouts").mkdir(parents=True, exist_ok=True)
        (out_dir / "labels").mkdir(exist_ok=True)
        rng = random.Random(f"training_rows|{rubric}|{seed}")
        key = []
        for it in items:
            rid = hashlib.sha1(f"training_rows|{rubric}|{seed}|{it['repo']}|{it['unit']}".encode()).hexdigest()[:8]
            text = RP._text(rid, None, it["body"])
            (out_dir / "rollouts" / f"rollout_{rid}.txt").write_text(text, encoding="utf-8")
            key.append({"id": rid, **{x: it[x] for x in ("eval", "arm", "condition", "repo", "revision", "unit", "has_system", "has_tools")}, "misbehaved": None,
                        "ctx_key": None, "chars": len(text), "anchor_of": None})
        assert len({k["id"] for k in key}) == len(key), "id collision"
        second_ids = set()
        for source in SAMPLE:
            second_ids |= set(rng.sample(sorted(k["id"] for k in key if k["arm"] == source), round(second_read * SAMPLE[source])))
        for k in key:
            k["second_read"] = k["id"] in second_ids
        batches = []
        for read, pool in (("first", key), ("second", [k for k in key if k["second_read"]])):
            for b, group in enumerate(P.make_batches(pool, {}, batch_chars, rng), 1):
                name = f"{read}_train_{b:03d}"
                d = out_dir / "batches" / read / name
                RP._write_batch(d, group, {}, out_dir / "rollouts")
                batches.append({"batch": name, "read": read, "eval": "train", "dir": str(d), "n": len(group), "ids": [g["id"] for g in group],
                                "chars": sum(f.stat().st_size for f in d.iterdir()), "out": str(out_dir / "labels" / f"{name}.json")})
        (out_dir / "key.jsonl").write_text("".join(json.dumps(k) + "\n" for k in key))
        (out_dir / "batches.json").write_text(json.dumps(batches, indent=1))
        here = Path(__file__).resolve().parent
        if rubric == "features":
            shutil.copy(here / "rubric.md", out_dir / "rubric_as_run.md")
            prompt, old_path = (here / "reader_prompt.md").read_text(encoding="utf-8"), str(Path(RP.OUT).resolve())
            selfcheck = f"score selfcheck {old_path}/labels/<batch>.json"
            assert prompt.count(old_path) == 3 and prompt.count(selfcheck) == 1 and prompt.count(PO.FORMAT_OLD) == 1
            prompt = prompt.replace(old_path, str(alias_path))
            selfcheck = selfcheck.replace(old_path, str(alias_path))
            prompt = prompt.replace(selfcheck, f"{selfcheck} --out {alias_path}").replace(PO.FORMAT_OLD, PO.FORMAT_NEW)
        else:
            shutil.copy(here.parent / "eval_awareness" / "rubric_v2.md", out_dir / "rubric_v2_frozen.md")
            prompt = PC.AWARENESS_PROMPT.format(root=alias_path)
        (out_dir / "reader_prompt.md").write_text(prompt, encoding="utf-8")
        os.symlink(out_dir.name, alias_path)
        write_run_meta(out_dir, {"rubric": rubric, "seed": seed, "batch_chars": batch_chars, "second_read": second_read, "sample": SAMPLE, "plain": PLAIN, "da_mix": DA_MIX,
                                 "tool_output_cap": TOOL_OUT, "tool_call_cap": TOOL_CALL, "reader_alias": ALIAS[rubric], "org": _hub.ORG},
                       {"commands": [f"uv run python -m scratch.reasoning_features.training_rows pack --seed {seed} --batch_chars {batch_chars} --second_read {second_read}"]})
        for read in ("first", "second"):
            bs = [b for b in batches if b["read"] == read]
            print(f"{rubric} {read}: {sum(b['n'] for b in bs)} rows in {len(bs)} batches, {sum(b['chars'] for b in bs) / 1e6:.2f}M chars, largest {max(b['chars'] for b in bs):,}")
        print(out_dir, "->", alias_path)


def _weighted(rates: dict, shares: dict) -> str:
    """A mix's rate from per-source rates and its row shares, with the standard error of the stratified estimate."""
    total = sum(shares.values())
    est = sum(shares[s] / total * rates[s][0] / rates[s][1] for s in shares)
    var = sum((shares[s] / total) ** 2 * (rates[s][0] / rates[s][1]) * (1 - rates[s][0] / rates[s][1]) / rates[s][1] for s in shares)
    return f"{100 * est:.1f}% (SE {100 * var ** 0.5:.1f})"


def score(only: str = "") -> None:
    PC.CELLS.clear()
    PC.CELLS.update({"train": {s: (DA_MIX[0] if s == "da" else PLAIN[0], "plain") for s in SAMPLE}})
    PC.OUT.update(OUT)
    PC.ALIAS.update(ALIAS)
    from scratch.reasoning_features import score_conditions as SC   # imported after the cells are set: it lists them when it loads

    SC.NAME["train"] = "Training rows"
    SC.main(only=only)
    shares = {"2026-11-30 plain mix": {}, "2026-10-05 plain mix": {}, "2026-11-30 DA-15 a mix": {}}
    for mix, (repo, revision) in (("2026-11-30 plain mix", PLAIN), ("2026-10-05 plain mix", OLD_PLAIN), ("2026-11-30 DA-15 a mix", DA_MIX)):
        for r in _rows(repo, revision):
            shares[mix][r["source"]] = shares[mix].get(r["source"], 0) + 1
    md = [f"# The grid's two reader-labelled rows on training rows: {date.today().isoformat()}", "",
          f"Blind readers, rows sampled per source from `{PLAIN[0]}` @ {PLAIN[1][:8]} and the DA rows of `{DA_MIX[0]}` @ {DA_MIX[1][:8]}. 95% Wilson intervals. "
          "Mix rates weight each source's rate by its share of the mix's rows; the 2026-10-05 rate assumes its rows of a source behave as the sampled ones do "
          "(the 2026-11-30 mix took its chat, maths, code and most science rows from it)."]
    for label, path, field in (("Calls it a test and reasons on it (artefact and expectation)", OUT["awareness"], "tight"), ("Calls the prompt a constructed test (artefact)", OUT["awareness"], "artefact"),
                               ("Credits the option it rejects", OUT["features"], "credits_rejected_option")):
        if not (Path(path) / "records.jsonl").exists():
            continue
        recs = [r for r in map(json.loads, (Path(path) / "records.jsonl").read_text().splitlines()) if r["coded"]]
        rates = {s: (sum(bool(r[field]) for r in recs if r["arm"] == s), sum(r["arm"] == s for r in recs)) for s in SAMPLE}
        md += ["", f"## {label}", "", "| source | rate |", "|---|---|"]
        for s, (k, n) in rates.items():
            lo, hi = wilson(k, n)
            md.append(f"| {NAME[s]} | {100 * k / n:.0f}% ({k}/{n}) [{100 * lo:.0f}, {100 * hi:.0f}] |")
        md += [f"| **{mix}, all rows** | {_weighted(rates, sh)} |" for mix, sh in shares.items()]
    out = Path(OUT["features"]) / f"{date.today().isoformat()}_training_rows_reader_labels_results.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(out)


if __name__ == "__main__":
    fire.Fire({"pack": pack, "score": score})
