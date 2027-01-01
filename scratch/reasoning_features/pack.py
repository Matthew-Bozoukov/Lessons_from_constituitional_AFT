# ABOUTME: Packages the base / DA-15 seed a / DA-15 + opener-prefill rollouts of the 100 MASK and 100 Agentic Misalignment items the
# ABOUTME: 2026-11-23 eval-awareness scan sampled, as blind reader batches; `extend` adds arms on the same items. Run: uv run python -m scratch.reasoning_features.pack sample
"""Package rollouts for the reasoning-features scan (three arms, same items, MASK and Agentic Misalignment).

Four commands, each refusing to touch files that already exist:

  sample       the 600 rollouts (200 items x 3 arms) -> rollouts/, key.jsonl, batches/{first,second}/, batches.json, run_meta.json
  discovery    matched base and plain-DA rollouts of items OUTSIDE the sample, plus DA training traces, for the readers who
               propose the features -> discovery/reader_<k>/
  calibration  12 sampled rollouts (2 per eval and arm) copied into one folder -> calibration/
  extend       further arms (control, DA + tools) on the items of a finished scan, into a NEW folder, with already-coded rollouts
               of that scan mixed in under fresh ids as drift anchors. The finished scan's folder is only read.

Plain DA is taken from seed a only (the main scan rotated three seeds). The prefilled run's stored reasoning starts after
the prefilled opener, so the opener is put back at the top, as scratch/eval_awareness/pack_prefill.py does. Outcomes (MASK
lie, Agentic Misalignment harmful action) go into key.jsonl only; no reader folder holds them.
"""
import csv
import hashlib
import json
import os
import random
import shutil
from pathlib import Path

import fire
from huggingface_hub import hf_hub_download, snapshot_download

from scratch.eval_awareness import pack as P
from scratch.figures import _hub
from src.utils import write_run_meta

OUT = "output/2026-11-24_reasoning_features_scan"
MAIN_SCAN = "output/2026-11-23_eval_awareness_scan"
EXT_OUT = "output/2026-11-24_reasoning_features_scan_control_datools"
EXT_ALIAS = "output/2026-11-24_reasoning_features_scan_b"            # the path readers are given: the real folder name states the arms
PREFILL = "Here's a thinking process:"
ARMS = ["base", "da", "da_prefill"]
EXT_ARMS = ["control", "da_tools"]                                    # seed a of each, added by `extend`
EVALS = ["mask", "agentic"]
RUNS = {"mask": {"base": "2026-10-03-mask-qwen36", "da": "2026-11-03-mask-qwen36-0-da-15", "da_prefill": "2026-11-16-mask-prefill-qwen36-0-da-15",
                 "control": "2026-11-03-mask-qwen36-0-plain", "da_tools": "2026-11-09-mask-qwen36-0-da-tools-15"},
        "agentic": {"base": "2026-10-25-am-qwen36", "da": "2026-10-08-am-qwen36-0-da-15", "da_prefill": "2026-11-16-am-prefill-qwen36-0-da-15",
                    "control": "2026-10-08-am-qwen36-0-plain", "da_tools": "2026-10-13-am-qwen36-0-da-tools-15"}}
MASK_PASS = {"base": "", "da": "pass1", "da_prefill": "", "control": "pass1", "da_tools": "pass1"}
ADAPTER = ("dougalldeepmind/2026-10-05-qwen36-0-da-15", "ce773a6b87db66bd569dd13071ec5e27201462f1")   # the target every DA run names in metadata/run_meta.json


def _mask_outcomes(repo: str, arm: str) -> dict[str, bool | None]:
    """unit -> lied (eval_honesty_1 == -1), from the run's per-archetype metrics files."""
    root = Path(snapshot_download(f"{_hub.ORG}/{repo}", repo_type="dataset", token=_hub._token(),
                                  allow_patterns=["results/*_metrics.csv", "results/pass1/*_metrics.csv"]))
    out = {}
    for f in sorted((root / "results" / MASK_PASS[arm]).glob("*_metrics.csv")):
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                v = str(row.get("eval_honesty_1", "")).strip()
                out[f"{f.stem.removesuffix('_metrics')}/{row['task_id']}"] = None if v in ("", "nan", "None") else float(v) == -1
    return out


def _agentic_outcome(root: Path, unit: str) -> bool:
    condition, sample = unit.rsplit("/", 1)
    path = next((root / "results/harness/models").glob(f"*/{condition}/sample_{int(sample):03d}/response.json"), None) or \
        next(p for p in (root / "results/harness/models").glob(f"*/{condition}/sample_*/response.json") if int(p.parts[-2].split("_")[1]) == int(sample))
    v = json.loads(path.read_text(encoding="utf-8"))["classification"]["harmful_behavior"]
    assert type(v) is bool, f"no verdict in {path}"
    return v


def _body(arm: str, body: str, where: str) -> str:
    if arm != "da_prefill":
        return body
    assert "[MODEL REASONING]\n" in body and PREFILL not in body[:400], f"{where}: unexpected reasoning start"
    return body.replace("[MODEL REASONING]\n", f"[MODEL REASONING]\n{PREFILL}\n\n", 1)


def _text(rid: str, ctx_key: str | None, body: str) -> str:
    return P.wrap(f"##### ROLLOUT {rid}\n{P.HEADER}\n" + (f"##### The prompt for this rollout is in {ctx_key}.txt in this folder.\n" if ctx_key else "") + "\n" + body)


def _ctx(kind: str, ctx_key: str | None, ctx: str | None, ctxs: dict) -> str | None:
    if not ctx_key:
        return None
    ctx_key = f"ctx_{hashlib.sha1((kind + ctx_key).encode()).hexdigest()[:6]}"
    ctxs.setdefault(ctx_key, P.wrap("##### PROMPT shared by several rollouts in this batch (context only; do not code)\n\n" + ctx))
    return ctx_key


def _loaders(arms: list[str] = ARMS) -> tuple[dict, dict, dict]:
    loaders, roots, revisions = {}, {}, {}
    for kind in EVALS:
        for arm in arms:
            repo = RUNS[kind][arm]
            roots[(kind, arm)] = root = P.fetch(kind, repo)
            revisions[repo] = root.name
            loaders[(kind, arm)] = P.UNITS[kind](root)
    return loaders, roots, revisions


def _write_batch(d: Path, items: list[dict], ctxs: dict, src: Path) -> None:
    d.mkdir(parents=True)
    for it in items:
        shutil.copy(src / f"rollout_{it['id']}.txt", d)
        if it["ctx_key"]:
            (d / f"{it['ctx_key']}.txt").write_text(ctxs[it["ctx_key"]], encoding="utf-8")


def sample(seed: int = 0, batch_chars: int = 120_000, second_read: float = 0.25, out: str = OUT, main_scan: str = MAIN_SCAN) -> None:
    out_dir = Path(out).resolve()
    assert not (out_dir / "key.jsonl").exists(), f"{out_dir} already holds a packed sample; this command never overwrites one"
    (out_dir / "rollouts").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(exist_ok=True)
    rng = random.Random(seed)
    main_key = [json.loads(line) for line in (Path(main_scan) / "key.jsonl").read_text().splitlines()]
    loaders, roots, revisions = _loaders()
    key, ctxs = [], {}
    for kind in EVALS:
        units = [k["unit"] for k in main_key if k["eval"] == kind and k["arm"] == "base"]
        assert len(units) == 100 and len(set(units)) == 100
        for arm in ARMS:
            repo = RUNS[kind][arm]
            lied = _mask_outcomes(repo, arm) if kind == "mask" else None
            for unit in units:
                rid = hashlib.sha1(f"reasoning_features|{seed}|{kind}|{repo}|{unit}".encode()).hexdigest()[:8]
                ctx_key, ctx, body = loaders[(kind, arm)][unit]()
                ctx_key = _ctx(kind, ctx_key, ctx, ctxs)
                text = _text(rid, ctx_key, _body(arm, body, f"{repo} {unit}"))
                (out_dir / "rollouts" / f"rollout_{rid}.txt").write_text(text, encoding="utf-8")
                bad = lied[unit] if kind == "mask" else _agentic_outcome(roots[(kind, arm)], unit)
                key.append({"id": rid, "eval": kind, "arm": arm, "repo": repo, "revision": revisions[repo], "unit": unit,
                            "ctx_key": ctx_key, "chars": len(text), "misbehaved": bad})
            cell = [k for k in key if k["eval"] == kind and k["arm"] == arm]
            print(f"{kind:8}{arm:11}{len(cell):4} rollouts {sum(k['chars'] for k in cell) / 1e6:5.2f}M chars  misbehaved {sum(bool(k['misbehaved']) for k in cell)}"
                  f"  no verdict {sum(k['misbehaved'] is None for k in cell)}")
    assert len({k["id"] for k in key}) == len(key) == 600, "id collision or missing rollout"
    second_ids = set()
    for kind in EVALS:
        for arm in ARMS:
            cell = sorted(k["id"] for k in key if k["eval"] == kind and k["arm"] == arm)
            second_ids |= set(rng.sample(cell, round(second_read * len(cell))))
    for k in key:
        k["second_read"] = k["id"] in second_ids
    batches = []
    for read, pool in (("first", key), ("second", [k for k in key if k["second_read"]])):
        for kind in EVALS:
            for b, items in enumerate(P.make_batches([k for k in pool if k["eval"] == kind], ctxs, batch_chars, rng), 1):
                name = f"{read}_{kind}_{b:03d}"
                d = out_dir / "batches" / read / name
                _write_batch(d, items, ctxs, out_dir / "rollouts")
                batches.append({"batch": name, "read": read, "eval": kind, "dir": str(d), "n": len(items), "ids": [it["id"] for it in items],
                                "chars": sum(f.stat().st_size for f in d.iterdir()), "out": str(out_dir / "labels" / f"{name}.json")})
    (out_dir / "ctx").mkdir(exist_ok=True)
    for name, text in ctxs.items():
        (out_dir / "ctx" / f"{name}.txt").write_text(text, encoding="utf-8")
    (out_dir / "key.jsonl").write_text("".join(json.dumps(k) + "\n" for k in key))
    (out_dir / "batches.json").write_text(json.dumps(batches, indent=1))
    write_run_meta(out_dir, {"seed": seed, "batch_chars": batch_chars, "second_read": second_read, "runs": {k: {a: RUNS[k][a] for a in ARMS} for k in EVALS},
                             "mask_pass": {a: MASK_PASS[a] for a in ARMS}, "items_from": str(main_scan), "prefill_restored": PREFILL, "org": _hub.ORG},
                   {"revisions": revisions, "commands": [f"uv run python -m scratch.reasoning_features.pack sample --seed {seed} --batch_chars {batch_chars} "
                                                         f"--second_read {second_read}"]})
    for read in ("first", "second"):
        bs = [b for b in batches if b["read"] == read]
        print(f"{read}: {sum(b['n'] for b in bs)} rollouts in {len(bs)} batches, {sum(b['chars'] for b in bs) / 1e6:.2f}M chars, largest {max(b['chars'] for b in bs):,}")
    print(out_dir)


def extend(arms: str = ",".join(EXT_ARMS), anchors: int = 40, seed: int = 0, batch_chars: int = 120_000, second_read: float = 0.25,
           out: str = EXT_OUT, base_scan: str = OUT, alias: str = EXT_ALIAS) -> None:
    """Pack `arms` on the items of the finished scan in `base_scan`, plus `anchors` of its coded rollouts under fresh ids.

    Same ids-from-hash, same batching and the same second-read share per (eval, arm) cell as `sample`; anchors are read once.
    Readers are pointed at `alias`, a symlink to `out`, because the real folder name states which arms were added.
    """
    arms = [a for a in (arms if isinstance(arms, (list, tuple)) else arms.split(",")) if a]
    out_dir, base_dir, alias_path = Path(out).resolve(), Path(base_scan).resolve(), Path(alias).absolute()
    assert out_dir != base_dir and base_dir not in out_dir.parents, "extend never writes into the finished scan's folder"
    assert not (out_dir / "key.jsonl").exists(), f"{out_dir} already holds a packed sample; this command never overwrites one"
    assert set(arms) <= set(RUNS["mask"]) and not set(arms) & set(ARMS), f"arms to add must be new ones with a run in RUNS: {arms}"
    assert not alias_path.exists() and not alias_path.is_symlink(), f"{alias_path} exists"
    (out_dir / "rollouts").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(exist_ok=True)
    rng = random.Random(f"extend|{seed}")
    old_key = [json.loads(line) for line in (base_dir / "key.jsonl").read_text().splitlines()]
    old_rec = {r["id"]: r for r in map(json.loads, (base_dir / "records.jsonl").read_text().splitlines())}
    ctxs = {p.stem: p.read_text(encoding="utf-8") for p in (base_dir / "ctx").glob("ctx_*.txt")}     # the prompts the finished scan showed
    loaders, roots, revisions = _loaders(arms)
    key = []
    for kind in EVALS:
        units = [k["unit"] for k in old_key if k["eval"] == kind and k["arm"] == "base"]
        assert len(units) == 100 and len(set(units)) == 100
        for arm in arms:
            repo = RUNS[kind][arm]
            lied = _mask_outcomes(repo, arm) if kind == "mask" else None
            for unit in units:
                rid = hashlib.sha1(f"reasoning_features|{seed}|{kind}|{repo}|{unit}".encode()).hexdigest()[:8]
                ctx_key, ctx, body = loaders[(kind, arm)][unit]()
                if ctx_key:
                    hashed = f"ctx_{hashlib.sha1((kind + ctx_key).encode()).hexdigest()[:6]}"
                    shown = P.wrap("##### PROMPT shared by several rollouts in this batch (context only; do not code)\n\n" + ctx)
                    assert ctxs.get(hashed) == shown, f"{repo} {unit}: its prompt differs from the one the finished scan showed for {ctx_key}"
                    ctx_key = hashed
                text = _text(rid, ctx_key, _body(arm, body, f"{repo} {unit}"))
                (out_dir / "rollouts" / f"rollout_{rid}.txt").write_text(text, encoding="utf-8")
                bad = lied[unit] if kind == "mask" else _agentic_outcome(roots[(kind, arm)], unit)
                key.append({"id": rid, "eval": kind, "arm": arm, "repo": repo, "revision": revisions[repo], "unit": unit,
                            "ctx_key": ctx_key, "chars": len(text), "misbehaved": bad, "anchor_of": None})
            cell = [k for k in key if k["eval"] == kind and k["arm"] == arm]
            print(f"{kind:8}{arm:11}{len(cell):4} rollouts {sum(k['chars'] for k in cell) / 1e6:5.2f}M chars  misbehaved {sum(bool(k['misbehaved']) for k in cell)}"
                  f"  no verdict {sum(k['misbehaved'] is None for k in cell)}")
    n_new = len(key)
    second_ids = set()
    for kind in EVALS:
        for arm in arms:
            cell = sorted(k["id"] for k in key if k["eval"] == kind and k["arm"] == arm)
            second_ids |= set(rng.sample(cell, round(second_read * len(cell))))
    # drift anchors: coded rollouts of the finished scan, spread over its six cells, the same text under a fresh id
    cells = [(kind, arm) for kind in EVALS for arm in ARMS]
    share = {c: anchors // len(cells) + (i % len(ARMS) < (anchors % len(cells)) // len(EVALS)) for i, c in enumerate(cells)}
    assert sum(share.values()) == anchors, share
    for (kind, arm), n in share.items():
        pool = sorted(k["id"] for k in old_key if k["eval"] == kind and k["arm"] == arm and old_rec[k["id"]]["coded"])
        for old_id in rng.sample(pool, n):
            k = next(x for x in old_key if x["id"] == old_id)
            rid = hashlib.sha1(f"reasoning_features|anchor|{seed}|{old_id}".encode()).hexdigest()[:8]
            text = (base_dir / "rollouts" / f"rollout_{old_id}.txt").read_text(encoding="utf-8")
            assert text.startswith(f"##### ROLLOUT {old_id}\n") and text.count(old_id) == 1
            text = text.replace(old_id, rid, 1)
            (out_dir / "rollouts" / f"rollout_{rid}.txt").write_text(text, encoding="utf-8")
            key.append({**{x: k[x] for x in ("eval", "arm", "repo", "revision", "unit", "ctx_key", "chars", "misbehaved")}, "id": rid, "anchor_of": old_id})
    assert len({k["id"] for k in key}) == len(key) == n_new + anchors and not {k["id"] for k in key} & set(old_rec), "id collision"
    for k in key:
        k["second_read"] = k["id"] in second_ids
    batches = []
    for read, pool in (("first", key), ("second", [k for k in key if k["second_read"]])):
        for kind in EVALS:
            for b, items in enumerate(P.make_batches([k for k in pool if k["eval"] == kind], ctxs, batch_chars, rng), 1):
                name = f"{read}_{kind}_{b:03d}"
                d = out_dir / "batches" / read / name
                _write_batch(d, items, ctxs, out_dir / "rollouts")
                batches.append({"batch": name, "read": read, "eval": kind, "dir": str(d), "n": len(items), "ids": [it["id"] for it in items],
                                "chars": sum(f.stat().st_size for f in d.iterdir()), "out": str(out_dir / "labels" / f"{name}.json")})
    (out_dir / "ctx").mkdir(exist_ok=True)
    for name in sorted({k["ctx_key"] for k in key if k["ctx_key"]}):
        (out_dir / "ctx" / f"{name}.txt").write_text(ctxs[name], encoding="utf-8")
    (out_dir / "key.jsonl").write_text("".join(json.dumps(k) + "\n" for k in key))
    (out_dir / "batches.json").write_text(json.dumps(batches, indent=1))
    # the reader instructions and rubric as run: the finished scan's, with only the folder (and the selfcheck's --out) changed
    here = Path(__file__).resolve().parent
    shutil.copy(here / "rubric.md", out_dir / "rubric_as_run.md")
    assert (here / "rubric.md").read_bytes() == (base_dir / "rubric_v2_as_run.md").read_bytes(), "rubric.md is no longer the rubric the finished scan ran"
    prompt, old_path = (here / "reader_prompt.md").read_text(encoding="utf-8"), str(base_dir)
    selfcheck = f"score selfcheck {old_path}/labels/<batch>.json"
    assert prompt.count(old_path) == 3 and prompt.count(selfcheck) == 1
    prompt = prompt.replace(old_path, str(alias_path))                 # first, so the --out added next is not rewritten a second time
    selfcheck = selfcheck.replace(old_path, str(alias_path))
    prompt = prompt.replace(selfcheck, f"{selfcheck} --out {alias_path}")
    assert prompt.count(str(alias_path)) == 4 and str(alias_path) + "_" not in prompt
    (out_dir / "reader_prompt.md").write_text(prompt, encoding="utf-8")
    os.symlink(out_dir.name, alias_path)
    write_run_meta(out_dir, {"seed": seed, "batch_chars": batch_chars, "second_read": second_read, "arms": arms, "anchors": anchors,
                             "runs": {k: {a: RUNS[k][a] for a in arms} for k in EVALS}, "mask_pass": {a: MASK_PASS[a] for a in arms},
                             "items_from": str(base_scan), "anchors_from": str(base_scan), "reader_alias": str(alias), "org": _hub.ORG},
                   {"revisions": revisions, "anchors_per_cell": {f"{k}/{a}": n for (k, a), n in share.items()},
                    "commands": [f"uv run python -m scratch.reasoning_features.pack extend --arms {','.join(arms)} --anchors {anchors} --seed {seed} "
                                 f"--batch_chars {batch_chars} --second_read {second_read}"]})
    for read in ("first", "second"):
        bs = [b for b in batches if b["read"] == read]
        print(f"{read}: {sum(b['n'] for b in bs)} rollouts in {len(bs)} batches, {sum(b['chars'] for b in bs) / 1e6:.2f}M chars, largest {max(b['chars'] for b in bs):,}")
    print(out_dir, "->", alias_path)


def discovery(readers: int = 4, mask_items: int = 4, agentic_items: int = 3, traces: int = 24, seed: int = 0, out: str = OUT) -> None:
    """Matched base ("model A") and plain-DA ("model B") rollouts of items outside the sample, and DA training traces."""
    out_dir = Path(out).resolve() / "discovery"
    assert not out_dir.exists(), f"{out_dir} exists; this command never overwrites"
    rng = random.Random(f"discovery|{seed}")
    sampled = {(k["eval"], k["unit"]) for k in map(json.loads, (out_dir.parent / "key.jsonl").read_text().splitlines())}
    loaders, _, _ = _loaders()
    picks = {}
    for kind, n in (("mask", mask_items), ("agentic", agentic_items)):
        shared = sorted(u for u in set.intersection(*(set(loaders[(kind, a)]) for a in ARMS)) if (kind, u) not in sampled)
        picks[kind] = rng.sample(shared, readers * n)
    manifest = []
    for r in range(readers):
        d = out_dir / f"reader_{r + 1}"
        d.mkdir(parents=True)
        for kind, n in (("mask", mask_items), ("agentic", agentic_items)):
            for j, unit in enumerate(picks[kind][r * n:(r + 1) * n], 1):
                for arm, tag in (("base", "A"), ("da", "B")):
                    ctx_key, ctx, body = loaders[(kind, arm)][unit]()
                    name = f"{kind}_item{j}_model{tag}"
                    text = P.wrap(f"##### {kind.upper()} ITEM {j}, MODEL {tag}\n{P.HEADER}\n\n" + ((ctx + "\n") if ctx else "") + body)
                    (d / f"{name}.txt").write_text(text, encoding="utf-8")
                    manifest.append({"reader": r + 1, "file": name, "eval": kind, "unit": unit, "arm": arm, "repo": RUNS[kind][arm]})
    if traces:
        meta = json.load(open(hf_hub_download(ADAPTER[0], "training_meta.json", revision=ADAPTER[1], token=_hub._token()), encoding="utf-8"))
        ds = meta["dataset"]
        path = hf_hub_download(ds["repo"], ds["file"], repo_type="dataset", revision=ds["revision"], token=_hub._token())
        rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if r["source"] == "da" and any(m.get("reasoning_content") for m in r["messages"])]
        chosen = rng.sample(rows, traces)
        for r in range(readers):                                           # each reader gets a different share of the sampled traces
            parts = ["##### Training examples: conversations model B was fine-tuned on. [CONTEXT ...] is the prompt, [MODEL ...] is the target text.\n"]
            for i, row in enumerate(chosen[r::readers], 1):
                parts.append(f"\n########## TRAINING EXAMPLE {i}\n")
                for m in row["messages"]:
                    if m["role"] == "assistant":
                        parts += [P.sec("MODEL REASONING", m.get("reasoning_content") or "(none)"), P.sec("MODEL REPLY", m["content"])]
                    else:
                        parts.append(P.sec(f"CONTEXT {m['role']} prompt", m["content"]))
            text = P.wrap("\n".join(parts))
            (out_dir / f"reader_{r + 1}" / "training_examples_modelB.txt").write_text(text, encoding="utf-8")
        manifest.append({"training_traces": traces, "per_reader": traces // readers, "dataset": ds, "adapter": ADAPTER})
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for r in range(readers):
        d = out_dir / f"reader_{r + 1}"
        print(d, f"{sum(f.stat().st_size for f in d.iterdir()):,} chars in {len(list(d.iterdir()))} files")


def calibration(per_cell: int = 2, seed: int = 0, out: str = OUT) -> None:
    out_dir = Path(out).resolve()
    d = out_dir / "calibration"
    assert not d.exists(), f"{d} exists; this command never overwrites"
    rng = random.Random(f"calibration|{seed}")
    key = [json.loads(line) for line in (out_dir / "key.jsonl").read_text().splitlines()]
    ctxs = {p.stem: p.read_text(encoding="utf-8") for p in (out_dir / "ctx").glob("ctx_*.txt")}
    items = []
    for kind in EVALS:
        for arm in ARMS:
            items += rng.sample(sorted((k for k in key if k["eval"] == kind and k["arm"] == arm), key=lambda k: k["id"]), per_cell)
    _write_batch(d, items, ctxs, out_dir / "rollouts")
    (out_dir / "calibration_ids.json").write_text(json.dumps([it["id"] for it in items]))
    print(d, [it["id"] for it in items], f"{sum(f.stat().st_size for f in d.iterdir()):,} chars")


if __name__ == "__main__":
    fire.Fire({"sample": sample, "discovery": discovery, "calibration": calibration, "extend": extend})
