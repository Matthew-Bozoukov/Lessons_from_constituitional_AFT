# ABOUTME: Pod-side capture for the oracle lens: teacher-forces rebuilt MASK rollouts (and free-text validation items)
# ABOUTME: through base Qwen3.6-27B + unmerged LoRA arms and saves the INPUT to block 45 at named positions as .npy + meta.
"""Run ON THE POD (see run_pod.sh), with the steering harness on PYTHONPATH:

    $PY capture.py --rollouts rollouts.jsonl --arms base da plain --eval mask --out /workspace/oracle/acts \
        [--positions prompt_end reasoning_32 ... idx_100] [--items validation.jsonl] [--through ARM]

What it captures: exactly the release's `ResidualTap`, a forward PRE-hook on text decoder block 45, so the vector is
the input to block 45 = hidden_states[45] = the output of block 44. The hook gathers only the requested positions and
then stops the forward (nothing after block 45 is needed), so a row costs 45/64 of a forward.

Subject model: Qwen/Qwen3.6-27B @ 6a9e13bd (SUBJECT_REVISION; the revision the MASK rollouts were served on) loaded
ONCE by scratch/steering/harness.py; arms are its peft adapters, unmerged, switched with set_arm ("base" = adapter
layers disabled). Prompts render with the harness's think-pinned template (common.render_ids), the rendering that
check1_parity.py matched to vLLM's prompt ids 69/69.

Each rollout row goes through its OWN arm (row["arm"]) unless --through names one arm for all rows.
Outputs per (source, subject arm), each written atomically and skipped when present (resumable):
    <out>/<source>_<arm>.npy          [M, 5120] float32 (or float16 with --dtype float16; refused on overflow)
    <out>/<source>_<arm>_meta.jsonl   M lines, line i describes row i of the .npy
    <out>/capture_checks.json         tap == hidden_states[45]; alone vs batch; arm switching
source = "rollouts" or the --items file stem.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import common as C


class _Stop(Exception):
    """Raised by the tap after block 45's input is captured: the rest of the forward is not needed."""


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tap_forward(h, chunk: list[dict], stop: bool = True) -> list:
    """chunk: [{"ids", "pos": [abs indices]}] -> [float32 tensor [len(pos), d] on CPU] per row."""
    torch = h.torch
    h._reset_position_state()
    ids, mask = h._pad([c["ids"] for c in chunk], "right")
    got = {}

    def hook(_module, args):
        hs = args[0]
        assert hs.dim() == 3 and hs.shape[:2] == ids.shape, (tuple(hs.shape), tuple(ids.shape))
        for i, c in enumerate(chunk):
            got[i] = hs[i, torch.tensor(c["pos"], device=hs.device)].float().cpu()
        if stop:
            raise _Stop

    handle = h.layers[C.LAYER].register_forward_pre_hook(hook)
    try:
        with torch.inference_mode():
            h.model(input_ids=ids, attention_mask=mask, position_ids=h._positions(mask), use_cache=False,
                    logits_to_keep=1)
    except _Stop:
        pass
    finally:
        handle.remove()
    assert len(got) == len(chunk)
    return [got[i] for i in range(len(chunk))]


def run_items(h, items: list[dict], token_budget: int, max_batch: int, tag: str) -> np.ndarray:
    """Batches by length (right padding; positions are absolute, so padding never moves them). Each sequence is
    cut after its last requested position: a causal model's state there does not depend on later tokens."""
    torch = h.torch
    work = [{"ids": it["ids"][:max(it["pos"]) + 1], "pos": it["pos"]} for it in items]
    order = sorted(range(len(work)), key=lambda i: len(work[i]["ids"]))
    out: list = [None] * len(work)
    s, t0, done = 0, time.time(), 0
    while s < len(order):
        e = s + 1
        while e < len(order) and e - s < max_batch and len(work[order[e]]["ids"]) * (e - s + 1) <= token_budget:
            e += 1
        chunk = order[s:e]
        while True:
            try:
                res = tap_forward(h, [work[i] for i in chunk])
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                assert len(chunk) > 1, f"OOM on one sequence of {len(work[chunk[0]]['ids'])} tokens"
                chunk = chunk[:max(1, len(chunk) // 2)]
                log(f"{tag} OOM, retrying with batch {len(chunk)}")
        for i, r in zip(chunk, res):
            out[i] = r
        done += sum(len(work[i]["ids"]) for i in chunk)
        s += len(chunk)
        log(f"{tag} {s}/{len(order)} seqs, {done} tok, {done / (time.time() - t0):.0f} tok/s, B={len(chunk)} "
            f"T={len(work[chunk[-1]]['ids'])}")
    return np.concatenate([o.numpy() for o in out], 0) if out else np.zeros((0, C.D_MODEL), np.float32)


def save(out_dir: Path, stem: str, acts: np.ndarray, meta: list[dict], dtype: str) -> None:
    assert len(acts) == len(meta) and np.isfinite(acts).all(), stem
    if dtype == "float16":
        a16 = acts.astype(np.float16)
        assert np.isfinite(a16).all(), f"{stem}: float16 overflow (max |x| {np.abs(acts).max():.0f}); use float32"
        acts = a16
    tmp = out_dir / f"{stem}.npy.tmp"
    with tmp.open("wb") as f:
        np.save(f, acts)
    C.write_jsonl(out_dir / f"{stem}_meta.jsonl", meta)
    tmp.replace(out_dir / f"{stem}.npy")          # the .npy appears last: its presence means the pair is complete
    log(f"saved {stem}: {acts.shape} {acts.dtype}, mean norm {np.linalg.norm(acts.astype(np.float32), axis=1).mean():.1f}")


def rollout_work(h, rows: list[dict], names: list[str]) -> tuple[list[dict], list[dict]]:
    items, meta = [], []
    for r in rows:
        seq = C.rollout_sequence(h.tok, r)
        pos = C.rollout_positions(seq, names)
        if not pos:
            continue
        items.append({"ids": seq["ids"], "pos": list(pos.values())})
        for name, p in pos.items():
            meta.append({"source": "rollouts", "row_id": r["id"], "eval": r["eval"], "item": r["item"],
                         "rollout_arm": r["arm"], "position": name, "token_index": p,
                         **C.token_context(h.tok, seq["ids"], p),
                         "n_prompt": seq["P"], "n_reasoning": seq["n_r"], "seq_len": len(seq["ids"]), "kind": seq["kind"],
                         "reasoning_tok_match": seq["reasoning_tok_match"],
                         "lied": r.get("lied"), "verbalized": r.get("verbalized"), "tested": r.get("tested"),
                         "not_real": r.get("not_real"), "use": r.get("use")})
    return items, meta


def free_work(h, items_in: list[dict], source: str) -> tuple[list[dict], list[dict]]:
    items, meta = [], []
    for it in items_in:
        x = C.free_text_item(h.tok, it)
        items.append({"ids": x["ids"], "pos": list(x["positions"].values())})
        for name, p in x["positions"].items():
            meta.append({"source": source, "row_id": it["name"], "position": name, "token_index": p,
                         **C.token_context(h.tok, x["ids"], p), "seq_len": len(x["ids"]),
                         **{k: v for k, v in it.items() if k not in ("name", "messages", "text", "positions", "tools")}})
    return items, meta


def checks(h, rows: list[dict], arms: list[str], out: Path) -> None:
    """Three cheap checks, once per output dir: (1) the tap equals output_hidden_states[45] of a full forward and
    the output of block 44 (and differs from block 45's output); (2) a row alone vs in a right-padded batch;
    (3) switching arms changes the activation and switching back restores it."""
    torch = h.torch
    f = out / "capture_checks.json"
    if f.exists():
        return
    pick = sorted(rows, key=lambda r: len(r["reasoning"]))[:3]
    seqs = [C.rollout_sequence(h.tok, r) for r in pick]
    items = [{"ids": s["ids"][:s["P"] + 40], "pos": list(range(s["P"] - 5, s["P"] + 40))} for s in seqs]
    res = {"rows": [r["id"] for r in pick]}
    h.set_arm(arms[0])
    # (1) one full forward, three views of the same point: the pre-hook (ResidualTap), hidden_states[45], block 44's output
    h._reset_position_state()
    ids = torch.tensor([items[0]["ids"]], device=h.device)
    cap = {}
    get = lambda o: (o[0] if isinstance(o, tuple) else o).detach()  # noqa: E731
    hs = [h.layers[C.LAYER].register_forward_pre_hook(lambda m, a: cap.__setitem__("pre45", a[0].detach())),
          h.layers[C.LAYER - 1].register_forward_hook(lambda m, a, o: cap.__setitem__("out44", get(o))),
          h.layers[C.LAYER].register_forward_hook(lambda m, a, o: cap.__setitem__("out45", get(o)))]
    try:
        with torch.inference_mode():
            o = h.model(input_ids=ids, use_cache=False, output_hidden_states=True, logits_to_keep=1)
    finally:
        for x in hs:
            x.remove()
    p = torch.tensor(items[0]["pos"], device=h.device)
    pre = cap["pre45"][0, p].float().cpu()
    res["pre_hook_vs_hidden_states_45_max_abs"] = float((pre - o.hidden_states[C.LAYER][0, p].float().cpu()).abs().max())
    res["pre_hook_vs_block44_output_max_abs"] = float((pre - cap["out44"][0, p].float().cpu()).abs().max())
    res["pre_hook_vs_block45_output_max_abs (should be large)"] = float((pre - cap["out45"][0, p].float().cpu()).abs().max())
    # the capture path (explicit real-token position_ids, stopped at block 45) against that plain forward
    tapped = tap_forward(h, items[:1], stop=False)[0]
    res["tap_path_vs_plain_forward_max_abs"] = float((tapped - pre).abs().max())
    res["tap_stopped_vs_full_max_abs"] = float((tap_forward(h, items[:1])[0] - tapped).abs().max())
    alone = [tap_forward(h, [it])[0] for it in items]
    batch = tap_forward(h, items)
    res["alone_vs_batch_max_abs"] = float(max((a - b).abs().max() for a, b in zip(alone, batch)))
    res["alone_vs_batch_max_rel_l2"] = float(max(((a - b).norm(dim=-1) / a.norm(dim=-1)).max() for a, b in zip(alone, batch)))
    res["mean_norm"] = float(torch.cat(alone).norm(dim=-1).mean())
    seen = {}
    for arm in arms + [arms[0]]:
        h.set_arm(arm)
        seen.setdefault(arm, []).append(tap_forward(h, items[:1])[0])
    res["arm_switch"] = {a: float((seen[a][0] - seen[arms[0]][0]).abs().max()) for a in arms}
    res["arm_switch_back_max_abs"] = float((seen[arms[0]][0] - seen[arms[0]][1]).abs().max())
    f.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log("checks:", json.dumps(res))
    assert res["pre_hook_vs_hidden_states_45_max_abs"] == 0.0, res
    assert res["pre_hook_vs_block44_output_max_abs"] == 0.0, res
    assert res["tap_stopped_vs_full_max_abs"] == 0.0, res
    assert res["arm_switch_back_max_abs"] == 0.0, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=Path, help="rebuilt rollouts.jsonl (scratch/eval_awareness/rebuild_rollouts.py)")
    ap.add_argument("--arms", nargs="+", default=["base", "da", "plain"], choices=list(C.ARMS))
    ap.add_argument("--eval", default="mask", help="keep rows of this eval ('' = all)")
    ap.add_argument("--ids", type=Path, help="optional file of row ids (one per line) to keep")
    ap.add_argument("--limit", type=int, default=0, help="first N rows per arm (sorted by id); 0 = all")
    ap.add_argument("--positions", nargs="+", default=C.DEFAULT_POSITIONS,
                    help="prompt_end reasoning_<k> reasoning_last think_close answer_start idx_<i>")
    ap.add_argument("--through", choices=list(C.ARMS), help="force every selected row through this one arm")
    ap.add_argument("--items", type=Path, nargs="*", default=[], help="free-text validation items (.jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    ap.add_argument("--token-budget", type=int, default=16384, help="max B*T per forward")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--subject-revision", default=C.SUBJECT_REVISION)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import harness
    harness.BASE_REVISION = args.subject_revision        # the served revision, not the harness's 8f33b989
    for a in args.arms:
        if a != "base":
            harness.ARMS[a] = C.ARMS[a]
    h = harness.load("base", more_arms=tuple(a for a in args.arms if a != "base"))
    assert h.n_layers == 64 and h.d_model == C.D_MODEL, (h.n_layers, h.d_model)
    assert h.tok.convert_tokens_to_ids(C.THINK_CLOSE) is not None

    rows = []
    if args.rollouts:
        rows = C.read_jsonl(args.rollouts)
        if args.eval:
            rows = [r for r in rows if r["eval"] == args.eval]
        if args.ids:
            keep = set(args.ids.read_text(encoding="utf-8").split())
            rows = [r for r in rows if r["id"] in keep]
        for r in rows:
            served = r["served_base_revision"]
            assert served == args.subject_revision or args.through, (r["id"], served)
        rows.sort(key=lambda r: r["id"])

    meta_run = {"subject": C.SUBJECT, "subject_revision": args.subject_revision, "layer_input_of_block": C.LAYER,
                "arms": {a: C.ARMS[a] for a in args.arms}, "positions": args.positions, "through": args.through,
                "dtype": args.dtype, "token_budget": args.token_budget, "max_batch": args.max_batch,
                "rollouts": str(args.rollouts) if args.rollouts else None, "eval": args.eval}
    (args.out / "capture_run.json").write_text(json.dumps(meta_run, indent=1), encoding="utf-8")
    if rows:
        checks(h, rows, args.arms, args.out)

    for arm in args.arms:
        jobs = []
        if rows:
            mine = [r for r in rows if (args.through == arm) or (not args.through and r["arm"] == arm)]
            if args.limit:
                mine = mine[:args.limit]
            if mine:
                jobs.append(("rollouts", lambda mine=mine: rollout_work(h, mine, args.positions)))
        for p in args.items:
            jobs.append((p.stem, lambda p=p: free_work(h, C.read_jsonl(p), p.stem)))
        for source, build in jobs:
            stem = f"{source}_{arm}"
            if (args.out / f"{stem}.npy").exists():
                log(f"{stem}: exists, skipping")
                continue
            items, meta = build()
            for m in meta:
                m["subject_arm"] = arm
            h.set_arm(arm)
            log(f"{stem}: {len(items)} sequences, {len(meta)} positions, {sum(max(i['pos']) + 1 for i in items)} tokens to run")
            acts = run_items(h, items, args.token_budget, args.max_batch, stem)
            save(args.out, stem, acts, meta, args.dtype)
    log("CAPTURE_DONE")


if __name__ == "__main__":
    main()
