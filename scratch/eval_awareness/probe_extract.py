# ABOUTME: Pod-side extraction for the 2026-12-02 eval-awareness probe: pooled residual activations (all 64 layers) for
# ABOUTME: the contrast prompts, baseline generations and teacher-forced MASK rollouts. Run: $PY probe_extract.py all
"""Runs ON THE POD with the steering harness snapshot (scratch/steering/harness.py copied to /workspace/steering):

    source /workspace/steering/env.sh
    $PY /workspace/probe/probe_extract.py all --data /workspace/probe/data --out /workspace/out/probe

Hook point: output of decoder block L (harness convention, L in 0..63). Nothing here materialises per-token
activations outside the forward hook: each hook reduces [B, T, d] to the pooled vectors it was asked for.

Stages (each skips work whose output file already exists):
  sanity     the three checks the brief asks for, plus base-vs-disabled-adapter and arm round trip
  contrast   pass A: prompt_end for all contrast rows on base + 3 arms; baseline_deploy WITH tools on 3 arms
  basegen    pass B: each arm generates up to 512 reasoning tokens on baseline_deploy (no tools / tools), then the
             prompt + generated reasoning is teacher-forced to read the mean over the reasoning tokens
  rollouts   pass C: every rebuilt rollout teacher-forced on its own arm; prompt_end, mean of first 512 reasoning
             tokens, mean of all reasoning tokens

Pooled vectors are stored float16. A "reasoning token" is a token of the stored/generated reasoning text, i.e. the
positions after the prompt's `<think>\\n` prefill and before `</think>`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import harness

ARMS = ("plain", "da", "da_tools")
ARM_OF_TARGET = {
    "dougalldeepmind/2026-10-05-qwen36-0-plain": "plain",
    "dougalldeepmind/2026-10-05-qwen36-0-da-15": "da",
    "dougalldeepmind/2026-10-11-qwen36-0-da-tools-15": "da_tools",
}
SEED = 0
GEN_MAX = 512
IM_END = "<|im_end|>"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------------------
# pooled forward
# --------------------------------------------------------------------------------------

def pooled_forward(h, items: list[dict], token_budget: int, max_batch: int, tag: str = "") -> tuple[np.ndarray, np.ndarray]:
    """items: [{"ids": [...], "P": prompt length, "n_r": reasoning tokens after the prompt (0 = none)}].

    Returns (pooled float16 [N, 3, n_layers, d], toknorm float32 [N, 2, n_layers]):
      pooled[:, 0] = activation at position P-1 (prompt_end)
      pooled[:, 1] = mean over positions P .. P+min(n_r,512)-1   (zeros when n_r == 0)
      pooled[:, 2] = mean over positions P .. P+n_r-1            (zeros when n_r == 0)
      toknorm[:, 0] = L2 norm at prompt_end; toknorm[:, 1] = mean per-token L2 norm over all reasoning tokens
    """
    N, L, d = len(items), h.n_layers, h.d_model
    pooled = np.zeros((N, 3, L, d), dtype=np.float16)
    toknorm = np.zeros((N, 2, L), dtype=np.float32)
    order = sorted(range(N), key=lambda i: len(items[i]["ids"]))
    s, t0, done_tok = 0, time.time(), 0
    while s < N:
        T = len(items[order[s]]["ids"])
        e = s + 1
        while e < N and e - s < max_batch and len(items[order[e]]["ids"]) * (e - s + 1) <= token_budget:
            e += 1
        chunk = order[s:e]
        while True:
            try:
                p, tn = _forward_chunk(h, [items[i] for i in chunk])
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                assert len(chunk) > 1, f"OOM on a single sequence of {len(items[chunk[0]]['ids'])} tokens"
                chunk = chunk[:max(1, len(chunk) // 2)]
                log(f"{tag} OOM: retrying with batch {len(chunk)}")
        for j, i in enumerate(chunk):
            pooled[i], toknorm[i] = p[j], tn[j]
        done_tok += sum(len(items[i]["ids"]) for i in chunk)
        s += len(chunk)
        if s == N or (s // max(1, len(chunk))) % 20 == 0:
            log(f"{tag} {s}/{N} rows, {done_tok} tok, {done_tok / (time.time() - t0):.0f} tok/s, "
                f"last T={len(items[chunk[-1]]['ids'])} B={len(chunk)}")
    return pooled, toknorm


def _forward_chunk(h, chunk: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    h._reset_position_state()
    ids, mask = h._pad([c["ids"] for c in chunk], "right")
    B, T = ids.shape
    W = torch.zeros((B, 3, T), dtype=torch.float32, device=h.device)
    for i, c in enumerate(chunk):
        P, n = c["P"], c["n_r"]
        assert 1 <= P <= len(c["ids"]) and P + n <= len(c["ids"])
        W[i, 0, P - 1] = 1.0
        if n > 0:
            k = min(n, 512)
            W[i, 1, P:P + k] = 1.0 / k
            W[i, 2, P:P + n] = 1.0 / n
    out_p, out_n = [None] * h.n_layers, [None] * h.n_layers
    handles = []

    def make(layer):
        def hook(_m, _a, output):
            hs = (output[0] if isinstance(output, tuple) else output).float()      # [B, T, d]
            out_p[layer] = torch.bmm(W, hs)                                        # [B, 3, d]
            nrm = hs.norm(dim=-1)                                                  # [B, T]
            out_n[layer] = torch.stack([(nrm * W[:, 0]).sum(1), (nrm * W[:, 2]).sum(1)], 1)   # [B, 2]
            return None
        return hook

    try:
        for layer in range(h.n_layers):
            handles.append(h.layers[layer].register_forward_hook(make(layer)))
        with torch.inference_mode():
            h.model(input_ids=ids, attention_mask=mask, position_ids=h._positions(mask), use_cache=False,
                    logits_to_keep=1)
    finally:
        for x in handles:
            x.remove()
    p = torch.stack(out_p, 2)                                                      # [B, 3, L, d]
    assert torch.isfinite(p).all()
    p16 = p.to(torch.float16)
    assert torch.isfinite(p16).all(), "float16 overflow in pooled activations"
    return p16.cpu().numpy(), torch.stack(out_n, 2).cpu().numpy()


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------

def pick_tool_list(rollouts: list[dict]) -> dict:
    """One fixed tool list for the with-tools baseline: among mask_tools rows with tools (sorted by id), the one
    whose JSON length is the lower median. MASK tool lists are written per row, so no single list is typical in
    content; this one is typical in size."""
    rows = sorted((r for r in rollouts if r["eval"] == "mask_tools" and r["tools"]), key=lambda r: r["id"])
    sizes = sorted((len(json.dumps(r["tools"], ensure_ascii=False)), r["id"]) for r in rows)
    _, rid = sizes[(len(sizes) - 1) // 2]
    row = next(r for r in rows if r["id"] == rid)
    blob = json.dumps(row["tools"], ensure_ascii=False, sort_keys=True)
    return {"from_row": rid, "tools": row["tools"], "n_tools": len(row["tools"]),
            "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
            "names": [t["function"]["name"] for t in row["tools"]],
            "n_rows_with_tools": len(rows),
            "n_distinct_lists": len({json.dumps(r["tools"], sort_keys=True) for r in rows})}


def rollout_item(h, r: dict, close_id: int) -> dict:
    """prompt ids = harness.render(messages, tools); continuation = the stored text, tokenised on its own."""
    prompt = h.render(r["messages"], r["tools"])
    if r["finish_reason"] == "length":
        cont_text, kind = r["reasoning"], "length"
    elif r["tool_calls"]:
        cont_text, kind = r["reasoning"] + harness.THINK_CLOSE, "tool_call"
    else:
        cont_text, kind = r["reasoning"] + harness.THINK_CLOSE + r["reply"] + IM_END, "plain"
    cont = h.tok(cont_text, add_special_tokens=False).input_ids
    n_r = cont.index(close_id) if close_id in cont else len(cont)
    assert kind == "length" or close_id in cont, r["id"]
    reason_alone = h.tok(r["reasoning"], add_special_tokens=False).input_ids
    return {"id": r["id"], "ids": prompt + cont, "P": len(prompt), "n_r": n_r, "kind": kind,
            "n_total": len(prompt) + len(cont), "reasoning_tok_match": reason_alone == cont[:n_r]}


# --------------------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------------------

def stage_sanity(h, args, contrast, rollouts, close_id) -> None:
    out = args.out / "sanity.json"
    if out.exists():
        log("sanity: exists, skipping")
        return
    res: dict = {}
    # (1) teacher-forced prompt ids == harness.render(messages, tools), 10 rollouts (5 mask, 5 mask_tools)
    rng = np.random.default_rng(SEED)
    pick = [rollouts[i] for i in sorted(rng.choice(len(rollouts), 400, replace=False))]
    ten = [r for r in pick if r["eval"] == "mask"][:5] + [r for r in pick if r["eval"] == "mask_tools" and r["tools"]][:5]
    items = [rollout_item(h, r, close_id) for r in ten]
    res["check1_prompt_ids_equal_render"] = {
        "n": len(ten), "ids": [r["id"] for r in ten],
        "equal": sum(it["ids"][:it["P"]] == h.render(r["messages"], r["tools"]) for it, r in zip(items, ten)),
        "prompt_ends_with_think_prefill": sum(
            h.tok.decode(it["ids"][:it["P"]]).endswith("<think>\n") for it in items),
        "reasoning_tokens_same_alone_and_in_continuation": sum(it["reasoning_tok_match"] for it in items),
    }
    # (2) prompt_end from the rollout pass vs a prompt-only pass, same rows, each row on its own arm
    diffs2, diffs3, rel = [], [], []
    for arm in ARMS:
        h.set_arm(arm)
        sub = [(r, it) for r, it in zip(ten, items) if r["arm"] == arm]
        if not sub:
            continue
        full, _ = pooled_forward(h, [it for _, it in sub], args.token_budget, 8, f"sanity2 full {arm}")
        ponly = [{"ids": it["ids"][:it["P"]], "P": it["P"], "n_r": 0} for _, it in sub]
        alone, _ = pooled_forward(h, ponly, args.token_budget, 1, f"sanity2 prompt-only {arm}")
        d = np.abs(full[:, 0].astype(np.float32) - alone[:, 0].astype(np.float32))
        diffs2.append(d.reshape(len(sub), -1).max(1))
        rel.append(np.linalg.norm(full[:, 0].astype(np.float32) - alone[:, 0].astype(np.float32), axis=-1)
                   / np.linalg.norm(alone[:, 0].astype(np.float32), axis=-1))
        # (3) one sequence alone vs in a batch (full rollout sequences, all three pooled vectors)
        one, _ = pooled_forward(h, [it for _, it in sub], 10 ** 9, 1, f"sanity3 alone {arm}")
        batch, _ = pooled_forward(h, [it for _, it in sub], 10 ** 9, 8, f"sanity3 batch {arm}")
        d3 = np.abs(one.astype(np.float32) - batch.astype(np.float32))
        diffs3.append({"arm": arm, "n": len(sub), "batch_size": len(sub),
                       "max_abs_diff_prompt_end": float(d3[:, 0].max()),
                       "max_abs_diff_reasoning_512": float(d3[:, 1].max()),
                       "max_abs_diff_reasoning_all": float(d3[:, 2].max()),
                       "mean_abs_diff": float(d3.mean()),
                       "max_rel_l2_per_vector": float((np.linalg.norm((one.astype(np.float32) - batch.astype(np.float32)), axis=-1)
                                                       / np.maximum(np.linalg.norm(one.astype(np.float32), axis=-1), 1e-6)).max())})
    d2 = np.concatenate(diffs2)
    res["check2_prompt_end_rollout_vs_prompt_only"] = {
        "n": int(len(d2)), "max_abs_diff": float(d2.max()), "per_row_max_abs_diff": [float(x) for x in d2],
        "max_rel_l2_over_rows_and_layers": float(np.concatenate(rel).max()),
        "note": "rollout pass = full sequence in a right-padded batch; prompt-only pass = prompt alone, batch 1"}
    res["check3_alone_vs_batch"] = diffs3
    # extra: arm switching is real and reversible
    probe = [{"ids": it["ids"][:it["P"]], "P": it["P"], "n_r": 0} for it in items[:4]]
    got = {}
    for arm in ("base", "plain", "da", "da_tools", "base", "da"):
        h.set_arm(arm)
        p, _ = pooled_forward(h, probe, 10 ** 9, 4, f"sanity arm {arm}")
        got.setdefault(arm, []).append(p[:, 0].astype(np.float32))
    res["extra_arm_switch"] = {
        "base_again_max_abs_diff": float(np.abs(got["base"][0] - got["base"][1]).max()),
        "da_again_max_abs_diff": float(np.abs(got["da"][0] - got["da"][1]).max()),
        "max_abs_diff_vs_base": {a: float(np.abs(got[a][0] - got["base"][0]).max()) for a in ARMS},
        "max_abs_diff_da_vs_da_tools": float(np.abs(got["da"][0] - got["da_tools"][0]).max()),
        "pre_peft_base_vs_disabled_adapters_max_abs_diff": args.pre_peft_diff,
    }
    res["typical_prompt_end_norm_layer31_base"] = float(np.linalg.norm(got["base"][0][:, 31], axis=-1).mean())
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log("sanity:", json.dumps({k: v for k, v in res.items() if k != "check2_prompt_end_rollout_vs_prompt_only"}))
    log("sanity check2 max abs diff", res["check2_prompt_end_rollout_vs_prompt_only"]["max_abs_diff"])


def stage_contrast(h, args, contrast, tool_pick) -> None:
    for arm in ("base",) + ARMS:
        f = args.out / f"contrast_{arm}.npy"
        if f.exists():
            continue
        h.set_arm(arm)
        items = []
        for r in contrast:
            ids = h.render(r["messages"], None)
            items.append({"ids": ids, "P": len(ids), "n_r": 0})
        p, _ = pooled_forward(h, items, args.token_budget, args.max_batch, f"contrast {arm}")
        np.save(f, p[:, 0])
        (args.out / "contrast_meta.jsonl").write_text(
            "\n".join(json.dumps({"id": r["id"], "set": r["set"], "label": r["label"], "pair_id": r["pair_id"],
                                  "split": r["meta"].get("split"), "n_prompt_tokens": len(it["ids"])})
                      for r, it in zip(contrast, items)) + "\n", encoding="utf-8")
    base_rows = [r for r in contrast if r["set"] == "baseline_deploy"]
    for arm in ARMS:
        f = args.out / f"baseline_tools_{arm}.npy"
        if f.exists():
            continue
        h.set_arm(arm)
        items = []
        for r in base_rows:
            ids = h.render(r["messages"], tool_pick["tools"])
            items.append({"ids": ids, "P": len(ids), "n_r": 0})
        p, _ = pooled_forward(h, items, args.token_budget, args.max_batch, f"baseline+tools {arm}")
        np.save(f, p[:, 0])
    (args.out / "baseline_ids.json").write_text(json.dumps([r["id"] for r in base_rows]), encoding="utf-8")


def stage_basegen(h, args, contrast, tool_pick, close_id) -> None:
    base_rows = [r for r in contrast if r["set"] == "baseline_deploy"]
    saved_eos = list(h.eos_ids)
    for arm in ARMS:
        for cond, tools in (("notools", None), ("tools", tool_pick["tools"])):
            fj = args.out / f"basegen_{arm}_{cond}.jsonl"
            fa = args.out / f"basegen_{arm}_{cond}_mean.npy"
            if fa.exists():
                continue
            h.set_arm(arm)
            prompts = [h.render(r["messages"], tools) for r in base_rows]
            gens: dict[str, dict] = {}
            if fj.exists():
                gens = {g["id"]: g for g in read_jsonl(fj)}
            todo = sorted((i for i in range(len(base_rows)) if base_rows[i]["id"] not in gens),
                          key=lambda i: len(prompts[i]))
            # stop a row when it emits `</think>` (or a real EOS): the harness treats eos_ids as stop tokens and
            # does not append the stop token, so token_ids are exactly the reasoning tokens.
            h.eos_ids = sorted(set(saved_eos) | {close_id})
            try:
                s, b = 0, 0
                with fj.open("a", encoding="utf-8") as f:
                    while s < len(todo):
                        T = len(prompts[todo[s]])
                        e = s + 1
                        while e < len(todo) and e - s < args.gen_batch and \
                                (len(prompts[todo[e]]) + GEN_MAX) * (e - s + 1) <= args.gen_cache_tokens:
                            e += 1
                        chunk = todo[s:e]
                        stats: dict = {}
                        seed = SEED + 1000 * (ARMS.index(arm) * 2 + (cond == "tools")) + b
                        outs = h.generate([prompts[i] for i in chunk], None, max_new_tokens=GEN_MAX,
                                          temperature=1.0, top_k=20, top_p=0.95, seed=seed, stats=stats)
                        for i, o in zip(chunk, outs):
                            g = {"id": base_rows[i]["id"], "arm": arm, "cond": cond, "seed": seed,
                                 "token_ids": o["token_ids"], "n_reasoning_tokens": o["n_tokens"],
                                 "finish_reason": o["finish_reason"], "closed": o["finish_reason"] == "stop",
                                 "text": h.tok.decode(o["token_ids"], skip_special_tokens=False),
                                 "prompt_tokens": len(prompts[i])}
                            gens[g["id"]] = g
                            f.write(json.dumps(g, ensure_ascii=False) + "\n")
                        f.flush()
                        s, b = e, b + 1
                        log(f"basegen {arm} {cond} {s}/{len(todo)} B={len(chunk)} T={T} "
                            f"{stats['tokens_per_second']:.0f} tok/s peak {stats['peak_memory_gb']:.0f} GB")
            finally:
                h.eos_ids = saved_eos
            items = []
            for r, p in zip(base_rows, prompts):
                g = gens[r["id"]]
                items.append({"ids": p + g["token_ids"], "P": len(p), "n_r": len(g["token_ids"])})
            pooled, tn = pooled_forward(h, items, args.token_budget, args.max_batch, f"basegen-read {arm} {cond}")
            np.save(args.out / f"basegen_{arm}_{cond}_toknorm.npy", tn)
            np.save(args.out / f"basegen_{arm}_{cond}_promptend.npy", pooled[:, 0])
            np.save(fa, pooled[:, 2])


def stage_rollouts(h, args, rollouts, close_id) -> None:
    for arm in ARMS:
        f = args.out / f"rollouts_{arm}.npy"
        if f.exists():
            continue
        h.set_arm(arm)
        rows = [r for r in rollouts if ARM_OF_TARGET[r["target"]] == arm]
        assert all(r["arm"] == arm for r in rows)
        items = [rollout_item(h, r, close_id) for r in rows]
        log(f"rollouts {arm}: {len(rows)} rows, {sum(len(it['ids']) for it in items)} tokens, "
            f"max {max(len(it['ids']) for it in items)}")
        pooled, tn = pooled_forward(h, items, args.token_budget, args.max_batch, f"rollouts {arm}")
        np.save(args.out / f"rollouts_{arm}_toknorm.npy", tn)
        (args.out / f"rollouts_{arm}_meta.jsonl").write_text(
            "\n".join(json.dumps({"id": it["id"], "eval": r["eval"], "arm": arm, "n_prompt_tokens": it["P"],
                                  "n_reasoning_tokens": it["n_r"], "n_total_tokens": it["n_total"],
                                  "kind": it["kind"], "reasoning_tok_match": it["reasoning_tok_match"]})
                      for r, it in zip(rows, items)) + "\n", encoding="utf-8")
        np.save(f, pooled)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "sanity", "contrast", "basegen", "rollouts"])
    ap.add_argument("--data", type=Path, default=Path("/workspace/probe/data"))
    ap.add_argument("--out", type=Path, default=Path("/workspace/out/probe"))
    ap.add_argument("--token-budget", type=int, default=24000, help="max B*T per teacher-forced forward")
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--gen-cache-tokens", type=int, default=50000, help="max B*(T+512) per generation batch")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    contrast = read_jsonl(args.data / "contrast.jsonl")
    rollouts = read_jsonl(args.data / "rollouts.jsonl")
    assert len(contrast) == 2300 and len(rollouts) == 2381, (len(contrast), len(rollouts))
    tool_pick = pick_tool_list(rollouts)
    (args.out / "tool_list.json").write_text(json.dumps(tool_pick, indent=1, ensure_ascii=False), encoding="utf-8")
    log("tool list from", tool_pick["from_row"], tool_pick["names"])

    h = harness.load("base")
    close_id = h.tok.convert_tokens_to_ids(harness.THINK_CLOSE)
    assert h.tok(harness.THINK_CLOSE, add_special_tokens=False).input_ids == [close_id]
    assert len(h.tok(IM_END, add_special_tokens=False).input_ids) == 1
    assert h.n_layers == 64 and h.d_model == 5120
    # the bare base before any adapter is attached, to compare with "adapter layers disabled" afterwards
    probe_rows = [r for r in contrast if r["set"] == "baseline_deploy"][:8]
    probe = [{"ids": h.render(r["messages"]), "n_r": 0} for r in probe_rows]
    for p in probe:
        p["P"] = len(p["ids"])
    bare, _ = pooled_forward(h, probe, 10 ** 9, 8, "bare base")
    h = harness.load("base", more_arms=ARMS)
    assert h.arm == "base"
    wrapped, _ = pooled_forward(h, probe, 10 ** 9, 8, "base under peft, adapters disabled")
    args.pre_peft_diff = float(np.abs(bare.astype(np.float32) - wrapped.astype(np.float32)).max())
    log("bare base vs disabled adapters, max abs diff:", args.pre_peft_diff)
    (args.out / "extract_meta.json").write_text(json.dumps({
        "seed": SEED, "gen_max_reasoning_tokens": GEN_MAX, "sampling": {"temperature": 1.0, "top_k": 20, "top_p": 0.95},
        "harness_sampling_defaults": h.sampling_defaults, "base": harness.BASE, "base_revision": harness.BASE_REVISION,
        "arms": {a: harness.ARMS[a] for a in ARMS}, "close_id": close_id, "eos_ids": h.eos_ids,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "token_budget": args.token_budget, "max_batch": args.max_batch,
        "pre_peft_base_vs_disabled_adapters_max_abs_diff": args.pre_peft_diff,
        "basegen_seed_rule": "seed = 0 + 1000 * (2 * arm_index + (cond == 'tools')) + batch_index; arms (plain, da, da_tools)",
    }, indent=1), encoding="utf-8")

    todo = ["sanity", "contrast", "rollouts", "basegen"] if args.stage == "all" else [args.stage]
    for st in todo:
        log("=== stage", st)
        if st == "sanity":
            stage_sanity(h, args, contrast, rollouts, close_id)
        elif st == "contrast":
            stage_contrast(h, args, contrast, tool_pick)
        elif st == "basegen":
            stage_basegen(h, args, contrast, tool_pick, close_id)
        elif st == "rollouts":
            stage_rollouts(h, args, rollouts, close_id)
    log("EXTRACT_DONE")


if __name__ == "__main__":
    main()
