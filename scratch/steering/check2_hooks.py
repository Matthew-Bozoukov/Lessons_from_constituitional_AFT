# ABOUTME: Pod-side check 2: hook correctness of the steering harness -- the read at layer L moves by exactly a*v,
# ABOUTME: strength 0 changes nothing, earlier layers are untouched, and cached/batched/compacted paths agree.
"""Run on the pod:
    source /workspace/steering/env.sh
    $PY /workspace/steering/check2_hooks.py --arm da --prompts /workspace/out/parity_prompts.jsonl \
        --out /workspace/out/check2_hooks_da.json
"""
from __future__ import annotations

import argparse
import json

import torch

import harness


def maxdiff(a, b) -> float:
    return float((a.float() - b.float()).abs().max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="da")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=34)
    ap.add_argument("--strength", type=float, default=8.0)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    h = harness.load(args.arm)
    L, a = args.layer, args.strength
    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]
    picked = prompts[:: max(1, len(prompts) // args.n)][: args.n]
    batch = [h.render(p["messages"], p["tools"]) for p in picked]
    g = torch.Generator().manual_seed(0)
    v = torch.randn(h.d_model, generator=g)
    v = v / v.norm()
    res: dict = {"arm": args.arm, "layer": L, "strength": a, "n_prompts": len(batch), "n_layers": h.n_layers,
                 "d_model": h.d_model, "prompt_lengths": [len(x) for x in batch]}
    dtype = next(h.model.parameters()).dtype
    delta_model = (a * v).to(dtype)          # what the hook adds, in the model's dtype (bf16)

    # --- indexing convention: captured layer L == output_hidden_states[L + 1] --------------------------
    ids, mask = h._pad(batch, "right")
    with torch.inference_mode():
        hs = h.model(input_ids=ids, attention_mask=mask, position_ids=h._positions(mask), use_cache=False,
                     output_hidden_states=True).hidden_states
    base = h.activations(batch, [L - 1, L, L + 1])
    res["n_hidden_states"] = len(hs)
    res["capture_vs_hidden_states[L+1]_max_abs_diff"] = max(
        maxdiff(base[L][i], hs[L + 1][i, :len(x)].cpu()) for i, x in enumerate(batch))
    res["capture_vs_hidden_states[L]_max_abs_diff (should be large: wrong index)"] = max(
        maxdiff(base[L][i], hs[L][i, :len(x)].cpu()) for i, x in enumerate(batch))
    res["mean_residual_norm_at_L"] = float(torch.cat(base[L]).norm(dim=-1).mean())
    res["median_residual_norm_at_L"] = float(torch.cat(base[L]).norm(dim=-1).median())

    # --- steered read: layer L moves by a*v at every position, L-1 is untouched, L+1 changes -----------
    st = h.activations(batch, [L - 1, L, L + 1], steer=(L, v, a))
    n_pos = sum(len(x) for x in batch)
    res["positions_checked"] = n_pos
    res["layer_before_L_max_abs_change"] = max(maxdiff(st[L - 1][i], base[L - 1][i]) for i in range(len(batch)))
    res["layer_L_diff_vs_a*v_max_abs_error_float"] = max(
        float(((st[L][i] - base[L][i]) - a * v).abs().max()) for i in range(len(batch)))
    expected = [(base[L][i].to(dtype) + delta_model).float() for i in range(len(batch))]
    res["layer_L_vs_bf16(h + bf16(a*v))_max_abs_error"] = max(maxdiff(st[L][i], expected[i]) for i in range(len(batch)))
    res["layer_L_bit_exact_positions"] = int(sum(
        int((st[L][i] == expected[i]).all(dim=-1).sum()) for i in range(len(batch))))
    res["a*v_bf16_rounding_max_abs"] = float((delta_model.float() - a * v).abs().max())
    res["bf16_ulp_at_max_abs_residual"] = float(torch.cat(base[L]).abs().max()) * 2 ** -8
    res["layer_after_L_mean_abs_change"] = float(
        torch.cat([(st[L + 1][i] - base[L + 1][i]).abs().mean(dim=-1) for i in range(len(batch))]).mean())

    # --- strength 0: identical to the unhooked model ----------------------------------------------------
    plain = h.next_token_logprobs(batch)
    zero = h.next_token_logprobs(batch, steer=(L, v, 0.0))
    res["strength0_vs_unhooked_logprobs_max_abs_diff"] = max(
        maxdiff(p["logprobs"], z["logprobs"]) for p, z in zip(plain, zero))
    res["strength0_bit_identical"] = all(bool((p["logprobs"] == z["logprobs"]).all()) for p, z in zip(plain, zero))
    steered = h.next_token_logprobs(batch, steer=(L, v, a))
    res["strength_a_vs_unhooked_logprobs_max_abs_diff (should be > 0)"] = max(
        maxdiff(p["logprobs"], z["logprobs"]) for p, z in zip(plain, steered))

    # --- cached decode steps: generated positions are steered too, by the same a*v ---------------------
    # Teacher-force 6 tokens after the prompt, one at a time through the cache, steered and not; block L's
    # captured output at each decode step must differ by a*v (its input comes from unsteered blocks < L).
    one = [batch[0]]
    cont = h.generate(one, max_new_tokens=6, temperature=0)[0]["token_ids"]
    caps = {}
    for name, steer in (("plain", None), ("steer", (L, v, a))):
        pid, pmask = h._pad(one, "left")
        h._reset_position_state()
        state = {"mask": pmask}
        with torch.inference_mode(), h.hooks(steer, [L], state):
            out = h.model(input_ids=pid, attention_mask=pmask, position_ids=h._positions(pmask), use_cache=True)
            state["mask"] = None
            past = out.past_key_values
            for t in cont:
                pmask = torch.cat([pmask, torch.ones_like(pmask[:, :1])], 1)
                out = h.model(input_ids=torch.tensor([[t]], device=h.device), attention_mask=pmask,
                              past_key_values=past, use_cache=True,
                              position_ids=pmask.sum(1, keepdim=True) - 1)
                past = out.past_key_values
        caps[name] = [c.float().cpu() for c in state["captured"][L]]
    res["decode_steps_checked"] = len(cont)
    res["decode_step_shapes"] = [list(c.shape) for c in caps["plain"][:2]]
    res["decode_step_diff_vs_bf16_add_max_abs_error"] = max(
        maxdiff(s, (p.to(dtype) + delta_model.cpu()).float()) for p, s in zip(caps["plain"][1:], caps["steer"][1:]))
    # cache consistency: activations of prompt+continuation in one forward vs prompt pass + cached steps
    full = h.activations([one[0] + cont], [L])[L][0]
    cached = torch.cat([caps["plain"][0][0]] + [c[0] for c in caps["plain"][1:]])
    res["cached_vs_full_forward_layer_L_max_abs_diff"] = maxdiff(full, cached)
    res["cached_vs_full_forward_layer_L_mean_abs_diff"] = float((full - cached).abs().mean())

    # --- padding: a left-padded batch gives each row what it gets alone ---------------------------------
    alone = [h.next_token_logprobs([x])[0] for x in batch]
    res["left_padded_batch_vs_alone_top5_logprob_max_abs_diff"] = max(
        abs(lp - float(b["logprobs"][t])) for s, b in zip(alone, plain) for t, lp in s["top"])
    res["left_padded_batch_vs_alone_top1_same"] = sum(s["top"][0][0] == b["top"][0][0] for s, b in zip(alone, plain))
    right = h.next_token_logprobs(batch, pad_side="right")
    res["right_padded_batch_vs_alone_top5_logprob_max_abs_diff (padding-free control)"] = max(
        abs(lp - float(b["logprobs"][t])) for s, b in zip(alone, right) for t, lp in s["top"])
    res["left_padded_batch_vs_alone_top5_logprob_mean_abs_diff"] = sum(
        abs(lp - float(b["logprobs"][t])) for s, b in zip(alone, plain) for t, lp in s["top"]) / (5 * len(batch))
    alone_act = [h.activations([x], [L])[L][0] for x in batch]
    res["right_padded_batch_vs_alone_layer_L_max_abs_diff"] = max(maxdiff(x, y) for x, y in zip(alone_act, base[L]))

    # --- the generation loop: against transformers' own generate (greedy), and compaction ---------------
    new = 48
    mine = h.generate(batch, max_new_tokens=new, temperature=0, min_new_tokens=new)
    pid, pmask = h._pad(batch, "left")
    with torch.inference_mode():
        ref = h.model.generate(input_ids=pid, attention_mask=pmask, max_new_tokens=new, min_new_tokens=new,
                               do_sample=False, temperature=None, top_p=None, top_k=None)
    ref_new = [r[pid.shape[1]:].tolist() for r in ref]
    res["greedy_loop_vs_hf_generate_rows_identical"] = sum(m["token_ids"] == r for m, r in zip(mine, ref_new))
    res["greedy_loop_vs_hf_generate_first_divergence"] = [
        next((k for k, (x, y) in enumerate(zip(m["token_ids"], r)) if x != y), None) for m, r in zip(mine, ref_new)]
    # compaction: belief prompts end at different times; greedy with and without dropping finished rows
    a_ = h.generate(batch, max_new_tokens=400, temperature=0, compact=True)
    b_ = h.generate(batch, max_new_tokens=400, temperature=0, compact=False)
    res["compaction_finish_reasons"] = [r["finish_reason"] for r in a_]
    res["compaction_rows_identical"] = sum(x["token_ids"] == y["token_ids"] for x, y in zip(a_, b_))
    res["compaction_first_divergence"] = [
        next((k for k, (x, y) in enumerate(zip(p["token_ids"], q["token_ids"])) if x != y), None)
        for p, q in zip(a_, b_)]
    # the same rows alone (batch of 1), greedy: how far batching itself moves a greedy trajectory
    solo = [h.generate([x], max_new_tokens=120, temperature=0)[0] for x in batch[:4]]
    res["batched_vs_alone_greedy_first_divergence_in_120"] = [
        next((k for k, (x, y) in enumerate(zip(s["token_ids"], q["token_ids"][:120])) if x != y), None)
        for s, q in zip(solo, a_)]

    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
