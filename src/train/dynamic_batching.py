# ABOUTME: Token-budget micro-batching within one optimizer step, the explicit losses that make
# ABOUTME: the grouping loss-invariant, and the step plan that cuts an epoch into exactly N steps.

"""Dynamic batching for LoRA SFT: fewer, fuller forward passes, identical gradient.

The trainer's optimizer step is a set of examples chosen before any grouping: by default
`global_batch` examples from the dataloader shuffle (identical to a `batch_size: 1,
grad_accum: 16` run with the same seed), or with `train.optimizer_steps` the steps of a
`StepPlan` (`plan_even_steps`: exactly N steps of near-equal example counts). The step is
the scientific unit. The rest of this module changes only how a step's examples
are grouped into forward passes: short rows share a padded pass, long rows ride
alone, so 97% of the data stops paying the 8k-row worst case that forces batch 1.

Two pieces, and the second is what makes the first legal:

- ``plan_micro_batches``: greedy next-fit over descending lengths under a PADDED-token
  budget (``count x max_len``), the quantity that actually bounds activation and fp32
  logits memory. The trainer defaults the budget to the dataset's longest row — which
  makes dynamic batching introduce NO failure mode the legacy batch-1 path didn't
  already have on the same data (both must run that row), and nothing stronger: a
  dataset whose longest row exceeds anything previously run is unproven for BOTH
  paths, and fails the same way for both (an OOM when that row is reached). A
  measured `ModelProfile.train_memory` entry for the live GPU overrides the default.
  Neither ``max_seq_len`` (a truncation ceiling, not a measurement) nor the model's
  context window (262k for Qwen3.6) says anything about training memory.
- ``token_mean_loss`` (the recipe's default since 2026-09-21, `train.loss_agg`): every
  supervised token in the step weighs the same — the sum of per-token cross-entropy divided
  by the step's total supervised-token count. The unit of training is the token, as in
  Tülu 3 / OLMo 2 and the HF Trainer; a longer answer weighs more, a one-token answer less.
  Any partition of the step gives the same gradient because the divisor is the step total.
- ``seq_mean_token_mean_loss`` (`train.loss_agg: seq_mean_token_mean`, the recipe until
  2026-09-21): each example's token-mean over its own supervised
  tokens, summed, divided by the constant ``global_batch``. Every example weighs
  1/global_batch regardless of length or grouping, so ANY partition of the step
  yields the same loss and gradient (linearity of the gradient of a sum). This is
  the weighting the legacy path produces implicitly (transformers divides the
  per-micro-batch mean by grad_accum when the model opts out of loss kwargs, as
  Qwen3_5ForConditionalGeneration does); here it is explicit and partition-proof.
  The loss only ever READS the logits at supervised positions, so the trainer asks the
  model for those alone (``supervised_positions`` -> the forward's ``logits_to_keep``):
  prompt, user and padding positions never reach `lm_head`, and a ~250k-vocab fp32
  logits row is only built for a token that carries loss. Dropped positions had zero
  weight, so loss and gradient are unchanged.

The design follows verl's dynamic batch size (`verl/utils/seqlen_balancing.py`,
`rearrange_micro_batches`, Apache-2.0) and NeMo-RL's sequence-level loss under
dynamic batching; the cost model is adapted from their sum-of-real-tokens to padded
tokens because these micro-batches are padded, not packed. verl names this loss
aggregation mode "seq-mean-token-mean". Packing is deliberately NOT used: on the
torch fallback Qwen3.6's gated-delta layers silently ignore `cu_seqlens` and leak
recurrent state across packed examples. The lock now carries the fla kernels (they
speed up the padded passes here), but packing on top of them is UNVERIFIED for this
family — it needs its own no-leak test before anything packs.
"""

from __future__ import annotations


def missing_gated_delta_kernels() -> list[str]:
    """The packages a gated-delta layer needs to respect pack boundaries that do not import here.

    A gated-delta (linear-attention) layer has two parts that carry state along a row: a short
    causal convolution (kernel 4) and the delta-rule recurrence. Each respects the boundaries of
    a packed row only in its fused implementation: `causal_conv1d.causal_conv1d_fn` takes the
    per-token example index (`seq_idx`), `fla.ops.gated_delta_rule.chunk_gated_delta_rule` takes
    `cu_seqlens`. transformers imports exactly these two and, when an import fails, runs its own
    torch code instead, with no warning; that code ignores both arguments, so the convolution
    leaks 3 positions into every example and the recurrence carries one example's state into
    the next.

    The imports are tried here directly, not read off the model module: until transformers
    5.15 `modeling_qwen3_5.causal_conv1d_fn` was None without the package, and from 5.15.1 it
    is always a function (a wrapper that holds the package's function or the torch one), so a
    check of that name for None passes on a pod with no kernel at all.
    """
    missing = []
    try:
        from causal_conv1d import causal_conv1d_fn  # noqa: F401
    except Exception:  # noqa: BLE001 - a build against another torch fails at import with any error
        missing.append("the causal-conv1d kernel (seq_idx boundaries)")
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
    except Exception:  # noqa: BLE001
        missing.append("flash-linear-attention (cu_seqlens boundaries)")
    return missing


def plan_even_steps(n_rows: int, steps: int) -> list[list[int]]:
    """Cut an already-shuffled epoch of `n_rows` examples into exactly `steps` optimizer steps.

    The other definition of a step (`train.optimizer_steps`): instead of a fixed number of
    examples per step, the NUMBER of steps is the fixed quantity, and the examples are
    spread over them as evenly as whole examples allow. Step k covers rows
    `[k x n_rows // steps, (k+1) x n_rows // steps)`, so every step holds
    `n_rows // steps` examples or one more, and the larger steps are spread through the
    epoch instead of sitting at one end. Two mixtures of different row counts
    then take the same number of steps, each with its own examples per step
    (docs/LOG.md 2026-12-03). A fixed example count cannot do that: only the last step may
    differ, so the count of steps is whatever the division leaves.

    Args:
        n_rows: Examples in the epoch, in the order the epoch will visit them.
        steps: Optimizer steps the epoch must take.

    Returns:
        `steps` lists of consecutive indices into the epoch order. Every index appears
        exactly once, no step is empty, and step sizes differ by at most one.

    Raises:
        ValueError: fewer examples than steps (a step would be empty), or `steps` < 1.
    """
    if steps < 1:
        raise ValueError(f"optimizer_steps must be >= 1, got {steps}")
    if n_rows < steps:
        raise ValueError(
            f"{n_rows:,} examples cannot fill {steps:,} optimizer steps; lower train.optimizer_steps")
    return [list(range(k * n_rows // steps, (k + 1) * n_rows // steps)) for k in range(steps)]


def shuffled_even_steps(n_rows: int, steps: int, seed: int) -> list[list[int]]:
    """The epoch's `steps` even optimizer steps over a seeded shuffle, as DATASET indices.

    The shuffle is this function's own (seeded by the run's seed, independent of torch's
    global state), so every rank and every relaunch of the run builds the same plan.

    Args:
        n_rows: Rows in the dataset.
        steps: Optimizer steps the epoch must take.
        seed: The run's seed.

    Returns:
        Steps in training order, each a list of dataset row indices.
    """
    import random

    order = list(range(n_rows))
    random.Random(f"step-plan:{int(seed)}").shuffle(order)
    return [[order[j] for j in step] for step in plan_even_steps(n_rows, steps)]


class StepPlan:
    """One epoch's optimizer steps as a `DataLoader(batch_sampler=...)`: a fixed list of
    index lists, the same on every rank and on every pass over it.

    Built once from the seeded shuffle and `plan_even_steps`, so `len()` is known before
    training starts (the LR schedule needs the step count) and a resumed run skips exactly
    the steps the dead one took.
    """

    def __init__(self, steps: list[list[int]]):
        assert steps and all(steps), "a step plan needs at least one step and no empty step"
        self.steps = [list(s) for s in steps]

    def __iter__(self):
        return iter(self.steps)

    def __len__(self) -> int:
        return len(self.steps)


def plan_micro_batches(lengths: list[int], token_budget: int) -> list[list[int]]:
    """Partition one optimizer step's examples into token-budgeted micro-batches.

    Greedy next-fit over lengths sorted descending: a micro-batch accepts the next
    (shorter or equal) example while ``(count + 1) * max_len`` stays within budget.
    Deterministic for a given input. An example longer than the budget gets a
    singleton micro-batch — that is exactly the legacy batch-1 memory case, never
    worse.

    Args:
        lengths: Token count of each example in the step, in dataloader order.
        token_budget: Max padded tokens (batch x padded length) per forward pass.

    Returns:
        List of micro-batches, each a list of indices into `lengths`. Every index
        appears exactly once.
    """
    if not lengths:
        return []
    if token_budget < 1:
        raise ValueError(f"token_budget must be >= 1, got {token_budget}")
    if min(lengths) < 1:
        raise ValueError("every example must have at least one token")

    # Stable sort: ties keep dataloader order, so the plan is deterministic.
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    plan: list[list[int]] = []
    current: list[int] = []
    current_max = 0  # length of the first (longest) example in `current`
    for i in order:
        if current and (len(current) + 1) * current_max <= token_budget:
            current.append(i)
        else:
            if current:
                plan.append(current)
            current, current_max = [i], lengths[i]
    plan.append(current)
    return plan


def plan_packs(lengths: list[int], token_budget: int) -> list[list[int]]:
    """Partition one optimizer step's examples into PACKS: sequences concatenated end to end.

    First-fit decreasing under a REAL-token budget (the sum of the members' lengths): the
    pack is one row with no padding, so the budget bounds exactly the tokens the forward pass
    touches. An example longer than the budget is a pack of its own — the same legacy
    batch-1 case as `plan_micro_batches`, never worse. Members are kept longest-first so
    `route_step`'s single-cut split applies unchanged.

    The maths is unchanged by construction: with boundaries respected (varlen attention,
    `cu_seqlens` in the gated-delta kernel, `seq_idx` in the conv), each member's forward is
    the computation it would get alone, and `seq_mean_token_mean_loss` weighs it as its own
    row via `segments`. Only the batching differs. scratch/pack_equality_check.py is the
    test that this holds on the live model; do not pack on a stack it has not passed on.

    Returns:
        List of packs, each a list of indices into `lengths`; every index exactly once.
    """
    if token_budget < 1:
        raise ValueError(f"token_budget must be >= 1, got {token_budget}")
    if any(n < 1 for n in lengths):
        raise ValueError("every example must have at least one token")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    packs: list[list[int]] = []
    sums: list[int] = []
    for i in order:
        for k, total in enumerate(sums):
            if total + lengths[i] <= token_budget:
                packs[k].append(i)
                sums[k] = total + lengths[i]
                break
        else:
            packs.append([i])
            sums.append(lengths[i])
    return packs


def supervised_positions(labels):
    """Sequence positions whose logits the loss reads, for the forward's `logits_to_keep`.

    Position i predicts token i+1, so i is needed when ANY row of the micro-batch
    supervises token i+1. The union over rows is what one index tensor can express
    (transformers slices `hidden_states[:, idx, :]` before `lm_head`); rows that do not
    supervise a kept position are dropped again inside the loss.

    Args:
        labels: Long tensor [batch, seq_len]; -100 marks unsupervised positions.

    Returns:
        1-D long tensor of ascending positions in [0, seq_len - 1).
    """
    return labels[:, 1:].ne(-100).any(dim=0).nonzero(as_tuple=True)[0]


def _supervised_cells(logits, labels, positions=None, segments=None):
    """The supervised cells of a micro-batch: per-token cross-entropy and each cell's owner.

    Shared by both aggregations. Causal shift: position i predicts token i+1, so position 0 is
    never a target. Only supervised cells are upcast and scored — an unsupervised cell's
    cross-entropy was always multiplied by zero, and at a ~250k vocab its fp32 row is what
    bounded memory. The .float() matches the upcast transformers applies in its own loss path.

    Returns:
        (per_token [n_supervised], owner [n_supervised] example index, counts [n_examples]
        supervised tokens per example over the WHOLE micro-batch, whatever `positions` kept).
    """
    import torch
    import torch.nn.functional as F

    if segments is None:
        n_examples = labels.shape[0]
        owner_full = torch.arange(n_examples, device=labels.device)[:, None].expand(-1, labels.shape[1] - 1)
    else:
        assert labels.shape[0] == 1 and segments.shape == labels.shape, "a packed row is batch 1"
        n_examples = int(segments.max().item()) + 1
        # The token at position i+1 belongs to the example that owns position i+1: the label
        # side of the shift, so a pack boundary never lends a token across examples.
        owner_full = segments[:, 1:]
    counts = torch.bincount(owner_full[labels[:, 1:].ne(-100)], minlength=n_examples)
    if (counts == 0).any():
        bad = counts.eq(0).nonzero(as_tuple=True)[0].tolist()
        raise ValueError(
            f"micro-batch rows {bad} have no supervised tokens after the causal "
            "shift; build_labels guarantees supervision, so this indicates a "
            "truncation or masking bug upstream"
        )
    if positions is None:
        shift_logits, shift_labels, owner = logits[:, :-1, :], labels[:, 1:], owner_full
    else:
        assert logits.shape[1] == positions.numel(), (
            f"logits cover {logits.shape[1]} positions but {positions.numel()} were "
            "requested; the forward did not honour logits_to_keep")
        shift_logits, shift_labels, owner = logits, labels[:, positions + 1], owner_full[:, positions]
    supervised = shift_labels.ne(-100)
    per_token = F.cross_entropy(
        shift_logits[supervised].float(), shift_labels[supervised], reduction="none")
    return per_token, owner[supervised], counts


def token_mean_loss(logits, labels, token_total: int, positions=None, segments=None):
    """Every supervised token in the optimizer STEP weighs the same: sum of per-token CE over
    this micro-batch, divided by the step's total supervised-token count.

    The divisor is the whole step's count — every micro-batch on every rank — not this
    micro-batch's, so any partition of the step gives the same loss and gradient (the
    micro-batch sums add up to the step sum). Normalising per micro-batch and averaging
    would be Megatron's pre-`calculate_per_token_loss` mean-of-means and the HF Trainer's
    pre-October-2024 gradient-accumulation bug: micro-batches with fewer tokens would weigh
    more. `segments` is accepted for the packed collator's sake and does not change the
    weighting — under token weighting a pack boundary is irrelevant to the loss.

    Args:
        token_total: Supervised tokens (after the causal shift) across the ENTIRE step, the
            same number on every rank.
    """
    per_token, _owner, _counts = _supervised_cells(logits, labels, positions, segments)
    return per_token.sum() / token_total


def drop_nonfinite_gradients(parameters) -> bool:
    """Clear EVERY gradient when any one holds a NaN or an infinity; True when it did.

    One non-finite element is enough to destroy a run: gradient clipping scales every gradient by
    max_norm / total_norm, a NaN norm makes that factor NaN, and the next optimizer step writes NaN
    into every weight. Gemma 4 does this about once in a few hundred steps under bf16 autocast (two
    of four runs on 2026-12-20; docs/LOG.md), because its backward pass amplifies bf16 rounding by
    orders of magnitude. With the gradients set to None the optimizer skips the step: no update, no
    momentum change, the schedule moves on. The caller counts and bounds the skips.
    """
    import torch

    held = [p for p in parameters if p.grad is not None]
    if all(bool(torch.isfinite(p.grad).all()) for p in held):
        return False
    for p in held:
        p.grad = None
    return True


def nonfinite_parameters(named_parameters) -> list[str]:
    """Names of the trainable parameters holding a NaN or an infinity (an adapter with any is not pushed)."""
    import torch

    return [name for name, p in named_parameters
            if p.requires_grad and not bool(torch.isfinite(p.detach()).all())]


def seq_mean_token_mean_loss(logits, labels, global_batch: int, positions=None, segments=None):
    """Per-example weighted causal-LM loss, invariant to micro-batch grouping.

    Each example contributes the mean cross-entropy over its OWN supervised tokens
    (labels != -100), scaled by 1/global_batch. Summing this over the micro-batches
    of a step reproduces the plain average of per-example losses — the same
    weighting a batch_size-1 x grad_accum-16 legacy run applies — no matter how the
    step was partitioned (verl calls this aggregation "seq-mean-token-mean").

    Args:
        logits: Float tensor from a forward WITHOUT labels: [batch, seq_len, vocab], or
            [batch, len(positions), vocab] when the forward was given
            `logits_to_keep=positions`.
        labels: Long tensor [batch, seq_len]; -100 marks unsupervised positions
            (prompt, padding, think-prefill — already baked by build_labels).
        global_batch: The step's total example count across ALL micro-batches; the
            constant divisor that makes the loss partition-independent.
        positions: The `supervised_positions(labels)` the logits were restricted to, or
            None for full-sequence logits.
        segments: For a PACKED row (batch 1, several examples end to end): long tensor
            [1, seq_len] giving each position's example index in 0..n-1. Each example is then
            its own row of the weighting — the per-example token-mean over its own supervised
            tokens — exactly as it would be unpacked. None means one example per batch row.

    Returns:
        Scalar loss tensor: sum over rows of (row token-mean) / global_batch.
    """
    import torch

    per_token, rows, counts = _supervised_cells(logits, labels, positions, segments)
    n_examples = counts.numel()
    per_example = torch.zeros(
        n_examples, dtype=per_token.dtype, device=per_token.device
    ).index_add(0, rows, per_token) / counts
    return per_example.sum() / global_batch


# Fixed cost of one forward+backward pass, in padded-cell equivalents: measured
# 2026-08-10 on the H200 A/B (docs/LOG.md) — ~1.2s/pass fixed against ~1.3ms/cell.
# Re-measure if the model, GPU, or recipe changes (belongs beside train_memory).
ALPHA_CELLS = 1000


def route_step(lengths: list[int], token_budget: int, world_size: int,
               alpha: int = ALPHA_CELLS, *, packed: bool = False) -> list[list[list[int]]]:
    """Partition one optimizer step's examples into per-rank micro-batch plans.

    Option-2 routing (2026-08-11 design discussion): pack all examples into passes
    first (tight rectangles — similar lengths share, minimal padding), deal the
    passes to ranks biggest-first onto the least-loaded rank (Graham's LPT), then
    repair: split a multi-row pass on an overloaded rank and re-deal, keeping the
    change only if the load profile strictly improves. A rank's clock is modelled
    as ``sum(rows x longest) + alpha x passes``; splitting a pass never adds cells
    (``n1*max1 + n2*max2 <= n*max``), so repair can only trade ~1 pass of overhead
    for balance.

    ``world_size == 1`` returns ``[plan_micro_batches(...)]`` verbatim — the
    single-GPU path is byte-identical to the verified 2026-08-10 behaviour.

    ``packed=True`` routes PACKS (`plan_packs`) instead of padded passes: a pass then costs
    its real tokens plus alpha, and a split cuts a pack's member list, which is sorted
    longest-first like a pass. Everything else — the deal, the repair, the guarantees — is
    the same code.

    The caller owns the DDP arithmetic this plan assumes (see DynamicBatchTrainer):
    every rank computes this same deterministic plan from the same lengths, runs
    only ``plans[rank]``, scales its loss by ``world_size`` (DDP averages gradients
    over ranks; x N then /N restores the plain 1/global_batch sum, so every example
    keeps exactly equal weight regardless of which rank ran it), and syncs only on
    its last local backward (unequal pass counts per rank are legal under no_sync).

    Returns:
        One plan per rank; each plan is a list of micro-batches of indices into
        `lengths`. Every index appears exactly once across all ranks.

    Raises:
        ValueError: a rank would be left with no pass (more ranks than splittable
            work — never the case for 16-example steps on <=8 GPUs).
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    passes = plan_packs(lengths, token_budget) if packed else plan_micro_batches(lengths, token_budget)
    if world_size == 1:
        return [passes]
    if not passes:
        return [[] for _ in range(world_size)]

    def cost(part: list[int]) -> int:
        if packed:
            return sum(lengths[i] for i in part) + alpha
        return len(part) * max(lengths[i] for i in part) + alpha

    def deal(parts: list[list[int]]) -> tuple[list[list[list[int]]], list[int]]:
        plans: list[list[list[int]]] = [[] for _ in range(world_size)]
        loads = [0] * world_size
        for i in sorted(range(len(parts)), key=lambda i: (-cost(parts[i]), i)):
            r = min(range(world_size), key=lambda k: (loads[k], k))
            plans[r].append(parts[i])
            loads[r] += cost(parts[i])
        return plans, loads

    def best_split(part: list[int]) -> tuple[list[int], list[int]]:
        # Rows arrive sorted descending (plan_micro_batches builds them that way),
        # so a single cut point suffices; pick the cut with the fewest total cells,
        # ties to the most even halves.
        n = len(part)
        if packed:  # cells are real tokens either way; cut for the most even halves
            cut = min(range(1, n), key=lambda c: (
                abs(sum(lengths[i] for i in part[:c]) - sum(lengths[i] for i in part[c:])), c))
        else:
            cut = min(range(1, n), key=lambda c: (
                c * lengths[part[0]] + (n - c) * lengths[part[c]], abs(n - 2 * c)))
        return part[:cut], part[cut:]

    def profile(loads: list[int]) -> tuple[int, ...]:
        return tuple(sorted(loads, reverse=True))

    # Repair: strictly improve the sorted load profile (makespan first, then the
    # rest — which also pulls work onto empty ranks). Each accepted split grows
    # the pass count, so the loop is bounded by the example count.
    for _ in range(len(lengths)):
        plans, loads = deal(passes)
        current = profile(loads)
        accepted = False
        for r in sorted(range(world_size), key=lambda k: (-loads[k], k)):
            splittable = [p for p in plans[r] if len(p) > 1]
            if not splittable:
                continue
            target = max(splittable, key=lambda p: (cost(p), p[0]))
            trial = [p for p in passes if p is not target] + list(best_split(target))
            _, trial_loads = deal(trial)
            if profile(trial_loads) < current:
                passes = trial
                accepted = True
                break
        if not accepted:
            break

    plans, _ = deal(passes)
    if any(not plan for plan in plans):
        raise ValueError(
            f"route_step cannot give all {world_size} ranks work from "
            f"{len(lengths)} examples in {len(passes)} passes; use fewer GPUs "
            "for this step size")
    return plans


def float32_attention_forward(module, query, key, value, attention_mask=None, **kwargs):
    """transformers' `sdpa` attention with the scores, the softmax and the weighted sum in float32.

    Under bf16 autocast the fused attention kernel is where Gemma 4 produces a NaN loss on Hopper
    GPUs (NVIDIA-NeMo/Automodel #2208, whose fix is this same change; here, one non-finite step
    in each of two 138-step runs on 2026-12-20). Query, key and value arrive in bf16 and the
    output goes back in the query's dtype, so every other layer runs as before."""
    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if attention_mask is not None and attention_mask.is_floating_point():
        attention_mask = attention_mask.float()
    if kwargs.get("position_bias") is not None:
        kwargs["position_bias"] = kwargs["position_bias"].float()
    with torch.autocast(query.device.type, enabled=False):
        out, weights = sdpa_attention_forward(
            module, query.float(), key.float(), value.float(), attention_mask, **kwargs)
    return out.to(query.dtype), weights


def use_float32_attention(enabled: bool = True) -> None:
    """Make `sdpa` mean `float32_attention_forward` for every model in this process (or undo it).

    The mask a model builds depends on the backend's NAME, so the name stays `sdpa` and only
    the function behind it changes."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if enabled:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = float32_attention_forward
    elif "sdpa" in ALL_ATTENTION_FUNCTIONS._local_mapping:
        del ALL_ATTENTION_FUNCTIONS["sdpa"]


def _ffpa_backend():
    """FFPA's CuTe-DSL backend, built once: the fastest of its backends on a Hopper card (docs/LOG.md 2027-01-01)."""
    global _FFPA_BACKEND
    if _FFPA_BACKEND is None:
        import ffpa_attn
        _FFPA_BACKEND = ffpa_attn.CuTeDSLBackend()
    return _FFPA_BACKEND


_FFPA_BACKEND = None


def ffpa_attention_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """A transformers attention function that runs one layer as plain causal attention under FFPA, with NO mask.

    FFPA (`ffpa-attn`) is a FlashAttention-style kernel for head sizes above 256, with a backward pass. transformers sends
    such a layer, and any layer that is handed a mask, to SDPA's math path, which builds the whole rows-by-rows table; on
    Gemma 4 that is the 10 global layers of head size 512 (measured 2027-01-01 on an H200: 1,086 ms a layer for one
    16k-token row forward and backward under SDPA with a padded batch's mask, 113 ms here).

    The padding mask is dropped, which is exact for the trainer's padded batches and only for them: `_collate_padded`
    pads on the RIGHT, and under causal attention no real token attends to a later position, so what the padded tail
    computes never reaches a position the loss reads. A mask whose last query row does not allow a prefix of the keys
    (left padding, or anything but causal attention) is refused.

    Args:
        module: The attention layer; its `sliding_window` must be unset (the kernel has no window).
        query: [batch, query heads, length, head size]. key, value: [batch, key/value heads, length, head size].
        attention_mask: The decoder's 4D mask for this layer type (boolean or additive), or None. Read only to be refused.
        dropout: Must be 0.
        scaling: The score scale; 1/sqrt(head size) when None. Gemma 4 passes 1.0.

    Returns:
        (output [batch, length, query heads, head size], None), as `sdpa_attention_forward` does.
    """
    import ffpa_attn
    import torch

    assert dropout == 0.0, f"the FFPA kernel has no attention dropout; this layer asks for {dropout}"
    assert not kwargs.get("sliding_window"), "the FFPA kernel runs full causal attention; this is a sliding-window layer"
    assert query.shape[2] == key.shape[2], "the FFPA path is for training passes, where queries and keys have one length"
    if attention_mask is not None:
        last = attention_mask[:, 0, -1, :]
        allowed = last if last.dtype == torch.bool else last == 0
        assert not (allowed[:, 1:] & ~allowed[:, :-1]).any(), (
            "the FFPA path needs a right-padded causal batch: this mask allows a key after one it forbids")
    out = ffpa_attn.ffpa_attn_func(query, key, value, is_causal=True,
                                   scale=query.shape[-1] ** -0.5 if scaling is None else scaling,
                                   enable_gqa=query.shape[1] != key.shape[1], backend=_ffpa_backend())
    return out.transpose(1, 2).contiguous(), None


# Backends that run a layer as causal attention with no mask. Exact for RIGHT-PADDED batches only (see above), so they are
# the per-layer backends a padded run may name, and a packed run may not.
CAUSAL_KERNELS = {"ffpa": ffpa_attention_forward}


def apply_causal_kernels(model, per_layer: dict) -> dict:
    """Run some layer types through a causal kernel that takes no mask. Padded batches only.

    The padded counterpart of `apply_per_layer_attention`: each moved layer gets its own config copy naming the kernel's
    attention function, and nothing else changes. The decoder still builds every mask in the model's own backend's form;
    a causal kernel ignores the one it is handed, which is why only `CAUSAL_KERNELS` may be named here.

    Args:
        model: The loaded model, before LoRA wraps it; its text decoder has `layer_types`.
        per_layer: `{layer_type: backend}`, e.g. `{"full_attention": "ffpa"}`.

    Returns:
        `{backend: number of layers moved to it}`.
    """
    import copy

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    unknown = sorted(set(per_layer.values()) - set(CAUSAL_KERNELS))
    assert not unknown, (f"attn_per_layer_type names {unknown} for a padded run; only a causal kernel that takes no mask "
                         f"({sorted(CAUSAL_KERNELS)}) is exact there")
    text_cfg = model.config.get_text_config()
    layer_types = list(text_cfg.layer_types)
    decoder = model.model.language_model if hasattr(model.model, "language_model") else model.model
    assert text_cfg.attention_dropout == 0.0, "a causal kernel has no attention dropout"
    moved, cfgs = {}, {}
    for layer_type, impl in per_layer.items():
        assert layer_type == "full_attention", f"a causal kernel runs full attention; {layer_type!r} layers have a window"
        ALL_ATTENTION_FUNCTIONS.register(impl, CAUSAL_KERNELS[impl])
        cfgs[layer_type] = copy.copy(text_cfg)
        cfgs[layer_type]._attn_implementation = impl
    for idx, layer in enumerate(decoder.layers):
        impl = per_layer.get(layer_types[idx])
        if impl:
            layer.self_attn.config = cfgs[layer_types[idx]]
            moved[impl] = moved.get(impl, 0) + 1
    assert moved, f"attn_per_layer_type {per_layer} matched no layer; this checkpoint has {sorted(set(layer_types))}"
    return moved


def apply_per_layer_attention(model, per_layer: dict) -> dict:
    """Run some layer types under another attention backend, WITH the mask that backend reads.

    transformers picks one backend per model: every attention layer looks its function up by
    `config._attn_implementation`, and the model builds its masks once per forward in that
    backend's form. For a packed row a FlashAttention model builds NO mask (the varlen kernel
    takes boundaries from the position ids), so a layer merely switched to sdpa would run plain
    causal attention over the whole pack and read every earlier example. That is what
    matboz/gemma4-train f4a7a8e2 did to Gemma 4's 10 global layers. Here each moved layer type
    gets its own config copy AND its mask rebuilt in its own backend's form, where
    transformers derives the block-diagonal mask from the restarting position ids.

    Packed rows only: the caller passes no 2D attention mask, and a padded batch is refused.

    Args:
        model: The loaded model, before LoRA wraps it; its text decoder has `layer_types`.
        per_layer: `{layer_type: backend}`, e.g. `{"full_attention": "sdpa"}`.

    Returns:
        `{backend: number of layers moved to it}`.
    """
    import copy

    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    text_cfg = model.config.get_text_config()
    layer_types = list(text_cfg.layer_types)
    decoder = model.model.language_model if hasattr(model.model, "language_model") else model.model
    build = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
    assert set(per_layer) <= set(build), f"attn_per_layer_type names unknown layer types: {sorted(set(per_layer) - set(build))}"
    assert not set(per_layer.values()) & set(CAUSAL_KERNELS), (
        f"{sorted(set(per_layer.values()) & set(CAUSAL_KERNELS))} takes no mask, so it would read across the examples of a "
        "packed row; it is for padded training (apply_causal_kernels)")
    mask_cfg, moved = {}, {}
    for layer_type, impl in per_layer.items():
        mask_cfg[layer_type] = copy.copy(text_cfg)
        mask_cfg[layer_type]._attn_implementation = impl
    for idx, layer in enumerate(decoder.layers):
        impl = per_layer.get(layer_types[idx])
        if impl:
            layer.self_attn.config = mask_cfg[layer_types[idx]]
            moved[impl] = moved.get(impl, 0) + 1
    assert moved, f"attn_per_layer_type {per_layer} matched no layer; this checkpoint has {sorted(set(layer_types))}"

    def rebuild_masks(_module, args, kwargs):
        masks = kwargs.get("attention_mask")
        assert masks is None or isinstance(masks, dict), (
            "attn_per_layer_type is for packed rows, which carry no 2D attention mask; this batch has one")
        embeds = kwargs.get("inputs_embeds")
        if embeds is None:     # called with token ids: the mask code only reads shape, dtype and device
            ids = kwargs["input_ids"] if kwargs.get("input_ids") is not None else args[0]
            embeds = _module.get_input_embeddings().weight.new_empty((*ids.shape, 1))
        common = dict(inputs_embeds=embeds, attention_mask=None, past_key_values=None,
                      position_ids=kwargs.get("position_ids"))
        if masks is None:      # a text-only model: the decoder would build every mask itself, in ONE backend's form
            masks = {layer_type: build[layer_type](config=text_cfg, **common) for layer_type in set(layer_types)}
        masks = dict(masks)
        for layer_type in per_layer:
            masks[layer_type] = build[layer_type](config=mask_cfg[layer_type], **common)
        kwargs["attention_mask"] = masks
        return args, kwargs

    decoder.register_forward_pre_hook(rebuild_masks, with_kwargs=True)
    return moved
