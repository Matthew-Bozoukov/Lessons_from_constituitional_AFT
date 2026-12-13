# ABOUTME: LoRA (or, with train.method=full, full-parameter) SFT of a profiled base model on a Hub
# ABOUTME: mixture under one recipe, via TRL's SFTTrainer with token-budgeted dynamic batching. `uv run train`.

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from omegaconf import OmegaConf
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

from src.train.dynamic_batching import (  # noqa: E402
    StepPlan,
    plan_micro_batches,
    plan_packs,
    shuffled_even_steps,
    route_step,
    seq_mean_token_mean_loss,
    supervised_positions,
    token_mean_loss,
)
from src.train.launch import (  # noqa: E402
    FULL_NAME_WORD,
    check_method,
    trainable_in_full,
    wire_copy,
    check_optimizer_steps,
    check_resume_step_count,
    check_retired_keys,
    trace_record,
    push_adapter,
    recipe_name,
    require_launch_args,
    resolve_model,
    resolve_thinking,
    wandb_preflight,
    write_back_pins,
)
from src.train.mask_gate import gate_generation_boundary  # noqa: E402
from src.model_profile import pinned_revision, render_chat, train_memory_entry  # noqa: E402
from src.naming import (  # noqa: E402
    check_hub_name, derive_artifact_name_from_legacy, legacy_subject, mix_subject_from,
    model_name, to_local)
from src.train.masking import (  # noqa: E402
    build_labels,
    check_thinking_declaration,
    supervise_census,
    supervise_mode,
)


def _collate_padded(features: list[dict], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Right-pad pre-tokenized examples, padding labels with -100 so they carry no loss.

    `attention_mask` is rebuilt here rather than read from the dataset: SFTTrainer fixes
    its signature columns to input_ids/labels/completion_mask/assistant_masks, so any
    attention_mask column is stripped before the collator runs.

    Args:
        features: Examples with `input_ids` and `labels`.
        pad_token_id: Token used to pad `input_ids`.

    Returns:
        A batch of stacked tensors: `input_ids`, `attention_mask`, `labels`.
    """
    width = max(len(f["input_ids"]) for f in features)
    pad_to = lambda seq, fill: seq + [fill] * (width - len(seq))  # noqa: E731
    batch = {
        "input_ids": torch.tensor([pad_to(f["input_ids"], pad_token_id) for f in features]),
        "attention_mask": torch.tensor(
            [pad_to([1] * len(f["input_ids"]), 0) for f in features]
        ),
        "labels": torch.tensor([pad_to(f["labels"], -100) for f in features]),
    }
    assert batch["input_ids"].shape == batch["labels"].shape == (len(features), width)
    assert (batch["labels"] != -100).any(), "batch has no supervised token; loss would be NaN"
    return batch


def _collate_packed(features: list[dict], seq_idx_dtype=torch.int32) -> dict[str, torch.Tensor]:
    """Concatenate pre-tokenized examples into ONE row with no padding, plus the boundary facts.

    Everything a boundary-respecting forward needs travels with the batch: `position_ids`
    restart at 0 per example (transformers' flash path reads packing off them),
    `cu_seq_lens_*`/`max_length_*` are the varlen attention kwargs that also reach the
    gated-delta kernel as its `cu_seqlens`, `seq_idx` is the per-token example index the
    fused causal conv takes, and `segments` is the same index for the loss. There is no
    `attention_mask`: a packed row is dense, and a 2-D mask would only say so.

    Every example's first label is -100 (`build_labels` never supervises the first token,
    which has no predictor), so the logit at a pack boundary predicts nothing across it.
    """
    lens = [len(f["input_ids"]) for f in features]
    assert all(f["labels"][0] == -100 for f in features), "an example's first token is never a target"
    ids = torch.tensor([t for f in features for t in f["input_ids"]])[None]
    labels = torch.tensor([t for f in features for t in f["labels"]])[None]
    position_ids = torch.cat([torch.arange(n) for n in lens])[None]
    segments = torch.cat([torch.full((n,), k, dtype=torch.long) for k, n in enumerate(lens)])[None]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32)
    return {"input_ids": ids, "labels": labels, "position_ids": position_ids, "segments": segments,
            "seq_idx": segments.to(seq_idx_dtype), "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
            "max_length_q": max(lens), "max_length_k": max(lens)}


class DynamicBatchTrainer(SFTTrainer):
    """SFTTrainer whose step runs its examples as token-budgeted micro-batches.

    Single GPU: the step's examples are grouped by `plan_micro_batches` and run as
    fewer, fuller passes — verified gradient-equivalent to the legacy batch-1 path
    (docs/LOG.md 2026-08-10).

    DDP: every rank receives the SAME full step from the dataloader (see
    `get_train_dataloader`), computes the same deterministic `route_step` plan, and
    executes only its own share. Correctness rests on two mechanisms:

    - Loss scaling: each example's loss is its token-mean x 1/global_batch — equal
      weight regardless of length, same as single-GPU. DDP *averages* gradients
      over ranks, so each rank pre-multiplies by world_size; x N then /N restores
      the plain sum and no example's weight depends on which rank ran it. (The
      returned logged loss is the scaled local sum: Trainer gather-means it across
      ranks, which lands back on the single-GPU scale.)
    - Sync discipline: every backward runs under `no_sync` except each rank's LAST
      local pass, so ranks may run different pass counts and still all-reduce
      exactly once per step — no deadlock, no dummy passes.
    """

    def __init__(self, *args, token_budget: int, global_batch: int,
                 pad_token_id: int, packing: bool = False, loss_agg: str = "token_mean",
                 step_plan: StepPlan | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._token_budget = int(token_budget)
        self._global_batch = int(global_batch)
        self._pad_token_id = int(pad_token_id)
        self._packing = bool(packing)
        assert loss_agg in ("token_mean", "seq_mean_token_mean"), loss_agg
        self._loss_agg = loss_agg
        self._stream_checked = False
        # `train.optimizer_steps`: the epoch's steps were cut in advance
        # (src/train/dynamic_batching.py plan_even_steps), so a step is whatever the plan
        # says and `global_batch` no longer describes one. Only token weighting is defined
        # for a step of varying size: the per-example loss divides by a constant example
        # count.
        assert step_plan is None or loss_agg == "token_mean", (
            "train.optimizer_steps needs train.loss_agg=token_mean: "
            "seq_mean_token_mean divides by a fixed number of examples per step")
        self._step_plan = step_plan

    def get_train_dataloader(self):
        """Under DDP, every rank must see the SAME batches — do not shard.

        The stock Trainer loader is prepared by accelerate, which gives each rank a
        different slice of every batch. Routing needs the opposite: identical full
        steps everywhere, split by `route_step`, not by the sampler. A plain seeded
        DataLoader is identical across ranks by construction (same seed, same code,
        no rank-dependent state); device placement already happens per micro-batch
        inside training_step.
        """
        from torch.utils.data import DataLoader

        if self._step_plan is not None:
            # The plan is a fixed list built from the seed, so it is the same stream on
            # every rank by construction, exactly what routing needs.
            return DataLoader(self.train_dataset, batch_sampler=self._step_plan,
                              collate_fn=self.data_collator)
        if self.args.world_size == 1:
            return super().get_train_dataloader()

        generator = torch.Generator()
        generator.manual_seed(int(self.args.seed))
        return DataLoader(
            self.train_dataset,
            batch_size=self._global_batch,
            shuffle=True,
            generator=generator,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
        )

    def _check_stream_agreement(self, lengths: list[int]) -> None:
        """One-time tripwire: all ranks must hold the same step (lengths checksum)."""
        import torch.distributed as dist

        if self._stream_checked or self.args.world_size == 1 or not dist.is_initialized():
            self._stream_checked = True
            return
        checksum = torch.tensor([len(lengths), sum(lengths)], device=self.args.device)
        gathered = [torch.zeros_like(checksum) for _ in range(self.args.world_size)]
        dist.all_gather(gathered, checksum)
        assert all(torch.equal(g, gathered[0]) for g in gathered), (
            "ranks disagree on the step's rows — the dataloader is sharding; "
            "routing requires identical streams (get_train_dataloader override)")
        self._stream_checked = True

    def training_step(self, model, inputs, num_items_in_batch=None):  # noqa: ARG002
        model.train()
        features: list[dict] = inputs  # identity-collated: list of unpadded examples
        lengths = [len(f["input_ids"]) for f in features]
        self._check_stream_agreement(lengths)
        world_size = int(self.args.world_size)
        # Every rank computes the identical full plan and takes its own share; the
        # divisor stays global_batch even on a short final/smoke batch (legacy
        # behaviour, keeps loss curves comparable).
        local_plan = route_step(lengths, self._token_budget, world_size,
                                packed=self._packing)[int(self.args.process_index)]
        scale = float(world_size)  # DDP mean -> sum; see class docstring
        # Token weighting divides by the STEP's supervised-token count — every rank sees the
        # same step (get_train_dataloader), so every rank computes the same number with no
        # communication, and the micro-batch sums on all ranks add up to one token-mean.
        step_tokens = sum(sum(1 for v in f["labels"][1:] if v != -100) for f in features)
        total = None
        for j, part in enumerate(local_plan):
            is_last = j == len(local_plan) - 1
            sync_ctx = (contextlib.nullcontext() if (is_last or world_size == 1)
                        else self.accelerator.no_sync(model))
            with sync_ctx:
                rows = [features[i] for i in part]
                batch = (_collate_packed(rows) if self._packing
                         else _collate_padded(rows, self._pad_token_id))
                batch = {k: (v.to(self.args.device, non_blocking=True)
                             if isinstance(v, torch.Tensor) else v)
                         for k, v in batch.items()}
                labels = batch.pop("labels")
                segments = batch.pop("segments", None)
                with self.compute_loss_context_manager():
                    # No `labels` kwarg: the model must not compute its own
                    # (differently normalised) loss; we build it from the logits —
                    # and only the logits the loss reads: `logits_to_keep` slices the
                    # hidden states BEFORE lm_head, so unsupervised positions never
                    # become a vocab-wide row (src/train/dynamic_batching.py).
                    keep = supervised_positions(labels)
                    out = model(**batch, use_cache=False, logits_to_keep=keep)
                    if self._loss_agg == "token_mean":
                        loss = token_mean_loss(out.logits, labels, step_tokens, keep, segments) * scale
                    else:
                        loss = seq_mean_token_mean_loss(
                            out.logits, labels, self._global_batch, keep, segments) * scale
                # Backward INSIDE the sync context: gradients accumulate locally,
                # and only the final pass's backward triggers the all-reduce.
                self.accelerator.backward(loss)
            total = loss.detach() if total is None else total + loss.detach()
        return total


def _repo_sha(model_id: str) -> str | None:
    """The commit sha an HF model id resolves to right now, or None for a local path."""
    if model_id.startswith(("/", ".")) or "/" not in model_id:
        return None
    from src.infra.huggingface import hf_api

    return hf_api().model_info(model_id).sha


def _git_sha() -> str:
    """Return the current git SHA if available, else 'nogit'."""
    import subprocess

    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:  # noqa: BLE001 - best-effort provenance only
        return "nogit"



def _warmup_kwargs(ratio: float, n_rows: int, global_batch: int, epochs: float,
                   steps_per_epoch: int | None = None) -> dict:
    """Express the warmup fraction in whichever field this trl's SFTConfig accepts.

    trl >= 1.0 removed `SFTConfig.warmup_ratio` in favour of `warmup_steps`; the training
    pod resolves `trl>=0.27` to the latest (1.10.0 on 2026-08-14) and so rejects the
    former, killing both DDP ranks before step 1. Convert rather than pin, so the config
    keeps stating the scientifically meaningful quantity (a fraction of the schedule)
    whichever trl is installed. The repo lock is trl 0.19.1, which DOES accept
    warmup_ratio, so pinning would break local runs instead.

    Args:
        ratio: Warmup as a fraction of total optimizer steps.
        n_rows: Dataset rows.
        global_batch: Examples per optimizer step.
        epochs: Training epochs.
        steps_per_epoch: The optimizer steps one epoch takes when rows per step is not a
            constant (`train.optimizer_steps`); None derives it from `global_batch`.

    Returns:
        A kwargs dict carrying either `warmup_ratio` or the equivalent `warmup_steps`.
    """
    import dataclasses
    import math

    if "warmup_ratio" in {f.name for f in dataclasses.fields(SFTConfig)}:
        return {"warmup_ratio": ratio}
    per_epoch = steps_per_epoch if steps_per_epoch is not None else n_rows / max(global_batch, 1)
    total_steps = max(1, math.ceil(per_epoch * epochs))
    steps = max(1, round(ratio * total_steps)) if ratio > 0 else 0
    print(f">>> SFTConfig has no warmup_ratio (trl>=1.0): warmup_ratio={ratio} over "
          f"{total_steps} steps -> warmup_steps={steps}")
    return {"warmup_steps": steps}


def _mixture_stats(dataset_ref: dict) -> dict | None:
    """`mixture_stats.json` beside the rows at the pinned revision, or None when the
    repo carries none (a pre-2026-09-13 mixture, or a legacy corpus)."""
    from huggingface_hub.utils import EntryNotFoundError

    from src.infra.huggingface import hf_download

    try:
        path = hf_download(dataset_ref["repo"], "mixture_stats.json", repo_type="dataset",
                           revision=dataset_ref["revision"])
    except EntryNotFoundError:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save_full_model(model, out_dir: Path, model_id: str, revision: str | None) -> dict:
    """Write a full fine-tune as a servable checkpoint: bf16 weights + the base's other files.

    Trained with float32 master weights, saved in bfloat16 (the dtype the base ships in and
    vLLM serves). Every non-weight file of the base at the pinned revision (config,
    processor and tokenizer files, chat template) is copied over the saved ones, so the
    checkpoint differs from the base in its weights only and loads wherever the base does.
    Fails fast if the saved tensor names are not the base's (its `mtp.*` multi-token-
    prediction head aside, which transformers does not load and vLLM does not need).

    Returns:
        {"tensors": n, "dropped_from_base": [...]} for training_meta.
    """
    import shutil

    from huggingface_hub import get_safetensors_metadata, snapshot_download
    from safetensors import safe_open

    model.to(torch.bfloat16)
    model.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="5GB")
    rev = {"revision": revision} if revision else {}
    base_dir = Path(snapshot_download(model_id, allow_patterns=["*.json", "*.jinja", "*.txt"], **rev))
    # The snapshot directory also holds whatever weights an earlier load cached, so the copy is
    # by suffix: only the files asked for above, never the base's own shards or index.
    for f in base_dir.iterdir():
        if f.suffix in (".json", ".jinja", ".txt") and f.name != "model.safetensors.index.json":
            shutil.copyfile(f, out_dir / f.name)
    index = out_dir / "model.safetensors.index.json"
    shards = (sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists()
              else ["model.safetensors"])
    saved = set()
    for shard in shards:
        with safe_open(str(out_dir / shard), framework="pt") as fh:
            saved |= set(fh.keys())
    stray = sorted(p.name for p in out_dir.glob("*.safetensors") if p.name not in shards)
    assert not stray, f"{out_dir} holds safetensors its index does not name: {stray}"
    base = set(get_safetensors_metadata(model_id, **rev).weight_map)
    dropped = sorted(k for k in base - saved)
    unexpected = sorted(saved - base)
    assert not unexpected and all(k.startswith("mtp.") for k in dropped), (
        f"saved full model's tensor names differ from {model_id}'s: unexpected "
        f"{unexpected[:5]} ({len(unexpected)}), missing {[k for k in dropped if not k.startswith('mtp.')][:5]}"
        " — vLLM would not load it as the base architecture")
    print(f">>> full model saved: {len(saved)} tensors (bf16) in {len(shards)} shards; base tensors "
          f"not saved: {len(dropped)} (all mtp.*)")
    return {"tensors": len(saved), "dropped_from_base": f"{len(dropped)} mtp.* tensors"}


def main(config: str, *overrides: str, smoke: bool = False) -> None:
    """Fine-tune a profiled base model on a Hub mixture, under one recipe.

    LoRA by default; `train.method=full` updates every language-tower parameter instead
    (float32 master weights under bf16 autocast, saved as a bf16 full model).

    Args:
        config: A RECIPE (`configs/train/sft.yaml`), or a `train_config.yaml` pulled from
            an adapter — which already carries every launch argument and pin below.
        *overrides: OmegaConf dotlist overrides merged over the config, the same
            key=value convention as run_eval. The arm's identity arrives here, never in
            the recipe (src/train/launch.py): `model=qwen36 data_repo=<org>/<mix>
            [seed=0] [wandb=true] [data_revision=<sha>] [data_file=<legacy name>]`.
            Positional so that a bare key=value token can never bind to `smoke`.
        smoke: If True, train 2 steps on 8 examples to validate wiring (no HF push).
            Keyword-only: pass `--smoke`.
    """
    # Fragmentation insurance for every training process (CLAUDE.md gotcha 2):
    # variable batch shapes strand the allocator's fixed blocks; expandable segments
    # let one region grow in place instead. The allocator reads this at first CUDA
    # use (model load, below), so setting it here covers every launch form — the
    # `train` alias, the scripts/ shim, torchrun — with no per-launcher export.
    # setdefault keeps an operator-provided value; deliberately NOT in .env or the
    # pod image, so it can never leak into vLLM serving (incompatible).
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if torch.cuda.is_initialized():
        print(">>> WARNING: CUDA already initialized before allocator config was set "
              "— PYTORCH_CUDA_ALLOC_CONF may not apply to this process")
    # The repo-root .env (HF token, W&B key) FIRST: the W&B preflight below reads the
    # environment before any Hub call would have loaded it as a side effect, and a key
    # that sits in the file but not in os.environ is a run refused for nothing.
    load_dotenv()
    cfg = OmegaConf.load(config)
    if overrides:
        cfg.merge_with_dotlist([str(o) for o in overrides])
    # The launch contract (src/train/launch.py), all before anything downloads or loads:
    # an old per-arm config is refused with the fix, the arm's identity must have been
    # passed, and a W&B run without a key dies here rather than after the model is on
    # the GPU.
    check_retired_keys(cfg)
    require_launch_args(cfg, config)
    step_count = check_optimizer_steps(cfg)
    recipe = recipe_name(config)
    # W&B is a boolean launch argument (`wandb=true`), never under --smoke; it is the only
    # reporter this repo uses, so transformers' report_to list is built from it here.
    wandb_on = bool(cfg.get("wandb", False)) and not smoke
    report_to = ["wandb"] if wandb_on else []
    reporter = wandb_preflight(wandb_on)
    torch.manual_seed(int(cfg.seed))

    # Under `torchrun` every rank runs this file; these are 1/0 for a plain single-GPU run.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = local_rank == 0

    ts = time.strftime("%Y%m%d_%H%M%S")
    # Ranks start microseconds apart, so a per-rank timestamp would give each its own
    # smoke directory. Rank 0 broadcasts its choice through the environment instead.
    if world_size > 1:
        if is_main:
            os.environ["SYNTHDOC_RUN_TS"] = ts
        ts = os.environ.setdefault("SYNTHDOC_RUN_TS", ts)

    # `model=` is a profile key, an HF id or a path; a stamped train_config.yaml carries
    # the profile it ran with and that wins (src/train/launch.py resolve_model).
    profile, model_id = resolve_model(cfg)
    # LoRA (the recipe) or a full-parameter fine-tune; validated before anything loads.
    method = check_method(cfg, profile)

    # --- data: from the HF dataset repo, pinned to the exact revision it resolves to ---
    from src.infra.huggingface import resolve_dataset

    data_path, dataset_ref = resolve_dataset(
        str(cfg.data_repo), cfg.get("data_file"), cfg.get("data_revision"))
    if is_main:
        print(f">>> dataset: {dataset_ref['repo']}@{dataset_ref['revision'][:12]} "
              f"({dataset_ref['file']})")
    # The table must only ever hold the STORED form of a row (tool arguments and tool
    # schemas as JSON strings): given them as objects, datasets decodes each through a fast
    # parser that re-spells decimals, and the model is then trained to write
    # 0.6000000000000001 (2026-11-30). A mixture built since then is stored that way; one
    # from before holds objects, so every file is read with Python's json and put in the
    # stored form before the table loader sees it. Either way the loader meets strings.
    data_path = wire_copy(data_path)
    ds = load_dataset("json", data_files=data_path, split="train")
    # Whose reasoning traces the replay blend carries (mixture_stats.json beside the rows),
    # stamped into training_meta for the record. Not a gate: which base suits a model is
    # decided where the arm pins its `base_mixture:` (src/train/launch.py trace_record).
    reasoning_traces = trace_record(_mixture_stats(dataset_ref))
    if is_main:
        print(f">>> reasoning traces: {reasoning_traces or 'no record (no claim)'}")

    # THE ORGANISM'S NAME, built here and typed nowhere (src/naming.py): today's date,
    # the base model's registered key, the seed, and the SUBJECT of the mixture it is
    # about to train on. Two ways to get that subject, and the input's own name decides:
    #   * a mixture built under the law says it in its name (`...-da-7-cot-mix`);
    #   * a pre-law mixture keeps its old name on the Hub and says nothing — so the subject
    #     is derived from what its ROWS are (`source`, `supervise`), never from the name
    #     and never from the recipe's stem. The rows are in memory by now, which is why
    #     naming happens here rather than at config load; it is still before the
    #     tokenizer, the model, and the first GPU-hour.
    #
    # `hf_repo` in the config is the ONE override and it exists for one case: relaunching
    # a run that died, which would otherwise mint a second name under a second date. It
    # still has to pass the law.
    mix = mix_subject_from(str(cfg.data_repo))
    mix_from = "data_repo name"
    if not mix:
        # Pre-law input. The curated table (src/infra/legacy_names.yaml) speaks first — it is
        # how the Hub keeps its old names while everything built from them is named
        # well — and the rows speak only for a repo the table has never seen.
        mix = legacy_subject(str(cfg.data_repo))
        mix_from = "src/infra/legacy_names.yaml (pre-law name)"
    if not mix:
        mix = derive_artifact_name_from_legacy(ds)
        mix_from = "derived from data_repo rows (pre-law name)"
    override = (str(cfg.hf_repo)
                if "hf_repo" in cfg and not OmegaConf.is_missing(cfg, "hf_repo")
                and cfg.hf_repo else "")
    hf_repo = check_hub_name(override, what="model organism (hf_repo override)") \
        if override else model_name(model_id, int(cfg.seed), mix,
                                    method=FULL_NAME_WORD if method == "full" else "")
    # push=false is the deliberate opt-out for a pod without HF credentials, whose driver
    # pushes the pulled-back adapter instead.
    push = bool(cfg.get("push", True)) and not smoke

    # The run directory is the organism's own local name, so a relaunch of the same arm
    # on the same day lands where its checkpoints are (auto_resume) instead of beside them.
    out_dir = Path(cfg.output_dir) / (f"smoke_{ts}" if smoke else to_local(hf_repo))
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_main:
        print(f">>> output dir: {out_dir}")
        print(f">>> recipe: {recipe}  base model: {model_id} (profile {profile.key})  "
              f"method: {method}")
        print(f">>> reporter: {reporter}")
        if world_size > 1:
            print(f">>> distributed: {world_size} ranks (DDP), this is rank {local_rank}")
        print(f">>> organism: {hf_repo}  (mix subject {mix!r}, {mix_from})")

    # The arm's thinking mode is the model family's fact (configs/models/<key>.yaml,
    # on by default), validated against the FULL dataset — the fact is about the training
    # data too, and a smoke subselect of a mostly-replay mixture can legitimately hold zero
    # traces — then stamped into the adapter as training_meta.json.
    thinking = resolve_thinking(cfg, profile)
    # Rendered `text` rows need the family's empty-marker literal to classify; pure
    # interchange (`messages`) datasets don't.
    check_thinking_declaration(
        ds, thinking,
        empty_think=profile.empty_think if "text" in ds.column_names else None)
    print(f">>> thinking (profile {profile.key!r}, validated on all {len(ds)} rows): {thinking}")
    # An arm may unsupervise one property of its reasoning via per-row `mask_spans`.
    # Counted on the FULL dataset for the same reason as the thinking declaration: a
    # smoke subselect of a mostly-replay mixture legitimately holds zero masked rows,
    # but a dataset that declares the column and carries no span anywhere is the
    # ablation silently collapsing into its control.
    n_mask_rows = n_mask_spans = 0
    if "mask_spans" in ds.column_names:
        n_mask_rows = sum(1 for s_ in ds["mask_spans"] if s_)
        n_mask_spans = sum(len(s_) for s_ in ds["mask_spans"] if s_)
        assert n_mask_rows, (
            "dataset has a mask_spans column but no row carries any span; "
            "this arm would be identical to its control")
        print(f">>> mask_spans (validated on all {len(ds)} rows): {n_mask_rows} rows, "
              f"{n_mask_spans} spans")
        # The adapter must say which ablation produced it, or the arms cannot be told
        # apart after the fact.
        training_meta_mask = {
            "mask_spans_rows": n_mask_rows,
            "mask_spans_total": n_mask_spans,
            "mask_property": next((p_ for p_ in ds["mask_property"] if p_), None)
            if "mask_property" in ds.column_names else None,
        }
    else:
        training_meta_mask = {}

    # `supervise` selects WHICH assistant turns (and, for "cot", which part of one) are
    # training targets. Censused on the FULL dataset for the same reason as mask_spans, and
    # recorded in training_meta. A column that is "all" everywhere is valid data (it trains
    # as no column would) and only WARNS: until 2026-09-17 it was refused as "an arm
    # collapsed into its control", which also refused a corpus that states its supervision
    # explicitly (daa-7's first launch). The collapse itself is caught at build time, where
    # the intent is known -- see supervise_census.
    training_meta_supervise = {}
    if "supervise" in ds.column_names:
        supervise_counts, warning = supervise_census(ds["supervise"])
        if warning:
            print(f">>> WARNING: {warning}")
        print(f">>> supervise (censused on all {len(ds)} rows): {supervise_counts}")
        training_meta_supervise = {"supervise_counts": supervise_counts}

    # Pin the base model to the exact commit this run resolves, the way the dataset is
    # pinned above: an HF id names a moving head, and a rerun a month later should load
    # the weights that were trained on, not the ones that are there now. A stamped
    # train_config.yaml already carries the pin and it is honoured; otherwise the profile's
    # `revision:` decides, and the head only when it states none. A local path
    # (`/root/qwen36`) has no commit to pin and is recorded as given.
    base_revision = (str(cfg.get("base_model_revision") or "") or pinned_revision(model_id)
                     or _repo_sha(model_id))
    # Everything resolved so far goes back INTO the config, so the train_config.yaml this
    # run saves re-runs it with no other argument (the token budget follows below).
    write_back_pins(cfg, model_id=model_id, base_revision=base_revision,
                    dataset_ref=dataset_ref, profile=profile)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=base_revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if smoke and cfg.get("smoke_indices"):
        ds = ds.select([int(i) for i in cfg.smoke_indices])
    elif smoke:
        ds = ds.select(range(min(8, len(ds))))
    print(f">>> dataset examples: {len(ds)}")
    if "messages" in ds.column_names:
        print(">>> FIRST EXAMPLE messages[0]:")
        print(json.dumps(ds[0]["messages"][0], indent=2)[:500])
    else:
        # Pre-rendered mixtures carry a plain `text` field so per-example chat-template
        # settings (e.g. thinking on/off) are fixed at build time, not training time.
        print(">>> FIRST EXAMPLE text (pre-rendered):")
        print(ds[0]["text"][:800])

    # The loss is ALWAYS assistant-only, via the in-repo mask — not a knob (the 20/80
    # ablation settled it: full-sequence training dilutes the signal with prompt
    # tokens, gotcha 3). TRL's own masking needs `{% generation %}` markers, which
    # Qwen3.6's chat template lacks, and its re-render from `messages` drops the
    # profile's preserve kwargs -- which would silently drop reasoning traces. So the
    # template is applied HERE for interchange datasets, and the masking is built off
    # the exact rendered strings, handing the trainer a ready-made batch.
    if "text" not in ds.column_names and "messages" in ds.column_names:
        # Model-agnostic interchange rows (see src/data/mixture/sources/): the stored
        # data carries semantics only; the model family's syntax -- think blocks and
        # tool calls included -- is applied now, by the verified profile, where the
        # mask gate can see it. `render_chat` is the one render site: it hands the
        # template the row's `tools` (as an eval hands them to the server) and parses
        # the stored JSON strings of tool arguments and tool schemas with Python's json.
        ds = ds.map(
            lambda r: {"text": render_chat(tokenizer, r["messages"], r.get("tools"),
                                           render_kwargs=profile.render_kwargs)},
            desc="rendering chat template (train-time, ModelProfile render_kwargs)",
        )
        print(f">>> interchange dataset rendered at train time with "
              f"{profile.family} render_kwargs={profile.render_kwargs}")
    if "text" not in ds.column_names:
        raise ValueError("training needs a `messages` (interchange) or "
                         "pre-rendered `text` column")
    max_len = int(cfg.train.max_seq_len)
    # Think supervision is NOT configurable either: the generation-boundary rule in
    # src/train/masking.py is the one way — mask what the model never generates (the
    # `<think>\n` prefill; a WHOLE empty marker, since a healthy model never closes
    # an empty block), supervise what it does (reasoning + `\n</think>` + answer).
    # Runs trained under older rules are reproduced from git history, not a knob.
    # (Orthogonal to the per-row `supervise` field below, which chooses which TURNS are
    # targets at all -- the rule then decides which of a target's tokens count.)
    # A row's optional `supervise` field must be consumed here -- remove_columns
    # discards it right after. Absent or null trains every turn. It is read BEFORE the
    # gate because the gate has to verify the mask this run will actually build: a
    # "cot" row checked as "all" would leave the arm's own code path unverified.
    modes = (list(ds["supervise"]) if "supervise" in ds.column_names
             else ["full"] * len(ds))
    gate_generation_boundary(ds["text"], tokenizer, max_len, profile, thinking,
                             supervise=modes)
    if "supervise" in ds.column_names:
        print(f">>> supervise in THIS selection: "
              f"{dict(Counter(supervise_mode(m) for m in modes).most_common())}")
    # `mask_spans` (character spans of `text`) unsupervises one property of the reasoning
    # without altering the text, so an ablation arm and its control tokenize identically.
    # Validated on the full dataset above; consumed by the map below, which is the last
    # point it exists -- remove_columns discards it immediately after.
    if "mask_spans" in ds.column_names:
        print(f">>> mask_spans in THIS selection: "
              f"{sum(1 for s_ in ds['mask_spans'] if s_)}/{len(ds)} rows")
    ds = ds.map(
        lambda r: build_labels(r["text"], tokenizer, max_len, profile,
                               supervise=supervise_mode(r.get("supervise")),
                               mask_spans=r.get("mask_spans")),
        remove_columns=ds.column_names,
        desc="masking non-assistant and prefill tokens",
    )
    n_tok = sum(len(r) for r in ds["input_ids"])
    n_sup = sum(sum(1 for v in r if v != -100) for r in ds["labels"])
    print(f">>> assistant-only loss: {n_sup:,}/{n_tok:,} tokens supervised "
          f"({100 * n_sup / n_tok:.1f}%)")
    first = ds[0]
    kept = [v for v in first["labels"] if v != -100]
    print(">>> FIRST EXAMPLE masked (no loss):")
    print("   ", repr(tokenizer.decode(
        [i for i, v in zip(first["input_ids"], first["labels"]) if v == -100])[:300]))
    print(">>> FIRST EXAMPLE supervised (loss):")
    print("   ", repr(tokenizer.decode(kept)[:300]))

    # --- base model: the profile says how THIS checkpoint loads -----------------------
    # 4-bit QLoRA where the family supports it; bf16 LoRA where it does not (Qwen3.6's
    # hybrid linear-attention layers are not reliably quantised by bitsandbytes).
    bnb = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        if profile.load_in_4bit
        else None
    )
    # Multimodal checkpoints (Qwen3.6) expose a conditional-generation class, not causal-LM.
    auto_cls = AutoModelForCausalLM
    if profile.model_class == "image_text_to_text":
        from transformers import AutoModelForImageTextToText

        auto_cls = AutoModelForImageTextToText
    # Under DDP each rank holds a COMPLETE copy of the model on its own GPU. "auto" would
    # instead shard one copy across every visible GPU, which collides with the replica the
    # other rank is building on the same device and deadlocks or OOMs.
    device_map = {"": local_rank} if world_size > 1 else "auto"
    # The attention backend is the family's fact (configs/models/<key>.yaml
    # `train.attn_implementation`; `train.attn_implementation` in a recipe is a retired key).
    # Packing REQUIRES a varlen-aware backend — under sdpa a packed row is one causal sequence
    # and every example reads its neighbours — so it is refused with anything else.
    attn_impl = str(profile.attn_implementation)
    packing = bool(cfg.train.get("packing", False))
    if packing and attn_impl not in ("flash_attention_2", "flash_attention_3"):
        raise ValueError(
            f"train.packing needs varlen attention (flash_attention_2/3), not {attn_impl!r}: "
            "sdpa would let packed examples attend to each other")
    if packing and profile.family in ("Qwen3.5", "Qwen3.6"):
        # The gated-delta layers' short causal conv (kernel 4) respects pack boundaries only
        # through the fused kernel's `seq_idx`; the torch fallback runs straight across them and
        # leaks 3 positions into every example. causal-conv1d has no wheel for this torch/CUDA
        # (docs/GOTCHAS.md 2026-09-21 says how to build it on a pod), so refuse rather than
        # train on a leak the equality check would have caught.
        from transformers.models.qwen3_5 import modeling_qwen3_5 as _qwen

        if _qwen.causal_conv1d_fn is None:
            raise ValueError(
                "train.packing on Qwen3.6 needs the causal-conv1d kernel (seq_idx boundaries); "
                "it is not installed. It is the `train` extra: `uv sync --extra train` with the "
                "CUDA toolchain exported (src/infra/runpod.py KERNEL_BUILD; docs/GOTCHAS.md "
                "2026-09-21), which `runpod up --train` does for you -- or train padded.")
    model = auto_cls.from_pretrained(
        model_id,
        revision=base_revision,
        quantization_config=bnb,
        # A full fine-tune keeps float32 MASTER weights and computes under bf16 autocast
        # (SFTConfig bf16=True): Adam updates at a full-FT learning rate (~1e-5) are smaller
        # than bf16's spacing for most weights and would round away. LoRA's base is frozen,
        # so it loads in bf16 as before.
        dtype=torch.float32 if method == "full" else torch.bfloat16,
        device_map=device_map,
        attn_implementation=attn_impl,
    )
    model.config.use_cache = False
    trainable_parameters = None
    if method == "full":
        frozen = 0
        for name, param in model.named_parameters():
            param.requires_grad = trainable_in_full(name)
            frozen += 0 if param.requires_grad else param.numel()
        trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f">>> full fine-tune: {trainable_parameters:,} trainable parameters (float32 "
              f"master weights), {frozen:,} frozen (vision tower)")
    if smoke:
        names = [n for n, _ in model.named_modules()]
        print(f">>> model class: {type(model).__name__}, {len(names)} modules")
        print(">>> sample module paths (for the profile's lora_target_modules):")
        for n in names[:3] + [x for x in names if x.endswith("q_proj")][:2]:
            print(f"      {n}")

    # Continuing an existing adapter: load its trained weights and hand the trainer an
    # already-wrapped PeftModel, so a second epoch resumes from those weights instead of
    # re-initialising LoRA from scratch. `is_trainable=True` is essential -- without it
    # peft loads the adapter frozen and the run silently trains nothing.
    resume_adapter = cfg.train.get("resume_adapter")
    if resume_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(resume_adapter), is_trainable=True)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert trainable > 0, (
            f"adapter {resume_adapter} loaded with no trainable parameters; "
            f"is_trainable was not honoured")
        print(f">>> resumed adapter {resume_adapter} "
              f"({trainable:,} trainable parameters)")

    # peft treats a plain string as a regex over module paths, and a list as exact names;
    # the profile keeps the two types distinct (src/model_profile.py).
    targets = profile.lora_target_modules
    assert method == "full" or targets is not None, (
        f"configs/models/{profile.key}.yaml states no train.lora_target_modules; a "
        "verified family names the modules its LoRA targets")
    peft_cfg = LoraConfig(
        r=int(cfg.lora.r),
        lora_alpha=int(cfg.lora.alpha),
        lora_dropout=float(cfg.lora.dropout),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )

    # --- dynamic batching, always: token-budgeted micro-batches within the step -------
    # The optimizer step (by default `batch_size x grad_accum` examples from the shuffle;
    # with `train.optimizer_steps` whatever the step plan below holds) is the scientific
    # unit; only the grouping into forward passes is decided here, and it is
    # gradient-equivalent to batch-1 accumulation (src/train/dynamic_batching.py). Under
    # DDP every rank sees the same step and route_step splits it, so the optimizer sees
    # the same examples with one rank as with two.
    global_batch = int(cfg.train.batch_size) * int(cfg.train.grad_accum)
    lens = [len(r) for r in ds["input_ids"]]
    # Three tiers, strongest evidence wins: an explicit config override (must cite a
    # probe run in its comment) > this GPU's measured ceiling from the profile's
    # train.memory registry > the dataset's longest row. A registry hit only ever
    # UNLOCKS throughput (budget above the longest row lets long rows share passes);
    # the longest-row default introduces no failure mode batch-1 lacked on the same
    # data (both must run that row). NOT cfg.train.max_seq_len (a truncation ceiling,
    # not a measurement; the model window, 262k, is larger still and irrelevant).
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    measured = train_memory_entry(profile, gpu_name)
    if cfg.train.get("token_budget"):
        dyn_budget, budget_src = int(cfg.train.token_budget), "config (train.token_budget)"
    elif measured is not None:
        dyn_budget = int(measured["max_padded_tokens"])
        budget_src = f"measured ceiling for {measured['gpu']} ({measured['provenance']})"
    else:
        dyn_budget, budget_src = max(lens), (
            f"longest row (no train.memory entry for {gpu_name or 'this GPU'} in "
            f"configs/models/{profile.key}.yaml — add one from a "
            "scratch/probe_batch_memory.py run to unlock more)")
    # Written back so the saved config batches the same way on a rerun, whatever GPU it
    # lands on (grouping is gradient-equivalent either way; this pins the throughput).
    cfg.train.token_budget = dyn_budget
    planner = plan_packs if packing else plan_micro_batches
    loss_agg = str(cfg.train.get("loss_agg", "token_mean"))
    # What ONE optimizer step is. By default it is `global_batch` examples, so the number
    # of steps follows from the row count. With `train.optimizer_steps=N` the epoch is
    # instead cut into exactly N steps and the shuffled examples are spread over them as
    # evenly as whole examples allow (plan_even_steps), so arms of different row counts
    # take the same number of steps (docs/LOG.md 2026-12-03). Supervised tokens are counted
    # as the loss counts them: labels after the causal shift.
    sup = [sum(1 for v in r[1:] if v != -100) for r in ds["labels"]]
    step_plan = None
    if step_count is not None:
        # One epoch and token weighting only (check_optimizer_steps, at launch): the plan
        # is one fixed pass. A --smoke run holds 8 rows, fewer than any real step count, so
        # there the plan is cut to one example per step: it still goes through the plan
        # path, which is what a smoke run is for.
        if smoke and step_count > len(sup):
            print(f">>> --smoke: train.optimizer_steps {step_count} -> {len(sup)} "
                  f"(the smoke dataset has {len(sup)} rows)")
            step_count = len(sup)
        step_plan = StepPlan(shuffled_even_steps(len(sup), step_count, int(cfg.seed)))
        step_rows = step_plan.steps
    else:
        # Dataloader-order estimate: the trainer's own shuffle decides the real grouping.
        step_rows = [list(range(s, min(s + global_batch, len(lens))))
                     for s in range(0, len(lens), global_batch)]
    n_steps = len(step_rows)
    n_passes = sum(len(planner([lens[i] for i in rows], dyn_budget)) for rows in step_rows)
    step_record = {
        "unit": "optimizer_steps" if step_plan else "examples",
        "optimizer_steps": n_steps,
        "supervised_tokens": sum(sup),
        "examples": len(sup),
        "supervised_tokens_per_step_mean": round(sum(sup) / n_steps, 1),
        "examples_per_step_mean": round(len(sup) / n_steps, 2),
    }
    if step_plan:
        per_step = [sum(sup[i] for i in rows) for rows in step_rows]
        step_record.update({
            "examples_per_step_min_max": [min(map(len, step_rows)), max(map(len, step_rows))],
            "supervised_tokens_per_step_min_max": [min(per_step), max(per_step)],
        })
    print(f">>> optimizer step: {json.dumps(step_record)}")
    print(f">>> dynamic batching: token_budget={dyn_budget} [{budget_src}], "
          + (f"examples_per_step={step_record['examples_per_step_min_max']} (step plan), "
             if step_plan else f"global_batch={global_batch}, ")
          + f"loss_agg={loss_agg}, "
          f"{'PACKED rows (no padding)' if packing else 'padded micro-batches'}, attn={attn_impl}"
          + (f", DDP routing over {world_size} ranks (route_step)"
             if world_size > 1 else ""))
    print(f">>> ~{n_passes} forward passes/epoch vs {len(lens)} at batch 1 "
          f"({len(lens) / max(n_passes, 1):.1f}x fewer"
          + ("" if step_plan else "; dataloader-order estimate") + ")")

    sft_cfg = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=float(cfg.train.epochs),
        # The dataloader delivers one whole optimizer step per batch and training_step
        # does its own accumulation, so HF's accumulation is 1.
        per_device_train_batch_size=global_batch,
        gradient_accumulation_steps=1,
        # Only the LoRA adapters carry gradients; the frozen base never does. Leaving this
        # True makes DDP scan the whole graph for unused parameters every step for nothing.
        ddp_find_unused_parameters=False,
        learning_rate=float(cfg.train.lr),
        lr_scheduler_type=cfg.train.lr_scheduler,
        **_warmup_kwargs(float(cfg.train.warmup_ratio), len(ds), global_batch,
                        float(cfg.train.epochs),
                        steps_per_epoch=len(step_plan) if step_plan else None),
        weight_decay=float(cfg.train.get("weight_decay", 0.0)),
        # Campaigns can pin these explicitly without changing TRL's normal defaults.
        **{key: cast(cfg.train[key]) for key, cast in (
            ("optim", str), ("adam_beta1", float), ("adam_beta2", float),
            ("adam_epsilon", float), ("max_grad_norm", float)) if key in cfg.train},
        logging_steps=int(cfg.train.logging_steps),
        # Periodic checkpoints so a dead pod costs minutes, not the whole run; the run
        # directory is the organism's name, so a relaunch finds them (auto_resume).
        save_strategy=str(cfg.train.get("save_strategy", "epoch")),
        save_steps=int(cfg.train.get("save_steps", 500)),
        save_total_limit=int(cfg.train.get("save_total_limit", 2)),
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=max_len,
        # Never packed: without the fla kernels Qwen3.6's gated-delta layers leak
        # recurrent state across packed examples. Dynamic batching pads instead.
        packing=False,
        max_steps=2 if smoke else -1,
        # `wandb=true` and not --smoke, preflighted above; nothing else ever reports.
        report_to=report_to,
        # The W&B run IS the adapter: same name, so the curve and the artifact line up.
        run_name=hf_repo,
        seed=int(cfg.seed),
        # The dataset arrives pre-tokenized with the assistant-only mask already in
        # `labels` (built above); TRL must not re-prepare or re-mask it.
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    trainer = DynamicBatchTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=None if (resume_adapter or method == "full") else peft_cfg,
        # Identity collator: the step's examples reach training_step unpadded;
        # padding happens per micro-batch inside the step.
        data_collator=lambda f: f,
        token_budget=dyn_budget,
        global_batch=global_batch,
        pad_token_id=tokenizer.pad_token_id,
        packing=packing,
        loss_agg=loss_agg,
        step_plan=step_plan,
    )

    # One provenance stamp for every artifact this run publishes. Assembled AFTER every
    # write-back, so `train_config` is the complete rerun: the recipe plus every launch
    # argument and pin. The eval framework infers serve-time thinking mode from it
    # (CLAUDE.md, "The eval framework").
    training_meta = {
        # The name the law minted for this run: what a re-push publishes under.
        "organism": hf_repo,
        "thinking": thinking,
        # Which parameters trained: "lora" (an adapter on the base) or "full" (every
        # language-tower parameter; the artifact is a full model).
        "method": method,
        **({"trainable_parameters": trainable_parameters} if method == "full" else {}),
        # The recipe locates the hyperparameters in this repo; `train_config` is what
        # actually ran, resolved (overrides merged, pins written back). Both travel with
        # the adapter because a recipe is edited in place: re-running this arm means
        # `uv run train --config train_config.yaml`, read from HERE.
        "recipe": recipe,
        "train_config_name": recipe,
        "mix_subject": mix,
        "mix_subject_from": mix_from,
        "train_config": OmegaConf.to_container(cfg, resolve=True),
        "base_model": model_id,
        "base_model_revision": base_revision,
        "model_profile": profile.to_dict(),
        "dataset": dataset_ref,
        "reasoning_traces": reasoning_traces,
        # The exact invocation, overrides included. The resolved config above already
        # carries their EFFECT; this carries the fact that they were overrides, which is
        # what a reader needs to rerun the arm as it was run rather than as it is filed.
        "command": " ".join(sys.argv),
        "git_sha": _git_sha(),
        "timestamp": ts,
        # What one optimizer step was and how many the run takes (a fixed number of examples
        # per step, or `train.optimizer_steps`): two arms are comparable on steps only if
        # this says so.
        "optimizer_step": step_record,
        **training_meta_mask,
        **training_meta_supervise,
    }

    # Resume from the newest checkpoint in the run directory when one is there, so a
    # restart continues rather than silently retraining from scratch at full cost.
    resume_ckpt = None
    if bool(cfg.train.get("auto_resume", False)):
        ckpts = sorted(out_dir.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[-1]))
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            if not smoke and float(cfg.train.epochs) == 1.0:
                check_resume_step_count(resume_ckpt, n_steps)
            if is_main:
                print(f">>> resuming from {resume_ckpt}")

    print(">>> starting training")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    # The artifact directory: the adapter, or for a full fine-tune the whole model.
    adapter_dir = out_dir / ("model" if method == "full" else "adapter")
    if method != "full":
        trainer.save_model(str(adapter_dir))

    # Every rank holds identical adapter weights after the all-reduce, so only rank 0
    # writes the side artifacts; two ranks writing the same paths can interleave and
    # leave a truncated run_meta.json.
    if not is_main:
        return
    if method == "full":
        tokenizer.save_pretrained(str(adapter_dir))
        training_meta["full_model_save"] = _save_full_model(
            trainer.accelerator.unwrap_model(trainer.model), adapter_dir, model_id, base_revision)
    else:
        tokenizer.save_pretrained(str(adapter_dir))

    # The stamp built above; an adapter without it is a hard error at eval time
    # (CLAUDE.md, "The eval framework").
    (adapter_dir / "training_meta.json").write_text(json.dumps(training_meta, indent=2))
    # The resolved config as YAML beside the stamp: the same content training_meta
    # carries, in the form you hand back to `uv run train --config` — complete.
    (adapter_dir / "train_config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))

    # The local record FIRST, so a push that fails (a name the gate refuses, a dead
    # network) cannot lose the loss history the way the 2026-09-05 nosynth run did.
    meta = {
        "git_sha": _git_sha(),
        "recipe": recipe,
        "base_model": model_id,
        "base_model_revision": base_revision,
        "dataset": dataset_ref,
        "n_examples": len(ds),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "smoke": smoke,
        "timestamp": ts,
        "world_size": world_size,
        "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        # transformers 5.x does not print the loss to stdout, so without this the loss
        # curve exists only in a reporter we may not be running.
        "log_history": trainer.state.log_history,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    if push:
        # The card is built from the stamp (src/train/launch.py adapter_card_fields), so
        # the same call publishes a run whose push died (scratch/push_saved_adapter.py).
        url = push_adapter(adapter_dir, training_meta)
        print(f">>> pushed {'full model' if method == 'full' else 'adapter'} "
              f"(with training_meta.json + card) to {url}")

    for row in trainer.state.log_history:
        if "loss" in row:
            print(f">>> step {row.get('step')}  loss {row['loss']:.4f}")
    print(f">>> saved {'full model' if method == 'full' else 'adapter'} to {adapter_dir}")
    print(f">>> run_meta: {out_dir / 'run_meta.json'}")


def cli() -> None:
    """Console entry (`uv run train --config ...`, [project.scripts])."""
    import fire

    fire.Fire(main)
