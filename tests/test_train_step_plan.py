# ABOUTME: Drives the real DynamicBatchTrainer on CPU with a tiny random model and a step plan:
# ABOUTME: exactly N optimizer steps, the planned rows, the schedule over N, token-mean loss, resume.

"""`train.optimizer_steps` end to end, without the base model.

`src.train.train_lora` imports trl, which this repo installs on linux only, so the module is
skipped elsewhere. To run it on another platform:
`uv run --with trl==0.19.1 --with accelerate==1.14.0 --with peft==0.20.0 pytest tests/test_train_step_plan.py`.
"""

from __future__ import annotations

import copy
import math
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

import torch.nn.functional as F  # noqa: E402
from datasets import Dataset  # noqa: E402
from tokenizers import Tokenizer, models  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402
from transformers.optimization import get_cosine_schedule_with_warmup  # noqa: E402
from trl import SFTConfig  # noqa: E402

from src.train.dynamic_batching import StepPlan, shuffled_even_steps  # noqa: E402
from src.train.train_lora import DynamicBatchTrainer, _warmup_kwargs  # noqa: E402

N_ROWS, N_STEPS, SEED, GLOBAL_BATCH, LR, WARMUP, VOCAB = 47, 7, 0, 16, 1e-2, 0.05, 64


def _model():
    torch.manual_seed(1234)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
        pad_token_id=0, bos_token_id=1, eos_token_id=2))


def _tokenizer():
    tok = Tokenizer(models.WordLevel(vocab={f"t{i}": i for i in range(VOCAB)}, unk_token="t3"))
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t0", bos_token="t1",
                                   eos_token="t2", unk_token="t3")


def _dataset():
    """47 distinct rows of very different lengths, prompt tokens masked."""
    rng = random.Random(7)
    ids, labels = [], []
    for i in range(N_ROWS):
        n = rng.randint(6, 40)
        row = [rng.randrange(4, VOCAB) for _ in range(n)]
        row[0], row[1] = 4 + i % 60, 4 + (i * 7) % 60
        prompt = rng.randint(1, n - 2)
        ids.append(row)
        labels.append([-100] * prompt + row[prompt:])
    assert len({tuple(r) for r in ids}) == N_ROWS
    return Dataset.from_dict({"input_ids": ids, "labels": labels})


class _Recording(DynamicBatchTrainer):
    """Records the rows, learning rate and loss of every optimizer step."""

    def __init__(self, *args, row_of, stop_after=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.row_of, self.stop_after = row_of, stop_after
        self.seen, self.lrs, self.losses = [], [], []

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self.stop_after is not None and len(self.seen) >= self.stop_after:
            raise KeyboardInterrupt("simulated dead pod")
        self.seen.append([self.row_of[tuple(f["input_ids"])] for f in inputs])
        self.lrs.append(self.optimizer.param_groups[0]["lr"])
        loss = super().training_step(model, inputs, num_items_in_batch)
        self.losses.append(float(loss))
        return loss


def _trainer(out_dir, ds, plan, *, stop_after=None):
    args = SFTConfig(
        output_dir=str(out_dir), num_train_epochs=1.0,
        per_device_train_batch_size=GLOBAL_BATCH, gradient_accumulation_steps=1,
        learning_rate=LR, lr_scheduler_type="cosine",
        **_warmup_kwargs(WARMUP, len(ds), GLOBAL_BATCH, 1.0, steps_per_epoch=len(plan)),
        weight_decay=0.0, logging_steps=1, save_strategy="steps", save_steps=3,
        save_total_limit=5, max_length=128, packing=False, report_to="none", seed=SEED,
        dataset_kwargs={"skip_prepare_dataset": True}, use_cpu=True, max_grad_norm=1e9,
        bf16=False, fp16=False)
    return _Recording(
        model=_model(), args=args, train_dataset=ds, processing_class=_tokenizer(),
        data_collator=lambda f: f, token_budget=60, global_batch=GLOBAL_BATCH, pad_token_id=0,
        packing=False, loss_agg="token_mean", step_plan=plan,
        row_of={tuple(r): i for i, r in enumerate(ds["input_ids"])}, stop_after=stop_after)


def _token_mean(model, ds, rows):
    """The step's loss with no trainer code: summed cross-entropy over its supervised tokens."""
    model = copy.deepcopy(model).eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in rows:
            ids, lab = torch.tensor([ds[i]["input_ids"]]), torch.tensor([ds[i]["labels"]])
            logits = model(input_ids=ids, use_cache=False).logits
            total += float(F.cross_entropy(logits[0, :-1].float(), lab[0, 1:],
                                           ignore_index=-100, reduction="sum"))
            count += int(lab[0, 1:].ne(-100).sum())
    return total / count


def _cosine(n_steps):
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=LR)
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(n_steps * WARMUP), n_steps)
    out = []
    for _ in range(n_steps):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return out


def test_a_step_plan_gives_exactly_n_steps_on_the_schedule_over_n(tmp_path):
    ds = _dataset()
    plan = StepPlan(shuffled_even_steps(N_ROWS, N_STEPS, SEED))
    trainer = _trainer(tmp_path / "full", ds, plan)
    expected_first_loss = _token_mean(trainer.model, ds, plan.steps[0])
    trainer.train()

    assert trainer.state.global_step == trainer.state.max_steps == N_STEPS
    assert trainer.seen == plan.steps                              # the planned rows, in order
    assert sorted({len(s) for s in trainer.seen}) == [6, 7]        # 47 rows over 7 steps
    assert trainer.lrs == pytest.approx(_cosine(N_STEPS), abs=1e-12)
    # Token weighting over the step: not scaled by the fixed `global_batch`.
    assert trainer.losses[0] == pytest.approx(expected_first_loss, abs=1e-5)


def test_a_dead_run_resumes_on_the_same_plan_and_ends_on_the_same_weights(tmp_path):
    ds = _dataset()
    plan = StepPlan(shuffled_even_steps(N_ROWS, N_STEPS, SEED))
    whole = _trainer(tmp_path / "whole", ds, plan)
    whole.train()

    dead = _trainer(tmp_path / "resume", ds, StepPlan(shuffled_even_steps(N_ROWS, N_STEPS, SEED)),
                    stop_after=5)
    with pytest.raises(KeyboardInterrupt):
        dead.train()
    checkpoint = max((tmp_path / "resume").glob("checkpoint-*"),
                     key=lambda p: int(p.name.split("-")[-1]))
    taken = int(checkpoint.name.split("-")[-1])
    resumed = _trainer(tmp_path / "resume", ds, StepPlan(shuffled_even_steps(N_ROWS, N_STEPS, SEED)))
    resumed.train(resume_from_checkpoint=str(checkpoint))

    assert resumed.state.global_step == N_STEPS
    assert resumed.seen == plan.steps[taken:]
    final = lambda t: torch.cat([p.detach().flatten() for p in t.model.parameters()])  # noqa: E731
    assert float((final(resumed) - final(whole)).abs().max()) < 1e-6
