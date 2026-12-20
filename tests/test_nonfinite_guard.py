# ABOUTME: The trainer's guard against a non-finite gradient: the step is skipped whole, never clipped into NaN weights,
# ABOUTME: and a parameter that did go non-finite is named so the run refuses to push it.
import torch

from src.train.dynamic_batching import drop_nonfinite_gradients, nonfinite_parameters


def _model_with_gradients():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    model(torch.randn(3, 4)).sum().backward()
    return model


def test_finite_gradients_are_left_alone():
    model = _model_with_gradients()
    before = [p.grad.clone() for p in model.parameters()]
    assert drop_nonfinite_gradients(model.parameters()) is False
    assert all(torch.equal(p.grad, b) for p, b in zip(model.parameters(), before))


def test_one_nan_clears_every_gradient_and_the_optimizer_then_changes_nothing():
    for bad in (float("nan"), float("inf")):
        model = _model_with_gradients()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.01)
        weights = [p.detach().clone() for p in model.parameters()]
        model[1].weight.grad[0, 0] = bad
        assert drop_nonfinite_gradients(model.parameters()) is True
        assert all(p.grad is None for p in model.parameters())
        # What the Trainer does next: clip, then step. Neither may touch a weight.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        assert all(torch.equal(p.detach(), w) for p, w in zip(model.parameters(), weights))


def test_clipping_a_nan_gradient_is_what_the_guard_prevents():
    # The failure the guard exists for: one NaN element, clipped, makes every weight NaN in one step.
    model = _model_with_gradients()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    model[1].weight.grad[0, 0] = float("nan")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    assert len(nonfinite_parameters(model.named_parameters())) == 4


def test_nonfinite_parameters_names_only_trainable_tensors_that_are_broken():
    model = _model_with_gradients()
    assert nonfinite_parameters(model.named_parameters()) == []
    with torch.no_grad():
        model[0].bias[1] = float("inf")
        model[1].bias[0] = float("nan")
    model[1].bias.requires_grad_(False)
    assert nonfinite_parameters(model.named_parameters()) == ["0.bias"]
