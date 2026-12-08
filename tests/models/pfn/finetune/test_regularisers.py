"""``L2SP``: zero at the anchor, hand-computed value and gradient after a perturbation, fail-fast checks."""
from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from pfns4neurostim.models.pfn.finetune.regularisers import L2SP

WEIGHT = 0.003
SHIFT = 0.25


def _toy() -> torch.nn.Module:
    torch.manual_seed(42)
    return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))


def test_penalty_is_zero_at_initialisation() -> None:
    model = _toy()
    penalty = L2SP(model, WEIGHT)(model)
    assert penalty.shape == () and penalty.item() == 0.0


def test_value_after_perturbing_one_parameter_matches_hand_computation() -> None:
    model = _toy()
    reg = L2SP(model, WEIGHT)
    with torch.no_grad():
        model[0].weight[1, 2] += SHIFT
    assert reg(model).item() == pytest.approx(WEIGHT * SHIFT ** 2, rel=1e-5)


def test_gradient_is_two_weight_times_the_displacement() -> None:
    model = _toy()
    reg = L2SP(model, WEIGHT)
    anchor = {name: p.detach().clone() for name, p in model.named_parameters()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * SHIFT)
    reg(model).backward()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, 2.0 * WEIGHT * (p.detach() - anchor[name]))


def test_snapshot_is_detached_from_later_updates() -> None:
    model = _toy()
    reg = L2SP(model, WEIGHT)
    with torch.no_grad():
        model[2].bias += SHIFT
    first = reg(model).item()
    assert first == pytest.approx(WEIGHT * SHIFT ** 2, rel=1e-5)
    assert reg(model).item() == first  # a call does not move the anchor


def test_frozen_parameters_are_not_penalised() -> None:
    model = _toy()
    model[0].weight.requires_grad_(False)
    reg = L2SP(model, WEIGHT)
    with torch.no_grad():
        model[0].weight += SHIFT
    assert reg(model).item() == 0.0


@pytest.mark.parametrize("weight", [-1e-3, math.nan, math.inf])
def test_invalid_weight_raises(weight: float) -> None:
    with pytest.raises(ValueError, match="weight"):
        L2SP(_toy(), weight)


def test_zero_weight_is_allowed_and_gives_zero() -> None:
    model = _toy()
    reg = L2SP(model, 0.0)
    with torch.no_grad():
        model[0].bias += SHIFT
    assert reg(model).item() == 0.0


def test_changed_parameter_names_raise() -> None:
    model = _toy()
    reg = L2SP(model, WEIGHT)
    other = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1), torch.nn.Linear(1, 1))
    with pytest.raises(ValueError, match="trainable parameters changed"):
        reg(other)
    model[0].weight.requires_grad_(False)
    with pytest.raises(ValueError, match="missing"):
        reg(model)


def test_model_without_trainable_parameters_raises() -> None:
    model = _toy().requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable"):
        L2SP(model, WEIGHT)


def test_on_the_tiny_tabpfn_the_penalty_is_zero_then_positive(tiny_regressor: Any) -> None:
    model = tiny_regressor.models_[0]
    reg = L2SP(model, WEIGHT)
    assert reg(model).item() == 0.0
    with torch.no_grad():
        next(model.parameters()).add_(SHIFT)
    assert reg(model).item() > 0.0
