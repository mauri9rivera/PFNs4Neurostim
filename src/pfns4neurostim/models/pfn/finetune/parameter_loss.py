"""Second loss term of the recruitment-curve finetuning: errors in threshold, S50 and saturation (version E; user, 2026-12-30).

The predicted mean is read on the task's 100-point grid and put in rise units, ``z = (mean - floor_mean - offset) / rise``
(0 at the baseline, 1 at the plateau of the TRUE curve). In TabPFN's standardised units a context with a tiny SD would give
an unbounded error; in rise units it cannot.

* **Threshold and S50** are the crossings of ``z`` at 10 % and 50 % of the rise, as scored by
  :mod:`pfns4neurostim.evaluation.recruitment_test`. A hard crossing has no useful gradient, so both the true and the
  predicted curve go through one smooth operator (:func:`soft_crossing`): the share of the grid that lies below the level,
  ``mean(sigmoid((level - z) / tau))``. For a rising curve it is the crossing intensity as ``tau -> 0``, and it is always defined.
* **Saturation** is ``z`` at the highest intensity.
* A parameter counts only when the TRUE curve has it in range: it crosses the level inside [0, 1], or it has reached
  ``SATURATION_FRACTION`` of its rise at the highest intensity. Otherwise its term is absent, not zero error.
* Each error goes through a Huber loss (quadratic up to ``HUBER_BETA``, then linear), so one extreme prediction cannot dominate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from pfns4neurostim.data.recruitment_prior.generator import CurveTask

__all__ = ["PARAMETERS", "ParameterTarget", "parameter_target", "soft_crossing", "parameter_losses", "grid_mean_in_rise_units"]

#: The three parameters, in the order of every vector of this module.
PARAMETERS: tuple[str, ...] = ("threshold", "s50", "saturation")
#: Levels of the two crossings, as fractions of the rise (the levels of ``threshold_err`` and ``half_max_err``).
CROSSING_LEVELS: tuple[float, float] = (0.1, 0.5)
#: Share of its rise a true curve must reach in range to have a saturation (``evaluate.saturation_fraction``).
SATURATION_FRACTION = 0.95
#: Error below which the Huber loss is quadratic: 5 % of the tested range (crossings) or of the rise (saturation).
HUBER_BETA = 0.05


@dataclass(frozen=True)
class ParameterTarget:
    """The true curve of one task, as the loss needs it.

    Attributes:
        z_true: True mean on the store grid in rise units, shape [G].
        in_range: Which of :data:`PARAMETERS` the true curve has inside the tested range, shape [3].
        shift: ``(context mean - floor_mean - offset) / rise``: rise-unit value of a standardised 0.
        scale: ``context SD / rise``: rise units per standardised unit.
    """

    z_true: np.ndarray
    in_range: np.ndarray
    shift: float
    scale: float


def parameter_target(task: CurveTask) -> ParameterTarget:
    """Build the loss target of one task.

    Args:
        task: A synthetic task (knobs ``offset``, ``rise``, ``floor_mean`` and a ``mean_grid``).

    Returns:
        The target.

    Raises:
        ValueError: On a non-positive rise or a constant context.
    """
    rise = float(task.knobs["rise"])
    base = float(task.knobs["floor_mean"]) + float(task.knobs["offset"])
    sd = float(np.std(task.y_context))
    if not (rise > 0.0 and sd > 0.0):
        raise ValueError(f"task {task.index}: rise {rise} and context SD {sd} must be > 0.")
    z = (np.asarray(task.mean_grid, dtype=np.float64) - base) / rise                        # [G]
    crosses = [bool(z[0] < level and (z >= level).any()) for level in CROSSING_LEVELS]
    return ParameterTarget(z_true=z, in_range=np.array([*crosses, bool(z[-1] >= SATURATION_FRACTION)]),
                           shift=(float(np.mean(task.y_context)) - base) / rise, scale=sd / rise)


def soft_crossing(z: torch.Tensor, level: float, tau: float) -> torch.Tensor:
    """Share of the grid lying below ``level``: ``mean(sigmoid((level - z) / tau))`` over the last axis.

    Args:
        z: Curves in rise units on an even grid over [0, 1], shape [..., G].
        level: Level in rise units.
        tau: Smoothing, in rise units, > 0.

    Returns:
        Intensities in (0, 1), shape [...].
    """
    return torch.sigmoid((level - z) / tau).mean(dim=-1)


def grid_mean_in_rise_units(logits: torch.Tensor, bardist: Any, target: ParameterTarget) -> torch.Tensor:
    """Predicted mean on the grid in rise units.

    Args:
        logits: Bar logits at the grid points, shape [E, G, L].
        bardist: The standardised-space bar distribution of the batch.
        target: The task's target.

    Returns:
        ``z``, shape [E, G].
    """
    return bardist.mean(logits) * target.scale + target.shift


def parameter_losses(z: torch.Tensor, target: ParameterTarget, tau: float) -> torch.Tensor:
    """Huber error of each parameter, averaged over the estimators.

    Args:
        z: Predicted mean on the grid in rise units, shape [E, G].
        target: The task's target.
        tau: Smoothing of the crossings, rise units.

    Returns:
        One loss per entry of :data:`PARAMETERS`, shape [3]; exactly 0 where the true curve does not have the parameter.
    """
    truth = torch.as_tensor(target.z_true, dtype=z.dtype, device=z.device)                  # [G]
    errors = [soft_crossing(z, level, tau) - soft_crossing(truth, level, tau) for level in CROSSING_LEVELS]
    errors.append(z[..., -1] - truth[-1])
    e = torch.stack(errors, dim=-1)                                                         # [E, 3]
    losses = torch.nn.functional.smooth_l1_loss(e, torch.zeros_like(e), reduction="none", beta=HUBER_BETA).mean(dim=0)  # [3]
    return losses * torch.as_tensor(target.in_range, dtype=z.dtype, device=z.device)
