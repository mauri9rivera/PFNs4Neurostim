"""L2 penalty toward the pretrained weights ("L2-SP"; finetuning plan Step 5).

Public contract (``loop.py`` codes against it): :class:`L2SP`.
"""
from __future__ import annotations

import math

import torch

__all__ = ["L2SP"]


class L2SP:
    """``weight * sum_i ||theta_i - theta0_i||^2`` over the trainable parameters, theta0 snapshotted at construction.

    Zero at initialisation. AdamW's own weight decay must be 0 when this is used (decided 2026-12-07). The snapshot is
    one detached copy of the trainable parameters, on each parameter's own device (the memory cost is one extra copy
    of the weights). Only parameters with ``requires_grad`` at construction are penalised; they are matched by name,
    so the model must keep the same trainable parameters for the lifetime of the penalty.

    Args:
        model: The model being finetuned (its current weights are the anchor theta0).
        weight: Penalty weight, finite and >= 0.

    Raises:
        ValueError: If ``weight`` is negative or non-finite, or the model has no trainable parameter.
    """

    def __init__(self, model: torch.nn.Module, weight: float) -> None:
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"L2SP weight must be finite and >= 0, got {weight!r}.")
        self.weight = float(weight)
        self._anchor: dict[str, torch.Tensor] = {
            name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        if not self._anchor:
            raise ValueError("L2SP: the model has no trainable parameter to anchor.")

    def __call__(self, model: torch.nn.Module) -> torch.Tensor:
        """The penalty as a scalar tensor on the parameters' device (differentiable).

        Args:
            model: The model whose trainable parameters are compared with the snapshot.

        Returns:
            ``weight * sum ||theta - theta0||^2``, shape [] (zero at initialisation).

        Raises:
            ValueError: If the model's trainable parameter names differ from the snapshot.
        """
        current = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if current.keys() != self._anchor.keys():
            missing = sorted(self._anchor.keys() - current.keys())
            extra = sorted(current.keys() - self._anchor.keys())
            raise ValueError(f"L2SP: trainable parameters changed since the snapshot; missing {missing}, new {extra}.")
        squares = [(p - self._anchor[name]).pow(2).sum() for name, p in current.items()]   # each []
        return self.weight * torch.stack([s.to(squares[0].device) for s in squares]).sum()  # []
