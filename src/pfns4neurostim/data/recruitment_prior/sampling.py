"""Draw and validation primitives shared by every axis of the recruitment-curve prior (plan Step 2).

One definition of "draw an option by weight", "uniform / log-uniform draw on a declared range" and "fail fast on a
non-finite or non-positive value", imported by :mod:`.families`, :mod:`.axes`, :mod:`.noise` and :mod:`.placement`,
so every axis switches off and validates the same way. An option of weight 1 switches an axis off; a degenerate range
``[v, v]`` returns ``v`` exactly.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

__all__ = ["require_finite", "require_positive", "draw_option", "draw_uniform", "draw_log_uniform", "draw_integer"]


def require_finite(**values: object) -> None:
    """Raise ``ValueError`` naming every non-finite entry (fail fast, CLAUDE.md section 4)."""
    for name, value in values.items():
        arr = np.asarray(value, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite, got {value!r}")


def require_positive(**values: float) -> None:
    """Raise ``ValueError`` naming every entry that is not strictly positive."""
    for name, value in values.items():
        if not value > 0:
            raise ValueError(f"{name} must be > 0, got {value!r}")


def draw_option(weights: Mapping[str, float], rng: np.random.Generator) -> str:
    """Draw an option name with probability proportional to its weight.

    Args:
        weights: Option name -> non-negative weight (need not sum to 1, must sum to > 0).
        rng: Random generator.

    Returns:
        The drawn option name.
    """
    names = list(weights)
    w = np.array([weights[n] for n in names], dtype=float)  # [n_options]
    if not np.all(np.isfinite(w)) or np.any(w < 0) or not w.sum() > 0:
        raise ValueError(f"weights must be finite, non-negative and sum to > 0, got {dict(weights)!r}")
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def _bounds(bounds: Sequence[float], name: str) -> tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError(f"{name}: expected [low, high], got {bounds!r}")
    low, high = float(bounds[0]), float(bounds[1])
    require_finite(**{name: [low, high]})
    if low > high:
        raise ValueError(f"{name}: low > high in {bounds!r}")
    return low, high


def draw_uniform(bounds: Sequence[float], rng: np.random.Generator, name: str = "range") -> float:
    """Uniform draw on ``[low, high]``; a degenerate range (low == high) returns that value.

    Args:
        bounds: ``[low, high]``.
        rng: Random generator.
        name: Name used in error messages.

    Returns:
        The draw.
    """
    low, high = _bounds(bounds, name)
    return low if low == high else float(rng.uniform(low, high))


def draw_log_uniform(bounds: Sequence[float], rng: np.random.Generator, name: str = "range") -> float:
    """Log-uniform draw on ``[low, high]`` (both > 0); a degenerate range returns that value exactly.

    Args:
        bounds: ``[low, high]``.
        rng: Random generator.
        name: Name used in error messages.

    Returns:
        The draw.
    """
    low, high = _bounds(bounds, name)
    if not low > 0:
        raise ValueError(f"{name}: log-uniform range must be positive, got {bounds!r}")
    return low if low == high else float(math.exp(rng.uniform(math.log(low), math.log(high))))


def draw_integer(bounds: Sequence[float], rng: np.random.Generator, name: str = "range") -> int:
    """Uniform integer draw on the inclusive range ``[low, high]`` (both integral); a degenerate range returns it.

    Args:
        bounds: ``[low, high]``, integral values.
        rng: Random generator.
        name: Name used in error messages.

    Returns:
        The draw.
    """
    low, high = _bounds(bounds, name)
    if low != int(low) or high != int(high):
        raise ValueError(f"{name}: integer range must have integral ends, got {bounds!r}")
    return int(low) if low == high else int(rng.integers(int(low), int(high) + 1))
