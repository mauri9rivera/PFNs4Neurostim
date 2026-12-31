"""Axes 7, 8 and 9 of the recruitment-curve prior: context size, context placement and query intensities.

Spec: ``.research_assistant/docs/technical-notes/generator_spec.md`` (Axes 7-9). Declared values:
``configs/generator/recruitment_prior_mvp.yaml`` (``context_size``, ``placement``, ``query`` blocks).

Every axis takes its option weights from the config, so an axis is switched off by giving one option weight 1.
Placement and query modes live in registries keyed by the YAML option names (:data:`PLACEMENT_MODES`,
:data:`QUERY_MODES`), so a Stage 3 mode is one new entry. ``clustered`` (weight 0) is registered as a function that
raises :class:`NotImplementedError` with the plan stage that implements it.

**Queries around the rise (Axis 9, ``around_rise``; user, 2026-12-30).** Each query is drawn around one of two centres,
the 10 % point of the rise (the threshold as it is scored, not the rectified-logistic's own ``a``) and the half-maximal
intensity, picked with equal probability: a normal with SD ``width_over_rise * rise_width``, truncated to [0, 1] (never
clipped, which would pile queries on the edges). A centre outside [0, 1] is left out; with none left the queries are
uniform. ``query_centres`` in the record counts the centres used (0 = the uniform fallback).

**Grid rule (Axis 8).** A master grid of ``master_levels`` equispaced points on ``[0, 1]``. ``K`` is drawn uniformly
over the declared ``levels`` with ``ceil(n / K) <= max_repeats``. The ``K`` levels are the master indices
``round(linspace(0, master_levels - 1, K))``. If ``K > n``, ``n`` of those ``K`` levels are taken the same way
(``round(linspace(0, K - 1, n))`` indices into them, one trial each); otherwise one random permutation of the ``K``
levels is cycled until ``n`` trials. The trials are returned in random order. Rounding is **round half up in exact
integer arithmetic** (:func:`nested_indices`), not ``np.round`` (banker's, and subject to ``linspace`` floating point
error). For the declared level counts it agrees with Python's ``round`` used by
``tests/data/test_recruitment_prior_config.py``, and the indices are distinct whenever the requested count does not
exceed the grid size (consecutive values are at least 1 apart).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
from scipy.special import ndtr, ndtri

from pfns4neurostim.data.recruitment_prior.sampling import draw_option

__all__ = [
    "FIXED_REGIME",
    "RiseWindow",
    "nested_indices",
    "sample_context_size",
    "place_context",
    "sample_query",
    "PLACEMENT_MODES",
    "QUERY_MODES",
]


@dataclass(frozen=True)
class RiseWindow:
    """Where a curve rises, in intensity units: what ``around_rise`` needs to know about it.

    Attributes:
        onset: Intensity of the low rise fraction (10 %).
        s50: Half-maximal intensity.
        width: Rise width (10 % to 90 %), > 0.
    """

    onset: float
    s50: float
    width: float


def nested_indices(n_total: int, n_pick: int) -> np.ndarray:
    """Indices of ``n_pick`` equispaced picks out of ``n_total`` items: ``round(linspace(0, n_total - 1, n_pick))``.

    Rounding is half up, computed in integer arithmetic: ``(2 i (n_total - 1) + (n_pick - 1)) // (2 (n_pick - 1))``.

    Args:
        n_total: Number of items to pick from.
        n_pick: Number of picks, ``1 <= n_pick <= n_total`` (``n_pick = 1`` returns the first item).

    Returns:
        Strictly increasing integer indices, shape [n_pick].

    Raises:
        ValueError: If ``n_pick`` is outside ``[1, n_total]``.
    """
    if not 1 <= n_pick <= n_total:
        raise ValueError(f"nested_indices: need 1 <= n_pick <= n_total, got {n_pick} of {n_total}.")
    if n_pick == 1:
        return np.zeros(1, dtype=np.int64)
    i = np.arange(n_pick, dtype=np.int64)                                  # [n_pick]
    return (2 * i * (n_total - 1) + (n_pick - 1)) // (2 * (n_pick - 1))    # [n_pick]


#: Regime name recorded for a fixed, stratified context size.
FIXED_REGIME = "fixed"


def sample_context_size(cfg_context_size: dict[str, Any], rng: np.random.Generator,
                        index: int | None = None) -> tuple[str, int]:
    """The context size of one task (Axis 7): random by regime weight, or fixed and stratified by task index.

    Random mode (``weights`` plus one ``[low, high]`` per regime): draw the regime by weight, then ``n`` uniformly
    (integer, inclusive) within it. Fixed mode (``fixed: [n_0, n_1, ...]``, the test set of plan Step 7): task ``i``
    gets ``fixed[i % len(fixed)]``, so equal counts per size and nothing is drawn from ``rng``.

    Args:
        cfg_context_size: The ``context_size`` block: ``weights`` + regimes, or ``fixed``, never both.
        rng: Random generator (untouched in fixed mode).
        index: Task index within its split (required in fixed mode).

    Returns:
        ``(regime, n)``; the regime of a fixed size is :data:`FIXED_REGIME`.

    Raises:
        ValueError: If the block has both or neither of ``weights`` and ``fixed``, a fixed size is not a positive
            integer, a fixed block is used without ``index``, or a regime range is invalid.
    """
    has_weights, has_fixed = "weights" in cfg_context_size, FIXED_REGIME in cfg_context_size
    if has_weights == has_fixed:
        raise ValueError("sample_context_size: the context_size block needs exactly one of 'weights' and 'fixed', "
                         f"got keys {sorted(cfg_context_size)}.")
    if has_fixed:
        sizes = cfg_context_size[FIXED_REGIME]
        if not sizes or any(isinstance(n, bool) or int(n) != n or int(n) < 1 for n in sizes):
            raise ValueError(f"sample_context_size: fixed sizes must be a non-empty list of positive integers, got {sizes!r}.")
        if index is None:
            raise ValueError("sample_context_size: a fixed context size is chosen by task index; pass index.")
        return FIXED_REGIME, int(sizes[int(index) % len(sizes)])
    regime = draw_option(cfg_context_size["weights"], rng)
    low, high = (int(v) for v in cfg_context_size[regime])
    if not 1 <= low <= high:
        raise ValueError(f"sample_context_size: invalid range [{low}, {high}] for regime {regime!r}.")
    return regime, int(rng.integers(low, high + 1))


def _place_uniform(mode_cfg: dict[str, Any], n: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Uniform random placement: ``n`` independent draws from Uniform[0, 1]."""
    x = rng.uniform(0.0, 1.0, size=n)                                      # [n]
    return x, {"n_levels": None, "n_repeats": None}


def _place_grid(mode_cfg: dict[str, Any], n: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Equispaced grid with repeats (see the module docstring for the rule).

    The record's ``n_levels`` is the drawn ``K``; the number of distinct levels in the context is ``min(K, n)``.
    ``n_repeats`` is the largest number of trials at any one level.
    """
    master = int(mode_cfg["master_levels"])
    max_repeats = int(mode_cfg["max_repeats"])
    feasible = [int(k) for k in mode_cfg["levels"] if math.ceil(n / int(k)) <= max_repeats]
    if not feasible:
        raise ValueError(f"place_context: no grid level count in {mode_cfg['levels']} fits n = {n} "
                         f"with at most {max_repeats} repeats.")
    k = feasible[int(rng.integers(0, len(feasible)))]
    levels = nested_indices(master, k)                                     # [K] master indices
    if k > n:
        picked = levels[nested_indices(k, n)]                              # [n], one trial each
        n_repeats = 1
    else:
        order = rng.permutation(levels)                                    # [K], random cycling order
        picked = np.tile(order, math.ceil(n / k))[:n]                      # [n]
        n_repeats = math.ceil(n / k)
    picked = picked[rng.permutation(n)]                                    # [n], trials in random order
    x = picked.astype(np.float64) / (master - 1)                           # [n] on [0, 1]
    return x, {"n_levels": k, "n_repeats": n_repeats}


def _place_clustered(mode_cfg: dict[str, Any], n: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Clustered-around-the-rise placement: not implemented in the minimal first version."""
    raise NotImplementedError("placement 'clustered' has weight 0 in the minimal first version; "
                              "it is implemented in plan Stage 3 (generator_spec Axis 8).")


def _query_uniform(mode_cfg: dict[str, Any], n_query: int, rng: np.random.Generator,
                   rise: Optional[RiseWindow]) -> tuple[np.ndarray, dict[str, Any]]:
    """Uniform random query intensities on [0, 1]."""
    return rng.uniform(0.0, 1.0, size=n_query), {}                         # [n_query]


def _query_around_rise(mode_cfg: dict[str, Any], n_query: int, rng: np.random.Generator,
                       rise: Optional[RiseWindow]) -> tuple[np.ndarray, dict[str, Any]]:
    """Query intensities around the 10 % point and the half-maximal intensity (rule: module docstring)."""
    if rise is None:
        raise ValueError("query mode 'around_rise' needs the curve's RiseWindow.")
    sd = float(mode_cfg["width_over_rise"]) * rise.width
    if not (math.isfinite(sd) and sd > 0.0):
        raise ValueError(f"query mode 'around_rise': the spread must be finite and > 0, got {sd}.")
    centres = np.array([c for c in (rise.onset, rise.s50) if 0.0 <= c <= 1.0])               # [n_centres]
    if centres.size == 0:
        return rng.uniform(0.0, 1.0, size=n_query), {"query_centres": 0}
    mu = centres[rng.integers(0, centres.size, size=n_query)]                                # [n_query]
    low, high = ndtr((0.0 - mu) / sd), ndtr((1.0 - mu) / sd)                                 # [n_query] each
    x = mu + sd * ndtri(rng.uniform(low, high))                                              # [n_query], truncated normal
    return np.clip(x, 0.0, 1.0), {"query_centres": int(centres.size)}                        # clip: rounding only


#: Placement modes by YAML option name: ``(mode_cfg, n, rng) -> (x [n], record)``.
PLACEMENT_MODES: dict[str, Callable[[dict[str, Any], int, np.random.Generator], tuple[np.ndarray, dict[str, Any]]]] = {
    "grid": _place_grid,
    "uniform": _place_uniform,
    "clustered": _place_clustered,
}

#: Query modes by YAML option name: ``(mode_cfg, n_query, rng, rise) -> (x [n_query], record)``.
QUERY_MODES: dict[str, Callable[[dict[str, Any], int, np.random.Generator, Optional[RiseWindow]],
                                tuple[np.ndarray, dict[str, Any]]]] = {
    "uniform": _query_uniform,
    "around_rise": _query_around_rise,
}


def _dispatch(registry: dict[str, Any], mode: str, axis: str) -> Any:
    """Look up ``mode`` in ``registry`` or fail with a message that names the axis."""
    if mode not in registry:
        raise KeyError(f"{axis}: option {mode!r} has no implementation; known: {sorted(registry)}.")
    return registry[mode]


def place_context(cfg_placement: dict[str, Any], n: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Place ``n`` context intensities on [0, 1] with a mode drawn by weight (Axis 8).

    Args:
        cfg_placement: The ``placement`` block (``weights`` plus one sub-config per mode).
        n: Context size, ``n >= 1``.
        rng: Random generator.

    Returns:
        ``(x, record)``: intensities in [0, 1], shape [n], in random order; and the knob record
        ``{'placement', 'n_levels', 'n_repeats'}`` (``None`` for the last two in uniform mode, never NaN).

    Raises:
        NotImplementedError: If a mode that is not yet built (``clustered``, weight 0 in the MVP) is drawn.
        ValueError: If ``n < 1`` or a grid level count cannot fit ``n``.
    """
    if n < 1:
        raise ValueError(f"place_context: n must be >= 1, got {n}.")
    mode = draw_option(cfg_placement["weights"], rng)
    x, record = _dispatch(PLACEMENT_MODES, mode, "placement")(cfg_placement[mode], int(n), rng)
    if x.shape != (n,) or not np.isfinite(x).all() or x.min() < 0.0 or x.max() > 1.0:
        raise RuntimeError(f"place_context: mode {mode!r} produced invalid intensities (shape {x.shape}).")
    return x, {"placement": mode, **record}


def sample_query(cfg_query: dict[str, Any], rng: np.random.Generator,
                 rise: Optional[RiseWindow] = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Draw the ``n_query`` query intensities on [0, 1] with a mode drawn by weight (Axis 9).

    Args:
        cfg_query: The ``query`` block (``weights``, ``n_query`` and one sub-config per mode).
        rng: Random generator.
        rise: Where the curve rises (needed by ``around_rise``).

    Returns:
        ``(x_query, record)``: intensities, shape [n_query]; and ``{'query_mode'}``, plus ``query_centres`` in
        ``around_rise`` mode.

    Raises:
        ValueError: If ``n_query < 1``, or ``around_rise`` is drawn without ``rise``.
    """
    n_query = int(cfg_query["n_query"])
    if n_query < 1:
        raise ValueError(f"sample_query: n_query must be >= 1, got {n_query}.")
    mode = draw_option(cfg_query["weights"], rng)
    x, record = _dispatch(QUERY_MODES, mode, "query")(cfg_query.get(mode, {}), n_query, rng, rise)   # [n_query]
    if x.shape != (n_query,) or not np.isfinite(x).all() or x.min() < 0.0 or x.max() > 1.0:
        raise RuntimeError(f"sample_query: mode {mode!r} produced invalid intensities (shape {x.shape}).")
    return x, {"query_mode": mode, **record}
