"""Synthetic within-session drift benchmark (Hyp E, task-plan Step 16): G5 base maps, drift scenarios, noise, delivery.

The in-vivo spinal drift forecast has no exact ground truth: its pick-regret truth is a +-128-stimulation window around
``T + 1``. This module builds sessions whose truth ``E[y | x, t]`` is exact (one-pager
``.research_assistant/docs/ideas/synthetic-drift-benchmark.md``; plan Steps 1-2). Everything is a config block
(``synthetic:``): there is no module default, so a hyperparameter can only be changed in a config.

**Base map (G5).** A cluster-process Gaussian mixture (1-2 parent regions, many narrow anisotropic log-normal peaks, a weak
broad background per parent) multiplied by a per-territory gain over Voronoi territories (log-normal gains, a fraction of
them near-silent), which cuts sharp borders through the peaks. ``territories: false`` gives **G2** (gain 1 everywhere):
the territory parameters are *always* drawn, so G2 and G5 of one seed have identical peaks. Coordinates are in electrode
units on the integer ``side x side`` grid (``ch2xy``). Each base map is normalised at ``j = 0`` so that the mean of its
``top_level_electrodes`` strongest electrodes is 1; the floor of the noise model is then a fraction of that level, the
same quantity A3 measures in vivo (:mod:`pfns4neurostim.analysis.drift_noise`). Gains and shifts applied later change
the level; they are never renormalised, or the gain drift would be erased.

**Noise model.** ``y = mu * LN(-s^2/2, s) + floor * LN(-sf^2/2, sf)``: strictly positive, right-skewed, no clipping mass.
Both log-normals have mean 1, so ``E[y | mu] = mu + floor`` is the truth. **Argument semantics, everywhere in this
module:** ``mu`` is the *signal* (pre-noise map value), ``truth`` is ``E[y] = mu + floor``;
:meth:`NoiseModel.signal_from_truth` inverts them. ``trials['mu']`` and ``truth[muscle]`` hold the *truth*.

**Scenarios** (registry :data:`SCENARIOS`): ``null`` (constant map), ``gain`` (uneven log2 gain path per territory),
``migration`` (rigid translation, borders move with the peaks; a swift jump of a per-draw log-normal magnitude in
electrodes, then reflected random-walk moves), ``swap`` (two non-silent territories whose log2 gains cross along a
logistic). Migration and swap declare a **minimum effect**: the best electrode must move ``min_effect_electrodes``
between the first and last stimulation (2026-12-08). **Draws:** a draw index is the same base map in every scenario and
protocol; a draw a scenario cannot realise is dropped from that scenario only and replaced by the next index, so every
scenario keeps ``n_draws`` draws (2026-12-08; before, an infeasible draw left every scenario). **Seeding** is per coordinate through :func:`seed_for` /
:func:`rng_for` (base map ``("drift_synthetic_map", d)``, order ``("order", protocol, d)``, noise ``("noise", scenario,
protocol, d)``, scenario randomness ``("scenario", scenario, d)``), never one sequential stream.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from ..seeding import rng_for

__all__ = [
    "COHORT",
    "PROTOCOLS",
    "SCENARIOS",
    "G5Params",
    "G5Draw",
    "NoiseModel",
    "SyntheticDriftSession",
    "InfeasibleDraw",
    "electrode_grid",
    "draw_g5",
    "evaluate",
    "evaluate_series",
    "evaluate_peak_shifts",
    "peak_territory",
    "territory_of",
    "territory_mass",
    "delivery_order",
    "validate_synthetic_block",
    "feasible_draws",
    "best_displacement",
    "scenario_of",
    "scenario_block",
    "build_sessions",
]

#: Cohort stamp: the generator, noise model, scenarios and delivery protocols this module implements. Bump it whenever
#: one of them changes; the harness hashes it together with the resolved ``synthetic:`` block into every cell identity.
COHORT: str = "synthetic-drift-g5-2026-12-07"

#: Delivery protocols: ``sweeps`` (rat3: one permutation of the electrodes per block of ``E`` stimulations) and
#: ``shuffle`` (rat1 / rat2: one shuffle of ``n_reps`` copies of each electrode).
PROTOCOLS: tuple[str, ...] = ("sweeps", "shuffle")

_LOG = logging.getLogger(__name__)
#: Width of a logistic is its 10-90 % rise span: ``scale = width / (2 ln 9)``.
_LOGISTIC_SPAN_FACTOR: float = 2.0 * math.log(9.0)


class InfeasibleDraw(Exception):
    """A base draw cannot realise a scenario (migration target unreachable, fewer than two swap territories)."""


# ----------------------------------------------------------------------------------------------------------------
# Config helpers
# ----------------------------------------------------------------------------------------------------------------
def _check_exact(node: Any, allowed: set[str], where: str) -> None:
    """Raise unless ``node`` is a mapping with exactly the keys ``allowed``.

    Args:
        node: The candidate mapping.
        allowed: The exact key set.
        where: Name of the block, for the message.

    Raises:
        ValueError: On a non-mapping, an unknown key or a missing key.
    """
    if not isinstance(node, Mapping):
        raise ValueError(f"synthetic.{where} must be a mapping, got {type(node).__name__}.")
    unknown, missing = set(node) - allowed, allowed - set(node)
    if unknown:
        raise ValueError(f"synthetic.{where}: unknown key(s) {sorted(unknown)}.")
    if missing:
        raise ValueError(f"synthetic.{where}: missing key(s) {sorted(missing)}.")


def _pair(value: Any, where: str, *, integer: bool = False) -> tuple[Any, Any]:
    """Validate an ordered ``[low, high]`` pair.

    Args:
        value: Candidate (list or tuple of two numbers).
        where: Key name, for the message.
        integer: Whether both entries must be integers.

    Returns:
        ``(low, high)`` with ``low <= high``.

    Raises:
        ValueError: If it is not an ordered pair.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"synthetic.generator.{where} must be a [low, high] pair, got {value!r}.")
    low, high = (int(value[0]), int(value[1])) if integer else (float(value[0]), float(value[1]))
    if low > high:
        raise ValueError(f"synthetic.generator.{where} must satisfy low <= high, got {value!r}.")
    return low, high


# ----------------------------------------------------------------------------------------------------------------
# G5 generator
# ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class G5Params:
    """Hyperparameters of the G5 base-map prior (the ``synthetic.generator`` block, every key required).

    Attributes:
        parents_range: Inclusive range of the number of parent regions.
        parent_region: ``[low, high]`` extent fractions in which parent centres are uniform (per axis).
        peaks_poisson_mean: Mean of the Poisson number of peaks (before ``peaks_min`` is added).
        peaks_min: Minimum number of peaks.
        peak_scatter: SD (electrodes) of a peak centre around its parent.
        peak_sd_range: Range (electrodes) of each of the two peak SDs.
        rotation_range: Range (rad) of a peak's rotation.
        amplitude_log_mean: Mean of the log of a peak amplitude.
        amplitude_log_sigma: SD of the log of a peak amplitude.
        background_width: SD (electrodes) of the isotropic broad background bump on each parent.
        background_fraction: Amplitude of that bump as a fraction of the largest peak amplitude.
        territories: Whether territory gains are applied (``False`` is G2).
        territory_count_range: Inclusive range of the number of Voronoi territories.
        territory_region: ``[low, high]`` extent fractions in which territory seeds are uniform (per axis).
        gain_log_mean: Mean of the log of a territory gain.
        gain_log_sigma: SD of the log of a territory gain.
        silent_probability: Probability that a territory is near-silent.
        silent_factor: Gain multiplier of a near-silent territory.
        top_level_electrodes: Number of strongest electrodes whose mean defines the unit level of the ``j = 0`` map.
    """

    parents_range: tuple[int, int]
    parent_region: tuple[float, float]
    peaks_poisson_mean: float
    peaks_min: int
    peak_scatter: float
    peak_sd_range: tuple[float, float]
    rotation_range: tuple[float, float]
    amplitude_log_mean: float
    amplitude_log_sigma: float
    background_width: float
    background_fraction: float
    territories: bool
    territory_count_range: tuple[int, int]
    territory_region: tuple[float, float]
    gain_log_mean: float
    gain_log_sigma: float
    silent_probability: float
    silent_factor: float
    top_level_electrodes: int

    @classmethod
    def from_config(cls, block: Mapping[str, Any]) -> "G5Params":
        """Build and validate the parameters from a ``synthetic.generator`` mapping.

        Args:
            block: Mapping with exactly the field names of this class as keys.

        Returns:
            The parameters.

        Raises:
            ValueError: On an unknown or missing key or an out-of-range value.
        """
        _check_exact(block, {f.name for f in fields(cls)}, "generator")
        if not isinstance(block["territories"], bool):
            raise ValueError("synthetic.generator.territories must be true or false.")
        params = cls(
            parents_range=_pair(block["parents_range"], "parents_range", integer=True),
            parent_region=_pair(block["parent_region"], "parent_region"),
            peaks_poisson_mean=float(block["peaks_poisson_mean"]),
            peaks_min=int(block["peaks_min"]),
            peak_scatter=float(block["peak_scatter"]),
            peak_sd_range=_pair(block["peak_sd_range"], "peak_sd_range"),
            rotation_range=_pair(block["rotation_range"], "rotation_range"),
            amplitude_log_mean=float(block["amplitude_log_mean"]),
            amplitude_log_sigma=float(block["amplitude_log_sigma"]),
            background_width=float(block["background_width"]),
            background_fraction=float(block["background_fraction"]),
            territories=bool(block["territories"]),
            territory_count_range=_pair(block["territory_count_range"], "territory_count_range", integer=True),
            territory_region=_pair(block["territory_region"], "territory_region"),
            gain_log_mean=float(block["gain_log_mean"]),
            gain_log_sigma=float(block["gain_log_sigma"]),
            silent_probability=float(block["silent_probability"]),
            silent_factor=float(block["silent_factor"]),
            top_level_electrodes=int(block["top_level_electrodes"]),
        )
        params._validate()
        return params

    def _validate(self) -> None:
        """Raise on an out-of-range hyperparameter."""
        if self.parents_range[0] < 1 or self.territory_count_range[0] < 1:
            raise ValueError("synthetic.generator: parents_range and territory_count_range must start at >= 1.")
        if self.peaks_poisson_mean < 0 or self.peaks_min < 1:
            raise ValueError("synthetic.generator: peaks_poisson_mean must be >= 0 and peaks_min >= 1.")
        if self.peak_sd_range[0] <= 0 or self.background_width <= 0:
            raise ValueError("synthetic.generator: peak_sd_range and background_width must be positive.")
        if self.peak_scatter < 0 or self.amplitude_log_sigma < 0 or self.gain_log_sigma < 0:
            raise ValueError("synthetic.generator: scatter and log-sigmas must be >= 0.")
        if self.background_fraction < 0 or self.silent_factor <= 0:
            raise ValueError("synthetic.generator: background_fraction must be >= 0 and silent_factor > 0.")
        if not 0.0 <= self.silent_probability <= 1.0:
            raise ValueError("synthetic.generator: silent_probability must be in [0, 1].")
        if self.top_level_electrodes < 1:
            raise ValueError("synthetic.generator: top_level_electrodes must be >= 1.")


@dataclass(frozen=True, eq=False)
class G5Draw:
    """One realised base map: peaks, background, territories (everything :func:`evaluate` needs).

    Attributes:
        centres: Peak centres (electrode units), shape [K, 2].
        sds: Per-axis peak SDs in the peak's own frame, shape [K, 2].
        amps: Peak amplitudes, shape [K].
        rots: Peak rotations (rad), shape [K].
        parents: Parent-region centres, shape [P, 2]; the background bumps sit here and migration keeps them inside.
        background_amp: Amplitude of each parent's background bump.
        background_width: SD (electrodes) of the isotropic background bump.
        seeds: Voronoi territory seeds, shape [M, 2] (``M = 1`` for G2).
        gain: Territory gains including the silent factor, shape [M] (``[1.0]`` for G2).
        silent: Near-silent flag of each territory, shape [M] (all False for G2).
        scale: Normalisation: the ``j = 0`` raw map is divided by it so its top electrodes average 1.
    """

    centres: np.ndarray
    sds: np.ndarray
    amps: np.ndarray
    rots: np.ndarray
    parents: np.ndarray
    background_amp: float
    background_width: float
    seeds: np.ndarray
    gain: np.ndarray
    silent: np.ndarray
    scale: float

    @property
    def n_territories(self) -> int:
        """Number of territories (1 for G2)."""
        return int(self.seeds.shape[0])


def electrode_grid(side: int) -> np.ndarray:
    """The ``side x side`` integer electrode grid, electrode ``e`` at ``(e // side, e % side)``.

    Args:
        side: Electrodes per side (8 for the spinal array).

    Returns:
        ``ch2xy``, float array of shape [side * side, 2].
    """
    return np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), axis=-1).reshape(-1, 2).astype(float)


def _bumps(xy: np.ndarray, centres: np.ndarray, sds: np.ndarray, amps: np.ndarray, rots: np.ndarray) -> np.ndarray:
    """Sum of rotated anisotropic Gaussian bumps at the points ``xy``.

    Args:
        xy: Points, shape [E, 2].
        centres: Bump centres, shape [K, 2].
        sds: Per-axis SDs in the bump frame, shape [K, 2].
        amps: Amplitudes, shape [K].
        rots: Rotations (rad), shape [K].

    Returns:
        The summed bumps, shape [E].
    """
    d = xy[:, None, :] - centres[None, :, :]                       # [E, K, 2]
    cos, sin = np.cos(rots), np.sin(rots)                          # [K]
    u = cos * d[..., 0] + sin * d[..., 1]                          # [E, K]
    v = -sin * d[..., 0] + cos * d[..., 1]                         # [E, K]
    z2 = (u / sds[:, 0]) ** 2 + (v / sds[:, 1]) ** 2               # [E, K]
    return (amps * np.exp(-0.5 * z2)).sum(axis=1)                  # [E]


def _check_shift(shift: np.ndarray | None) -> np.ndarray:
    """Shift as a float ``[2]`` vector (``None`` means no shift)."""
    out = np.zeros(2) if shift is None else np.asarray(shift, dtype=float)
    if out.shape != (2,):
        raise ValueError(f"shift must have shape (2,), got {out.shape}.")
    return out


def _raw_and_territory(draw: G5Draw, xy: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gain-free map and territory index at the points ``xy`` of the map translated by ``shift``.

    The shift is applied as ``evaluate(xy - shift)``, so peaks, backgrounds and territory seeds move together.

    Args:
        draw: The realised map.
        xy: Points, shape [E, 2].
        shift: Rigid translation, shape [2].

    Returns:
        ``(base, territory)``: map without territory gains, shape [E], and territory index, shape [E].
    """
    p = xy - shift                                                 # [E, 2]
    base = _bumps(p, draw.centres, draw.sds, draw.amps, draw.rots)  # [E]
    n_parents = draw.parents.shape[0]
    bg_sds = np.full((n_parents, 2), draw.background_width)        # [P, 2]
    base = base + _bumps(p, draw.parents, bg_sds, np.full(n_parents, draw.background_amp), np.zeros(n_parents))
    terr = np.argmin(((p[:, None, :] - draw.seeds[None, :, :]) ** 2).sum(axis=-1), axis=1)  # [E]
    return base, terr


def _check_gain(draw: G5Draw, log2_gain: np.ndarray | None) -> np.ndarray:
    """Per-territory log2 gain offsets as a float ``[M]`` vector (``None`` means zero)."""
    out = np.zeros(draw.n_territories) if log2_gain is None else np.asarray(log2_gain, dtype=float)
    if out.shape != (draw.n_territories,):
        raise ValueError(f"log2_gain must have shape ({draw.n_territories},), got {out.shape}.")
    return out


def evaluate(
    draw: G5Draw, xy: np.ndarray, shift: np.ndarray | None = None, log2_gain: np.ndarray | None = None
) -> np.ndarray:
    """Signal ``mu`` of a realised map at the electrodes ``xy``.

    Args:
        draw: The realised map.
        xy: Electrode coordinates (electrode units), shape [E, 2].
        shift: Rigid translation of peaks, background and territory seeds together, shape [2]; ``None`` = none.
        log2_gain: Additive log2 offset of each territory's gain, shape [M]; ``None`` = none.

    Returns:
        Pre-noise map value at each electrode, shape [E], in units where the ``j = 0`` top electrodes average 1.

    Raises:
        RuntimeError: On a non-finite value.
    """
    base, terr = _raw_and_territory(draw, np.asarray(xy, dtype=float), _check_shift(shift))   # [E], [E]
    gain = draw.gain * np.exp2(_check_gain(draw, log2_gain))                                  # [M]
    mu = base * gain[terr] / draw.scale                                                       # [E]
    if not np.isfinite(mu).all():
        raise RuntimeError("synthetic_drift.evaluate: non-finite map value.")
    return mu


def evaluate_series(
    draw: G5Draw, xy: np.ndarray, shifts: np.ndarray | None = None, log2_gain: np.ndarray | None = None
) -> np.ndarray:
    """Signal ``mu`` at every stimulation ``j``: a time-varying shift and territory log2 gain, as :func:`evaluate`.

    Args:
        draw: The realised map.
        xy: Electrode coordinates, shape [E, 2].
        shifts: Translation at each stimulation, shape [J, 2]; ``None`` = no shift.
        log2_gain: Per-territory log2 offsets at each stimulation, shape [J, M]; ``None`` = none.

    Returns:
        Map at each stimulation, shape [J, E]. The map is computed once per distinct shift.

    Raises:
        ValueError: If ``shifts`` and ``log2_gain`` disagree on ``J``.
    """
    xy = np.asarray(xy, dtype=float)
    if shifts is None and log2_gain is None:
        raise ValueError("evaluate_series needs shifts or log2_gain to know the number of stimulations.")
    n_stim = (shifts if shifts is not None else log2_gain).shape[0]                           # J
    shifts = np.zeros((n_stim, 2)) if shifts is None else np.asarray(shifts, dtype=float)    # [J, 2]
    log2_gain = np.zeros((n_stim, draw.n_territories)) if log2_gain is None else np.asarray(log2_gain, dtype=float)
    if shifts.shape != (n_stim, 2) or log2_gain.shape != (n_stim, draw.n_territories):
        raise ValueError(f"evaluate_series: shifts {shifts.shape} and log2_gain {log2_gain.shape} disagree.")
    out = np.empty((n_stim, xy.shape[0]))                                                     # [J, E]
    unique, inverse = np.unique(shifts, axis=0, return_inverse=True)                          # [S, 2], [J]
    inverse = np.asarray(inverse).reshape(-1)
    for s, shift in enumerate(unique):
        rows = np.flatnonzero(inverse == s)                                                   # [Js]
        base, terr = _raw_and_territory(draw, xy, shift)                                      # [E], [E]
        gain = draw.gain[None, :] * np.exp2(log2_gain[rows])                                  # [Js, M]
        out[rows] = base[None, :] * gain[:, terr] / draw.scale                                # [Js, E]
    if not np.isfinite(out).all():
        raise RuntimeError("synthetic_drift.evaluate_series: non-finite map value.")
    return out


def peak_territory(draw: G5Draw) -> np.ndarray:
    """Territory holding each peak's centre on the base map (nearest territory seed, borders unshifted).

    Added for synthetic drift v2 (local migration, 2026-12-17): a peak belongs to the territory of its centre at baseline,
    including a peak whose centre lies off the array.

    Args:
        draw: The realised map.

    Returns:
        Index into ``draw.seeds`` of each peak, shape [K].
    """
    return np.argmin(((draw.centres[:, None, :] - draw.seeds[None, :, :]) ** 2).sum(axis=-1), axis=1)   # [K]


def evaluate_peak_shifts(
    draw: G5Draw, xy: np.ndarray, peak_shifts: np.ndarray, log2_gain: np.ndarray | None = None
) -> np.ndarray:
    """Signal ``mu`` at every stimulation when each peak translates on its own and the borders stay fixed.

    Unlike :func:`evaluate_series` (rigid shift of peaks, background and seeds together), only the peaks move: the
    background bumps stay on their parents and the **territory of an electrode is evaluated at its unshifted position**,
    so a peak crossing a border takes the neighbour's gain (synthetic drift v2, local migration, 2026-12-17). With zero
    shifts and gains the result equals :func:`evaluate` exactly (same summation order).

    Args:
        draw: The realised map.
        xy: Electrode coordinates, shape [E, 2].
        peak_shifts: Translation of each peak at each stimulation, shape [J, K, 2].
        log2_gain: Per-territory log2 offsets at each stimulation, shape [J, M]; ``None`` = none.

    Returns:
        Map at each stimulation, shape [J, E].

    Raises:
        ValueError: On a shape mismatch.
        RuntimeError: On a non-finite value.
    """
    xy = np.asarray(xy, dtype=float)
    peak_shifts = np.asarray(peak_shifts, dtype=float)
    n_peaks = draw.centres.shape[0]
    if peak_shifts.ndim != 3 or peak_shifts.shape[1:] != (n_peaks, 2):
        raise ValueError(f"peak_shifts must have shape [J, {n_peaks}, 2], got {peak_shifts.shape}.")
    n_stim = peak_shifts.shape[0]
    log2_gain = np.zeros((n_stim, draw.n_territories)) if log2_gain is None else np.asarray(log2_gain, dtype=float)
    if log2_gain.shape != (n_stim, draw.n_territories):
        raise ValueError(f"evaluate_peak_shifts: peak_shifts {peak_shifts.shape} and log2_gain {log2_gain.shape} disagree.")
    centres = draw.centres[None, :, :] + peak_shifts                                          # [J, K, 2]
    d = xy[None, :, None, :] - centres[:, None, :, :]                                         # [J, E, K, 2]
    cos, sin = np.cos(draw.rots), np.sin(draw.rots)                                           # [K]
    u = cos * d[..., 0] + sin * d[..., 1]                                                     # [J, E, K]
    v = -sin * d[..., 0] + cos * d[..., 1]                                                    # [J, E, K]
    z2 = (u / draw.sds[:, 0]) ** 2 + (v / draw.sds[:, 1]) ** 2                                # [J, E, K]
    peaks = (draw.amps * np.exp(-0.5 * z2)).sum(axis=-1)                                      # [J, E]
    n_parents = draw.parents.shape[0]
    background = _bumps(xy, draw.parents, np.full((n_parents, 2), draw.background_width),
                        np.full(n_parents, draw.background_amp), np.zeros(n_parents))         # [E]
    base = peaks + background[None, :]                                                        # [J, E]
    terr = _raw_and_territory(draw, xy, np.zeros(2))[1]                                       # [E] unshifted borders
    gain = draw.gain[None, :] * np.exp2(log2_gain)                                            # [J, M]
    out = base * gain[:, terr] / draw.scale                                                   # [J, E]
    if not np.isfinite(out).all():
        raise RuntimeError("synthetic_drift.evaluate_peak_shifts: non-finite map value.")
    return out


def draw_g5(params: G5Params, rng: np.random.Generator, xy: np.ndarray) -> G5Draw:
    """Draw one base map from the G5 prior.

    The territory parameters are drawn even when ``params.territories`` is False (G2), so G2 and G5 of one generator
    state have identical peaks; G2 then collapses them to a single territory of gain 1.

    Args:
        params: Prior hyperparameters.
        rng: Generator of this draw (seed it from ``("drift_synthetic_map", draw)``).
        xy: Electrode coordinates, shape [E, 2]; sets the array extent and the normalisation.

    Returns:
        The realised, normalised map.

    Raises:
        ValueError: If the array has fewer electrodes than ``top_level_electrodes``.
        RuntimeError: If the map is identically zero on the array.
    """
    xy = np.asarray(xy, dtype=float)
    if xy.shape[0] < params.top_level_electrodes:
        raise ValueError(f"top_level_electrodes={params.top_level_electrodes} exceeds the {xy.shape[0]} electrodes.")
    lo, extent = xy.min(axis=0), xy.max(axis=0) - xy.min(axis=0)                                # [2], [2]
    n_parents = int(rng.integers(params.parents_range[0], params.parents_range[1] + 1))
    parents = lo + rng.uniform(*params.parent_region, (n_parents, 2)) * extent                  # [P, 2]
    n_peaks = int(rng.poisson(params.peaks_poisson_mean)) + params.peaks_min
    centres = parents[rng.integers(n_parents, size=n_peaks)] + rng.normal(0.0, params.peak_scatter, (n_peaks, 2))
    sds = rng.uniform(*params.peak_sd_range, (n_peaks, 2))                                      # [K, 2]
    amps = rng.lognormal(params.amplitude_log_mean, params.amplitude_log_sigma, n_peaks)        # [K]
    rots = rng.uniform(*params.rotation_range, n_peaks)                                         # [K]
    n_terr = int(rng.integers(params.territory_count_range[0], params.territory_count_range[1] + 1))
    seeds = lo + rng.uniform(*params.territory_region, (n_terr, 2)) * extent                    # [M, 2]
    gain = rng.lognormal(params.gain_log_mean, params.gain_log_sigma, n_terr)                   # [M]
    silent = rng.uniform(size=n_terr) < params.silent_probability                               # [M]
    if params.territories:
        gain = gain * np.where(silent, params.silent_factor, 1.0)
    else:
        seeds, gain, silent = lo[None, :], np.ones(1), np.zeros(1, dtype=bool)
    draw = G5Draw(
        centres=centres, sds=sds, amps=amps, rots=rots, parents=parents,
        background_amp=params.background_fraction * float(amps.max()), background_width=params.background_width,
        seeds=seeds, gain=gain, silent=silent, scale=1.0,
    )
    raw = evaluate(draw, xy)                                                                    # [E]
    top = float(np.sort(raw)[::-1][: params.top_level_electrodes].mean())
    if not np.isfinite(top) or top <= 0.0:
        raise RuntimeError(f"draw_g5: the top-{params.top_level_electrodes} level of the raw map is {top}.")
    return replace(draw, scale=top)


def territory_of(draw: G5Draw, xy: np.ndarray, shift: np.ndarray | None = None) -> np.ndarray:
    """Territory index of each electrode.

    Args:
        draw: The realised map.
        xy: Electrode coordinates, shape [E, 2].
        shift: Rigid translation of the map, shape [2]; ``None`` = none.

    Returns:
        Index into ``draw.seeds``, shape [E].
    """
    return _raw_and_territory(draw, np.asarray(xy, dtype=float), _check_shift(shift))[1]


def territory_mass(draw: G5Draw, xy: np.ndarray) -> np.ndarray:
    """Peak mass of each territory on the electrode grid at ``j = 0``: the sum of ``mu`` over its electrodes.

    Args:
        draw: The realised map.
        xy: Electrode coordinates, shape [E, 2].

    Returns:
        Mass per territory, shape [M]; 0 for a territory holding no electrode.
    """
    mu = evaluate(draw, xy)                                                                     # [E]
    return np.bincount(territory_of(draw, xy), weights=mu, minlength=draw.n_territories)       # [M]


# ----------------------------------------------------------------------------------------------------------------
# Noise model
# ----------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _hermite_nodes(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes and weights normalised to an expectation under a standard normal.

    Args:
        n_nodes: Number of nodes.

    Returns:
        ``(z, w)``, each shape [n_nodes]: ``E[g(Z)] ~ sum_k w_k g(z_k)`` with ``sum w = 1``.
    """
    x, w = np.polynomial.hermite.hermgauss(n_nodes)
    return math.sqrt(2.0) * x, w / math.sqrt(math.pi)


@dataclass(frozen=True)
class NoiseModel:
    """Strictly positive, right-skewed trial noise: ``y = mu * LN(-s^2/2, s) + floor * LN(-sf^2/2, sf)``.

    ``LN(m, s)`` is a log-normal with log-mean ``m`` and log-SD ``s``; both factors have mean 1, so
    ``E[y | mu] = mu + floor``. **``mu`` in every method is the signal, not the truth** (see :meth:`signal_from_truth`).

    Attributes:
        sigma: Log-SD ``s`` of the multiplicative factor on the signal.
        floor_sigma: Log-SD ``sf`` of the additive floor.
        floor: Floor level in the units of ``mu`` (the mean of the floor term).
        ppf_nodes: Gauss-Hermite nodes over the floor log-normal in :meth:`cdf` / :meth:`ppf`.
        ppf_iterations: Bisection iterations of :meth:`ppf`.
    """

    sigma: float
    floor_sigma: float
    floor: float
    ppf_nodes: int
    ppf_iterations: int

    def __post_init__(self) -> None:
        if min(self.sigma, self.floor_sigma, self.floor) <= 0.0:
            raise ValueError(f"NoiseModel needs sigma, floor_sigma and floor > 0 (strict positivity), got {self}.")
        if self.ppf_nodes < 2 or self.ppf_iterations < 1:
            raise ValueError(f"NoiseModel needs ppf_nodes >= 2 and ppf_iterations >= 1, got {self}.")

    @classmethod
    def from_config(cls, block: Mapping[str, Any]) -> "NoiseModel":
        """Build the model from a ``synthetic.noise`` mapping.

        Args:
            block: Mapping with exactly the keys ``sigma``, ``floor_sigma``, ``floor``, ``ppf_nodes``,
                ``ppf_iterations``.

        Returns:
            The noise model.

        Raises:
            ValueError: On an unknown or missing key or an out-of-range value.
        """
        _check_exact(block, {f.name for f in fields(cls)}, "noise")
        return cls(float(block["sigma"]), float(block["floor_sigma"]), float(block["floor"]),
                   int(block["ppf_nodes"]), int(block["ppf_iterations"]))

    def mean(self, mu: np.ndarray) -> np.ndarray:
        """Truth ``E[y | x, t] = mu + floor`` for a signal ``mu``.

        Args:
            mu: Signal, any shape.

        Returns:
            Same shape.
        """
        return np.asarray(mu, dtype=float) + self.floor

    def signal_from_truth(self, truth: np.ndarray, atol: float = 1e-9) -> np.ndarray:
        """Inverse of :meth:`mean`: the signal ``mu = truth - floor`` that ``sample`` / ``ppf`` expect.

        Args:
            truth: ``E[y]``, any shape.
            atol: Round-off tolerated below the floor before it is an error.

        Returns:
            Signal, clipped at 0 within the tolerance.

        Raises:
            ValueError: If a truth lies below the floor by more than ``atol`` (not a value of this model).
        """
        mu = np.asarray(truth, dtype=float) - self.floor
        if (mu < -atol).any():
            raise ValueError(f"truth below the floor {self.floor} (min {float(mu.min()) + self.floor:.4g}): not E[y].")
        return np.maximum(mu, 0.0)

    @staticmethod
    def _check_signal(mu: np.ndarray) -> np.ndarray:
        """Signal as a float array; raise on NaN/Inf or a negative value."""
        arr = np.asarray(mu, dtype=float)
        if not np.isfinite(arr).all() or (arr < 0).any():
            raise ValueError("NoiseModel: the signal mu must be finite and >= 0.")
        return arr

    def sample(self, mu: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draw trial responses ``y`` for the signals ``mu``.

        Args:
            mu: Signal, any shape, finite and >= 0.
            rng: Generator.

        Returns:
            Strictly positive responses of the same shape.
        """
        mu = self._check_signal(mu)
        a = np.exp(-self.sigma ** 2 / 2.0 + self.sigma * rng.standard_normal(mu.shape))
        b = np.exp(-self.floor_sigma ** 2 / 2.0 + self.floor_sigma * rng.standard_normal(mu.shape))
        return mu * a + self.floor * b

    def cdf(self, y: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """``P(Y <= y | mu)``, by Gauss-Hermite quadrature over the *smaller* of the two additive terms.

        Conditioning on one term ``X = c * LN`` leaves ``F(y) = E_X[ Phi((ln((y - X) / o) + s_o^2/2) / s_o) 1{y > X} ]``
        with ``o`` and ``s_o`` the scale and log-SD of the other term. The integrand is smooth in ``X`` only when ``X``
        is the smaller term, so the conditioning term is the signal where ``mu <= floor`` and the floor otherwise
        (``mu = 0`` is then exact). Deterministic; accuracy is set by ``ppf_nodes``.

        Args:
            y: Response values, broadcastable with ``mu``.
            mu: Signal, finite and >= 0.

        Returns:
            Probabilities, the broadcast shape.
        """
        mu = self._check_signal(mu)
        y, mu = np.broadcast_arrays(np.asarray(y, dtype=float), mu)
        z, w = _hermite_nodes(self.ppf_nodes)                                                   # [K], [K]
        signal_small = mu <= self.floor                                                         # [...]
        c_scale = np.where(signal_small, mu, self.floor)                                        # [...] conditioning term
        c_sd = np.where(signal_small, self.sigma, self.floor_sigma)                             # [...]
        o_scale = np.where(signal_small, self.floor, mu)                                        # [...] other term
        o_sd = np.where(signal_small, self.floor_sigma, self.sigma)                             # [...]
        cond = c_scale[..., None] * np.exp(-c_sd[..., None] ** 2 / 2.0 + c_sd[..., None] * z)   # [..., K]
        resid = y[..., None] - cond                                                             # [..., K]
        pos = resid > 0.0
        arg = (np.log(np.where(pos, resid, 1.0) / o_scale[..., None]) + o_sd[..., None] ** 2 / 2.0) / o_sd[..., None]
        return (np.where(pos, ndtr(arg), 0.0) * w).sum(axis=-1)

    def ppf(self, u: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """Quantile function of ``y`` given the signal ``mu``.

        The sum of two log-normals has no closed form, so the quantile is found by **vectorised bisection on
        :meth:`cdf`** (Gauss-Hermite over the smaller term, see that method; ``ppf_nodes`` nodes, ``ppf_iterations`` halvings). The
        bracket is exact: ``max(q_A(u), q_B(u)) <= q(u) <= q_A(sqrt u) + q_B(sqrt u)`` for the two independent terms
        (the sum dominates each term; ``P(A + B <= a + b) >= P(A <= a) P(B <= b)``). Deterministic; monotone in ``u``.

        Args:
            u: Probabilities in (0, 1), broadcastable with ``mu``.
            mu: Signal, finite and >= 0.

        Returns:
            Quantiles of the broadcast shape.

        Raises:
            ValueError: If a probability is outside (0, 1).
        """
        mu = self._check_signal(mu)
        u = np.asarray(u, dtype=float)
        if not ((u > 0.0) & (u < 1.0)).all():
            raise ValueError("NoiseModel.ppf: probabilities must lie strictly inside (0, 1).")
        u, mu = np.broadcast_arrays(u, mu)

        def term(level: np.ndarray, scale: float, sd: float) -> np.ndarray:
            return scale * np.exp(-sd ** 2 / 2.0 + sd * ndtri(level))

        root = np.sqrt(u)
        lo = np.maximum(term(u, 1.0, self.sigma) * mu, term(u, self.floor, self.floor_sigma))
        hi = term(root, 1.0, self.sigma) * mu + term(root, self.floor, self.floor_sigma)
        for _ in range(self.ppf_iterations):
            mid = 0.5 * (lo + hi)
            below = self.cdf(mid, mu) < u
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi)


# ----------------------------------------------------------------------------------------------------------------
# Scenarios
# ----------------------------------------------------------------------------------------------------------------
def _logistic(j: np.ndarray, centre: float, width: float) -> np.ndarray:
    """Logistic rise centred at ``centre`` whose 10-90 % span is ``width`` stimulations."""
    return 1.0 / (1.0 + np.exp(-(j - centre) / (width / _LOGISTIC_SPAN_FACTOR)))


def _scenario_null(draw: G5Draw, xy: np.ndarray, controls: Mapping[str, Any], n_stim: int,
                   rng: np.random.Generator) -> np.ndarray:
    """No drift: the ``j = 0`` map at every stimulation.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        controls: Scenario controls (none).
        n_stim: Session length ``J``.
        rng: Scenario generator (unused).

    Returns:
        Signal ``mu``, shape [J, E].
    """
    return np.tile(evaluate(draw, xy), (n_stim, 1))


def _scenario_gain(draw: G5Draw, xy: np.ndarray, controls: Mapping[str, Any], n_stim: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Uneven gain drift: a log2 gain path per territory.

    Territories are ranked by peak mass (:func:`territory_mass`); the ``n_top`` heaviest follow a total change of
    ``delta_top_log2``, the others ``delta_floor_log2``, each plus an N(0, ``jitter_log2``) per-territory jitter. The
    time course ``s(j)`` is linear (0 to 1 over the session) or a logistic of centre ``t_mid`` and 10-90 % span ``width``.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        controls: ``n_top``, ``delta_top_log2``, ``delta_floor_log2``, ``jitter_log2``, ``time_course`` (``linear`` or
            ``sigmoid``), ``t_mid``, ``width``.
        n_stim: Session length ``J``.
        rng: Scenario generator (jitter).

    Returns:
        Signal ``mu``, shape [J, E].

    Raises:
        ValueError: On an unknown time course.
    """
    mass = territory_mass(draw, xy)                                                             # [M]
    top = np.zeros(draw.n_territories, dtype=bool)
    top[np.argsort(-mass, kind="stable")[: int(controls["n_top"])]] = True                      # [M]
    delta = np.where(top, controls["delta_top_log2"], controls["delta_floor_log2"])            # [M]
    delta = delta + rng.normal(0.0, controls["jitter_log2"], draw.n_territories)               # [M]
    j = np.arange(n_stim, dtype=float)
    if controls["time_course"] == "linear":
        course = j / max(n_stim - 1, 1)                                                         # [J]
    elif controls["time_course"] == "sigmoid":
        course = _logistic(j, float(controls["t_mid"]), float(controls["width"]))               # [J]
    else:
        raise ValueError(f"gain.time_course must be 'linear' or 'sigmoid', got {controls['time_course']!r}.")
    return evaluate_series(draw, xy, log2_gain=course[:, None] * delta[None, :])


def _reflect(x: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Fold ``x`` into ``[low, high]`` by reflection at the walls (boundary rule of the migration random walk).

    Args:
        x: Positions, shape [2].
        low: Lower walls, shape [2].
        high: Upper walls, shape [2].

    Returns:
        Positions inside the box, shape [2].
    """
    width = high - low                                                                          # [2]
    safe = np.where(width > 0.0, width, 1.0)
    t = np.mod(x - low, 2.0 * safe)                                                             # [2]
    t = np.where(t <= safe, t, 2.0 * safe - t)
    return np.where(width > 0.0, low + t, low)


def best_displacement(signal: np.ndarray, xy: np.ndarray) -> float:
    """Distance (electrodes) between the strongest electrode of the first and of the last stimulation.

    The **minimum-effect** statistic of a draw (2026-12-08): measured on the exact map, not on blocks of delivered
    responses (under the ``shuffle`` protocol a block misses electrodes, which moves a block's best electrode even on a
    constant map).

    Args:
        signal: Signal or truth over the session, shape [J, E] (the argmax is the same for both).
        xy: Electrode coordinates, shape [E, 2].

    Returns:
        Euclidean distance between ``xy[argmax(signal[0])]`` and ``xy[argmax(signal[-1])]``.
    """
    first, last = int(np.argmax(signal[0])), int(np.argmax(signal[-1]))
    return float(np.linalg.norm(xy[first] - xy[last]))


def _check_min_effect(signal: np.ndarray, xy: np.ndarray, controls: Mapping[str, Any]) -> None:
    """Raise :class:`InfeasibleDraw` when the draw moves its best electrode less than ``min_effect_electrodes``.

    Args:
        signal: Signal over the session, shape [J, E].
        xy: Electrode coordinates, shape [E, 2].
        controls: Scenario controls with ``min_effect_electrodes``.

    Raises:
        InfeasibleDraw: Below the declared minimum effect.
    """
    moved, floor = best_displacement(signal, xy), float(controls["min_effect_electrodes"])
    if moved < floor:
        raise InfeasibleDraw(f"best electrode moved {moved:.2f} < min_effect_electrodes {floor}")


def _migration_jump(draw: G5Draw, xy: np.ndarray, controls: Mapping[str, Any],
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The migration jump: a magnitude in electrodes drawn per draw, then a direction that leaves room for it.

    The magnitude is ``r ~ LogNormal(jump_log_mean, jump_log_sd)`` electrodes (2026-12-08: the log-normal fitted to the
    in-vivo best-electrode displacements of A2, so the synthetic jumps spread like the recorded ones; it replaces the
    earlier target map correlation, which on peaky maps gave sub-electrode moves). Directions are drawn uniformly in
    turn, up to ``direction_tries``, until one allows ``r`` without a parent centre leaving the array by ``margin``
    electrodes. The number of random draws consumed is a deterministic function of the draw.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        controls: ``jump_log_mean``, ``jump_log_sd``, ``direction_tries``, ``margin`` (others unused here).
        rng: Scenario generator.

    Returns:
        ``(jump, box_low, box_high)``: the translation, shape [2], and the box of translations that keep every parent
        inside, each shape [2].

    Raises:
        InfeasibleDraw: If a parent starts outside the margin, or no drawn direction leaves room for ``r``.
    """
    lo, hi = xy.min(axis=0), xy.max(axis=0)                                                     # [2], [2]
    margin = float(controls["margin"])
    box_low = (lo + margin - draw.parents).max(axis=0)                                          # [2]
    box_high = (hi - margin - draw.parents).min(axis=0)                                         # [2]
    if (box_low > 0.0).any() or (box_high < 0.0).any():
        raise InfeasibleDraw("a parent centre starts outside the array margin")
    r = float(rng.lognormal(float(controls["jump_log_mean"]), float(controls["jump_log_sd"])))
    for _ in range(int(controls["direction_tries"])):
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        direction = np.array([math.cos(angle), math.sin(angle)])                                # [2]
        r_max = min(box_high[k] / direction[k] if direction[k] > 0 else box_low[k] / direction[k]
                    for k in range(2) if direction[k] != 0.0)
        if r <= r_max:
            return r * direction, box_low, box_high
    raise InfeasibleDraw(f"no direction leaves room for a {r:.2f}-electrode jump in {controls['direction_tries']} tries")


def _scenario_migration(draw: G5Draw, xy: np.ndarray, controls: Mapping[str, Any], n_stim: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Migration: the whole map (peaks, background, borders) translates rigidly.

    Still until ``t_jump``; then a swift jump of a per-draw magnitude in electrodes (:func:`_migration_jump`); then
    every ``walk_every`` stimulations a move N(0, ``walk_step``^2 I) electrodes, **reflected at the walls** of the box
    that keeps every parent centre ``margin`` electrodes inside the array. A draw whose best electrode moves less than
    ``min_effect_electrodes`` between the first and last stimulation is infeasible (:func:`_check_min_effect`).

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        controls: ``t_jump``, ``jump_log_mean``, ``jump_log_sd``, ``direction_tries``, ``walk_step``, ``walk_every``,
            ``margin``, ``min_effect_electrodes``.
        n_stim: Session length ``J``.
        rng: Scenario generator.

    Returns:
        Signal ``mu``, shape [J, E].

    Raises:
        InfeasibleDraw: As :func:`_migration_jump`, or below the minimum effect.
        ValueError: If ``t_jump`` is outside ``(0, J)`` or ``walk_every < 1``.
    """
    t_jump, every = int(controls["t_jump"]), int(controls["walk_every"])
    if not 0 < t_jump < n_stim or every < 1:
        raise ValueError(f"migration needs 0 < t_jump < {n_stim} and walk_every >= 1, got {t_jump}, {every}.")
    jump, box_low, box_high = _migration_jump(draw, xy, controls, rng)
    n_blocks = -(-(n_stim - t_jump) // every)
    steps = rng.normal(0.0, float(controls["walk_step"]), (n_blocks, 2))                        # [B, 2]
    positions = np.empty((n_blocks, 2))                                                         # [B, 2]
    positions[0] = jump
    for b in range(1, n_blocks):
        positions[b] = _reflect(positions[b - 1] + steps[b], box_low, box_high)
    shifts = np.zeros((n_stim, 2))                                                              # [J, 2]
    shifts[t_jump:] = positions[(np.arange(t_jump, n_stim) - t_jump) // every]
    signal = evaluate_series(draw, xy, shifts=shifts)                                           # [J, E]
    _check_min_effect(signal, xy, controls)
    return signal


def _swap_pairs(draw: G5Draw, xy: np.ndarray) -> list[tuple[int, int, float]]:
    """Candidate swapping pairs, in the order tried: A (the heaviest non-silent territory) with each other non-silent
    territory B by decreasing mass, and ``delta = log2(mass_A / mass_B)``.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].

    Returns:
        ``[(a, b, delta), ...]``, at least one pair.

    Raises:
        InfeasibleDraw: If fewer than two non-silent territories hold an electrode.
    """
    mass = territory_mass(draw, xy)                                                             # [M]
    candidates = np.flatnonzero(~draw.silent & (mass > 0.0))
    if candidates.size < 2:
        raise InfeasibleDraw("fewer than two non-silent territories hold an electrode")
    ranked = candidates[np.argsort(-mass[candidates], kind="stable")]
    a = int(ranked[0])
    return [(a, int(b), float(np.log2(mass[a] / mass[b]))) for b in ranked[1:]]


def _scenario_swap(draw: G5Draw, xy: np.ndarray, controls: Mapping[str, Any], n_stim: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Peak swap: the log2 gains of territories A and B cross along a logistic.

    With ``delta = log2(mass_A / mass_B)`` at ``j = 0``, A's offset is ``-s(j) delta`` and B's ``+s(j) delta``, ``s``
    logistic of centre ``t_cross`` and 10-90 % span ``width``: the two masses are equal exactly at ``t_cross``. B is
    the heaviest other territory whose swap moves the best electrode by at least ``min_effect_electrodes`` (pairs of
    :func:`_swap_pairs` tried in order, 2026-12-08); none -> the draw is infeasible.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        controls: ``t_cross``, ``width`` (stimulations), ``min_effect_electrodes``.
        n_stim: Session length ``J``.
        rng: Scenario generator (unused).

    Returns:
        Signal ``mu``, shape [J, E].

    Raises:
        InfeasibleDraw: As :func:`_swap_pairs`, or when no pair reaches the minimum effect.
    """
    s = _logistic(np.arange(n_stim, dtype=float), float(controls["t_cross"]), float(controls["width"]))   # [J]
    reasons: list[str] = []
    for a, b, delta in _swap_pairs(draw, xy):
        path = np.zeros((n_stim, draw.n_territories))                                           # [J, M]
        path[:, a], path[:, b] = -s * delta, s * delta
        signal = evaluate_series(draw, xy, log2_gain=path)                                      # [J, E]
        try:
            _check_min_effect(signal, xy, controls)
        except InfeasibleDraw as err:
            reasons.append(str(err))
            continue
        return signal
    raise InfeasibleDraw(f"no swap pair reaches the minimum effect ({len(reasons)} tried; first: {reasons[0]})")


ScenarioFn = Callable[[G5Draw, np.ndarray, Mapping[str, Any], int, np.random.Generator], np.ndarray]
#: Scenario registry: type name -> function ``(draw, xy, controls, n_stim, rng) -> signal mu [J, E]``. The truth is
#: ``NoiseModel.mean`` of it. ``swap_fast`` / ``swap_slow`` are two config entries of type ``swap``.
SCENARIOS: dict[str, ScenarioFn] = {
    "null": _scenario_null,
    "gain": _scenario_gain,
    "migration": _scenario_migration,
    "swap": _scenario_swap,
}
#: Exact control keys of each scenario type (besides ``type``).
_SCENARIO_KEYS: dict[str, set[str]] = {
    "null": set(),
    "gain": {"n_top", "delta_top_log2", "delta_floor_log2", "jitter_log2", "time_course", "t_mid", "width"},
    "migration": {"t_jump", "jump_log_mean", "jump_log_sd", "direction_tries", "walk_step", "walk_every", "margin",
                  "min_effect_electrodes"},
    "swap": {"t_cross", "width", "min_effect_electrodes"},
}


# ----------------------------------------------------------------------------------------------------------------
# Delivery, validation, sessions
# ----------------------------------------------------------------------------------------------------------------
def delivery_order(protocol: str, n_electrodes: int, n_stim: int, rng: np.random.Generator) -> np.ndarray:
    """Electrode stimulated at each ``j``.

    ``sweeps``: one random permutation of the electrodes per block of ``n_electrodes`` stimulations (a last partial block
    is a truncated permutation). ``shuffle``: one shuffle of ``n_stim / n_electrodes`` copies of each electrode.

    Args:
        protocol: ``sweeps`` or ``shuffle``.
        n_electrodes: Number of electrodes ``E``.
        n_stim: Session length ``J``.
        rng: Order generator (seed it from ``("order", protocol, draw)``).

    Returns:
        0-based electrode index at each stimulation, shape [J].

    Raises:
        ValueError: On an unknown protocol, or ``shuffle`` with ``J`` not a multiple of ``E``.
    """
    if protocol == "sweeps":
        blocks = [rng.permutation(n_electrodes) for _ in range(-(-n_stim // n_electrodes))]
        return np.concatenate(blocks)[:n_stim]
    if protocol == "shuffle":
        if n_stim % n_electrodes:
            raise ValueError(f"shuffle needs session_length divisible by the {n_electrodes} electrodes, got {n_stim}.")
        return rng.permutation(np.tile(np.arange(n_electrodes), n_stim // n_electrodes))
    raise ValueError(f"unknown protocol {protocol!r}; known: {list(PROTOCOLS)}.")


_BLOCK_KEYS: set[str] = {"generator", "noise", "scenarios", "protocols", "n_draws", "max_draws", "session_length",
                         "n_electrodes_side"}
#: Keys of a ``synthetic:`` block that a cell's data depends on, besides its own scenario (:func:`scenario_block`).
_CELL_DATA_KEYS: tuple[str, ...] = ("generator", "noise", "session_length", "n_electrodes_side")


def validate_synthetic_block(block: Mapping[str, Any]) -> None:
    """Strictly validate a ``synthetic:`` block (unknown or missing keys raise at every level).

    Args:
        block: The block.

    Raises:
        ValueError: On any unknown or missing key, an unknown scenario type or protocol, or an out-of-range value.
    """
    _check_exact(block, _BLOCK_KEYS, "")
    G5Params.from_config(block["generator"])
    NoiseModel.from_config(block["noise"])
    if int(block["n_draws"]) < 1 or int(block["n_electrodes_side"]) < 2 or int(block["session_length"]) < 2:
        raise ValueError("synthetic: n_draws >= 1, n_electrodes_side >= 2 and session_length >= 2 are required.")
    if int(block["max_draws"]) < int(block["n_draws"]):
        raise ValueError(f"synthetic: max_draws ({block['max_draws']}) must be >= n_draws ({block['n_draws']}).")
    protocols = block["protocols"]
    if not isinstance(protocols, (list, tuple)) or not protocols or set(protocols) - set(PROTOCOLS):
        raise ValueError(f"synthetic.protocols must be a non-empty list from {list(PROTOCOLS)}, got {protocols!r}.")
    scenarios = block["scenarios"]
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ValueError("synthetic.scenarios must be a non-empty mapping name -> {type, controls...}.")
    for name, spec in scenarios.items():
        if not isinstance(name, str):
            raise ValueError(f"synthetic.scenarios: names must be strings, got {name!r} (quote 'null' in YAML).")
        if not isinstance(spec, Mapping) or spec.get("type") not in SCENARIOS:
            raise ValueError(f"synthetic.scenarios.{name}: 'type' must be one of {list(SCENARIOS)}, got {spec!r}.")
        _check_exact(spec, {"type"} | _SCENARIO_KEYS[spec["type"]], f"scenarios.{name}")
        if spec["type"] == "gain" and spec["time_course"] not in ("linear", "sigmoid"):
            raise ValueError(f"synthetic.scenarios.{name}.time_course must be 'linear' or 'sigmoid'.")
        if spec["type"] == "migration" and (int(spec["direction_tries"]) < 1 or float(spec["jump_log_sd"]) < 0):
            raise ValueError(f"synthetic.scenarios.{name}: direction_tries >= 1 and jump_log_sd >= 0 required.")
        if "min_effect_electrodes" in spec and float(spec["min_effect_electrodes"]) < 0:
            raise ValueError(f"synthetic.scenarios.{name}.min_effect_electrodes must be >= 0.")


def _realise_draws(
    block: Mapping[str, Any], seed: int
) -> tuple[NoiseModel, np.ndarray, dict[str, dict[int, np.ndarray]], dict[str, dict[int, str]]]:
    """Validate the block and realise ``n_draws`` feasible draws **per scenario**.

    Draw indices ``d = 0, 1, ...`` are tried in order; a draw the scenario cannot realise (:class:`InfeasibleDraw`: no
    room for the migration jump, no swap pair, below the minimum effect) is dropped **from that scenario only** and the
    next index takes its place, until ``n_draws`` are kept or ``max_draws`` indices are spent (user, 2026-12-08: every
    scenario keeps ``n_draws`` draws, whatever the number dropped). A draw index is the same base map in every
    scenario, so scenarios share most draws but are no longer paired draw by draw.

    Args:
        block: The ``synthetic:`` block.
        seed: Base seed.

    Returns:
        ``(noise, xy, signals, dropped)``: ``signals[scenario][d]`` is the signal [J, E] of each kept draw;
        ``dropped[scenario]`` maps a dropped draw index to the reason.

    Raises:
        ValueError: If a scenario keeps fewer than ``n_draws`` draws within ``max_draws``, plus the errors of
            :func:`validate_synthetic_block`.
    """
    validate_synthetic_block(block)
    params = G5Params.from_config(block["generator"])
    noise = NoiseModel.from_config(block["noise"])
    xy = electrode_grid(int(block["n_electrodes_side"]))                                        # [E, 2]
    n_stim, n_draws, max_draws = int(block["session_length"]), int(block["n_draws"]), int(block["max_draws"])
    maps: dict[int, G5Draw] = {}
    signals: dict[str, dict[int, np.ndarray]] = {}
    dropped: dict[str, dict[int, str]] = {}
    for name, spec in block["scenarios"].items():
        signals[name], dropped[name] = {}, {}
        for d in range(max_draws):
            if len(signals[name]) == n_draws:
                break
            if d not in maps:
                maps[d] = draw_g5(params, rng_for("drift_synthetic_map", d, base_seed=seed), xy)
            try:
                signals[name][d] = SCENARIOS[spec["type"]](
                    maps[d], xy, spec, n_stim, rng_for("scenario", name, d, base_seed=seed))   # [J, E]
            except InfeasibleDraw as err:
                dropped[name][d] = str(err)
        if len(signals[name]) < n_draws:
            raise ValueError(f"synthetic scenario {name!r} kept {len(signals[name])} < n_draws={n_draws} draws within "
                             f"max_draws={max_draws}: {dropped[name]}")
        if dropped[name]:
            _LOG.warning("synthetic drift: scenario %s dropped draws %s (replaced): %s", name, sorted(dropped[name]),
                         dropped[name])
    return noise, xy, signals, dropped


def feasible_draws(block: Mapping[str, Any], seed: int) -> tuple[dict[str, list[int]], dict[str, dict[int, str]]]:
    """Draw indices each scenario keeps, and those it dropped.

    Args:
        block: The ``synthetic:`` block.
        seed: Base seed.

    Returns:
        ``(kept, dropped)``: per scenario, the kept original draw indices (``n_draws`` of them), and ``{index: reason}``
        of the dropped ones. A dropped index leaves a gap in that scenario's muscle names (never renumbered).
    """
    _, _, signals, dropped = _realise_draws(block, seed)
    return {name: sorted(sig) for name, sig in signals.items()}, dropped


def scenario_of(implant: str, block: Mapping[str, Any]) -> str:
    """The scenario name of a synthetic implant ``f"synth_{scenario}_{protocol}"``.

    Args:
        implant: Implant name.
        block: The ``synthetic:`` block (names its scenarios and protocols).

    Returns:
        The scenario name.

    Raises:
        ValueError: If ``implant`` is not ``synth_<scenario>_<protocol>`` for a scenario and protocol of the block.
    """
    for name in block["scenarios"]:
        for protocol in block["protocols"]:
            if implant == f"synth_{name}_{protocol}":
                return str(name)
    raise ValueError(f"{implant!r} is not a synth_<scenario>_<protocol> implant of this block")


def scenario_block(block: Mapping[str, Any], scenario: str) -> dict[str, Any]:
    """The part of a ``synthetic:`` block that one scenario's cells depend on (2026-12-08, per-scenario cache).

    A cell's data is fixed by the generator, the noise, the session size and its own scenario's controls (plus the
    draw, protocol and seed, which the cell identity carries through the implant, muscle and seed). ``n_draws``,
    ``max_draws``, the protocol list and the *other* scenarios never change it, so they are left out: editing one
    scenario keeps every other scenario's cells.

    Args:
        block: The ``synthetic:`` block.
        scenario: A scenario name of the block.

    Returns:
        ``{generator, noise, session_length, n_electrodes_side, scenario: {name: controls}}``.
    """
    return {**{k: block[k] for k in _CELL_DATA_KEYS}, "scenario": {scenario: block["scenarios"][scenario]}}


@dataclass(frozen=True, eq=False)
class SyntheticDriftSession:
    """One (scenario, protocol) arm: every kept draw as one muscle, in the layout the drift harness reads.

    Attributes:
        implant: ``f"synth_{scenario}_{protocol}"``.
        emg_names: One muscle per kept draw, ``f"draw{d:02d}"`` (original draw index).
        ch2xy: Electrode coordinates (integer-valued floats), shape [E, 2].
        trials: Long table, one row per (draw, stimulation). Columns: ``muscle``, ``j``, ``electrode`` (0-based),
            ``p0``, ``p1`` (``ch2xy`` of the electrode), ``y`` (delivered response), ``mu`` (the **truth**
            ``E[y | x, t]`` at this trial's ``j`` and electrode, not the signal).
        truth: ``E[y | x, t]`` per muscle, shape [J, E] each.
        noise: The noise model; its methods take the signal ``noise.signal_from_truth(truth)``.
    """

    implant: str
    emg_names: tuple[str, ...]
    ch2xy: np.ndarray
    trials: pd.DataFrame
    truth: dict[str, np.ndarray]
    noise: NoiseModel


def build_sessions(synthetic_block: Mapping[str, Any], seed: int) -> dict[str, SyntheticDriftSession]:
    """Build every (scenario, protocol) session of a ``synthetic:`` block.

    Args:
        synthetic_block: Block with exactly the keys ``generator``, ``noise``, ``scenarios``, ``protocols``,
            ``n_draws``, ``session_length``, ``n_electrodes_side``.
        seed: Base seed of every per-coordinate stream.

    Returns:
        Sessions keyed by implant ``f"synth_{scenario}_{protocol}"``, each with its scenario's ``n_draws`` kept
        draws. Dropped draws are logged and available from :func:`feasible_draws`.

    Raises:
        ValueError: On an invalid block or when a scenario cannot keep ``n_draws`` draws.
    """
    noise, xy, signals, _ = _realise_draws(synthetic_block, seed)
    n_stim = int(synthetic_block["session_length"])
    n_elec = xy.shape[0]
    j = np.arange(n_stim)
    sessions: dict[str, SyntheticDriftSession] = {}
    for name in synthetic_block["scenarios"]:
        for protocol in synthetic_block["protocols"]:
            frames: list[pd.DataFrame] = []
            truth: dict[str, np.ndarray] = {}
            for d, signal in signals[name].items():                                            # [J, E]
                order = delivery_order(protocol, n_elec, n_stim, rng_for("order", protocol, d, base_seed=seed))  # [J]
                muscle = f"draw{d:02d}"
                truth[muscle] = noise.mean(signal)                                              # [J, E]
                y = noise.sample(signal[j, order], rng_for("noise", name, protocol, d, base_seed=seed))   # [J]
                frames.append(pd.DataFrame({
                    "muscle": muscle, "j": j, "electrode": order,
                    "p0": xy[order, 0].astype(int), "p1": xy[order, 1].astype(int),
                    "y": y, "mu": truth[muscle][j, order],
                }))
            implant = f"synth_{name}_{protocol}"
            sessions[implant] = SyntheticDriftSession(
                implant=implant, emg_names=tuple(truth), ch2xy=xy.copy(),
                trials=pd.concat(frames, ignore_index=True), truth=truth, noise=noise,
            )
    return sessions
