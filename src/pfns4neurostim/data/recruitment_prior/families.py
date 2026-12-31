"""Recruitment-curve families of the synthetic prior (plan Steps 2 and 10; spec Axis 1).

Two parametric families, both **numpy ports of** ``hbmep.functional`` (Tyagi et al. 2025, Brain Stimulation,
doi 10.1016/j.brs.2025.09.008; arXiv 2407.08709; library vendored at ``libs/hbmep`` v0.9.0). ``hbmep`` itself needs
Python >= 3.11 and jax, so it is never imported here; the ports keep the library's parameter names ``a, b, g, h, v, eps``
and are pinned to it at 1e-10 by the stored fixture ``tests/data/fixtures/hbmep_functional_parity.npz``
(``scripts/make_hbmep_parity_fixture.py``, run once in ``pfns4neurostim-hbmep``):

* ``rectified_logistic`` -- ``hbmep.functional.rectified_logistic`` (paper Eq. 4.1.5) with the smooth-max rectifier;
  ``a`` is the *threshold* (the rectified argument is 0 at ``x = a``), ``v`` locates the inflection;
* ``logistic5`` -- ``hbmep.functional.logistic5``; ``a`` is the half-maximal intensity S50, ``v`` the asymmetry
  (``v = 1`` is the 4-parameter logistic ``logistic4``).

The generator parameterises a curve by what the axes sample -- half-maximal intensity ``s`` (``s50``; paper Eq. 4.1.6
for the rectified-logistic), rise width ``w`` (intensity distance between the ``rise_fractions`` of the rise), offset
``g``, rise ``h`` and one family extra -- and this module solves the native growth ``b`` (and, for the
rectified-logistic, the threshold ``a``) in **closed form**; no numerical solve is needed.

Threshold convention: for ``rectified_logistic`` the library's threshold (parameter ``a``); for ``logistic5``, which has
none, the intensity where the rise reaches ``rise_fractions[0]``.

A third family, ``gp_warp`` (generator version 2, plan Step 10), is a logistic evaluated on a monotone
Gaussian-process warp of the intensity axis; see :class:`GPWarpCurve` for the construction and every choice it makes.
Its threshold follows the logistic-5 convention (the ``rise_fractions[0]`` point).

Adding a family is one entry in :data:`FAMILIES` (a :class:`FamilySpec`); the sampler in :mod:`.axes` reads the
declared :class:`ExtraKnob` list, so it needs no change.
"""
from __future__ import annotations

import abc
import functools
import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence, Union

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import ThreadpoolController

from pfns4neurostim.data.recruitment_prior.sampling import require_finite, require_positive

__all__ = [
    "check_fractions",
    "smooth_max", "threshold_inflection_delta", "get_threshold", "get_inflection",
    "rectified_logistic", "logistic5", "logistic4",
    "rectified_logistic_growth", "rectified_logistic_level", "logistic5_growth", "logistic5_level",
    "MonotoneMap", "gp_warp_cumulative", "gp_warp_geometry",
    "Curve", "RectifiedLogisticCurve", "Logistic5Curve", "GPWarpCurve", "ExtraKnob", "ShapeKnobs", "FamilySpec",
    "FAMILIES", "get_family",
]

#: Kernel and positive transform of the ``gp_warp`` family this module implements (the YAML must name them).
GP_WARP_KERNEL: str = "squared_exponential"
GP_WARP_TRANSFORM: str = "softplus"
#: Warps kept in memory: one curve evaluates its warp in ``threshold_from_s50`` and again in ``build``.
_WARP_CACHE_SIZE: int = 64
#: BLAS / LAPACK threads for the warp's Cholesky factor and draw. A multi-threaded factor sums in a thread-dependent
#: order, so the bytes of a draw would depend on OMP / MKL settings (measured 2026-12-13: three thread counts, three
#: different Cholesky factors); one thread makes a task's draw independent of them.
_DETERMINISTIC_BLAS_THREADS: int = 1


@functools.lru_cache(maxsize=1)
def _blas_controller() -> ThreadpoolController:
    """The process's BLAS thread-pool controller, built once (scanning the loaded libraries is slow)."""
    return ThreadpoolController()


def check_fractions(fractions: Sequence[float]) -> tuple[float, float]:
    """Validate ``rise_fractions`` (two increasing fractions strictly inside (0, 1))."""
    if len(fractions) != 2:
        raise ValueError(f"rise_fractions must have two entries, got {fractions!r}")
    low, high = float(fractions[0]), float(fractions[1])
    require_finite(rise_fractions=[low, high])
    if not 0.0 < low < high < 1.0:
        raise ValueError(f"rise_fractions must satisfy 0 < low < high < 1, got {fractions!r}")
    return low, high


# ----------------------------------------------------------------------------------------------------------------------
# Numpy ports of hbmep.functional (parity-tested at 1e-10)
# ----------------------------------------------------------------------------------------------------------------------
def smooth_max(x: np.ndarray, eps: float) -> np.ndarray:
    """Smooth ``max(0, x)`` with bandwidth ``eps``; port of ``hbmep.functional.util.smooth_max``.

    Args:
        x: Argument, shape [n].
        eps: Bandwidth, > 0.

    Returns:
        ``x + (eps / ln 2) softplus(-x ln 2 / eps)``, shape [n].
    """
    eps_ = eps / math.log(2.0)
    return x + eps_ * np.logaddexp(0.0, -x / eps_)  # [n]


def threshold_inflection_delta(a: float, b: float, h: float, v: float) -> float:
    """Offset between the threshold and the half-maximal intensity; port of ``util.threshold_inflection_delta``.

    Args:
        a: Unused (kept for the library's signature).
        b: Growth.
        h: Rise.
        v: Inflection parameter.

    Returns:
        ``(ln v - ln(h + 2 v)) / b``, i.e. threshold minus half-maximal intensity.
    """
    del a
    return (math.log(v) - math.log(h + 2.0 * v)) / b


def get_threshold(a: float, b: float, g: float, h: float, v: float) -> float:
    """Threshold of the rectified-logistic when ``a`` is its half-maximal intensity; port of ``util.get_threshold``.

    Args:
        a: Half-maximal intensity (paper Eq. 4.1.6), the library's "inflection parameterization".
        b: Growth.
        g: Offset (unused, kept for the library's signature).
        h: Rise.
        v: Inflection parameter.

    Returns:
        ``a + threshold_inflection_delta``.
    """
    del g
    return a + threshold_inflection_delta(a, b, h, v)


def get_inflection(a: float, b: float, g: float, h: float, v: float) -> float:
    """Half-maximal intensity of the rectified-logistic whose threshold is ``a`` (paper Eq. 4.1.6).

    Port of ``util.get_inflection``: the inverse of :func:`get_threshold`.

    Args:
        a: Threshold, the native ``a`` of :func:`rectified_logistic`.
        b: Growth.
        g: Offset (unused, kept for the library's signature).
        h: Rise.
        v: Inflection parameter.

    Returns:
        ``a - threshold_inflection_delta``.
    """
    del g
    return a - threshold_inflection_delta(a, b, h, v)


def _logistic_transform(x: np.ndarray, a: float, b: float, h: float, v: float) -> np.ndarray:
    """Port of ``hbmep.functional.util.logistic_transform`` (the unrectified argument of the rectifier)."""
    z = b * (x - a) - math.log(h) + math.log(v)  # [n]
    return -v + (h + v) * expit(z)  # [n]


def rectified_logistic(
    x: np.ndarray, a: float, b: float, g: float, h: float, v: float, eps: float = 0.0
) -> np.ndarray:
    """Rectified-logistic curve; port of ``hbmep.functional.rectified_logistic`` (Tyagi et al. 2025, Eq. 4.1.5).

    ``f = g + max{0, -v + (h + v) / (1 + (h / v) exp(-b (x - a)))}``, with the max replaced by :func:`smooth_max` of
    bandwidth ``eps`` when ``eps > 0``.

    Args:
        x: Intensities, shape [n].
        a: Threshold.
        b: Growth, > 0.
        g: Offset (baseline).
        h: Rise, > 0 (upper asymptote is ``g + h``).
        v: Inflection parameter, > 0.
        eps: Rectifier smoothing; 0 is the hard rectifier.

    Returns:
        Mean response, shape [n].
    """
    require_finite(x=x, a=a, b=b, g=g, h=h, v=v, eps=eps)
    require_positive(h=h, v=v)
    if eps < 0:
        raise ValueError(f"eps must be >= 0, got {eps!r}")
    z = _logistic_transform(np.asarray(x, dtype=float), a, b, h, v)  # [n]
    z = smooth_max(z, eps) if eps > 0 else np.maximum(z, 0.0)  # [n]
    return g + z


def _log_2v_minus_1(v: float) -> float:
    """``log(2^v - 1)``, written exactly as in ``hbmep.functional.logistic5``."""
    return float(np.log(-1.0 + np.power(2.0, v)))


def logistic5(x: np.ndarray, a: float, b: float, g: float, h: float, v: float) -> np.ndarray:
    """Logistic with 5 parameters; port of ``hbmep.functional.logistic5``.

    ``f = g + h / (1 + (2^v - 1) exp(-b (x - a)))^(1 / v)``; ``a`` is the half-maximal intensity S50 for every ``v``.

    Args:
        x: Intensities, shape [n].
        a: Half-maximal intensity.
        b: Growth, > 0.
        g: Offset.
        h: Rise.
        v: Asymmetry, > 0 (``v = 1`` is :func:`logistic4`).

    Returns:
        Mean response, shape [n].
    """
    require_finite(x=x, a=a, b=b, g=g, h=h, v=v)
    require_positive(v=v)
    z = b * (np.asarray(x, dtype=float) - a) - _log_2v_minus_1(v)  # [n]
    return g + h * np.power(expit(z), 1.0 / v)  # [n]


def logistic4(x: np.ndarray, a: float, b: float, g: float, h: float) -> np.ndarray:
    """Logistic with 4 parameters; port of ``hbmep.functional.logistic4``: ``g + h / (1 + exp(-b (x - a)))``.

    Args:
        x: Intensities, shape [n].
        a: Half-maximal intensity.
        b: Growth.
        g: Offset.
        h: Rise.

    Returns:
        Mean response, shape [n].
    """
    require_finite(x=x, a=a, b=b, g=g, h=h)
    return g + h * expit(b * (np.asarray(x, dtype=float) - a))  # [n]


# ----------------------------------------------------------------------------------------------------------------------
# Closed-form growth and level intensities from the generator's parameterisation
# ----------------------------------------------------------------------------------------------------------------------
def rectified_logistic_level(fraction: float, a: float, b: float, rise: float, inflection: float) -> float:
    """Intensity where the rectified-logistic's rise (above the offset) reaches ``fraction`` of ``h`` (hard rectifier).

    Solves ``-v + (h + v) sigmoid(b (x - a) - ln h + ln v) = fraction h``; ``fraction = 0`` gives the threshold ``a``
    and ``fraction = 0.5`` the half-maximal intensity of Eq. 4.1.6.

    Args:
        fraction: Rise fraction in [0, 1).
        a: Threshold.
        b: Growth.
        rise: Rise ``h``.
        inflection: Inflection parameter ``v``.

    Returns:
        Intensity ``x``.
    """
    require_finite(fraction=fraction, a=a, b=b, rise=rise, inflection=inflection)
    require_positive(b=b, rise=rise, inflection=inflection)
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction!r}")
    num = math.log(fraction * rise + inflection) - math.log1p(-fraction) - math.log(inflection)
    return a + num / b


def rectified_logistic_growth(
    rise_width: float, rise: float, inflection: float, rise_fractions: Sequence[float]
) -> float:
    """Growth ``b`` giving a 10-90 % (``rise_fractions``) rise width ``rise_width``, closed form.

    Args:
        rise_width: Intensity distance between the two rise fractions, > 0.
        rise: Rise ``h``.
        inflection: Inflection parameter ``v``.
        rise_fractions: ``(low, high)`` fractions of the rise defining the width.

    Returns:
        Growth ``b``.
    """
    low, high = check_fractions(rise_fractions)
    require_finite(rise_width=rise_width)
    require_positive(rise_width=rise_width)
    span = rectified_logistic_level(high, 0.0, 1.0, rise, inflection) - rectified_logistic_level(
        low, 0.0, 1.0, rise, inflection)
    return span / rise_width


def logistic5_level(fraction: float, a: float, b: float, asymmetry: float) -> float:
    """Intensity where the logistic-5 rise reaches ``fraction`` of ``h`` (``fraction = 0.5`` gives ``a``).

    Args:
        fraction: Rise fraction in (0, 1).
        a: Half-maximal intensity.
        b: Growth.
        asymmetry: ``v``.

    Returns:
        Intensity ``x``.
    """
    require_finite(fraction=fraction, a=a, b=b, asymmetry=asymmetry)
    require_positive(b=b, asymmetry=asymmetry)
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1), got {fraction!r}")
    fv = fraction ** asymmetry
    return a + (_log_2v_minus_1(asymmetry) + math.log(fv) - math.log1p(-fv)) / b


def logistic5_growth(rise_width: float, asymmetry: float, rise_fractions: Sequence[float]) -> float:
    """Growth ``b`` giving rise width ``rise_width`` between ``rise_fractions`` for the logistic-5, closed form.

    Args:
        rise_width: Intensity distance between the two rise fractions, > 0.
        asymmetry: ``v``.
        rise_fractions: ``(low, high)``.

    Returns:
        Growth ``b``.
    """
    low, high = check_fractions(rise_fractions)
    require_finite(rise_width=rise_width)
    require_positive(rise_width=rise_width)
    span = logistic5_level(high, 0.0, 1.0, asymmetry) - logistic5_level(low, 0.0, 1.0, asymmetry)
    return span / rise_width


# ----------------------------------------------------------------------------------------------------------------------
# Monotone Gaussian-process warp (generator version 2, plan Step 10)
# ----------------------------------------------------------------------------------------------------------------------
ArrayOrFloat = Union[np.ndarray, float]


@dataclass(frozen=True)
class MonotoneMap:
    """A strictly increasing piecewise-linear map on the real line, with linear extension beyond its knots.

    Both directions are exact inverses of each other up to floating-point rounding: the forward map is ``np.interp`` on
    ``(knots, values)`` and the inverse is ``np.interp`` on ``(values, knots)``; beyond the end knots both extend with
    the end slopes.

    Attributes:
        knots: Strictly increasing abscissae, shape [n].
        values: Strictly increasing ordinates, shape [n].
        left_slope: Slope below ``knots[0]``, > 0.
        right_slope: Slope above ``knots[-1]``, > 0.
    """

    knots: np.ndarray
    values: np.ndarray
    left_slope: float
    right_slope: float

    def __post_init__(self) -> None:
        """Fail fast unless both arrays are finite, of one length >= 2, and strictly increasing."""
        require_finite(knots=self.knots, values=self.values, left_slope=self.left_slope,
                       right_slope=self.right_slope)
        require_positive(left_slope=self.left_slope, right_slope=self.right_slope)
        if self.knots.ndim != 1 or self.knots.shape != self.values.shape or self.knots.size < 2:
            raise ValueError(f"MonotoneMap needs two 1-D arrays of one length >= 2, got shapes {self.knots.shape} "
                             f"and {self.values.shape}")
        if not (np.all(np.diff(self.knots) > 0) and np.all(np.diff(self.values) > 0)):
            raise ValueError("MonotoneMap knots and values must be strictly increasing")

    @staticmethod
    def _apply(x: ArrayOrFloat, xp: np.ndarray, fp: np.ndarray, lo_slope: float, hi_slope: float) -> ArrayOrFloat:
        arr = np.asarray(x, dtype=float)  # [n] or []
        out = np.interp(arr, xp, fp)  # [n]
        out = np.where(arr < xp[0], fp[0] + lo_slope * (arr - xp[0]), out)  # [n]
        out = np.where(arr > xp[-1], fp[-1] + hi_slope * (arr - xp[-1]), out)  # [n]
        return float(out) if out.ndim == 0 else out

    def __call__(self, x: ArrayOrFloat) -> ArrayOrFloat:
        """Forward map, same shape as ``x``."""
        return self._apply(x, self.knots, self.values, self.left_slope, self.right_slope)

    def inverse(self, y: ArrayOrFloat) -> ArrayOrFloat:
        """Inverse map, same shape as ``y``."""
        return self._apply(y, self.values, self.knots, 1.0 / self.left_slope, 1.0 / self.right_slope)

    def slope(self, x: float) -> float:
        """Derivative at ``x``: the slope of the segment holding ``x`` (the right one at a knot), or an end slope."""
        if x < self.knots[0]:
            return self.left_slope
        if x >= self.knots[-1]:
            return self.right_slope
        j = int(np.searchsorted(self.knots, x, side="right")) - 1
        return float((self.values[j + 1] - self.values[j]) / (self.knots[j + 1] - self.knots[j]))


def _check_gp_warp_block(block: Mapping[str, object]) -> None:
    """Validate the ``family.gp_warp`` block of a generator config (read only when the family is built)."""
    if block["kernel"] != GP_WARP_KERNEL or block["positive_transform"] != GP_WARP_TRANSFORM:
        raise ValueError(f"family.gp_warp: only kernel {GP_WARP_KERNEL!r} with positive_transform "
                         f"{GP_WARP_TRANSFORM!r} is implemented, got {block['kernel']!r} / "
                         f"{block['positive_transform']!r}")


@functools.lru_cache(maxsize=_WARP_CACHE_SIZE)
def gp_warp_cumulative(
    lengthscale: float, warp_seed: int, n_grid: int, domain: tuple[float, float], amplitude: float, mean: float,
    jitter: float,
) -> MonotoneMap:
    """The cumulative integral ``C(x) = int softplus(f)`` of one Gaussian-process draw ``f`` (spec Axis 1).

    ``f ~ GP(mean, amplitude^2 exp(-(x - x')^2 / (2 lengthscale^2)))`` is drawn on ``n_grid`` equispaced knots over
    ``domain`` (the tested range), through the Cholesky factor of the kernel matrix plus ``jitter * amplitude^2`` on
    its diagonal (the squared-exponential matrix is numerically singular at long lengthscales), from the standard
    normal stream ``np.random.default_rng(warp_seed)``, with BLAS limited to one thread so the bytes of the draw do not
    depend on the thread count. ``C`` is the cumulative trapezoid of ``softplus(f)`` on the
    knots, ``C(knots[0]) = 0``, linear between knots and extended linearly beyond the domain with the end values of
    ``softplus(f)``. ``softplus > 0``, so ``C`` is strictly increasing on the whole line.

    Args:
        lengthscale: Kernel lengthscale (intensity units), > 0.
        warp_seed: Seed of the draw's standard-normal stream (a sampled knob, so the draw is reproducible).
        n_grid: Number of knots, >= 2.
        domain: ``(low, high)`` of the knots.
        amplitude: Kernel signal standard deviation, > 0.
        mean: Constant mean of ``f``.
        jitter: Diagonal jitter relative to ``amplitude^2``, > 0.

    Returns:
        ``C`` as a :class:`MonotoneMap`.
    """
    require_finite(lengthscale=lengthscale, amplitude=amplitude, mean=mean, jitter=jitter, domain=list(domain))
    require_positive(lengthscale=lengthscale, amplitude=amplitude, jitter=jitter)
    if n_grid < 2 or not domain[0] < domain[1]:
        raise ValueError(f"gp_warp needs n_grid >= 2 and domain low < high, got {n_grid!r}, {domain!r}")
    x = np.linspace(domain[0], domain[1], n_grid)  # [n]
    diff = (x[:, None] - x[None, :]) / lengthscale  # [n, n]
    cov = amplitude ** 2 * (np.exp(-0.5 * diff ** 2) + jitter * np.eye(n_grid))  # [n, n]
    z = np.random.default_rng(int(warp_seed)).standard_normal(n_grid)  # [n]
    with _blas_controller().limit(limits=_DETERMINISTIC_BLAS_THREADS):
        chol = np.linalg.cholesky(cov)  # [n, n]
        f = mean + chol @ z  # [n]
    phi = np.logaddexp(0.0, f)  # [n] softplus, > 0
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (phi[1:] + phi[:-1]) * np.diff(x))])  # [n]
    return MonotoneMap(x, cumulative, float(phi[0]), float(phi[-1]))


def _warp_from(extras: Mapping[str, float], block: Mapping[str, object]) -> MonotoneMap:
    """``C`` of a ``gp_warp`` curve from its sampled extras and the family's YAML block."""
    _check_gp_warp_block(block)
    domain = block["domain"]
    return gp_warp_cumulative(
        float(extras["gp_lengthscale"]), int(extras["warp_seed"]), int(block["n_grid"]),
        (float(domain[0]), float(domain[1])), float(block["amplitude"]), float(block["mean"]),
        float(block["jitter"]))


def _rise_logits(fractions: Sequence[float]) -> tuple[float, float]:
    """``(logit(low), logit(high))`` of the rise fractions; the warp family needs ``low < 0.5 < high``."""
    low, high = check_fractions(fractions)
    if not low < 0.5 < high:
        raise ValueError(f"gp_warp needs rise_fractions with low < 0.5 < high, got {fractions!r}")
    return float(logit(low)), float(logit(high))


def _threshold_map(warp: MonotoneMap, rise_width: float, fractions: Sequence[float]) -> MonotoneMap:
    """``F(t) = lam C(t) + (1 - lam) C(t + w)``: the warped half-maximal level of the curve whose low level is at ``t``.

    With ``L_low, L_high`` the logits of the rise fractions and ``lam = L_high / (L_high - L_low)`` (in [0, 1] because
    ``L_low < 0 < L_high``), a curve ``expit(beta (C(x) - c0))`` with its low and high rise levels at ``t`` and
    ``t + w`` has ``c0 = F(t)`` and ``beta = (L_high - L_low) / (C(t + w) - C(t))``. ``F`` is strictly increasing and
    piecewise linear with breakpoints at the knots of ``C`` and at the knots minus ``w``, so it is inverted exactly.

    Args:
        warp: ``C``.
        rise_width: ``w``, > 0.
        fractions: ``rise_fractions``.

    Returns:
        ``F`` as a :class:`MonotoneMap`.
    """
    l_low, l_high = _rise_logits(fractions)
    lam = l_high / (l_high - l_low)
    knots = np.unique(np.concatenate([warp.knots, warp.knots - rise_width]))  # [m]
    values = lam * warp(knots) + (1.0 - lam) * warp(knots + rise_width)  # [m]
    keep = np.concatenate([[True], np.diff(values) > 0])  # drop knots closer than float resolution
    return MonotoneMap(knots[keep], values[keep], warp.left_slope, warp.right_slope)


def gp_warp_geometry(
    s50: float, rise_width: float, extras: Mapping[str, float], fractions: Sequence[float],
    block: Mapping[str, object],
) -> tuple[MonotoneMap, float, float, float]:
    """Solve a ``gp_warp`` curve from its half-maximal intensity: ``(C, c0, beta, threshold)``.

    ``mu(x) = g + h expit(beta (C(x) - c0))`` with ``c0 = C(s50)`` (so ``mu(s50) = g + h / 2`` exactly) and ``beta``
    such that the intensity distance between the two rise fractions is exactly ``rise_width``.

    Args:
        s50: Half-maximal intensity.
        rise_width: Sampled rise width.
        extras: ``gp_lengthscale`` and ``warp_seed``.
        fractions: ``rise_fractions``.
        block: The ``family.gp_warp`` YAML block.

    Returns:
        ``(C, c0, beta, threshold)``; ``threshold`` is the ``rise_fractions[0]`` level.
    """
    require_finite(s50=s50, rise_width=rise_width)
    require_positive(rise_width=rise_width)
    l_low, l_high = _rise_logits(fractions)
    warp = _warp_from(extras, block)
    c0 = float(warp(s50))
    threshold = float(_threshold_map(warp, rise_width, fractions).inverse(c0))
    beta = (l_high - l_low) / (float(warp(threshold + rise_width)) - float(warp(threshold)))
    require_finite(c0=c0, threshold=threshold, beta=beta)
    return warp, c0, beta, threshold


# ----------------------------------------------------------------------------------------------------------------------
# Curve objects
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ShapeKnobs:
    """The shape-side knobs every family takes (Axes 2-4); one family extra travels separately.

    Attributes:
        s50: Half-maximal intensity (x units; [0, 1] is the tested range).
        rise_width: Intensity distance between the two ``rise_fractions`` of the rise.
        offset: Offset ``g``.
        rise: Rise ``h``.
        rise_fractions: ``(low, high)`` fractions defining the rise width and the threshold of non-rectified families.
    """

    s50: float
    rise_width: float
    offset: float
    rise: float
    rise_fractions: tuple[float, float]


@dataclass(frozen=True)
class Curve(abc.ABC):
    """A noise-free recruitment curve ``mu(x)`` of one family.

    Attributes:
        shape: The sampled shape knobs.
        family: Registry name of the family.
    """

    shape: ShapeKnobs
    family: str = ""

    @property
    def s50(self) -> float:
        """Half-maximal intensity: ``mu(s50) = g + h / 2`` (up to the rectifier smoothing for the rect.-logistic)."""
        return self.shape.s50

    @property
    def threshold(self) -> float:
        """Threshold per the family's convention (see module docstring)."""
        return self.level_intensity(self.shape.rise_fractions[0])

    @abc.abstractmethod
    def level_intensity(self, fraction: float) -> float:
        """Intensity where the rise reaches ``fraction`` of ``h`` (closed form)."""

    @abc.abstractmethod
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Mean response at intensities ``x``, shape [n] -> [n]."""

    @abc.abstractmethod
    def native_params(self) -> dict[str, float]:
        """Native parameters (library names) for the manifest."""


@dataclass(frozen=True)
class RectifiedLogisticCurve(Curve):
    """Rectified-logistic ``hbmep.functional.rectified_logistic`` curve (paper Eq. 4.1.5).

    Attributes:
        a: Threshold (native ``a``).
        b: Growth.
        v: Inflection parameter (absolute, response units).
        eps: Rectifier smoothing **in units of the rise** (the library's absolute ``eps`` is ``eps * h``; identical to
            the library at ``h = 1``).
    """

    a: float = 0.0
    b: float = 1.0
    v: float = 1.0
    eps: float = 0.0

    @property
    def threshold(self) -> float:
        """The library's threshold, the native ``a`` (the rectified argument is 0 there)."""
        return self.a

    def level_intensity(self, fraction: float) -> float:
        """Closed form for the hard rectifier; the smooth rectifier moves it by far less than 1e-12 at eps=1e-3."""
        return rectified_logistic_level(fraction, self.a, self.b, self.shape.rise, self.v)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Mean response, shape [n] -> [n]."""
        return rectified_logistic(x, self.a, self.b, self.shape.offset, self.shape.rise, self.v,
                                  self.eps * self.shape.rise)

    def native_params(self) -> dict[str, float]:
        """Library parameters ``a, b, g, h, v`` and ``eps`` (rise units)."""
        return {"a": self.a, "b": self.b, "g": self.shape.offset, "h": self.shape.rise, "v": self.v,
                "eps": self.eps}


@dataclass(frozen=True)
class Logistic5Curve(Curve):
    """Logistic-5 ``hbmep.functional.logistic5`` curve.

    Attributes:
        a: Half-maximal intensity (native ``a``).
        b: Growth.
        v: Asymmetry.
    """

    a: float = 0.0
    b: float = 1.0
    v: float = 1.0

    def level_intensity(self, fraction: float) -> float:
        """Closed form."""
        return logistic5_level(fraction, self.a, self.b, self.v)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Mean response, shape [n] -> [n]."""
        return logistic5(x, self.a, self.b, self.shape.offset, self.shape.rise, self.v)

    def native_params(self) -> dict[str, float]:
        """Library parameters ``a, b, g, h, v``."""
        return {"a": self.a, "b": self.b, "g": self.shape.offset, "h": self.shape.rise, "v": self.v}


@dataclass(frozen=True)
class GPWarpCurve(Curve):
    """Logistic on a monotone Gaussian-process warp of the intensity axis (spec Axis 1; generator version 2).

    Construction (plan Step 10: a warp of the logistic, not a free GP draw, so every curve keeps a monotone rise and a
    plateau):

    1. ``f`` is one GP draw on the tested range [0, 1] (``family.gp_warp.domain``, ``n_grid`` knots,
       squared-exponential kernel, lengthscale log-uniform on ``family.gp_warp.lengthscale``, signal standard
       deviation ``amplitude``, constant ``mean``), and ``C(x) = int softplus(f)`` its cumulative integral
       (:func:`gp_warp_cumulative`). ``softplus > 0``, so ``C`` is strictly increasing: the curve is non-decreasing
       everywhere by construction, not by a check.
    2. The spec's warped axis is ``u(x) = s + (C(x) - C(s)) / C'(s)``: ``u(s) = s`` holds the half-maximal intensity
       fixed and ``u'(s) = 1`` is the slope normalisation at ``s``. The backbone is the 4-parameter logistic
       ``mu = g + h expit(b (u(x) - s))``; the spec gives this family no asymmetry knob.
    3. **Rise width is kept exactly, not to first order.** A unit slope at ``s`` keeps the local steepness only; the
       10-90 % distance of the warped curve would differ from the sampled one. ``b`` is instead solved so that the
       intensity distance between the two ``rise_fractions`` is exactly the sampled ``rise_width``
       (:func:`gp_warp_geometry`, an exact piecewise-linear inversion, no iterative solve). Steepness (Axis 3) then
       means the same thing in every family.
    4. Off the tested range ``C`` extends linearly with the end slopes, so a half-maximal intensity outside [0, 1]
       (``early``, ``late``, ``beyond`` cases) is still a fixed point of the warp and the curve still saturates.

    ``C`` is piecewise linear between the knots (``n_grid`` = 256 knots, spacing 1/255, about 13x finer than the
    shortest lengthscale 0.05), so :meth:`__call__` and :meth:`level_intensity` use the same map and its exact inverse:
    ``mu(level_intensity(f)) = g + f h`` to rounding.

    Stored as ``mu(x) = g + h expit(beta (C(x) - c0))`` with ``c0 = C(s)`` and ``beta = b / C'(s)``.

    Attributes:
        warp: ``C``.
        c0: ``C(s50)``.
        beta: Growth on the ``C`` axis.
        warp_slope: ``C'(s50)``, the slope normalisation of the spec's ``u``.
    """

    warp: MonotoneMap = None  # type: ignore[assignment]  # always set by _build_gp_warp
    c0: float = 0.0
    beta: float = 1.0
    warp_slope: float = 1.0

    def level_intensity(self, fraction: float) -> float:
        """Exact inverse through the piecewise-linear warp: ``C^-1(c0 + logit(fraction) / beta)``."""
        require_finite(fraction=fraction)
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"fraction must be in (0, 1), got {fraction!r}")
        return float(self.warp.inverse(self.c0 + float(logit(fraction)) / self.beta))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Mean response, shape [n] -> [n]."""
        require_finite(x=x)
        z = self.beta * (np.asarray(self.warp(np.asarray(x, dtype=float)), dtype=float) - self.c0)  # [n]
        return self.shape.offset + self.shape.rise * expit(z)  # [n]

    def native_params(self) -> dict[str, float]:
        """Backbone parameters on the spec's warped axis ``u``: ``a`` (= s50), ``b``, ``g``, ``h``, and ``C'(s50)``."""
        return {"a": self.shape.s50, "b": self.beta * self.warp_slope, "g": self.shape.offset, "h": self.shape.rise,
                "warp_slope": self.warp_slope}


# ----------------------------------------------------------------------------------------------------------------------
# Family registry
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExtraKnob:
    """A family-specific sampled knob, declared so the Axis-1 sampler is generic.

    Attributes:
        name: Key in ``CurveParams.extras`` (``inflection``, ``asymmetry``, ``gp_lengthscale``, ``warp_seed``).
        cfg_key: Key of the range in the family's YAML block (``[low, high]``).
        log_uniform: Draw log-uniformly (else uniformly). Ignored for an integer knob.
        scale_by_rise: The YAML range is relative to the rise ``h``; the stored value is ``range value * h``.
        integer: Draw a uniform integer on the inclusive range (stored as a float, exact below 2^53).
    """

    name: str
    cfg_key: str
    log_uniform: bool = True
    scale_by_rise: bool = False
    integer: bool = False


#: ``(value, rise_width, rise, extras, rise_fractions, family_block) -> value``: threshold <-> half-maximal intensity.
MomentConversion = Callable[[float, float, float, Mapping[str, float], Sequence[float], Mapping[str, object]], float]


@dataclass(frozen=True)
class FamilySpec:
    """Everything the generator needs to know about one family: one registry entry per family.

    Attributes:
        name: YAML family name.
        extras: Declared family-specific knobs.
        threshold_from_s50: ``(s50, rise_width, rise, extras, fractions, block) -> threshold``.
        s50_from_threshold: ``(threshold, rise_width, rise, extras, fractions, block) -> s50``.
        build: ``(shape, extras, family_block) -> Curve``.
    """

    name: str
    extras: tuple[ExtraKnob, ...]
    threshold_from_s50: MomentConversion
    s50_from_threshold: MomentConversion
    build: Callable[[ShapeKnobs, Mapping[str, float], Mapping[str, object]], Curve]


def _rect_native(
    s50: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float]
) -> tuple[float, float]:
    """Native ``(a, b)`` of the rectified-logistic from ``s50`` (Eq. 4.1.6 inverted via ``get_threshold``)."""
    v = extras["inflection"]
    b = rectified_logistic_growth(rise_width, rise, v, fractions)
    return get_threshold(s50, b, 0.0, rise, v), b


def _rect_threshold_from_s50(
    s50: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float],
    block: Mapping[str, object],
) -> float:
    del block
    return _rect_native(s50, rise_width, rise, extras, fractions)[0]


def _rect_s50_from_threshold(
    threshold: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float],
    block: Mapping[str, object],
) -> float:
    del block
    v = extras["inflection"]
    b = rectified_logistic_growth(rise_width, rise, v, fractions)
    return get_inflection(threshold, b, 0.0, rise, v)


def _build_rect(shape: ShapeKnobs, extras: Mapping[str, float], block: Mapping[str, object]) -> Curve:
    a, b = _rect_native(shape.s50, shape.rise_width, shape.rise, extras, shape.rise_fractions)
    return RectifiedLogisticCurve(shape=shape, family="rectified_logistic", a=a, b=b, v=extras["inflection"],
                                  eps=float(block["eps"]))


def _l5_threshold_from_s50(
    s50: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float],
    block: Mapping[str, object],
) -> float:
    del rise, block
    v = extras["asymmetry"]
    b = logistic5_growth(rise_width, v, fractions)
    return logistic5_level(check_fractions(fractions)[0], s50, b, v)


def _l5_s50_from_threshold(
    threshold: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float],
    block: Mapping[str, object],
) -> float:
    del rise, block
    v = extras["asymmetry"]
    b = logistic5_growth(rise_width, v, fractions)
    # level(f) = a + c(f); a = threshold - c(low), with the level offset c obtained at a = 0
    return threshold - logistic5_level(check_fractions(fractions)[0], 0.0, b, v)


def _build_l5(shape: ShapeKnobs, extras: Mapping[str, float], block: Mapping[str, object]) -> Curve:
    del block
    v = extras["asymmetry"]
    b = logistic5_growth(shape.rise_width, v, shape.rise_fractions)
    return Logistic5Curve(shape=shape, family="logistic5", a=shape.s50, b=b, v=v)


def _warp_threshold_from_s50(
    s50: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float],
    block: Mapping[str, object],
) -> float:
    del rise
    return gp_warp_geometry(s50, rise_width, extras, fractions, block)[3]


def _warp_s50_from_threshold(
    threshold: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float],
    block: Mapping[str, object],
) -> float:
    """Exact: the warped half-maximal level is ``F(threshold)`` (:func:`_threshold_map`), and ``s50 = C^-1`` of it."""
    del rise
    require_finite(threshold=threshold, rise_width=rise_width)
    require_positive(rise_width=rise_width)
    warp = _warp_from(extras, block)
    return float(warp.inverse(_threshold_map(warp, rise_width, fractions)(threshold)))


def _build_gp_warp(shape: ShapeKnobs, extras: Mapping[str, float], block: Mapping[str, object]) -> Curve:
    warp, c0, beta, _ = gp_warp_geometry(shape.s50, shape.rise_width, extras, shape.rise_fractions, block)
    return GPWarpCurve(shape=shape, family="gp_warp", warp=warp, c0=c0, beta=beta,
                       warp_slope=warp.slope(shape.s50))


FAMILIES: dict[str, FamilySpec] = {
    "rectified_logistic": FamilySpec(
        name="rectified_logistic",
        extras=(ExtraKnob(name="inflection", cfg_key="inflection_over_rise", scale_by_rise=True),),
        threshold_from_s50=_rect_threshold_from_s50, s50_from_threshold=_rect_s50_from_threshold, build=_build_rect),
    "logistic5": FamilySpec(
        name="logistic5", extras=(ExtraKnob(name="asymmetry", cfg_key="asymmetry"),),
        threshold_from_s50=_l5_threshold_from_s50, s50_from_threshold=_l5_s50_from_threshold, build=_build_l5),
    "gp_warp": FamilySpec(
        name="gp_warp",
        extras=(ExtraKnob(name="gp_lengthscale", cfg_key="lengthscale"),
                ExtraKnob(name="warp_seed", cfg_key="warp_seed", integer=True)),
        threshold_from_s50=_warp_threshold_from_s50, s50_from_threshold=_warp_s50_from_threshold,
        build=_build_gp_warp),
}


def get_family(name: str) -> FamilySpec:
    """Look a family up in the registry.

    Args:
        name: YAML family name.

    Returns:
        Its :class:`FamilySpec`.

    Raises:
        ValueError: If the name is unknown.
    """
    if name in FAMILIES:
        return FAMILIES[name]
    raise ValueError(f"unknown family {name!r}; known: {sorted(FAMILIES)}")
