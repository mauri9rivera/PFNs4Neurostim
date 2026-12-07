"""Recruitment-curve families of the synthetic prior (plan Step 2; spec Axis 1).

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

Adding a family is one entry in :data:`FAMILIES` (a :class:`FamilySpec`); the sampler in :mod:`.axes` reads the
declared :class:`ExtraKnob` list, so it needs no change. The Gaussian-process warp family of the spec is **deferred to
a later generator version** (user, 2026-12-07) and registered in :data:`DEFERRED_FAMILIES`.
"""
from __future__ import annotations

import abc
import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.special import expit

from pfns4neurostim.data.recruitment_prior.sampling import require_finite, require_positive

__all__ = [
    "check_fractions",
    "smooth_max", "threshold_inflection_delta", "get_threshold", "get_inflection",
    "rectified_logistic", "logistic5", "logistic4",
    "rectified_logistic_growth", "rectified_logistic_level", "logistic5_growth", "logistic5_level",
    "Curve", "RectifiedLogisticCurve", "Logistic5Curve", "ExtraKnob", "ShapeKnobs", "FamilySpec",
    "FAMILIES", "DEFERRED_FAMILIES", "get_family",
]

#: Families named in the declared config but not implemented in this generator version.
DEFERRED_FAMILIES: dict[str, str] = {
    "gp_warp": "the monotone Gaussian-process warp family is deferred to a later generator version (user, "
               "2026-12-07), added to test whether it adds value; keep its weight at 0 in the family axis",
}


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


# ----------------------------------------------------------------------------------------------------------------------
# Family registry
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExtraKnob:
    """A family-specific sampled knob, declared so the Axis-1 sampler is generic.

    Attributes:
        name: Key in ``CurveParams.extras`` (``inflection``, ``asymmetry``).
        cfg_key: Key of the range in the family's YAML block (``[low, high]``).
        log_uniform: Draw log-uniformly (else uniformly).
        scale_by_rise: The YAML range is relative to the rise ``h``; the stored value is ``range value * h``.
    """

    name: str
    cfg_key: str
    log_uniform: bool = True
    scale_by_rise: bool = False


@dataclass(frozen=True)
class FamilySpec:
    """Everything the generator needs to know about one family: one registry entry per family.

    Attributes:
        name: YAML family name.
        extras: Declared family-specific knobs.
        threshold_from_s50: ``(s50, rise_width, rise, extras, fractions) -> threshold``.
        s50_from_threshold: ``(threshold, rise_width, rise, extras, fractions) -> s50``.
        build: ``(shape, extras, family_block) -> Curve``.
    """

    name: str
    extras: tuple[ExtraKnob, ...]
    threshold_from_s50: Callable[[float, float, float, Mapping[str, float], Sequence[float]], float]
    s50_from_threshold: Callable[[float, float, float, Mapping[str, float], Sequence[float]], float]
    build: Callable[[ShapeKnobs, Mapping[str, float], Mapping[str, object]], Curve]


def _rect_native(
    s50: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float]
) -> tuple[float, float]:
    """Native ``(a, b)`` of the rectified-logistic from ``s50`` (Eq. 4.1.6 inverted via ``get_threshold``)."""
    v = extras["inflection"]
    b = rectified_logistic_growth(rise_width, rise, v, fractions)
    return get_threshold(s50, b, 0.0, rise, v), b


def _rect_threshold_from_s50(
    s50: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float]
) -> float:
    return _rect_native(s50, rise_width, rise, extras, fractions)[0]


def _rect_s50_from_threshold(
    threshold: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float]
) -> float:
    v = extras["inflection"]
    b = rectified_logistic_growth(rise_width, rise, v, fractions)
    return get_inflection(threshold, b, 0.0, rise, v)


def _build_rect(shape: ShapeKnobs, extras: Mapping[str, float], block: Mapping[str, object]) -> Curve:
    a, b = _rect_native(shape.s50, shape.rise_width, shape.rise, extras, shape.rise_fractions)
    return RectifiedLogisticCurve(shape=shape, family="rectified_logistic", a=a, b=b, v=extras["inflection"],
                                  eps=float(block["eps"]))


def _l5_threshold_from_s50(
    s50: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float]
) -> float:
    del rise
    v = extras["asymmetry"]
    b = logistic5_growth(rise_width, v, fractions)
    return logistic5_level(check_fractions(fractions)[0], s50, b, v)


def _l5_s50_from_threshold(
    threshold: float, rise_width: float, rise: float, extras: Mapping[str, float], fractions: Sequence[float]
) -> float:
    del rise
    v = extras["asymmetry"]
    b = logistic5_growth(rise_width, v, fractions)
    # level(f) = a + c(f); a = threshold - c(low), with the level offset c obtained at a = 0
    return threshold - logistic5_level(check_fractions(fractions)[0], 0.0, b, v)


def _build_l5(shape: ShapeKnobs, extras: Mapping[str, float], block: Mapping[str, object]) -> Curve:
    del block
    v = extras["asymmetry"]
    b = logistic5_growth(shape.rise_width, v, shape.rise_fractions)
    return Logistic5Curve(shape=shape, family="logistic5", a=shape.s50, b=b, v=v)


FAMILIES: dict[str, FamilySpec] = {
    "rectified_logistic": FamilySpec(
        name="rectified_logistic",
        extras=(ExtraKnob(name="inflection", cfg_key="inflection_over_rise", scale_by_rise=True),),
        threshold_from_s50=_rect_threshold_from_s50, s50_from_threshold=_rect_s50_from_threshold, build=_build_rect),
    "logistic5": FamilySpec(
        name="logistic5", extras=(ExtraKnob(name="asymmetry", cfg_key="asymmetry"),),
        threshold_from_s50=_l5_threshold_from_s50, s50_from_threshold=_l5_s50_from_threshold, build=_build_l5),
}


def get_family(name: str) -> FamilySpec:
    """Look a family up in the registry.

    Args:
        name: YAML family name.

    Returns:
        Its :class:`FamilySpec`.

    Raises:
        NotImplementedError: If the family is declared but deferred to a later generator version.
        ValueError: If the name is unknown.
    """
    if name in FAMILIES:
        return FAMILIES[name]
    if name in DEFERRED_FAMILIES:
        raise NotImplementedError(f"family {name!r}: {DEFERRED_FAMILIES[name]}")
    raise ValueError(f"unknown family {name!r}; known: {sorted(FAMILIES)}")
