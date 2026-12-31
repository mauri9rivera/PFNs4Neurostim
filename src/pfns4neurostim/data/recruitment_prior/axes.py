"""Shape-side axis samplers of the synthetic recruitment-curve prior (plan Step 2; spec Axes 1-4 and 6).

Every sampler takes its axis's block of ``configs/generator/recruitment_prior_mvp.yaml`` (a plain dict) and an
``np.random.Generator`` (callers build it with ``seeding.rng_for``), draws the option from the block's ``weights`` (an
option of weight 1 switches the axis off) and returns a small record of **every value it sampled** (the epiplexity hooks
of the spec: each knob is stored with the task). Samplers return knob values only; no curve is evaluated.

:func:`sample_curve_params` composes them into a :class:`CurveParams`; :func:`build_curve` turns that into a
:class:`~pfns4neurostim.data.recruitment_prior.families.Curve`. Draw order: family, recruitment moment, steepness,
magnitude, outliers, then the family's extras (they may be relative to the rise drawn by the magnitude axis).

Axes 5 (noise), 7-9 (context, placement, query) are in the sibling modules ``noise`` and ``placement``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from pfns4neurostim.data.recruitment_prior.families import (
    Curve, ShapeKnobs, check_fractions, get_family,
)
from pfns4neurostim.data.recruitment_prior.noise import is_flat
from pfns4neurostim.data.recruitment_prior.sampling import (
    draw_integer, draw_log_uniform, draw_option, draw_uniform, require_finite,
)

__all__ = [
    "CurveParams", "MomentDraw", "MagnitudeDraw", "OutlierDraw",
    "sample_family", "sample_recruitment_moment", "sample_rise_width", "sample_magnitude", "sample_outliers",
    "sample_family_extras", "sample_curve_params", "sample_visible_curve", "build_curve",
]

#: Quantities a recruitment-moment option can draw (YAML key of the option block).
MOMENT_QUANTITIES: tuple[str, ...] = ("s50", "threshold")
#: The recruitment-moment case that is flat in range by design (floor-only noise; never resampled).
BEYOND_CASE: str = "beyond"


# ----------------------------------------------------------------------------------------------------------------------
# Records
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MomentDraw:
    """Axis 2 draw.

    Attributes:
        case: ``in_range`` | ``late`` | ``beyond`` | ``early`` (option name of the block).
        quantity: ``s50`` (half-maximal intensity) or ``threshold`` (the ``beyond`` case).
        value: The drawn value of ``quantity``.
    """

    case: str
    quantity: str
    value: float


@dataclass(frozen=True)
class MagnitudeDraw:
    """Axis 4 draw: ``mode``, offset ``g`` and rise ``h`` (response units; ``h = 1`` in the normalised mode)."""

    mode: str
    offset: float
    rise: float


@dataclass(frozen=True)
class OutlierDraw:
    """Axis 6 draw: ``mode`` and, for ``some``, the share of outlying trials and their scale in units of the rise."""

    mode: str
    share: float = 0.0
    scale_over_rise: float = 0.0


@dataclass(frozen=True)
class CurveParams:
    """Every shape-side knob of one curve (the manifest record of Axes 1-4 and 6).

    Attributes:
        family: Registry name (``rectified_logistic`` | ``logistic5`` | ``gp_warp``).
        moment_case: ``in_range`` | ``late`` | ``beyond`` | ``early``.
        s50: Half-maximal intensity (x units; [0, 1] is the tested range).
        threshold: Threshold per the family convention (library ``a`` for the rectified-logistic, the intensity of the
            ``rise_fractions[0]`` point otherwise).
        rise_width: Intensity distance between the ``rise_fractions`` of the rise.
        offset: Offset ``g`` (response units).
        rise: Rise ``h`` (1.0 in the normalised magnitude mode).
        magnitude_mode: ``normalised`` | ``raw``.
        outlier_mode: ``none`` | ``some``.
        extras: Family-specific values: ``inflection`` (rectified-logistic ``v``, response units), ``asymmetry``
            (logistic-5 ``v``), or ``gp_lengthscale`` and ``warp_seed`` (Gaussian-process warp; the seed of the warp's
            draw, so the curve is reproducible from its manifest row and the config).
        outlier_share: Share of outlying trials (0 when ``outlier_mode == 'none'``).
        outlier_scale_over_rise: Outlier scale in units of the rise (0 when ``none``).
    """

    family: str
    moment_case: str
    s50: float
    threshold: float
    rise_width: float
    offset: float
    rise: float
    magnitude_mode: str
    outlier_mode: str
    extras: dict[str, float] = field(default_factory=dict)
    outlier_share: float = 0.0
    outlier_scale_over_rise: float = 0.0

    def __post_init__(self) -> None:
        """Fail fast on non-finite or invalid knob values."""
        require_finite(
            s50=self.s50, threshold=self.threshold, rise_width=self.rise_width, offset=self.offset, rise=self.rise,
            outlier_share=self.outlier_share, outlier_scale_over_rise=self.outlier_scale_over_rise,
            **{f"extras[{k}]": v for k, v in self.extras.items()})
        if not self.rise_width > 0 or not self.rise > 0:
            raise ValueError(f"rise_width and rise must be > 0, got {self.rise_width!r}, {self.rise!r}")

    def knobs(self) -> dict[str, float | str]:
        """Flat dict of every knob (manifest row of plan Step 3); extras appear only for the family that has them."""
        row: dict[str, float | str] = {
            "family": self.family, "moment_case": self.moment_case, "s50": self.s50, "threshold": self.threshold,
            "rise_width": self.rise_width, "offset": self.offset, "rise": self.rise,
            "magnitude_mode": self.magnitude_mode, "outlier_mode": self.outlier_mode,
            "outlier_share": self.outlier_share, "outlier_scale_over_rise": self.outlier_scale_over_rise,
        }
        row.update(self.extras)
        return row


# ----------------------------------------------------------------------------------------------------------------------
# Axis samplers
# ----------------------------------------------------------------------------------------------------------------------
def sample_family(block: Mapping[str, Any], rng: np.random.Generator) -> str:
    """Axis 1: draw the shape family from ``block['weights']``.

    Args:
        block: The ``family`` block of the generator config.
        rng: Random generator.

    Returns:
        The family name.

    Raises:
        ValueError: If an unknown family is drawn.
    """
    name = draw_option(block["weights"], rng)
    get_family(name)  # raises ValueError for an unknown family
    return name


def sample_family_extras(
    family: str, block: Mapping[str, Any], rise: float, rng: np.random.Generator
) -> dict[str, float]:
    """Axis 1: draw the family-specific knobs declared by the family's registry entry.

    Args:
        family: Family name.
        block: The ``family`` block of the generator config.
        rise: Rise ``h`` (for knobs declared relative to the rise).
        rng: Random generator.

    Returns:
        Extras by name (e.g. ``{'inflection': v}``); an integer knob is stored as a float.
    """
    spec = get_family(family)
    out: dict[str, float] = {}
    for knob in spec.extras:
        bounds = block[family][knob.cfg_key]
        name = f"family.{family}.{knob.cfg_key}"
        if knob.integer:
            value = float(draw_integer(bounds, rng, name))
        else:
            value = (draw_log_uniform if knob.log_uniform else draw_uniform)(bounds, rng, name)
        out[knob.name] = value * rise if knob.scale_by_rise else value
    return out


def sample_recruitment_moment(
    block: Mapping[str, Any], rng: np.random.Generator, case: str | None = None
) -> MomentDraw:
    """Axis 2: draw the recruitment-moment case, then its quantity uniformly on the case's range.

    The option block holds exactly one quantity: ``s50`` or, for ``beyond``, ``threshold``.

    Args:
        block: The ``recruitment_moment`` block.
        rng: Random generator.
        case: Keep this case instead of drawing one (used when a curve is resampled within its case).

    Returns:
        The draw.
    """
    if case is None:
        case = draw_option(block["weights"], rng)
    option = block[case]
    quantities = [q for q in option if q in MOMENT_QUANTITIES]
    if len(quantities) != 1:
        raise ValueError(f"recruitment_moment.{case} must declare exactly one of {MOMENT_QUANTITIES}, got {dict(option)!r}")
    quantity = quantities[0]
    return MomentDraw(case, quantity, draw_uniform(option[quantity], rng, f"recruitment_moment.{case}.{quantity}"))


def sample_rise_width(block: Mapping[str, Any], rng: np.random.Generator) -> float:
    """Axis 3: draw the rise width log-uniformly on ``block['rise_width']`` (intensity units).

    Args:
        block: The ``steepness`` block.
        rng: Random generator.

    Returns:
        The rise width.
    """
    return draw_log_uniform(block["rise_width"], rng, "steepness.rise_width")


def sample_magnitude(block: Mapping[str, Any], rng: np.random.Generator) -> MagnitudeDraw:
    """Axis 4: draw the magnitude mode, offset ``g`` and rise ``h``.

    ``normalised``: ``g`` uniform (fraction of the rise), ``h = block['normalised']['rise']``. ``raw``: peak ``h``
    log-uniform, ``g`` = uniform fraction of it.

    Args:
        block: The ``magnitude`` block.
        rng: Random generator.

    Returns:
        The draw.
    """
    mode = draw_option(block["weights"], rng)
    option = block[mode]
    if mode == "normalised":
        rise = float(option["rise"])
        return MagnitudeDraw(mode, draw_uniform(option["offset"], rng, "magnitude.normalised.offset") * rise, rise)
    if mode == "raw":
        rise = draw_log_uniform(option["peak"], rng, "magnitude.raw.peak")
        return MagnitudeDraw(mode, draw_uniform(option["offset_fraction"], rng, "magnitude.raw.offset_fraction") * rise,
                             rise)
    raise ValueError(f"unknown magnitude mode {mode!r}")


def sample_outliers(block: Mapping[str, Any], rng: np.random.Generator) -> OutlierDraw:
    """Axis 6: draw the outlier mode and, for ``some``, the outlier share and scale.

    Args:
        block: The ``outliers`` block.
        rng: Random generator.

    Returns:
        The draw (share and scale are 0 for ``none``).
    """
    mode = draw_option(block["weights"], rng)
    if mode == "none":
        return OutlierDraw(mode)
    if mode == "some":
        option = block[mode]
        return OutlierDraw(mode, draw_uniform(option["share"], rng, "outliers.some.share"),
                           draw_uniform(option["scale_over_rise"], rng, "outliers.some.scale_over_rise"))
    raise ValueError(f"unknown outlier mode {mode!r}")


# ----------------------------------------------------------------------------------------------------------------------
# Composition
# ----------------------------------------------------------------------------------------------------------------------
def sample_curve_params(
    cfg: Mapping[str, Any], rng: np.random.Generator, family: str | None = None, moment_case: str | None = None
) -> CurveParams:
    """Sample every shape-side knob of one curve (Axes 1-4 and 6).

    A ``beyond`` draw gives a threshold; it is converted to the half-maximal intensity through the family's closed
    form, so every curve carries both.

    Args:
        cfg: The loaded generator config (``configs/generator/recruitment_prior_mvp.yaml``).
        rng: Random generator, e.g. ``seeding.rng_for(generator_id, split, task_index, base_seed=seed)``.
        family: Keep this family instead of drawing one (resampling within a family and case).
        moment_case: Keep this recruitment-moment case instead of drawing one.

    Returns:
        The knob record.
    """
    family = sample_family(cfg["family"], rng) if family is None else family
    moment = sample_recruitment_moment(cfg["recruitment_moment"], rng, moment_case)
    rise_width = sample_rise_width(cfg["steepness"], rng)
    magnitude = sample_magnitude(cfg["magnitude"], rng)
    outliers = sample_outliers(cfg["outliers"], rng)
    extras = sample_family_extras(family, cfg["family"], magnitude.rise, rng)
    fractions = check_fractions(cfg["steepness"]["rise_fractions"])
    spec = get_family(family)
    block = cfg["family"][family]
    if moment.quantity == "s50":
        s50 = moment.value
        threshold = spec.threshold_from_s50(s50, rise_width, magnitude.rise, extras, fractions, block)
    else:
        threshold = moment.value
        s50 = spec.s50_from_threshold(threshold, rise_width, magnitude.rise, extras, fractions, block)
    return CurveParams(
        family=family, moment_case=moment.case, s50=s50, threshold=threshold, rise_width=rise_width,
        offset=magnitude.offset, rise=magnitude.rise, magnitude_mode=magnitude.mode, outlier_mode=outliers.mode,
        extras=extras, outlier_share=outliers.share, outlier_scale_over_rise=outliers.scale_over_rise)


def sample_visible_curve(cfg: Mapping[str, Any], rng: np.random.Generator) -> tuple[CurveParams, Curve, int]:
    """Sample a curve whose mean is not flat on [0, 1], resampling within its family and recruitment-moment case.

    A ``late`` curve can have its threshold above 1 and an ``early`` curve can sit on its plateau, so its mean is flat
    on the tested range and no signal-to-noise target exists (:func:`.noise.is_flat`). Such a curve is redrawn, keeping
    its family and case so the declared family and case weights hold exactly; only the within-case draws (moment value,
    rise width, magnitude, outliers, family extras) shift toward a visible rise (user, 2026-12-07). ``beyond`` curves
    are flat by design and take the floor-only noise branch, so they are never resampled. With the declared config
    about 3.7 % of curves are redrawn, mostly rectified-logistic ``late`` curves.

    The flatness test uses the store grid (``store.mean_grid_points`` equispaced points on [0, 1]) and
    ``noise.rise_eps``, the same criterion :func:`.noise.solve_noise` enforces.

    Args:
        cfg: The loaded generator config.
        rng: Random generator.

    Returns:
        ``(params, curve, n_resampled)``; ``n_resampled`` is recorded with the task (manifest knob).
    """
    grid = np.linspace(0.0, 1.0, int(cfg["store"]["mean_grid_points"]))  # [n_grid]
    rise_eps = float(cfg["noise"]["rise_eps"])
    params = sample_curve_params(cfg, rng)
    n_resampled = 0
    while True:
        curve = build_curve(params, cfg, rng)
        if params.moment_case == BEYOND_CASE or not is_flat(curve(grid), rise_eps):
            return params, curve, n_resampled
        n_resampled += 1
        params = sample_curve_params(cfg, rng, family=params.family, moment_case=params.moment_case)


def build_curve(params: CurveParams, cfg: Mapping[str, Any], rng: np.random.Generator | None = None) -> Curve:
    """Build the noise-free curve ``mu(x)`` of sampled knobs.

    Args:
        params: Output of :func:`sample_curve_params`.
        cfg: The loaded generator config (family block and ``steepness.rise_fractions``).
        rng: Unused; kept so a family that draws at build time can. No family does: the Gaussian-process warp draws
            its seed (``warp_seed``) with the other extras in :func:`sample_curve_params`, so its threshold is known
            before the curve is built and the curve is a pure function of its knobs.

    Returns:
        A callable :class:`Curve` (``curve(x) -> mu``, ``.s50``, ``.threshold``, ``.native_params()``).
    """
    del rng
    spec = get_family(params.family)
    shape = ShapeKnobs(
        s50=params.s50, rise_width=params.rise_width, offset=params.offset, rise=params.rise,
        rise_fractions=check_fractions(cfg["steepness"]["rise_fractions"]))
    return spec.build(shape, params.extras, cfg["family"][params.family])
