"""Axis 5 of the recruitment-curve prior: Gamma noise on the rise plus an additive positive floor.

Spec: ``.research_assistant/docs/technical-notes/generator_spec.md`` (Axis 5). Declared ranges:
``configs/generator/recruitment_prior_mvp.yaml`` (``noise`` block).

Model. For a noise-free mean ``mu`` (shape ``[n]``) and an offset ``g`` (the baseline of the curve), one trial is::

    y = g + r + e

* ``r`` is the hbMEP Gamma part, applied to the rise ``d = mu - g`` above the offset (the hbMEP likelihood
  ``beta = 1/c1 + 1/(c2 mu)``, ``alpha = beta mu``, shape-rate, applied to ``d`` instead of ``mu`` so that an offset of
  zero does not make ``beta`` diverge). ``r ~ Gamma(alpha = beta d, rate = beta)`` with ``beta = 1/c1 + 1/(c2 d)``, so
  ``E[r] = d`` and ``Var[r] = d / beta = c1 c2 d^2 / (c1 + c2 d)``. Where ``d < rise_eps`` the draw is skipped and
  ``r = 0`` (``beta`` diverges as ``d -> 0``); the omitted mean is below ``rise_eps``.
* ``e`` is the additive floor: a Gamma variable with mean ``m0`` and coefficient of variation ``floor_cv`` (standard
  deviation ``floor_cv * m0``), so it is positive and sub-threshold trials are not noise-free.

**Expected-response convention (pinned).** ``E[y] = mu + m0`` (the floor has mean ``m0 > 0``, not zero). The noise-free
mean that Step 3 stores is therefore :func:`expected_response` ``= mu + m0``, so the stored mean is unbiased against
the trials; the signal-to-noise ratio is unaffected because a constant shift does not change ``Var_grid``.

**Signal-to-noise target.** The package definition is ``SNR_dB = 10 log10(Var_s[y_gt] / mean_s Var_r[y])``
(:mod:`pfns4neurostim.data.snr`), with ``y_gt`` the expected response and the variances over the sites of the supplied
mean grid (equal weights, population variance). The total noise power is ``N = Var_grid(mu) / 10^(snr_db / 10)``; the
floor carries ``floor_share * N`` and the Gamma part ``(1 - floor_share) * N`` averaged over the grid. Parameterising
``c1 = k * rho``, ``c2 = k`` with ``rho = c1_over_c2`` gives ``Var[r] = k * rho d^2 / (d + rho)``, linear in ``k``, so
the scale ``k`` is solved in closed form (the same device as the closed-form dB solve of
:class:`pfns4neurostim.data.stress.K2ChannelNoiseKnob`), and the target is met exactly in expectation.

**Beyond-range curves** (``moment_case == 'beyond'``): the mean is flat, the SNR is undefined, the Gamma part is off
(the rise passes through deterministically) and the floor SD is drawn log-uniformly from ``beyond_floor_sd`` (rise
units). Their knob and parameter records simply omit the SNR-related keys (``None`` in the dataclass, absent in
:meth:`NoiseParams.record`); NaN is never emitted.

**Noise-free curves** (optional key ``noise_free_share``, added 2026-12-15): that share of the curves with a rise has no
noise at all, ``y = mu`` exactly (Gamma part off, floor mean 0), so their SNR is infinite and the SNR keys are absent; the
record carries ``noise_free = 1``. Beyond-range curves are never noise-free: a flat noise-free task is a constant. A config
without the key draws nothing extra, so the tasks and the id of the earlier generators are unchanged.

**Own baseline noise** (``floor_sd_over_rise``, added 2026-12-27; replaces ``floor_share``, exactly one of the two is
declared). The floor SD is drawn log-uniformly in units of the rise, independently of the noise on the rise, and
``snr_db`` then describes the Gamma part alone (it carries all of ``N``). The SNR of the whole curve is therefore at most
the drawn one; ``snr_db_achieved`` records it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from pfns4neurostim.data.recruitment_prior.sampling import draw_log_uniform, draw_uniform

__all__ = [
    "MOMENT_CASES",
    "NoiseParams",
    "sample_noise_knobs",
    "solve_noise",
    "draw_responses",
    "noise_variance",
    "gamma_variance",
    "floor_variance",
    "expected_response",
    "is_flat",
    "analytic_snr_db",
]

#: Recruitment-moment cases that the sampler accepts (Axis 2); only ``'beyond'`` switches the Gamma part off.
MOMENT_CASES: tuple[str, ...] = ("in_range", "late", "beyond", "early")
_BEYOND_CASE = "beyond"
#: Config key and knob of a floor SD drawn on its own scale (instead of ``floor_share``).
FLOOR_SD_KEY = "floor_sd_over_rise"
#: Decibel conversion constant of the SNR definition (power ratio), not a tunable.
_DB_PER_DECADE = 10.0


@dataclass(frozen=True)
class NoiseParams:
    """Solved noise parameters of one curve.

    Attributes:
        c1: hbMEP Gamma parameter ``c1``; ``None`` when the Gamma part is off (beyond-range curves).
        c2: hbMEP Gamma parameter ``c2``; ``None`` when the Gamma part is off.
        floor_mean: Mean ``m0`` of the additive floor ``e`` (same units as the response).
        floor_cv: Coefficient of variation of the floor, so ``floor_sd = floor_cv * floor_mean``.
        rise_eps: Rises below this value get ``r = 0``.
        snr_db: Target SNR in dB drawn for this curve; ``None`` for beyond-range curves.
        floor_share: Share of the noise variance carried by the floor; ``None`` for beyond-range curves.
        c1_over_c2: Ratio ``c1 / c2`` drawn for this curve; ``None`` for beyond-range curves.
        beyond_floor_sd: Floor SD drawn for a beyond-range curve; ``None`` otherwise.
        floor_sd_over_rise: Floor SD drawn on its own scale, in units of the rise; ``None`` when ``floor_share`` is used.
        noise_free: Whether the curve has no noise (then ``floor_mean`` is 0 and the Gamma part is off).
    """

    c1: Optional[float]
    c2: Optional[float]
    floor_mean: float
    floor_cv: float
    rise_eps: float
    snr_db: Optional[float] = None
    floor_share: Optional[float] = None
    c1_over_c2: Optional[float] = None
    beyond_floor_sd: Optional[float] = None
    noise_free: bool = False
    floor_sd_over_rise: Optional[float] = None

    @property
    def gamma_on(self) -> bool:
        """Whether the Gamma part of the noise is active."""
        return self.c1 is not None and self.c2 is not None

    @property
    def floor_sd(self) -> float:
        """Standard deviation of the additive floor (the manifest's ``sigma_floor``)."""
        return self.floor_cv * self.floor_mean

    def record(self) -> dict[str, float]:
        """Every sampled or solved value that exists for this curve, keyed by manifest column.

        Returns:
            Dict with ``sigma_floor``, ``floor_mean``, ``floor_cv`` always, plus ``snr_db_target``, ``floor_share``
            (or ``floor_sd_over_rise``), ``c1_over_c2``, ``c1``, ``c2`` for curves with a Gamma part, or ``beyond_floor_sd`` for beyond-range
            curves, or ``noise_free`` (1.0) for noise-free curves. Keys that do not exist are absent (never NaN).
        """
        out: dict[str, float] = {"sigma_floor": self.floor_sd, "floor_mean": self.floor_mean,
                                 "floor_cv": self.floor_cv}
        optional = {"snr_db_target": self.snr_db, "floor_share": self.floor_share, "c1_over_c2": self.c1_over_c2,
                    "c1": self.c1, "c2": self.c2, "beyond_floor_sd": self.beyond_floor_sd,
                    "floor_sd_over_rise": self.floor_sd_over_rise}
        out.update({key: float(value) for key, value in optional.items() if value is not None})
        if self.noise_free:
            out["noise_free"] = 1.0
        return out


def _require_finite(name: str, values: Any) -> np.ndarray:
    """Return ``values`` as float64 and raise on NaN/Inf (CLAUDE.md: fail fast)."""
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"noise: {name} contains {int((~np.isfinite(arr)).sum())} non-finite value(s).")
    return arr


def _rise(mu: np.ndarray, offset: float, rise_eps: float) -> np.ndarray:
    """Rise above the offset, ``d = mu - offset`` ([n]); rounding-level negatives are clipped to 0.

    Raises:
        ValueError: If ``mu`` or ``offset`` is non-finite, or the mean lies below the offset by more than
            ``rise_eps`` (a curve cannot dip under its own baseline).
    """
    mu_arr = _require_finite("mu", mu)                      # [n]
    if mu_arr.ndim != 1:
        raise ValueError(f"noise: mu must be 1-D, got shape {mu_arr.shape}.")
    g = float(_require_finite("offset", offset))
    d = mu_arr - g                                          # [n]
    if (d < -rise_eps).any():
        raise ValueError(f"noise: mu falls below the offset by {float(-d.min()):.3g} (> rise_eps = {rise_eps}).")
    return np.maximum(d, 0.0)


def sample_noise_knobs(noise_cfg: dict[str, Any], moment_case: str, rng: np.random.Generator) -> dict[str, float]:
    """Draw the per-curve noise knobs of Axis 5.

    Draw order is fixed (the noise-free coin when ``noise_free_share`` is declared, then ``snr_db``, ``floor_share`` or
    ``floor_sd_over_rise``, ``c1_over_c2``) so a seed reproduces them.

    Args:
        noise_cfg: The ``noise`` block of the generator config.
        moment_case: One of :data:`MOMENT_CASES`.
        rng: Random generator.

    Returns:
        ``{'beyond_floor_sd'}`` for ``'beyond'`` curves (SNR undefined), otherwise ``{'snr_db', 'floor_share',
        'c1_over_c2'}`` with the SNR uniform in dB, the floor share uniform and the ratio log-uniform (or
        ``'floor_sd_over_rise'``, log-uniform, in place of ``'floor_share'``), or
        ``{'noise_free'}`` with probability ``noise_free_share``.

    Raises:
        ValueError: If ``moment_case`` is not a known case, a declared range is invalid, or the config declares both or
            neither of ``floor_share`` and ``floor_sd_over_rise``.
    """
    if ("floor_share" in noise_cfg) == (FLOOR_SD_KEY in noise_cfg):
        raise ValueError(f"noise: declare exactly one of 'floor_share' and {FLOOR_SD_KEY!r}, got {sorted(noise_cfg)}.")
    if moment_case not in MOMENT_CASES:
        raise ValueError(f"noise: unknown moment_case {moment_case!r}; expected one of {MOMENT_CASES}.")
    if moment_case == _BEYOND_CASE:
        return {"beyond_floor_sd": draw_log_uniform(noise_cfg["beyond_floor_sd"], rng, "noise.beyond_floor_sd")}
    if "noise_free_share" in noise_cfg:
        free_share = float(noise_cfg["noise_free_share"])
        if not 0.0 <= free_share <= 1.0:
            raise ValueError(f"noise: noise_free_share must be in [0, 1], got {free_share}.")
        if float(rng.random()) < free_share:
            return {"noise_free": 1.0}
    snr_lo, snr_hi = (float(v) for v in noise_cfg["snr_db"])
    if not snr_lo <= snr_hi:                                          # a degenerate range fixes the axis
        raise ValueError(f"noise: invalid snr_db {noise_cfg['snr_db']}.")
    if FLOOR_SD_KEY not in noise_cfg:
        share_lo, share_hi = (float(v) for v in noise_cfg["floor_share"])
        if not 0.0 < share_lo <= share_hi < 1.0:
            raise ValueError(f"noise: invalid floor_share {noise_cfg['floor_share']}.")
    snr_db = draw_uniform(noise_cfg["snr_db"], rng, "noise.snr_db")
    if FLOOR_SD_KEY in noise_cfg:
        floor = {FLOOR_SD_KEY: draw_log_uniform(noise_cfg[FLOOR_SD_KEY], rng, f"noise.{FLOOR_SD_KEY}")}
    else:
        floor = {"floor_share": draw_uniform(noise_cfg["floor_share"], rng, "noise.floor_share")}
    c1_over_c2 = draw_log_uniform(noise_cfg["c1_over_c2"], rng, "noise.c1_over_c2")
    return {"snr_db": snr_db, **floor, "c1_over_c2": c1_over_c2}


def solve_noise(mu_grid: np.ndarray, offset: float, knobs: dict[str, float], noise_cfg: dict[str, Any],
                rise: Optional[float] = None) -> NoiseParams:
    """Solve ``(c1, c2, m0)`` for the drawn knobs (closed form, no root-finder).

    Args:
        mu_grid: Noise-free mean on the signal grid, shape [n_grid]; the SNR variance is taken over it.
        offset: Baseline ``g`` of the curve.
        knobs: Output of :func:`sample_noise_knobs`. The presence of ``'beyond_floor_sd'`` selects the beyond-range
            branch and ``'noise_free'`` the noiseless one; otherwise ``snr_db``, ``c1_over_c2`` and one of
            ``floor_share`` / ``floor_sd_over_rise`` are required.
        noise_cfg: The ``noise`` block (uses ``floor_cv`` and ``rise_eps``).
        rise: Full rise ``h`` of the curve (not its visible part), required with ``floor_sd_over_rise``.

    Returns:
        The solved :class:`NoiseParams`.

    Raises:
        ValueError: On non-finite inputs, inconsistent knobs, a flat grid with an SNR target, or a grid with no rise
            above ``rise_eps`` where the Gamma part must carry variance.
        RuntimeError: If a solved scale is non-positive or non-finite.
    """
    floor_cv = float(noise_cfg["floor_cv"])
    rise_eps = float(noise_cfg["rise_eps"])
    if not (floor_cv > 0.0 and rise_eps > 0.0 and math.isfinite(floor_cv) and math.isfinite(rise_eps)):
        raise ValueError(f"noise: floor_cv and rise_eps must be positive, got {floor_cv}, {rise_eps}.")
    d = _rise(mu_grid, offset, rise_eps)                    # [n_grid]

    if "beyond_floor_sd" in knobs:
        extra = set(knobs) - {"beyond_floor_sd"}
        if extra:
            raise ValueError(f"noise: beyond-range knobs carry no SNR keys, got extra {sorted(extra)}.")
        sd = float(_require_finite("beyond_floor_sd", knobs["beyond_floor_sd"]))
        if sd <= 0.0:
            raise RuntimeError(f"noise: non-positive beyond floor SD {sd}.")
        return NoiseParams(c1=None, c2=None, floor_mean=sd / floor_cv, floor_cv=floor_cv, rise_eps=rise_eps,
                           beyond_floor_sd=sd)

    if "noise_free" in knobs:
        extra = set(knobs) - {"noise_free"}
        if extra:
            raise ValueError(f"noise: noise-free knobs carry no other keys, got extra {sorted(extra)}.")
        return NoiseParams(c1=None, c2=None, floor_mean=0.0, floor_cv=floor_cv, rise_eps=rise_eps, noise_free=True)

    own_floor = FLOOR_SD_KEY in knobs
    missing = {"snr_db", FLOOR_SD_KEY if own_floor else "floor_share", "c1_over_c2"} - set(knobs)
    if missing or (own_floor and "floor_share" in knobs):
        raise ValueError(f"noise: knobs lack {sorted(missing)} or set the floor twice, got {sorted(knobs)}.")
    snr_db = float(_require_finite("snr_db", knobs["snr_db"]))
    share = 0.0 if own_floor else float(_require_finite("floor_share", knobs["floor_share"]))
    if own_floor and (rise is None or not (math.isfinite(rise) and rise > 0.0 and knobs[FLOOR_SD_KEY] > 0.0)):
        raise ValueError(f"noise: {FLOOR_SD_KEY} needs a positive rise and value, got {rise}, {knobs[FLOOR_SD_KEY]}.")
    rho = float(_require_finite("c1_over_c2", knobs["c1_over_c2"]))
    if not ((own_floor or 0.0 < share < 1.0) and rho > 0.0):
        raise ValueError(f"noise: need 0 < floor_share < 1 and c1_over_c2 > 0, got {share}, {rho}.")

    mu_arr = np.asarray(mu_grid, dtype=np.float64)                      # [n_grid]
    if is_flat(mu_arr, rise_eps):
        raise ValueError("noise: the mean grid is flat, so an SNR target is undefined (beyond-range curves take the "
                         "floor-only branch; other curves are resampled by axes.sample_visible_curve).")
    signal_var = float(np.var(mu_arr))                                  # population variance over the grid
    total_noise = signal_var / 10.0 ** (snr_db / _DB_PER_DECADE)        # N
    # floor variance (floor_cv m0)^2 = share N, or its own SD; then the Gamma part carries all of N (share = 0)
    floor_mean = (float(knobs[FLOOR_SD_KEY]) * float(rise) if own_floor else math.sqrt(share * total_noise)) / floor_cv

    on_rise = d >= rise_eps                                             # [n_grid]
    unit_var = np.where(on_rise, rho * d ** 2 / (d + rho), 0.0)         # Var[r] per unit k, [n_grid]
    unit_mean = float(np.mean(unit_var))
    if unit_mean <= 0.0:
        raise ValueError(f"noise: no rise above rise_eps = {rise_eps} on the grid, so the Gamma part cannot carry "
                         "its share of the noise variance.")
    k = (1.0 - share) * total_noise / unit_mean
    c1, c2 = k * rho, k
    for name, value in (("c1", c1), ("c2", c2), ("floor_mean", floor_mean)):
        if not (math.isfinite(value) and value > 0.0):
            raise RuntimeError(f"noise: solved {name} = {value} is not a positive finite scale "
                               f"(knobs={knobs}).")
    return NoiseParams(c1=c1, c2=c2, floor_mean=floor_mean, floor_cv=floor_cv, rise_eps=rise_eps, snr_db=snr_db,
                       floor_share=None if own_floor else share, c1_over_c2=rho,
                       floor_sd_over_rise=float(knobs[FLOOR_SD_KEY]) if own_floor else None)


def is_flat(mu_grid: np.ndarray, rise_eps: float) -> bool:
    """Whether a mean grid is flat, so that no signal-to-noise target can be solved on it.

    The single flatness criterion of the generator: :func:`solve_noise` refuses such a grid, and
    :func:`pfns4neurostim.data.recruitment_prior.axes.sample_visible_curve` resamples a non-``beyond`` curve whose
    mean is flat on the store grid (user, 2026-12-07).

    Args:
        mu_grid: Noise-free mean on the grid, shape [n_grid].
        rise_eps: Peak-to-peak range at or below which the grid counts as flat (``noise.rise_eps``).

    Returns:
        ``ptp(mu_grid) <= rise_eps``.
    """
    return float(np.ptp(_require_finite("mu_grid", mu_grid))) <= float(rise_eps)


def expected_response(mu: np.ndarray, params: NoiseParams) -> np.ndarray:
    """Expected trial response ``E[y] = mu + m0`` (the stored noise-free mean; see the module docstring).

    Args:
        mu: Noise-free curve mean, shape [n].
        params: Solved noise parameters.

    Returns:
        ``mu + floor_mean``, shape [n].
    """
    return _require_finite("mu", mu) + params.floor_mean            # [n]


def gamma_variance(mu: np.ndarray, offset: float, params: NoiseParams) -> np.ndarray:
    """Variance of the Gamma part ``r`` at each ``mu`` (0 where the part is off or the rise is below ``rise_eps``).

    Args:
        mu: Noise-free curve mean, shape [n].
        offset: Baseline ``g``.
        params: Solved noise parameters.

    Returns:
        ``c1 c2 d^2 / (c1 + c2 d)`` on the rise, shape [n].
    """
    d = _rise(mu, offset, params.rise_eps)                          # [n]
    if not params.gamma_on:
        return np.zeros_like(d)
    c1, c2 = float(params.c1), float(params.c2)                     # type: ignore[arg-type]
    on_rise = d >= params.rise_eps                                  # [n]
    return np.where(on_rise, c1 * c2 * d ** 2 / (c1 + c2 * np.where(on_rise, d, 1.0)), 0.0)  # [n]


def floor_variance(params: NoiseParams) -> float:
    """Variance of the additive floor, ``(floor_cv * floor_mean)^2``."""
    return float(params.floor_sd ** 2)


def noise_variance(mu: np.ndarray, offset: float, params: NoiseParams) -> np.ndarray:
    """Total trial variance ``Var[y]`` at each ``mu`` (Gamma part plus floor), shape [n]."""
    return gamma_variance(mu, offset, params) + floor_variance(params)  # [n]


def analytic_snr_db(mu_grid: np.ndarray, offset: float, params: NoiseParams) -> float:
    """SNR in dB implied by ``params`` on the grid, in closed form (no sampling).

    Same definition as :func:`pfns4neurostim.data.snr.achieved_snr_db`: ``Var_grid(y_gt)`` over the mean within-site
    variance, with ``y_gt = expected_response``.

    Args:
        mu_grid: Noise-free mean on the signal grid, shape [n_grid].
        offset: Baseline ``g``.
        params: Solved noise parameters.

    Returns:
        ``10 log10(Var_grid(mu) / mean_grid(noise_variance))``.

    Raises:
        ValueError: If the grid is flat (SNR undefined, e.g. a beyond-range curve) or the curve is noise-free (infinite).
    """
    if params.noise_free:
        raise ValueError("noise: the SNR of a noise-free curve is infinite.")
    shifted = expected_response(mu_grid, params)                    # [n_grid]
    if float(np.ptp(shifted)) <= params.rise_eps:
        raise ValueError("noise: the SNR of a flat mean is undefined.")
    signal = float(np.var(shifted))
    noise = float(np.mean(noise_variance(mu_grid, offset, params)))
    return _DB_PER_DECADE * math.log10(signal / noise)


def draw_responses(mu: np.ndarray, offset: float, params: NoiseParams, rng: np.random.Generator) -> np.ndarray:
    """Draw one noisy trial per entry of ``mu``: ``y = g + r + e``.

    Where the Gamma part is on, ``r ~ Gamma(shape = beta d, rate = beta)`` with ``beta = 1/c1 + 1/(c2 d)`` on sites
    with ``d >= rise_eps`` and ``r = 0`` elsewhere. Where it is off (beyond-range curves) ``r = d`` deterministically,
    so ``E[y] = mu + m0`` holds in every case. The Gamma draws come first, then the floor, so a seed reproduces both. A
    noise-free curve returns ``mu`` itself and draws nothing.

    Args:
        mu: Noise-free curve mean at the trial intensities, shape [n].
        offset: Baseline ``g``.
        params: Solved noise parameters.
        rng: Random generator.

    Returns:
        Positive, finite responses, shape [n].

    Raises:
        ValueError: On non-finite inputs or a non-positive floor mean / CV.
        RuntimeError: If a drawn response is non-positive or non-finite.
    """
    d = _rise(mu, offset, params.rise_eps)                          # [n]
    if params.noise_free:
        y_free = float(offset) + d                                  # [n]
        if not (y_free > 0.0).all():
            raise RuntimeError(f"noise: a noise-free response is not positive (min = {float(y_free.min())}).")
        return y_free
    if not (params.floor_mean > 0.0 and params.floor_cv > 0.0):
        raise ValueError(f"noise: floor_mean and floor_cv must be positive, got {params.floor_mean}, {params.floor_cv}.")
    g = float(offset)
    if params.gamma_on:
        c1, c2 = float(params.c1), float(params.c2)                 # type: ignore[arg-type]
        r = np.zeros_like(d)                                        # [n]
        on_rise = d >= params.rise_eps                              # [n]
        d_on = d[on_rise]                                           # [n_on]
        beta = 1.0 / c1 + 1.0 / (c2 * d_on)                         # [n_on], rate
        r[on_rise] = rng.gamma(shape=beta * d_on, scale=1.0 / beta)  # alpha = beta d
    else:
        r = d
    floor_shape = 1.0 / params.floor_cv ** 2                        # Gamma shape giving CV = floor_cv
    e = rng.gamma(shape=floor_shape, scale=params.floor_mean / floor_shape, size=d.shape)  # [n], mean m0
    y = g + r + e                                                   # [n]
    if not (np.isfinite(y).all() and (y > 0.0).all()):
        raise RuntimeError("noise: drawn responses are not all positive and finite "
                           f"(min = {float(np.min(y))}, non-finite = {int((~np.isfinite(y)).sum())}).")
    return y
