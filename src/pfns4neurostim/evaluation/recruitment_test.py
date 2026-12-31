"""Scoring of one synthetic recruitment-curve test task by any surrogate (finetuning plan Step 7; user, 2026-12-08).

One task is ``(x_context, y_context)`` to condition on and 128 noisy held-out query observations to score, plus the
truth behind them. A surrogate is fitted on the context only and read at the context intensities, the query intensities
and the 100-point grid, in one prediction call (``fit`` and ``predict_marginals`` of the surrogate protocol, so a GP
needs no special case; a bar-distribution model is also asked for its own density).

**Headline metrics** (model-agnostic, as Step 8 scores real data), on the query observations:

* ``r2`` and ``rmse_norm``: the very functions of :data:`~pfns4neurostim.evaluation.reconstruction.READOUTS` BED uses.
  ``rmse_norm`` divides by the task's target range. BED's target range is the range of the per-site ground-truth
  values (the mean recorded response per site); its synthetic counterpart is the range of the true mean curve on the
  grid, ``ptp(task.mean_grid)`` (:func:`target_range`).
* ``elpd``: mean over the query observations of the log predictive density, floored at ``floor_nats`` on the
  range-normalised scale with the very rule of :mod:`~pfns4neurostim.evaluation.predictive_density` (bars, else
  Gaussian), and reported on that range-normalised scale (the raw log density plus ``log(range)``), so tasks of
  different range are comparable. ``n_floored`` counts the floored observations.

**Secondary metrics** (synthetic only), against the true mean curve:

* ``rmse_true_norm`` and ``r2_true``: the predicted mean against the exact true mean at the query intensities,
  ``rectified_logistic(x, a, b, g, h, v, eps * h) + floor_mean`` from the task's ``native_*`` knobs (never interpolated
  from ``mean_grid``). ``r2_true`` is undefined when the true mean barely varies over the query intensities (a late
  curve whose threshold lies above every query point is exactly flat there): when the true mean's variance over the
  queries is at most ``flat_signal_tolerance`` times the variance of the query observations, ``r2_true`` is NaN and the
  task is excluded from it and counted (user, 2026-12-09; the first Narval evaluation failed on one exactly flat task,
  and 27 more flat to rounding would have given R^2 of order -1e12). ``rmse_true_norm`` divides by the range of the
  true curve on the whole grid, so it stays defined on those tasks.
* ``threshold_err`` and ``half_max_err``: absolute intensity error of one crossing rule applied identically to the true
  and the predicted mean curve on the grid (:func:`level_crossing`): the intensity where the curve first rises to the
  ABSOLUTE level ``offset + f * rise`` of the TRUE curve (:func:`true_level`; offset = ``floor_mean + native_g``, rise
  = ``native_h``), ``f`` the first of ``steepness.rise_fractions`` for the threshold and 0.5 for the half-maximal
  intensity (user, 2026-12-08: a threshold is where the full curve reaches that level, as in hbMEP, not a landmark of
  the piece of a late or early curve visible on [0, 1]). A curve that does not cross the level inside [0, 1] (it never
  reaches it, or is already at or above it at the lowest intensity) gives NaN: the task is excluded from that metric
  and the exclusion is reported, never dropped silently.
* ``saturation_err`` (user, 2026-12-27): absolute error of the predicted mean at the highest intensity, as a fraction of
  the rise. Defined only when the true curve has reached ``saturation_fraction`` of its rise there, else NaN (excluded
  and counted): a curve that has not saturated in range has no saturation to read.

**Calibration** (plan Step 9, user 2026-12-10), on the query observations:

* ``crps_norm``: the continuous ranked probability score divided by the task's target range (lower is better). For a
  bar predictive (TabPFN) the quantile-score integral of :func:`~pfns4neurostim.evaluation.forecast_scores.crps` on the
  model's own bars, computed in the y space the model was fitted in and mapped back by the affine scaler's scale; for
  any other model the closed-form Gaussian CRPS of its raw-scale marginal.
* ``cover_<p>``: the share of query observations inside the central ``p`` % predictive interval, one column per level
  of ``coverage_levels`` (a calibrated model gives ``p / 100``).

**Uncertainty:** ``sd_context`` and ``sd_query`` are the mean predictive SD at the context and at the query intensities
(raw units) and ``sd_ratio = sd_query / sd_context``: above 1 the model is less sure away from its data.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from pfns4neurostim.data.preprocessing import make_recon_y_scaler
from pfns4neurostim.data.recruitment_prior.families import rectified_logistic
from pfns4neurostim.data.recruitment_prior.generator import CurveTask
from pfns4neurostim.evaluation import reconstruction as rc
from pfns4neurostim.evaluation.forecast_scores import crps as forecast_crps
from pfns4neurostim.evaluation.predictive_density import floor_log_density_span, raw_log_density

__all__ = ["METRICS", "EXCLUDABLE_METRICS", "coverage_column", "metric_columns", "calibration_scores", "target_range", "true_mean_at", "true_signal_share", "true_level",
           "level_crossing",
           "crossing_error",
           "saturation_error",
           "score_task"]

#: Value columns of a task row (everything but identifiers), in output order.
METRICS: tuple[str, ...] = ("r2", "rmse_norm", "elpd", "n_floored", "rmse_true_norm", "r2_true", "threshold_err",
                            "half_max_err", "saturation_err", "crps_norm", "sd_context", "sd_query", "sd_ratio", "fit_time_s")
#: Prefix of the coverage columns (``cover_50`` for the central 50 % interval); their levels come from the config.
COVERAGE_PREFIX = "cover_"

#: Metrics that are NaN (the task excluded from them, and counted): the crossing errors when a curve has no crossing,
#: ``saturation_err`` when the true curve does not saturate in range, ``r2_true`` when the true mean is flat over the query intensities (see ``flat_signal_tolerance`` of :func:`score_task`).
EXCLUDABLE_METRICS: tuple[str, ...] = ("r2_true", "threshold_err", "half_max_err", "saturation_err")
#: ``min_sites`` argument of the BED readouts; ``r2`` and ``rmse_norm`` ignore it (only ``sigma_spearman`` uses it).
_READOUT_MIN_SITES = 2


def coverage_column(level: float) -> str:
    """Name of the coverage column of a central interval of probability ``level`` (``0.9`` -> ``cover_90``).

    Raises:
        ValueError: On a level outside (0, 1) or one that is not a whole percentage.
    """
    percent = 100.0 * level
    if not 0.0 < level < 1.0 or abs(percent - round(percent)) > 1e-9:
        raise ValueError(f"coverage level must be a whole percentage in (0, 1), got {level}.")
    return f"{COVERAGE_PREFIX}{int(round(percent))}"


def metric_columns(columns: Any) -> list[str]:
    """The metric columns of a tidy table: :data:`METRICS` in order, then its coverage columns, sorted by level."""
    cover = sorted((c for c in columns if str(c).startswith(COVERAGE_PREFIX)), key=lambda c: int(str(c)[len(COVERAGE_PREFIX):]))
    return [m for m in METRICS if m in set(columns)] + cover


def target_range(task: CurveTask) -> float:
    """The task's target range: ``ptp`` of the true mean curve on the grid (BED's ground-truth range, synthetic form).

    Args:
        task: A curve task.

    Returns:
        The range, strictly positive.

    Raises:
        ValueError: If the true mean curve is constant (no range to normalise by).
    """
    span = float(np.ptp(task.mean_grid))
    if not span > 0.0:
        raise ValueError(f"task {task.index} ({task.split}): the true mean curve is constant, no range to normalise by.")
    return span


def true_mean_at(task: CurveTask, x: np.ndarray) -> np.ndarray:
    """Exact expected response at intensities ``x``: the family's curve from the ``native_*`` knobs plus ``floor_mean``.

    Args:
        task: A rectified-logistic task (its knobs hold ``native_a/b/g/h/v/eps`` and ``floor_mean``).
        x: Intensities, shape [N].

    Returns:
        ``rectified_logistic(x, a, b, g, h, v, eps * h) + floor_mean``, shape [N]. ``native_eps`` is in rise units, as
        :class:`~pfns4neurostim.data.recruitment_prior.families.RectifiedLogisticCurve` evaluates it.

    Raises:
        NotImplementedError: If the task is not of the rectified-logistic family.
        KeyError: If a knob is missing.
    """
    family = task.knobs["family"]
    if family != "rectified_logistic":
        raise NotImplementedError(f"true_mean_at: only the rectified-logistic family is supported, task {task.index} "
                                  f"is {family!r}.")
    k = task.knobs
    curve = rectified_logistic(np.asarray(x, dtype=np.float64), float(k["native_a"]), float(k["native_b"]),
                               float(k["native_g"]), float(k["native_h"]), float(k["native_v"]),
                               float(k["native_eps"]) * float(k["native_h"]))                # [N]
    return curve + float(k["floor_mean"])                                                    # [N]


def true_level(task: CurveTask, fraction: float) -> float:
    """Absolute response level ``offset + fraction * rise`` of the task's true curve.

    Args:
        task: A rectified-logistic task (knobs ``native_g``, ``native_h`` and ``floor_mean``).
        fraction: Fraction of the full rise, in (0, 1).

    Returns:
        ``floor_mean + native_g + fraction * native_h`` (raw response units, as ``mean_grid``).

    Raises:
        ValueError: On a ``fraction`` outside (0, 1) or a non-positive rise.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"true_level: fraction must be in (0, 1), got {fraction}.")
    k = task.knobs
    rise = float(k["native_h"])
    if not rise > 0.0:
        raise ValueError(f"task {task.index} ({task.split}): rise native_h = {rise}, no level to cross.")
    return float(k["floor_mean"]) + float(k["native_g"]) + fraction * rise


def level_crossing(x: np.ndarray, curve: np.ndarray, level: float) -> float:
    """Intensity where ``curve`` first rises to the absolute ``level`` (linear between grid points).

    Args:
        x: Grid intensities, strictly increasing, shape [G].
        curve: Mean curve on the grid, shape [G].
        level: Response level to cross (raw units).

    Returns:
        The crossing intensity, or NaN if the curve is already at or above the level at the first grid point or never
        reaches it on the grid (no crossing inside the tested range).

    Raises:
        ValueError: On mismatched shapes, or a non-finite curve or level.
    """
    x, curve = np.asarray(x, dtype=np.float64), np.asarray(curve, dtype=np.float64)
    if x.shape != curve.shape or x.ndim != 1 or x.size < 2:
        raise ValueError(f"level_crossing: need matching 1-D grids of at least 2 points, got {x.shape} and {curve.shape}.")
    if not np.isfinite(curve).all() or not np.isfinite(level):
        raise ValueError("level_crossing: non-finite curve or level.")
    if curve[0] >= level or not (curve >= level).any():
        return float("nan")
    i = int(np.argmax(curve >= level))                                       # first grid point at or above the level
    y0, y1 = float(curve[i - 1]), float(curve[i])
    return float(x[i - 1] + (level - y0) / (y1 - y0) * (x[i] - x[i - 1]))


def crossing_error(x: np.ndarray, true_curve: np.ndarray, predicted_curve: np.ndarray, level: float) -> float:
    """Absolute intensity error of the crossing of the predicted curve against the true one (same level on both).

    Args:
        x: Grid intensities, shape [G].
        true_curve: True mean curve, shape [G].
        predicted_curve: Predicted mean curve, shape [G].
        level: Absolute level to cross (see :func:`true_level`).

    Returns:
        ``|crossing(pred) - crossing(true)|``, or NaN when either curve has no crossing (the task is excluded).
    """
    return abs(level_crossing(x, predicted_curve, level) - level_crossing(x, true_curve, level))


def saturation_error(task: CurveTask, predicted_curve: np.ndarray, fraction: float) -> float:
    """Error of the predicted response at the highest intensity, for a curve that saturates in range.

    Args:
        task: A rectified-logistic task.
        predicted_curve: Predicted mean curve on the store grid, shape [G].
        fraction: Share of the rise the true curve must have reached at the highest intensity.

    Returns:
        ``|predicted - true| / rise`` at the last grid point, or NaN when the true curve is below that share.
    """
    truth = float(task.mean_grid[-1])
    if truth < true_level(task, fraction):
        return float("nan")
    return abs(float(predicted_curve[-1]) - truth) / float(task.knobs["native_h"])


def true_signal_share(task: CurveTask) -> float:
    """Variance of the true mean at the query intensities over the variance of the query observations.

    The share of the observed spread that the true curve itself explains: 0 for a curve that is flat over every query
    point (a late curve whose threshold lies above them), about 1 for a curve that dominates its noise. ``score_task``
    excludes ``r2_true`` at or below ``flat_signal_tolerance``; ``run_evaluate`` stores the share per task, so another
    tolerance can be applied to ``tidy.csv`` later without scoring again.

    Args:
        task: A rectified-logistic test task.

    Returns:
        The variance ratio, >= 0.

    Raises:
        ValueError: When the query observations are constant (the ratio, and every R^2, is undefined).
    """
    var_obs = float(np.var(task.y_query))                                                   # over [Q]
    if not var_obs > 0.0:
        raise ValueError(f"test task {task.index}: the query observations are constant; the R^2 metrics are undefined.")
    return float(np.var(true_mean_at(task, task.x_query))) / var_obs


def calibration_scores(surrogate: Any, scaler: Any, X: np.ndarray, y: np.ndarray, mean: np.ndarray, std: np.ndarray,
                       *, coverage_levels: tuple[float, ...], crps_levels: int) -> tuple[np.ndarray, dict[str, float]]:
    """Raw-unit CRPS per observation and the central-interval coverages of an already fitted surrogate.

    A bar surrogate (``predict_bars``) is scored on its own bars in the y space it was fitted in: the affine scaler is
    increasing, so interval membership is the same there and CRPS scales by ``scaler.scale``. Any other surrogate is
    scored as the Gaussian of its raw-scale marginal ``(mean, std)``.

    Args:
        surrogate: A fitted surrogate.
        scaler: The affine y scaler it was fitted under (inactive for raw y).
        X: Query coordinates in the fit's unit space, shape [Q, D].
        y: Raw observations, shape [Q].
        mean: Raw predictive means at ``X``, shape [Q] (Gaussian case).
        std: Raw predictive SDs at ``X``, shape [Q] (Gaussian case).
        coverage_levels: Probabilities of the central intervals.
        crps_levels: Quantile levels of the bar CRPS integral.

    Returns:
        ``(crps, coverage)``: CRPS in raw units, shape [Q], and ``{cover_<p>: share inside}``.

    Raises:
        RuntimeError: On a non-finite score or quantile.
    """
    from pfns4neurostim.models.drift import BarPredictive, GaussianPredictive  # noqa: PLC0415 - heavy imports on demand

    inner = getattr(surrogate, "_model", surrogate)
    if callable(getattr(inner, "predict_bars", None)):
        criterion, logits = inner.predict_bars(np.asarray(X, dtype=np.float64))           # logits [Q, bars]
        pred = BarPredictive(criterion, logits)
        y_fit = scaler.transform(y) if scaler.active else np.asarray(y, dtype=np.float64)  # [Q]
        unit = float(scaler.scale) if scaler.active else 1.0
    else:
        pred = GaussianPredictive(mean, std)
        y_fit, unit = np.asarray(y, dtype=np.float64), 1.0
    crps = forecast_crps(pred, y_fit, crps_levels) * unit                                # [Q] raw units
    coverage: dict[str, float] = {}
    for level in coverage_levels:
        bounds = pred.ppf(np.array([(1.0 - level) / 2.0, (1.0 + level) / 2.0]))           # [Q, 2]
        inside = (y_fit >= bounds[:, 0]) & (y_fit <= bounds[:, 1])                        # [Q]
        coverage[coverage_column(level)] = float(np.mean(inside))
    if not np.isfinite(crps).all():
        raise RuntimeError(f"{int((~np.isfinite(crps)).sum())} non-finite CRPS value(s).")
    return crps, coverage


def score_task(
    task: CurveTask,
    surrogate: Any,
    *,
    online_y: str,
    floor_nats: float,
    threshold_fraction: float,
    half_max_fraction: float,
    saturation_fraction: float,
    flat_signal_tolerance: float,
    coverage_levels: tuple[float, ...],
    crps_levels: int,
) -> dict[str, float]:
    """Fit ``surrogate`` on the task's context and score it on the held-out query observations.

    The y scaler (``online_y``) is fitted on the context ``y`` only, as in BED's causal refit; predictions are mapped
    back to raw units before any metric. A raw-y surrogate (``raw_y``) is fitted without a scaler.

    Args:
        task: A rectified-logistic test task.
        surrogate: A surrogate with ``fit`` and ``predict_marginals`` (``predict_bars`` / ``log_density`` when it has
            its own density), e.g. what ``models.registry.build_surrogate`` returns. Refitted from the context.
        online_y: Affine y scaler mode (``experiment.online_y_scaler`` values ``none | minmax | zscore``).
        floor_nats: Per-observation log-density floor, nats on the range-normalised scale (BED uses -20).
        threshold_fraction: Level fraction of the threshold (``steepness.rise_fractions[0]`` of the generator config).
        half_max_fraction: Level fraction of the half-maximal intensity (0.5).
        saturation_fraction: Share of its rise a curve must reach in range to have a ``saturation_err``.
        flat_signal_tolerance: ``r2_true`` is NaN (excluded) when ``var(true mean at the queries)`` is at most this
            fraction of ``var(y_query)``: R^2 against an (almost) constant truth is undefined.
        coverage_levels: Probabilities of the central predictive intervals whose coverage is reported.
        crps_levels: Quantile levels of the bar CRPS integral (:func:`calibration_scores`).

    Returns:
        One value per name of :data:`METRICS`, plus one ``cover_<p>`` per coverage level.

    Raises:
        ValueError: On a constant true curve, constant query observations, a zero context SD (the ratio is
            undefined) or a bad level fraction.
        RuntimeError: On a non-finite prediction or density.
    """
    start = time.perf_counter()
    n_context, n_query = task.x_context.size, task.x_query.size
    scale = target_range(task)
    x_grid = np.linspace(0.0, 1.0, task.mean_grid.size)                                     # [G]
    label = f"test task {task.index}"
    scaler = make_recon_y_scaler(rc.RAW_Y_MODE if getattr(surrogate, "raw_y", False) else online_y)
    y_fit = scaler.fit(task.y_context).transform(task.y_context) if scaler.active else task.y_context   # [n]
    surrogate.fit(task.x_context[:, None], y_fit)
    X = np.concatenate([task.x_context, task.x_query, x_grid])[:, None]                     # [n + Q + G, 1]
    mean, std = rc.predict_raw(SimpleNamespace(task_id=label), surrogate, scaler, X, n_context)   # [n + Q + G] each
    mean_query, std_query = mean[n_context:n_context + n_query], std[n_context:n_context + n_query]   # [Q]
    mean_grid = mean[n_context + n_query:]                                                  # [G]

    readout = rc.READOUTS
    y_query = task.y_query
    true_query = true_mean_at(task, task.x_query)                                           # [Q]
    true_is_flat = true_signal_share(task) <= flat_signal_tolerance
    sd_context, sd_query = float(np.mean(std[:n_context])), float(np.mean(std_query))
    if not sd_context > 0.0:
        raise ValueError(f"{label}: the predictive SD at the context intensities is {sd_context}; the ratio is undefined.")
    lpd = raw_log_density(surrogate, scaler, task.x_query[:, None], y_query, label, n_context)   # [Q]
    floored = floor_log_density_span(lpd, scale, floor_nats, label)
    crps, coverage = calibration_scores(surrogate, scaler, task.x_query[:, None], y_query, mean_query, std_query,
                                        coverage_levels=coverage_levels, crps_levels=crps_levels)
    return {
        "r2": readout["r2"](y_query, mean_query, std_query, scale, _READOUT_MIN_SITES),
        "rmse_norm": readout["rmse_norm"](y_query, mean_query, std_query, scale, _READOUT_MIN_SITES),
        "elpd": float(np.mean(floored.lpd) + np.log(scale)),
        "n_floored": float(floored.n_floored),
        "rmse_true_norm": readout["rmse_norm"](true_query, mean_query, std_query, scale, _READOUT_MIN_SITES),
        "r2_true": float("nan") if true_is_flat else readout["r2"](true_query, mean_query, std_query, scale,
                                                                     _READOUT_MIN_SITES),
        "threshold_err": crossing_error(x_grid, task.mean_grid, mean_grid, true_level(task, threshold_fraction)),
        "half_max_err": crossing_error(x_grid, task.mean_grid, mean_grid, true_level(task, half_max_fraction)),
        "saturation_err": saturation_error(task, mean_grid, saturation_fraction),
        "crps_norm": float(np.mean(crps)) / scale,
        **coverage,
        "sd_context": sd_context,
        "sd_query": sd_query,
        "sd_ratio": sd_query / sd_context,
        "fit_time_s": time.perf_counter() - start,
    }
