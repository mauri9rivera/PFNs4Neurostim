"""Drift-forecast figures (Hyp E), drawn from the tables of ``experiments/drift_forecast.py``.

Modelled on the figures of the earlier ``neural_drift`` package (``docs/neural_drift/code/drpfn_neurostim``), on our
scores:

* :func:`plot_channel_illustration` -- one figure per EMG channel (the package drew eight hand-picked channels):
  the forecasts at the best electrodes on the stimulation index for three models, and maps of what each model forecasts
  at an early and the last origin (``forecast_illustration.plot``);
* :func:`plot_forecast_scores` -- one dot per channel and model for each score (``figures.fig_forecast``);
* :func:`plot_crps_over_session` -- each forecast's CRPS across the session, as a fraction of the channel's response
  range (absolute; it replaced the contrast figure on 2026-11-27);
* :func:`plot_pit_histograms` and :func:`plot_cumulative_regret` -- the calibration and electrode-choice summaries
  (``figures.fig_cumregret``).

Every function takes plain DataFrames / :class:`ChannelForecast` objects and returns a figure; the I/O (tables, trials,
the electrode ground truth) is in ``experiments/drift_forecast_figures.py``. Everything visual comes from :mod:`.style`.
Descriptive only: no verdict, no gate; the ground truth of the maps is each electrode's mean over its hits within the run's
``gt_window_stimulations`` of the window's first stimulation (not causal), and the package's smoother and causal ground truths do not exist here.
"""
from __future__ import annotations

import textwrap
import warnings
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import matplotlib as mpl
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import style
from .drift import implant_label

__all__ = [
    "ChannelForecast",
    "plot_channel_illustration",
    "plot_forecast_scores",
    "plot_crps_over_session",
    "draw_hit_track",
    "crps_per_range",
    "response_ranges",
    "draw_forecast_track",
    "unit_scaled",
    "plot_pit_histograms",
    "plot_cumulative_regret",
    "context_sensitivity_table",
    "sensitivity_x",
    "plot_context_sensitivity",
    "plot_context_latency",
    "latency_by_context",
    "hardware_note",
    "one_device_per_model",
]


_HIT_COLUMNS: tuple[str, ...] = ("j", "electrode", "y")
_TARGET_COLUMNS: tuple[str, ...] = ("model", "origin", "j", "electrode", "mean", "q_lo", "q_hi")


#: Panel tag of the synthetic truth map in :func:`_map_row` (not a model key).
_TRUTH: str = "__truth__"


@dataclass(frozen=True)
class ChannelForecast:
    """Everything the illustration of one EMG channel (implant x muscle) draws.

    Shapes: ``E`` electrodes, ``S`` windows of ``window`` stimulations (a rat3 sweep; a stretch of time on rat1 / rat2),
    ``K`` forecast origins; the forecast of origin ``origins[k]`` is for window ``origins[k] + 1``.

    Attributes:
        implant: Implant id.
        muscle: Muscle name.
        xy: Integer grid position (``p0``, ``p1``) of every electrode, shape [E, 2]; row ``e`` is electrode ``e``.
        windows: Window indices in ascending order, shape [S].
        measured: Mean measured response per window and electrode, shape [S, E]; NaN where not stimulated.
        gt: Window ground truth per window and electrode, shape [S, E]; NaN where undefined.
        origins: Forecast origins, ascending, shape [K].
        mean: Per model, forecast mean for window ``origin + 1`` per electrode, shape [K, E]; NaN where that electrode
            was not a target.
        lo: Per model, lower bound of the central ``coverage`` predictive interval, same shape as ``mean``.
        hi: Per model, upper bound of that interval, same shape as ``mean``.
        pick: Per model, the electrode picked at each origin (argmax of the forecast over the grid), shape [K].
        regret: Per model, relative regret of the pick at each origin, shape [K]; NaN if undefined.
        log_score: Per model, causal-bin log score averaged over the target window's stimulations, shape [K].
        seen: Mean response per electrode over the windows ``<= origin``, shape [K, E]; NaN where none.
        hits: Every delivered stimulation of the channel, columns ``j`` (stimulation index), ``electrode``, ``y``.
        targets: Every scored forecast, columns ``model``, ``origin``, ``j``, ``electrode``, ``mean``, ``q_lo``,
            ``q_hi`` (one row per model and target stimulation).
        gt_half_width: Half-width (stimulations) of the ground-truth window.
        coverage: Nominal coverage of the ``lo`` / ``hi`` interval (the run's ``scores.pit_coverage``).
        window: Stimulations per window.
        grid_mean: Per model, predicted mean at every electrode at ``t = T + 1`` of each origin, shape [K, E] (the map
            the pick is the argmax of; the run's ``grid`` table), or None for a run without that table.
        truth: Exact expected response per stimulation index and electrode, shape [J, E] (synthetic channels only;
            row ``j`` is stimulation ``j``), or None for a recorded channel.
        regret_true: Per model, relative regret of the pick against ``truth`` at ``T + 1``, shape [K] (synthetic
            only, the run's ``regret_true``), or None.
    """

    implant: str
    muscle: str
    xy: np.ndarray
    windows: np.ndarray
    measured: np.ndarray
    gt: np.ndarray
    origins: np.ndarray
    mean: Mapping[str, np.ndarray]
    lo: Mapping[str, np.ndarray]
    hi: Mapping[str, np.ndarray]
    pick: Mapping[str, np.ndarray]
    regret: Mapping[str, np.ndarray]
    log_score: Mapping[str, np.ndarray]
    seen: np.ndarray
    gt_half_width: int
    coverage: float
    window: int
    hits: pd.DataFrame
    targets: pd.DataFrame
    grid_mean: Mapping[str, np.ndarray] | None = None
    truth: np.ndarray | None = None
    regret_true: Mapping[str, np.ndarray] | None = None

    def __post_init__(self) -> None:
        n_e, n_s, n_k = self.xy.shape[0], self.windows.size, self.origins.size
        shapes = {"measured": (self.measured, (n_s, n_e)), "gt": (self.gt, (n_s, n_e)), "seen": (self.seen, (n_k, n_e))}
        if self.truth is not None:
            n_j = int(self.hits["j"].max()) + 1 if len(self.hits) else 0
            if self.truth.ndim != 2 or self.truth.shape[1] != n_e or self.truth.shape[0] < n_j:
                raise ValueError(f"{self.implant}/{self.muscle}: truth has shape {self.truth.shape}, expected "
                                 f"[J >= {n_j}, {n_e}]")
            if not np.isfinite(self.truth).all():
                raise ValueError(f"{self.implant}/{self.muscle}: truth has a non-finite value")
        if self.regret_true is not None:
            if set(self.regret_true) != set(self.mean):
                raise ValueError(f"{self.implant}/{self.muscle}: regret_true models {sorted(self.regret_true)} differ "
                                 f"from {sorted(self.mean)}")
            for model, arr in self.regret_true.items():
                shapes[f"regret_true[{model}]"] = (arr, (n_k,))
        if self.grid_mean is not None:
            if set(self.grid_mean) != set(self.mean):
                raise ValueError(f"{self.implant}/{self.muscle}: grid_mean models {sorted(self.grid_mean)} differ from "
                                 f"{sorted(self.mean)}")
            for model, arr in self.grid_mean.items():
                shapes[f"grid_mean[{model}]"] = (arr, (n_k, n_e))
                if not np.isfinite(np.asarray(arr, dtype=float)).all():
                    raise ValueError(f"{self.implant}/{self.muscle}: grid_mean[{model}] has a missing or non-finite "
                                     "value (every electrode of every origin is predicted)")
        for model in self.mean:
            for name, table in (("mean", self.mean), ("lo", self.lo), ("hi", self.hi)):
                shapes[f"{name}[{model}]"] = (table[model], (n_k, n_e))
            for name, table in (("pick", self.pick), ("regret", self.regret), ("log_score", self.log_score)):
                shapes[f"{name}[{model}]"] = (table[model], (n_k,))
        for name, (arr, want) in shapes.items():
            if np.shape(arr) != want:
                raise ValueError(f"{self.implant}/{self.muscle}: {name} has shape {np.shape(arr)}, expected {want}")
        if n_k == 0:
            raise ValueError(f"{self.implant}/{self.muscle}: no forecast origin")
        for name, frame, cols in (("hits", self.hits, _HIT_COLUMNS), ("targets", self.targets, _TARGET_COLUMNS)):
            missing = sorted(set(cols) - set(frame.columns))
            if missing:
                raise ValueError(f"{self.implant}/{self.muscle}: {name} lacks columns {missing}")
        if not 0.0 < self.coverage < 1.0:
            raise ValueError(f"{self.implant}/{self.muscle}: coverage must be in (0, 1), got {self.coverage}")
        for model in self.mean:
            lo, hi = np.asarray(self.lo[model]), np.asarray(self.hi[model])
            both = np.isfinite(lo) & np.isfinite(hi)
            if (lo[both] > hi[both]).any():
                raise ValueError(f"{self.implant}/{self.muscle}: {model} interval has lo > hi")


def unit_scaled(cf: ChannelForecast) -> ChannelForecast:
    """The channel on a 0-1 response scale, for display only.

    The map is ``(y - lo) / (hi - lo)`` with ``lo`` / ``hi`` the minimum and maximum of the channel's measured window x
    electrode means over the whole session (so it uses windows after each origin; it touches no score). It is applied to
    everything drawn on the response scale: measured, ground truth, data seen, the hits, and each model's mean (per
    window, per target and over the grid) and interval bounds.
    Picks, relative regrets and the causal-bin log score (a bin probability) are invariant under it and are kept.

    Args:
        cf: The channel on the raw response scale.

    Returns:
        A copy with every response-scale array mapped; measured means lie in [0, 1].

    Raises:
        ValueError: If the measured means have no spread.
    """
    lo, hi = float(np.nanmin(cf.measured)), float(np.nanmax(cf.measured))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError(f"{cf.implant}/{cf.muscle}: measured responses have no spread; cannot scale to 0-1")
    span = hi - lo

    def f(a: np.ndarray) -> np.ndarray:
        return (np.asarray(a, dtype=float) - lo) / span

    return replace(cf, measured=f(cf.measured), gt=f(cf.gt), seen=f(cf.seen),
                   truth=None if cf.truth is None else f(cf.truth),
                   grid_mean=None if cf.grid_mean is None else {m: f(v) for m, v in cf.grid_mean.items()},
                   mean={m: f(v) for m, v in cf.mean.items()}, lo={m: f(v) for m, v in cf.lo.items()},
                   hi={m: f(v) for m, v in cf.hi.items()}, hits=cf.hits.assign(y=f(cf.hits["y"])),
                   targets=cf.targets.assign(**{c: f(cf.targets[c]) for c in ("mean", "q_lo", "q_hi")}))


def truth_by_window(cf: ChannelForecast) -> np.ndarray | None:
    """Mean exact truth over each window's stimulations, shape [S, E]; None for a recorded channel.

    Args:
        cf: The channel.

    Returns:
        Row ``s`` is the mean of ``cf.truth`` over stimulations ``windows[s] * window`` to the window's end (clipped to
        the session), or None if ``cf.truth`` is None.
    """
    if cf.truth is None:
        return None
    n_j = cf.truth.shape[0]
    rows = [cf.truth[int(s) * cf.window:min((int(s) + 1) * cf.window, n_j)] for s in cf.windows]   # each [<= w, E]
    return np.stack([r.mean(axis=0) if r.size else np.full(cf.truth.shape[1], np.nan) for r in rows])   # [S, E]


def _nanmean(values: np.ndarray, axis: int) -> np.ndarray:
    """``np.nanmean`` that returns NaN, silently, for an all-NaN slice."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(values, axis=axis)


def _grid_image(values: np.ndarray, xy: np.ndarray) -> np.ma.MaskedArray:
    """Values on the electrode grid as ``[Y, X]`` (x = ``p0``, y = ``p1``, y up), masked where there is no value.

    Args:
        values: One value per electrode, shape [E].
        xy: Integer grid positions, shape [E, 2].

    Returns:
        Masked array of shape [max(p1) + 1, max(p0) + 1].
    """
    grid = np.full(tuple(xy.max(axis=0) + 1), np.nan)                       # [X, Y]
    grid[xy[:, 0], xy[:, 1]] = values
    return np.ma.masked_invalid(grid.T)                                     # [Y, X]


def _legend_handle(kind: str, label: str, **kw: object) -> tuple[mpl.artist.Artist, str]:
    """A legend entry: a line (``'line'``), a marker only (``'marker'``) or a band patch (``'band'``)."""
    if kind == "line":
        return mpl.lines.Line2D([], [], **kw), label
    if kind == "marker":
        return mpl.lines.Line2D([], [], linestyle="", **kw), label
    return mpl.patches.Patch(**kw), label


def _top_row(
    axes: Sequence[mpl.axes.Axes],
    cf: ChannelForecast,
    models: Sequence[str],
    ranked: np.ndarray,
    n_top: int,
    y_key: str,
    x_axis: str,
) -> None:
    """The top-row panels: the ``n_top`` best electrodes one by one (and, per window, their mean).

    Args:
        axes: ``n_top`` axes on the stimulation index, ``n_top + 1`` per window.
        cf: The channel.
        models: Models drawn.
        ranked: Electrodes by descending mean ground truth, shape [E].
        n_top: Number of single electrodes.
        y_key: :func:`style.axis_label` key of the response axis.
        x_axis: ``'stimulation'`` (:func:`draw_hit_track`) or ``'window'`` (:func:`draw_forecast_track`).
    """
    titles = [style.DRIFT_ILLUSTRATION_TOP_TITLES[i].format(electrode=int(ranked[i])) for i in range(n_top)]
    if x_axis == "stimulation":
        for i, ax in enumerate(axes):
            draw_hit_track(ax, cf, models, int(ranked[i]), title=titles[i], y_key=y_key if i == 0 else None)
        return
    groups = [(ranked[[i]], titles[i]) for i in range(n_top)]
    groups.append((ranked[:n_top], style.DRIFT_ILLUSTRATION_MEAN_TITLE.format(n=n_top)))
    for i, (ax, (idx, title)) in enumerate(zip(axes, groups)):
        draw_forecast_track(ax, cf, models, idx, title=title, y_key=y_key if i == 0 else None)


def draw_hit_track(
    ax: mpl.axes.Axes,
    cf: ChannelForecast,
    models: Sequence[str],
    electrode: int,
    *,
    title: str | None,
    y_key: str | None,
) -> None:
    """One electrode through the session on the stimulation index: its hits, each model's forecasts, the ground truth.

    Every delivered stimulation of the electrode is a dot at its own index (context ones included); each model's
    forecast mean and central interval are drawn at the target stimulations, issued at the last origin before them;
    thin vertical lines mark where each refit starts forecasting (``(origin + 1) * window``); the window ground truth
    is a dashed step over each window. The y range covers every hit, forecast mean and ground truth.

    Args:
        ax: Target axes.
        cf: The channel.
        models: Models drawn.
        electrode: Electrode index.
        title: Panel title, or None.
        y_key: :func:`style.axis_label` key of the response axis, or None for no y label.
    """
    hits = cf.hits[cf.hits["electrode"] == electrode].sort_values("j")
    tg = cf.targets[(cf.targets["electrode"] == electrode) & cf.targets["model"].isin(models)].sort_values("j")
    gt = cf.gt[:, electrode]                                                 # [S]
    truth = None if cf.truth is None else cf.truth[:, electrode]            # [J]
    shown = np.concatenate([gt, tg["mean"].to_numpy(float), hits["y"].to_numpy(float),
                            np.array([]) if truth is None else truth])
    shown = shown[np.isfinite(shown)]
    lo, hi = (float(shown.min()), float(shown.max())) if shown.size else (0.0, 1.0)
    pad = style.DRIFT_ILLUSTRATION_YPAD * (hi - lo if hi > lo else max(abs(hi), 1.0))
    for k in cf.origins:
        ax.axvline((k + 1) * cf.window, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH,
                   alpha=style.FAINT_ALPHA, zorder=0)
    for m in models:
        d = tg[tg["model"] == m]
        ax.fill_between(d["j"], d["q_lo"], d["q_hi"], color=style.model_color(m), alpha=style.BAND_ALPHA / 2, lw=0)
        ax.plot(d["j"], d["mean"], **style.plot_kwargs(m, markersize=style.MARKER_SIZE * 0.5, label="_nolegend_"))
    edges = np.append(cf.windows, cf.windows[-1] + 1) * cf.window            # [S + 1] window starts, then the end
    ax.stairs(gt, edges, color=style.CALIBRATION_TARGET_COLOR, lw=style.LINE_WIDTH, ls="--", zorder=3)
    if truth is not None:
        ax.plot(np.arange(truth.size), truth, color=style.DRIFT_TRUTH_COLOR, ls=style.DRIFT_TRUTH_LINESTYLE,
                lw=style.LINE_WIDTH * style.DRIFT_TRUTH_LINE_WIDTH_FACTOR, zorder=4)
    ax.plot(hits["j"], hits["y"], "o", color=style.OUTLINE_COLOR, ms=style.MARKER_SIZE * 0.6, zorder=5)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(0, float(edges[-1]))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    if title is not None:
        ax.set_title(title)
    ax.set_xlabel(style.axis_label("stimulation"))
    if y_key is not None:
        ax.set_ylabel(style.axis_label(y_key))


def draw_forecast_track(
    ax: mpl.axes.Axes,
    cf: ChannelForecast,
    models: Sequence[str],
    idx: np.ndarray,
    *,
    title: str | None,
    y_key: str | None,
) -> None:
    """Forecast of a group of electrodes over the windows: measured means, window ground truth, each model's mean + band.

    The group's value at a window is the mean over its electrodes (the band: the mean of their interval bounds).
    Measurements outside the shown range are drawn as edge triangles (view only).

    Args:
        ax: Target axes.
        cf: The channel.
        models: Models drawn.
        idx: Electrodes of the group, shape [n].
        title: Panel title, or None.
        y_key: :func:`style.axis_label` key of the response axis, or None for no y label.
    """
    x_fc = cf.origins + 1                                                    # [K] target window of each forecast
    off_lo, off_hi = style.DRIFT_OFFSCALE_MARKERS
    centre = {m: _nanmean(cf.mean[m][:, idx], 1) for m in models}            # [K]
    band_lo = {m: _nanmean(cf.lo[m][:, idx], 1) for m in models}            # [K] mean of the per-electrode bounds
    band_hi = {m: _nanmean(cf.hi[m][:, idx], 1) for m in models}            # [K]
    gt = _nanmean(cf.gt[:, idx], 1)                                          # [S]
    tw = truth_by_window(cf)                                                 # [S, E] or None
    truth = None if tw is None else _nanmean(tw[:, idx], 1)                 # [S]
    meas = _nanmean(cf.measured[:, idx], 1)                                  # [S]
    shown = np.concatenate([gt[np.isfinite(gt)]] + [v[np.isfinite(v)] for v in centre.values()]
                           + ([] if truth is None else [truth[np.isfinite(truth)]]))
    lo, hi = float(shown.min()), float(shown.max())
    pad = style.DRIFT_ILLUSTRATION_YPAD * (hi - lo if hi > lo else max(abs(hi), 1.0))
    ylo, yhi = lo - pad, hi + pad
    for m in models:
        ax.fill_between(x_fc, band_lo[m], band_hi[m], color=style.model_color(m), alpha=style.BAND_ALPHA / 2, lw=0)
        ax.plot(x_fc, centre[m], **style.plot_kwargs(m, markersize=style.MARKER_SIZE * 0.7, label="_nolegend_"))
    ax.plot(cf.windows, gt, color=style.CALIBRATION_TARGET_COLOR, lw=style.LINE_WIDTH, ls="--", zorder=3)
    if truth is not None:
        ax.plot(cf.windows, truth, color=style.DRIFT_TRUTH_COLOR, ls=style.DRIFT_TRUTH_LINESTYLE,
                lw=style.LINE_WIDTH * style.DRIFT_TRUTH_LINE_WIDTH_FACTOR, zorder=4)
    inside = np.isfinite(meas) & (meas >= ylo) & (meas <= yhi)
    ax.plot(cf.windows[inside], meas[inside], "o", color=style.OUTLINE_COLOR, ms=style.MARKER_SIZE, zorder=5)
    above, below = np.isfinite(meas) & (meas > yhi), np.isfinite(meas) & (meas < ylo)
    for out_of_range, edge, marker in ((above, yhi, off_hi), (below, ylo, off_lo)):
        if out_of_range.any():          # an empty clip_on=False line makes constrained layout collapse the axes
            ax.plot(cf.windows[out_of_range], np.full(out_of_range.sum(), edge), marker, color=style.OUTLINE_COLOR,
                    ms=style.MARKER_SIZE + 1, clip_on=False, zorder=5)
    ax.set_ylim(ylo, yhi)
    ax.set_xlim(cf.windows.min() - 0.5, cf.windows.max() + 0.5)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    if title is not None:
        ax.set_title(title)
    ax.set_xlabel(style.axis_label("window"))
    style.set_integer_xaxis(ax)
    if y_key is not None:
        ax.set_ylabel(style.axis_label(y_key))


def _map_row(
    axes: Sequence[mpl.axes.Axes],
    cf: ChannelForecast,
    models: Sequence[str],
    k: int,
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
    x_axis: str = "window",
) -> mpl.cm.ScalarMappable:
    """One row of maps for origin ``k``.

    ``x_axis='window'``: measured in window ``k + 1``, window ground truth, each model's mean over its target
    stimulations (grey where an electrode was not a target), the data seen. ``x_axis='stimulation'`` (user,
    2026-12-02): the data seen through stimulation ``T``, the ground truth, then each model's full predicted-mean map at
    ``t = T + 1`` (``cf.grid_mean``: every electrode, the map the pick is the argmax of); labels in stimulations.

    Args:
        axes: ``3 + len(models)`` axes per window, ``2 + len(models)`` on the stimulation index.
        cf: The channel.
        models: Models drawn.
        k: The origin (a value of ``cf.origins``); the maps are for window ``k + 1``.
        cmap: Colormap (NaN drawn in the colormap's bad colour).
        norm: Shared colour normalisation.
        x_axis: ``'window'`` or ``'stimulation'`` (the keys of :data:`style.DRIFT_ILLUSTRATION_X_AXES`).

    Returns:
        The mappable of the last map (for the shared colorbar).

    Raises:
        ValueError: If ``k`` is not an origin of the channel or its target window is missing, or the stimulation-index
            maps are asked of a channel without ``grid_mean``.
    """
    text = style.DRIFT_ILLUSTRATION_TEXT
    ki = int(np.flatnonzero(cf.origins == k)[0]) if k in cf.origins else -1
    ti = int(np.flatnonzero(cf.windows == k + 1)[0]) if (k + 1) in cf.windows else -1
    if ki < 0 or ti < 0:
        raise ValueError(f"{cf.implant}/{cf.muscle}: origin {k} or its target window {k + 1} is not in the channel")
    gt_row = cf.gt[ti]                                                       # [E]
    star = int(np.nanargmax(gt_row)) if np.isfinite(gt_row).any() else None
    centre = (k + 1) * cf.window                                             # T + 1, the ground truth's centre
    lo, hi = max(0, centre - cf.gt_half_width), centre + cf.gt_half_width    # stimulation indices
    gt_panel = (text["map_gt"].format(lo=lo, hi=hi), gt_row, None)
    on_index = x_axis == "stimulation"
    if on_index and cf.grid_mean is None:
        raise ValueError(f"{cf.implant}/{cf.muscle}: the stimulation-index maps need grid_mean (the run's grid table); "
                         "re-assemble the run's tables")
    model_maps = cf.grid_mean if on_index else cf.mean

    def model_title(m: str) -> str:
        if cf.regret_true is None:
            return text["map_model"].format(model=style.model_label(m), regret=cf.regret[m][ki],
                                            log_score=cf.log_score[m][ki])
        return text["map_model_true"].format(model=style.model_label(m), regret=cf.regret[m][ki],
                                             regret_true=cf.regret_true[m][ki], log_score=cf.log_score[m][ki])

    models_panels = [(model_title(m), model_maps[m][ki], m) for m in models]
    # Synthetic channels: the exact truth next to the window ground truth -- at T + 1 on the stimulation index (the
    # map each pick is scored against), averaged over the target window otherwise (as the measured and model maps).
    truth_panels: list[tuple[str, np.ndarray, str | None]] = []
    if cf.truth is not None:
        if on_index:
            truth_row = cf.truth[min(centre, cf.truth.shape[0] - 1)]                                 # [E]
            truth_panels = [(text["map_truth_stimulation"].format(t1=centre), truth_row, _TRUTH)]
        else:
            truth_panels = [(text["map_truth_window"].format(window=k + 1), truth_by_window(cf)[ti], _TRUTH)]
    panels: list[tuple[str, np.ndarray, str | None]]
    if on_index:
        panels = [(text["map_seen_stimulation"].format(t=centre - 1), cf.seen[ki], None), gt_panel, *truth_panels,
                  *models_panels]
    else:
        panels = [(text["map_measured"].format(window=k + 1, n=int(np.isfinite(cf.measured[ti]).sum())),
                   cf.measured[ti], None), gt_panel, *truth_panels, *models_panels,
                  (text["map_seen"].format(k=k), cf.seen[ki], None)]
    outline = [patheffects.withStroke(linewidth=style.LINE_WIDTH * 3.0, foreground=style.OUTLINE_COLOR)]
    width, height = (int(v) + 1 for v in cf.xy.max(axis=0))
    mesh = None
    for ax, (title, values, model) in zip(axes, panels):
        mesh = ax.pcolormesh(np.arange(width + 1) - 0.5, np.arange(height + 1) - 0.5, _grid_image(values, cf.xy),
                             cmap=cmap, norm=norm)
        ax.set_box_aspect(height / width)
        if model == _TRUTH:                                                  # the truth map marks its own best
            best = int(np.argmax(values))
            ax.scatter([cf.xy[best, 0]], [cf.xy[best, 1]], marker=style.DRIFT_MAP_TRUE_BEST_MARKER,
                       s=style.DRIFT_MAP_TRUE_BEST_SIZE, facecolors="white", edgecolors=style.OUTLINE_COLOR,
                       linewidths=style.REFERENCE_LINE_WIDTH, zorder=4)
            model = None
        elif star is not None:
            ax.scatter([cf.xy[star, 0]], [cf.xy[star, 1]], marker="*", s=style.DRIFT_MAP_STAR_SIZE,
                       facecolors="white", edgecolors=style.OUTLINE_COLOR, linewidths=style.REFERENCE_LINE_WIDTH,
                       zorder=4)
        if model is not None:
            pick = int(cf.pick[model][ki])
            ax.scatter([cf.xy[pick, 0]], [cf.xy[pick, 1]], marker="o", s=style.DRIFT_MAP_RING_SIZE,
                       facecolors="none", edgecolors=style.model_color(model), linewidths=style.LINE_WIDTH * 1.4,
                       path_effects=outline, zorder=5)
        ax.set_title(title, fontsize=style.FONT_SIZES["annotation"],
                     color=style.model_color(model) if model is not None else mpl.rcParams["text.color"])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
    row_label = (text["row_label_stimulation"].format(t=centre - 1, t1=centre) if on_index
                 else text["row_label"].format(k=k, window=k + 1))
    axes[0].set_ylabel(row_label, fontsize=style.FONT_SIZES["annotation"])
    return mesh


def plot_channel_illustration(
    cf: ChannelForecast,
    *,
    models: Sequence[str] | None = None,
    map_origins: Sequence[int] | None = None,
    n_top: int = style.DRIFT_ILLUSTRATION_TOP_ELECTRODES,
    unit_scale: bool = style.DRIFT_ILLUSTRATION_UNIT_SCALE,
    x_axis: str = next(iter(style.DRIFT_ILLUSTRATION_X_AXES)),
) -> mpl.figure.Figure:
    """How each model forecasts the next window on one EMG channel (the package's ``forecast_illustration.plot``).

    Top row: the ``n_top`` best electrodes, either on the stimulation index (:func:`draw_hit_track`: every measured
    response, each model's forecast mean and central predictive interval at the stimulations it forecast, the origins)
    or one point per window (:func:`draw_forecast_track`, plus the mean of the ``n_top``), with the window ground truth.
    Below, two rows of electrode maps at an early and at the last origin on one colour scale (:func:`_map_row`): per
    window, measured, window ground truth, each model's forecast over its targets, the data seen, then a caption; on
    the stimulation index (user, 2026-12-02), the data seen, the ground truth and each model's full predicted-mean map
    at ``T + 1``, without caption. A star marks the ground-truth best electrode, a ring each model's pick.

    Args:
        cf: The channel's data.
        models: Models drawn; default :data:`style.DRIFT_ILLUSTRATION_MODELS`. Models absent from ``cf`` are dropped.
        map_origins: The origins of the two map rows; default an early one (a fraction of the way through the origins,
            :data:`style.DRIFT_ILLUSTRATION_EARLY_FRACTION`) and the last.
        n_top: Number of best electrodes in the top row (at most ``len(style.DRIFT_ILLUSTRATION_TOP_TITLES)``).
        unit_scale: Draw responses on the channel's 0-1 scale (:func:`unit_scaled`) instead of raw EMG.
        x_axis: Top row on the stimulation index (``'stimulation'``) or per window (``'window'``); the keys of
            :data:`style.DRIFT_ILLUSTRATION_X_AXES`.

    Returns:
        The figure.

    Raises:
        ValueError: If none of ``models`` is in ``cf``, ``n_top`` or ``x_axis`` is out of range, or a map origin is not
            an origin.
    """
    y_key = "emg_response_unit" if unit_scale else "emg_response"
    if unit_scale:
        cf = unit_scaled(cf)
    wanted = list(style.DRIFT_ILLUSTRATION_MODELS if models is None else models)
    drawn = [m for m in wanted if m in cf.mean]
    if not drawn:
        raise ValueError(f"{cf.implant}/{cf.muscle}: none of {wanted} was run; available {sorted(cf.mean)}")
    if not 1 <= n_top <= len(style.DRIFT_ILLUSTRATION_TOP_TITLES):
        raise ValueError(f"n_top must be in [1, {len(style.DRIFT_ILLUSTRATION_TOP_TITLES)}], got {n_top}")
    if x_axis not in style.DRIFT_ILLUSTRATION_X_AXES:
        raise ValueError(f"x_axis must be one of {sorted(style.DRIFT_ILLUSTRATION_X_AXES)}, got {x_axis!r}")
    ks = [int(v) for v in cf.origins]
    rows = list(map_origins) if map_origins is not None else \
        [ks[int(len(ks) * style.DRIFT_ILLUSTRATION_EARLY_FRACTION)], ks[-1]]
    ranked = np.argsort(-np.nan_to_num(_nanmean(cf.gt, 0), nan=-np.inf), kind="stable")   # [E]
    finite_gt = cf.gt[np.isfinite(cf.gt)]
    if finite_gt.size == 0:
        raise ValueError(f"{cf.implant}/{cf.muscle}: the window ground truth is undefined everywhere")
    cmap = mpl.colormaps[style.SEQUENTIAL_CMAP].copy()
    cmap.set_bad(style.NEUTRAL_GREY)
    norm = mpl.colors.Normalize(vmin=min(0.0, float(finite_gt.min())),
                                vmax=float(np.percentile(finite_gt, style.DRIFT_ILLUSTRATION_VMAX_PERCENTILE)))

    on_index = x_axis == "stimulation"
    n_cols = (2 if on_index else 3) + len(drawn) + (cf.truth is not None)
    style.apply_style()
    w = style.FIG_WIDTHS[style.DRIFT_ILLUSTRATION_WIDTH]
    panel_w = w * (1 - style.DRIFT_ILLUSTRATION_COLORBAR_WIDTH) / n_cols
    footer = style.DRIFT_ILLUSTRATION_LEGEND_FOOTER_HEIGHT if on_index else style.DRIFT_ILLUSTRATION_FOOTER_HEIGHT
    footer += style.DRIFT_ILLUSTRATION_TRUTH_FOOTER_EXTRA if cf.truth is not None else 0.0
    heights = [a * panel_w for a in style.DRIFT_ILLUSTRATION_ROW_ASPECTS[:1]] + \
              [style.DRIFT_ILLUSTRATION_ROW_ASPECTS[1] * panel_w] * len(rows) + [footer]
    fig = plt.figure(figsize=(w, sum(heights) + style.DECORATION_HEIGHT), layout=style.LAYOUT_ENGINE)
    outer = fig.add_gridspec(len(heights), 2, width_ratios=[1.0, style.DRIFT_ILLUSTRATION_COLORBAR_WIDTH],
                             height_ratios=heights)
    n_panels = n_top + (x_axis == "window")
    top = outer[0, 0].subgridspec(1, n_panels)
    _top_row([fig.add_subplot(top[0, i]) for i in range(n_panels)], cf, drawn, ranked, n_top, y_key, x_axis)
    mesh = None
    for r, k in enumerate(rows):
        sub = outer[1 + r, 0].subgridspec(1, n_cols)
        mesh = _map_row([fig.add_subplot(sub[0, c]) for c in range(n_cols)], cf, drawn, k, cmap, norm, x_axis)
    cb = fig.colorbar(mesh, cax=fig.add_subplot(outer[1:1 + len(rows), 1]), extend="max")
    cb.set_label(style.axis_label(y_key))

    text = style.DRIFT_ILLUSTRATION_TEXT
    handles = [_legend_handle("line", text["forecast"].format(model=style.model_label(m), c=100.0 * cf.coverage),
                              **{k: v for k, v in style.plot_kwargs(m, markersize=style.MARKER_SIZE * 0.7).items()
                                 if k != "label"}) for m in drawn]
    handles += [
        _legend_handle("line", text["gt"].format(h=cf.gt_half_width), color=style.CALIBRATION_TARGET_COLOR,
                       lw=style.LINE_WIDTH, ls="--"),
    ]
    if cf.truth is not None:
        handles.append(_legend_handle("line", text["truth"], color=style.DRIFT_TRUTH_COLOR,
                                      lw=style.LINE_WIDTH * style.DRIFT_TRUTH_LINE_WIDTH_FACTOR,
                                      ls=style.DRIFT_TRUTH_LINESTYLE))
    off_lo, off_hi = style.DRIFT_OFFSCALE_MARKERS
    handles += [
        _legend_handle("marker", text["measured"], marker="o", color=style.OUTLINE_COLOR, ms=style.MARKER_SIZE * 0.6),
        _legend_handle("line", text["origin"], color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH),
    ] if x_axis == "stimulation" else [
        _legend_handle("marker", text["measured_window"], marker="o", color=style.OUTLINE_COLOR, ms=style.MARKER_SIZE),
        _legend_handle("marker", text["above"], marker=off_hi, color=style.OUTLINE_COLOR, ms=style.MARKER_SIZE + 1),
        _legend_handle("marker", text["below"], marker=off_lo, color=style.OUTLINE_COLOR, ms=style.MARKER_SIZE + 1),
    ]
    handles += [
        _legend_handle("marker", text["star"], marker="*", markerfacecolor="white",
                       markeredgecolor=style.OUTLINE_COLOR, ms=style.MARKER_SIZE * 2.4),
        _legend_handle("marker", text["ring"], marker="o", markerfacecolor="none",
                       markeredgecolor=style.NEUTRAL_GREY, ms=style.MARKER_SIZE * 2.2),
    ]
    if cf.truth is not None:
        handles.append(_legend_handle("marker", text["diamond"], marker=style.DRIFT_MAP_TRUE_BEST_MARKER,
                                      markerfacecolor="white", markeredgecolor=style.OUTLINE_COLOR,
                                      ms=style.MARKER_SIZE * 1.6))
    foot = fig.add_subplot(outer[-1, :])
    foot.axis("off")
    # Legend and caption sit inside the footer without taking part in the layout (their size would collapse the axes).
    foot.legend(*zip(*handles), loc="upper center", ncol=3, frameon=False,
                fontsize=style.FONT_SIZES["legend"]).set_in_layout(False)
    if not on_index:                    # the stimulation-index view carries no caption (user, 2026-12-02)
        top_note = style.DRIFT_ILLUSTRATION_TOP_NOTE[x_axis].format(w=cf.window)
        caption = textwrap.fill(style.DRIFT_ILLUSTRATION_CAPTION.format(
            top=top_note, h=cf.gt_half_width, w=cf.window, c=100.0 * cf.coverage,
            scale=style.DRIFT_RESPONSE_SCALE_NOTE[unit_scale])
            + ("" if cf.truth is None else " " + style.DRIFT_ILLUSTRATION_TRUTH_NOTE),
            width=style.DRIFT_CAPTION_WRAP_CHARS)
        foot.text(0.0, 0.0, caption, transform=foot.transAxes, ha="left", va="bottom",
                  fontsize=style.FONT_SIZES["annotation"], in_layout=False)
    fig.suptitle(style.DRIFT_FORECAST_VIEW_TITLES["illustration"].format(implant=implant_label(cf.implant),
                                                                           muscle=cf.muscle, w=cf.window))
    return fig


def _grid_width(n_panels: int) -> str:
    """Width token for a row of ``n_panels`` panels (:data:`style.DRIFT_GRID_WIDTHS`; the widest beyond the table)."""
    return style.DRIFT_GRID_WIDTHS.get(n_panels, style.DRIFT_GRID_WIDTHS[max(style.DRIFT_GRID_WIDTHS)])


def _ordered_models(present: Sequence[str], models: Sequence[str] | None) -> list[str]:
    """Models to draw, in :data:`style.DRIFT_MODEL_ORDER` (unknown ones last, sorted)."""
    if models is not None:
        return [m for m in models if m in set(present)]
    known = [m for m in style.DRIFT_MODEL_ORDER if m in set(present)]
    return known + sorted(set(present) - set(known))


def crps_per_range(table: pd.DataFrame, ranges: pd.DataFrame) -> pd.DataFrame:
    """Add ``crps_per_range``: the mean CRPS per forecast target divided by the channel's response range.

    CRPS is in the response's units, so dividing by the channel's range (:func:`response_ranges`) puts every channel
    on the 0-1 scale of the illustrations: 0.02 means a typical forecast is off by 2 % of the channel's range. No
    other model enters, so the value is absolute; the ranking of the models within a channel is unchanged.

    Args:
        table: ``channel_scores`` or ``origins`` (columns ``implant``, ``muscle``, ``crps_sum``, ``n_targets``).
        ranges: :func:`response_ranges` output.

    Returns:
        ``table`` with ``response_range`` and ``crps_per_range`` columns.

    Raises:
        ValueError: If a channel of ``table`` has no range, or a range is not positive.
    """
    keys = ["implant", "muscle"]
    out = table.merge(ranges[keys + ["response_range"]], on=keys, how="left", validate="many_to_one")
    bad = out.loc[~(out["response_range"] > 0), keys].drop_duplicates()
    if not bad.empty:
        raise ValueError(f"no positive response range for {len(bad)} channels, first "
                         f"{bad.iloc[0]['implant']}/{bad.iloc[0]['muscle']}")
    return out.assign(crps_per_range=out["crps_sum"] / out["n_targets"] / out["response_range"])


def response_ranges(trials: pd.DataFrame) -> pd.DataFrame:
    """Per channel, the span of its measured window x electrode means over the whole session.

    The same ``hi - lo`` as :func:`unit_scaled` (the illustrations' 0-1 display map). It uses every window, including
    those after each origin; it rescales a score and decides nothing.

    Args:
        trials: Every trial (columns ``implant, muscle, window, electrode, y``).

    Returns:
        One row per channel: ``implant, muscle, response_range``.

    Raises:
        ValueError: If a response is not finite.
    """
    if not np.isfinite(trials["y"].to_numpy(dtype=float)).all():
        raise ValueError("response_ranges: non-finite responses in the trials")
    means = trials.groupby(["implant", "muscle", "window", "electrode"], sort=False)["y"].mean()
    g = means.groupby(level=[0, 1], sort=False)
    return (g.max() - g.min()).rename("response_range").reset_index()


def plot_forecast_scores(
    channel_scores: pd.DataFrame,
    *,
    models: Sequence[str] | None = None,
    nominal_coverage: float,
    groups: Sequence[tuple[str, Sequence[str]]] | None = None,
) -> mpl.figure.Figure:
    """Per-model strips of every channel's score (the package's ``fig_forecast``): a dot per channel, a bar per model.

    Panels (:data:`style.DRIFT_SCORE_PANELS`): the mean causal-bin log score, the mean relative regret of the picked
    electrode and the central PIT coverage. The bar is the mean over the row's channels. CRPS is drawn in
    :func:`plot_crps_over_session`.

    Args:
        channel_scores: ``channel_scores`` table.
        models: Models in row order; default :data:`style.DRIFT_MODEL_ORDER` filtered to those present.
        nominal_coverage: Nominal central coverage of the PIT panel (the config's ``scores.pit_coverage``).
        groups: One row of panels per ``(name, implants)``, its bars the mean over those implants' channels; default
            one unnamed row of every implant. Synthetic runs put the no-drift scenario in a row of its own.

    Returns:
        The figure.

    Raises:
        ValueError: If a group names no implant of the run.
    """
    table = channel_scores
    order = _ordered_models(list(dict.fromkeys(table["model"])), models)
    all_implants = list(dict.fromkeys(table["implant"]))
    colors = style.implant_colors(all_implants)
    rows = [("", all_implants)] if groups is None else [(n, [i for i in all_implants if i in set(m)]) for n, m in groups]
    empty = [n for n, m in rows if not m]
    if empty:
        raise ValueError(f"score groups {empty} name no implant of the run ({all_implants})")
    panels = style.DRIFT_SCORE_PANELS
    width = style.FIG_WIDTHS["wide"]
    aspect = len(order) * style.DRIFT_STRIP_ROW_HEIGHT / (width / len(panels))
    fig, axes = style.figure("wide", nrows=len(rows), ncols=len(panels), panel_aspect=aspect, sharey=True,
                             sharex="col", layout=style.LAYOUT_ENGINE, squeeze=False)
    for r, (name, implants) in enumerate(rows):
        _score_row(axes[r], table[table["implant"].isin(implants)], order, implants, colors, nominal_coverage,
                   xlabels=r == len(rows) - 1)
        if name:
            axes[r, 0].set_title(name, loc="left")
    handles = [mpl.lines.Line2D([], [], ls="", marker="o", color=colors[i], ms=style.MARKER_SIZE) for i in all_implants]
    labels = [implant_label(i) for i in all_implants]
    handles.append(mpl.lines.Line2D([], [], color=style.NEUTRAL_GREY, lw=style.LINE_WIDTH * 3))
    labels.append(style.DRIFT_MEAN_BAR_LABEL)
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False,
               fontsize=style.FONT_SIZES["legend"])
    fig.suptitle(style.DRIFT_FORECAST_VIEW_TITLES["scores"])
    return fig


def _score_row(
    axes: Sequence[mpl.axes.Axes],
    table: pd.DataFrame,
    order: Sequence[str],
    implants: Sequence[str],
    colors: Mapping[str, str],
    nominal_coverage: float,
    *,
    xlabels: bool,
) -> None:
    """One row of :func:`plot_forecast_scores`: the score panels over ``table``'s channels.

    Args:
        axes: One axes per :data:`style.DRIFT_SCORE_PANELS` entry.
        table: The row's ``channel_scores`` rows.
        order: Models, top to bottom.
        implants: The row's implants (dot offsets within a model's row).
        colors: Implant -> dot colour (shared by every row).
        nominal_coverage: Nominal central coverage of the PIT panel.
        xlabels: Write the x-axis labels (the bottom row only).
    """
    panels = style.DRIFT_SCORE_PANELS
    for ax, (col, key, ref_value) in zip(axes, panels):
        for i, model in enumerate(order):
            d = table[table["model"] == model]
            for j, implant in enumerate(implants):
                v = d.loc[d["implant"] == implant, col].to_numpy(dtype=float)
                v = v[np.isfinite(v)]
                y = i + (j - (len(implants) - 1) / 2) / max(len(implants), 1) * style.DRIFT_STRIP_DOT_SPREAD * 2
                ax.scatter(v, np.full(v.size, y), s=(style.MARKER_SIZE * 1.1) ** 2, color=colors[implant],
                           alpha=style.DRIFT_STRIP_DOT_ALPHA, lw=0)
            vals = d[col].to_numpy(dtype=float)
            if np.isfinite(vals).any():
                mu = float(np.nanmean(vals))
                ax.plot([mu, mu], [i - style.DRIFT_STRIP_BAR_HALF_HEIGHT, i + style.DRIFT_STRIP_BAR_HALF_HEIGHT],
                        color=style.model_color(model), lw=style.LINE_WIDTH * 3)
                ax.annotate(f"{mu:.3g}", xy=(1.0, i), xycoords=("axes fraction", "data"), xytext=(2, 0),
                            textcoords="offset points", ha="left", va="center", fontsize=style.FONT_SIZES["annotation"])
        if ref_value is not None:
            ax.axvline(ref_value, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, ls=":")
        if col == "pit_coverage":
            ax.axvline(nominal_coverage, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, ls=":")
        if xlabels:
            label = style.axis_label(key)
            ax.set_xlabel(label.format(coverage=nominal_coverage) if "{" in label else label)
        for edge in range(len(order) - 1):
            ax.axhline(edge + 0.5, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, alpha=0.4)
    axes[0].set_yticks(range(len(order)), [style.model_label(m) for m in order])
    axes[0].set_ylim(len(order) - 0.5, -0.5)


def _crps_panels(
    table: pd.DataFrame, ranges: pd.DataFrame, x_col: str, x_key: str, title_key: str, *,
    models: Sequence[str], log_y: bool,
) -> mpl.figure.Figure:
    """One panel per implant: per model, the mean over channels of ``crps_per_range`` against ``x_col``.

    Args:
        table: Rows with ``implant, muscle, model, crps_sum, n_targets`` and ``x_col``.
        ranges: :func:`response_ranges` of the run's channels.
        x_col: Column on the x axis (averaged within each value).
        x_key: :func:`style.axis_label` key of the x axis.
        title_key: Key of :data:`style.DRIFT_FORECAST_VIEW_TITLES`.
        models: Models drawn (those absent from the run are skipped).
        log_y: Log-scale y axis.

    Returns:
        The figure.

    Raises:
        ValueError: If none of ``models`` is in the run.
    """
    o = crps_per_range(table, ranges)
    drawn = [m for m in models if m in set(o["model"])]
    if not drawn:
        raise ValueError(f"none of {list(models)} is in the run")
    implants = list(dict.fromkeys(o["implant"]))
    fig, axes = style.figure(style.DRIFT_SESSION_WIDTH, nrows=1, ncols=len(implants),
                             panel_aspect=style.DRIFT_SESSION_PANEL_ASPECT, sharey=True, layout=style.LAYOUT_ENGINE,
                             squeeze=False)
    for ax, implant in zip(axes[0], implants):
        d = o[o["implant"] == implant]
        for m in drawn:
            per = d[d["model"] == m].groupby(x_col)["crps_per_range"].mean()           # [n_x]
            ax.plot(per.index.to_numpy(), per.to_numpy(), **style.plot_kwargs(m, label=style.model_label(m)))
        if log_y:
            ax.set_yscale("log")
        ax.set_title(style.DRIFT_SESSION_PANEL_TITLE.format(implant=implant_label(implant), n=d["muscle"].nunique()))
        ax.set_xlabel(style.axis_label(x_key))
        style.set_integer_xaxis(ax)
    axes[0, 0].set_ylabel(style.axis_label("crps_per_range"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), style.DRIFT_LEGEND_MAX_COLUMNS + 1),
               frameon=False, fontsize=style.FONT_SIZES["legend"])
    fig.suptitle(style.DRIFT_FORECAST_VIEW_TITLES[title_key])
    return fig


def plot_crps_over_session(
    origins: pd.DataFrame,
    ranges: pd.DataFrame,
    *,
    window: int,
    x_axis: str = "window",
    models: Sequence[str] = style.DRIFT_SESSION_MODELS,
    log_y: bool = style.DRIFT_SESSION_LOG_Y,
) -> mpl.figure.Figure:
    """CRPS of every next-window forecast across the session, one panel per implant (absolute, no reference model).

    Each line is a model; a point is the mean over the implant's channels of the forecast's mean CRPS per target
    divided by the channel's response range (:func:`crps_per_range`), placed at the forecast window (origin + 1,
    ``x_axis='window'``) or at its first target stimulation ``T + 1 = window * (origin + 1)``
    (``x_axis='stimulation'``). The values are the same; only the x unit differs.

    Args:
        origins: ``origins`` table (columns ``implant, muscle, model, origin, n_targets, crps_sum``).
        ranges: :func:`response_ranges` of the run's channels.
        window: The run's ``window`` (stimulations per window).
        x_axis: ``'window'`` or ``'stimulation'`` (the keys of :data:`style.DRIFT_ILLUSTRATION_X_AXES`).
        models: Models drawn (those absent from the run are skipped).
        log_y: Log-scale y axis.

    Returns:
        The figure.

    Raises:
        ValueError: If ``x_axis`` is not a key of :data:`style.DRIFT_ILLUSTRATION_X_AXES`.
    """
    scale = _x_scale(x_axis, window)
    o = origins.assign(_x=(origins["origin"] + 1) * scale)
    key = "forecast_window" if x_axis == "window" else "forecast_stimulation"
    return _crps_panels(o, ranges, "_x", key, "session_crps", models=models, log_y=log_y)


def plot_pit_histograms(pit_hist: pd.DataFrame, *, models: Sequence[str] | None = None) -> mpl.figure.Figure:
    """PIT histograms, one panel per implant (rows) and model (columns); a calibrated forecast is flat at 1.

    Args:
        pit_hist: ``pit_hist`` table (columns ``implant``, ``model``, ``bin``, ``count``, ``n``).
        models: Models in column order; default :data:`style.DRIFT_MODEL_ORDER` filtered to those present.

    Returns:
        The figure.
    """
    order = _ordered_models(list(dict.fromkeys(pit_hist["model"])), models)
    implants = list(dict.fromkeys(pit_hist["implant"]))
    fig, axes = style.figure("wide", nrows=len(implants), ncols=len(order), panel_aspect=style.DRIFT_PIT_PANEL_ASPECT,
                             sharex=True, sharey=True, layout=style.LAYOUT_ENGINE, squeeze=False)
    for r, implant in enumerate(implants):
        for c, model in enumerate(order):
            ax = axes[r, c]
            d = pit_hist[(pit_hist["implant"] == implant) & (pit_hist["model"] == model)].sort_values("bin")
            if len(d):
                n_bins = len(d)
                ax.bar((d["bin"].to_numpy() + 0.5) / n_bins, d["count"].to_numpy() / d["n"].to_numpy() * n_bins,
                       width=1.0 / n_bins, color=style.model_color(model), lw=0)
            ax.axhline(1.0, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, ls=":")
            if r == 0:
                ax.set_title(style.model_label(model))
            if c == 0:
                ax.set_ylabel(implant_label(implant), fontsize=style.FONT_SIZES["annotation"])
    fig.supxlabel(style.axis_label("pit_bin"), fontsize=style.FONT_SIZES["axis_label"])
    fig.supylabel(style.axis_label("pit_density"), fontsize=style.FONT_SIZES["axis_label"])
    fig.suptitle(style.DRIFT_FORECAST_VIEW_TITLES["pit"])
    return fig


def _regret_line(ax: mpl.axes.Axes, cum: pd.DataFrame, x: np.ndarray, model: str, label: str | None) -> None:
    """Mean over channels of the running regret sums, with a +-1.96 SE band unless the model is band-free.

    Args:
        ax: Target axes.
        cum: Running sums, one column per channel, one row per x value (NaN where a channel has no such forecast).
        x: X positions of the rows, shape [rows].
        model: Model key.
        label: Legend label, or None.
    """
    n = cum.notna().sum(axis=1)                                                 # [rows] channels at each x
    mu = cum.mean(axis=1)
    ax.plot(x, mu.to_numpy(), **style.plot_kwargs(model, marker="", markersize=0, label=label))
    if model in style.DRIFT_REGRET_NO_BAND_MODELS or cum.shape[1] < 2:
        return
    se = style.DRIFT_SE_BAND_MULTIPLE * cum.std(axis=1, ddof=1) / np.sqrt(n)
    ax.fill_between(x, (mu - se).to_numpy(), (mu + se).to_numpy(),
                    color=style.model_color(model), alpha=style.BAND_ALPHA / 2, lw=0)


def _x_scale(x_axis: str, window: int) -> int:
    """Stimulations per x unit of a per-origin figure: 1 on the window axis, ``window`` on the stimulation index.

    Args:
        x_axis: ``'window'`` or ``'stimulation'`` (the keys of :data:`style.DRIFT_ILLUSTRATION_X_AXES`).
        window: The run's ``window``.

    Returns:
        The multiplier of ``origin + 1``.

    Raises:
        ValueError: On an unknown ``x_axis`` or a non-positive ``window``.
    """
    if x_axis not in style.DRIFT_ILLUSTRATION_X_AXES:
        raise ValueError(f"x_axis must be one of {sorted(style.DRIFT_ILLUSTRATION_X_AXES)}, got {x_axis!r}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    return 1 if x_axis == "window" else int(window)


def plot_cumulative_regret(
    origins: pd.DataFrame,
    *,
    window: int,
    x_axis: str = "window",
    models: Sequence[str] | None = None,
    pooled_min_fraction: float = style.DRIFT_POOLED_MIN_FRACTION,
    regret_col: str = "regret_rel",
    pooled: tuple[str, Sequence[str]] | None = None,
    groups: Sequence[tuple[str, Sequence[str]]] | None = None,
) -> mpl.figure.Figure:
    """Cumulative relative regret of the picked electrode over the forecast windows: one panel per implant, then all.

    The regret is that of a recommendation, not of a delivered stimulation: each origin's pick is scored against the
    window ground truth and never changes what is stimulated next (the session's schedule is fixed). The running sum
    adds one pick per origin, i.e. one every ``window`` stimulations. On ``x_axis='stimulation'`` each pick sits at its
    first target stimulation ``T + 1 = window * (origin + 1)``; the curves are those of ``x_axis='window'`` relabelled.

    Per implant, the line is the mean over the implant's channels of each channel's running sum of the per-origin
    relative regret against the forecast window, the band +-1.96 SE over channels (omitted for one channel and for the
    models in :data:`style.DRIFT_REGRET_NO_BAND_MODELS`). The last panel pools every channel of every implant, aligned
    on the forecast number (1 = a channel's first forecast), as the package's "all channels" panel; it is drawn while
    at least ``pooled_min_fraction`` of the channels have that many forecasts; on the stimulation index it is aligned
    on ``T + 1`` itself (the same thing while every channel's origins start at the same window). A pick without a
    ground truth (NaN regret in the tables) adds :data:`style.DRIFT_REGRET_UNDEFINED_VALUE` (the worst value, the
    package's rule) to the running sum; each panel counts such picks.

    Args:
        origins: ``origins`` table (columns ``implant``, ``muscle``, ``model``, ``origin``, ``regret_rel``).
        window: The run's ``window`` (stimulations per window).
        x_axis: ``'window'`` or ``'stimulation'`` (the keys of :data:`style.DRIFT_ILLUSTRATION_X_AXES`).
        models: Models drawn; default :data:`style.DRIFT_MODEL_ORDER` filtered to those present.
        pooled_min_fraction: Smallest fraction of channels that must reach a forecast number for the pooled panel.
        regret_col: The ``origins`` column summed: ``'regret_rel'`` (the window ground truth) or, on synthetic runs,
            ``'regret_true'`` (the exact truth at ``T + 1``; 2026-12-08), which also switches the title and y label.
        pooled: ``(name, implants)`` pooled in the last panel; default every implant, unnamed. Synthetic runs pool the
            drift scenarios only, so the no-drift scenario is reported apart.
        groups: ``[(name, implants), ...]``: draw only pooled panels, one per group, in this order, and no per-implant
            panel (``pooled`` is then ignored). The synthetic true-regret figure pools every drift scenario in one panel
            and the no-drift scenario in another (user, 2026-12-08).

    Returns:
        The figure.

    Raises:
        ValueError: If ``pooled_min_fraction`` is not in (0, 1], on an unknown ``x_axis``, if ``regret_col`` is not a
            column of ``origins``, or if ``pooled`` or a group names no implant of ``origins``.
    """
    if not 0.0 < pooled_min_fraction <= 1.0:
        raise ValueError(f"pooled_min_fraction must be in (0, 1], got {pooled_min_fraction}")
    if regret_col not in origins.columns:
        raise ValueError(f"origins has no column {regret_col!r}")
    view, y_key = ("regret", "cum_regret_rel") if regret_col == "regret_rel" else ("regret_true", "cum_regret_true")
    scale = _x_scale(x_axis, window)
    on_window = x_axis == "window"
    order = _ordered_models(list(dict.fromkeys(origins["model"])), models)
    implants = list(dict.fromkeys(origins["implant"]))
    per_implant = [] if groups is not None else implants
    pools: list[tuple[str | None, Sequence[str]]] = (list(groups) if groups is not None
                                                     else [(None, implants) if pooled is None else pooled])
    n_panels = len(per_implant) + len(pools)
    fig, axes = style.figure(style.DRIFT_REGRET_WIDTH, nrows=1, ncols=n_panels,
                             panel_aspect=style.DRIFT_REGRET_PANEL_ASPECT, layout=style.LAYOUT_ENGINE, squeeze=False)
    d_all = origins[origins["model"].isin(order)].assign(channel=lambda f: f["implant"] + "|" + f["muscle"])
    for ax, implant in zip(axes[0], per_implant):
        d = d_all[d_all["implant"] == implant]
        for model in order:
            piv = d[d["model"] == model].pivot(index="origin", columns="muscle", values=regret_col).sort_index()
            cum = piv.fillna(style.DRIFT_REGRET_UNDEFINED_VALUE).cumsum()      # [K, channels]
            _regret_line(ax, cum, (piv.index.to_numpy() + 1) * scale, model, style.model_label(model))
        ax.set_title(f"{implant_label(implant)} ({d['muscle'].nunique()} channels)")
        ax.set_xlabel(style.axis_label("forecast_window" if on_window else "forecast_stimulation"))
        style.set_integer_xaxis(ax)
        _undefined_note(ax, d, regret_col)
    for ax, (name, members) in zip(axes[0, len(per_implant):], pools):
        d_pool = d_all[d_all["implant"].isin(list(members))]
        if d_pool.empty:
            raise ValueError(f"pooled implants {list(members)} are not in origins ({implants})")
        n_channels = d_pool["channel"].nunique()
        for model in order:
            dm = d_pool[d_pool["model"] == model].sort_values("origin")
            dm = dm.assign(k=dm.groupby("channel").cumcount() + 1 if on_window else (dm["origin"] + 1) * scale,
                           cum=dm[regret_col].fillna(style.DRIFT_REGRET_UNDEFINED_VALUE).groupby(dm["channel"]).cumsum())
            piv = dm.pivot(index="k", columns="channel", values="cum").sort_index()  # [k, channels], NaN past its end
            keep = piv.notna().sum(axis=1) >= pooled_min_fraction * n_channels
            _regret_line(ax, piv[keep], piv.index.to_numpy()[keep.to_numpy()], model,
                         style.model_label(model) if not per_implant and ax is axes[0, 0] else None)
        if name is None:
            title = (style.DRIFT_POOLED_TITLE if on_window else style.DRIFT_POOLED_TITLE_STIMULATION).format(
                n=n_channels)
        else:
            title = (style.DRIFT_POOLED_GROUP_TITLE if on_window else style.DRIFT_POOLED_GROUP_TITLE_STIMULATION).format(
                name=name, n=n_channels)
        ax.set_title(title)
        ax.set_xlabel(style.axis_label("forecast_number" if on_window else "forecast_stimulation_pooled").format(
            pct=100.0 * pooled_min_fraction))
        style.set_integer_xaxis(ax)
        _undefined_note(ax, d_pool, regret_col)
    axes[0, 0].set_ylabel(style.axis_label(y_key))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(mpl.patches.Patch(color=style.NEUTRAL_GREY, alpha=style.BAND_ALPHA))
    labels.append(style.DRIFT_SE_BAND_LABEL)
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), style.DRIFT_LEGEND_MAX_COLUMNS),
               frameon=False, fontsize=style.FONT_SIZES["legend"])
    fig.suptitle(style.DRIFT_FORECAST_VIEW_TITLES[view])
    return fig


def _undefined_note(ax: mpl.axes.Axes, d: pd.DataFrame, regret_col: str = "regret_rel") -> None:
    """Count the picks without a ground truth (NaN ``regret_col``) in the panel's corner, if any."""
    n_undefined = int(d[regret_col].isna().sum())
    if n_undefined:
        ax.text(0.02, 0.96, style.DRIFT_REGRET_UNDEFINED_NOTE.format(n=n_undefined), transform=ax.transAxes,
                ha="left", va="top", fontsize=style.FONT_SIZES["annotation"], in_layout=False)


def context_sensitivity_table(channel_scores: pd.DataFrame, ranges: pd.DataFrame) -> pd.DataFrame:
    """Per channel, model and context size: the sensitivity scores, averaged over the Sobol draws.

    Args:
        channel_scores: ``channel_scores`` of a context-sampling run (columns ``sampling``, ``n_per_window``, ``draw``,
            ``crps_sum``, ``n_targets``).
        ranges: :func:`response_ranges` of the run's channels.

    Returns:
        One row per (implant, muscle, model, n_per_window) with ``sampling``, ``n_draws`` and the mean over draws of
        ``crps_per_range`` (:func:`crps_per_range`), ``mean_regret_rel`` and ``pit_coverage``.

    Raises:
        ValueError: If the table has no ``n_per_window`` column (not a context-sampling run).
    """
    if "n_per_window" not in channel_scores:
        raise ValueError("channel_scores has no n_per_window column: not a context-sampling run")
    cs = crps_per_range(channel_scores, ranges)
    cols = ["crps_per_range", "mean_regret_rel", "pit_coverage"]
    out = cs.groupby(["implant", "muscle", "model", "n_per_window"], sort=False).agg(
        sampling=("sampling", "first"), n_draws=("draw", "nunique"), **{c: (c, "mean") for c in cols})
    return out.reset_index()


def sensitivity_x(table: pd.DataFrame, kept: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The x position of each context size: the stimulations it keeps per window, averaged over the drawn channels.

    A sampled size that keeps exactly what the whole array keeps (a block window with no more distinct electrodes than
    ``n``) is the same context as the whole array, so it is dropped and the whole-array point stands for it.

    Args:
        table: :func:`context_sensitivity_table` rows of the drawn channels.
        kept: Stimulations kept per window, columns ``implant``, ``muscle``, ``n_per_window``, ``kept_per_window``
            (mean over windows and draws), with the whole-array rows under the array's electrode count.

    Returns:
        ``(ns, xs)``: the kept ``n_per_window`` keys and their x positions, both sorted by x.

    Raises:
        ValueError: If ``kept`` lacks a (channel, size) of ``table``.
    """
    keys = table[["implant", "muscle", "n_per_window", "sampling"]].drop_duplicates()
    merged = keys.merge(kept, on=["implant", "muscle", "n_per_window"], how="left")
    if merged["kept_per_window"].isna().any():
        missing = merged.loc[merged["kept_per_window"].isna(), ["implant", "muscle", "n_per_window"]]
        raise ValueError(f"kept lacks {len(missing)} (channel, n_per_window) rows, e.g. {missing.iloc[0].tolist()}")
    per_n = merged.groupby("n_per_window").agg(x=("kept_per_window", "mean"), sampling=("sampling", "first"))
    full_x = per_n.loc[per_n["sampling"] == "full", "x"].to_numpy(float)               # [0 or 1]
    same = (per_n["sampling"] != "full") & np.isclose(per_n["x"], full_x[0] if full_x.size else np.nan)
    per_n = per_n[~same].sort_values("x")
    return per_n.index.to_numpy(), per_n["x"].to_numpy(float)


def plot_context_sensitivity(
    channel_scores: pd.DataFrame,
    ranges: pd.DataFrame,
    kept: pd.DataFrame,
    *,
    nominal_coverage: float,
    models: Sequence[str] | None = None,
) -> mpl.figure.Figure:
    """Forecast scores against the stimulations kept per window (context-size sensitivity).

    Panels (:data:`style.DRIFT_SENSITIVITY_PANELS`), all absolute: the mean CRPS per forecast as a fraction of the
    channel's response range, the mean relative regret of the picked electrode and the central PIT coverage. Each
    channel's value is first averaged over the Sobol draws; the line is the mean over channels and the band +-1.96 SE
    over channels (omitted for one channel). Each context size sits at the stimulations it keeps per window
    (:func:`sensitivity_x`); the whole array is the rightmost point.

    Args:
        channel_scores: ``channel_scores`` of a context-sampling run.
        ranges: :func:`response_ranges` of the run's channels.
        kept: Stimulations kept per window per channel and size (see :func:`sensitivity_x`).
        nominal_coverage: Nominal central coverage of the PIT panel.
        models: Models drawn; default :data:`style.DRIFT_MODEL_ORDER` filtered to those present.

    Returns:
        The figure.
    """
    table = context_sensitivity_table(channel_scores, ranges)
    order = _ordered_models(list(dict.fromkeys(table["model"])), models)
    ns, xs = sensitivity_x(table, kept)                                               # [n_sizes], [n_sizes]
    panels = style.DRIFT_SENSITIVITY_PANELS
    fig, axes = style.figure(style.DRIFT_SENSITIVITY_WIDTH, nrows=1, ncols=len(panels),
                             panel_aspect=style.DRIFT_REGRET_PANEL_ASPECT, layout=style.LAYOUT_ENGINE, squeeze=False)
    for ax, panel in zip(axes[0], panels):
        _draw_sensitivity_panel(ax, table, order, ns, xs, panel, nominal_coverage)
    _sensitivity_legend(fig, axes[0])
    implants = ", ".join(implant_label(i) for i in dict.fromkeys(table["implant"]))
    n_draws = int(table.loc[table["sampling"] != "full", "n_draws"].max()) if (table["sampling"] != "full").any() else 0
    fig.suptitle(style.DRIFT_FORECAST_VIEW_TITLES["sensitivity"].format(
        implants=implants, n_channels=len(table[["implant", "muscle"]].drop_duplicates()), n_draws=n_draws))
    return fig


def _draw_sensitivity_panel(
    ax: Any,
    table: pd.DataFrame,
    order: Sequence[str],
    ns: np.ndarray,
    xs: np.ndarray,
    panel: tuple[str, str, float | None],
    nominal_coverage: float,
) -> None:
    """One context-sensitivity panel: per model the mean over channels and a +-1.96 SE band over channels.

    Args:
        ax: Target axes.
        table: :func:`context_sensitivity_table` rows.
        order: Models, in drawing order.
        ns: Context-size keys (``n_per_window``), sorted by x.
        xs: Their x positions (stimulations kept per window), shape [n_sizes].
        panel: ``(column, axis key, reference line or None)`` from :data:`style.DRIFT_SENSITIVITY_PANELS`.
        nominal_coverage: Nominal central PIT coverage (reference line of the coverage panel).
    """
    col, key, ref_value = panel
    for model in order:
        d = table[table["model"] == model]
        piv = d.assign(channel=d["implant"] + "|" + d["muscle"]).pivot(index="n_per_window", columns="channel",
                                                                         values=col)
        piv = piv.reindex(ns)                                                        # [n_sizes, channels]
        if not np.isfinite(piv.to_numpy(dtype=float)).any():
            continue
        mu = piv.mean(axis=1)
        ax.plot(xs, mu.to_numpy(), **style.plot_kwargs(model, label=style.model_label(model)))
        n_ch = piv.notna().sum(axis=1)
        if piv.shape[1] > 1:
            se = style.DRIFT_SE_BAND_MULTIPLE * piv.std(axis=1, ddof=1) / np.sqrt(n_ch)
            ax.fill_between(xs, (mu - se).to_numpy(), (mu + se).to_numpy(), color=style.model_color(model),
                            alpha=style.BAND_ALPHA / 2, lw=0)
    if ref_value is not None:
        ax.axhline(ref_value, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, ls=":")
    if col == "pit_coverage":
        ax.axhline(nominal_coverage, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, ls=":")
    label = style.axis_label(key)
    ax.set_ylabel(label.format(coverage=nominal_coverage) if "{" in label else label)
    ax.set_xlabel(style.axis_label("kept_per_window"))
    ax.set_xlim(left=0)


def _sensitivity_legend(fig: mpl.figure.Figure, axes: Sequence[Any], band_label: str | None = None) -> None:
    """One shared legend below the panels: every model once, then the band's meaning."""
    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    handles.append(mpl.patches.Patch(color=style.NEUTRAL_GREY, alpha=style.BAND_ALPHA))
    labels.append(band_label or style.DRIFT_SE_BAND_LABEL)
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), style.DRIFT_LEGEND_MAX_COLUMNS),
               frameon=False, fontsize=style.FONT_SIZES["legend"])


def latency_by_context(timing: pd.DataFrame, bin_points: int) -> pd.DataFrame:
    """Median and interquartile range of the per-forecast time (fit + predict) per model and context-size bin.

    Args:
        timing: One row per cached forecast cell, columns ``model``, ``n_context``, ``fit_s``, ``predict_s``.
        bin_points: Width of a context-size bin, in stimulations; a bin is drawn at its centre.

    Returns:
        One row per (model, bin): ``context_points`` (bin centre), ``median``, ``q25``, ``q75``, ``n_cells``.

    Raises:
        ValueError: On a non-positive bin width, or a non-finite or negative time.
    """
    if bin_points < 1:
        raise ValueError(f"bin_points must be >= 1, got {bin_points}.")
    t = (timing["fit_s"] + timing["predict_s"]).to_numpy(dtype=float)              # [cells]
    if not np.isfinite(t).all() or (t < 0).any():
        raise ValueError("timing holds non-finite or negative fit_s + predict_s.")
    n = timing["n_context"].to_numpy(dtype=float)                                   # [cells]
    centre = (np.floor(n / bin_points) + 0.5) * bin_points                          # [cells]
    df = pd.DataFrame({"model": timing["model"].to_numpy(), "context_points": centre, "t": t})
    out = df.groupby(["model", "context_points"]).agg(
        median=("t", "median"), q25=("t", lambda v: v.quantile(0.25)), q75=("t", lambda v: v.quantile(0.75)),
        n_cells=("t", "size"))
    return out.reset_index()


def one_device_per_model(timing: pd.DataFrame, device: str) -> pd.DataFrame:
    """Keep, for each model with cells on ``device``, only those cells; a model without any keeps all of its own.

    Args:
        timing: Cell timings with ``model`` and ``device`` columns.
        device: Preferred device (:data:`style.DRIFT_LATENCY_DEVICE`).

    Returns:
        The filtered rows.
    """
    on = timing.groupby("model")["device"].transform(lambda d: (d == device).any())   # [cells] bool
    return timing[~on | (timing["device"] == device)]


def hardware_note(timing: pd.DataFrame, order: Sequence[str]) -> str:
    """The hardware each drawn model's cached timings came from, grouped by identical hardware.

    Args:
        timing: Cell timings with ``model``, ``device``, ``node``, ``cuda_device``, ``cpu`` columns.
        order: Models drawn.

    Returns:
        e.g. ``"TabPFN-2.5 + t, GP drift on OMEN3 NVIDIA GeForce RTX 3060 | Persistence on OMEN3 CPU"``.
    """
    groups: dict[str, list[str]] = {}
    for model in order:
        d = timing[timing["model"] == model]
        if d.empty:
            continue
        parts = []
        for (node, device, gpu), _ in d.groupby(["node", "device", "cuda_device"], dropna=False):
            parts.append(f"{node} {gpu}" if device == "cuda" else f"{node} CPU")
        key = "; ".join(sorted(set(parts)))
        groups.setdefault(key, []).append(style.model_label(model))
    return " | ".join(f"{', '.join(models)} on {hw}" for hw, models in groups.items())


def plot_context_latency(
    channel_scores: pd.DataFrame,
    ranges: pd.DataFrame,
    kept: pd.DataFrame,
    timing: pd.DataFrame,
    *,
    nominal_coverage: float,
    bin_points: int,
    gp_context_cap: int | None = None,
    models: Sequence[str] | None = None,
) -> mpl.figure.Figure:
    """Forecast accuracy and latency against context size (draft, user 2026-12-10).

    (a) The CRPS column of :func:`plot_context_sensitivity` (mean CRPS per forecast / response range against the
    stimulations kept per window). (b) The time each forecast took, fit + predict as recorded in the cell cache, against
    the context size it conditioned on: per model the median over the forecasts of a context-size bin and their
    interquartile band, on a log axis. The cached timings were not measured for a comparison (one device per family, no
    warm-up exclusion), so the panel names the hardware behind every model.

    Args:
        channel_scores: ``channel_scores`` of a context-sampling run.
        ranges: :func:`response_ranges` of the run's channels.
        kept: Stimulations kept per window per channel and size (see :func:`sensitivity_x`).
        timing: One row per forecast cell of the run (``cell_timing`` table of the run).
        nominal_coverage: Nominal central PIT coverage (unused by the CRPS panel; kept for the shared panel helper).
        bin_points: Context-size bin width of panel (b), in stimulations.
        gp_context_cap: The GPs' ``max_context`` (drawn as a reference line: above it they fit a subsample); None = none.
        models: Models drawn; default :data:`style.DRIFT_MODEL_ORDER` filtered to those present.

    Returns:
        The figure.
    """
    table = context_sensitivity_table(channel_scores, ranges)
    order = _ordered_models(list(dict.fromkeys(table["model"])), models)
    ns, xs = sensitivity_x(table, kept)                                               # [n_sizes], [n_sizes]
    fig, axes = style.figure(style.DRIFT_LATENCY_WIDTH, nrows=1, ncols=2,
                             panel_aspect=style.DRIFT_REGRET_PANEL_ASPECT, layout=style.LAYOUT_ENGINE, squeeze=False)
    ax_crps, ax_lat = axes[0]
    _draw_sensitivity_panel(ax_crps, table, order, ns, xs, style.DRIFT_SENSITIVITY_PANELS[0], nominal_coverage)
    ax_crps.set_title(style.DRIFT_LATENCY_TITLES[0])

    timing = one_device_per_model(timing[timing["model"].isin(order)], style.DRIFT_LATENCY_DEVICE)
    lat = latency_by_context(timing, bin_points)
    for model in order:
        d = lat[lat["model"] == model].sort_values("context_points")
        if d.empty:
            continue
        x = d["context_points"].to_numpy(float)                                       # [bins]
        ax_lat.plot(x, d["median"].to_numpy(float), **style.plot_kwargs(model, markevery=style.DRIFT_LATENCY_MARK_EVERY))
        ax_lat.fill_between(x, d["q25"].to_numpy(float), d["q75"].to_numpy(float), color=style.model_color(model),
                            alpha=style.BAND_ALPHA / 2, lw=0)
    if gp_context_cap is not None:
        ax_lat.axvline(gp_context_cap, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, ls=":",
                       label=style.DRIFT_LATENCY_CAP_LABEL.format(cap=int(gp_context_cap)))
    if style.DRIFT_LATENCY_LOG_Y:
        ax_lat.set_yscale("log")
    ax_lat.set_xlabel(style.axis_label("context_points"))
    ax_lat.set_ylabel(style.axis_label("fit_predict_s"))
    ax_lat.set_xlim(left=0)
    ax_lat.set_title(style.DRIFT_LATENCY_TITLES[1])
    _sensitivity_legend(fig, axes[0], band_label=style.DRIFT_LATENCY_BAND_LABEL)
    fig.suptitle(style.DRIFT_LATENCY_SUPTITLE.format(
        n_channels=len(table[["implant", "muscle"]].drop_duplicates()), hardware=hardware_note(timing, order)),
        fontsize=style.FONT_SIZES["legend"])
    return fig
