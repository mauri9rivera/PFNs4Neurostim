"""Figures of the synthetic drift benchmark v2 (Hyp E, task-plan Step 18): Stage 1 and the fast / slow tracking run.

Every function takes plain tables or :class:`SeriesForecast` / :class:`LastChange` / :class:`TrackingExample` objects and returns a figure; the
I/O is in ``experiments/drift_sessions_figures.py`` and everything visual comes from :mod:`.style`, which also says whether a
metric is minimised, maximised or has a target (:func:`.style.metric_label`). Descriptive only: no verdict. Intervals are
patient bootstraps without a multiplicity correction. The summaries read regret for the local conditions only (the
pre-registered header: a global operation never moves the best electrode); the illustrations print the regret of every map,
which in the other conditions measures the map estimate, not the tracking of drift.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import style
from .drift_forecast import _ordered_models
from .drift_tracking import _rank_panel, rank_table

__all__ = [
    "SeriesForecast", "LastChange", "TrackingExample", "bootstrap_ci", "plot_forecast_illustration", "plot_last_change",
    "plot_rank_matrix",
    "plot_scores_by_condition", "plot_history_sweep", "plot_history_gain", "plot_pit", "plot_compute_time",
    "plot_tracking_illustration", "plot_tracking_curves", "plot_tracking_delay",
]

_N_BOOT: int = 2000
_BOOT_SEED: int = 42
#: y limits of :func:`plot_history_gain` (a mean outside raises).
_GAIN_LIMITS: tuple[float, float] = (0.6, 1.8)


@dataclass(frozen=True, eq=False)
class SeriesForecast:
    """One patient forecast at several times of its series, for :func:`plot_forecast_illustration`.

    Attributes:
        condition: Condition name.
        muscle: Patient (``draw..``).
        session_length: Stimulations per session (J).
        n_sessions: Sessions of the series.
        truth: Expected response from the first stimulation to the last refit, shape [T + 1, E].
        hits: Stimulations delivered before the last refit: ``t``, ``electrode``, ``y``.
        electrodes: ``(electrode, title)`` of the trace panels.
        tau: Refit times, shape [K].
        shown: Indices of the refits drawn as maps.
        maps: Model -> predicted map at every refit, shape [K, E]; the map rows follow this order.
        regret: Model -> regret of its pick at every refit, shape [K].
        map_error: Model -> relative map error at every refit, shape [K].
    """

    condition: str
    muscle: str
    session_length: int
    n_sessions: int
    truth: np.ndarray
    hits: pd.DataFrame
    electrodes: Sequence[tuple[int, str]]
    tau: np.ndarray
    shown: Sequence[int]
    maps: Mapping[str, np.ndarray]
    regret: Mapping[str, np.ndarray]
    map_error: Mapping[str, np.ndarray]


@dataclass(frozen=True, eq=False)
class LastChange:
    """One patient refitted at a short fixed step around its last change, for :func:`plot_last_change`.

    Attributes:
        condition: Condition name.
        muscle: Patient (``draw..``).
        onset: Time at which the change begins (stimulations from the start of the series).
        duration: Stimulations it takes.
        truth: Expected response from the first to the last refit, shape [W, E].
        hits: Stimulations delivered between them: ``t``, ``electrode``, ``y``.
        electrodes: ``(electrode, title)`` of the trace panels.
        tau: Refit times, shape [K].
        shown: Indices of the refits drawn as maps.
        maps: Model -> predicted map at every refit, shape [K, E]; the map rows follow this order.
        regret: Model -> regret of its pick at every refit, shape [K].
        map_error: Model -> relative map error at every refit, shape [K].
        truth_followed: Share of the change completed by the true map, shape [W].
        followed: Model -> share of the change its map has followed at every refit, shape [K].
    """

    condition: str
    muscle: str
    onset: float
    duration: float
    truth: np.ndarray
    hits: pd.DataFrame
    electrodes: Sequence[tuple[int, str]]
    tau: np.ndarray
    shown: Sequence[int]
    maps: Mapping[str, np.ndarray]
    regret: Mapping[str, np.ndarray]
    map_error: Mapping[str, np.ndarray]
    truth_followed: np.ndarray
    followed: Mapping[str, np.ndarray]


@dataclass(frozen=True, eq=False)
class TrackingExample:
    """One patient x operation at every speed, for :func:`plot_tracking_illustration`.

    Attributes:
        operation: Operation (condition) name.
        muscle: Patient.
        electrodes: ``(electrode, title)`` of the rows.
        truth: Speed -> expected response in the target session, shape [J, E].
        hits: Speed -> target-session stimulations (``j``, ``electrode``, ``y``).
        event: Speed -> ``(onset, completion)`` in stimulations of the session.
        forecasts: ``speed``, ``model``, ``j0``, ``electrode``, ``grid_mean``.
    """

    operation: str
    muscle: str
    electrodes: Sequence[tuple[int, str]]
    truth: Mapping[str, np.ndarray]
    hits: Mapping[str, pd.DataFrame]
    event: Mapping[str, tuple[float, float]]
    forecasts: pd.DataFrame


# -------------------------------------------------------------------------------------------------------------- helpers
def bootstrap_ci(values: np.ndarray) -> tuple[float, float, float]:
    """Mean and 95 % bootstrap interval of the finite values (NaNs when there are none).

    Args:
        values: One value per patient, shape [P].

    Returns:
        ``(mean, low, high)``.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(_BOOT_SEED)
    means = v[rng.integers(0, v.size, (_N_BOOT, v.size))].mean(axis=1)                        # [B]
    return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _label(condition: str) -> str:
    return style.DRIFT_SESSIONS_CONDITION_LABELS[condition]


def _conditions(table: pd.DataFrame) -> list[str]:
    """The table's conditions in display order."""
    present = set(table["condition"])
    return [c for c in style.DRIFT_SESSIONS_CONDITION_LABELS if c in present]


def _model_handles(models: Sequence[str]) -> list[mpl.lines.Line2D]:
    return [mpl.lines.Line2D([], [], **style.plot_kwargs(m)) for m in models]


def _legend(fig: mpl.figure.Figure, handles: Sequence[mpl.artist.Artist], ncol: int = 4) -> None:
    fig.legend(handles=list(handles), loc="outside lower center", ncol=min(ncol, len(handles)), frameon=False,
               fontsize=style.FONT_SIZES["legend"])


def _map(ax: mpl.axes.Axes, values: np.ndarray, norm: mpl.colors.Normalize, title: str, *, best: int,
         pick: int | None) -> mpl.image.AxesImage:
    """Heatmap of one electrode map, a star on the true best electrode and a ring on the model's pick."""
    side = int(round(np.sqrt(values.size)))
    image = ax.imshow(values.reshape(side, side), cmap=style.SEQUENTIAL_CMAP, norm=norm)
    ax.scatter(best % side, best // side, marker="*", s=style.DRIFT_MAP_STAR_SIZE, color="white",
               edgecolor=style.OUTLINE_COLOR, lw=0.6, zorder=4)
    if pick is not None:
        ax.scatter(pick % side, pick // side, marker="o", s=style.DRIFT_MAP_RING_SIZE * 2.2, facecolor="none",
                   edgecolor=style.REFERENCE_FLOOR_COLOR, lw=1.4, zorder=5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=style.FONT_SIZES["tick"])
    return image


def _span(ax: mpl.axes.Axes, event: tuple[float, float] | None) -> None:
    if event is not None:
        ax.axvspan(event[0], event[1], color=style.DRIFT_SESSIONS_EVENT_COLOR, alpha=style.DRIFT_SESSIONS_EVENT_ALPHA,
                   lw=0, zorder=0)


def _event_handles() -> list[mpl.artist.Artist]:
    return [
        mpl.lines.Line2D([], [], color=style.DRIFT_TRUTH_COLOR, lw=style.LINE_WIDTH * style.DRIFT_TRUTH_LINE_WIDTH_FACTOR,
                         label="True expected response"),
        mpl.lines.Line2D([], [], ls="", marker="o", ms=style.MARKER_SIZE * 0.6, color=style.OUTLINE_COLOR,
                         label="Delivered stimulation"),
        mpl.patches.Patch(color=style.DRIFT_SESSIONS_EVENT_COLOR, alpha=style.DRIFT_SESSIONS_EVENT_ALPHA,
                          label="Change in progress"),
    ]


# -------------------------------------------------------------------------------------------------------- illustrations
def _trace(ax: mpl.axes.Axes, sf: SeriesForecast, electrode: int, title: str) -> None:
    """One electrode over the series: truth, delivered stimulations, each model's refits, sessions and map times."""
    last = int(sf.tau[-1])
    for start in range(sf.session_length, last + 1, sf.session_length):
        ax.axvline(start, color=style.DRIFT_SESSIONS_BOUNDARY_COLOR, lw=style.DRIFT_SESSIONS_BOUNDARY_WIDTH,
                   ls=style.DRIFT_SESSIONS_BOUNDARY_LINESTYLE, zorder=0)
    h = sf.hits[sf.hits["electrode"] == electrode]
    ax.plot(h["t"], h["y"], "o", color=style.OUTLINE_COLOR, ms=style.MARKER_SIZE * 0.4, alpha=style.DRIFT_SESSIONS_HIT_ALPHA,
            mew=0, zorder=2)
    ax.plot(np.arange(last + 1), sf.truth[:, electrode], color=style.DRIFT_TRUTH_COLOR,
            lw=style.LINE_WIDTH * style.DRIFT_TRUTH_LINE_WIDTH_FACTOR, zorder=3)
    for m, maps in sf.maps.items():
        ax.plot(sf.tau, maps[:, electrode], **style.plot_kwargs(m, markersize=style.MARKER_SIZE, zorder=5))
    _map_times(ax, sf.tau[list(sf.shown)])
    ax.set_xlim(0, last * (1.0 + style.DRIFT_SESSIONS_TRACE_MARGIN))              # a change at the very end stays visible
    ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
    ax.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_title(title, pad=style.DRIFT_SESSIONS_TRACE_TITLE_PAD)


def _map_rows(top: mpl.figure.SubFigure, truth: np.ndarray, titles: Sequence[str], ill: SeriesForecast | LastChange) -> None:
    """The true map at the shown refits (first row) and each model's map there, on one colour scale.

    Args:
        top: Sub-figure to fill.
        truth: True maps at the shown refits, shape [M, E].
        titles: Title of each column.
        ill: The illustration (its maps, scores and shown refits).

    Raises:
        RuntimeError: If a drawn value is not finite.
    """
    shown = list(ill.shown)
    drawn = np.concatenate([truth, *(maps[shown] for maps in ill.maps.values())])              # [(1 + models) * M, E]
    if not np.isfinite(drawn).all():
        raise RuntimeError(f"{ill.condition}/{ill.muscle}: a map is not finite")
    norm = mpl.colors.Normalize(vmin=0.0, vmax=float(drawn.max()))
    axes = top.subplots(1 + len(ill.maps), len(shown), squeeze=False)
    image = None
    for c, k in enumerate(shown):
        best = int(np.argmax(truth[c]))
        image = _map(axes[0, c], truth[c], norm, titles[c], best=best, pick=None)
        for ax, (m, maps) in zip(axes[1:, c], ill.maps.items()):
            title = (f"{style.metric_label('regret_true', 'Regret')} {ill.regret[m][k]:.2f}, "
                     f"{style.metric_label('map_rmse_rel', 'map error')} {ill.map_error[m][k]:.2f}")
            _map(ax, maps[k], norm, title, best=best, pick=int(np.argmax(maps[k])))
    for ax, name in zip(axes[:, 0], [style.DRIFT_SESSIONS_TRUTH_ROW, *(style.model_label(m) for m in ill.maps)]):
        ax.set_ylabel(name, fontsize=style.FONT_SIZES["title"])
    top.colorbar(image, ax=list(axes.ravel()), label=style.axis_label("response_au"), shrink=0.6,
                 extend="min" if drawn.min() < 0.0 else "neither")


def _illustration_figure(n_models: int, n_traces: int) -> tuple[mpl.figure.Figure, mpl.figure.SubFigure, mpl.figure.SubFigure]:
    """``(figure, map sub-figure, trace sub-figure)`` for one truth row, ``n_models`` map rows and ``n_traces`` trace rows."""
    style.apply_style()
    heights = [style.DRIFT_SESSIONS_MAP_ROW_HEIGHT * (1 + n_models), style.DRIFT_SESSIONS_TRACE_ROW_HEIGHT * n_traces]
    fig = plt.figure(figsize=(style.FIG_WIDTHS["wide"], sum(heights) + 2 * style.DECORATION_HEIGHT),
                     layout=style.LAYOUT_ENGINE)
    top, low = fig.subfigures(2, 1, height_ratios=heights)
    return fig, top, low


def _illustration_handles(models: Sequence[str], extra: Sequence[mpl.artist.Artist]) -> list[mpl.artist.Artist]:
    """Legend of an illustration; ``extra`` goes between the model lines and the map symbols."""
    return _event_handles()[:2] + [
        mpl.lines.Line2D([], [], **style.plot_kwargs(m, label=style.DRIFT_SESSIONS_FORECAST_LABEL.format(
            model=style.model_label(m)))) for m in models] + list(extra) + [
        mpl.lines.Line2D([], [], ls="", label="Time of the maps above", **style.DRIFT_SESSIONS_MAP_TIME_MARKER),
        mpl.lines.Line2D([], [], ls="", marker="*", ms=8, mfc="white", mec=style.OUTLINE_COLOR, label="True best electrode"),
        mpl.lines.Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=style.REFERENCE_FLOOR_COLOR, label="Model's pick")]


def _map_times(ax: mpl.axes.Axes, x: np.ndarray) -> None:
    """Triangles on the top edge at the times of the maps."""
    ax.plot(x, np.ones(len(x)), ls="", transform=ax.get_xaxis_transform(), clip_on=False, zorder=6,
            **style.DRIFT_SESSIONS_MAP_TIME_MARKER)


def plot_last_change(lc: LastChange) -> mpl.figure.Figure:
    """How each model's forecast follows a patient's last change, refit by refit.

    Rows 1 to 1 + models: the true map and each model's map before, during and after the change. Then, against the
    stimulations since the change began: three electrodes (truth, delivered stimulations, forecasts) and the share of the
    change followed by the whole map (0 = old map, 1 = new map).

    Args:
        lc: The patient.

    Returns:
        The figure.

    Raises:
        RuntimeError: If a drawn value is not finite.
        ValueError: If there are not exactly three electrodes.
    """
    if len(lc.electrodes) != 3:
        raise ValueError(f"three electrodes share the grid with the followed-share panel, got {len(lc.electrodes)}")
    fig, top, low = _illustration_figure(len(lc.maps), 2)
    since = lc.tau - lc.onset                                                                  # [K]
    shown = list(lc.shown)
    titles = [style.DRIFT_SESSIONS_CHANGE_MAP_TITLES[int(since[k] >= 0)].format(n=abs(round(since[k]))) for k in shown]
    _map_rows(top, lc.truth[lc.tau[shown] - lc.tau[0]], titles, lc)
    axes = low.subplots(2, 2, sharex=True, squeeze=False)
    x = np.arange(lc.tau[0], lc.tau[-1] + 1) - lc.onset                                        # [W]
    truth_style = {"color": style.DRIFT_TRUTH_COLOR, "lw": style.LINE_WIDTH * style.DRIFT_TRUTH_LINE_WIDTH_FACTOR}
    for ax, (e, title) in zip(axes.ravel(), lc.electrodes):
        h = lc.hits[lc.hits["electrode"] == e]
        ax.plot(h["t"] - lc.onset, h["y"], "o", color=style.OUTLINE_COLOR, ms=style.MARKER_SIZE * 0.6, zorder=6)
        ax.plot(x, lc.truth[:, e], zorder=3, **truth_style)
        for m, maps in lc.maps.items():
            ax.plot(since, maps[:, e], **style.plot_kwargs(m, markersize=style.MARKER_SIZE * 0.7, zorder=5))
        ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
        ax.set_ylabel(style.axis_label("response_au"))
        ax.set_title(title, pad=style.DRIFT_SESSIONS_TRACE_TITLE_PAD)
    share = axes[1, 1]
    share.plot(x, lc.truth_followed, zorder=3, **truth_style)
    for m, v in lc.followed.items():
        share.plot(since, v, **style.plot_kwargs(m, markersize=style.MARKER_SIZE * 0.7, zorder=5))
    for level in (0.0, 1.0):
        _nominal(share, level, "y")
    share.set_ylabel(style.DRIFT_SESSIONS_SHARE_LABEL)
    share.set_title(style.DRIFT_SESSIONS_SHARE_TITLE, pad=style.DRIFT_SESSIONS_TRACE_TITLE_PAD)
    for ax in axes.ravel():
        _span(ax, (0.0, lc.duration))
        _map_times(ax, since[shown])
    for ax in axes[-1]:
        ax.set_xlabel(style.axis_label("since_onset"))
    _legend(fig, _illustration_handles(list(lc.maps), _event_handles()[2:]))
    fig.suptitle(style.DRIFT_SESSIONS_CHANGE_TITLE.format(
        condition=_label(lc.condition), patient=lc.muscle[-2:], duration=round(lc.duration), step=int(lc.tau[1] - lc.tau[0])))
    return fig


def plot_forecast_illustration(sf: SeriesForecast) -> mpl.figure.Figure:
    """The true electrode map at a few times of a patient's series, each model's map there, and four electrodes over time.

    Row 1: the true map. One row per model below: its map predicted from every earlier stimulation, with the regret of its
    pick and its map error. Then the traces: truth, delivered stimulations and each model's forecast at every refit.

    Args:
        sf: The patient.

    Returns:
        The figure.

    Raises:
        RuntimeError: If a drawn value is not finite.
    """
    n_traces = int(np.ceil(len(sf.electrodes) / 2))
    fig, top, low = _illustration_figure(len(sf.maps), n_traces)
    times = [int(sf.tau[k]) for k in sf.shown]
    _map_rows(top, sf.truth[times], [style.DRIFT_SESSIONS_MAP_TITLE.format(
        t=t, session=t // sf.session_length + 1, n=sf.n_sessions) for t in times], sf)
    traces = low.subplots(n_traces, 2, sharex=True, squeeze=False)
    for ax, (e, title) in zip(traces.ravel(), sf.electrodes):
        _trace(ax, sf, e, title)
    for ax in traces.ravel()[len(sf.electrodes):]:
        ax.set_visible(False)
    for ax in traces[:, 0]:
        ax.set_ylabel(style.axis_label("response_au"))
    for ax in traces[-1]:
        ax.set_xlabel(style.axis_label("series_stimulation"))
    boundary = mpl.lines.Line2D([], [], color=style.DRIFT_SESSIONS_BOUNDARY_COLOR, lw=style.DRIFT_SESSIONS_BOUNDARY_WIDTH,
                                ls=style.DRIFT_SESSIONS_BOUNDARY_LINESTYLE, label="Start of a session")
    _legend(fig, _illustration_handles(list(sf.maps), [boundary]))
    fig.suptitle(style.DRIFT_SESSIONS_ILLUSTRATION_TITLE.format(condition=_label(sf.condition), patient=sf.muscle[-2:]))
    return fig


def plot_tracking_illustration(ex: TrackingExample) -> mpl.figure.Figure:
    """The same change made fast and slowly in one patient, and each model's forecast at every refit.

    Args:
        ex: The patient.

    Returns:
        The figure (rows: electrodes, columns: speeds).
    """
    speeds = list(ex.truth)
    models = _ordered_models(list(dict.fromkeys(ex.forecasts["model"])), None)
    fig, axes = style.figure("wide", nrows=len(ex.electrodes), ncols=len(speeds), panel_aspect=0.42, sharex=True,
                             sharey="row", layout=style.LAYOUT_ENGINE, squeeze=False)
    first = int(ex.forecasts["j0"].min())
    for c, speed in enumerate(speeds):
        for r, (e, title) in enumerate(ex.electrodes):
            ax = axes[r, c]
            _span(ax, ex.event[speed])
            h = ex.hits[speed]
            h = h[(h["electrode"] == e) & (h["j"] >= first)]
            ax.plot(h["j"], h["y"], "o", color=style.OUTLINE_COLOR, ms=style.MARKER_SIZE * 0.6, zorder=6)
            truth = ex.truth[speed][:, e]                                                      # [J]
            ax.plot(np.arange(first, truth.size), truth[first:], color=style.DRIFT_TRUTH_COLOR,
                    lw=style.LINE_WIDTH * style.DRIFT_TRUTH_LINE_WIDTH_FACTOR, zorder=5)
            for m in models:
                d = ex.forecasts[(ex.forecasts["speed"] == speed) & (ex.forecasts["model"] == m)
                                 & (ex.forecasts["electrode"] == e)].sort_values("j0")
                ax.plot(d["j0"], d["grid_mean"], **style.plot_kwargs(m, markersize=style.MARKER_SIZE * 0.7))
            if r == 0:
                on, off = ex.event[speed]
                ax.set_title(f"{style.DRIFT_SESSIONS_SPEED_LABELS[speed]} change ({off - on:.0f} stimulations)\n{title}")
            else:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(style.axis_label("response_au"))
            if r == len(ex.electrodes) - 1:
                ax.set_xlabel(style.axis_label("session_stimulation"))
    _legend(fig, _model_handles(models) + _event_handles())
    fig.suptitle(f"{_label(ex.operation)}, patient {ex.muscle[-2:]}: the same change, fast and slow (refit every 64 "
                 "stimulations)")
    return fig


# ------------------------------------------------------------------------------------------------------------- matrices
def _rank_metric_label(key: str) -> str:
    """Name of a rank-matrix column with the direction of its metric."""
    column = {k: col for k, col, _ in style.DRIFT_RANK_METRICS}[key]
    return style.metric_label(column, dict(style.DRIFT_RANK_METRIC_LABELS)[key])


def plot_rank_matrix(cells: pd.DataFrame, *, nominal_coverage: float, history: int) -> mpl.figure.Figure:
    """Forecast rank matrix: mean rank of each model within patient, one panel per condition (1 = best).

    Args:
        cells: One row per patient x model of one history and context rule, with the :data:`style.DRIFT_RANK_METRICS`
            columns, ``implant``, ``muscle`` and ``condition``.
        nominal_coverage: Nominal interval coverage.
        history: Past sessions (title).

    Returns:
        The figure.
    """
    conditions = _conditions(cells)
    style.apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(style.FIG_WIDTHS["wide"], 8.6), layout=style.LAYOUT_ENGINE, squeeze=False)
    image = None
    for i, (ax, cond) in enumerate(zip(axes.ravel(), conditions)):
        table = rank_table(cells[cells["condition"] == cond], nominal_coverage)
        n = table.attrs["n_channels"]
        if cond not in style.DRIFT_SESSIONS_LOCAL:
            table = table.drop(columns="regret")
        image = _rank_panel(ax, table, f"{_label(cond)}\n{n} patients", aspect=style.DRIFT_RANK_CELL_ASPECT)
        ax.set_xticks(range(table.shape[1]), [_rank_metric_label(k) for k in table.columns])
        if i % 3:
            ax.tick_params(labelleft=False)
    for ax in axes.ravel()[len(conditions):]:
        ax.set_visible(False)
    fig.colorbar(image, ax=list(axes.ravel()), label=style.metric_label("mean_rank"), shrink=0.5)
    fig.suptitle(f"Mean rank of each model within patient, {history} past sessions (1 = best; pick regret only where the "
                 "best electrode moves)")
    return fig


# --------------------------------------------------------------------------------------------------------------- scores
def _nominal(ax: mpl.axes.Axes, value: float, axis: str) -> None:
    line = ax.axvline if axis == "x" else ax.axhline
    line(value, color=style.OUTLINE_COLOR, lw=style.REFERENCE_LINE_WIDTH, ls=":", zorder=0)


def plot_scores_by_condition(cells: pd.DataFrame, *, nominal_coverage: float, history: int) -> mpl.figure.Figure:
    """Absolute scores of every model in every condition (mean over patients, bootstrap interval).

    Args:
        cells: One row per patient x model of one history and context rule.
        nominal_coverage: Nominal interval coverage.
        history: Past sessions (title).

    Returns:
        The figure (rows: conditions, columns: scores).
    """
    metrics = ("exp_crps_rel", "map_rmse_rel", "coverage80", "regret_true")
    conditions = _conditions(cells)
    models = _ordered_models(list(dict.fromkeys(cells["model"])), None)
    fig, axes = style.figure("wide", nrows=len(conditions), ncols=len(metrics), panel_aspect=0.55, sharex="col",
                             sharey=True, layout=style.LAYOUT_ENGINE, squeeze=False)
    for r, cond in enumerate(conditions):
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            if metric == "regret_true" and cond not in style.DRIFT_SESSIONS_LOCAL:
                ax.text(0.5, 0.5, "not read:\nbest electrode never moves", transform=ax.transAxes, ha="center",
                        va="center", fontsize=style.FONT_SIZES["annotation"], color=style.NEUTRAL_GREY)
            else:
                for i, m in enumerate(models):
                    v = cells.loc[(cells["condition"] == cond) & (cells["model"] == m), metric].to_numpy(float)
                    mean, lo, hi = bootstrap_ci(v)
                    ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], color=style.model_color(m),
                                marker=style.model_style(m).marker, ms=style.MARKER_SIZE, lw=style.LINE_WIDTH)
            if metric == "coverage80":
                _nominal(ax, nominal_coverage, "x")
            if c == 0:
                ax.set_ylabel(_label(cond))
            if r == len(conditions) - 1:
                ax.set_xlabel(style.metric_label(metric, nominal=nominal_coverage))
    axes[0, 0].set_yticks(range(len(models)), [style.model_label(m) for m in models])
    axes[0, 0].set_ylim(len(models) - 0.5, -0.5)
    for ax in axes[:, 0]:
        ax.set_xlim(left=0.0)
    fig.suptitle(f"Forecast scores with {history} past sessions ({style.DRIFT_SESSIONS_CI_LABEL.lower()})")
    return fig


def _sweep_panel(ax: mpl.axes.Axes, d: pd.DataFrame, metric: str, models: Sequence[str], histories: Sequence[int],
                 log: bool = False) -> None:
    """Mean over patients against the history (evenly spaced), one line per model, bootstrap interval bars."""
    x = np.arange(len(histories), dtype=float)
    offsets = np.linspace(-0.12, 0.12, len(models)) if len(models) > 1 else [0.0]
    for off, m in zip(offsets, models):
        stats = []
        for h in histories:
            v = d.loc[(d["model"] == m) & (d["history"] == h), metric].to_numpy(float)
            stats.append(bootstrap_ci(np.log2(v) if log else v))
        a = np.array(stats)                                                                    # [H, 3]
        a = np.exp2(a) if log else a
        if not np.isfinite(a).any():
            continue
        ax.vlines(x + off, a[:, 1], a[:, 2], color=style.model_color(m), lw=style.LINE_WIDTH * 0.7, alpha=0.6)
        ax.plot(x + off, a[:, 0], **style.plot_kwargs(m, markersize=style.MARKER_SIZE * 0.8))
    ax.set_xticks(x, [str(h) for h in histories])


def _cap_span(ax: mpl.axes.Axes, histories: Sequence[int], cap_from: int) -> None:
    ax.axvspan(list(histories).index(cap_from) - 0.5, len(histories) - 0.5, color=style.NEUTRAL_GREY, alpha=0.12, lw=0,
               zorder=0)


def _cap_handle() -> mpl.artist.Artist:
    return mpl.patches.Patch(color=style.NEUTRAL_GREY, alpha=0.2, label=style.DRIFT_SESSIONS_CAP_LABEL)


def plot_history_sweep(cells: pd.DataFrame, *, nominal_coverage: float, cap_from: int) -> mpl.figure.Figure:
    """Scores against the number of past sessions, per condition (GPs on the ``latest`` rule).

    Args:
        cells: One row per patient x model x history of one context rule.
        nominal_coverage: Nominal interval coverage.
        cap_from: First history at which the GP cap binds for some patients.

    Returns:
        The figure (rows: scores, columns: conditions).
    """
    metrics = ("exp_crps_rel", "map_rmse_rel", "coverage80")
    conditions, histories = _conditions(cells), sorted(cells["history"].unique())
    models = _ordered_models(list(dict.fromkeys(cells["model"])), None)
    fig, axes = style.figure("full", nrows=len(metrics), ncols=len(conditions), panel_aspect=0.95, sharex=True,
                             sharey="row", layout=style.LAYOUT_ENGINE, squeeze=False)
    for r, metric in enumerate(metrics):
        for c, cond in enumerate(conditions):
            ax = axes[r, c]
            _cap_span(ax, histories, cap_from)
            _sweep_panel(ax, cells[cells["condition"] == cond], metric, models, histories)
            if metric == "coverage80":
                _nominal(ax, nominal_coverage, "y")
            if r == 0:
                ax.set_title(_label(cond))
            if c == 0:
                ax.set_ylabel(style.metric_label(metric, nominal=nominal_coverage))
            if r == len(metrics) - 1:
                ax.set_xlabel(style.axis_label("history_sessions"))
    for ax in axes[:2, 0]:
        ax.set_ylim(bottom=0.0)
    _legend(fig, _model_handles(models) + [_cap_handle()])
    fig.suptitle(f"Does a longer history help? ({style.DRIFT_SESSIONS_CI_LABEL.lower()})")
    return fig


def plot_history_gain(cells: pd.DataFrame, *, cap_from: int) -> mpl.figure.Figure:
    """Expected CRPS relative to the same model and patient without any past session (geometric mean, log axis).

    The dotted line repeats TabPFN's curve of the no-drift condition in every panel, so a gain that only drift explains
    shows as a gap to it.

    Args:
        cells: One row per patient x model x history of one context rule, with ``exp_crps_vs_h0``.
        cap_from: First history at which the GP cap binds for some patients.

    Returns:
        The figure (one panel per condition).
    """
    conditions, histories = _conditions(cells), sorted(cells["history"].unique())
    models = _ordered_models(list(dict.fromkeys(cells["model"])), None)
    lead = models[0]
    ref = cells[(cells["condition"] == "null") & (cells["model"] == lead)]
    curve = [np.exp2(np.log2(ref.loc[ref["history"] == h, "exp_crps_vs_h0"]).mean()) for h in histories]
    fig, axes = style.figure("full", ncols=len(conditions), panel_aspect=1.1, sharey=True, layout=style.LAYOUT_ENGINE,
                             squeeze=False)
    for ax, cond in zip(axes[0], conditions):
        _cap_span(ax, histories, cap_from)
        _nominal(ax, 1.0, "y")
        _sweep_panel(ax, cells[cells["condition"] == cond], "exp_crps_vs_h0", models, histories, log=True)
        if cond != "null":
            ax.plot(range(len(histories)), curve, color=style.model_color(lead), ls=":", lw=style.LINE_WIDTH)
        lines = np.concatenate([np.asarray(line.get_ydata(), dtype=float) for line in ax.lines])
        if np.nanmin(lines) < _GAIN_LIMITS[0] or np.nanmax(lines) > _GAIN_LIMITS[1]:
            raise ValueError(f"{cond}: a mean lies outside the axis limits {_GAIN_LIMITS}")
        ax.set_yscale("log", base=2)
        ax.set_ylim(*_GAIN_LIMITS)
        ax.yaxis.set_major_locator(mpl.ticker.FixedLocator([0.7, 0.8, 1.0, 1.25, 1.5, 2.0]))
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_title(_label(cond))
        ax.set_xlabel(style.axis_label("history_sessions"))
    axes[0, 0].set_ylabel(style.metric_label("exp_crps_vs_h0"))
    ref_handle = mpl.lines.Line2D([], [], color=style.model_color(lead), ls=":", lw=style.LINE_WIDTH,
                                  label=style.DRIFT_SESSIONS_NULL_LABEL.format(model=style.model_label(lead)))
    _legend(fig, _model_handles(models) + [_cap_handle(), ref_handle])
    fig.suptitle("What past sessions add (below 1: the past helps)")
    return fig


def plot_pit(obs: pd.DataFrame, *, history: int, n_bins: int = 10) -> mpl.figure.Figure:
    """PIT histogram per condition and model: flat = calibrated, a hump = too wide, raised ends = too narrow.

    Args:
        obs: Forecast rows of one history and context rule: ``condition``, ``model``, ``pit``.
        history: Past sessions (title).
        n_bins: Bins.

    Returns:
        The figure (rows: models, columns: conditions).
    """
    conditions = _conditions(obs)
    models = _ordered_models(list(dict.fromkeys(obs["model"])), None)
    fig, axes = style.figure("full", nrows=len(models), ncols=len(conditions), panel_aspect=0.5, sharex=True, sharey=True,
                             layout=style.LAYOUT_ENGINE, squeeze=False)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for r, m in enumerate(models):
        for c, cond in enumerate(conditions):
            ax = axes[r, c]
            v = obs.loc[(obs["condition"] == cond) & (obs["model"] == m), "pit"].to_numpy(float)
            ax.stairs(np.histogram(v, edges)[0] / v.size * n_bins, edges, fill=True, color=style.model_color(m), alpha=0.7)
            _nominal(ax, 1.0, "y")
            if r == 0:
                ax.set_title(_label(cond))
            if c == 0:
                ax.set_ylabel(style.model_label(m).replace(" (", "\n("))
            if r == len(models) - 1:
                ax.set_xlabel(style.metric_label("pit_histogram"))
    fig.suptitle(f"Calibration, {history} past sessions (density; dotted = calibrated; ends raised = too narrow, hump = "
                 "too wide)")
    return fig


def plot_compute_time(cells: pd.DataFrame, cap: int) -> mpl.figure.Figure:
    """Fit + predict seconds of one forecast against the context size, GPU cells only.

    Args:
        cells: ``model``, ``n_context``, ``seconds`` of the GPU cells.
        cap: GP context cap.

    Returns:
        The figure.
    """
    models = _ordered_models(list(dict.fromkeys(cells["model"])), None)
    fig, ax = style.figure("onehalf", panel_aspect=0.75, layout=style.LAYOUT_ENGINE)
    edges = np.geomspace(cells["n_context"].min(), cells["n_context"].max() * 1.001, 12)
    for m in models:
        d = cells[cells["model"] == m]
        g = d.groupby(np.digitize(d["n_context"], edges))[["n_context", "seconds"]].median()
        ax.plot(g["n_context"], g["seconds"], **style.plot_kwargs(m))
    ax.axvline(cap, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.text(cap * 1.05, 0.4, "GP cap", transform=ax.get_xaxis_transform(), rotation=90, va="bottom",
            color=style.NEUTRAL_GREY, fontsize=style.FONT_SIZES["annotation"])
    ax.set_xlabel(style.axis_label("n_context_points"))
    ax.set_ylabel(style.metric_label("forecast_seconds"))
    _legend(fig, _model_handles(models), ncol=2)
    fig.suptitle("Time per forecast on the RTX 3060\n(median; GPU sometimes shared with another job)")
    return fig


# ------------------------------------------------------------------------------------------------------------- tracking
def plot_tracking_curves(tracking: pd.DataFrame, truth: pd.DataFrame) -> mpl.figure.Figure:
    """Share of the change each model's map has followed, against the stimulations since the change began.

    Args:
        tracking: ``tracking`` table of the run.
        truth: ``operation``, ``speed``, ``since_onset``, ``followed`` of the true map at every stimulation (mean over
            patients).

    Returns:
        The figure (rows: operations, columns: speeds).
    """
    operations = [o for o in style.DRIFT_SESSIONS_LOCAL if o in set(tracking["operation"])]
    speeds = [s for s in style.DRIFT_SESSIONS_SPEED_LABELS if s in set(tracking["speed"])]
    models = _ordered_models(list(dict.fromkeys(tracking["model"])), None)
    fig, axes = style.figure("double", nrows=len(operations), ncols=len(speeds), panel_aspect=0.75, sharex=True,
                             sharey=True, layout=style.LAYOUT_ENGINE, squeeze=False)
    for r, op in enumerate(operations):
        for c, speed in enumerate(speeds):
            ax = axes[r, c]
            d = tracking[(tracking["operation"] == op) & (tracking["speed"] == speed)]
            _span(ax, (0.0, float(d["duration"].iloc[0])))
            t = truth[(truth["operation"] == op) & (truth["speed"] == speed)]
            ax.plot(t["since_onset"], t["followed"], color=style.DRIFT_TRUTH_COLOR,
                    lw=style.LINE_WIDTH * style.DRIFT_TRUTH_LINE_WIDTH_FACTOR)
            for m in models:
                g = d[d["model"] == m].groupby("since_onset")["followed"]
                s = np.array([(x, *bootstrap_ci(v.to_numpy(float))) for x, v in g])            # [K, 4]
                ax.fill_between(s[:, 0], s[:, 2], s[:, 3], color=style.model_color(m), alpha=style.BAND_ALPHA / 2, lw=0)
                ax.plot(s[:, 0], s[:, 1], **style.plot_kwargs(m, markersize=style.MARKER_SIZE * 0.7))
            for level in (0.0, 1.0):
                _nominal(ax, level, "y")
            ax.set_title(f"{_label(op)}, {style.DRIFT_SESSIONS_SPEED_LABELS[speed].lower()} "
                         f"({d['duration'].iloc[0]:.0f} stimulations), {d['muscle'].nunique()} patients")
            if c == 0:
                ax.set_ylabel(style.metric_label("change_followed"))
            if r == len(operations) - 1:
                ax.set_xlabel(style.axis_label("since_onset"))
    _legend(fig, _model_handles(models) + [_event_handles()[0], _event_handles()[2]], ncol=3)
    fig.suptitle("How fast does each model's map follow the same change? (0 = old map, 1 = new map)")
    return fig


def plot_tracking_delay(delays: pd.DataFrame) -> mpl.figure.Figure:
    """Delay of each model behind the truth at half of the change; the two speeds of a patient are joined.

    Args:
        delays: ``delays`` table of the run (NaN: the model never followed half of the change).

    Returns:
        The figure (one panel per operation).
    """
    operations = [o for o in style.DRIFT_SESSIONS_LOCAL if o in set(delays["operation"])]
    speeds = [s for s in style.DRIFT_SESSIONS_SPEED_LABELS if s in set(delays["speed"])]
    models = _ordered_models(list(dict.fromkeys(delays["model"])), None)
    fig, axes = style.figure("double", ncols=len(operations), panel_aspect=0.95, sharey=True, layout=style.LAYOUT_ENGINE,
                             squeeze=False)
    top = float(np.nanmax(delays["delay"])) if delays["delay"].notna().any() else 1.0
    never_y = top * 1.18
    for ax, op in zip(axes[0], operations):
        ticks, names = [], []
        for i, m in enumerate(models):
            xs = [i * (len(speeds) + 1) + k for k in range(len(speeds))]
            wide = delays[(delays["operation"] == op) & (delays["model"] == m)].pivot(
                index="muscle", columns="speed", values="delay")[speeds]
            for row in wide.to_numpy(float):                                                   # [speeds]
                ax.plot(xs, row, color=style.model_color(m), lw=style.REFERENCE_LINE_WIDTH, alpha=0.5, marker="o",
                        ms=style.MARKER_SIZE * 0.6)
            for x, speed in zip(xs, speeds):
                v = wide[speed]
                if v.notna().any():
                    ax.plot([x - 0.3, x + 0.3], [v.median()] * 2, color=style.model_color(m), lw=style.LINE_WIDTH * 2)
                if v.isna().any():
                    ax.text(x, never_y, f"{int(v.isna().sum())}/{len(v)}", ha="center", va="center",
                            fontsize=style.FONT_SIZES["annotation"], color=style.model_color(m))
                ticks.append(x)
                names.append(f"{style.model_label(m)}, {speed}")
        ax.axhline(0.0, color=style.OUTLINE_COLOR, lw=style.REFERENCE_LINE_WIDTH, ls=":")
        ax.set_xticks(ticks, names, rotation=50, ha="right")
        ax.set_title(_label(op))
    axes[0, 0].set_ylabel(style.metric_label("tracking_delay"))
    axes[0, 0].set_ylim(top=top * 1.28)
    fig.suptitle("Tracking delay, fast and slow versions joined per patient\n(bar: median of those that got there; top: "
                 "patients in which the model never followed half)")
    return fig
