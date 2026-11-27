"""Drift-diagnostic figures (Hyp E), drawn from the tables of :mod:`pfns4neurostim.analysis.drift_diagnostics`.

Three figures, inspired by the drift package's dataset-selection panels but descriptive only (no criterion, null band
or decision):

* :func:`plot_response_drift` — gain trajectories, the sweep-by-sweep map-similarity matrix, similarity vs lag;
* :func:`plot_recording_track` — the floor (weakest electrodes) against the gain, the pre-onset SD and slope;
* :func:`plot_sweep_means` — the per-channel sweep-mean heatmap (the package's ``sweep_mean_response``), in a
  configurable row layout;
* :func:`plot_channel_drift` — one EMG channel: its gain against the session (the first row of
  :func:`plot_response_drift`, same axis range) and its own map-similarity matrix (the second row).

Every colour, width, font and axis string comes from :mod:`.style`. Each function returns the figure; the caller
saves it with :func:`style.save_figure` (SVG only).
"""
from __future__ import annotations

from typing import Sequence

import matplotlib as mpl
import numpy as np
import pandas as pd

from . import style

__all__ = ["plot_channel_drift", "plot_recording_track", "plot_response_drift", "plot_sweep_means", "implant_label",
           "rat_of"]

#: Panel height / width of the line rows (wide, short trajectories) and of the matrix row.
_LINE_ASPECT: float = 0.7
_MATRIX_ASPECT: float = 1.0
#: Width of the sweep-mean colorbar column, as a fraction of the heatmap column.
_COLORBAR_WIDTH: float = 0.015


def implant_label(implant: str) -> str:
    """Display name of an implant (style token, else the file stem with spaces).

    Args:
        implant: File stem, e.g. ``'rat3_C4_300uA'``.

    Returns:
        The label.
    """
    return style.DRIFT_IMPLANT_LABELS.get(implant, implant.replace("_", " "))


def rat_of(implant: str) -> str:
    """The animal of an implant: the file stem's first token (``'rat3_C4_300uA'`` -> ``'rat3'``).

    Args:
        implant: File stem.

    Returns:
        The animal id.
    """
    return implant.split("_", 1)[0]


def _time(d: pd.DataFrame) -> str:
    """Axis key of the time unit of ``d``: ``'block'`` for sessions read with the loader's block axis, else ``'sweep'``."""
    return "block" if "time_axis" in d and (d["time_axis"] == "blocks").any() else "sweep"


def _implants(per_sweep: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(per_sweep["implant"]))


def _mark_partial(ax: mpl.axes.Axes, d: pd.DataFrame) -> bool:
    """Shade incomplete sweeps; return whether any was shaded."""
    partial = d.loc[~d["sweep_complete"].astype(bool), "sweep"].unique()
    for s in partial:
        ax.axvspan(s - 0.5, s + 0.5, color=style.NEUTRAL_GREY, alpha=style.BAND_ALPHA, lw=0)
    return len(partial) > 0


def _trajectories(ax: mpl.axes.Axes, d: pd.DataFrame, col: str, *, ylim: tuple[float, float] | None) -> None:
    """Per-channel thin lines and the blue channel mean of ``col`` against sweep, with a note of what is not shown.

    With ``ylim``, the axis range is fixed and values outside it are drawn at the edge (view only): channel lines are
    clipped and counted, an out-of-range mean gets a marker. Undefined (NaN) values are counted, never drawn.

    Args:
        ax: Axes.
        d: Per-sweep rows of one implant (``muscle``, ``sweep`` and ``col`` columns).
        col: Column to draw.
        ylim: Fixed display range, or ``None`` for an automatic one.
    """
    n_undef = int(d[col].isna().sum())
    n_clipped = 0
    for _, dc in d.groupby("muscle", sort=True):
        dc = dc.sort_values("sweep")
        y = dc[col].to_numpy(dtype=float)
        if ylim is not None:
            n_clipped += int(((y < ylim[0]) | (y > ylim[1])).sum())
            y = np.clip(y, *ylim)
        ax.plot(dc["sweep"], y, color=style.NEUTRAL_GREY, alpha=style.FAINT_ALPHA * 3, lw=style.LINE_WIDTH * 0.6)
    m = d.groupby("sweep")[col].mean()
    x, y = m.index.to_numpy(), m.to_numpy(dtype=float)
    if ylim is not None:
        ax.plot(x, np.clip(y, *ylim), color=style.DRIFT_MEAN_COLOR, lw=style.LINE_WIDTH, label=style.DRIFT_MEAN_LABEL)
        for out, edge, marker in ((y < ylim[0], ylim[0], style.DRIFT_OFFSCALE_MARKERS[0]),
                                  (y > ylim[1], ylim[1], style.DRIFT_OFFSCALE_MARKERS[1])):
            if out.any():
                ax.plot(x[out], np.full(out.sum(), edge), marker, color=style.DRIFT_MEAN_COLOR,
                        ms=style.MARKER_SIZE + 1, clip_on=False, label=style.DRIFT_OFFSCALE_LABEL)
        ax.set_ylim(*ylim)
    else:
        ax.plot(x, y, color=style.DRIFT_MEAN_COLOR, lw=style.LINE_WIDTH, label=style.DRIFT_MEAN_LABEL)
    notes = []
    if n_clipped:
        notes.append(style.DRIFT_CLIPPED_NOTE.format(n=n_clipped))
    if n_undef:
        notes.append(style.DRIFT_UNDEFINED_NOTE.format(n=n_undef))
    if notes:
        ax.text(0.98, 0.04, "\n".join(notes), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=style.FONT_SIZES["annotation"], in_layout=False)


def _zero_line(ax: mpl.axes.Axes) -> None:
    ax.axhline(0.0, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, ls=":")


def _legend(fig: mpl.figure.Figure, axes: Sequence[mpl.axes.Axes], partial: bool) -> None:
    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    handles.insert(0, mpl.lines.Line2D([], [], color=style.NEUTRAL_GREY, alpha=style.FAINT_ALPHA * 3,
                                       lw=style.LINE_WIDTH * 0.6))
    labels.insert(0, style.DRIFT_CHANNEL_LABEL)
    if partial:
        handles.append(mpl.patches.Patch(color=style.NEUTRAL_GREY, alpha=style.BAND_ALPHA))
        labels.append(style.DRIFT_PARTIAL_SWEEP_LABEL)
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False,
               fontsize=style.FONT_SIZES["legend"])


def _similarity_matrix(s: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Sweep x sweep similarity (mean over the rows' channels) and the sweeps, from ``map_similarity`` rows."""
    sweeps = np.array(sorted(set(s["sweep_a"]) | set(s["sweep_b"])))
    pos = {v: i for i, v in enumerate(sweeps)}
    mean = s.groupby(["sweep_a", "sweep_b"])["rho"].mean()
    R = np.full((len(sweeps), len(sweeps)), np.nan)                     # [S, S]
    for (a, b), v in mean.items():
        R[pos[a], pos[b]] = R[pos[b], pos[a]] = v
    return R, sweeps


def _draw_similarity(ax: mpl.axes.Axes, R: np.ndarray, sweeps: np.ndarray, unit: str) -> mpl.image.AxesImage:
    image = ax.imshow(R, cmap=mpl.colormaps[style.SEQUENTIAL_CMAP], vmin=-1.0, vmax=1.0, origin="upper",
                      aspect="auto", extent=(sweeps[0] - 0.5, sweeps[-1] + 0.5, sweeps[-1] + 0.5, sweeps[0] - 0.5))
    ax.set_xlabel(style.axis_label(unit))
    style.set_integer_xaxis(ax)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    return image


def plot_channel_drift(per_sweep: pd.DataFrame, sim: pd.DataFrame, implant: str, muscle: str) -> mpl.figure.Figure:
    """One EMG channel: (row 1) its gain against the session, (row 2) its sweep-by-sweep map similarity.

    Row 1 is the first row of :func:`plot_response_drift` for this channel: the same log2 axis range
    (:data:`style.DRIFT_LOG2_YLIM`, values outside drawn at the edge and counted), the implant's other channels faint
    and the implant's channel mean for context. Row 2 is this channel's own similarity matrix (not the implant mean).

    Args:
        per_sweep: ``per_sweep`` table.
        sim: ``map_similarity`` table.
        implant: Implant of the channel.
        muscle: Muscle of the channel.

    Returns:
        The figure.

    Raises:
        ValueError: If the channel is not in ``per_sweep`` or has no map-similarity rows.
    """
    d = per_sweep[per_sweep["implant"] == implant]
    c = d[d["muscle"] == muscle].sort_values("sweep")
    s = sim[(sim["implant"] == implant) & (sim["muscle"] == muscle)]
    if c.empty or s.empty:
        raise ValueError(f"plot_channel_drift: {implant} | {muscle} has no per-sweep or map-similarity rows")
    unit = _time(c)
    style.apply_style()
    w = style.FIG_WIDTHS[style.DRIFT_CHANNEL_FIG_WIDTH]
    a_line, a_mat = style.DRIFT_CHANNEL_ROW_ASPECTS
    fig = mpl.pyplot.figure(figsize=(w, w * (a_line + a_mat) + style.DECORATION_HEIGHT), layout=style.LAYOUT_ENGINE)
    grid = fig.add_gridspec(2, 1, height_ratios=[a_line, a_mat])
    ax = fig.add_subplot(grid[0])
    partial = _mark_partial(ax, d)
    _trajectories(ax, d, "gain_rel", ylim=style.DRIFT_LOG2_YLIM)
    lo, hi = style.DRIFT_LOG2_YLIM
    y = c["gain_rel"].to_numpy(dtype=float)                             # [S]
    ax.plot(c["sweep"], np.clip(y, lo, hi), color=style.DRIFT_THIS_CHANNEL_COLOR, lw=style.LINE_WIDTH * 1.5,
            label=style.DRIFT_THIS_CHANNEL_LABEL, zorder=4)
    for out, edge, marker in ((y < lo, lo, style.DRIFT_OFFSCALE_MARKERS[0]), (y > hi, hi, style.DRIFT_OFFSCALE_MARKERS[1])):
        if out.any():
            ax.plot(c["sweep"].to_numpy()[out], np.full(out.sum(), edge), marker, color=style.DRIFT_THIS_CHANNEL_COLOR,
                    ms=style.MARKER_SIZE + 1, clip_on=False, zorder=5)
    _zero_line(ax)
    ax.set_xlabel(style.axis_label(unit))
    ax.set_ylabel(style.axis_label("gain_rel"))
    style.set_integer_xaxis(ax)
    ax_m = fig.add_subplot(grid[1])
    R, sweeps = _similarity_matrix(s)
    image = _draw_similarity(ax_m, R, sweeps, unit)
    ax_m.set_ylabel(style.axis_label(unit))
    ax_m.set_box_aspect(1.0)
    cb = fig.colorbar(image, ax=ax_m, shrink=0.9, pad=0.02)
    cb.set_label(style.axis_label("map_similarity"))
    style.panel_letters([ax, ax_m])
    _legend(fig, [ax], partial)
    fig.suptitle(style.DRIFT_VIEW_TITLES["channel"].format(implant=implant_label(implant), muscle=muscle))
    return fig


def plot_response_drift(per_sweep: pd.DataFrame, sim: pd.DataFrame, lag: pd.DataFrame) -> mpl.figure.Figure:
    """Response drift: (row 1) gain trajectories, (row 2) map-similarity matrix, (row 3) similarity vs lag.

    Args:
        per_sweep: ``per_sweep`` table.
        sim: ``map_similarity`` table.
        lag: ``similarity_by_lag`` table.

    Returns:
        The figure.
    """
    implants = _implants(per_sweep)
    n = len(implants)
    fig, axes = style.figure("wide", nrows=3, ncols=n, panel_aspect=(2 * _LINE_ASPECT + _MATRIX_ASPECT) / 3,
                             layout=style.LAYOUT_ENGINE, squeeze=False,
                             gridspec_kw={"height_ratios": [_LINE_ASPECT, _MATRIX_ASPECT, _LINE_ASPECT]})
    partial_any = False
    image = None
    for j, implant in enumerate(implants):
        d = per_sweep[per_sweep["implant"] == implant]
        unit = _time(d)
        ax = axes[0, j]
        partial_any |= _mark_partial(ax, d)
        _trajectories(ax, d, "gain_rel", ylim=style.DRIFT_LOG2_YLIM)
        _zero_line(ax)
        ax.set_title(implant_label(implant))
        ax.set_xlabel(style.axis_label(unit))
        style.set_integer_xaxis(ax)

        ax = axes[1, j]
        image = _draw_similarity(ax, *_similarity_matrix(sim[sim["implant"] == implant]), unit)
        ax.set_ylabel(style.axis_label(unit) if j == 0 else "")

        ax = axes[2, j]
        lg = lag[lag["implant"] == implant].rename(columns={"lag": "sweep"})
        _trajectories(ax, lg, "mean_rho", ylim=None)
        _zero_line(ax)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xlabel(style.axis_label(f"{unit}_lag"))
        style.set_integer_xaxis(ax)
    axes[0, 0].set_ylabel(style.axis_label("gain_rel"))
    axes[2, 0].set_ylabel(style.axis_label("map_similarity"))
    if image is not None:
        cb = fig.colorbar(image, ax=list(axes[1, :]), shrink=0.9, pad=0.01)
        cb.set_label(style.axis_label("map_similarity"))
    style.panel_letters([axes[0, 0], axes[1, 0], axes[2, 0]])
    _legend(fig, [axes[0, j] for j in range(n)], partial_any)
    fig.suptitle(style.DRIFT_VIEW_TITLES["response"])
    return fig


def plot_recording_track(per_sweep: pd.DataFrame) -> mpl.figure.Figure:
    """Recording track: (row 1) floor with the gain's channel mean for reference, (row 2) pre-onset SD, (row 3) slope.

    Args:
        per_sweep: ``per_sweep`` table.

    Returns:
        The figure.
    """
    implants = _implants(per_sweep)
    n = len(implants)
    fig, axes = style.figure("wide", nrows=3, ncols=n, panel_aspect=_LINE_ASPECT, layout=style.LAYOUT_ENGINE,
                             squeeze=False)
    partial_any = False
    lo, hi = style.DRIFT_LOG2_YLIM
    for j, implant in enumerate(implants):
        d = per_sweep[per_sweep["implant"] == implant]
        for i, col in enumerate(("floor_rel", "baseline_sd_rel", "baseline_slope_rel")):
            ax = axes[i, j]
            partial_any |= _mark_partial(ax, d)
            fixed = col == "floor_rel"
            _trajectories(ax, d, col, ylim=style.DRIFT_LOG2_YLIM if fixed else None)
            if fixed:
                m = d.groupby("sweep")["gain_rel"].mean()
                ax.plot(m.index, np.clip(m.to_numpy(dtype=float), lo, hi), color=style.OUTLINE_COLOR,
                        lw=style.LINE_WIDTH, ls="--", label=style.DRIFT_GAIN_REFERENCE_LABEL)
            _zero_line(ax)
            ax.set_xlabel(style.axis_label(_time(d)))
            style.set_integer_xaxis(ax)
            if j == 0:
                ax.set_ylabel(style.axis_label(col))
        axes[0, j].set_title(implant_label(implant))
    style.panel_letters([axes[i, 0] for i in range(3)])
    _legend(fig, [axes[0, j] for j in range(n)], partial_any)
    fig.suptitle(style.DRIFT_VIEW_TITLES["recording"])
    return fig


def plot_sweep_means(per_sweep: pd.DataFrame, rows: Sequence[Sequence[str]] | None = None) -> mpl.figure.Figure:
    """Per-channel sweep-mean response heatmaps, arranged in rows of implants.

    Within a row, panel widths are proportional to the implants' sweep counts, so one sweep has the same width
    everywhere in that row. A long session can take a row of its own (rat3 C6 has 40 sweeps, about 3-4x the others).

    Args:
        per_sweep: ``per_sweep`` table.
        rows: Implants of each row, in order; ``None`` puts every implant in one row. Every implant of the table must
            appear exactly once.

    Returns:
        The figure.

    Raises:
        ValueError: If ``rows`` misses an implant of the table, repeats one, or names one the table lacks.
    """
    implants = _implants(per_sweep)
    layout = [list(r) for r in rows] if rows is not None else [implants]
    flat = [i for r in layout for i in r]
    if sorted(flat) != sorted(implants) or len(flat) != len(set(flat)):
        raise ValueError(f"rows {layout} must list each implant of the table exactly once: {implants}")
    n_sweeps = {i: int(per_sweep.loc[per_sweep["implant"] == i, "sweep"].nunique()) for i in implants}
    ncols = max(len(r) for r in layout)
    style.apply_style()
    w = style.FIG_WIDTHS["wide"]
    height = w / ncols * style.DRIFT_HEATMAP_ROW_ASPECT * len(layout) + style.DECORATION_HEIGHT
    fig = mpl.pyplot.figure(figsize=(w, height), layout=style.LAYOUT_ENGINE)
    # One column of implant rows, plus a thin colorbar column spanning every row (a colorbar stolen from axes of
    # nested grids collapses the constrained layout).
    outer = fig.add_gridspec(len(layout), 2, width_ratios=[1.0, _COLORBAR_WIDTH])
    cmap = mpl.colormaps[style.DIVERGING_CMAP]
    clip = style.DRIFT_HEATMAP_CLIP
    image = None
    all_axes: list[mpl.axes.Axes] = []
    for r, row in enumerate(layout):
        inner = outer[r, 0].subgridspec(1, len(row), width_ratios=[n_sweeps[i] for i in row])
        axes = [fig.add_subplot(inner[0, k]) for k in range(len(row))]
        for j, (ax, implant) in enumerate(zip(axes, row)):
            d = per_sweep[per_sweep["implant"] == implant]
            M = d.pivot(index="muscle", columns="sweep", values="sweep_mean_rel").sort_index()   # [C, S]
            image = ax.imshow(M.to_numpy(dtype=float), cmap=cmap, vmin=-clip, vmax=clip, aspect="auto",
                              extent=(M.columns[0] - 0.5, M.columns[-1] + 0.5, len(M) - 0.5, -0.5))
            for s in d.loc[~d["sweep_complete"].astype(bool), "sweep"].unique():
                for edge in (s - 0.5, s + 0.5):
                    ax.axvline(edge, color=style.OUTLINE_COLOR, lw=style.REFERENCE_LINE_WIDTH, ls=":")
            ax.set_yticks(np.arange(len(M)), M.index if j == 0 else [""] * len(M))
            ax.set_title(implant_label(implant))
            ax.set_xlabel(style.axis_label(_time(d)))
            style.set_integer_xaxis(ax)
            if j == 0:
                ax.set_ylabel(style.axis_label("emg_channel"))
            all_axes.append(ax)
    if image is not None:
        cb = fig.colorbar(image, cax=fig.add_subplot(outer[:, 1]), extend="both")
        cb.set_label(style.axis_label("sweep_mean_rel"))
    fig.suptitle(style.DRIFT_VIEW_TITLES["sweep_means"])
    return fig
