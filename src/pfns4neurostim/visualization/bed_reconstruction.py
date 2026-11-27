"""Figures of the BED reconstruction runs (Hyp D, task plan Step 10).

* :func:`plot_error_curves` -- error vs queries per (design, reconstructor).
* :func:`plot_reconstruction_illustration` -- how each reconstructor rebuilds one task's response curve(s) from the
  first t queries of a stored design sequence, against the recorded values (one figure per task and design; the data
  are assembled, and the reconstructors refitted, in ``experiments/bed_reconstruction_figures.py``).

Error curves: one panel per reconstructor (colour = the reconstructor, from ``style``), one line per design (linestyle and shade =
the design, :func:`style.series_style`): the median over tasks and reps of a held-out readout at each query count, with
the inter-quartile band. A fixed (P1) design has no query order, so it is drawn as one marker at its size (median, IQR
whiskers). The aggregation is per site set first (each cell's readout), then across cells.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import style

__all__ = ["plot_error_curves", "design_display_label", "ReconSnapshot", "ReconIllustration",
           "plot_reconstruction_illustration", "interval_z",
           "response_reference", "as_percent_of_max"]

#: Quantiles of the band / whiskers around the median.
_IQR: tuple[float, float] = (0.25, 0.75)
#: Legend columns below the panels.
_LEGEND_COLUMNS: int = 2


def design_display_label(label: str) -> str:
    """``max_variance:tabpfn_v2_5`` -> ``max_variance (TabPFN-2.5 design)``; a model-free label is kept."""
    name, _, model = label.partition(":")
    return f"{name} ({style.model_label(model)} design)" if model else name


def plot_error_curves(steps: pd.DataFrame, cells: pd.DataFrame, readout: str, exclude: Sequence[str] = ()):
    """Median (IQR) of ``readout`` vs the number of queries, every reconstructor in one panel (user, 2026-11-27).

    Colour = the reconstructor (its ``style`` colour, shaded per design), linestyle = the design
    (:func:`style.series_style`); a legend entry names both.

    Args:
        steps: ``tables/steps.csv`` of a run.
        cells: ``tables/cells.csv`` of a run (fixed designs: one row per cell).
        readout: Column of ``steps`` to plot (e.g. ``rmse_norm_all``).
        exclude: Reconstructors left out of the figure (``figures.curves_exclude``; their rows stay in the tables).

    Returns:
        The figure.

    Raises:
        KeyError: If ``readout`` is not a column of ``steps``.
        ValueError: If ``exclude`` leaves no reconstructor.
    """
    if readout not in steps.columns:
        raise KeyError(f"readout {readout!r} not in the steps table ({sorted(steps.columns)}).")
    present = set(steps["reconstructor"]) - set(exclude)
    if not present:
        raise ValueError(f"every reconstructor of the run is excluded ({sorted(exclude)}).")
    recons = [r for r in style.MODEL_ORDER if r in present]
    recons += sorted(present - set(recons))
    labels = sorted(steps["design_label"].unique())
    fig, ax = style.figure("onehalf", layout=style.LAYOUT_ENGINE)
    for recon in recons:
        sub = steps[steps["reconstructor"] == recon]
        for label in labels:
            st = style.series_style(recon, label, labels)
            rows = sub[sub["design_label"] == label]
            if rows.empty:
                continue
            name = style.BED_CURVE_LEGEND.format(model=style.model_label(recon), design=design_display_label(label))
            kind = rows["design_kind"].iloc[0]
            if kind == "fixed":
                final = cells[(cells["reconstructor"] == recon) & (cells["design_label"] == label)]
                y = final[f"final_{readout}"].to_numpy(dtype=float)               # [n_cells]
                x = float(np.median(final["n_queries_final"]))
                lo, mid, hi = np.nanquantile(y, [_IQR[0], 0.5, _IQR[1]])
                ax.errorbar([x], [mid], yerr=[[mid - lo], [hi - mid]], color=st.color, marker=st.marker,
                            markersize=style.MARKER_SIZE + 1, linestyle="none", linewidth=style.LINE_WIDTH,
                            label=name)
                continue
            g = rows.groupby("n_queries")[readout]
            q = g.quantile([_IQR[0], 0.5, _IQR[1]]).unstack()                     # [n_steps, 3]
            ax.plot(q.index, q[0.5], color=st.color, linestyle=st.linestyle, linewidth=style.LINE_WIDTH, label=name)
            ax.fill_between(q.index, q[_IQR[0]], q[_IQR[1]], color=st.color, alpha=style.BAND_ALPHA, linewidth=0)
    ax.set_xlabel(style.axis_label("n_queries"))
    ax.set_ylabel(style.axis_label(readout))
    style.set_integer_xaxis(ax)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=min(len(names), _LEGEND_COLUMNS),
               fontsize=style.FONT_SIZES["legend"], frameon=False)
    return fig


# ---------------------------------------------------------------------------
# Reconstruction illustration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReconSnapshot:
    """Every reconstructor's prediction after the first ``t`` queries of one design sequence.

    Shapes: ``G`` dense-grid points of the parent :class:`ReconIllustration`.

    Attributes:
        t: Prefix length (queries so far).
        mean: Per reconstructor, predictive mean on the dense grid (raw units), shape [G].
        std: Per reconstructor, predictive SD on the dense grid (raw units), shape [G].
        rmse: Per reconstructor, RMSE over every site / task target range at this prefix (the primary readout).
        fallback: Per reconstructor, whether the fit fell back to a constant-mean model (comparators only).
    """

    t: int
    mean: Mapping[str, np.ndarray]
    std: Mapping[str, np.ndarray]
    rmse: Mapping[str, float]
    fallback: Mapping[str, bool]


@dataclass(frozen=True)
class ReconIllustration:
    """One task x design sequence to illustrate.

    Shapes: ``S`` sites, ``D`` axes (1 or 2), ``T`` queries in the sequence, ``H`` held-out sites, ``G`` dense points.

    Attributes:
        task_id: Task identifier.
        meta: Task meta (named in the title through :data:`style.BED_ILLUSTRATION_TITLE_KEYS`).
        design_label: Design label (``name`` or ``name:model``).
        rep: Repetition index (-1 for a fixed design).
        axes: Axis names; the x axis is ``axes[0]``, a 2-D task draws one series per level of ``axes[1]``.
        axis_labels: Figure label of each axis, with its unit.
        response_label: Figure label of the response, with its unit.
        X_sites: Site coordinates in raw units, shape [S, D].
        trials: Recorded responses per site (raw units).
        targets: Per-site target (mean of the recorded trials), shape [S].
        held_out: Held-out site indices, shape [H].
        query_sites: Site of every query of the sequence, in order, shape [T].
        query_values: Observed value of every query, shape [T].
        X_dense: Dense prediction grid in raw units, shape [G, D] (2-D: a dense ``axes[0]`` grid at every measured
            level of ``axes[1]``).
        snapshots: The drawn prefixes, ascending t.
        reconstructors: Reconstructors drawn, in drawing order.
        coverage: Nominal central coverage of the bands, or ``None`` for no band.
        online_y: The run's online y scaler (caption).
    """

    task_id: str
    meta: Mapping[str, str]
    design_label: str
    rep: int
    axes: tuple[str, ...]
    axis_labels: tuple[str, ...]
    response_label: str
    X_sites: np.ndarray
    trials: tuple[np.ndarray, ...]
    targets: np.ndarray
    held_out: np.ndarray
    query_sites: np.ndarray
    query_values: np.ndarray
    X_dense: np.ndarray
    snapshots: tuple[ReconSnapshot, ...]
    reconstructors: tuple[str, ...]
    coverage: float | None
    online_y: str

    def __post_init__(self) -> None:
        n_s, n_d, n_g = self.X_sites.shape[0], len(self.axes), self.X_dense.shape[0]
        if self.X_sites.shape != (n_s, n_d) or self.X_dense.shape != (n_g, n_d) or len(self.axis_labels) != n_d:
            raise ValueError(f"{self.task_id}: X_sites {self.X_sites.shape} / X_dense {self.X_dense.shape} / "
                             f"labels {len(self.axis_labels)} do not match {n_d} axes.")
        if self.targets.shape != (n_s,) or len(self.trials) != n_s:
            raise ValueError(f"{self.task_id}: targets / trials do not match {n_s} sites.")
        if self.query_sites.shape != self.query_values.shape:
            raise ValueError(f"{self.task_id}: query sites and values differ in shape.")
        if not self.snapshots:
            raise ValueError(f"{self.task_id}: no snapshot to draw.")
        for snap in self.snapshots:
            if not 1 <= snap.t <= self.query_sites.size:
                raise ValueError(f"{self.task_id}: snapshot t={snap.t} outside [1, {self.query_sites.size}].")
            for r in self.reconstructors:
                if np.shape(snap.mean[r]) != (n_g,) or np.shape(snap.std[r]) != (n_g,):
                    raise ValueError(f"{self.task_id}: {r} at t={snap.t} is not on the {n_g}-point grid.")
        if self.coverage is not None and not 0.0 < self.coverage < 1.0:
            raise ValueError(f"{self.task_id}: coverage must be in (0, 1) or None, got {self.coverage!r}.")

    @property
    def title_task(self) -> str:
        """The task named by its meta (subject, channel, condition, ...), or its id."""
        parts = [str(self.meta[k]) for k in style.BED_ILLUSTRATION_TITLE_KEYS if k in self.meta]
        return " | ".join(parts) if parts else self.task_id


def interval_z(coverage: float) -> float:
    """Standard-normal quantile of a central ``coverage`` interval (``0.8`` -> 1.2816)."""
    return float(stats.norm.ppf(0.5 + 0.5 * float(coverage)))


def _illustration_width(n_cols: int) -> float:
    """Figure width (inches) for ``n_cols`` snapshot columns (:data:`style.BED_ILLUSTRATION_WIDTHS`, else ``full``)."""
    token = style.BED_ILLUSTRATION_WIDTHS.get(n_cols, "full")
    return style.FIG_WIDTHS[token]


def _y_range(ill: ReconIllustration) -> tuple[float, float]:
    """Shared y limits: the recorded values and targets plus :data:`style.BED_ILLUSTRATION_YPAD` of their span."""
    shown = np.concatenate([np.concatenate([np.asarray(t, dtype=float) for t in ill.trials]), ill.targets])
    lo, hi = float(shown.min()), float(shown.max())
    pad = style.BED_ILLUSTRATION_YPAD * (hi - lo if hi > lo else max(abs(hi), 1.0))
    return lo - pad, hi + pad


def _fallback_suffix(snap: ReconSnapshot, model: str) -> str:
    """The fallback mark of ``model``'s score text at this snapshot (empty when it did not fall back)."""
    return style.BED_ILLUSTRATION_TEXT["fallback"] if snap.fallback.get(model, False) else ""


def response_reference(ill: ReconIllustration) -> float:
    """The task's largest recorded response (raw units): 100 % of the illustration's y axis.

    Raises:
        ValueError: If it is not positive (a percentage of it would flip or blow up the curve).
    """
    ref = float(max(np.max(np.asarray(t, dtype=float)) for t in ill.trials))
    if not ref > 0.0:
        raise ValueError(f"{ill.task_id}: largest recorded response {ref!r} is not positive; cannot draw % of max.")
    return ref


def as_percent_of_max(ill: ReconIllustration) -> ReconIllustration:
    """Copy of ``ill`` with every response (trials, targets, queries, predictive means and SDs) in % of
    :func:`response_reference` (view only; the nRMSE scores are unit-free and unchanged)."""
    k = style.BED_ILLUSTRATION_PERCENT / response_reference(ill)
    snaps = tuple(replace(s, mean={m: np.asarray(v, dtype=float) * k for m, v in s.mean.items()},
                          std={m: np.asarray(v, dtype=float) * k for m, v in s.std.items()}) for s in ill.snapshots)
    return replace(ill, trials=tuple(np.asarray(t, dtype=float) * k for t in ill.trials), targets=ill.targets * k,
                   query_values=ill.query_values * k, snapshots=snaps,
                   response_label=style.BED_ILLUSTRATION_RESPONSE_LABEL)


def _caption(ill: ReconIllustration, width: float, ref: float, unit: str) -> str:
    """Footer caption, wrapped for a figure ``width`` inches wide (SVG text cannot wrap itself)."""
    band = "" if ill.coverage is None else style.BED_ILLUSTRATION_BAND_NOTE.format(
        z=interval_z(ill.coverage), c=100.0 * ill.coverage)
    any_fallback = any(v for snap in ill.snapshots for v in snap.fallback.values())
    text = style.BED_ILLUSTRATION_CAPTION.format(
        design=design_display_label(ill.design_label), scaler=ill.online_y, band=band, ref=ref, unit=unit,
        fallback=style.BED_ILLUSTRATION_FALLBACK_NOTE if any_fallback else "")
    return textwrap.fill(text, width=int(width * style.BED_ILLUSTRATION_CAPTION_CHARS_PER_INCH))


def _marker_handle(label: str, **kw: object) -> tuple[mpl.lines.Line2D, str]:
    """A marker-only legend entry ``(handle, label)``; ``kw`` are ``Line2D`` properties."""
    return mpl.lines.Line2D([], [], linestyle="", **kw), label


def _common_handles(ill: ReconIllustration, trial_color: str, target_color: str, ring: bool
                    ) -> list[tuple[mpl.artist.Artist, str]]:
    """Legend entries shared by both layouts: recorded trials, target, queried, held out, band."""
    text, ms = style.BED_ILLUSTRATION_TEXT, style.MARKER_SIZE
    handles = [
        _marker_handle(text["trials"], marker="o", color=trial_color, alpha=style.BED_ILLUSTRATION_TRIAL_ALPHA,
                       ms=ms * style.BED_ILLUSTRATION_TRIAL_SIZE),
        (mpl.lines.Line2D([], [], color=target_color, ls=style.BED_ILLUSTRATION_TARGET_LINESTYLE,
                          lw=style.LINE_WIDTH), text["target"]),
        _marker_handle(text["queried"], marker=style.BED_ILLUSTRATION_QUERY_MARKER,
                       markerfacecolor="none" if ring else style.BED_ILLUSTRATION_QUERY_COLOR,
                       markeredgecolor=style.BED_ILLUSTRATION_QUERY_COLOR,
                       ms=ms * (style.BED_ILLUSTRATION_RING_SIZE if ring else style.BED_ILLUSTRATION_QUERY_SIZE)),
    ]
    if ill.held_out.size:                                  # held_out.fraction 0 (NINDS, hbMEP): no held-out entry
        handles.append(_marker_handle(text["held_out"], marker=style.BED_ILLUSTRATION_HELD_MARKER,
                                      markerfacecolor="none", markeredgecolor=style.OUTLINE_COLOR,
                                      ms=ms * style.BED_ILLUSTRATION_HELD_SIZE))
    if ill.coverage is not None:
        handles.append((mpl.patches.Patch(color=style.NEUTRAL_GREY, alpha=style.BAND_ALPHA, lw=0),
                        text["band"].format(c=100.0 * ill.coverage, z=interval_z(ill.coverage))))
    return handles


def _draw_held_out(ax: mpl.axes.Axes, x: np.ndarray, y: np.ndarray) -> None:
    """Open diamonds on the held-out sites' targets."""
    ax.plot(x, y, linestyle="", marker=style.BED_ILLUSTRATION_HELD_MARKER, markerfacecolor="none",
            markeredgecolor=style.OUTLINE_COLOR, ms=style.MARKER_SIZE * style.BED_ILLUSTRATION_HELD_SIZE,
            markeredgewidth=style.REFERENCE_LINE_WIDTH * style.BED_ILLUSTRATION_EDGE_WIDTH, zorder=6)


def _panel_1d(ax: mpl.axes.Axes, ill: ReconIllustration, snap: ReconSnapshot, z: float | None) -> None:
    """One snapshot of a 1-D task: trials, target, held-out, queried so far, each reconstructor's mean (+ band)."""
    x_sites = ill.X_sites[:, 0]                                                        # [S]
    xd = ill.X_dense[:, 0]                                                             # [G]
    ms = style.MARKER_SIZE
    for i, tr in enumerate(ill.trials):
        ax.plot(np.full(len(tr), x_sites[i]), tr, linestyle="", marker="o", color=style.BED_ILLUSTRATION_TRIAL_COLOR,
                alpha=style.BED_ILLUSTRATION_TRIAL_ALPHA, ms=ms * style.BED_ILLUSTRATION_TRIAL_SIZE, mew=0, zorder=1)
    order = np.argsort(x_sites, kind="stable")                                         # [S]
    ax.plot(x_sites[order], ill.targets[order], color=style.BED_ILLUSTRATION_TARGET_COLOR,
            ls=style.BED_ILLUSTRATION_TARGET_LINESTYLE, lw=style.LINE_WIDTH, zorder=2)
    for model in ill.reconstructors:
        mean, std = np.asarray(snap.mean[model]), np.asarray(snap.std[model])         # [G], [G]
        color = style.model_color(model)
        if z is not None:
            ax.fill_between(xd, mean - z * std, mean + z * std, color=color, alpha=style.BAND_ALPHA, lw=0, zorder=3)
        ax.plot(xd, mean, **style.plot_kwargs(model, marker="", label="_nolegend_"))
    _draw_held_out(ax, x_sites[ill.held_out], ill.targets[ill.held_out])
    q = slice(0, snap.t)
    ax.plot(x_sites[ill.query_sites[q]], ill.query_values[q], linestyle="", marker=style.BED_ILLUSTRATION_QUERY_MARKER,
            color=style.BED_ILLUSTRATION_QUERY_COLOR, ms=ms * style.BED_ILLUSTRATION_QUERY_SIZE, zorder=7)
    text = style.BED_ILLUSTRATION_TEXT
    lines = [(text["score_header"], mpl.rcParams["text.color"])]
    lines += [(text["score"].format(model=style.model_label(m), rmse=snap.rmse[m]) + _fallback_suffix(snap, m),
               style.model_color(m)) for m in ill.reconstructors]
    for k, (line, color) in enumerate(lines):
        ax.text(style.BED_ILLUSTRATION_TEXT_INSET, 1.0 - style.BED_ILLUSTRATION_TEXT_INSET
                - k * style.BED_ILLUSTRATION_SCORE_LINE_STEP, line, transform=ax.transAxes, ha="left", va="top",
                color=color, fontsize=style.FONT_SIZES["annotation"], zorder=8, bbox=_TEXT_BOX)


#: Background of the in-panel score text (white, no edge, a small pad).
_TEXT_BOX: dict[str, object] = {"facecolor": "white", "edgecolor": "none", "pad": 0.5,
                                "alpha": style.BED_ILLUSTRATION_TEXT_BOX_ALPHA}


def _level_colors(n: int) -> list[str]:
    """``n`` colours of :data:`style.LEVEL_CMAP` over :data:`style.BED_LEVEL_COLOR_RANGE` (the screening palette)."""
    cmap = mpl.colormaps[style.LEVEL_CMAP]
    return [mpl.colors.to_hex(cmap(x)) for x in np.linspace(*style.BED_LEVEL_COLOR_RANGE, max(n, 1))]


def _panel_2d(ax: mpl.axes.Axes, ill: ReconIllustration, snap: ReconSnapshot, model: str | None,
              levels: np.ndarray, colors: Sequence[str], z: float | None) -> None:
    """One snapshot of a 2-D task: the measured row (``model=None``) or one reconstructor's row.

    Both draw, per level of ``axes[1]``, held-out diamonds and rings on the sites queried so far. The measured row adds
    every recorded trial and the target (dashed, level colour); a model row adds its predictive mean on the dense grid
    (solid, level colour), its band when ``z`` is given, and the targets as small points.
    """
    ms = style.MARKER_SIZE
    queried = np.zeros(ill.X_sites.shape[0], dtype=bool)                              # [S]
    queried[ill.query_sites[: snap.t]] = True
    for level, color in zip(levels, colors):
        at = np.flatnonzero(ill.X_sites[:, 1] == level)                                # [n_l]
        at = at[np.argsort(ill.X_sites[at, 0], kind="stable")]
        x = ill.X_sites[at, 0]                                                         # [n_l]
        if model is None:
            for i in at:
                tr = np.asarray(ill.trials[i])
                ax.plot(np.full(tr.size, ill.X_sites[i, 0]), tr, linestyle="", marker="o", color=color,
                        alpha=style.BED_ILLUSTRATION_TRIAL_ALPHA, ms=ms * style.BED_ILLUSTRATION_TRIAL_SIZE, mew=0,
                        zorder=1)
            ax.plot(x, ill.targets[at], color=color, ls=style.BED_ILLUSTRATION_TARGET_LINESTYLE, lw=style.LINE_WIDTH,
                    zorder=2)
        else:
            dense = np.flatnonzero(ill.X_dense[:, 1] == level)                         # [g_l]
            xd = ill.X_dense[dense, 0]                                                 # [g_l]
            mean, std = np.asarray(snap.mean[model])[dense], np.asarray(snap.std[model])[dense]   # [g_l], [g_l]
            if z is not None:
                ax.fill_between(xd, mean - z * std, mean + z * std, color=color, alpha=style.BAND_ALPHA, lw=0,
                                zorder=1)
            ax.plot(xd, mean, color=color, lw=style.LINE_WIDTH, ls="-", zorder=3)
            ax.plot(x, ill.targets[at], linestyle="", marker="o", color=color,
                    ms=ms * style.BED_ILLUSTRATION_TRIAL_SIZE, alpha=style.BED_ILLUSTRATION_TRIAL_ALPHA, mew=0,
                    zorder=2)
        q = at[queried[at]]
        ax.plot(ill.X_sites[q, 0], ill.targets[q], linestyle="", marker=style.BED_ILLUSTRATION_QUERY_MARKER,
                markerfacecolor="none", markeredgecolor=style.BED_ILLUSTRATION_QUERY_COLOR,
                ms=ms * style.BED_ILLUSTRATION_RING_SIZE,
                mew=style.REFERENCE_LINE_WIDTH * style.BED_ILLUSTRATION_EDGE_WIDTH, zorder=6)
    _draw_held_out(ax, ill.X_sites[ill.held_out, 0], ill.targets[ill.held_out])


def plot_reconstruction_illustration(ill: ReconIllustration) -> mpl.figure.Figure:
    """How each reconstructor rebuilds one task's response curve(s) from the first t queries of a design sequence.

    **1-D task** (an I/O curve): one panel per snapshot (columns); every recorded trial (grey points), the per-site
    target (dashed), the queries so far (filled black), the held-out sites (open diamonds) and each reconstructor's
    predictive mean on a dense grid (its style colour and linestyle) with its central band; the held-out nRMSE of
    each reconstructor in the panel's corner.

    **2-D task** (response vs ``axes[0]``, one series per level of ``axes[1]``, colour = level): a first row
    "Measured" (recorded trials and the targets), then one row per reconstructor (its predictive mean per level on a
    dense ``axes[0]`` grid, bands optional, the targets as points); columns = snapshots; queried sites ringed,
    held-out sites as open diamonds.

    Every response is drawn in % of the task's largest recorded response (:func:`as_percent_of_max`). The shared y
    range is the recorded values plus a pad; predictions beyond it are clipped (view only).

    Args:
        ill: The task, sequence and refitted predictions.

    Returns:
        The figure.

    Raises:
        NotImplementedError: For a task with more than two axes.
    """
    n_d = len(ill.axes)
    if n_d > 2:
        raise NotImplementedError(f"{ill.task_id}: reconstruction illustrations draw 1-D and 2-D tasks only "
                                  f"(this one has {n_d} axes: {ill.axes}).")
    style.apply_style()
    ref, unit = response_reference(ill), ill.response_label
    ill = as_percent_of_max(ill)
    n_cols = len(ill.snapshots)
    width = _illustration_width(n_cols)
    total = int(ill.query_sites.size)
    z = None if ill.coverage is None else interval_z(ill.coverage)
    text = style.BED_ILLUSTRATION_TEXT
    if n_d == 1:
        rows, aspect = 1, style.BED_ILLUSTRATION_PANEL_ASPECT_1D
    else:
        rows, aspect = 1 + len(ill.reconstructors), style.BED_ILLUSTRATION_PANEL_ASPECT_2D
    panel_h = width / n_cols * aspect
    levels = np.unique(ill.X_sites[:, -1])                                             # [L] (2-D: series levels)
    colors = _level_colors(levels.size)
    if n_d == 1:
        handles = [(mpl.lines.Line2D([], [], **{k: v for k, v in style.plot_kwargs(m, marker="").items()
                                                 if k != "label"}),
                    text["prediction"].format(model=style.model_label(m))) for m in ill.reconstructors]
        handles += _common_handles(ill, style.BED_ILLUSTRATION_TRIAL_COLOR, style.BED_ILLUSTRATION_TARGET_COLOR,
                                   ring=False)
    else:
        handles = [(mpl.lines.Line2D([], [], color=col, lw=style.LINE_WIDTH),
                    text["level"].format(label=ill.axis_labels[1], value=float(v))) for v, col in zip(levels, colors)]
        handles += _common_handles(ill, style.NEUTRAL_GREY, style.NEUTRAL_GREY, ring=True)
    n_legend_cols = max(1, min(style.BED_ILLUSTRATION_LEGEND_COLUMNS,
                               int(width // style.BED_ILLUSTRATION_LEGEND_COLUMN_WIDTH)))
    n_legend_rows = int(np.ceil(len(handles) / n_legend_cols))
    legend_h = style.BED_ILLUSTRATION_LEGEND_ROW_HEIGHT * n_legend_rows
    caption = _caption(ill, width, ref, unit)
    footer = style.BED_ILLUSTRATION_CAPTION_LINE_HEIGHT * (caption.count("\n") + 1)
    fig = plt.figure(figsize=(width, legend_h + rows * panel_h + footer + style.BED_ILLUSTRATION_TITLE_HEIGHT),
                     layout=style.LAYOUT_ENGINE)
    grid = fig.add_gridspec(rows + 2, n_cols, height_ratios=[legend_h] + [panel_h] * rows + [footer])
    first = None
    axes = np.empty((rows, n_cols), dtype=object)
    for r in range(rows):
        for c in range(n_cols):
            ax = fig.add_subplot(grid[r + 1, c], sharex=first, sharey=first)
            first = first or ax
            axes[r, c] = ax
            if c > 0:
                ax.tick_params(labelleft=False)
    if n_d == 1:
        for c, snap in enumerate(ill.snapshots):
            _panel_1d(axes[0, c], ill, snap, z)
            axes[0, c].set_title(text["snapshot"].format(t=snap.t, total=total))
            axes[0, c].set_xlabel(ill.axis_labels[0])
        axes[0, 0].set_ylabel(ill.response_label)
    else:
        for r, model in enumerate([None, *ill.reconstructors]):
            for c, snap in enumerate(ill.snapshots):
                ax = axes[r, c]
                _panel_2d(ax, ill, snap, model, levels, colors, z)
                if r == 0:
                    ax.set_title(text["snapshot"].format(t=snap.t, total=total))
                else:
                    ax.text(style.BED_ILLUSTRATION_TEXT_INSET, 1.0 - style.BED_ILLUSTRATION_TEXT_INSET,
                            text["row_score"].format(model=style.model_label(model), rmse=snap.rmse[model])
                            + _fallback_suffix(snap, model), transform=ax.transAxes, ha="left", va="top",
                            color=style.model_color(model), fontsize=style.FONT_SIZES["annotation"], zorder=8,
                            bbox=_TEXT_BOX)
                if r == rows - 1:
                    ax.set_xlabel(ill.axis_labels[0])
                else:
                    ax.tick_params(labelbottom=False)
            name = text["measured_row"] if model is None else style.model_label(model)
            axes[r, 0].set_ylabel(name, color=mpl.rcParams["text.color"] if model is None else style.model_color(model))
        fig.supylabel(ill.response_label, fontsize=style.FONT_SIZES["title"])
    first.set_ylim(*_y_range(ill))
    # Legend and caption sit in their own rows without taking part in the layout (their size would collapse the axes).
    head = fig.add_subplot(grid[0, :])
    head.axis("off")
    head.legend(*zip(*handles), loc="center", ncols=n_legend_cols, frameon=False,
                fontsize=style.FONT_SIZES["legend"]).set_in_layout(False)
    foot = fig.add_subplot(grid[-1, :])
    foot.axis("off")
    foot.text(0.0, 1.0, caption, transform=foot.transAxes, ha="left", va="top",
              fontsize=style.FONT_SIZES["annotation"], in_layout=False)
    fig.suptitle(style.BED_ILLUSTRATION_TITLE.format(task=ill.title_task, design=design_display_label(ill.design_label),
                                                     rep=ill.rep if ill.rep >= 0 else text["no_rep"]))
    return fig
