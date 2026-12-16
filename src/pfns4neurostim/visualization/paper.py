"""Drawing blocks of the archival-paper figure drafts (research_design section 0 figure plan).

Figures are named by title, never by number. The orchestration (which runs, which channel, which refits) lives in
:mod:`pfns4neurostim.experiments.paper_figures`; this module only draws frames and arrays handed to it:

* :func:`draw_trace_curves` -- a BO outcome (exploration, R^2) against the query count, one line and band per
  (model, acquisition) series, for *NHP exploration and reconstruction* and *Spinal and rat-cortical exploration and
  reconstruction*.
* :func:`draw_trial_strip` / :func:`draw_failure_map` -- the row-1 schematics of *NHP stress regimes (in vivo)*:
  what each knob does to one real channel (K2 / K5: its trials; K6: its electrodes).
* :func:`r2_convergence` / :func:`draw_queries_reach` and their ``draw_*`` -- *Active reconstruction (BED)*: R^2 of
  the reconstructed map over all sites against the query count, and the share of tasks that reached a declared R^2
  threshold (E2) by each query count.
* :func:`draw_convergence` / :func:`draw_paired_median_difference` / :func:`draw_elpd_by_fraction` /
  :func:`draw_elpd_by_system` -- *TabPFN-2.5-RC
  against TabPFN-2.5 on real recruitment curves* and *Active designs with TabPFN-2.5-RC*: any step readout vs queries,
  the median paired difference of two reconstructors with its bootstrap CI, and ELPD against the share of the budget.
* :func:`draw_interaction_curves` -- Watson-style interaction curves (response vs one axis, one line per level of a
  second axis, averaged over the rest).

Every colour, label and size comes from :mod:`pfns4neurostim.visualization.style`.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import matplotlib as mpl
import numpy as np
from matplotlib import patheffects
import pandas as pd

from . import style as S
from . import traces as T

__all__ = [
    "draw_trace_curves",
    "draw_trial_strip",
    "draw_failure_map",
    "r2_convergence",
    "draw_r2_convergence",
    "draw_queries_reach",
    "draw_design_note",
    "draw_convergence",
    "draw_paired_median_difference",
    "draw_elpd_by_fraction",
    "draw_elpd_by_system",
    "draw_interaction_curves",
    "placeholder",
]

#: Keys of a BED convergence / design-effect frame: one row per (task, rep, query count).
_BED_KEYS: tuple[str, ...] = ("task_id", "rep", "n_queries")


def placeholder(ax: Any, text: str) -> None:
    """An empty, frameless panel that says what it is waiting for."""
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=S.DRAFT_STAMP_COLOR,
            fontsize=S.FONT_SIZES["annotation"], wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linestyle(":")
        spine.set_edgecolor(S.DRAFT_STAMP_COLOR)


# ---------------------------------------------------------------------------
# BO outcome curves
# ---------------------------------------------------------------------------
def draw_trace_curves(ax: Any, frame: pd.DataFrame, field: str, series: Sequence[tuple[str, str]]) -> None:
    """One BO outcome against the query count: a line and band per (model, acquisition label) series.

    The summary is :func:`traces._channel_band`'s: repetitions are reduced within a channel first; bounded traces
    (exploration) give the mean with a 95 % CI over channels, heavy-tailed ones (R^2) the median with the IQR. The
    R^2 axis is clipped at :data:`style.R2_AXIS_FLOOR` for display only.

    Args:
        ax: Target axes.
        frame: :func:`traces.load_trace_frame` of a benchmark run.
        field: Trace column (``exploration_per_step`` or ``r2_per_step``).
        series: ``(model, acq_label)`` pairs in drawing order.

    Raises:
        ValueError: If a series has no row in ``frame`` (a typo must not silently drop a model).
    """
    for model, acq_label in series:
        rows = frame[(frame["model"] == model) & (frame["acq_label"] == acq_label)]
        if rows.empty:
            raise ValueError(f"draw_trace_curves: no {model} x {acq_label} rows in the run.")
        band = T._channel_band(rows, field)
        if band is None:
            raise ValueError(f"draw_trace_curves: {model} x {acq_label} has no {field!r} trace.")
        centre, lower, upper, _ = band                                                 # [L] each
        x = int(rows["n_init"].iloc[0]) + np.arange(centre.shape[0])                   # [L]
        st = S.model_style(model)
        ax.plot(x, centre, color=st.color, linestyle=st.linestyle, linewidth=S.LINE_WIDTH, label=st.label,
                zorder=st.zorder)
        ax.fill_between(x, lower, upper, color=st.color, alpha=S.BAND_ALPHA, linewidth=0)
    robust = field in T.HEAVY_TAILED_FIELDS
    key = dict(T.TRACE_PANELS)[field]
    ax.set_xlabel(S.axis_label("budget"))
    ax.set_ylabel(S.axis_label(f"{key}_median" if robust else key))
    if key == "r2":
        ax.set_ylim(bottom=S.R2_AXIS_FLOOR, top=1.0)
    else:
        ax.set_ylim(0.0, 1.0)


# ---------------------------------------------------------------------------
# Stress schematics
# ---------------------------------------------------------------------------
def draw_trial_strip(
    ax: Any,
    y_gt: np.ndarray,
    nominal: np.ndarray,
    stressed: np.ndarray,
    sites: np.ndarray,
    *,
    nominal_label: str,
    stressed_label: str,
    stressed_color: str,
    changed_only: bool,
) -> None:
    """Single trials of a few sites, sorted by their ground truth, before and after a trial-level knob (K2 / K5).

    Each site gets two columns: its nominal trials (grey, left) and its stressed trials (``stressed_color``, right);
    a short black tick marks the site's ground truth. With ``changed_only`` the stressed column shows only the trials
    the knob replaced (K5), so the artefacts stand out.

    Args:
        ax: Target axes.
        y_gt: Ground truth per site, shape [N].
        nominal: Nominal trials, shape [N, R] (NaN = invalid).
        stressed: Stressed trials, shape [N, R].
        sites: Site indices drawn, in display order.
        nominal_label: Legend label of the nominal trials.
        stressed_label: Legend label of the stressed trials.
        stressed_color: Colour of the stressed trials.
        changed_only: Draw only the stressed trials that differ from the nominal ones.
    """
    offset = 0.18
    ms = S.MARKER_SIZE * 0.8
    for k, s in enumerate(sites):
        nom, stv = nominal[s], stressed[s]                                             # [R], [R]
        ok = np.isfinite(nom)
        ax.plot(np.full(ok.sum(), k - offset), nom[ok], ls="", marker="o", ms=ms, mew=0, color=S.NEUTRAL_GREY,
                alpha=0.8, label=nominal_label if k == 0 else "_nolegend_")
        keep = np.isfinite(stv) & ((~np.isclose(stv, nom, equal_nan=False)) if changed_only else True)
        ax.plot(np.full(keep.sum(), k + offset), stv[keep], ls="", marker="o", ms=ms, mew=0, color=stressed_color,
                alpha=0.9, label=stressed_label if k == 0 else "_nolegend_")
        ax.plot([k - 2 * offset, k + 2 * offset], [y_gt[s], y_gt[s]], color=S.OUTLINE_COLOR, lw=S.LINE_WIDTH,
                label=S.axis_label("ground_truth_tick") if k == 0 else "_nolegend_")
    ax.set_xticks([])
    ax.set_xlabel(S.axis_label("sites_by_ground_truth"))
    ax.set_ylabel(S.axis_label("y_gt_z"))


def draw_failure_map(ax: Any, y_gt: np.ndarray, ch2xy: np.ndarray, failure_time: np.ndarray, *,
                     failed_label: str) -> mpl.image.AxesImage:
    """The electrode array coloured by ground truth, failed electrodes crossed out (K6).

    Args:
        ax: Target axes.
        y_gt: Ground truth per electrode, shape [N].
        ch2xy: Integer grid position per electrode, shape [N, 2].
        failure_time: Failure time per electrode as a run fraction, ``inf`` = never fails, shape [N].
        failed_label: Legend label of the crosses.

    Returns:
        The image (for a colour bar).
    """
    xy = ch2xy.astype(int)                                                             # [N, 2]
    grid = np.full(tuple(xy.max(axis=0) + 1), np.nan)                                  # [X, Y]
    grid[xy[:, 0], xy[:, 1]] = y_gt
    im = ax.imshow(grid.T, origin="lower", cmap=S.SEQUENTIAL_CMAP)
    dead = np.isfinite(failure_time)                                                   # [N]
    outline = [patheffects.withStroke(linewidth=S.LINE_WIDTH * 2.5, foreground=S.OUTLINE_COLOR)]
    ax.scatter(xy[dead, 0], xy[dead, 1], marker="x", s=S.MARKER_SIZE * 8, color="white", lw=S.LINE_WIDTH * 1.2,
               path_effects=outline, label=failed_label)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    return im


# ---------------------------------------------------------------------------
# Active reconstruction (BED)
# ---------------------------------------------------------------------------
def _per_task(steps: pd.DataFrame, value: str) -> pd.DataFrame:
    """Reps reduced within a task first (mean), so a task with more reps cannot dominate: ``task_id, n_queries``."""
    return steps.groupby(["task_id", "n_queries"], as_index=False)[value].mean()


def _median_iqr(per_task: pd.DataFrame, value: str) -> pd.DataFrame:
    """Median and IQR over tasks at each query count: ``n_queries, centre, lower, upper, n``."""
    g = per_task.groupby("n_queries")[value]
    return pd.DataFrame({"centre": g.median(), "lower": g.quantile(0.25), "upper": g.quantile(0.75),
                         "n": g.size()}).reset_index()


def r2_convergence(steps: pd.DataFrame, design: str, reconstructor: str, value: str = "r2_all") -> pd.DataFrame:
    """R^2 of the reconstructed map over all sites vs queries: median and IQR over tasks (reps averaged per task).

    Args:
        steps: ``steps.csv`` of a ``bed_reconstruction`` run.
        design: The design (``design`` column, e.g. ``random`` or ``eig_gp``).
        reconstructor: The reconstructor.
        value: Step readout.

    Returns:
        ``n_queries, centre, lower, upper, n``.

    Raises:
        ValueError: If the run has no such (design, reconstructor) rows.
    """
    rows = steps[(steps["design"] == design) & (steps["reconstructor"] == reconstructor)]
    if rows.empty:
        raise ValueError(f"r2_convergence: no {reconstructor} rows on design {design!r}.")
    return _median_iqr(_per_task(rows, value), value)


def _band(ax: Any, summary: pd.DataFrame, *, color: str, linestyle: Any, label: str, zorder: float,
          reference: bool = False, band: bool = True) -> None:
    """Median line and IQR band; a ``reference`` system is lighter and thinner (:data:`style.BED_E2_REFERENCE_ALPHA`)."""
    x = summary["n_queries"].to_numpy(float)                                           # [Q]
    ax.plot(x, summary["centre"], color=color, ls=linestyle, label=label, zorder=zorder,
            lw=S.BED_E2_REFERENCE_WIDTH if reference else S.LINE_WIDTH,
            alpha=S.BED_E2_REFERENCE_ALPHA if reference else 1.0)
    if band:
        ax.fill_between(x, summary["lower"], summary["upper"], color=color, alpha=S.BAND_ALPHA, lw=0)


def draw_r2_convergence(ax: Any, steps: pd.DataFrame, series: Sequence[Mapping[str, Any]], *,
                        floor: float = S.R2_AXIS_FLOOR) -> None:
    """R^2 over all sites vs queries, one line and IQR band per (reconstructor, design) series.

    Args:
        ax: Target axes.
        steps: ``steps.csv`` of one run.
        series: Each ``{reconstructor, design, linestyle, legend}`` plus an optional ``reference`` flag (a reference
            design is drawn lighter and thinner, without a band); colour from the reconstructor.
        floor: Bottom of the y axis (display clip).
    """
    for s in series:
        st = S.model_style(str(s["reconstructor"]))
        ref = bool(s.get("reference", False))
        _band(ax, r2_convergence(steps, str(s["design"]), str(s["reconstructor"])), color=st.color,
              linestyle=s["linestyle"], label=str(s["legend"]), zorder=st.zorder, reference=ref, band=not ref)
    ax.set_ylim(bottom=floor, top=1.0)
    ax.set_xlabel(S.axis_label("n_queries_wrapped"))
    ax.set_ylabel(S.axis_label("r2_all_median"))


def draw_design_note(ax: Any, lines: Sequence[tuple[str, str]]) -> None:
    """Name each surrogate's best own design in the panel, one coloured line per surrogate (bottom right).

    Args:
        ax: Target axes.
        lines: ``(reconstructor, text)`` in drawing order, the first at the bottom.
    """
    x, y = S.PAPER_DESIGN_NOTE_XY
    for i, (recon, text) in enumerate(lines):
        ax.text(x, y + i * S.PAPER_DESIGN_NOTE_LINE_STEP, text, transform=ax.transAxes, ha="right", va="bottom",
                color=S.model_style(recon).color, fontsize=S.FONT_SIZES["annotation"])


def draw_queries_reach(ax: Any, reach: pd.DataFrame, series: Sequence[Mapping[str, Any]], *, tau: float,
                       ylim: Sequence[float]) -> None:
    """E2: share of tasks (x reps) that have reached ``R^2 >= tau`` by each query count, one step line per system.

    Censored cells (never reached within the budget) stay in the denominator, so a curve ending below 100 % says how
    many never got there.

    Args:
        ax: Target axes.
        reach: :func:`~pfns4neurostim.analysis.bed_threshold.reach_share` rows of one crossing definition
            (``reconstructor, design_label, n_queries, share``).
        series: Each ``{reconstructor, design_label, linestyle, legend}`` plus an optional ``reference`` flag.
        tau: The declared threshold (written in the panel).
        ylim: Bottom and top of the y axis, in percent.
    """
    for s in series:
        st = S.model_style(str(s["reconstructor"]))
        ref = bool(s.get("reference", False))
        g = reach[(reach["reconstructor"] == s["reconstructor"]) & (reach["design_label"] == s["design_label"])]
        if g.empty:
            raise ValueError(f"draw_queries_reach: no reach rows for {s['reconstructor']} on {s['design_label']!r}.")
        g = g.sort_values("n_queries")
        ax.step(g["n_queries"].to_numpy(float), g["share"].to_numpy(float) * S.BED_E2_PERCENT, where="post",
                color=st.color, ls=s["linestyle"], label=str(s["legend"]), zorder=st.zorder,
                lw=S.BED_E2_REFERENCE_WIDTH if ref else S.LINE_WIDTH,
                alpha=S.BED_E2_REFERENCE_ALPHA if ref else 1.0)
    ax.set_ylim(*[float(v) for v in ylim])
    ax.text(*S.PAPER_REACH_TAU_NOTE_XY, S.PAPER_REACH_TAU_NOTE.format(tau=tau), transform=ax.transAxes, ha="left",
            va="top", fontsize=S.FONT_SIZES["annotation"])
    ax.set_xlabel(S.axis_label("n_queries_wrapped"))
    ax.set_ylabel(S.axis_label("r2_reach_share"))


def draw_interaction_curves(ax: Any, pairs: pd.DataFrame, x_axis: str, series_axis: str, *, linestyle: Any = "-",
                            label_levels: bool = False, level_format: str = "{:g}") -> None:
    """Response vs ``x_axis``, one line per level of ``series_axis`` (averaged over the other axes; after Watson 2016).

    Args:
        ax: Target axes.
        pairs: :func:`~pfns4neurostim.analysis.bed_waveform_curves.map_pair_surfaces` of one map.
        x_axis: Axis on x.
        series_axis: Axis whose levels are the lines (coloured by :data:`style.LEVEL_CMAP`, low to high).
        linestyle: Line style of every line.
        label_levels: Give each line a legend label (the level, formatted by ``level_format``).
        level_format: Format of a level label.

    Raises:
        ValueError: If ``pairs`` has no surface over the two axes.
    """
    d = pairs[(pairs["axis_a"] == x_axis) & (pairs["axis_b"] == series_axis)]
    xcol, scol = "level_a", "level_b"
    if d.empty:
        d = pairs[(pairs["axis_a"] == series_axis) & (pairs["axis_b"] == x_axis)]
        xcol, scol = "level_b", "level_a"
    if d.empty:
        raise ValueError(f"draw_interaction_curves: no surface over ({x_axis}, {series_axis}).")
    levels = np.sort(d[scol].unique())                                                 # [L]
    cmap = mpl.colormaps[S.LEVEL_CMAP]
    for i, lev in enumerate(levels):
        g = d[d[scol] == lev].sort_values(xcol)
        color = cmap(i / max(len(levels) - 1, 1))
        ax.plot(g[xcol], g["mean"], color=color, ls=linestyle, lw=S.LINE_WIDTH, marker="o", ms=S.MARKER_SIZE * 0.6,
                label=level_format.format(lev) if label_levels else "_nolegend_")


# ---------------------------------------------------------------------------
# *TabPFN-2.5-RC against TabPFN-2.5 on real recruitment curves* / *Active designs with TabPFN-2.5-RC* (2026-12-09)
# ---------------------------------------------------------------------------
def draw_convergence(ax: Any, steps: pd.DataFrame, series: Sequence[Mapping[str, Any]], *, value: str, ylabel: str,
                     ylim: Sequence[float | None] | None = None, window: Sequence[float] | None = None) -> None:
    """A step readout vs queries: median line and IQR band over tasks (reps averaged per task), one per series.

    The generic form of :func:`draw_r2_convergence`: any ``value`` column of ``steps.csv``, any y label.

    Args:
        ax: Target axes.
        steps: ``steps.csv`` rows of one run.
        series: Each ``{reconstructor, design, linestyle, legend}`` plus an optional ``reference`` flag (lighter and
            thinner, no band); colour from the reconstructor.
        value: Step readout column (e.g. ``rmse_norm_all``).
        ylabel: Y axis label.
        ylim: ``(bottom, top)``; ``None`` entries leave that end automatic.
        window: ``(first, last)`` query counts shaded as the read-out window (``None`` = none).
    """
    for s in series:
        st = S.model_style(str(s["reconstructor"]))
        ref = bool(s.get("reference", False))
        _band(ax, r2_convergence(steps, str(s["design"]), str(s["reconstructor"]), value), color=st.color,
              linestyle=s["linestyle"], label=str(s["legend"]), zorder=st.zorder, reference=ref, band=not ref)
    if window is not None:
        ax.axvspan(float(window[0]), float(window[1]), color=S.NEUTRAL_GREY, alpha=S.PAPER_REPLAY_WINDOW_ALPHA, lw=0)
    if ylim is not None:
        ax.set_ylim(bottom=ylim[0], top=ylim[1])
    ax.set_xlabel(S.axis_label("n_queries_wrapped"))
    ax.set_ylabel(ylabel)


def draw_paired_median_difference(ax: Any, tables: Mapping[str, pd.DataFrame], *, model: str, other: str,
                                  level: float) -> None:
    """Median paired difference ``model - other`` (with its bootstrap CI) at each query count, one marker per metric.

    The metrics (keys of ``tables``, each in :data:`style.PAPER_REPLAY_PAIRED_LABELS`) share the x positions, offset
    horizontally; positions are the query counts as categories. A dashed line marks no difference.

    Args:
        ax: Target axes.
        tables: Metric key -> :func:`~pfns4neurostim.analysis.bed_replay_compare.paired_median_difference` rows
            (``n_queries, median, ci_lo, ci_hi``).
        model: The model on the left of the difference (its colour is used).
        other: The model subtracted.
        level: Confidence level of the intervals (for the y label).
    """
    color = S.model_style(model).color
    counts = sorted({int(n) for t in tables.values() for n in t["n_queries"]})
    pos = {n: i for i, n in enumerate(counts)}
    for k, (metric, table) in enumerate(tables.items()):
        shift = (k - (len(tables) - 1) / 2.0) * 2.0 * S.PAPER_REPLAY_PAIRED_OFFSET
        x = np.array([pos[int(n)] for n in table["n_queries"]], dtype=float) + shift         # [Q]
        med = table["median"].to_numpy(dtype=float)
        err = np.vstack([med - table["ci_lo"].to_numpy(dtype=float), table["ci_hi"].to_numpy(dtype=float) - med])
        ax.errorbar(x, med, yerr=err, color=color, marker=S.PAPER_REPLAY_PAIRED_MARKERS[metric], linestyle="none",
                    markersize=S.MARKER_SIZE, linewidth=S.LINE_WIDTH, capsize=0, zorder=3,
                    markerfacecolor=color if k == 0 else "white",
                    label=S.PAPER_REPLAY_PAIRED_LABELS[metric].format(model=S.model_label(model)))
    ax.axhline(0.0, color=S.OUTLINE_COLOR, linewidth=S.REFERENCE_LINE_WIDTH, linestyle="--", zorder=1)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels([str(n) for n in counts])
    ax.set_xlabel(S.axis_label("n_queries_wrapped"))
    ax.set_ylabel(S.PAPER_REPLAY_PAIRED_YLABEL.format(model=S.model_label(model), other=S.model_label(other),
                                                      level=level))


def draw_elpd_by_fraction(ax: Any, table: pd.DataFrame, models: Sequence[str]) -> None:
    """Mean ELPD +/- SEM of each model against the share of the query budget (a paired-ELPD table's rows).

    Args:
        ax: Target axes.
        table: :func:`~pfns4neurostim.analysis.bed_elpd.paired_elpd` rows with ``snapshot_key="frac"``
            (``frac, reconstructor, mean, sem``).
        models: Models drawn, in drawing order.
    """
    for model in models:
        rows = table[table["reconstructor"] == model].sort_values("frac")
        st = S.model_style(model)
        ax.errorbar(S.PAPER_REPLAY_ELPD_PERCENT * rows["frac"].to_numpy(dtype=float), rows["mean"].to_numpy(dtype=float),
                    yerr=rows["sem"].to_numpy(dtype=float), color=st.color, linestyle=st.linestyle, marker=st.marker,
                    markersize=S.MARKER_SIZE, linewidth=S.LINE_WIDTH, capsize=0, zorder=st.zorder,
                    label=S.PAPER_REPLAY_MODEL_LEGEND.format(model=st.label))
    ax.set_xlabel(S.PAPER_REPLAY_ELPD_XLABEL)
    ax.set_ylabel(S.PAPER_REPLAY_ELPD_YLABEL)


def draw_elpd_by_system(ax: Any, table: pd.DataFrame, series: Sequence[Mapping[str, Any]]) -> None:
    """Mean ELPD +/- SEM of each (reconstructor, design) system against the share of the query budget.

    Same line conventions as :func:`draw_convergence`: a system on its own design is solid with its error bars, a
    ``reference`` series is lighter and thinner, without them.

    Args:
        ax: Target axes.
        table: :func:`~pfns4neurostim.analysis.bed_elpd.elpd_by_system` rows
            (``reconstructor, design_label, frac, mean, sem``).
        series: Each ``{reconstructor, design_label, linestyle, legend}`` plus an optional ``reference`` flag.
    """
    for s in series:
        rows = table[(table["reconstructor"] == s["reconstructor"])
                     & (table["design_label"] == s["design_label"])].sort_values("frac")
        st = S.model_style(str(s["reconstructor"]))
        ref = bool(s.get("reference", False))
        ax.errorbar(S.PAPER_REPLAY_ELPD_PERCENT * rows["frac"].to_numpy(dtype=float), rows["mean"].to_numpy(dtype=float),
                    yerr=None if ref else rows["sem"].to_numpy(dtype=float), color=st.color, linestyle=s["linestyle"],
                    marker=None if ref else st.marker, markersize=S.MARKER_SIZE, capsize=0, zorder=st.zorder,
                    linewidth=S.BED_E2_REFERENCE_WIDTH if ref else S.LINE_WIDTH,
                    alpha=S.BED_E2_REFERENCE_ALPHA if ref else 1.0, label=str(s["legend"]))
    ax.set_xlabel(S.PAPER_REPLAY_ELPD_XLABEL)
    ax.set_ylabel(S.PAPER_REPLAY_ELPD_YLABEL)
