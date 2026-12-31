"""Drawing blocks of the archival-paper figure drafts (research_design section 0 figure plan).

Figures are named by title, never by number. The orchestration (which runs, which channel, which refits) lives in
:mod:`pfns4neurostim.experiments.paper_figures`; this module only draws frames and arrays handed to it:

* :func:`draw_trace_curves` -- a BO outcome (exploration, R^2) against the query count, one line and band per
  (model, acquisition) series, for *NHP exploration and reconstruction* and *Spinal and rat-cortical exploration and
  reconstruction*.
* :func:`draw_trial_strip` / :func:`draw_failure_map` -- the row-1 schematics of *NHP stress regimes (in vivo)*:
  what each knob does to one real channel (K2 / K5: its trials; K6: its electrodes).
* :func:`draw_recruitment_examples` / :func:`draw_loo_elpd` / :func:`draw_convergence` -- *Surrogates for BED in
  recruitment curves*: one curve fitted by each model, leave-one-out ELPD per model, a step readout vs queries.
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
    "draw_convergence",
    "draw_loo_elpd",
    "draw_recruitment_examples",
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
# Surrogates for BED in recruitment curves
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


def draw_convergence(ax: Any, steps: pd.DataFrame, series: Sequence[Mapping[str, Any]], *, value: str, ylabel: str,
                     ylim: Sequence[float | None] | None = None, band: bool = True) -> None:
    """A step readout vs queries: median line and (optionally) IQR band over tasks (reps averaged per task), one per series.

    Args:
        ax: Target axes.
        steps: ``steps.csv`` rows of one run.
        series: Each ``{reconstructor, design, linestyle, legend}`` plus an optional ``reference`` flag (lighter and
            thinner, no band) and ``color`` (default: the reconstructor's).
        value: Step readout column (e.g. ``rmse_norm_all``).
        ylabel: Y axis label.
        ylim: ``(bottom, top)``; ``None`` entries leave that end automatic.
        band: Draw the IQR bands (spread between tasks, not an error of the median).
    """
    for s in series:
        st = S.model_style(str(s["reconstructor"]))
        ref = bool(s.get("reference", False))
        _band(ax, r2_convergence(steps, str(s["design"]), str(s["reconstructor"]), value),
              color=str(s.get("color", st.color)), linestyle=s["linestyle"], label=str(s["legend"]), zorder=st.zorder,
              reference=ref, band=band and not ref)
    if ylim is not None:
        ax.set_ylim(bottom=ylim[0], top=ylim[1])
    ax.set_xlabel(S.axis_label("n_queries_wrapped"))
    ax.set_ylabel(ylabel)


def draw_loo_elpd(ax: Any, table: pd.DataFrame, *, order: Sequence[str], title: str,
                  model_labels: bool = True) -> None:
    """Leave-one-out ELPD of each model on one dataset, drawn as Fig. 3e-g of Tyagi et al. 2025.

    Models keep one order in every panel (the paper ranks them by score). Circle: ELPD summed over the pulses, with its SE. Triangle: the
    difference from the best model with the SE of that paired difference, placed at the model's own ELPD. Dashed line: the best.
    Points have their model's colour, as in the example fits.

    Args:
        ax: Target axes.
        table: :func:`~pfns4neurostim.evaluation.loo_elpd.summarise_loo` rows.
        order: Models from top to bottom, all of ``table``'s; one that ``table`` lacks keeps its row, empty.
        title: Dataset name; the pulse and curve counts are added.
        model_labels: Write the model names on the y axis (off for the panels right of the first, which share its order).

    Raises:
        ValueError: If ``table`` holds a model that ``order`` lacks.
    """
    if not set(table["model"]) <= set(order):
        raise ValueError(f"draw_loo_elpd: order {list(order)} does not match the models {list(table['model'])}.")
    slots = list(order)[::-1]                                                               # bottom to top
    ranked = table.set_index("model").loc[[m for m in slots if m in set(table["model"])]].reset_index()
    y = np.array([slots.index(m) for m in ranked["model"]], dtype=float)                     # [M]
    best = float(ranked["elpd"].max())
    ax.axvline(best, color=S.OUTLINE_COLOR, linestyle="--", linewidth=S.REFERENCE_LINE_WIDTH, zorder=1)
    common = dict(markersize=S.MARKER_SIZE + 1, linestyle="none", linewidth=S.LINE_WIDTH, capsize=0)
    circle = dict(marker=S.BED_HBMEP_MEAN_MARKER, markerfacecolor="white", zorder=3, **common)
    triangle = dict(marker=S.BED_HBMEP_DELTA_MARKER, zorder=2, **common)
    for yi, row in zip(y, ranked.itertuples()):
        color = S.PAPER_RECRUITMENT_COLORS.get(row.model, S.model_color(row.model))
        ax.errorbar([row.elpd], [yi], xerr=[row.se], color=color, **circle)
        if row.elpd < best:
            ax.errorbar([best + row.delta], [yi + S.PAPER_LOO_DELTA_OFFSET], xerr=[row.delta_se], color=color, **triangle)
    for style_kw, key in ((circle, "elpd"), (triangle, "delta")):                            # model-neutral legend entries
        ax.errorbar([], [], xerr=[], color=S.OUTLINE_COLOR, label=S.PAPER_LOO_LEGEND[key], **style_kw)
    ax.set_yticks(np.arange(len(slots), dtype=float))
    ax.set_yticklabels([S.PAPER_LOO_LABELS.get(m, S.model_label(m)) if model_labels else "" for m in slots])
    ax.set_ylim(-S.PAPER_LOO_YLIM_PAD[0], len(slots) - 1 + S.PAPER_LOO_YLIM_PAD[1])
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(S.PAPER_LOO_X_TICKS))
    ax.set_title(S.PAPER_LOO_TITLE.format(title=title, pulses=int(ranked["n_pulses"].iloc[0]),
                                          curves=int(ranked["n_curves"].iloc[0])), fontsize=S.FONT_SIZES["title"])


def draw_recruitment_examples(axes: Sequence[Any], ill: Any, r2: Mapping[str, float]) -> None:
    """One recruitment curve fitted by each model on the same pulses: one panel per model, in its colour.

    Dark dots: the pulses the fits used. Pale dots: the other recorded pulses. Line: predictive mean. Shading: the model's own
    nested central predictive intervals (``ill`` snapshots' ``intervals``), or mean +- z SD when it has none.

    Args:
        axes: One axes per model of ``ill`` (shared x and y).
        ill: A one-snapshot :class:`~pfns4neurostim.visualization.bed_reconstruction.ReconIllustration` with a coverage.
        r2: R^2 over all sites of each model's fit, written in its panel (the metric the example was chosen on).
    """
    from . import bed_reconstruction as bviz  # noqa: PLC0415 - sibling figure module, no cycle

    snap, z = ill.snapshots[0], bviz.interval_z(ill.coverage)
    for ax, model in zip(axes, ill.reconstructors):
        color = S.PAPER_RECRUITMENT_COLORS.get(model, S.model_color(model))
        bviz._panel_hbmep(ax, ill, snap, model, z, colored=True, color=color, target=False,
                          note=S.PAPER_RECRUITMENT_SCORE.format(r2=r2[model]))
        ax.set_title(S.PAPER_RECRUITMENT_TITLES.get(model, S.model_label(model)), fontsize=S.FONT_SIZES["title"], color=color)
    axes[0].set_ylabel(ill.response_label)
    axes[0].set_ylim(*bviz._y_range(ill))
