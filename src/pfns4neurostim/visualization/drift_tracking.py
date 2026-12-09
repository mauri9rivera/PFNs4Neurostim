"""*Within-session drift tracking* (Hyp E, task-plan Step 7): the archival-paper figure, assembled from finished runs.

Two rows (research_design section 0 figure plan; layout revised 2026-11-26, user):

* (a) per-channel normalized sweep means of the chosen implants (rat3 C6 300 uA in the paper; partial sweeps shaded),
  from the ``drift_diagnostics`` run, and (b) beside it the forecast rank matrix of the scored models (mean rank over
  every channel of the ``drift_forecast`` baseline run, descriptive);
* (c) an example forecast: one channel's strongest electrodes, one panel each, on the stimulation index (every
  measured hit, the window ground truth and each model's forecast mean with its central predictive interval at the
  stimulations it forecast; user, 2026-11-30), on the channel's 0-1 display scale.

Nothing here is computed beyond ranks of stored per-channel scores; every number comes from the runs' tables.
"""
from __future__ import annotations

from typing import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import style
from .drift import _mark_partial, _trajectories, implant_label
from .drift_forecast import ChannelForecast, _ordered_models, draw_hit_track, unit_scaled

__all__ = ["rank_table", "plot_forecast_ranks", "plot_drift_tracking"]


def rank_table(channel_scores: pd.DataFrame, nominal_coverage: float, models: Sequence[str] | None = None) -> pd.DataFrame:
    """Mean rank of each model on each forecast metric over the channels (1 = best), the package's rank summary.

    Within a channel the models are ranked on every metric of :data:`style.DRIFT_RANK_METRICS` (ties share the mean
    rank); the table is the mean of those ranks over channels. PIT coverage is ranked by its distance to the nominal
    coverage.

    Args:
        channel_scores: ``channel_scores`` table of a whole-array run.
        nominal_coverage: Nominal central coverage (the run's ``scores.pit_coverage``).
        models: Models ranked (rows, in this order); default :data:`style.DRIFT_MODEL_ORDER` filtered to those present.

    Returns:
        Models x metric keys, mean rank; ``attrs['n_channels']`` holds the number of channels ranked.

    Raises:
        ValueError: If a channel lacks one of the ranked models (ranks would not be comparable).
    """
    order = _ordered_models(list(dict.fromkeys(channel_scores["model"])), models)
    cs = channel_scores[channel_scores["model"].isin(order)].copy()
    cs["pit_coverage_error"] = (cs["pit_coverage"] - float(nominal_coverage)).abs()
    sizes = cs.groupby(["implant", "muscle"])["model"].nunique()
    if (sizes != len(order)).any():
        raise ValueError(f"channels {list(sizes[sizes != len(order)].index)} lack some of the models {order}")
    out = {}
    for key, col, higher_better in style.DRIFT_RANK_METRICS:
        r = cs.groupby(["implant", "muscle"])[col].rank(ascending=not higher_better, method="average")
        out[key] = cs.assign(rank=r).groupby("model")["rank"].mean()
    table = pd.DataFrame(out).reindex(order)
    table.attrs["n_channels"] = int(len(sizes))
    return table


def _rank_panel(ax: mpl.axes.Axes, table: pd.DataFrame, title: str | None = None,
                aspect: str = "auto") -> mpl.image.AxesImage:
    """Heatmap of the mean ranks with the values written in each cell (default title: :data:`style.DRIFT_RANK_TITLE`).

    Args:
        ax: Target axes.
        table: :func:`rank_table` output.
        title: Panel title; default :data:`style.DRIFT_RANK_TITLE`.
        aspect: ``imshow`` aspect (``'equal'``: square cells).

    Returns:
        The image (for a shared colorbar).
    """
    n_models = table.shape[0]
    a = table.to_numpy(dtype=float)                                                     # [models, metrics]
    image = ax.imshow(a, cmap=style.DRIFT_RANK_CMAP, vmin=1, vmax=n_models, aspect=aspect)
    for (i, j), v in np.ndenumerate(a):
        light = v < style.DRIFT_RANK_TEXT_SWITCH * n_models
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=style.FONT_SIZES["annotation"],
                color=style.DRIFT_RANK_TEXT_COLORS[light])
    labels = dict((k, lab) for k, lab in style.DRIFT_RANK_METRIC_LABELS)
    ax.set_xticks(range(a.shape[1]), [labels[k] for k in table.columns], rotation=30, ha="right")
    ax.set_yticks(range(n_models), [style.model_label(m) for m in table.index])
    ax.tick_params(length=0)
    ax.set_title(title if title is not None else
                 style.DRIFT_RANK_TITLE.format(n=table.attrs.get("n_channels", 0), m=n_models))
    return image


def plot_forecast_ranks(
    channel_scores: pd.DataFrame,
    *,
    nominal_coverage: float,
    models: Sequence[str] | None = None,
    layout: Sequence[Sequence[tuple[str, Sequence[str]]]] | None = None,
) -> mpl.figure.Figure:
    """The rank matrix of a forecast run (the package's ``rank_summary``): every implant pooled, then one per implant.

    Each panel is :func:`rank_table` over its channels: models x scores, the mean rank within channel (1 = best).
    Cells are square (:data:`style.DRIFT_RANK_CELL_ASPECT`).

    Args:
        channel_scores: ``channel_scores`` table of a whole-array run.
        nominal_coverage: The run's ``scores.pit_coverage``.
        models: Models ranked; default every model of the run, in :data:`style.DRIFT_MODEL_ORDER`.
        layout: Rows of panels, each panel ``(name, implants pooled in it)``; default one row: every implant pooled
            (:data:`style.DRIFT_RANK_POOLED_NAME`), then one panel per implant. Shorter rows leave their right end empty.

    Returns:
        The figure.

    Raises:
        ValueError: If a panel of ``layout`` names no implant of the run.
    """
    implants = list(dict.fromkeys(channel_scores["implant"]))
    if layout is None:
        layout = [[(style.DRIFT_RANK_POOLED_NAME, implants)] + [(implant_label(i), [i]) for i in implants]]
    n_rows, n_cols = len(layout), max(len(row) for row in layout)
    style.apply_style()
    fig, axes = plt.subplots(n_rows, n_cols, layout=style.LAYOUT_ENGINE, squeeze=False,
                             figsize=(style.FIG_WIDTHS[style.DRIFT_RANK_FIG_WIDTH], style.DRIFT_RANK_ROW_HEIGHT * n_rows))
    image = None
    for r, row in enumerate(layout):
        for c in range(n_cols):
            ax = axes[r, c]
            if c >= len(row):
                ax.set_visible(False)
                continue
            name, members = row[c]
            cs = channel_scores[channel_scores["implant"].isin(list(members))]
            if cs.empty:
                raise ValueError(f"rank panel {name!r}: none of {list(members)} is in the run ({implants})")
            table = rank_table(cs, nominal_coverage, models)
            image = _rank_panel(ax, table, style.DRIFT_RANK_PANEL_TITLE.format(name=name, n=table.attrs["n_channels"]),
                                aspect=style.DRIFT_RANK_CELL_ASPECT)
            if c > 0:
                ax.tick_params(labelleft=False)
    visible = [ax for ax in axes.ravel() if ax.get_visible()]
    fig.colorbar(image, ax=visible, label=style.axis_label("mean_rank"), shrink=style.DRIFT_RANK_COLORBAR_SHRINK)
    fig.suptitle(style.DRIFT_FORECAST_VIEW_TITLES["ranks"].format(m=image.get_array().shape[0]))
    return fig


def plot_drift_tracking(
    per_sweep: pd.DataFrame,
    example: ChannelForecast,
    channel_scores: pd.DataFrame,
    *,
    nominal_coverage: float,
    sweep_mean_implants: Sequence[str] | None = None,
    example_models: Sequence[str] = style.DRIFT_TRACKING_EXAMPLE_MODELS,
    example_n_top: int = style.DRIFT_TRACKING_EXAMPLE_N_TOP,
    score_models: Sequence[str] = style.DRIFT_TRACKING_SCORE_MODELS,
    provisional_implants: Sequence[str] = (),
    sweep_mean_ylim: tuple[float, float] = style.DRIFT_TRACKING_SWEEP_MEAN_YLIM,
    panel_letters: bool = True,
) -> mpl.figure.Figure:
    """The *Within-session drift tracking* figure.

    Args:
        per_sweep: ``per_sweep`` table of the ``drift_diagnostics`` run (``sweep_mean_rel``, ``sweep_complete``).
        example: The example channel (raw scale; drawn on its 0-1 display scale).
        channel_scores: ``channel_scores`` of the whole-array forecast run.
        nominal_coverage: The run's ``scores.pit_coverage``.
        sweep_mean_implants: Implants of panel (a), side by side; default every implant of ``per_sweep``.
        example_models: Models drawn in the example panel.
        example_n_top: Panel (c) shows the channel's ``example_n_top`` strongest electrodes, one panel each.
        score_models: Models of the rank matrix (b); ranks are among these models only.
        provisional_implants: Implants marked as provisional (a dagger in their labels).
        sweep_mean_ylim: Display range of panel (a); values outside are drawn at the edge and counted.
        panel_letters: Draw (a), (b), (c).

    Returns:
        The figure.

    Raises:
        ValueError: If an example model was not run on the example channel, ``example_n_top`` < 1, or an implant of
            ``sweep_mean_implants`` is not in ``per_sweep``.
    """
    missing = [m for m in example_models if m not in example.mean]
    if missing:
        raise ValueError(f"example models {missing} were not run on {example.implant}/{example.muscle}")
    if not 1 <= example_n_top <= len(style.DRIFT_ILLUSTRATION_TOP_TITLES):
        raise ValueError(f"example_n_top must be in [1, {len(style.DRIFT_ILLUSTRATION_TOP_TITLES)}], "
                         f"got {example_n_top}")
    dagger = {i: style.DRIFT_PROVISIONAL_MARK for i in provisional_implants}
    available = list(dict.fromkeys(per_sweep["implant"]))
    implants_a = list(sweep_mean_implants) if sweep_mean_implants is not None else available
    unknown = [i for i in implants_a if i not in available]
    if unknown:
        raise ValueError(f"sweep_mean_implants {unknown} are not in the per_sweep table ({available})")
    n_sweeps = [int(per_sweep.loc[per_sweep["implant"] == i, "sweep"].nunique()) for i in implants_a]
    score_models = [m for m in score_models if m in set(channel_scores["model"])]

    style.apply_style()
    width = style.FIG_WIDTHS[style.DRIFT_TRACKING_WIDTH]
    fig = plt.figure(figsize=(width, sum(style.DRIFT_TRACKING_ROW_HEIGHTS) + style.DECORATION_HEIGHT),
                     layout=style.LAYOUT_ENGINE)
    outer = fig.add_gridspec(2, 1, height_ratios=style.DRIFT_TRACKING_ROW_HEIGHTS)
    top = outer[0].subgridspec(1, 2, width_ratios=style.DRIFT_TRACKING_TOP_RATIOS)

    # (a) sweep means
    cell_a = top[0, 0].subgridspec(1, len(implants_a), width_ratios=n_sweeps)
    axes_a = [fig.add_subplot(cell_a[0, j]) for j in range(len(implants_a))]
    partial = False
    for j, (ax, implant) in enumerate(zip(axes_a, implants_a)):
        d = per_sweep[per_sweep["implant"] == implant]
        partial = _mark_partial(ax, d) or partial
        _trajectories(ax, d, "sweep_mean_rel", ylim=sweep_mean_ylim)
        ax.axhline(0.0, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, ls=":")
        ax.set_title(style.DRIFT_TRACKING_SWEEP_MEAN_TITLE.format(
            implant=implant_label(implant) + dagger.get(implant, ""), n=d["muscle"].nunique()))
        ax.set_xlabel(style.axis_label("sweep"))
        style.set_integer_xaxis(ax)
        ax.set_box_aspect(style.DRIFT_TRACKING_TOP_BOX_ASPECT / len(implants_a))   # square overall, shared by implants
        if j == 0:
            ax.set_ylabel(style.axis_label("sweep_mean_rel_short"))
        else:
            ax.tick_params(labelleft=False)

    # (b) rank matrix
    ax_b = fig.add_subplot(top[0, 1])
    _rank_panel(ax_b, rank_table(channel_scores, nominal_coverage, score_models))
    ax_b.set_box_aspect(style.DRIFT_TRACKING_TOP_BOX_ASPECT)

    # (c) example forecast: the strongest electrodes, one panel each, on the stimulation index
    cell_c = outer[1].subgridspec(1, example_n_top)
    axes_c = [fig.add_subplot(cell_c[0, i]) for i in range(example_n_top)]
    cf = unit_scaled(example)
    ranked = np.argsort(-np.nan_to_num(np.nanmean(cf.gt, 0), nan=-np.inf), kind="stable")   # [E]
    example_title = style.DRIFT_TRACKING_EXAMPLE_TITLE.format(
        implant=implant_label(example.implant) + dagger.get(example.implant, ""), muscle=example.muscle)
    for i, ax in enumerate(axes_c):       # two-line titles: the example's name above the middle panel, row-centred
        head = example_title if i == example_n_top // 2 else ""
        electrode = style.DRIFT_ILLUSTRATION_TOP_TITLES[i].format(electrode=int(ranked[i]))
        draw_hit_track(ax, cf, list(example_models), int(ranked[i]), title=f"{head}\n{electrode}",
                       y_key="emg_response_unit_short" if i == 0 else None)
    ax_c = axes_c[0]

    # one legend: panel (a), then panel (c)
    handles = [mpl.lines.Line2D([], [], color=style.NEUTRAL_GREY, alpha=style.FAINT_ALPHA * 3, lw=style.LINE_WIDTH * 0.6),
               mpl.lines.Line2D([], [], color=style.DRIFT_MEAN_COLOR, lw=style.LINE_WIDTH)]
    labels = [style.DRIFT_CHANNEL_LABEL, style.DRIFT_MEAN_LABEL]
    if partial:
        handles.append(mpl.patches.Patch(color=style.NEUTRAL_GREY, alpha=style.BAND_ALPHA))
        labels.append(style.DRIFT_PARTIAL_SWEEP_LABEL)
    handles += [mpl.lines.Line2D([], [], ls="", marker="o", color=style.OUTLINE_COLOR, ms=style.MARKER_SIZE),
                mpl.lines.Line2D([], [], color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH),
               mpl.lines.Line2D([], [], color=style.CALIBRATION_TARGET_COLOR, lw=style.LINE_WIDTH, ls="--"),
                mpl.patches.Patch(color=style.NEUTRAL_GREY, alpha=style.BAND_ALPHA / 2)]
    labels += [style.DRIFT_TRACKING_MEASURED_LABEL, style.DRIFT_TRACKING_ORIGIN_LABEL.format(w=example.window),
               style.DRIFT_TRACKING_GT_LABEL.format(h=example.gt_half_width),
               style.DRIFT_TRACKING_BAND_LABEL.format(c=100.0 * example.coverage)]
    for m in example_models:
        handles.append(mpl.lines.Line2D([], [], **style.plot_kwargs(m, markersize=style.MARKER_SIZE)))
        labels.append(style.model_label(m))
    fig.legend(handles, labels, loc="outside lower center", ncol=style.DRIFT_TRACKING_LEGEND_COLUMNS, frameon=False,
               fontsize=style.FONT_SIZES["legend"])
    if any(i in dagger for i in implants_a + [example.implant]):
        fig.text(0.01, 0.0, style.DRIFT_PROVISIONAL_NOTE, fontsize=style.FONT_SIZES["annotation"], va="bottom")
    fig.suptitle(style.DRIFT_TRACKING_TITLE)
    if panel_letters:
        # x: the left edge of the panel's y-axis labels after layout (the box-aspect panels sit inside wider cells),
        # y: the top of the axes; kept out of the layout so placing them cannot move the panels
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        for i, ax in enumerate([axes_a[0], ax_b, ax_c]):
            x0 = inv.transform((ax.yaxis.get_tightbbox(renderer).x0, 0.0))[0]
            ax.annotate(f"({chr(ord('a') + i)})", xy=(x0, 1.0), xycoords=("figure fraction", "axes fraction"),
                        xytext=style.DRIFT_TRACKING_LETTER_OFFSET, textcoords="offset points",
                        fontsize=style.FONT_SIZES["panel_letter"], fontweight="bold", va="bottom", ha="left",
                        annotation_clip=False, in_layout=False)
    return fig
