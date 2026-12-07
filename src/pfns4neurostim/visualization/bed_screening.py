"""Figures of the BED screening views (D1, D3-D9), drawn from the tables of ``analysis/bed_screening.py``.

Every colour, width, font and axis string comes from :mod:`.style`; axis and response labels come from the
dataset's :class:`~pfns4neurostim.data.external.schema.AxisSpec` metadata. Each function returns the figure;
the caller saves it with :func:`style.save_figure`. A view with nothing to show for this dataset (e.g. D4 / D5 with
one metric axis, D6-D8 with one trial per site) returns ``None`` and no figure is written (user, 2026-11-26); its
table still states why (the ``status`` columns). A panel inside a drawn figure may still carry a not-applicable note.
"""
from __future__ import annotations

import itertools
import math
import re
import textwrap
from typing import Mapping, Sequence

import matplotlib as mpl
import numpy as np
import pandas as pd

from . import style

__all__ = [
    "plot_agreement", "plot_coverage", "plot_cross_session", "plot_interactions", "plot_marginal_curves", "plot_mean_sd", "plot_order",
    "plot_interaction_rows", "plot_interaction_slices", "plot_pulse_count", "plot_reliability", "plot_surfaces",
    "plot_task_curves",
]


def _flat(axes: object) -> list:
    return list(np.atleast_1d(axes).ravel())


def _na(ax: mpl.axes.Axes, status: str) -> None:
    text = textwrap.fill(status, style.BED_NOTE_WRAP_CHARS)
    ax.text(0.5, 0.5, style.BED_NOT_APPLICABLE_TEXT.format(status=text), transform=ax.transAxes,
            ha="center", va="center", fontsize=style.FONT_SIZES["tick"])
    ax.set_xticks([])
    ax.set_yticks([])




def _level_colors(n: int) -> list[str]:
    cmap = mpl.colormaps[style.LEVEL_CMAP]
    return [mpl.colors.to_hex(cmap(x)) for x in np.linspace(*style.BED_LEVEL_COLOR_RANGE, max(n, 1))]


def _sparse_labels(values: object) -> list[str]:
    """Tick labels with only every k-th kept, so at most ``style.BED_MAX_TICK_LABELS`` are shown."""
    vals = list(values)
    step = max(1, math.ceil(len(vals) / style.BED_MAX_TICK_LABELS))
    return [f"{v:g}" if i % step == 0 else "" for i, v in enumerate(vals)]


def _channels(df: pd.DataFrame) -> list[str]:
    return sorted(df["channel"].unique())[: style.BED_MAX_CHANNEL_ROWS]


def plot_coverage(cov: pd.DataFrame, site: pd.DataFrame) -> mpl.figure.Figure:
    """D1: filled fraction per (subject, condition), and the distribution of trials per site.

    The height grows with the number of (subject, condition) rows (``style.BED_COVERAGE_ROW_SPACING`` tick-label
    heights per row), so the row labels never overlap.

    Args:
        cov: ``coverage`` table.
        site: ``site_stats`` table.

    Returns:
        The figure.
    """
    fig, axes = style.figure("double", ncols=2, panel_aspect=0.8, layout=style.LAYOUT_ENGINE)
    rows_in = len(cov) * style.BED_COVERAGE_ROW_SPACING * style.FONT_SIZES["tick"] / 72.0 + style.DECORATION_HEIGHT
    fig.set_size_inches(fig.get_figwidth(), max(fig.get_figheight(), rows_in))
    ax0, ax1 = _flat(axes)
    labels = [f"{s} | {c}" if c else str(s) for s, c in zip(cov["subject"], cov["condition"])]
    ax0.barh(np.arange(len(cov)), cov["filled_fraction"], color=style.NEUTRAL_GREY)
    ax0.set_yticks(np.arange(len(cov)), labels)
    ax0.set_xlim(0, 1)
    ax0.set_xlabel(style.axis_label("filled_fraction"))
    counts = site["n"].value_counts().sort_index()
    ax1.bar(counts.index.astype(int), counts.to_numpy(), color=style.NEUTRAL_GREY)
    ax1.set_xlabel(style.axis_label("trials_per_site"))
    ax1.set_ylabel(style.axis_label("site_count"))
    ax1.set_xticks(counts.index.astype(int), _sparse_labels(counts.index.astype(int)))
    style.panel_letters([ax0, ax1])
    fig.suptitle(style.BED_VIEW_TITLES["D1"])
    return fig


def plot_marginal_curves(curves: pd.DataFrame, population: pd.DataFrame, axis_labels: Mapping[str, str],
                         response_label: str) -> mpl.figure.Figure:
    """D3: mean response along each metric axis (rows: channels), plus the population columns.

    Axis columns ("Per subject"): colour and marker name the subject, linestyle the condition. No error bars: the SD
    at a level pools the spread over the other axes, so it is not trial noise (the ``sd`` column stays in the table).
    Population columns (:func:`~..analysis.bed_screening.population_curves`, along the first axis): the subject mean
    per condition, then every channel relative to its own maximum (this row's channel heavier). A population column
    is drawn only when it compares something: the by-condition column needs two conditions, the by-channel column
    two channels (otherwise it repeats the per-subject column's information). Every column has a subtitle; the
    legend sits under the main title, above the first row.

    Args:
        curves: ``marginal_curves`` table.
        population: ``population_curves`` table.
        axis_labels: Axis name -> figure label.
        response_label: Response label with unit.

    Returns:
        The figure.
    """
    axis_names = list(dict.fromkeys(curves["axis"]))
    channels = _channels(curves)
    series = sorted({(s, c) for s, c in zip(curves["subject"], curves["condition"])})
    subjects = sorted({s for s, _ in series})
    conditions = sorted({c for _, c in series})
    if len(conditions) > len(style.BED_CONDITION_LINESTYLES):
        raise ValueError(f"D3 draws at most {len(style.BED_CONDITION_LINESTYLES)} conditions, got {conditions}.")
    all_channels = sorted(population.loc[population["by"] == "channel", "channel"].unique())
    extra = [k for k, n in (("condition", len(conditions)), ("channel", len(all_channels))) if n > 1]
    fig, axes = style.figure("wide", nrows=len(channels), ncols=len(axis_names) + len(extra), panel_aspect=0.75,
                             squeeze=False, layout=style.LAYOUT_ENGINE)
    dash = dict(zip(conditions, style.BED_CONDITION_LINESTYLES))
    cond_colors = dict(zip(conditions, _level_colors(len(conditions))))
    first = axis_names[0]
    for i, ch in enumerate(channels):
        for j, a in enumerate(axis_names):
            ax = axes[i][j]
            for subj, cond in series:
                d = curves[(curves["channel"] == ch) & (curves["axis"] == a) & (curves["subject"] == subj)
                           & (curves["condition"] == cond)].sort_values("level")
                if d.empty:
                    continue
                st = style.subject_style(subj, subjects)
                ax.plot(d["level"], d["mean"], color=st.color, marker=st.marker, linestyle=dash[cond],
                        markersize=style.MARKER_SIZE, linewidth=style.LINE_WIDTH)
            if i == 0:
                ax.set_title(style.BED_AXIS_COLUMN_TITLE
                             + (style.BED_ALL_CONDITIONS_SUFFIX if len(conditions) > 1 else ""),
                             fontsize=style.FONT_SIZES["tick"])
            if i == len(channels) - 1:
                ax.set_xlabel(axis_labels.get(a, style.axis_label(a)))
            if j == 0:
                ax.set_ylabel(f"{ch}\n{response_label}")
        for k, kind in enumerate(extra):
            ax = axes[i][len(axis_names) + k]
            if kind == "condition":
                for cond in conditions:
                    d = population[(population["by"] == "condition") & (population["channel"] == ch)
                                   & (population["category"] == cond)].sort_values("level")
                    if not d.empty:
                        ax.plot(d["level"], d["mean"], color=cond_colors[cond], linestyle=dash[cond],
                                linewidth=style.LINE_WIDTH, label=cond)
                ax.legend(fontsize=style.FONT_SIZES["legend"], frameon=False)
            else:
                for other in all_channels:
                    d = population[(population["by"] == "channel") & (population["channel"] == other)].sort_values("level")
                    mine = other == ch
                    ax.plot(d["level"], d["relative"], color=style.OUTLINE_COLOR if mine else style.NEUTRAL_GREY,
                            linewidth=style.LINE_WIDTH * (style.BED_HIGHLIGHT_WIDTH_FACTOR if mine else 1.0),
                            zorder=3 if mine else 2, label=other if mine else None)
                ax.legend(fontsize=style.FONT_SIZES["legend"], frameon=False)
                ax.set_ylabel(style.BED_RELATIVE_LABEL)
            if i == 0:
                ax.set_title(style.BED_POPULATION_TITLES[kind], fontsize=style.FONT_SIZES["tick"])
            if i == len(channels) - 1:
                ax.set_xlabel(axis_labels.get(first, style.axis_label(first)))
    handles = [mpl.lines.Line2D([], [], color=st.color, marker=st.marker, linewidth=style.LINE_WIDTH, label=st.label)
               for st in (style.subject_style(s, subjects) for s in subjects)]
    if len(conditions) > 1:
        handles += [mpl.lines.Line2D([], [], color=style.NEUTRAL_GREY, linestyle=dash[c], linewidth=style.LINE_WIDTH,
                                     label=c) for c in conditions]
    # The view title is the legend's own title, so title and legend stack above the first row without overlapping.
    fig.legend(handles=handles, loc="outside upper center", ncols=min(len(handles), style.BED_LEGEND_COLUMNS),
               fontsize=style.FONT_SIZES["legend"], frameon=False, title=style.BED_VIEW_TITLES["D3"],
               title_fontproperties={"size": style.FONT_SIZES["title"], "weight": "bold"})
    return fig


def plot_task_curves(tasks: pd.DataFrame, axis_label: str, response_label: str,
                     averaged_axes: Sequence[str] = ()) -> dict[str, mpl.figure.Figure]:
    """D3 split into tasks: one figure per task, rows = channels, one per-subject column.

    Each figure shows, per channel, every subject's mean response along the first metric axis within the task
    (:func:`~..analysis.bed_screening.task_curves`): colour and marker name the subject, linestyle the condition when
    the task spans several. The height follows the number of channel rows (``style.BED_TASK_PANEL_ASPECT`` per row);
    the x axis is shared down the figure and labelled on the last row.

    Args:
        tasks: ``task_curves`` table.
        axis_label: Label of the first axis (the x axis).
        response_label: Response label with unit.
        averaged_axes: Metric axes the curves are averaged over (named in the column subtitle).

    Returns:
        Task name (the file-name slug) -> figure, in table order.
    """
    channels = _channels(tasks)
    subjects = sorted(tasks["subject"].unique())
    conditions = sorted(tasks["condition"].unique())
    if len(conditions) > len(style.BED_CONDITION_LINESTYLES):
        raise ValueError(f"D3 draws at most {len(style.BED_CONDITION_LINESTYLES)} conditions, got {conditions}.")
    dash = dict(zip(conditions, style.BED_CONDITION_LINESTYLES))
    subtitle = style.BED_AXIS_COLUMN_TITLE + (style.BED_TASK_MEAN_OVER_SUFFIX.format(axes=", ".join(averaged_axes))
                                              if averaged_axes else "")
    figs: dict[str, mpl.figure.Figure] = {}
    for task in dict.fromkeys(tasks["task"]):
        part = tasks[tasks["task"] == task]
        fig, axes = style.figure(style.BED_TASK_FIGURE_WIDTH, nrows=len(channels), panel_aspect=style.BED_TASK_PANEL_ASPECT,
                                 squeeze=False, sharex=True, layout=style.LAYOUT_ENGINE)
        for i, ch in enumerate(channels):
            ax = axes[i][0]
            for (subj, cond), d in part[part["channel"] == ch].groupby(["subject", "condition"], sort=True):
                d = d.sort_values("level")
                st = style.subject_style(subj, subjects)
                ax.plot(d["level"], d["mean"], color=st.color, marker=st.marker, linestyle=dash[cond],
                        markersize=style.MARKER_SIZE, linewidth=style.LINE_WIDTH)
            ax.set_ylabel(f"{ch}\n{response_label}")
        axes[0][0].set_title(subtitle, fontsize=style.FONT_SIZES["tick"])
        axes[-1][0].set_xlabel(axis_label)
        handles = [mpl.lines.Line2D([], [], color=st.color, marker=st.marker, linewidth=style.LINE_WIDTH, label=st.label)
                   for st in (style.subject_style(s, subjects) for s in subjects)]
        if len(conditions) > 1:
            handles += [mpl.lines.Line2D([], [], color=style.NEUTRAL_GREY, linestyle=dash[c],
                                         linewidth=style.LINE_WIDTH, label=c) for c in conditions]
        fig.legend(handles=handles, loc="outside upper center", ncols=min(len(handles), style.BED_TASK_LEGEND_COLUMNS),
                   fontsize=style.FONT_SIZES["legend"], frameon=False,
                   title=f"{style.BED_VIEW_TITLES['D3']}: {part['task_label'].iloc[0]}",
                   title_fontproperties={"size": style.FONT_SIZES["title"], "weight": "bold"})
        figs[str(task)] = fig
    return figs


def _focus(df: pd.DataFrame, subject: str, condition: str, channel: str) -> pd.DataFrame:
    return df[(df["subject"] == subject) & (df["condition"] == condition) & (df["channel"] == channel)]


def _varying_pairs(d: pd.DataFrame) -> list[tuple[str, str]]:
    """Axis pairs of a focus ``pair_surfaces`` slice whose two axes both take at least two levels.

    A pair with a single-level axis (an axis fixed within the focus subject, such as SPARC 9's per-session frequency)
    is one row or column of a heatmap, or one line, so it is left out rather than drawn degenerate.
    """
    return [(a, b) for (a, b), g in d.groupby(["axis_a", "axis_b"], sort=False)
            if g["level_a"].nunique() >= 2 and g["level_b"].nunique() >= 2]


def _interaction_panel(fig: mpl.figure.Figure, ax: mpl.axes.Axes, src: pd.DataFrame, x_axis: str, s_axis: str,
                       swapped: bool, axis_labels: Mapping[str, str]) -> None:
    """One D5 panel: response vs ``x_axis`` with one line per level of ``s_axis``.

    Args:
        fig: Figure (hosts a colorbar when there are many series).
        ax: Target axes.
        src: One axis pair's surface, columns ``level_a``, ``level_b``, ``mean``; ``swapped`` says ``x_axis`` is
            axis B of the pair.
        x_axis: Axis on the x axis.
        s_axis: Axis whose levels are the series.
        swapped: Whether ``x_axis`` is the pair's second axis.
        axis_labels: Axis name -> label.
    """
    x_col, s_col = ("level_b", "level_a") if swapped else ("level_a", "level_b")
    levels = sorted(src[s_col].unique())
    colors = _level_colors(len(levels))
    for color, lv in zip(colors, levels):
        line = src[src[s_col] == lv].sort_values(x_col)
        ax.plot(line[x_col], line["mean"], color=color, marker="o", markersize=style.MARKER_SIZE,
                linewidth=style.LINE_WIDTH, label=f"{lv:g}")
    ax.set_xlabel(axis_labels.get(x_axis, x_axis))
    if len(levels) > style.BED_MAX_TICK_LABELS:          # many series: a colorbar names them, not a legend
        norm = mpl.colors.Normalize(vmin=float(levels[0]), vmax=float(levels[-1]))
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=mpl.colors.ListedColormap(colors))
        fig.colorbar(sm, ax=ax, label=axis_labels.get(s_axis, s_axis))
    else:
        ax.legend(title=axis_labels.get(s_axis, s_axis), fontsize=style.FONT_SIZES["legend"],
                  title_fontsize=style.FONT_SIZES["legend"], loc="upper left", bbox_to_anchor=(1.0, 1.0),
                  frameon=False)


def plot_surfaces(surf: pd.DataFrame, subject: str, condition: str, channel: str,
                  axis_labels: Mapping[str, str], response_label: str, *, title: str | None = None,
                  vlim: tuple[float, float] | None = None) -> mpl.figure.Figure | None:
    """D4: heatmap of the mean response over each pair of metric axes, for one channel.

    Args:
        surf: ``pair_surfaces`` table.
        subject: Focus subject.
        condition: Focus condition.
        channel: Focus channel.
        axis_labels: Axis name -> label.
        response_label: Response label with unit.
        title: Figure title (default: the D4 view title with subject, condition and channel).
        vlim: Colour range (default: this figure's own min and max); a surrogate's reconstruction is drawn on the
            truth's range so the two read on one scale (``waveform_curves``, 2026-12-02).

    Returns:
        The figure.
    """
    d = _focus(surf, subject, condition, channel)
    pairs = _varying_pairs(d)
    if not pairs:
        return None
    fig, axes = style.figure("wide", ncols=len(pairs), panel_aspect=1.0, squeeze=False, layout=style.LAYOUT_ENGINE)
    vmin, vmax = vlim if vlim is not None else (float(d["mean"].min()), float(d["mean"].max()))
    im = None
    for ax, (a, b) in zip(axes[0], pairs):
        p = d[(d["axis_a"] == a) & (d["axis_b"] == b)].pivot_table(index="level_b", columns="level_a", values="mean")
        im = ax.imshow(p.to_numpy(), origin="lower", aspect="auto", cmap=style.SEQUENTIAL_CMAP, vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(p.shape[1]), _sparse_labels(p.columns))
        ax.set_yticks(np.arange(p.shape[0]), _sparse_labels(p.index))
        ax.set_xlabel(axis_labels.get(a, a))
        ax.set_ylabel(axis_labels.get(b, b))
    fig.colorbar(im, ax=list(axes[0]), label=response_label)
    fig.suptitle(title or f"{style.BED_VIEW_TITLES['D4']}: {subject} | {condition} | {channel}")
    return fig


def plot_interactions(surf: pd.DataFrame, subject: str, condition: str, channel: str,
                      axis_labels: Mapping[str, str], response_label: str, *, title: str | None = None,
                      ylim: tuple[float, float] | None = None) -> mpl.figure.Figure | None:
    """D5: response vs axis A with axis B as the series, for every ordered pair of metric axes (after Watson 2016).

    Pairs with a single-level axis at the focus subject are left out (:func:`_varying_pairs`).

    Args:
        surf: ``pair_surfaces`` table.
        subject: Focus subject.
        condition: Focus condition.
        channel: Focus channel.
        axis_labels: Axis name -> label.
        response_label: Response label with unit.
        title: Figure title (default: the D5 view title with subject, condition and channel).
        ylim: Shared y range of every panel (default: each panel's own).

    Returns:
        The figure, or ``None`` when no pair has two varying axes.
    """
    d = _focus(surf, subject, condition, channel)
    pairs = _varying_pairs(d)
    # One row per axis pair, both orientations side by side; legends sit outside the panels.
    if not pairs:
        return None
    fig, axes = style.figure("double", nrows=len(pairs), ncols=2, panel_aspect=style.BED_INTERACTION_PANEL_ASPECT,
                             squeeze=False, layout=style.LAYOUT_ENGINE)
    cells = [(axes[i][0], (a, b, False)) for i, (a, b) in enumerate(pairs)] + \
            [(axes[i][1], (b, a, True)) for i, (a, b) in enumerate(pairs)]
    for ax, (x_axis, s_axis, swapped) in cells:
        src = d[(d["axis_a"] == (s_axis if swapped else x_axis)) & (d["axis_b"] == (x_axis if swapped else s_axis))]
        _interaction_panel(fig, ax, src, x_axis, s_axis, swapped, axis_labels)
    for row in axes:
        row[0].set_ylabel(response_label)
    if ylim is not None:
        for row in axes:
            for ax in row:
                ax.set_ylim(*ylim)
    fig.suptitle(title or f"{style.BED_VIEW_TITLES['D5']}: {subject} | {condition} | {channel}")
    return fig


def plot_interaction_rows(site: pd.DataFrame, axis_names: Sequence[str], row_axis: str,
                          rows: Sequence[tuple[float, str]], condition: str, channel: str,
                          axis_labels: Mapping[str, str], response_label: str) -> mpl.figure.Figure | None:
    """D5 with one row per level of ``row_axis`` (``analysis.d5_row_axis``), each row its own subject.

    The row axis is not a panel axis: each row repeats the interaction panels of the remaining axes, drawn from the
    sites at that row level (the mean over any further axis). The rows' subjects come from
    :func:`~..analysis.bed_screening.d5_row_subjects` (an axis that varies between subjects, like SPARC 9's
    frequency, cannot be read from the focus subject alone) and are named in each row's subtitle. The height grows
    with the number of rows (:func:`style.figure`, plus ``style.BED_INTERACTION_ROW_SPACING`` tick-label heights per
    row for the subtitles).

    Args:
        site: ``site_stats`` table (axis columns, ``mean``).
        axis_names: Metric axis names, in table order.
        row_axis: The axis whose levels are the rows.
        rows: ``[(level, subject), ...]``, one per row.
        condition: Focus condition.
        channel: Focus channel.
        axis_labels: Axis name -> label.
        response_label: Response label with unit.

    Returns:
        The figure, or ``None`` when no pair of the remaining axes has two varying levels in any row.
    """
    other = [a for a in axis_names if a != row_axis]
    base = site[(site["condition"] == condition) & (site["channel"] == channel)]
    surf: dict[tuple[int, tuple[str, str]], pd.DataFrame] = {}
    for r, (level, subject) in enumerate(rows):
        part = base[(base["subject"] == subject) & (base[row_axis] == level)]
        for a, b in itertools.combinations(other, 2):
            g = part.groupby([a, b], sort=True)["mean"].mean().reset_index()
            surf[(r, (a, b))] = g.rename(columns={a: "level_a", b: "level_b"})
    pairs = [pair for pair in itertools.combinations(other, 2)
             if any(g["level_a"].nunique() >= 2 and g["level_b"].nunique() >= 2
                    for (_, p), g in surf.items() if p == pair)]
    if not pairs:
        return None
    n_rows = len(rows) * len(pairs)
    fig, axes = style.figure("double", nrows=n_rows, ncols=2, panel_aspect=style.BED_INTERACTION_PANEL_ASPECT,
                             squeeze=False, layout=style.LAYOUT_ENGINE)
    extra = n_rows * style.BED_INTERACTION_ROW_SPACING * style.FONT_SIZES["tick"] / 72.0
    fig.set_size_inches(fig.get_figwidth(), fig.get_figheight() + extra)
    for r, (level, subject) in enumerate(rows):
        for k, (a, b) in enumerate(pairs):
            i = r * len(pairs) + k
            src = surf[(r, (a, b))]
            _interaction_panel(fig, axes[i][0], src, a, b, False, axis_labels)
            _interaction_panel(fig, axes[i][1], src, b, a, True, axis_labels)
            axes[i][0].set_ylabel(response_label)
            axes[i][0].set_title(style.BED_INTERACTION_ROW_TITLE.format(
                axis=axis_labels.get(row_axis, row_axis), level=level, subject=subject),
                loc="left", fontsize=style.FONT_SIZES["tick"])
    fig.suptitle(f"{style.BED_VIEW_TITLES['D5']}: {condition} | {channel}")
    return fig


def plot_interaction_slices(site: pd.DataFrame, axis_names: Sequence[str], x_axis: str, subject: str,
                            condition: str, channel: str, axis_labels: Mapping[str, str],
                            response_label: str) -> mpl.figure.Figure | None:
    """D10: response vs ``x_axis`` at every level of the third axis, one line per level of the series axis.

    D5 averages each axis pair over the remaining axis; here nothing is averaged. With three metric axes, the figure
    has two rows (each of the other two axes in turn as the series, named by the row's legend; the last one as the
    panels, named by each panel's title) and one column per level of the conditioning axis. Every point is one site: mean +/- SEM over its valid repetitions. One shared y
    range per figure, so the panels compare directly.

    Args:
        site: ``site_stats`` table (axis columns, ``n``, ``mean``, ``sd``).
        axis_names: The metric axes (exactly three).
        x_axis: Axis on the x axis.
        subject: Subject.
        condition: Condition.
        channel: Channel (one task per channel).
        axis_labels: Axis name -> label.
        response_label: Response label with unit.

    Returns:
        The figure, or ``None`` when the table does not have exactly three metric axes or the channel has no site.

    Raises:
        ValueError: If ``x_axis`` is not a metric axis.
    """
    if x_axis not in axis_names:
        raise ValueError(f"x_axis {x_axis!r} is not one of {list(axis_names)}.")
    d = site[(site["subject"] == subject) & (site["condition"] == condition) & (site["channel"] == channel)]
    if len(axis_names) != 3 or d.empty:
        return None
    others = [a for a in axis_names if a != x_axis]
    rows = [(others[0], others[1]), (others[1], others[0])]            # (series axis, conditioning axis)
    n_cols = max(d[c].nunique() for _, c in rows)
    fig, axes = style.figure("wide", nrows=len(rows), ncols=n_cols, panel_aspect=style.BED_SLICE_PANEL_ASPECT,
                             squeeze=False, sharey=True, layout=style.LAYOUT_ENGINE)
    sem = d["sd"] / np.sqrt(d["n"])                                     # NaN for a single-trial site: no bar
    d = d.assign(sem=sem)
    for i, (s_axis, c_axis) in enumerate(rows):
        s_levels = sorted(d[s_axis].unique())
        colors = _level_colors(len(s_levels))
        c_levels = sorted(d[c_axis].unique())
        for j in range(n_cols):
            ax = axes[i][j]
            if j >= len(c_levels):
                ax.set_visible(False)
                continue
            panel = d[d[c_axis] == c_levels[j]]
            for color, lv in zip(colors, s_levels):
                line = panel[panel[s_axis] == lv].sort_values(x_axis)
                ax.errorbar(line[x_axis], line["mean"], yerr=line["sem"], color=color, marker="o",
                            markersize=style.MARKER_SIZE, linewidth=style.LINE_WIDTH, elinewidth=style.LINE_WIDTH,
                            label=f"{lv:g}")
            label = axis_labels.get(c_axis, c_axis)
            unit = re.search(r"\(([^)]*)\)\s*$", label)
            value = f"{c_levels[j]:g} {unit.group(1)}" if unit else f"{c_levels[j]:g}"
            name = re.sub(r"\s*\([^)]*\)\s*$", "", label)
            # The first panel of a row names the conditioning axis; the others carry only the level and its unit.
            ax.set_title(style.BED_SLICE_FIRST_TITLE.format(cond=name, value=value) if j == 0 else value,
                         fontsize=style.FONT_SIZES["tick"])
            ax.set_xlabel(axis_labels.get(x_axis, x_axis))
        axes[i][0].set_ylabel(response_label)
        last = axes[i][len(c_levels) - 1]
        last.legend(title=axis_labels.get(s_axis, s_axis), fontsize=style.FONT_SIZES["legend"],
                    title_fontsize=style.FONT_SIZES["legend"], loc="upper left", bbox_to_anchor=(1.0, 1.0),
                    frameon=False)
    fig.suptitle(f"{style.BED_VIEW_TITLES['D10']}: {channel} | {condition}\n{response_label}, "
                 f"{style.BED_SLICE_ERROR_NOTE}")
    return fig


def plot_pulse_count(site: pd.DataFrame, counts: np.ndarray, series_axis: str, axis_labels: Mapping[str, str],
                     response_label: str) -> mpl.figure.Figure | None:
    """D11: site mean response against the number of pulses in the train, one panel per channel.

    Frequency and train duration enter only through the pulse count here; points of one colour (``series_axis``) that
    share a count but differ in frequency and duration show how far the count alone explains the response. Log x.

    Args:
        site: ``site_stats`` table.
        counts: Pulse count of each ``site`` row, shape [len(site)].
        series_axis: Axis whose level colours the points (pulse width).
        axis_labels: Axis name -> label.
        response_label: Response label with unit.

    Returns:
        The figure, or ``None`` for an empty table.

    Raises:
        ValueError: If ``counts`` does not match ``site`` row for row.
    """
    if len(counts) != len(site):
        raise ValueError(f"{len(counts)} pulse counts for {len(site)} sites.")
    if site.empty:
        return None
    d = site.assign(count=np.asarray(counts, dtype=np.float64))
    channels = _channels(d)
    levels = sorted(d[series_axis].unique())
    colors = dict(zip(levels, _level_colors(len(levels))))
    ncols = min(len(channels), style.BED_PULSE_COUNT_MAX_COLUMNS)
    nrows = math.ceil(len(channels) / ncols)
    fig, axes = style.figure("double", nrows=nrows, ncols=ncols, panel_aspect=style.BED_PULSE_COUNT_PANEL_ASPECT,
                             squeeze=False,
                             layout=style.LAYOUT_ENGINE)
    flat = _flat(axes)
    for ax, ch in zip(flat, channels):
        part = d[d["channel"] == ch]
        for lv in levels:
            p = part[part[series_axis] == lv]
            ax.scatter(p["count"], p["mean"], color=colors[lv], s=style.MARKER_SIZE ** 2,
                       alpha=style.BED_PULSE_COUNT_ALPHA, label=f"{lv:g}", linewidths=0)
        ax.set_xscale("log")
        ax.set_title(ch, fontsize=style.FONT_SIZES["tick"])
        ax.set_xlabel(style.BED_PULSE_COUNT_LABEL)
        ax.set_ylabel(response_label)
    for ax in flat[len(channels):]:
        ax.set_visible(False)
    flat[0].legend(title=axis_labels.get(series_axis, series_axis), fontsize=style.FONT_SIZES["legend"],
                   title_fontsize=style.FONT_SIZES["legend"], frameon=False)
    fig.suptitle(f"{style.BED_VIEW_TITLES['D11']}\n"
                 f"{style.BED_PULSE_COUNT_SUBTITLE.format(series=axis_labels.get(series_axis, series_axis))}")
    return fig


def plot_cross_session(agree: pd.DataFrame, sites: pd.DataFrame, ref_name: str, unit: str,
                       ref_unit: str) -> mpl.figure.Figure | None:
    """D12: how two recordings of the same sites agree, channel by channel.

    Left: Spearman correlation of site means for every (this channel, reference channel) pair; each row's best cell is
    outlined, so a channel mapping that holds puts the outlines on the same-named cells. Right: the site means of the
    same-named channel pairs against each other (log-log; the scales may differ between recordings).

    Args:
        agree: ``cross_session_agreement`` table.
        sites: ``cross_session_sites`` table.
        ref_name: Name of the reference recording (subtitle).
        unit: Response unit of this recording.
        ref_unit: Response unit of the reference.

    Returns:
        The figure, or ``None`` for an empty table.
    """
    if agree.empty:
        return None
    rows = sorted(agree["channel"].unique())
    cols = sorted(agree["ref_channel"].unique())
    M = np.full((len(rows), len(cols)), np.nan)                                     # [Ca, Cb]
    best = np.zeros(M.shape, dtype=bool)                                            # [Ca, Cb]
    for ch, rc, r, b in zip(agree["channel"], agree["ref_channel"], agree["spearman"], agree["best_for_channel"]):
        M[rows.index(ch), cols.index(rc)] = r
        best[rows.index(ch), cols.index(rc)] = str(b) == "True"
    fig, (ax0, ax1) = style.figure("double", ncols=2, panel_aspect=1.0, layout=style.LAYOUT_ENGINE)
    im = ax0.imshow(M, cmap=style.DIVERGING_CMAP, vmin=-1, vmax=1)
    for i, j in itertools.product(range(len(rows)), range(len(cols))):
        if np.isfinite(M[i, j]):
            ax0.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=style.FONT_SIZES["tick"])
        if best[i, j]:
            ax0.add_patch(mpl.patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=style.OUTLINE_COLOR,
                                                linewidth=style.BED_CROSS_BEST_WIDTH))
    ax0.set_xticks(np.arange(len(cols)), cols, rotation=45, ha="right")
    ax0.set_yticks(np.arange(len(rows)), rows)
    ax0.set_xlabel(style.BED_CROSS_COLUMNS)
    ax0.set_ylabel(style.BED_CROSS_ROWS)
    fig.colorbar(im, ax=ax0, label=style.axis_label("channel_spearman"))
    same = [c for c in rows if c in cols]
    for color, ch in zip(_level_colors(len(same)), same):
        p = sites[(sites["channel"] == ch) & (sites["ref_channel"] == ch)]
        ax1.scatter(p["ref_mean"], p["mean"], color=color, s=style.MARKER_SIZE ** 2, linewidths=0, label=ch)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(style.BED_CROSS_SCATTER_X.format(unit=ref_unit))
    ax1.set_ylabel(style.BED_CROSS_SCATTER_Y.format(unit=unit))
    ax1.set_title(style.BED_CROSS_SCATTER_TITLE, fontsize=style.FONT_SIZES["tick"])
    # Upper left: a positive relation leaves that corner empty.
    ax1.legend(fontsize=style.FONT_SIZES["legend"], frameon=False, loc="upper left",
               markerscale=style.BED_CROSS_LEGEND_MARKER_SCALE)
    style.panel_letters([ax0, ax1])
    n = int(agree["n_sites"].max())
    fig.suptitle(style.BED_VIEW_TITLES["D12"] + "\n" + style.BED_CROSS_SUBTITLE.format(n=n, ref=ref_name))
    return fig


def plot_mean_sd(site: pd.DataFrame, slopes: pd.DataFrame) -> mpl.figure.Figure | None:
    """D6: site SD against site mean on log-log axes, one colour per channel; the fitted slope in the legend.

    Args:
        site: ``site_stats`` table.
        slopes: ``mean_sd_slopes`` table.

    Returns:
        The figure.
    """
    usable = site[(site["n"] >= 2) & (site["mean"] > 0) & (site["sd"] > 0)]
    if usable.empty:
        return None
    fig, ax = style.figure("onehalf", panel_aspect=0.8, layout=style.LAYOUT_ENGINE)
    full = ["subject", "condition", "channel"]
    n_series = len(usable[full].drop_duplicates())
    # Many subjects: one series per (condition, channel), legend shows the median per-subject slope.
    cols = full if n_series <= style.BED_MAX_CHANNEL_ROWS else ["condition", "channel"]
    keys = sorted(tuple(k) for k in usable[cols].drop_duplicates().itertuples(index=False))
    labels = [" | ".join(k) for k in keys]
    for key, lab in zip(keys, labels):
        pts = usable[(usable[cols] == key).all(axis=1)]
        sl = slopes[(slopes[cols] == key).all(axis=1)]["slope"].dropna() if len(slopes) else pd.Series(dtype=float)
        slope = float(sl.median()) if len(sl) else np.nan
        tag = "slope" if cols == full else "median slope"
        st = style.subject_style(lab, labels)
        ax.scatter(pts["mean"], pts["sd"], s=style.MARKER_SIZE ** 2, color=st.color, alpha=0.7,
                   label=f"{lab} ({tag} {slope:.2f})" if np.isfinite(slope) else f"{lab} ({tag} n/a)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(style.axis_label("site_mean"))
    ax.set_ylabel(style.axis_label("site_sd"))
    ax.legend(fontsize=style.FONT_SIZES["tick"])
    fig.suptitle(style.BED_VIEW_TITLES["D6"])
    return fig


def plot_order(points: pd.DataFrame, trend: pd.DataFrame) -> mpl.figure.Figure | None:
    """D7: within-site residual against delivery order, one panel per channel, with Spearman rho in the title.

    Args:
        points: ``order_residuals`` table.
        trend: ``order_trend`` table.

    Returns:
        The figure.
    """
    if not (trend["status"] == "ok").any():
        return None
    keys = [tuple(k) for k in trend[["subject", "condition", "channel"]].itertuples(index=False)]
    keys = keys[: style.BED_MAX_CHANNEL_ROWS]
    fig, axes = style.figure("wide", ncols=max(len(keys), 1), panel_aspect=0.8, squeeze=False, layout=style.LAYOUT_ENGINE)
    for ax, key in zip(axes[0], keys):
        row = trend[(trend["subject"] == key[0]) & (trend["condition"] == key[1]) & (trend["channel"] == key[2])].iloc[0]
        ax.set_title(" | ".join(key), fontsize=style.FONT_SIZES["tick"])
        if row["status"] != "ok":
            _na(ax, str(row["status"]))
            continue
        pts = points[(points["subject"] == key[0]) & (points["condition"] == key[1]) & (points["channel"] == key[2])]
        ax.scatter(pts["order"], pts["residual"], s=style.MARKER_SIZE, color=style.NEUTRAL_GREY, alpha=0.5)
        ax.axhline(0.0, color=style.CALIBRATION_TARGET_COLOR, linewidth=style.REFERENCE_LINE_WIDTH)
        ax.text(0.02, 0.98, rf"$\rho$ = {row['spearman']:.2f}", transform=ax.transAxes, va="top",
                fontsize=style.FONT_SIZES["tick"])
        ax.set_xlabel(style.axis_label("delivery_order"))
    axes[0][0].set_ylabel(style.axis_label("within_site_residual"))
    fig.suptitle(style.BED_VIEW_TITLES["D7"])
    return fig


def plot_reliability(rel: pd.DataFrame, population: pd.DataFrame) -> mpl.figure.Figure | None:
    """D8 at the population level: per (condition, channel), every subject's value and their median and IQR.

    A (condition, channel) with no ok subject writes its status instead of a value (never a bar at 0).

    Args:
        rel: ``reliability`` table (one row per subject).
        population: ``reliability_population`` table.

    Returns:
        The figure.
    """
    if not (population["status"] == "ok").any():
        return None
    fig, axes = style.figure("double", ncols=2, panel_aspect=0.8, layout=style.LAYOUT_ENGINE)
    ax0, ax1 = _flat(axes)
    keys = sorted({(c, ch) for c, ch in zip(population["condition"], population["channel"])})
    labels = [f"{c} | {ch}" if c else str(ch) for c, ch in keys]
    rows_in = len(keys) * style.BED_COVERAGE_ROW_SPACING * style.FONT_SIZES["tick"] / 72.0 + style.DECORATION_HEIGHT
    fig.set_size_inches(fig.get_figwidth(), max(fig.get_figheight(), rows_in))
    for ax, col, status_col, key in ((ax0, "spearman_brown", "reliability_status", "spearman_brown"),
                                     (ax1, "snr_db", "snr_status", "bias_corrected_snr_db")):
        pop = population[population["quantity"] == col].set_index(["condition", "channel"])
        if not (pop["status"] == "ok").any():                    # one note, not a row per key
            note = "; ".join(sorted(set(pop["status"])))
            if status_col == "snr_status":
                note += f" (largest repeated-site fraction {rel['repeated_fraction'].max():.2f})"
            _na(ax, note)
            ax.set_xlabel(style.axis_label(key))
            continue
        for yi, k in enumerate(keys):
            r = pop.loc[k]
            if r["status"] != "ok":
                ax.text(0.0, yi, f" {str(r['status']).split(':')[0]}", va="center", fontsize=style.FONT_SIZES["tick"])
                continue
            sub = rel[(rel["condition"] == k[0]) & (rel["channel"] == k[1]) & (rel[status_col] == "ok")]
            ax.plot(sub[col], np.full(len(sub), yi), linestyle="none", marker="o", markersize=style.MARKER_SIZE,
                    color=style.NEUTRAL_GREY, zorder=2)
            ax.plot([r["q25"], r["q75"]], [yi, yi], color=style.OUTLINE_COLOR, linewidth=style.LINE_WIDTH, zorder=3)
            ax.plot([r["median"]], [yi], linestyle="none", marker="D", markersize=style.MARKER_SIZE * style.BED_HIGHLIGHT_WIDTH_FACTOR,
                    color=style.OUTLINE_COLOR, zorder=4)
        ax.set_yticks(np.arange(len(keys)), labels if ax is ax0 else [])
        ax.set_ylim(-0.5, len(keys) - 0.5)
        ax.invert_yaxis()
        ax.set_xlabel(style.axis_label(key))
        ax.axvline(0.0, color=style.CALIBRATION_TARGET_COLOR, linewidth=style.REFERENCE_LINE_WIDTH)
    style.panel_letters([ax0, ax1])
    fig.suptitle(style.BED_VIEW_TITLES["D8"])
    return fig


def plot_agreement(agree: pd.DataFrame, subject: str, condition: str) -> mpl.figure.Figure | None:
    """D9: matrix of Spearman correlations between the channel maps of one subject and condition.

    Args:
        agree: ``channel_agreement`` table.
        subject: Focus subject.
        condition: Focus condition.

    Returns:
        The figure.
    """
    d = agree[(agree["subject"] == subject) & (agree["condition"] == condition)]
    chans: list[str] = sorted(set(d["channel_a"]) | set(d["channel_b"]))
    if len(chans) < 2:
        return None
    fig, ax = style.figure("onehalf", panel_aspect=1.0, layout=style.LAYOUT_ENGINE)
    M = np.eye(len(chans))                                    # [C, C]
    idx = {c: i for i, c in enumerate(chans)}
    for a, b, r in zip(d["channel_a"], d["channel_b"], d["spearman"]):
        M[idx[a], idx[b]] = M[idx[b], idx[a]] = r
    im = ax.imshow(M, cmap=style.DIVERGING_CMAP, vmin=-1, vmax=1)
    for i, j in itertools.product(range(len(chans)), repeat=2):
        if np.isfinite(M[i, j]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=style.FONT_SIZES["tick"])
    ax.set_xticks(np.arange(len(chans)), chans, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(chans)), chans)
    fig.colorbar(im, ax=ax, label=style.axis_label("channel_spearman"))
    fig.suptitle(f"{style.BED_VIEW_TITLES['D9']}: {subject} | {condition}")
    return fig
