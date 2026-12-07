"""Figures of the surrogate-reconstructed screening views (Hyp D, in-house waveform sweep; user, 2026-12-02).

* :func:`plot_marginal_reconstruction` -- D3 of one surrogate: rows = channels, columns = axes; the truth's marginal
  curve (dashed, black) and the surrogate's predicted marginal curve (its colour) at the drawn prefix.
* :func:`plot_marginal_error_curves` -- median marginal-curve nRMSE vs queries, one panel per axis, one line per
  surrogate (each on its own best design).
* :func:`plot_marginal_reach` -- share of curves at or below a target nRMSE vs queries, same layout.

D4 / D5 reuse ``visualization/bed_screening.py`` (``plot_surfaces``, ``plot_interactions``) on the map tables of
``analysis/bed_waveform_curves.py``.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib as mpl
import pandas as pd

from . import style

__all__ = ["plot_marginal_reconstruction", "plot_marginal_error_curves", "plot_marginal_reach"]


def _ordered(models: Sequence[str]) -> list[str]:
    present = list(dict.fromkeys(models))
    first = [m for m in style.MODEL_ORDER if m in present]
    return first + sorted(set(present) - set(first))


def plot_marginal_reconstruction(truth: pd.DataFrame, pred: pd.DataFrame, model: str, design: str, subject: str,
                                 t: int, total: int, rep: int, axis_labels: Mapping[str, str],
                                 response_label: str, truth_key: str = "truth") -> mpl.figure.Figure:
    """D3 of one surrogate: each channel's marginal curves along every axis, truth vs prediction.

    Args:
        truth: Marginals of the truth maps: ``channel, axis, level, mean``.
        pred: Marginals of the surrogate's predicted maps (same columns).
        model: The surrogate.
        design: Its design label (title).
        subject: Subject tag (title).
        t: Prefix length drawn.
        total: Sequence length.
        rep: Repetition drawn.
        axis_labels: Axis name -> label with unit.
        response_label: Response label with unit.
        truth_key: Key of :data:`style.BED_WAVEFORM_D3_LEGEND` naming the truth (``truth``: a held-back half, the
            in-house split; ``truth_recorded``: the site mean of the recorded trials, SPARC 9).

    Returns:
        The figure.
    """
    channels = list(dict.fromkeys(truth["channel"]))
    axes_names = list(dict.fromkeys(truth["axis"]))
    fig, axes = style.figure("wide", nrows=len(channels), ncols=len(axes_names),
                             panel_aspect=style.BED_WAVEFORM_D3_PANEL_ASPECT, squeeze=False,
                             layout=style.LAYOUT_ENGINE)
    text = style.BED_WAVEFORM_D3_LEGEND
    for i, ch in enumerate(channels):
        for j, a in enumerate(axes_names):
            ax = axes[i][j]
            tr = truth[(truth["channel"] == ch) & (truth["axis"] == a)].sort_values("level")
            pr = pred[(pred["channel"] == ch) & (pred["axis"] == a)].sort_values("level")
            ax.plot(tr["level"], tr["mean"], color=style.OUTLINE_COLOR, linestyle=style.BED_ILLUSTRATION_TARGET_LINESTYLE,
                    marker="o", markersize=style.MARKER_SIZE, linewidth=style.LINE_WIDTH, zorder=2)
            ax.plot(pr["level"], pr["mean"], **style.plot_kwargs(model, label="_nolegend_"))
            if i == 0:
                ax.set_title(axis_labels.get(a, a), fontsize=style.FONT_SIZES["tick"])
            if i == len(channels) - 1:
                ax.set_xlabel(axis_labels.get(a, a))
            if j == 0:
                ax.set_ylabel(f"{ch}\n{response_label}")
    handles = [mpl.lines.Line2D([], [], color=style.OUTLINE_COLOR, linestyle=style.BED_ILLUSTRATION_TARGET_LINESTYLE,
                                marker="o", markersize=style.MARKER_SIZE, linewidth=style.LINE_WIDTH,
                                label=text[truth_key]),
               mpl.lines.Line2D([], [], **{k: v for k, v in style.plot_kwargs(model).items() if k != "label"},
                                label=text["prediction"].format(model=style.model_label(model)))]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles), fontsize=style.FONT_SIZES["legend"],
               frameon=False,
               title=style.BED_WAVEFORM_D3_TITLE.format(view=style.BED_VIEW_TITLES["D3"], subject=subject,
                                                        model=style.model_label(model), design=design, t=t,
                                                        total=total, rep=rep),
               title_fontproperties={"size": style.FONT_SIZES["title"], "weight": "bold"})
    return fig


def _per_axis(frame: pd.DataFrame, value: str, ylabel: str, title: str, designs: Mapping[str, str],
              axis_labels: Mapping[str, str], scale: float = 1.0) -> mpl.figure.Figure:
    """One panel per axis, one line per surrogate: ``value`` vs ``n_queries`` (already aggregated)."""
    axes_names = list(dict.fromkeys(frame["axis"]))
    fig, axes = style.figure("double", ncols=len(axes_names), squeeze=False, sharey=True,
                             layout=style.LAYOUT_ENGINE)
    lw = style.LINE_WIDTH * style.BED_SUMMARY_LINE_SCALE
    for ax, a in zip(axes[0], axes_names):
        for model in _ordered(frame["reconstructor"]):
            d = frame[(frame["axis"] == a) & (frame["reconstructor"] == model)].sort_values("n_queries")
            kw = style.plot_kwargs(model, marker="", linewidth=lw,
                                   label=style.BED_WAVEFORM_LEGEND.format(model=style.model_label(model),
                                                                          design=designs.get(model, "")))
            ax.plot(d["n_queries"], scale * d[value], **kw)
        ax.set_title(style.BED_WAVEFORM_PANEL_TITLE.format(axis=axis_labels.get(a, a)),
                     fontsize=style.FONT_SIZES["tick"])
        ax.set_xlabel(style.axis_label("n_queries"))
        style.set_integer_xaxis(ax)
    axes[0][0].set_ylabel(ylabel)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=len(names), fontsize=style.FONT_SIZES["legend"],
               frameon=False)
    fig.suptitle(title, fontsize=style.FONT_SIZES["title"])
    return fig


def plot_marginal_error_curves(errors: pd.DataFrame, designs: Mapping[str, str],
                               axis_labels: Mapping[str, str]) -> mpl.figure.Figure:
    """Median marginal-curve nRMSE (over channels x reps) vs queries; one panel per axis, one line per surrogate.

    Args:
        errors: Rows ``task_id, rep, reconstructor, axis, n_queries, rmse_norm``.
        designs: Surrogate -> its design label (legend).
        axis_labels: Axis name -> label.

    Returns:
        The figure.
    """
    med = errors.groupby(["reconstructor", "axis", "n_queries"])["rmse_norm"].median().reset_index()
    med["axis"] = pd.Categorical(med["axis"], categories=list(dict.fromkeys(errors["axis"])), ordered=True)
    return _per_axis(med.sort_values(["axis", "n_queries"]).assign(axis=lambda d: d["axis"].astype(str)),
                     "rmse_norm", style.BED_WAVEFORM_ERROR_YLABEL, style.BED_WAVEFORM_ERROR_TITLE, designs,
                     axis_labels)


def plot_marginal_reach(reach: pd.DataFrame, target: float, designs: Mapping[str, str],
                        axis_labels: Mapping[str, str]) -> mpl.figure.Figure:
    """Share of marginal curves at or below ``target`` nRMSE vs queries; one panel per axis, one line per surrogate.

    Args:
        reach: :func:`~pfns4neurostim.analysis.bed_waveform_curves.marginal_reach` output.
        target: The threshold (title).
        designs: Surrogate -> its design label (legend).
        axis_labels: Axis name -> label.

    Returns:
        The figure.
    """
    fig = _per_axis(reach, "share", style.BED_REACH_YLABEL, style.BED_WAVEFORM_REACH_TITLE.format(target=target),
                    designs, axis_labels, scale=100.0)
    for ax in fig.axes:
        ax.set_ylim(*style.BED_WAVEFORM_REACH_YLIM)
    return fig
