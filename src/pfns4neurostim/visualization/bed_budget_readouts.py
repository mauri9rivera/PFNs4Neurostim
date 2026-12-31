"""Figure of E1: every design in the (regret, R^2) plane at each declared query count (Hyp D).

One panel per query count. Colour = reconstructor, marker = design (``style.BED_E1_DESIGNS``), open marker = a sequence
the other model drove (cross reconstruction). A point is the median over tasks of the per-task mean over reps; the
spread is in the tables. The star is the split-half reference. Tables come from ``analysis/bed_budget_readouts.py``.
"""
from __future__ import annotations

import math
from typing import Sequence

import matplotlib as mpl
import pandas as pd
from matplotlib.lines import Line2D

from . import style

__all__ = ["plot_regret_r2_plane"]


def plot_regret_r2_plane(summary: pd.DataFrame, reference: pd.DataFrame, regret: str,
                         exclude: Sequence[str] = ()) -> mpl.figure.Figure:
    """Draw the plane (up and to the left is better).

    Args:
        summary: :func:`~pfns4neurostim.analysis.bed_budget_readouts.summarise` output.
        reference: Split-half reference, one row per task (``r2_all``, ``recommended_regret``; NaN rows are not drawn).
        regret: Regret column on the x axis.
        exclude: Reconstructors left out.

    Returns:
        The figure.

    Raises:
        KeyError: If a design type has no marker in the style module.
        ValueError: If nothing is left to draw.
    """
    rows = summary[~summary["reconstructor"].isin(list(exclude))]
    if rows.empty:
        raise ValueError("no reconstructor left to draw.")
    unknown = sorted(set(rows["design_type"]) - set(style.BED_E1_DESIGNS))
    if unknown:
        raise KeyError(f"design(s) {unknown} have no marker; add them to BED_E1_DESIGNS in visualization/style.py.")
    counts = sorted(int(n) for n in rows["n_queries"].unique())
    ncols = min(style.BED_E1_PANELS_PER_ROW, len(counts))
    nrows = math.ceil(len(counts) / ncols)
    # The reference has no cumulative or best-queried regret: it is not a query sequence.
    ref = reference[["recommended_regret", "r2_all"]].dropna() if regret == "recommended_regret" else pd.DataFrame()
    fig, axes = style.figure("double", nrows=nrows, ncols=ncols, squeeze=False, sharey=True,
                             sharex=regret != "cumulative_regret", panel_aspect=style.BED_E1_PANEL_ASPECT,
                             layout=style.LAYOUT_ENGINE)
    flat = list(axes.ravel())
    for ax, n in zip(flat, counts):
        for r in rows[rows["n_queries"] == n].itertuples():
            color = style.model_color(r.reconstructor)
            ax.plot(getattr(r, regret), r.r2_all, linestyle="none", marker=style.BED_E1_DESIGNS[r.design_type][0],
                    markersize=style.BED_E1_MARKER_SIZE, markeredgecolor=color,
                    markerfacecolor="none" if r.is_cross else color)
        if len(ref):
            ax.plot(ref["recommended_regret"].median(), ref["r2_all"].median(), linestyle="none",
                    marker=style.BED_E1_REFERENCE_MARKER, color=style.NEUTRAL_GREY, ms=style.BED_E1_REFERENCE_SIZE)
        ax.set_title(style.BED_E1_PANEL_TITLE.format(n=n), fontsize=style.FONT_SIZES["tick"])
    for ax in flat[len(counts):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(style.BED_E1_YLABEL)
    last_row = len(counts) - (nrows - 1) * ncols                      # panels in the bottom row
    axes[-1, (last_row - 1) // 2].set_xlabel(style.axis_label(regret))        # one centred label: too long for a panel

    present = set(rows["reconstructor"])
    models = [m for m in style.MODEL_ORDER if m in present] + sorted(present - set(style.MODEL_ORDER))
    handles = [Line2D([], [], linestyle="none", marker="o", color=style.model_color(m),
                      ms=style.BED_E1_MARKER_SIZE, label=style.model_label(m))
               for m in models]
    drawn = {style.BED_E1_DESIGNS[k] for k in rows["design_type"]}
    handles += [Line2D([], [], linestyle="none", marker=mk, color=style.OUTLINE_COLOR,
                       ms=style.BED_E1_MARKER_SIZE, label=name)
                for mk, name in dict.fromkeys(style.BED_E1_DESIGNS.values()) if (mk, name) in drawn]
    if rows["is_cross"].any():
        handles.append(Line2D([], [], linestyle="none", marker="o", markerfacecolor="none",
                              markeredgecolor=style.OUTLINE_COLOR, ms=style.BED_E1_MARKER_SIZE, label=style.BED_E1_CROSS_LABEL))
    if len(ref):
        handles.append(Line2D([], [], linestyle="none", marker=style.BED_E1_REFERENCE_MARKER, color=style.NEUTRAL_GREY,
                              ms=style.BED_E1_REFERENCE_SIZE, label=style.BED_E1_REFERENCE_LABEL))
    fig.legend(handles=handles, loc="outside lower center", ncols=style.BED_E1_LEGEND_COLUMNS,
               fontsize=style.FONT_SIZES["legend"], frameon=False)
    return fig
