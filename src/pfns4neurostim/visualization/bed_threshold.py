"""Figures of E2, queries to a reconstruction threshold (Hyp D; user, 2026-12-04).

* :func:`plot_threshold_reach` -- share of cells past ``tau`` by each query count, one panel per crossing definition
  (first, sustained), one line per system (each surrogate on its best own design, references lighter).
* :func:`plot_tau_sensitivity` -- the threshold sweep: median queries to tau (IQR band) and the share of cells not
  reached within the budget, vs tau, one column per crossing definition; the declared tau marked.

Tables come from ``analysis/bed_threshold.py``; every style decision from ``style``.
"""
from __future__ import annotations

from typing import Mapping

import matplotlib as mpl
import numpy as np
import pandas as pd

from . import style

__all__ = ["plot_threshold_reach", "plot_tau_sensitivity"]


def _line_kwargs(model: str, role: str, label: str) -> dict[str, object]:
    """``ax.plot`` kwargs of one system: the model's style; a reference system lighter and thinner."""
    lw = style.LINE_WIDTH * style.BED_SUMMARY_LINE_SCALE
    if role == "reference":
        return style.plot_kwargs(model, marker="", label=label, alpha=style.BED_E2_REFERENCE_ALPHA,
                                 linewidth=style.LINE_WIDTH * style.BED_E2_REFERENCE_WIDTH)
    return style.plot_kwargs(model, marker="", label=label, linewidth=lw)


def _systems(frame: pd.DataFrame, systems: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """(reconstructor, design_label, role, legend) in drawing order: best systems first, model order inside."""
    order = {m: i for i, m in enumerate(style.MODEL_ORDER)}
    rows = sorted(systems.itertuples(), key=lambda r: (r.role != "best", order.get(r.reconstructor, len(order)),
                                                       r.design_label))
    present = set(zip(frame["reconstructor"], frame["design_label"]))
    return [(r.reconstructor, r.design_label, r.role,
             style.BED_E2_LEGEND.format(model=style.model_label(r.reconstructor), design=r.design))
            for r in rows if (r.reconstructor, r.design_label) in present]


def _legend(fig: mpl.figure.Figure, ax: mpl.axes.Axes) -> None:
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=min(len(names), 4),
               fontsize=style.FONT_SIZES["legend"], frameon=False)


def _ceiling_name(relative_to: str) -> str:
    """Display name of a per-task ceiling column (the column name when the style has no entry)."""
    return style.BED_E2_CEILING_NAMES.get(relative_to, relative_to)


def plot_threshold_reach(share: pd.DataFrame, systems: pd.DataFrame, tau: float,
                         readout_label: str, relative_to: str | None = None) -> mpl.figure.Figure:
    """Share of cells that reached ``tau`` by each query count; columns = crossing definitions.

    Args:
        share: :func:`~pfns4neurostim.analysis.bed_threshold.reach_share` rows of the drawn systems.
        systems: :func:`~pfns4neurostim.analysis.bed_threshold.system_cells` output.
        tau: The threshold (title).
        readout_label: Display name of the readout (title).
        relative_to: Per-task ceiling column when ``tau`` is a fraction of it (title), else None.

    Returns:
        The figure.
    """
    crossings = list(dict.fromkeys(share["crossing"]))
    fig, axes = style.figure("double", ncols=len(crossings), squeeze=False, sharey=True, layout=style.LAYOUT_ENGINE)
    for ax, c in zip(axes[0], crossings):
        part = share[share["crossing"] == c]
        for recon, label, role, legend in _systems(part, systems):
            d = part[(part["reconstructor"] == recon) & (part["design_label"] == label)].sort_values("n_queries")
            ax.plot(d["n_queries"], style.BED_E2_PERCENT * d["share"], **_line_kwargs(recon, role, legend))
        ax.set_title(style.BED_E2_CROSSING_TITLES[c], fontsize=style.FONT_SIZES["tick"])
        ax.set_xlabel(style.axis_label("n_queries"))
        ax.set_ylim(0.0, style.BED_E2_PERCENT)
        style.set_integer_xaxis(ax)
    axes[0][0].set_ylabel(style.BED_E2_REACH_YLABEL)
    _legend(fig, axes[0][0])
    title = (style.BED_E2_REACH_TITLE.format(readout=readout_label, tau=tau) if relative_to is None else
             style.BED_E2_REACH_TITLE_RELATIVE.format(readout=readout_label, tau=tau, ceiling=_ceiling_name(relative_to)))
    fig.suptitle(title, fontsize=style.FONT_SIZES["title"])
    return fig


def plot_tau_sensitivity(sweep: pd.DataFrame, systems: pd.DataFrame, tau: float, readout_label: str,
                         budget: Mapping[str, int] | int, relative_to: str | None = None) -> mpl.figure.Figure:
    """The threshold sweep: median queries to tau (top) and the share not reached (bottom), vs tau.

    A median that falls among censored cells is drawn as an open marker at the budget (the median is "more than the
    budget"); the IQR band is drawn where both quartiles are reached.

    Args:
        sweep: :func:`~pfns4neurostim.analysis.bed_threshold.tau_sweep` output.
        systems: :func:`~pfns4neurostim.analysis.bed_threshold.system_cells` output.
        tau: The declared threshold (vertical marker).
        readout_label: Display name of the readout.
        budget: The run's query budget (y position of an unreached median).
        relative_to: Per-task ceiling column when the sweep is in fractions of it (title, x label), else None.

    Returns:
        The figure.
    """
    crossings = list(dict.fromkeys(sweep["crossing"]))
    fig, axes = style.figure("double", nrows=2, ncols=len(crossings), squeeze=False, sharex=True, sharey="row",
                             layout=style.LAYOUT_ENGINE)
    top = float(budget if isinstance(budget, int) else max(budget.values()))
    for j, c in enumerate(crossings):
        part = sweep[sweep["crossing"] == c]
        for recon, label, role, legend in _systems(part, systems):
            d = part[(part["reconstructor"] == recon) & (part["design_label"] == label)].sort_values("tau")
            kw = _line_kwargs(recon, role, legend)
            ax = axes[0][j]
            ax.plot(d["tau"], d["median"], **kw)
            if role == "best":
                ok = d["q25"].notna() & d["q75"].notna()
                ax.fill_between(d["tau"][ok], d["q25"][ok], d["q75"][ok], color=kw["color"],
                                alpha=style.BED_E2_BAND_ALPHA, lw=0)
            cens = d[d["median_censored"]]
            ax.plot(cens["tau"], np.full(len(cens), top), linestyle="", marker=style.BED_E2_CENSORED_MARKER,
                    markerfacecolor="none", markeredgecolor=kw["color"], ms=style.MARKER_SIZE, label="_nolegend_",
                    alpha=kw.get("alpha", 1.0))
            axes[1][j].plot(d["tau"], style.BED_E2_PERCENT * d["censored_share"], **{**kw, "label": "_nolegend_"})
        axes[0][j].set_title(style.BED_E2_CROSSING_TITLES[c], fontsize=style.FONT_SIZES["tick"])
        axes[1][j].set_xlabel(style.BED_E2_TAU_XLABEL.format(readout=readout_label) if relative_to is None else
                              style.BED_E2_TAU_XLABEL_RELATIVE.format(readout=readout_label,
                                                                      ceiling=_ceiling_name(relative_to)))
        axes[1][j].set_ylim(0.0, style.BED_E2_PERCENT)
        for ax in (axes[0][j], axes[1][j]):
            ax.axvline(tau, color=style.OUTLINE_COLOR, linestyle=style.BED_E2_TAU_LINESTYLE,
                       linewidth=style.REFERENCE_LINE_WIDTH)
    axes[0][0].set_ylabel(style.BED_E2_MEDIAN_YLABEL)
    axes[1][0].set_ylabel(style.BED_E2_CENSORED_YLABEL)
    _legend(fig, axes[0][0])
    title = (style.BED_E2_SWEEP_TITLE.format(readout=readout_label, tau=tau) if relative_to is None else
             style.BED_E2_SWEEP_TITLE_RELATIVE.format(readout=readout_label, tau=tau, ceiling=_ceiling_name(relative_to)))
    fig.suptitle(title, fontsize=style.FONT_SIZES["title"])
    return fig
