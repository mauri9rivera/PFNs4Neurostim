"""Figures of the synthetic recruitment-curve prior (finetuning plan, Steps 4 and 7).

:func:`prior_predictive_check` draws the Step 4 check from the run's CSVs only (``tidy.csv``, ``curves.csv``,
``summary.csv`` of :mod:`pfns4neurostim.analysis.recruitment_prior_check`), so ``--replot`` never re-runs the check.
Every colour, label and size comes from :mod:`pfns4neurostim.visualization.style`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from pfns4neurostim.visualization import style

__all__ = ["prior_predictive_check"]

#: Panel columns of :func:`prior_predictive_check`: the overlaid fits, then one histogram per statistic, then shares.
_HIST_STATISTICS: tuple[str, ...] = ("s50_hat", "width_hat", "snr_db_hat")
_SHARE_QUANTITIES: tuple[str, ...] = ("flat_share", "saturated_share")
_SHARE_LABELS: dict[str, str] = {"flat_share": "Flat", "saturated_share": "Saturated"}
_FIGURE_NAME = "prior_predictive_check"


def prior_predictive_check(tidy: pd.DataFrame, curves: pd.DataFrame, summary: pd.DataFrame, out_dir: str
                           ) -> list[str]:
    """Recorded against design-matched synthetic recruitment curves, one row per real-task config.

    Columns: normalised isotonic fits (recorded in the outline colour, synthetic in grey); histograms of the
    half-maximal intensity, the rise width and the SNR over non-flat tasks (density, so the 100 synthetic draws per
    task and the recorded tasks share an axis); flat and saturated shares, recorded against synthetic.

    Args:
        tidy: ``tidy.csv`` of the check.
        curves: ``curves.csv`` of the check.
        summary: ``summary.csv`` of the check.
        out_dir: Run directory.

    Returns:
        The written file paths (SVG only).
    """
    groups: Sequence[str] = list(dict.fromkeys(tidy["group"]))
    ncols = 2 + len(_HIST_STATISTICS)
    fig, axs = style.figure("full", nrows=len(groups), ncols=ncols, squeeze=False)
    for r, group in enumerate(groups):
        g = tidy[tidy["group"] == group]
        ax = axs[r, 0]
        for source in ("synthetic", "real"):
            c = curves[(curves["group"] == group) & (curves["source"] == source)]
            for _, one in c.groupby(["task_id", "draw"], sort=False):
                ax.plot(one["x"], one["u"], color=style.PRIOR_CHECK_COLORS[source],
                        alpha=style.PRIOR_CHECK_CURVE_ALPHA)
        ax.set_title(style.PRIOR_CHECK_GROUP_TITLES.get(group, group))
        ax.set_xlabel(style.axis_label("ppc_x"))
        ax.set_ylabel(style.axis_label("ppc_u"))
        for c_idx, stat in enumerate(_HIST_STATISTICS, start=1):
            ax = axs[r, c_idx]
            values = {s: g[(g["source"] == s) & ~g["flat"].astype(bool)][stat].astype(float).dropna()
                      for s in ("synthetic", "real")}
            pooled = np.concatenate([v.to_numpy() for v in values.values()])
            if pooled.size == 0:
                continue
            bins = np.histogram_bin_edges(pooled, bins=style.PRIOR_CHECK_HIST_BINS)
            for source, v in values.items():
                if len(v):
                    ax.hist(v, bins=bins, density=True, color=style.PRIOR_CHECK_COLORS[source],
                            alpha=style.PRIOR_CHECK_HIST_ALPHA, label=style.PRIOR_CHECK_SOURCE_LABELS[source])
            ax.set_xlabel(style.axis_label(stat))
        ax = axs[r, ncols - 1]
        s = summary[summary["group"] == group].set_index("quantity")
        idx = np.arange(len(_SHARE_QUANTITIES))
        width = 1.0 / (len(("synthetic", "real")) + 1)
        for k, source in enumerate(("synthetic", "real")):
            ax.bar(idx + k * width, [float(s.loc[q, source]) for q in _SHARE_QUANTITIES], width=width,
                   color=style.PRIOR_CHECK_COLORS[source], label=style.PRIOR_CHECK_SOURCE_LABELS[source])
        ax.set_xticks(idx + width / 2)
        ax.set_xticklabels([_SHARE_LABELS[q] for q in _SHARE_QUANTITIES])
        ax.set_ylabel(style.axis_label("ppc_share"))
    axs[0, ncols - 1].legend()
    return style.save_figure(fig, out_dir, _FIGURE_NAME, formats=("svg",))
