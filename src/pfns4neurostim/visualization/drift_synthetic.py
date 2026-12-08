"""Figures of the synthetic drift benchmark (Hyp E, task-plan Step 16), drawn from a synthetic run's tables and sessions.

* :func:`plot_truth_maps` -- the expected-response map E[y | electrode, j] of one draw per scenario at the first, middle
  and last stimulation;
* :func:`plot_regret_by_ground_truth` -- each model's pick regret under the three ground truths, per scenario and delivery
  protocol (``analysis/drift_synthetic_audit.regret_table``);
* :func:`plot_mean_error_by_steps_ahead` -- the error of each model's forecast mean against the truth over the number of
  stimulations ahead (``analysis/drift_synthetic_audit.error_by_steps_table``);
* :func:`plot_drift_magnitude` -- A2: how much the maps change, recorded implants against synthetic scenarios
  (``analysis/drift_diagnostics.drift_magnitude_table``).

Every function takes plain tables / sessions and returns a figure; everything visual comes from :mod:`.style`. Descriptive
only: no verdict.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import matplotlib as mpl
import numpy as np
import pandas as pd

from ..analysis.drift_synthetic_audit import GROUND_TRUTHS, split_implant
from . import style
from .drift import implant_label
from .drift_forecast import _grid_image, _ordered_models

__all__ = ["plot_truth_maps", "plot_regret_by_ground_truth", "plot_mean_error_by_steps_ahead", "plot_drift_magnitude"]


def _scenario_label(scenario: str) -> str:
    """Display name of a scenario (:data:`style.DRIFT_SYNTHETIC_SCENARIO_LABELS`, else the id with spaces)."""
    return style.DRIFT_SYNTHETIC_SCENARIO_LABELS.get(scenario, scenario.replace("_", " "))


def _protocol_label(protocol: str) -> str:
    """Display name of a delivery protocol (:data:`style.DRIFT_SYNTHETIC_PROTOCOL_LABELS`, else the id)."""
    return style.DRIFT_SYNTHETIC_PROTOCOL_LABELS.get(protocol, protocol)


def plot_truth_maps(sessions: Mapping[str, Any]) -> mpl.figure.Figure:
    """Truth maps of the first draw of each scenario at the first, middle and last stimulation.

    The truth does not depend on the delivery protocol, so each scenario is drawn from its first implant. Each row has its
    own colour scale (0 to a high percentile of the row's maps), so a gain change or a moving peak is visible within it.

    Args:
        sessions: Synthetic sessions by implant id (attributes ``ch2xy`` [E, 2], ``emg_names`` and ``truth``
            ``{muscle: [J, E]}``).

    Returns:
        The figure.
    """
    first: dict[str, Any] = {}
    for implant, session in sessions.items():
        first.setdefault(split_implant(implant)[0], session)
    fractions = style.DRIFT_SYNTHETIC_TRUTH_FRACTIONS
    fig, axes = style.figure(style.DRIFT_SYNTHETIC_TRUTH_WIDTH, nrows=len(first), ncols=len(fractions),
                             panel_aspect=style.DRIFT_SYNTHETIC_PANEL_ASPECT, layout=style.LAYOUT_ENGINE, squeeze=False)
    for row, (scenario, session) in enumerate(first.items()):
        truth = np.asarray(session.truth[session.emg_names[0]], dtype=float)           # [J, E]
        xy = np.asarray(session.ch2xy).astype(int)                                    # [E, 2]
        js = [int(round(f * (truth.shape[0] - 1))) for f in fractions]
        vmax = float(np.percentile(truth[js], style.DRIFT_ILLUSTRATION_VMAX_PERCENTILE))
        for col, j in enumerate(js):
            ax = axes[row, col]
            image = ax.imshow(_grid_image(truth[j], xy), origin="lower", cmap=style.SEQUENTIAL_CMAP, vmin=0.0, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(style.DRIFT_SYNTHETIC_TRUTH_TITLE.format(j=j))
        axes[row, 0].set_ylabel(_scenario_label(scenario))
        fig.colorbar(image, ax=axes[row, :], fraction=style.DRIFT_SYNTHETIC_COLORBAR_FRACTION,
                     label=style.axis_label("truth_response"))
    fig.suptitle(style.DRIFT_SYNTHETIC_TITLES["truth"])
    return fig


def _scenario_grid(table: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Scenarios (columns) and protocols (rows) of a table with ``scenario`` / ``protocol`` columns, in order of appearance."""
    return list(dict.fromkeys(table["scenario"])), list(dict.fromkeys(table["protocol"]))


def _grid_figure(table: pd.DataFrame) -> tuple[mpl.figure.Figure, np.ndarray, list[str], list[str]]:
    """Figure with one panel per (protocol, scenario) of ``table`` on shared axes, each titled by both."""
    scenarios, protocols = _scenario_grid(table)
    fig, axes = style.figure(style.DRIFT_SYNTHETIC_GRID_WIDTH, nrows=len(protocols), ncols=len(scenarios),
                             panel_aspect=style.DRIFT_SYNTHETIC_GRID_ASPECT, layout=style.LAYOUT_ENGINE, squeeze=False,
                             sharex=True, sharey=True)
    for row, protocol in enumerate(protocols):
        for col, scenario in enumerate(scenarios):
            axes[row, col].set_title(style.DRIFT_SYNTHETIC_PANEL_TITLE.format(
                scenario=_scenario_label(scenario), protocol=_protocol_label(protocol)))
    return fig, axes, scenarios, protocols


def plot_regret_by_ground_truth(regret: pd.DataFrame, *, restricted: bool = False) -> mpl.figure.Figure:
    """Mean pick regret of every model under the three ground truths, per scenario (columns) and protocol (rows).

    One row of three markers per model (marker = ground truth, colour = model) with its bootstrap interval; the markers
    of a model sharing a panel make the effect of the ground truth on the model ranking visible.

    Args:
        regret: ``regret_table`` of the audit.
        restricted: Draw the rows restricted to the origins where all three ground truths are defined, instead of all.

    Returns:
        The figure.
    """
    table = regret[regret["restricted"] == restricted]
    order = _ordered_models(list(dict.fromkeys(table["model"])), None)
    fig, axes, scenarios, protocols = _grid_figure(table)
    offsets = np.linspace(-1.0, 1.0, len(GROUND_TRUTHS)) * style.DRIFT_SYNTHETIC_MARKER_SPREAD
    for row, protocol in enumerate(protocols):
        for col, scenario in enumerate(scenarios):
            ax = axes[row, col]
            panel = table[(table["scenario"] == scenario) & (table["protocol"] == protocol)]
            for i, model in enumerate(order):
                for off, truth in zip(offsets, GROUND_TRUTHS):
                    d = panel[(panel["model"] == model) & (panel["ground_truth"] == truth)]
                    if d.empty:
                        continue
                    r = d.iloc[0]
                    ax.errorbar(r["mean_regret"], i + off, xerr=[[r["mean_regret"] - r["ci_low"]],
                                                                 [r["ci_high"] - r["mean_regret"]]],
                                color=style.model_color(model), marker=style.DRIFT_SYNTHETIC_GT_MARKERS[truth],
                                markersize=style.MARKER_SIZE, lw=style.REFERENCE_LINE_WIDTH, ls="")
            if row == len(protocols) - 1:
                ax.set_xlabel(style.axis_label("mean_regret_rel"))
    axes[0, 0].set_yticks(range(len(order)), [style.model_label(m) for m in order])    # the axes are shared
    axes[0, 0].set_ylim(len(order) - 0.5, -0.5)
    handles = [mpl.lines.Line2D([], [], ls="", marker=style.DRIFT_SYNTHETIC_GT_MARKERS[t], color=style.NEUTRAL_GREY,
                                ms=style.MARKER_SIZE) for t in GROUND_TRUTHS]
    fig.legend(handles, [style.DRIFT_SYNTHETIC_GT_LABELS[t] for t in GROUND_TRUTHS], loc="outside lower center",
               ncol=len(handles), frameon=False, fontsize=style.FONT_SIZES["legend"])
    fig.suptitle(style.DRIFT_SYNTHETIC_TITLES["regret"].format(ci=float(table["ci_level"].iloc[0])))
    return fig


def plot_mean_error_by_steps_ahead(
    error_by_steps: pd.DataFrame, *, models: Sequence[str] | None = None
) -> mpl.figure.Figure:
    """Absolute error of each model's forecast mean against the truth over the steps ahead, per scenario and protocol.

    Lines are the mean over draws of the error as a fraction of the channel's truth range, bands +-
    :data:`style.DRIFT_SE_BAND_MULTIPLE` standard errors over draws.

    Args:
        error_by_steps: ``error_by_steps_table`` of the audit.
        models: Models drawn; default every model of the table in :data:`style.DRIFT_MODEL_ORDER`.

    Returns:
        The figure.
    """
    order = _ordered_models(list(dict.fromkeys(error_by_steps["model"])), models)
    fig, axes, scenarios, protocols = _grid_figure(error_by_steps)
    k = style.DRIFT_SE_BAND_MULTIPLE
    for row, protocol in enumerate(protocols):
        for col, scenario in enumerate(scenarios):
            ax = axes[row, col]
            panel = error_by_steps[(error_by_steps["scenario"] == scenario) & (error_by_steps["protocol"] == protocol)]
            for model in order:
                d = panel[panel["model"] == model].sort_values("steps_ahead")
                if d.empty:
                    continue
                kw = style.plot_kwargs(model, marker="")
                line = ax.plot(d["steps_ahead"], d["abs_err_mean"], **kw)[0]
                ax.fill_between(d["steps_ahead"], d["abs_err_mean"] - k * d["abs_err_se"].fillna(0.0),
                                d["abs_err_mean"] + k * d["abs_err_se"].fillna(0.0), color=line.get_color(),
                                alpha=style.BAND_ALPHA, lw=0)
            if row == len(protocols) - 1:
                ax.set_xlabel(style.axis_label("steps_ahead"))
            if col == 0:
                ax.set_ylabel(style.axis_label("abs_err_per_range"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), style.DRIFT_LEGEND_MAX_COLUMNS),
               frameon=False, fontsize=style.FONT_SIZES["legend"])
    fig.suptitle(style.DRIFT_SYNTHETIC_TITLES["error"].format(k=k))
    return fig


def plot_drift_magnitude(
    invivo: pd.DataFrame,
    synthetic: pd.DataFrame,
    *,
    block_stimulations: int,
    horizon_stimulations: int,
) -> mpl.figure.Figure:
    """A2: the drift-magnitude measures of the recorded implants next to those of the synthetic scenarios.

    One panel per measure (:data:`style.DRIFT_MAGNITUDE_PANELS`); one row per recorded implant (its block span in the
    label: shorter sessions span fewer stimulations) and, per synthetic scenario, one row on the delivered responses
    (comparable with the recordings) and one on the truth (the same blocks without noise). Dots are channels, the bar
    their median. Descriptive only.

    Args:
        invivo: ``drift_magnitude`` table of the recorded run (``value == 'y'``).
        synthetic: ``drift_magnitude`` table of the synthetic run (``value`` in ``{'y', 'mu'}``).
        block_stimulations: Block size of both tables (title).
        horizon_stimulations: Horizon of both tables (title).

    Returns:
        The figure.
    """
    rows: list[tuple[str, pd.DataFrame, str, str]] = []                  # (label, channels, colour key, value)
    for implant, d in invivo.groupby("implant", sort=False):
        rows.append((style.DRIFT_MAGNITUDE_INVIVO_ROW.format(implant=implant_label(implant),
                                                              span=int(d["span_stimulations"].median())),
                     d, implant, "y"))
    for implant in dict.fromkeys(synthetic["implant"]):
        scenario, protocol = split_implant(implant)
        for value in ("y", "mu"):
            d = synthetic[(synthetic["implant"] == implant) & (synthetic["value"] == value)]
            if not d.empty:
                rows.append((style.DRIFT_MAGNITUDE_SYNTHETIC_ROW[value].format(scenario=_scenario_label(scenario)),
                             d, implant, value))
    colors = style.implant_colors(list(dict.fromkeys(r[2] for r in rows)))
    panels = style.DRIFT_MAGNITUDE_PANELS
    width = style.FIG_WIDTHS["wide"]
    aspect = len(rows) * style.DRIFT_MAGNITUDE_ROW_HEIGHT / (width / len(panels))
    fig, axes = style.figure("wide", nrows=1, ncols=len(panels), panel_aspect=aspect, sharey=True,
                             layout=style.LAYOUT_ENGINE, squeeze=False)
    rng = np.random.default_rng(0)                                         # display jitter only
    for ax, (col, label) in zip(axes[0], panels):
        for i, (_, d, key, value) in enumerate(rows):
            v = d[col].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            y = i + rng.uniform(-style.DRIFT_MAGNITUDE_DOT_JITTER, style.DRIFT_MAGNITUDE_DOT_JITTER, v.size)
            ax.scatter(v, y, s=(style.MARKER_SIZE * 1.1) ** 2, color=colors[key], alpha=style.DRIFT_MAGNITUDE_DOT_ALPHA,
                       marker=style.DRIFT_MAGNITUDE_MARKERS[value], lw=0)
            if v.size:
                med = float(np.median(v))
                ax.plot([med, med], [i - 0.35, i + 0.35], color=style.OUTLINE_COLOR, lw=style.LINE_WIDTH * 2)
        for edge in range(len(rows) - 1):
            ax.axhline(edge + 0.5, color=style.NEUTRAL_GREY, lw=style.REFERENCE_LINE_WIDTH, alpha=0.4)
        ax.set_xlabel(label)
    axes[0, 0].set_yticks(range(len(rows)), [r[0] for r in rows])
    axes[0, 0].set_ylim(len(rows) - 0.5, -0.5)
    handles = [mpl.lines.Line2D([], [], ls="", marker=style.DRIFT_MAGNITUDE_MARKERS[v], color=style.NEUTRAL_GREY,
                                ms=style.MARKER_SIZE) for v in ("y", "mu")]
    handles.append(mpl.lines.Line2D([], [], color=style.OUTLINE_COLOR, lw=style.LINE_WIDTH * 2))
    labels = [style.DRIFT_MAGNITUDE_LEGEND[v] for v in ("y", "mu")] + ["median over channels"]
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False,
               fontsize=style.FONT_SIZES["legend"])
    fig.suptitle(style.DRIFT_MAGNITUDE_TITLE.format(block=block_stimulations, horizon=horizon_stimulations))
    return fig
