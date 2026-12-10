"""Figures of the BED reconstruction runs (Hyp D, task plan Step 10).

* :func:`plot_error_curves` -- error vs queries per (design, reconstructor).
* :func:`plot_reconstruction_illustration` -- how each reconstructor rebuilds one task's response curve(s) from the
  first t queries of its OWN design sequence, against the recorded values (one figure per task and design type, every
  model on its own design; the data are assembled, and the reconstructors refitted, in
  ``experiments/bed_reconstruction_figures.py``).

Error curves: one panel per reconstructor (colour = the reconstructor, from ``style``), one line per design (linestyle and shade =
the design, :func:`style.series_style`): the median over tasks and reps of a held-out readout at each query count, with
the inter-quartile band. A fixed (P1) design has no query order, so it is drawn as one marker at its size (median, IQR
whiskers). The aggregation is per site set first (each cell's readout), then across cells.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import style

__all__ = ["plot_error_curves", "target_reach", "plot_target_reach", "paired_differences",
           "plot_paired_differences", "plot_calibration", "deployment_view", "plot_design_matrix", "design_display_label", "ReconSnapshot", "ReconIllustration",
           "plot_reconstruction_illustration", "interval_z",
           "response_reference", "as_percent_of_max", "elpd_differences", "plot_elpd", "plot_elpd_hbmep_style",
           "split_queried_trials", "plot_reconstruction_illustration_hbmep", "plot_reconstruction_illustration_models"]

#: Quantiles of the band / whiskers around the median.
_IQR: tuple[float, float] = (0.25, 0.75)
#: Legend columns below the panels.
_LEGEND_COLUMNS: int = 2


def design_display_label(label: str) -> str:
    """``max_variance:tabpfn_v2_5`` -> ``max_variance (TabPFN-2.5 design)``; a model-free label is kept."""
    name, _, model = label.partition(":")
    return f"{name} ({style.model_label(model)} design)" if model else name


def plot_error_curves(steps: pd.DataFrame, cells: pd.DataFrame, readout: str, exclude: Sequence[str] = (),
                      band: bool = True):
    """Median (IQR) of ``readout`` vs the number of queries, every reconstructor in one panel (user, 2026-11-27).

    Colour = the reconstructor (its ``style`` colour, shaded per design), linestyle = the design
    (:func:`style.series_style`); a legend entry names both. The median line is
    :data:`style.BED_SUMMARY_LINE_SCALE` times the base line width.

    Args:
        steps: ``tables/steps.csv`` of a run.
        cells: ``tables/cells.csv`` of a run (fixed designs: one row per cell).
        readout: Column of ``steps`` to plot (e.g. ``rmse_norm_all``).
        exclude: Reconstructors left out of the figure (``figures.curves_exclude``; their rows stay in the tables).
        band: Draw the inter-quartile band (the error-curve figure of a run draws none since 2026-12-01, user; the
            calibration figure keeps it).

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
    lw = style.LINE_WIDTH * style.BED_SUMMARY_LINE_SCALE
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
                            markersize=style.MARKER_SIZE + 1, linestyle="none", linewidth=lw, label=name)
                continue
            g = rows.groupby("n_queries")[readout]
            q = g.quantile([_IQR[0], 0.5, _IQR[1]]).unstack()                     # [n_steps, 3]
            ax.plot(q.index, q[0.5], color=st.color, linestyle=st.linestyle, linewidth=lw, label=name)
            if band:
                ax.fill_between(q.index, q[_IQR[0]], q[_IQR[1]], color=st.color, alpha=style.BAND_ALPHA, linewidth=0)
    ax.set_xlabel(style.axis_label("n_queries"))
    ax.set_ylabel(style.axis_label(readout))
    style.set_integer_xaxis(ax)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=min(len(names), _LEGEND_COLUMNS),
               fontsize=style.FONT_SIZES["legend"], frameon=False)
    return fig


# ---------------------------------------------------------------------------
# Fit summaries (2026-11-29): reach of a target error, paired per-task differences, calibration
# ---------------------------------------------------------------------------
_CELL_KEYS: tuple[str, ...] = ("task_id", "rep", "design_label", "reconstructor")


def _recons(frame: pd.DataFrame, exclude: Sequence[str]) -> list[str]:
    """Reconstructors of ``frame`` minus ``exclude``, in :data:`style.MODEL_ORDER`, then alphabetical."""
    present = set(frame["reconstructor"]) - set(exclude)
    if not present:
        raise ValueError(f"every reconstructor is excluded ({sorted(exclude)}).")
    ordered = [r for r in style.MODEL_ORDER if r in present]
    return ordered + sorted(present - set(ordered))


def deployment_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows a deployed experiment would produce: each model reconstructs from its OWN design (plus model-free designs).

    Keeps a row when the design has no design model (random, fixed P1) or its design model is the reconstructor. The
    off-diagonal cells (one model's queries reconstructed by another) are dropped; they answer the decomposition
    question (:func:`plot_design_matrix`), not the deployment one (user, 2026-11-29).
    """
    model = frame["design_model"]
    keep = model.isna() | (model.astype(str) == "") | (model.astype(str) == frame["reconstructor"].astype(str))
    return frame[keep]


def target_reach(steps: pd.DataFrame, readout: str, target: float) -> pd.DataFrame:
    """Share of active cells whose ``readout`` has reached ``target`` by each query count.

    A cell has reached the target at t when its error at some prefix <= t is <= ``target`` (the running minimum), so
    the curve never falls; a cell that never reaches it stays in the denominator (right-censored, counted as not yet).

    Args:
        steps: ``tables/steps.csv`` of a run.
        readout: Error column (e.g. ``rmse_norm_all``).
        target: Error threshold.

    Returns:
        Columns ``design_label``, ``reconstructor``, ``n_queries``, ``share`` (0-1), ``n_cells``.
    """
    act = steps[steps["design_kind"] == "active"].sort_values([*_CELL_KEYS, "n_queries"])
    run_min = act.groupby(list(_CELL_KEYS))[readout].cummin()                     # [rows]
    act = act.assign(reached=run_min <= float(target))
    out = act.groupby(["design_label", "reconstructor", "n_queries"])["reached"].agg(["mean", "size"]).reset_index()
    return out.rename(columns={"mean": "share", "size": "n_cells"})


def plot_target_reach(steps: pd.DataFrame, readout: str, target: float, exclude: Sequence[str] = ()):
    """Share of cells at or below ``target`` error vs queries, every (reconstructor, design) in one panel.

    Args:
        steps: ``tables/steps.csv`` of a run.
        readout: Error column.
        target: Error threshold (a fraction of the task's target range).
        exclude: Reconstructors left out.

    Returns:
        The figure.
    """
    reach = target_reach(steps, readout, target)
    labels = sorted(reach["design_label"].unique())
    fig, ax = style.figure("onehalf", layout=style.LAYOUT_ENGINE)
    for recon in _recons(reach, exclude):
        for label in labels:
            rows = reach[(reach["reconstructor"] == recon) & (reach["design_label"] == label)]
            if rows.empty:
                continue
            st = style.series_style(recon, label, labels)
            ax.plot(rows["n_queries"], 100.0 * rows["share"], color=st.color, linestyle=st.linestyle,
                    linewidth=style.LINE_WIDTH * style.BED_SUMMARY_LINE_SCALE,
                    label=style.BED_CURVE_LEGEND.format(model=style.model_label(recon),
                                                        design=design_display_label(label)))
    ax.set_xlabel(style.axis_label("n_queries"))
    ax.set_ylabel(style.BED_REACH_YLABEL)
    ax.set_title(style.BED_REACH_TITLE.format(target=target), fontsize=style.FONT_SIZES["title"])
    style.set_integer_xaxis(ax)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=min(len(names), _LEGEND_COLUMNS),
               fontsize=style.FONT_SIZES["legend"], frameon=False)
    return fig


def paired_differences(cells: pd.DataFrame, metric: str, model: str, other: str) -> pd.DataFrame:
    """Per task: mean over reps of ``model``'s ``metric`` minus ``other``'s, in two pairings.

    * ``same queries``: a model-free design (random): both reconstruct the identical sequences, so the difference is
      the reconstruction alone.
    * ``own design``: for each acquisition both models drove (e.g. max_variance), ``model`` on its own sequence minus
      ``other`` on its own: the deployed comparison, design and reconstruction together.

    A task is kept only where both sides have a finite value.

    Returns:
        Columns ``task_id``, ``group`` (display label), ``diff``.
    """
    sub = cells[np.isfinite(cells[metric])]
    out: list[pd.DataFrame] = []
    free = sub[sub["design_model"].isna() & (sub["design_kind"] == "active")]
    for name, g in free.groupby("design"):
        per = g.groupby(["task_id", "reconstructor"])[metric].mean().unstack("reconstructor")
        if {model, other} <= set(per.columns):
            per = per.dropna(subset=[model, other])
            out.append(pd.DataFrame({"task_id": per.index, "diff": (per[model] - per[other]).to_numpy(),
                                     "group": style.BED_PAIRED_SAME.format(design=name)}))
    own = deployment_view(sub[sub["design_model"].notna()])
    # Pair own designs by acquisition type, not design name: model-split designs (``eig`` for TabPFN, ``eig_gp`` for
    # GP-MLL, 2026-11-30) share the criterion but not the name (fixed 2026-12-01; tables without the column fall back).
    for name, g in own.groupby("acq_type" if "acq_type" in own.columns else "design"):
        per = g.groupby(["task_id", "reconstructor"])[metric].mean().unstack("reconstructor")
        if {model, other} <= set(per.columns):
            per = per.dropna(subset=[model, other])
            out.append(pd.DataFrame({"task_id": per.index, "diff": (per[model] - per[other]).to_numpy(),
                                     "group": style.BED_PAIRED_OWN.format(design=name)}))
    if not out:
        return pd.DataFrame(columns=["task_id", "group", "diff"])
    return pd.concat(out, ignore_index=True)


def plot_paired_differences(cells: pd.DataFrame, metric: str, model: str, others: Sequence[str]):
    """One panel per comparison (``model`` - each of ``others``): per-task differences by design, box + every task.

    Args:
        cells: ``tables/cells.csv`` of a run.
        metric: Per-cell endpoint (e.g. ``auc_rmse_norm_all``; fixed designs have NaN and drop out).
        model: The model compared.
        others: The models it is compared with (absent ones are skipped).

    Returns:
        The figure.

    Raises:
        ValueError: If no comparison has data.
    """
    pairs = [(o, paired_differences(cells, metric, model, o)) for o in others]
    pairs = [(o, d) for o, d in pairs if not d.empty]
    if not pairs:
        raise ValueError(f"no paired data for {model} against {list(others)}.")
    fig, axes = style.figure("double" if len(pairs) > 1 else "onehalf", ncols=len(pairs), squeeze=False,
                             layout=style.LAYOUT_ENGINE)
    for ax, (other, diff) in zip(axes[0], pairs):
        labels = list(dict.fromkeys(diff["group"]))                      # same-queries groups first, then own designs
        data = [diff.loc[diff["group"] == lab, "diff"].to_numpy(dtype=float) for lab in labels]
        ax.boxplot(data, positions=list(range(len(labels))), widths=0.5, showfliers=False,
                   medianprops={"color": style.model_color(model),
                                "linewidth": style.LINE_WIDTH * style.BED_SUMMARY_LINE_SCALE})
        for i, y in enumerate(data):
            x = i + np.linspace(-style.BED_PAIRED_SPREAD, style.BED_PAIRED_SPREAD, y.size)      # [n_tasks]
            ax.scatter(x, y, s=style.BED_PAIRED_POINT_SIZE, color=style.model_color(other),
                       alpha=style.BED_PAIRED_POINT_ALPHA, linewidths=0, zorder=3)
        ax.axhline(0.0, color=style.OUTLINE_COLOR, linewidth=style.REFERENCE_LINE_WIDTH, zorder=1)
        ax.set_xticks(list(range(len(labels))))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel(style.BED_PAIRED_YLABEL.format(model=style.model_label(model), other=style.model_label(other)))
    fig.suptitle(style.BED_PAIRED_TITLE.format(model=style.model_label(model)), fontsize=style.FONT_SIZES["title"])
    return fig


def plot_calibration(steps: pd.DataFrame, readout: str, exclude: Sequence[str] = ()):
    """Median (IQR) of the SD-vs-|error| Spearman (``readout``) vs queries, every (reconstructor, design) in one panel.

    Active designs only (a fixed design has no query order).
    """
    act = steps[steps["design_kind"] == "active"]
    fig = plot_error_curves(act, act.iloc[0:0], readout, exclude, band=True)
    fig.axes[0].axhline(0.0, color=style.OUTLINE_COLOR, linewidth=style.REFERENCE_LINE_WIDTH, zorder=1)
    fig.axes[0].set_title(style.BED_CALIBRATION_TITLE, fontsize=style.FONT_SIZES["title"])
    return fig


def plot_design_matrix(cells: pd.DataFrame, metric: str, exclude: Sequence[str] = ()):
    """Median ``metric`` (lower = better) of every design (rows) x reconstructor (columns), all cells (decomposition).

    Reading it: along a row, which model reconstructs best from the same queries; down a column, whose queries suit
    that reconstructor best; the diagonal (outlined) is the deployed setting. Active designs only.
    """
    act = cells[(cells["design_kind"] == "active") & ~cells["reconstructor"].isin(list(exclude))]
    table = act.pivot_table(index="design_label", columns="reconstructor", values=metric, aggfunc="median")
    cols = [r for r in _recons(act, exclude) if r in table.columns]
    table = table[cols]
    fig, ax = style.figure("onehalf", panel_aspect=len(table) / max(len(cols), 1), layout=style.LAYOUT_ENGINE)
    values = table.to_numpy(dtype=float)                                       # [designs, reconstructors]
    image = ax.imshow(values, cmap=style.SEQUENTIAL_CMAP, aspect="auto")
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    for i, label in enumerate(table.index):
        for j, recon in enumerate(cols):
            ax.text(j, i, f"{table.iloc[i, j]:.3f}", ha="center", va="center",
                    fontsize=style.FONT_SIZES["annotation"],
                    color=style.BED_MATRIX_TEXT_COLOR_LIGHT_CELL
                    if hi > lo and (values[i, j] - lo) / (hi - lo) > style.BED_MATRIX_LIGHT_THRESHOLD
                    else style.BED_MATRIX_TEXT_COLOR)
            if label.partition(":")[2] == recon:
                ax.add_patch(mpl.patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                                   edgecolor=style.OUTLINE_COLOR, linewidth=style.LINE_WIDTH * 1.5))
    ax.set_xticks(list(range(len(cols))))
    ax.set_xticklabels([style.model_label(c) for c in cols])
    ax.set_yticks(list(range(len(table))))
    ax.set_yticklabels([design_display_label(lab) for lab in table.index])
    ax.set_xlabel(style.BED_MATRIX_XLABEL)
    ax.set_ylabel(style.BED_MATRIX_YLABEL)
    fig.colorbar(image, ax=ax, label=style.axis_label(metric))
    ax.set_title(style.BED_MATRIX_TITLE, fontsize=style.FONT_SIZES["title"])
    return fig


# ---------------------------------------------------------------------------
# Reconstruction illustration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReconSnapshot:
    """Every reconstructor's prediction after the first ``t`` queries of its own design sequence.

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
    """One task x design type to illustrate: every reconstructor on its own design sequence (user, 2026-12-02).

    A model-split design type (``eig`` for TabPFN-2.5, ``eig_gp`` for GP-MLL) draws each model on its own sequence; a
    model-free design (random, a fixed P1 rule) gives every reconstructor the same sequence.

    Shapes: ``S`` sites, ``D`` axes (1 or 2), ``T`` queries per sequence, ``H`` held-out sites, ``G`` dense points.

    Attributes:
        task_id: Task identifier.
        meta: Task meta (the subject tag :data:`style.BED_ILLUSTRATION_SUBJECT_KEY` is named in the title).
        design: Design type (acquisition type of an active design, design name of a fixed one).
        rep: Repetition index (-1 for a fixed design).
        axes: Axis names; the x axis is ``axes[0]``, a 2-D task draws one series per level of ``axes[1]``.
        axis_labels: Figure label of each axis, with its unit.
        response_label: Figure label of the response, with its unit.
        X_sites: Site coordinates in raw units, shape [S, D].
        trials: Recorded responses per site (raw units).
        targets: Per-site target (mean of the recorded trials), shape [S].
        held_out: Held-out site indices, shape [H].
        query_sites: Per reconstructor, the site of every query of its own sequence, in order, shape [T].
        query_values: Per reconstructor, the observed value of every query of its own sequence, shape [T].
        X_dense: Dense prediction grid in raw units, shape [G, D] (2-D: a dense ``axes[0]`` grid at every measured
            level of ``axes[1]``).
        snapshots: The drawn prefixes, ascending t.
        reconstructors: Reconstructors drawn, in drawing order.
        coverage: Nominal central coverage of the bands, or ``None`` for no band.
        online_y: The run's online y scaler (caption).
        layout_2d: How a 2-D task is drawn (:data:`style.BED_ILLUSTRATION_LAYOUTS`): ``curves`` (one line per level of
            ``axes[1]``, predictions on ``X_dense``) or ``surfaces`` (heatmaps on the site grid; ``X_dense`` must then
            be ``X_sites``).
    """

    task_id: str
    meta: Mapping[str, str]
    design: str
    rep: int
    axes: tuple[str, ...]
    axis_labels: tuple[str, ...]
    response_label: str
    X_sites: np.ndarray
    trials: tuple[np.ndarray, ...]
    targets: np.ndarray
    held_out: np.ndarray
    query_sites: Mapping[str, np.ndarray]
    query_values: Mapping[str, np.ndarray]
    X_dense: np.ndarray
    snapshots: tuple[ReconSnapshot, ...]
    reconstructors: tuple[str, ...]
    coverage: float | None
    online_y: str
    layout_2d: str = "curves"

    def __post_init__(self) -> None:
        n_s, n_d, n_g = self.X_sites.shape[0], len(self.axes), self.X_dense.shape[0]
        if self.X_sites.shape != (n_s, n_d) or self.X_dense.shape != (n_g, n_d) or len(self.axis_labels) != n_d:
            raise ValueError(f"{self.task_id}: X_sites {self.X_sites.shape} / X_dense {self.X_dense.shape} / "
                             f"labels {len(self.axis_labels)} do not match {n_d} axes.")
        if self.targets.shape != (n_s,) or len(self.trials) != n_s:
            raise ValueError(f"{self.task_id}: targets / trials do not match {n_s} sites.")
        for r in self.reconstructors:
            if r not in self.query_sites or r not in self.query_values:
                raise ValueError(f"{self.task_id}: no query sequence for {r}.")
            if np.shape(self.query_sites[r]) != np.shape(self.query_values[r]):
                raise ValueError(f"{self.task_id}: {r} query sites and values differ in shape.")
        if not self.snapshots:
            raise ValueError(f"{self.task_id}: no snapshot to draw.")
        n_min = min(int(np.size(self.query_sites[r])) for r in self.reconstructors)
        for snap in self.snapshots:
            if not 1 <= snap.t <= n_min:
                raise ValueError(f"{self.task_id}: snapshot t={snap.t} outside [1, {n_min}].")
            for r in self.reconstructors:
                if np.shape(snap.mean[r]) != (n_g,) or np.shape(snap.std[r]) != (n_g,):
                    raise ValueError(f"{self.task_id}: {r} at t={snap.t} is not on the {n_g}-point grid.")
        if self.layout_2d not in style.BED_ILLUSTRATION_LAYOUTS:
            raise ValueError(f"{self.task_id}: layout_2d {self.layout_2d!r} not in {style.BED_ILLUSTRATION_LAYOUTS}.")
        if self.layout_2d == "surfaces" and n_d == 2 and not np.array_equal(self.X_dense, self.X_sites):
            raise ValueError(f"{self.task_id}: a surface illustration is predicted at the sites (X_dense = X_sites).")
        if self.coverage is not None and not 0.0 < self.coverage < 1.0:
            raise ValueError(f"{self.task_id}: coverage must be in (0, 1) or None, got {self.coverage!r}.")

    @property
    def subject(self) -> str:
        """The subject tag of the task (its meta), or its id."""
        return str(self.meta.get(style.BED_ILLUSTRATION_SUBJECT_KEY, self.task_id))

    @property
    def n_queries(self) -> int:
        """Length of the longest drawn sequence (the snapshot titles' total)."""
        return max(int(np.size(self.query_sites[r])) for r in self.reconstructors)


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
                   query_values={m: np.asarray(v, dtype=float) * k for m, v in ill.query_values.items()},
                   snapshots=snaps,
                   response_label=style.BED_ILLUSTRATION_RESPONSE_LABEL)


def _marker_handle(label: str, **kw: object) -> tuple[mpl.lines.Line2D, str]:
    """A marker-only legend entry ``(handle, label)``; ``kw`` are ``Line2D`` properties."""
    return mpl.lines.Line2D([], [], linestyle="", **kw), label


def _common_handles(ill: ReconIllustration, trial_color: str, trial_alpha: float, target_color: str
                    ) -> list[tuple[mpl.artist.Artist, str]]:
    """Legend entries shared by both layouts: recorded trials, target, held out, band. No query markers (user,
    2026-12-02: the queried points are not drawn)."""
    text, ms = style.BED_ILLUSTRATION_TEXT, style.MARKER_SIZE
    handles = [
        _marker_handle(text["trials"], marker="o", color=trial_color, alpha=trial_alpha,
                       ms=ms * style.BED_ILLUSTRATION_TRIAL_SIZE),
        (mpl.lines.Line2D([], [], color=target_color, ls=style.BED_ILLUSTRATION_TARGET_LINESTYLE,
                          lw=style.LINE_WIDTH), text["target"]),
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
    """One snapshot of a 1-D task: recorded trials (black), target, held-out, each reconstructor's mean (+ band)."""
    x_sites = ill.X_sites[:, 0]                                                        # [S]
    xd = ill.X_dense[:, 0]                                                             # [G]
    ms = style.MARKER_SIZE
    for i, tr in enumerate(ill.trials):
        ax.plot(np.full(len(tr), x_sites[i]), tr, linestyle="", marker="o", color=style.BED_ILLUSTRATION_TRIAL_COLOR,
                alpha=style.BED_ILLUSTRATION_TRIAL_ALPHA_1D, ms=ms * style.BED_ILLUSTRATION_TRIAL_SIZE, mew=0, zorder=1)
    order = np.argsort(x_sites, kind="stable")                                         # [S]
    ax.plot(x_sites[order], ill.targets[order], color=style.BED_ILLUSTRATION_TARGET_COLOR,
            ls=style.BED_ILLUSTRATION_TARGET_LINESTYLE, lw=style.LINE_WIDTH, zorder=2)
    for model in ill.reconstructors:
        mean, std = np.asarray(snap.mean[model]), np.asarray(snap.std[model])         # [G], [G]
        color = style.model_color(model)
        if z is not None and model not in style.BED_ILLUSTRATION_NO_BAND:
            ax.fill_between(xd, mean - z * std, mean + z * std, color=color, alpha=style.BAND_ALPHA, lw=0, zorder=3)
        ax.plot(xd, mean, **style.plot_kwargs(model, marker="", label="_nolegend_"))
    _draw_held_out(ax, x_sites[ill.held_out], ill.targets[ill.held_out])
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

    Both draw, per level of ``axes[1]``, held-out diamonds. The measured row adds every recorded trial and the target
    (dashed, level colour); a model row adds its predictive mean on the dense grid (solid, level colour), its band when
    ``z`` is given, and the targets as small points. Queried sites are not marked (user, 2026-12-02).
    """
    ms = style.MARKER_SIZE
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
            if z is not None and model not in style.BED_ILLUSTRATION_NO_BAND:
                ax.fill_between(xd, mean - z * std, mean + z * std, color=color, alpha=style.BAND_ALPHA, lw=0,
                                zorder=1)
            ax.plot(xd, mean, color=color, lw=style.LINE_WIDTH, ls="-", zorder=3)
            ax.plot(x, ill.targets[at], linestyle="", marker="o", color=color,
                    ms=ms * style.BED_ILLUSTRATION_TRIAL_SIZE, alpha=style.BED_ILLUSTRATION_TRIAL_ALPHA, mew=0,
                    zorder=2)
    _draw_held_out(ax, ill.X_sites[ill.held_out, 0], ill.targets[ill.held_out])


def _site_grid(ill: ReconIllustration, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lay one value per site out on the (``axes[1]`` rows, ``axes[0]`` columns) level grid; absent sites are NaN.

    Returns:
        ``(grid [L1, L0], levels_0 [L0], levels_1 [L1])``.
    """
    lv0, lv1 = np.unique(ill.X_sites[:, 0]), np.unique(ill.X_sites[:, 1])            # [L0], [L1]
    grid = np.full((lv1.size, lv0.size), np.nan)                                       # [L1, L0]
    grid[np.searchsorted(lv1, ill.X_sites[:, 1]), np.searchsorted(lv0, ill.X_sites[:, 0])] = values
    return grid, lv0, lv1


def _panel_surface(ax: mpl.axes.Axes, ill: ReconIllustration, values: np.ndarray, vlim: tuple[float, float]
                   ) -> mpl.image.AxesImage:
    """One map of a 2-D task as a heatmap on the site grid (``axes[0]`` along x, ``axes[1]`` along y), clipped to
    ``vlim``; held-out sites as open diamonds."""
    grid, lv0, lv1 = _site_grid(ill, np.asarray(values, dtype=float))
    im = ax.imshow(np.ma.masked_invalid(grid), origin="lower", aspect="auto", cmap=style.BED_ILLUSTRATION_SURFACE_CMAP,
                   vmin=vlim[0], vmax=vlim[1], interpolation="nearest")
    ax.set_xticks(np.arange(lv0.size), [f"{v:g}" for v in lv0])
    ax.set_yticks(np.arange(lv1.size), [f"{v:g}" for v in lv1])
    held = ill.held_out
    if held.size:
        ax.plot(np.searchsorted(lv0, ill.X_sites[held, 0]), np.searchsorted(lv1, ill.X_sites[held, 1]), linestyle="",
                marker=style.BED_ILLUSTRATION_HELD_MARKER, markerfacecolor="none", markeredgecolor="white",
                ms=style.MARKER_SIZE * style.BED_ILLUSTRATION_HELD_SIZE, zorder=6)
    return im


def _plot_surfaces(ill: ReconIllustration) -> mpl.figure.Figure:
    """The ``surfaces`` layout of a 2-D task: the measured map, then one row per reconstructor x snapshot column.

    Row 0 holds the measured targets once (first column); each later row is one reconstructor's predicted map at each
    snapshot, with its all-site nRMSE in the corner. One colour range for every panel: the measured targets (in % of the
    largest recorded response); predictions beyond it are clipped (view only).
    """
    n_cols = len(ill.snapshots)
    width = _illustration_width(n_cols)
    rows = 1 + len(ill.reconstructors)
    panel_h = width / n_cols * style.BED_ILLUSTRATION_PANEL_ASPECT_SURFACE
    text = style.BED_ILLUSTRATION_TEXT
    vlim = (float(np.min(ill.targets)), float(np.max(ill.targets)))
    fig, axes = plt.subplots(rows, n_cols, figsize=(width, rows * panel_h + style.BED_ILLUSTRATION_TITLE_HEIGHT),
                             squeeze=False, sharex=True, sharey=True, layout=style.LAYOUT_ENGINE)
    im = _panel_surface(axes[0, 0], ill, ill.targets, vlim)
    axes[0, 0].set_title(text["measured_surface"])
    for c in range(1, n_cols):
        axes[0, c].set_visible(False)
    for r, model in enumerate(ill.reconstructors, start=1):
        for c, snap in enumerate(ill.snapshots):
            ax = axes[r, c]
            _panel_surface(ax, ill, snap.mean[model], vlim)
            if r == 1:
                ax.set_title(text["snapshot"].format(t=snap.t, total=ill.n_queries))
            ax.text(style.BED_ILLUSTRATION_TEXT_INSET, 1.0 - style.BED_ILLUSTRATION_TEXT_INSET,
                    text["surface_score"].format(rmse=snap.rmse[model]) + _fallback_suffix(snap, model),
                    transform=ax.transAxes, ha="left", va="top", color=style.model_color(model),
                    fontsize=style.FONT_SIZES["annotation"], zorder=8, bbox=_TEXT_BOX)
        axes[r, 0].set_ylabel(style.model_label(model) + "\n" + ill.axis_labels[1], color=style.model_color(model))
    axes[0, 0].set_ylabel(text["measured_row"] + "\n" + ill.axis_labels[1])
    for c in range(n_cols):
        axes[-1, c].set_xlabel(ill.axis_labels[0])
    axes[0, 0].set_xlabel(ill.axis_labels[0])
    axes[0, 0].tick_params(labelbottom=True)
    fig.colorbar(im, ax=[a for a in axes.ravel() if a.get_visible()], label=ill.response_label)
    fig.suptitle(style.BED_ILLUSTRATION_TITLE.format(subject=ill.subject, design=ill.design))
    return fig


def plot_reconstruction_illustration(ill: ReconIllustration) -> mpl.figure.Figure:
    """How each reconstructor rebuilds one task's response curve(s) from the first t queries of its own design sequence.

    **1-D task** (an I/O curve): one panel per snapshot (columns); every recorded trial (grey points), the per-site
    target (dashed), the held-out sites (open diamonds) and each reconstructor's predictive mean on a dense grid (its style colour and linestyle)
    with its central band; the all-site nRMSE of each reconstructor in the panel's corner.

    **2-D task, ``layout_2d = surfaces``** (user, 2026-12-04): the map as a multi-dimensional reconstruction, heatmaps on
    the site grid (:func:`_plot_surfaces`).

    **2-D task, ``layout_2d = curves``** (response vs ``axes[0]``, one series per level of ``axes[1]``, colour = level): a first row
    "Measured" (recorded trials and the targets), then one row per reconstructor (its predictive mean per level on a
    dense ``axes[0]`` grid, bands optional, the targets as points); columns = snapshots; no query markers;
    held-out sites as open diamonds. Title: subject tag and design type only (user, 2026-12-02).

    Every response is drawn in % of the task's largest recorded response (:func:`as_percent_of_max`). The shared y
    range is the recorded values plus a pad; predictions beyond it are clipped (view only). No caption (user,
    2026-12-01); reconstructors in :data:`style.BED_ILLUSTRATION_NO_BAND` are drawn without a band.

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
    ill = as_percent_of_max(ill)
    if n_d == 2 and ill.layout_2d == "surfaces":
        return _plot_surfaces(ill)
    n_cols = len(ill.snapshots)
    width = _illustration_width(n_cols)
    total = ill.n_queries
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
        handles += _common_handles(ill, style.BED_ILLUSTRATION_TRIAL_COLOR, style.BED_ILLUSTRATION_TRIAL_ALPHA_1D,
                                   style.BED_ILLUSTRATION_TARGET_COLOR)
    else:
        handles = [(mpl.lines.Line2D([], [], color=col, lw=style.LINE_WIDTH),
                    text["level"].format(label=ill.axis_labels[1], value=float(v))) for v, col in zip(levels, colors)]
        handles += _common_handles(ill, style.NEUTRAL_GREY, style.BED_ILLUSTRATION_TRIAL_ALPHA, style.NEUTRAL_GREY)
    n_legend_cols = max(1, min(style.BED_ILLUSTRATION_LEGEND_COLUMNS,
                               int(width // style.BED_ILLUSTRATION_LEGEND_COLUMN_WIDTH)))
    n_legend_rows = int(np.ceil(len(handles) / n_legend_cols))
    legend_h = style.BED_ILLUSTRATION_LEGEND_ROW_HEIGHT * n_legend_rows
    fig = plt.figure(figsize=(width, legend_h + rows * panel_h + style.BED_ILLUSTRATION_TITLE_HEIGHT),
                     layout=style.LAYOUT_ENGINE)
    grid = fig.add_gridspec(rows + 1, n_cols, height_ratios=[legend_h] + [panel_h] * rows)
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
    # The legend sits in its own row without taking part in the layout (its size would collapse the axes).
    head = fig.add_subplot(grid[0, :])
    head.axis("off")
    head.legend(*zip(*handles), loc="center", ncols=n_legend_cols, frameon=False,
                fontsize=style.FONT_SIZES["legend"]).set_in_layout(False)
    fig.suptitle(style.BED_ILLUSTRATION_TITLE.format(subject=ill.subject, design=ill.design))
    return fig


# ---------------------------------------------------------------------------
# Out-of-sample predictive density (user, 2026-12-01; after Tyagi et al. 2025)
# ---------------------------------------------------------------------------
def elpd_differences(elpd: pd.DataFrame) -> pd.DataFrame:
    """ELPD of every (group, snapshot, reconstructor | design) as a difference from the best, with a paired SE.

    Per task, the reps are averaged first (``lpd_mean``: mean log density per held-out trial of one cell); then, within
    a (group, snapshot), each row's per-task values are differenced against the row with the highest mean over tasks,
    on the tasks both have. ``diff`` is the mean of those paired differences and ``se`` their standard error
    (SD / sqrt(n_tasks)); the best row has 0 and 0.

    Args:
        elpd: ``tables/elpd.csv``: one row per cell and snapshot with ``group``, ``frac``, ``t``, ``task_id``, ``rep``,
            ``design_label``, ``reconstructor``, ``lpd_mean``.

    Returns:
        Columns ``group``, ``frac``, ``t``, ``design_label``, ``reconstructor``, ``elpd`` (mean over tasks), ``diff``,
        ``se``, ``n_tasks``.
    """
    per_task = (elpd.groupby(["group", "frac", "t", "design_label", "reconstructor", "task_id"])["lpd_mean"]
                .mean().reset_index())
    out: list[dict[str, object]] = []
    for (group, frac, t), g in per_task.groupby(["group", "frac", "t"], sort=False):
        wide = g.pivot_table(index="task_id", columns=["design_label", "reconstructor"], values="lpd_mean")
        best = wide.mean(axis=0).idxmax()
        for col in wide.columns:
            pair = wide[[best, col]].dropna()
            d = (pair[col] - pair[best]).to_numpy(dtype=float)                       # [n_tasks]
            se = float(np.std(d, ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0
            out.append({"group": group, "frac": float(frac), "t": int(t), "design_label": col[0],
                        "reconstructor": col[1], "elpd": float(wide[col].mean()), "diff": float(d.mean()),
                        "se": se, "n_tasks": int(d.size)})
    return pd.DataFrame(out)


def plot_elpd(elpd: pd.DataFrame, exclude: Sequence[str] = ()):
    """ELPD difference from the best reconstructor, one panel per snapshot, one row per (reconstructor | design).

    After the model-comparison figure of Tyagi et al. (2025, Brain Stimulation): a point at the mean paired difference
    from the best row with +/- 1 SE whiskers, the best at 0. Rows are grouped: the random design (every reconstructor
    on the same queries: the surrogate alone) above, each model on its own design (the deployed system) below.

    Args:
        elpd: ``tables/elpd.csv`` (see :func:`elpd_differences`).
        exclude: Reconstructors left out of the figure (their rows stay in the table).

    Returns:
        The figure.

    Raises:
        ValueError: If nothing is left to draw.
    """
    diffs = elpd_differences(elpd[~elpd["reconstructor"].isin(list(exclude))])
    if diffs.empty:
        raise ValueError("ELPD figure: no rows to draw.")
    snaps = diffs[["frac", "t"]].drop_duplicates().sort_values("frac")
    groups = [g for g in style.BED_ELPD_GROUP if g in set(diffs["group"])]
    rows: list[tuple[str, str, str]] = []                                         # (group, design_label, recon)
    for group in groups:
        sub = diffs[diffs["group"] == group]
        for recon in _recons(sub, ()):
            for label in sorted(sub.loc[sub["reconstructor"] == recon, "design_label"].unique()):
                rows.append((group, label, recon))
    n_cols = len(snaps)
    fig, axes = style.figure(style.BED_ILLUSTRATION_WIDTHS.get(n_cols, "full"), ncols=n_cols, squeeze=False,
                             sharey=True, panel_aspect=style.BED_ELPD_ROW_ASPECT * max(len(rows), 1),
                             layout=style.LAYOUT_ENGINE)
    y = np.arange(len(rows))[::-1]                                                # first row at the top
    for ax, snap in zip(axes[0], snaps.itertuples()):
        here = diffs[(diffs["frac"] == snap.frac)]
        for yi, (group, label, recon) in zip(y, rows):
            r = here[(here["group"] == group) & (here["design_label"] == label) & (here["reconstructor"] == recon)]
            if r.empty:
                continue
            kw = style.plot_kwargs(recon)
            ax.errorbar(float(r["diff"].iloc[0]), yi, xerr=float(r["se"].iloc[0]), color=kw["color"],
                        marker=kw.get("marker", "o"), markersize=style.MARKER_SIZE + 1, linestyle="none",
                        linewidth=style.LINE_WIDTH * style.BED_SUMMARY_LINE_SCALE, capsize=0)
        ax.axvline(0.0, color=style.OUTLINE_COLOR, linewidth=style.REFERENCE_LINE_WIDTH, zorder=1)
        ax.set_title(style.BED_ELPD_PANEL_TITLE.format(frac=100.0 * snap.frac, t=int(snap.t)),
                     fontsize=style.FONT_SIZES["title"])
    fig.supxlabel(style.BED_ELPD_XLABEL, fontsize=style.FONT_SIZES["axis_label"])   # one label: shared x units
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([style.BED_ELPD_ROW_LABEL.format(model=style.model_label(rec),
                                                                design=style.BED_ELPD_GROUP[g]
                                                                if g == "same" else design_display_label(lab))
                                for g, lab, rec in rows])
    for k in range(1, len(groups)):                                               # separator between the groups
        n_above = sum(1 for g, _, _ in rows if g in groups[:k])
        for ax in axes[0]:
            ax.axhline(y[n_above - 1] - 0.5, color=style.NEUTRAL_GREY, linewidth=style.REFERENCE_LINE_WIDTH)
    title = style.BED_ELPD_TITLE
    floors = elpd["floor_nats"].unique() if "floor_nats" in elpd.columns else []
    if len(floors) == 1:                                                          # the declared rule, on the figure
        title += "\n" + style.BED_ELPD_FLOOR_NOTE.format(floor=float(floors[0]))
    fig.suptitle(title, fontsize=style.FONT_SIZES["title"])
    return fig


# ---------------------------------------------------------------------------
# hbMEP-paper style (Tyagi et al. 2025; user, 2026-12-09): ELPD panels and example fits
# ---------------------------------------------------------------------------
def plot_elpd_hbmep_style(elpd: pd.DataFrame, *, rows: Sequence[str], snapshots: Sequence[float],
                          snapshot_key: str = "t", group: str = "same", n_sem: float = 3.0):
    """ELPD of each model and its paired difference from the best, the way the hbMEP paper draws its model comparison.

    One pair of panels per snapshot (a column pair each), one row per model of ``rows`` (top to bottom). Left: a black circle at
    the model's mean ELPD with +/- 1 SEM whiskers. Right: a grey triangle at the mean difference *best minus model* with +/-
    1 SE of that paired difference; the triangle is filled when the difference is at least ``n_sem`` of its standard
    errors (the paper's Delta-mu >= 3 Delta-sem, "clearly worse"), open otherwise. The computation is
    :func:`pfns4neurostim.analysis.bed_elpd.paired_elpd` (cells paired on (task, rep); the unit of replication is a
    task x repetition cell). This is our held-out-trial predictive density at a query-count prefix, not the paper's PSIS-LOO.

    Args:
        elpd: ``tables/elpd.csv`` of a run.
        rows: Reconstructors drawn, in drawing order (the observed-mean baseline is simply not listed).
        snapshots: Values of ``snapshot_key`` drawn (each must be in the table).
        snapshot_key: ``"t"`` (queries made) or ``"frac"`` (fraction of the budget).
        group: ``elpd.csv`` group (``same`` = the shared random design).
        n_sem: Multiple of its standard error that makes a difference clear.

    Returns:
        The figure.

    Raises:
        ValueError: As :func:`~pfns4neurostim.analysis.bed_elpd.paired_elpd`.
    """
    from ..analysis.bed_elpd import paired_elpd  # noqa: PLC0415 - keeps the viz import graph unchanged

    table = paired_elpd(elpd, rows=rows, snapshots=snapshots, snapshot_key=snapshot_key, group=group, n_sem=n_sem)
    total = int(elpd.loc[elpd["group"] == group, "t"].max())
    n_snap = len(snapshots)
    width = style.BED_HBMEP_ELPD_WIDTHS.get(n_snap, style.BED_HBMEP_ELPD_WIDTH_DEFAULT)
    fig, axes = style.figure(width, ncols=2 * n_snap, squeeze=False, sharey=True,
                             panel_aspect=style.BED_HBMEP_ELPD_ROW_ASPECT * max(len(rows), 1),
                             layout=style.LAYOUT_ENGINE)
    y = np.arange(len(rows))[::-1]                                                   # [R] first row at the top
    kinds = ("mean", "delta")
    for k, snapshot in enumerate(snapshots):
        here = table[table["snapshot"] == float(snapshot)].set_index("reconstructor")
        head = style.BED_HBMEP_ELPD_SNAPSHOT_TITLE.format(t=int(here["t"].iloc[0]), total=total, n=int(here["n"].iloc[0]))
        for j, kind in enumerate(kinds):
            ax = axes[0, 2 * k + j]
            for yi, recon in zip(y, rows):
                r = here.loc[recon]
                if kind == "mean":
                    ax.errorbar(r["mean"], yi, xerr=r["sem"], color=style.BED_HBMEP_MEAN_COLOR,
                                marker=style.BED_HBMEP_MEAN_MARKER, markersize=style.MARKER_SIZE + 1,
                                linestyle="none", linewidth=style.LINE_WIDTH, capsize=0)
                else:
                    ax.errorbar(r["delta"], yi, xerr=r["delta_sem"], color=style.BED_HBMEP_DELTA_COLOR,
                                marker=style.BED_HBMEP_DELTA_MARKER, markersize=style.MARKER_SIZE + 1,
                                markerfacecolor=style.BED_HBMEP_DELTA_COLOR if r["clearly_worse"] else "white",
                                linestyle="none", linewidth=style.LINE_WIDTH, capsize=0)
            if kind == "delta":
                ax.axvline(0.0, color=style.OUTLINE_COLOR, linewidth=style.REFERENCE_LINE_WIDTH, zorder=1)
            ax.set_title(head + "\n" + style.BED_HBMEP_ELPD_PANEL_TITLES[kind], fontsize=style.FONT_SIZES["title"])
            ax.set_xlabel(style.BED_HBMEP_ELPD_XLABELS[kind])
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([style.model_label(r) for r in rows])
    handles = [
        mpl.lines.Line2D([], [], linestyle="none", color=style.BED_HBMEP_MEAN_COLOR, marker=style.BED_HBMEP_MEAN_MARKER,
                         markersize=style.MARKER_SIZE + 1, label=style.BED_HBMEP_ELPD_PANEL_TITLES["mean"]),
        mpl.lines.Line2D([], [], linestyle="none", color=style.BED_HBMEP_DELTA_COLOR,
                         marker=style.BED_HBMEP_DELTA_MARKER, markersize=style.MARKER_SIZE + 1,
                         label=style.BED_HBMEP_CLEAR_LABEL.format(n_sem=n_sem)),
        mpl.lines.Line2D([], [], linestyle="none", color=style.BED_HBMEP_DELTA_COLOR,
                         marker=style.BED_HBMEP_DELTA_MARKER, markersize=style.MARKER_SIZE + 1, markerfacecolor="white",
                         label=style.BED_HBMEP_NOT_CLEAR_LABEL.format(n_sem=n_sem)),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False,
               fontsize=style.FONT_SIZES["legend"])
    fig.suptitle(style.BED_HBMEP_ELPD_NOTE, fontsize=style.FONT_SIZES["annotation"])
    return fig


def split_queried_trials(trials: Sequence[np.ndarray], query_sites: np.ndarray, query_values: np.ndarray, t: int
                         ) -> list[np.ndarray]:
    """The recorded trials of every site that were NOT among the first ``t`` queries of one design sequence.

    Each queried value is removed once from its site's trials (a site can be queried more than once only when
    re-querying is on, and then once per query), so what is left are the pulses the model never saw.

    Args:
        trials: Recorded responses per site (any common unit).
        query_sites: Site of every query of the sequence, shape [T].
        query_values: Observed value of every query, shape [T] (the unit of ``trials``).
        t: Number of leading queries counted as queried.

    Returns:
        Per site, the unqueried responses (one array per site, possibly empty).

    Raises:
        ValueError: If ``t`` exceeds the sequence or a queried value is not among its site's recorded trials.
    """
    if not 0 <= t <= len(query_sites):
        raise ValueError(f"t={t} outside [0, {len(query_sites)}].")
    left = [list(np.asarray(tr, dtype=float)) for tr in trials]
    for site, value in zip(np.asarray(query_sites)[:t], np.asarray(query_values, dtype=float)[:t]):
        pool = np.asarray(left[int(site)])
        if pool.size == 0 or not np.isclose(pool, value, rtol=1e-9, atol=0.0).any():
            raise ValueError(f"queried value {value!r} is not among the recorded trials of site {int(site)}.")
        left[int(site)].pop(int(np.argmin(np.abs(pool - value))))
    return [np.asarray(v, dtype=float) for v in left]


def _panel_hbmep(ax: mpl.axes.Axes, ill: ReconIllustration, snap: ReconSnapshot, model: str, z: float,
                 colored: bool = False) -> None:
    """One (model, snapshot) panel: queried pulses, other pulses, predictive mean and its central band.

    ``colored`` False is the hbMEP-paper style (black mean, grey band, no target). ``colored`` True draws the mean and
    band in the model's own colour and adds the target (site mean of the recorded trials) as a dashed line.
    """
    x_sites, xd = ill.X_sites[:, 0], ill.X_dense[:, 0]                                  # [S], [G]
    if colored:
        order = np.argsort(x_sites, kind="stable")                                     # [S]
        ax.plot(x_sites[order], ill.targets[order], color=style.BED_ILLUSTRATION_TARGET_COLOR,
                ls=style.BED_ILLUSTRATION_TARGET_LINESTYLE, lw=style.LINE_WIDTH, zorder=2)
    t = snap.t
    q_sites = np.asarray(ill.query_sites[model], dtype=int)                              # [T]
    q_vals = np.asarray(ill.query_values[model], dtype=float)                            # [T]
    unqueried = split_queried_trials(ill.trials, q_sites, q_vals, t)
    for i, left in enumerate(unqueried):
        ax.plot(np.full(len(left), x_sites[i]), left, linestyle="", marker="o", color=style.BED_HBMEP_UNQUERIED_COLOR,
                ms=style.MARKER_SIZE * style.BED_HBMEP_UNQUERIED_SIZE, mew=0, zorder=1)
    mean, std = np.asarray(snap.mean[model]), np.asarray(snap.std[model])               # [G], [G]
    band_color = style.model_color(model) if colored else style.BED_HBMEP_BAND_COLOR
    band_alpha = style.BAND_ALPHA if colored else style.BED_HBMEP_BAND_ALPHA
    if not (colored and model in style.BED_ILLUSTRATION_NO_BAND):
        ax.fill_between(xd, mean - z * std, mean + z * std, color=band_color, alpha=band_alpha, lw=0, zorder=2)
    ax.plot(x_sites[q_sites[:t]], q_vals[:t], linestyle="", marker="o", color=style.BED_HBMEP_QUERIED_COLOR,
            ms=style.MARKER_SIZE * style.BED_HBMEP_QUERIED_SIZE, mew=0, zorder=3)
    if colored:
        ax.plot(xd, mean, **{**style.plot_kwargs(model, marker="", label="_nolegend_"), "zorder": 4})
    else:
        ax.plot(xd, mean, color=style.BED_HBMEP_MEAN_LINE_COLOR, lw=style.LINE_WIDTH, zorder=4)
    ax.text(style.BED_ILLUSTRATION_TEXT_INSET, 1.0 - style.BED_ILLUSTRATION_TEXT_INSET,
            style.BED_HBMEP_TEXT["score"].format(rmse=snap.rmse[model]) + _fallback_suffix(snap, model),
            transform=ax.transAxes, ha="left", va="top", fontsize=style.FONT_SIZES["annotation"], zorder=8,
            bbox=_TEXT_BOX)


def plot_reconstruction_illustration_hbmep(ill: ReconIllustration) -> mpl.figure.Figure:
    """Example fits in the style of the hbMEP paper: one panel per model (columns) and snapshot (rows).

    Queried pulses (the first t queries of the model's own sequence) are dark grey dots, the other recorded pulses pale
    dots, the predictive mean a black line and its central interval a grey band (``ill.coverage``; the paper draws 95 %).
    The all-site nRMSE of the panel's model is written in its corner. Every response is drawn in % of the task's largest
    recorded response (:func:`as_percent_of_max`); the y range is shared. No ground-truth line and no per-model colour.

    Args:
        ill: The task, sequence and refitted predictions (1-D task, ``coverage`` set).

    Returns:
        The figure.

    Raises:
        NotImplementedError: For a task that is not 1-D.
        ValueError: If ``ill.coverage`` is None (the style draws a band).
    """
    return _plot_model_grid(ill, colored=False)


def plot_reconstruction_illustration_models(ill: ReconIllustration) -> mpl.figure.Figure:
    """How each model reconstructs one curve: one panel per model (columns) and snapshot (rows), in model colours.

    The same grid as :func:`plot_reconstruction_illustration_hbmep` (queried pulses dark grey, other recorded pulses
    pale, all-site nRMSE in the corner, % of the largest recorded response, shared y range), but each model's predictive
    mean and central band (``ill.coverage``) are drawn in its own colour and linestyle, and the target (site mean of the
    recorded trials) is a dashed line, so the columns compare at a glance.

    Args:
        ill: The task, sequence and refitted predictions (1-D task, ``coverage`` set).

    Returns:
        The figure.

    Raises:
        NotImplementedError: For a task that is not 1-D.
        ValueError: If ``ill.coverage`` is None (the style draws a band).
    """
    return _plot_model_grid(ill, colored=True)


def _plot_model_grid(ill: ReconIllustration, colored: bool) -> mpl.figure.Figure:
    """The (snapshot x model) panel grid behind the ``hbmep`` (``colored`` False) and ``models`` illustration styles."""
    name = "models" if colored else "hbmep"
    if len(ill.axes) != 1:
        raise NotImplementedError(f"{ill.task_id}: the {name} illustration style draws 1-D tasks only ({ill.axes}).")
    if ill.coverage is None:
        raise ValueError(f"{ill.task_id}: the {name} illustration style draws a predictive interval; set interval.")
    style.apply_style()
    ill = as_percent_of_max(ill)
    z = interval_z(ill.coverage)
    n_rows, n_cols = len(ill.snapshots), len(ill.reconstructors)
    width = _illustration_width(n_cols)
    panel_h = width / n_cols * style.BED_HBMEP_PANEL_ASPECT
    text = style.BED_HBMEP_TEXT
    handles = [
        _marker_handle(text["queried"], marker="o", color=style.BED_HBMEP_QUERIED_COLOR,
                       ms=style.MARKER_SIZE * style.BED_HBMEP_QUERIED_SIZE),
        _marker_handle(text["unqueried"], marker="o", color=style.BED_HBMEP_UNQUERIED_COLOR,
                       ms=style.MARKER_SIZE * style.BED_HBMEP_UNQUERIED_SIZE),
        (mpl.lines.Line2D([], [], color=style.BED_HBMEP_MEAN_LINE_COLOR, lw=style.LINE_WIDTH),
         style.BED_MODEL_GRID_TEXT["mean"] if colored else text["mean"]),
        (mpl.patches.Patch(color=style.BED_HBMEP_BAND_COLOR, alpha=style.BED_HBMEP_BAND_ALPHA, lw=0),
         (style.BED_MODEL_GRID_TEXT["band"] if colored else text["band"]).format(c=100.0 * ill.coverage)),
    ]
    if colored:
        handles.append((mpl.lines.Line2D([], [], color=style.BED_ILLUSTRATION_TARGET_COLOR,
                                         ls=style.BED_ILLUSTRATION_TARGET_LINESTYLE, lw=style.LINE_WIDTH),
                        style.BED_ILLUSTRATION_TEXT["target"]))
    n_legend_cols = max(1, min(len(handles), int(width // style.BED_MODEL_GRID_LEGEND_COLUMN_WIDTH)))
    legend_h = style.BED_HBMEP_LEGEND_ROW_HEIGHT * math.ceil(len(handles) / n_legend_cols)
    fig = plt.figure(figsize=(width, legend_h + n_rows * panel_h + style.BED_HBMEP_TITLE_HEIGHT),
                     layout=style.LAYOUT_ENGINE)
    grid = fig.add_gridspec(n_rows + 1, n_cols, height_ratios=[legend_h] + [panel_h] * n_rows)
    axes = np.empty((n_rows, n_cols), dtype=object)
    first = None
    for r, snap in enumerate(ill.snapshots):
        for c, model in enumerate(ill.reconstructors):
            ax = fig.add_subplot(grid[r + 1, c], sharex=first, sharey=first)
            first = first or ax
            axes[r, c] = ax
            _panel_hbmep(ax, ill, snap, model, z, colored=colored)
            if r == 0:
                ax.set_title(style.model_label(model), fontsize=style.FONT_SIZES["title"],
                             **({"color": style.model_color(model)} if colored else {}))
            if r == n_rows - 1:
                ax.set_xlabel(ill.axis_labels[0])
            else:
                ax.tick_params(labelbottom=False)
            if c > 0:
                ax.tick_params(labelleft=False)
        axes[r, 0].set_ylabel(text["row"].format(t=snap.t, total=ill.n_queries) + "\n" + ill.response_label)
    first.set_ylim(*_y_range(ill))
    head = fig.add_subplot(grid[0, :])
    head.axis("off")
    head.legend(*zip(*handles), loc="center", ncols=n_legend_cols, frameon=False,
                fontsize=style.FONT_SIZES["legend"]).set_in_layout(False)
    fig.suptitle(style.BED_ILLUSTRATION_TITLE.format(subject=ill.subject, design=ill.design))
    return fig
