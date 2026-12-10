"""Figures of the synthetic recruitment-curve prior (finetuning plan, Steps 4 and 7).

:func:`prior_predictive_check` draws the Step 4 check from the run's CSVs only (``tidy.csv``, ``curves.csv``,
``summary.csv`` of :mod:`pfns4neurostim.analysis.recruitment_prior_check`), so ``--replot`` never re-runs the check.
Every colour, label and size comes from :mod:`pfns4neurostim.visualization.style`.

:func:`finetune_training_curves` and :func:`synthetic_test_metrics` draw *Finetuning on the synthetic recruitment prior*
(Step 7) from the finetuning runs' logs and ``evaluate/summary.csv`` only (``finetune_recruitment figures``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from pfns4neurostim.visualization import style

__all__ = ["prior_predictive_check", "TrainingCurve", "training_curve", "finetune_training_curves",
           "synthetic_test_metrics", "TEST_METRIC_PANELS", "STATISTIC_COLUMNS"]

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


# ----------------------------------------------------------------------------------------------------------------------
# Finetuning on the synthetic recruitment prior (plan Step 7)
# ----------------------------------------------------------------------------------------------------------------------
_TRAINING_FIGURE_NAME = "finetune_training_curves"
_TEST_FIGURE_NAME = "synthetic_test_metrics"
#: Validation-log column that names the validation split's size, and the one that flags a new best checkpoint.
_VALIDATION_COLUMNS: tuple[str, ...] = ("tasks_seen", "validation_loss", "n_tasks", "is_best")
_TRAIN_COLUMNS: tuple[str, ...] = ("tasks_seen", "loss", "penalty", "grad_norm", "step_skipped")
#: Summary columns of a statistic: ``(value, ci_lo, ci_hi)``.
STATISTIC_COLUMNS: dict[str, tuple[str, str, str]] = {
    "mean": ("mean", "ci_lo", "ci_hi"), "median": ("median", "median_ci_lo", "median_ci_hi")}
#: Test-metric panels in drawing order (the keys of ``figures.test_metrics``).
TEST_METRIC_PANELS: tuple[str, ...] = ("r2", "elpd", "threshold_err", "half_max_err", "r2_true")
#: Columns of a ``summary.csv`` that vary between two evaluations of the same untouched model (wall-clock time).
_NONDETERMINISTIC_METRICS: frozenset[str] = frozenset({"fit_time_s"})
_SUMMARY_KEYS: tuple[str, ...] = ("model", "context_size", "metric")


@dataclass(frozen=True)
class TrainingCurve:
    """One finetuning run's logs, cleaned for drawing.

    Attributes:
        tag: Run tag (e.g. the learning rate).
        validation: ``tasks_seen, validation_loss`` at every validation pass (the step-0 pass included).
        best_tasks_seen: ``tasks_seen`` of the lowest validation loss (the best checkpoint).
        best_loss: That loss.
        step0_loss: The untouched model's validation loss (first row, ``tasks_seen == 0``).
        n_validation_tasks: Tasks scored in a validation pass.
        train: ``tasks_seen, loss, penalty, grad_norm`` of the kept steps, the rolling means in ``loss`` and
            ``grad_norm``.
        n_dropped: Steps left out (flagged ``step_skipped`` or with a non-finite gradient norm).
    """

    tag: str
    validation: pd.DataFrame
    best_tasks_seen: float
    best_loss: float
    step0_loss: float
    n_validation_tasks: int
    train: pd.DataFrame
    n_dropped: int


def training_curve(tag: str, train_log: pd.DataFrame, validation_log: pd.DataFrame, *, smoothing_window: int,
                   smoothing_min_periods: int) -> TrainingCurve:
    """Clean one run's ``train_log.csv`` and ``validation_log.csv`` for :func:`finetune_training_curves`.

    Steps flagged ``step_skipped`` and steps with a non-finite gradient norm (the loop skips the update of such a step)
    are left out and counted; a non-finite loss or penalty in a kept step raises. The rolling means (window in steps) run
    over the kept steps only.

    Args:
        tag: Run tag.
        train_log: ``train_log.csv`` (columns ``tasks_seen, loss, penalty, grad_norm, step_skipped``).
        validation_log: ``validation_log.csv`` (columns ``tasks_seen, validation_loss, n_tasks, is_best``).
        smoothing_window: Rolling-mean window, in kept steps.
        smoothing_min_periods: Observations a window needs before it is drawn.

    Returns:
        The cleaned curves.

    Raises:
        ValueError: On a missing column, an empty log, a validation log that does not start at ``tasks_seen == 0``, a
            non-finite validation loss, or a lowest validation loss not flagged ``is_best``.
        RuntimeError: On a non-finite loss or penalty in a kept training step.
    """
    for frame, columns, name in ((train_log, _TRAIN_COLUMNS, "train_log"), (validation_log, _VALIDATION_COLUMNS,
                                                                           "validation_log")):
        missing = [c for c in columns if c not in frame.columns]
        if missing or frame.empty:
            raise ValueError(f"{tag}: {name} is empty or lacks column(s) {missing}.")
    if not 1 <= smoothing_min_periods <= smoothing_window:
        raise ValueError(f"smoothing_min_periods must lie in [1, smoothing_window={smoothing_window}], "
                         f"got {smoothing_min_periods}.")
    val = validation_log.sort_values("tasks_seen").reset_index(drop=True)
    if float(val["tasks_seen"].iloc[0]) != 0.0:
        raise ValueError(f"{tag}: validation_log does not start with the untouched model's pass (tasks_seen == 0).")
    if not np.isfinite(val["validation_loss"].to_numpy(dtype=float)).all():
        raise ValueError(f"{tag}: non-finite validation loss in validation_log.")
    best = val.loc[val["validation_loss"].idxmin()]
    if int(best["is_best"]) != 1:
        raise ValueError(f"{tag}: the lowest validation loss (tasks_seen {best['tasks_seen']}) is not flagged is_best.")
    skipped = train_log["step_skipped"].astype(int) == 1
    finite_norm = np.isfinite(train_log["grad_norm"].to_numpy(dtype=float))
    keep = ~skipped.to_numpy() & finite_norm
    kept = train_log.loc[keep, ["tasks_seen", "loss", "penalty", "grad_norm"]].reset_index(drop=True)
    if not np.isfinite(kept[["loss", "penalty"]].to_numpy(dtype=float)).all():
        raise RuntimeError(f"{tag}: non-finite loss or penalty in a kept training step.")
    for column in ("loss", "grad_norm"):
        kept[column] = kept[column].rolling(int(smoothing_window), min_periods=int(smoothing_min_periods)).mean()
    return TrainingCurve(tag=tag, validation=val[["tasks_seen", "validation_loss"]], best_tasks_seen=float(
        best["tasks_seen"]), best_loss=float(best["validation_loss"]), step0_loss=float(val["validation_loss"].iloc[0]),
        n_validation_tasks=int(val["n_tasks"].iloc[0]), train=kept, n_dropped=int((~keep).sum()))


def _run_shades(anchor_model: str, n: int) -> list[str]:
    """``n`` shades of ``anchor_model``'s colour, the last run the darkest (the sweep's top learning rate leads)."""
    return [style.derive_shade(style.model_color(anchor_model), n - 1 - i, n) for i in range(n)]


def finetune_training_curves(curves: Sequence[TrainingCurve], out_dir: str, *, anchor_model: str,
                             untouched_model: str, smoothing_window: int) -> list[str]:
    """Training and validation curves of the finetuning runs: *Finetuning on the synthetic recruitment prior*, panel row 1.

    A 2 x 2 grid over the training tasks seen: validation loss (the best checkpoint starred, the untouched model's
    step-0 loss as a reference line), the rolling-mean training loss, the L2-SP penalty (log y) and the rolling-mean
    gradient norm. One line per run, shades of ``anchor_model``'s colour in the order of ``curves``.

    Args:
        curves: One :class:`TrainingCurve` per run, in drawing order (they must share the untouched step-0 loss).
        out_dir: Output directory (the figure is written as SVG).
        anchor_model: Registry key whose colour the run shades derive from (the finetuned model).
        untouched_model: Registry key of the reference line's model.
        smoothing_window: Rolling window, for the panel titles.

    Returns:
        The written file paths (SVG only).

    Raises:
        ValueError: If ``curves`` is empty, or the runs disagree on the untouched model's validation loss or on the
            validation split's size.
    """
    if not curves:
        raise ValueError("finetune_training_curves: no run to draw.")
    step0 = {c.step0_loss for c in curves}
    sizes = {c.n_validation_tasks for c in curves}
    if len(step0) != 1 or len(sizes) != 1:
        raise ValueError(f"the runs disagree on the untouched validation loss {sorted(step0)} or the validation split "
                         f"size {sorted(sizes)}.")
    titles = style.FINETUNE_CURVE_TITLES
    colors = _run_shades(anchor_model, len(curves))
    fig, axes = style.figure("double", nrows=2, ncols=2, squeeze=False, panel_aspect=style.FINETUNE_CURVE_PANEL_ASPECT,
                               layout=style.LAYOUT_ENGINE)
    (ax_val, ax_train), (ax_pen, ax_grad) = axes
    unit = style.FINETUNE_TASKS_UNIT
    for curve, color in zip(curves, colors):
        kw = {"color": color, "linewidth": style.LINE_WIDTH, "label": style.FINETUNE_RUN_LABEL.format(tag=curve.tag)}
        v, t = curve.validation, curve.train
        ax_val.plot(v["tasks_seen"] / unit, v["validation_loss"], marker=style.FINETUNE_CONTEXT_MARKER,
                    markersize=style.MARKER_SIZE, **kw)
        ax_val.plot([curve.best_tasks_seen / unit], [curve.best_loss], linestyle="none", color=color,
                    marker=style.FINETUNE_BEST_MARKER, markersize=style.FINETUNE_BEST_SIZE * style.MARKER_SIZE,
                    markeredgecolor=style.OUTLINE_COLOR, markeredgewidth=style.FINETUNE_BEST_EDGE_WIDTH)
        ax_train.plot(t["tasks_seen"] / unit, t["loss"], **kw)
        drawn = t[t["penalty"] > 0.0]                                   # the first step's penalty is exactly 0 (log y)
        ax_pen.plot(drawn["tasks_seen"] / unit, drawn["penalty"], **kw)
        ax_grad.plot(t["tasks_seen"] / unit, t["grad_norm"], **kw)
    ax_val.axhline(next(iter(step0)), color=style.model_color(untouched_model), linewidth=style.REFERENCE_LINE_WIDTH,
                   linestyle="--", label=style.FINETUNE_UNTOUCHED_LABEL.format(model=style.model_label(
                       untouched_model)), zorder=1)
    ax_val.plot([], [], linestyle="none", color=style.OUTLINE_COLOR, marker=style.FINETUNE_BEST_MARKER,
                markersize=style.FINETUNE_BEST_SIZE * style.MARKER_SIZE, label=style.FINETUNE_BEST_LABEL)
    ax_pen.set_yscale("log")
    for ax, key, label in ((ax_val, "validation", "ft_validation_loss"), (ax_train, "train", "ft_train_loss"),
                           (ax_pen, "penalty", "ft_l2sp_penalty"), (ax_grad, "grad_norm", "ft_grad_norm")):
        ax.set_title(titles[key].format(n=next(iter(sizes)), window=smoothing_window), fontsize=style.FONT_SIZES["title"])
        ax.set_ylabel(style.axis_label(label))
        ax.set_xlabel(style.axis_label("ft_tasks_seen_k"))
    handles, names = ax_val.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=len(names), fontsize=style.FONT_SIZES["legend"],
               frameon=False)
    style.panel_letters(list(axes.flat))
    return style.save_figure(fig, out_dir, _TRAINING_FIGURE_NAME, formats=("svg",))


def _check_untouched_identical(summaries: Mapping[str, pd.DataFrame], untouched_model: str) -> pd.DataFrame:
    """The untouched model's summary rows, asserted identical across runs (but for wall-clock time); returns one copy.

    Raises:
        ValueError: If the runs' untouched rows differ in any metric but :data:`_NONDETERMINISTIC_METRICS`.
    """
    frames = []
    for tag, summary in summaries.items():
        rows = summary[(summary["model"] == untouched_model) & ~summary["metric"].isin(_NONDETERMINISTIC_METRICS)]
        if rows.empty:
            raise ValueError(f"{tag}: summary.csv has no {untouched_model!r} rows.")
        frames.append(rows.sort_values(list(_SUMMARY_KEYS)).reset_index(drop=True))
    first = frames[0]
    for tag, other in zip(summaries, frames):
        if not first.drop(columns=["model_version"]).equals(other.drop(columns=["model_version"])):
            raise ValueError(f"the untouched {untouched_model!r} rows of run {tag!r} differ from the first run's; the "
                             "runs were not evaluated on the same test set.")
    return first


def synthetic_test_metrics(summaries: Mapping[str, pd.DataFrame], out_dir: str, *, untouched_model: str,
                           finetuned_model: str, statistics: Mapping[str, str], context_sizes: Sequence[int],
                           ci_level: float) -> list[str]:
    """Held-out synthetic test metrics against the context size: *Finetuning on the synthetic recruitment prior*, row 2.

    One panel per metric of :data:`TEST_METRIC_PANELS` (R^2 on the observations, ELPD, threshold error, half-maximal
    error, R^2 against the true curve), each read with the statistic ``statistics`` names (``mean`` or ``median``) and
    drawn with the percentile-bootstrap CI of that statistic from ``summary.csv``. Lines: the untouched model (its
    rows are identical in every run, which is checked) and ``finetuned_model`` of each run, shaded in the order of
    ``summaries``.

    Args:
        summaries: Run tag -> that run's ``evaluate/summary.csv``, in drawing order.
        out_dir: Output directory (the figure is written as SVG).
        untouched_model: Registry key of the off-the-shelf model.
        finetuned_model: Registry key of the finetuned model (its rows are the run's).
        statistics: Metric -> ``"mean"`` | ``"median"``; every key of :data:`TEST_METRIC_PANELS`.
        context_sizes: The fixed context sizes drawn (the summary's pooled ``all`` rows are left out).
        ci_level: Confidence level of the summary's CIs (for the footnote).

    Returns:
        The written file paths (SVG only).

    Raises:
        ValueError: On an unknown or missing metric statistic, a context size absent from a summary, a run without
            ``finetuned_model`` rows, or untouched rows that differ between runs.
    """
    if not summaries:
        raise ValueError("synthetic_test_metrics: no run to draw.")
    if set(statistics) != set(TEST_METRIC_PANELS) or not set(statistics.values()) <= set(STATISTIC_COLUMNS):
        raise ValueError(f"statistics must map each of {list(TEST_METRIC_PANELS)} to one of "
                         f"{sorted(STATISTIC_COLUMNS)}, got {dict(statistics)}.")
    untouched = _check_untouched_identical(summaries, untouched_model)
    sizes = [int(c) for c in context_sizes]
    positions = np.arange(len(sizes))                                   # [n_sizes]
    n_tasks = set()
    series = [(style.model_label(untouched_model), style.plot_kwargs(untouched_model, label=style.model_label(
        untouched_model)), untouched)]
    colors = _run_shades(finetuned_model, len(summaries))
    for (tag, summary), color in zip(summaries.items(), colors):
        rows = summary[summary["model"] == finetuned_model]
        if rows.empty:
            raise ValueError(f"{tag}: summary.csv has no {finetuned_model!r} rows.")
        series.append((tag, {"color": color, "linestyle": "-", "marker": style.FINETUNE_CONTEXT_MARKER,
                             "markersize": style.MARKER_SIZE, "linewidth": style.LINE_WIDTH,
                             "label": style.FINETUNE_RUN_LABEL.format(tag=tag)}, rows))
    fig, axes = style.figure("double", nrows=2, ncols=3, squeeze=False, panel_aspect=style.FINETUNE_TEST_PANEL_ASPECT,
                               layout=style.LAYOUT_ENGINE)
    for ax, metric in zip(axes.flat, TEST_METRIC_PANELS):
        value, lo, hi = STATISTIC_COLUMNS[statistics[metric]]
        for _, kw, rows in series:
            part = rows[(rows["metric"] == metric) & (rows["context_size"].astype(str) != "all")].copy()
            part["context_size"] = part["context_size"].astype(int)
            part = part.set_index("context_size")
            absent = [c for c in sizes if c not in part.index]
            if absent:
                raise ValueError(f"{kw['label']}: no {metric} summary row at context size(s) {absent}.")
            part = part.loc[sizes]
            n_tasks |= set(part["n_tasks"].astype(int))
            kw = dict(kw)
            ax.plot(positions, part[value].to_numpy(dtype=float), **kw)
            ax.fill_between(positions, part[lo].to_numpy(dtype=float), part[hi].to_numpy(dtype=float),
                            color=kw["color"], alpha=style.BAND_ALPHA, linewidth=0)
        ax.set_xticks(positions)                      # the sizes are unevenly spaced: one tick per size, evenly
        ax.set_xticklabels([str(c) for c in sizes])
        ax.set_xlabel(style.axis_label("ft_context_size"))
        ax.set_ylabel(style.axis_label(f"ft_{metric}"))
        ax.set_title(style.FINETUNE_TEST_STATISTIC_TITLES[statistics[metric]], fontsize=style.FONT_SIZES["title"])
    legend_ax = axes.flat[len(TEST_METRIC_PANELS)]
    legend_ax.axis("off")
    handles, names = axes.flat[0].get_legend_handles_labels()
    note = style.FINETUNE_TEST_NOTE.format(n=min(n_tasks), level=float(ci_level))
    legend_ax.legend(handles, names, loc="upper center", frameon=False, fontsize=style.FONT_SIZES["legend"])
    legend_ax.text(style.FINETUNE_NOTE_XY[0], style.FINETUNE_NOTE_XY[1], note, transform=legend_ax.transAxes,
                   ha="center", va="bottom", wrap=True, fontsize=style.FONT_SIZES["annotation"])
    style.panel_letters(list(axes.flat)[: len(TEST_METRIC_PANELS)])
    return style.save_figure(fig, out_dir, _TEST_FIGURE_NAME, formats=("svg",))
