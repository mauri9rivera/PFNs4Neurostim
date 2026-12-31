"""E2: queries to a reconstruction threshold (Hyp D; memo ``bed-watson-like-questions-and-experiments.md`` §5 E2).

Per BED cell (task x rep x design x reconstructor), the number of queries before the reconstructed map reaches
``readout >= tau`` (R^2 over all sites by default), read from the per-step scores of ``steps.csv``. Two definitions
(user, 2026-12-04: report both):

* **first crossing** -- the smallest scored query count with ``readout >= tau`` (the memo's endpoint);
* **sustained crossing** -- the smallest scored query count from which ``readout >= tau`` at every later scored step up
  to the budget (penalises a fit that crosses and falls back).

A cell that never reaches ``tau`` within its sequence is **censored** at its last scored step: its query count is
NaN and ``censored`` is True. Summaries keep censored cells in every denominator (the share reached by n counts them
as not reached; a median that falls among censored cells is reported as NaN with ``median_censored`` True), so a
system that rarely reaches ``tau`` is never flattered by dropping its failures.

**Relative threshold** (user, 2026-12-16, in-house sweep): ``tau`` may be a fraction of a per-task ceiling (e.g. the
split-half R^2 of the task's own ground truth), so the threshold of task ``i`` is ``tau * ceiling_i`` (:func:`task_ceilings`
reads the ceilings; the ``task_scale`` argument of :func:`queries_to_threshold` / :func:`tau_sweep` applies them). Without
``task_scale`` the threshold is the absolute ``tau`` for every task, as before. A task whose ceiling is undefined or
not positive is never dropped silently: :func:`task_ceilings` raises and names it.

Systems are each reconstructor on its best own design (:func:`~pfns4neurostim.analysis.bed_waveform_curves.best_designs`,
a declared rule independent of ``tau``) plus optional reference designs (e.g. ``random``) read by the same
reconstructor.

Pure functions (tables in, tidy ``DataFrame`` out).
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["CELL_KEYS", "CROSSINGS", "queries_to_threshold", "reach_share", "tau_sweep", "system_cells", "task_ceilings"]

#: Columns that identify one BED cell in ``steps.csv`` / ``cells.csv``.
CELL_KEYS: tuple[str, ...] = ("task_id", "rep", "design_label", "reconstructor")
#: The two crossing definitions, as column prefixes of :func:`queries_to_threshold`.
CROSSINGS: tuple[str, ...] = ("first", "sustained")


def task_ceilings(frame: pd.DataFrame, column: str) -> dict[str, float]:
    """Per-task ceiling read from a task-level column (e.g. ``split_half_r2`` of ``cells.csv``).

    Args:
        frame: Table with ``task_id`` and ``column`` (every row of a task carries the same value).
        column: Ceiling column.

    Returns:
        ``{task_id: ceiling}``.

    Raises:
        KeyError: If ``column`` is not a column of ``frame``.
        ValueError: If a task's ceiling varies across its rows, or is NaN or not positive (a relative threshold
            ``tau * ceiling`` would be undefined or meaningless; the task is named, never dropped silently).
    """
    if column not in frame.columns:
        raise KeyError(f"ceiling column {column!r} not in the table ({sorted(frame.columns)[:12]} ...).")
    per_task = frame.groupby("task_id", sort=False)[column].agg(["min", "max"])
    varying = per_task[~np.isclose(per_task["min"].astype(float), per_task["max"].astype(float), equal_nan=True)]
    if len(varying):
        raise ValueError(f"{column} is not constant within task(s) {list(varying.index)}.")
    bad = per_task[~(per_task["min"].astype(float) > 0.0)]                         # NaN fails the comparison too
    if len(bad):
        raise ValueError(f"{column} is undefined or <= 0 for task(s) {dict(bad['min'])}: a threshold relative to it "
                         "is undefined. Fix the data or declare an absolute tau; no task is dropped silently.")
    return {str(t): float(v) for t, v in per_task["min"].items()}


def _thresholds(task_ids: pd.Series, tau: float, task_scale: Mapping[str, float] | None) -> pd.Series:
    """Absolute threshold per row: ``tau`` or ``tau * task_scale[task_id]``; a task without a scale raises."""
    if task_scale is None:
        return pd.Series(float(tau), index=task_ids.index)
    missing = sorted(set(task_ids.astype(str)) - set(task_scale))
    if missing:
        raise KeyError(f"no ceiling for task(s) {missing}: a relative threshold needs one per task.")
    return float(tau) * task_ids.astype(str).map(task_scale).astype(float)


def queries_to_threshold(steps: pd.DataFrame, readout: str, tau: float,
                         task_scale: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Per cell: the first and the sustained query count at which ``readout >= tau`` (censored when never reached).

    Args:
        steps: ``tables/steps.csv`` rows (at least :data:`CELL_KEYS`, ``n_queries`` and ``readout``).
        readout: Per-step score column, higher is better (e.g. ``r2_all``).
        tau: Threshold: absolute, or a fraction of each task's ceiling when ``task_scale`` is given.
        task_scale: ``{task_id: ceiling}`` (:func:`task_ceilings`) for a relative threshold ``tau * ceiling``; None =
            the absolute ``tau`` for every task.

    Returns:
        One row per cell: :data:`CELL_KEYS`, ``tau``, ``threshold`` (the absolute threshold of the cell's task), ``n_last``
        (last scored query count), and per crossing ``<crossing>`` (query count, NaN when censored) and
        ``<crossing>_censored``.

    Raises:
        KeyError: If ``readout`` is not a column.
        ValueError: If a scored value is NaN (a readout that should exist at every step).
        KeyError: If ``task_scale`` has no ceiling for a task of ``steps``.
    """
    if readout not in steps.columns:
        raise KeyError(f"readout {readout!r} not in steps.csv.")
    s = steps[list(CELL_KEYS) + ["n_queries", readout]].sort_values(list(CELL_KEYS) + ["n_queries"])
    if s[readout].isna().any():
        bad = s[s[readout].isna()].iloc[0]
        raise ValueError(f"{readout} is NaN at {dict(bad[list(CELL_KEYS) + ['n_queries']])}: queries-to-threshold "
                         "needs a score at every step.")
    thr = _thresholds(s["task_id"], tau, task_scale)                                # [R] absolute, per task
    above = (s[readout] >= thr).to_numpy()                                          # [R]
    s = s.assign(above=above)
    g = s.groupby(list(CELL_KEYS), sort=False)
    # sustained: the step is above and every later step of the cell is above (reverse cumulative AND)
    rev_all = s.iloc[::-1].groupby(list(CELL_KEYS), sort=False)["above"].cummin().iloc[::-1].astype(bool)
    s = s.assign(stays=rev_all.to_numpy())
    first = s[s["above"]].groupby(list(CELL_KEYS), sort=False)["n_queries"].min()
    sustained = s[s["stays"]].groupby(list(CELL_KEYS), sort=False)["n_queries"].min()
    out = g["n_queries"].max().rename("n_last").to_frame()
    out["first"] = first.reindex(out.index)
    out["sustained"] = sustained.reindex(out.index)
    for c in CROSSINGS:
        out[f"{c}_censored"] = out[c].isna()
    out = out.reset_index()
    out.insert(len(CELL_KEYS), "tau", float(tau))
    out.insert(len(CELL_KEYS) + 1, "threshold", _thresholds(out["task_id"], tau, task_scale).to_numpy())
    return out


def system_cells(cells: pd.DataFrame, best: pd.DataFrame, references: Sequence[str]) -> pd.DataFrame:
    """The (reconstructor, design_label) pairs drawn as systems: each best own design, plus each reference design.

    Args:
        cells: ``tables/cells.csv``.
        best: :func:`~pfns4neurostim.analysis.bed_waveform_curves.best_designs` output.
        references: Design labels read by every drawn reconstructor as references (e.g. ``["random"]``).

    Returns:
        Rows ``reconstructor, design_label, design, role`` (``role`` = ``best`` or ``reference``), best first.

    Raises:
        ValueError: If a reference label is not a design of the run.
    """
    labels = set(cells["design_label"].astype(str))
    missing = [r for r in references if r not in labels]
    if missing:
        raise ValueError(f"reference design(s) {missing} not in the run ({sorted(labels)}).")
    rows = [{"reconstructor": str(b.reconstructor), "design_label": str(b.design_label), "design": str(b.design),
             "role": "best"} for b in best.itertuples()]
    for b in best.itertuples():
        for ref in references:
            if ref != str(b.design_label):
                rows.append({"reconstructor": str(b.reconstructor), "design_label": ref, "design": ref,
                             "role": "reference"})
    return pd.DataFrame(rows)


def reach_share(q: pd.DataFrame, n_grid: Sequence[int]) -> pd.DataFrame:
    """Share of cells that have reached ``tau`` by each query count (censored cells stay in the denominator).

    Args:
        q: :func:`queries_to_threshold` rows of one ``tau`` (any subset of cells), with ``reconstructor`` and
            ``design_label``.
        n_grid: Query counts at which to read the share.

    Returns:
        ``reconstructor, design_label, crossing, n_queries, share, n_cells``.
    """
    rows = []
    for (recon, label), g in q.groupby(["reconstructor", "design_label"], sort=False):
        for c in CROSSINGS:
            hit = g[c].to_numpy(dtype=float)                                       # [N], NaN = censored
            for n in n_grid:
                rows.append({"reconstructor": recon, "design_label": label, "crossing": c, "n_queries": int(n),
                             "share": float(np.mean(np.nan_to_num(hit, nan=np.inf) <= n)), "n_cells": int(hit.size)})
    return pd.DataFrame(rows)


def _censored_median(values: np.ndarray) -> tuple[float, bool]:
    """Median of query counts where NaN = not reached (+inf); NaN and True when the median falls among them."""
    v = np.sort(np.nan_to_num(values.astype(float), nan=np.inf))                   # [N]
    med = float(np.median(v)) if v.size else float("nan")
    if not np.isfinite(med):
        return float("nan"), True
    return med, False


def tau_sweep(steps: pd.DataFrame, systems: pd.DataFrame, readout: str, taus: Sequence[float],
              task_scale: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Sensitivity of E2 to ``tau``: per system, tau and crossing, the median queries to tau and the censored share.

    Args:
        steps: ``tables/steps.csv``.
        systems: :func:`system_cells` output.
        readout: Per-step score column (higher is better).
        taus: Thresholds (fractions of each task's ceiling when ``task_scale`` is given).
        task_scale: ``{task_id: ceiling}`` for a relative sweep, or None for absolute thresholds.

    Returns:
        ``reconstructor, design_label, role, tau, relative, crossing, median, median_censored, q25, q75, censored_share,
        n_cells`` (quartiles NaN when they fall among censored cells).
    """
    keep = steps.merge(systems[["reconstructor", "design_label"]], on=["reconstructor", "design_label"])
    rows = []
    for tau in taus:
        q = queries_to_threshold(keep, readout, float(tau), task_scale)
        for sysrow in systems.itertuples():
            g = q[(q["reconstructor"] == sysrow.reconstructor) & (q["design_label"] == sysrow.design_label)]
            for c in CROSSINGS:
                v = g[c].to_numpy(dtype=float)                                     # [N]
                med, cens = _censored_median(v)
                filled = np.nan_to_num(v, nan=np.inf)
                q25, q75 = (float(np.quantile(filled, p, method="inverted_cdf")) for p in (0.25, 0.75))   # a sample
                rows.append({"reconstructor": sysrow.reconstructor, "design_label": sysrow.design_label,
                             "role": sysrow.role, "tau": float(tau), "relative": task_scale is not None,
                             "crossing": c, "median": med,
                             "median_censored": cens, "q25": q25 if np.isfinite(q25) else np.nan,
                             "q75": q75 if np.isfinite(q75) else np.nan,
                             "censored_share": float(np.mean(np.isnan(v))) if v.size else np.nan,
                             "n_cells": int(v.size)})
    return pd.DataFrame(rows)
