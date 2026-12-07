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

Systems are each reconstructor on its best own design (:func:`~pfns4neurostim.analysis.bed_waveform_curves.best_designs`,
a declared rule independent of ``tau``) plus optional reference designs (e.g. ``random``) read by the same
reconstructor.

Pure functions (tables in, tidy ``DataFrame`` out).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

__all__ = ["CELL_KEYS", "CROSSINGS", "queries_to_threshold", "reach_share", "tau_sweep", "system_cells"]

#: Columns that identify one BED cell in ``steps.csv`` / ``cells.csv``.
CELL_KEYS: tuple[str, ...] = ("task_id", "rep", "design_label", "reconstructor")
#: The two crossing definitions, as column prefixes of :func:`queries_to_threshold`.
CROSSINGS: tuple[str, ...] = ("first", "sustained")


def queries_to_threshold(steps: pd.DataFrame, readout: str, tau: float) -> pd.DataFrame:
    """Per cell: the first and the sustained query count at which ``readout >= tau`` (censored when never reached).

    Args:
        steps: ``tables/steps.csv`` rows (at least :data:`CELL_KEYS`, ``n_queries`` and ``readout``).
        readout: Per-step score column, higher is better (e.g. ``r2_all``).
        tau: Threshold.

    Returns:
        One row per cell: :data:`CELL_KEYS`, ``tau``, ``n_last`` (last scored query count), and per crossing
        ``<crossing>`` (query count, NaN when censored) and ``<crossing>_censored``.

    Raises:
        KeyError: If ``readout`` is not a column.
        ValueError: If a scored value is NaN (a readout that should exist at every step).
    """
    if readout not in steps.columns:
        raise KeyError(f"readout {readout!r} not in steps.csv.")
    s = steps[list(CELL_KEYS) + ["n_queries", readout]].sort_values(list(CELL_KEYS) + ["n_queries"])
    if s[readout].isna().any():
        bad = s[s[readout].isna()].iloc[0]
        raise ValueError(f"{readout} is NaN at {dict(bad[list(CELL_KEYS) + ['n_queries']])}: queries-to-threshold "
                         "needs a score at every step.")
    above = (s[readout] >= float(tau)).to_numpy()                                   # [R]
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
    out.insert(0, "tau", float(tau))
    return out.reset_index()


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


def tau_sweep(steps: pd.DataFrame, systems: pd.DataFrame, readout: str, taus: Sequence[float]) -> pd.DataFrame:
    """Sensitivity of E2 to ``tau``: per system, tau and crossing, the median queries to tau and the censored share.

    Args:
        steps: ``tables/steps.csv``.
        systems: :func:`system_cells` output.
        readout: Per-step score column (higher is better).
        taus: Thresholds.

    Returns:
        ``reconstructor, design_label, role, tau, crossing, median, median_censored, q25, q75, censored_share,
        n_cells`` (quartiles NaN when they fall among censored cells).
    """
    keep = steps.merge(systems[["reconstructor", "design_label"]], on=["reconstructor", "design_label"])
    rows = []
    for tau in taus:
        q = queries_to_threshold(keep, readout, float(tau))
        for sysrow in systems.itertuples():
            g = q[(q["reconstructor"] == sysrow.reconstructor) & (q["design_label"] == sysrow.design_label)]
            for c in CROSSINGS:
                v = g[c].to_numpy(dtype=float)                                     # [N]
                med, cens = _censored_median(v)
                filled = np.nan_to_num(v, nan=np.inf)
                q25, q75 = (float(np.quantile(filled, p, method="inverted_cdf")) for p in (0.25, 0.75))   # a sample
                rows.append({"reconstructor": sysrow.reconstructor, "design_label": sysrow.design_label,
                             "role": sysrow.role, "tau": float(tau), "crossing": c, "median": med,
                             "median_censored": cens, "q25": q25 if np.isfinite(q25) else np.nan,
                             "q75": q75 if np.isfinite(q75) else np.nan,
                             "censored_share": float(np.mean(np.isnan(v))) if v.size else np.nan,
                             "n_cells": int(v.size)})
    return pd.DataFrame(rows)
