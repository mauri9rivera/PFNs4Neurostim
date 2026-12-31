"""Watson-style curves of a reconstructed BED map (Hyp D, in-house waveform sweep; user, 2026-12-02).

The screening views D3 (marginal curves), D4 (pair surfaces) and D5 (interactions) of ``analysis/bed_screening.py``
describe the *recorded* data. Here the same views are computed from a **map**: one value per site of a full factorial
grid (a surrogate's predicted mean, or the task's ground truth), so a surrogate's reconstruction can be drawn and
scored as the figures a reader would see.

Every view is **site-weighted**: each site of the grid counts once, whatever its number of recorded trials. The truth
and the predictions therefore go through the same averaging, so a difference between their curves is reconstruction
error, not a weighting artefact (the screening tables are trial-weighted over every recorded trial, and cannot be the
reference here).

Pure functions (arrays / tables in, tidy ``DataFrame`` out); nothing here fits a model.
"""
from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np
import pandas as pd

__all__ = [
    "map_marginals",
    "map_pair_surfaces",
    "marginal_errors",
    "DROPPED_ACQUISITIONS",
    "best_designs",
    "marginal_reach",
]

#: Columns of a :func:`map_pair_surfaces` table (the ``pair_surfaces`` schema of ``analysis/bed_screening.py``).
PAIR_COLUMNS: tuple[str, ...] = ("subject", "condition", "channel", "axis_a", "axis_b", "level_a", "level_b", "mean",
                                 "n")


def _check(values: np.ndarray, X_sites: np.ndarray, axes: Sequence[str]) -> None:
    if X_sites.ndim != 2 or X_sites.shape[1] != len(axes):
        raise ValueError(f"X_sites {X_sites.shape} does not match axes {list(axes)}.")
    if values.shape != (X_sites.shape[0],):
        raise ValueError(f"map of shape {values.shape} does not match {X_sites.shape[0]} sites.")
    if not np.all(np.isfinite(values)):
        raise ValueError("map holds non-finite values.")


def map_marginals(values: np.ndarray, X_sites: np.ndarray, axes: Sequence[str]) -> pd.DataFrame:
    """D3 of a map: the mean over sites at each level of each axis (site-weighted).

    Args:
        values: One value per site, shape [S].
        X_sites: Site coordinates (raw units), shape [S, D].
        axes: Axis names, length D.

    Returns:
        Long table ``axis, level, mean, n`` (``n`` = sites at that level).

    Raises:
        ValueError: On mismatched shapes or a non-finite value.
    """
    values, X_sites = np.asarray(values, dtype=float), np.asarray(X_sites, dtype=float)
    _check(values, X_sites, axes)
    frame = pd.DataFrame(X_sites, columns=list(axes)).assign(value=values)
    parts = []
    for a in axes:
        g = frame.groupby(a, sort=True)["value"].agg(mean="mean", n="size").reset_index().rename(columns={a: "level"})
        g.insert(0, "axis", a)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def map_pair_surfaces(values: np.ndarray, X_sites: np.ndarray, axes: Sequence[str], subject: str, condition: str,
                      channel: str) -> pd.DataFrame:
    """D4 / D5 of a map: the mean over sites for each pair of axes, averaged over the remaining axes (site-weighted).

    The table has the ``pair_surfaces`` schema of ``analysis/bed_screening.py``, so the screening figures
    (``plot_surfaces``, ``plot_interactions``) draw it unchanged.

    Args:
        values: One value per site, shape [S].
        X_sites: Site coordinates (raw units), shape [S, D].
        axes: Axis names, length D (at least two).
        subject: Subject tag (table column).
        condition: Condition (table column).
        channel: Channel (table column).

    Returns:
        Long table with :data:`PAIR_COLUMNS`.

    Raises:
        ValueError: On mismatched shapes, a non-finite value or fewer than two axes.
    """
    values, X_sites = np.asarray(values, dtype=float), np.asarray(X_sites, dtype=float)
    _check(values, X_sites, axes)
    if len(axes) < 2:
        raise ValueError(f"pair surfaces need at least two axes, got {list(axes)}.")
    frame = pd.DataFrame(X_sites, columns=list(axes)).assign(value=values)
    parts = []
    for a, b in itertools.combinations(axes, 2):
        g = frame.groupby([a, b], sort=True)["value"].agg(mean="mean", n="size").reset_index()
        g = g.rename(columns={a: "level_a", b: "level_b"})
        g["axis_a"], g["axis_b"] = a, b
        g["subject"], g["condition"], g["channel"] = subject, condition, channel
        parts.append(g[list(PAIR_COLUMNS)])
    return pd.concat(parts, ignore_index=True)


def marginal_errors(pred: np.ndarray, truth: np.ndarray, X_sites: np.ndarray, axes: Sequence[str]
                    ) -> dict[str, float]:
    """Per axis: RMSE of the predicted marginal curve against the truth's, over the truth map's range.

    The scale is the range of the truth **map** (the all-site nRMSE's own scale), not of each marginal curve, so a
    flat curve does not inflate its error.

    Args:
        pred: Predicted map, shape [S].
        truth: Ground-truth map, shape [S].
        X_sites: Site coordinates, shape [S, D].
        axes: Axis names.

    Returns:
        Axis -> normalised RMSE.

    Raises:
        ValueError: If the truth map is constant (no scale).
    """
    scale = float(np.ptp(np.asarray(truth, dtype=float)))
    if not scale > 0.0:
        raise ValueError("the truth map is constant: the marginal nRMSE has no scale.")
    p = map_marginals(pred, X_sites, axes)
    t = map_marginals(truth, X_sites, axes)
    out: dict[str, float] = {}
    for a in axes:
        dp = p[p["axis"] == a].set_index("level")["mean"]
        dt = t[t["axis"] == a].set_index("level")["mean"]
        out[a] = float(np.sqrt(np.mean((dp.to_numpy() - dt.loc[dp.index].to_numpy()) ** 2)) / scale)
    return out


#: Acquisitions dropped from the BED comparison for every model (user, 2026-12-16). Stored cells and code are kept.
DROPPED_ACQUISITIONS: tuple[str, ...] = ("imse", "imse_mixture", "epig")


def best_designs(cells: pd.DataFrame, metric: str, lower_is_better: bool, exclude: Sequence[str] = (),
                 dropped: Sequence[str] = DROPPED_ACQUISITIONS) -> pd.DataFrame:
    """Each reconstructor's best own active design: the one with the best median ``metric`` over tasks and reps.

    Own designs only: a model-free design (empty ``design_model``) or one whose design model is the reconstructor.
    Ties keep the first design label in sorted order. Candidates: every acquisition but ``dropped``; and where a
    reconstructor has ``eig_mixture`` cells, its ``eig`` cells are left out (superseded for PFNs, .research_assistant/docs/technical-notes/bed_eig_bias.md).

    Args:
        cells: ``tables/cells.csv`` of a run.
        metric: Per-cell column (e.g. ``auc_rmse_norm_all``).
        lower_is_better: Direction of ``metric``.
        exclude: Reconstructors left out (e.g. the observed mean).
        dropped: Acquisition types that may not be chosen.

    Returns:
        One row per reconstructor: ``reconstructor, design_label, design, acq_type, metric, median, n_cells``, plus
        ``runner_up`` and ``runner_up_median`` (NaN when it has a single design).

    Raises:
        KeyError: If ``metric`` is not a column.
        ValueError: If no reconstructor has an own active design.
    """
    if metric not in cells.columns:
        raise KeyError(f"best_by metric {metric!r} not in cells.csv.")
    model = cells["design_model"].fillna("").astype(str) if "design_model" in cells else pd.Series("", cells.index)
    own = cells[((model == "") | (model == cells["reconstructor"].astype(str)))
                & (cells["design_kind"] == "active") & ~cells["reconstructor"].isin(list(exclude))]
    acq = own["acq_type"].fillna(own["design"]).astype(str) if "acq_type" in own else own["design"].astype(str)
    corrected = set(own.loc[acq == "eig_mixture", "reconstructor"])
    own = own[~acq.isin(list(dropped)) & ~((acq == "eig") & own["reconstructor"].isin(corrected))]
    if own.empty:
        raise ValueError("no reconstructor has an own active design.")
    rows = []
    for recon, g in own.groupby("reconstructor", sort=True):
        med = g.groupby("design_label")[metric].median().sort_index()
        order = med.sort_values(ascending=lower_is_better, kind="stable")
        label = str(order.index[0])
        first = g[g["design_label"] == label].iloc[0]
        rows.append({"reconstructor": recon, "design_label": label, "design": str(first["design"]),
                     "acq_type": str(first.get("acq_type", first["design"])), "metric": metric,
                     "median": float(order.iloc[0]), "n_cells": int((g["design_label"] == label).sum()),
                     "runner_up": str(order.index[1]) if len(order) > 1 else "",
                     "runner_up_median": float(order.iloc[1]) if len(order) > 1 else np.nan})
    return pd.DataFrame(rows)


def marginal_reach(errors: pd.DataFrame, target: float) -> pd.DataFrame:
    """Share of curves whose marginal nRMSE has reached ``target`` by each query count (running minimum).

    Args:
        errors: Rows ``task_id, rep, reconstructor, axis, n_queries, rmse_norm``.
        target: Threshold.

    Returns:
        ``reconstructor, axis, n_queries, share, n_curves``; a curve that never reaches it stays in the denominator.
    """
    keys = ["task_id", "rep", "reconstructor", "axis"]
    e = errors.sort_values([*keys, "n_queries"])
    reached = e.groupby(keys)["rmse_norm"].cummin() <= float(target)
    out = e.assign(reached=reached).groupby(["reconstructor", "axis", "n_queries"])["reached"].agg(["mean", "size"])
    return out.reset_index().rename(columns={"mean": "share", "size": "n_curves"})
