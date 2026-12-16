"""Paired ELPD comparison in the style of the hbMEP paper (Tyagi et al. 2025, their model-comparison panels).

The paper draws, per model, the mean ELPD with its standard error (a black circle) and the mean pairwise difference from
the best model with the standard error of that difference (a grey triangle); a model is *clearly* worse than the best
when the difference is at least three times its standard error. :func:`paired_elpd` computes those quantities from
``tables/elpd.csv`` of a ``bed_reconstruction`` run (see ``experiments/bed_reconstruction_figures.py``); the plot is
:func:`pfns4neurostim.visualization.bed_reconstruction.plot_elpd_hbmep_style`.

This is **our** quantity, not the paper's PSIS-LOO: ``lpd_mean`` is the mean log predictive density of the recorded trials
not used in the fit, at one query-count prefix of one (task, rep) cell, with the declared per-trial floor. The unit of
replication is the (task, rep) cell, so a standard error here is taken over tasks x reps (reps of one task share a
curve, so it is narrower than a standard error over tasks).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

__all__ = ["SNAPSHOT_KEYS", "CELL_KEYS", "paired_elpd", "elpd_by_system"]

#: Columns that can name a snapshot of ``elpd.csv`` (``t`` = queries made, ``frac`` = fraction of the budget).
SNAPSHOT_KEYS: tuple[str, ...] = ("t", "frac")
#: The pairing unit: two models are compared on the same task and repetition (hence the same queries on a shared design).
CELL_KEYS: tuple[str, ...] = ("task_id", "rep")
#: Columns the computation needs from ``elpd.csv``.
_REQUIRED: tuple[str, ...] = ("group", "frac", "t", "task_id", "rep", "design_label", "reconstructor")


def paired_elpd(elpd: pd.DataFrame, *, rows: Sequence[str], snapshots: Sequence[float], snapshot_key: str = "t",
                group: str = "same", metric: str = "lpd_mean", n_sem: float = 3.0) -> pd.DataFrame:
    """Mean ELPD with its SEM and the paired difference from the best model, at each requested snapshot.

    For one snapshot the rows (reconstructors of ``group``) are joined on the (task, rep) cells they all have (an inner
    join, so every statistic of the snapshot uses the same cells; ``n`` records how many). The best model is the one
    with the highest mean ELPD. For each model, ``delta`` is the mean over cells of ``best - model`` (>= 0 when the best
    is best on average; the sign is *best minus model*, as the paper's Delta-mu), ``delta_sem`` the standard error of
    those paired differences (SD, ddof 1, over sqrt(n)), and ``clearly_worse`` is ``delta >= n_sem * delta_sem`` with
    ``delta > 0`` (the paper's Delta-mu >= 3 Delta-sem). The best model has ``delta = delta_sem = 0``.

    Args:
        elpd: ``tables/elpd.csv`` (``group, frac, t, task_id, rep, design_label, reconstructor`` and ``metric``).
        rows: Reconstructors compared, in the order they are returned (observed-mean or other rows left out are simply
            not listed).
        snapshots: Values of ``snapshot_key`` to compute (each must exist in the table).
        snapshot_key: ``"t"`` (queries made) or ``"frac"`` (fraction of the budget).
        group: ``elpd.csv`` group: ``same`` (a model-free design all models share) or ``own``.
        metric: Per-cell score column (higher is better).
        n_sem: Multiple of its standard error a difference needs to be called clear (the paper: 3).

    Returns:
        One row per (snapshot, reconstructor): ``snapshot, t, frac, reconstructor, design_label, n, mean, sem, delta,
        delta_sem, best, clearly_worse``.

    Raises:
        ValueError: On a missing column, an unknown ``snapshot_key``, no ``rows``, a snapshot or reconstructor absent
            from the group, a reconstructor on more than one design of the group, a non-finite ``metric`` value, fewer
            than two shared cells, or a non-positive ``n_sem``.
    """
    missing = [c for c in (*_REQUIRED, metric) if c not in elpd.columns]
    if missing:
        raise ValueError(f"elpd table lacks column(s) {missing}.")
    if snapshot_key not in SNAPSHOT_KEYS:
        raise ValueError(f"snapshot_key must be one of {list(SNAPSHOT_KEYS)}, got {snapshot_key!r}.")
    if not rows or len(set(rows)) != len(rows):
        raise ValueError(f"rows must be a non-empty list without repeats, got {list(rows)}.")
    if not n_sem > 0:
        raise ValueError(f"n_sem must be positive, got {n_sem}.")
    part = elpd[elpd["group"] == group]
    if part.empty:
        raise ValueError(f"elpd table has no rows of group {group!r} ({sorted(elpd['group'].unique())}).")
    absent = [r for r in rows if r not in set(part["reconstructor"])]
    if absent:
        raise ValueError(f"group {group!r} has no rows for reconstructor(s) {absent} "
                         f"({sorted(part['reconstructor'].unique())}).")
    part = part[part["reconstructor"].isin(list(rows))]
    labels = part.groupby("reconstructor")["design_label"].nunique()
    if (labels > 1).any():
        raise ValueError(f"reconstructor(s) {sorted(labels[labels > 1].index)} appear on several designs of group "
                         f"{group!r}; the comparison needs one row per model.")
    out: list[dict[str, object]] = []
    for snapshot in snapshots:
        here = part[np.isclose(part[snapshot_key].to_numpy(dtype=float), float(snapshot))]
        if here.empty:
            known = sorted(part[snapshot_key].unique())
            raise ValueError(f"snapshot {snapshot_key}={snapshot} is not in the elpd table ({known}).")
        if not np.isfinite(here[metric].to_numpy(dtype=float)).all():
            raise ValueError(f"non-finite {metric} in the elpd table at {snapshot_key}={snapshot}.")
        wide = here.pivot(index=list(CELL_KEYS), columns="reconstructor", values=metric)[list(rows)].dropna()
        n = len(wide)
        if n < 2:
            raise ValueError(f"fewer than two (task, rep) cells are shared by {list(rows)} at {snapshot_key}={snapshot}.")
        means = wide.mean(axis=0)                                            # [n_rows]
        best = str(means.idxmax())
        for recon in rows:
            diff = (wide[best] - wide[recon]).to_numpy(dtype=float)           # [n] best minus model
            delta, delta_sem = float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(n))
            first = here[here["reconstructor"] == recon].iloc[0]
            out.append({"snapshot": float(snapshot), "t": int(first["t"]), "frac": float(first["frac"]),
                        "reconstructor": recon, "design_label": str(first["design_label"]), "n": n,
                        "mean": float(means[recon]), "sem": float(wide[recon].std(ddof=1) / np.sqrt(n)),
                        "delta": delta, "delta_sem": delta_sem, "best": recon == best,
                        "clearly_worse": bool(recon != best and delta > 0.0 and delta >= n_sem * delta_sem)})
    return pd.DataFrame(out)


def elpd_by_system(elpd: pd.DataFrame, systems: pd.DataFrame, fractions: Sequence[float],
                   metric: str = "lpd_mean") -> pd.DataFrame:
    """Mean ELPD with its SEM per (reconstructor, design) system, **without** any paired difference.

    For active designs each model chooses its own queries, so the recorded trials left to score differ between systems
    (with one pulse per intensity they are exactly the intensities that system did not query). Two such means are not on
    the same trials, so no difference or "clearly worse" flag is computed here; use :func:`paired_elpd` on a shared
    design for a paired comparison.

    Args:
        elpd: ``tables/elpd.csv`` of a ``bed_reconstruction`` run.
        systems: ``reconstructor, design_label``, one row per system drawn.
        fractions: Snapshots, as fractions of the query budget; each must exist for every system.
        metric: Per-cell score column (higher is better).

    Returns:
        One row per (system, snapshot): ``reconstructor, design_label, frac, t, n, mean, sem`` (SEM over the (task, rep)
        cells, as in :func:`paired_elpd`).

    Raises:
        ValueError: On a missing column, a system or snapshot absent from the table, a repeated (task, rep) cell, fewer
            than two cells, or a non-finite ``metric``.
    """
    missing = [c for c in (*_REQUIRED, metric) if c not in elpd.columns]
    if missing:
        raise ValueError(f"elpd table lacks column(s) {missing}.")
    out: list[dict[str, object]] = []
    for recon, label in systems[["reconstructor", "design_label"]].itertuples(index=False):
        part = elpd[(elpd["reconstructor"] == recon) & (elpd["design_label"] == label)]
        for frac in fractions:
            here = part[np.isclose(part["frac"].to_numpy(dtype=float), float(frac))]
            values = here[metric].to_numpy(dtype=float)                          # [n]
            if len(values) < 2:
                raise ValueError(f"elpd table has {len(values)} cell(s) of {recon} on {label!r} at frac={frac}; need 2.")
            if here.duplicated(list(CELL_KEYS)).any():
                raise ValueError(f"repeated (task, rep) cells of {recon} on {label!r} at frac={frac}.")
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite {metric} of {recon} on {label!r} at frac={frac}.")
            out.append({"reconstructor": recon, "design_label": label, "frac": float(frac), "t": int(here["t"].iloc[0]),
                        "n": len(values), "mean": float(values.mean()),
                        "sem": float(values.std(ddof=1) / np.sqrt(len(values)))})
    return pd.DataFrame(out)
