"""Leave-one-out expected log predictive density (ELPD) of a recruitment-curve surrogate, on every recorded pulse.

The quantity of Tyagi et al. 2025 (Brain Stimulation; arXiv 2407.08709), Fig. 3e-g: the **sum over all pulses of a
dataset** of the log predictive density of each pulse given the others, in raw response units, with the standard error
``sqrt(N var(pointwise))`` (Vehtari et al. 2017, the ``arviz.loo`` convention). The paper approximates it for its
Bayesian models by Pareto-smoothed importance sampling (PSIS-LOO); a surrogate that is refitted cheaply gets the
**exact** version here: one refit per pulse, the y scaler refitted on the remaining pulses too. Both estimate the same
quantity, so the two kinds of row share an axis.

Not to be confused with ``tables/elpd.csv`` of a BED run, which scores the pulses a design has not queried yet
(:mod:`~pfns4neurostim.evaluation.predictive_density`).
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from ..data.bed_tasks import ReconTask
from ..data.preprocessing import make_recon_y_scaler
from . import reconstruction as rc
from .predictive_density import floor_log_density, raw_log_density

__all__ = ["PULSE_KEYS", "task_pulses", "loo_task", "summarise_loo"]

#: One pulse of a dataset.
PULSE_KEYS: tuple[str, ...] = ("task_id", "site", "trial")


def task_pulses(task: ReconTask) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every recorded pulse of a task: ``(site [N], trial [N], value [N])``, sites ascending, trials in delivery order."""
    site = np.concatenate([np.full(len(t), i, dtype=int) for i, t in enumerate(task.trials)])          # [N]
    trial = np.concatenate([np.arange(len(t), dtype=int) for t in task.trials])                         # [N]
    value = np.concatenate([np.asarray(t, dtype=np.float64) for t in task.trials])                      # [N]
    return site, trial, value


def loo_task(task: ReconTask, build: Callable[[], Any], online_y: str, floor_nats: float) -> pd.DataFrame:
    """Exact leave-one-pulse-out log density of one task: one refit per pulse.

    X is the task's MinMax over its tested levels (known before any response). A pulse at a repeated level leaves its
    repeats in the fit, as in the paper's pointwise LOO.

    Args:
        task: The recruitment curve.
        build: Returns a fresh (or reusable) surrogate; called once, refitted for every pulse.
        online_y: y scaler mode, fitted on the remaining pulses only (a raw-y model takes raw values).
        floor_nats: Declared floor of the per-pulse log density (range-normalised scale; see ``predictive_density``).

    Returns:
        One row per pulse: ``task_id, site, trial, value, lpd, floored``.
    """
    site, trial, value = task_pulses(task)                                         # [N] each
    X = rc.unit_sites(task)[site]                                                   # [N, D]
    surrogate = build()
    lpd = np.empty(value.size, dtype=np.float64)                                    # [N]
    for i in range(value.size):
        keep = np.arange(value.size) != i
        scaler = make_recon_y_scaler("none" if getattr(surrogate, "raw_y", False) else online_y)
        y = scaler.fit(value[keep]).transform(value[keep]) if scaler.active else value[keep]      # [N-1]
        surrogate.fit(X[keep], y)
        lpd[i] = raw_log_density(surrogate, scaler, X[[i]], value[[i]], task.task_id, value.size - 1)[0]
    floored = floor_log_density(lpd, task, floor_nats)
    return pd.DataFrame({"task_id": task.task_id, "site": site, "trial": trial, "value": value, "lpd": floored.lpd,
                         "floored": floored.lpd != lpd})


def summarise_loo(pointwise: dict[str, pd.DataFrame], models: Sequence[str]) -> pd.DataFrame:
    """Dataset ELPD per model with its SE, and the paired difference from the best model (the paper's Fig. 3e-g).

    Args:
        pointwise: Per model, its rows of :func:`loo_task` over every task of the dataset (columns :data:`PULSE_KEYS`,
            ``value`` and ``lpd``).
        models: Models to summarise; all must cover the same pulses with the same responses.

    Returns:
        ``model, n_pulses, n_curves, elpd, se, delta, delta_se, n_floored``, best first. ``delta`` = this model minus the
        best (<= 0) and ``delta_se = sqrt(N var(pointwise difference))``.

    Raises:
        ValueError: If two models do not cover the same pulses, or a log density is not finite.
    """
    wide: dict[str, np.ndarray] = {}
    reference: pd.DataFrame | None = None
    floored: dict[str, int] = {}
    for m in models:
        d = pointwise[m].sort_values(list(PULSE_KEYS)).reset_index(drop=True)
        if d.duplicated(list(PULSE_KEYS)).any():
            raise ValueError(f"{m}: repeated pulses in the LOO table.")
        if not np.isfinite(d["lpd"].to_numpy()).all():
            raise ValueError(f"{m}: non-finite log density in the LOO table.")
        if reference is None:
            reference = d
        elif (len(d) != len(reference) or not (d[list(PULSE_KEYS)] == reference[list(PULSE_KEYS)]).all().all()
              or not np.allclose(d["value"], reference["value"], rtol=1e-6, atol=1e-9)):
            raise ValueError(f"{m} and {models[0]} do not cover the same pulses.")
        wide[m] = d["lpd"].to_numpy(dtype=np.float64)                               # [N]
        floored[m] = int(d["floored"].sum()) if "floored" in d else 0
    n = len(reference)
    best = max(models, key=lambda m: wide[m].sum())
    rows = []
    for m in models:
        diff = wide[m] - wide[best]                                                 # [N]
        rows.append({"model": m, "n_pulses": n, "n_curves": int(reference["task_id"].nunique()),
                     "elpd": float(wide[m].sum()), "se": float(np.sqrt(n * wide[m].var(ddof=1))),
                     "delta": float(diff.sum()), "delta_se": float(np.sqrt(n * diff.var(ddof=1))),
                     "n_floored": floored[m]})
    return pd.DataFrame(rows).sort_values("elpd", ascending=False, ignore_index=True)
