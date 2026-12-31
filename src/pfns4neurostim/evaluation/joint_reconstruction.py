"""Joint-unit reconstruction: one fit over every task of a BED run at one prefix length (hbMEP HB, plan Step 13).

A per-task reconstructor is refitted on each task's own prefix (:func:`~.reconstruction.reconstruct`). A *joint-unit*
reconstructor (``ModelSpec.joint_unit``; the hbMEP hierarchical Bayesian fit,
:mod:`~pfns4neurostim.models.baselines.hbmep_bayes`) pools curves, so its prediction for one task depends on every
task's data: it is fitted **once** on the first ``t`` queries of every task's sequence (the same design and rep for
all tasks: the transductive setting of Tyagi et al. 2025, every curve at the same budget) and then scored task by task
exactly like a per-task row:

* readouts at prefix ``t`` on every site set (:func:`~.reconstruction.score_prefix` on :func:`~.reconstruction.eval_batch`);
* the unfloored raw-scale log density of every recorded trial outside the task's first ``t`` queries
  (:func:`~.predictive_density.heldout_trials`), by the engine's own ``log_density`` (the floor is applied when the ELPD
  table is assembled, as for every other row).

The engine contract: ``fit(X_list, y_list, seed)``, ``predict(k, X) -> (mean, std)`` and ``log_density(k, X, y)`` in
raw units for curve ``k`` (its position in the fitted lists), ``fit_diagnostics()``, and optionally
``scored_rhat(k, X, y) -> (rhat_mu, rhat_logp)`` (convergence of the scored quantities themselves). With it, each
task's row carries ``hb_scored_converged``: 1 when the split R-hat of the predictive mean at every scored site and of
the log density at every held-out trial is at most the engine's ``rhat_max``. **That is the convergence criterion of the
row** (user, 2026-12-13, declared before any comparison with another model was read): the fit-level all-parameter
flag ``hb_converged`` (R-hat, bulk ESS, divergences) is still recorded and reported, but does not decide.
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from ..data.bed_tasks import ReconTask
from . import reconstruction as rc
from .predictive_density import heldout_trials

__all__ = ["JOINT_EXPERIMENT", "fit_and_score_joint"]

#: Cache experiment folder of the joint-unit cells (``<cells_root>/<dataset>/bed_joint_reconstruction/``).
JOINT_EXPERIMENT: str = "bed_joint_reconstruction"


def _rhat_summary(values: np.ndarray, prefix: str) -> dict[str, float]:
    """Median and max of a split R-hat array (NaN when empty)."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {f"{prefix}_median": float("nan"), f"{prefix}_max": float("nan")}
    return {f"{prefix}_median": float(np.median(v)), f"{prefix}_max": float(np.max(v))}


def fit_and_score_joint(engine: Any, tasks: Sequence[ReconTask], splits: Sequence[rc.TaskSplit],
                        seqs: Sequence[rc.QuerySequence], t: int, seed: int, readouts: Sequence[str],
                        min_sites: int) -> tuple[list[dict[str, Any]], list[dict[str, np.ndarray]], dict[str, float]]:
    """Fit a joint engine on every task's first ``t`` queries and score each task (module docstring).

    Args:
        engine: A fresh joint-unit engine (module docstring contract).
        tasks: The tasks of the unit, in a fixed order (curve ``k`` = ``tasks[k]``).
        splits: Their held-out splits, same order.
        seqs: Their design sequences (one design and rep), same order.
        t: Prefix length, ``1 <= t <= len(seq)`` for every sequence.
        seed: Seed of the fit.
        readouts: Names in :data:`~.reconstruction.READOUTS`.
        min_sites: Minimum sites of ``sigma_spearman``.

    Returns:
        ``(rows, trials, diagnostics)``: per task (same order), its readout row (``task_id``, ``n_queries``,
        ``n_unqueried``, ``<readout>_<set>``, ``target_range``, ``fit_time_s`` = the unit's wall clock, and
        ``diag_<key>`` for the engine's fit diagnostics and the scored-quantity R-hats); per task, its out-of-sample
        trials (``site`` [N], ``trial`` [N], ``value`` [N], ``lpd`` [N] unfloored raw-scale log density); the unit's
        fit diagnostics.

    Raises:
        ValueError: On mismatched lists, a prefix outside a sequence, or constant targets.
        RuntimeError: On a non-finite prediction (the engine raises on NaN draws).
    """
    if not (len(tasks) == len(splits) == len(seqs)) or not tasks:
        raise ValueError(f"{len(tasks)} tasks, {len(splits)} splits, {len(seqs)} sequences; need the same, >= 1.")
    unknown = [r for r in readouts if r not in rc.READOUTS]
    if unknown:
        raise KeyError(f"Unknown readout(s) {unknown}; registered: {sorted(rc.READOUTS)}.")
    X_obs, y_obs = [], []
    for task, seq in zip(tasks, seqs):
        if not 1 <= int(t) <= len(seq):
            raise ValueError(f"{task.task_id}: prefix length {t} outside [1, {len(seq)}].")
        sites = np.asarray(seq.site_indices[: int(t)], dtype=int)                  # [t]
        X_obs.append(rc.unit_sites(task)[sites])                                    # [t, D]
        y_obs.append(np.asarray(seq.values[: int(t)], dtype=np.float64))           # [t] raw
    t0 = time.perf_counter()
    engine.fit(X_obs, y_obs, int(seed))
    diag = {k: float(v) for k, v in engine.fit_diagnostics().items()}
    rows: list[dict[str, Any]] = []
    trials: list[dict[str, np.ndarray]] = []
    has_rhat = callable(getattr(engine, "scored_rhat", None))
    for k, (task, split, seq) in enumerate(zip(tasks, splits, seqs)):
        targets = task.targets()                                                    # [S]
        if float(np.ptp(targets)) <= 0.0:
            raise ValueError(f"{task.task_id}: constant targets, no range to normalise the error by.")
        X_unit = rc.unit_sites(task)                                                # [S, D]
        eval_sites, parts = rc.eval_batch(split, np.asarray(seq.site_indices[: int(t)], dtype=int))   # [S]
        mean, std = engine.predict(k, X_unit[eval_sites])                           # [S], [S] raw units
        mean, std = np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)
        if not (np.isfinite(mean).all() and np.isfinite(std).all()):
            raise RuntimeError(f"{task.task_id}: non-finite joint reconstruction at n_queries={t}.")
        row = rc.score_prefix(targets, eval_sites, parts, mean, std, int(t), readouts, int(min_sites))
        h_sites, h_values = heldout_trials(task, seq, int(t))                       # [N], [N]
        lpd = np.asarray(engine.log_density(k, X_unit[h_sites], h_values), dtype=np.float64)   # [N]
        if np.isnan(lpd).any() or np.isposinf(lpd).any():
            raise RuntimeError(f"{task.task_id} t={t}: NaN / +inf joint log density.")
        used = {(int(s), int(q)) for s, q in zip(seq.site_indices[: int(t)], seq.trial_indices[: int(t)])}
        h_trials = np.array([q for s in range(task.n_sites) for q in range(len(task.trials[s])) if (s, q) not in used],
                            dtype=int)                                              # [N] same order as heldout_trials
        extra: dict[str, float] = {}
        if has_rhat:
            r_mu, _ = engine.scored_rhat(k, X_unit[eval_sites])
            _, r_lp = engine.scored_rhat(k, X_unit[h_sites], h_values)
            extra = {**_rhat_summary(r_mu, "hb_rhat_mu"), **_rhat_summary(r_lp, "hb_rhat_lpd")}
            limit = float(engine.params["rhat_max"])
            scored = np.concatenate([np.asarray(r_mu, dtype=np.float64), np.asarray(r_lp, dtype=np.float64)])   # [S+N]
            if np.isnan(scored).any():
                raise RuntimeError(f"{task.task_id} t={t}: NaN scored R-hat.")
            extra["hb_scored_converged"] = float(bool((scored <= limit).all()))
        rows.append({"task_id": task.task_id, **row, "target_range": float(np.ptp(targets)),
                     **{f"{rc.DIAGNOSTIC_PREFIX}{key}": v for key, v in {**diag, **extra}.items()}})
        trials.append({"site": h_sites.astype(int), "trial": h_trials, "value": h_values, "lpd": lpd})
    wall = time.perf_counter() - t0
    for row in rows:
        row["fit_time_s"] = wall
    return rows, trials, {**diag, "unit_wall_s": wall}
