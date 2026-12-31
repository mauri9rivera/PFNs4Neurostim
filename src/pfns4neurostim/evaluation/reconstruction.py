"""BED reconstruction: designs choose queries, reconstructors rebuild the grid, held-out sites score it (Hyp D, Step 10).

Dataset-agnostic: everything here consumes a :class:`~pfns4neurostim.data.bed_tasks.ReconTask` and nothing else.

**Two phases, one scoring path.**

1. A *design* produces a query sequence over the task's **pool** (sites minus the held-out set):

   * **active (P2):** ``n_init`` uniform initial sites, then one acquisition from the registry per step (``random``,
     ``max_variance``, ``max_entropy``, ``eig``, ``imse``, or a BO type), scored with a *design surrogate* fitted on the
     observations so far. A surrogate-free acquisition (``random``) has no design model.
   * **fixed (P1):** a named rule of :data:`FIXED_RULES` that picks sites from the grid coordinates alone, never from a
     response (``structured``: chosen levels of one axis x ``k_other`` evenly spaced levels of every other axis;
     ``sparse_axis``; ``one_factor``; ``watson_pairwise``).
   * **ordered:** a named rule of :data:`ORDERED_RULES` (``halton``), also response-blind, but with a declared query
     order and the size of the budget, so it is scored at every prefix from ``n_init`` on, like an active design.

2. A *reconstructor* (any surrogate of the model registry, or a baseline of :data:`BASELINE_RECONSTRUCTORS`) is refitted
   on every prefix of the sequence and predicts the held-out set and the unqueried pool sites. A (design,
   reconstructor) cell therefore separates a design effect from a reconstruction effect; the diagonal (design model ==
   reconstructor) goes through the same replay, so there is exactly one scoring path.

**Declared choices** (all from the config, none picked from responses):

* **Held-out set** (:func:`split_task`): ``round(fraction x S)`` sites drawn uniformly, with a generator keyed by the
  task id and the base seed only, from the sites that no configured fixed rule uses (so a P1 design is never cut by the
  held-out draw). It is removed from the pool before any design runs and is shared by every rep, design and
  reconstructor of the task. Pool fraction = 1 - fraction < 100 %.
* **Initial design:** drawn with a generator keyed by (task, rep) only, so every active design of a task and rep
  starts from the same ``n_init`` sites (paired comparison, common random numbers).
* **X scaling:** MinMax to [0, 1] per axis over the task's full site grid (:func:`unit_sites`): the design space is
  known before any query, so no response leaks in. A constant axis maps to 0.
* **y scaling:** the configs use ``none`` (raw responses; user, 2026-11-27): TabPFN-2.5 is exactly invariant to the
  affine modes (max |AUC difference| < 1e-4 on hbMEP, NINDS, SPARC 9) and GP-MLL's median AUC does not move. Any other
  mode (:data:`~pfns4neurostim.data.preprocessing.RECON_Y_MODES`, incl. the log modes) is causal: refitted on the first
  t observations only at every design step and prefix, predictions mapped back to raw units before any score.
* **requery:** ``false`` -> a site is queried at most once and returns its first recorded trial (single-trial data);
  ``true`` -> each query of a site returns its next unused trial **in delivery order** (no random draw, so the replay
  sees what the experimenter saw); a site leaves the candidate set when its trials are exhausted. Exhausted sites stay
  in the acquisition's ``X_pool`` (so observed indices and the IMSE integration set are stable) and are masked to -inf.
* **IMSE integration set:** the pool sites (``X_pool`` of the acquisition call), never the held-out set, which no
  design may see.
* **Error normalisation:** RMSE divided by the range of :meth:`ReconTask.targets` over **all** sites of the task (stable
  across held-out draws). R^2 on the same sites.
* **Primary endpoint** (:func:`normalised_auc`): area under the held-out normalised-RMSE-vs-queries curve over
  t = n_init .. budget (trapezoid), divided by the span ``budget - n_init``, i.e. a mean error in normalised units. A
  fixed design has no query order, so it is scored at its full size only and its AUC is NaN (not applicable).
* **Readout menu** (:data:`READOUTS`): ``rmse_norm``, ``r2``, ``sigma_spearman`` (Spearman of the predictive SD of y
  vs |error|; NaN below ``min_sites`` sites or with a constant SD), each on ``heldout`` and on ``unqueried`` pool
  sites. NaN marks "not computable on this set", never a failed prediction: non-finite predictions raise.
"""
from __future__ import annotations

import itertools
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats
from scipy.stats import qmc

from ..acquisition.base import BOState, acquire
from ..acquisition.registry import AcqParams, AcquisitionSpec
from ..data.bed_tasks import ReconTask
from ..data.preprocessing import LogYScaler, OnlineYScaler, make_recon_y_scaler
from ..models.fantasy import BED_LOGGER_NAME
from ..models.protocol import marginals
from ..seeding import rng_for
from .metrics import r2_score

__all__ = [
    "RECONSTRUCTION_CACHE_VERSION",
    "DIAGNOSTIC_PREFIX",
    "DESIGN_KINDS",
    "SITE_SETS",
    "PRIMARY_SITE_SET",
    "eval_batch",
    "TaskSplit",
    "QuerySequence",
    "TrialServer",
    "ObservedMeanReconstructor",
    "BASELINE_RECONSTRUCTORS",
    "FIXED_RULES",
    "READOUTS",
    "split_task",
    "unit_sites",
    "to_unit",
    "fit_prefix",
    "predict_raw",
    "predict_prefix",
    "structured_sites",
    "plane_sites",
    "extremes_levels",
    "sparse_axis_sites",
    "one_factor_sites",
    "watson_pairwise_sites",
    "halton_sites",
    "ORDERED_RULES",
    "validate_ordered_rule",
    "run_ordered_design",
    "validate_level_greedy_rule",
    "run_level_greedy_design",
    "fixed_rule_sites",
    "init_rng",
    "run_active_design",
    "run_fixed_design",
    "reconstruct",
    "normalised_auc",
]

#: Bump to invalidate every cached design and reconstruction cell.
RECONSTRUCTION_CACHE_VERSION: int = 3   # 2: diag_<key> fit diagnostics; 3: the "all" site set (2026-11-26)
#: ``active`` = sequential acquisition (P2); ``fixed`` = response-blind declared rule (P1), scored at its full size;
#: ``ordered`` = response-blind rule with a declared query order (Halton), scored at every prefix.
DESIGN_KINDS: tuple[str, ...] = ("active", "fixed", "ordered")
#: Site sets every readout is computed on. ``all`` = every site of the task, queried ones included (the full-curve
#: reconstruction, the primary set since 2026-11-26, user); ``heldout`` = the sites no design may query (out-of-sample
#: check); ``unqueried`` = the pool sites not yet queried.
SITE_SETS: tuple[str, ...] = ("all", "heldout", "unqueried")
#: Site set of the primary endpoint (``auc_rmse_norm_<set>``).
PRIMARY_SITE_SET: str = "all"


def eval_batch(split: "TaskSplit", queried: np.ndarray) -> tuple[np.ndarray, dict[str, slice]]:
    """Every site of the task, in the one order the reconstruction predicts them, and each site set's slice.

    Order: held-out, then unqueried pool sites, then queried pool sites (each sorted, unique). The batch covers every
    site exactly once, so ``all`` is the whole batch. The figures refit on the same batch (a float32 GP is not
    batch-invariant at ~1e-8).

    Args:
        split: The task's held-out split.
        queried: Site indices queried so far, shape [t] (repeats allowed under ``requery``).

    Returns:
        ``(eval_sites [S], {set name: slice into eval_sites})`` for every set of :data:`SITE_SETS`.
    """
    queried_u = np.intersect1d(split.pool, queried)                   # [Q] unique, sorted
    unqueried = np.setdiff1d(split.pool, queried)                     # [U]
    eval_sites = np.concatenate([split.held_out, unqueried, queried_u]).astype(int)   # [H + U + Q] = [S]
    h, u = split.held_out.size, unqueried.size
    return eval_sites, {"all": slice(0, eval_sites.size), "heldout": slice(0, h), "unqueried": slice(h, h + u)}


# ---------------------------------------------------------------------------
# Held-out split and site scaling
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TaskSplit:
    """Held-out evaluation sites and the design pool of one task.

    Attributes:
        held_out: Task site indices removed before any design runs, sorted, shape [H].
        pool: The remaining task site indices, sorted, shape [P]; a design's ``pool_indices`` index into this array.
    """

    held_out: np.ndarray
    pool: np.ndarray


def split_task(task: ReconTask, fraction: float, base_seed: int, protected: Sequence[int] = ()) -> TaskSplit:
    """Draw the task's fixed held-out set (module docstring, "Held-out set").

    Args:
        task: The task.
        fraction: Held-out fraction of the sites, in [0, 1). ``0`` = no held-out set: every site is in the pool and the
            reconstruction is scored on every site as the queries accumulate (NINDS, hbMEP; user, 2026-11-27).
        base_seed: Experiment base seed.
        protected: Task site indices that may not be held out (the sites of the configured fixed rules).

    Returns:
        The split.

    Raises:
        ValueError: If the fraction is out of range, a positive fraction rounds to no site or the whole grid, or fewer
            unprotected sites remain than the held-out set needs.
    """
    if not 0.0 <= float(fraction) < 1.0:
        raise ValueError(f"held-out fraction must be in [0, 1), got {fraction!r}.")
    n_sites = task.n_sites
    if float(fraction) == 0.0:
        return TaskSplit(held_out=np.zeros(0, dtype=int), pool=np.arange(n_sites))
    n_held = int(round(float(fraction) * n_sites))
    if n_held < 1 or n_held >= n_sites:
        raise ValueError(f"{task.task_id}: held-out fraction {fraction} of {n_sites} sites gives {n_held} sites.")
    eligible = np.setdiff1d(np.arange(n_sites), np.asarray(list(protected), dtype=int))     # [E]
    if eligible.size < n_held:
        raise ValueError(f"{task.task_id}: {n_held} held-out sites needed, only {eligible.size} are not used by a "
                         "fixed rule; lower held_out.fraction or the fixed rules' size.")
    rng = rng_for(task.task_id, "held_out", base_seed=base_seed)
    held = np.sort(rng.choice(eligible, size=n_held, replace=False))                        # [H]
    return TaskSplit(held_out=held, pool=np.setdiff1d(np.arange(n_sites), held))


def unit_sites(task: ReconTask) -> np.ndarray:
    """MinMax the task's site grid to [0, 1] per axis (a constant axis maps to 0).

    Args:
        task: The task.

    Returns:
        Scaled coordinates, shape [S, D].
    """
    return to_unit(task, task.X_sites)                                # [S, D]


def to_unit(task: ReconTask, X_raw: np.ndarray) -> np.ndarray:
    """Map raw coordinates onto the task's [0, 1] design space (the MinMax of :func:`unit_sites`).

    The per-axis bounds are those of the task's full site grid, so a point between two sites (a dense plotting grid)
    is mapped exactly like the sites themselves; a constant axis maps to 0.

    Args:
        task: The task (its ``X_sites`` fix the bounds).
        X_raw: Raw coordinates, shape [N, D].

    Returns:
        Scaled coordinates, shape [N, D].

    Raises:
        ValueError: If ``X_raw`` does not have the task's D columns.
    """
    X = np.asarray(X_raw, dtype=np.float64)                           # [N, D]
    sites = np.asarray(task.X_sites, dtype=np.float64)                # [S, D]
    if X.ndim != 2 or X.shape[1] != sites.shape[1]:
        raise ValueError(f"{task.task_id}: coordinates must be [N, {sites.shape[1]}], got {X.shape}.")
    lo, hi = sites.min(axis=0), sites.max(axis=0)                     # [D], [D]
    span = np.where(hi > lo, hi - lo, 1.0)                            # [D]
    return (X - lo) / span                                            # [N, D]


def init_rng(task: ReconTask, rep: int, base_seed: int) -> np.random.Generator:
    """Generator of a task's initial design, shared by every active design of one rep (common random numbers).

    Args:
        task: The task.
        rep: Repetition index.
        base_seed: Experiment base seed.

    Returns:
        The seeded generator.
    """
    return rng_for(task.task_id, "init", rep, base_seed=base_seed)


# ---------------------------------------------------------------------------
# Trial serving (requery semantics)
# ---------------------------------------------------------------------------
class TrialServer:
    """Serves recorded trials to a design under the ``requery`` rule (module docstring).

    Args:
        task: The task.
        requery: ``False``: one query per site, first recorded trial. ``True``: next unused trial in delivery order.
    """

    def __init__(self, task: ReconTask, requery: bool) -> None:
        self._trials = task.trials
        self._requery = bool(requery)
        self._next = np.zeros(task.n_sites, dtype=int)                # [S] next unused trial per site

    def available(self, site: int) -> bool:
        """Whether ``site`` can still be queried."""
        if not self._requery:
            return bool(self._next[site] == 0)
        return bool(self._next[site] < len(self._trials[site]))

    def capacity(self, sites: np.ndarray) -> int:
        """Total queries the ``sites`` can serve from now on."""
        if not self._requery:
            return int(sum(self._next[s] == 0 for s in sites))
        return int(sum(len(self._trials[s]) - self._next[s] for s in sites))

    def draw(self, site: int) -> tuple[float, int]:
        """Query ``site``.

        Args:
            site: Task site index.

        Returns:
            ``(value, trial_index)`` in raw units.

        Raises:
            RuntimeError: If the site is exhausted (a design must never select it: it is masked).
        """
        if not self.available(site):
            raise RuntimeError(f"site {site} is exhausted (requery={self._requery}); it should have been masked.")
        k = int(self._next[site])
        self._next[site] += 1
        return float(self._trials[site][k]), k


@dataclass
class QuerySequence:
    """The queries of one design, in order.

    Attributes:
        kind: One of :data:`DESIGN_KINDS`.
        n_init: Initial (uniform) queries at the head of the sequence; 0 for a fixed design; for an ordered design the
            first scored prefix (its first queries are the rule's own, not a uniform draw).
        pool_indices: Positions in ``TaskSplit.pool``.
        site_indices: Task site indices.
        trial_indices: Which recorded trial of the site each query returned.
        values: Observed raw values.
        acq_params: Resolved acquisition parameters per acquisition step (active designs).
        step_times_s: Wall clock per acquisition step (design-surrogate fit + scoring).
    """

    kind: str
    n_init: int = 0
    pool_indices: list[int] = field(default_factory=list)
    site_indices: list[int] = field(default_factory=list)
    trial_indices: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    acq_params: list[dict[str, float]] = field(default_factory=list)
    step_times_s: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.site_indices)

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form, for the cell cache."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QuerySequence":
        """Inverse of :meth:`to_dict`."""
        return cls(**dict(data))

    def eval_steps(self) -> list[int]:
        """Prefix lengths a reconstructor is scored at: ``n_init .. len`` (active, ordered), the full size only (fixed)."""
        if self.kind == "fixed":
            return [len(self)]
        return list(range(max(self.n_init, 1), len(self) + 1))


# ---------------------------------------------------------------------------
# Baseline reconstructor
# ---------------------------------------------------------------------------
class ObservedMeanReconstructor:
    """No-model baseline: predicts the mean of the observed values everywhere, SD = their SD."""

    key: str = "observed_mean"
    supports_joint: bool = False

    def __init__(self) -> None:
        self._mean: float | None = None
        self._std: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Store the mean and SD of ``y`` [n]."""
        y = np.asarray(y, dtype=np.float64)                           # [n]
        self._mean, self._std = float(np.mean(y)), float(np.std(y))

    def predict_marginals(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Constant ``(mean, std)``, each shape [N]."""
        if self._mean is None:
            raise RuntimeError("ObservedMeanReconstructor.predict_marginals called before fit.")
        n = np.asarray(X).shape[0]
        return np.full(n, self._mean), np.full(n, self._std)


#: Reconstructors outside the model registry: ``key -> (version string, factory)``.
BASELINE_RECONSTRUCTORS: dict[str, tuple[str, Callable[[], Any]]] = {
    "observed_mean": ("mean and SD of the observed values", ObservedMeanReconstructor),
}


# ---------------------------------------------------------------------------
# Fixed (P1) rules
# ---------------------------------------------------------------------------
def structured_sites(task: ReconTask, fixed_axis: str, levels: Sequence[int], k_other: int) -> np.ndarray:
    """P1 ``structured`` rule: chosen levels of one axis x evenly spaced levels of every other axis.

    Levels are indices into the sorted distinct values of an axis over the task's grid. ``levels`` picks the fixed
    axis's levels (e.g. ``[2, 4]`` = the 3rd and 5th of 7 currents). Every other axis keeps ``k_other`` levels at
    ``round(linspace(0, n - 1, k_other))`` (all of them when ``k_other >= n``). Order: the fixed axis's levels as listed,
    then the other axes ascending. A combination absent from the grid is skipped.

    Args:
        task: The task.
        fixed_axis: Axis whose levels are fixed.
        levels: Level indices on ``fixed_axis``.
        k_other: Levels kept on every other axis.

    Returns:
        Task site indices in declared order, shape [n].

    Raises:
        ValueError: On an unknown axis, an out-of-range level, ``k_other < 1`` or an empty selection.
    """
    if fixed_axis not in task.axes:
        raise ValueError(f"{task.task_id}: fixed_axis {fixed_axis!r} not in {task.axes}.")
    if int(k_other) < 1:
        raise ValueError(f"k_other must be >= 1, got {k_other!r}.")
    X = np.asarray(task.X_sites, dtype=np.float64)                    # [S, D]
    per_axis: list[np.ndarray] = []
    for j, name in enumerate(task.axes):
        u = np.unique(X[:, j])                                        # [n_j]
        if name == fixed_axis:
            idx = [int(i) for i in levels]
            if not idx or min(idx) < 0 or max(idx) >= u.size:
                raise ValueError(f"{task.task_id}: levels {list(levels)} out of range for {u.size} {name} levels.")
            per_axis.append(u[idx])
        else:
            k = min(int(k_other), u.size)
            per_axis.append(u[np.unique(np.round(np.linspace(0, u.size - 1, k)).astype(int))])
    lookup = {tuple(row): i for i, row in enumerate(X)}
    chosen = [lookup[c] for c in itertools.product(*per_axis) if c in lookup]
    if not chosen:
        raise ValueError(f"{task.task_id}: the structured rule selects no site.")
    fixed_pos = task.axes.index(fixed_axis)
    rank = {v: r for r, v in enumerate(per_axis[fixed_pos])}
    chosen.sort(key=lambda i: (rank[X[i, fixed_pos]], *(X[i, j] for j in range(X.shape[1]) if j != fixed_pos)))
    return np.asarray(chosen, dtype=int)


# ---------------------------------------------------------------------------
# Sparse-axis completion (E4): complete planes of the other axes at a few levels of one axis
# ---------------------------------------------------------------------------
#: ``repeats`` value meaning "every recorded (queryable) trial of each site".
REPEATS_ALL: str = "all"
#: ``first_end`` values of the extremes rule.
EXTREME_ENDS: tuple[str, ...] = ("lowest", "highest")
#: ``probe`` values of :func:`sparse_axis_sites`.
SPARSE_AXIS_PROBES: tuple[str, ...] = ("fixed", "extremes")


def _axis_levels(task: ReconTask, axis: str) -> tuple[int, np.ndarray]:
    """Position of ``axis`` among the task's axes and its sorted distinct values [n_levels]."""
    if axis not in task.axes:
        raise ValueError(f"{task.task_id}: axis {axis!r} not in {task.axes}.")
    j = task.axes.index(axis)
    return j, np.unique(np.asarray(task.X_sites, dtype=np.float64)[:, j])


def _n_repeats(task: ReconTask, site: int, repeats: str | int) -> int:
    """Queries a plane site is asked for: all its recorded trials or a fixed count (>= 1)."""
    if repeats == REPEATS_ALL:
        return int(len(task.trials[site]))
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or int(repeats) < 1:
        raise ValueError(f"repeats must be {REPEATS_ALL!r} or an integer >= 1, got {repeats!r}.")
    return int(repeats)


def plane_sites(task: ReconTask, axis: str, level: int, repeats: str | int = REPEATS_ALL) -> np.ndarray:
    """Every site of one level of ``axis`` (the plane spanned by all the other axes), each repeated.

    Args:
        task: The task.
        axis: The sparse axis.
        level: Level index into the sorted distinct values of ``axis``.
        repeats: ``"all"`` (every recorded trial of the site) or an integer count; a site is listed that many times in
            a row, so under ``requery`` each listing is the site's next unused trial.

    Returns:
        Task site indices, plane sites in ascending order of the other axes, repeated in place, shape [n].

    Raises:
        ValueError: On an unknown axis, an out-of-range level or a bad ``repeats``.
    """
    j, u = _axis_levels(task, axis)
    if not 0 <= int(level) < u.size:
        raise ValueError(f"{task.task_id}: level {level} out of range for {u.size} {axis} levels.")
    X = np.asarray(task.X_sites, dtype=np.float64)                    # [S, D]
    members = np.flatnonzero(X[:, j] == u[int(level)])                # [m]
    other = [c for c in range(X.shape[1]) if c != j]
    if other:
        members = members[np.lexsort(tuple(X[members, c] for c in reversed(other)))]
    return np.asarray([s for s in members for _ in range(_n_repeats(task, int(s), repeats))], dtype=int)


def extremes_levels(n_levels: int, k: int, first_end: str = "lowest") -> list[int]:
    """Alavi's extremes rule: the two ends first, then breadth-first bisection of the gaps.

    ``k = 1`` takes one end (``first_end``); ``k = 2`` both ends; ``k = 3`` adds the middle level
    (``(n - 1) // 2``); each further level bisects the widest remaining gap (ties: the lowest gap).

    Args:
        n_levels: Levels on the axis.
        k: Levels to choose, ``1 <= k <= n_levels``.
        first_end: ``"lowest"`` or ``"highest"``: the end ``k = 1`` takes (it is also listed first for larger ``k``).

    Returns:
        Level indices in selection order, shape [k], distinct.

    Raises:
        ValueError: On a bad ``k`` or ``first_end``.
    """
    if first_end not in EXTREME_ENDS:
        raise ValueError(f"first_end must be one of {EXTREME_ENDS}, got {first_end!r}.")
    if not 1 <= int(k) <= int(n_levels):
        raise ValueError(f"need 1 <= k <= n_levels, got k={k}, n_levels={n_levels}.")
    ends = [0, n_levels - 1] if first_end == "lowest" else [n_levels - 1, 0]
    chosen = list(dict.fromkeys(ends))[: int(k)]
    while len(chosen) < int(k):
        srt = sorted(chosen)
        gaps = [(b - a, a, b) for a, b in zip(srt[:-1], srt[1:]) if b - a >= 2]
        _, a, b = max(gaps, key=lambda g: (g[0], -g[1]))
        chosen.append((a + b) // 2)
    return chosen


def sparse_axis_sites(
    task: ReconTask,
    axis: str,
    probe: str,
    k: int,
    levels: Sequence[int] | None = None,
    first_end: str = "lowest",
    repeats: str | int = REPEATS_ALL,
) -> np.ndarray:
    """E4 response-blind context: the full plane of all other axes at ``k`` levels of the sparse ``axis``.

    Args:
        task: The task.
        axis: The sparse axis (in-house: ``frequency`` primary, ``train_duration`` provisional).
        probe: ``"fixed"`` (the declared ``levels``, e.g. the middle levels) or ``"extremes"``
            (:func:`extremes_levels`).
        k: Number of levels.
        levels: Level indices of ``probe="fixed"`` (length ``k``); must be ``None`` for ``"extremes"``.
        first_end: The end ``k = 1`` takes under ``probe="extremes"``.
        repeats: See :func:`plane_sites`.

    Returns:
        Task site indices in declared order (level by level), shape [n].

    Raises:
        ValueError: On an unknown probe, a ``levels`` list that does not match ``k`` / the rule, a repeated level.
    """
    if probe not in SPARSE_AXIS_PROBES:
        raise ValueError(f"probe must be one of {SPARSE_AXIS_PROBES}, got {probe!r}.")
    _, u = _axis_levels(task, axis)
    if probe == "fixed":
        if levels is None or len(levels) != int(k):
            raise ValueError(f"probe 'fixed' needs `levels` of length k={k}, got {levels!r}.")
        chosen = [int(i) for i in levels]
    else:
        if levels is not None:
            raise ValueError("probe 'extremes' takes no `levels` (it derives them from k and first_end).")
        chosen = extremes_levels(u.size, int(k), first_end)
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"{task.task_id}: repeated level in {chosen}.")
    return np.concatenate([plane_sites(task, axis, i, repeats) for i in chosen])


# ---------------------------------------------------------------------------
# Hand-designed and space-filling baselines (E1, E2)
# ---------------------------------------------------------------------------
def _level_values(task: ReconTask) -> list[np.ndarray]:
    """Sorted distinct values of every axis, in axis order (``[n_j]`` each)."""
    return [_axis_levels(task, a)[1] for a in task.axes]


def _check_levels(task: ReconTask, axis: str, levels: Sequence[int], n_levels: int, what: str) -> list[int]:
    """Validate level indices of one axis: non-empty, distinct, in range."""
    idx = [int(i) for i in levels]
    if not idx or len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) >= n_levels:
        raise ValueError(f"{task.task_id}: {what} {list(levels)} must be distinct indices into the {n_levels} "
                         f"{axis} levels.")
    return idx


def _control_levels(task: ReconTask, control: Mapping[str, int], values: Sequence[np.ndarray]) -> list[int]:
    """The control level index of every axis, in axis order; every axis must be named exactly once."""
    if set(control) != set(task.axes):
        raise ValueError(f"{task.task_id}: control must name every axis {task.axes}, got {sorted(control)}.")
    return [_check_levels(task, a, [control[a]], u.size, "control level")[0] for a, u in zip(task.axes, values)]


def _sites_at(task: ReconTask, level_rows: Sequence[Sequence[int]], values: Sequence[np.ndarray], repeats: int
              ) -> np.ndarray:
    """Sites at the listed level combinations, duplicates dropped (first kept), the whole list swept ``repeats`` times.

    Raises:
        ValueError: If a combination is not a site of the grid (a declared condition is never dropped silently), or a
            site has fewer recorded trials than ``repeats``.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or int(repeats) < 1:
        raise ValueError(f"repeats must be an integer >= 1, got {repeats!r}.")
    lookup = {tuple(row): i for i, row in enumerate(np.asarray(task.X_sites, dtype=np.float64))}
    sites: list[int] = []
    for row in dict.fromkeys(tuple(int(i) for i in r) for r in level_rows):
        coords = tuple(float(u[i]) for u, i in zip(values, row))
        if coords not in lookup:
            raise ValueError(f"{task.task_id}: the declared condition {coords} is not a site of the grid.")
        sites.append(lookup[coords])
    short = [s for s in sites if len(task.trials[s]) < int(repeats)]
    if short:
        raise ValueError(f"{task.task_id}: repeats={repeats} exceeds the recorded trials of site(s) {short[:5]}.")
    return np.tile(np.asarray(sites, dtype=int), int(repeats))        # [n_sites * repeats], one sweep after the other


def one_factor_sites(task: ReconTask, control: Mapping[str, int], repeats: int) -> np.ndarray:
    """One factor at a time: every level of each axis with the other axes at their control level.

    On a grid of D axes with n_j levels: ``sum(n_j) - (D - 1)`` sites (7 x 7 x 7: 19), D lines crossing at the control
    site, which is queried once per sweep.

    Args:
        task: The task.
        control: Control level per axis, ``{axis: index into its sorted levels}``; declared, never read from responses.
        repeats: Sweeps of the whole site list (each sweep takes every site's next recorded trial).

    Returns:
        Task site indices: axis by axis, levels ascending, shape [n].

    Raises:
        ValueError: On a bad control, a condition missing from the grid, or too many repeats.
    """
    values = _level_values(task)
    ctrl = _control_levels(task, control, values)
    rows = [[*ctrl[:j], i, *ctrl[j + 1:]] for j, u in enumerate(values) for i in range(u.size)]
    return _sites_at(task, rows, values, repeats)


def watson_pairwise_sites(task: ReconTask, control: Mapping[str, int], primary_levels: Sequence[int],
                          paired_levels: Sequence[int], repeats: int) -> np.ndarray:
    """Pairwise crossing after Watson, Sawan & Dancause 2016 (PLoS ONE 11:e0159441, Methods).

    One block per axis: that *primary* axis at ``primary_levels`` (theirs: five evenly spread levels) x every other
    axis in turn at ``paired_levels`` (theirs: low, mid, high), all remaining axes at their control level. With 3 axes:
    6 blocks x 5 x 3 = 90 conditions, fewer distinct sites because blocks share conditions. The level lists apply to
    every axis.

    Args:
        task: The task (at least two axes).
        control: Control level per axis (as :func:`one_factor_sites`).
        primary_levels: Level indices of the primary axis.
        paired_levels: Level indices of the paired axis.
        repeats: Sweeps of the whole site list.

    Returns:
        Task site indices in block order, duplicates dropped, shape [n].

    Raises:
        ValueError: On fewer than two axes, a bad level, a condition missing from the grid, or too many repeats.
    """
    values = _level_values(task)
    if len(values) < 2:
        raise ValueError(f"{task.task_id}: the pairwise design needs at least two axes.")
    ctrl = _control_levels(task, control, values)
    rows: list[list[int]] = []
    for a, b in itertools.permutations(range(len(values)), 2):
        prim = _check_levels(task, task.axes[a], primary_levels, values[a].size, "primary_levels")
        pair = _check_levels(task, task.axes[b], paired_levels, values[b].size, "paired_levels")
        for ib, ia in itertools.product(pair, prim):
            row = list(ctrl)
            row[a], row[b] = ia, ib
            rows.append(row)
    return _sites_at(task, rows, values, repeats)


def halton_sites(task: ReconTask, n: int, rng: np.random.Generator, scramble: bool) -> np.ndarray:
    """The first ``n`` sites of a Halton sequence, each point snapped to the nearest site not used yet.

    Distance is measured on **level ranks** (level ``i`` of ``m`` sits at ``(i + 0.5) / m``), so the sequence spreads over
    the grid's sites evenly although the levels are not evenly spaced in physical units. Ties go to the lowest site
    index. No site is used twice.

    Args:
        task: The task.
        n: Sites to choose, at most the grid size.
        rng: Generator of the scrambling (unused when ``scramble`` is False).
        scramble: Owen-scrambled sequence (one realisation per generator) or the plain deterministic one.

    Returns:
        Task site indices in sequence order, distinct, shape [n].

    Raises:
        ValueError: If ``n`` is not in ``1 .. S``.
    """
    if not 1 <= int(n) <= task.n_sites:
        raise ValueError(f"{task.task_id}: halton needs 1 <= n <= {task.n_sites} sites, got {n}.")
    X = np.asarray(task.X_sites, dtype=np.float64)                    # [S, D]
    values = _level_values(task)
    pos = np.column_stack([(np.searchsorted(u, X[:, j]) + 0.5) / u.size for j, u in enumerate(values)])   # [S, D]
    points = qmc.Halton(d=X.shape[1], scramble=bool(scramble), seed=rng).random(int(n))                  # [n, D]
    free = np.ones(task.n_sites, dtype=bool)                          # [S]
    chosen: list[int] = []
    for p in points:
        d2 = np.where(free, np.sum((pos - p) ** 2, axis=1), np.inf)   # [S]
        site = int(np.argmin(d2))                                     # first minimum: lowest site index
        free[site] = False
        chosen.append(site)
    return np.asarray(chosen, dtype=int)


#: Rules with a query order: ``name -> fn(task, n, rng, **rule_params) -> distinct site indices [n]``.
ORDERED_RULES: dict[str, Callable[..., np.ndarray]] = {"halton": halton_sites}
#: Keys of an ``ordered`` design's rule block.
ORDERED_RULE_KEYS: frozenset[str] = frozenset({"name", "scramble"})


def validate_ordered_rule(rule: Mapping[str, Any], where: str = "ordered rule") -> None:
    """Check an ``ordered`` rule block ``{name, scramble}``.

    Raises:
        ValueError: On a missing / unknown key, an unknown rule or a non-boolean ``scramble``.
    """
    if set(rule) != ORDERED_RULE_KEYS:
        raise ValueError(f"{where}: needs exactly the keys {sorted(ORDERED_RULE_KEYS)}, got {sorted(rule)}.")
    if rule["name"] not in ORDERED_RULES:
        raise ValueError(f"{where}: unknown ordered rule {rule['name']!r}; registered {sorted(ORDERED_RULES)}.")
    if not isinstance(rule["scramble"], bool):
        raise ValueError(f"{where}: scramble must be a boolean, got {rule['scramble']!r}.")


#: Keys of a ``level_greedy`` design's rule block (the design-chosen levels of E4).
LEVEL_GREEDY_KEYS: frozenset[str] = frozenset({"axis", "k", "seed_levels", "repeats"})


def validate_level_greedy_rule(rule: Mapping[str, Any], where: str = "level_greedy rule") -> None:
    """Check a ``level_greedy`` rule block ``{axis, k, seed_levels, repeats}``.

    Raises:
        ValueError: On a missing / unknown key, ``k < len(seed_levels)`` or an empty / repeated seed.
    """
    unknown, missing = set(rule) - LEVEL_GREEDY_KEYS, LEVEL_GREEDY_KEYS - set(rule)
    if unknown or missing:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}, missing {sorted(missing)}.")
    seed = list(rule["seed_levels"] or [])
    if not seed or len(set(seed)) != len(seed) or int(rule["k"]) < len(seed):
        raise ValueError(f"{where}: need a non-empty duplicate-free seed_levels with len <= k, got "
                         f"seed_levels={seed}, k={rule['k']}.")


#: Registered fixed-design rules: ``name -> fn(task, **rule_params) -> site indices``.
FIXED_RULES: dict[str, Callable[..., np.ndarray]] = {"structured": structured_sites,
                                                     "sparse_axis": sparse_axis_sites,
                                                     "one_factor": one_factor_sites,
                                                     "watson_pairwise": watson_pairwise_sites}


def fixed_rule_sites(task: ReconTask, rule: Mapping[str, Any]) -> np.ndarray:
    """Apply a fixed rule block ``{name: <rule>, **params}``.

    Args:
        task: The task.
        rule: The rule block from the config.

    Returns:
        Task site indices in declared order.

    Raises:
        KeyError: If the rule name is unknown.
    """
    params = dict(rule)
    name = params.pop("name")
    if name not in FIXED_RULES:
        raise KeyError(f"Unknown fixed rule {name!r}; registered: {sorted(FIXED_RULES)}.")
    return FIXED_RULES[name](task, **params)


# ---------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------
def run_active_design(
    task: ReconTask,
    split: TaskSplit,
    surrogate: Any | None,
    spec: AcquisitionSpec,
    params: AcqParams,
    *,
    budget: int,
    n_init: int,
    requery: bool,
    online_y: str,
    rng_init: np.random.Generator,
    rng_acq: np.random.Generator,
) -> QuerySequence:
    """Run one sequential (P2) design over the task's pool.

    Args:
        task: The task.
        split: Its held-out split; only ``split.pool`` is ever queried.
        surrogate: Design surrogate (adapter), or ``None`` for an acquisition that does not consult one.
        spec: Acquisition registry entry.
        params: Its parameters.
        budget: Total queries including ``n_init``.
        n_init: Uniform initial queries (without replacement).
        requery: Trial-serving rule.
        online_y: y scaler mode (:data:`~pfns4neurostim.data.preprocessing.RECON_Y_MODES`) of the design surrogate's fits.
        rng_init: Generator of the initial design (:func:`init_rng`).
        rng_acq: Generator of the acquisition and its tie-breaks.

    Returns:
        The query sequence.

    Raises:
        ValueError: If the budget does not fit the pool or ``n_init`` is out of range, or a surrogate is missing.
        NotImplementedError: If the acquisition needs a capability the surrogate lacks.
    """
    if surrogate is not None and getattr(surrogate, "raw_y", False):
        raise ValueError(f"{task.task_id}: a raw-y reconstructor (fits raw responses, ignores the y scaler) cannot "
                         "drive a design; use it as a reconstructor only.")
    pool = split.pool                                                 # [P]
    X_pool = unit_sites(task)[pool]                                   # [P, D]
    server = TrialServer(task, requery)
    if not 1 <= n_init < budget:
        raise ValueError(f"need 1 <= n_init < budget, got n_init={n_init}, budget={budget}.")
    if n_init > pool.size:
        raise ValueError(f"{task.task_id}: n_init {n_init} exceeds the pool ({pool.size} sites).")
    if budget > server.capacity(pool):
        raise ValueError(f"{task.task_id}: budget {budget} exceeds the {server.capacity(pool)} queries the pool can "
                         f"serve (requery={requery}); pool fractions stay < 100 %.")
    if spec.needs_surrogate and surrogate is None:
        raise ValueError(f"acquisition {spec.name!r} needs a design surrogate.")
    if spec.needs_joint and not getattr(surrogate, "supports_joint", False):
        raise NotImplementedError(f"acquisition {spec.name!r} needs a joint posterior.")
    if spec.needs_native_policy:
        raise NotImplementedError("native-policy acquisitions are not supported by the reconstruction designs.")

    seq = QuerySequence(kind="active", n_init=int(n_init))

    def observe(p: int) -> None:
        site = int(pool[p])
        value, trial = server.draw(site)
        seq.pool_indices.append(int(p))
        seq.site_indices.append(site)
        seq.trial_indices.append(trial)
        seq.values.append(value)

    for p in rng_init.choice(pool.size, size=n_init, replace=False):
        observe(int(p))

    scaler = make_recon_y_scaler(online_y)
    n_steps = budget - n_init
    log = logging.getLogger(BED_LOGGER_NAME)
    log.info("design %s on %s: pool %d, n_init %d, budget %d, model %s", spec.name, task.task_id, pool.size, n_init,
             budget, type(surrogate).__name__ if surrogate is not None else "none")
    t_design = time.perf_counter()
    for step in range(n_steps):
        t0 = time.perf_counter()
        y_obs = np.asarray(seq.values, dtype=np.float64)              # [t]
        y_fit = y_obs
        if spec.needs_surrogate:
            y_fit = scaler.fit(y_obs).transform(y_obs) if scaler.active else y_obs
            surrogate.fit(X_pool[np.asarray(seq.pool_indices, dtype=int)], y_fit)
        available = np.array([server.available(int(s)) for s in pool])                    # [P] bool
        state = BOState(observed_indices=tuple(seq.pool_indices), observed_values=tuple(seq.values), step=step,
                        n_steps=n_steps, n_dims=X_pool.shape[1], fit_values=tuple(float(v) for v in y_fit))

        def masked(*args: Any) -> np.ndarray:
            values = np.asarray(spec.score_fn(*args), dtype=np.float64)                    # [P]
            return np.where(available, values, -np.inf)

        result = acquire(masked, surrogate, X_pool, state, rng_acq, params)
        observe(result.index)
        seq.acq_params.append(dict(result.params))
        seq.step_times_s.append(time.perf_counter() - t0)
    log.info("design %s on %s done: %d step(s) in %.1f s", spec.name, task.task_id, n_steps,
             time.perf_counter() - t_design)
    return seq


def _serve_sites(task: ReconTask, split: TaskSplit, sites: Sequence[int], requery: bool, seq: QuerySequence) -> None:
    """Query ``sites`` in order (each query = the site's next trial under the requery rule) and append them to ``seq``."""
    position = {int(s): i for i, s in enumerate(split.pool)}
    server = TrialServer(task, requery)
    for s in sites:
        value, trial = server.draw(int(s))
        seq.pool_indices.append(position[int(s)])
        seq.site_indices.append(int(s))
        seq.trial_indices.append(trial)
        seq.values.append(value)


def run_ordered_design(task: ReconTask, split: TaskSplit, rule: Mapping[str, Any], *, budget: int, n_init: int,
                       requery: bool, rng: np.random.Generator) -> QuerySequence:
    """Run one response-blind ordered design (:data:`ORDERED_RULES`): ``budget`` distinct sites, one query each.

    Args:
        task: The task.
        split: Its split; must hold no held-out site (the sites depend on the generator, so they cannot be protected).
        rule: ``{name, scramble}`` (:func:`validate_ordered_rule`).
        budget: Queries.
        n_init: First scored prefix, so the design is scored over the same query counts as an active one.
        requery: Trial-serving rule (no site repeats, so every query is a site's first trial).
        rng: Generator of the rule.

    Returns:
        The query sequence (``kind='ordered'``).

    Raises:
        ValueError: On a bad rule, a held-out set, or a budget outside ``n_init + 1 .. S``.
    """
    validate_ordered_rule(rule)
    if split.held_out.size:
        raise ValueError(f"{task.task_id}: ordered designs need held_out.fraction 0.")
    if not 1 <= n_init < budget:
        raise ValueError(f"need 1 <= n_init < budget, got n_init={n_init}, budget={budget}.")
    params = {k: v for k, v in rule.items() if k != "name"}
    sites = ORDERED_RULES[rule["name"]](task, int(budget), rng, **params)      # [budget]
    seq = QuerySequence(kind="ordered", n_init=int(n_init))
    _serve_sites(task, split, sites, requery, seq)
    return seq


def run_fixed_design(task: ReconTask, split: TaskSplit, rule: Mapping[str, Any], requery: bool) -> QuerySequence:
    """Run one fixed (P1) design: query the rule's sites in declared order.

    Args:
        task: The task.
        split: Its held-out split.
        rule: The rule block (:func:`fixed_rule_sites`).
        requery: Trial-serving rule (a site the rule lists several times returns its next trial each time).

    Returns:
        The query sequence (``kind='fixed'``, ``n_init=0``).

    Raises:
        ValueError: If a rule site is held out (the split must protect every configured rule's sites).
    """
    sites = fixed_rule_sites(task, rule)
    held = sorted(set(int(s) for s in sites) & set(split.held_out.tolist()))
    if held:
        raise ValueError(f"{task.task_id}: fixed rule {dict(rule)} uses held-out sites {held}; build the split with "
                         "this rule's sites protected.")
    seq = QuerySequence(kind="fixed", n_init=0)
    _serve_sites(task, split, sites, requery, seq)
    return seq


def run_level_greedy_design(
    task: ReconTask,
    split: TaskSplit,
    rule: Mapping[str, Any],
    surrogate: Any,
    requery: bool,
    online_y: str,
) -> QuerySequence:
    """E4 design-chosen levels: seed plane(s), then the level whose plane the design model is least sure about.

    The context grows plane by plane. After each plane the design model is refitted on every observation so far (the
    causal online y scaler of :func:`fit_prefix`), predicts the whole grid, and the not-yet-chosen level whose plane has
    the largest **summed predictive variance** (std^2 over the plane's sites, raw units) is added; ties go to the lowest
    level index. ``k = len(seed_levels)`` needs no model. The sequence is a plain list of queries (``kind='fixed'``:
    scored at its full size only); ``acq_params`` records, per chosen level, ``level`` and ``plane_variance``.

    Args:
        task: The task.
        split: Its split; must hold no held-out site (the chosen planes are not known in advance, so they cannot be
            protected from a held-out draw).
        rule: ``{axis, k, seed_levels, repeats}`` (:func:`validate_level_greedy_rule`).
        surrogate: Design model (adapter), fitted in place; a raw-y model cannot design.
        requery: Trial-serving rule (``True`` is needed for ``repeats > 1``).
        online_y: y scaler mode of the design model's fits.

    Returns:
        The query sequence.

    Raises:
        ValueError: On a bad rule, ``k`` above the number of levels, a held-out set, or a raw-y design model.
    """
    validate_level_greedy_rule(rule)
    if split.held_out.size:
        raise ValueError(f"{task.task_id}: level_greedy designs need held_out.fraction 0.")
    if getattr(surrogate, "raw_y", False):
        raise ValueError("a raw-y reconstructor cannot drive a design.")
    axis, k, repeats = str(rule["axis"]), int(rule["k"]), rule["repeats"]
    j, u = _axis_levels(task, axis)
    if k > u.size:
        raise ValueError(f"{task.task_id}: k={k} exceeds the {u.size} {axis} levels.")
    position = {int(s): i for i, s in enumerate(split.pool)}
    X_unit = unit_sites(task)                                         # [S, D]
    X_axis = np.asarray(task.X_sites, dtype=np.float64)[:, j]         # [S]
    server = TrialServer(task, requery)
    seq = QuerySequence(kind="fixed", n_init=0)
    chosen: list[int] = []

    def add_plane(level: int, score: float) -> None:
        for s in plane_sites(task, axis, level, repeats):
            value, trial = server.draw(int(s))
            seq.pool_indices.append(position[int(s)])
            seq.site_indices.append(int(s))
            seq.trial_indices.append(trial)
            seq.values.append(value)
        seq.acq_params.append({"level": float(level), "plane_variance": float(score)})
        chosen.append(level)

    for level in rule["seed_levels"]:
        add_plane(int(level), float("nan"))
    while len(chosen) < k:
        t0 = time.perf_counter()
        scaler = fit_prefix(task, seq, len(seq), surrogate, online_y)
        _, std = predict_raw(task, surrogate, scaler, X_unit, len(seq))              # [S]
        score = np.array([float(np.sum(std[X_axis == u[i]] ** 2)) if i not in chosen else -np.inf
                          for i in range(u.size)])                                   # [n_levels]
        best = int(np.argmax(score))                                                 # first max: lowest level index
        add_plane(best, float(score[best]))
        seq.step_times_s.append(time.perf_counter() - t0)
    return seq


# ---------------------------------------------------------------------------
# Readouts and reconstruction
# ---------------------------------------------------------------------------
def _rmse_norm(y: np.ndarray, mean: np.ndarray, std: np.ndarray, scale: float, min_sites: int) -> float:
    """RMSE over the sites divided by the task's target range; NaN on an empty set."""
    if y.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((mean - y) ** 2)) / scale)


def _r2(y: np.ndarray, mean: np.ndarray, std: np.ndarray, scale: float, min_sites: int) -> float:
    """R^2 over the sites; NaN below two sites or on a constant truth."""
    if y.size < 2:
        return float("nan")
    return r2_score(y, mean)


def _sigma_spearman(y: np.ndarray, mean: np.ndarray, std: np.ndarray, scale: float, min_sites: int) -> float:
    """Spearman of predictive SD vs |error|; NaN below ``min_sites`` or when either is constant."""
    err = np.abs(mean - y)                                            # [M]
    if y.size < max(int(min_sites), 2) or np.ptp(std) == 0.0 or np.ptp(err) == 0.0:
        return float("nan")
    return float(stats.spearmanr(std, err).statistic)


#: Readout menu: ``name -> fn(y_true [M], mean [M], std [M], target_range, min_sites) -> float``.
READOUTS: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray, float, int], float]] = {
    "rmse_norm": _rmse_norm,
    "r2": _r2,
    "sigma_spearman": _sigma_spearman,
}


#: Prefix of the per-prefix fit-diagnostic columns ``reconstruct`` copies from a surrogate's ``fit_diagnostics()``.
DIAGNOSTIC_PREFIX: str = "diag_"


#: The y mode of a raw-y reconstructor's fits (``data.preprocessing.RECON_Y_MODES``): the identity.
RAW_Y_MODE: str = "none"


def fit_prefix(task: ReconTask, seq: QuerySequence, t: int, surrogate: Any, online_y: str
               ) -> OnlineYScaler | LogYScaler:
    """Fit a reconstructor on the first ``t`` queries of a sequence (the causal refit of :func:`reconstruct`).

    X is the task's MinMax (:func:`unit_sites`); y is transformed by an :class:`OnlineYScaler` refitted on those ``t``
    values only. The surrogate is fitted in place (its ``fit_diagnostics()`` then describe this fit).

    Args:
        task: The task.
        seq: The design's query sequence.
        t: Prefix length, ``1 <= t <= len(seq)``.
        surrogate: Reconstructor exposing ``fit``.
        online_y: y scaler mode (:data:`~pfns4neurostim.data.preprocessing.RECON_Y_MODES`).

    Returns:
        The fitted scaler (pass it to :func:`predict_raw`).

    Raises:
        ValueError: If ``t`` is out of range.
    """
    if not 1 <= int(t) <= len(seq):
        raise ValueError(f"{task.task_id}: prefix length {t} outside [1, {len(seq)}].")
    sites = np.asarray(seq.site_indices[: int(t)], dtype=int)         # [t]
    y = np.asarray(seq.values[: int(t)], dtype=np.float64)            # [t]
    # A raw-y reconstructor (the hbMEP Gamma comparators) fits the raw responses: no scaler (its version says so).
    scaler = make_recon_y_scaler(RAW_Y_MODE if getattr(surrogate, "raw_y", False) else online_y)
    y_fit = scaler.fit(y).transform(y) if scaler.active else y        # [t]
    surrogate.fit(unit_sites(task)[sites], y_fit)
    return scaler


def predict_raw(task: ReconTask, surrogate: Any, scaler: OnlineYScaler | LogYScaler, X_eval: np.ndarray, t: int
                ) -> tuple[np.ndarray, np.ndarray]:
    """Predictive marginals of a fitted reconstructor, mapped back to raw units.

    Args:
        task: The task (for the error message).
        surrogate: Reconstructor fitted by :func:`fit_prefix`.
        scaler: The scaler :func:`fit_prefix` returned.
        X_eval: Coordinates in the task's unit space (:func:`unit_sites` / :func:`to_unit`), shape [N, D].
        t: Prefix length of the fit (for the error message).

    Returns:
        ``(mean, std)`` in raw units, each shape [N].

    Raises:
        RuntimeError: On a non-finite prediction.
    """
    mean, std = marginals(surrogate, np.asarray(X_eval, dtype=np.float64))     # [N], [N]
    if scaler.active:
        mean, std = scaler.inverse_marginals(mean, std)          # log modes: log-normal back-mapping
    mean, std = np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise RuntimeError(f"{task.task_id}: non-finite reconstruction at n_queries={t}.")
    return mean, std


def predict_prefix(task: ReconTask, seq: QuerySequence, t: int, surrogate: Any, online_y: str, X_eval: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Refit on the first ``t`` queries and predict ``X_eval`` in raw units: the one path every score and figure uses.

    Args:
        task: The task.
        seq: The design's query sequence.
        t: Prefix length.
        surrogate: Reconstructor exposing ``fit`` and ``predict_marginals``.
        online_y: y scaler mode (:data:`~pfns4neurostim.data.preprocessing.RECON_Y_MODES`).
        X_eval: Coordinates in the task's unit space, shape [N, D].

    Returns:
        ``(mean, std)`` in raw units, each shape [N].
    """
    scaler = fit_prefix(task, seq, t, surrogate, online_y)
    return predict_raw(task, surrogate, scaler, X_eval, t)


def reconstruct(
    task: ReconTask,
    split: TaskSplit,
    seq: QuerySequence,
    surrogate: Any,
    *,
    online_y: str,
    readouts: Sequence[str],
    min_sites: int,
) -> list[dict[str, Any]]:
    """Refit a reconstructor on every scored prefix of a design's sequence and score it.

    The surrogate is refitted from scratch on the first t observations (scaler refitted on those t values only) at
    every prefix in :meth:`QuerySequence.eval_steps`, so the prediction at t is a function of the first t queries alone.

    Args:
        task: The task.
        split: Its held-out split.
        seq: The design's query sequence.
        surrogate: Reconstructor (adapter or baseline) exposing ``fit`` and ``predict_marginals``.
        online_y: y scaler mode (:data:`~pfns4neurostim.data.preprocessing.RECON_Y_MODES`).
        readouts: Names in :data:`READOUTS`.
        min_sites: Minimum sites of ``sigma_spearman``.

    Returns:
        One dict per prefix: ``n_queries``, ``n_unqueried``, ``fit_time_s``, ``<readout>_<set>`` for every readout
        and every set of :data:`SITE_SETS`, and ``diag_<key>`` for every key of the surrogate's ``fit_diagnostics()``
        when it has one (e.g. ``diag_boltzmann_fallback``).

    Raises:
        KeyError: On an unknown readout.
        ValueError: If the task's targets are constant (no range to normalise by).
        RuntimeError: On a non-finite prediction.
    """
    unknown = [r for r in readouts if r not in READOUTS]
    if unknown:
        raise KeyError(f"Unknown readout(s) {unknown}; registered: {sorted(READOUTS)}.")
    targets = task.targets()                                          # [S]
    scale = float(np.ptp(targets))
    if scale <= 0.0:
        raise ValueError(f"{task.task_id}: constant targets, no range to normalise the error by.")
    X_unit = unit_sites(task)                                         # [S, D]
    sites = np.asarray(seq.site_indices, dtype=int)                   # [T]
    rows: list[dict[str, Any]] = []
    for t in seq.eval_steps():
        t0 = time.perf_counter()
        eval_sites, parts = eval_batch(split, sites[:t])               # [S]
        mean, std = predict_prefix(task, seq, t, surrogate, online_y, X_unit[eval_sites])   # [S], [S]
        n_unq = parts["unqueried"].stop - parts["unqueried"].start
        row: dict[str, Any] = {"n_queries": int(t), "n_unqueried": int(n_unq)}
        for set_name, sl in parts.items():
            y_true = targets[eval_sites[sl]]
            for name in readouts:
                row[f"{name}_{set_name}"] = READOUTS[name](y_true, mean[sl], std[sl], scale, int(min_sites))
        row["fit_time_s"] = time.perf_counter() - t0
        diagnostics = getattr(surrogate, "fit_diagnostics", None)
        if callable(diagnostics):                                     # e.g. the Boltzmann fallback flag, GP hyperparameters
            row.update({f"{DIAGNOSTIC_PREFIX}{k}": float(v) for k, v in diagnostics().items()})
        rows.append(row)
    return rows


def normalised_auc(steps: Sequence[float], errors: Sequence[float]) -> float:
    """Primary endpoint: area under an error-vs-queries curve divided by its span (trapezoid rule).

    A constant curve at c gives c; a single point gives its value.

    Args:
        steps: Query counts, strictly increasing, shape [n].
        errors: Error at each count, finite, shape [n].

    Returns:
        The span-normalised area.

    Raises:
        ValueError: On empty input, mismatched lengths, non-increasing steps or a non-finite error.
    """
    s = np.asarray(steps, dtype=np.float64)                           # [n]
    e = np.asarray(errors, dtype=np.float64)                          # [n]
    if s.size == 0 or s.shape != e.shape:
        raise ValueError(f"normalised_auc: need equal non-empty steps / errors, got {s.shape} and {e.shape}.")
    if not np.isfinite(e).all():
        raise ValueError(f"normalised_auc: {int((~np.isfinite(e)).sum())} non-finite error(s).")
    if s.size == 1:
        return float(e[0])
    if np.any(np.diff(s) <= 0):
        raise ValueError("normalised_auc: steps must be strictly increasing.")
    area = float(np.sum(0.5 * (e[1:] + e[:-1]) * np.diff(s)))
    return area / float(s[-1] - s[0])
