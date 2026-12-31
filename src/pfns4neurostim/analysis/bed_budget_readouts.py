"""E1 readouts of a reconstructed map at declared query counts (Hyp D; memo
``bed-watson-like-questions-and-experiments.md`` §5 E1): R^2, R^2 by region, and the Hyp A regrets.

All three come from **one** predicted map per (design sequence, reconstructor, query count): the reconstructor refitted
on the first t queries.

* **Region R^2** (:func:`region_r2`): ``1 - MSE_region / Var_all``, with the whole map's variance as denominator (an R^2
  inside a narrow region is unstable). Regions are cut by the ground truth (:func:`region_sites`): the top fraction of the
  sites (where an optimiser looks) and the bottom fraction. Because the same noisy truth both picks and scores a region,
  even a perfect map scores below 1 there, so each region is read next to its split-half reference.
* **Regret** (:func:`~pfns4neurostim.evaluation.metrics.regret_metrics`, in units of the truth's range):
  *recommended* = the truth's maximum minus the truth at the site with the highest predicted mean over the whole grid.
  The online y scalers are increasing, so the recommended site is the same in scaled and raw units. *Best queried* and
  *cumulative* read the truth at the queried sites. With a split-half task the truth is the held-back half B: the trials
  that chose a site (half A) never score it. Two limits remain: the truth's maximum is itself a noisy maximum, which adds
  the same constant to every design of a task; and *best queried* takes its best site by half B, so it is a
  "was the optimum visited" readout, not a choice an experimenter could make. *Cumulative* is comparable only between
  designs read at the same t.
* **Split-half reference** (:func:`split_half_reference`): the half-A site means used as the predicted map, scored in the
  same way: what a design that queried every half-A trial and copied it would get.

Pure functions (arrays and tasks in, plain values or tidy ``DataFrame`` out).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..data.bed_tasks import ReconTask
from ..evaluation.metrics import regret_metrics

__all__ = ["REGIONS", "SCORES", "REGRETS", "region_sites", "region_r2", "regrets", "map_scores", "coverage",
           "split_half_reference", "read_steps", "summarise"]

REGIONS: tuple[str, ...] = ("top", "bottom")
REGRETS: tuple[str, ...] = ("recommended_regret", "best_queried_regret", "cumulative_regret")
#: Score columns of the readout table.
SCORES: tuple[str, ...] = ("r2_all", *(f"r2_{r}" for r in REGIONS), *REGRETS)


def region_sites(targets: np.ndarray, top_fraction: float, bottom_fraction: float) -> dict[str, np.ndarray]:
    """Sites of the two regions, cut by the ground truth.

    Each region holds ``floor(fraction * S + 0.5)`` sites (rounded half up); tied sites enter by lowest index.

    Args:
        targets: Ground truth per site, shape [S].
        top_fraction: Share of the sites with the highest truth, in (0, 1).
        bottom_fraction: Share of the sites with the lowest truth, in (0, 1).

    Returns:
        ``{"top": sites, "bottom": sites}``, each sorted.

    Raises:
        ValueError: If a fraction is out of range, a region is empty, or the regions overlap.
    """
    y = np.asarray(targets, dtype=np.float64)                         # [S]
    if not (0.0 < top_fraction < 1.0 and 0.0 < bottom_fraction < 1.0):
        raise ValueError(f"region fractions must lie in (0, 1), got {top_fraction}, {bottom_fraction}.")
    n_top, n_bottom = (int(math.floor(f * y.size + 0.5)) for f in (top_fraction, bottom_fraction))
    if min(n_top, n_bottom) < 1 or n_top + n_bottom > y.size:
        raise ValueError(f"regions of {n_top} and {n_bottom} of {y.size} sites are empty or overlap.")
    return {"top": np.sort(np.argsort(-y, kind="stable")[:n_top]),
            "bottom": np.sort(np.argsort(y, kind="stable")[:n_bottom])}


def region_r2(targets: np.ndarray, mean: np.ndarray, sites: np.ndarray) -> float:
    """``1 - MSE over the region / variance of the whole map`` (the plain R^2 when ``sites`` is every site).

    Args:
        targets: Ground truth, shape [S].
        mean: Predicted map, shape [S].
        sites: Region's site indices, shape [M].

    Returns:
        The score (at most 1, unbounded below).

    Raises:
        ValueError: On a constant truth or an empty region.
        RuntimeError: On a non-finite prediction.
    """
    y, m = np.asarray(targets, dtype=np.float64), np.asarray(mean, dtype=np.float64)     # [S], [S]
    if not np.isfinite(m).all():
        raise RuntimeError("region_r2: non-finite predicted map.")
    var = float(np.var(y))
    if var <= 0.0 or len(sites) == 0:
        raise ValueError("region_r2 needs a non-constant truth and a non-empty region.")
    return 1.0 - float(np.mean((m[sites] - y[sites]) ** 2)) / var


def regrets(targets: np.ndarray, queried: Sequence[int], mean: np.ndarray) -> dict[str, float]:
    """The three range-normalised regrets of a query sequence and its predicted map (module docstring).

    When several sites share the highest predicted mean (a constant map recommends nothing), the recommended regret is
    its average over them: the expected regret of a random pick.

    Args:
        targets: Ground truth, shape [S].
        queried: Queried sites in order (repeats allowed), shape [t].
        mean: Predicted map, shape [S].

    Returns:
        The :data:`REGRETS`, and ``n_recommended`` (sites tied for the recommendation).
    """
    m = np.asarray(mean, dtype=np.float64)                            # [S]
    if not np.isfinite(m).all():
        raise RuntimeError("regrets: non-finite predicted map.")
    tied = np.flatnonzero(m == m.max())
    each = [regret_metrics(targets, list(queried), int(i)) for i in tied]
    return {**each[0], "recommended_regret": float(np.mean([e["recommended_regret"] for e in each])),
            "n_recommended": float(tied.size)}


def map_scores(targets: np.ndarray, queried: Sequence[int], mean: np.ndarray, top_fraction: float,
               bottom_fraction: float) -> dict[str, float]:
    """Every :data:`SCORES` readout of one predicted map (plus ``n_recommended``)."""
    regions = region_sites(targets, top_fraction, bottom_fraction)
    return {"r2_all": region_r2(targets, mean, np.arange(len(targets))),
            **{f"r2_{name}": region_r2(targets, mean, sites) for name, sites in regions.items()},
            **regrets(targets, queried, mean)}


def coverage(task: ReconTask, queried: Sequence[int]) -> dict[str, int]:
    """How the queries are spread: distinct sites, and sites whose every queryable trial was used.

    An exhausted site leaves the candidate set, so an optimisation design that exhausts its favourite sites is pushed
    elsewhere, which a live experiment would not do.
    """
    sites, counts = np.unique(np.asarray(queried, dtype=int), return_counts=True)
    return {"n_unique_sites": int(sites.size), "n_exhausted_sites": int(np.sum(counts >= task.n_trials()[sites]))}


def split_half_reference(task: ReconTask, top_fraction: float, bottom_fraction: float) -> dict[str, float]:
    """Scores of the queryable half's own site means as the predicted map (no model).

    Returns:
        ``r2_all``, ``r2_top``, ``r2_bottom`` and ``recommended_regret``; all NaN for a task without held-back truth
        (its site means would be the truth itself).
    """
    keys = ("r2_all", *(f"r2_{r}" for r in REGIONS), "recommended_regret")
    if task.truth is None:
        return {k: float("nan") for k in keys}
    means = np.array([float(np.mean(t)) for t in task.trials])        # [S]
    scores = map_scores(task.targets(), range(task.n_sites), means, top_fraction, bottom_fraction)
    return {k: scores[k] for k in keys}


def read_steps(kind: str, n_total: int, budgets: Sequence[int], matched: Sequence[int]) -> list[int]:
    """Query counts at which one design is read.

    Args:
        kind: Design kind; a ``fixed`` / ``level_greedy`` design has no query order and is read at its own size only.
        n_total: Its number of queries.
        budgets: Declared query counts.
        matched: Sizes of the run's fixed designs, so a sequential design is also read at the same cost.

    Returns:
        Increasing query counts, none beyond ``n_total``.
    """
    if kind not in ("active", "ordered"):
        return [int(n_total)]
    return sorted({int(t) for t in (*budgets, *matched) if int(t) <= int(n_total)})


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Per (reconstructor, design, query count): mean over reps within each task, then median, min and max over tasks.

    Args:
        table: Readout rows (one per cell and query count) with :data:`SCORES`.

    Returns:
        One row per (reconstructor, design_label, n_queries) with ``n_tasks``, ``n_cells`` and ``<score>`` (median),
        ``<score>_min``, ``<score>_max``.
    """
    keys = ["reconstructor", "design_label", "design", "design_type", "design_kind", "is_cross", "n_queries"]
    per_task = table.groupby([*keys, "task_id"], sort=False)[list(SCORES)].mean().reset_index()
    g = per_task.groupby(keys, sort=False)
    out = g[list(SCORES)].median()
    for name, stat in (("min", g[list(SCORES)].min()), ("max", g[list(SCORES)].max())):
        out = out.join(stat.add_suffix(f"_{name}"))
    out.insert(0, "n_tasks", g.size())
    out.insert(1, "n_cells", table.groupby(keys, sort=False).size())
    return out.reset_index()
