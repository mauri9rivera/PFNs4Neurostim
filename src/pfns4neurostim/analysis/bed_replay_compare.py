"""Paired comparison of two reconstructors on one design of a BED reconstruction run (the Step 8 go / no-go read-out).

*TabPFN-2.5-RC against TabPFN-2.5 on real recruitment curves* asks, per dataset and query count, whether the finetuned
reconstructor is better than the untouched one on the very same queries (a model-free design such as ``random`` is a
shared sequence). :func:`paired_median_difference` reduces each task to one value per query count (the mean over its
repetitions, so a task with more repetitions cannot dominate), pairs the two models on the task, and reports the median
paired difference with a percentile-bootstrap CI over tasks.

Pure functions (tables in, tidy ``DataFrame`` out).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..evaluation.robustness import bootstrap_ci
from ..seeding import rng_for

__all__ = ["paired_median_difference"]


def paired_median_difference(steps: pd.DataFrame, *, design: str, model: str, other: str, readout: str,
                             query_counts: Sequence[int], n_boot: int, level: float, seed: int) -> pd.DataFrame:
    """Median over tasks of ``model - other`` at each query count, with a bootstrap CI over tasks.

    Args:
        steps: ``tables/steps.csv`` rows (``task_id, rep, design, reconstructor, n_queries`` and ``readout``).
        design: The design both models were reconstructed from (the ``design`` column, e.g. ``random``).
        model: The reconstructor whose score is on the left of the difference.
        other: The reconstructor subtracted.
        readout: Per-step score column.
        query_counts: Query counts to read (each must be a scored step of both models).
        n_boot: Bootstrap resamples.
        level: Confidence level of the percentile interval.
        seed: Base seed of the bootstrap streams (one stream per query count).

    Returns:
        One row per query count: ``n_queries, median, ci_lo, ci_hi, n_tasks`` (``median`` is the median of the paired
        per-task differences; tasks need both models at that count).

    Raises:
        ValueError: If a model has no rows on ``design``, a query count is not scored for both, a score is not finite,
            or fewer than two tasks are shared at a query count.
    """
    part = steps[(steps["design"] == design) & steps["reconstructor"].isin([model, other])]
    for name in (model, other):
        if not (part["reconstructor"] == name).any():
            raise ValueError(f"no {name} rows on design {design!r}.")
    if not np.isfinite(part[readout].to_numpy(dtype=float)).all():
        raise ValueError(f"non-finite {readout} on design {design!r}.")
    per_task = part.groupby(["task_id", "reconstructor", "n_queries"], as_index=False)[readout].mean()
    out: list[dict[str, float]] = []
    for n in query_counts:
        here = per_task[per_task["n_queries"] == int(n)]
        wide = here.pivot(index="task_id", columns="reconstructor", values=readout)
        if not {model, other} <= set(wide.columns):
            raise ValueError(f"query count {n} is not scored for both {model} and {other} on design {design!r}.")
        diff = (wide[model] - wide[other]).dropna().to_numpy(dtype=float)                # [n_tasks]
        if diff.size < 2:
            raise ValueError(f"fewer than two tasks are shared by {model} and {other} at {n} queries.")
        lo, hi = bootstrap_ci(diff, n_boot=n_boot, level=level, statistic="median",
                              rng=rng_for("bed_replay_compare", design, model, other, readout, int(n), base_seed=seed))
        out.append({"n_queries": int(n), "median": float(np.median(diff)), "ci_lo": lo, "ci_hi": hi,
                    "n_tasks": int(diff.size)})
    return pd.DataFrame(out)
