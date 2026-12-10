"""SPARC 9 reconstruction tasks: one :class:`~.bed_tasks.ReconTask` per subject x measure x site x frequency.

The builder reads the trial table through the **screening loader and its config** (``bed_screening_sparc9_*.yaml``),
so the field names, group pattern and site names are declared once, in the screening config, and never repeated here.

Task unit (``output/bed/bed-screening/sparc9/README.md``, "BED formalization"): one subject record, one measure (EMG,
CNAP Ab / Ag / Ad / B / C), one stimulation site (the condition), one frequency. The task axes are
``(current, pulse_width)``; frequency is constant within a session (between-subject), so it is dropped from the axes
and carried in ``meta`` and ``task_id``. Every task has 7 x 4 = 28 sites with one recorded trial each, which the
builder asserts (``expected_sites``), so the reconstruction config for SPARC 9 uses ``requery: false``.

Ground truth is the raw recorded value per site (:meth:`ReconTask.targets`; user, 2026-11-26).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .bed_tasks import RESPONSE_LABEL_KEY, ReconTask
from .external.schema import BedTrials

__all__ = ["DATASET", "tasks_from_trials", "build_sparc9_tasks"]

#: Dataset key of every SPARC 9 task (also the run-directory component).
DATASET: str = "sparc9"


def _format_level(value: float) -> str:
    """Path-safe string of an axis level (``10.0`` -> ``10``)."""
    return f"{float(value):g}"


def tasks_from_trials(
    bt: BedTrials,
    task_axes: Sequence[str],
    expected_sites: int | None,
    channels: Sequence[str] | None = None,
) -> list[ReconTask]:
    """Split a SPARC 9 trial table into reconstruction tasks.

    Every axis of ``bt`` that is not in ``task_axes`` must be constant within a (subject, condition, channel) group;
    it then identifies the task (``meta`` and ``task_id``) instead of being a stimulation axis.

    Args:
        bt: The screening trial table (``source_id`` ``sparc9``).
        task_axes: Stimulation axes of a task, in ``X_sites`` column order (``[current, pulse_width]``).
        expected_sites: Sites each task must have (28 for SPARC 9); ``None`` skips the check.
        channels: Measures to keep (``bt`` channel names), or ``None`` for all.

    Returns:
        Tasks sorted by ``task_id``; sites sorted lexicographically by ``task_axes``; each site's trials ordered by
        delivery (``order``, then ``trial``).

    Raises:
        ValueError: On an unknown task axis or channel, a non-task axis that varies within a group, or a task whose
            site count differs from ``expected_sites``.
    """
    axes = list(task_axes)
    unknown = [a for a in axes if a not in bt.axis_names]
    if unknown:
        raise ValueError(f"task_axes {unknown} are not axes of {bt.source_id} ({bt.axis_names}).")
    split_axes = [a for a in bt.axis_names if a not in axes]
    df = bt.trials
    if channels is not None:
        missing = sorted(set(channels) - set(df["channel"].unique()))
        if missing:
            raise ValueError(f"channels {missing} not in {bt.source_id}; present: {sorted(df['channel'].unique())}.")
        df = df[df["channel"].isin(list(channels))]
    labels = {**{a: bt.axis(a).label for a in axes}, RESPONSE_LABEL_KEY: bt.response_label}
    tasks: list[ReconTask] = []
    for (subject, condition, channel), group in df.groupby(["subject", "condition", "channel"], sort=True):
        for a in split_axes:
            if group[a].nunique() != 1:
                raise ValueError(f"{subject}/{condition}/{channel}: axis {a!r} varies within the session "
                                 f"({sorted(group[a].unique())}); add it to task_axes.")
        fixed = {a: float(group[a].iloc[0]) for a in split_axes}
        ordered = group.sort_values([*axes, "order", "trial"], kind="mergesort", na_position="last")
        sites = ordered.groupby(axes, sort=True)
        X = np.array([list(np.atleast_1d(key)) for key, _ in sites], dtype=np.float64)        # [S, D]
        trials = tuple(np.asarray(g["response"].to_numpy(), dtype=np.float64) for _, g in sites)
        task_id = "/".join([DATASET, str(condition), str(subject), str(channel),
                            *(f"{_format_level(v)}{bt.axis(a).unit}" for a, v in fixed.items())])
        if expected_sites is not None and X.shape[0] != int(expected_sites):
            raise ValueError(f"{task_id}: {X.shape[0]} sites, expected {expected_sites}.")
        meta = {"subject": str(subject), "condition": str(condition), "channel": str(channel),
                "cohort": bt.cohort, **{a: _format_level(v) for a, v in fixed.items()}}
        tasks.append(ReconTask(task_id=task_id, dataset=DATASET, axes=tuple(axes), X_sites=X, trials=trials,
                               meta=meta, labels=labels))
    return sorted(tasks, key=lambda t: t.task_id)


def build_sparc9_tasks(
    data_root: str,
    screening_config: str,
    task_axes: Sequence[str],
    expected_sites: int | None,
    channels: Sequence[str] | None = None,
) -> list[ReconTask]:
    """Load SPARC 9 through its screening config and build the reconstruction tasks (``TASK_BUILDERS`` entry).

    Args:
        data_root: Data root (holds ``external/sparc9/raw/``).
        screening_config: Path of the screening config whose ``loader`` block selects the sessions
            (``configs/experiment/bed_screening_sparc9_cervical.yaml``).
        task_axes: Stimulation axes of a task.
        expected_sites: Sites per task (asserted), or ``None``.
        channels: Measures to keep, or ``None`` for all.

    Returns:
        The tasks (see :func:`tasks_from_trials`).

    Raises:
        ValueError: If the screening config's loader is not ``sparc9``.
    """
    from ..experiments.bed_screening import load_bed_screening_config  # noqa: PLC0415 - avoids an import cycle
    from .external import registry  # noqa: PLC0415 - h5py is loaded on demand

    scfg = load_bed_screening_config(screening_config)
    if scfg.loader != DATASET:
        raise ValueError(f"{screening_config}: loader {scfg.loader!r}, expected {DATASET!r}.")
    args: dict[str, Any] = scfg.loader_args
    bt = registry.load(scfg.loader, data_root=data_root, **args)
    return tasks_from_trials(bt, task_axes, expected_sites, channels)
