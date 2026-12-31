"""hbMEP human TMS curves as reconstruction tasks (Hyp D, task_plan Step 17k).

One :class:`~pfns4neurostim.data.bed_tasks.ReconTask` per **participant x muscle**: one recruitment curve over
``intensity`` (% MSO). A site is an intensity the person received, 0 % MSO included, with its pulses in delivery order. Ground
truth is the mean of the recorded pulses of a site; no fitted curve enters it.
"""
from __future__ import annotations

import numpy as np

from .bed_tasks import RESPONSE_LABEL_KEY, ReconTask
from .external import registry
from .external.schema import BedTrials

__all__ = ["DATASET", "AXIS", "build_hbmep_tms_tasks", "build_hbmep_tms_from_screening"]

DATASET: str = "hbmep_tms"
AXIS: str = "intensity"


def build_hbmep_tms_tasks(bed_trials: BedTrials) -> list[ReconTask]:
    """Turn the human TMS table into one reconstruction task per participant x muscle.

    Args:
        bed_trials: Table from the ``hbmep_tms`` loader.

    Returns:
        Tasks sorted by ``task_id`` = ``hbmep_tms/<condition>/<participant>/<muscle>``. ``X_sites`` is [S, 1] in % MSO,
        ascending; ``trials[i]`` holds the responses (mV) at site i in delivery order.

    Raises:
        ValueError: If the table has another axis, or a task has fewer than two sites or an incomplete delivery order.
    """
    if tuple(bed_trials.axis_names) != (AXIS,):
        raise ValueError(f"hbMEP TMS tasks need the single axis {AXIS!r}; the table has {bed_trials.axis_names}.")
    labels = {AXIS: bed_trials.axis(AXIS).label, RESPONSE_LABEL_KEY: bed_trials.response_label}
    tasks: list[ReconTask] = []
    for (condition, subject, channel), g in bed_trials.trials.groupby(["condition", "subject", "channel"], sort=True):
        tid = "/".join([DATASET, str(condition), str(subject), str(channel)])
        order = g["order"].to_numpy(dtype=np.float64)                              # [P]
        if not np.isfinite(order).all() or np.unique(order).size != order.size:
            raise ValueError(f"{tid}: missing or repeated delivery order.")
        g = g.iloc[np.argsort(order, kind="stable")]
        intensity = np.round(g[AXIS].to_numpy(dtype=np.float64), 9)                # [P] % MSO
        response = g["response"].to_numpy(dtype=np.float64)                        # [P] mV
        levels = np.unique(intensity)                                              # [S] ascending
        if levels.size < 2:
            raise ValueError(f"{tid}: {levels.size} intensity level(s); need >= 2.")
        meta = {"subject": str(subject), "condition": str(condition), "channel": str(channel),
                "n_pulses": str(int(response.size)), "n_levels": str(int(levels.size)), "cohort": str(bed_trials.cohort)}
        tasks.append(ReconTask(task_id=tid, dataset=DATASET, axes=(AXIS,), X_sites=levels[:, None],      # [S, 1]
                               trials=tuple(response[intensity == v].copy() for v in levels), meta=meta, labels=labels))
    if not tasks:
        raise ValueError("no hbMEP TMS task built: the table is empty.")
    return sorted(tasks, key=lambda t: t.task_id)


def build_hbmep_tms_from_screening(data_root: str, screening_config: str) -> list[ReconTask]:
    """Load the human TMS file through its screening config and build the tasks (``TASK_BUILDERS`` entry).

    Args:
        data_root: Data root (holds ``external/hbmep_human/``).
        screening_config: Path of ``bed_screening_hbmep_tms.yaml``; its loader block selects muscles and participants.

    Returns:
        The tasks of :func:`build_hbmep_tms_tasks`.

    Raises:
        ValueError: If the screening config's loader is not ``hbmep_tms``.
    """
    from ..experiments.bed_screening import load_bed_screening_config  # noqa: PLC0415 - avoids an import cycle

    scfg = load_bed_screening_config(screening_config)
    if scfg.loader != DATASET:
        raise ValueError(f"{screening_config}: loader {scfg.loader!r}, expected {DATASET!r}.")
    return build_hbmep_tms_tasks(registry.load(scfg.loader, data_root=data_root, **scfg.loader_args))
