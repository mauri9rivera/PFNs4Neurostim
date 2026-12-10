"""NINDS TMS input-output curves as reconstruction tasks (Hyp D, task_plan Step 10).

One :class:`~pfns4neurostim.data.bed_tasks.ReconTask` per **subject x target muscle** (``output/bed/bed-screening/
ninds_tms/README.md``, "BED formalization"): one I/O curve over a single axis, ``intensity`` (% MSO). A site is one
intensity level that the person received, with every pulse recorded there, in delivery order (the table's ``order``
column, the frame index). Ground truth is the raw recorded values (user, 2026-11-26); the per-site target is their
mean (:meth:`ReconTask.targets`), and no fitted curve enters it.

Declared handling (all arguments, defaults in the experiment config):

* **Sham 0 % MSO** (3 ADM IOC files): ``drop_sham=True`` removes the levels in ``sham_levels`` before the task is
  built, so every IOC task has the 5-100 % grid; ``False`` keeps them as an ordinary site.
* **Grid per task.** Each task carries its own observed levels: 20 for NT05 / NT05A / NT05B / IOC, 17 (20-100 %) for
  NT4. Nothing is interpolated onto a common grid.
* **Single-pulse levels** (43 IOC cells) are kept: a site needs ``min_pulses_per_level`` pulses (default 1) and a
  level below it is dropped and counted in ``meta['dropped_levels']``. ``NT4_HV_07``'s 28 pulses at 35 % stay as they are.
* **Delivery order** is part of the contract: a missing ``order`` or a repeated ``order`` within a task raises.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

import numpy as np

from .bed_tasks import RESPONSE_LABEL_KEY, ReconTask
from .external import registry
from .external.schema import BedTrials

__all__ = ["DATASET", "AXIS", "build_ninds_tasks", "build_ninds_from_screening", "build_from_config", "ninds_task_id"]

DATASET: str = "ninds_tms"
AXIS: str = "intensity"
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def ninds_task_id(condition: str, subject: str, channel: str) -> str:
    """Path-safe task identifier ``ninds_tms/<condition>/<subject>/<channel>``.

    Args:
        condition: Study code (``NT05``, ``IOC``, ...).
        subject: Subject key (``<muscle group>_<file stem>``).
        channel: Target muscle.

    Returns:
        The identifier; characters outside ``[A-Za-z0-9._-]`` in a component become ``-``.
    """
    parts = [_UNSAFE.sub("-", str(p)).strip("-") for p in (condition, subject, channel)]
    return "/".join([DATASET, *parts])


def build_ninds_tasks(
    bed_trials: BedTrials,
    *,
    drop_sham: bool,
    sham_levels: Sequence[float] = (0.0,),
    min_pulses_per_level: int = 1,
    channels: Sequence[str] | None = None,
) -> list[ReconTask]:
    """Turn a NINDS TMS screening table into one reconstruction task per subject x target muscle.

    Args:
        bed_trials: Table from the ``ninds_tms`` loader (one axis, ``intensity``).
        drop_sham: Remove the ``sham_levels`` sites (True) or keep them as ordinary sites (False).
        sham_levels: Intensities (% MSO) that are sham pulses.
        min_pulses_per_level: Fewest recorded pulses for a level to be a site.
        channels: Channels to build tasks for; None = every channel in the table (the configs read the target only).

    Returns:
        Tasks sorted by ``task_id``. ``X_sites`` is [S, 1] in % MSO, ascending; ``trials[i]`` holds the responses at
        site i ordered by ``order``. ``meta`` carries ``subject``, ``condition``, ``channel``, ``muscle_group``,
        ``n_pulses``, ``n_levels``, ``dropped_levels``, ``sham``, ``cohort`` (strings; ``cohort`` enters the cell
        identity, so a loader change invalidates cached cells).

    Raises:
        ValueError: If the table's axes are not ``(intensity,)``, a subject sits in two conditions, a task has a
            missing or repeated ``order``, a requested channel is absent, ``min_pulses_per_level < 1``, or a task
            ends with fewer than two sites.
    """
    if tuple(bed_trials.axis_names) != (AXIS,):
        raise ValueError(f"NINDS tasks need the single axis {AXIS!r}; the table has {bed_trials.axis_names}.")
    if min_pulses_per_level < 1:
        raise ValueError(f"min_pulses_per_level must be >= 1, got {min_pulses_per_level}.")
    df = bed_trials.trials
    if channels is not None:
        missing = sorted(set(channels) - set(df["channel"].unique()))
        if missing:
            raise ValueError(f"channels {missing} are not in the table (it has {sorted(df['channel'].unique())}).")
        df = df[df["channel"].isin(list(channels))]
    cond_per_subject = df.groupby("subject")["condition"].nunique()
    if (cond_per_subject > 1).any():
        raise ValueError(f"subjects in more than one condition: {cond_per_subject[cond_per_subject > 1].index.tolist()}.")
    sham = np.round(np.asarray(sham_levels, dtype=np.float64), 9)                  # [K]
    labels = {AXIS: bed_trials.axis(AXIS).label, RESPONSE_LABEL_KEY: bed_trials.response_label}
    tasks: list[ReconTask] = []
    for (subject, channel), g in df.groupby(["subject", "channel"], sort=True):
        condition = str(g["condition"].iloc[0])
        tid = ninds_task_id(condition, str(subject), str(channel))
        order = g["order"].to_numpy(dtype=np.float64)                              # [P]
        if not np.isfinite(order).all():
            raise ValueError(f"{tid}: {int((~np.isfinite(order)).sum())} pulse(s) without a delivery order.")
        if np.unique(order).size != order.size:
            raise ValueError(f"{tid}: repeated delivery order values.")
        g = g.iloc[np.argsort(order, kind="stable")]
        intensity = np.round(g[AXIS].to_numpy(dtype=np.float64), 9)                # [P] % MSO
        response = g["response"].to_numpy(dtype=np.float64)                       # [P]
        keep = ~np.isin(intensity, sham) if drop_sham else np.ones(intensity.size, dtype=bool)
        levels = np.unique(intensity[keep])                                        # [L] ascending
        sites: list[float] = []
        trials: list[np.ndarray] = []
        dropped: list[float] = []
        for level in levels:
            vals = response[keep & (intensity == level)]                           # [r] delivery order
            if vals.size < min_pulses_per_level:
                dropped.append(float(level))
                continue
            sites.append(float(level))
            trials.append(vals.copy())
        if len(sites) < 2:
            raise ValueError(f"{tid}: {len(sites)} site(s) left after the sham / min-pulse rules; need >= 2.")
        muscle_group = str(subject).split("_", 1)[0]
        meta = {
            "subject": str(subject), "condition": condition, "channel": str(channel), "muscle_group": muscle_group,
            "n_pulses": str(int(sum(t.size for t in trials))), "n_levels": str(len(sites)),
            "dropped_levels": ",".join(f"{v:g}" for v in dropped) or "none",
            "sham": "dropped" if drop_sham else "kept", "cohort": str(bed_trials.cohort),
        }
        tasks.append(ReconTask(task_id=tid, dataset=DATASET, axes=(AXIS,),
                               X_sites=np.asarray(sites, dtype=np.float64)[:, None],   # [S, 1]
                               trials=tuple(trials), meta=meta, labels=labels))
    if not tasks:
        raise ValueError("no NINDS task built: the table has no rows for the requested channels.")
    return sorted(tasks, key=lambda t: t.task_id)


def build_ninds_from_screening(
    data_root: str,
    screening_config: str,
    drop_sham: bool,
    sham_levels: Sequence[float] = (0.0,),
    min_pulses_per_level: int = 1,
    channels: Sequence[str] | None = None,
) -> list[ReconTask]:
    """Load NINDS TMS through its screening config and build the tasks (``TASK_BUILDERS`` entry).

    Same pattern as ``bed_tasks_sparc9.build_sparc9_tasks``: the loader block (archive, families, windows, excluded
    stems) is declared once, in ``configs/experiment/bed_screening_ninds_tms_<muscle>.yaml``, and never repeated.

    Args:
        data_root: Data root (holds ``external/ninds_tms/raw/``).
        screening_config: Path of the screening config (``bed_screening_ninds_tms_apb.yaml`` / ``_adm.yaml``).
        drop_sham: See :func:`build_ninds_tasks`.
        sham_levels: See :func:`build_ninds_tasks`.
        min_pulses_per_level: See :func:`build_ninds_tasks`.
        channels: See :func:`build_ninds_tasks`.

    Returns:
        The tasks of :func:`build_ninds_tasks`.

    Raises:
        ValueError: If the screening config's loader is not ``ninds_tms``.
    """
    from ..experiments.bed_screening import load_bed_screening_config  # noqa: PLC0415 - avoids an import cycle

    scfg = load_bed_screening_config(screening_config)
    if scfg.loader != DATASET:
        raise ValueError(f"{screening_config}: loader {scfg.loader!r}, expected {DATASET!r}.")
    bt = registry.load(scfg.loader, data_root=data_root, **scfg.loader_args)
    return build_ninds_tasks(bt, drop_sham=drop_sham, sham_levels=sham_levels,
                             min_pulses_per_level=min_pulses_per_level, channels=channels)


def build_from_config(cfg: Mapping[str, Any]) -> list[ReconTask]:
    """Load the NINDS table through the screening loader and build the tasks.

    The expected keys mirror the screening config, plus a ``tasks`` block::

        data_root: ./data
        loader: {name: ninds_tms, args: {...same as bed_screening_ninds_tms_<muscle>.yaml...}}
        tasks: {drop_sham: true, sham_levels: [0.0], min_pulses_per_level: 1}

    Args:
        cfg: Resolved experiment config (mapping).

    Returns:
        The tasks of :func:`build_ninds_tasks`.

    Raises:
        ValueError: If the loader is not ``ninds_tms``, ``data_root`` is repeated under ``loader.args``, or the
            ``tasks`` block has unknown keys or lacks ``drop_sham``.
    """
    loader = cfg["loader"]
    if loader["name"] != DATASET:
        raise ValueError(f"build_from_config: loader {loader['name']!r}, expected {DATASET!r}.")
    args = dict(loader.get("args") or {})
    if "data_root" in args:
        raise ValueError("Set data_root at the top level of the config, not under loader.args.")
    task_args = dict(cfg.get("tasks") or {})
    allowed = {"drop_sham", "sham_levels", "min_pulses_per_level", "channels"}
    unknown = sorted(set(task_args) - allowed)
    if unknown:
        raise ValueError(f"unknown tasks keys {unknown}; allowed {sorted(allowed)}.")
    if "drop_sham" not in task_args:
        raise ValueError("tasks.drop_sham must be declared in the config (true or false).")
    bt = registry.load(DATASET, data_root=str(cfg["data_root"]), **args)
    return build_ninds_tasks(bt, **task_args)
