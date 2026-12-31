"""hbMEP rat cervical SCS recruitment curves as reconstruction tasks (Hyp D, task_plan Step 10).

One :class:`~pfns4neurostim.data.bed_tasks.ReconTask` per **muscle x rat x stimulation site**, one recruitment curve over
a single axis, ``amplitude`` (uA), on that rat's own amplitude steps (``output/bed/bed-screening/hbmep_rat/README.md``,
"BED formalization"):

* ``monopolar``: site = one contact, (segment C5-C8) x (laterality medial / lateral): 360 tasks over 8 rats x 6 muscles.
* ``bipolar``: site = one contact **pair**, (orientation) x (rostral segment) (user, 2026-11-26: the pair task, not the
  whole orientation): 540 tasks.

Every (rat, site, amplitude) holds **one** pulse, so each task site has one recorded value and ``requery`` must be false.
Ground truth is the raw recorded values (user, 2026-11-26); no fitted recruitment curve enters it. The paper's
rectified-logistic model is a comparator, not the GT.
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from .bed_tasks import RESPONSE_LABEL_KEY, ReconTask
from .external import registry
from .external.schema import BedTrials

__all__ = ["DATASET", "AXIS", "LATERALITY_NAMES", "build_hbmep_tasks", "build_hbmep_from_screening", "hbmep_site"]

DATASET: str = "hbmep_rat"
AXIS: str = "amplitude"
#: Name of a monopolar contact's laterality code (loader: medial 0, lateral 1).
LATERALITY_NAMES: dict[int, str] = {0: "med", 1: "lat"}
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe(part: object) -> str:
    """One path-safe identifier component (characters outside ``[A-Za-z0-9._-]`` become ``-``)."""
    return _UNSAFE.sub("-", str(part)).strip("-")


def hbmep_site(condition: str, position: dict[str, float]) -> str:
    """Readable site name: ``C6_lat`` (monopolar) or ``rostrocaudal-medial_C6`` (bipolar pair, rostral segment).

    Args:
        condition: ``monopolar`` or the pair orientation.
        position: The non-amplitude axes of the site (``segment``, and ``laterality`` for monopolar).

    Returns:
        The site name.

    Raises:
        ValueError: If a laterality code is not in :data:`LATERALITY_NAMES`.
    """
    segment = f"C{position['segment']:g}"
    if "laterality" in position:
        code = int(round(position["laterality"]))
        if code not in LATERALITY_NAMES:
            raise ValueError(f"unknown laterality code {position['laterality']!r}; known {sorted(LATERALITY_NAMES)}.")
        return f"{segment}_{LATERALITY_NAMES[code]}"
    return f"{_safe(condition)}_{segment}"


def build_hbmep_tasks(bed_trials: BedTrials, *, channels: Sequence[str] | None = None,
                      allow_repeats: bool = False) -> list[ReconTask]:
    """Turn an hbMEP rat screening table into one reconstruction task per muscle x rat x site.

    Args:
        bed_trials: Table from the ``hbmep_rat`` loader (first axis ``amplitude``; then ``segment``, plus
            ``laterality`` for the monopolar configuration).
        channels: Muscles to build tasks for; None = every channel in the table.
        allow_repeats: Accept several pulses at one amplitude (only the pre-sweep zero-amplitude block has them).

    Returns:
        Tasks sorted by ``task_id`` = ``hbmep_rat/<configuration>/<site>/<subject>/<channel>``. ``X_sites`` is [S, 1] in
        uA, ascending; ``trials[i]`` holds the one pulse at amplitude i. ``meta`` carries ``subject``, ``condition``,
        ``channel``, ``configuration``, ``site``, the site's axis values, ``n_levels`` and ``cohort`` (strings).

    Raises:
        ValueError: If the first axis is not ``amplitude``, a requested channel is absent, an (amplitude) level holds
            more than one pulse, or a task has fewer than two levels.
    """
    names = tuple(bed_trials.axis_names)
    if not names or names[0] != AXIS:
        raise ValueError(f"hbMEP tasks need {AXIS!r} as the first axis; the table has {names}.")
    position_axes = list(names[1:])
    df = bed_trials.trials
    if channels is not None:
        missing = sorted(set(channels) - set(df["channel"].unique()))
        if missing:
            raise ValueError(f"channels {missing} are not in the table (it has {sorted(df['channel'].unique())}).")
        df = df[df["channel"].isin(list(channels))]
    configuration = "monopolar" if set(df["condition"].unique()) == {"monopolar"} else "bipolar"
    labels = {AXIS: bed_trials.axis(AXIS).label, RESPONSE_LABEL_KEY: bed_trials.response_label}
    keys = ["subject", "channel", "condition", *position_axes]
    tasks: list[ReconTask] = []
    for key, g in df.groupby(keys, sort=True):
        subject, channel, condition = (str(v) for v in key[:3])
        position = {a: float(v) for a, v in zip(position_axes, key[3:])}
        site = hbmep_site(condition, position)
        tid = "/".join([DATASET, configuration, site, _safe(subject), _safe(channel)])
        amp = np.round(g[AXIS].to_numpy(dtype=np.float64), 9)                     # [P] uA
        levels = np.unique(amp)                                                    # [S] ascending
        if levels.size != amp.size and not allow_repeats:
            raise ValueError(f"{tid}: an amplitude holds more than one pulse; the hbMEP task expects one per level.")
        if levels.size < 2:
            raise ValueError(f"{tid}: {levels.size} amplitude level(s); need >= 2.")
        idx = np.argsort(amp, kind="stable")                                       # ascending amplitude
        amp, response = amp[idx], g["response"].to_numpy(dtype=np.float64)[idx]    # [P], [P]
        meta = {"subject": subject, "condition": condition, "channel": channel, "configuration": configuration,
                "site": site, **{a: f"{v:g}" for a, v in position.items()}, "n_levels": str(int(levels.size)),
                "cohort": str(bed_trials.cohort)}
        tasks.append(ReconTask(task_id=tid, dataset=DATASET, axes=(AXIS,), X_sites=levels[:, None],   # [S, 1]
                               trials=tuple(response[amp == v].copy() for v in levels), meta=meta, labels=labels))
    if not tasks:
        raise ValueError("no hbMEP task built: the table has no rows for the requested channels.")
    return sorted(tasks, key=lambda t: t.task_id)


def build_hbmep_from_screening(data_root: str, screening_config: str,
                               channels: Sequence[str] | None = None,
                               include_noise_block: bool = False) -> list[ReconTask]:
    """Load hbMEP rat through its screening config and build the tasks (``TASK_BUILDERS`` entry).

    The loader block (rats, muscles, pulse duration, ``configuration``) is declared once, in
    ``configs/experiment/bed_screening_hbmep_rat_{monopolar,bipolar}.yaml``.

    Args:
        data_root: Data root (holds ``external/hbmep_rat/``).
        screening_config: Path of the screening config.
        channels: See :func:`build_hbmep_tasks`.
        include_noise_block: Also keep each rat's 20 pre-sweep zero-amplitude pulses (at one contact configuration), as
            the paper's analysis does: 46,056 pulses in all. The BED runs leave them out (default).

    Returns:
        The tasks of :func:`build_hbmep_tasks`.

    Raises:
        ValueError: If the screening config's loader is not ``hbmep_rat``.
    """
    from ..experiments.bed_screening import load_bed_screening_config  # noqa: PLC0415 - avoids an import cycle

    scfg = load_bed_screening_config(screening_config)
    if scfg.loader != DATASET:
        raise ValueError(f"{screening_config}: loader {scfg.loader!r}, expected {DATASET!r}.")
    loader_args = dict(scfg.loader_args)
    if include_noise_block:
        loader_args["pulse_duration_ms"] = None
    bt = registry.load(scfg.loader, data_root=data_root, **loader_args)
    return build_hbmep_tasks(bt, channels=channels, allow_repeats=include_noise_block)
