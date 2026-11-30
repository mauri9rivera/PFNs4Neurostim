"""In-house 7 x 7 x 7 x 10 waveform sweep as reconstruction tasks, with split-half ground truth (Hyp D; 2026-11-30).

One :class:`~pfns4neurostim.data.bed_tasks.ReconTask` per EMG channel of the one electrode: 343 sites (pulse width x
frequency x train duration), each with its lab-valid repetitions (6 to 10).

**Split-half ground truth** (memo ``docs/ideas/bed-watson-like-questions-and-experiments.md`` §5, user 2026-11-30). Each
site's valid repetitions are split once into two halves by a generator keyed by the task id and ``split_seed`` (never
by a response): half A, ``ceil(n / 2)`` repetitions kept in delivery order (repetition index), is what a design may
query (``requery: true`` serves its next unused half-A repetition); half B is held back, and its site mean is the
ground truth (:attr:`ReconTask.truth`). A queried site is therefore never scored against the repetition the design
drew. The R^2 of the half-A site means as a prediction of the half-B site means is stored as ``meta['split_half_r2']``:
the score a reconstruction that recovered the half-A means exactly would get, a practical ceiling.

The split rule enters ``meta['cohort']`` (and so every cell identity): a different seed is a different dataset.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..seeding import rng_for
from .bed_tasks import RESPONSE_LABEL_KEY, ReconTask
from .external import registry
from .external.schema import BedTrials

__all__ = ["DATASET", "AXES", "MIN_TRIALS_PER_SITE", "split_half_indices", "build_inhouse_tasks",
           "build_inhouse_from_screening"]

DATASET: str = "inhouse_7x7x7x10"
#: Waveform axes, in the column order of ``X_sites``.
AXES: tuple[str, ...] = ("pulse_width", "frequency", "train_duration")
#: Fewest valid repetitions a site needs to be split into two non-empty halves.
MIN_TRIALS_PER_SITE: int = 2


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R^2 = 1 - SSE / SST over the sites (data/ may not import evaluation/: dependency graph)."""
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    if sst <= 0.0:
        raise ValueError("constant half-B means: the split-half R^2 is undefined.")
    return 1.0 - float(np.sum((y_true - y_pred) ** 2)) / sst


def split_half_indices(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Split ``n`` repetitions into half A (``ceil(n / 2)``) and half B (``floor(n / 2)``), each in ascending order.

    Args:
        n: Number of repetitions, >= :data:`MIN_TRIALS_PER_SITE`.
        rng: Generator of the split (keyed by task, never by response).

    Returns:
        ``(a, b)``: positions into the site's repetitions (delivery order), disjoint, covering ``range(n)``.

    Raises:
        ValueError: If ``n`` is below :data:`MIN_TRIALS_PER_SITE`.
    """
    if n < MIN_TRIALS_PER_SITE:
        raise ValueError(f"cannot split {n} repetition(s) into two non-empty halves.")
    perm = rng.permutation(n)                                                      # [n]
    n_a = (n + 1) // 2
    return np.sort(perm[:n_a]), np.sort(perm[n_a:])


def build_inhouse_tasks(
    bed_trials: BedTrials,
    *,
    split_seed: int,
    channels: Sequence[str] | None = None,
) -> list[ReconTask]:
    """Turn the in-house screening table into one split-half reconstruction task per EMG channel.

    Args:
        bed_trials: Table from the ``inhouse_7x7x7x10`` loader (axes pulse width, frequency, train duration).
        split_seed: Base seed of the per-site half split (declared in the config).
        channels: Channels to build; None = every usable channel in the table.

    Returns:
        Tasks sorted by ``task_id`` (``inhouse_7x7x7x10/<subject>/<channel>``). ``X_sites`` is [343, 3] in raw units,
        sites sorted by the three axes; ``trials[i]`` is site i's half A in delivery order; ``truth[i]`` its half-B
        mean. ``meta`` carries ``subject``, ``condition``, ``channel``, ``n_sites``, ``n_trials_a``, ``n_trials_b``,
        ``split_seed``, ``split_half_r2`` and ``cohort`` (loader cohort + split rule).

    Raises:
        ValueError: If the table's axes are not :data:`AXES`, a requested channel is absent, the table holds more than
            one subject or condition, a repetition index repeats within a site, or a site has fewer than
            :data:`MIN_TRIALS_PER_SITE` valid repetitions.
    """
    if tuple(bed_trials.axis_names) != AXES:
        raise ValueError(f"in-house tasks need the axes {AXES}; the table has {tuple(bed_trials.axis_names)}.")
    df = bed_trials.trials
    if channels is not None:
        missing = sorted(set(channels) - set(df["channel"].unique()))
        if missing:
            raise ValueError(f"channels {missing} are not in the table (it has {sorted(df['channel'].unique())}).")
        df = df[df["channel"].isin(list(channels))]
    if df["subject"].nunique() != 1 or df["condition"].nunique() != 1:
        raise ValueError("the in-house table must hold one subject and one condition (one electrode).")
    subject, condition = str(df["subject"].iloc[0]), str(df["condition"].iloc[0])
    labels = {**{a: bed_trials.axis(a).label for a in AXES}, RESPONSE_LABEL_KEY: bed_trials.response_label}
    cohort = f"{bed_trials.cohort}|split-half(seed={int(split_seed)})"
    tasks: list[ReconTask] = []
    for channel, g in df.groupby("channel", sort=True):
        task_id = "/".join([DATASET, subject, str(channel).replace(" ", "_")])
        sites, half_a, truth, mean_a, n_a, n_b = [], [], [], [], 0, 0
        for coords, s in g.groupby(list(AXES), sort=True):
            s = s.sort_values("order", kind="stable")
            if s["trial"].duplicated().any():
                raise ValueError(f"{task_id}: repeated repetition index at site {coords}.")
            vals = s["response"].to_numpy(dtype=np.float64)                        # [n] delivery order
            a, b = split_half_indices(vals.size, rng_for(task_id, "split_half", coords, base_seed=int(split_seed)))
            sites.append([float(c) for c in coords])
            half_a.append(vals[a].copy())                                          # [ceil(n / 2)]
            truth.append(float(vals[b].mean()))
            mean_a.append(float(vals[a].mean()))
            n_a, n_b = n_a + a.size, n_b + b.size
        truth_arr = np.asarray(truth)                                              # [S]
        meta = {"subject": subject, "condition": condition, "channel": str(channel), "n_sites": str(len(sites)),
                "n_trials_a": str(n_a), "n_trials_b": str(n_b), "split_seed": str(int(split_seed)),
                "split_half_r2": f"{_r2(truth_arr, np.asarray(mean_a)):.4f}", "cohort": cohort}
        tasks.append(ReconTask(task_id=task_id, dataset=DATASET, axes=AXES,
                               X_sites=np.asarray(sites, dtype=np.float64),         # [S, 3]
                               trials=tuple(half_a), meta=meta, labels=labels, truth=truth_arr))
    if not tasks:
        raise ValueError("no in-house task built: the table has no rows for the requested channels.")
    return sorted(tasks, key=lambda t: t.task_id)


def build_inhouse_from_screening(
    data_root: str,
    screening_config: str,
    split_seed: int,
    channels: Sequence[str] | None = None,
) -> list[ReconTask]:
    """Load the in-house sweep through its screening config and build the tasks (``TASK_BUILDERS`` entry).

    The loader block (subject, metric) is declared once, in ``configs/experiment/bed_screening_inhouse_7x7x7x10.yaml``.

    Args:
        data_root: Data root (holds ``5d_waveform/<subject>/7x7x7x10_raw/``).
        screening_config: Path of the screening config.
        split_seed: See :func:`build_inhouse_tasks`.
        channels: See :func:`build_inhouse_tasks`.

    Returns:
        The tasks of :func:`build_inhouse_tasks`.

    Raises:
        ValueError: If the screening config's loader is not ``inhouse_7x7x7x10``.
    """
    from ..experiments.bed_screening import load_bed_screening_config  # noqa: PLC0415 - avoids an import cycle

    scfg = load_bed_screening_config(screening_config)
    if scfg.loader != DATASET:
        raise ValueError(f"{screening_config}: loader {scfg.loader!r}, expected {DATASET!r}.")
    bt = registry.load(scfg.loader, data_root=data_root, **scfg.loader_args)
    return build_inhouse_tasks(bt, split_seed=split_seed, channels=channels)
