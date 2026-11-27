"""Delivery-ordered loader for the spinal sessions: one row per stimulation and EMG channel.

This is the data layer of the drift track (Hyp E, ``research_logs/2026-11-24_hypothesis-e-within-session-drift-
tracking-on-rat3.md``). Every other spinal consumer goes through :mod:`pfns4neurostim.data.legacy_io`, whose arrays are
**electrode-sorted** (``sorted_resp[electrode, emg, repetition]``): the repetition slot says how many times an electrode
had been stimulated, not *when*. A drift forecast needs the time axis, so this loader keeps the stimulations in the order
they were delivered (``stim_channel``) and groups them into **sweeps**.

**Sweeps.** A sweep is a run of consecutive stimulations that visits each electrode at most once; a *complete* sweep
visits all of them. The rat3 C5 and C6 sessions are clean: every block of 64 consecutive stimulations is a complete
sweep. rat3 C4 300 uA is not: stimulations 1-64 are a complete sweep, **stimulations 65-96 are a partial sweep over 32
electrodes**, and complete sweeps resume at stimulation 97 (measured 2026-11-25). The drift package's ``sweep_offset``
(``docs/neural_drift/code/drpfn_neurostim/spinal.py``) aligns fixed 64-blocks at offset 32, so it labels stimulations
1-32 as a leading half sweep and puts stimulations 33-96 into one "sweep" in which 16 electrodes appear twice and 16
never. :func:`segment_sweeps` replaces it with an exact segmentation (fewest sweeps, then most complete sweeps), which
recovers the structure above; the package's labels are kept in the ``rep_package`` column for the reproduction bridge.

**Response.** ``response='evoked'`` (the drift headline, user 2026-11-24) is the unfiltered per-trial evoked peak by the
rule ``legacy_io`` uses for ``sorted_resp``: the trace minus its mean over the pre-onset samples, then the maximum over
``resp_region``. It is computed per stimulation on ``evoked_emg``, which the file stores in delivery order.
``response='filtered'`` is the file's own ``response`` field (the baseline-subtracted peak of the filtered signal), the
package's ``y``; it exists for the reproduction bridge only. No ``isvalid`` filter is applied; the flag is a column.

**Recording-drift columns.** Every row also carries the pre-onset window's mean, SD and least-squares slope on the
unfiltered trace (the window ``sorted_resp`` subtracts), so the recording-drift diagnostic is an aggregation of this
table rather than a second pass over the waveforms.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

__all__ = [
    "COHORT",
    "DRIFT_IMPLANTS",
    "ONSET_THRESHOLD",
    "OrderedSpinalSession",
    "load_ordered_session",
    "package_sweep_index",
    "segment_sweeps",
]

#: Cohort stamp: the raw files, the response rules and the sweep segmentation this loader implements. It travels into
#: every drift cell identity, so a change to any of them can never return a stale cached cell. Bump it whenever one of
#: the three changes.
COHORT: str = "spinal-ordered-2026-11-25"

#: The drift dataset: the rat3 implants, the only animal the experimenter labelled as drifting (2026-11-22,
#: ``docs/neural_drift/configs/neural_drift.json``). In acquisition order; the order is the implant id in configs.
DRIFT_IMPLANTS: tuple[str, ...] = ("rat3_C4_300uA", "rat3_C5_200uA", "rat3_C5_350uA", "rat3_C6_300uA")

#: A ``stimProfile`` sample above this magnitude marks the stimulation onset. It is ``legacy_io``'s rule, and it is not
#: ``> 0``: the recorded profiles carry numerical ringing of order 1e-118 well before the pulse (rat3 C5 200 uA from
#: sample 20, against an onset at sample 139), and treating it as the onset would shrink the baseline window.
ONSET_THRESHOLD: float = 1e-50

Response = Literal["evoked", "filtered"]
#: How stimulations are grouped in time. ``'sweeps'``: :func:`segment_sweeps` (each electrode at most once per sweep;
#: the session must have sweep structure). ``'blocks'``: consecutive blocks of ``n_electrodes`` stimulations from the
#: first one (user, 2026-11-27), for the rat1 / rat2 sessions, which deliver one shuffle of 15 copies of each electrode
#: and have no sweeps. It equals the drift package's fallback (:func:`package_sweep_index` with no complete offset). A
#: block has the duration of a sweep, but an electrode may appear 0 or several times in it; the ``sweep`` column then
#: holds the block index and ``sweep_complete`` says whether the block is full length.
TimeAxis = Literal["sweeps", "blocks"]


@dataclass(frozen=True)
class OrderedSpinalSession:
    """One spinal implant session in delivery order.

    Attributes:
        implant: File stem, e.g. ``'rat3_C4_300uA'``.
        response: Which response rule filled the ``y`` column (``'evoked'`` or ``'filtered'``).
        emg_names: Muscle behind each EMG channel, in file order.
        ch2xy: Grid coordinates of each electrode, shape ``[n_electrodes, 2]`` (integer-valued).
        fs: EMG sampling frequency (Hz).
        onset: Index of the first stimulation sample in the evoked trace; samples ``[0, onset)`` are the baseline window.
        resp_region: ``[start, stop)`` sample indices of the response window (``int`` of the file's fractional values).
        trials: Long table, one row per stimulation ``j`` and EMG channel. Columns: ``j``, ``sweep``, ``sweep_start``,
            ``sweep_complete``, ``rep_package``, ``electrode``, ``p0``, ``p1``, ``emg``, ``muscle``, ``y``, ``isvalid``,
            ``baseline_mean``, ``baseline_sd``, ``baseline_slope`` (units of the trace per ms).
    """

    implant: str
    response: str
    emg_names: tuple[str, ...]
    ch2xy: np.ndarray
    fs: float
    onset: int
    resp_region: tuple[int, int]
    trials: pd.DataFrame

    @property
    def n_sweeps(self) -> int:
        """Number of sweeps, partial ones included."""
        return int(self.trials["sweep"].max()) + 1


def segment_sweeps(stim_channel: np.ndarray, n_electrodes: int) -> np.ndarray:
    """Split a delivery sequence into sweeps: runs that stimulate each electrode at most once.

    Among all such segmentations, returns the one with the fewest sweeps and, among those, the most complete sweeps
    (runs covering all ``n_electrodes``). Solved exactly by dynamic programming over segment end points; a segment is
    never longer than ``n_electrodes``. If two segmentations tie on both counts, the sweep boundaries are not
    determined by the sequence and the function raises instead of picking one.

    Args:
        stim_channel: Electrode index (0-based) of each stimulation, in delivery order, shape ``[J]``.
        n_electrodes: Number of electrodes on the array (the length of a complete sweep).

    Returns:
        Sweep index of each stimulation, shape ``[J]``, starting at 0 and non-decreasing.

    Raises:
        ValueError: If an electrode index is outside ``[0, n_electrodes)``, or if the optimal segmentation is not
            unique.
    """
    sc = np.asarray(stim_channel, dtype=int)  # [J]
    if sc.size and (sc.min() < 0 or sc.max() >= n_electrodes):
        raise ValueError(f"stim_channel holds indices outside [0, {n_electrodes}): {sc.min()}..{sc.max()}")
    n = sc.size
    # earliest[j] = smallest i such that sc[i:j] has no repeat (the longest distinct run ending just before j).
    earliest = np.zeros(n + 1, dtype=int)
    last_seen: dict[int, int] = {}
    left = 0
    for j in range(n):
        prev = last_seen.get(int(sc[j]))
        if prev is not None and prev >= left:
            left = prev + 1
        last_seen[int(sc[j])] = j
        earliest[j + 1] = left
    # cost[j] = (number of sweeps, -number of complete sweeps) of the best segmentation of sc[:j]; lexicographic min.
    inf = (n + 1, 0)
    cost: list[tuple[int, int]] = [(0, 0)] + [inf] * n
    start = np.zeros(n + 1, dtype=int)
    n_optimal = np.zeros(n + 1, dtype=int)  # number of optimal segmentations of sc[:j], capped at 2
    n_optimal[0] = 1
    for j in range(1, n + 1):
        for i in range(max(earliest[j], j - n_electrodes), j):
            c = (cost[i][0] + 1, cost[i][1] - int(j - i == n_electrodes))
            if c < cost[j]:
                cost[j], start[j], n_optimal[j] = c, i, n_optimal[i]
            elif c == cost[j]:
                n_optimal[j] = min(2, n_optimal[j] + n_optimal[i])
    if n_optimal[n] > 1:
        raise ValueError(
            f"the sweep segmentation is ambiguous: several segmentations have {cost[n][0]} sweeps of which "
            f"{-cost[n][1]} are complete"
        )
    bounds = []
    j = n
    while j > 0:
        bounds.append(start[j])
        j = start[j]
    sweep = np.zeros(n, dtype=int)
    for k, b in enumerate(sorted(bounds)):
        sweep[b:] = k
    return sweep


def package_sweep_index(stim_channel: np.ndarray, n_electrodes: int, min_complete: float = 0.9) -> np.ndarray:
    """The drift package's sweep labels (``spinal.py::sweep_offset`` + ``build_long``), ported for the bridge only.

    Fixed blocks of ``n_electrodes`` are aligned at the offset that makes the largest fraction of blocks complete; the
    stimulations before the offset form rep 0. If no offset reaches ``min_complete``, blocks start at 0. This
    mislabels rat3 C4 (see the module docstring); :func:`segment_sweeps` is the loader's rule.

    Args:
        stim_channel: Electrode index (0-based) of each stimulation, in delivery order, shape ``[J]``.
        n_electrodes: Block length.
        min_complete: The package's ``min_complete`` (its default, 0.9).

    Returns:
        The package's rep of each stimulation, shape ``[J]``.
    """
    sc = np.asarray(stim_channel, dtype=int)  # [J]
    best_offset, best_frac = 0, 0.0
    for o in range(n_electrodes):
        nb = (sc.size - o) // n_electrodes
        if nb == 0:
            continue
        frac = float(np.mean([
            np.unique(sc[o + n_electrodes * b: o + n_electrodes * (b + 1)]).size == n_electrodes for b in range(nb)
        ]))
        if frac > best_frac:
            best_offset, best_frac = o, frac
    o = best_offset if best_frac >= min_complete else 0
    j = np.arange(sc.size)
    return (j + (n_electrodes - o)) // n_electrodes if o > 0 else j // n_electrodes


def _baseline_stats(trace: np.ndarray, onset: int, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, SD and least-squares slope (per ms) of the pre-onset window of each trace.

    Args:
        trace: Evoked traces, shape ``[..., T]``.
        onset: First stimulation sample; the window is ``[0, onset)``.
        fs: Sampling frequency (Hz).

    Returns:
        ``(mean, sd, slope)``, each of shape ``trace.shape[:-1]``.
    """
    win = trace[..., :onset]                                  # [..., onset]
    t_ms = np.arange(onset) / fs * 1e3                        # [onset]
    tc = t_ms - t_ms.mean()                                   # [onset]
    mean = win.mean(axis=-1)                                  # [...]
    sd = win.std(axis=-1, ddof=1)                             # [...]
    slope = ((win - mean[..., None]) * tc).sum(axis=-1) / (tc ** 2).sum()  # [...]
    return mean, sd, slope


def load_ordered_session(
    implant: str,
    data_root: str = "./data",
    response: Response = "evoked",
    min_complete_fraction: float = 0.9,
    time_axis: TimeAxis = "sweeps",
) -> OrderedSpinalSession:
    """Load one spinal implant in delivery order, with sweeps, responses and baseline diagnostics.

    Args:
        implant: File stem under ``<data_root>/spinal/``, e.g. ``'rat3_C4_300uA'``.
        data_root: Directory holding the raw data trees.
        response: ``'evoked'`` (unfiltered per-trial evoked peak, the drift headline) or ``'filtered'`` (the file's
            ``response`` field, for the reproduction bridge).
        min_complete_fraction: Smallest fraction of stimulations that must fall in complete sweeps. A session below it
            has no sweep structure, so a sweep index would not be a time axis; it is refused rather than segmented.
            The default is the package's ``min_complete``. Unused with ``time_axis='blocks'``.
        time_axis: ``'sweeps'`` (default) or ``'blocks'`` (:data:`TimeAxis`).

    Returns:
        The session, with its long trial table.

    Raises:
        FileNotFoundError: If the session file does not exist.
        ValueError: On an unknown ``response`` or ``time_axis``, NaN/Inf in the traces or responses, inconsistent array
            shapes, or (``time_axis='sweeps'``) a session without sweep structure.
    """
    if response not in ("evoked", "filtered"):
        raise ValueError(f"response must be 'evoked' or 'filtered', got {response!r}")
    if time_axis not in ("sweeps", "blocks"):
        raise ValueError(f"time_axis must be 'sweeps' or 'blocks', got {time_axis!r}")
    path = os.path.join(data_root, "spinal", f"{implant}.pkl")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"spinal session file not found: {path}")
    with open(path, "rb") as f:
        raw: dict[str, Any] = pickle.load(f)

    evoked = np.asarray(raw["evoked_emg"], dtype=float)                 # [E, J, T]
    stim_channel = np.asarray(raw["stim_channel"]).astype(int) - 1      # [J], 0-based
    ch2xy = np.asarray(raw["ch2xy"], dtype=float)                       # [N, 2]
    isvalid = np.asarray(raw["isvalid"], dtype=float)                   # [E, J]
    emg_names = tuple(str(m) for m in raw["emgs"]["emgs"].tolist())
    n_emg, n_stim, _ = evoked.shape
    n_elec = ch2xy.shape[0]
    if stim_channel.shape != (n_stim,) or isvalid.shape != (n_emg, n_stim) or len(emg_names) != n_emg:
        raise ValueError(
            f"{implant}: inconsistent shapes: evoked_emg {evoked.shape}, stim_channel {stim_channel.shape}, "
            f"isvalid {isvalid.shape}, {len(emg_names)} EMG names"
        )
    if not np.isfinite(evoked).all():
        raise ValueError(f"{implant}: evoked_emg holds {int((~np.isfinite(evoked)).sum())} non-finite samples")

    fs = float(raw["sampFreqEMG"])
    onset = int(np.flatnonzero(np.abs(np.asarray(raw["stimProfile"], dtype=float)) > ONSET_THRESHOLD)[0])
    rr = np.asarray(raw["resp_region"], dtype=float)
    resp_region = (int(rr[0]), int(rr[1]))
    if onset < 2:
        raise ValueError(f"{implant}: stimulation onset at sample {onset} leaves no baseline window")

    b_mean, b_sd, b_slope = _baseline_stats(evoked, onset, fs)          # each [E, J]
    if response == "evoked":
        y = (evoked[..., resp_region[0]:resp_region[1]] - b_mean[..., None]).max(axis=-1)  # [E, J]
    else:
        y = np.asarray(raw["response"], dtype=float)                    # [E, J]
        if y.shape != (n_emg, n_stim):
            raise ValueError(f"{implant}: response has shape {y.shape}, expected {(n_emg, n_stim)}")
    if not np.isfinite(y).all():
        raise ValueError(f"{implant}: {int((~np.isfinite(y)).sum())} non-finite '{response}' responses")

    if time_axis == "blocks":
        sweep = np.arange(n_stim) // n_elec                             # [J] block index
    else:
        sweep = segment_sweeps(stim_channel, n_elec)                    # [J]
    sizes = np.bincount(sweep)                                          # [n_sweeps]
    complete = sizes == n_elec                                          # [n_sweeps] (blocks: full length)
    frac_complete = float(sizes[complete].sum()) / n_stim
    if time_axis == "sweeps" and frac_complete < min_complete_fraction:
        raise ValueError(
            f"{implant}: only {frac_complete:.2f} of stimulations fall in complete sweeps "
            f"(< {min_complete_fraction}); the session has no sweep structure"
        )
    first_stim = np.flatnonzero(np.r_[True, np.diff(sweep) > 0])        # [n_sweeps] start of each sweep
    sweep_start = first_stim[sweep] / n_elec                            # [J] delivery position, in sweep units
    rep_pkg = package_sweep_index(stim_channel, n_elec)                 # [J]

    j = np.arange(n_stim)
    xy = ch2xy[stim_channel].astype(int)                                # [J, 2]
    trials = pd.DataFrame({
        "j": np.tile(j, n_emg),
        "sweep": np.tile(sweep, n_emg),
        "sweep_start": np.tile(sweep_start, n_emg),
        "sweep_complete": np.tile(complete[sweep], n_emg),
        "rep_package": np.tile(rep_pkg, n_emg),
        "electrode": np.tile(stim_channel, n_emg),
        "p0": np.tile(xy[:, 0], n_emg),
        "p1": np.tile(xy[:, 1], n_emg),
        "emg": np.repeat(np.arange(n_emg), n_stim),
        "muscle": np.repeat(np.array(emg_names, dtype=object), n_stim),
        "y": y.ravel(),
        "isvalid": isvalid.ravel(),
        "baseline_mean": b_mean.ravel(),
        "baseline_sd": b_sd.ravel(),
        "baseline_slope": b_slope.ravel(),
    })
    return OrderedSpinalSession(
        implant=implant, response=response, emg_names=emg_names, ch2xy=ch2xy, fs=fs, onset=onset,
        resp_region=resp_region, trials=trials,
    )
