"""In-house 7 x 7 x 7 x 10 waveform sweep (rCer1.5, one cortical electrode) as a :class:`BedTrials` table.

The lab file ``5d_waveform/<subject>/7x7x7x10_raw/5D_7x7x7_OutliersRemoved.mat`` (received 2026-11-30) holds, for one
electrode, every combination of 7 pulse widths x 7 frequencies x 7 train durations (343 sites), 10 repetitions and the
lab's own validity flags. It is a new dataset key, never a 5d_rat subject (subject indices there are append-only).

**What the folder README does not say, and is inferred here** (stated in the table's ``notes`` and the dataset README):
the folder README describes an older 3-D ``emg_reponce`` layout without a metric axis or validity flags. The file
instead follows the 5d_rat step 4 layout (``emg_response`` [R, E, C, M] with 4 metrics, ``valid_own`` [E, C, R],
``flag_valid_emg``, 7-column ``stim_combinations``). So the metric meaning (index 0 = peak EMG) and the response
window (onset to 100 ms after the train, per the 5d_rat README; the folder README says 40 ms after the train offset)
are borrowed from the 5d_rat rCer1.5 README and must be confirmed with the lab. The EMG muscle order (rCer1.5's, from
:mod:`.rat_5d`) was confirmed by the collaborator on 2026-11-30.

Only repetitions the lab marked valid (``valid_own == 1``) on channels it marked usable (``flag_valid_emg``) are kept.
``order`` is the repetition index, assuming randomised repetition blocks as in 5d_rat (not stated for this file);
``time_s`` is unknown (NaN).
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import scipy.io

from ..waveform import pulse_count
from ..external.schema import AxisSpec, BedTrials, from_arrays
from . import rat_5d

__all__ = ["AXES", "COHORT", "MAT_NAME", "METRIC_NAMES", "load_inhouse_7x7x7x10"]

#: Cohort stamp of the raw file (bump when the lab re-sends it or the validity flags change).
COHORT: str = "inhouse-7x7x7x10-2026-11-30"
#: File name inside ``<data_root>/5d_waveform/<subject>/7x7x7x10_raw/``.
MAT_NAME: str = "5D_7x7x7_OutliersRemoved.mat"
_SUBDIR: str = "7x7x7x10_raw"
#: Names of ``emg_response``'s metric axis, in file order (5d_rat step 4 README; inferred for this file).
METRIC_NAMES: tuple[str, ...] = ("Peak EMG", "Mean EMG AUC", "Peak EMG, baseline-subtracted",
                                 "Mean EMG AUC, baseline-subtracted")
#: Declared levels of the three waveform axes (checked against the file, fail fast on a mismatch).
AXES: tuple[AxisSpec, ...] = (
    AxisSpec("pulse_width", "us", "Pulse width (us)", (50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 500.0)),
    AxisSpec("frequency", "Hz", "Frequency (Hz)", (25.0, 50.0, 100.0, 200.0, 300.0, 400.0, 500.0)),
    AxisSpec("train_duration", "ms", "Train duration (ms)", (20.0, 40.0, 80.0, 100.0, 150.0, 200.0, 250.0)),
)
#: ``stim_combinations`` columns: [PW (us), freq (Hz), train duration (ms), pulse count, electrode, x, y].
_COL_AXES: tuple[int, ...] = (0, 1, 2)
_COL_COUNT: int = 3
_COL_ELECTRODE: tuple[int, ...] = (4, 5, 6)
#: Decimals the stored axis values are rounded to (PW is stored as 50.00000075 etc.).
_AXIS_DECIMALS: int = 3


def load_inhouse_7x7x7x10(data_root: str, subject: str, metric: int) -> BedTrials:
    """Load the in-house waveform sweep of one animal.

    Args:
        data_root: Data root (the file is under ``5d_waveform/<subject>/7x7x7x10_raw/``).
        subject: Animal key; its EMG names come from :data:`.rat_5d.SUBJECTS` (confirmed by the collaborator, 2026-11-30).
        metric: Index into ``emg_response``'s metric axis (:data:`METRIC_NAMES`).

    Returns:
        The trial table: one condition (the electrode), one channel per usable EMG.

    Raises:
        FileNotFoundError: If the file is missing.
        ValueError: If the subject has no EMG names, the metric index is out of range, the file's shapes disagree, the
            electrode is not constant, the grid is not the declared 7 x 7 x 7, or the pulse-count column breaks
            :func:`~..waveform.pulse_count`.
    """
    path = os.path.join(data_root, "5d_waveform", subject, _SUBDIR, MAT_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"In-house waveform file not found: {path}")
    specs = {s.key: s for s in rat_5d.SUBJECTS}
    if subject not in specs:
        raise ValueError(f"No EMG names for subject {subject!r}; known: {sorted(specs)}.")
    if not 0 <= metric < len(METRIC_NAMES):
        raise ValueError(f"metric {metric} not in [0, {len(METRIC_NAMES)}).")
    mat = scipy.io.loadmat(path)
    resp = np.asarray(mat["emg_response"], dtype=np.float64)[..., metric]       # [R, E, C]
    valid = np.asarray(mat["valid_own"]) == 1                                      # [E, C, R]
    usable = np.asarray(mat["flag_valid_emg"]).ravel().astype(bool)                # [E]
    combos = np.asarray(mat["stim_combinations"], dtype=np.float64)                # [C, 7]
    n_reps, n_emg, n_comb = resp.shape
    names = specs[subject].emg_names
    if valid.shape != (n_emg, n_comb, n_reps) or usable.size != n_emg or combos.shape[0] != n_comb:
        raise ValueError(f"{path}: shapes disagree: emg_response {resp.shape} (R, E, C), valid_own {valid.shape}, "
                         f"flag_valid_emg {usable.size}, stim_combinations {combos.shape}.")
    if len(names) != n_emg:
        raise ValueError(f"{path}: {n_emg} EMG channels but {len(names)} names for {subject}.")
    electrode = np.unique(combos[:, _COL_ELECTRODE], axis=0)
    if len(electrode) != 1:
        raise ValueError(f"{path}: expected one electrode, found {len(electrode)}.")
    coords = np.round(combos[:, _COL_AXES], _AXIS_DECIMALS)                        # [C, 3]
    expected = int(np.prod([len(a.levels) for a in AXES]))
    if len(np.unique(coords, axis=0)) != n_comb or n_comb != expected:
        raise ValueError(f"{path}: {n_comb} combinations, {len(np.unique(coords, axis=0))} unique; expected "
                         f"{expected} unique (a full 7 x 7 x 7 grid).")
    if not np.array_equal(pulse_count(coords[:, 1], coords[:, 2]), combos[:, _COL_COUNT]):
        raise ValueError(f"{path}: the pulse-count column breaks floor(f * d / 1000) + 1.")
    if not np.isfinite(resp[np.moveaxis(valid, 2, 0)]).all():
        raise RuntimeError(f"{path}: non-finite response on a valid repetition.")
    el, x, y = (float(v) for v in electrode[0])
    condition = f"electrode {el:g} ({x:g}, {y:g})"
    rows: list[dict[str, Any]] = []
    for e in np.flatnonzero(usable):
        for c in range(n_comb):
            for r in np.flatnonzero(valid[e, c]):
                rows.append({"subject": subject, "condition": condition, "channel": names[e],
                             "pulse_width": coords[c, 0], "frequency": coords[c, 1], "train_duration": coords[c, 2],
                             "trial": int(r), "order": float(r), "time_s": np.nan, "response": resp[r, e, c]})
    bt = from_arrays("inhouse_7x7x7x10", COHORT, AXES, METRIC_NAMES[metric], "file units", rows,
                     notes={"file": f"5d_waveform/{subject}/{_SUBDIR}/{MAT_NAME}", "metric_index": int(metric),
                            "validity": "valid_own == 1 on flag_valid_emg channels",
                            "emg_order": "rCer1.5 order of the 5d_rat README, confirmed by the collaborator "
                                         "2026-11-30",
                            "inferred": "metric meaning and response window borrowed from the 5d_rat "
                                        "rCer1.5 README (the folder README describes an older layout)",
                            "order": "repetition index (randomised blocks assumed, as in 5d_rat)"})
    bt.validate()
    return bt
