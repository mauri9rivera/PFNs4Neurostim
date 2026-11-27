"""5d_rat waveform slice as a :class:`BedTrials` table: the Wave 0 smoke test of the BED screening.

Each 5d_rat electrode carries a 4 PW x 4 frequency x 4 train-duration grid with 8 repetitions (BED memo §4.4).
Fixing one electrode gives a small version of the in-house 7 x 7 x 7 x 10 sweep, so the screening views can be
exercised end to end on data already on disk. 5d_rat is **excluded from the BED candidate pool** (research log
2026-11-24), so running the screening on it reads nothing new.

The electrode is chosen by a declared index into the electrodes sorted by (x, y), never by response. Only
repetitions the lab marked valid (``valid_own == 1``) are kept. Repetitions are delivered as randomised blocks,
so ``order`` is the repetition block (a coarse delivery order) and ``time_s`` is unknown (NaN).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..external.schema import AxisSpec, BedTrials, from_arrays
from . import rat_5d

__all__ = ["AXES", "load_5d_rat_slice"]

#: The three waveform axes of the slice, in ``ch2xy`` column order 0-2.
AXES: tuple[AxisSpec, ...] = (
    AxisSpec("pulse_width", "us", "Pulse width (us)"),
    AxisSpec("frequency", "Hz", "Frequency (Hz)"),
    AxisSpec("train_duration", "ms", "Train duration (ms)"),
)
#: Decimals the stored axis values are rounded to (the file stores PW as 100.00000149 etc.).
_AXIS_DECIMALS: int = 3


def load_5d_rat_slice(data_root: str, subjects: Sequence[int], electrode_index: int) -> BedTrials:
    """Load the fixed-electrode waveform slice of 5d_rat subjects.

    Args:
        data_root: Data root.
        subjects: 5d_rat subject indices (``rat_5d.SUBJECTS``).
        electrode_index: Index into each subject's electrodes sorted by (x, y).

    Returns:
        The trial table: one condition (the electrode), one channel per usable EMG.

    Raises:
        IndexError: If the electrode index is out of range for a subject.
    """
    rows: list[dict[str, Any]] = []
    for s in subjects:
        d = rat_5d.load_subject(int(s), data_root)
        ch2xy = np.asarray(d["ch2xy"], dtype=np.float64)                 # [C, 5]
        electrodes = np.unique(ch2xy[:, 3:5], axis=0)                     # [n_el, 2], sorted by (x, y)
        if not 0 <= electrode_index < len(electrodes):
            raise IndexError(f"5d_rat subject {s}: electrode_index {electrode_index} not in [0, {len(electrodes)}).")
        x, y = electrodes[electrode_index]
        sel = np.flatnonzero((ch2xy[:, 3] == x) & (ch2xy[:, 4] == y))      # [C_el]
        resp = np.asarray(d["sorted_resp"], dtype=np.float64)[sel]        # [C_el, E, R]
        valid = np.asarray(d["sorted_isvalid"])[sel] == 1                 # [C_el, E, R]
        coords = np.round(ch2xy[sel, :3], _AXIS_DECIMALS)                 # [C_el, 3]
        condition = f"electrode ({x:g}, {y:g})"
        for e, emg in enumerate(d["emgs"]):
            for c in range(len(sel)):
                for r in np.flatnonzero(valid[c, e]):
                    rows.append({"subject": str(d["subject_key"]), "condition": condition, "channel": str(emg),
                                 "pulse_width": coords[c, 0], "frequency": coords[c, 1],
                                 "train_duration": coords[c, 2], "trial": int(r), "order": float(r),
                                 "time_s": np.nan, "response": resp[c, e, r]})
    return from_arrays("5d_rat_slice", rat_5d.COHORT, AXES, "Peak EMG", "file units", rows,
                       notes={"electrode_index": int(electrode_index), "order": "repetition block (randomised blocks)",
                              "validity": "valid_own == 1 only", "role": "Wave 0 smoke test; not a BED candidate"})
