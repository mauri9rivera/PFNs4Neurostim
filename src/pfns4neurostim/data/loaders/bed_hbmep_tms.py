"""hbMEP human TMS recruitment data (Tyagi et al. 2025, Zenodo 15875078) as a :class:`BedTrials` table.

Source record ``configs/bed_sources/hbmep_human.yaml``; file ``<data_root>/external/hbmep_human/raw/primary/human_tms.csv``
(CC BY 4.0). One row of the file is one TMS pulse with the peak-to-peak MEP (mV) of six muscles on the targeted side. The
selection is the authors' own (``configs/cross-validation/tms.toml`` of hbmep/hbmep-paper): ``TMSInt`` as the intensity,
every participant (14 uninjured ``SCA*``, 13 with spinal cord injury ``SCS*``), the six side-resolved ``PKPK_*`` columns and
every pulse, the seven 0 % MSO pulses of each person included.

Two delivery schemes coexist: 7-12 intensity levels with repeated pulses, or 41-76 mostly single-pulse levels. ``order`` is
``ix``, the pulse index within the person. Rows with ``case_invalid != 0`` are dropped (none in this file).
"""
from __future__ import annotations

import os
from typing import Sequence

import pandas as pd

from ..external.fetch import file_stamp, raw_dir
from ..external.schema import AxisSpec, BedTrials, from_arrays

__all__ = ["AXES", "load_hbmep_tms"]

_SOURCE_ID: str = "hbmep_tms"
_FILE_SOURCE: str = "hbmep_human"        # the download (and its source record) also holds the intra-operative SCS file
_STAGE: str = "primary"
_RAW_FILE: str = "human_tms.csv"
_RESPONSE_PREFIX: str = "PKPK_"
AXES: tuple[AxisSpec, ...] = (AxisSpec("intensity", "% MSO", "Intensity (% MSO)"),)


def load_hbmep_tms(data_root: str, muscles: Sequence[str], subjects: Sequence[str] | None = None) -> BedTrials:
    """Load the human TMS pulses, one channel per muscle.

    Args:
        data_root: Data root; the CSV is read from ``external/hbmep_human/raw/primary/``.
        muscles: Muscle names without prefix (``APB`` reads ``PKPK_APB``).
        subjects: Participant ids; None = every participant.

    Returns:
        The trial table: one subject per participant, condition ``Uninjured`` or ``SCI``, axis ``intensity``.

    Raises:
        ValueError: On an unknown participant or muscle, or a repeated pulse index within a participant.
    """
    path = os.path.join(raw_dir(data_root, _FILE_SOURCE, _STAGE), _RAW_FILE)
    raw = pd.read_csv(path)
    columns = {_RESPONSE_PREFIX + m: m for m in muscles}
    missing = sorted(set(columns) - set(raw.columns))
    unknown = sorted(set(subjects or ()) - set(raw["participant"]))
    if missing or unknown:
        raise ValueError(f"hbmep_tms: unknown muscle column(s) {missing} or participant(s) {unknown}.")
    df = raw if subjects is None else raw[raw["participant"].isin(subjects)]
    valid = df["case_invalid"] == 0
    df = df[valid].sort_values(["participant", "ix"]).rename(
        columns={"participant": "subject", "participant_condition": "condition", "TMSInt": "intensity", "ix": "order",
                 **columns})
    if df.duplicated(["subject", "order"]).any():
        raise ValueError("hbmep_tms: a pulse index repeats within a participant.")
    df["trial"] = df.groupby(["subject", "intensity"]).cumcount()
    long = df.melt(id_vars=["subject", "condition", "intensity", "trial", "order"], value_vars=list(muscles),
                   var_name="channel", value_name="response")
    return from_arrays(_SOURCE_ID, file_stamp(path), AXES, "MEP peak-to-peak", "mV", long.to_dict("records"), notes={
        "muscles": list(muscles), "rows_dropped_invalid": int((~valid).sum()), "order": "ix, pulse index within the person",
        "zero_intensity": "kept (7 pulses per person), as in the authors' analysis"})
