"""hbMEP rat cervical epidural SCS recruitment data (Tyagi et al. 2025, Zenodo 15875078) as a :class:`BedTrials` table.

Source record ``configs/bed_sources/hbmep_rat.yaml``; file ``<data_root>/external/hbmep_rat/raw/primary/rat_scs.csv``
(CC BY 4.0). One row of the file is one stimulation: the AUC of the rectified EMG of eight muscles, the stimulated
contact(s) and the pulse amplitude. Verified on the file:

* **Design.** Each rat is swept in 50 ascending amplitude steps (a rat-specific step of 4-9 uA; amap01: 51 steps of
  6 uA from 50 uA). Inside a step every contact configuration (``compound_position``, 13-21 per rat) is delivered once, in
  random order, one pulse every 2 s. Every (rat, position, amplitude) cell therefore holds **one** trial: delivery
  order is confounded with amplitude (Spearman 0.9998) and the screening's repeat-based views (D6 mean-SD, D7 order, D8
  reliability / SNR) are not applicable by construction.
* **Pre-sweep block.** The first 20 rows of every rat (160 in all) are zero-amplitude trials with a 1.0 ms pulse
  instead of the sweep's 0.4 ms: a no-stimulation noise block at one contact configuration, not part of the sweep.

Declared choices (arguments, none picked from responses):

* ``pulse_duration_ms`` keeps the sweep (0.4 ms) and drops the pre-sweep block, which would otherwise be the only
  repeated site of its rat and make D6 / D8 report a different waveform.
* ``muscles``: the AUC columns used as channels. The file holds eight; the paper's six forelimb muscles are the left
  forelimb ones (LBiceps, LFCR, LECR, LTriceps, LADM, LDeltoid), while ``LBicepsFemoris`` (hindlimb) and ``RBiceps``
  (contralateral) are off-target controls. Chosen by anatomy, not response.
* ``configuration`` splits the file into two tasks (user, 2026-11-25), each with its own axes and run:

  * ``monopolar`` (one active contact, ``channel1_*`` empty; 8 positions): axes amplitude x ``segment`` (spinal level,
    C5 = 5 ... C8 = 8) x ``laterality`` (M = 0, L = 1), a full 4 x 2 position grid; one condition, ``monopolar``.
  * ``bipolar`` (two contacts; 13 pairs): axes amplitude x ``segment`` = the **rostral** contact's level; condition =
    the pair's orientation, read from the contact codes: ``rostrocaudal medial`` (C5M-C6M ...), ``rostrocaudal
    lateral`` (C5L-C6L ...), ``mediolateral`` (C5M-C5L ...), ``diagonal`` (C5M-C6L ...). Every orientation fills its
    segments, so no coverage hole is an artefact of the encoding. The file does not say which contact is the cathode.

  Segment is in levels, not mm: the file has no contact geometry. Each (configuration, condition, segment,
  laterality) point must hold exactly one contact configuration, checked on load.
* ``subjects``: rat ids (``participant``).

Not used, with the reason: ``bank_check`` (stimulator relay-bank flag, set on 44 % of rows; independent of amplitude
rank and of the response residual), ``charge_param_error`` (0 where recorded, NaN for all of amap01),
``pulse_train_frequency`` (0.5 Hz), ``pulse_count`` (1), ``charge_params`` (constant), ``run`` (1). Rows with
``enabled != 1`` or a ``channel_fail*`` flag are dropped (none in this file; the count is in ``notes``).

``time_s`` is ``time_pulse`` (s from the rat's recording start); ``order`` is the delivery index within the rat;
``trial`` counts repeats of a site in delivery order (always 0 here). Amplitude is in uA (paper; the file has no
unit). The response is the AUC in file units. The cohort stamp is the file name plus a sha256 prefix.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import pandas as pd

from ..external.fetch import file_stamp, raw_dir
from ..external.schema import AxisSpec, BedTrials, from_arrays

__all__ = ["AXES", "load_hbmep_rat"]

_SOURCE_ID: str = "hbmep_rat"
_STAGE: str = "primary"
_RAW_FILE: str = "rat_scs.csv"
_AMPLITUDE = AxisSpec("amplitude", "uA", "Pulse amplitude (uA)")
_SEGMENT = AxisSpec("segment", "C level", "Contact segment (C level)")
#: Metric axes of each configuration, in table column order.
AXES: dict[str, tuple[AxisSpec, ...]] = {
    "monopolar": (_AMPLITUDE, _SEGMENT,
                  AxisSpec("laterality", "0 medial - 1 lateral", "Contact laterality (0 medial, 1 lateral)")),
    "bipolar": (_AMPLITUDE, AxisSpec("segment", "C level", "Rostral contact segment (C level)")),
}
#: Mediolateral index of a contact's ``channel*_laterality`` code.
_LATERALITY: dict[str, float] = {"M": 0.0, "L": 1.0}
#: A row is a valid stimulation when every column equals its value here (hardware enable / channel-failure flags).
_VALID_ROW: dict[str, int] = {"enabled": 1, "channel_failA": 0, "channel_failB": 0, "channel_fail_comb": 0}
_N_CONTACTS: dict[str, int] = {"monopolar": 1, "bipolar": 2}


def _contacts(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Segment and laterality of both contact slots of each row ([N, 2] each; NaN = empty ``channel1``).

    Raises:
        ValueError: On a contact code outside C<n> / ``_LATERALITY``, or a row without ``channel2_*``.
    """
    seg = np.stack([pd.to_numeric(df[f"channel{k}_segment"].astype("string").str.lstrip("C")).astype(float)
                    for k in (1, 2)], axis=1)                                                                # [N, 2]
    lat = np.stack([df[f"channel{k}_laterality"].map(_LATERALITY) for k in (1, 2)], axis=1).astype(float)    # [N, 2]
    if (np.isnan(seg) != np.isnan(lat)).any() or np.isnan(seg[:, 1]).any():
        raise ValueError("hbmep_rat: a contact has an unknown segment or laterality code, or channel2 is empty.")
    return seg, lat


def _orientation(seg: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Orientation of each two-contact row ([N]); raises on a pair that fits none of the four."""
    same_seg, same_lat = seg[:, 0] == seg[:, 1], lat[:, 0] == lat[:, 1]
    out = np.select([~same_seg & same_lat & (lat[:, 0] == 0), ~same_seg & same_lat & (lat[:, 0] == 1),
                     same_seg & ~same_lat, ~same_seg & ~same_lat],
                    ["rostrocaudal medial", "rostrocaudal lateral", "mediolateral", "diagonal"], default="")
    if (out == "").any():
        raise ValueError("hbmep_rat: a bipolar pair has both contacts at one point.")
    return out


def load_hbmep_rat(data_root: str, subjects: Sequence[str], muscles: Sequence[str], pulse_duration_ms: float | None,
                   configuration: str) -> BedTrials:
    """Load the amplitude x contact-configuration sweeps of the hbMEP rat SCS file.

    Args:
        data_root: Data root; the CSV is read from ``external/hbmep_rat/raw/primary/`` (``bed_fetch`` stage ``primary``).
        subjects: Rat ids (``participant``), e.g. ``['amap01', 'amap02']``.
        muscles: AUC columns used as channels (see the module docstring for the choice).
        pulse_duration_ms: Pulse duration of the sweep (ms); other rows (the pre-sweep noise block) are dropped. ``None``
            keeps every row, as the paper's own analysis does (46,056 pulses with the six muscles; leave-one-out ELPD).
        configuration: ``monopolar`` or ``bipolar`` (see the module docstring).

    Returns:
        The trial table of one configuration: one subject per rat, one channel per muscle, axes
        ``AXES[configuration]``.

    Raises:
        ValueError: On an unknown configuration, subject or muscle, an unknown contact code, or two contact
            configurations that share a point.
    """
    if configuration not in AXES:
        raise ValueError(f"hbmep_rat: configuration must be one of {sorted(AXES)}, got {configuration!r}.")
    path = os.path.join(raw_dir(data_root, _SOURCE_ID, _STAGE), _RAW_FILE)
    raw = pd.read_csv(path)
    unknown = sorted(set(subjects) - set(raw["participant"]))
    if unknown or not set(muscles) <= set(raw.columns):
        raise ValueError(f"hbmep_rat: unknown subject(s) {unknown} or muscle(s) {sorted(set(muscles) - set(raw.columns))}; "
                         f"the file has {sorted(raw['participant'].unique())}.")
    raw = raw[raw["participant"].isin(subjects)]                                     # [N_raw, 44]
    sweep = raw if pulse_duration_ms is None else raw[np.isclose(raw["pulse_duration"], pulse_duration_ms)]
    valid = np.all([sweep[c] == v for c, v in _VALID_ROW.items()], axis=0)
    df = sweep[valid].sort_values(["participant", "time_pulse"]).copy()
    df["order"] = df.groupby("participant").cumcount().astype(float)   # delivery index within the rat (both kinds)
    seg, lat = _contacts(df)
    keep = np.isfinite(seg).sum(axis=1) == _N_CONTACTS[configuration]
    df, seg, lat = df[keep].copy(), seg[keep], lat[keep]
    if configuration == "monopolar":
        df["condition"], df["segment"], df["laterality"] = "monopolar", seg[:, 1], lat[:, 1]
    else:
        df["condition"], df["segment"] = _orientation(seg, lat), seg.min(axis=1)
    axes = [a.name for a in AXES[configuration]]
    point = ["condition"] + axes[1:]
    if len(df[point].drop_duplicates()) != df["compound_position"].nunique():
        raise ValueError(f"hbmep_rat: two {configuration} contact configurations share a {point} point.")
    df["trial"] = df.groupby(["participant", "condition", "pulse_amplitude"] + axes[1:]).cumcount()
    long = df.rename(columns={"participant": "subject", "pulse_amplitude": "amplitude", "time_pulse": "time_s"}).melt(
        id_vars=["subject", "condition", *axes, "trial", "order", "time_s"],
        value_vars=list(muscles), var_name="channel", value_name="response")
    return from_arrays(_SOURCE_ID, file_stamp(path), AXES[configuration], "EMG AUC", "file units",
                       long.to_dict("records"), notes={
        "configuration": configuration, "muscles": list(muscles), "pulse_duration_ms": pulse_duration_ms,
        "rows_dropped_pulse_duration": int(len(raw) - len(sweep)), "rows_dropped_invalid": int((~valid).sum()),
        "rows_other_configuration": int((~keep).sum()),
        "position": ("active contact (segment, laterality)" if configuration == "monopolar"
                     else "rostral contact segment; condition = pair orientation"),
        "order": "delivery index within the rat, counted over both configurations",
        "design": "ascending amplitude steps, positions shuffled within a step; one trial per site; order ~ amplitude",
        "unused": "bank_check, charge_param_error, constant pulse parameters (0.5 Hz, 1 pulse, run 1)"})
