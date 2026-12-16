"""NINDS TMS input-output curves (Sarkar et al., Hallett lab) as a :class:`BedTrials` table, one muscle group per run.

Source record ``configs/bed_sources/ninds_tms.yaml``. MEPs of healthy adults, single pulses at the motor hotspot,
intensities in % MSO, one muscle group per archive (APB or ADM). Each run reads one archive; the recordings are CED
Signal files (``.cfs``, read by :mod:`~pfns4neurostim.data.external.cfs`), grouped into **families** declared in the
config and matched on the file stem. Everything a family needs is a config key:

* ``intensity_variables``: frame variables that may hold the intensity; the **first one that varies** across the
  file's frames is used (some ADM files store it in ``Power A``, others in ``Power B``). Intensity =
  ``intensity_offset + intensity_scale * value``.
* ``time_variable``: frame time (s), or null.
* the MEP window, either fixed (``stimulus_ms`` + ``window_ms`` after it) or, with ``stimulus_ms: null``, the
  **lab's own window**: cursors 1 and 2 of the file's ``.sgrx`` view file (absolute sweep times). A file without
  that cursor pair is skipped and listed in the notes.
* ``stimulus_candidates_ms``: null when every sweep of the file holds its pulse at the same time (the window above).
  Otherwise the times at which a pulse can occur; the **first** is the one the window above is declared for. Each
  sweep is assigned the candidate whose region ``[candidate - one sample, candidate + window end - first candidate]``
  holds its steepest sample (the stimulus artifact or the MEP rise), and the window is shifted by (candidate - first).
  Overlapping regions or a tie raise. Needed for the ADM ``NT4_HV`` files (2026-11-26): their 10 s sweeps hold the
  pulse at 5000 ms in about half of the pulses and near 0 ms in the other half; the lab cursors (about 5010-5150 ms)
  only see the first half, which looked like all-or-none responses and a split-half reliability of about 0.5.

**APB archive (read 2026-11-25).** 34 people; 26 ``.cfs`` recordings, 8 people with only a lab amplitude table
(``.txt``, never read). NT05 / NT05a / NT05b (19): 5 kHz, 200 ms sweeps, stimulus at 100 ms (steepest low-intensity
sample at 100.2 ms in every file), ``Power A``, randomised, 66-67 pulses. TW1A (7): 2 kHz, 5 s sweeps, stimulus at
1900 ms, no intensity variable: ``State`` 1..17 in ascending triples, mapped to 20-100 % MSO (15 + 5 * State), an
**inference** from the TW1A08-15 amplitude tables. Window 10-55 ms after the stimulus (the lab's NT cursors:
109.5-155 ms); at the lowest intensity its peak-to-peak equals the pre-stimulus noise.

**ADM archive (read 2026-11-25).** 50 recordings, every one with an ``.sgrx`` view. 42 "IOC" files: 5 kHz, 4 s sweeps,
stimulus near 2050 ms (2100 ms in some), ``Power A`` or ``Power B``, randomised, about 60 pulses, a few sham pulses at
0 % MSO. 8 NT4_HV files: 10 s sweeps, stimulus near 5000 ms, ``Power A`` 20-100 %. The stimulus time moves between
files, so the lab's cursors give the window. Six IOC files show no ADM response at any intensity; they stay in the
table (a flat curve is data) and the screening shows them.

Table layout (one row per pulse and channel): ``subject`` = ``<muscle group>_<file stem>`` (spaces removed),
``condition`` = the family pattern's ``study`` group (upper-cased), or the family name when the pattern has none.
``channel`` = recorded muscle, axis ``intensity`` (% MSO), ``trial`` = repetition at that level in delivery
order, ``order`` = frame index. The response is in mV of EMG: the headers say V, recorded after an
amplifier gain of 1000 (the release's README.txt, read 2026-12-15).
"""
from __future__ import annotations

import os
import re
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from ..external.cfs import read_cfs
from ..external.fetch import file_stamp, raw_dir, safe_extract
from ..external.schema import AxisSpec, BedTrials, from_arrays

__all__ = ["frame_stimulus_index", "load_ninds_tms", "mep_peak_to_peak", "sgrx_window_s", "trial_rows"]

_SOURCE_ID: str = "ninds_tms"
_EXTRACT_DIR: tuple[str, ...] = ("external", _SOURCE_ID, "extracted")
_RECORDING_SUFFIX: str = ".cfs"
_VIEW_SUFFIX: str = ".sgrx"                 # CED Signal view file holding the lab's cursors
_TABLE_SUFFIX: str = ".txt"                 # lab amplitude tables: counted, never read
_WINDOW_CURSORS: tuple[str, str] = ("1", "2")
_FAMILY_KEYS: frozenset[str] = frozenset({"pattern", "intensity_variables", "intensity_offset", "intensity_scale",
                                          "time_variable", "stimulus_ms", "window_ms", "stimulus_candidates_ms"})
_CURSOR_RE = re.compile(r'<VCur id="(?P<id>\d+)"[^>]*?\sPos="(?P<pos>[-0-9.eE+]+)"')


def mep_peak_to_peak(sweeps: np.ndarray, fs_hz: float, sweep_start_ms: float,
                     window_ms: tuple[float, float]) -> np.ndarray:
    """Peak-to-peak EMG amplitude of each sweep inside a window.

    Args:
        sweeps: EMG sweeps, shape [P, T], in file units.
        fs_hz: Sampling rate (Hz).
        sweep_start_ms: Time of the first sample on the window's time axis (ms).
        window_ms: ``(start, end)`` of the window on that axis (ms); end exclusive.

    Returns:
        Peak-to-peak per sweep, shape [P].

    Raises:
        RuntimeError: On a non-finite sample.
        ValueError: If the window does not lie inside the sweep.
    """
    if not np.isfinite(sweeps).all():
        raise RuntimeError(f"{int((~np.isfinite(sweeps)).sum())} non-finite EMG sample(s).")
    first, last = (int(round((t - sweep_start_ms) * fs_hz / 1000.0)) for t in window_ms)
    if not 0 <= first < last <= sweeps.shape[1]:
        raise ValueError(f"window {tuple(window_ms)} ms = samples [{first}, {last}) is outside the sweep of "
                         f"{sweeps.shape[1]} samples starting at {sweep_start_ms} ms (fs {fs_hz} Hz).")
    seg = sweeps[:, first:last]                                                # [P, W]
    return seg.max(axis=1) - seg.min(axis=1)                                   # [P]


def frame_stimulus_index(sweeps: np.ndarray, fs_hz: float, sweep_start_ms: float, candidates_ms: Sequence[float],
                         span_ms: float) -> np.ndarray:
    """Which candidate stimulus time each sweep holds: the candidate whose region has the steepest sample.

    The region of a candidate ``c`` is ``[c - one sample, c + span_ms]`` (the stimulus artifact and the MEP). Samples
    outside every region (a movement burst, say) do not count.

    Args:
        sweeps: EMG sweeps, shape [P, T], in file units.
        fs_hz: Sampling rate (Hz).
        sweep_start_ms: Time of the first sample on the sweep's time axis (ms).
        candidates_ms: Possible stimulus times on that axis (ms), shape [K].
        span_ms: Length of a candidate's region after it (ms): the MEP window end relative to the stimulus.

    Returns:
        Index into ``candidates_ms`` per sweep, shape [P].

    Raises:
        ValueError: If two regions overlap, a region leaves the sweep, or a sweep's two steepest regions tie.
    """
    step_ms = 1000.0 / fs_hz
    steps = np.abs(np.diff(sweeps, axis=1))                                         # [P, T-1] |slope| per sample step
    cand = np.sort(np.asarray(candidates_ms, dtype=np.float64))                     # [K]
    lo = np.round((cand - step_ms - sweep_start_ms) / step_ms).astype(int)          # [K] first step index of each region
    hi = np.round((cand + span_ms - sweep_start_ms) / step_ms).astype(int)          # [K] one past the last
    if (lo < 0).any() or (hi > steps.shape[1]).any() or (lo[1:] < hi[:-1]).any():
        raise ValueError(f"stimulus regions {list(zip(lo.tolist(), hi.tolist()))} (sample steps) overlap or leave the "
                         f"{steps.shape[1]}-step sweep; candidates {cand.tolist()} ms, span {span_ms:g} ms.")
    score = np.stack([steps[:, a:z].max(axis=1) for a, z in zip(lo, hi)], axis=1)   # [P, K] steepest sample per region
    top2 = np.sort(score, axis=1)[:, -2:]                                           # [P, 2]
    if (top2[:, 0] == top2[:, 1]).any():
        raise ValueError(f"{int((top2[:, 0] == top2[:, 1]).sum())} sweep(s) have no steepest region: two stimulus "
                         f"candidates in {cand.tolist()} ms tie.")
    order = np.argsort(np.asarray(candidates_ms, dtype=np.float64))                 # [K] sorted position -> input index
    return order[score.argmax(axis=1)]                                              # [P]


def sgrx_window_s(text: str) -> tuple[float, float] | None:
    """The lab's MEP window from a ``.sgrx`` view: cursors 1 and 2 (s, sorted), or None without both."""
    pos = {m["id"]: float(m["pos"]) for m in _CURSOR_RE.finditer(text)}
    if not all(c in pos for c in _WINDOW_CURSORS):
        return None
    a, b = sorted(pos[c] for c in _WINDOW_CURSORS)
    return (a, b) if b > a else None


def trial_rows(subject: str, condition: str, channel: str, response: np.ndarray, intensity: np.ndarray,
               time_s: np.ndarray) -> list[dict[str, Any]]:
    """Table rows of one person and channel: one per pulse, in delivery order.

    Args:
        subject: Subject key.
        condition: Condition key (the study).
        channel: Recorded muscle.
        response: Peak-to-peak per pulse, shape [P].
        intensity: Intensity per pulse (% MSO), shape [P].
        time_s: Frame time per pulse (s, NaN when unknown), shape [P].

    Returns:
        One dict per pulse; ``trial`` counts the pulses at the same intensity in delivery order.
    """
    seen: Counter[float] = Counter()
    rows: list[dict[str, Any]] = []
    for k, (level, value, t) in enumerate(zip(intensity.tolist(), response.tolist(), time_s.tolist())):
        rows.append({"subject": subject, "condition": condition, "channel": channel, "intensity": level,
                     "trial": seen[level], "order": float(k), "time_s": t, "response": value})
        seen[level] += 1
    return rows


def _read_recording(path: str, family: Mapping[str, Any], channels: Sequence[str],
                    window_abs_ms: tuple[float, float]
                    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], str, str, dict[float, int]]:
    """One ``.cfs`` file -> (intensity [P], time_s [P], {channel: peak-to-peak [P]}, unit, intensity variable, pulses per stimulus time).

    ``window_abs_ms`` is on the sweep's own time axis (ms from the frame start) and is declared for the family's
    first ``stimulus_candidates_ms`` entry (or its only stimulus time); the window moves with each sweep's stimulus.
    """
    cfs = read_cfs(path)
    if not cfs.frames:
        raise ValueError(f"{path}: no frames.")
    first = cfs.frames[0]
    missing = [c for c in channels if c not in first.signals]
    if missing:
        raise KeyError(f"{path}: no channel {missing}; waveform channels {sorted(first.signals)}.")
    candidates = [str(v) for v in family["intensity_variables"] if str(v) in first.variables]
    varying = [v for v in candidates if len({f.variables[v] for f in cfs.frames}) > 1]
    if not varying:
        raise KeyError(f"{path}: none of {list(family['intensity_variables'])} varies across frames; frame "
                       f"variables {sorted(first.variables)}.")
    var = varying[0]
    stored = np.array([f.variables[var] for f in cfs.frames], dtype=np.float64)                  # [P]
    intensity = float(family["intensity_offset"]) + float(family["intensity_scale"]) * stored   # [P]
    tvar = family["time_variable"]
    time_s = (np.array([f.variables[str(tvar)] for f in cfs.frames], dtype=np.float64) if tvar is not None
              else np.full(len(cfs.frames), np.nan))                                           # [P]
    candidates = family["stimulus_candidates_ms"]
    sweeps_by: dict[str, np.ndarray] = {}
    timing: dict[str, tuple[float, float]] = {}
    for c in channels:
        steps = {f.x_step[c] for f in cfs.frames}
        offsets = {f.x_offset[c] for f in cfs.frames}
        if len(steps) != 1 or len(offsets) != 1 or len({f.signals[c].shape for f in cfs.frames}) != 1:
            raise ValueError(f"{path}: channel {c!r} changes sampling or length across frames.")
        sweeps_by[c] = np.stack([f.signals[c] for f in cfs.frames])                              # [P, T]
        timing[c] = (1.0 / steps.pop(), offsets.pop() * 1000.0)                                  # (fs Hz, start ms)
    shift = np.zeros(len(cfs.frames))                                                            # [P] ms
    counts: dict[float, int] = {}
    if candidates is not None:
        cand = [float(v) for v in candidates]
        fs0, start0 = timing[channels[0]]
        k = frame_stimulus_index(sweeps_by[channels[0]], fs0, start0, cand, window_abs_ms[1] - cand[0])   # [P]
        shift = np.asarray(cand)[k] - cand[0]
        counts = {cand[i]: int((k == i).sum()) for i in range(len(cand))}
    response: dict[str, np.ndarray] = {}
    for c in channels:
        out = np.empty(len(cfs.frames))                                                          # [P]
        for s in np.unique(shift):
            m = shift == s                                                                       # [P] bool
            out[m] = mep_peak_to_peak(sweeps_by[c][m], timing[c][0], timing[c][1],
                                      (window_abs_ms[0] + s, window_abs_ms[1] + s))
        response[c] = out
    units = {ch.units_y for ch in cfs.channels if ch.name in channels}
    return intensity, time_s, response, "/".join(sorted(units)), var, counts


def _window(path: str, family: Mapping[str, Any]) -> tuple[float, float] | None:
    """The file's MEP window on the sweep time axis (ms): fixed, or the lab's ``.sgrx`` cursors (None if absent)."""
    if family["stimulus_ms"] is not None:
        stim = float(family["stimulus_ms"])
        return stim + float(family["window_ms"][0]), stim + float(family["window_ms"][1])
    view = os.path.splitext(path)[0] + _VIEW_SUFFIX
    if not os.path.isfile(view):
        return None
    with open(view, "r", encoding="utf-8", errors="replace") as handle:
        win = sgrx_window_s(handle.read())
    return None if win is None else (win[0] * 1000.0, win[1] * 1000.0)


def load_ninds_tms(data_root: str, stage: str, archive: str, muscle_group: str, channels: Sequence[str],
                   families: Mapping[str, Mapping[str, Any]], levels: Sequence[float], intensity_atol: float,
                   exclude: Mapping[str, str]) -> BedTrials:
    """Load the MEP input-output curves of the ``.cfs`` recordings in one archive.

    Args:
        data_root: Data root; the zip is read from ``external/ninds_tms/raw/<stage>/``.
        stage: ``bed_fetch`` stage holding the zip (``apb`` or ``primary``).
        archive: Zip file name, e.g. ``APB_musclegroup.zip``.
        muscle_group: Label of the archive's group (subject prefix), e.g. ``APB``.
        channels: Recorded muscles to read (CFS channel names).
        families: Recording family -> ``{pattern, intensity_variables, intensity_offset, intensity_scale,
            time_variable, stimulus_ms, window_ms}`` (module docstring). ``pattern`` is a case-insensitive regex
            on the file stem, optionally with a named group ``study``.
        levels: Declared intensity levels (% MSO).
        intensity_atol: Largest distance (% MSO) between a mapped intensity and its declared level.
        exclude: File stem -> reason, for recordings left out by a declared rule.

    Returns:
        The trial table: one subject per recording, one condition per study / family, one channel per muscle.

    Raises:
        ValueError: On a family with missing / unknown keys, a recording no family matches or two match, an
            intensity off the declared levels, an excluded stem that does not exist, or no usable recording.
    """
    for name, fam in families.items():
        if set(fam) != _FAMILY_KEYS:
            raise ValueError(f"family {name!r}: keys {sorted(fam)}, expected {sorted(_FAMILY_KEYS)}.")
        cand = fam["stimulus_candidates_ms"]
        if cand is not None:
            if len(cand) < 2 or len({float(v) for v in cand}) != len(cand):
                raise ValueError(f"family {name!r}: stimulus_candidates_ms needs two or more distinct times, got {list(cand)}.")
            if fam["stimulus_ms"] is not None and float(cand[0]) != float(fam["stimulus_ms"]):
                raise ValueError(f"family {name!r}: the first stimulus candidate {cand[0]} must equal stimulus_ms "
                                 f"{fam['stimulus_ms']} (the window is declared for it).")
    patterns = {name: re.compile(str(fam["pattern"]), re.IGNORECASE) for name, fam in families.items()}
    declared = np.asarray(levels, dtype=np.float64)                                          # [L]
    zip_path = os.path.join(raw_dir(data_root, _SOURCE_ID, stage), archive)
    extracted = os.path.join(data_root, *_EXTRACT_DIR, muscle_group)
    if not os.path.isdir(extracted):
        safe_extract(zip_path, extracted)
    files = sorted(os.path.join(d, n) for d, _, names in os.walk(extracted) for n in names)
    recordings = [p for p in files if p.lower().endswith(_RECORDING_SUFFIX)]
    stems = {os.path.splitext(os.path.basename(p))[0] for p in recordings}
    unknown = sorted(set(exclude) - stems)
    if unknown:
        raise ValueError(f"exclude names recordings that do not exist: {unknown}.")
    rows: list[dict[str, Any]] = []
    per_family: Counter[str] = Counter()
    used_variable: Counter[str] = Counter()
    no_window: list[str] = []
    per_time: Counter[str] = Counter()
    units: set[str] = set()
    for path in recordings:
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in exclude:
            continue
        hits = [(name, m) for name, rx in patterns.items() for m in [rx.match(stem)] if m]
        if len(hits) != 1:
            raise ValueError(f"{path}: matched families {[h[0] for h in hits]}; exactly one must match.")
        name, match = hits[0]
        window = _window(path, families[name])
        if window is None:
            no_window.append(stem)
            continue
        intensity, time_s, response, unit, var, counts = _read_recording(path, families[name], channels, window)
        nearest = declared[np.abs(intensity[:, None] - declared[None, :]).argmin(axis=1)]   # [P]
        off = np.abs(intensity - nearest) > intensity_atol
        if off.any():
            raise ValueError(f"{path}: intensities {np.unique(intensity[off])[:5].tolist()} are not within "
                             f"{intensity_atol} of a declared level.")
        study = match.groupdict().get("study")
        condition = study.upper() if study else name
        subject = muscle_group + "_" + re.sub(r"\s+", "", stem)
        for c in channels:
            rows += trial_rows(subject, condition, c, response[c], nearest, time_s)
        per_family[name] += 1
        for t_ms, n in counts.items():
            per_time[f"{name}@{t_ms:g}ms"] += n
        used_variable[var] += 1
        units.add(unit)
    if not rows:
        raise ValueError(f"{archive}: no usable {_RECORDING_SUFFIX} recording.")
    axis = AxisSpec("intensity", "% MSO", "Stimulation intensity (% MSO)", tuple(float(v) for v in declared))
    return from_arrays(_SOURCE_ID, file_stamp(zip_path), (axis,), "MEP peak-to-peak",
                       f"file units ({'/'.join(sorted(units))})", rows,
                       notes={"archive": archive, "muscle_group": muscle_group, "channels": list(channels),
                              "families": {k: dict(v) for k, v in families.items()},
                              "recordings_per_family": dict(per_family),
                              "pulses_per_stimulus_time": dict(per_time), "intensity_variable_used": dict(used_variable),
                              "excluded": dict(exclude), "skipped_no_lab_window": no_window,
                              "skipped_amplitude_tables": [os.path.basename(p) for p in files
                                                           if p.lower().endswith(_TABLE_SUFFIX)],
                              "intensity_atol": intensity_atol, "order": "frame index (delivery order)",
                              "baseline": "none (peak-to-peak)"})
