"""SPARC 9 (Ward et al., left vagal stimulus pulse parameters in rat) as a :class:`BedTrials` table.

Each session sweeps stimulus current x pulse width on one stimulation site and records vagal CNAP and / or gastric
EMG. The sweep has two axes, so this is a low-dimensional candidate (Hyp D, task plan Step 12).

**What is verified (metadata stage, 2026-11-25).** ``manifest.json`` lists 48 sessions (96 ``.mat`` files, derived +
ephys per session) under four group folders, and ``subject.csv`` holds 35 records, one per ``sub-`` folder: the 13
hotspot records hold two sessions each (``ses-*_AntStim_ParPyl``, ``ses-*_FSStim_ParGC``). The loader takes the
**record as the subject**: animal numbers recur across groups, so pooling records into animals is not verified.
Discovery (:func:`discover_sessions`) needs only the metadata stage.

**The ``.mat`` files (read 2026-11-25, one probe session per group).** They are MATLAB v7.3 (HDF5), read with
``h5py``. The derived file holds the curators' stimulus-response surfaces. Every session sweeps 7 currents x 4 pulse
widths (0.1-0.8 ms). The current range is 0-1.2 mA, or 0-0.6 mA in the hotspot group. Each combination is delivered
**once**, so there is one trial per site. Read here:

* ``Ist_mat`` / ``tst_mat``: the current (mA) and pulse width (ms) of each surface cell (same shape as the surfaces).
* the surfaces named in ``fields["responses"]``: ``Vemg_mV_mat`` (mean antral EMG during the train, mV) and the
  CNAP areas per fibre class ``AUCmat_{Ab,Ag,Ad,B,C}`` (the curators' plot script labels them uV s).
* ``Ist`` / ``tst``: current and pulse width of each stimulation in delivery order (randomised). ``order`` is the
  position of a cell's combination in this sequence.

Field names are config keys and read in exactly one function, :func:`read_session_mat`. A missing field raises,
listing what the file holds. The ephys file (averaged CNAP traces) is not read.

**Declared choices** (arguments, none picked from responses):

* The group label (``10 Hz Left Cervical VNS``) is parsed by the ``group_pattern`` argument into a stimulation
  **frequency** (an axis, Hz) and a stimulation **site** (the condition; ``site_names`` renames it, e.g. ``Left
  Cervical VNS`` -> ``cervical``). The hotspot sessions add their site (antrum / forestomach) to ``condition``.
  Frequency is fixed within a session, so it varies **between subjects only**: every (subject, condition, channel)
  has one frequency level, and its D1 coverage counts one level on that axis (user, 2026-11-26).
* Axes: ``current``, ``pulse_width``, ``frequency``. Channels: the keys of ``fields["responses"]``.
* ``time_s`` is unknown (NaN). The response unit is mixed across channels (EMG mV, CNAP AUC uV s); it is stated
  per channel in ``response_unit``.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import h5py

from ..external.fetch import long_path, raw_dir
from ..external.schema import AxisSpec, BedTrials, from_arrays

__all__ = ["COHORT", "FIELD_KEYS", "Session", "discover_sessions", "load_sparc9", "read_session_mat"]

#: Cohort stamp: Pennsieve dataset 9, version 4 (published 2020-02-25).
COHORT: str = "sparc9-v4-2020-02-25"
_SOURCE_ID: str = "sparc9"
#: Manifest folder of the derived files (the only ones read) and the two folders every session has.
_DERIVED: str = "derivatives"
_SESSION_FOLDERS: frozenset[str] = frozenset({"derivatives", "ephys"})
#: Keys of the ``fields`` argument.
FIELD_KEYS: frozenset[str] = frozenset({"current", "pulse_width", "delivery_current", "delivery_pulse_width",
                                        "responses"})
#: Decimals the axis values are rounded to, so the same combination is one site across sessions and files.
_AXIS_DECIMALS: int = 6
_MANIFEST_FILE: str = "manifest.json"
_SUBJECT_FILE: str = os.path.join("metadata", "records", "subject.csv")
_PATH_RE = re.compile(r"^files/primary/(?P<group>[^/]+)/(?P<sub>sub-[^/]+)/(?:(?P<ses>ses-[^/]+)/)?"
                      r"(?P<kind>derivatives|ephys)/[^/]+_(?:derived|ephys)_data\.mat$")
_GROUP_SUFFIX_RE = re.compile(r" Parameter Sweep$")
_SESSION_SITE_RE = re.compile(r"Hz_(?P<site>.+)$")
#: The one subject folder whose name differs from its ``subject.csv`` record (word order of the site suffix).
_FOLDER_TO_RECORD: dict[str, str] = {"sub-SA2p1_3_SPARC_LcVNS_10Hz": "sub-SA2p1_3_SPARC_10Hz_LcVNS"}


@dataclass(frozen=True)
class Session:
    """One stimulation session of the manifest.

    Attributes:
        subject: Subject record id without the ``sub-`` prefix (``SA2p1_1_SPARC_10Hz_LcVNS``).
        group: Group folder label (``10 Hz Left Cervical VNS``).
        site: Session site for the hotspot group (``AntStim_ParPyl``), else ``""``.
        files: Repository path of each ``.mat`` by manifest folder (``derivatives`` / ``ephys``).
    """

    subject: str
    group: str
    site: str
    files: Mapping[str, str]

    @property
    def id(self) -> str:
        """Session id: the subject record, plus ``/<site>`` for a hotspot session."""
        return f"{self.subject}/{self.site}" if self.site else self.subject

    def parse_group(self, group_pattern: str, site_names: Mapping[str, str]) -> tuple[float, str]:
        """Stimulation frequency and condition key of this session, from its group label.

        Args:
            group_pattern: Regular expression with named groups ``frequency`` (Hz, a number) and ``site``.
            site_names: ``{site label: condition name}``; a site without an entry keeps its label.

        Returns:
            ``(frequency in Hz, condition)``; the condition is the site name, plus ``/ <session site>`` for a hotspot
            session.

        Raises:
            ValueError: If the group label does not match the pattern.
        """
        m = re.match(group_pattern, self.group)
        if m is None or not {"frequency", "site"} <= set(m.groupdict()):
            raise ValueError(f"group {self.group!r} does not match group_pattern {group_pattern!r} (needs named "
                             f"groups 'frequency' and 'site').")
        site = site_names.get(m["site"], m["site"])
        return float(m["frequency"]), f"{site} / {self.site}" if self.site else site


def discover_sessions(metadata_dir: str) -> list[Session]:
    """List the sessions of the dataset from the downloaded metadata stage.

    Args:
        metadata_dir: ``<data_root>/external/sparc9/raw/metadata`` (holds ``manifest.json`` and ``metadata/``).

    Returns:
        Sessions sorted by id, each with its derived and ephys ``.mat`` path.

    Raises:
        ValueError: If a subject folder has no ``subject.csv`` record, a record has no folder, or a session lacks
            its derived or ephys file.
    """
    with open(os.path.join(metadata_dir, _MANIFEST_FILE), "r", encoding="utf-8") as handle:
        paths = [f["path"] for f in json.load(handle)["files"]]
    records = set(pd.read_csv(os.path.join(metadata_dir, _SUBJECT_FILE), dtype=str)["localId"])
    found: dict[tuple[str, str, str], dict[str, str]] = {}
    for path in paths:
        m = _PATH_RE.match(path)
        if m:
            found.setdefault((m["group"], m["sub"], m["ses"] or ""), {})[m["kind"]] = path
    folders = {sub for _, sub, _ in found}
    unmatched = sorted(f for f in folders if _FOLDER_TO_RECORD.get(f, f) not in records)
    orphans = sorted(records - {_FOLDER_TO_RECORD.get(f, f) for f in folders})
    if unmatched or orphans:
        raise ValueError(f"subject folders without a subject.csv record: {unmatched}; records without a folder: "
                         f"{orphans}.")
    sessions = []
    for (group, sub, ses), files in found.items():
        if set(files) != _SESSION_FOLDERS:
            raise ValueError(f"{sub}/{ses}: expected {sorted(_SESSION_FOLDERS)} files, found {sorted(files)}.")
        record = _FOLDER_TO_RECORD.get(sub, sub)[len("sub-"):]
        site = _SESSION_SITE_RE.search(ses)["site"] if ses else ""
        sessions.append(Session(record, _GROUP_SUFFIX_RE.sub("", group), site, files))
    return sorted(sessions, key=lambda s: s.id)


def _field(h5: h5py.File, name: str, path: str) -> np.ndarray:
    """A numeric variable as a float array in HDF5 axis order (MATLAB's transposed), or raise listing the file."""
    if name not in h5 or not isinstance(h5[name], h5py.Dataset):
        held = sorted(f"{k}{h5[k].shape}" for k in h5 if isinstance(h5[k], h5py.Dataset))
        raise KeyError(f"{path}: no variable {name!r}; the file holds: {held}.")
    return np.asarray(h5[name][()], dtype=np.float64)


def read_session_mat(path: str, fields: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                      dict[str, np.ndarray]]:
    """Read one derived ``.mat`` (MATLAB v7.3): the only place that knows its variable names and shapes.

    Args:
        path: Derived ``.mat`` file.
        fields: ``current`` / ``pulse_width``: cell coordinate matrices; ``delivery_current`` /
            ``delivery_pulse_width``: per-stimulation vectors in delivery order; ``responses``: ``{channel: surface
            matrix}`` (see the module docstring).

    Returns:
        ``(current [N], pulse_width [N], order [N], {channel: response [N]})``, one entry per surface cell; ``order``
        is the cell's position in the delivery sequence.

    Raises:
        KeyError: If a declared variable is missing (the message lists the variables present).
        ValueError: If shapes differ, or the delivery sequence does not hold each cell's combination exactly once.
        RuntimeError: If any value is non-finite.
    """
    with h5py.File(path, "r") as h5:
        cur = _field(h5, str(fields["current"]), path)                                   # [I, P]
        pw = _field(h5, str(fields["pulse_width"]), path)                                # [I, P]
        resp = {ch: _field(h5, str(v), path) for ch, v in fields["responses"].items()}   # {ch: [I, P]}
        seq_cur = _field(h5, str(fields["delivery_current"]), path).ravel()             # [S]
        seq_pw = _field(h5, str(fields["delivery_pulse_width"]), path).ravel()          # [S]
    shapes = {"current": cur.shape, "pulse_width": pw.shape, **{ch: r.shape for ch, r in resp.items()}}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"{path}: surface shapes differ: {shapes}.")
    for name, arr in {"current": cur, "pulse_width": pw, "delivery_current": seq_cur,
                      "delivery_pulse_width": seq_pw, **resp}.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"{path}: {int((~np.isfinite(arr)).sum())} non-finite value(s) in {name!r}.")
    cur, pw = np.round(cur.ravel(), _AXIS_DECIMALS), np.round(pw.ravel(), _AXIS_DECIMALS)    # [N]
    seq = list(zip(np.round(seq_cur, _AXIS_DECIMALS).tolist(), np.round(seq_pw, _AXIS_DECIMALS).tolist()))
    position = {pair: k for k, pair in enumerate(seq)}
    cells = list(zip(cur.tolist(), pw.tolist()))
    if len(position) != len(seq) or sorted(cells) != sorted(seq):
        raise ValueError(f"{path}: the delivery sequence ({len(seq)} stimulations, {len(position)} distinct) does not "
                         f"hold each of the {len(cells)} surface cells exactly once.")
    order = np.array([position[c] for c in cells], dtype=np.float64)                    # [N]
    return cur, pw, order, {ch: r.ravel() for ch, r in resp.items()}


def load_sparc9(data_root: str, fields: Mapping[str, Any], response_name: str, response_unit: str,
                current_unit: str, pulse_width_unit: str, frequency_unit: str, group_pattern: str,
                site_names: Mapping[str, str], stage: str, groups: Sequence[str] | None,
                sessions: Sequence[str] | None) -> BedTrials:
    """Load the selected SPARC 9 sessions as one trial table.

    Args:
        data_root: Data root (holds ``external/sparc9/raw/<stage>/``).
        fields: Variable names in the derived ``.mat`` (see :func:`read_session_mat`).
        response_name: Name of the outcome.
        response_unit: Its unit (per channel when channels differ).
        current_unit: Unit of the current axis.
        pulse_width_unit: Unit of the pulse-width axis.
        frequency_unit: Unit of the frequency axis.
        group_pattern: Regex with named groups ``frequency`` and ``site`` that splits a group label
            (:meth:`Session.parse_group`).
        site_names: ``{site label: condition name}`` (:meth:`Session.parse_group`).
        stage: Fetch stage holding the ``.mat`` files (``primary``, or ``probe`` for one session per group).
        groups: Group labels to keep (``Session.group``), or ``None`` for all.
        sessions: Session ids to keep (``Session.id``), or ``None`` for all.

    Returns:
        The trial table: one condition per stimulation site (and hotspot site), a ``frequency`` axis parsed
        from the group label, one channel per response surface.

    Raises:
        FileNotFoundError: If a selected session's derived file is not in the stage directory.
        ValueError: If ``fields`` has missing / unknown keys or the selection is empty.
    """
    if set(fields) != FIELD_KEYS:
        raise ValueError(f"fields keys {sorted(fields)}, expected {sorted(FIELD_KEYS)}.")
    chosen = [s for s in discover_sessions(raw_dir(data_root, _SOURCE_ID, "metadata"))
              if (groups is None or s.group in groups) and (sessions is None or s.id in sessions)]
    if not chosen:
        raise ValueError(f"No session matches groups={groups}, sessions={sessions}.")
    stage_dir = raw_dir(data_root, _SOURCE_ID, stage)
    paths = {s.id: long_path(os.path.join(stage_dir, *s.files[_DERIVED].split("/"))) for s in chosen}
    missing = [i for i, p in paths.items() if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(chosen)} selected session file(s) not downloaded under "
                                f"{stage_dir} (stage {stage!r}); restrict `sessions` / `groups` or "
                                f"fetch the stage. Missing session ids: {missing[:10]}.")
    rows: list[dict[str, Any]] = []
    for s in chosen:
        frequency, condition = s.parse_group(group_pattern, site_names)
        cur, pw, order, resp = read_session_mat(paths[s.id], fields)
        for channel, y in resp.items():
            for i in range(len(y)):
                rows.append({"subject": s.subject, "condition": condition, "channel": channel,
                             "current": cur[i], "pulse_width": pw[i], "frequency": frequency, "trial": 0,
                             "order": order[i], "time_s": np.nan, "response": y[i]})
    axes = (AxisSpec("current", current_unit, f"Current ({current_unit})"),
            AxisSpec("pulse_width", pulse_width_unit, f"Pulse width ({pulse_width_unit})"),
            AxisSpec("frequency", frequency_unit, f"Frequency ({frequency_unit})"))
    return from_arrays(_SOURCE_ID, COHORT, axes, response_name, response_unit, rows,
                       notes={"fields": dict(fields), "stage": stage, "n_sessions": len(chosen),
                              "subject": "subject.csv record (animal identity across records unverified)",
                              "order": "position in the delivery sequence", "trials": "one per cell",
                              "frequency": "parsed from the group label; fixed per session (between-subject)"})
