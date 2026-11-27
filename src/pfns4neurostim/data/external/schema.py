"""``BedTrials``: the one long trial table every BED loader returns.

Each row is one trial (one stimulation, one recorded channel)::

    subject | condition | channel | <axis 1> ... <axis D> | trial | order | time_s | response

* ``subject``, ``condition``, ``channel`` are strings. ``condition`` holds the unordered labels a dataset carries
  (electrode configuration, site group, cuff, laterality), joined into one key; ``""`` when there are none.
* one column per **metric** axis (coordinates: amplitude, pulse width, frequency, position), float;
* ``trial`` is the repetition index within its site; ``order`` the delivery order within the subject and
  condition, and ``time_s`` the delivery time. Both may be NaN, and only they may: some datasets do not record
  delivery order, and the screening then reports the order view as not applicable instead of inventing one.
* ``response`` is the declared primary outcome, finite.

A *site* is one (subject, condition, channel, axis values) cell. Axis metadata (unit, declared levels) lives in
:class:`AxisSpec`; the cohort stamp follows the convention of ``data/loaders/rat_5d.py``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

__all__ = ["AxisSpec", "BedTrials", "KEY_COLUMNS", "from_arrays", "load_trials", "save_trials"]

#: Identity columns of a site, in order (axis columns follow).
KEY_COLUMNS: tuple[str, ...] = ("subject", "condition", "channel")
_TRIAL_COLUMNS: tuple[str, ...] = ("trial", "order", "time_s", "response")
_TRIALS_FILE: str = "trials.csv"
_META_FILE: str = "bed_trials.yaml"


@dataclass(frozen=True)
class AxisSpec:
    """One metric stimulation axis.

    Attributes:
        name: Column name (snake case, e.g. ``'pulse_width'``).
        unit: Physical unit (``'us'``, ``'Hz'``, ``'uA'``, ``'% MSO'``).
        label: Axis label for figures, with the unit (``'Pulse width (us)'``).
        levels: Declared levels, when the design fixes them; ``None`` takes the observed values.
    """

    name: str
    unit: str
    label: str
    levels: tuple[float, ...] | None = None


@dataclass
class BedTrials:
    """A validated long trial table plus its axis metadata.

    Attributes:
        source_id: Source-record id (``configs/bed_sources/<id>.yaml``) or loader name.
        cohort: Stamp of the raw files the table came from.
        axes: Metric axes, in column order.
        response_name: Name of the primary outcome (``'peak EMG'``, ``'MEP peak-to-peak'``).
        response_unit: Its unit.
        trials: The table.
        notes: Free-form provenance (selection rules, declared choices).
    """

    source_id: str
    cohort: str
    axes: tuple[AxisSpec, ...]
    response_name: str
    response_unit: str
    trials: pd.DataFrame
    notes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.trials = self.trials.reset_index(drop=True)
        self.validate()

    @property
    def axis_names(self) -> list[str]:
        """Metric axis column names."""
        return [a.name for a in self.axes]

    @property
    def site_columns(self) -> list[str]:
        """Columns that identify a site."""
        return [*KEY_COLUMNS, *self.axis_names]

    def axis(self, name: str) -> AxisSpec:
        """Return one axis by name."""
        for a in self.axes:
            if a.name == name:
                return a
        raise KeyError(f"{self.source_id}: no axis {name!r}; axes are {self.axis_names}.")

    def levels(self, name: str) -> np.ndarray:
        """Declared levels of an axis, or its observed unique values."""
        spec = self.axis(name)
        if spec.levels is not None:
            return np.asarray(spec.levels, dtype=np.float64)
        return np.sort(self.trials[name].unique().astype(np.float64))

    @property
    def response_label(self) -> str:
        """Figure label of the response."""
        return f"{self.response_name} ({self.response_unit})" if self.response_unit else self.response_name

    def validate(self) -> None:
        """Check the schema, fail fast on anything a screening view would silently mis-read.

        Raises:
            ValueError: On a missing or extra column, a duplicate site trial, a non-finite axis value, a value
                outside the declared levels, or an empty table.
            RuntimeError: On a non-finite response.
        """
        df = self.trials
        if df.empty:
            raise ValueError(f"{self.source_id}: empty trial table.")
        names = self.axis_names
        if len(set(names)) != len(names):
            raise ValueError(f"{self.source_id}: duplicate axis names {names}.")
        expected = [*KEY_COLUMNS, *names, *_TRIAL_COLUMNS]
        missing = [c for c in expected if c not in df.columns]
        extra = [c for c in df.columns if c not in expected]
        if missing or extra:
            raise ValueError(f"{self.source_id}: columns missing {missing}, unexpected {extra}; expected {expected}.")
        for c in KEY_COLUMNS:
            if df[c].isna().any():
                raise ValueError(f"{self.source_id}: column {c!r} has missing values.")
        for name in names:
            vals = df[name].to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(f"{self.source_id}: axis {name!r} has non-finite values.")
            declared = self.axis(name).levels
            if declared is not None:
                off = ~np.isin(np.round(vals, 9), np.round(np.asarray(declared, dtype=np.float64), 9))
                if off.any():
                    raise ValueError(f"{self.source_id}: axis {name!r} has values outside its declared levels, "
                                     f"e.g. {vals[off][:3].tolist()}.")
        resp = df["response"].to_numpy(dtype=np.float64)
        if not np.isfinite(resp).all():
            raise RuntimeError(f"{self.source_id}: {int((~np.isfinite(resp)).sum())} non-finite response(s).")
        dup = df.duplicated(subset=[*self.site_columns, "trial"])
        if dup.any():
            raise ValueError(f"{self.source_id}: {int(dup.sum())} duplicate (site, trial) row(s).")

    def subset(self, **equal: Any) -> "BedTrials":
        """Rows whose columns equal the given values (e.g. ``subject='0', channel='ECR'``)."""
        mask = np.ones(len(self.trials), dtype=bool)
        for col, value in equal.items():
            mask &= (self.trials[col] == value).to_numpy()
        return BedTrials(self.source_id, self.cohort, self.axes, self.response_name, self.response_unit,
                         self.trials.loc[mask].copy(), dict(self.notes))

    def trial_bank(self, subject: str, condition: str, channel: str) -> tuple[pd.DataFrame, np.ndarray]:
        """The [N, R] trial bank of one (subject, condition, channel), NaN-padded.

        Args:
            subject: Subject.
            condition: Condition key.
            channel: Channel.

        Returns:
            ``(sites, Y)``: the N site coordinates (one row per site, axis columns) and the bank, shape [N, R],
            where R is the largest trial count of any site.
        """
        df = self.trials[(self.trials["subject"] == subject) & (self.trials["condition"] == condition)
                         & (self.trials["channel"] == channel)]
        if df.empty:
            raise KeyError(f"{self.source_id}: no trials for {(subject, condition, channel)}.")
        grouped = df.groupby(self.axis_names, sort=True)["response"]
        sites = grouped.size().reset_index()[self.axis_names]
        R = int(grouped.size().max())
        Y = np.full((len(sites), R), np.nan, dtype=np.float64)       # [N, R]
        for i, (_, vals) in enumerate(grouped):
            Y[i, : len(vals)] = vals.to_numpy(dtype=np.float64)
        return sites, Y


def save_trials(bt: BedTrials, directory: str) -> list[str]:
    """Write ``trials.csv`` and ``bed_trials.yaml`` into a directory.

    Args:
        bt: Table to write.
        directory: Output directory (created).

    Returns:
        Written paths.
    """
    os.makedirs(directory, exist_ok=True)
    tpath = os.path.join(directory, _TRIALS_FILE)
    mpath = os.path.join(directory, _META_FILE)
    bt.trials.to_csv(tpath, index=False)
    meta = {"source_id": bt.source_id, "cohort": bt.cohort, "response_name": bt.response_name,
            "response_unit": bt.response_unit, "notes": bt.notes,
            "axes": [{"name": a.name, "unit": a.unit, "label": a.label,
                      "levels": None if a.levels is None else [float(v) for v in a.levels]} for a in bt.axes]}
    with open(mpath, "w", encoding="utf-8") as handle:
        yaml.safe_dump(meta, handle, sort_keys=False, allow_unicode=True)
    return [tpath, mpath]


def load_trials(directory: str) -> BedTrials:
    """Read a table written by :func:`save_trials` (validated on load).

    Args:
        directory: Directory holding ``trials.csv`` and ``bed_trials.yaml``.

    Returns:
        The table.
    """
    with open(os.path.join(directory, _META_FILE), "r", encoding="utf-8") as handle:
        meta = yaml.safe_load(handle)
    df = pd.read_csv(os.path.join(directory, _TRIALS_FILE), dtype={c: str for c in KEY_COLUMNS},
                     keep_default_na=False, na_values={"order": [""], "time_s": [""]})
    axes = tuple(AxisSpec(a["name"], a["unit"], a["label"], None if a["levels"] is None else tuple(a["levels"]))
                 for a in meta["axes"])
    return BedTrials(meta["source_id"], meta["cohort"], axes, meta["response_name"], meta["response_unit"], df,
                     dict(meta.get("notes") or {}))


def from_arrays(source_id: str, cohort: str, axes: Sequence[AxisSpec], response_name: str, response_unit: str,
                rows: Sequence[dict[str, Any]], notes: dict[str, Any] | None = None) -> BedTrials:
    """Build a table from row dicts, filling ``order`` / ``time_s`` with NaN where absent.

    Args:
        source_id: Source id.
        cohort: Cohort stamp.
        axes: Metric axes.
        response_name: Outcome name.
        response_unit: Outcome unit.
        rows: One dict per trial.
        notes: Provenance.

    Returns:
        The validated table.
    """
    df = pd.DataFrame(list(rows))
    for col in ("order", "time_s"):
        if col not in df.columns:
            df[col] = np.nan
    if "condition" not in df.columns:
        df["condition"] = ""
    df = df[[*KEY_COLUMNS, *[a.name for a in axes], *_TRIAL_COLUMNS]]
    return BedTrials(source_id, cohort, tuple(axes), response_name, response_unit, df, dict(notes or {}))
