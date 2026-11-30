"""The reconstruction task: the one object the BED reconstruction module (task_plan Step 10) consumes.

A dataset-specific builder turns a screening ``BedTrials`` table into a list of :class:`ReconTask`, one per nuclear task
(SPARC 9: subject x measure x site x frequency; NINDS TMS: subject x target muscle; hbMEP: muscle x subject x contact or
pair). The reconstruction module never looks past this object, so a new dataset needs only a builder.

Ground truth is the raw recorded values (user, 2026-11-26): a site's target is the mean of its recorded responses
(the value itself when the site has one trial). No fitted curve enters the target. A builder may instead hold back
trials the design never sees and pass their per-site mean as ``truth`` (split-half ground truth of the in-house grid,
2026-11-30), so a queried site is not scored against the very trials the design drew.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["ReconTask", "RESPONSE_LABEL_KEY"]

#: Key of the response label in :attr:`ReconTask.labels`.
RESPONSE_LABEL_KEY: str = "response"


@dataclass(frozen=True)
class ReconTask:
    """One stimulation grid to reconstruct, with every recorded response per site.

    Attributes:
        task_id: Unique, path-safe identifier, e.g. ``"sparc9/cervical/<subject>/CNAP_B/10Hz"``.
        dataset: Dataset key (``sparc9``, ``ninds_tms``, ``hbmep_rat``, ...).
        axes: Stimulation axes, in the column order of ``X_sites``.
        X_sites: Site coordinates in raw units, shape [S, D] with D = len(axes); sites are unique rows.
        trials: Per site, its recorded responses in delivery order, raw units; ``len(trials) == S`` and every
            entry has at least one value.
        meta: Free-form string labels carried into the tidy output (subject, condition, channel, ...).
        labels: Figure labels with units, from the screening table's metadata: one per axis name and
            :data:`RESPONSE_LABEL_KEY` for the response. Display only: never part of a cell identity or the tidy
            output; a missing entry falls back to the style module's label.
        truth: Optional per-site ground truth in raw units, shape [S], from trials held back from ``trials`` (the
            design draws only from ``trials``). ``None``: the ground truth is the mean of ``trials``. A builder that
            sets it must put its rule in ``meta['cohort']``, which enters the cell identity.
    """

    task_id: str
    dataset: str
    axes: tuple[str, ...]
    X_sites: np.ndarray
    trials: tuple[np.ndarray, ...]
    meta: dict[str, str] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    truth: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate shapes and values (fail fast on NaN/Inf)."""
        X = np.asarray(self.X_sites, dtype=float)  # [S, D]
        if X.ndim != 2 or X.shape[1] != len(self.axes):
            raise ValueError(f"{self.task_id}: X_sites must be [S, {len(self.axes)}], got {X.shape}.")
        if len(self.trials) != X.shape[0]:
            raise ValueError(f"{self.task_id}: {len(self.trials)} trial lists for {X.shape[0]} sites.")
        if not np.all(np.isfinite(X)):
            raise ValueError(f"{self.task_id}: non-finite site coordinates.")
        unknown = set(self.labels) - {*self.axes, RESPONSE_LABEL_KEY}
        if unknown:
            raise ValueError(f"{self.task_id}: labels for unknown keys {sorted(unknown)}.")
        if len({tuple(r) for r in X}) != X.shape[0]:
            raise ValueError(f"{self.task_id}: duplicate sites in X_sites.")
        for i, t in enumerate(self.trials):
            t = np.asarray(t, dtype=float)
            if t.ndim != 1 or t.size == 0:
                raise ValueError(f"{self.task_id}: site {i} has no recorded response.")
            if not np.all(np.isfinite(t)):
                raise ValueError(f"{self.task_id}: site {i} has a non-finite response.")
        if self.truth is not None:
            truth = np.asarray(self.truth, dtype=float)                             # [S]
            if truth.shape != (X.shape[0],):
                raise ValueError(f"{self.task_id}: truth must be [{X.shape[0]}], got {truth.shape}.")
            if not np.all(np.isfinite(truth)):
                raise ValueError(f"{self.task_id}: non-finite ground truth.")

    @property
    def n_sites(self) -> int:
        """Number of sites S."""
        return int(np.asarray(self.X_sites).shape[0])

    def targets(self) -> np.ndarray:
        """Raw-value ground truth per site, shape [S]: ``truth`` when set, else the mean recorded response."""
        if self.truth is not None:
            return np.asarray(self.truth, dtype=float).copy()                       # [S]
        return np.array([float(np.mean(t)) for t in self.trials])  # [S]

    def n_trials(self) -> np.ndarray:
        """Recorded responses per site, shape [S]."""
        return np.array([len(t) for t in self.trials], dtype=int)  # [S]
