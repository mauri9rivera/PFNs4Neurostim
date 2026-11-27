"""Source records of the BED candidate datasets (``configs/bed_sources/<id>.yaml``).

A source record is the committed statement of *what* may be fetched for one dataset: where it lives, which
version, which files (by stage), under which licence, and whether it holds human data. The fetcher reads
nothing else, so a download is always traceable to a reviewed file in git.

The directory sits outside ``config.py``'s group composition (``configs/{dataset,model,acquisition}``) on
purpose: a source record is not an experiment ingredient and must never be merged into one.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import yaml

__all__ = ["DIMENSIONALITY", "EFFORTS", "REPOSITORIES", "TIERS", "AxisMeta", "Extraction", "SourceRecord", "Stage",
           "load_source", "source_path"]

#: Repositories the fetcher knows how to list (and, where verified, download from).
REPOSITORIES: tuple[str, ...] = ("pennsieve", "zenodo", "http", "local")
#: Tier scale accepted by the user on 2026-11-25 (download / visualization order only).
TIERS: tuple[str, ...] = ("S", "A", "B", "C", "D", "E", "F")
#: Licence strings that mean "not known": the fetcher refuses these without ``--licence-ok``.
UNKNOWN_LICENCES: tuple[str, ...] = ("", "unknown", "none stated")

#: Extraction effort scale (user, 2026-11-25: feasibility is the work needed to get usable trials, not a size cap).
EFFORTS: tuple[str, ...] = ("low", "medium", "high")
#: Dimensionality categories (user, 2026-11-25): >= 3 metric axes is high-dimensional and may be a sparse grid;
#: 1-2 axes is low-dimensional and should be dense along each axis. A category, never a gate.
DIMENSIONALITY: dict[str, str] = {"high": "high-dimensional (>= 3 metric axes)", "low": "low-dimensional (1-2 metric axes)"}

_REQUIRED: tuple[str, ...] = ("id", "title", "tier", "repository", "record", "landing_url", "licence",
                              "human_data", "stages")


@dataclass(frozen=True)
class Stage:
    """One fetch stage of a dataset (``metadata`` first, then ``primary``).

    Attributes:
        name: Stage name.
        paths: Repository paths to fetch. For Pennsieve a directory is listed recursively; for Zenodo and
            HTTP each entry is one file name.
    """

    name: str
    paths: tuple[str, ...]


@dataclass(frozen=True)
class AxisMeta:
    """Metadata of one stimulation axis, for the user's density judgement (no threshold is applied).

    Attributes:
        name: Axis name.
        kind: ``'metric'`` (has coordinates) or ``'categorical'`` (unordered labels; becomes a condition).
        unit: Unit (empty for categorical).
        levels: Number of distinct levels, or ``None`` when the metadata does not say.
        values: The levels or their range, as stated (e.g. ``"5-100 % MSO, step 5"``).
        provenance: Where the count comes from (``API``, ``landing page``, ``readme``, ``paper``, ``unknown``).
    """

    name: str
    kind: str
    unit: str
    levels: int | None
    values: str
    provenance: str


@dataclass(frozen=True)
class Extraction:
    """The work needed to turn the download into a trial table.

    Attributes:
        access: How the files are reached (direct HTTPS, SPARC open-data S3 per file, ...).
        format: File format and the reader it needs.
        effort: One of :data:`EFFORTS`.
        notes: What drives the effort.
    """

    access: str
    format: str
    effort: str
    notes: str


@dataclass(frozen=True)
class SourceRecord:
    """The committed source record of one dataset.

    Attributes:
        id: Dataset id (file stem of the record; directory name under ``data/external``).
        title: Human-readable title.
        tier: Accepted tier (``S`` ... ``F``).
        repository: One of :data:`REPOSITORIES`.
        record: Repository record id (Pennsieve dataset id, Zenodo record id), base URL (``http``), or a path
            relative to the data root (``local``).
        landing_url: Landing page the licence and permission were read from.
        licence: Licence as stated on the landing page.
        human_data: Whether the dataset holds data from human participants.
        stages: Fetch stages, in order.
        version: Repository version (Pennsieve), if pinned.
        permission_note: For human data, where the permission to use it is recorded (DUA, ethics, open-data
            terms). Required before any fetch of a human dataset.
        notes: Free text.
    """

    id: str
    title: str
    tier: str
    repository: str
    record: str
    landing_url: str
    licence: str
    human_data: bool
    stages: tuple[Stage, ...]
    version: int | None = None
    permission_note: str = ""
    notes: str = ""
    axes: tuple[AxisMeta, ...] = ()
    extraction: Extraction | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def n_metric_axes(self) -> int:
        """Number of metric axes."""
        return sum(a.kind == "metric" for a in self.axes)

    @property
    def dimensionality(self) -> str:
        """``'high'`` (>= 3 metric axes) or ``'low'`` (1-2); see :data:`DIMENSIONALITY`."""
        return "high" if self.n_metric_axes >= 3 else "low"

    def stage(self, name: str) -> Stage:
        """Return one stage by name.

        Args:
            name: Stage name.

        Returns:
            The stage.

        Raises:
            KeyError: If the record declares no such stage.
        """
        for st in self.stages:
            if st.name == name:
                return st
        raise KeyError(f"Source {self.id!r} has no stage {name!r}; it declares {[s.name for s in self.stages]}.")

    @property
    def licence_known(self) -> bool:
        """Whether the licence names actual terms."""
        return self.licence.strip().lower() not in UNKNOWN_LICENCES


def source_path(source_id: str, root: str = os.path.join("configs", "bed_sources")) -> str:
    """Return the path of a dataset's source record.

    Args:
        source_id: Dataset id.
        root: Directory of the source records.

    Returns:
        ``<root>/<source_id>.yaml``.
    """
    return os.path.join(root, f"{source_id}.yaml")


def load_source(path: str) -> SourceRecord:
    """Load and validate one source record.

    Args:
        path: Path of the YAML file.

    Returns:
        The validated record.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: On a missing or unknown key, an unknown repository or tier, a file stem that differs from
            ``id``, an empty stage, or human data without a ``permission_note`` key.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Source record not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: a source record must be a mapping.")
    missing = [k for k in _REQUIRED if k not in raw]
    if missing:
        raise ValueError(f"{path}: missing key(s) {missing}.")
    known = set(_REQUIRED) | {"version", "permission_note", "notes", "extra", "axes", "extraction"}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {unknown}; allowed: {sorted(known)}.")
    stem = os.path.splitext(os.path.basename(path))[0]
    if str(raw["id"]) != stem:
        raise ValueError(f"{path}: id {raw['id']!r} must equal the file stem {stem!r}.")
    if raw["repository"] not in REPOSITORIES:
        raise ValueError(f"{path}: repository {raw['repository']!r} not in {REPOSITORIES}.")
    if raw["tier"] not in TIERS:
        raise ValueError(f"{path}: tier {raw['tier']!r} not in {TIERS}.")
    stages_raw = raw["stages"]
    if not isinstance(stages_raw, dict) or not stages_raw:
        raise ValueError(f"{path}: stages must be a non-empty mapping of stage name -> {{paths: [...]}}.")
    stages: list[Stage] = []
    for name, block in stages_raw.items():
        paths = tuple(str(p) for p in (block or {}).get("paths", []))
        if not paths:
            raise ValueError(f"{path}: stage {name!r} lists no paths.")
        stages.append(Stage(name=str(name), paths=paths))
    human = bool(raw["human_data"])
    if human and "permission_note" not in raw:
        raise ValueError(f"{path}: human_data is true, so the record must carry a permission_note key "
                         "(empty until the permission is recorded).")
    axes: list[AxisMeta] = []
    for a in raw.get("axes") or []:
        if a.get("kind") not in ("metric", "categorical"):
            raise ValueError(f"{path}: axis {a.get('name')!r} kind must be 'metric' or 'categorical'.")
        levels = a.get("levels")
        axes.append(AxisMeta(name=str(a["name"]), kind=str(a["kind"]), unit=str(a.get("unit") or ""),
                             levels=None if levels is None else int(levels), values=str(a.get("values") or ""),
                             provenance=str(a.get("provenance") or "unknown")))
    extraction = None
    if raw.get("extraction"):
        e = raw["extraction"]
        if e.get("effort") not in EFFORTS:
            raise ValueError(f"{path}: extraction.effort must be one of {EFFORTS}, got {e.get('effort')!r}.")
        extraction = Extraction(access=str(e.get("access") or ""), format=str(e.get("format") or ""),
                                effort=str(e["effort"]), notes=str(e.get("notes") or ""))
    version = raw.get("version")
    return SourceRecord(
        id=str(raw["id"]), title=str(raw["title"]), tier=str(raw["tier"]), repository=str(raw["repository"]),
        record=str(raw["record"]), landing_url=str(raw["landing_url"]), licence=str(raw["licence"]),
        human_data=human, stages=tuple(stages), version=None if version is None else int(version),
        permission_note=str(raw.get("permission_note") or ""), notes=str(raw.get("notes") or ""),
        axes=tuple(axes), extraction=extraction, extra=dict(raw.get("extra") or {}),
    )
