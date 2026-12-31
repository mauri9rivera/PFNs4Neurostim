"""BED reconstruction run: (design, reconstructor) cells on the ReconTasks of one dataset (Hyp D, task plan Step 10).

::

    python -m pfns4neurostim bed_reconstruction --config configs/experiment/bed_reconstruction_sparc9_cervical.yaml
    python -m pfns4neurostim bed_reconstruction --config configs/experiment/bed_reconstruction_sparc9_cervical.yaml --set tasks.select.channel=[EMG] budget=8
    python -m pfns4neurostim bed_reconstruction --config configs/experiment/bed_reconstruction_sparc9_cervical.yaml --replot

The tasks come from a builder of :data:`TASK_BUILDERS` (``builder(data_root: str, **args) -> list[ReconTask]``, imported
lazily, so one dataset's broken import never breaks another's run). Every design and reconstruction rule lives in
:mod:`pfns4neurostim.evaluation.reconstruction`; this module composes the config, enumerates and caches cells, and
writes the tables.

**Cells.** A *design cell* (task, design, design model, rep) stores its query sequence; a *reconstruction cell* (design
cell, reconstructor) stores the per-step readouts. Both are cached through
:class:`~pfns4neurostim.evaluation.cache.CellStore` under ``<cells_root>/<dataset>/bed_design/`` and
``.../bed_reconstruction/``, so a design (EIG / IMSE are the expensive ones) is computed once and replayed by every
reconstructor. A fixed design does not depend on the rep, so it has one cell per task. ``cross: true`` crosses every
design with every reconstructor; ``false`` keeps each surrogate-driven design with its own model only (model-free and
fixed designs still go to every reconstructor).

**Joint units** (2026-12-13, finetuning plan Step 13). A reconstructor flagged ``joint_unit`` in the registry (the hbMEP
hierarchical Bayesian fit) pools every task, so it has no per-task cell: one *joint cell* per (reconstructor,
model-free design, rep, ELPD snapshot t) is fitted on every task's first t queries
(:mod:`~pfns4neurostim.evaluation.joint_reconstruction`) and cached under ``.../bed_joint_reconstruction/``, keyed by
the member tasks' design cell keys. ``--shard i/n`` splits these units (never the tasks of a unit). Its rows go to
``tables/joint_steps.csv``, ``joint_lpd.csv`` and ``joint_fits.csv`` (not ``steps.csv`` / ``cells.csv``: four
snapshots carry no AUC endpoint), and its ELPD rows are added to ``tables/elpd.csv`` from ``joint_lpd.csv``.

A config may be a thin overlay on another (``extends`` / ``append``, :func:`pfns4neurostim.config.load_extended_yaml`):
the finetuning runs (``configs/experiment/finetuning/``) extend the plain ones with the TabPFN-2.5-RC row.

Writes ``<output_root>/<dataset>[/<condition>]/<tag>/`` (:func:`run_path`): ``config.yaml`` (resolved, with model versions), ``tables/steps.csv`` (one
row per cell and scored prefix), ``tables/cells.csv`` (one row per cell: the AUC endpoint, final readouts, timings),
``tables/sequences.csv`` (every query of every design), ``tables/held_out.csv`` and ``figures/`` (SVG): the error
curves, and the per-task reconstruction illustrations selected by ``figures.illustration``
(``figures/reconstruction_illustration/``, :mod:`pfns4neurostim.experiments.bed_reconstruction_figures`).
``--replot`` rebuilds the figures from ``tables/`` and the run's ``config.yaml``; the illustrations refit the
reconstructors on stored sequence prefixes (cheap, CPU), with the illustration selection of the config given on the
command line.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from ..acquisition.registry import build_acquisition
from ..config import _load_group, apply_overrides, load_extended_yaml
from ..data.bed_tasks import ReconTask
from ..data.preprocessing import RECON_Y_MODES
from ..data.channels import parse_shard
from ..evaluation import reconstruction as rc
from ..evaluation import shards as _shards
from ..evaluation.bed_logging import BED_LOG_MODES, configure_bed_logging, device_banner
from ..evaluation.cache import CellStore, cell_key
from ..models.fantasy import GP_CLOSED_FORM_ESTIMATOR, GP_CLOSED_FORM_UNUSED_PARAMS, uses_gp_closed_form
from ..models.registry import MODEL_REGISTRY, build_surrogate, identity_params, model_version
from ..seeding import rng_for, set_seed

__all__ = ["TASK_BUILDERS", "run_path", "BedReconstructionConfig", "DesignCell", "load_bed_reconstruction_config", "build_tasks",
           "select_tasks", "enumerate_cells", "run", "replot", "main", "JointUnit", "JOINT_TABLES",
           "is_joint_reconstructor", "joint_reconstructors", "joint_min_queries", "joint_snapshot_steps", "enumerate_joint_units",
           "shard_joint_units", "run_joint_units", "joint_tables"]

#: Dataset -> lazily imported task builder ``"module:function"``; the builder signature is
#: ``builder(data_root: str, **args) -> list[ReconTask]`` with ``args`` = the config's ``tasks.args``.
TASK_BUILDERS: dict[str, str] = {
    "sparc9": "pfns4neurostim.data.bed_tasks_sparc9:build_sparc9_tasks",
    "ninds_tms": "pfns4neurostim.data.bed_tasks_ninds:build_ninds_from_screening",
    "hbmep_rat": "pfns4neurostim.data.bed_tasks_hbmep:build_hbmep_from_screening",
    "inhouse_7x7x7x10": "pfns4neurostim.data.bed_tasks_inhouse:build_inhouse_from_screening",
}
#: ``tasks.select`` key matched against :attr:`ReconTask.task_id` instead of a ``meta`` entry (2026-11-30), so a config
#: can list a seeded draw task by task (hbMEP: 2 contacts per rat x muscle).
TASK_ID_SELECT_KEY: str = "task_id"
_DESIGN_EXPERIMENT: str = "bed_design"
_RECON_EXPERIMENT: str = "bed_reconstruction"
_KEYS: dict[str, set[str]] = {
    "": {"experiment", "tasks", "data_root", "output_root", "cells_root", "condition", "tag", "seed", "device", "n_reps",
         "held_out", "requery", "online_y_scaler", "budget", "n_init", "model_params", "reconstructors", "designs",
         "run_designs", "cross", "readouts", "figures"},
    "tasks": {"builder", "args", "select", "max_tasks"},
    "held_out": {"fraction"},
    "readouts": {"names", "min_sites"},
    "figures": {"formats", "readout", "curves_exclude", "fit_summary", "illustration", "elpd", "waveform_curves",
                "queries_to_tau"},
}
_DESIGN_KEYS: dict[str, set[str]] = {
    "active": {"name", "kind", "acquisition", "params", "models"},
    "fixed": {"name", "kind", "rule"},
    "level_greedy": {"name", "kind", "rule", "models"},   # E4 design-chosen levels (evaluation.reconstruction)
}
_TABLES: tuple[str, ...] = ("steps", "cells", "sequences", "held_out")
#: Concurrent cache reads of :meth:`CellStore.prefetch` (``--read-workers``; 0 or 1 = serial). Reads are latency-bound
#: on a cluster filesystem (~200 ms per file open measured on Narval scratch, 2026-11-27), so threads, not cores.
DEFAULT_READ_WORKERS: int = 32


def run_path(output_root: str, dataset: str, condition: str | None, tag: str) -> str:
    """Run folder of a BED run: ``<output_root>/<dataset>[/<condition>]/<tag>`` (user, 2026-12-09: hierarchical, as
    ``neural-drift``; e.g. ``output/bed/bed-reconstruction/ninds_tms/apb/baseline``).

    Args:
        output_root: The study folder (``output/bed/bed-reconstruction``, ``output/bed/finetuning/bed-reconstruction``).
        dataset: The task builder (``ninds_tms``, ``hbmep_rat``, ...).
        condition: The recording condition (``apb``, ``monopolar``, ...), or None for a dataset without one.
        tag: The run (``baseline``, or a variant such as ``e4``).

    Returns:
        The run folder.
    """
    parts = [output_root, dataset] + ([condition] if condition else []) + [tag]
    return os.path.join(*parts)


@dataclass(frozen=True)
class BedReconstructionConfig:
    """Resolved reconstruction config (every value from the YAML or ``--set``)."""

    raw: dict[str, Any]

    @property
    def dataset(self) -> str:
        return str(self.raw["tasks"]["builder"])

    @property
    def run_dir(self) -> str:
        """``<output_root>/<dataset>[/<condition>]/<tag>`` (the condition level is skipped when null)."""
        return run_path(str(self.raw["output_root"]), self.dataset, self.raw["condition"], str(self.raw["tag"]))

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    def designs(self) -> list[dict[str, Any]]:
        """Designs computed this run (``run_designs``, or all when null), in config order."""
        chosen = self.raw["run_designs"]
        return [d for d in self.raw["designs"] if chosen is None or d["name"] in chosen]

    def fixed_rules(self) -> list[dict[str, Any]]:
        """Every configured fixed rule (also of designs not run: the held-out split protects them all)."""
        return [dict(d["rule"]) for d in self.raw["designs"] if d["kind"] == "fixed"]


def _check_scopes(raw: dict[str, Any], path: str) -> None:
    """Raise on an unknown or missing key in any fixed scope."""
    for scope, allowed in _KEYS.items():
        node: Any = raw
        for part in [p for p in scope.split(".") if p]:
            node = node.get(part, {}) if isinstance(node, dict) else {}
        if not isinstance(node, dict):
            raise ValueError(f"{path}: {scope!r} must be a mapping.")
        unknown, missing = set(node) - allowed, allowed - set(node)
        if unknown:
            raise ValueError(f"{path}: unknown key(s) {sorted(unknown)} under {scope or 'top level'!r}.")
        if missing:
            raise ValueError(f"{path}: missing key(s) {sorted(missing)} under {scope or 'top level'!r}.")


def _acquisition_block(design: dict[str, Any]) -> dict[str, Any]:
    """The design's acquisition block: the ``configs/acquisition/<name>.yaml`` group with ``params`` merged over it."""
    group = _load_group("acquisition", str(design["acquisition"]))
    params = {**dict(group.get("params") or {}), **dict(design["params"] or {})}
    return {"type": group["type"], "params": params, "schedules": dict(group.get("schedules") or {})}


def _identity_acquisition(design: dict[str, Any], model: str | None) -> dict[str, Any]:
    """The acquisition block as it enters a design cell's identity.

    A GP-family design of a closed-form criterion (:func:`~pfns4neurostim.models.fantasy.uses_gp_closed_form`, the
    rule the acquisition dispatch reads) records the estimator and drops the parameters the closed form never reads
    (user, 2026-12-01), so a change of K re-keys only the strata-scored rows. Every other design keeps its block as is.
    """
    block = _acquisition_block(design)
    family = MODEL_REGISTRY[model].family if model is not None else ""
    if not uses_gp_closed_form(family, str(block["type"])):
        return block
    params = {k: v for k, v in block["params"].items() if k not in GP_CLOSED_FORM_UNUSED_PARAMS}
    return {**block, "params": params, "estimator": GP_CLOSED_FORM_ESTIMATOR}


def _is_known_reconstructor(key: str) -> bool:
    return key in MODEL_REGISTRY or key in rc.BASELINE_RECONSTRUCTORS


def is_joint_reconstructor(key: str) -> bool:
    """Whether a reconstructor is fitted as joint units over every task (``ModelSpec.joint_unit``), not per task."""
    return key in MODEL_REGISTRY and bool(MODEL_REGISTRY[key].joint_unit)


def joint_reconstructors(raw: Mapping[str, Any]) -> list[str]:
    """The joint-unit reconstructors of a resolved config, in config order."""
    return [r for r in raw["reconstructors"] if is_joint_reconstructor(r)]


def load_bed_reconstruction_config(path: str, overrides: Sequence[str] | None = None) -> BedReconstructionConfig:
    """Load, override and validate a reconstruction config.

    Args:
        path: YAML path.
        overrides: Dotted ``key=value`` overrides (never invent keys).

    Returns:
        The resolved config.

    Raises:
        ValueError: On a missing / unknown key, an unknown builder, model, reconstructor, acquisition or readout, a
            malformed design, or an out-of-range setting.
    """
    raw = load_extended_yaml(path)
    if overrides:
        raw = apply_overrides(raw, list(overrides))
    _check_scopes(raw, path)
    if raw["condition"] is not None and (not isinstance(raw["condition"], str) or not raw["condition"]
                                         or os.sep in raw["condition"] or "/" in raw["condition"]):
        raise ValueError(f"{path}: condition must be null or one folder name, got {raw['condition']!r}.")
    if raw["experiment"] != "bed_reconstruction":
        raise ValueError(f"{path}: experiment must be 'bed_reconstruction', got {raw['experiment']!r}.")
    if raw["tasks"]["builder"] not in TASK_BUILDERS:
        raise ValueError(f"{path}: unknown task builder {raw['tasks']['builder']!r}; registered {sorted(TASK_BUILDERS)}.")
    if not isinstance(raw["tasks"]["select"], dict):
        raise ValueError(f"{path}: tasks.select must be a mapping meta key -> list of values or null.")
    if raw["online_y_scaler"] not in RECON_Y_MODES:
        raise ValueError(f"{path}: online_y_scaler must be one of {list(RECON_Y_MODES)}.")
    if not isinstance(raw["requery"], bool) or not isinstance(raw["cross"], bool):
        raise ValueError(f"{path}: requery and cross must be booleans.")
    if not 1 <= int(raw["n_init"]) < int(raw["budget"]) or int(raw["n_reps"]) < 1:
        raise ValueError(f"{path}: need 1 <= n_init < budget and n_reps >= 1.")
    if not raw["reconstructors"] or not all(_is_known_reconstructor(r) for r in raw["reconstructors"]):
        raise ValueError(f"{path}: reconstructors {raw['reconstructors']} must be registry models or baselines "
                         f"{sorted(rc.BASELINE_RECONSTRUCTORS)}.")
    unknown_readouts = [r for r in raw["readouts"]["names"] if r not in rc.READOUTS]
    if unknown_readouts or "rmse_norm" not in raw["readouts"]["names"]:
        raise ValueError(f"{path}: readouts.names must hold 'rmse_norm' and only {sorted(rc.READOUTS)}.")
    names = [d.get("name") for d in raw["designs"]]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: design names must be unique, got {names}.")
    used_models: set[str] = {r for r in raw["reconstructors"] if r in MODEL_REGISTRY}
    for d in raw["designs"]:
        kind = d.get("kind")
        if kind not in _DESIGN_KEYS or set(d) != _DESIGN_KEYS[kind]:
            raise ValueError(f"{path}: design {d.get('name')!r} needs exactly the keys of its kind "
                             f"({ {k: sorted(v) for k, v in _DESIGN_KEYS.items()} }), got {sorted(d)}.")
        if kind == "fixed":
            if d["rule"].get("name") not in rc.FIXED_RULES:
                raise ValueError(f"{path}: design {d['name']!r}: unknown fixed rule; registered {sorted(rc.FIXED_RULES)}.")
            continue
        if kind == "level_greedy":
            rc.validate_level_greedy_rule(d["rule"], f"{path}: design {d['name']!r}")
            models = d["models"] or []
            unknown = [m for m in models if m not in MODEL_REGISTRY]
            if not models or unknown:
                raise ValueError(f"{path}: design {d['name']!r}: needs registry design model(s), got {models}.")
            if float(raw["held_out"]["fraction"]) != 0.0:
                raise ValueError(f"{path}: design {d['name']!r} (level_greedy) needs held_out.fraction 0.")
            used_models |= set(models)
            continue
        block = _acquisition_block(d)
        spec, _ = build_acquisition(block["type"], block["params"], block["schedules"])
        models = d["models"] or []
        if spec.needs_surrogate and not models:
            raise ValueError(f"{path}: design {d['name']!r} ({spec.name}) needs at least one design model.")
        if not spec.needs_surrogate and models:
            raise ValueError(f"{path}: design {d['name']!r} ({spec.name}) consults no surrogate; set models: null.")
        unknown = [m for m in models if m not in MODEL_REGISTRY]
        if unknown:
            raise ValueError(f"{path}: design {d['name']!r}: unknown model(s) {unknown}.")
        used_models |= set(models)
    joint_design_models = sorted({m for d in raw["designs"] for m in (d.get("models") or []) if is_joint_reconstructor(m)})
    if joint_design_models:
        raise ValueError(f"{path}: joint-unit reconstructor(s) {joint_design_models} cannot drive a design.")
    if joint_reconstructors(raw) and raw["figures"]["elpd"] is None:
        raise ValueError(f"{path}: joint-unit reconstructor(s) {joint_reconstructors(raw)} are fitted at the ELPD "
                         "snapshots (figures.elpd.snapshots); set figures.elpd.")
    if raw["run_designs"] is not None and not set(raw["run_designs"]) <= set(names):
        raise ValueError(f"{path}: run_designs {raw['run_designs']} not a subset of the designs {names}.")
    extra = set(raw["model_params"] or {}) - used_models
    if extra:
        raise ValueError(f"{path}: model_params for model(s) {sorted(extra)} that no design or reconstructor uses.")
    for m in used_models:
        _load_group("model", m)                                     # every used model has a config group
    from .bed_reconstruction_figures import (  # noqa: PLC0415 - on demand
        validate_elpd, validate_illustration, validate_queries_to_tau, validate_waveform)

    validate_illustration(raw["figures"]["illustration"], raw["designs"], raw["reconstructors"], path)
    validate_elpd(raw["figures"]["elpd"], path)
    validate_waveform(raw["figures"]["waveform_curves"], path)
    validate_queries_to_tau(raw["figures"]["queries_to_tau"],
                            [f"{n}_{s}" for n in raw["readouts"]["names"] for s in rc.SITE_SETS], path)
    if raw["figures"]["readout"] not in [f"{n}_{s}" for n in raw["readouts"]["names"] for s in rc.SITE_SETS]:
        raise ValueError(f"{path}: figures.readout must be a computed '<readout>_<set>' column.")
    excluded = list(raw["figures"]["curves_exclude"] or [])
    if not set(excluded) <= set(raw["reconstructors"]) or set(raw["reconstructors"]) <= set(excluded):
        raise ValueError(f"{path}: figures.curves_exclude must list configured reconstructors and leave at least one.")
    return BedReconstructionConfig(copy.deepcopy(raw))


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
def _builder(name: str) -> Callable[..., list[ReconTask]]:
    """Import a registered task builder."""
    module, function = TASK_BUILDERS[name].split(":")
    return getattr(importlib.import_module(module), function)


def build_tasks(cfg: BedReconstructionConfig) -> list[ReconTask]:
    """Build every task of the configured dataset, then apply ``tasks.select`` and ``tasks.max_tasks``."""
    tasks = _builder(cfg.dataset)(str(cfg.raw["data_root"]), **dict(cfg.raw["tasks"]["args"] or {}))
    return select_tasks(tasks, cfg.raw["tasks"]["select"], cfg.raw["tasks"]["max_tasks"])


def select_tasks(tasks: Sequence[ReconTask], select: dict[str, Any], max_tasks: int | None) -> list[ReconTask]:
    """Keep the tasks whose ``meta`` matches every non-null entry of ``select``, then the first ``max_tasks``.

    Args:
        tasks: Built tasks (the builder's order).
        select: ``meta key -> list of accepted values`` (compared as strings) or null. The key
            :data:`TASK_ID_SELECT_KEY` matches :attr:`ReconTask.task_id`; every id it lists must exist.
        max_tasks: Cap in task order (a declared slice, not a choice by response), or ``None``.

    Returns:
        The selected tasks.

    Raises:
        ValueError: If a select key is absent from a task's meta, a listed task id does not exist, or the selection
            is empty.
    """
    out = list(tasks)
    for key, accepted in select.items():
        if accepted is None:
            continue
        allowed = {str(v) for v in (accepted if isinstance(accepted, list) else [accepted])}
        if key == TASK_ID_SELECT_KEY:
            unknown = sorted(allowed - {t.task_id for t in tasks})
            if unknown:
                raise ValueError(f"tasks.select.{key}: {len(unknown)} id(s) not built, e.g. {unknown[:3]}.")
            out = [t for t in out if t.task_id in allowed]
            continue
        missing = [t.task_id for t in out if key not in t.meta]
        if missing:
            raise ValueError(f"tasks.select.{key}: not a meta key of {missing[:3]}; meta keys: {sorted(out[0].meta)}.")
        out = [t for t in out if t.meta[key] in allowed]
    if max_tasks is not None:
        out = out[: int(max_tasks)]
    if not out:
        raise ValueError(f"tasks.select {select} (max_tasks {max_tasks}) leaves no task.")
    return out


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------
def _raw_model_params(raw: Mapping[str, Any], model: str) -> dict[str, Any]:
    """Constructor params of a registry model in a resolved config: its group's ``params``, then ``model_params``."""
    group = dict(_load_group("model", model).get("params") or {})
    return {**group, **dict((raw["model_params"] or {}).get(model) or {})}


def _model_params(cfg: BedReconstructionConfig, model: str) -> dict[str, Any]:
    """Constructor params of a registry model: its config group's ``params``, then ``model_params`` overrides."""
    return _raw_model_params(cfg.raw, model)


def _build(cfg: BedReconstructionConfig, key: str) -> Any:
    """Construct a fresh reconstructor / design surrogate (per-model ``device`` overrides the run's)."""
    if key in rc.BASELINE_RECONSTRUCTORS:
        return rc.BASELINE_RECONSTRUCTORS[key][1]()
    params = _model_params(cfg, key)
    device = params.pop("device", None) or str(cfg.raw["device"])
    return build_surrogate(key, device=device, **params)


def _version(raw: Mapping[str, Any], key: str) -> str:
    """Version string of a reconstructor or design model, from a resolved config (``cfg.raw`` or the run's config.yaml).

    A file-versioned row (the finetuned checkpoint) reads its params, so its string carries the weights hash.
    """
    if key in rc.BASELINE_RECONSTRUCTORS:
        return rc.BASELINE_RECONSTRUCTORS[key][0]
    return model_version(key, _raw_model_params(raw, key))


def _identity_params(key: str, params: dict[str, Any]) -> dict[str, Any]:
    """The params of a cache identity: everything that can change a result, without ``device`` (kept in its own key)."""
    return {k: v for k, v in identity_params(key, params).items() if k != "device"}


@dataclass(frozen=True)
class DesignCell:
    """One design to run on one task: the design block, its model (or None) and its rep (None for a fixed design)."""

    design: dict[str, Any]
    model: str | None
    rep: int | None

    @property
    def label(self) -> str:
        """Series label: the design name, with the design model when there is one."""
        return self.design["name"] if self.model is None else f"{self.design['name']}:{self.model}"


def enumerate_cells(cfg: BedReconstructionConfig) -> list[tuple[DesignCell, list[str]]]:
    """Design cells of one task and, for each, the reconstructors that replay it (``cross`` rule).

    Joint-unit reconstructors are left out: they have no per-task cell (:func:`enumerate_joint_units`).
    """
    recons = [r for r in cfg.raw["reconstructors"] if not is_joint_reconstructor(r)]
    out: list[tuple[DesignCell, list[str]]] = []
    for d in cfg.designs():
        if d["kind"] == "fixed":
            out.append((DesignCell(d, None, None), recons))
            continue
        if d["kind"] == "level_greedy":          # deterministic (fixed trial order, seeded models): one cell per model
            for model in d["models"]:
                mine = recons if cfg.raw["cross"] else [r for r in recons if r == model
                                                        or r in rc.BASELINE_RECONSTRUCTORS]
                out.append((DesignCell(d, model, None), mine))
            continue
        for rep in range(int(cfg.raw["n_reps"])):
            for model in (d["models"] or [None]):
                mine = recons if (cfg.raw["cross"] or model is None) else [r for r in recons if r == model
                                                                          or r in rc.BASELINE_RECONSTRUCTORS]
                out.append((DesignCell(d, model, rep), mine))
    return out


def _design_identity(cfg: BedReconstructionConfig, task: ReconTask, split: rc.TaskSplit, cell: DesignCell
                     ) -> dict[str, Any]:
    """Everything that can change a design's query sequence."""
    d = cell.design
    identity: dict[str, Any] = {
        "cache_version": rc.RECONSTRUCTION_CACHE_VERSION, "experiment": _DESIGN_EXPERIMENT, "dataset": task.dataset,
        "task_id": task.task_id, "cohort": task.meta.get("cohort"), "held_out": [int(i) for i in split.held_out],
        "requery": bool(cfg.raw["requery"]), "design_kind": d["kind"], "design_name": d["name"],
        "seed": cfg.seed,                   # design_name: it keys the acquisition generator
    }
    if d["kind"] == "fixed":
        identity["rule"] = dict(d["rule"])
        return identity
    if d["kind"] == "level_greedy":
        params = _model_params(cfg, cell.model)
        identity.update({"rule": dict(d["rule"]), "design_model": cell.model,
                         "design_model_version": model_version(cell.model, params),
                         "design_model_params": _identity_params(cell.model, params),
                         "device": params.get("device") or str(cfg.raw["device"]),
                         "online_y_scaler": cfg.raw["online_y_scaler"]})
        return identity
    identity.update({"acquisition": _identity_acquisition(d, cell.model), "budget": int(cfg.raw["budget"]),
                     "n_init": int(cfg.raw["n_init"]), "rep": int(cell.rep), "design_model": cell.model})
    if cell.model is not None:
        params = _model_params(cfg, cell.model)
        identity.update({"design_model_version": model_version(cell.model, params),
                         "design_model_params": _identity_params(cell.model, params),
                         "device": params.get("device") or str(cfg.raw["device"]),
                         "online_y_scaler": cfg.raw["online_y_scaler"]})
    return identity


def _recon_identity(cfg: BedReconstructionConfig, design_identity: dict[str, Any], recon: str) -> dict[str, Any]:
    """Everything that can change a reconstruction cell's readouts."""
    identity = {**design_identity, "experiment": _RECON_EXPERIMENT, "design_key": cell_key(design_identity),
                "reconstructor": recon, "reconstructor_version": _version(cfg.raw, recon),
                "recon_online_y_scaler": cfg.raw["online_y_scaler"],
                "readouts": list(cfg.raw["readouts"]["names"]), "min_sites": int(cfg.raw["readouts"]["min_sites"])}
    if recon in MODEL_REGISTRY:
        params = _model_params(cfg, recon)
        identity["reconstructor_params"] = _identity_params(recon, params)
        identity["recon_device"] = params.get("device") or str(cfg.raw["device"])
    return identity


def _run_design(cfg: BedReconstructionConfig, task: ReconTask, split: rc.TaskSplit, cell: DesignCell
                ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute one design cell: ``(payload, trajectory)`` with the sequence in the trajectory."""
    d = cell.design
    if d["kind"] == "fixed":
        seq = rc.run_fixed_design(task, split, d["rule"], bool(cfg.raw["requery"]))
    elif d["kind"] == "level_greedy":
        seq = rc.run_level_greedy_design(task, split, d["rule"], _build(cfg, cell.model), bool(cfg.raw["requery"]),
                                         str(cfg.raw["online_y_scaler"]))
    else:
        block = _acquisition_block(d)
        spec, params = build_acquisition(block["type"], block["params"], block["schedules"])
        surrogate = _build(cfg, cell.model) if cell.model is not None else None
        seq = rc.run_active_design(
            task, split, surrogate, spec, params, budget=int(cfg.raw["budget"]), n_init=int(cfg.raw["n_init"]),
            requery=bool(cfg.raw["requery"]), online_y=str(cfg.raw["online_y_scaler"]),
            rng_init=rc.init_rng(task, int(cell.rep), cfg.seed),
            rng_acq=rng_for(task.task_id, "acq", d["name"], cell.model, cell.rep, base_seed=cfg.seed))
    times = seq.step_times_s
    return ({"n_queries": len(seq), "design_step_time_s": float(np.mean(times)) if times else 0.0},
            {"sequence": seq.to_dict()})


def _run_recon(cfg: BedReconstructionConfig, task: ReconTask, split: rc.TaskSplit, seq: rc.QuerySequence, recon: str
               ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute one reconstruction cell: ``(payload, trajectory)``, the per-step rows in the payload."""
    rows = rc.reconstruct(task, split, seq, _build(cfg, recon), online_y=str(cfg.raw["online_y_scaler"]),
                          readouts=list(cfg.raw["readouts"]["names"]),
                          min_sites=int(cfg.raw["readouts"]["min_sites"]))
    return {"rows": rows}, {}


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def _cell_columns(task: ReconTask, split: rc.TaskSplit, cell: DesignCell, recon: str, cfg: BedReconstructionConfig
                  ) -> dict[str, Any]:
    """Identity columns of a tidy row."""
    d = cell.design
    acq = _acquisition_block(d)["type"] if d["kind"] == "active" else None
    return {"task_id": task.task_id, "dataset": task.dataset, **{k: v for k, v in task.meta.items()},
            "rep": -1 if cell.rep is None else int(cell.rep), "design": d["name"], "design_kind": d["kind"],
            "design_label": cell.label, "acq_type": acq, "design_model": cell.model,
            "design_model_version": _version(cfg.raw, cell.model) if cell.model else None,
            "reconstructor": recon, "reconstructor_version": _version(cfg.raw, recon),
            "online_y_scaler": cfg.raw["online_y_scaler"], "requery": bool(cfg.raw["requery"]),
            "n_heldout": int(split.held_out.size), "n_pool": int(split.pool.size)}


def _summary(steps: list[dict[str, Any]], kind: str, readout_cols: Sequence[str]) -> dict[str, Any]:
    """One cell's endpoint: AUC of each held-out readout (active only; NaN for a fixed design) and final readouts."""
    df = pd.DataFrame(steps)
    out: dict[str, Any] = {"n_queries_final": int(df["n_queries"].iloc[-1]),
                           "recon_fit_time_s": float(df["fit_time_s"].mean())}
    for col in readout_cols:
        out[f"final_{col}"] = float(df[col].iloc[-1])
    for set_name in rc.SITE_SETS:                         # primary: auc_rmse_norm_<PRIMARY_SITE_SET> (all sites)
        col = f"rmse_norm_{set_name}"
        # A secondary set can be empty at some prefixes (``unqueried`` once every pool site was queried under requery):
        # its AUC is then NaN. The primary set (every site) is never empty, so its AUC fails fast on a non-finite error.
        defined = set_name == rc.PRIMARY_SITE_SET or bool(np.isfinite(df[col]).all()) if col in df.columns else False
        if kind == "active" and col in df.columns and defined:
            out[f"auc_{col}"] = rc.normalised_auc(df["n_queries"], df[col])
        else:
            out[f"auc_{col}"] = float("nan")              # a fixed design has no query order (module docstring)
    # Share of scored prefixes where a parametric comparator fell back (``diag_<name>_fallback``: Boltzmann, hbMEP).
    fallbacks = [c for c in df.columns if c.startswith(rc.DIAGNOSTIC_PREFIX) and c.endswith("_fallback")]
    if fallbacks:
        out["fallback_share"] = float(df[fallbacks[0]].mean())
        out["fallback_final"] = float(df[fallbacks[0]].iloc[-1])
    return out


def shard_tasks(tasks: Sequence[ReconTask], shard: tuple[int, int] | None) -> list[ReconTask]:
    """The tasks a ``--shard i/n`` lane owns: every n-th task in task-id order, starting at ``i`` (all when ``None``)."""
    ordered = sorted(tasks, key=lambda t: t.task_id)
    return ordered if shard is None else ordered[shard[0]::shard[1]]


# ---------------------------------------------------------------------------
# Joint units (hbMEP hierarchical Bayesian row, finetuning plan Step 13; 2026-12-13)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JointUnit:
    """One joint fit: a joint-unit reconstructor on every task's first ``t`` queries of one design and rep."""

    recon: str
    design: dict[str, Any]
    rep: int
    t: int

    @property
    def label(self) -> str:
        return f"{self.recon} on {self.design['name']} rep={self.rep} t={self.t}"


def joint_snapshot_steps(cfg: BedReconstructionConfig) -> list[int]:
    """Prefix lengths of the joint units: ``figures.elpd.snapshots`` resolved on an active sequence of the run.

    Every active design of the run has ``n_init`` initial queries and ``budget`` queries in all, so the resolution
    (:func:`~pfns4neurostim.experiments.bed_reconstruction_figures.resolve_snapshots`, which reads only the kind, the
    length and ``n_init``) is the same for every task, rep and design; :func:`_load_joint_sequences` checks it.

    Args:
        cfg: Resolved config (``figures.elpd`` set).

    Returns:
        Prefix lengths, ascending.
    """
    from .bed_reconstruction_figures import resolve_snapshots  # noqa: PLC0415 - on demand

    budget, n_init = int(cfg.raw["budget"]), int(cfg.raw["n_init"])
    probe = rc.QuerySequence(kind="active", n_init=n_init, site_indices=[0] * budget)
    return resolve_snapshots(probe, [float(f) for f in cfg.raw["figures"]["elpd"]["snapshots"]])


def joint_min_queries(raw: Mapping[str, Any], recon: str) -> int:
    """Smallest prefix length a joint-unit reconstructor is fitted at (its ``min_queries`` model param; 1 when unset).

    Args:
        raw: Resolved config.
        recon: A joint-unit reconstructor.

    Returns:
        The minimum prefix length.
    """
    return int(_raw_model_params(raw, recon).get("min_queries", 1))


def enumerate_joint_units(cfg: BedReconstructionConfig) -> list[JointUnit]:
    """Every joint unit of the run, in a fixed order (reconstructor, design, rep, t).

    A joint-unit reconstructor replays the **model-free active designs** of the run (``random``): it never drives a
    design, and the surrogate-driven designs belong to their own model (each one replayed would add reps x snapshots
    fits per condition). Fixed designs are not replayed. Snapshots below a reconstructor's :func:`joint_min_queries` are
    not fitted.

    Args:
        cfg: Resolved config.

    Returns:
        The units (empty when no joint-unit reconstructor is configured).
    """
    recons = joint_reconstructors(cfg.raw)
    if not recons:
        return []
    steps = joint_snapshot_steps(cfg)
    designs = [d for d in cfg.designs() if d["kind"] == "active" and not d["models"]]
    return [JointUnit(r, d, rep, t) for r in recons for d in designs for rep in range(int(cfg.raw["n_reps"]))
            for t in steps if t >= joint_min_queries(cfg.raw, r)]


def shard_joint_units(units: Sequence[JointUnit], shard: tuple[int, int] | None) -> list[JointUnit]:
    """The joint units a ``--shard i/n`` lane owns: every n-th unit from ``i`` (all when ``None``)."""
    return list(units) if shard is None else list(units)[shard[0]::shard[1]]


def _joint_identity(cfg: BedReconstructionConfig, unit: JointUnit, member_keys: Sequence[tuple[str, str]]
                    ) -> dict[str, Any]:
    """Everything that can change a joint unit's result.

    The member list (every task id with its design cell's key) carries the data, design, budget, seed, rep and held-out
    split of every pooled task; ``output_root`` never enters, so the plain and finetuning runs share these cells.
    """
    from ..evaluation.joint_reconstruction import JOINT_EXPERIMENT  # noqa: PLC0415

    params = _model_params(cfg, unit.recon)
    return {"cache_version": rc.RECONSTRUCTION_CACHE_VERSION, "experiment": JOINT_EXPERIMENT, "dataset": cfg.dataset,
            "reconstructor": unit.recon, "reconstructor_version": _version(cfg.raw, unit.recon),
            "reconstructor_params": _identity_params(unit.recon, params), "design_name": unit.design["name"],
            "rep": int(unit.rep), "t": int(unit.t), "seed": cfg.seed,
            "members": [[tid, key] for tid, key in sorted(member_keys)],
            "readouts": list(cfg.raw["readouts"]["names"]), "min_sites": int(cfg.raw["readouts"]["min_sites"])}


def _load_joint_sequences(cfg: BedReconstructionConfig, store: CellStore, unit: JointUnit, tasks: Sequence[ReconTask],
                          splits: Mapping[str, rc.TaskSplit], d_ids: Mapping[str, dict[str, Any]]
                          ) -> list[rc.QuerySequence]:
    """Every task's design sequence of the unit (served by the cache, or computed: a model-free design is cheap).

    Raises:
        RuntimeError: If a design cell cannot be served, or a sequence's length or ``n_init`` differs from the run's.
    """
    seqs = []
    cell = DesignCell(unit.design, None, unit.rep)
    for task in tasks:
        split = splits[task.task_id]
        hit = store.run(task.dataset, _DESIGN_EXPERIMENT, d_ids[task.task_id],
                        f"{task.task_id} {cell.label} rep={cell.rep} (joint unit)",
                        lambda task=task, split=split: _run_design(cfg, task, split, cell))
        if hit is None:
            raise RuntimeError(f"{task.task_id}: design cell {cell.label} rep={cell.rep} unavailable for {unit.label}.")
        seq = rc.QuerySequence.from_dict(hit[1]["sequence"])
        if len(seq) != int(cfg.raw["budget"]) or seq.n_init != int(cfg.raw["n_init"]):
            raise RuntimeError(f"{task.task_id}: sequence of {len(seq)} queries (n_init {seq.n_init}); the joint "
                               f"snapshots assume budget {cfg.raw['budget']}, n_init {cfg.raw['n_init']}.")
        seqs.append(seq)
    return seqs


def _run_joint_unit(cfg: BedReconstructionConfig, store: CellStore, unit: JointUnit, tasks: Sequence[ReconTask],
                    splits: Mapping[str, rc.TaskSplit], d_ids: Mapping[str, dict[str, Any]]
                    ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute one joint unit: ``(payload, trajectory)``; per-task rows in the payload, per-trial densities in the
    trajectory."""
    from ..evaluation.joint_reconstruction import fit_and_score_joint  # noqa: PLC0415
    from ..seeding import seed_for  # noqa: PLC0415

    seqs = _load_joint_sequences(cfg, store, unit, tasks, splits, d_ids)
    params = _model_params(cfg, unit.recon)
    params.pop("device", None)
    engine = MODEL_REGISTRY[unit.recon].factory(device="cpu", **params)
    seed = seed_for(cfg.dataset, unit.recon, unit.design["name"], unit.rep, unit.t, base_seed=cfg.seed)
    print(f"[bed_reconstruction] joint unit {unit.label}: {len(tasks)} task(s), seed {seed}", flush=True)
    rows, trials, diag = fit_and_score_joint(engine, tasks, [splits[t.task_id] for t in tasks], seqs, unit.t, seed,
                                             list(cfg.raw["readouts"]["names"]),
                                             int(cfg.raw["readouts"]["min_sites"]))
    print(f"[bed_reconstruction] joint unit {unit.label} done: {diag}", flush=True)
    return ({"rows": rows, "diagnostics": diag},
            {"trials": {task.task_id: tr for task, tr in zip(tasks, trials)}})


def run_joint_units(cfg: BedReconstructionConfig, store: CellStore, tasks: Sequence[ReconTask],
                    shard: tuple[int, int] | None) -> list[tuple[JointUnit, dict[str, Any], dict[str, Any]]]:
    """Serve (or compute) the joint units this lane owns.

    Every unit pools **all** the run's tasks, whatever the shard: ``--shard i/n`` splits the units, never the tasks of
    a unit.

    Args:
        cfg: Resolved config.
        store: Cell cache.
        tasks: Every selected task of the run (not sharded).
        shard: ``(i, n)`` or None.

    Returns:
        ``(unit, payload, trajectory)`` of every unit served (a failed or not-cached unit is left out).
    """
    from ..evaluation.joint_reconstruction import JOINT_EXPERIMENT  # noqa: PLC0415

    units = shard_joint_units(enumerate_joint_units(cfg), shard)
    if not units:
        return []
    ordered = sorted(tasks, key=lambda t: t.task_id)
    splits = {}
    for task in ordered:
        protected = sorted({int(s) for r in cfg.fixed_rules() for s in rc.fixed_rule_sites(task, r)})
        splits[task.task_id] = rc.split_task(task, float(cfg.raw["held_out"]["fraction"]), cfg.seed, protected)
    print(f"[bed_reconstruction] {len(units)} joint unit(s) over {len(ordered)} task(s)", flush=True)
    out = []
    for unit in units:
        cell = DesignCell(unit.design, None, unit.rep)
        d_ids = {t.task_id: _design_identity(cfg, t, splits[t.task_id], cell) for t in ordered}
        identity = _joint_identity(cfg, unit, [(tid, cell_key(d)) for tid, d in d_ids.items()])
        hit = store.run(cfg.dataset, JOINT_EXPERIMENT, identity, unit.label,
                        lambda unit=unit, d_ids=d_ids: _run_joint_unit(cfg, store, unit, ordered, splits, d_ids))
        if hit is not None:
            out.append((unit, hit[0], hit[1]))
    return out


#: Tables of the joint-unit rows (``tables/``): per (task, rep, t) readouts, per out-of-sample trial log densities
#: (unfloored, raw units; the ELPD table floors them), per unit fit diagnostics.
JOINT_TABLES: tuple[str, ...] = ("joint_steps", "joint_lpd", "joint_fits")


def joint_tables(cfg: BedReconstructionConfig, tasks: Sequence[ReconTask],
                 served: Sequence[tuple[JointUnit, dict[str, Any], dict[str, Any]]]) -> dict[str, pd.DataFrame]:
    """The joint-unit tables of a run from its served units.

    Args:
        cfg: Resolved config.
        tasks: The run's tasks.
        served: :func:`run_joint_units` output.

    Returns:
        ``{name: frame}`` for every name of :data:`JOINT_TABLES`.
    """
    by_id = {t.task_id: t for t in tasks}
    steps, lpd, fits = [], [], []
    for unit, payload, traj in served:
        cell = DesignCell(unit.design, None, unit.rep)
        for row in payload["rows"]:
            task = by_id[row["task_id"]]
            protected = sorted({int(s) for r in cfg.fixed_rules() for s in rc.fixed_rule_sites(task, r)})
            split = rc.split_task(task, float(cfg.raw["held_out"]["fraction"]), cfg.seed, protected)
            steps.append({**_cell_columns(task, split, cell, unit.recon, cfg), **row})
        for tid, tr in traj["trials"].items():
            for s, q, v, lp in zip(tr["site"], tr["trial"], tr["value"], tr["lpd"]):
                lpd.append({"task_id": tid, "rep": int(unit.rep), "design_label": cell.label,
                            "reconstructor": unit.recon, "n_queries": int(unit.t), "site": int(s), "trial": int(q),
                            "value": float(v), "lpd_raw": float(lp)})
        fits.append({"reconstructor": unit.recon, "design_label": cell.label, "rep": int(unit.rep),
                     "n_queries": int(unit.t), "reconstructor_version": _version(cfg.raw, unit.recon),
                     **payload["diagnostics"]})
    cols = {"joint_steps": ["task_id", "rep", "design_label", "reconstructor", "n_queries"],
            "joint_lpd": ["task_id", "rep", "design_label", "reconstructor", "n_queries", "site", "trial", "value",
                          "lpd_raw"],
            "joint_fits": ["reconstructor", "design_label", "rep", "n_queries"]}
    return {name: (pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols[name]))
            for name, rows in zip(JOINT_TABLES, (steps, lpd, fits))}


def _cell_requests(cfg: BedReconstructionConfig, tasks: Sequence[ReconTask],
                   plan: Sequence[tuple[Any, Sequence[str]]]) -> list[tuple[str, str, dict[str, Any]]]:
    """``(dataset, experiment, identity)`` of every design and reconstruction cell of the run (for the prefetch).

    Every identity is known before any cell is read: a reconstruction cell's identity is its design's identity plus the
    reconstructor, never the design's result.
    """
    requests: list[tuple[str, str, dict[str, Any]]] = []
    for task in tasks:
        protected = sorted({int(s) for r in cfg.fixed_rules() for s in rc.fixed_rule_sites(task, r)})
        split = rc.split_task(task, float(cfg.raw["held_out"]["fraction"]), cfg.seed, protected)
        for cell, recons in plan:
            d_id = _design_identity(cfg, task, split, cell)
            requests.append((task.dataset, _DESIGN_EXPERIMENT, d_id))
            requests.extend((task.dataset, _RECON_EXPERIMENT, _recon_identity(cfg, d_id, r)) for r in recons)
    return requests


def run(cfg: BedReconstructionConfig, store: CellStore | None = None, *, shard: tuple[int, int] | None = None,
        compute_only: bool = False, read_workers: int = DEFAULT_READ_WORKERS) -> str:
    """Build the tasks, compute (or harvest) every cell, write the tables and figures.

    Cluster use (2026-11-27), as ``bo_benchmark``: lanes run ``--shard i/n`` (compute only: cells go to the cache and
    a provenance record to ``<run_dir>/shards/``), then one ``--only-cached`` run without a shard assembles the tables
    and figures from the cache.

    Args:
        cfg: Resolved config.
        store: Cell cache; default = ``cells_root`` with caching on.
        shard: ``(i, n)``: only every n-th task (in task-id order) from ``i``. Implies ``compute_only``.
        compute_only: Compute and cache cells; write no tables or figures, only a shard record.
        read_workers: Concurrent cache reads before the loop (:meth:`CellStore.prefetch`); ``<= 1`` reads serially.

    Returns:
        The run directory.
    """
    started = time.time()
    set_seed(cfg.seed)
    store = store or CellStore(str(cfg.raw["cells_root"]))
    compute_only = compute_only or shard is not None
    all_tasks = build_tasks(cfg)
    tasks = shard_tasks(all_tasks, shard)
    readout_cols = [f"{n}_{s}" for n in cfg.raw["readouts"]["names"] for s in rc.SITE_SETS]
    steps_rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []
    seq_rows: list[dict[str, Any]] = []
    held_rows: list[dict[str, Any]] = []
    plan = enumerate_cells(cfg)
    print(f"[bed_reconstruction] {len(tasks)} task(s) x {len(plan)} design cell(s)", flush=True)
    if store.enabled and int(read_workers) > 1:
        t0 = time.time()
        n_pre = store.prefetch(_cell_requests(cfg, tasks, plan), int(read_workers))
        print(f"[bed_reconstruction] prefetched {n_pre} cached cell(s) with {int(read_workers)} reader(s) in "
              f"{time.time() - t0:.0f} s", flush=True)
    for task in tasks:
        protected = sorted({int(s) for r in cfg.fixed_rules() for s in rc.fixed_rule_sites(task, r)})
        split = rc.split_task(task, float(cfg.raw["held_out"]["fraction"]), cfg.seed, protected)
        for i in split.held_out:
            held_rows.append({"task_id": task.task_id, "site": int(i),
                              **{a: float(task.X_sites[i, j]) for j, a in enumerate(task.axes)}})
        for cell, recons in plan:
            d_id = _design_identity(cfg, task, split, cell)
            hit = store.run(task.dataset, _DESIGN_EXPERIMENT, d_id, f"{task.task_id} {cell.label} rep={cell.rep}",
                            lambda: _run_design(cfg, task, split, cell))
            if hit is None:
                continue
            d_payload, d_traj = hit
            seq = rc.QuerySequence.from_dict(d_traj["sequence"])
            for q in range(len(seq)):
                seq_rows.append({"task_id": task.task_id, "rep": -1 if cell.rep is None else cell.rep,
                                 "design_label": cell.label, "query": q, "site": seq.site_indices[q],
                                 "trial": seq.trial_indices[q], "value": seq.values[q], "is_init": q < seq.n_init,
                                 **{a: float(task.X_sites[seq.site_indices[q], j]) for j, a in enumerate(task.axes)}})
            for recon in recons:
                r_id = _recon_identity(cfg, d_id, recon)
                r_hit = store.run(task.dataset, _RECON_EXPERIMENT, r_id,
                                  f"{task.task_id} {cell.label} rep={cell.rep} -> {recon}",
                                  lambda: _run_recon(cfg, task, split, seq, recon))
                if r_hit is None:
                    continue
                cols = _cell_columns(task, split, cell, recon, cfg)
                rows = r_hit[0]["rows"]
                steps_rows.extend({**cols, **r} for r in rows)
                cell_rows.append({**cols, **_summary(rows, cell.design["kind"], readout_cols),
                                  "design_step_time_s": d_payload["design_step_time_s"]})
    joint_served = run_joint_units(cfg, store, all_tasks, shard)        # pools every task; the shard splits the units
    if compute_only:
        record = _shards.write_shard_record(
            cfg.run_dir, shard=shard, host=store.host, models=list(cfg.raw["reconstructors"]),
            device=str(cfg.raw["device"]), model_devices={}, cells_computed=store.computed, cells_cached=store.hits,
            cells_failed=len(store.failures), started=started, status="failed" if store.failures else "ok")
        print(f"[bed_reconstruction] compute-only ({len(tasks)} task(s)): {store.computed} computed, {store.hits} "
              f"cached, {len(store.failures)} failed; shard record -> {record}", flush=True)
        store.raise_if_failed()
        return cfg.run_dir
    if store.only_cached and store.not_cached:
        print(f"[bed_reconstruction] WARNING: {store.not_cached} cell(s) not in the cache; the assembly is partial.",
              flush=True)
    tdir = os.path.join(cfg.run_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    for name, rows in zip(_TABLES, (steps_rows, cell_rows, seq_rows, held_rows)):
        frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["task_id", "site"])   # held_out.fraction 0: header only
        frame.to_csv(os.path.join(tdir, f"{name}.csv"), index=False)
    if joint_reconstructors(cfg.raw):
        for name, frame in joint_tables(cfg, all_tasks, joint_served).items():
            frame.to_csv(os.path.join(tdir, f"{name}.csv"), index=False)
    else:                                                 # no joint row configured: no stale joint table survives
        for name in JOINT_TABLES:
            stale = os.path.join(tdir, f"{name}.csv")
            if os.path.isfile(stale):
                os.remove(stale)
    resolved = copy.deepcopy(cfg.raw)
    resolved["resolved"] = {
        "n_tasks": len(tasks), "task_ids": [t.task_id for t in tasks],
        "model_versions": {k: _version(cfg.raw, k) for k in sorted({*cfg.raw["reconstructors"],
                                                           *(m for d in cfg.designs() if d["kind"] in ("active", "level_greedy")
                                                             for m in (d["models"] or []))})},
        "acquisitions": {d["name"]: _acquisition_block(d) for d in cfg.designs() if d["kind"] == "active"},
        "cells": {"hits": store.hits, "computed": store.computed, "failed": len(store.failures)},
        "joint_units": {"served": len(joint_served), "expected": len(enumerate_joint_units(cfg))},
    }
    with open(os.path.join(cfg.run_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False, allow_unicode=True)
    replot(cfg.run_dir)
    print(f"[bed_reconstruction] {store.computed} computed, {store.hits} cached, {len(store.failures)} failed",
          flush=True)
    store.raise_if_failed()
    return cfg.run_dir


def replot(run_dir: str, illustration: dict[str, Any] | None = None,
           fit_summary: dict[str, Any] | None = None, elpd: dict[str, Any] | None = None,
           waveform: dict[str, Any] | None = None, queries_to_tau: dict[str, Any] | None = None) -> list[str]:
    """Rebuild the figures from a run's ``tables/`` and ``config.yaml``.

    Args:
        run_dir: Run directory.
        illustration: ``figures.illustration`` selection; default the run's own block (a run written before the block
            existed then draws no illustration).
        fit_summary: ``figures.fit_summary`` block (target error, paired comparison, calibration readout); default the
            run's own block; none = no fit-summary figures.
        elpd: ``figures.elpd`` block (out-of-sample predictive density); default the run's own block; none = no ELPD
            table or figure.
        waveform: ``figures.waveform_curves`` block (screening views from each surrogate's map); default the run's own
            block; none = no waveform-curve tables or figures.
        queries_to_tau: ``figures.queries_to_tau`` block (E2: queries to a reconstruction threshold); default the run's
            own block; none = no E2 tables or figures.

    Returns:
        Written figure paths (and the illustrations' ``candidates.csv``).
    """
    from ..visualization import bed_reconstruction as viz  # noqa: PLC0415 - matplotlib on demand
    from ..visualization import style  # noqa: PLC0415
    from .bed_reconstruction_figures import (  # noqa: PLC0415
        write_elpd, write_illustrations, write_queries_to_tau, write_waveform_curves)

    with open(os.path.join(run_dir, "config.yaml"), "r", encoding="utf-8") as handle:
        resolved = yaml.safe_load(handle)
    tdir = os.path.join(run_dir, "tables")
    steps = pd.read_csv(os.path.join(tdir, "steps.csv"))
    cells = pd.read_csv(os.path.join(tdir, "cells.csv"))
    readout = str(resolved["figures"]["readout"])
    summary = (fit_summary if fit_summary is not None else resolved["figures"].get("fit_summary")) or {}
    if summary.get("design_view") == "deployment":       # each model on its own design (+ model-free designs)
        steps_view, cells_view = viz.deployment_view(steps), viz.deployment_view(cells)
    else:
        steps_view, cells_view = steps, cells
    fig = viz.plot_error_curves(steps_view, cells_view, readout,           # no IQR bands (user, 2026-12-01)
                                exclude=list(resolved["figures"]["curves_exclude"] or []), band=False)
    formats = tuple(resolved["figures"]["formats"])
    written = style.save_figure(fig, os.path.join(run_dir, "figures"), f"error_curves_{readout}", formats=formats)
    if summary:
        excluded = list(resolved["figures"]["curves_exclude"] or [])
        figdir = os.path.join(run_dir, "figures")
        target = float(summary["target_error"])
        written += style.save_figure(viz.plot_target_reach(steps_view, readout, target, excluded), figdir,
                                     f"target_reach_{readout}", formats=formats)
        written += style.save_figure(viz.plot_paired_differences(cells, f"auc_{readout}", str(summary["paired_model"]),
                                                                 list(summary["paired_against"])),
                                     figdir, f"paired_difference_auc_{readout}", formats=formats)
        calib = str(summary["calibration_readout"])
        written += style.save_figure(viz.plot_calibration(steps_view, calib, excluded), figdir, f"calibration_{calib}",
                                     formats=formats)
        written += style.save_figure(viz.plot_design_matrix(cells, f"auc_{readout}", excluded), figdir,
                                     f"design_matrix_auc_{readout}", formats=formats)
    elpd_block = elpd if elpd is not None else resolved["figures"].get("elpd")
    written += write_elpd(run_dir, resolved, elpd_block, formats, list(resolved["figures"]["curves_exclude"] or []))
    waveform_block = waveform if waveform is not None else resolved["figures"].get("waveform_curves")
    written += write_waveform_curves(run_dir, resolved, waveform_block, formats)
    e2_block = queries_to_tau if queries_to_tau is not None else resolved["figures"].get("queries_to_tau")
    written += write_queries_to_tau(run_dir, e2_block, formats)
    block = illustration if illustration is not None else resolved["figures"].get("illustration")
    return written + write_illustrations(run_dir, resolved, block, formats)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m pfns4neurostim bed_reconstruction``).

    Args:
        argv: Arguments.

    Returns:
        Exit code.
    """
    p = argparse.ArgumentParser(prog="pfns4neurostim bed_reconstruction", description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides")
    p.add_argument("--replot", action="store_true", help="rebuild figures from the run's tables only")
    p.add_argument("--no-cache", action="store_true", help="neither read nor write the cell cache")
    p.add_argument("--shard", type=parse_shard, default=None, metavar="I/N",
                   help="run only every N-th task from I (compute-only; cluster lanes)")
    p.add_argument("--compute-only", action="store_true", help="cache cells, write only a shard record")
    p.add_argument("--only-cached", action="store_true", help="assemble tables and figures from cached cells only")
    p.add_argument("--read-workers", type=int, default=DEFAULT_READ_WORKERS,
                   help=f"concurrent cache reads before the run (default {DEFAULT_READ_WORKERS}; 0 or 1 = serial)")
    p.add_argument("--bed-log", choices=sorted(BED_LOG_MODES), default="off",
                   help="progress lines to stdout: per design step ('step') or also per scored candidate ('candidate')")
    args = p.parse_args(list(argv) if argv is not None else None)
    configure_bed_logging(args.bed_log)
    if args.bed_log != "off" and not args.replot:
        print(f"[bed_reconstruction] {device_banner()}", flush=True)
    if args.only_cached and (args.shard is not None or args.compute_only or args.no_cache):
        p.error("--only-cached assembles everything: it excludes --shard, --compute-only and --no-cache.")
    cfg = load_bed_reconstruction_config(args.config, args.set)
    if args.replot:
        for path in replot(cfg.run_dir, cfg.raw["figures"]["illustration"], cfg.raw["figures"]["fit_summary"],
                           cfg.raw["figures"]["elpd"], cfg.raw["figures"]["waveform_curves"],
                           cfg.raw["figures"]["queries_to_tau"]):
            print(path)
        return 0
    store = CellStore(str(cfg.raw["cells_root"]), enabled=not args.no_cache, only_cached=args.only_cached)
    print(run(cfg, store, shard=args.shard, compute_only=args.compute_only, read_workers=args.read_workers))
    return 0
