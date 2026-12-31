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
fixed designs still go to every reconstructor); a **list of design names** crosses those designs only (E1).

A design entry may carry ``device``: that design, and every reconstruction of it, then runs there instead of on the
models' configured device (E1: new designs on the CPU next to cached GPU cells). It enters those cells' identities
through the existing device fields; an entry without it keeps its identity.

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
from ..models.registry import GP_MLL_LEGACY_VERSION, MODEL_REGISTRY, build_surrogate, identity_params, model_version
from ..seeding import rng_for, seed_for, set_seed

__all__ = ["TASK_BUILDERS", "run_path", "BedReconstructionConfig", "DesignCell", "load_bed_reconstruction_config", "build_tasks",
           "select_tasks", "enumerate_cells", "run", "replot", "main"]

#: Dataset -> lazily imported task builder ``"module:function"``; the builder signature is
#: ``builder(data_root: str, **args) -> list[ReconTask]`` with ``args`` = the config's ``tasks.args``.
TASK_BUILDERS: dict[str, str] = {
    "sparc9": "pfns4neurostim.data.bed_tasks_sparc9:build_sparc9_tasks",
    "ninds_tms": "pfns4neurostim.data.bed_tasks_ninds:build_ninds_from_screening",
    "hbmep_rat": "pfns4neurostim.data.bed_tasks_hbmep:build_hbmep_from_screening",
    "hbmep_tms": "pfns4neurostim.data.bed_tasks_hbmep_tms:build_hbmep_tms_from_screening",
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
    "ordered": {"name", "kind", "rule"},                  # response-blind rule with a query order (Halton)
}
#: Keys any design entry may add: ``device`` (module docstring).
_DESIGN_OPTIONAL_KEYS: frozenset[str] = frozenset({"device"})
#: Keys a scope may hold besides its required ones: a run without the block draws nothing for it.
_OPTIONAL_KEYS: dict[str, set[str]] = {"figures": {"budget_readouts"}}
#: Design kinds with a query order, scored at every prefix, hence with an AUC.
_SEQUENTIAL_KINDS: tuple[str, ...] = ("active", "ordered")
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

    def crosses(self, design: str) -> bool:
        """Whether every reconstructor replays this design's sequences (``cross``: a boolean or a list of names)."""
        cross = self.raw["cross"]
        return cross if isinstance(cross, bool) else design in cross


def _check_scopes(raw: dict[str, Any], path: str) -> None:
    """Raise on an unknown or missing key in any fixed scope."""
    for scope, allowed in _KEYS.items():
        node: Any = raw
        for part in [p for p in scope.split(".") if p]:
            node = node.get(part, {}) if isinstance(node, dict) else {}
        if not isinstance(node, dict):
            raise ValueError(f"{path}: {scope!r} must be a mapping.")
        unknown, missing = set(node) - allowed - _OPTIONAL_KEYS.get(scope, set()), allowed - set(node)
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
    if not isinstance(raw["requery"], bool) or not isinstance(raw["cross"], (bool, list)):
        raise ValueError(f"{path}: requery must be a boolean, cross a boolean or a list of design names.")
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
    if isinstance(raw["cross"], list):
        driven = {d.get("name") for d in raw["designs"] if d.get("models")}
        if not raw["cross"] or not set(raw["cross"]) <= driven:
            raise ValueError(f"{path}: cross {raw['cross']} must list designs that have design models "
                             f"({sorted(driven)}); use false for none.")
    used_models: set[str] = {r for r in raw["reconstructors"] if r in MODEL_REGISTRY}
    for d in raw["designs"]:
        kind = d.get("kind")
        if kind not in _DESIGN_KEYS or set(d) - _DESIGN_OPTIONAL_KEYS != _DESIGN_KEYS[kind]:
            raise ValueError(f"{path}: design {d.get('name')!r} needs exactly the keys of its kind "
                             f"({ {k: sorted(v) for k, v in _DESIGN_KEYS.items()} }), got {sorted(d)}.")
        if "device" in d and (not isinstance(d["device"], str) or not d["device"]):
            raise ValueError(f"{path}: design {d['name']!r}: device must be a device name, got {d['device']!r}.")
        if kind == "ordered":
            rc.validate_ordered_rule(d["rule"], f"{path}: design {d['name']!r}")
            if float(raw["held_out"]["fraction"]) != 0.0:
                raise ValueError(f"{path}: design {d['name']!r} (ordered) needs held_out.fraction 0.")
            continue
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
    if raw["run_designs"] is not None and not set(raw["run_designs"]) <= set(names):
        raise ValueError(f"{path}: run_designs {raw['run_designs']} not a subset of the designs {names}.")
    # a null entry: an `extends` overlay drops a model the base run has and this one does not
    raw["model_params"] = {m: v for m, v in (raw["model_params"] or {}).items() if v is not None}
    extra = set(raw["model_params"] or {}) - used_models
    if extra:
        raise ValueError(f"{path}: model_params for model(s) {sorted(extra)} that no design or reconstructor uses.")
    for m in used_models:
        _load_group("model", m)                                     # every used model has a config group
    from .bed_budget_readouts import validate_budget_readouts  # noqa: PLC0415 - on demand
    from .bed_reconstruction_figures import (  # noqa: PLC0415 - on demand
        validate_elpd, validate_illustration, validate_queries_to_tau, validate_waveform)

    validate_illustration(raw["figures"]["illustration"], raw["designs"], raw["reconstructors"], path)
    validate_elpd(raw["figures"]["elpd"], path)
    validate_waveform(raw["figures"]["waveform_curves"], path)
    validate_queries_to_tau(raw["figures"]["queries_to_tau"],
                            [f"{n}_{s}" for n in raw["readouts"]["names"] for s in rc.SITE_SETS], path)
    validate_budget_readouts(raw["figures"].get("budget_readouts"), int(raw["n_init"]), int(raw["budget"]), path)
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


def _cell_device(cfg: BedReconstructionConfig, model: str, design: Mapping[str, Any] | None = None) -> str:
    """Device of a registry model: the design's own ``device`` (when a design is given), else the model's, else the run's."""
    return (design or {}).get("device") or _model_params(cfg, model).get("device") or str(cfg.raw["device"])


def _build(cfg: BedReconstructionConfig, key: str, design: Mapping[str, Any] | None = None) -> Any:
    """Construct a fresh reconstructor / design surrogate on its device (:func:`_cell_device`)."""
    if key in rc.BASELINE_RECONSTRUCTORS:
        return rc.BASELINE_RECONSTRUCTORS[key][1]()
    device = _cell_device(cfg, key, design)
    params = {k: v for k, v in _model_params(cfg, key).items() if k != "device"}
    return build_surrogate(key, device=device, **params)


#: BED's identity of GP-MLL on the RBF kernel ignores its optimizer settings (user, 2026-12-24). The default fit moved
#: from converged L-BFGS (5 starts, max_iter 50, lr 1.0) to Adam (100 steps, lr 0.08, 1 start); a shadow test on a third
#: of the hbMEP tasks (16 monopolar + 16 bipolar, 2 reps, random / max_variance_gp / eig_gp) found Adam's AUC of all-site
#: nRMSE within 0.006 of L-BFGS's and never worse, so the cells computed with L-BFGS stay valid: every GP-MLL (RBF)
#: identity is written with these optimizer values and the pre-switch version string, whatever the config says. The
#: run's config.yaml still records the optimizer actually configured. A non-RBF kernel gets its own identity.
#: To be revisited before publication (the user plans to rerun BED on the final configuration).
BED_GP_OPTIMIZER_KEYS: tuple[str, ...] = ("optimizer", "n_opt_steps", "lr", "n_restarts")
BED_GP_LEGACY_IDENTITY: dict[str, Any] = {"n_opt_steps": 50, "lr": 1.0, "n_restarts": 5}


def _bed_gp_alias(key: str, params: Mapping[str, Any]) -> bool:
    """Whether a model's BED identity takes the pre-2026-12-24 GP-MLL optimizer values (GP-MLL on the RBF kernel)."""
    return key == "gp_mll" and str(params.get("kernel", "rbf")) == "rbf"


def _bed_model_version(key: str, params: Mapping[str, Any]) -> str:
    """Version string of a model in BED: the registry's, except GP-MLL (RBF), which keeps its pre-switch string."""
    return GP_MLL_LEGACY_VERSION if _bed_gp_alias(key, params) else model_version(key, params)


def _version(raw: Mapping[str, Any], key: str) -> str:
    """Version string of a reconstructor or design model, from a resolved config (``cfg.raw`` or the run's config.yaml).

    A file-versioned row (the finetuned checkpoint) reads its params, so its string carries the weights hash.
    """
    if key in rc.BASELINE_RECONSTRUCTORS:
        return rc.BASELINE_RECONSTRUCTORS[key][0]
    return _bed_model_version(key, _raw_model_params(raw, key))


def _identity_params(key: str, params: dict[str, Any]) -> dict[str, Any]:
    """The params of a cache identity: everything that can change a result, without ``device`` (kept in its own key).

    GP-MLL on the RBF kernel takes :data:`BED_GP_LEGACY_IDENTITY` in place of its optimizer settings (2026-12-24).
    """
    out = {k: v for k, v in identity_params(key, params).items() if k != "device"}
    if _bed_gp_alias(key, params):
        out = {k: v for k, v in out.items() if k not in BED_GP_OPTIMIZER_KEYS} | BED_GP_LEGACY_IDENTITY
    return out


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
    """Design cells of one task and, for each, the reconstructors that replay it (``cross`` rule)."""
    recons = list(cfg.raw["reconstructors"])
    out: list[tuple[DesignCell, list[str]]] = []
    for d in cfg.designs():
        if d["kind"] == "fixed":
            out.append((DesignCell(d, None, None), recons))
            continue
        if d["kind"] == "ordered":               # model-free; an unscrambled rule has one realisation, so one cell
            reps = range(int(cfg.raw["n_reps"])) if d["rule"]["scramble"] else [None]
            out.extend((DesignCell(d, None, rep), recons) for rep in reps)
            continue
        if d["kind"] == "level_greedy":          # deterministic (fixed trial order, seeded models): one cell per model
            for model in d["models"]:
                mine = recons if cfg.crosses(d["name"]) else [r for r in recons if r == model
                                                        or r in rc.BASELINE_RECONSTRUCTORS]
                out.append((DesignCell(d, model, None), mine))
            continue
        for rep in range(int(cfg.raw["n_reps"])):
            for model in (d["models"] or [None]):
                mine = recons if (cfg.crosses(d["name"]) or model is None) else [r for r in recons if r == model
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
    if d["kind"] == "ordered":
        identity.update({"rule": dict(d["rule"]), "budget": int(cfg.raw["budget"]), "n_init": int(cfg.raw["n_init"]),
                         "rep": cell.rep})
        return identity
    if d["kind"] == "level_greedy":
        params = _model_params(cfg, cell.model)
        identity.update({"rule": dict(d["rule"]), "design_model": cell.model,
                         "design_model_version": _bed_model_version(cell.model, params),
                         "design_model_params": _identity_params(cell.model, params),
                         "device": _cell_device(cfg, cell.model, d),
                         "online_y_scaler": cfg.raw["online_y_scaler"]})
        return identity
    identity.update({"acquisition": _identity_acquisition(d, cell.model), "budget": int(cfg.raw["budget"]),
                     "n_init": int(cfg.raw["n_init"]), "rep": int(cell.rep), "design_model": cell.model})
    if cell.model is not None:
        params = _model_params(cfg, cell.model)
        identity.update({"design_model_version": _bed_model_version(cell.model, params),
                         "design_model_params": _identity_params(cell.model, params),
                         "device": _cell_device(cfg, cell.model, d),
                         "online_y_scaler": cfg.raw["online_y_scaler"]})
    return identity


def _recon_identity(cfg: BedReconstructionConfig, design_identity: dict[str, Any], recon: str,
                    design: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Everything that can change a reconstruction cell's readouts."""
    identity = {**design_identity, "experiment": _RECON_EXPERIMENT, "design_key": cell_key(design_identity),
                "reconstructor": recon, "reconstructor_version": _version(cfg.raw, recon),
                "recon_online_y_scaler": cfg.raw["online_y_scaler"],
                "readouts": list(cfg.raw["readouts"]["names"]), "min_sites": int(cfg.raw["readouts"]["min_sites"])}
    if recon in MODEL_REGISTRY:
        params = _model_params(cfg, recon)
        identity["reconstructor_params"] = _identity_params(recon, params)
        identity["recon_device"] = _cell_device(cfg, recon, design)
    return identity


def _run_design(cfg: BedReconstructionConfig, task: ReconTask, split: rc.TaskSplit, cell: DesignCell
                ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute one design cell: ``(payload, trajectory)`` with the sequence in the trajectory."""
    d = cell.design
    if d["kind"] == "fixed":
        seq = rc.run_fixed_design(task, split, d["rule"], bool(cfg.raw["requery"]))
    elif d["kind"] == "ordered":
        seq = rc.run_ordered_design(task, split, d["rule"], budget=int(cfg.raw["budget"]), n_init=int(cfg.raw["n_init"]),
                                    requery=bool(cfg.raw["requery"]),
                                    rng=rng_for(task.task_id, "ordered", d["name"], cell.rep, base_seed=cfg.seed))
    elif d["kind"] == "level_greedy":
        seq = rc.run_level_greedy_design(task, split, d["rule"], _build(cfg, cell.model, d), bool(cfg.raw["requery"]),
                                         str(cfg.raw["online_y_scaler"]))
    else:
        block = _acquisition_block(d)
        spec, params = build_acquisition(block["type"], block["params"], block["schedules"])
        # TabPFN's Thompson draw samples from torch's global generator, not from rng_acq: seed it per cell, or the design
        # would depend on which cells the process computed before it (lanes, resumed runs).
        set_seed(seed_for(task.task_id, "design", d["name"], cell.model, cell.rep, base_seed=cfg.seed))
        surrogate = _build(cfg, cell.model, d) if cell.model is not None else None
        seq = rc.run_active_design(
            task, split, surrogate, spec, params, budget=int(cfg.raw["budget"]), n_init=int(cfg.raw["n_init"]),
            requery=bool(cfg.raw["requery"]), online_y=str(cfg.raw["online_y_scaler"]),
            rng_init=rc.init_rng(task, int(cell.rep), cfg.seed),
            rng_acq=rng_for(task.task_id, "acq", d["name"], cell.model, cell.rep, base_seed=cfg.seed))
    times = seq.step_times_s
    return ({"n_queries": len(seq), "design_step_time_s": float(np.mean(times)) if times else 0.0},
            {"sequence": seq.to_dict()})


def _run_recon(cfg: BedReconstructionConfig, task: ReconTask, split: rc.TaskSplit, seq: rc.QuerySequence, recon: str,
               design: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute one reconstruction cell: ``(payload, trajectory)``, the per-step rows in the payload."""
    rows = rc.reconstruct(task, split, seq, _build(cfg, recon, design), online_y=str(cfg.raw["online_y_scaler"]),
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
    """One cell's endpoint: AUC of each held-out readout (NaN for a fixed design, which has no order) and final readouts."""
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
        if kind in _SEQUENTIAL_KINDS and col in df.columns and defined:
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
            requests.extend((task.dataset, _RECON_EXPERIMENT, _recon_identity(cfg, d_id, r, cell.design)) for r in recons)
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
    tasks = shard_tasks(build_tasks(cfg), shard)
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
                r_id = _recon_identity(cfg, d_id, recon, cell.design)
                r_hit = store.run(task.dataset, _RECON_EXPERIMENT, r_id,
                                  f"{task.task_id} {cell.label} rep={cell.rep} -> {recon}",
                                  lambda: _run_recon(cfg, task, split, seq, recon, cell.design))
                if r_hit is None:
                    continue
                cols = _cell_columns(task, split, cell, recon, cfg)
                rows = r_hit[0]["rows"]
                steps_rows.extend({**cols, **r} for r in rows)
                cell_rows.append({**cols, **_summary(rows, cell.design["kind"], readout_cols),
                                  "design_step_time_s": d_payload["design_step_time_s"]})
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
    resolved = copy.deepcopy(cfg.raw)
    resolved["resolved"] = {
        "n_tasks": len(tasks), "task_ids": [t.task_id for t in tasks],
        "model_versions": {k: _version(cfg.raw, k) for k in sorted({*cfg.raw["reconstructors"],
                                                           *(m for d in cfg.designs() if d["kind"] in ("active", "level_greedy")
                                                             for m in (d["models"] or []))})},
        "acquisitions": {d["name"]: _acquisition_block(d) for d in cfg.designs() if d["kind"] == "active"},
        "cells": {"hits": store.hits, "computed": store.computed, "failed": len(store.failures)},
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
           waveform: dict[str, Any] | None = None, queries_to_tau: dict[str, Any] | None = None,
           budget_readouts: dict[str, Any] | None = None) -> list[str]:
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
        budget_readouts: ``figures.budget_readouts`` block (E1: R^2, region R^2 and regret at declared query counts);
            default the run's own block; none = no E1 tables or figure.

    Returns:
        Written figure paths (and the illustrations' ``candidates.csv``).
    """
    from ..visualization import bed_reconstruction as viz  # noqa: PLC0415 - matplotlib on demand
    from ..visualization import style  # noqa: PLC0415
    from .bed_budget_readouts import write_budget_readouts  # noqa: PLC0415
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
        if summary["paired_against"]:                    # empty: the run holds one model (finetuning tree, 2026-12-26)
            written += style.save_figure(
                viz.plot_paired_differences(cells, f"auc_{readout}", str(summary["paired_model"]),
                                            list(summary["paired_against"])),
                figdir, f"paired_difference_auc_{readout}", formats=formats)
        calib = str(summary["calibration_readout"])
        written += style.save_figure(viz.plot_calibration(steps_view, calib, excluded), figdir, f"calibration_{calib}",
                                     formats=formats)
    elpd_block = elpd if elpd is not None else resolved["figures"].get("elpd")
    written += write_elpd(run_dir, resolved, elpd_block, formats, list(resolved["figures"]["curves_exclude"] or []))
    waveform_block = waveform if waveform is not None else resolved["figures"].get("waveform_curves")
    written += write_waveform_curves(run_dir, resolved, waveform_block, formats)
    e2_block = queries_to_tau if queries_to_tau is not None else resolved["figures"].get("queries_to_tau")
    written += write_queries_to_tau(run_dir, e2_block, formats)
    e1_block = budget_readouts if budget_readouts is not None else resolved["figures"].get("budget_readouts")
    written += write_budget_readouts(run_dir, resolved, e1_block, formats)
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
                           cfg.raw["figures"]["queries_to_tau"], cfg.raw["figures"].get("budget_readouts")):
            print(path)
        return 0
    store = CellStore(str(cfg.raw["cells_root"]), enabled=not args.no_cache, only_cached=args.only_cached)
    print(run(cfg, store, shard=args.shard, compute_only=args.compute_only, read_workers=args.read_workers))
    return 0
