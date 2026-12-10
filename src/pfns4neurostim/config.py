"""YAML config composition and validation.

An experiment YAML composes config *groups* through a ``defaults:`` block and may
override any resolved key inline::

    defaults:
      dataset: nhp
      model: [tabpfn_v2_5, gp_mll, gp_naive]
      acquisition: ei
    knob:
      type: k2_channel
      levels: [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    budget: 50

Groups live in ``configs/{dataset,model,acquisition}/<name>.yaml``. Everything is
validated into frozen dataclasses, and the **resolved** mapping is written to each
run's ``config.yaml`` so a result is always traceable to the exact settings that
produced it (P0.1 model version, P0.2 acquisition block, P0.3 budget semantics).

Unknown keys raise rather than being ignored — a typo in a config must never
silently run the wrong experiment.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
from dataclasses import dataclass, field
from typing import Any, Sequence

import yaml

from .data.preprocessing import DEFAULT_NORMALIZATION, ONLINE_Y_MODES, get_normalization

__all__ = [
    "DatasetConfig",
    "AcquisitionConfig",
    "KnobConfig",
    "ExperimentConfig",
    "load_experiment_config",
    "resolved_dict",
    "compose",
    "apply_overrides",
    "load_extended_yaml",
    "dataset_config_from_raw",
    "CONFIG_ROOT",
]

#: Root of the config-group tree, overridable for tests.
CONFIG_ROOT: str = os.environ.get("PFNS4NEUROSTIM_CONFIG_ROOT", "configs")




@dataclass(frozen=True)
class DatasetConfig:
    """Dataset selection.

    Attributes:
        name: Dataset name (``'nhp'``, ``'rat'``, ``'spinal'``, ``'5d_rat'``).
        subjects: Subject indices to evaluate.
        emgs: EMG indices, or ``None`` for every EMG of each subject.
        data_root: Directory holding the raw ``.mat`` trees. Cluster jobs set
            this to ``$SLURM_TMPDIR/data``.
        normalization: Preprocessing mode, a key of
            :data:`pfns4neurostim.data.preprocessing.NORMALIZATIONS`. Logged in
            the resolved config and in every tidy row.
        demo: ``'draws'`` runs on the recorded channels; ``'synthetic'`` fits the
            synthetic generator to each selected channel and runs on the fitted
            synthetic maps instead (exact ground truth; roadmap S0).
        generator_hotspots: Hotspots per fitted synthetic map (``synthetic`` only).
    """

    name: str
    subjects: tuple[int, ...]
    emgs: tuple[int, ...] | None = None
    data_root: str = "./data"
    normalization: str = DEFAULT_NORMALIZATION
    demo: str = "draws"
    generator_hotspots: int = 2

    def __post_init__(self) -> None:
        """Reject an unregistered normalization or demo at load time.

        Raises:
            ValueError: If ``normalization`` is not registered, ``demo`` is unknown, or
                ``generator_hotspots < 1``.
        """
        get_normalization(self.normalization)
        if self.demo not in ("synthetic", "draws"):
            raise ValueError(f"dataset.demo must be 'synthetic' or 'draws', got {self.demo!r}.")
        if self.generator_hotspots < 1:
            raise ValueError(f"dataset.generator_hotspots must be >= 1, got {self.generator_hotspots}.")


@dataclass(frozen=True)
class AcquisitionConfig:
    """Acquisition function and its parameters (P0.2 schema).

    Attributes:
        type: Acquisition name; must be a key of :data:`_ACQ_PARAMS`.
        params: Parameters for that type only; unknown keys raise.
        schedules: Optional per-parameter annealing schedules.
        label: Config-group name (e.g. ``'ucb_k2'``), so several configurations of
            one type stay distinguishable in tables and plots.
    """

    type: str
    params: dict[str, Any] = field(default_factory=dict)
    schedules: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    @property
    def name(self) -> str:
        """Display/grouping name: the config-group name, else the type."""
        return self.label or self.type

    def __post_init__(self) -> None:
        """Validate type, params and schedules against the acquisition registry.

        Delegating here means the registry is the single definition of what an
        acquisition type accepts: adding a type or a parameter never requires a
        parallel edit in the config layer.

        Raises:
            KeyError: If the type is not registered.
            ValueError: If a parameter or schedule key is not declared by the type.
        """
        from .acquisition.registry import build_acquisition  # noqa: PLC0415 - cycle

        build_acquisition(self.type, self.params, self.schedules)

    def as_block(self) -> dict[str, Any]:
        """Return the P0.2 acquisition block, as logged into the tidy CSV."""
        return {"type": self.type, "params": dict(self.params), "schedules": dict(self.schedules)}


@dataclass(frozen=True)
class KnobConfig:
    """Stress-knob selection.

    Attributes:
        type: Registered knob name (``'k2_channel'``, ``'k2_global'``, ...).
        levels: Explicit level ladder, or ``None`` for the knob's default.
        targets_db: SNR changes in dB relative to each channel's floor (e.g.
            ``[6, 0, -6, -12]``), solved exactly **per channel** by knobs that can
            invert them (K2-channel). Mutually exclusive with ``levels``.
        params: Knob-specific parameters, e.g. ``{df: 3, scale: 5}`` for K5.
    """

    type: str
    levels: tuple[float, ...] | None = None
    targets_db: tuple[float, ...] | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject a ladder specified two ways at once.

        Raises:
            ValueError: If both ``levels`` and ``targets_db`` are given.
        """
        if self.levels is not None and self.targets_db is not None:
            raise ValueError(
                "knob.levels and knob.targets_db are mutually exclusive: a ladder is "
                "either explicit levels or SNR-degradation targets solved per channel."
            )


@dataclass(frozen=True)
class ExperimentConfig:
    """Fully resolved experiment configuration.

    Attributes:
        experiment: Experiment type, e.g. ``'stress_sweep'``.
        family: Experiment family, used by the aggregator to group run dirs.
        tag: Run variant, used as the run directory's own name (``baseline``, ``ei``, ``ucb_sweep``, ...);
            the dataset and knob are already parent directories, so the tag never repeats them (2026-11-19).
        dataset: Dataset selection.
        models: Model keys to compare, in legend order.
        model_params: Per-model constructor parameters.
        acquisition: Acquisition block.
        knob: Stress-knob block.
        budget: Total queries including ``n_init`` (P0.3).
        n_init: Random initial queries.
        n_reps: BO repetitions per cell.
        gt_mode: ``'full_mean'`` or ``'split_half'`` (P0.7).
        gt_n_splits: Split draws R for ``gt_mode='split_half'``; each draw gives two
            cross-fitted instances and repetition ``i`` uses instance ``i mod 2R``.
        device: Torch device string.
        seed: Base seed; every cell derives its own seed from it.
        output_root: Root for outputs, normally ``output``.
        equivalence_margin: Pre-registered TOST margin in range-normalized
            regret units, used by the robustness table.
        cache_version: Invalidation stamp of the cell cache; bump it to discard
            every cached cell. Part of every cell identity. Version 2
            (2026-09-21) discards the cells computed while the loop was
            forbidden to re-query observed sites.
        cache_root: Cell-cache directory; empty means ``{output_root}/cells``.
        extra_acquisitions: The acquisition sweep list (``bo_benchmark``), empty for a single block.
        acquisition_overrides: Per-model acquisition replacing the sweep / single block for that model,
            e.g. ``{gp_mll: ts_joint}`` (``defaults.acquisition_overrides``). Cell identity uses the
            acquisition a model actually runs, so cached cells are shared with single-acquisition runs.
        source_path: Path of the YAML this was loaded from.
    """

    experiment: str
    family: str
    tag: str
    dataset: DatasetConfig
    models: tuple[str, ...]
    acquisition: AcquisitionConfig
    knob: KnobConfig
    budget: int = 50
    n_init: int = 5
    n_reps: int = 5
    gt_mode: str = "full_mean"
    gt_n_splits: int = 10
    online_y_scaler: str = "none"
    device: str = "cpu"
    seed: int = 42
    output_root: str = "output"
    equivalence_margin: float = 0.05
    cache_version: int = 2
    cache_root: str = ""
    model_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    extra_acquisitions: tuple[AcquisitionConfig, ...] = ()
    acquisition_overrides: dict[str, AcquisitionConfig] = field(default_factory=dict)
    source_path: str = ""

    @property
    def cell_cache_root(self) -> str:
        """Resolved cell-cache directory."""
        return self.cache_root or os.path.join(self.output_root, "cells")

    @property
    def acquisitions(self) -> tuple[AcquisitionConfig, ...]:
        """Every acquisition to run: the sweep list, or just the single block.

        ``bo_benchmark`` sweeps acquisition types (Hyp 0's ragged table); every
        other experiment uses exactly one, so this collapses to a 1-tuple.
        """
        return self.extra_acquisitions or (self.acquisition,)

    def acquisitions_for(self, model: str) -> tuple[AcquisitionConfig, ...]:
        """Acquisitions one model runs: its override alone, else the shared sweep.

        Args:
            model: Model key.

        Returns:
            A 1-tuple with the model's ``acquisition_overrides`` entry, or :attr:`acquisitions`.
        """
        override = self.acquisition_overrides.get(model)
        return (override,) if override is not None else self.acquisitions

    def acquisition_for(self, model: str) -> AcquisitionConfig:
        """The single acquisition of a one-acquisition experiment (stress sweep), per model.

        Args:
            model: Model key.

        Returns:
            The model's ``acquisition_overrides`` entry, else :attr:`acquisition`.
        """
        return self.acquisition_overrides.get(model, self.acquisition)

    @property
    def all_acquisitions(self) -> tuple[AcquisitionConfig, ...]:
        """Every distinct acquisition any model runs (sweep first, then overrides), by name."""
        seen: dict[str, AcquisitionConfig] = {a.name: a for a in self.acquisitions}
        for acq in self.acquisition_overrides.values():
            seen.setdefault(acq.name, acq)
        return tuple(seen.values())

    def __post_init__(self) -> None:
        """Validate cross-field constraints (budget semantics, non-empty grid)."""
        # Overrides may name models a --set models=[...] subset dropped, but never an unknown model (a typo).
        from .models.registry import MODEL_REGISTRY  # noqa: PLC0415 - avoid import cycle

        unknown_models = sorted(set(self.acquisition_overrides) - set(MODEL_REGISTRY))
        if unknown_models:
            raise ValueError(f"acquisition_overrides names unregistered model(s) {unknown_models}.")
        if self.budget <= self.n_init:
            raise ValueError(
                f"budget ({self.budget}) must exceed n_init ({self.n_init}); budget is "
                "the total number of queries including the initial design (P0.3)."
            )
        if self.n_reps < 1:
            raise ValueError(f"n_reps must be >= 1, got {self.n_reps}.")
        if self.gt_mode not in ("full_mean", "split_half"):
            raise ValueError(
                f"gt_mode must be 'full_mean' or 'split_half', got {self.gt_mode!r}."
            )
        if self.gt_n_splits < 1:
            raise ValueError(f"gt_n_splits must be >= 1, got {self.gt_n_splits}.")
        if self.online_y_scaler not in ONLINE_Y_MODES:
            raise ValueError(
                f"online_y_scaler must be one of {list(ONLINE_Y_MODES)}, "
                f"got {self.online_y_scaler!r}."
            )
        if not self.models:
            raise ValueError("models is empty; nothing to compare.")
        if self.equivalence_margin <= 0:
            raise ValueError(
                f"equivalence_margin must be > 0, got {self.equivalence_margin}. "
                "It is pre-registered in range-normalized regret units."
            )


def _read_yaml(path: str) -> dict[str, Any]:
    """Read a YAML file into a dict.

    Args:
        path: File path.

    Returns:
        Parsed mapping (empty for an empty file).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the document is not a mapping.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a mapping, got {type(data).__name__}.")
    return data


def _load_group(group: str, name: str) -> dict[str, Any]:
    """Load one config group file.

    Args:
        group: Group directory name (``'dataset'``, ``'model'``, ``'acquisition'``).
        name: File stem within the group.

    Returns:
        The group's mapping.
    """
    return _read_yaml(os.path.join(CONFIG_ROOT, group, f"{name}.yaml"))


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``update`` into a copy of ``base``.

    Args:
        base: Base mapping.
        update: Overriding mapping.

    Returns:
        The merged mapping; nested dicts merge, scalars and lists replace.
    """
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


#: Overlay keys of :func:`load_extended_yaml`: the base config (path relative to the overlay's folder) and the lists to
#: extend (dotted key -> items appended to the base's list at that key).
EXTENDS_KEY: str = "extends"
APPEND_KEY: str = "append"


def load_extended_yaml(path: str, _seen: tuple[str, ...] = ()) -> dict[str, Any]:
    """Read a YAML config that may be a thin overlay on another one.

    An overlay names its base with ``extends: <path>`` (relative to the overlay's own folder; the base may itself
    extend another). Its ``append`` mapping lists, per dotted key, items appended to the base's list at that key; every
    other key is deep-merged over the base (nested mappings merge, scalars and lists replace). A file without
    ``extends`` is returned as read. The result never holds ``extends`` or ``append``, so a resolved config written
    from it is complete on its own.

    Args:
        path: The YAML file.
        _seen: Files already on the extends chain (cycle detection; internal).

    Returns:
        The resolved mapping.

    Raises:
        ValueError: On an extends cycle, an ``append`` without ``extends``, or an ``append`` key that does not name a
            list in the base.
    """
    real = os.path.realpath(path)
    if real in _seen:
        raise ValueError(f"Config extends cycle: {' -> '.join(_seen + (real,))}")
    data = _read_yaml(path)
    base_rel = data.pop(EXTENDS_KEY, None)
    append = data.pop(APPEND_KEY, None) or {}
    if base_rel is None:
        if append:
            raise ValueError(f"{path}: '{APPEND_KEY}' needs '{EXTENDS_KEY}' (there is no base list to append to).")
        return data
    base = load_extended_yaml(os.path.join(os.path.dirname(path), str(base_rel)), _seen + (real,))
    if not isinstance(append, dict):
        raise ValueError(f"{path}: '{APPEND_KEY}' must map dotted keys to lists of items.")
    for dotted, items in append.items():
        node: Any = base
        parts = str(dotted).split(".")
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
        target = node.get(parts[-1]) if isinstance(node, dict) else None
        if not isinstance(target, list) or not isinstance(items, list):
            raise ValueError(f"{path}: append key {dotted!r} must name a list in the base and give a list of items.")
        node[parts[-1]] = target + copy.deepcopy(items)
    return _deep_merge(base, data)


def _parse_override(token: str) -> tuple[list[str], Any]:
    """Parse one ``dotted.key=value`` CLI override.

    Values are parsed as YAML, so ``2``, ``2.5``, ``true``, ``[1, 2]`` and
    ``cuda`` all do the obvious thing.

    Args:
        token: The override token.

    Returns:
        ``(key_path, value)``.

    Raises:
        ValueError: If the token has no ``=``.
    """
    if "=" not in token:
        raise ValueError(f"Override {token!r} must be of the form key=value.")
    key, raw = token.split("=", 1)
    return key.strip().split("."), yaml.safe_load(raw)


def apply_overrides(cfg: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply dotted-key overrides to a resolved mapping.

    Args:
        cfg: Resolved config mapping.
        overrides: Tokens of the form ``dotted.key=value``.

    Returns:
        A new mapping with the overrides applied.

    Raises:
        KeyError: If a key path does not exist — overrides must not invent keys.
    """
    out = copy.deepcopy(cfg)
    for token in overrides:
        path, value = _parse_override(token)
        node: Any = out
        for part in path[:-1]:
            if not isinstance(node, dict) or part not in node:
                raise KeyError(f"Override path {'.'.join(path)!r} does not exist in the config.")
            node = node[part]
        if not isinstance(node, dict) or path[-1] not in node:
            raise KeyError(f"Override path {'.'.join(path)!r} does not exist in the config.")
        node[path[-1]] = value
    return out


def dataset_config_from_raw(raw: dict[str, Any]) -> DatasetConfig:
    """Build and validate a :class:`DatasetConfig` from a resolved ``dataset`` block.

    The single parser of the dataset block, shared by every runner's config loader.

    Args:
        raw: The resolved ``dataset`` mapping (not mutated).

    Returns:
        The dataset configuration.

    Raises:
        ValueError: On an unknown key or an invalid value.
    """
    ds = dict(raw)
    emgs = ds.pop("emgs", None)
    dataset = DatasetConfig(
        name=ds.pop("name"),
        subjects=tuple(int(s) for s in ds.pop("subjects")),
        emgs=None if emgs in (None, "all") else tuple(int(e) for e in emgs),
        data_root=os.path.expandvars(str(ds.pop("data_root", "./data"))),
        normalization=str(ds.pop("normalization", DEFAULT_NORMALIZATION)),
        demo=str(ds.pop("demo", "draws")),
        generator_hotspots=int(ds.pop("generator_hotspots", 2)),
    )
    if ds:
        raise ValueError(f"Unknown dataset config key(s): {sorted(ds)}.")
    return dataset


def compose(path: str) -> dict[str, Any]:
    """Compose an experiment YAML with its ``defaults:`` groups.

    Args:
        path: Experiment YAML path.

    Returns:
        The resolved mapping, before dataclass validation.

    Raises:
        ValueError: On an unknown ``defaults`` group.
    """
    raw = _read_yaml(path)
    defaults = raw.pop("defaults", {}) or {}
    resolved: dict[str, Any] = {}

    for group, value in defaults.items():
        if group == "dataset":
            resolved["dataset"] = _load_group("dataset", value)
        elif group == "acquisition":
            if isinstance(value, str):
                resolved["acquisition"] = {**_load_group("acquisition", value), "label": value}
            else:
                blocks = [{**_load_group("acquisition", name), "label": name} for name in value]
                if not blocks:
                    raise ValueError(f"{path}: defaults.acquisition is an empty list.")
                resolved["acquisition"] = blocks[0]
                resolved["acquisitions"] = blocks
        elif group == "acquisition_overrides":
            # Per-model acquisition (2026-11-19): {model: acquisition group}. Lets one run hold the PFNs on
            # ts_marginal and the GPs on ts_joint, which a single sweep list cannot express.
            if not isinstance(value, dict) or not all(isinstance(n, str) for n in value.values()):
                raise ValueError(
                    f"{path}: defaults.acquisition_overrides must map model -> acquisition group name, "
                    f"got {value!r}."
                )
            resolved["acquisition_overrides"] = {
                str(model): {**_load_group("acquisition", name), "label": name} for model, name in value.items()
            }
        elif group == "model":
            names = [value] if isinstance(value, str) else list(value)
            resolved["models"] = names
            params: dict[str, Any] = {}
            for name in names:
                group_cfg = _load_group("model", name)
                params[name] = group_cfg.get("params", {})
            resolved["model_params"] = params
        elif group == "context":
            # The mechanism analyses' shared context ladder (B3 Step 4): one file per dataset, so every Hyp C
            # analysis of that dataset conditions on the same context sizes.
            resolved["context"] = _load_group("context", value)
        else:
            raise ValueError(
                f"Unknown defaults group {group!r} in {path}; "
                "expected one of dataset, model, acquisition, acquisition_overrides, context."
            )
    return _deep_merge(resolved, raw)


def load_experiment_config(
    path: str,
    overrides: Sequence[str] | None = None,
) -> ExperimentConfig:
    """Load, compose, override and validate an experiment config.

    Args:
        path: Experiment YAML path.
        overrides: ``dotted.key=value`` tokens from ``--set``.

    Returns:
        The validated :class:`ExperimentConfig`.

    Raises:
        ValueError: On unknown keys or invalid values.
    """
    merged = compose(path)
    if overrides:
        merged = apply_overrides(merged, list(overrides))

    ds_raw = dict(merged.pop("dataset", {}))
    acq_raw = dict(merged.pop("acquisition", {}))
    knob_raw = dict(merged.pop("knob", {}))

    dataset = dataset_config_from_raw(ds_raw)

    def _acq(block: dict[str, Any]) -> AcquisitionConfig:
        """Build and validate one acquisition block."""
        data = dict(block)
        built = AcquisitionConfig(
            type=data.pop("type"),
            params=dict(data.pop("params", {}) or {}),
            schedules=dict(data.pop("schedules", {}) or {}),
            label=str(data.pop("label", "") or ""),
        )
        if data:
            raise ValueError(f"Unknown acquisition config key(s): {sorted(data)}.")
        return built

    acquisition = _acq(acq_raw)
    extra_acquisitions = tuple(_acq(b) for b in (merged.pop("acquisitions", []) or []))
    acquisition_overrides = {
        str(model): _acq(block) for model, block in (merged.pop("acquisition_overrides", {}) or {}).items()
    }

    knob = KnobConfig(
        type=knob_raw.pop("type", "nominal"),
        levels=(
            None if knob_raw.get("levels") is None else tuple(float(v) for v in knob_raw.pop("levels"))
        ),
        targets_db=(
            None
            if knob_raw.get("targets_db") is None
            else tuple(float(v) for v in knob_raw.pop("targets_db"))
        ),
        params=dict(knob_raw.pop("params", {}) or {}),
    )
    knob_raw.pop("levels", None)
    knob_raw.pop("targets_db", None)
    if knob_raw:
        raise ValueError(f"Unknown knob config key(s): {sorted(knob_raw)}.")

    models = tuple(merged.pop("models"))
    model_params = {k: dict(v or {}) for k, v in (merged.pop("model_params", {}) or {}).items()}

    known = {
        "experiment",
        "family",
        "tag",
        "budget",
        "n_init",
        "n_reps",
        "gt_mode",
        "gt_n_splits",
        "online_y_scaler",
        "device",
        "seed",
        "output_root",
        "equivalence_margin",
        "cache_version",
        "cache_root",
    }
    unknown = set(merged) - known
    if unknown:
        raise ValueError(
            f"Unknown config key(s) {sorted(unknown)} in {path}; known keys: {sorted(known)}."
        )

    return ExperimentConfig(
        experiment=merged.pop("experiment", "stress_sweep"),
        family=merged.pop("family", "stress-sweep"),
        tag=merged.pop("tag", "run"),
        dataset=dataset,
        models=models,
        acquisition=acquisition,
        extra_acquisitions=extra_acquisitions,
        acquisition_overrides=acquisition_overrides,
        knob=knob,
        model_params=model_params,
        device=os.path.expandvars(str(merged.pop("device", "cpu"))),
        **{k: v for k, v in merged.items()},
        source_path=os.path.abspath(path),
    )


def _host_info() -> dict[str, Any]:
    """Describe the machine a run executes on, for result provenance.

    Local and cluster cells with the same seed are statistically equivalent but not bitwise
    identical (different GPU floating point), so every run records where it ran.

    Returns:
        ``{'node': hostname, 'cuda_device': GPU name or None, 'slurm_job_id': id or None}``.
    """
    device: str | None = None
    try:
        import torch  # noqa: PLC0415 - optional, keeps config import light

        if torch.cuda.is_available():
            device = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001 - provenance must never fail a finished run (e.g. CUDA half-visible)
        device = None
    return {
        "node": platform.node(),
        "cuda_device": device,
        "cpu": _cpu_model(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": platform.python_version(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "env_hash": _environment_hash(),
    }


def _environment_hash() -> str | None:
    """Short hash of the installed distributions, identifying the exact software stack (#8 rule 7).

    A cell's numbers depend on the whole stack, not only on this package: the same model version under a
    different torch or scikit-learn can differ. The Hyp 0 benchmark deliberately computes cells in three
    conda environments and merges them, so "which stack produced this row" has to be recoverable from the
    artefacts rather than from memory. Recorded as a hash rather than the full list to keep every shard
    record small; ``scripts/mila_setup.sh verify`` prints the list the hash was taken over.

    Returns:
        The first 12 hex characters of a SHA-1 over ``name==version`` for every installed distribution,
        sorted; ``None`` if the metadata cannot be read (provenance must never fail a finished run).
    """
    try:
        from importlib.metadata import distributions  # noqa: PLC0415 - stdlib, kept local

        names = sorted(
            f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata["Name"]
        )
        return hashlib.sha1("\n".join(names).encode()).hexdigest()[:12]
    except Exception:  # noqa: BLE001 - a missing or broken metadata tree must not fail a run
        return None


def _cpu_model() -> str:
    """Name of the host CPU (``/proc/cpuinfo`` on Linux, ``platform.processor()`` elsewhere).

    Returns:
        A human-readable CPU model, or ``'unknown'`` if it cannot be read.
    """
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def resolved_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """Serialize a config for ``config.yaml``, JSON-round-tripped for plain types.

    Args:
        cfg: The resolved configuration.

    The mapping always carries ``model_version`` (P0.1) and the verbatim
    ``acquisition`` block (P0.2), which ``evaluation.results.write_config``
    requires, so every run directory records exactly which model version and
    acquisition settings produced it.

    Returns:
        A plain nested mapping safe for ``yaml.safe_dump``.
    """
    from .models.registry import model_version  # noqa: PLC0415 - avoid import cycle

    out = {
        "experiment": cfg.experiment,
        "family": cfg.family,
        "tag": cfg.tag,
        "dataset": {
            "name": cfg.dataset.name,
            "subjects": list(cfg.dataset.subjects),
            "emgs": None if cfg.dataset.emgs is None else list(cfg.dataset.emgs),
            "data_root": cfg.dataset.data_root,
            "normalization": cfg.dataset.normalization,
            "demo": cfg.dataset.demo,
            "generator_hotspots": cfg.dataset.generator_hotspots,
        },
        "models": list(cfg.models),
        "model_version": {name: model_version(name, cfg.model_params.get(name)) for name in cfg.models},
        "model_params": cfg.model_params,
        "acquisition": cfg.acquisition.as_block(),
        "acquisitions": [a.as_block() for a in cfg.acquisitions],
        "acquisition_overrides": {m: {**a.as_block(), "label": a.name} for m, a in cfg.acquisition_overrides.items()},
        "knob": {
            "type": cfg.knob.type,
            "levels": None if cfg.knob.levels is None else list(cfg.knob.levels),
            "targets_db": None if cfg.knob.targets_db is None else list(cfg.knob.targets_db),
            "params": cfg.knob.params,
        },
        "budget": cfg.budget,
        "n_init": cfg.n_init,
        "n_reps": cfg.n_reps,
        "gt_mode": cfg.gt_mode,
        "online_y_scaler": cfg.online_y_scaler,
        "gt_n_splits": cfg.gt_n_splits,
        "device": cfg.device,
        "seed": cfg.seed,
        "output_root": cfg.output_root,
        "equivalence_margin": cfg.equivalence_margin,
        "cache_version": cfg.cache_version,
        "cache_root": cfg.cell_cache_root,
        "source_path": cfg.source_path,
        "host": _host_info(),
    }
    # Guarantee plain Python types (no numpy scalars) reach the YAML dump.
    return json.loads(json.dumps(out, default=str))
