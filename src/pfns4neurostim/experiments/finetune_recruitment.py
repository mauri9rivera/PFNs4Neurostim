"""Finetune TabPFN-2.5 on the synthetic recruitment-curve prior (finetuning plan Step 6; Hyp D exploratory arm).

Two subcommands, each with ``--config`` and dotted ``--set`` overrides (one-line commands)::

    python -m pfns4neurostim finetune_recruitment generate --config configs/experiment/finetune_recruitment_mvp.yaml
    python -m pfns4neurostim finetune_recruitment finetune --config configs/experiment/finetune_recruitment_mvp.yaml --set finetune.learning_rate=3.0e-7

``generate`` writes the train and validation shards of the generator named by ``generator_config:`` (a plain YAML read
by path, never composed and never reachable by ``--set``) to ``<shard_root>/<generator_id>/``. ``finetune`` trains on
those shards (:func:`pfns4neurostim.models.pfn.finetune.loop.finetune`) and writes its logs, the best and the final
checkpoint to the run directory ``<output_root>/<generator_id>/<tag>/`` next to the resolved config (``config.yaml``:
generator id, base model and its ``model_version``, and for ``finetune`` the paths and weight hashes of the result).
Nothing is overwritten unless ``--overwrite`` is given, and ``finetune`` refuses shards whose generator id differs from
the one computed from ``generator_config``.

Config keys: ``experiment`` (``finetune_recruitment``), ``tag``, ``generator_config``, ``shard_root``, ``output_root``,
``base_model``, ``shards`` (``n_train``, ``n_validation``, ``shard_size``) and the ``finetune`` block, one key per
:class:`~pfns4neurostim.models.pfn.finetune.loop.FinetuneConfig` field (``learning_rate`` has no default anywhere).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import yaml

from pfns4neurostim.config import apply_overrides
from pfns4neurostim.data.recruitment_prior.generator import generator_id
from pfns4neurostim.data.recruitment_prior.shards import COMPLETE_NAME, CONFIG_NAME, write_shards
from pfns4neurostim.models.pfn.finetune.loop import (
    BEST_CHECKPOINT_NAME, FINAL_CHECKPOINT_NAME, TRAIN_LOG_NAME, VALIDATION_LOG_NAME, FinetuneConfig, FinetuneResult,
    Y_TRANSFORMS_OFF, finetune, validate_config,
)
from pfns4neurostim.models.registry import model_version
from pfns4neurostim.seeding import set_seed

__all__ = ["FinetuneRecruitmentConfig", "load_finetune_recruitment_config", "run_generate", "run_finetune", "main",
           "build_base_regressor", "RegressorFactory"]

EXPERIMENT = "finetune_recruitment"
#: Registry rows that can serve as the base of the finetuning (the default TabPFN-2.5 checkpoint).
BASE_MODELS: tuple[str, ...] = ("tabpfn_v2_5",)
RESOLVED_CONFIG_NAME = "config.yaml"

#: Top-level keys the run adds to its resolved ``config.yaml``; the loader skips them, so that file reloads as a config.
_RUN_RECORD_KEYS: frozenset[str] = frozenset({"command", "resolved"})
#: Files of a finished run; ``--overwrite`` removes them before training, so a crash never leaves the old run's files.
_RUN_OUTPUTS: tuple[str, ...] = (BEST_CHECKPOINT_NAME, FINAL_CHECKPOINT_NAME, TRAIN_LOG_NAME, VALIDATION_LOG_NAME)

#: Allowed keys per scope (every key is required: there are no defaults in code).
_KEYS: dict[str, set[str]] = {
    "": {"experiment", "tag", "generator_config", "shard_root", "output_root", "base_model", "shards", "finetune"},
    "shards": {"n_train", "n_validation", "shard_size"},
    "finetune": {f.name for f in dataclasses.fields(FinetuneConfig)},
}

#: ``regressor_factory(config) -> TabPFNRegressor``: the seam that lets a test inject a tiny stand-in.
RegressorFactory = Callable[[FinetuneConfig], Any]


@dataclass(frozen=True)
class FinetuneRecruitmentConfig:
    """Resolved experiment config (every value from the YAML or ``--set``).

    Attributes:
        raw: The resolved mapping (YAML after overrides).
        generator: The generator config read from ``generator_config`` (plain dict).
    """

    raw: dict[str, Any]
    generator: dict[str, Any]

    @property
    def generator_id(self) -> str:
        """Hash of the resolved generator config (names the shard folder and the run folder)."""
        return generator_id(self.generator)

    @property
    def shard_dir(self) -> str:
        """``<shard_root>/<generator_id>``, where ``write_shards`` puts the splits."""
        return os.path.join(str(self.raw["shard_root"]), self.generator_id)

    @property
    def run_dir(self) -> str:
        """``<output_root>/<generator_id>/<tag>``."""
        return os.path.join(str(self.raw["output_root"]), self.generator_id, str(self.raw["tag"]))

    def finetune_config(self) -> FinetuneConfig:
        """The loop's settings, typed from the ``finetune:`` block (``--set`` values such as ``3e-7`` are YAML strings)."""
        block = self.raw["finetune"]
        types = {f.name: str(f.type) for f in dataclasses.fields(FinetuneConfig)}
        return FinetuneConfig(**{name: _typed(f"finetune.{name}", value, types[name]) for name, value in block.items()})

    def split_counts(self) -> dict[str, int]:
        """Number of tasks per split."""
        shards = self.raw["shards"]
        return {"train": _typed("shards.n_train", shards["n_train"], "int"),
                "validation": _typed("shards.n_validation", shards["n_validation"], "int")}


def _typed(key: str, value: Any, kind: str) -> Any:
    """Convert one config value to ``kind`` without loss, or raise.

    YAML reads ``3e-7`` (no dot) as a string, so numeric strings are parsed; a bool is never a number, and a
    non-integral value is never truncated to an int.

    Args:
        key: Dotted key, for the error message.
        value: The value from the YAML or ``--set``.
        kind: ``"int"``, ``"float"`` or ``"str"``.

    Returns:
        The converted value.

    Raises:
        ValueError: If the value is a bool, is not numeric where a number is needed, or is not integral for an int.
    """
    if kind == "str":
        return str(value)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number, got the boolean {value!r}.")
    try:
        number = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{key} must be a number, got {value!r}.") from err
    if kind == "float":
        return number
    if not number.is_integer():
        raise ValueError(f"{key} must be an integer, got {value!r}.")
    return int(number)


def _check_keys(raw: dict[str, Any], path: str) -> None:
    """Raise on an unknown or missing key in any scope of the config."""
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


def load_finetune_recruitment_config(path: str, overrides: Optional[Sequence[str]] = None) -> FinetuneRecruitmentConfig:
    """Load, override and validate a finetuning config, and read the generator config it names.

    Args:
        path: Experiment YAML.
        overrides: Dotted ``key=value`` overrides (never invent keys; the generator file's contents are not reachable).

    Returns:
        The resolved config.

    Raises:
        ValueError: On a missing or unknown key, a wrong ``experiment``, an unknown base model, a non-positive or
            non-integral count, a non-numeric value, a learning rate that is not finite and positive, or
            ``finetune.n_validation_tasks`` above ``shards.n_validation``.
        KeyError: If an override names a key that does not exist.
        FileNotFoundError: If ``generator_config`` does not exist.
    """
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    raw = {key: value for key, value in raw.items() if key not in _RUN_RECORD_KEYS}
    if overrides:
        raw = apply_overrides(raw, list(overrides))
    _check_keys(raw, path)
    if raw["experiment"] != EXPERIMENT:
        raise ValueError(f"{path}: experiment must be {EXPERIMENT!r}, got {raw['experiment']!r}.")
    if raw["base_model"] not in BASE_MODELS:
        raise ValueError(f"{path}: base_model must be one of {list(BASE_MODELS)}, got {raw['base_model']!r}.")
    for key, value in raw["shards"].items():
        if _typed(f"shards.{key}", value, "int") < 1:
            raise ValueError(f"{path}: shards.{key} must be >= 1, got {value!r}.")
    with open(str(raw["generator_config"]), "r", encoding="utf-8") as handle:
        generator = yaml.safe_load(handle)
    cfg = FinetuneRecruitmentConfig(raw=raw, generator=generator)
    settings = cfg.finetune_config()
    validate_config(settings)  # the loop's own checks, before any model is built or file written
    if settings.learning_rate <= 0:
        raise ValueError(f"{path}: finetune.learning_rate must be > 0 for a run, got {settings.learning_rate}.")
    if settings.n_validation_tasks > cfg.split_counts()["validation"]:
        raise ValueError(f"{path}: finetune.n_validation_tasks ({settings.n_validation_tasks}) exceeds "
                         f"shards.n_validation ({cfg.split_counts()['validation']}).")
    return cfg


def _write_resolved(cfg: FinetuneRecruitmentConfig, command: str, extra: dict[str, Any]) -> str:
    """Dump the resolved config with the generator id, the base model and its ``model_version`` to the run dir."""
    os.makedirs(cfg.run_dir, exist_ok=True)
    resolved = dict(cfg.raw)
    resolved["command"] = command
    resolved["resolved"] = {
        "generator_id": cfg.generator_id, "generator_config": cfg.generator, "shard_dir": cfg.shard_dir,
        "run_dir": cfg.run_dir, "base_model": cfg.raw["base_model"],
        "base_model_version": model_version(str(cfg.raw["base_model"])), **extra}
    path = os.path.join(cfg.run_dir, RESOLVED_CONFIG_NAME)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False, allow_unicode=True)
    return path


def run_generate(cfg: FinetuneRecruitmentConfig, *, overwrite: bool = False) -> str:
    """Write the train and validation shards of the generator config.

    Args:
        cfg: Resolved config.
        overwrite: Replace existing splits instead of refusing.

    Returns:
        The shard directory ``<shard_root>/<generator_id>``.

    Raises:
        FileExistsError: A split exists and ``overwrite`` is False (nothing is written for that split).
    """
    set_seed(int(cfg.generator["seed"]))
    for split, n_tasks in cfg.split_counts().items():
        directory = write_shards(cfg.generator, str(cfg.raw["shard_root"]), split, n_tasks,
                                 int(cfg.raw["shards"]["shard_size"]), overwrite=overwrite)
        print(f"[finetune_recruitment] wrote {n_tasks} {split} tasks to {directory}", flush=True)
    _write_resolved(cfg, "generate", {})
    return cfg.shard_dir


def _check_shards(cfg: FinetuneRecruitmentConfig) -> None:
    """Fail fast unless the shard directory is the one of this generator config and holds the declared counts.

    Raises:
        FileNotFoundError: No shard directory for this generator id (run ``generate``) or a split marker is absent.
        ValueError: The directory's recorded generator id or config differs from the one computed from
            ``generator_config``, or a split holds a different number of tasks than the config declares.
    """
    record_path = os.path.join(cfg.shard_dir, CONFIG_NAME)
    if not os.path.exists(record_path):
        raise FileNotFoundError(f"no shards for generator id {cfg.generator_id} under {cfg.shard_dir}; run the "
                                "generate subcommand first.")
    with open(record_path, "r", encoding="utf-8") as handle:
        record = yaml.safe_load(handle)
    if record.get("generator_id") != cfg.generator_id or record.get("generator_config") != cfg.generator:
        raise ValueError(f"{record_path} records generator id {record.get('generator_id')!r}, but generator_config "
                         f"{cfg.raw['generator_config']} has id {cfg.generator_id}: the shards are stale or foreign.")
    for split, n_tasks in cfg.split_counts().items():
        marker_path = os.path.join(cfg.shard_dir, split, COMPLETE_NAME)
        if not os.path.exists(marker_path):
            raise FileNotFoundError(f"split {split!r} of {cfg.shard_dir} is missing or incomplete; run generate.")
        with open(marker_path, "r", encoding="utf-8") as handle:
            marker = json.load(handle)
        if marker["generator_id"] != cfg.generator_id or marker["n_tasks"] != n_tasks:
            raise ValueError(f"split {split!r} of {cfg.shard_dir} holds {marker['n_tasks']} tasks of generator "
                             f"{marker['generator_id']}, the config declares {n_tasks} of {cfg.generator_id}.")


def build_base_regressor(config: FinetuneConfig) -> Any:
    """The base ``TabPFNRegressor`` of the finetuning: TabPFN-2.5's default checkpoint, as the loop needs it.

    Target transform off, batched fit mode, ``n_estimators_train`` members, seeded with ``config.seed``. The loop
    initialises its models exactly once.

    Args:
        config: Run settings.

    Returns:
        An uninitialised regressor on ``config.device``.
    """
    from tabpfn import TabPFNRegressor  # noqa: PLC0415 - heavy import, load on demand

    return TabPFNRegressor(
        device=config.device, n_estimators=config.n_estimators_train, random_state=config.seed, fit_mode="batched",
        differentiable_input=False, ignore_pretraining_limits=True,
        inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": Y_TRANSFORMS_OFF})


def run_finetune(cfg: FinetuneRecruitmentConfig, *, overwrite: bool = False,
                 regressor_factory: RegressorFactory = build_base_regressor) -> FinetuneResult:
    """Finetune on the shards of the generator config and write the run directory.

    Args:
        cfg: Resolved config.
        overwrite: Replace the checkpoints of an existing run directory instead of refusing.
        regressor_factory: Builds the regressor to finetune from the run settings (the seam a test uses to inject a
            tiny stand-in; the default loads TabPFN-2.5).

    Returns:
        The loop's result (paths, weight hashes, counts).

    Raises:
        FileExistsError: The run directory already holds checkpoints and ``overwrite`` is False. With ``overwrite``
            the previous run's checkpoints and logs are removed before training.
        FileNotFoundError, ValueError: The shards are missing, stale or of another size (see :func:`_check_shards`).
    """
    settings = cfg.finetune_config()
    validate_config(settings)  # again here: a config built in code skips the loader
    set_seed(settings.seed)
    _check_shards(cfg)
    finished = [name for name in (BEST_CHECKPOINT_NAME, FINAL_CHECKPOINT_NAME)
                if os.path.exists(os.path.join(cfg.run_dir, name))]
    if finished and not overwrite:
        raise FileExistsError(f"{cfg.run_dir} already holds {finished}; pass --overwrite to replace the run.")
    for name in _RUN_OUTPUTS:  # only reached with overwrite (or a run dir without checkpoints)
        stale = os.path.join(cfg.run_dir, name)
        if os.path.exists(stale):
            os.remove(stale)
    _write_resolved(cfg, "finetune", {"status": "started"})  # a crash still leaves the settings behind
    result = finetune(regressor_factory(settings), cfg.shard_dir, cfg.run_dir, settings)
    _write_resolved(cfg, "finetune", {"status": "finished", "result": dataclasses.asdict(result)})
    return result


def _parser() -> argparse.ArgumentParser:
    """Argument parser: ``generate`` and ``finetune``, each with ``--config``, ``--set`` and ``--overwrite``."""
    parser = argparse.ArgumentParser(prog="pfns4neurostim finetune_recruitment", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("generate", "write the train and validation shards of the generator config"),
                       ("finetune", "finetune TabPFN-2.5 on those shards")):
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("--config", required=True, help="experiment YAML")
        p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides (never invent keys)")
        p.add_argument("--overwrite", action="store_true",
                       help="replace existing shards (generate) or an existing run's checkpoints (finetune)")
    return parser


def main(argv: Optional[Sequence[str]] = None, *, regressor_factory: RegressorFactory = build_base_regressor) -> int:
    """CLI entry point (``python -m pfns4neurostim finetune_recruitment <generate|finetune>``).

    Args:
        argv: Arguments after the experiment name.
        regressor_factory: Seam for tests (see :func:`run_finetune`).

    Returns:
        Exit code.
    """
    args = _parser().parse_args(list(argv) if argv is not None else None)
    cfg = load_finetune_recruitment_config(args.config, args.set)
    if args.command == "generate":
        print(run_generate(cfg, overwrite=args.overwrite))
    else:
        result = run_finetune(cfg, overwrite=args.overwrite, regressor_factory=regressor_factory)
        print(result.best_checkpoint)
        print(result.final_checkpoint)
    return 0


