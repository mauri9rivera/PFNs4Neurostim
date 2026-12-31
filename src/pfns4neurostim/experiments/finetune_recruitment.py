"""Finetune TabPFN-2.5 on the synthetic recruitment-curve prior and score it on a held-out test set (plan Steps 6-7).

Five subcommands, each with ``--config`` and dotted ``--set`` overrides (one-line commands)::

    python -m pfns4neurostim finetune_recruitment generate --config configs/experiment/finetune_recruitment_mvp.yaml
    python -m pfns4neurostim finetune_recruitment finetune --config configs/experiment/finetune_recruitment_mvp.yaml --set finetune.learning_rate=3.0e-7
    python -m pfns4neurostim finetune_recruitment evaluate --config configs/experiment/finetune_recruitment_mvp.yaml --set evaluate.checkpoint=<path>
    python -m pfns4neurostim finetune_recruitment figures --config configs/experiment/finetune_recruitment_mvp.yaml
    python -m pfns4neurostim finetune_recruitment loss-scale --config configs/experiment/finetune_recruitment_mvp.yaml
    python -m pfns4neurostim finetune_recruitment finetune --config configs/experiment/finetuning/finetune_recruitment_lora.yaml --set finetune.learning_rate=3.0e-4 tag=lora_r8_lr_3.0e-4
    python -m pfns4neurostim finetune_recruitment finetune --config configs/experiment/finetuning/finetune_recruitment_lora.yaml --set finetune.learning_rate=3.0e-4 tag=lora_r8_lr_3.0e-4 --resume

``loss-scale`` (plan Step 9) measures ``finetune.crps_scale`` (c), the median ratio of the CE and CRPS step-gradient
norms of the pretrained model over the first ``finetune.loss_scale_steps`` training steps, and writes ``loss_scale.csv``
(one row per step) and ``loss_scale.yaml`` (c and the settings) to ``<output_root>/<generator_id>/loss_scale/``. The
value is then declared in the config by hand, before any CRPS run is trained.
``generate`` writes the train and validation shards of the generator named by ``generator_config:`` to
``<shard_root>/<generator_id>/`` and the test shards of the generator named by ``test_generator_config:`` to its own
``<shard_root>/<test_generator_id>/`` (both plain YAMLs read by path, never composed and never reachable by ``--set``).
``finetune`` trains on the train shards (:func:`pfns4neurostim.models.pfn.finetune.loop.finetune`) and writes its logs,
the best and the final checkpoint to the run directory ``<output_root>/<generator_id>/<tag>/`` next to the resolved
config (``config.yaml``: generator id, base model and its ``model_version``, and the paths and weight hashes of the
result). ``evaluate`` scores every model of ``evaluate.models`` on the test shards with
:func:`pfns4neurostim.evaluation.recruitment_test.score_task` and writes ``tidy.csv`` (one row per task and model, every
metric) and ``summary.csv`` (per model, context size and metric: mean and percentile-bootstrap CI over tasks, with the
number of tasks excluded from a metric) to ``<run_dir>/evaluate/``. No pass/fail margin: the table is the output.
``figures`` draws *Finetuning on the synthetic recruitment prior* (:mod:`pfns4neurostim.visualization.recruitment_prior`)
from the logs and ``evaluate/summary.csv`` of the runs named by ``figures.runs`` under ``<output_root>/<generator_id>/``
and writes the SVGs to ``<output_root>/<generator_id>/<figures.output_dir>/``; nothing is recomputed.
Nothing is overwritten unless ``--overwrite`` is given, and ``finetune`` and ``evaluate`` refuse shards whose generator
id differs from the one computed from their generator config. ``finetune --resume`` continues an interrupted run from its
``resume.state`` (plan Step 11; the loop writes it after every interval validation).

**Low-rank adaptation (plan Step 11).** The top-level ``lora:`` key selects the method: ``null`` is full finetuning
(Steps 5-9, unchanged), a mapping with every :class:`~pfns4neurostim.models.pfn.finetune.lora.LoRAConfig` field
(``rank``, ``alpha``, ``n_layers``, ``targets``) trains only low-rank adapters. It is a key of its own, not part of the
``finetune:`` block, so the block keeps exactly the :class:`FinetuneConfig` fields. A config may be a thin overlay
(``extends:``, :func:`pfns4neurostim.config.load_extended_yaml`), e.g. ``configs/experiment/finetuning/finetune_recruitment_lora.yaml``.

Config keys: ``experiment`` (``finetune_recruitment``), ``tag``, ``generator_config``, ``test_generator_config``,
``shard_root``, ``output_root``, ``base_model``, ``lora`` (``null`` or the adapter block), ``shards`` (``n_train``, ``n_validation``, ``n_test``, ``shard_size``),
the ``finetune`` block (one key per :class:`~pfns4neurostim.models.pfn.finetune.loop.FinetuneConfig` field;
``learning_rate`` has no default anywhere) the ``evaluate`` block (:class:`EvaluateConfig`) and the ``figures`` block (:class:`FiguresConfig`).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

from pfns4neurostim.config import _load_group, apply_overrides, load_extended_yaml
from pfns4neurostim.data.preprocessing import ONLINE_Y_MODES
from pfns4neurostim.data.recruitment_prior.generator import generator_id
from pfns4neurostim.data.recruitment_prior.placement import FIXED_REGIME
from pfns4neurostim.data.recruitment_prior.shards import COMPLETE_NAME, CONFIG_NAME, read_shards, write_shards
from pfns4neurostim.evaluation import recruitment_test as rt
from pfns4neurostim.evaluation.robustness import bootstrap_ci
from pfns4neurostim.models.pfn.finetune.checkpoint import checkpoint_hash
from pfns4neurostim.models.pfn.finetune.lora import LoRAConfig, validate_lora_config
from pfns4neurostim.models.pfn.finetune.loop import (
    BEST_CHECKPOINT_NAME, FINAL_CHECKPOINT_NAME, RESUME_STATE_NAME, TRAIN_LOG_NAME, VALIDATION_LOG_NAME, FinetuneConfig,
    FinetuneResult, LossScale, Y_TRANSFORMS_OFF, finetune, measure_loss_scale, validate_config,
)
from pfns4neurostim.models.registry import build_surrogate, model_version
from pfns4neurostim.seeding import rng_for, set_seed
from pfns4neurostim.visualization import recruitment_prior as viz

__all__ = ["FinetuneRecruitmentConfig", "EvaluateConfig", "FiguresConfig", "load_finetune_recruitment_config",
           "run_generate", "run_finetune", "run_loss_scale", "run_evaluate", "run_figures", "summarise", "main", "build_base_regressor", "RegressorFactory",
           "SurrogateFactory"]

EXPERIMENT = "finetune_recruitment"
#: Registry rows that can serve as the base of the finetuning (the default TabPFN-2.5 checkpoint).
BASE_MODELS: tuple[str, ...] = ("tabpfn_v2_5",)
RESOLVED_CONFIG_NAME = "config.yaml"
#: Files and folder of the evaluation output (``<run_dir>/evaluate/``).
EVALUATE_DIR, TIDY_NAME, SUMMARY_NAME = "evaluate", "tidy.csv", "summary.csv"
#: Folder and files of the loss-scale measurement (``<output_root>/<generator_id>/loss_scale/``).
LOSS_SCALE_DIR, LOSS_SCALE_TABLE, LOSS_SCALE_RECORD = "loss_scale", "loss_scale.csv", "loss_scale.yaml"
#: ``context_size`` value of the summary rows that pool every size.
ALL_SIZES = "all"
#: Top-level keys the run adds to its resolved ``config.yaml``; the loader skips them, so that file reloads as a config.
_RUN_RECORD_KEYS: frozenset[str] = frozenset({"command", "resolved"})
#: Files of a finished run; ``--overwrite`` removes them before training, so a crash never leaves the old run's files.
_RUN_OUTPUTS: tuple[str, ...] = (BEST_CHECKPOINT_NAME, FINAL_CHECKPOINT_NAME, TRAIN_LOG_NAME, VALIDATION_LOG_NAME,
                                  RESUME_STATE_NAME)
#: The test task's knob columns copied next to the metrics of every tidy row.
_TASK_COLUMNS: tuple[str, ...] = ("family", "moment_case", "placement", "snr_db_achieved", "flat_context_flag")


@dataclass(frozen=True)
class EvaluateConfig:
    """The ``evaluate:`` block, typed.

    Attributes:
        checkpoint: Finetuned checkpoint given to every model whose params have ``checkpoint: null``; ``None`` means
            ``<run_dir>/best.ckpt``.
        models: Registry keys scored side by side (adding ``gp_mll`` is a config change only).
        model_params: Per-model constructor overrides on top of the model's config group (``configs/model/<name>.yaml``).
        online_y_scaler: Affine y scaler fitted on each task's context (``none | minmax | zscore``); Step 8's setting.
        floor_nats: Per-observation log-density floor, nats on the range-normalised scale (Step 8: -20).
        half_max_fraction: Level fraction of the half-maximal intensity (0.5).
        flat_signal_tolerance: ``r2_true`` is excluded (NaN, counted) on a task whose true mean varies over its query
            intensities by at most this fraction of the query observations' variance.
        n_boot: Bootstrap resamples of the summary CIs.
        ci_level: Confidence level of the summary CIs.
        seed: Seed of the run (``set_seed``) and of the bootstrap streams.
        device: Torch device of the surrogates (a model's own ``device`` param overrides it).
        max_tasks: Score only the first ``max_tasks`` test tasks (``None`` = all; the strata stay equal only when it is a
            multiple of the number of context sizes).
        log_every_tasks: Print a progress line every this many tasks.
        coverage_levels: Probabilities of the central predictive intervals whose coverage is reported (plan Step 9).
        crps_levels: Quantile levels of the bar-distribution CRPS integral (plan Step 9).
    """

    checkpoint: Optional[str]
    models: list[str]
    model_params: dict[str, dict[str, Any]]
    online_y_scaler: str
    floor_nats: float
    half_max_fraction: float
    flat_signal_tolerance: float
    n_boot: int
    ci_level: float
    seed: int
    device: str
    max_tasks: Optional[int]
    log_every_tasks: int
    coverage_levels: tuple[float, ...]
    crps_levels: int


@dataclass(frozen=True)
class FiguresConfig:
    """The ``figures:`` block, typed.

    Attributes:
        runs: Run folder under ``<output_root>/<generator_id>/`` -> the text the figure's legend shows, in drawing order
            (quote both: YAML reads ``3.0e-7`` as a number and ``str()`` would write it ``3e-07``).
        untouched_model: Registry key of the off-the-shelf model (its rows are identical in every run).
        finetuned_model: Registry key of the finetuned model (the shade anchor and the rows of each run).
        smoothing_window: Rolling-mean window of the training curves, in kept steps.
        smoothing_min_periods: Observations a window needs before it is drawn.
        context_sizes: Context sizes drawn in the test-metric panels.
        test_metrics: Test metric -> ``mean`` | ``median``, the statistic each panel is read with.
        output_dir: Folder of the SVGs under ``<output_root>/<generator_id>/``.
    """

    runs: dict[str, str]
    untouched_model: str
    finetuned_model: str
    smoothing_window: int
    smoothing_min_periods: int
    context_sizes: list[int]
    test_metrics: dict[str, str]
    output_dir: str


#: Allowed keys per scope (every key is required: there are no defaults in code).
_KEYS: dict[str, set[str]] = {
    "": {"experiment", "tag", "generator_config", "test_generator_config", "shard_root", "output_root", "base_model",
         "lora", "shards", "finetune", "evaluate", "figures"},
    "lora": {f.name for f in dataclasses.fields(LoRAConfig)},   # checked only when lora is not null (full finetuning)
    "shards": {"n_train", "n_validation", "n_test", "shard_size"},
    "finetune": {f.name for f in dataclasses.fields(FinetuneConfig)},
    "evaluate": {f.name for f in dataclasses.fields(EvaluateConfig)},
    "figures": {f.name for f in dataclasses.fields(FiguresConfig)},
}

#: ``regressor_factory(config) -> TabPFNRegressor``: the seam that lets a test inject a tiny stand-in.
RegressorFactory = Callable[[FinetuneConfig], Any]
#: ``surrogate_factory(name, params, device) -> surrogate``: the seam that lets a test inject a stand-in model.
SurrogateFactory = Callable[[str, dict[str, Any], str], Any]


@dataclass(frozen=True)
class FinetuneRecruitmentConfig:
    """Resolved experiment config (every value from the YAML or ``--set``).

    Attributes:
        raw: The resolved mapping (YAML after overrides).
        generator: The training generator config read from ``generator_config`` (plain dict).
        test_generator: The test generator config read from ``test_generator_config`` (plain dict).
    """

    raw: dict[str, Any]
    generator: dict[str, Any]
    test_generator: dict[str, Any]

    @property
    def generator_id(self) -> str:
        """Hash of the resolved generator config (names the shard folder and the run folder)."""
        return generator_id(self.generator)

    @property
    def test_generator_id(self) -> str:
        """Hash of the test generator config (names the test shard folder)."""
        return generator_id(self.test_generator)

    @property
    def shard_dir(self) -> str:
        """``<shard_root>/<generator_id>``, where ``write_shards`` puts the train and validation splits."""
        return os.path.join(str(self.raw["shard_root"]), self.generator_id)

    @property
    def test_shard_dir(self) -> str:
        """``<shard_root>/<test_generator_id>``, where the test split lives."""
        return os.path.join(str(self.raw["shard_root"]), self.test_generator_id)

    @property
    def run_dir(self) -> str:
        """``<output_root>/<generator_id>/<tag>``."""
        return os.path.join(str(self.raw["output_root"]), self.generator_id, str(self.raw["tag"]))

    @property
    def evaluate_dir(self) -> str:
        """``<run_dir>/evaluate``."""
        return os.path.join(self.run_dir, EVALUATE_DIR)

    def finetune_config(self) -> FinetuneConfig:
        """The loop's settings, typed from the ``finetune:`` block (``--set`` values such as ``3e-7`` are YAML strings).

        ``crps_scale: null`` means not yet measured: the loop's neutral value 1.0 is used, which only a CE-only run
        (``crps_alpha: 0``) may do (the loader refuses ``crps_alpha > 0`` with a null scale).
        """
        block = self.raw["finetune"]
        types = {f.name: str(f.type) for f in dataclasses.fields(FinetuneConfig)}
        return FinetuneConfig(**{name: _typed(f"finetune.{name}", value, types[name]) for name, value in block.items()
                                 if not (name == "crps_scale" and value is None)})

    def lora_config(self) -> Optional[LoRAConfig]:
        """The ``lora:`` block, typed; ``None`` (``lora: null``) means full finetuning."""
        block = self.raw["lora"]
        if block is None:
            return None
        return LoRAConfig(rank=_typed("lora.rank", block["rank"], "int"), alpha=_typed("lora.alpha", block["alpha"], "float"),
                          n_layers=_typed("lora.n_layers", block["n_layers"], "int"),
                          targets=tuple(str(t) for t in (block["targets"] or ())))

    def evaluate_config(self) -> EvaluateConfig:
        """The ``evaluate:`` block, typed (``--set`` values such as ``-20`` or ``3e-7`` need an explicit cast)."""
        block = self.raw["evaluate"]
        checkpoint, max_tasks = block["checkpoint"], block["max_tasks"]
        return EvaluateConfig(
            checkpoint=None if checkpoint is None else str(checkpoint), models=[str(m) for m in block["models"]],
            model_params={str(k): dict(v or {}) for k, v in (block["model_params"] or {}).items()},
            online_y_scaler=str(block["online_y_scaler"]),
            floor_nats=_typed("evaluate.floor_nats", block["floor_nats"], "float"),
            half_max_fraction=_typed("evaluate.half_max_fraction", block["half_max_fraction"], "float"),
            flat_signal_tolerance=_typed("evaluate.flat_signal_tolerance", block["flat_signal_tolerance"], "float"),
            n_boot=_typed("evaluate.n_boot", block["n_boot"], "int"),
            ci_level=_typed("evaluate.ci_level", block["ci_level"], "float"),
            seed=_typed("evaluate.seed", block["seed"], "int"), device=str(block["device"]),
            max_tasks=None if max_tasks is None else _typed("evaluate.max_tasks", max_tasks, "int"),
            log_every_tasks=_typed("evaluate.log_every_tasks", block["log_every_tasks"], "int"),
            coverage_levels=tuple(_typed("evaluate.coverage_levels", v, "float") for v in block["coverage_levels"]),
            crps_levels=_typed("evaluate.crps_levels", block["crps_levels"], "int"))

    @property
    def runs_root(self) -> str:
        """``<output_root>/<generator_id>``: the folder of every run of this generator (and of its figures)."""
        return os.path.join(str(self.raw["output_root"]), self.generator_id)

    def figures_config(self) -> FiguresConfig:
        """The ``figures:`` block, typed (``--set`` values arrive as YAML scalars)."""
        block = self.raw["figures"]
        return FiguresConfig(
            runs={str(k): str(v) for k, v in dict(block["runs"] or {}).items()},
            untouched_model=str(block["untouched_model"]), finetuned_model=str(block["finetuned_model"]),
            smoothing_window=_typed("figures.smoothing_window", block["smoothing_window"], "int"),
            smoothing_min_periods=_typed("figures.smoothing_min_periods", block["smoothing_min_periods"], "int"),
            context_sizes=[_typed("figures.context_sizes", c, "int") for c in block["context_sizes"]],
            test_metrics={str(k): str(v) for k, v in dict(block["test_metrics"] or {}).items()},
            output_dir=str(block["output_dir"]))

    def split_counts(self) -> dict[str, int]:
        """Number of tasks per split of the training generator."""
        shards = self.raw["shards"]
        return {"train": _typed("shards.n_train", shards["n_train"], "int"),
                "validation": _typed("shards.n_validation", shards["n_validation"], "int")}

    def test_counts(self) -> dict[str, int]:
        """Number of tasks of the test split (of the test generator)."""
        return {"test": _typed("shards.n_test", self.raw["shards"]["n_test"], "int")}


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
        if scope == "lora" and raw.get("lora") is None:
            continue  # full finetuning: the adapter block is null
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


def _check_test_set(cfg: FinetuneRecruitmentConfig, path: str) -> None:
    """The test generator must be its own config with fixed context sizes, and ``n_test`` an equal split of them.

    Raises:
        ValueError: Same generator id as the training one, no ``fixed`` context sizes, or ``n_test`` not a multiple of
            the number of sizes (the strata would not have equal counts).
    """
    if cfg.test_generator_id == cfg.generator_id:
        raise ValueError(f"{path}: test_generator_config has the generator id of generator_config ({cfg.generator_id}).")
    sizes = cfg.test_generator.get("context_size", {}).get(FIXED_REGIME)
    if not sizes:
        raise ValueError(f"{path}: the test generator needs context_size.{FIXED_REGIME} (stratified sizes).")
    n_test = cfg.test_counts()["test"]
    if n_test % len(sizes):
        raise ValueError(f"{path}: shards.n_test ({n_test}) must be a multiple of the {len(sizes)} context sizes "
                         f"{list(sizes)} for equal counts per size.")


def _check_evaluate(cfg: FinetuneRecruitmentConfig, path: str) -> None:
    """Validate the ``evaluate:`` block's values.

    Raises:
        ValueError: An empty or repeated model list, ``model_params`` for a model not listed, a non-affine y scaler, a
            floor that is not finite, a level fraction or confidence level outside (0, 1), a non-positive count, or
            ``max_tasks`` outside ``[1, n_test]``.
    """
    ev = cfg.evaluate_config()
    if not ev.models or len(set(ev.models)) != len(ev.models):
        raise ValueError(f"{path}: evaluate.models must be a non-empty list without repeats, got {ev.models}.")
    unknown = sorted(set(ev.model_params) - set(ev.models))
    if unknown:
        raise ValueError(f"{path}: evaluate.model_params names model(s) {unknown} that are not in evaluate.models.")
    if ev.online_y_scaler not in ONLINE_Y_MODES:
        raise ValueError(f"{path}: evaluate.online_y_scaler must be one of {list(ONLINE_Y_MODES)}, got {ev.online_y_scaler!r}.")
    if not np.isfinite(ev.floor_nats):
        raise ValueError(f"{path}: evaluate.floor_nats must be finite.")
    if not (0.0 < ev.half_max_fraction < 1.0 and 0.0 < ev.ci_level < 1.0):
        raise ValueError(f"{path}: evaluate.half_max_fraction and evaluate.ci_level must lie in (0, 1).")
    if not 0.0 <= ev.flat_signal_tolerance < 1.0:
        raise ValueError(f"{path}: evaluate.flat_signal_tolerance must lie in [0, 1), got {ev.flat_signal_tolerance}.")
    if ev.n_boot < 1 or ev.log_every_tasks < 1:
        raise ValueError(f"{path}: evaluate.n_boot and evaluate.log_every_tasks must be >= 1.")
    if not ev.coverage_levels or len(set(ev.coverage_levels)) != len(ev.coverage_levels):
        raise ValueError(f"{path}: evaluate.coverage_levels must be a non-empty list without repeats.")
    for level in ev.coverage_levels:
        rt.coverage_column(level)   # raises on a level outside (0, 1) or not a whole percentage
    if ev.crps_levels < 2:
        raise ValueError(f"{path}: evaluate.crps_levels must be >= 2, got {ev.crps_levels}.")
    if ev.max_tasks is not None and not 1 <= ev.max_tasks <= cfg.test_counts()["test"]:
        raise ValueError(f"{path}: evaluate.max_tasks must be in [1, shards.n_test], got {ev.max_tasks}.")


def _check_figures(cfg: FinetuneRecruitmentConfig, path: str) -> None:
    """Validate the ``figures:`` block against the evaluate block and the test generator.

    Raises:
        ValueError: No run, equal untouched and finetuned models, a smoothing window below 1 or a minimum above it, a
            statistic other than ``mean`` / ``median`` or a metric set that is not the figure's panels, context sizes
            that are empty or not sizes of the test generator, or an output folder that is empty or a path.
    """
    fig = cfg.figures_config()
    if not fig.runs:
        raise ValueError(f"{path}: figures.runs must name at least one run folder.")
    if fig.untouched_model == fig.finetuned_model:
        raise ValueError(f"{path}: figures.untouched_model and figures.finetuned_model must differ.")
    if fig.smoothing_window < 1 or not 1 <= fig.smoothing_min_periods <= fig.smoothing_window:
        raise ValueError(f"{path}: figures.smoothing_window must be >= 1 and figures.smoothing_min_periods in "
                         f"[1, smoothing_window], got {fig.smoothing_window} and {fig.smoothing_min_periods}.")
    if set(fig.test_metrics) != set(viz.TEST_METRIC_PANELS) or not set(fig.test_metrics.values()) <= set(
            viz.STATISTIC_COLUMNS):
        raise ValueError(f"{path}: figures.test_metrics must map each of {list(viz.TEST_METRIC_PANELS)} to one of "
                         f"{sorted(viz.STATISTIC_COLUMNS)}, got {fig.test_metrics}.")
    sizes = set(cfg.test_generator["context_size"][FIXED_REGIME])
    if not fig.context_sizes or not set(fig.context_sizes) <= sizes:
        raise ValueError(f"{path}: figures.context_sizes {fig.context_sizes} must be a non-empty subset of the test "
                         f"generator's sizes {sorted(sizes)}.")
    if not fig.output_dir or os.path.basename(fig.output_dir) != fig.output_dir:
        raise ValueError(f"{path}: figures.output_dir must be a folder name, got {fig.output_dir!r}.")


def load_finetune_recruitment_config(path: str, overrides: Optional[Sequence[str]] = None) -> FinetuneRecruitmentConfig:
    """Load, override and validate a finetuning config, and read the two generator configs it names.

    Args:
        path: Experiment YAML.
        overrides: Dotted ``key=value`` overrides (never invent keys; the generator files' contents are not reachable).

    Returns:
        The resolved config.

    Raises:
        ValueError: On a missing or unknown key, a wrong ``experiment``, an unknown base model, a non-positive or
            non-integral count, a non-numeric value, a learning rate that is not finite and positive, an invalid
            ``evaluate`` or ``figures`` value, ``finetune.n_validation_tasks`` above ``shards.n_validation``, or a test generator that is
            not a fixed, equally stratified context-size set with an id of its own.
        KeyError: If an override names a key that does not exist.
        FileNotFoundError: If ``generator_config`` or ``test_generator_config`` does not exist.
    """
    raw = load_extended_yaml(path)  # a thin overlay names its base with `extends:` (plan Step 11's LoRA config)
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
    with open(str(raw["test_generator_config"]), "r", encoding="utf-8") as handle:
        test_generator = yaml.safe_load(handle)
    cfg = FinetuneRecruitmentConfig(raw=raw, generator=generator, test_generator=test_generator)
    _check_test_set(cfg, path)
    _check_evaluate(cfg, path)
    _check_figures(cfg, path)
    settings = cfg.finetune_config()
    validate_config(settings)  # the loop's own checks, before any model is built or file written
    lora = cfg.lora_config()
    if lora is not None:
        validate_lora_config(lora)
    if settings.crps_alpha > 0.0 and raw["finetune"]["crps_scale"] is None:
        raise ValueError(f"{path}: finetune.crps_alpha is {settings.crps_alpha} but finetune.crps_scale is null; measure "
                         "it with the loss-scale subcommand and declare it before training.")
    if settings.learning_rate <= 0:
        raise ValueError(f"{path}: finetune.learning_rate must be > 0 for a run, got {settings.learning_rate}.")
    if settings.n_validation_tasks > cfg.split_counts()["validation"]:
        raise ValueError(f"{path}: finetune.n_validation_tasks ({settings.n_validation_tasks}) exceeds "
                         f"shards.n_validation ({cfg.split_counts()['validation']}).")
    return cfg


def _write_resolved(cfg: FinetuneRecruitmentConfig, command: str, extra: dict[str, Any],
                    directory: Optional[str] = None) -> str:
    """Dump the resolved config with the generator ids, the base model and its ``model_version``.

    Args:
        cfg: Resolved config.
        command: Subcommand name.
        extra: Entries added to the ``resolved`` block.
        directory: Where to write ``config.yaml`` (default the run dir; ``evaluate`` uses ``<run_dir>/evaluate``).

    Returns:
        Path of the written file.
    """
    directory = cfg.run_dir if directory is None else directory
    os.makedirs(directory, exist_ok=True)
    resolved = dict(cfg.raw)
    resolved["command"] = command
    resolved["resolved"] = {
        "generator_id": cfg.generator_id, "generator_config": cfg.generator, "shard_dir": cfg.shard_dir,
        "test_generator_id": cfg.test_generator_id, "test_generator_config": cfg.test_generator,
        "test_shard_dir": cfg.test_shard_dir, "run_dir": cfg.run_dir, "base_model": cfg.raw["base_model"],
        "base_model_version": model_version(str(cfg.raw["base_model"])), **extra}
    path = os.path.join(directory, RESOLVED_CONFIG_NAME)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False, allow_unicode=True)
    return path


def run_generate(cfg: FinetuneRecruitmentConfig, *, overwrite: bool = False) -> str:
    """Write the train and validation shards of the generator config and the test shards of the test generator config.

    Args:
        cfg: Resolved config.
        overwrite: Replace existing splits instead of refusing.

    Returns:
        The training shard directory ``<shard_root>/<generator_id>`` (the test split is in ``cfg.test_shard_dir``).

    Raises:
        FileExistsError: A split exists and ``overwrite`` is False (nothing is written for that split).
    """
    set_seed(int(cfg.generator["seed"]))
    shard_size, root = int(cfg.raw["shards"]["shard_size"]), str(cfg.raw["shard_root"])
    for generator, counts in ((cfg.generator, cfg.split_counts()), (cfg.test_generator, cfg.test_counts())):
        for split, n_tasks in counts.items():
            directory = write_shards(generator, root, split, n_tasks, shard_size, overwrite=overwrite)
            print(f"[finetune_recruitment] wrote {n_tasks} {split} tasks to {directory}", flush=True)
    _write_resolved(cfg, "generate", {})
    return cfg.shard_dir


def _check_shards(shard_dir: str, generator: dict[str, Any], generator_path: str, counts: dict[str, int]) -> None:
    """Fail fast unless the shard directory is the one of this generator config and holds the declared counts.

    Args:
        shard_dir: ``<shard_root>/<generator_id>``.
        generator: The generator config the directory must belong to.
        generator_path: Its path, for the error messages.
        counts: Split name -> declared number of tasks.

    Raises:
        FileNotFoundError: No shard directory for this generator id (run ``generate``) or a split marker is absent.
        ValueError: The directory's recorded generator id or config differs from the one computed from the generator
            config, or a split holds a different number of tasks than the config declares.
    """
    gid = generator_id(generator)
    record_path = os.path.join(shard_dir, CONFIG_NAME)
    if not os.path.exists(record_path):
        raise FileNotFoundError(f"no shards for generator id {gid} under {shard_dir}; run the generate subcommand first.")
    with open(record_path, "r", encoding="utf-8") as handle:
        record = yaml.safe_load(handle)
    if record.get("generator_id") != gid or record.get("generator_config") != generator:
        raise ValueError(f"{record_path} records generator id {record.get('generator_id')!r}, but generator_config "
                         f"{generator_path} has id {gid}: the shards are stale or foreign.")
    for split, n_tasks in counts.items():
        marker_path = os.path.join(shard_dir, split, COMPLETE_NAME)
        if not os.path.exists(marker_path):
            raise FileNotFoundError(f"split {split!r} of {shard_dir} is missing or incomplete; run generate.")
        with open(marker_path, "r", encoding="utf-8") as handle:
            marker = json.load(handle)
        if marker["generator_id"] != gid or marker["n_tasks"] != n_tasks:
            raise ValueError(f"split {split!r} of {shard_dir} holds {marker['n_tasks']} tasks of generator "
                             f"{marker['generator_id']}, the config declares {n_tasks} of {gid}.")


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
                 regressor_factory: RegressorFactory = build_base_regressor, resume: bool = False) -> FinetuneResult:
    """Finetune on the shards of the generator config and write the run directory.

    ``lora: null`` is full finetuning; a ``lora:`` block trains low-rank adapters (plan Step 11). The loop is called
    exactly as before for a fresh full-finetuning run; ``lora`` and ``resume`` are passed only when they are used.

    Args:
        cfg: Resolved config.
        overwrite: Replace the checkpoints of an existing run directory instead of refusing.
        regressor_factory: Builds the regressor to finetune from the run settings (the seam a test uses to inject a
            tiny stand-in; the default loads TabPFN-2.5).
        resume: Continue an interrupted run from ``<run_dir>/resume.state`` (its ``config.yaml`` is kept until the run
            finishes; the loop refuses a state written under other settings).

    Returns:
        The loop's result (paths, weight hashes, counts).

    Raises:
        FileExistsError: The run directory already holds checkpoints and ``overwrite`` is False, or (``resume``) the
            run has already finished. With ``overwrite`` the previous run's checkpoints and logs are removed before
            training.
        FileNotFoundError: (``resume``) no ``resume.state`` in the run directory; or the shards are missing.
        ValueError: ``resume`` together with ``overwrite``; or the shards are stale or of another size (see
            :func:`_check_shards`).
    """
    settings = cfg.finetune_config()
    validate_config(settings)  # again here: a config built in code skips the loader
    lora = cfg.lora_config()
    if lora is not None:
        validate_lora_config(lora)
    set_seed(settings.seed)
    _check_shards(cfg.shard_dir, cfg.generator, str(cfg.raw["generator_config"]), cfg.split_counts())
    if resume:
        if overwrite:
            raise ValueError("--resume and --overwrite exclude each other: resume continues the run, overwrite replaces it.")
        if os.path.exists(os.path.join(cfg.run_dir, FINAL_CHECKPOINT_NAME)):
            raise FileExistsError(f"{cfg.run_dir} holds {FINAL_CHECKPOINT_NAME}: the run has finished, nothing to resume.")
        if not os.path.exists(os.path.join(cfg.run_dir, RESUME_STATE_NAME)):
            raise FileNotFoundError(f"no {RESUME_STATE_NAME} under {cfg.run_dir}: nothing to resume (start a fresh run).")
    else:
        finished = [name for name in (BEST_CHECKPOINT_NAME, FINAL_CHECKPOINT_NAME)
                    if os.path.exists(os.path.join(cfg.run_dir, name))]
        if finished and not overwrite:
            raise FileExistsError(f"{cfg.run_dir} already holds {finished}; pass --overwrite to replace the run.")
        for name in _RUN_OUTPUTS:  # only reached with overwrite (or a run dir without checkpoints)
            stale = os.path.join(cfg.run_dir, name)
            if os.path.exists(stale):
                os.remove(stale)
        _write_resolved(cfg, "finetune", {"status": "started"})  # a crash still leaves the settings behind
    options: dict[str, Any] = {}
    if lora is not None:
        options["lora"] = lora
    if resume:
        options["resume"] = True
    result = finetune(regressor_factory(settings), cfg.shard_dir, cfg.run_dir, settings, **options)
    _write_resolved(cfg, "finetune", {"status": "finished", "result": dataclasses.asdict(result)})
    return result


def run_loss_scale(cfg: FinetuneRecruitmentConfig, *, overwrite: bool = False,
                   regressor_factory: RegressorFactory = build_base_regressor) -> LossScale:
    """Measure ``crps_scale`` on the pretrained model and write ``<output_root>/<generator_id>/loss_scale/``.

    Args:
        cfg: Resolved config.
        overwrite: Replace an existing measurement instead of refusing.
        regressor_factory: Builds the pretrained regressor (the seam a test uses).

    Returns:
        The measurement (see :func:`~pfns4neurostim.models.pfn.finetune.loop.measure_loss_scale`).

    Raises:
        FileExistsError: A measurement exists and ``overwrite`` is False.
        FileNotFoundError, ValueError: The shards are missing, stale or of another size.
    """
    settings = cfg.finetune_config()
    validate_config(settings)
    _check_shards(cfg.shard_dir, cfg.generator, str(cfg.raw["generator_config"]), cfg.split_counts())
    out_dir = os.path.join(cfg.runs_root, LOSS_SCALE_DIR)
    record = os.path.join(out_dir, LOSS_SCALE_RECORD)
    if os.path.exists(record) and not overwrite:
        raise FileExistsError(f"{record} exists; pass --overwrite to measure again.")
    result = measure_loss_scale(regressor_factory(settings), cfg.shard_dir, settings)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"step": np.arange(1, len(result.ce) + 1), "ce_grad_norm": result.ce_grad_norm,
                  "crps_grad_norm": result.crps_grad_norm,
                  "ratio": np.asarray(result.ce_grad_norm) / np.asarray(result.crps_grad_norm),
                  "ce": result.ce, "crps": result.crps,
                  "task_indices": [" ".join(map(str, ix)) for ix in result.task_indices]}
                 ).to_csv(os.path.join(out_dir, LOSS_SCALE_TABLE), index=False)
    with open(record, "w", encoding="utf-8") as handle:
        yaml.safe_dump({"crps_scale": result.scale, "statistic": "median of ce_grad_norm / crps_grad_norm",
                        "generator_id": cfg.generator_id, "base_model": cfg.raw["base_model"],
                        "base_model_version": model_version(str(cfg.raw["base_model"])),
                        "finetune": dataclasses.asdict(settings)}, handle, sort_keys=False)
    print(f"[finetune_recruitment] loss-scale: crps_scale = {result.scale:.6g} (median over {len(result.ce)} steps; "
          f"ratio range {min(np.asarray(result.ce_grad_norm) / np.asarray(result.crps_grad_norm)):.4g} to "
          f"{max(np.asarray(result.ce_grad_norm) / np.asarray(result.crps_grad_norm)):.4g})", flush=True)
    return result


# ----------------------------------------------------------------------------------------------------------------------
# evaluate
# ----------------------------------------------------------------------------------------------------------------------
def _default_surrogate_factory(name: str, params: dict[str, Any], device: str) -> Any:
    """``build_surrogate`` exactly as ``bed_reconstruction`` builds a model: registry row, params from its config group."""
    return build_surrogate(name, device=device, **params)


def _model_params(ev: EvaluateConfig, name: str, checkpoint: str) -> dict[str, Any]:
    """Constructor params of one model: its config group's ``params``, then ``evaluate.model_params`` overrides.

    A ``checkpoint`` still ``null`` after that (the finetuned row) is set to ``checkpoint``.
    """
    group = dict(_load_group("model", name).get("params") or {})
    params = {**group, **ev.model_params.get(name, {})}
    if "checkpoint" in params and params["checkpoint"] is None:
        params["checkpoint"] = checkpoint
    return params


def summarise(tidy: pd.DataFrame, *, n_boot: int, ci_level: float, seed: int) -> pd.DataFrame:
    """Per model, context size and metric: mean and median over tasks, each with a percentile-bootstrap CI, and the
    exclusions. The median is the statistic to read for ``r2_true`` (user, 2026-12-09): R^2 against a nearly flat true
    curve can still be large and negative above ``flat_signal_tolerance``, which moves the mean, not the median.

    One extra block of rows, ``context_size = 'all'``, pools every size. A metric of :data:`rt.EXCLUDABLE_METRICS` is
    NaN for a task whose curve has no crossing: that task is left out of the mean and counted in ``n_excluded``. Any
    other NaN raises.

    Args:
        tidy: One row per task and model (the columns of :func:`run_evaluate`'s ``tidy.csv``).
        n_boot: Bootstrap resamples.
        ci_level: Confidence level.
        seed: Base seed of the bootstrap streams (one stream per model, size and metric).

    Returns:
        Columns ``model, model_version, context_size, metric, n_tasks, n_valid, n_excluded, mean, ci_lo, ci_hi, median,
        median_ci_lo, median_ci_hi``.

    Raises:
        ValueError: On a NaN in a metric that cannot be excluded.
    """
    rows: list[dict[str, Any]] = []
    sizes = sorted(int(s) for s in tidy["context_size"].unique())
    for (model, version), frame in tidy.groupby(["model", "model_version"], sort=False):
        for size in [*sizes, ALL_SIZES]:
            part = frame if size == ALL_SIZES else frame[frame["context_size"] == size]
            if part.empty:
                continue
            for metric in rt.metric_columns(tidy.columns):
                values = part[metric].to_numpy(dtype=np.float64)
                finite = np.isfinite(values)
                if not finite.all() and metric not in rt.EXCLUDABLE_METRICS:
                    raise ValueError(f"{model}: {int((~finite).sum())} non-finite {metric} value(s) at context size {size}.")
                valid = values[finite]
                lo, hi = bootstrap_ci(valid, n_boot=n_boot, level=ci_level,
                                      rng=rng_for("finetune_recruitment_evaluate", model, size, metric, base_seed=seed))
                med_lo, med_hi = bootstrap_ci(valid, n_boot=n_boot, level=ci_level, statistic="median",
                                              rng=rng_for("finetune_recruitment_evaluate", model, size, metric, "median",
                                                          base_seed=seed))
                rows.append({"model": model, "model_version": version, "context_size": size, "metric": metric,
                             "n_tasks": int(values.size), "n_valid": int(valid.size),
                             "n_excluded": int(values.size - valid.size),
                             "mean": float(valid.mean()) if valid.size else float("nan"), "ci_lo": lo, "ci_hi": hi,
                             "median": float(np.median(valid)) if valid.size else float("nan"),
                             "median_ci_lo": med_lo, "median_ci_hi": med_hi})
    return pd.DataFrame(rows)


def run_evaluate(cfg: FinetuneRecruitmentConfig, *, overwrite: bool = False,
                 surrogate_factory: Optional["SurrogateFactory"] = None) -> pd.DataFrame:
    """Score every model of ``evaluate.models`` on the test shards and write ``<run_dir>/evaluate/``.

    Each task is scored independently by :func:`~pfns4neurostim.evaluation.recruitment_test.score_task`: the surrogate
    is refitted on the task's context only and read at the context, query and grid intensities (the surrogate protocol
    has no batched fit, so tasks are scored one by one; one surrogate per model is reused across tasks).

    Args:
        cfg: Resolved config.
        overwrite: Replace an existing ``evaluate`` output instead of refusing.
        surrogate_factory: ``(name, params, device) -> surrogate`` (default: ``build_surrogate``); the seam a test uses.

    Returns:
        The summary table written to ``summary.csv`` (see :func:`summarise`).

    Raises:
        FileExistsError: ``tidy.csv`` exists and ``overwrite`` is False.
        FileNotFoundError: The checkpoint of a finetuned model, or the test shards, are missing.
        ValueError: The test shards are stale or foreign, or a test task is not rectified-logistic or has a flat truth.
    """
    ev = cfg.evaluate_config()
    factory = _default_surrogate_factory if surrogate_factory is None else surrogate_factory
    set_seed(ev.seed)
    _check_shards(cfg.test_shard_dir, cfg.test_generator, str(cfg.raw["test_generator_config"]), cfg.test_counts())
    tidy_path = os.path.join(cfg.evaluate_dir, TIDY_NAME)
    if os.path.exists(tidy_path) and not overwrite:
        raise FileExistsError(f"{tidy_path} exists; pass --overwrite to replace the evaluation.")
    checkpoint = ev.checkpoint if ev.checkpoint is not None else os.path.join(cfg.run_dir, BEST_CHECKPOINT_NAME)
    params = {name: _model_params(ev, name, checkpoint) for name in ev.models}
    for name, p in params.items():
        if p.get("checkpoint") is not None and not os.path.exists(str(p["checkpoint"])):
            raise FileNotFoundError(f"{name}: checkpoint {p['checkpoint']} does not exist; finetune first or set "
                                    "evaluate.checkpoint.")
    versions = {name: model_version(name, p) for name, p in params.items()}
    threshold_fraction = float(cfg.test_generator["steepness"]["rise_fractions"][0])
    tasks = [t for t in read_shards(cfg.test_shard_dir, "test")]
    if ev.max_tasks is not None:
        tasks = tasks[: ev.max_tasks]
    _write_resolved(cfg, "evaluate", {
        "status": "started", "checkpoint": checkpoint,
        "checkpoint_hash": checkpoint_hash(checkpoint) if os.path.exists(checkpoint) else None,
        "model_versions": versions, "threshold_fraction": threshold_fraction, "n_tasks_scored": len(tasks)},
        directory=cfg.evaluate_dir)

    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    for name in ev.models:
        model_params = dict(params[name])
        device = str(model_params.pop("device", None) or ev.device)
        surrogate = factory(name, model_params, device)
        for done, task in enumerate(tasks, start=1):
            scores = rt.score_task(task, surrogate, online_y=ev.online_y_scaler, floor_nats=ev.floor_nats,
                                   threshold_fraction=threshold_fraction, half_max_fraction=ev.half_max_fraction,
                                   flat_signal_tolerance=ev.flat_signal_tolerance,
                                   coverage_levels=ev.coverage_levels, crps_levels=ev.crps_levels)
            rows.append({"task_index": task.index, "model": name, "model_version": versions[name],
                         "context_size": int(task.knobs["n_context"]), "n_query": int(task.x_query.size),
                         "true_signal_share": rt.true_signal_share(task),
                         **{col: task.knobs.get(col) for col in _TASK_COLUMNS}, **scores})
            if done % ev.log_every_tasks == 0 or done == len(tasks):
                print(f"[finetune_recruitment] evaluate {name}: {done}/{len(tasks)} tasks, "
                      f"{time.perf_counter() - start:.0f} s", flush=True)
    tidy = pd.DataFrame(rows)
    tidy.to_csv(tidy_path, index=False)   # before the summary: a summary error must never lose the scored tasks
    summary = summarise(tidy, n_boot=ev.n_boot, ci_level=ev.ci_level, seed=ev.seed)
    summary.to_csv(os.path.join(cfg.evaluate_dir, SUMMARY_NAME), index=False)
    excluded = summary[(summary["context_size"] == ALL_SIZES) & (summary["n_excluded"] > 0)]
    _write_resolved(cfg, "evaluate", {
        "status": "finished", "checkpoint": checkpoint,
        "checkpoint_hash": checkpoint_hash(checkpoint) if os.path.exists(checkpoint) else None,
        "model_versions": versions, "threshold_fraction": threshold_fraction, "n_tasks_scored": len(tasks),
        "excluded": {f"{r.model}/{r.metric}": int(r.n_excluded) for r in excluded.itertuples()}},
        directory=cfg.evaluate_dir)
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------
def _read_run_file(path: str) -> pd.DataFrame:
    """Read one CSV of a finished run, or fail with the command that makes it."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist; the figures read finished runs (finetune, then evaluate).")
    return pd.read_csv(path)


def run_figures(cfg: FinetuneRecruitmentConfig) -> list[str]:
    """Draw *Finetuning on the synthetic recruitment prior* from the runs named by ``figures.runs``.

    Reads ``train_log.csv``, ``validation_log.csv`` and ``evaluate/summary.csv`` (and the evaluation's recorded
    ``ci_level``) of every run under ``<output_root>/<generator_id>/`` and writes the two SVGs to
    ``<output_root>/<generator_id>/<figures.output_dir>/``. Steps left out of the training curves are counted and printed.

    Args:
        cfg: Resolved config.

    Returns:
        The written SVG paths.

    Raises:
        FileNotFoundError: A run's log or summary is missing.
        ValueError: The runs disagree on the untouched model, the validation split or the CI level, or a log is
            malformed (see :func:`pfns4neurostim.visualization.recruitment_prior.training_curve`).
    """
    fig = cfg.figures_config()
    curves, summaries, levels = [], {}, set()
    for folder, label in fig.runs.items():
        run_dir = os.path.join(cfg.runs_root, folder)
        curve = viz.training_curve(
            label, _read_run_file(os.path.join(run_dir, TRAIN_LOG_NAME)),
            _read_run_file(os.path.join(run_dir, VALIDATION_LOG_NAME)), smoothing_window=fig.smoothing_window,
            smoothing_min_periods=fig.smoothing_min_periods)
        print(f"[finetune_recruitment] figures {folder}: {curve.n_dropped} skipped step(s) left out of the training "
              f"curves, best validation loss {curve.best_loss:.4f} at {curve.best_tasks_seen:.0f} tasks "
              f"(untouched {curve.step0_loss:.4f})", flush=True)
        curves.append(curve)
        summaries[label] = _read_run_file(os.path.join(run_dir, EVALUATE_DIR, SUMMARY_NAME))
        with open(os.path.join(run_dir, EVALUATE_DIR, RESOLVED_CONFIG_NAME), "r", encoding="utf-8") as handle:
            levels.add(float(yaml.safe_load(handle)["evaluate"]["ci_level"]))
    if len(levels) != 1:
        raise ValueError(f"the evaluations used different CI levels {sorted(levels)}.")
    out_dir = os.path.join(cfg.runs_root, fig.output_dir)
    written = viz.finetune_training_curves(curves, out_dir, anchor_model=fig.finetuned_model,
                                           untouched_model=fig.untouched_model, smoothing_window=fig.smoothing_window)
    written += viz.synthetic_test_metrics(
        summaries, out_dir, untouched_model=fig.untouched_model, finetuned_model=fig.finetuned_model,
        statistics=fig.test_metrics, context_sizes=fig.context_sizes, ci_level=levels.pop())
    return written


# ----------------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------------
def _parser() -> argparse.ArgumentParser:
    """Argument parser: ``generate``, ``finetune``, ``evaluate`` and ``figures``, each with ``--config`` and ``--set``
    (``--overwrite`` replaces existing shards, checkpoints or evaluation output; ``figures`` always rewrites its SVGs)."""
    parser = argparse.ArgumentParser(prog="pfns4neurostim finetune_recruitment", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("generate", "write the train, validation and test shards of the generator configs"),
                       ("finetune", "finetune TabPFN-2.5 on the train shards"),
                       ("evaluate", "score the models on the held-out test shards"),
                       ("figures", "draw the finetuning figures from the finished runs"),
                       ("loss-scale", "measure finetune.crps_scale on the pretrained model (plan Step 9)")):
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("--config", required=True, help="experiment YAML")
        p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides (never invent keys)")
        p.add_argument("--overwrite", action="store_true",
                       help="replace existing shards (generate), checkpoints (finetune), evaluation output (evaluate) "
                            "or a loss-scale measurement (loss-scale)")
        if name == "finetune":
            p.add_argument("--resume", action="store_true",
                           help="continue an interrupted run from its resume.state (same config; plan Step 11)")
    return parser


def main(argv: Optional[Sequence[str]] = None, *, regressor_factory: RegressorFactory = build_base_regressor,
         surrogate_factory: Optional[SurrogateFactory] = None) -> int:
    """CLI entry point (``python -m pfns4neurostim finetune_recruitment <generate|finetune|evaluate|figures|loss-scale>``).

    Args:
        argv: Arguments after the experiment name.
        regressor_factory: Seam for tests (see :func:`run_finetune`).
        surrogate_factory: Seam for tests (see :func:`run_evaluate`).

    Returns:
        Exit code.
    """
    args = _parser().parse_args(list(argv) if argv is not None else None)
    cfg = load_finetune_recruitment_config(args.config, args.set)
    if args.command == "generate":
        print(run_generate(cfg, overwrite=args.overwrite))
    elif args.command == "finetune":
        result = run_finetune(cfg, overwrite=args.overwrite, regressor_factory=regressor_factory, resume=args.resume)
        print(result.best_checkpoint)
        print(result.final_checkpoint)
    elif args.command == "evaluate":
        run_evaluate(cfg, overwrite=args.overwrite, surrogate_factory=surrogate_factory)
        print(cfg.evaluate_dir)
    elif args.command == "loss-scale":
        run_loss_scale(cfg, overwrite=args.overwrite, regressor_factory=regressor_factory)
        print(os.path.join(cfg.runs_root, LOSS_SCALE_DIR))
    else:
        print("\n".join(run_figures(cfg)))
    return 0
