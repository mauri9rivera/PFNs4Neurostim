"""Single-pass meta-training of TabPFN-2.5 over the recruitment-curve shards (finetuning plan Step 5).

Settings decided 2026-12-07: docs/recruitment_curve_finetuning/plan.md, Step 5, "Settled before the build".

Design notes.

* **One task = one TabPFN dataset.** A task's context rows are the train split and its query rows the test split of one
  ``DatasetCollectionWithPreprocessing`` item built by ``get_preprocessed_dataset_chunks(max_data_size=None)``. TabPFN's
  ``meta_dataset_collator`` asserts a batch size of 1 (it pads context rows with dummy data otherwise, and the model
  attends to every context row), so a 16-task step is **gradient accumulation**: the per-task bar-distribution losses are
  averaged, one optimizer step is taken. This is the same objective as a padded batch, without the padding.
* **Targets are standardised by TabPFN's own pipeline** (``DatasetCollectionWithPreprocessing.__getitem__`` z-scores y
  with the *context* mean and standard deviation and builds the matching bar distribution). The loop never z-scores. It
  only clips the standardised query targets to the bar-distribution support.
* **Target transform off.** ``REGRESSION_Y_PREPROCESS_TRANSFORMS = (None,)`` is forced on the regressor's inference
  config and checked before training; it holds for training and validation.
* **Pre-update loss logging.** A step's row is written after the forward/backward passes (so the loss is computed with
  the pre-step weights, and the gradient norm is known) and immediately before ``optimizer.step()``.
* **Streaming.** Training tasks are read from the shards one at a time and never held in memory together.
* **Objective (plan Step 9, user 2026-12-10).** Per task, ``(1 - crps_alpha) * CE + crps_alpha * crps_scale * CRPS``:
  the bar-distribution cross-entropy and TabPFN's bar-width-weighted CRPS of the same logits, both proper scoring rules.
  ``crps_scale`` (c) puts CRPS on the CE scale: the median ratio of the two terms' step-gradient norms at the
  pretrained weights (:func:`measure_loss_scale`), declared in the config before training, so ``crps_alpha`` trades the
  terms without changing the step size. ``crps_alpha = 0`` is the Step 7 objective exactly. Both terms are logged
  separately in the train and validation logs; the best checkpoint is chosen on the run's own objective.
* **Low-rank adaptation (plan Step 11).** :func:`finetune` takes an optional ``lora`` config: the pretrained weights are
  frozen and only the adapters of :mod:`~pfns4neurostim.models.pfn.finetune.lora` are trained, with L2-SP evaluated on
  the effective weights. ``lora=None`` is the full finetuning of Steps 5-9, step for step.
* **Resume.** The training state is written to ``resume.state`` after every interval validation, so an interrupted
  run continues where it stopped (:func:`finetune`, ``resume=True``) and ends with the same weights.
"""
from __future__ import annotations

import csv
import dataclasses
import itertools
import math
import os
import random
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import numpy as np
import torch
from tabpfn.finetuning._torch_compat import GradScaler, autocast, sdpa_kernel_context
from tabpfn.finetuning.data_util import (
    RegressorBatch,
    get_preprocessed_dataset_chunks,
    meta_dataset_collator,
)
from tabpfn.finetuning.finetuned_regressor import (
    _compute_regression_loss,
    _ranked_probability_score_loss_from_bar_logits,
)
from torch.nn.utils import clip_grad_norm_

from pfns4neurostim.data.recruitment_prior.generator import CurveTask
from pfns4neurostim.data.recruitment_prior.shards import read_shards
from pfns4neurostim.models.pfn.finetune.checkpoint import save_checkpoint, save_lora_checkpoint, weights_hash
from pfns4neurostim.models.pfn.finetune.lora import (
    LoRAConfig, LoRADeltaPenalty, adapter_state_dict, attach_lora, config_record, count_parameters, describe_targets,
    load_adapter_state_dict, validate_lora_config,
)
from pfns4neurostim.models.pfn.finetune.regularisers import L2SP
from pfns4neurostim.seeding import seed_for, set_seed

__all__ = ["FinetuneConfig", "FinetuneResult", "LossScale", "finetune", "validate_config", "prepare_batch", "batch_loss",
           "batch_loss_terms", "objective", "measure_loss_scale", "task_seed"]

#: The only target preprocessing allowed (no power transform of y), decided 2026-12-05.
Y_TRANSFORMS_OFF: tuple[Optional[str], ...] = (None,)
TRAIN_LOG_NAME = "train_log.csv"
VALIDATION_LOG_NAME = "validation_log.csv"
BEST_CHECKPOINT_NAME = "best.ckpt"
FINAL_CHECKPOINT_NAME = "final.ckpt"
#: Training state of an unfinished run (written after every interval validation, removed at the end).
RESUME_STATE_NAME = "resume.state"
TRAIN_LOG_COLUMNS = ("step", "tasks_seen", "loss", "ce", "crps", "penalty", "total", "grad_norm", "lr", "skipped_flat", "clipped_targets", "step_skipped")
VALIDATION_LOG_COLUMNS = ("step", "tasks_seen", "validation_loss", "validation_ce", "validation_crps", "n_tasks", "skipped_flat", "clipped_targets", "is_best")


@dataclass(frozen=True)
class FinetuneConfig:
    """Every value of a run; Step 6 fills it from the experiment YAML's ``finetune:`` block (no defaults in code
    beyond those decided 2026-12-07)."""

    learning_rate: float
    l2sp_weight: float = 0.003
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    tasks_per_step: int = 16
    n_passes: int = 1
    n_estimators_train: int = 2
    n_estimators_validation: int = 2
    validation_interval_steps: int = 500
    n_validation_tasks: int = 1000
    seed: int = 42
    device: str = "cuda"
    crps_alpha: float = 0.0
    crps_scale: float = 1.0
    loss_scale_steps: int = 16


@dataclass(frozen=True)
class LossScale:
    """Step-gradient norms of the two loss terms at the pretrained weights (:func:`measure_loss_scale`).

    Attributes:
        scale: ``median(ce_grad_norm / crps_grad_norm)`` over the steps: the ``crps_scale`` (c) to declare.
        ce_grad_norm: Norm of each step's CE gradient (mean over its tasks), shape [S].
        crps_grad_norm: Norm of each step's CRPS gradient, shape [S].
        ce: Mean CE of each step, shape [S].
        crps: Mean CRPS of each step, shape [S].
        task_indices: Training-task indices of each step.
    """

    scale: float
    ce_grad_norm: list[float]
    crps_grad_norm: list[float]
    ce: list[float]
    crps: list[float]
    task_indices: list[list[int]]


@dataclass(frozen=True)
class FinetuneResult:
    """Paths and counts of a finished run."""

    best_checkpoint: str
    final_checkpoint: str
    best_model_version: str
    final_model_version: str
    train_log: str
    validation_log: str
    n_steps: int
    n_tasks_seen: int
    n_skipped_flat: int
    n_clipped_targets: int
    n_steps_skipped: int


# ----------------------------------------------------------------------------------------------------------------------
# one task -> one batch -> one loss
# ----------------------------------------------------------------------------------------------------------------------
def task_seed(config: FinetuneConfig, split: str, index: int) -> int:
    """Deterministic preprocessing seed of one task (its ensemble configs and quantile-transform randomness)."""
    return seed_for("finetune", split, index, base_seed=config.seed)


def prepare_batch(
    regressor: Any, task: CurveTask, *, n_estimators: int, seed: int
) -> tuple[RegressorBatch, int]:
    """Build the TabPFN batch of one task and clip its standardised query targets to the bar-distribution support.

    Context rows are the train split, query rows the test split; y is standardised inside TabPFN's pipeline with the
    context mean and standard deviation, so it is **not** standardised here.

    Args:
        regressor: ``TabPFNRegressor`` whose models are already initialised (see :func:`finetune`).
        task: One synthetic task.
        n_estimators: Ensemble size of this batch.
        seed: Preprocessing seed (:func:`task_seed`).

    Returns:
        ``(batch, n_clipped)``: the collated batch (batch size 1, no padding) and how many query targets were clipped.
    """
    n_context = len(task.x_context)
    X = np.concatenate([task.x_context, task.x_query])[:, None]  # [n_context + n_query, 1]
    y = np.concatenate([task.y_context, task.y_query])           # [n_context + n_query]

    def split_fn(X_: np.ndarray, y_: np.ndarray, stratify: Any = None) -> tuple[np.ndarray, ...]:
        return X_[:n_context], X_[n_context:], y_[:n_context], y_[n_context:]

    regressor.n_estimators = n_estimators
    regressor.random_state = seed
    dataset = get_preprocessed_dataset_chunks(
        regressor, X, y, split_fn, None, "regressor", equal_split_size=False, seed=seed, shuffle=False,
    )
    batch = meta_dataset_collator([dataset[0]])
    borders = batch.znorm_space_bardist.borders  # [n_bars + 1]
    low, high = float(borders[0]), float(borders[-1])
    y_query = batch.y_query                      # [1, n_query] standardised
    n_clipped = int(((y_query < low) | (y_query > high)).sum())
    batch.y_query = y_query.clamp(min=low, max=high)
    return batch, n_clipped


def batch_loss_terms(regressor: Any, batch: RegressorBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """Bar-distribution cross-entropy and CRPS of one batch, from one forward pass.

    Mirrors ``FinetunedTabPFNRegressor._forward_with_loss``: the estimator axis is folded into the batch axis. CE is
    TabPFN's ``_compute_regression_loss`` with only the CE term; CRPS is TabPFN's own bar-width-weighted ranked
    probability score of the same logits (squared CDF error summed over the bars, in standardised-y units).

    Args:
        regressor: ``TabPFNRegressor`` in batched fit mode.
        batch: Batch from :func:`prepare_batch`.

    Returns:
        ``(ce, crps)``: two scalars, each the mean over estimators and query rows.
    """
    regressor.fit_from_preprocessed(batch.X_context, batch.y_context, batch.cat_indices, batch.configs)
    _, per_estimator_logits, _ = regressor.forward(batch.X_query)  # list of [Q, 1, L]
    logits_QBEL = torch.stack(per_estimator_logits, dim=2)         # [Q, 1, E, L]
    n_query, n_batch, n_est, n_logits = logits_QBEL.shape
    logits_BQL = logits_QBEL.permute(1, 2, 0, 3).reshape(n_batch * n_est, n_query, n_logits)  # [E, Q, L]
    targets_BQ = batch.y_query.repeat(n_batch * n_est, 1).to(logits_BQL.device)                # [E, Q]
    criterion = batch.znorm_space_bardist
    ce = _compute_regression_loss(logits_BQL=logits_BQL, targets_BQ=targets_BQ, bardist_loss_fn=criterion,
                                  ce_loss_weight=1.0)
    crps = _ranked_probability_score_loss_from_bar_logits(
        logits_BQL=logits_BQL.float(), targets_BQ=targets_BQ.float(), bardist_loss_fn=criterion, loss_type="crps")
    return ce, crps


def objective(ce: torch.Tensor, crps: torch.Tensor, config: FinetuneConfig) -> torch.Tensor:
    """The training objective ``(1 - crps_alpha) * ce + crps_alpha * crps_scale * crps`` (module docstring).

    A term whose weight is zero is left out (not multiplied by zero), so ``crps_alpha = 0`` is the CE-only objective
    exactly and a non-finite unused term cannot leak into it.

    Args:
        ce: Cross-entropy (scalar).
        crps: CRPS (scalar).
        config: Run settings (``crps_alpha``, ``crps_scale``).

    Returns:
        The scalar objective.
    """
    alpha = config.crps_alpha
    if alpha == 0.0:
        return ce
    if alpha == 1.0:
        return config.crps_scale * crps
    return (1.0 - alpha) * ce + alpha * config.crps_scale * crps


def batch_loss(regressor: Any, batch: RegressorBatch, config: Optional[FinetuneConfig] = None) -> torch.Tensor:
    """The objective of one batch (:func:`objective` of :func:`batch_loss_terms`; CE only when ``config`` is None).

    Args:
        regressor: ``TabPFNRegressor`` in batched fit mode.
        batch: Batch from :func:`prepare_batch`.
        config: Run settings carrying the objective's weights; None means ``crps_alpha = 0``.

    Returns:
        Scalar loss.
    """
    ce, crps = batch_loss_terms(regressor, batch)
    return ce if config is None else objective(ce, crps, config)


# ----------------------------------------------------------------------------------------------------------------------
# setup helpers
# ----------------------------------------------------------------------------------------------------------------------
def validate_config(config: FinetuneConfig) -> None:
    """Fail fast on values that cannot run (also called by the Step 6 loader before any model is built).

    Args:
        config: Run settings.

    Raises:
        ValueError: A count below 1, a learning rate that is not finite or is negative, ``crps_alpha`` outside
            [0, 1], or ``crps_scale`` not finite and positive.
    """
    for name in ("tasks_per_step", "n_passes", "n_estimators_train", "n_estimators_validation",
                 "validation_interval_steps", "n_validation_tasks"):
        if getattr(config, name) < 1:
            raise ValueError(f"FinetuneConfig.{name} must be >= 1, got {getattr(config, name)}")
    if not math.isfinite(config.learning_rate) or config.learning_rate < 0:
        raise ValueError(f"FinetuneConfig.learning_rate must be finite and >= 0, got {config.learning_rate}")
    if not 0.0 <= config.crps_alpha <= 1.0:
        raise ValueError(f"FinetuneConfig.crps_alpha must lie in [0, 1], got {config.crps_alpha}")
    if not (math.isfinite(config.crps_scale) and config.crps_scale > 0.0):
        raise ValueError(f"FinetuneConfig.crps_scale must be finite and > 0, got {config.crps_scale}")
    if config.loss_scale_steps < 1:
        raise ValueError(f"FinetuneConfig.loss_scale_steps must be >= 1, got {config.loss_scale_steps}")


def _prepare_regressor(regressor: Any, config: FinetuneConfig) -> torch.nn.Module:
    """Put the regressor in the state the loop needs and return its network.

    Forces ``REGRESSION_Y_PREPROCESS_TRANSFORMS = (None,)``, batched fit mode and ``ignore_pretraining_limits``,
    initialises the models exactly once (a second initialisation would reload the pretrained weights), and checks the
    result.

    Raises:
        ValueError: The regressor's device does not match ``config.device``, or the transform is not off.
    """
    user_config = regressor.inference_config
    if user_config is None or isinstance(user_config, dict):
        regressor.inference_config = {**(user_config or {}), "REGRESSION_Y_PREPROCESS_TRANSFORMS": Y_TRANSFORMS_OFF}
    else:
        regressor.inference_config = dataclasses.replace(user_config, REGRESSION_Y_PREPROCESS_TRANSFORMS=Y_TRANSFORMS_OFF)
    regressor.ignore_pretraining_limits = True
    regressor.fit_mode = "batched"
    regressor.differentiable_input = False
    if not hasattr(regressor, "models_"):
        regressor._initialize_model_variables()
    else:  # already initialised: re-resolve the config without reloading the models
        regressor.inference_config_ = dataclasses.replace(
            regressor.inference_config_, REGRESSION_Y_PREPROCESS_TRANSFORMS=Y_TRANSFORMS_OFF)
    transforms = tuple(regressor.inference_config_.REGRESSION_Y_PREPROCESS_TRANSFORMS)
    if transforms != Y_TRANSFORMS_OFF:
        raise ValueError(f"target transform must be off (REGRESSION_Y_PREPROCESS_TRANSFORMS={Y_TRANSFORMS_OFF}), got {transforms}")
    device = regressor.devices_[0]
    if torch.device(config.device).type != device.type:
        raise ValueError(f"FinetuneConfig.device={config.device!r} but the regressor lives on {device}")
    model = regressor.model_
    model.to(device)
    return model


def _open_log(path: str, columns: tuple[str, ...]) -> tuple[Any, Any]:
    """Open a CSV log with ``\\n`` line endings and write its header."""
    fh = open(path, "w", encoding="utf-8", newline="")
    writer = csv.writer(fh, lineterminator="\n")
    writer.writerow(columns)
    fh.flush()
    return fh, writer


def _write_row(fh: Any, writer: Any, values: tuple[Any, ...]) -> None:
    """Write one log row (floats as ``repr``) and flush."""
    writer.writerow([repr(float(v)) if isinstance(v, float) else v for v in values])
    fh.flush()


def _step_groups(shard_dir: str, config: FinetuneConfig, counts: dict[str, int]) -> Iterator[list[CurveTask]]:
    """Stream the training split and group trainable tasks into steps.

    Tasks flagged flat are skipped, not placed in a group. Each group holds ``tasks_per_step`` trainable tasks; the
    remainder at the end of a pass forms a smaller final group.

    Args:
        shard_dir: Shard directory.
        config: Run settings.
        counts: Updated in place as tasks are read: ``seen`` (flat ones included) and ``skipped`` (flat).

    Yields:
        One group of trainable tasks.
    """
    for _ in range(config.n_passes):
        group: list[CurveTask] = []
        for task in read_shards(shard_dir, "train"):
            counts["seen"] += 1
            if task.flat_context_flag:
                counts["skipped"] += 1
                continue
            group.append(task)
            if len(group) == config.tasks_per_step:
                yield group
                group = []
        if group:
            yield group


def _validate(regressor: Any, model: torch.nn.Module, shard_dir: str, config: FinetuneConfig
              ) -> tuple[float, float, float, int, int, int]:
    """Mean objective, CE and CRPS over the fixed validation set (eval mode, no gradients).

    Returns:
        ``(mean_objective, mean_ce, mean_crps, n_tasks_used, n_skipped_flat, n_clipped_targets)``.

    Raises:
        RuntimeError: No usable validation task, or a non-finite loss (naming the task index).
    """
    model.eval()
    losses: list[float] = []
    ces: list[float] = []
    crpss: list[float] = []
    skipped = clipped = 0
    tasks = itertools.islice(read_shards(shard_dir, "validation"), config.n_validation_tasks)
    with torch.no_grad():
        for task in tasks:
            if task.flat_context_flag:
                skipped += 1
                continue
            batch, n_clipped = prepare_batch(
                regressor, task, n_estimators=config.n_estimators_validation, seed=task_seed(config, "validation", task.index))
            ce, crps = batch_loss_terms(regressor, batch)
            loss = float(objective(ce, crps, config))
            if not (math.isfinite(loss) and math.isfinite(float(ce)) and math.isfinite(float(crps))):
                raise RuntimeError(f"non-finite validation loss {loss} (CE {float(ce)}, CRPS {float(crps)}) on "
                                   f"validation task {task.index}")
            losses.append(loss)
            ces.append(float(ce))
            crpss.append(float(crps))
            clipped += n_clipped
    model.train()
    if not losses:
        raise RuntimeError(f"no usable validation task under {shard_dir} (first {config.n_validation_tasks}, flat skipped: {skipped})")
    return float(np.mean(losses)), float(np.mean(ces)), float(np.mean(crpss)), len(losses), skipped, clipped


# ----------------------------------------------------------------------------------------------------------------------
# resume state
# ----------------------------------------------------------------------------------------------------------------------
def _rng_state() -> dict[str, Any]:
    """Every global random state the loop could touch (python, numpy, torch CPU and CUDA)."""
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(state: dict[str, Any]) -> None:
    """Restore :func:`_rng_state`."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _write_atomic(payload: dict[str, Any], path: str) -> None:
    """``torch.save`` under a temporary name, then rename (an interrupted write never leaves a truncated file)."""
    partial = path + ".partial"
    torch.save(payload, partial)
    os.replace(partial, path)


def _truncate_log(path: str, columns: tuple[str, ...], last_step: int) -> None:
    """Keep the header and the rows with ``step <= last_step`` of a CSV log (rows of a step the resume state predates).

    Raises:
        ValueError: The log's header is not ``columns``.
    """
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or tuple(rows[0]) != columns:
        raise ValueError(f"{path}: header {rows[0] if rows else None} is not {list(columns)}; cannot resume.")
    kept = [rows[0]] + [row for row in rows[1:] if int(row[0]) <= last_step]
    partial = path + ".partial"
    with open(partial, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(kept)
    os.replace(partial, path)


def _append_log(path: str) -> tuple[Any, Any]:
    """Open an existing CSV log for appending (``\\n`` line endings)."""
    fh = open(path, "a", encoding="utf-8", newline="")
    return fh, csv.writer(fh, lineterminator="\n")


# ----------------------------------------------------------------------------------------------------------------------
# the loop
# ----------------------------------------------------------------------------------------------------------------------
def finetune(regressor: Any, shard_dir: str, out_dir: str, config: FinetuneConfig, *,
             lora: Optional[LoRAConfig] = None, resume: bool = False) -> FinetuneResult:
    """Finetune ``regressor`` (a ``TabPFNRegressor``) over ``read_shards(shard_dir, 'train')``, validating on
    ``read_shards(shard_dir, 'validation')``; writes ``train_log.csv``, ``validation_log.csv`` and two checkpoints
    under ``out_dir``.

    Each optimizer step accumulates gradients over ``config.tasks_per_step`` non-flat tasks (mean of the per-task
    losses) plus the penalty toward the pretrained weights. The loss in ``train_log.csv`` is the pre-update loss.
    Validation runs at step 0 (the pretrained weights), every ``validation_interval_steps`` steps and at the end; the
    lowest validation loss is kept as ``best.ckpt``. No real task is used anywhere.

    **Methods (plan Step 11).** ``lora=None`` is full finetuning with :class:`L2SP` (unchanged since Step 5). With a
    :class:`~pfns4neurostim.models.pfn.finetune.lora.LoRAConfig`, every pretrained weight is frozen, adapters are
    attached (B = 0, so step 0 is the pretrained model), only the adapters are optimised, the penalty is
    :class:`~pfns4neurostim.models.pfn.finetune.lora.LoRADeltaPenalty` with the same ``l2sp_weight`` (L2-SP on the
    effective weights), and checkpoints are written by
    :func:`~pfns4neurostim.models.pfn.finetune.checkpoint.save_lora_checkpoint` (merged weights + adapters).

    **Resume.** After every interval validation the full training state is written to ``resume.state`` (model weights,
    or only the adapters under LoRA; optimizer and gradient-scaler state; step, counts, best-so-far; python, numpy,
    torch and CUDA random states). ``resume=True`` reloads it into a fresh base regressor, truncates both logs to the
    saved step, replays the deterministic task stream up to that step without computing, and continues: the result
    equals an uninterrupted run. The file is removed when the run finishes.

    Args:
        regressor: ``TabPFNRegressor`` with the pretrained weights (modified in place; its models are initialised once).
        shard_dir: ``<root>/<generator_id>/`` holding the ``train`` and ``validation`` splits.
        out_dir: Output directory (created).
        config: Run settings.
        lora: Low-rank adaptation settings, or ``None`` for full finetuning.
        resume: Continue from ``<out_dir>/resume.state`` instead of starting at step 0.

    Returns:
        Paths, model versions (weight hashes) and counts.

    Raises:
        ValueError: Invalid config or regressor setup, or (resume) a saved state written under other settings, another
            generator or another base model.
        FileNotFoundError: ``resume`` without a ``resume.state`` in ``out_dir``.
        RuntimeError: Non-finite loss or gradient norm (naming the step and task indices), or no trainable task.
    """
    validate_config(config)
    if lora is not None:
        validate_lora_config(lora)
    set_seed(config.seed)
    os.makedirs(out_dir, exist_ok=True)
    model = _prepare_regressor(regressor, config)
    device = regressor.devices_[0]
    base_version = weights_hash(model)
    if lora is not None:
        targets = attach_lora(model, lora)
        n_trainable, n_total = count_parameters(model)
        print(describe_targets(targets, lora), flush=True)
        print(f"[lora] trainable parameters {n_trainable:,} of {n_total:,} ({100.0 * n_trainable / n_total:.2f} %)",
              flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    penalty_fn = L2SP(model, config.l2sp_weight) if lora is None else LoRADeltaPenalty(model, config.l2sp_weight)
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    use_amp = device.type == "cuda"
    scaler = GradScaler() if use_amp else None
    generator_id = os.path.basename(os.path.normpath(shard_dir))
    identity = {"config": dataclasses.asdict(config), "lora": None if lora is None else config_record(lora),
                "generator_id": generator_id, "base_model_version": base_version}

    train_path = os.path.join(out_dir, TRAIN_LOG_NAME)
    validation_path = os.path.join(out_dir, VALIDATION_LOG_NAME)
    best_path = os.path.join(out_dir, BEST_CHECKPOINT_NAME)
    final_path = os.path.join(out_dir, FINAL_CHECKPOINT_NAME)
    resume_path = os.path.join(out_dir, RESUME_STATE_NAME)

    state: dict[str, Any] = {"best": math.inf, "best_version": "", "last_validated_step": -1}
    counts = {"seen": 0, "skipped": 0}
    step = n_clipped_total = logged_skipped = n_steps_skipped = 0
    last_val_loss = math.nan
    saved: Optional[dict[str, Any]] = None
    if resume:
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"no {RESUME_STATE_NAME} under {out_dir}: nothing to resume (start a fresh run).")
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            differing = sorted(k for k in identity if saved["identity"].get(k) != identity[k])
            raise ValueError(f"{resume_path} was written under other settings ({differing} differ); cannot resume.")
        if lora is None:
            model.load_state_dict(saved["model"])
        else:
            load_adapter_state_dict(model, saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(saved["scaler"])
        state.update(saved["best_state"])
        step, n_clipped_total, n_steps_skipped = saved["step"], saved["n_clipped_total"], saved["n_steps_skipped"]
        last_val_loss = saved["last_val_loss"]
        _truncate_log(train_path, TRAIN_LOG_COLUMNS, step)
        _truncate_log(validation_path, VALIDATION_LOG_COLUMNS, step)
        train_fh, train_writer = _append_log(train_path)
        val_fh, val_writer = _append_log(validation_path)
        print(f"[finetune] resuming {out_dir} at step {step}", flush=True)
    else:
        train_fh, train_writer = _open_log(train_path, TRAIN_LOG_COLUMNS)
        val_fh, val_writer = _open_log(validation_path, VALIDATION_LOG_COLUMNS)

    def metadata(step: int, tasks_seen: int, val_loss: float) -> dict[str, Any]:
        record = {"config": dataclasses.asdict(config), "step": step, "tasks_seen": tasks_seen,
                  "validation_loss": val_loss, "shard_dir": shard_dir, "generator_id": generator_id}
        if lora is not None:
            record.update(finetune_method="lora", lora=config_record(lora), base_model_version=base_version)
        return record

    def save(path: str, step: int, tasks_seen: int, val_loss: float) -> str:
        if lora is None:
            return save_checkpoint(regressor, path, metadata(step, tasks_seen, val_loss))
        return save_lora_checkpoint(regressor, path, metadata(step, tasks_seen, val_loss), lora, base_version)

    def run_validation(step: int, tasks_seen: int) -> float:
        loss, ce, crps, n_used, n_skipped, n_clipped = _validate(regressor, model, shard_dir, config)
        is_best = loss < state["best"]
        if is_best:
            state["best"] = loss
            state["best_version"] = save(best_path, step, tasks_seen, loss)
        _write_row(val_fh, val_writer, (step, tasks_seen, loss, ce, crps, n_used, n_skipped, n_clipped, int(is_best)))
        state["last_validated_step"] = step
        return loss

    def write_resume_state() -> None:
        model_state = model.state_dict() if lora is None else adapter_state_dict(model)
        _write_atomic({
            "identity": identity, "step": step, "counts": dict(counts), "n_clipped_total": n_clipped_total,
            "n_steps_skipped": n_steps_skipped, "last_val_loss": last_val_loss, "best_state": dict(state),
            "model": model_state, "optimizer": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(), "rng": _rng_state()}, resume_path)

    groups = _step_groups(shard_dir, config, counts)
    try:
        model.train()
        if saved is None:
            last_val_loss = run_validation(0, 0)
        else:
            for k in range(step):  # replay the task stream (deterministic order) up to the saved step, no compute
                if next(groups, None) is None:
                    raise RuntimeError(f"{resume_path}: the train split ends after {k} steps, the state is at {step}.")
            if counts != saved["counts"]:
                raise RuntimeError(f"{resume_path}: replayed task counts {counts} differ from the saved {saved['counts']}.")
            logged_skipped = counts["skipped"]
            _set_rng_state(saved["rng"])
        for group in groups:
            optimizer.zero_grad(set_to_none=True)
            task_losses: list[float] = []
            task_ces: list[float] = []
            task_crpss: list[float] = []
            clipped = 0
            for task in group:
                batch, n_clipped = prepare_batch(
                    regressor, task, n_estimators=config.n_estimators_train, seed=task_seed(config, "train", task.index))
                clipped += n_clipped
                with autocast(enabled=use_amp), sdpa_kernel_context():
                    ce, crps = batch_loss_terms(regressor, batch)
                    loss = objective(ce, crps, config)
                if not (torch.isfinite(loss) and torch.isfinite(ce) and torch.isfinite(crps)):
                    raise RuntimeError(
                        f"non-finite loss {float(loss)} (CE {float(ce)}, CRPS {float(crps)}) at step {step + 1} on "
                        f"task {task.index} (step tasks: {[t.index for t in group]})")
                task_losses.append(float(loss.detach()))
                task_ces.append(float(ce.detach()))
                task_crpss.append(float(crps.detach()))
                scaled = loss / len(group)  # mean of the per-task losses
                with sdpa_kernel_context():
                    (scaler.scale(scaled) if scaler is not None else scaled).backward()
            penalty = penalty_fn(model)
            (scaler.scale(penalty) if scaler is not None else penalty).backward()
            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = float(clip_grad_norm_(params, config.grad_clip_norm))
            if not math.isfinite(grad_norm) and scaler is None:
                raise RuntimeError(f"non-finite gradient norm at step {step + 1} (step tasks: {[t.index for t in group]})")
            # Under AMP an inf/NaN gradient makes the scaler skip the update; such a step is logged as skipped
            # (step_skipped = 1), so the pre-update loss curve only counts steps that changed the weights.
            step_skipped = not math.isfinite(grad_norm)
            mean_loss = float(np.mean(task_losses))
            penalty_value = float(penalty.detach())
            skipped = counts["skipped"] - logged_skipped
            logged_skipped = counts["skipped"]
            tasks_seen = counts["seen"]
            n_clipped_total += clipped
            _write_row(train_fh, train_writer, (
                step + 1, tasks_seen, mean_loss, float(np.mean(task_ces)), float(np.mean(task_crpss)), penalty_value, mean_loss + penalty_value, grad_norm,
                float(optimizer.param_groups[0]["lr"]), skipped, clipped, int(step_skipped)))
            n_steps_skipped += int(step_skipped)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            step += 1
            if step % config.validation_interval_steps == 0:
                last_val_loss = run_validation(step, tasks_seen)
                write_resume_state()
        if step == 0:
            raise RuntimeError(f"no trainable task under {shard_dir} (every task of the train split is flagged flat)")
        if state["last_validated_step"] != step:
            last_val_loss = run_validation(step, counts["seen"])
        final_version = save(final_path, step, counts["seen"], last_val_loss)
    finally:
        train_fh.close()
        val_fh.close()
    if os.path.exists(resume_path):
        os.remove(resume_path)  # the run is complete: final.ckpt is its record

    return FinetuneResult(
        best_checkpoint=best_path, final_checkpoint=final_path, best_model_version=state["best_version"],
        final_model_version=final_version, train_log=train_path, validation_log=validation_path,
        n_steps=step, n_tasks_seen=counts["seen"], n_skipped_flat=counts["skipped"], n_clipped_targets=n_clipped_total,
        n_steps_skipped=n_steps_skipped,
    )

# ----------------------------------------------------------------------------------------------------------------------
# loss scale (plan Step 9)
# ----------------------------------------------------------------------------------------------------------------------
def _grad_norm(grads: list[torch.Tensor]) -> float:
    """Euclidean norm of a list of gradient tensors, as a float."""
    return float(torch.sqrt(sum(g.double().square().sum() for g in grads)))


def measure_loss_scale(regressor: Any, shard_dir: str, config: FinetuneConfig) -> LossScale:
    """Measure ``crps_scale`` (c): the median ratio of the CE and CRPS step-gradient norms at the pretrained weights.

    Reads the first ``loss_scale_steps`` training steps exactly as :func:`finetune` would group them (same tasks, same
    preprocessing seeds, flat tasks skipped). Each step's gradient of each term is the mean over its tasks, as the loop
    accumulates it; the L2-SP penalty is zero at the pretrained weights and is left out. Full precision (no autocast),
    no optimizer step: the weights are not changed.

    Args:
        regressor: ``TabPFNRegressor`` with the pretrained weights (its models are initialised once).
        shard_dir: ``<root>/<generator_id>/`` holding the ``train`` split.
        config: Run settings (``loss_scale_steps``, ``tasks_per_step``, ``n_estimators_train``, ``seed``, ``device``).

    Returns:
        The scale and the per-step norms and losses.

    Raises:
        ValueError: Invalid config or regressor setup.
        RuntimeError: Fewer trainable steps than ``loss_scale_steps``, or a non-finite or zero gradient norm.
    """
    validate_config(config)
    set_seed(config.seed)
    model = _prepare_regressor(regressor, config)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    counts = {"seen": 0, "skipped": 0}
    ce_norms: list[float] = []
    crps_norms: list[float] = []
    ces: list[float] = []
    crpss: list[float] = []
    indices: list[list[int]] = []
    for group in _step_groups(shard_dir, config, counts):
        if len(indices) == config.loss_scale_steps:
            break
        g_ce = [torch.zeros_like(p) for p in params]
        g_crps = [torch.zeros_like(p) for p in params]
        step_ce: list[float] = []
        step_crps: list[float] = []
        for task in group:
            batch, _ = prepare_batch(regressor, task, n_estimators=config.n_estimators_train,
                                     seed=task_seed(config, "train", task.index))
            with sdpa_kernel_context():
                ce, crps = batch_loss_terms(regressor, batch)
                d_ce = torch.autograd.grad(ce / len(group), params, retain_graph=True, allow_unused=True)
                d_crps = torch.autograd.grad(crps / len(group), params, allow_unused=True)
            for acc_ce, acc_crps, a, b in zip(g_ce, g_crps, d_ce, d_crps):
                if a is not None:
                    acc_ce += a
                if b is not None:
                    acc_crps += b
            step_ce.append(float(ce.detach()))
            step_crps.append(float(crps.detach()))
        n_ce, n_crps = _grad_norm(g_ce), _grad_norm(g_crps)
        if not (math.isfinite(n_ce) and math.isfinite(n_crps) and n_crps > 0.0):
            raise RuntimeError(f"loss scale step {len(indices) + 1}: gradient norms CE {n_ce}, CRPS {n_crps} "
                               f"(tasks {[t.index for t in group]})")
        ce_norms.append(n_ce)
        crps_norms.append(n_crps)
        ces.append(float(np.mean(step_ce)))
        crpss.append(float(np.mean(step_crps)))
        indices.append([t.index for t in group])
    if len(indices) < config.loss_scale_steps:
        raise RuntimeError(f"only {len(indices)} trainable step(s) under {shard_dir}, "
                           f"loss_scale_steps is {config.loss_scale_steps}")
    ratio = np.asarray(ce_norms) / np.asarray(crps_norms)                                      # [S]
    return LossScale(scale=float(np.median(ratio)), ce_grad_norm=ce_norms, crps_grad_norm=crps_norms, ce=ces,
                     crps=crpss, task_indices=indices)
