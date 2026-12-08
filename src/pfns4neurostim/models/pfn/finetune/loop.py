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
"""
from __future__ import annotations

import csv
import dataclasses
import itertools
import math
import os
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
from tabpfn.finetuning.finetuned_regressor import _compute_regression_loss
from torch.nn.utils import clip_grad_norm_

from pfns4neurostim.data.recruitment_prior.generator import CurveTask
from pfns4neurostim.data.recruitment_prior.shards import read_shards
from pfns4neurostim.models.pfn.finetune.checkpoint import save_checkpoint
from pfns4neurostim.models.pfn.finetune.regularisers import L2SP
from pfns4neurostim.seeding import seed_for, set_seed

__all__ = ["FinetuneConfig", "FinetuneResult", "finetune", "validate_config", "prepare_batch", "batch_loss", "task_seed"]

#: The only target preprocessing allowed (no power transform of y), decided 2026-12-05.
Y_TRANSFORMS_OFF: tuple[Optional[str], ...] = (None,)
TRAIN_LOG_NAME = "train_log.csv"
VALIDATION_LOG_NAME = "validation_log.csv"
BEST_CHECKPOINT_NAME = "best.ckpt"
FINAL_CHECKPOINT_NAME = "final.ckpt"
TRAIN_LOG_COLUMNS = ("step", "tasks_seen", "loss", "penalty", "total", "grad_norm", "lr", "skipped_flat", "clipped_targets", "step_skipped")
VALIDATION_LOG_COLUMNS = ("step", "tasks_seen", "validation_loss", "n_tasks", "skipped_flat", "clipped_targets", "is_best")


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


def batch_loss(regressor: Any, batch: RegressorBatch) -> torch.Tensor:
    """Bar-distribution cross-entropy of one batch (TabPFN's ``_compute_regression_loss`` with only the CE term).

    Mirrors ``FinetunedTabPFNRegressor._forward_with_loss``: the estimator axis is folded into the batch axis.

    Args:
        regressor: ``TabPFNRegressor`` in batched fit mode.
        batch: Batch from :func:`prepare_batch`.

    Returns:
        Scalar loss (mean over estimators and query rows).
    """
    regressor.fit_from_preprocessed(batch.X_context, batch.y_context, batch.cat_indices, batch.configs)
    _, per_estimator_logits, _ = regressor.forward(batch.X_query)  # list of [Q, 1, L]
    logits_QBEL = torch.stack(per_estimator_logits, dim=2)         # [Q, 1, E, L]
    n_query, n_batch, n_est, n_logits = logits_QBEL.shape
    logits_BQL = logits_QBEL.permute(1, 2, 0, 3).reshape(n_batch * n_est, n_query, n_logits)  # [E, Q, L]
    targets_BQ = batch.y_query.repeat(n_batch * n_est, 1).to(logits_BQL.device)                # [E, Q]
    return _compute_regression_loss(
        logits_BQL=logits_BQL, targets_BQ=targets_BQ, bardist_loss_fn=batch.znorm_space_bardist, ce_loss_weight=1.0,
    )


# ----------------------------------------------------------------------------------------------------------------------
# setup helpers
# ----------------------------------------------------------------------------------------------------------------------
def validate_config(config: FinetuneConfig) -> None:
    """Fail fast on values that cannot run (also called by the Step 6 loader before any model is built).

    Args:
        config: Run settings.

    Raises:
        ValueError: A count below 1, or a learning rate that is not finite or is negative.
    """
    for name in ("tasks_per_step", "n_passes", "n_estimators_train", "n_estimators_validation",
                 "validation_interval_steps", "n_validation_tasks"):
        if getattr(config, name) < 1:
            raise ValueError(f"FinetuneConfig.{name} must be >= 1, got {getattr(config, name)}")
    if not math.isfinite(config.learning_rate) or config.learning_rate < 0:
        raise ValueError(f"FinetuneConfig.learning_rate must be finite and >= 0, got {config.learning_rate}")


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


def _validate(regressor: Any, model: torch.nn.Module, shard_dir: str, config: FinetuneConfig) -> tuple[float, int, int, int]:
    """Mean bar-distribution NLL over the fixed validation set (eval mode, no gradients).

    Returns:
        ``(mean_loss, n_tasks_used, n_skipped_flat, n_clipped_targets)``.

    Raises:
        RuntimeError: No usable validation task, or a non-finite loss (naming the task index).
    """
    model.eval()
    losses: list[float] = []
    skipped = clipped = 0
    tasks = itertools.islice(read_shards(shard_dir, "validation"), config.n_validation_tasks)
    with torch.no_grad():
        for task in tasks:
            if task.flat_context_flag:
                skipped += 1
                continue
            batch, n_clipped = prepare_batch(
                regressor, task, n_estimators=config.n_estimators_validation, seed=task_seed(config, "validation", task.index))
            loss = float(batch_loss(regressor, batch))
            if not math.isfinite(loss):
                raise RuntimeError(f"non-finite validation loss {loss} on validation task {task.index}")
            losses.append(loss)
            clipped += n_clipped
    model.train()
    if not losses:
        raise RuntimeError(f"no usable validation task under {shard_dir} (first {config.n_validation_tasks}, flat skipped: {skipped})")
    return float(np.mean(losses)), len(losses), skipped, clipped


# ----------------------------------------------------------------------------------------------------------------------
# the loop
# ----------------------------------------------------------------------------------------------------------------------
def finetune(regressor: Any, shard_dir: str, out_dir: str, config: FinetuneConfig) -> FinetuneResult:
    """Finetune ``regressor`` (a ``TabPFNRegressor``) over ``read_shards(shard_dir, 'train')``, validating on
    ``read_shards(shard_dir, 'validation')``; writes ``train_log.csv``, ``validation_log.csv`` and two checkpoints
    under ``out_dir``.

    Each optimizer step accumulates gradients over ``config.tasks_per_step`` non-flat tasks (mean of the per-task
    losses) plus the L2-SP penalty. The loss in ``train_log.csv`` is the pre-update loss. Validation runs at step 0
    (the pretrained weights), every ``validation_interval_steps`` steps and at the end; the lowest validation loss is
    kept as ``best.ckpt``. No real task is used anywhere.

    Args:
        regressor: ``TabPFNRegressor`` (modified in place; its models are initialised once).
        shard_dir: ``<root>/<generator_id>/`` holding the ``train`` and ``validation`` splits.
        out_dir: Output directory (created).
        config: Run settings.

    Returns:
        Paths, model versions (weight hashes) and counts.

    Raises:
        ValueError: Invalid config or regressor setup.
        RuntimeError: Non-finite loss or gradient norm (naming the step and task indices), or no trainable task.
    """
    validate_config(config)
    set_seed(config.seed)
    os.makedirs(out_dir, exist_ok=True)
    model = _prepare_regressor(regressor, config)
    device = regressor.devices_[0]
    params = [p for p in model.parameters() if p.requires_grad]
    penalty_fn = L2SP(model, config.l2sp_weight)
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    use_amp = device.type == "cuda"
    scaler = GradScaler() if use_amp else None
    generator_id = os.path.basename(os.path.normpath(shard_dir))

    train_path = os.path.join(out_dir, TRAIN_LOG_NAME)
    validation_path = os.path.join(out_dir, VALIDATION_LOG_NAME)
    best_path = os.path.join(out_dir, BEST_CHECKPOINT_NAME)
    final_path = os.path.join(out_dir, FINAL_CHECKPOINT_NAME)
    train_fh, train_writer = _open_log(train_path, TRAIN_LOG_COLUMNS)
    val_fh, val_writer = _open_log(validation_path, VALIDATION_LOG_COLUMNS)

    state: dict[str, Any] = {"best": math.inf, "best_version": "", "last_validated_step": -1}

    def metadata(step: int, tasks_seen: int, val_loss: float) -> dict[str, Any]:
        return {"config": dataclasses.asdict(config), "step": step, "tasks_seen": tasks_seen,
                "validation_loss": val_loss, "shard_dir": shard_dir, "generator_id": generator_id}

    def run_validation(step: int, tasks_seen: int) -> float:
        loss, n_used, n_skipped, n_clipped = _validate(regressor, model, shard_dir, config)
        is_best = loss < state["best"]
        if is_best:
            state["best"] = loss
            state["best_version"] = save_checkpoint(regressor, best_path, metadata(step, tasks_seen, loss))
        _write_row(val_fh, val_writer, (step, tasks_seen, loss, n_used, n_skipped, n_clipped, int(is_best)))
        state["last_validated_step"] = step
        return loss

    counts = {"seen": 0, "skipped": 0}
    step = n_clipped_total = logged_skipped = n_steps_skipped = 0
    try:
        model.train()
        last_val_loss = run_validation(0, 0)
        for group in _step_groups(shard_dir, config, counts):
            optimizer.zero_grad(set_to_none=True)
            task_losses: list[float] = []
            clipped = 0
            for task in group:
                batch, n_clipped = prepare_batch(
                    regressor, task, n_estimators=config.n_estimators_train, seed=task_seed(config, "train", task.index))
                clipped += n_clipped
                with autocast(enabled=use_amp), sdpa_kernel_context():
                    loss = batch_loss(regressor, batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"non-finite loss {float(loss)} at step {step + 1} on task {task.index} "
                        f"(step tasks: {[t.index for t in group]})")
                task_losses.append(float(loss.detach()))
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
                step + 1, tasks_seen, mean_loss, penalty_value, mean_loss + penalty_value, grad_norm,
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
        if step == 0:
            raise RuntimeError(f"no trainable task under {shard_dir} (every task of the train split is flagged flat)")
        if state["last_validated_step"] != step:
            last_val_loss = run_validation(step, counts["seen"])
        final_version = save_checkpoint(regressor, final_path, metadata(step, counts["seen"], last_val_loss))
    finally:
        train_fh.close()
        val_fh.close()

    return FinetuneResult(
        best_checkpoint=best_path, final_checkpoint=final_path, best_model_version=state["best_version"],
        final_model_version=final_version, train_log=train_path, validation_log=validation_path,
        n_steps=step, n_tasks_seen=counts["seen"], n_skipped_flat=counts["skipped"], n_clipped_targets=n_clipped_total,
        n_steps_skipped=n_steps_skipped,
    )
