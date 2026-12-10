"""Meta-training loop of the recruitment-curve finetuning (plan Step 5, ``models/pfn/finetune/loop.py``).

Regressor: the shared ``tiny_regressor`` of ``conftest.py`` (random tiny TabPFN, CPU).
"""
from __future__ import annotations

import copy
import csv
import math
import os
from typing import Any, Mapping

import numpy as np
import pytest
import torch
import yaml

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import dataclasses  # noqa: E402

from pfns4neurostim.data.recruitment_prior import shards  # noqa: E402
from pfns4neurostim.data.recruitment_prior.generator import CurveTask  # noqa: E402
from pfns4neurostim.data.recruitment_prior.shards import read_shards, write_shards  # noqa: E402
from pfns4neurostim.models.pfn.finetune import loop  # noqa: E402
from pfns4neurostim.models.pfn.finetune.loop import FinetuneConfig, finetune  # noqa: E402

_CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "configs", "generator", "recruitment_prior_mvp.yaml")
N_TRAIN = 20
N_VALIDATION = 3


def _base_config(**kw: Any) -> FinetuneConfig:
    values: dict[str, Any] = dict(learning_rate=1.0e-4, tasks_per_step=5, validation_interval_steps=2,
                                  n_validation_tasks=N_VALIDATION, device="cpu")
    values.update(kw)
    return FinetuneConfig(**values)


def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture
def regressor(tiny_regressor: Any) -> Any:
    """The shared tiny regressor (2 estimators, initialised, ``conftest.py``)."""
    return tiny_regressor


@pytest.fixture(scope="module")
def shard_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Tiny shards from the declared generator config."""
    with open(_CFG_PATH, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    root = str(tmp_path_factory.mktemp("recruitment_shards"))
    directory = write_shards(cfg, root, "train", N_TRAIN, 10)
    write_shards(cfg, root, "validation", N_VALIDATION, N_VALIDATION)
    return directory


def _trainable(shard_dir: str) -> list[CurveTask]:
    return [t for t in read_shards(shard_dir, "train") if not t.flat_context_flag]


# ----------------------------------------------------------------------------------------------------------------------
def test_target_transform_is_off(regressor: Any, shard_dir: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    # undo the fixture's own setting: the loop itself must force the transform off
    regressor.inference_config = {}
    regressor.inference_config_ = dataclasses.replace(
        regressor.inference_config_, REGRESSION_Y_PREPROCESS_TRANSFORMS=(None, "safepower"))
    seen: list[Any] = []
    real = loop.batch_loss_terms

    def spy(reg: Any, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        seen.extend(cfg.target_transform for per_estimator in batch.configs for cfg in per_estimator)
        return real(reg, batch)

    monkeypatch.setattr(loop, "batch_loss_terms", spy)
    finetune(regressor, shard_dir, str(tmp_path), _base_config(tasks_per_step=10))
    assert tuple(regressor.inference_config_.REGRESSION_Y_PREPROCESS_TRANSFORMS) == (None,)
    assert regressor.inference_config["REGRESSION_Y_PREPROCESS_TRANSFORMS"] == (None,)
    assert seen and all(t is None for t in seen)
    assert len(seen) == 2 * (len(_trainable(shard_dir)) + 2 * N_VALIDATION)  # 2 estimators per task; training + 2 validations


def test_loss_decreases_over_passes(regressor: Any, shard_dir: str, tmp_path: Any) -> None:
    result = finetune(regressor, shard_dir, str(tmp_path), _base_config(n_passes=6, learning_rate=2.0e-3))
    rows = _read_csv(result.train_log)
    n_trainable = len(_trainable(shard_dir))
    steps_per_pass = math.ceil(n_trainable / 5)
    assert result.n_steps == len(rows) == 6 * steps_per_pass
    assert result.n_tasks_seen == 6 * N_TRAIN
    losses = [float(r["loss"]) for r in rows]
    first, last = np.mean(losses[:steps_per_pass]), np.mean(losses[-steps_per_pass:])
    assert np.isfinite(losses).all() and last < 0.95 * first, (first, last)


def _expected_step_losses(regressor: Any, shard_dir: str, config: FinetuneConfig, n_steps: int) -> list[float]:
    """Recompute the first ``n_steps`` step losses with the (unchanged) initial weights, independently of the loop."""
    model = loop._prepare_regressor(regressor, config)
    model.train()
    tasks = _trainable(shard_dir)
    out = []
    with torch.no_grad():
        for s in range(n_steps):
            group = tasks[s * config.tasks_per_step:(s + 1) * config.tasks_per_step]
            losses = []
            for t in group:
                batch, _ = loop.prepare_batch(regressor, t, n_estimators=config.n_estimators_train,
                                              seed=loop.task_seed(config, "train", t.index))
                losses.append(float(loop.batch_loss(regressor, batch, config)))
            out.append(float(np.mean(losses)))
    return out


def test_logged_loss_is_pre_update_loss(regressor: Any, shard_dir: str, tmp_path: Any) -> None:
    reference = copy.deepcopy(regressor)  # same initial weights, never trained
    config = _base_config(learning_rate=1.0e-4)
    expected = _expected_step_losses(reference, shard_dir, config, 1)
    result = finetune(regressor, shard_dir, str(tmp_path), config)
    rows = _read_csv(result.train_log)
    assert float(rows[0]["loss"]) == pytest.approx(expected[0], rel=1e-5)
    # the penalty is zero before the first update and positive after it; total = loss + penalty
    assert float(rows[0]["penalty"]) == 0.0 and float(rows[1]["penalty"]) > 0.0
    assert float(rows[1]["total"]) == pytest.approx(float(rows[1]["loss"]) + float(rows[1]["penalty"]), rel=1e-6)


def test_logged_loss_matches_every_step_when_weights_do_not_move(regressor: Any, shard_dir: str, tmp_path: Any) -> None:
    reference = copy.deepcopy(regressor)
    config = _base_config(learning_rate=0.0)
    n_steps = math.ceil(len(_trainable(shard_dir)) / config.tasks_per_step)
    expected = _expected_step_losses(reference, shard_dir, config, n_steps)
    rows = _read_csv(finetune(regressor, shard_dir, str(tmp_path), config).train_log)
    np.testing.assert_allclose([float(r["loss"]) for r in rows], expected, rtol=1e-5)
    assert all(float(r["penalty"]) == 0.0 for r in rows)


# ----------------------------------------------------------------------------------------------------------------------
# flat guard and clipping, on hand-built tasks
# ----------------------------------------------------------------------------------------------------------------------
FLAT_INDICES = (2, 5)
CLIP_INDEX = 3
N_FAKE = 8


def _fake_task(cfg: Mapping[str, Any], rng: np.random.Generator, index: int = 0, split: str = "train") -> CurveTask:
    n_ctx, n_query = 8, 5
    x_context = np.linspace(0.0, 1.0, n_ctx)
    y_context = 1.0 + 0.5 * x_context + 0.01 * rng.standard_normal(n_ctx)
    x_query = rng.uniform(0.1, 0.9, size=n_query)
    y_query = 1.0 + 0.5 * x_query + 0.01 * rng.standard_normal(n_query)
    flat = index in FLAT_INDICES
    if flat:  # a flagged-flat task whose context really is flat: never z-scored, never trained on
        y_context = np.full(n_ctx, 1.0)
    if index == CLIP_INDEX and split == "train":  # standardised targets far outside the bar-distribution support
        y_query[0], y_query[1] = 1.0e6, -1.0e6
    return CurveTask(index=index, split=split, x_context=x_context, y_context=y_context, x_query=x_query,
                     y_query=y_query, mean_grid=np.linspace(1.0, 1.5, 4), threshold=0.1, s50=0.5,
                     flat_context_flag=flat, knobs={"family": "fake"})


@pytest.fixture
def fake_shard_dir(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(shards, "sample_curve_task", _fake_task)
    monkeypatch.setattr(shards, "generator_id", lambda cfg: "fake")
    monkeypatch.setattr(shards, "task_rng", lambda cfg, split, i: np.random.default_rng([3, i, 0 if split == "train" else 1]))
    monkeypatch.setattr(shards, "_code_version", lambda: None)
    root = str(tmp_path / "shards")
    directory = write_shards({"seed": 1, "validation_seed": 2}, root, "train", N_FAKE, 4)
    write_shards({"seed": 1, "validation_seed": 2}, root, "validation", N_VALIDATION, N_VALIDATION)
    return directory


def test_flat_tasks_skipped_and_clipping_counted(regressor: Any, fake_shard_dir: str, tmp_path: Any) -> None:
    config = _base_config(tasks_per_step=3, validation_interval_steps=100)
    result = finetune(regressor, fake_shard_dir, str(tmp_path / "out"), config)
    rows = _read_csv(result.train_log)
    n_trainable = N_FAKE - len(FLAT_INDICES)
    assert result.n_tasks_seen == N_FAKE and result.n_steps == len(rows) == math.ceil(n_trainable / 3)
    assert result.n_skipped_flat == len(FLAT_INDICES) == sum(int(r["skipped_flat"]) for r in rows)
    assert result.n_clipped_targets == 2 == sum(int(r["clipped_targets"]) for r in rows)
    assert [int(r["tasks_seen"]) for r in rows][-1] == N_FAKE
    # the clipped task sits in step 1 (trainable tasks 0, 1, 3) and was finite after clipping
    assert int(rows[0]["clipped_targets"]) == 2 and int(rows[1]["clipped_targets"]) == 0
    assert np.isfinite([float(r["loss"]) for r in rows]).all()


def test_nonfinite_loss_fails_fast_with_task_indices(regressor: Any, fake_shard_dir: str, tmp_path: Any,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    real = loop.batch_loss_terms
    calls = {"n": 0}

    def poisoned(reg: Any, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        ce, crps = real(reg, batch)
        calls["n"] += 1
        # step-0 validation makes N_VALIDATION - 1 calls (validation task 2 is flagged flat); then the 2nd training task is poisoned
        return (ce * float("nan"), crps) if calls["n"] == (N_VALIDATION - 1) + 2 else (ce, crps)

    monkeypatch.setattr(loop, "batch_loss_terms", poisoned)
    with pytest.raises(RuntimeError, match=r"step 1 on task 1 \(step tasks: \[0, 1, 3\]\)"):
        finetune(regressor, fake_shard_dir, str(tmp_path / "out"), _base_config(tasks_per_step=3))


# ----------------------------------------------------------------------------------------------------------------------
def test_checkpoints_and_logs_written(regressor: Any, shard_dir: str, tmp_path: Any) -> None:
    config = _base_config(n_passes=2, validation_interval_steps=3)
    result = finetune(regressor, shard_dir, str(tmp_path), config)
    assert result.best_checkpoint == str(tmp_path / "best.ckpt") and os.path.getsize(result.best_checkpoint) > 0
    assert result.final_checkpoint == str(tmp_path / "final.ckpt") and os.path.getsize(result.final_checkpoint) > 0
    assert result.best_model_version and result.final_model_version
    train, val = _read_csv(result.train_log), _read_csv(result.validation_log)
    assert list(train[0]) == ["step", "tasks_seen", "loss", "ce", "crps", "penalty", "total", "grad_norm", "lr", "skipped_flat", "clipped_targets", "step_skipped"]
    assert [int(r["step"]) for r in train] == list(range(1, result.n_steps + 1))
    assert result.n_steps_skipped == 0 and all(r["step_skipped"] == "0" for r in train)
    assert all(float(r["lr"]) == config.learning_rate and float(r["grad_norm"]) > 0 for r in train)
    steps = [int(r["step"]) for r in val]
    assert steps[0] == 0 and steps[-1] == result.n_steps
    assert steps == sorted(set(steps)) and set(range(3, result.n_steps, 3)) <= set(steps)
    losses = [float(r["validation_loss"]) for r in val]
    assert np.isfinite(losses).all() and all(int(r["n_tasks"]) == N_VALIDATION for r in val)
    flagged = [int(r["is_best"]) for r in val]
    assert flagged[0] == 1 and flagged[int(np.argmin(losses))] == 1  # step 0 (pretrained) counts; the minimum is best
    for k, flag in enumerate(flagged):
        assert flag == int(losses[k] < min(losses[:k], default=math.inf))


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (AMP + GradScaler path)")
def test_amp_step_with_inf_gradient_is_logged_as_skipped(tiny_tabpfn_checkpoint: str, shard_dir: str, tmp_path: Any
                                                         ) -> None:
    """Under AMP the GradScaler silently skips an update with an inf gradient; the log must say so."""
    from tabpfn import TabPFNRegressor  # noqa: PLC0415

    reg = TabPFNRegressor(model_path=tiny_tabpfn_checkpoint, device="cuda", n_estimators=2, random_state=42,
                          fit_mode="batched", differentiable_input=False, ignore_pretraining_limits=True,
                          inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": (None,)})
    reg._initialize_model_variables()
    first = next(p for p in reg.models_[0].parameters() if p.requires_grad)
    calls = {"n": 0}

    def poison_first_backward(grad: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        return grad * float("inf") if calls["n"] == 1 else grad

    first.register_hook(poison_first_backward)
    before = first.detach().cpu().clone()
    result = finetune(reg, shard_dir, str(tmp_path), _base_config(device="cuda", tasks_per_step=N_TRAIN))
    rows = _read_csv(result.train_log)
    assert rows[0]["step_skipped"] == "1" and not math.isfinite(float(rows[0]["grad_norm"]))
    assert result.n_steps_skipped == 1
    assert torch.equal(before, first.detach().cpu())  # the poisoned step (the only one) did not move the weights


# ----------------------------------------------------------------------------------------------------------------------
# CRPS objective and loss scale (plan Step 9)
def test_objective_weights_the_two_terms() -> None:
    ce, crps = torch.tensor(2.0), torch.tensor(0.5)
    assert float(loop.objective(ce, crps, _base_config())) == 2.0
    assert float(loop.objective(ce, crps, _base_config(crps_alpha=1.0, crps_scale=4.0))) == 2.0
    assert float(loop.objective(ce, crps, _base_config(crps_alpha=0.5, crps_scale=4.0))) == pytest.approx(0.5 * 2.0 + 0.5 * 2.0)
    # a zero-weight term is left out, so a non-finite unused term cannot leak in
    assert float(loop.objective(ce, torch.tensor(float("nan")), _base_config())) == 2.0


@pytest.mark.parametrize("kw", [dict(crps_alpha=-0.1), dict(crps_alpha=1.5), dict(crps_scale=0.0),
                                dict(crps_scale=float("inf")), dict(loss_scale_steps=0)])
def test_bad_objective_settings_raise(kw: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        loop.validate_config(_base_config(**kw))


def test_logs_carry_both_terms_and_alpha_zero_logs_ce_as_the_loss(regressor: Any, shard_dir: str, tmp_path: Any) -> None:
    result = finetune(regressor, shard_dir, str(tmp_path), _base_config())
    train, val = _read_csv(result.train_log), _read_csv(result.validation_log)
    assert all(float(r["loss"]) == float(r["ce"]) and float(r["crps"]) > 0.0 for r in train)
    assert all(float(r["validation_loss"]) == float(r["validation_ce"]) and float(r["validation_crps"]) > 0.0 for r in val)


def test_crps_only_objective_trains_on_crps(regressor: Any, shard_dir: str, tmp_path: Any) -> None:
    config = _base_config(crps_alpha=1.0, crps_scale=3.0, n_passes=4, learning_rate=2.0e-3)
    result = finetune(regressor, shard_dir, str(tmp_path), config)
    train, val = _read_csv(result.train_log), _read_csv(result.validation_log)
    assert all(float(r["loss"]) == pytest.approx(3.0 * float(r["crps"])) for r in train)
    assert all(float(r["validation_loss"]) == pytest.approx(3.0 * float(r["validation_crps"])) for r in val)
    crps = [float(r["crps"]) for r in train]
    n = len(crps) // 4
    assert np.mean(crps[-n:]) < np.mean(crps[:n])


def test_loss_scale_is_the_median_gradient_norm_ratio_and_leaves_the_weights(regressor: Any, shard_dir: str) -> None:
    config = _base_config(loss_scale_steps=2)
    before = [p.detach().clone() for p in loop._prepare_regressor(regressor, config).parameters()]
    got = loop.measure_loss_scale(regressor, shard_dir, config)
    after = list(regressor.model_.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert len(got.ce_grad_norm) == len(got.crps_grad_norm) == 2 and all(n > 0 for n in got.crps_grad_norm)
    ratio = np.asarray(got.ce_grad_norm) / np.asarray(got.crps_grad_norm)
    assert got.scale == pytest.approx(float(np.median(ratio)))
    tasks = _trainable(shard_dir)
    assert got.task_indices == [[t.index for t in tasks[:5]], [t.index for t in tasks[5:10]]]
    # the norm of the step gradient of CE, recomputed independently on the first step
    model = regressor.model_
    params = [p for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)
    for t in tasks[:5]:
        batch, _ = loop.prepare_batch(regressor, t, n_estimators=config.n_estimators_train,
                                      seed=loop.task_seed(config, "train", t.index))
        ce, _ = loop.batch_loss_terms(regressor, batch)
        (ce / 5).backward()
    norm = float(torch.sqrt(sum(p.grad.double().square().sum() for p in params if p.grad is not None)))
    assert got.ce_grad_norm[0] == pytest.approx(norm, rel=1e-5)


def test_loss_scale_needs_enough_steps(regressor: Any, shard_dir: str) -> None:
    with pytest.raises(RuntimeError, match="trainable step"):
        loop.measure_loss_scale(regressor, shard_dir, _base_config(loss_scale_steps=1000))
