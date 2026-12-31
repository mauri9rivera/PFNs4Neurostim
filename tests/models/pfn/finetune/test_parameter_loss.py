"""The parameter term of the finetuning objective (version E): threshold, S50 and saturation errors."""
from __future__ import annotations

import csv
import itertools
import os
from typing import Any

import numpy as np
import pytest
import torch
import yaml

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

from pfns4neurostim.data.recruitment_prior.generator import CurveTask, sample_curve_task, task_rng  # noqa: E402
from pfns4neurostim.data.recruitment_prior.shards import write_shards  # noqa: E402
from pfns4neurostim.evaluation.recruitment_test import level_crossing  # noqa: E402
from pfns4neurostim.models.pfn.finetune import loop, parameter_loss as pl  # noqa: E402

_CFG = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "configs", "generator", "recruitment_prior_quiet_uniform.yaml")
TAU = 0.02


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    with open(_CFG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def tasks(cfg: dict[str, Any]) -> list[CurveTask]:
    drawn = (sample_curve_task(cfg, task_rng(cfg, "train", i), index=i) for i in itertools.count())
    return list(itertools.islice((t for t in drawn if not t.flat_context_flag), 60))


def _settings(**kw: Any) -> loop.FinetuneConfig:
    return loop.FinetuneConfig(**{**dict(learning_rate=1.0e-4, tasks_per_step=5, validation_interval_steps=2, n_validation_tasks=3,
                                         device="cpu", param_alpha=0.5), **kw})


def test_perfect_prediction_has_zero_loss_and_a_wrong_one_does_not(tasks: list[CurveTask]) -> None:
    for t in tasks:
        target = pl.parameter_target(t)
        z = torch.as_tensor(target.z_true)[None]
        assert torch.equal(pl.parameter_losses(z, target, TAU), torch.zeros(3, dtype=z.dtype))
        off = pl.parameter_losses(z * 0.6 + 0.02, target, TAU)
        assert ((off > 0) == torch.as_tensor(target.in_range)).all()


def test_the_range_rule_matches_the_scoring_rule(tasks: list[CurveTask]) -> None:
    assert any(not pl.parameter_target(t).in_range.all() for t in tasks)
    for t in tasks:
        target, x = pl.parameter_target(t), np.linspace(0.0, 1.0, t.mean_grid.size)
        for k, level in enumerate(pl.CROSSING_LEVELS):
            raw = t.knobs["floor_mean"] + t.knobs["offset"] + level * t.knobs["rise"]
            assert target.in_range[k] == np.isfinite(level_crossing(x, t.mean_grid, raw))


def test_soft_crossing_is_the_crossing_of_a_steep_curve() -> None:
    x = torch.linspace(0.0, 1.0, 100, dtype=torch.float64)
    for centre in (0.25, 0.6):
        z = torch.sigmoid((x - centre) / 0.01)
        assert float(pl.soft_crossing(z, 0.5, TAU)) == pytest.approx(centre, abs=0.01)


def test_rise_units_undo_tabpfn_standardisation(tiny_regressor: Any, tasks: list[CurveTask]) -> None:
    loop._prepare_regressor(tiny_regressor, _settings())
    for t in tasks[:5]:
        batch, _ = loop.prepare_batch(tiny_regressor, t, n_estimators=2, seed=1, with_grid=True)
        target, n = pl.parameter_target(t), t.x_query.size
        borders = batch.znorm_space_bardist.borders
        grid = batch.y_query[0, n:].double().numpy()                       # standardised true mean at the grid rows
        inside = (grid > float(borders[0])) & (grid < float(borders[-1]))  # the rest was clamped to the bar support
        assert inside.any()
        np.testing.assert_allclose((grid * target.scale + target.shift)[inside], target.z_true[inside], atol=1e-5)


def test_grid_rows_change_neither_ce_crps_nor_the_clipping_count(tiny_regressor: Any, tasks: list[CurveTask]) -> None:
    loop._prepare_regressor(tiny_regressor, _settings())
    with torch.no_grad():
        for t in tasks[:5]:
            plain, n_plain = loop.prepare_batch(tiny_regressor, t, n_estimators=2, seed=1)
            ce, crps = loop.batch_loss_terms(tiny_regressor, plain)
            grid, n_grid = loop.prepare_batch(tiny_regressor, t, n_estimators=2, seed=1, with_grid=True)
            ce2, crps2, params = loop.batch_loss_terms_with_parameters(tiny_regressor, grid, pl.parameter_target(t), TAU)
            assert n_plain == n_grid and params.shape == (3,)
            assert float(ce2) == pytest.approx(float(ce), abs=1e-5) and float(crps2) == pytest.approx(float(crps), abs=1e-5)


def test_objective_weights_the_parameter_term() -> None:
    config = _settings(param_alpha=0.25, param_scale_threshold=1.0, param_scale_s50=2.0, param_scale_saturation=3.0)
    ce, crps, params = torch.tensor(2.0), torch.tensor(9.0), torch.tensor([3.0, 6.0, 1.0])
    assert float(loop.objective(ce, crps, config, params)) == pytest.approx(0.75 * 2.0 + 0.25 * (3.0 + 12.0 + 3.0) / 3)


@pytest.mark.parametrize("kw", [dict(param_alpha=1.0), dict(param_alpha=-0.1), dict(param_scale_s50=0.0), dict(param_tau=0.0)])
def test_bad_parameter_settings_raise(kw: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        loop.validate_config(_settings(**kw))


def test_training_lowers_the_parameter_loss_and_logs_it(tiny_regressor: Any, cfg: dict[str, Any], tmp_path: Any) -> None:
    directory = write_shards(cfg, str(tmp_path / "shards"), "train", 20, 10)
    write_shards(cfg, str(tmp_path / "shards"), "validation", 3, 3)
    scales = loop.measure_loss_scale(tiny_regressor, directory, _settings(loss_scale_steps=2)).param_scales
    assert set(scales) == set(pl.PARAMETERS) and all(np.isfinite(v) and v > 0 for v in scales.values())
    config = _settings(param_alpha=0.9, n_passes=8, learning_rate=2.0e-3, **{f"param_scale_{k}": v for k, v in scales.items()})
    result = loop.finetune(tiny_regressor, directory, str(tmp_path / "run"), config)
    with open(result.train_log, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert all(float(r["grad_norm"]) > 0.0 for r in rows)      # the clipping saw the model's parameters
    n = len(rows) // 8
    total = [np.mean([float(r["loss"]) for r in part]) for part in (rows[:n], rows[-n:])]
    params = [np.mean([scales[k] * float(r[f"param_{k}"]) for r in part for k in pl.PARAMETERS if r[f"param_{k}"]]) for part in (rows[:n], rows[-n:])]
    assert total[1] < total[0] and params[1] < params[0]
    with open(result.validation_log, encoding="utf-8", newline="") as fh:
        assert set(loop.PARAM_LOG_COLUMNS) <= set(next(csv.reader(fh)))
