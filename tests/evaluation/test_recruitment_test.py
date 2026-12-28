"""Scoring of one synthetic test task (plan Step 7, ``evaluation/recruitment_test.py``): hand-computed values."""
from __future__ import annotations

import dataclasses
import math
import os
from typing import Any

from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy import stats

from pfns4neurostim.data.recruitment_prior.generator import CurveTask, sample_curve_task, task_rng
from pfns4neurostim.evaluation import recruitment_test as rt

GRID = np.linspace(0.0, 1.0, 100)
#: Rectified-logistic with a = 0, b = 1, g = 0, h = 1, v = 1, hard rectifier: f(x) = max(0, 2 / (1 + exp(-x)) - 1).
KNOBS: dict[str, Any] = {"family": "rectified_logistic", "native_a": 0.0, "native_b": 1.0, "native_g": 0.0,
                         "native_h": 1.0, "native_v": 1.0, "native_eps": 0.0, "floor_mean": 0.25, "n_context": 3}
_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def _truth(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, 2.0 / (1.0 + np.exp(-np.asarray(x))) - 1.0) + 0.25


def _task(y_query: np.ndarray | None = None) -> CurveTask:
    x_query = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    y_query = np.array([0.3, 0.4, 0.55, 0.6, 0.7]) if y_query is None else y_query
    return CurveTask(index=0, split="test", x_context=np.array([0.1, 0.5, 0.9]), y_context=np.array([0.3, 0.5, 0.7]),
                     x_query=x_query, y_query=y_query, mean_grid=_truth(GRID), threshold=0.0, s50=0.5,
                     flat_context_flag=False, knobs=dict(KNOBS))


class _Fake:
    """A model-agnostic surrogate: ``fit`` keeps what it saw, ``predict_marginals`` is a given function of x."""

    def __init__(self, mean: Any, std: Any) -> None:
        self.mean, self.std, self.fitted_y = mean, std, None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        assert X.ndim == 2 and X.shape[1] == 1 and y.shape == (X.shape[0],)
        self.fitted_y = np.asarray(y)

    def predict_marginals(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = X[:, 0]
        return np.asarray(self.mean(x), dtype=float), np.asarray(self.std(x), dtype=float)


def _score(task: CurveTask, model: _Fake, **kw: Any) -> dict[str, float]:
    args: dict[str, Any] = dict(online_y="none", floor_nats=-20.0, threshold_fraction=0.1, half_max_fraction=0.5, saturation_fraction=0.95,
                                flat_signal_tolerance=1e-6, coverage_levels=(0.5, 0.9), crps_levels=200)
    args.update(kw)
    return rt.score_task(task, model, **args)


# ---------------------------------------------------------------------------------------------------------------------
def test_true_mean_is_the_exact_closed_form_not_an_interpolation() -> None:
    t = _task()
    x = np.array([0.0, math.log(3.0), 0.123456])
    expected = np.array([0.25, 0.5 + 0.25, 2.0 / (1.0 + math.exp(-0.123456)) - 1.0 + 0.25])  # f(ln 3) = 2 / (4/3) - 1 = 0.5
    assert np.allclose(rt.true_mean_at(t, x), expected, atol=1e-12)
    assert np.allclose(rt.true_mean_at(t, GRID), t.mean_grid)


def test_true_mean_matches_the_generator_mean_grid_for_a_generated_task() -> None:
    path = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp_test.yaml")
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for i in range(6):
        t = sample_curve_task(cfg, task_rng(cfg, "test", i), index=i, split="test")
        assert np.allclose(rt.true_mean_at(t, GRID), t.mean_grid, atol=1e-9)
        assert rt.target_range(t) == pytest.approx(float(np.ptp(t.mean_grid)))


def test_true_mean_refuses_other_families() -> None:
    t = _task()
    t.knobs["family"] = "logistic5"
    with pytest.raises(NotImplementedError, match="rectified-logistic"):
        rt.true_mean_at(t, GRID)


def test_level_crossing_interpolates_the_first_rise_to_an_absolute_level() -> None:
    x = np.linspace(0.0, 1.0, 11)
    assert rt.level_crossing(x, x, 0.5) == pytest.approx(0.5)
    assert rt.level_crossing(x, 2.0 * x, 0.5) == pytest.approx(0.25)          # level 0.5 lies between x = 0.2 and 0.3
    assert rt.level_crossing(x, 2.0 * x + 0.2, 0.5) == pytest.approx(0.15)    # an offset moves an absolute crossing
    bump = np.concatenate([np.linspace(0.0, 1.0, 6), np.linspace(0.8, 0.0, 5)])
    assert rt.level_crossing(x, bump, 0.5) == pytest.approx(0.25)


def test_level_crossing_returns_nan_without_a_crossing_inside_the_range() -> None:
    x = np.linspace(0.0, 1.0, 11)
    assert math.isnan(rt.level_crossing(x, np.full(11, 2.0), 0.5))     # flat above: already past the level
    assert math.isnan(rt.level_crossing(x, 0.4 * x, 0.5))              # late: never reaches the level on [0, 1]
    assert math.isnan(rt.level_crossing(x, 0.6 + 0.4 * x, 0.5))        # early: already above the level at x = 0
    with pytest.raises(ValueError):
        rt.level_crossing(x, np.where(x > 0.5, np.nan, x), 0.5)
    with pytest.raises(ValueError):
        rt.level_crossing(x, x, float("nan"))


def test_crossing_error_is_nan_when_either_curve_has_no_crossing() -> None:
    x = np.linspace(0.0, 1.0, 11)
    assert rt.crossing_error(x, x, x, 0.5) == 0.0
    assert rt.crossing_error(x, x, x - 0.1, 0.5) == pytest.approx(0.1)
    assert math.isnan(rt.crossing_error(x, x, np.zeros(11), 0.5))
    assert math.isnan(rt.crossing_error(x, 0.4 * x, x, 0.5))


def test_true_level_is_offset_plus_fraction_of_the_full_rise() -> None:
    task = SimpleNamespace(index=0, split="test", knobs={"floor_mean": 0.05, "native_g": 0.1, "native_h": 1.0})
    assert rt.true_level(task, 0.1) == pytest.approx(0.25)
    assert rt.true_level(task, 0.5) == pytest.approx(0.65)
    with pytest.raises(ValueError):
        rt.true_level(task, 1.0)


def test_perfect_predictions_score_perfectly_and_headline_metrics_match_hand_values() -> None:
    task = _task()
    model = _Fake(_truth, lambda x: np.full_like(x, 0.5))
    got = _score(task, model)
    scale = float(np.ptp(task.mean_grid))
    mean_q = _truth(task.x_query)
    err = mean_q - task.y_query
    assert got["rmse_true_norm"] == pytest.approx(0.0, abs=1e-12) and got["r2_true"] == pytest.approx(1.0)
    assert got["threshold_err"] == pytest.approx(0.0, abs=1e-12)
    # The true curve reaches only 46 % of its rise at x = 1 (late): no half-max crossing in range, so it is excluded.
    assert math.isnan(got["half_max_err"])
    assert got["rmse_norm"] == pytest.approx(math.sqrt(np.mean(err ** 2)) / scale)
    assert got["r2"] == pytest.approx(1.0 - np.sum(err ** 2) / np.sum((task.y_query - task.y_query.mean()) ** 2))
    lpd = stats.norm.logpdf(task.y_query, loc=mean_q, scale=0.5)
    assert got["n_floored"] == 0.0 and got["elpd"] == pytest.approx(float(np.mean(lpd)) + math.log(scale))
    assert got["sd_context"] == pytest.approx(0.5) and got["sd_query"] == pytest.approx(0.5)
    assert got["sd_ratio"] == pytest.approx(1.0)
    assert set(got) == set(rt.METRICS) | {"cover_50", "cover_90"}


def test_elpd_floor_is_constant_on_the_range_normalised_scale() -> None:
    y_query = np.array([0.3, 0.4, 0.55, 0.6, 500.0])   # the last observation is far out in the tail
    task = _task(y_query)
    scale = float(np.ptp(task.mean_grid))
    got = _score(task, _Fake(_truth, lambda x: np.full_like(x, 0.5)))
    lpd = stats.norm.logpdf(y_query, loc=_truth(task.x_query), scale=0.5)
    assert lpd[-1] < -20.0 - math.log(scale)
    expected = (np.sum(lpd[:-1]) + (-20.0 - math.log(scale))) / 5.0 + math.log(scale)
    assert got["n_floored"] == 1.0 and got["elpd"] == pytest.approx(float(expected))
    assert _score(task, _Fake(_truth, lambda x: np.full_like(x, 0.5)), floor_nats=-1.0e6)["n_floored"] == 0.0


def test_uncertainty_ratio_compares_sd_at_the_query_and_the_context_intensities() -> None:
    task = _task()
    got = _score(task, _Fake(_truth, lambda x: 1.0 + x))
    sd_c, sd_q = np.mean(1.0 + task.x_context), np.mean(1.0 + task.x_query)
    assert got["sd_context"] == pytest.approx(sd_c) and got["sd_query"] == pytest.approx(sd_q)
    assert got["sd_ratio"] == pytest.approx(sd_q / sd_c)


def test_saturation_error_is_a_share_of_the_rise_and_only_for_curves_that_saturate() -> None:
    curve = np.array([0.1, 0.5, 1.08])   # offset 0.1, rise 1: 98 % of the rise at the highest intensity
    task = SimpleNamespace(index=0, split="test", mean_grid=2.0 * curve,
                           knobs={"floor_mean": 0.0, "native_g": 0.2, "native_h": 2.0})
    assert rt.saturation_error(task, 2.0 * curve, 0.95) == 0.0
    assert rt.saturation_error(task, 2.0 * curve - 0.3, 0.95) == pytest.approx(0.15)
    assert math.isnan(rt.saturation_error(task, 2.0 * curve, 0.99))


def test_flat_prediction_excludes_the_crossing_metrics_but_not_the_rest() -> None:
    got = _score(_task(), _Fake(lambda x: np.full_like(x, 0.5), lambda x: np.full_like(x, 0.5)))
    assert math.isnan(got["threshold_err"]) and math.isnan(got["half_max_err"])
    assert all(np.isfinite(got[m]) for m in rt.METRICS if m not in rt.EXCLUDABLE_METRICS)


def test_r2_true_is_excluded_when_the_true_curve_is_flat_over_the_queries() -> None:
    # A late curve: it rises at x = 0.9, above every query point, so the truth is the constant floor at the queries
    # while the grid (up to 1) still sees the rise (target_range > 0). This is test task 6956 of the Narval run.
    late = dataclasses.replace(_task(), x_query=np.array([0.0, 0.2, 0.4, 0.6, 0.8]),
                               knobs=dict(KNOBS, native_a=0.9))
    late = dataclasses.replace(late, mean_grid=rt.true_mean_at(late, GRID))
    assert np.ptp(rt.true_mean_at(late, late.x_query)) == 0.0 and np.ptp(late.mean_grid) > 0.0
    got = _score(late, _Fake(lambda x: np.full_like(x, 0.5), lambda x: np.full_like(x, 0.5)))
    assert math.isnan(got["r2_true"]) and np.isfinite(got["rmse_true_norm"]) and np.isfinite(got["r2"])
    assert "r2_true" in rt.EXCLUDABLE_METRICS


def test_flat_signal_tolerance_is_relative_to_the_observation_variance() -> None:
    task = _task()                                        # true mean rises over the queries: share about 0.5
    share = float(np.var(rt.true_mean_at(task, task.x_query)) / np.var(task.y_query))
    model = _Fake(_truth, lambda x: np.full_like(x, 0.1))
    assert np.isfinite(_score(task, model, flat_signal_tolerance=share * 0.99)["r2_true"])
    assert math.isnan(_score(task, model, flat_signal_tolerance=share * 1.01)["r2_true"])


def test_constant_query_observations_raise() -> None:
    with pytest.raises(ValueError, match="query observations are constant"):
        _score(_task(y_query=np.full(5, 0.4)), _Fake(_truth, lambda x: np.full_like(x, 0.1)))


def test_y_scaler_is_fitted_on_the_context_and_predictions_are_mapped_back() -> None:
    task = _task()
    model = _Fake(lambda x: np.full_like(x, 0.5), lambda x: np.full_like(x, 1.0))   # a model in the scaled space
    got = _score(task, model, online_y="minmax")
    assert np.allclose(model.fitted_y, [0.0, 0.5, 1.0])                              # context y, MinMax
    span = float(np.ptp(task.y_context))                                             # 0.4; 0.5 scaled = the context midpoint 0.5
    assert got["sd_context"] == pytest.approx(span) and got["sd_ratio"] == pytest.approx(1.0)
    err = 0.5 - task.y_query
    assert got["rmse_norm"] == pytest.approx(math.sqrt(np.mean(err ** 2)) / float(np.ptp(task.mean_grid)))


def test_zero_context_sd_and_constant_truth_fail_fast() -> None:
    with pytest.raises(ValueError, match="ratio is undefined"):
        _score(_task(), _Fake(_truth, lambda x: np.zeros_like(x)))
    flat = _task()
    flat = CurveTask(**{**flat.__dict__, "mean_grid": np.full(100, 1.0)})
    with pytest.raises(ValueError, match="constant"):
        _score(flat, _Fake(_truth, lambda x: np.ones_like(x)))


# ---------------------------------------------------------------------------------------------------------------------
# calibration (plan Step 9)
def test_gaussian_crps_and_coverage_match_closed_forms() -> None:
    task = _task()
    scale = float(np.ptp(task.mean_grid))
    sd = 0.1
    got = _score(task, _Fake(_truth, lambda x: np.full_like(x, sd)))
    z = (task.y_query - _truth(task.x_query)) / sd
    crps = sd * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / math.sqrt(math.pi))
    assert got["crps_norm"] == pytest.approx(float(np.mean(crps)) / scale, rel=1e-9)
    for level, column in ((0.5, "cover_50"), (0.9, "cover_90")):
        half = stats.norm.ppf((1.0 + level) / 2.0)
        assert got[column] == pytest.approx(float(np.mean(np.abs(z) <= half)))


def test_coverage_of_a_wide_predictive_is_one_and_of_a_narrow_one_drops() -> None:
    task = _task()
    wide = _score(task, _Fake(_truth, lambda x: np.full_like(x, 10.0)))
    narrow = _score(task, _Fake(_truth, lambda x: np.full_like(x, 1e-3)))
    assert wide["cover_50"] == wide["cover_90"] == 1.0
    assert narrow["cover_90"] < 1.0 and narrow["crps_norm"] < wide["crps_norm"]


def test_bar_calibration_is_scored_in_the_fitted_space_and_mapped_back() -> None:
    """A bar surrogate with a uniform predictive on [0, 1] (fitted space) under a minmax scaler of scale 2."""
    torch = pytest.importorskip("torch")

    class _Criterion:
        def __init__(self, borders: Any) -> None:
            self.borders = borders

    n = 100
    borders = torch.cat([torch.tensor([-1e-3]), torch.linspace(0.0, 1.0, n + 1), torch.tensor([1.0 + 1e-3])])
    logits = torch.full((3, n + 2), -1e9, dtype=torch.float64)
    logits[:, 1:-1] = 0.0                                     # uniform over the n interior bars
    criterion = _Criterion(borders.double())

    class _Bars:
        def predict_bars(self, X: np.ndarray) -> tuple[Any, Any]:
            return criterion, logits[: X.shape[0]]

    def moments(crit: Any, lg: Any) -> tuple[np.ndarray, np.ndarray]:
        m = lg.shape[0]
        return np.full(m, 0.5), np.full(m, math.sqrt(1.0 / 12.0))

    import pfns4neurostim.models.pfn.tabpfn as tp
    original = tp._bar_distribution_moments
    tp._bar_distribution_moments = moments
    try:
        scaler = SimpleNamespace(active=True, scale=2.0, transform=lambda y: (np.asarray(y) - 1.0) / 2.0)
        y_raw = np.array([1.0, 2.0, 1.2])                     # fitted 0, 0.5, 0.1
        crps, cover = rt.calibration_scores(_Bars(), scaler, np.zeros((3, 1)), y_raw, np.zeros(3), np.ones(3),
                                            coverage_levels=(0.5, 0.9), crps_levels=2000)
    finally:
        tp._bar_distribution_moments = original
    u = np.array([0.0, 0.5, 0.1])
    expected = 2.0 * (u ** 2 - u + 1.0 / 3.0)                 # CRPS of U(0, 1) at u, times the scale 2
    assert np.allclose(crps, expected, atol=1e-4)
    assert cover == {"cover_50": pytest.approx(1.0 / 3.0), "cover_90": pytest.approx(2.0 / 3.0)}


def test_coverage_column_names_whole_percentages_only() -> None:
    assert rt.coverage_column(0.9) == "cover_90" and rt.coverage_column(0.5) == "cover_50"
    with pytest.raises(ValueError):
        rt.coverage_column(0.925)
    with pytest.raises(ValueError):
        rt.coverage_column(1.0)
    assert rt.metric_columns(["cover_90", "r2", "cover_50", "task_index"]) == ["r2", "cover_50", "cover_90"]
