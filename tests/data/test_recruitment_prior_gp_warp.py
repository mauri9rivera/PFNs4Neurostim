"""Monotone Gaussian-process warp family, generator version 2 (plan Step 10; generator_spec Axis 1).

Checks: non-decreasing curves for many seeds, lengthscales and recruitment-moment cases; the half-maximal intensity
kept exactly; threshold, level intensities and rise width consistent with the curve; reproducibility; both ends of the
lengthscale range; the family drawn at its declared weight by the generator's own task streams; the two arm files equal
to the minimal first version except the declared lines; and the minimal first version's and the test set's generator
ids and draws unchanged by the new family.
"""
from __future__ import annotations

import copy
import os
from typing import Any

import numpy as np
import pytest
import yaml

from pfns4neurostim.data.recruitment_prior import families as fam
from pfns4neurostim.data.recruitment_prior.axes import (
    build_curve, sample_curve_params, sample_family, sample_visible_curve,
)
from pfns4neurostim.data.recruitment_prior.generator import generator_id, sample_curve_task, task_rng

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_GEN = os.path.join(_ROOT, "configs", "generator")
_MVP = os.path.join(_GEN, "recruitment_prior_mvp.yaml")
_TEST = os.path.join(_GEN, "recruitment_prior_mvp_test.yaml")
#: Arm file -> warp weight (plan Step 10; lead 2026-12-13).
_ARMS: dict[str, float] = {"recruitment_prior_warp025.yaml": 0.25, "recruitment_prior_warp050.yaml": 0.5}
#: Keys the arm files add to the minimal first version's ``family.gp_warp`` block.
_V2_WARP_KEYS: frozenset[str] = frozenset({"domain", "amplitude", "mean", "jitter", "warp_seed"})

#: Generator ids recorded by the Step 7 runs (output/bed/finetuning/recruitment-prior/759e57389c38/*/config.yaml).
MVP_ID = "759e57389c38"
TEST_ID = "80d0b1c3869d"
#: (split, index, family, s50, threshold, rise_width, y_context[0], y_query[-1]) of the minimal first version's and the
#: test set's first tasks, drawn by the code before generator version 2 (fingerprint of 500 tasks per split identical).
PINNED_DRAWS: tuple[tuple[str, int, str, float, float, float, float, float], ...] = (
    ("train", 0, "rectified_logistic", 0.14339153516528358, 0.12445750042268587, 0.039620138283468,
     1.0746208128961823, 0.9803657212769176),
    ("train", 1, "logistic5", 0.6205038331654792, 0.5093888119821657, 0.21932263546316955,
     0.21981881193945932, 0.7522325354831083),
    ("train", 2, "rectified_logistic", 0.30335479027148066, 0.20270302199778423, 0.17456652032255648,
     0.47887817627530316, 0.7569854026477214),
    ("test", 0, "rectified_logistic", 0.4204549144424695, 0.290596705419881, 0.3455741948663979,
     1.2733791863426245, 0.29428406018492703),
    ("test", 1, "rectified_logistic", 0.7622214166707083, 0.7104820264045473, 0.09297719079006005,
     0.5050895877130913, 0.655832890815197),
    ("test", 2, "rectified_logistic", 0.16324278555693594, -0.07079276674461643, 0.6848622125625199,
     0.8185223019273695, 1.1527624521775508),
)
PINNED_RTOL = 1e-12
#: Dense grid for monotonicity, wider than the tested range (the curve is defined on the whole line).
DENSE_X = np.linspace(-0.6, 2.2, 20_001)
#: Level fractions checked against the curve.
LEVELS = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
#: Round-trip tolerance of the piecewise-linear warp and its inverse (rounding only).
EXACT_ATOL = 1e-12
#: Family-share check over the generator's own task streams (generator_spec tests table: within 2 % over 10,000 draws).
N_SHARE_DRAWS = 10_000
SHARE_ATOL = 0.02
CASES = ("in_range", "late", "beyond", "early")
#: Both ends of the declared range [0.05, 0.5], a middle value, and None = drawn from the range.
LENGTHSCALES = (0.05, 0.15, 0.5, None)


def _load(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def arm() -> dict[str, Any]:
    """The warp-weight 0.5 arm file."""
    return _load(os.path.join(_GEN, "recruitment_prior_warp050.yaml"))


def _warp_only(cfg: dict[str, Any], case: str | None = None, lengthscale: float | None = None) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    out["family"]["weights"] = {k: float(k == "gp_warp") for k in out["family"]["weights"]}
    if case is not None:
        out["recruitment_moment"]["weights"] = {k: float(k == case) for k in out["recruitment_moment"]["weights"]}
    if lengthscale is not None:
        out["family"]["gp_warp"]["lengthscale"] = [lengthscale, lengthscale]
    return out


def _curves(cfg: dict[str, Any], n: int, seed: int) -> list[tuple[Any, fam.Curve]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        p = sample_curve_params(cfg, rng)
        out.append((p, build_curve(p, cfg, rng)))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Shape guarantees
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("lengthscale", LENGTHSCALES)
def test_curves_are_non_decreasing_and_keep_s50_exactly(arm: dict[str, Any], case: str,
                                                        lengthscale: float | None) -> None:
    cfg = _warp_only(arm, case, lengthscale)
    for p, curve in _curves(cfg, 60, seed=10 * CASES.index(case) + LENGTHSCALES.index(lengthscale)):
        mu = curve(DENSE_X)
        assert np.all(np.isfinite(mu))
        assert np.all(np.diff(mu) >= 0.0), (p, float(np.diff(mu).min()))
        # half-maximal intensity: u(s) = s, so mu(s50) is g + h / 2 exactly (no tolerance)
        assert float(curve(np.array([p.s50]))[0]) == p.offset + 0.5 * p.rise
        assert curve.s50 == p.s50
        # a plateau on both sides: the backbone saturates because the warp extends linearly
        assert mu[0] - p.offset < 0.5 * p.rise < mu[-1] - p.offset


@pytest.mark.parametrize("case", CASES)
def test_threshold_levels_and_rise_width_match_the_curve(arm: dict[str, Any], case: str) -> None:
    cfg = _warp_only(arm, case)
    low, high = cfg["steepness"]["rise_fractions"]
    for p, curve in _curves(cfg, 80, seed=CASES.index(case)):
        assert curve.threshold == pytest.approx(p.threshold, abs=EXACT_ATOL)
        assert curve.level_intensity(low) == pytest.approx(p.threshold, abs=EXACT_ATOL)
        assert p.threshold < p.s50
        # the sampled 10-90 % rise width is kept exactly (not only the slope at s50)
        assert curve.level_intensity(high) - curve.level_intensity(low) == pytest.approx(p.rise_width, abs=EXACT_ATOL)
        for f in LEVELS:
            x_f = curve.level_intensity(f)
            assert float(curve(np.array([x_f]))[0]) == pytest.approx(p.offset + f * p.rise, abs=EXACT_ATOL)
        assert curve.level_intensity(0.5) == pytest.approx(p.s50, abs=EXACT_ATOL)


def test_beyond_curves_stay_below_the_threshold_level_in_range(arm: dict[str, Any]) -> None:
    cfg = _warp_only(arm, "beyond")
    lo, hi = cfg["recruitment_moment"]["beyond"]["threshold"]
    x = np.linspace(0.0, 1.0, 500)
    for p, curve in _curves(cfg, 150, seed=3):
        assert lo <= p.threshold <= hi
        assert curve(x).max() - p.offset <= cfg["steepness"]["rise_fractions"][0] * p.rise + EXACT_ATOL


def test_in_range_curves_cross_half_maximum_inside_the_tested_range(arm: dict[str, Any]) -> None:
    for p, curve in _curves(_warp_only(arm, "in_range"), 100, seed=4):
        mu = curve(np.array([0.0, 1.0]))
        assert mu[0] < p.offset + 0.5 * p.rise < mu[1]


def test_short_lengthscale_warps_bend_the_axis(arm: dict[str, Any]) -> None:
    """The family is not a relabelled logistic: at the shortest lengthscale the warp's slope varies within the range."""
    ratios = []
    for p, _ in _curves(_warp_only(arm, lengthscale=0.05), 30, seed=5):
        warp = fam._warp_from(p.extras, arm["family"]["gp_warp"])
        slopes = np.diff(warp.values) / np.diff(warp.knots)
        ratios.append(slopes.max() / slopes.min())
    assert np.median(ratios) > 2.0


def test_long_lengthscale_draw_has_a_cholesky_factor(arm: dict[str, Any]) -> None:
    block = arm["family"]["gp_warp"]
    fam.gp_warp_cumulative.cache_clear()
    hi = float(block["lengthscale"][1])
    for seed in range(5):
        warp = fam._warp_from({"gp_lengthscale": hi, "warp_seed": float(seed)}, block)
        assert np.all(np.diff(warp.values) > 0)


# ----------------------------------------------------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------------------------------------------------
def test_same_knobs_same_curve_whatever_the_cache(arm: dict[str, Any]) -> None:
    cfg = _warp_only(arm)
    first = [(p, c(DENSE_X)) for p, c in _curves(cfg, 20, seed=6)]
    fam.gp_warp_cumulative.cache_clear()
    second = [(p, c(DENSE_X)) for p, c in _curves(cfg, 20, seed=6)]
    for (p1, mu1), (p2, mu2) in zip(first, second):
        assert p1 == p2
        np.testing.assert_array_equal(mu1, mu2)
    # the curve is a pure function of its knobs: rebuilding from the record gives the same curve
    p, mu = first[0]
    np.testing.assert_array_equal(build_curve(p, cfg)(DENSE_X), mu)


def test_warp_bytes_do_not_depend_on_the_blas_thread_count(arm: dict[str, Any]) -> None:
    """A multi-threaded Cholesky sums in a thread-dependent order; the draw pins BLAS to one thread."""
    from threadpoolctl import ThreadpoolController

    block, draws = arm["family"]["gp_warp"], []
    for threads in (None, 1, 3):
        fam.gp_warp_cumulative.cache_clear()
        if threads is None:
            warp = fam._warp_from({"gp_lengthscale": 0.31, "warp_seed": 12345.0}, block)
        else:
            with ThreadpoolController().limit(limits=threads):
                warp = fam._warp_from({"gp_lengthscale": 0.31, "warp_seed": 12345.0}, block)
        draws.append(warp.values.tobytes())
    assert draws[0] == draws[1] == draws[2]


def test_the_warp_seed_changes_the_shape(arm: dict[str, Any]) -> None:
    cfg = _warp_only(arm, "in_range")
    p, curve = _curves(cfg, 1, seed=7)[0]
    other = build_curve(type(p)(**{**p.__dict__, "extras": {**p.extras, "warp_seed": p.extras["warp_seed"] + 1}}), cfg)
    x = np.linspace(0.0, 1.0, 200)
    assert float(other(np.array([p.s50]))[0]) == float(curve(np.array([p.s50]))[0])   # s50 held by both
    assert not np.allclose(other(x), curve(x))


def test_tasks_reproduce_and_carry_the_warp_knobs(arm: dict[str, Any]) -> None:
    cfg = _warp_only(arm)
    for i in range(30):
        task = sample_curve_task(cfg, task_rng(cfg, "train", i), i, "train")
        again = sample_curve_task(cfg, task_rng(cfg, "train", i), i, "train")
        np.testing.assert_array_equal(task.y_context, again.y_context)
        np.testing.assert_array_equal(task.mean_grid, again.mean_grid)
        assert task.knobs == again.knobs
        assert task.knobs["family"] == "gp_warp"
        for key in ("gp_lengthscale", "warp_seed", "native_b", "native_warp_slope"):
            assert key in task.knobs
        # the stored threshold is the warped curve's own rise_fractions[0] level
        params, curve, _ = sample_visible_curve(cfg, task_rng(cfg, "train", i))
        assert task.threshold == params.threshold
        assert curve.level_intensity(cfg["steepness"]["rise_fractions"][0]) == pytest.approx(task.threshold,
                                                                                              abs=EXACT_ATOL)


# ----------------------------------------------------------------------------------------------------------------------
# The arm files and the generator ids
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, weight", list(_ARMS.items()))
def test_arm_file_is_the_mvp_file_except_the_declared_lines(name: str, weight: float) -> None:
    mvp, cfg = _load(_MVP), _load(os.path.join(_GEN, name))
    assert cfg["family"]["weights"] == {"rectified_logistic": (1 - weight) / 2, "logistic5": (1 - weight) / 2,
                                        "gp_warp": weight}
    assert set(cfg["family"]["gp_warp"]) - set(mvp["family"]["gp_warp"]) == _V2_WARP_KEYS
    for key, value in mvp["family"]["gp_warp"].items():
        assert cfg["family"]["gp_warp"][key] == value
    stripped = copy.deepcopy(cfg)
    stripped["name"] = mvp["name"]
    stripped["family"]["weights"] = mvp["family"]["weights"]
    stripped["family"]["gp_warp"] = mvp["family"]["gp_warp"]
    assert stripped == mvp
    assert generator_id(cfg) not in {MVP_ID, TEST_ID}


@pytest.mark.parametrize("name, weight", list(_ARMS.items()))
def test_generator_draws_the_warp_at_its_declared_weight(name: str, weight: float) -> None:
    """Axis 1 is the first draw of every task's stream (generator.sample_curve_task -> axes.sample_visible_curve)."""
    cfg = _load(os.path.join(_GEN, name))
    drawn = [sample_family(cfg["family"], task_rng(cfg, "train", i)) for i in range(N_SHARE_DRAWS)]
    for family, w in cfg["family"]["weights"].items():
        assert abs(drawn.count(family) / N_SHARE_DRAWS - w) <= SHARE_ATOL, (family, drawn.count(family), w)


def test_arm_tasks_draw_all_three_families_without_nonfinite_values() -> None:
    cfg = _load(os.path.join(_GEN, "recruitment_prior_warp025.yaml"))
    families = set()
    for i in range(200):
        task = sample_curve_task(cfg, task_rng(cfg, "train", i), i, "train")   # raises on any NaN / Inf
        families.add(task.knobs["family"])
        if task.knobs["family"] != "gp_warp":
            assert "gp_lengthscale" not in task.knobs and "warp_seed" not in task.knobs
    assert families == {"rectified_logistic", "logistic5", "gp_warp"}


def test_mvp_and_test_generator_ids_are_unchanged() -> None:
    """The ids are hashes of the file content, so the Step 7 shards and checkpoints stay valid."""
    mvp, test = _load(_MVP), _load(_TEST)
    assert generator_id(mvp) == MVP_ID
    assert generator_id(test) == TEST_ID
    assert mvp["family"]["weights"]["gp_warp"] == 0.0 and test["family"]["weights"]["gp_warp"] == 0.0
    changed = copy.deepcopy(mvp)
    changed["family"]["gp_warp"]["amplitude"] = 1.0
    assert generator_id(changed) != MVP_ID


def test_mvp_and_test_draws_are_unchanged() -> None:
    cfgs = {"train": _load(_MVP), "test": _load(_TEST)}
    for split, i, family, s50, threshold, rise_width, y_ctx0, y_qry_last in PINNED_DRAWS:
        cfg = cfgs[split]
        task = sample_curve_task(cfg, task_rng(cfg, split, i), i, split)
        assert task.knobs["family"] == family
        np.testing.assert_allclose([task.s50, task.threshold, task.knobs["rise_width"], task.y_context[0],
                                    task.y_query[-1]], [s50, threshold, rise_width, y_ctx0, y_qry_last],
                                   rtol=PINNED_RTOL)


# ----------------------------------------------------------------------------------------------------------------------
# Building blocks and fail-fast
# ----------------------------------------------------------------------------------------------------------------------
def test_monotone_map_round_trip_slope_and_extension() -> None:
    m = fam.MonotoneMap(np.array([0.0, 0.5, 1.0]), np.array([0.0, 1.0, 1.5]), 2.0, 1.0)
    x = np.linspace(-1.0, 2.0, 301)
    np.testing.assert_allclose(m.inverse(m(x)), x, atol=EXACT_ATOL)
    assert m(-1.0) == -2.0 and m(2.0) == 2.5
    assert m.slope(0.25) == 2.0 and m.slope(0.75) == 1.0 and m.slope(-3.0) == 2.0 and m.slope(5.0) == 1.0
    with pytest.raises(ValueError, match="strictly increasing"):
        fam.MonotoneMap(np.array([0.0, 1.0]), np.array([1.0, 1.0]), 1.0, 1.0)


def test_s50_and_threshold_conversions_are_inverse(arm: dict[str, Any]) -> None:
    spec, block = fam.get_family("gp_warp"), arm["family"]["gp_warp"]
    fractions = arm["steepness"]["rise_fractions"]
    for seed, s50, width in [(1, -0.3, 0.4), (2, 0.2, 0.02), (3, 0.7, 1.0), (4, 1.3, 0.15), (5, 1.9, 0.6)]:
        extras = {"gp_lengthscale": 0.1, "warp_seed": float(seed)}
        thr = spec.threshold_from_s50(s50, width, 1.0, extras, fractions, block)
        assert thr < s50
        assert spec.s50_from_threshold(thr, width, 1.0, extras, fractions, block) == pytest.approx(s50, abs=EXACT_ATOL)


def test_invalid_warp_configs_fail_fast(arm: dict[str, Any]) -> None:
    spec, extras = fam.get_family("gp_warp"), {"gp_lengthscale": 0.1, "warp_seed": 0.0}
    fractions = arm["steepness"]["rise_fractions"]
    bad = copy.deepcopy(arm["family"]["gp_warp"])
    bad["kernel"] = "matern52"
    with pytest.raises(ValueError, match="squared_exponential"):
        spec.threshold_from_s50(0.5, 0.2, 1.0, extras, fractions, bad)
    with pytest.raises(ValueError, match="low < 0.5 < high"):
        spec.threshold_from_s50(0.5, 0.2, 1.0, extras, (0.6, 0.9), arm["family"]["gp_warp"])
    with pytest.raises(ValueError, match="s50"):
        spec.threshold_from_s50(float("nan"), 0.2, 1.0, extras, fractions, arm["family"]["gp_warp"])
    with pytest.raises(ValueError, match="integral"):
        cfg = _warp_only(arm)
        cfg["family"]["gp_warp"]["warp_seed"] = [0, 10.5]
        sample_curve_params(cfg, np.random.default_rng(0))
