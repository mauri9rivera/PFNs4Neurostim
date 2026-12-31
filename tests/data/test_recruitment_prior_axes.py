"""Shape-side axis samplers of the recruitment-curve prior (plan Step 2): shares, off switches, fail-fast.

The generator config is loaded read-only; every "axis off" case edits a deep copy. The fixture is the minimal first
version's file with the ``family.gp_warp`` block of the generator version 2 file (plan Step 10), whose implementation
keys the minimal first version does not declare; every other key, the weights included, is the minimal first version's.
"""
from __future__ import annotations

import copy
import math
import os
from collections import Counter
from typing import Any

import numpy as np
import pytest
import yaml

from pfns4neurostim.data.recruitment_prior import axes
from pfns4neurostim.data.recruitment_prior.axes import CurveParams, build_curve, sample_curve_params
from pfns4neurostim.data.recruitment_prior.families import FAMILIES

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CFG = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")
_CFG_V2 = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_warp050.yaml")
FAMILY_NAMES = tuple(FAMILIES)
N_SHARE_DRAWS = 10_000  # generator_spec.md, tests table: shares within 2 % over 10,000 draws
SHARE_ATOL = 0.02
S50_ATOL = 1e-8


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    with open(_CFG, encoding="utf-8") as fh:
        out = yaml.safe_load(fh)
    with open(_CFG_V2, encoding="utf-8") as fh:
        out["family"]["gp_warp"] = yaml.safe_load(fh)["family"]["gp_warp"]
    return out


def _one_hot(weights: dict[str, float], name: str) -> dict[str, float]:
    return {k: float(k == name) for k in weights}


def _with(cfg: dict[str, Any], axis: str, option: str) -> dict[str, Any]:
    """Deep copy of ``cfg`` with ``option`` of ``axis`` at weight 1 and every other option at 0."""
    out = copy.deepcopy(cfg)
    out[axis]["weights"] = _one_hot(out[axis]["weights"], option)
    return out


def _draw(cfg: dict[str, Any], n: int, seed: int = 0) -> list[CurveParams]:
    rng = np.random.default_rng(seed)
    return [sample_curve_params(cfg, rng) for _ in range(n)]


# ----------------------------------------------------------------------------------------------------------------------
# Recruitment-moment shares and semantics, every family
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", FAMILY_NAMES)
def test_recruitment_moment_shares_hold(cfg: dict[str, Any], family: str) -> None:
    arm = _with(cfg, "family", family)
    weights = cfg["recruitment_moment"]["weights"]
    counts = Counter(p.moment_case for p in _draw(arm, N_SHARE_DRAWS, seed=11))
    for case, w in weights.items():
        assert abs(counts[case] / N_SHARE_DRAWS - w) <= SHARE_ATOL, (family, case, counts[case] / N_SHARE_DRAWS, w)


@pytest.mark.parametrize("family", FAMILY_NAMES)
def test_moment_cases_have_their_meaning(cfg: dict[str, Any], family: str) -> None:
    ranges = cfg["recruitment_moment"]
    for case in ranges["weights"]:
        arm = _with(_with(cfg, "family", family), "recruitment_moment", case)
        rng = np.random.default_rng(5)
        for _ in range(200):
            p = sample_curve_params(arm, rng)
            curve = build_curve(p, arm, rng)
            assert p.moment_case == case
            assert p.threshold < p.s50 and p.rise_width > 0
            if case == "beyond":
                lo, hi = ranges["beyond"]["threshold"]
                assert lo <= p.threshold <= hi and p.threshold >= 1.0
                assert curve.threshold >= 1.0
            else:
                lo, hi = ranges[case]["s50"]
                assert lo <= p.s50 <= hi
            # half-maximal intensity recovered from the sampled parameters
            assert abs(float(curve(np.array([p.s50]))[0]) - (p.offset + p.rise / 2)) <= S50_ATOL
            if case == "in_range":
                assert 0.0 <= p.s50 <= 1.0  # the curve crosses g + h / 2 inside the tested range
                x = np.array([0.0, 1.0])
                mu = curve(x)
                assert mu[0] < p.offset + p.rise / 2 < mu[1]


def test_beyond_curves_are_flat_and_unrecruited_in_range(cfg: dict[str, Any]) -> None:
    arm = _with(cfg, "recruitment_moment", "beyond")
    x = np.linspace(0.0, 1.0, 200)
    rng = np.random.default_rng(9)
    for _ in range(300):
        p = sample_curve_params(arm, rng)
        mu = build_curve(p, arm, rng)(x)
        assert mu.max() - p.offset <= 0.1 * p.rise + 1e-9  # below the rise_fractions[0] level everywhere in range


# ----------------------------------------------------------------------------------------------------------------------
# Every axis can be switched off
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", FAMILY_NAMES)
def test_family_axis_off(cfg: dict[str, Any], family: str) -> None:
    arm = _with(cfg, "family", family)
    assert {p.family for p in _draw(arm, 200)} == {family}


@pytest.mark.parametrize("case", ["in_range", "late", "beyond", "early"])
def test_recruitment_moment_axis_off(cfg: dict[str, Any], case: str) -> None:
    arm = _with(cfg, "recruitment_moment", case)
    assert {p.moment_case for p in _draw(arm, 200)} == {case}


def test_recruitment_moment_range_can_be_fixed(cfg: dict[str, Any]) -> None:
    arm = _with(cfg, "recruitment_moment", "in_range")
    arm["recruitment_moment"]["in_range"]["s50"] = [0.5, 0.5]
    assert {p.s50 for p in _draw(arm, 50)} == {0.5}


def test_steepness_axis_off(cfg: dict[str, Any]) -> None:
    arm = copy.deepcopy(cfg)
    arm["steepness"]["rise_width"] = [0.1, 0.1]
    assert {p.rise_width for p in _draw(arm, 50)} == {0.1}


def test_steepness_is_log_uniform_in_range(cfg: dict[str, Any]) -> None:
    w = np.array([p.rise_width for p in _draw(cfg, 4000, seed=2)])
    lo, hi = cfg["steepness"]["rise_width"]
    assert w.min() >= lo and w.max() <= hi
    # log-uniform: the median of log(w) is the midpoint of the log range (uniform would put it near 0.5)
    assert np.median(np.log(w)) == pytest.approx(0.5 * (math.log(lo) + math.log(hi)), abs=0.1)


@pytest.mark.parametrize("mode", ["normalised", "raw"])
def test_magnitude_axis_off(cfg: dict[str, Any], mode: str) -> None:
    arm = _with(cfg, "magnitude", mode)
    draws = _draw(arm, 200)
    assert {p.magnitude_mode for p in draws} == {mode}
    if mode == "normalised":
        lo, hi = cfg["magnitude"]["normalised"]["offset"]
        assert {p.rise for p in draws} == {cfg["magnitude"]["normalised"]["rise"]}
        assert all(lo <= p.offset <= hi for p in draws)
    else:
        lo, hi = cfg["magnitude"]["raw"]["peak"]
        flo, fhi = cfg["magnitude"]["raw"]["offset_fraction"]
        assert all(lo <= p.rise <= hi and flo * p.rise <= p.offset <= fhi * p.rise for p in draws)


def test_magnitude_offset_can_be_fixed_at_zero(cfg: dict[str, Any]) -> None:
    arm = copy.deepcopy(cfg)
    arm["magnitude"]["normalised"]["offset"] = [0.0, 0.0]
    assert {p.offset for p in _draw(arm, 50)} == {0.0}


@pytest.mark.parametrize("mode", ["none", "some"])
def test_outlier_axis_off(cfg: dict[str, Any], mode: str) -> None:
    arm = _with(cfg, "outliers", mode)
    draws = _draw(arm, 200)
    assert {p.outlier_mode for p in draws} == {mode}
    if mode == "none":
        assert {(p.outlier_share, p.outlier_scale_over_rise) for p in draws} == {(0.0, 0.0)}
    else:
        share, scale = cfg["outliers"]["some"]["share"], cfg["outliers"]["some"]["scale_over_rise"]
        assert all(share[0] <= p.outlier_share <= share[1] and scale[0] <= p.outlier_scale_over_rise <= scale[1]
                   for p in draws)


@pytest.mark.parametrize("family, key, cfg_key", [("rectified_logistic", "inflection", "inflection_over_rise"),
                                                  ("logistic5", "asymmetry", "asymmetry")])
def test_family_extra_can_be_fixed(cfg: dict[str, Any], family: str, key: str, cfg_key: str) -> None:
    arm = _with(cfg, "family", family)
    arm["family"][family][cfg_key] = [1.0, 1.0]
    assert {p.extras[key] for p in _draw(arm, 50)} == {1.0}
    assert {tuple(p.extras) for p in _draw(arm, 50)} == {(key,)}


def test_logistic5_with_v1_is_the_four_parameter_logistic(cfg: dict[str, Any]) -> None:
    arm = _with(cfg, "family", "logistic5")
    arm["family"]["logistic5"]["asymmetry"] = [1.0, 1.0]
    rng = np.random.default_rng(4)
    p = sample_curve_params(arm, rng)
    curve = build_curve(p, arm, rng)
    x = np.linspace(0, 1, 30)
    b = curve.native_params()["b"]
    np.testing.assert_allclose(curve(x), p.offset + p.rise / (1 + np.exp(-b * (x - p.s50))), atol=1e-12)


# ----------------------------------------------------------------------------------------------------------------------
# Record, reproducibility, the warp family, fail-fast
# ----------------------------------------------------------------------------------------------------------------------
def test_knobs_is_a_flat_record_of_every_sampled_value(cfg: dict[str, Any]) -> None:
    for p in _draw(cfg, 40):
        row = p.knobs()
        for key in ("family", "moment_case", "s50", "threshold", "rise_width", "offset", "rise", "magnitude_mode",
                    "outlier_mode"):
            assert key in row
        assert all(isinstance(v, (float, str)) for v in row.values())
        assert set(p.extras) <= set(row)


def test_same_seed_same_params(cfg: dict[str, Any]) -> None:
    assert _draw(cfg, 30, seed=7) == _draw(cfg, 30, seed=7)
    assert _draw(cfg, 30, seed=7) != _draw(cfg, 30, seed=8)


def test_gp_warp_family_is_drawn_with_its_two_extras(cfg: dict[str, Any]) -> None:
    """Generator version 2 (plan Step 10): the warp is no longer deferred; it draws a lengthscale and a seed."""
    arm = _with(cfg, "family", "gp_warp")
    lo, hi = cfg["family"]["gp_warp"]["lengthscale"]
    for p in _draw(arm, 100):
        assert p.family == "gp_warp" and set(p.extras) == {"gp_lengthscale", "warp_seed"}
        assert lo <= p.extras["gp_lengthscale"] <= hi
        assert p.extras["warp_seed"] == int(p.extras["warp_seed"])


def test_weight_zero_gp_warp_is_never_drawn(cfg: dict[str, Any]) -> None:
    assert cfg["family"]["weights"]["gp_warp"] == 0.0
    assert "gp_warp" not in {p.family for p in _draw(cfg, 500)}


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_curve_params_raise(cfg: dict[str, Any], bad: float) -> None:
    p = _draw(cfg, 1)[0]
    for field in ("s50", "threshold", "rise_width", "offset", "rise"):
        with pytest.raises(ValueError, match=field):
            CurveParams(**{**p.__dict__, field: bad})
    with pytest.raises(ValueError, match="extras"):
        CurveParams(**{**p.__dict__, "extras": {"inflection": bad}})


def test_nonfinite_or_invalid_config_raises(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(0)
    arm = copy.deepcopy(cfg)
    arm["steepness"]["rise_width"] = [0.02, float("nan")]
    with pytest.raises(ValueError, match="rise_width"):
        sample_curve_params(arm, rng)
    arm = copy.deepcopy(cfg)
    arm["steepness"]["rise_width"] = [0.0, 1.0]  # log-uniform needs a positive range
    with pytest.raises(ValueError, match="positive"):
        sample_curve_params(arm, rng)
    arm = copy.deepcopy(cfg)
    arm["family"]["weights"] = {"rectified_logistic": -1.0, "logistic5": 2.0, "gp_warp": 0.0}
    with pytest.raises(ValueError, match="weights"):
        sample_curve_params(arm, rng)
    arm = copy.deepcopy(cfg)
    arm["recruitment_moment"]["weights"] = {k: 0.0 for k in arm["recruitment_moment"]["weights"]}
    with pytest.raises(ValueError, match="weights"):
        sample_curve_params(arm, rng)


def test_no_hbmep_or_jax_imports_under_the_package() -> None:
    pkg = os.path.dirname(axes.__file__)
    for name in os.listdir(pkg):
        if name.endswith(".py"):
            with open(os.path.join(pkg, name), encoding="utf-8") as fh:
                lines = [ln for ln in fh if ln.lstrip().startswith(("import ", "from "))]
            assert not [ln for ln in lines if "hbmep" in ln.split("#")[0] or "jax" in ln.split("#")[0]], name
