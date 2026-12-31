"""Recruitment-curve families: parity with ``hbmep.functional`` and recovery of the generator's parameters (plan Step 2).

Parity is against ``tests/data/fixtures/hbmep_functional_parity.npz`` (made once in ``pfns4neurostim-hbmep`` by
``scripts/make_hbmep_parity_fixture.py``); ``hbmep`` is never imported here.
"""
from __future__ import annotations

import copy
import os
from typing import Any

import numpy as np
import pytest
import yaml
from scipy.optimize import brentq

from pfns4neurostim.data.recruitment_prior import families as fam
from pfns4neurostim.data.recruitment_prior.axes import build_curve, sample_curve_params

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CFG = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")
_FIXTURE = os.path.join(_ROOT, "tests", "data", "fixtures", "hbmep_functional_parity.npz")

#: Parity with the library (never loosened).
PARITY_ATOL = 1e-10
#: Declared tolerance for recovering s (mu(s) = g + h/2) and the rise-width levels; the rectifier smoothing at eps =
#: 1e-3 moves the half-maximal intensity by exp(-h / (2 eps / ln 2)), far below this.
RECOVERY_ATOL = 1e-8
FRACTIONS = (0.1, 0.9)


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    with open(_CFG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def fx() -> dict[str, np.ndarray]:
    with np.load(_FIXTURE) as data:
        return {k: data[k] for k in data.files}


# ----------------------------------------------------------------------------------------------------------------------
# Parity with hbmep.functional
# ----------------------------------------------------------------------------------------------------------------------
def _loop(fx: dict[str, np.ndarray], fn: Any, key: str, v_key: str | None, eps: float | None = None) -> None:
    n_sets = fx["x"].shape[0]
    worst = 0.0
    for i in range(n_sets):
        args = [fx[k][i] for k in ("a", "b", "g", "h")]
        args = [float(a) for a in args]
        if v_key is not None:
            args.append(float(fx[v_key][i]))
        if eps is not None:
            args.append(eps)
        got = fn(fx["x"][i], *args)
        worst = max(worst, float(np.max(np.abs(got - fx[key][i]))))
    assert worst <= PARITY_ATOL, f"{key}: max abs deviation {worst:.3e} > {PARITY_ATOL:.0e}"


def test_fixture_covers_extremes(fx: dict[str, np.ndarray]) -> None:
    assert fx["b"].max() >= 1e4 and fx["b"].min() <= 0.1
    assert fx["v5"].min() <= 0.05 and fx["v5"].max() >= 10
    assert (fx["v_rect"] / fx["h"]).min() <= 0.02 and (fx["v_rect"] / fx["h"]).max() >= 10


def test_rectified_logistic_matches_hbmep_smooth_rectifier(fx: dict[str, np.ndarray]) -> None:
    _loop(fx, fam.rectified_logistic, "rect_eps", "v_rect", eps=float(fx["eps"]))


def test_rectified_logistic_matches_hbmep_hard_rectifier(fx: dict[str, np.ndarray]) -> None:
    _loop(fx, fam.rectified_logistic, "rect_hard", "v_rect", eps=0.0)


def test_logistic5_matches_hbmep(fx: dict[str, np.ndarray]) -> None:
    _loop(fx, fam.logistic5, "logistic5", "v5")


def test_logistic4_matches_hbmep(fx: dict[str, np.ndarray]) -> None:
    _loop(fx, fam.logistic4, "logistic4", None)


def test_threshold_helpers_match_hbmep_util(fx: dict[str, np.ndarray]) -> None:
    for i in range(fx["x"].shape[0]):
        a, b, g, h, v = (float(fx[k][i]) for k in ("a", "b", "g", "h", "v_rect"))
        assert abs(fam.get_threshold(a, b, g, h, v) - fx["get_threshold"][i]) <= PARITY_ATOL
        assert abs(fam.get_inflection(a, b, g, h, v) - fx["get_inflection"][i]) <= PARITY_ATOL
        assert abs(fam.threshold_inflection_delta(a, b, h, v) - fx["threshold_inflection_delta"][i]) <= PARITY_ATOL


def test_logistic5_with_v1_is_logistic4() -> None:
    x = np.linspace(-0.5, 1.5, 50)
    np.testing.assert_allclose(fam.logistic5(x, 0.4, 7.0, 0.1, 2.0, 1.0), fam.logistic4(x, 0.4, 7.0, 0.1, 2.0),
                               atol=1e-14, rtol=0)


# ----------------------------------------------------------------------------------------------------------------------
# Closed-form solves
# ----------------------------------------------------------------------------------------------------------------------
def _crossing(mu: Any, target: float, centre: float) -> float:
    """Intensity where the monotone curve ``mu`` reaches ``target`` (root-find, independent of the closed form)."""
    return float(brentq(lambda t: float(mu(np.array([t]))[0]) - target, centre - 20.0, centre + 20.0, xtol=1e-13))


def _sampled(cfg: dict[str, Any], family: str, n: int, seed: int = 0) -> list[Any]:
    cfg = copy.deepcopy(cfg)
    cfg["family"]["weights"] = {name: float(name == family) for name in cfg["family"]["weights"]}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        p = sample_curve_params(cfg, rng)
        out.append((p, build_curve(p, cfg, rng)))
    return out


@pytest.mark.parametrize("family", ["rectified_logistic", "logistic5"])
def test_half_maximal_intensity_is_recovered(cfg: dict[str, Any], family: str) -> None:
    """mu(s) = g + h / 2 for every sampled curve (paper Eq. 4.1.6 for the rectified-logistic)."""
    for p, curve in _sampled(cfg, family, 300):
        mu_s = float(curve(np.array([p.s50]))[0])
        assert abs(mu_s - (p.offset + p.rise / 2)) <= RECOVERY_ATOL, p.knobs()
        assert curve.s50 == p.s50


@pytest.mark.parametrize("family", ["rectified_logistic", "logistic5"])
def test_rise_width_is_recovered(cfg: dict[str, Any], family: str) -> None:
    """The 10 -> 90 % distance of the evaluated curve equals the sampled width (root-found, not the closed form)."""
    for p, curve in _sampled(cfg, family, 100, seed=1):
        low = _crossing(curve, p.offset + FRACTIONS[0] * p.rise, p.s50)
        high = _crossing(curve, p.offset + FRACTIONS[1] * p.rise, p.s50)
        assert abs((high - low) - p.rise_width) <= 1e-6 * max(1.0, p.rise_width), p.knobs()


def test_threshold_convention(cfg: dict[str, Any]) -> None:
    """Rect.-logistic: the library's ``a``; logistic-5: where the rise reaches ``rise_fractions[0]``."""
    for p, curve in _sampled(cfg, "rectified_logistic", 50):
        assert curve.threshold == curve.native_params()["a"] == pytest.approx(p.threshold, abs=1e-12)
        # the rectified argument vanishes at the threshold: mu = g + smooth_max(0) = g + eps (rise units)
        z = float(curve(np.array([curve.threshold]))[0]) - p.offset
        assert z == pytest.approx(curve.native_params()["eps"] * p.rise, rel=1e-6)
    for p, curve in _sampled(cfg, "logistic5", 50):
        at_thr = float(curve(np.array([p.threshold]))[0])
        assert at_thr == pytest.approx(p.offset + FRACTIONS[0] * p.rise, abs=1e-9)
        assert curve.threshold == pytest.approx(p.threshold, abs=1e-12)


@pytest.mark.parametrize("family", ["rectified_logistic", "logistic5"])
def test_threshold_and_s50_conversions_are_inverse(family: str) -> None:
    spec = fam.get_family(family)
    extras = {"inflection": 0.3} if family == "rectified_logistic" else {"asymmetry": 2.5}
    for s50 in (-0.3, 0.2, 0.7, 1.3):
        thr = spec.threshold_from_s50(s50, 0.15, 1.0, extras, FRACTIONS, {})
        assert thr < s50
        assert spec.s50_from_threshold(thr, 0.15, 1.0, extras, FRACTIONS, {}) == pytest.approx(s50, abs=1e-12)


def test_raw_mode_eps_is_in_rise_units(cfg: dict[str, Any]) -> None:
    """A rise of 1e-3 must not be flattened by the absolute eps = 1e-3 of the library: eps scales with h."""
    cfg = copy.deepcopy(cfg)
    cfg["magnitude"]["weights"] = {"normalised": 0.0, "raw": 1.0}
    cfg["family"]["weights"] = {"rectified_logistic": 1.0, "logistic5": 0.0, "gp_warp": 0.0}
    rng = np.random.default_rng(3)
    for _ in range(100):
        p = sample_curve_params(cfg, rng)
        curve = build_curve(p, cfg, rng)
        assert abs(float(curve(np.array([p.s50]))[0]) - (p.offset + p.rise / 2)) <= RECOVERY_ATOL * p.rise


# ----------------------------------------------------------------------------------------------------------------------
# Registry and fail-fast
# ----------------------------------------------------------------------------------------------------------------------
def test_registry_holds_the_three_families() -> None:
    """The two logistic families and, since generator version 2 (plan Step 10), the Gaussian-process warp."""
    assert set(fam.FAMILIES) == {"rectified_logistic", "logistic5", "gp_warp"}
    assert not hasattr(fam, "DEFERRED_FAMILIES")
    with pytest.raises(ValueError, match="unknown family"):
        fam.get_family("no_such_family")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_parameters_raise(bad: float) -> None:
    x = np.linspace(0, 1, 5)
    with pytest.raises(ValueError, match="finite"):
        fam.rectified_logistic(x, bad, 5.0, 0.0, 1.0, 0.5, 1e-3)
    with pytest.raises(ValueError, match="finite"):
        fam.logistic5(x, 0.5, bad, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        fam.logistic4(np.array([0.0, bad]), 0.5, 5.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        fam.rectified_logistic_growth(bad, 1.0, 0.5, FRACTIONS)
    with pytest.raises(ValueError, match="finite"):
        fam.logistic5_growth(0.1, bad, FRACTIONS)


def test_invalid_parameters_raise() -> None:
    x = np.linspace(0, 1, 5)
    with pytest.raises(ValueError, match="h must be > 0"):
        fam.rectified_logistic(x, 0.5, 5.0, 0.0, 0.0, 0.5)
    with pytest.raises(ValueError, match="eps"):
        fam.rectified_logistic(x, 0.5, 5.0, 0.0, 1.0, 0.5, -1.0)
    with pytest.raises(ValueError, match="rise_fractions"):
        fam.logistic5_growth(0.1, 1.0, (0.9, 0.1))
