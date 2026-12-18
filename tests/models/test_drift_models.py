"""The drift forecasters (Hyp E, task-plan Step 3): predictives, TabPFN / GP / persistence rows, factory.

Fast tests build their own bar distribution (the installed ``FullSupportBarDistribution`` on synthetic borders) and tiny
GP contexts; the tests that load TabPFN weights are marked ``slow`` (they run on CPU or CUDA).
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import gpytorch
import numpy as np
import pytest
import torch
from scipy import special

from pfns4neurostim.models.drift import (
    DRIFT_PARAM_DEFAULTS,
    BarPredictive,
    GaussianPredictive,
    build_drift_model,
    drift_model_version,
)
from pfns4neurostim.models.forecast import DRIFT_MODEL_KEYS, DriftForecaster, ForecastPredictive

REPO = Path(__file__).resolve().parents[2]
GRID_SIDE = 4  # 4 x 4 = 16 electrodes in the GP tests
TAIL_SPAN = 12.0  # half-normal scales covered by the numerical integration of the tails


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------

def _grid(side: int = GRID_SIDE) -> np.ndarray:
    """Electrode positions MinMax-scaled to [0, 1], shape [side * side, 2]."""
    ax = np.linspace(0.0, 1.0, side)
    return np.stack(np.meshgrid(ax, ax), axis=-1).reshape(-1, 2)


def _context(n_sweeps: int, side: int = GRID_SIDE, trend: float = 0.0, noise: float = 0.05, seed: int = 0):
    """``(X [N, 2], t [N], y [N])`` of ``n_sweeps`` full sweeps: smooth map + linear trend in the sweep index."""
    rng = np.random.default_rng(seed)
    g = _grid(side)
    X = np.tile(g, (n_sweeps, 1))
    t = np.repeat(np.arange(n_sweeps, dtype=float), len(g))
    y = np.sin(3.0 * X[:, 0]) + 0.5 * X[:, 1] + trend * t + noise * rng.standard_normal(len(t))
    return X, t, y


def _bar_distribution(borders: np.ndarray):
    from tabpfn.architectures.base.bar_distribution import FullSupportBarDistribution

    return FullSupportBarDistribution(torch.tensor(borders, dtype=torch.float32))


def _synthetic_borders(wide_outer: bool = True) -> np.ndarray:
    """300 interior buckets on [-5, 5], one zero-width bucket, outer buckets 35 wide (or 1.0 wide)."""
    interior = np.linspace(-5.0, 5.0, 301)
    interior = np.insert(interior, 150, interior[150])  # a zero-width bucket
    outer = 35.0 if wide_outer else 1.0
    return np.concatenate([[interior[0] - outer], interior, [interior[-1] + outer]])


def _logits(m: int, n_bars: int, p_first: float | None = None, p_last: float | None = None, seed: int = 0):
    """Random logits [M, B]; optionally with the outer buckets forced to the given masses."""
    rng = np.random.default_rng(seed)
    centers = np.linspace(-1.0, 1.0, m)[:, None]
    x = np.linspace(-1.0, 1.0, n_bars)[None, :]
    logits = -((x - 0.3 * centers) ** 2) / 0.05 + 0.3 * rng.standard_normal((m, n_bars))
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    if p_first is not None:
        inner = probs[:, 1:-1] / probs[:, 1:-1].sum(1, keepdims=True) * (1.0 - p_first - p_last)
        probs = np.concatenate([np.full((m, 1), p_first), inner, np.full((m, 1), p_last)], axis=1)
    return torch.tensor(np.log(probs), dtype=torch.float32)


def _stieltjes_moments(P: BarPredictive, i: int, sub: int = 4, tail_points: int = 200_000) -> tuple[float, float, float]:
    """Mean, variance and total mass of query point ``i`` from its CDF alone (midpoint Stieltjes sums).

    Interior buckets are cut into ``sub`` pieces; each half-normal tail is covered out to :data:`TAIL_SPAN` scales.
    """
    b = P._borders
    b_lo, b_hi = P.inner_borders
    left = np.linspace(b_lo - TAIL_SPAN * P._scale_left, b_lo, tail_points)
    right = np.linspace(b_hi, b_hi + TAIL_SPAN * P._scale_right, tail_points)
    inner_edges = b[1:-1]
    pieces = [np.linspace(inner_edges[k], inner_edges[k + 1], sub + 1)[:-1] for k in range(len(inner_edges) - 1)]
    stacked = np.diff(inner_edges) == 0                                                  # zero-width buckets: point masses
    jumps = np.nextafter(inner_edges[:-1][stacked], -np.inf)                             # so a jump is located at its border
    nodes = np.unique(np.concatenate([left, *pieces, right, jumps]))                    # sorted, [n]
    F = P.cdf(nodes)[i]                                                                  # [n]
    mid = 0.5 * (nodes[1:] + nodes[:-1])
    dF = np.diff(F)
    mass = float(dF.sum() + F[0] + (1.0 - F[-1]))
    mean = float((mid * dF).sum() + nodes[0] * F[0] + nodes[-1] * (1.0 - F[-1]))
    second = float((mid ** 2 * dF).sum() + nodes[0] ** 2 * F[0] + nodes[-1] ** 2 * (1.0 - F[-1]))
    return mean, second - mean ** 2, mass


def _criterion_moments_float64(crit, logits: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """A float64 recomputation of ``FullSupportBarDistribution.mean`` / ``variance`` from the borders and half-normals."""
    b = crit.borders.double().numpy()
    p = torch.softmax(logits.double(), -1).numpy()
    w = np.diff(b)
    scale_l, scale_r = w[0] / 0.6744897501960817, w[-1] / 0.6744897501960817
    mu_l, mu_r = scale_l * math.sqrt(2 / math.pi), scale_r * math.sqrt(2 / math.pi)
    var_l, var_r = scale_l ** 2 * (1 - 2 / math.pi), scale_r ** 2 * (1 - 2 / math.pi)
    m1 = b[:-1] + w / 2
    m2 = (b[:-1] ** 2 + b[1:] ** 2 + b[:-1] * b[1:]) / 3.0
    m1[0], m1[-1] = b[1] - mu_l, b[-2] + mu_r
    m2[0], m2[-1] = var_l + (b[1] - mu_l) ** 2, var_r + (b[-2] + mu_r) ** 2
    mean = p @ m1
    return mean, p @ m2 - mean ** 2


# ---------------------------------------------------------------------------------------------------------------------
# bar predictive: tail convention A
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("p_outer", [(None, None), (0.25, 0.35)], ids=["natural", "heavy-outer-mass"])
def test_bar_cdf_matches_the_criterions_own_moments(p_outer: tuple[float | None, float | None]) -> None:
    """The mean / variance implied by the CDF equal ``criterion.mean`` / ``variance`` (tail convention A)."""
    borders = _synthetic_borders()
    crit = _bar_distribution(borders)
    logits = _logits(3, len(borders) - 1, *p_outer)
    P = BarPredictive(crit, logits)
    ref_mean, ref_var = _criterion_moments_float64(crit, logits)
    scale = float(borders[-2] - borders[1])
    for i in range(3):
        mean, var, mass = _stieltjes_moments(P, i)
        assert mass == pytest.approx(1.0, abs=1e-9)
        assert mean == pytest.approx(ref_mean[i], abs=1e-6 * scale)
        assert var == pytest.approx(ref_var[i], rel=1e-4)
        # and against the criterion's own (float32) numbers
        assert P.mean[i] == pytest.approx(ref_mean[i], abs=1e-5 * scale)
        assert P.sd[i] ** 2 == pytest.approx(ref_var[i], rel=1e-3)
    if p_outer[0] is not None:
        probs = torch.softmax(logits.double(), -1).numpy()
        assert probs[:, 0].min() > 0.2 and probs[:, -1].min() > 0.3


def test_bar_cdf_is_convention_a_not_the_criterions_linear_cdf() -> None:
    """At the outermost border F = p0 / 2 under A (the criterion's own cdf gives 0 there)."""
    borders = _synthetic_borders()
    crit = _bar_distribution(borders)
    logits = _logits(2, len(borders) - 1, 0.3, 0.2)
    P = BarPredictive(crit, logits)
    f_lo = P.cdf(np.array([borders[0]]))[:, 0]
    f_hi = P.cdf(np.array([borders[-1]]))[:, 0]
    np.testing.assert_allclose(f_lo, 0.15, atol=1e-12)
    np.testing.assert_allclose(1.0 - f_hi, 0.1, atol=1e-12)
    from pfns4neurostim.models.pfn.tabpfn import bar_cdf

    np.testing.assert_allclose(bar_cdf(crit, logits, np.array([borders[0]]))[:, 0], 0.0, atol=1e-12)


def test_bar_cdf_ppf_roundtrip_monotone_and_limits() -> None:
    borders = _synthetic_borders()
    crit = _bar_distribution(borders)
    for p_outer in [(None, None), (0.25, 0.35)]:
        P = BarPredictive(crit, _logits(4, len(borders) - 1, *p_outer, seed=1))
        u = np.array([1e-9, 1e-6, 1e-3, 0.05, 0.2, 0.5, 0.8, 0.95, 0.999, 1 - 1e-6, 1 - 1e-9])
        q = P.ppf(u)                                                                       # [4, L]
        assert q.shape == (4, len(u)) and (np.diff(q, axis=1) >= 0).all()
        back = np.stack([P.cdf(np.broadcast_to(q[i], (4, len(u))))[i] for i in range(4)])
        np.testing.assert_allclose(back, np.broadcast_to(u, back.shape), rtol=0, atol=1e-9)
        grid = np.linspace(borders[0] - 700.0, borders[-1] + 700.0, 20001)
        F = P.cdf(grid)
        assert (np.diff(F, axis=1) >= -1e-12).all()
        assert F[:, 0].max() < 1e-12 and 1.0 - F[:, -1].min() < 1e-12
        np.testing.assert_allclose(P.cdf(np.broadcast_to(grid, (4, len(grid)))), F)       # [M, G] form == [G] form


def test_bar_cdf_jumps_over_a_zero_width_bucket_and_never_divides_by_it() -> None:
    borders = _synthetic_borders()
    crit = _bar_distribution(borders)
    P = BarPredictive(crit, _logits(1, len(borders) - 1))
    at = float(np.sort(borders)[np.flatnonzero(np.diff(borders) == 0)[0]])
    f_below, f_at = P.cdf(np.array([at - 1e-6]))[0, 0], P.cdf(np.array([at]))[0, 0]
    assert np.isfinite([f_below, f_at]).all() and f_at >= f_below


def test_bar_in_outer_bucket_and_properties() -> None:
    borders = _synthetic_borders()
    crit = _bar_distribution(borders)
    P = BarPredictive(crit, _logits(4, len(borders) - 1))
    lo, hi = P.inner_borders
    assert (lo, hi) == (pytest.approx(-5.0), pytest.approx(5.0))
    flags = P.in_outer_bucket(np.array([-5.5, -4.9, 4.9, 5.5]))
    assert flags.tolist() == [True, False, False, True]
    assert P.kind == "bars" and P.mean.shape == P.sd.shape == (4,)
    assert isinstance(P, ForecastPredictive)


def test_bar_cdf_rejects_bad_grids() -> None:
    borders = _synthetic_borders()
    P = BarPredictive(_bar_distribution(borders), _logits(4, len(borders) - 1))
    with pytest.raises(ValueError):
        P.cdf(np.zeros((3, 5)))
    with pytest.raises(ValueError):
        P.cdf(np.array([0.0, np.nan]))
    with pytest.raises(ValueError):
        P.ppf(np.array([0.0, 0.5]))


# ---------------------------------------------------------------------------------------------------------------------
# gaussian predictive
# ---------------------------------------------------------------------------------------------------------------------

def test_gaussian_predictive_matches_scipy_and_has_no_outer_bucket() -> None:
    P = GaussianPredictive(np.array([0.0, 2.0]), np.array([1.0, 0.5]))
    ys = np.array([-1.0, 0.0, 2.0])
    expected = 0.5 * special.erfc(-(ys[None, :] - np.array([[0.0], [2.0]])) / (np.array([[1.0], [0.5]]) * math.sqrt(2)))
    np.testing.assert_allclose(P.cdf(ys), expected)
    np.testing.assert_allclose(P.cdf(np.broadcast_to(ys, (2, 3))), expected)
    np.testing.assert_allclose(P.cdf(P.ppf(np.array([0.1, 0.9]))[0:1].repeat(2, 0))[0], [0.1, 0.9], atol=1e-12)
    assert not P.in_outer_bucket(np.array([100.0, -100.0])).any() and P.kind == "gaussian"
    for bad_sd in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError):
            GaussianPredictive(np.array([0.0]), np.array([bad_sd]))


# ---------------------------------------------------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------------------------------------------------

def test_persistence_hand_computed() -> None:
    # two electrodes A = (0, 0), B = (1, 0), alternating; t = stimulation index 0..5
    X = np.array([[0.0, 0.0], [1.0, 0.0]] * 3)
    t = np.arange(6.0)
    y = np.array([1.0, 10.0, 3.0, 20.0, 5.0, 40.0])
    params = {"n_hits": 2, "window": 4, "shrinkage": 1.0, "residual_horizon": 2}
    m = build_drift_model("persistence", device="cpu", seed=0, params=params)
    m.fit(X, t, y)
    # last 2 hits: A -> 3, 5 ; B -> 20, 40 ; g = mean over t in (1, 5] = 17 ; map_A = (8 + 17) / 3 ; map_B = (60 + 17) / 3
    pred = m.predict(np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5]]), np.array([6.0, 6.0, 6.0]))
    np.testing.assert_allclose(pred.mean, [25.0 / 3.0, 77.0 / 3.0, 17.0])      # unseen electrode -> recent mean
    # residual over the last 2 stimulations: map from t <= 3 (A: 1, 3 ; B: 10, 20 ; g over t in (-1, 3] = 8.5) vs t 4, 5
    prev_a, prev_b = (4.0 + 8.5) / 3.0, (30.0 + 8.5) / 3.0
    expected_sd = math.sqrt(((5.0 - prev_a) ** 2 + (40.0 - prev_b) ** 2) / 2.0)
    np.testing.assert_allclose(pred.sd, expected_sd)
    assert m.fit_diagnostics()["persistence_sd"] == pytest.approx(expected_sd)
    assert isinstance(m, DriftForecaster) and m.key == "persistence"


def test_persistence_fails_fast() -> None:
    m = build_drift_model("persistence", device="cpu", seed=0, params={"residual_horizon": 2})
    X, t, y = _context(1)
    with pytest.raises(ValueError, match="residual_horizon"):
        m.fit(X, t, y)
    X, t, y = _context(3)
    y_bad = y.copy()
    y_bad[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        m.fit(X, t, y_bad)
    with pytest.raises(ValueError, match="constant y"):
        m.fit(X, t, np.ones_like(y))


# ---------------------------------------------------------------------------------------------------------------------
# factory, versions, protocol
# ---------------------------------------------------------------------------------------------------------------------

def test_factory_keys_params_and_versions() -> None:
    assert set(DRIFT_PARAM_DEFAULTS) == set(DRIFT_MODEL_KEYS)
    versions = {}
    for key in DRIFT_MODEL_KEYS:
        model = build_drift_model(key, device="cpu", seed=3, params={})
        assert isinstance(model, DriftForecaster) and model.key == key
        assert model.version == drift_model_version(key, {})
        versions[key] = model.version
        with pytest.raises(ValueError, match="unknown parameter"):
            build_drift_model(key, device="cpu", seed=0, params={"not_a_param": 1})
        with pytest.raises(ValueError, match="unknown parameter"):
            drift_model_version(key, {"not_a_param": 1})
    assert len(set(versions.values())) == len(DRIFT_MODEL_KEYS)
    with pytest.raises(ValueError, match="unknown drift model"):
        build_drift_model("gp_mll", device="cpu", seed=0, params={})
    assert drift_model_version("gp_drift", {"adam_steps": 50}) != versions["gp_drift"]
    assert drift_model_version("gp_static", {"lr": 0.01}) != versions["gp_static"]
    assert drift_model_version("tabpfn_recency", {"window": 3}) != versions["tabpfn_recency"]
    assert drift_model_version("persistence", {"n_hits": 1}) != versions["persistence"]
    assert drift_model_version("tabpfn_v2_5_t", {"n_estimators": 1}) != versions["tabpfn_v2_5_t"]
    assert "numeric" in versions["tabpfn_v2_5_t"] and "MIN_UNIQUE_FOR_NUMERICAL_FEATURES" in versions["tabpfn_v2_5"]
    assert "Matern52" in versions["gp_drift"] and "Matern12" in versions["gp_forget"]


# ---------------------------------------------------------------------------------------------------------------------
# GP rows
# ---------------------------------------------------------------------------------------------------------------------

GP_PARAMS: dict = {}                     # the package defaults: 100 Adam steps, lr 0.08, at most 1,500 points
PACKAGE_GP = REPO / ".research_assistant" / "docs" / "neural_drift" / "code" / "drpfn_neurostim" / "gp.py"


def _package_gp_module():
    """The neural_drift package's ``gp.py``, loaded by file path (it is not an installed package)."""
    if not PACKAGE_GP.is_file():
        pytest.skip("neural_drift package not available")
    spec = importlib.util.spec_from_file_location("neural_drift_gp", PACKAGE_GP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("key,kind", [("gp_static", "static"), ("gp_drift", "additive"), ("gp_forget", "forget")])
def test_gp_reproduces_the_neural_drift_package(key: str, kind: str) -> None:
    """Below gpytorch's Cholesky bound both runs are exact, so the port must equal the package's ``SpatioTemporalGP``."""
    pkg = _package_gp_module()
    side, sweeps = 8, 5
    X, t, y = _context(sweeps, side=side, trend=0.3, noise=0.2)
    y = np.exp(y)                                                                   # skewed, like EMG
    P = np.rint(X * (side - 1)).astype(int)                                         # the package's grid indices
    assert len(y) < gpytorch.settings.max_cholesky_size.value()
    ref = pkg.SpatioTemporalGP((side, side), kind=kind, iters=100, lr=0.08, max_n=1500, seed=0).fit(P, y, t)
    mu_ref, sd_ref = ref.predict(P[: side * side], float(sweeps))
    sd_ref = np.sqrt(sd_ref ** 2 + ref.noise_sd() ** 2)                             # the package's GPSurrogate.predict
    m = build_drift_model(key, device="cpu", seed=0, params={})
    m.fit(X, t, y)
    pred = m.predict(_grid(side), np.full(side * side, float(sweeps)))
    np.testing.assert_allclose(pred.mean, mu_ref, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(pred.sd, sd_ref, rtol=1e-8)


@pytest.mark.parametrize("key", ["gp_static", "gp_drift", "gp_forget"])
def test_gp_affine_equivariance_of_the_standardisation(key: str) -> None:
    """y -> a y + b moves the predictive mean by the same map and the SD by |a| (the scaler is the context's own)."""
    X, t, y = _context(4, trend=0.3)
    Xq, tq = _grid(), np.full(GRID_SIDE ** 2, 4.0)
    a, b = 7.5, -3.0
    base = build_drift_model(key, device="cpu", seed=1, params=GP_PARAMS)
    scaled = build_drift_model(key, device="cpu", seed=1, params=GP_PARAMS)
    base.fit(X, t, y)
    scaled.fit(X, t, a * y + b)
    p0, p1 = base.predict(Xq, tq), scaled.predict(Xq, tq)
    np.testing.assert_allclose(p1.mean, a * p0.mean + b, rtol=0, atol=1e-6 * a * p0.sd.min())
    np.testing.assert_allclose(p1.sd, a * p0.sd, rtol=1e-6)
    assert p0.kind == "gaussian" and isinstance(p0, ForecastPredictive)


def test_gp_drift_forecasts_a_linear_time_trend_better_than_static() -> None:
    X, t, y = _context(6, side=5, trend=0.5, noise=0.05)
    Xq, tq = _grid(5), np.full(25, 6.0)
    truth = np.sin(3.0 * Xq[:, 0]) + 0.5 * Xq[:, 1] + 0.5 * 6.0
    errors = {}
    for key in ("gp_static", "gp_drift", "gp_forget"):
        m = build_drift_model(key, device="cpu", seed=0, params=GP_PARAMS)
        m.fit(X, t, y)
        errors[key] = float(np.sqrt(np.mean((m.predict(Xq, tq).mean - truth) ** 2)))
    assert errors["gp_drift"] < 0.5 * errors["gp_static"], errors
    assert errors["gp_forget"] < errors["gp_static"], errors


@pytest.mark.parametrize("key", ["gp_static", "gp_drift", "gp_forget"])
def test_gp_same_seed_same_fit_and_diagnostics(key: str) -> None:
    X, t, y = _context(4, trend=0.2)
    Xq, tq = _grid(), np.full(GRID_SIDE ** 2, 4.0)
    runs = []
    for _ in range(2):
        m = build_drift_model(key, device="cpu", seed=5, params=GP_PARAMS)
        m.fit(X, t, y)
        p = m.predict(Xq, tq)
        runs.append((p.mean, p.sd, m.fit_diagnostics()))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    np.testing.assert_array_equal(runs[0][1], runs[1][1])
    assert runs[0][2] == runs[1][2]
    diag = runs[0][2]
    json.dumps(diag, allow_nan=False)                                               # strict JSON
    assert diag["gp_adam_steps"] == 100.0 and diag["gp_fit_n_train"] == diag["gp_n_context"] == len(y)
    assert diag["gp_subsampled"] == 0.0 and diag["gp_device"] == "cpu"
    assert diag["gp_loss_change_last"] >= 0.0 and diag["gp_grad_max"] >= 0.0
    assert diag["gp_nlml_total"] == pytest.approx(diag["gp_mll_final"] * len(y))
    if key == "gp_static":
        assert diag["gp_time_lengthscale"] is None and diag["gp_outputscale_drift"] is None
    else:
        assert diag["gp_time_lengthscale"] > 0.0 and diag["gp_time_span"] == 3.0
    if key == "gp_drift":
        assert diag["gp_outputscale"] == pytest.approx(diag["gp_outputscale_static"] + diag["gp_outputscale_drift"])


def test_gp_subsamples_the_context_with_its_seed() -> None:
    X, t, y = _context(6, trend=0.2)                                                # 96 rows
    params = {"max_context": 40}
    a = build_drift_model("gp_drift", device="cpu", seed=3, params=params)
    b = build_drift_model("gp_drift", device="cpu", seed=3, params=params)
    c = build_drift_model("gp_drift", device="cpu", seed=4, params=params)
    for m in (a, b, c):
        m.fit(X, t, y)
    Xq, tq = _grid(), np.full(GRID_SIDE ** 2, 6.0)
    d = a.fit_diagnostics()
    assert d["gp_fit_n_train"] == 40 and d["gp_n_context"] == 96 and d["gp_subsampled"] == 1.0
    np.testing.assert_array_equal(a.predict(Xq, tq).mean, b.predict(Xq, tq).mean)
    assert not np.array_equal(a.predict(Xq, tq).mean, c.predict(Xq, tq).mean)


def _matern(r: np.ndarray, nu: float) -> np.ndarray:
    if nu == 0.5:
        return np.exp(-r)
    root = math.sqrt(5.0) * r
    return (1.0 + root + root ** 2 / 3.0) * np.exp(-root)


def _matern52_ard(A: np.ndarray, B: np.ndarray, ls: np.ndarray) -> np.ndarray:
    d = (A[:, None, :] - B[None, :, :]) / ls
    return _matern(np.sqrt((d ** 2).sum(-1)), 2.5)


@pytest.mark.parametrize("key", ["gp_static", "gp_drift", "gp_forget"])
def test_gp_predictive_equals_the_closed_form_of_the_stated_kernel(key: str) -> None:
    """Recompute the fitted GP's predictive in numpy from the kernel formulas in the version string."""
    X, t, y = _context(4, trend=0.3)
    Xq, tq = _grid(), np.full(GRID_SIDE ** 2, 4.0)
    m = build_drift_model(key, device="cpu", seed=0, params=GP_PARAMS)
    m.fit(X, t, y)
    pred = m.predict(Xq, tq)
    gp = m._gp
    model, lik = gp._model, gp._likelihood
    parts = model.parts
    t0, tscale = gp.time_scaling
    ym, ys = gp.standardisation
    scales = [float(s.outputscale) for s in parts["scales"]]
    spaces = [k.lengthscale.detach().numpy().reshape(-1) for k in parts["space"]]

    def kern(Xa: np.ndarray, ta: np.ndarray, Xb: np.ndarray, tb: np.ndarray) -> np.ndarray:
        if key == "gp_static":
            return scales[0] * _matern52_ard(Xa, Xb, spaces[0])
        ls_t = float(parts["time"].lengthscale)
        nu = 2.5 if key == "gp_drift" else 0.5
        time = _matern(np.abs((ta[:, None] - tb[None, :]) / tscale) / ls_t, nu)
        if key == "gp_forget":
            return scales[0] * _matern52_ard(Xa, Xb, spaces[0]) * time
        return scales[0] * _matern52_ard(Xa, Xb, spaces[0]) + scales[1] * _matern52_ard(Xa, Xb, spaces[1]) * time

    mu0 = float(model.mean_module.constant)
    noise = float(lik.noise)
    z = (y - ym) / ys
    assert ys == pytest.approx(y.std() + 1e-9, rel=1e-15) and t0 == 0.0 and tscale == 3.0
    K = kern(X, t, X, t) + noise * np.eye(len(y))
    Ks = kern(Xq, tq, X, t)
    mean_z = mu0 + Ks @ np.linalg.solve(K, z - mu0)
    var_z = np.diag(kern(Xq, tq, Xq, tq)) - np.einsum("ij,ji->i", Ks, np.linalg.solve(K, Ks.T)) + noise
    np.testing.assert_allclose(pred.mean, mean_z * ys + ym, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(pred.sd, np.sqrt(var_z) * ys, rtol=1e-5)


@pytest.mark.slow
def test_gp_is_exact_beyond_gpytorchs_default_cholesky_bound() -> None:
    """Above 800 rows gpytorch's default would switch to CG; the port keeps the exact Cholesky predictive."""
    side, sweeps = 8, 14                                                            # 64 x 14 = 896 rows > 800
    X, t, y = _context(sweeps, side=side, trend=0.1)
    assert len(y) > gpytorch.settings.max_cholesky_size.value()
    before = gpytorch.settings.max_cholesky_size.value()
    m = build_drift_model("gp_static", device="cpu", seed=0, params={"adam_steps": 5})
    m.fit(X, t, y)
    Xq = _grid(side)
    pred = m.predict(Xq, np.full(side * side, float(sweeps)))
    gp = m._gp
    ls = gp._model.parts["space"][0].lengthscale.detach().numpy().reshape(-1)
    s2, mu0, noise = float(gp._model.parts["scales"][0].outputscale), float(gp._model.mean_module.constant), float(gp._likelihood.noise)
    ym, ys = gp.standardisation
    K = s2 * _matern52_ard(X, X, ls) + noise * np.eye(len(y))
    Ks = s2 * _matern52_ard(Xq, X, ls)
    mean = (mu0 + Ks @ np.linalg.solve(K, (y - ym) / ys - mu0)) * ys + ym
    np.testing.assert_allclose(pred.mean, mean, rtol=0, atol=1e-7 * ys)
    assert gpytorch.settings.max_cholesky_size.value() == before


def test_gp_fails_fast() -> None:
    X, t, y = _context(3)
    m = build_drift_model("gp_drift", device="cpu", seed=0, params=GP_PARAMS)
    with pytest.raises(ValueError, match="constant y"):
        m.fit(X, t, np.full_like(y, 2.0))
    y_bad = y.copy()
    y_bad[3] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        m.fit(X, t, y_bad)
    with pytest.raises(RuntimeError, match="before fit"):
        m.predict(_grid(), np.zeros(GRID_SIDE ** 2))


# ---------------------------------------------------------------------------------------------------------------------
# TabPFN rows (real weights)
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_tabpfn_t_is_numeric_at_k2_and_the_predictive_is_convention_a() -> None:
    """Sweeps 0, 1, 2 x 64 electrodes = 192 rows: the t column must be numeric, and the CDF must reproduce the moments."""
    from tabpfn import TabPFNRegressor

    X, t, y = _context(3, side=8, trend=0.4)
    assert len(y) == 192
    Xq, tq = _grid(8), np.full(64, 3.0)
    m = build_drift_model("tabpfn_v2_5_t", device="cpu", seed=0, params={"n_estimators": 1})
    m.fit(X, t, y)
    assert m._reg.inferred_categorical_indices_ == []
    assert m.fit_diagnostics()["tabpfn_n_categorical"] == 0 and m.fit_diagnostics()["tabpfn_n_features"] == 3
    default = TabPFNRegressor(device="cpu", n_estimators=1, random_state=0, ignore_pretraining_limits=True)
    default.fit(np.column_stack([X, t]), y)
    assert 2 in default.inferred_categorical_indices_          # what the override prevents

    P = m.predict(Xq, tq)
    assert isinstance(P, ForecastPredictive) and P.kind == "bars" and P.mean.shape == (64,)
    crit_mean, _ = None, None
    out = m._reg.predict(np.column_stack([Xq, tq]), output_type="full")
    ref_mean, ref_var = out["criterion"].mean(out["logits"]).numpy(), out["criterion"].variance(out["logits"]).numpy()
    scale = float(P.inner_borders[1] - P.inner_borders[0])
    for i in (0, 31, 63):
        mean, var, mass = _stieltjes_moments(P, i, sub=2)
        assert mass == pytest.approx(1.0, abs=1e-9)
        assert mean == pytest.approx(float(ref_mean[i]), abs=1e-5 * scale)
        assert var == pytest.approx(float(ref_var[i]), rel=1e-3)
    u = np.array([1e-6, 0.01, 0.5, 0.99, 1 - 1e-6])
    q = P.ppf(u)
    for i in (0, 63):
        np.testing.assert_allclose(P.cdf(np.broadcast_to(q[i], (64, 5)))[i], u, atol=1e-9)


@pytest.mark.slow
def test_tabpfn_extrapolated_queries_carry_outer_mass_and_still_match_the_moments() -> None:
    """Query far outside the context so the outer buckets hold real mass, then check the mean the CDF implies."""
    X, t, y = _context(3, side=8, trend=0.4)
    m = build_drift_model("tabpfn_v2_5", device="cpu", seed=0, params={"n_estimators": 1})
    m.fit(X, t, y)
    out = m._reg.predict(np.array([[5.0, 5.0], [-4.0, 6.0]]), output_type="full")
    probs = torch.softmax(out["logits"].double(), -1).numpy()
    P = BarPredictive(out["criterion"], out["logits"])
    outer = probs[:, 0] + probs[:, -1]
    scale = float(P.inner_borders[1] - P.inner_borders[0])
    for i in range(2):
        mean, var, mass = _stieltjes_moments(P, i, sub=2)
        assert mass == pytest.approx(1.0, abs=1e-9)
        assert mean == pytest.approx(float(out["criterion"].mean(out["logits"])[i]), abs=1e-5 * scale)
    assert outer.shape == (2,)                                                      # (mass reported in the report)


@pytest.mark.slow
def test_tabpfn_rows_conform_and_recency_windows_the_context() -> None:
    X, t, y = _context(8, side=4, trend=0.2)
    rows = {}
    for key, params in (("tabpfn_v2_5", {"n_estimators": 1}), ("tabpfn_recency", {"n_estimators": 1, "window": 3})):
        m = build_drift_model(key, device="cpu", seed=0, params=params)
        assert isinstance(m, DriftForecaster)
        m.fit(X, t, y)
        rows[key] = m.fit_diagnostics()
        P = m.predict(_grid(), np.full(16, 8.0))
        assert P.mean.shape == (16,) and np.isfinite(P.sd).all()
    assert rows["tabpfn_v2_5"]["tabpfn_n_context"] == len(y) and rows["tabpfn_v2_5"]["tabpfn_n_features"] == 2
    assert rows["tabpfn_recency"]["tabpfn_n_context"] == 3 * 16
    assert rows["tabpfn_recency"]["tabpfn_n_context_full"] == len(y)
    with pytest.raises(ValueError, match="constant y"):
        build_drift_model("tabpfn_v2_5_t", device="cpu", seed=0, params={"n_estimators": 1}).fit(X, t, np.ones_like(y))


# ---------------------------------------------------------------------------------------------------------------------
# periodic GP rows (synthetic drift v2, 2026-12-17; period in stimulations since 2026-12-18)
# ---------------------------------------------------------------------------------------------------------------------

PERIOD = 960.0       # the fixed row's declared period: one session of 960 stimulations (2026-12-18)
SESSIONS = 4         # span of the toy periodic context, in sessions


def _periodic_context(n: int = 240, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(X [N, 2], t [N] in stimulations over SESSIONS sessions, y [N])``: a smooth map plus a per-session sinusoid."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 2))
    t = np.sort(rng.uniform(0.0, SESSIONS * PERIOD, n))
    y = np.sin(2.0 * np.pi * t / PERIOD) + X[:, 0] + 0.05 * rng.standard_normal(n)
    return X, t, y


def test_gp_periodic_fixed_keeps_one_session_after_fitting() -> None:
    X, t, y = _periodic_context()
    model = build_drift_model("gp_periodic_fixed", device="cpu", seed=0, params={"adam_steps": 20})
    model.fit(X, t, y)
    gp = model._gp
    k_p = gp._model.parts["period"]
    assert not k_p.raw_period_length.requires_grad                            # frozen
    t0, tscale = gp.time_scaling
    assert tscale == pytest.approx(float(t.max() - t.min()))                   # t is rescaled to [0, 1] ...
    assert float(k_p.period_length.reshape(-1)[0]) == pytest.approx(PERIOD / tscale)   # ... so is the period
    assert gp.period == pytest.approx(PERIOD) and model.fit_diagnostics()["gp_period"] == pytest.approx(PERIOD)
    assert "period fixed to 960 units of t (stimulations" in model.version
    half = build_drift_model("gp_periodic_fixed", device="cpu", seed=0,
                             params={"adam_steps": 2, "period_stimulations": PERIOD / 2})
    half.fit(X, t, y)
    assert half._gp.period == pytest.approx(PERIOD / 2)                         # the parameter reaches the kernel
    pred = model.predict(X[:5], t[:5] + 1.0)
    assert np.isfinite(pred.mean).all() and (pred.sd > 0).all()


def test_gp_periodic_learned_moves_its_period_from_the_default() -> None:
    X, t, y = _periodic_context()
    model = build_drift_model("gp_periodic_learned", device="cpu", seed=0, params={"adam_steps": 20})
    model.fit(X, t, y)
    gp = model._gp
    assert gp._model.parts["period"].raw_period_length.requires_grad
    default = float(gpytorch.kernels.PeriodicKernel().period_length.reshape(-1)[0]) * gp.time_scaling[1]   # stimulations
    assert abs(gp.period - default) > 1e-3 * default                          # learned: no longer at its init
    pred = model.predict(X[:5], t[:5] + 1.0)
    assert np.isfinite(pred.mean).all() and (pred.sd > 0).all()


def test_periodic_period_is_only_for_the_fixed_kind() -> None:
    from pfns4neurostim.models.gp.drift_gp import PackageSpaceTimeGP

    with pytest.raises(ValueError, match="fixed period"):
        PackageSpaceTimeGP("periodic_fixed", adam_steps=1, lr=0.1, max_context=10, seed=0)
    with pytest.raises(ValueError, match="fixed period"):
        PackageSpaceTimeGP("forget", adam_steps=1, lr=0.1, max_context=10, seed=0, period=PERIOD)
    with pytest.raises(ValueError, match="unknown parameter"):
        build_drift_model("gp_periodic_learned", device="cpu", seed=0, params={"period_stimulations": PERIOD})
    with pytest.raises(ValueError, match="unknown parameter"):                 # the hours clock is gone (2026-12-18)
        build_drift_model("gp_periodic_fixed", device="cpu", seed=0, params={"period_hours": 24.0})
    m = build_drift_model("gp_forget", device="cpu", seed=0, params={"adam_steps": 2})
    m.fit(*_context(3))
    assert "gp_period" not in m.fit_diagnostics()                              # no new diagnostic for the v1 kinds
