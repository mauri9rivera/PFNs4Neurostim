"""Forecast scores (drift track): CRPS closed form vs quantile route, causal-bin log score, PIT."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from pfns4neurostim.evaluation import forecast_scores as fs


class GaussianPredictive:
    """Gaussian predictive implementing the ForecastPredictive protocol."""

    kind = "gaussian"

    def __init__(self, mean: np.ndarray, sd: np.ndarray) -> None:
        self._mean, self._sd = np.asarray(mean, float), np.asarray(sd, float)

    @property
    def mean(self) -> np.ndarray:
        return self._mean

    @property
    def sd(self) -> np.ndarray:
        return self._sd

    def cdf(self, ys: np.ndarray) -> np.ndarray:
        ys = np.asarray(ys, float)
        ys = np.broadcast_to(ys, (self._mean.size, ys.shape[-1])) if ys.ndim == 1 else ys
        return norm.cdf(ys, self._mean[:, None], self._sd[:, None])

    def ppf(self, u: np.ndarray) -> np.ndarray:
        return norm.ppf(np.asarray(u, float)[None, :], self._mean[:, None], self._sd[:, None])

    def in_outer_bucket(self, y: np.ndarray) -> np.ndarray:
        return np.zeros(self._mean.size, dtype=bool)


class BarsPredictive:
    """Piecewise-uniform (bar-distribution) predictive on shared edges: bounded, exact cdf and ppf."""

    kind = "bars"

    def __init__(self, edges: np.ndarray, probs: np.ndarray) -> None:
        self.edges = np.asarray(edges, float)                      # [B+1]
        self.probs = np.asarray(probs, float)                      # [M, B]
        self.cum = np.concatenate([np.zeros((self.probs.shape[0], 1)), np.cumsum(self.probs, 1)], 1)  # [M, B+1]

    @property
    def mean(self) -> np.ndarray:
        return (self.probs * 0.5 * (self.edges[:-1] + self.edges[1:])[None, :]).sum(1)

    @property
    def sd(self) -> np.ndarray:
        mid = 0.5 * (self.edges[:-1] + self.edges[1:])
        w = np.diff(self.edges)
        second = (self.probs * (mid ** 2 + w ** 2 / 12.0)[None, :]).sum(1)
        return np.sqrt(second - self.mean ** 2)

    def cdf(self, ys: np.ndarray) -> np.ndarray:
        ys = np.asarray(ys, float)
        ys = np.broadcast_to(ys, (self.cum.shape[0], ys.shape[-1])) if ys.ndim == 1 else ys
        return np.stack([np.interp(ys[m], self.edges, self.cum[m]) for m in range(ys.shape[0])])

    def ppf(self, u: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(np.asarray(u, float), self.cum[m], self.edges) for m in range(self.cum.shape[0])])

    def in_outer_bucket(self, y: np.ndarray) -> np.ndarray:
        return np.zeros(self.cum.shape[0], dtype=bool)


def test_gaussian_crps_matches_known_value() -> None:
    """CRPS(N(0, 1), 0) = (sqrt(2) - 1) / sqrt(pi)."""
    out = fs.crps_gaussian(np.array([0.0]), np.array([1.0]), np.array([0.0]))
    assert out[0] == pytest.approx((np.sqrt(2.0) - 1.0) / np.sqrt(np.pi), rel=1e-12)


def test_gaussian_crps_zero_sd_is_absolute_error() -> None:
    out = fs.crps_gaussian(np.array([1.0, 2.0]), np.array([0.0, 1.0]), np.array([3.0, 2.0]))
    assert out[0] == pytest.approx(2.0)
    assert out[1] == pytest.approx((np.sqrt(2.0) - 1.0) / np.sqrt(np.pi))


def test_gaussian_crps_rejects_negative_sd_and_nan() -> None:
    with pytest.raises(RuntimeError):
        fs.crps_gaussian(np.array([0.0]), np.array([-1.0]), np.array([0.0]))
    with pytest.raises(RuntimeError):
        fs.crps_gaussian(np.array([np.nan]), np.array([1.0]), np.array([0.0]))


def test_quantile_route_on_a_gaussian_matches_closed_form() -> None:
    """Midpoint quantile integral with 1000 levels agrees with the closed form to 1e-3 relative (incl. tail points)."""
    mean, sd = np.array([0.0, 1.0, -2.0, 0.5]), np.array([1.0, 0.3, 2.0, 0.05])
    y = np.array([0.2, 2.5, -2.0, 3.0])
    pred = GaussianPredictive(mean, sd)
    exact = fs.crps_gaussian(mean, sd, y)
    approx = fs.crps_quantile(pred, y, 1000)
    np.testing.assert_allclose(approx, exact, rtol=1e-3)
    # the quantile route is a real integral: refining the grid reduces the error
    err_coarse = np.abs(fs.crps_quantile(pred, y, 100) - exact)
    err_fine = np.abs(fs.crps_quantile(pred, y, 1000) - exact)
    assert (err_fine <= err_coarse + 1e-12).all()


def test_crps_dispatch_by_kind() -> None:
    pred = GaussianPredictive(np.array([0.0]), np.array([1.0]))
    y = np.array([0.7])
    assert fs.crps(pred, y, 1000)[0] == pytest.approx(fs.crps_gaussian(pred.mean, pred.sd, y)[0])
    pred.kind = "weird"  # type: ignore[assignment]
    with pytest.raises(ValueError):
        fs.crps(pred, y, 1000)


def test_bounded_bars_crps_matches_cdf_grid_integral() -> None:
    """For a bounded mixture of bars the quantile route equals int (F(x) - 1{x >= y})^2 dx on a fine x grid."""
    edges = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    probs = np.array([[0.1, 0.4, 0.3, 0.2], [0.7, 0.1, 0.1, 0.1]])
    pred = BarsPredictive(edges, probs)
    y = np.array([1.3, 0.2])
    x = np.linspace(-1.0, 5.0, 600001)
    F = pred.cdf(x)                                                    # [2, G]
    step = (x[None, :] >= y[:, None]).astype(float)
    ref = np.trapz((F - step) ** 2, x, axis=1)
    np.testing.assert_allclose(fs.crps(pred, y, 2000), ref, rtol=2e-4)


def test_crps_propagates_perfect_forecast_ordering() -> None:
    """A sharper forecast centred on the truth scores lower than a wide one."""
    y = np.array([1.0])
    sharp = fs.crps(GaussianPredictive(np.array([1.0]), np.array([0.1])), y, 100)
    wide = fs.crps(GaussianPredictive(np.array([1.0]), np.array([2.0])), y, 100)
    assert sharp < wide


def test_pit_of_gaussian_at_its_median_is_half() -> None:
    pred = GaussianPredictive(np.array([0.0, 1.0]), np.array([1.0, 2.0]))
    np.testing.assert_allclose(fs.pit(pred, np.array([0.0, 1.0])), [0.5, 0.5])
    p = fs.pit(pred, np.array([5.0, -9.0]))
    assert p[0] > 0.99 and p[1] < 0.01


def test_causal_bin_log_score_hand_computed() -> None:
    """Context 0..10 with 2 bins -> edges (-inf, 5, inf); N(0,1) predictive; y=-1 lies in bin 0."""
    context = np.arange(11.0)
    pred = GaussianPredictive(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    ls, floored = fs.causal_bin_log_score(pred, np.array([-1.0, 7.0]), context, n_bins=2, floor=1e-12)
    mass_lo = norm.cdf(5.0)                                            # bin 0 mass
    assert ls[0] == pytest.approx(np.log(mass_lo))
    assert ls[1] == pytest.approx(np.log(1.0 - mass_lo), rel=1e-9)     # bin 1 mass = 1 - Phi(5)
    assert not floored.any()


def test_causal_bin_log_score_uses_only_context_edges_and_floor_binds() -> None:
    context = np.linspace(0.0, 1.0, 101)
    pred = GaussianPredictive(np.array([0.0]), np.array([0.01]))
    ls, floored = fs.causal_bin_log_score(pred, np.array([0.95]), context, n_bins=10, floor=1e-6)
    assert floored[0] and ls[0] == pytest.approx(np.log(1e-6))
    # an observation far outside the context range falls in the outer (infinite) bin, not out of range
    ls2, _ = fs.causal_bin_log_score(pred, np.array([50.0]), context, n_bins=10, floor=1e-12)
    assert np.isfinite(ls2[0])


def test_causal_bin_log_score_masses_sum_to_one() -> None:
    """Over all bins the masses of a predictive sum to one: the score of y in each bin is log of its own mass."""
    rng = np.random.default_rng(0)
    context = rng.normal(size=200)
    pred = GaussianPredictive(np.zeros(1), np.ones(1))
    edges = np.unique(np.quantile(context, np.linspace(0, 1, 11)))
    probes = 0.5 * (edges[:-1] + edges[1:])
    total = sum(np.exp(fs.causal_bin_log_score(pred, np.array([p]), context, 10, 1e-12)[0][0]) for p in probes)
    # the two outer bins extend to infinity, so the sum covers all of the mass
    assert total == pytest.approx(1.0, abs=1e-9)


def test_causal_bin_log_score_validation() -> None:
    pred = GaussianPredictive(np.zeros(1), np.ones(1))
    with pytest.raises(ValueError):
        fs.causal_bin_log_score(pred, np.zeros(1), np.ones(10), 5, 1e-12)      # constant context
    with pytest.raises(ValueError):
        fs.causal_bin_log_score(pred, np.zeros(1), np.arange(10.0), 5, 0.0)    # floor out of range
    with pytest.raises(ValueError):
        fs.crps_quantile(pred, np.zeros(1), 1)
    with pytest.raises(ValueError):
        fs.crps(pred, np.zeros(2), 100)                                        # wrong y length
    with pytest.raises(RuntimeError):
        fs.pit(pred, np.array([np.nan]))
