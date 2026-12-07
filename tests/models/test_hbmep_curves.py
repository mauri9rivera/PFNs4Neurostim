"""hbMEP comparators (Gamma-ML rectified-logistic / logistic-5; user, 2026-12-02) and the raw-y reconstruction path.

The comparator tests need the paper's library (``libs/hbmep``, the ``pfns4neurostim-hbmep`` environment) and skip
without it; the raw-y path tests run everywhere.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.evaluation import reconstruction as rc


class _RawRecorder:
    """A raw-y reconstructor stand-in: records the y it was fitted on, predicts their mean."""

    raw_y = True

    def __init__(self) -> None:
        self.seen: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.seen = np.asarray(y, dtype=float).copy()

    def predict_marginals(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = np.asarray(X).shape[0]
        return np.full(n, float(self.seen.mean())), np.ones(n)


def _task() -> ReconTask:
    x = np.linspace(10.0, 100.0, 12)                                     # [12]
    trials = tuple(np.array([1.0 + 5.0 / (1.0 + np.exp(-(v - 55.0) / 8.0))]) for v in x)
    return ReconTask(task_id="toy/hb", dataset="toy", axes=("intensity",), X_sites=x[:, None], trials=trials)


def test_fit_prefix_gives_raw_y_to_a_raw_y_reconstructor() -> None:
    task = _task()
    seq = rc.QuerySequence(kind="active", n_init=2, site_indices=[0, 5, 11, 3], trial_indices=[0, 0, 0, 0],
                           values=[float(task.trials[s][0]) for s in (0, 5, 11, 3)])
    rec = _RawRecorder()
    scaler = rc.fit_prefix(task, seq, 4, rec, "minmax")
    np.testing.assert_allclose(rec.seen, seq.values)                      # raw, not min-max (whose min would be 0)
    assert not scaler.active


def test_raw_y_reconstructor_cannot_drive_a_design() -> None:
    from pfns4neurostim.acquisition.registry import build_acquisition

    task = _task()
    split = rc.split_task(task, 0.0, 7)
    spec, params = build_acquisition("max_variance", {}, {})
    with pytest.raises(ValueError, match="raw-y"):
        rc.run_active_design(task, split, _RawRecorder(), spec, params, budget=6, n_init=2, requery=False,
                             online_y="minmax", rng_init=rc.init_rng(task, 0, 7), rng_acq=np.random.default_rng(7))


# --- the comparators themselves (hbmep environment) ---------------------------------------------------------------
def _hbmep() -> Any:
    return pytest.importorskip("hbmep", reason="needs libs/hbmep (pfns4neurostim-hbmep environment)")


def _gamma_sample(mu: np.ndarray, c1: float, c2: float, rng: np.random.Generator) -> np.ndarray:
    beta = 1.0 / c1 + 1.0 / (c2 * mu)                                    # [n]
    return rng.gamma(shape=beta * mu, scale=1.0 / beta)                   # [n]


@pytest.mark.parametrize("curve", ["rectified_logistic", "logistic5"])
def test_gamma_ml_recovers_the_curve(curve: str) -> None:
    _hbmep()
    from hbmep import functional as F
    from pfns4neurostim.models.baselines.hbmep_curves import HbmepCurveSurrogate

    rng = np.random.default_rng(0)
    x = np.repeat(np.linspace(0.0, 1.0, 25), 4)                          # [100] unit intensities
    a, b, g, h, v = 0.4, 15.0, 0.02, 1.0, (0.1 if curve == "rectified_logistic" else 1.5)
    fn = F.rectified_logistic if curve == "rectified_logistic" else F.logistic5
    mu = np.asarray(fn(x, a, b, g, h, v, 1e-3) if curve == "rectified_logistic" else fn(x, a, b, g, h, v))
    y = _gamma_sample(mu, c1=5.0, c2=0.01, rng=rng)                       # [100] positive
    s = HbmepCurveSurrogate(curve=curve)
    s.fit(x[:, None], y)
    d = s.fit_diagnostics()
    assert d["hbmep_fallback"] == 0.0 and d["hbmep_restarts_ok"] >= 1
    assert abs(d["hbmep_a"] - a) < 0.05                                   # threshold / S50 within 5 % of the range
    grid = np.linspace(0.0, 1.0, 50)
    true = np.asarray(fn(grid, a, b, g, h, v, 1e-3) if curve == "rectified_logistic" else fn(grid, a, b, g, h, v))
    mean, std = s.predict(grid[:, None])
    assert np.sqrt(np.mean((mean - true) ** 2)) / np.ptp(true) < 0.05
    assert (std > 0).all()


@pytest.mark.parametrize("curve", ["rectified_logistic", "logistic5"])
def test_log_density_is_the_fitted_gamma(curve: str) -> None:
    """ELPD scoring uses the model's own likelihood: summed over the fit data it is minus the fitted NLL, it is a
    density over y > 0 (integrates to 1), and it is -inf at y <= 0."""
    _hbmep()
    from hbmep import functional as F
    from scipy import stats

    from pfns4neurostim.models.baselines.hbmep_curves import HbmepCurveSurrogate

    rng = np.random.default_rng(3)
    x = np.repeat(np.linspace(0.0, 1.0, 20), 3)                          # [60]
    fn = F.rectified_logistic if curve == "rectified_logistic" else F.logistic5
    mu = np.asarray(fn(x, 0.4, 15.0, 0.02, 1.0, 0.1, 1e-3) if curve == "rectified_logistic"
                    else fn(x, 0.4, 15.0, 0.02, 1.0, 1.5))
    y = _gamma_sample(mu, c1=5.0, c2=0.01, rng=rng)                       # [60]
    s = HbmepCurveSurrogate(curve=curve)
    s.fit(x[:, None], y)
    lpd = s.log_density(x[:, None], y)                                    # [60]
    assert np.isclose(lpd.sum(), -s.fit_diagnostics()["hbmep_nll"], rtol=1e-6)
    grid = np.linspace(1e-6, 4.0, 200001)                                 # raw y > 0
    dens = np.exp(s.log_density(np.full((grid.size, 1), 0.7), grid))      # [G] one site
    assert abs(np.trapz(dens, grid) - 1.0) < 0.01
    assert np.isneginf(s.log_density(np.array([[0.7], [0.7]]), np.array([0.0, -1.0]))).all()
    # The fallback (n < min_points) keeps its declared Gaussian.
    f = HbmepCurveSurrogate(curve=curve)
    f.fit(np.linspace(0, 1, 5)[:, None], np.array([0.1, 0.2, 0.3, 0.5, 0.9]))
    mean, std = f.predict(np.array([[0.5]]))
    assert np.isclose(f.log_density(np.array([[0.5]]), np.array([0.3]))[0], stats.norm.logpdf(0.3, mean[0], std[0]))


def test_fallback_positivity_and_one_axis() -> None:
    _hbmep()
    from pfns4neurostim.models.baselines.hbmep_curves import HbmepCurveSurrogate

    s = HbmepCurveSurrogate(curve="rectified_logistic")
    s.fit(np.linspace(0, 1, 5)[:, None], np.array([0.1, 0.2, 0.3, 0.5, 0.9]))   # n = 5 < min_points = 8
    assert s.fit_diagnostics()["hbmep_fallback"] == 1.0
    mean, _ = s.predict(np.array([[0.5]]))
    assert mean[0] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="positive"):
        s.fit(np.linspace(0, 1, 9)[:, None], np.r_[np.ones(8), 0.0])
    with pytest.raises(ValueError):
        s.fit(np.zeros((9, 2)), np.ones(9))
    with pytest.raises(ValueError):
        HbmepCurveSurrogate(curve="boltzmann")


def test_registry_builds_raw_y_adapters() -> None:
    _hbmep()
    from pfns4neurostim.models.registry import build_surrogate, model_version

    for key in ("hbmep_rectified_logistic", "hbmep_logistic5"):
        adapter = build_surrogate(key, device="cpu")
        assert adapter.raw_y and "raw y" in model_version(key)
