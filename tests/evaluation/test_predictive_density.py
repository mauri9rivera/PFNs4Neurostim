"""Out-of-sample log predictive density (ELPD figure, user 2026-12-01): TabPFN's bar density on the raw scale."""
from __future__ import annotations

import numpy as np
import pytest

from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.data.preprocessing import make_recon_y_scaler
from pfns4neurostim.evaluation import reconstruction as rc
from pfns4neurostim.evaluation.predictive_density import (
    _bar_log_density,
    floor_log_density,
    log_density_heldout,
    raw_log_density,
    raw_log_density_heldout,
    raw_quantiles,
)
from pfns4neurostim.models.registry import build_surrogate


@pytest.mark.slow
def test_tabpfn_raw_scale_bar_density_integrates_to_one() -> None:
    """Under an online min-max scaler the bar density, Jacobian included, integrates to 1 over raw y."""
    pytest.importorskip("tabpfn")
    rng = np.random.default_rng(0)
    X = np.linspace(0.0, 1.0, 12)[:, None]                                          # [12, 1]
    y_raw = 500.0 + 40.0 * np.tanh(6 * (X[:, 0] - 0.5)) + rng.normal(0.0, 2.0, 12)  # far from 0, range ~80
    pfn = build_surrogate("tabpfn_v2_5", device="cpu", random_state=0)
    scaler = make_recon_y_scaler("minmax")
    pfn.fit(X, scaler.fit(y_raw).transform(y_raw))
    grid = np.linspace(300.0, 700.0, 40001)                                         # [G] raw y
    x0 = np.full((grid.size, 1), 0.5)                                               # [G, 1] one site, repeated
    inner = getattr(pfn, "_model", pfn)
    lpd = _bar_log_density(inner, scaler, x0, grid)                                 # [G]
    mass = np.trapz(np.exp(lpd), grid)
    assert abs(mass - 1.0) < 0.02


@pytest.mark.slow
def test_log_density_heldout_tabpfn_is_finite_on_a_task() -> None:
    pytest.importorskip("tabpfn")
    rng = np.random.default_rng(1)
    X = np.linspace(0.0, 100.0, 8)[:, None]                                         # [8, 1] intensity levels
    trials = tuple(np.exp(0.05 * x) + rng.normal(0.0, 0.3, 3) for x in X[:, 0])     # 3 pulses per level
    task = ReconTask("toy/tab", "toy", ("intensity",), X, trials)
    split = rc.split_task(task, 0.0, 42)
    seq = rc.QuerySequence(kind="active", n_init=3, site_indices=[0, 4, 7, 2, 5, 1],
                           trial_indices=[0, 0, 0, 0, 0, 0], values=[float(trials[s][0]) for s in (0, 4, 7, 2, 5, 1)],
                           pool_indices=[int(np.flatnonzero(split.pool == s)[0]) for s in (0, 4, 7, 2, 5, 1)])
    scored = log_density_heldout(task, seq, 6, build_surrogate("tabpfn_v2_5", device="cpu", random_state=0), "minmax",
                                 floor_nats=-30.0)
    assert scored.lpd.shape == (24 - 6,) and np.isfinite(scored.lpd).all()


# --- the declared floor (user, 2026-12-05: constant floor on the range-normalised scale) -------------------------
def _toy_task(span: float) -> ReconTask:
    X = np.linspace(0.0, 1.0, 4)[:, None]                                           # [4, 1]
    trials = tuple(np.array([v]) for v in np.linspace(0.0, span, 4))                # targets span `span`
    return ReconTask("toy/floor", "toy", ("intensity",), X, trials)


def test_floor_is_range_normalised_and_counted() -> None:
    task = _toy_task(span=50.0)
    floor_raw = -20.0 - np.log(50.0)
    lpd = np.array([-1.0, floor_raw + 0.5, floor_raw - 3.0, -np.inf])               # [4]
    out = floor_log_density(lpd, task, -20.0)
    assert np.allclose(out.lpd, [-1.0, floor_raw + 0.5, floor_raw, floor_raw])
    assert out.n_floored == 2 and out.n_neginf == 1
    # The same floor in range-normalised nats moves with the unit: a 10x larger range lowers it by log(10).
    out10 = floor_log_density(np.array([-np.inf]), _toy_task(span=500.0), -20.0)
    assert np.isclose(out.lpd[3] - out10.lpd[0], np.log(10.0))


def test_floor_refuses_nan_posinf_and_bad_floor() -> None:
    task = _toy_task(span=1.0)
    with pytest.raises(RuntimeError):
        floor_log_density(np.array([np.nan]), task, -20.0)
    with pytest.raises(RuntimeError):
        floor_log_density(np.array([np.inf]), task, -20.0)
    with pytest.raises(ValueError):
        floor_log_density(np.array([0.0]), task, -np.inf)
    with pytest.raises(ValueError):
        floor_log_density(np.array([0.0]), _toy_task(span=0.0), -20.0)


class _OwnDensity:
    """A raw-y stand-in with its own likelihood: scored through ``log_density``, never the Gaussian path."""

    raw_y = True

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.seen = np.asarray(y, dtype=float).copy()

    def predict_marginals(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise AssertionError("the Gaussian path must not be used for a model with log_density")

    def log_density(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.where(np.asarray(y) > 1.0, -np.inf, -0.5)                         # [N]


def test_own_log_density_is_dispatched_and_floored() -> None:
    task = _toy_task(span=2.0)
    split = rc.split_task(task, 0.0, 42)
    seq = rc.QuerySequence(kind="active", n_init=1, site_indices=[0], trial_indices=[0],
                           values=[float(task.trials[0][0])], pool_indices=[int(np.flatnonzero(split.pool == 0)[0])])
    raw = raw_log_density_heldout(task, seq, 1, _OwnDensity(), "minmax")             # sites 1-3: y = 0.67, 1.33, 2
    assert np.allclose(raw[0], -0.5) and np.isneginf(raw[1:]).all()
    scored = log_density_heldout(task, seq, 1, _OwnDensity(), "minmax", floor_nats=-20.0)
    assert scored.n_floored == 2 and scored.n_neginf == 2
    assert np.allclose(scored.lpd[1:], -20.0 - np.log(2.0))


@pytest.mark.parametrize("model", [pytest.param("tabpfn_v2_5", marks=pytest.mark.slow), "gp_mll", "hbmep_rectified_logistic"])
def test_raw_quantiles_hold_their_probability_under_the_scored_density(model: str) -> None:
    """The mass that ``raw_log_density`` puts below the q-quantile is q: bands and ELPD describe one predictive."""
    pytest.importorskip("tabpfn" if model == "tabpfn_v2_5" else "numpyro" if model.startswith("hbmep") else "gpytorch")
    rng = np.random.default_rng(0)
    X = np.linspace(0.0, 1.0, 14)[:, None]                                          # [14, 1]
    mu = 20.0 + 80.0 / (1.0 + np.exp(-12 * (X[:, 0] - 0.5)))                        # [14]
    y_raw = mu + rng.normal(0.0, 4.0, 14)                                           # [14]
    m = build_surrogate(model, device="cpu")
    scaler = make_recon_y_scaler("none" if m.raw_y else "minmax")
    m.fit(X, scaler.fit(y_raw).transform(y_raw) if scaler.active else y_raw)
    x0, probs = np.array([[0.6]]), [0.025, 0.25, 0.5, 0.75, 0.975]
    q = raw_quantiles(m, scaler, x0, probs, "toy")[:, 0]                            # [5]
    assert (np.diff(q) > 0).all()
    grid = np.linspace(-600.0, 900.0, 60001)                                        # [G] raw y
    mass = np.exp(raw_log_density(m, scaler, np.repeat(x0, grid.size, axis=0), grid, "toy")) * (grid[1] - grid[0])   # [G]
    np.testing.assert_allclose(np.interp(q, grid, np.cumsum(mass)), probs, atol=0.02)
    with pytest.raises(ValueError, match="lie in"):
        raw_quantiles(m, scaler, x0, [0.0], "toy")
