"""The Boltzmann comparator surrogate (NINDS TMS reconstruction, Hyp D Step 10).

Checks: parameter recovery on noiseless and noisy synthetic I/O curves, the flagged fallback (1-3 points, few levels,
flat context), shapes and finiteness, a site-varying delta-method std, the same diagnostic keys on every fit,
equivariance of the mean prediction under the BO loop's affine X / y scaling, and the registry + fantasy-engine path
(max_variance / EIG run on it).
"""
from __future__ import annotations

import numpy as np
import pytest

from pfns4neurostim.acquisition.base import BOState, acquire
from pfns4neurostim.acquisition.registry import build_acquisition
from pfns4neurostim.models.baselines.boltzmann import (BOLTZMANN_DIAGNOSTIC_KEYS, BoltzmannSurrogate,
                                                       boltzmann_curve)
from pfns4neurostim.models.registry import MODEL_REGISTRY, build_surrogate, model_version

TRUE = dict(offset=0.05, amp=4.0, s50=55.0, k=6.0)       # mV, % MSO
GRID = np.arange(5.0, 101.0, 5.0)                        # [20]


def _data(reps: int, noise_sd: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    x = np.repeat(GRID, reps)                                                     # [n]
    y = boltzmann_curve(x, **TRUE) + np.random.default_rng(seed).normal(0.0, noise_sd, x.size)
    return x[:, None], y


def test_recovers_noiseless_parameters() -> None:
    X, y = _data(1, 0.0)
    m = BoltzmannSurrogate()
    m.fit(X, y)
    d = m.fit_diagnostics()
    assert d["boltzmann_fallback"] == 0.0
    np.testing.assert_allclose([d["boltzmann_offset"], d["boltzmann_mep_max"], d["boltzmann_s50"], d["boltzmann_k"]],
                               [TRUE["offset"], TRUE["offset"] + TRUE["amp"], TRUE["s50"], TRUE["k"]], rtol=1e-4,
                               atol=1e-4)


def test_recovers_noisy_parameters() -> None:
    X, y = _data(4, 0.2, seed=1)
    m = BoltzmannSurrogate()
    m.fit(X, y)
    d = m.fit_diagnostics()
    assert d["boltzmann_fallback"] == 0.0
    assert abs(d["boltzmann_s50"] - TRUE["s50"]) < 2.0 and abs(d["boltzmann_k"] - TRUE["k"]) < 2.0
    assert abs(d["boltzmann_mep_max"] - (TRUE["offset"] + TRUE["amp"])) < 0.3
    assert abs(d["boltzmann_resid_sd"] - 0.2) < 0.05


@pytest.mark.parametrize("n", [1, 2, 3])
def test_fallback_on_few_points_is_flagged(n: int) -> None:
    X, y = _data(1, 0.0)
    pick = [0, 10, 19][:n]
    m = BoltzmannSurrogate()
    m.fit(X[pick], y[pick])
    assert m.fit_diagnostics()["boltzmann_fallback"] == 1.0 and "min_points" in m.fallback_reason
    mean, std = m.predict(X)
    np.testing.assert_allclose(mean, np.mean(y[pick]))
    assert np.all(std > 0) and np.isfinite(mean).all() and mean.shape == std.shape == (GRID.size,)


def test_fallback_on_few_levels_and_flat_context() -> None:
    m = BoltzmannSurrogate()
    m.fit(np.repeat([[10.0], [90.0]], 4, axis=0), np.arange(8.0))
    assert m.fit_diagnostics()["boltzmann_fallback"] == 1.0 and "distinct levels" in m.fallback_reason
    m.fit(GRID[:, None], np.full(GRID.size, 0.3))
    assert m.fit_diagnostics()["boltzmann_fallback"] == 1.0 and "flat" in m.fallback_reason
    assert np.all(m.predict(GRID[:, None])[1] > 0)


def test_diagnostic_keys_identical_on_fit_and_fallback() -> None:
    X, y = _data(2, 0.1)
    m = BoltzmannSurrogate()
    m.fit(X, y)
    fitted = set(m.fit_diagnostics())
    m.fit(X[:2], y[:2])
    assert fitted == set(m.fit_diagnostics()) == set(BOLTZMANN_DIAGNOSTIC_KEYS)


def test_shapes_finite_and_site_varying_std() -> None:
    X, y = _data(1, 0.2, seed=2)
    pick = np.arange(0, GRID.size, 3)                 # 7 sparse levels: the parameter term is not negligible
    m = BoltzmannSurrogate()
    m.fit(X[pick], y[pick])
    Q = np.linspace(0.0, 100.0, 41)[:, None]
    mean, std = m.predict(Q)
    assert mean.shape == std.shape == (41,)
    assert np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0)
    assert std.max() > 1.05 * std.min()               # the parameter term varies with x


def test_affine_equivariance_of_the_mean() -> None:
    """The fit in the loop's space (X MinMax to [0, 1], y z-scored) maps back onto the raw-space fit."""
    X, y = _data(3, 0.2, seed=3)
    raw = BoltzmannSurrogate()
    raw.fit(X, y)
    lo, span = float(X.min()), float(np.ptp(X))
    mu, sd = float(y.mean()), float(y.std())
    scaled = BoltzmannSurrogate()
    scaled.fit((X - lo) / span, (y - mu) / sd)
    Q = GRID[:, None]
    m_raw, s_raw = raw.predict(Q)
    m_sc, s_sc = scaled.predict((Q - lo) / span)
    np.testing.assert_allclose(m_sc * sd + mu, m_raw, atol=1e-4 * np.ptp(y))
    np.testing.assert_allclose(s_sc * sd, s_raw, rtol=1e-3)


def test_non_finite_input_raises() -> None:
    X, y = _data(1, 0.0)
    y[3] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        BoltzmannSurrogate().fit(X, y)


def test_multi_dimensional_input_refused() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        BoltzmannSurrogate().fit(np.zeros((6, 2)), np.arange(6.0))


@pytest.mark.parametrize("n_obs", [1, 3, 6])
def test_registry_and_fantasy_engine_drive_bed_acquisitions(n_obs: int) -> None:
    assert "boltzmann" in MODEL_REGISTRY and "Boltzmann" in model_version("boltzmann")
    sur = build_surrogate("boltzmann")
    assert not sur.supports_joint
    X_pool = (GRID[:, None] - 5.0) / 95.0                                       # [20, 1] loop space
    y_all = boltzmann_curve(GRID, **TRUE) + np.random.default_rng(4).normal(0.0, 0.1, GRID.size)
    idx = [int(i) for i in np.linspace(0, 19, n_obs).round()]
    sur.fit(X_pool[idx], y_all[idx])
    engine = sur.fantasy_engine()
    engine.fit(X_pool[idx], y_all[idx])
    assert np.all(engine.predictive(X_pool).variance("central") > 0)
    state = BOState(observed_indices=tuple(idx), observed_values=tuple(float(v) for v in y_all[idx]), step=0,
                    n_steps=5, n_dims=1)
    for acq, params in (("max_variance", {}), ("eig", {"n_strata": 8})):
        spec, p = build_acquisition(acq, params)
        res = acquire(spec.score_fn, sur, X_pool, state, np.random.default_rng(0), p)
        assert 0 <= res.index < GRID.size and np.isfinite(res.values).all()


def test_predict_refuses_multi_column_input() -> None:
    X, y = _data(1, 0.0)
    m = BoltzmannSurrogate()
    m.fit(X, y)
    with pytest.raises(ValueError, match="one-dimensional"):
        m.predict(np.zeros((3, 2)))
