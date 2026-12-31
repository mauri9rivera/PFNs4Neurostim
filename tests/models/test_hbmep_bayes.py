"""hbMEP hierarchical Bayesian joint fit (StandardHB by NUTS; finetuning plan Step 13, 2026-12-13).

The scoring arithmetic (log-mean-exp Gamma, total-variance SD, the response unit C) runs everywhere; the engine
tests need the paper's library (``libs/hbmep``, the ``pfns4neurostim-hbmep`` environment) and skip without it. The
tiny NUTS fit is marked ``slow``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from scipy import stats

from pfns4neurostim.models.baselines.hbmep_bayes import (
    HB_DIAGNOSTIC_KEYS, HbmepBayesJointFit, log_mean_exp_gamma, posterior_predictive, y_scale_constant)

REPO = Path(__file__).resolve().parents[2]
KEY = "hbmep_bayes_rectified_logistic"


def _hbmep() -> Any:
    return pytest.importorskip("hbmep", reason="needs libs/hbmep (pfns4neurostim-hbmep environment)")


# --- scoring arithmetic (any environment) -------------------------------------------------------------------------
def test_log_mean_exp_gamma_is_the_log_of_the_averaged_density() -> None:
    alpha = np.array([[2.0, 5.0, 1.5], [3.0, 4.0, 9.0]])                  # [S=2, N=3]
    beta = np.array([[1.0, 2.0, 0.5], [4.0, 1.0, 3.0]])                   # [2, 3]
    y = np.array([0.7, 2.2, 3.1])                                         # [3]
    dens = stats.gamma.pdf(y[None, :], a=alpha, scale=1.0 / beta)         # [2, 3]
    np.testing.assert_allclose(log_mean_exp_gamma(y, alpha, beta), np.log(dens.mean(axis=0)), rtol=1e-12)
    # One draw: the plain Gamma log density; the average of densities, not of log densities, for several.
    np.testing.assert_allclose(log_mean_exp_gamma(y, alpha[:1], beta[:1]),
                               stats.gamma.logpdf(y, a=alpha[0], scale=1.0 / beta[0]), rtol=1e-12)
    assert (log_mean_exp_gamma(y, alpha, beta) >= stats.gamma.logpdf(y, a=alpha, scale=1.0 / beta).mean(axis=0)).all()


def test_log_mean_exp_gamma_support_and_fail_fast() -> None:
    alpha, beta = np.full((4, 3), 2.0), np.full((4, 3), 1.0)
    out = log_mean_exp_gamma(np.array([0.0, -1.0, 1.0]), alpha, beta)
    assert np.isneginf(out[:2]).all() and np.isfinite(out[2])
    with pytest.raises(RuntimeError, match="non-positive"):
        log_mean_exp_gamma(np.ones(3), np.where(np.eye(4, 3) > 0, np.nan, 2.0), beta)
    with pytest.raises(RuntimeError, match="non-positive"):
        log_mean_exp_gamma(np.ones(3), alpha, -beta)
    with pytest.raises(ValueError):
        log_mean_exp_gamma(np.ones(2), alpha, beta)


def test_posterior_predictive_follows_the_law_of_total_variance() -> None:
    mu = np.array([[1.0, 2.0], [3.0, 2.0]])                               # [S=2, N=2]
    beta = np.array([[2.0, 1.0], [1.0, 4.0]])                             # Gamma variance mu / beta
    mean, std = posterior_predictive(mu, beta)
    np.testing.assert_allclose(mean, [2.0, 2.0])
    np.testing.assert_allclose(std ** 2, [(0.5 + 3.0) / 2 + 1.0, (2.0 + 0.5) / 2 + 0.0])   # E[Var] + Var[E]
    # Monte Carlo check of the mixture: sample a draw, then a Gamma response.
    rng = np.random.default_rng(0)
    s = rng.integers(0, 2, size=400_000)
    ys = rng.gamma(shape=(beta * mu)[s, 0], scale=1.0 / beta[s, 0])
    assert abs(ys.mean() - mean[0]) < 0.01 and abs(ys.std() - std[0]) < 0.01
    with pytest.raises(RuntimeError):
        posterior_predictive(np.array([[np.inf]]), np.array([[1.0]]))


def test_y_scale_constant_is_the_quantile_of_the_observed_maxima() -> None:
    ys = [np.array([0.1, 0.4]), np.array([2.0, 1.0, 0.3]), np.array([0.9])]   # maxima 0.4, 2.0, 0.9
    assert y_scale_constant(ys, 0.5) == pytest.approx(0.9)
    assert y_scale_constant(ys, 1.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        y_scale_constant(ys, 0.0)
    with pytest.raises(ValueError):
        y_scale_constant([np.array([])], 0.5)


def test_fit_fails_fast_on_bad_responses() -> None:
    """Checked before the library is touched: non-positive / non-finite responses, mismatched lists."""
    eng = HbmepBayesJointFit()
    x = [np.linspace(0, 1, 5)[:, None]]
    with pytest.raises(ValueError, match="non-positive"):
        eng.fit(x, [np.array([0.1, 0.2, 0.0, 0.4, 0.5])], seed=0)
    with pytest.raises(RuntimeError, match="non-finite"):
        eng.fit(x, [np.array([0.1, 0.2, np.nan, 0.4, 0.5])], seed=0)
    with pytest.raises(ValueError):
        eng.fit(x, [np.ones(5), np.ones(5)], seed=0)
    with pytest.raises(RuntimeError, match="before fit"):
        eng.predict(0, np.zeros(3))
    with pytest.raises(ValueError):
        HbmepBayesJointFit(chain_method="threads")
    with pytest.raises(ValueError):
        HbmepBayesJointFit(num_samples=2, thinning=4)


def test_registry_entry_and_declared_settings_agree() -> None:
    from pfns4neurostim.models.registry import MODEL_REGISTRY, model_version

    spec = MODEL_REGISTRY[KEY]
    assert spec.joint_unit and spec.family == "baseline" and spec.supports == ("random",)
    assert not any(s.joint_unit for k, s in MODEL_REGISTRY.items() if k != KEY)
    params = yaml.safe_load((REPO / "configs" / "model" / f"{KEY}.yaml").read_text(encoding="utf-8"))["params"]
    version = model_version(KEY)
    assert (f"{params['num_chains']} chains x {params['num_warmup']} warmup / {params['num_samples']} samples, "
            f"thinning {params['thinning']}, target accept {params['target_accept_prob']:g}, tree depth "
            f"{params['max_tree_depth']}") in version
    assert f"x = {params['x_scale']:g} x MinMax" in version and params["y_scale_quantile"] == 0.5
    assert params["chain_method"] == "parallel" and params["progress_bar"] is False
    HbmepBayesJointFit(**params)                                          # every declared key is a constructor argument


# --- the engine on injected draws (hbmep environment) --------------------------------------------------------------
def _injected(n_chains: int = 2, n_draws: int = 50, n_curves: int = 3, y_scale: float = 2.0,
              seed: int = 0) -> HbmepBayesJointFit:
    """An engine whose posterior is a set of synthetic draws (no NUTS), passed through the real post-processing."""
    from hbmep.util import site

    rng = np.random.default_rng(seed)
    shape = (n_chains, n_draws, n_curves, 1)
    grouped = {str(site.a): rng.uniform(30, 70, shape), str(site.b): rng.uniform(0.05, 0.3, shape),
               str(site.g): rng.uniform(0.01, 0.05, shape), str(site.h): rng.uniform(0.5, 2.0, shape),
               str(site.v): rng.uniform(0.05, 1.0, shape), str(site.c1): rng.uniform(1.0, 5.0, shape),
               str(site.c2): rng.uniform(0.01, 0.2, shape), "a_loc": rng.normal(50, 1, (n_chains, n_draws)),
               str(site.mu): rng.uniform(0.1, 1.0, (n_chains, n_draws, 7, 1))}
    eng = HbmepBayesJointFit(num_chains=n_chains)
    eng._finish(grouped, np.zeros((n_chains, n_draws), dtype=bool), y_scale, n_curves=n_curves, n_obs=7, fit_time=1.0)
    return eng


def test_injected_posterior_shapes_units_and_jacobian() -> None:
    _hbmep()
    from hbmep import functional as F
    from hbmep.model import BaseModel
    from hbmep.model.standard import EPS

    eng = _injected(y_scale=2.0)
    x = np.linspace(0.0, 1.0, 11)                                         # [11] unit intensities
    mean, std = eng.predict(1, x[:, None])
    assert mean.shape == std.shape == (11,) and (std > 0).all()
    d = {k: eng._draws[k][:, 1][:, None] for k in ("a", "b", "g", "h", "v", "c1", "c2")}   # [S, 1]
    mu = np.asarray(F.rectified_logistic(100.0 * x[None, :], d["a"], d["b"], d["g"], d["h"], d["v"], EPS))  # [S, 11]
    _, beta = BaseModel.gamma_likelihood(mu, d["c1"], d["c2"])
    m_ref, s_ref = posterior_predictive(mu, np.asarray(beta))
    np.testing.assert_allclose(mean, 2.0 * m_ref, rtol=1e-10)             # raw units = model units x C
    np.testing.assert_allclose(std, 2.0 * s_ref, rtol=1e-10)
    y = np.linspace(0.05, 3.0, 11)                                        # [11] raw responses
    lpd = eng.log_density(1, x, y)
    ref = log_mean_exp_gamma(y / 2.0, np.asarray(beta) * mu, np.asarray(beta)) - math.log(2.0)   # Jacobian -log C
    np.testing.assert_allclose(lpd, ref, rtol=1e-10)
    # The raw-unit density integrates to 1 over y > 0 at one intensity.
    grid = np.linspace(1e-6, 30.0, 300_001)
    dens = np.exp(eng.log_density(1, np.full(grid.size, 0.6), grid))
    assert abs(np.trapz(dens, grid) - 1.0) < 1e-3
    r_mu, r_lp = eng.scored_rhat(1, x, y)
    assert r_mu.shape == (11,) and r_lp.shape == (11,)
    assert set(eng.fit_diagnostics()) == set(HB_DIAGNOSTIC_KEYS)
    assert eng.fit_diagnostics()["hb_n_draws"] == 100.0
    with pytest.raises(IndexError):
        eng.predict(3, x)


def test_injected_posterior_convergence_flag_and_nan_draws() -> None:
    _hbmep()
    from hbmep.util import site

    eng = _injected()
    diag = eng.fit_diagnostics()
    # Independent uniform draws mix perfectly: R-hat ~ 1 and ESS ~ the draw count; no divergence -> converged unless
    # the ESS threshold (400) exceeds the 100 draws.
    assert diag["hb_max_rhat"] < 1.1 and diag["hb_converged"] == 0.0 and diag["hb_min_ess"] < 400
    loose = HbmepBayesJointFit(num_chains=2, ess_min=10.0, rhat_max=1.2)
    grouped = {str(s): np.random.default_rng(1).uniform(0.5, 1.5, (2, 50, 3, 1))
               for s in (site.a, site.b, site.g, site.h, site.v, site.c1, site.c2)}
    loose._finish(grouped, np.zeros((2, 50), dtype=bool), 1.0, n_curves=3, n_obs=9, fit_time=0.0)
    assert loose.fit_diagnostics()["hb_converged"] == 1.0
    diverged = np.zeros((2, 50), dtype=bool)
    diverged[0, 3] = True
    loose._finish(grouped, diverged, 1.0, n_curves=3, n_obs=9, fit_time=0.0)
    assert loose.fit_diagnostics()["hb_divergences"] == 1.0 and loose.fit_diagnostics()["hb_converged"] == 0.0
    grouped[str(site.b)][0, 0, 0, 0] = np.nan
    with pytest.raises(RuntimeError, match="NaN"):
        loose._finish(grouped, diverged, 1.0, n_curves=3, n_obs=9, fit_time=0.0)


@pytest.mark.slow
def test_tiny_nuts_fit_recovers_pooled_curves() -> None:
    """A real (short) NUTS run through the library: three curves sharing a threshold, sequential chains."""
    _hbmep()
    from hbmep import functional as F

    rng = np.random.default_rng(0)
    X, Y = [], []
    for _ in range(3):
        x = np.repeat(np.linspace(0.0, 1.0, 10), 2)                       # [20]
        mu = np.asarray(F.rectified_logistic(100.0 * x, 45.0, 0.2, 0.05, 1.0, 0.3, 1e-3))
        beta = 1.0 / 5.0 + 1.0 / (0.02 * mu)
        X.append(x[:, None])
        Y.append(rng.gamma(shape=beta * mu, scale=1.0 / beta))
    eng = HbmepBayesJointFit(num_chains=2, num_warmup=300, num_samples=300, thinning=1, chain_method="sequential")
    eng.fit(X, Y, seed=3)
    diag = eng.fit_diagnostics()
    assert set(diag) == set(HB_DIAGNOSTIC_KEYS) and diag["hb_n_draws"] == 600 and diag["hb_n_curves"] == 3
    grid = np.linspace(0.0, 1.0, 21)
    true = np.asarray(F.rectified_logistic(100.0 * grid, 45.0, 0.2, 0.05, 1.0, 0.3, 1e-3))
    for k in range(3):
        mean, std = eng.predict(k, grid)
        assert np.sqrt(np.mean((mean - true) ** 2)) / np.ptp(true) < 0.1
        assert np.isfinite(eng.log_density(k, X[k], Y[k])).all()
