"""onMEP comparator (arXiv 2610.15000): acquisition estimators against closed forms, NUTS recovery, designs, driver.

The estimator and NUTS tests need jax / numpyro / hbmep (the ``pfns4neurostim-hbmep`` environment) and skip without
them; the design-rule and endpoint tests run everywhere.
"""
from __future__ import annotations

import os
from typing import Any, Mapping

import numpy as np
import pytest

if "jax" not in __import__("sys").modules:                                          # before hbmep's own default
    os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.experiments import onmep_benchmark as ob
from pfns4neurostim.models.baselines import onmep as om

CONFIG = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "experiment", "finetuning", "onmep_{}.yaml")
TRUTH = {"a": 40.0, "b": 0.15, "g": 0.01, "h": 2.0, "v": 1.0, "c1": 0.05, "c2": 0.05}
X = np.array([0.0, 0.5, 1.0, 2.0])                                                  # [M] linear-Gaussian design points
NOISE, SD_T, SD_U, RHO = 0.5, 1.0, 0.8, 0.6


class LinearGaussian:
    """``y = t x + u + noise``: every criterion of the paper has a closed form under a Gaussian posterior."""

    def sample(self, key: Any, x: Any, theta: Mapping[str, Any]) -> Any:
        import jax

        return theta["t"] * x + theta["u"] + NOISE * jax.random.normal(key, theta["t"].shape)

    def log_prob(self, y: Any, x: Any, theta: Mapping[str, Any]) -> Any:
        import jax.numpy as jnp

        z = (y - theta["t"] * x - theta["u"]) / NOISE
        return -0.5 * z ** 2 - jnp.log(NOISE) - 0.5 * jnp.log(2 * jnp.pi)


def _draws(n: int, seed: int) -> dict[str, np.ndarray]:
    cov = np.array([[SD_T ** 2, RHO * SD_T * SD_U], [RHO * SD_T * SD_U, SD_U ** 2]])
    z = np.random.default_rng(seed).multivariate_normal([0.0, 0.0], cov, size=n)    # [n, 2]
    return {"t": z[:, 0], "u": z[:, 1]}


def _closed_forms(X: np.ndarray = X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EIG(t, u), EIG(t) with u integrated out, and the expected variance reduction of t; each [M]."""
    var_y = SD_T ** 2 * X ** 2 + SD_U ** 2 + 2 * RHO * SD_T * SD_U * X + NOISE ** 2
    var_y_t = SD_U ** 2 * (1 - RHO ** 2) + NOISE ** 2                               # Var(y | t)
    cov_ty = SD_T ** 2 * X + RHO * SD_T * SD_U
    return 0.5 * np.log(var_y / NOISE ** 2), 0.5 * np.log(var_y / var_y_t), cov_ty ** 2 / var_y


def _repeat(kind: str, focus: tuple[str, ...], n: int, reps: int = 6, X: np.ndarray = X
            ) -> tuple[np.ndarray, np.ndarray]:
    ev = om.AcquisitionEvaluator(LinearGaussian(), kind, focus, common_random_numbers=False, unconstrain=lambda v: v)
    v = np.stack([ev(_draws(n, 100 + r), X, seed=r)[0] for r in range(reps)])       # [R, M]
    return v.mean(axis=0), v.std(axis=0, ddof=1) / np.sqrt(reps)


# --- estimators -------------------------------------------------------------
@pytest.fixture()
def jax_env() -> None:
    pytest.importorskip("hbmep")


def test_eig_matches_linear_gaussian_closed_form(jax_env: None) -> None:
    mean, se = _repeat("eig", (), 1600)
    exact = _closed_forms()[0]
    assert np.all(np.abs(mean - exact) < 4 * se + 0.02), (mean, exact, se)


def test_focused_eig_approaches_closed_form(jax_env: None) -> None:
    """The kernel (self-weight and smoothing) leaves a bias; it must be small at S = 1600 and shrink with S."""
    exact = _closed_forms()[1]
    coarse, fine = _repeat("focused_eig", ("t",), 100)[0], _repeat("focused_eig", ("t",), 1600)[0]
    assert np.all(np.abs(fine - exact) < 0.05), (fine, exact)
    assert np.abs(fine - exact).mean() < np.abs(coarse - exact).mean()
    assert np.all(fine[1:] < _closed_forms()[0][1:])                                # less than about everything


def test_evr_matches_closed_form(jax_env: None) -> None:
    mean, se = _repeat("evr", ("t",), 1600)
    exact = _closed_forms()[2]
    assert np.all(np.abs(mean - exact) < 4 * se + 0.02), (mean, exact, se)


def test_eig_converges_in_s1_and_s2(jax_env: None) -> None:
    """Shared draws: biased low, shrinking in S. Separate draws: the bias falls in S1 and the spread in S2."""
    informative = np.array([10.0, 20.0])                                            # true EIG 3.1 and 3.7 nats ~ log 25
    bias = np.stack([_repeat("eig", (), n, reps=16, X=informative)[0] for n in (25, 100, 1600)]) \
        - _closed_forms(informative)[0]                                             # [3, 2]
    assert np.all(bias[0] < bias[1]) and np.all(bias[1] < 0.0) and np.all(np.abs(bias[2]) < 0.05), bias
    exact = _closed_forms()[0]
    draws, outer = _draws(4000, 1), _draws(4000, 2)

    def nested(s1: int, s2: int) -> np.ndarray:
        ev = om.AcquisitionEvaluator(LinearGaussian(), "eig", n_inner=s1, n_outer=s2, common_random_numbers=False)
        return np.stack([ev(draws, X, seed=r, outer_draws=outer)[0] for r in range(8)])     # [R, M]

    few, many = nested(10, 4000), nested(4000, 4000)
    assert float((few.mean(axis=0) - exact).mean()) > 0.02                          # textbook nested MC: biased high
    assert np.all(np.abs(many.mean(axis=0) - exact) < 0.06)
    assert nested(4000, 50).std(axis=0).mean() > 3 * many.std(axis=0).mean()


def test_eig_zero_without_information_and_bounded(jax_env: None) -> None:
    """Non-negative within Monte Carlo error, ~0 where y says nothing, and never above log S."""
    d = {k: np.full(400, v) for k, v in TRUTH.items()}
    rng = np.random.default_rng(0)
    d["a"] = rng.uniform(40.0, 60.0, 400)
    v, se = om.AcquisitionEvaluator(om.CurveLikelihood(0.0), "eig")(d, np.arange(0.0, 101.0, 5.0), seed=3)
    assert np.all(v > -3 * se - 1e-9) and np.all(v < np.log(400))
    np.testing.assert_allclose(v[:8], 0.0, atol=1e-9)                               # x < 40: only a varies, no signal
    assert v.argmax() * 5.0 >= 40.0 and v.max() > 0.5
    tight = {k: np.full(400, v) * np.exp(1e-6 * rng.standard_normal(400)) for k, v in TRUTH.items()}
    v2, se2 = om.AcquisitionEvaluator(om.CurveLikelihood(1e-3), "eig")(tight, np.arange(0.0, 101.0, 10.0), seed=3)
    assert np.all(np.abs(v2) < 4 * se2 + 1e-4)


def test_acquisition_batch_and_seed(jax_env: None) -> None:
    d = _draws(300, 0)
    a = om.AcquisitionEvaluator(LinearGaussian(), "eig", batch_size=1)(d, X, seed=5)[0]
    b = om.AcquisitionEvaluator(LinearGaussian(), "eig", batch_size=3)(d, X, seed=5)[0]
    c = om.AcquisitionEvaluator(LinearGaussian(), "eig", batch_size=3)(d, X, seed=6)[0]
    np.testing.assert_allclose(a, b, rtol=1e-12)
    assert not np.allclose(b, c)


def test_acquisition_rejects_bad_settings() -> None:
    lik = om.CurveLikelihood(0.0)
    for kind, focus in (("ei", ()), ("eig", ("a",)), ("focused_eig", ()), ("evr", ("a", "b"))):
        with pytest.raises(ValueError):
            om.AcquisitionEvaluator(lik, kind, focus)


def test_silverman_weights_against_direct_formula() -> None:
    U = np.random.default_rng(0).normal(size=(50, 2)) @ np.array([[1.0, 0.3], [0.0, 0.5]])      # [S, F]
    C = np.cov(U.T, bias=True)
    H = (50 * 4 / 4.0) ** (-2 / 6) * C
    d = U[:, None, :] - U[None, :, :]                                               # [S, S, F]
    K = np.exp(-0.5 * np.einsum("ijf,fg,ijg->ij", d, np.linalg.inv(H), d))
    np.testing.assert_allclose(np.exp(om.silverman_log_weights(U)), K / K.sum(axis=1, keepdims=True), atol=1e-10)
    with pytest.raises(ValueError):
        om.silverman_log_weights(np.ones((10, 1)))


# --- likelihood and endpoints -----------------------------------------------
def test_likelihood_is_the_papers_gamma(jax_env: None) -> None:
    from scipy import stats

    x = np.array([10.0, 45.0, 90.0])
    mu = om.curve_mean(x, TRUTH)
    by_hand = [TRUTH["g"] + max(0.0, -1.0 + 3.0 / (1.0 + 2.0 * np.exp(-0.15 * (v - 40.0)))) for v in x]     # Eq 12
    np.testing.assert_allclose(mu, by_hand, rtol=1e-12)
    beta = 1 / TRUTH["c1"] + 1 / (TRUTH["c2"] * mu)                                 # Eq 11
    y = np.array([0.012, 1.0, 1.9])
    got = np.asarray(om.CurveLikelihood(0.0).log_prob(y, x, TRUTH))
    np.testing.assert_allclose(got, stats.gamma.logpdf(y, a=mu * beta, scale=1 / beta), rtol=1e-9)


def test_mean_stays_positive_where_the_smooth_maximum_cancels(jax_env: None) -> None:
    """A draw of hbMEP rat bipolar C7 amap03 LECR rep 1 (2026-12-16): hbMEP's own mean rounds to about -1e-17."""
    theta = {"a": 15.415256260729631, "b": 0.4958916651002139, "g": 4.451838687305715e-24, "h": 0.012343581809837696,
             "v": 9.781475808966954, "c1": 3.879042677209155, "c2": 0.05294683310667595}
    lik, x = om.CurveLikelihood(1e-3), np.arange(0.0, 101.0, 2.0)
    raw, (mu, alpha, beta) = np.asarray(lik.gamma(x, theta)[0]), map(np.asarray, lik.positive_gamma(x, theta))
    assert (raw <= 0.0).any() and (mu > 0.0).all() and (beta > 0.0).all() and np.isfinite(alpha * np.log(beta)).all()
    np.testing.assert_array_equal(mu[raw > 0.0], raw[raw > 0.0])                    # unchanged everywhere else
    np.testing.assert_allclose(mu[raw <= 0.0], theta["g"], rtol=1e-6)
    assert np.isfinite(np.asarray(lik.log_prob(0.01, x, theta))).all()


def test_endpoints() -> None:
    draws = {k: np.array([v, v]) for k, v in TRUTH.items()}
    assert om.threshold_error(TRUTH, draws) == 0.0 and om.predictive_error(TRUTH, draws, 100.0, 501) == 0.0
    draws["a"] = np.array([38.0, 44.0])
    assert om.threshold_error(TRUTH, draws) == pytest.approx(3.0)                   # posterior mean of |error|
    draws = {k: np.array([v, v]) for k, v in TRUTH.items()}
    draws["g"], draws["c1"] = np.array([5.0, 9.0]), np.array([1.0, 2.0])
    assert om.predictive_error(TRUTH, draws, 100.0, 501) == 0.0                     # baseline and noise do not count
    far = {**{k: np.array([v]) for k, v in TRUTH.items()}, "a": np.array([1e4])}
    x = np.linspace(0, 100, 501)
    area = float(np.sum(np.diff(x) * 0.5 * (om.curve_mean(x, TRUTH, True)[1:] + om.curve_mean(x, TRUTH, True)[:-1])))
    assert om.predictive_error(TRUTH, far, 100.0, 501) == pytest.approx(area / TRUTH["h"])


# --- designs ----------------------------------------------------------------
def test_uniform_sequence_is_supp_fig_s8() -> None:
    """Sets read off Supp Fig S8 (arXiv 2610.15000v1) at n = 3, 5, 8, 16, 24."""
    s = om.nested_uniform_sequence(64, n_bits=7, shift=77, x_max=100)
    assert sorted(s[:3]) == [13, 45, 77]
    assert sorted(s[:5]) == [13, 29, 45, 77, 93]
    assert sorted(s[:8]) == [5, 13, 29, 45, 61, 69, 77, 93]
    assert sorted(s[:16]) == [5, 9, 13, 21, 29, 37, 41, 45, 53, 61, 69, 73, 77, 85, 89, 93]
    assert sorted(s[:24]) == [*range(1, 46, 4), *range(53, 98, 4)]
    assert len(set(s)) == 64 and s.max() == 100


def test_ml_pest_converges_to_the_50_percent_point() -> None:
    from scipy.stats import norm

    kw = dict(cutoff=0.05, relative_spread=0.07, t_max=100.0, t_step=0.1, plateau_tol=1e-9)
    rng = np.random.default_rng(1)
    x, y = [0.0, 13.0, 45.0, 77.0], [0.01, 0.01, 0.01, 1.0]
    first = om.ml_pest_estimate(np.array(x), np.array(y), **kw)
    assert 45.0 < first < 77.0
    for _ in range(80):
        x.append(om.ml_pest_estimate(np.array(x), np.array(y), **kw))
        y.append(1.0 if rng.random() < norm.cdf((x[-1] - 60.0) / 4.2) else 0.01)
    assert abs(om.ml_pest_estimate(np.array(x), np.array(y), **kw) - 60.0) < 2.5
    assert om.ml_pest_estimate(np.array([50.0]), np.array([0.01]), **kw) > 85.0     # plateau mean: go up


# --- NUTS model -------------------------------------------------------------
def _small_cfg(tmp_path: Any, *extra: str) -> dict[str, Any]:
    fixed = "{" + ", ".join(f"{k}: {v}" for k, v in TRUTH.items()) + "}"
    return ob.load_config(CONFIG.format("simulated"), [
        f"output_root={tmp_path.as_posix()}", "truth.source=fixed", f"truth.fixed={fixed}", "truth.n_subjects=1",
        "runtime.num_cores=null", "budget=6", "score_at=[3, 6]", "model.num_warmup=150", "model.num_samples=100",
        "grid.n_points=21", *extra])


def test_parameter_recovery_and_reproducibility(jax_env: None) -> None:
    cfg = ob.load_config(CONFIG.format("simulated"))
    m = om.OnmepModel(**cfg["model"])
    x = np.concatenate([np.zeros(8), om.nested_uniform_sequence(64, 7, 77, 100)])   # [72]
    y = ob.simulate_responses(x, TRUTH, np.random.default_rng(0))
    m.fit(x, y, seed=1)
    d, diag = m.draws, m.fit_diagnostics()
    assert set(diag) == set(om.ONMEP_DIAGNOSTIC_KEYS) and diag["onmep_n_draws"] == 1600
    assert diag["onmep_max_rhat"] < 1.05
    for k in ("a", "g", "h"):
        lo, hi = np.quantile(d[k], [0.005, 0.995])
        assert lo < TRUTH[k] < hi, (k, lo, hi)
    assert om.threshold_error(TRUTH, d) < 1.5 and om.predictive_error(TRUTH, d, 100.0, 501) < 4.0
    m.fit(x, y, seed=1)
    np.testing.assert_array_equal(d["a"], m.draws["a"])
    m.fit(x, y, seed=2)
    assert not np.array_equal(d["a"], m.draws["a"])
    with pytest.raises(ValueError):
        m.fit(np.array([1.0]), np.array([0.0]))


def test_padding_and_units(jax_env: None) -> None:
    """Masked padding leaves the posterior draws unchanged; rescaled responses give the rescaled predictive."""
    cfg = ob.load_config(CONFIG.format("simulated"))["model"]
    x = np.linspace(5.0, 100.0, 12)
    y = ob.simulate_responses(x, TRUTH, np.random.default_rng(0))
    fits = []
    for pad, scale, rule in ((12, 1.0, "observed_max"), (20, 1.0, "observed_max"), (12, 1000.0, "observed_max")):
        m = om.OnmepModel(**{**cfg, "max_obs": pad, "num_warmup": 200, "num_samples": 200, "y_rule": rule})
        m.fit(x, scale * y, seed=1)
        fits.append((m.predict(x), m.log_density(x, scale * y)))
    np.testing.assert_allclose(fits[0][0][0], fits[1][0][0], rtol=0.15)             # same posterior, other rounding
    np.testing.assert_allclose(1000.0 * fits[0][0][0], fits[2][0][0], rtol=0.15)
    np.testing.assert_allclose(fits[0][1] - np.log(1000.0), fits[2][1], atol=0.5)


def test_log_density_integrates_to_one_with_mixture(jax_env: None) -> None:
    cfg = ob.load_config(CONFIG.format("pool_hbmep_bipolar"))["model"]
    m = om.OnmepModel(**{**cfg, "num_warmup": 200, "num_samples": 200})
    x = np.linspace(5.0, 100.0, 12)
    m.fit(x, 50.0 * ob.simulate_responses(x, TRUTH, np.random.default_rng(0)), seed=1)
    y = np.exp(np.linspace(np.log(1e-6), np.log(1e5), 40001))                       # [G] raw units
    dens = np.exp(m.log_density(np.full(y.size, 70.0), y))
    assert float(np.sum(np.diff(y) * 0.5 * (dens[1:] + dens[:-1]))) == pytest.approx(1.0, abs=5e-3)
    assert np.isneginf(m.log_density(np.array([70.0]), np.array([0.0])))[0]


# --- driver -----------------------------------------------------------------
def test_simulated_run_is_paired_and_reproducible(jax_env: None, tmp_path: Any) -> None:
    import pandas as pd

    out = []
    for tag in ("one", "two"):
        run_dir = ob.run(_small_cfg(tmp_path, f"tag={tag}"))
        out.append(pd.read_csv(os.path.join(run_dir, "steps.csv")))
    cols = [c for c in out[0].columns if "time" not in c]
    pd.testing.assert_frame_equal(out[0][cols], out[1][cols])
    start = out[0][out[0]["n"] == 3]
    assert len(start) == 5 and start["threshold_error"].nunique() == 1              # every design, same three stimuli
    end = out[0][out[0]["n"] == 6]
    assert end[["threshold_error", "predictive_error", "heldout_log_density", "onmep_max_rhat"]].notna().all().all()
    cell = np.load(os.path.join(run_dir, "cells", "s00000__eig.npz"))
    assert cell["x"].size == 8 + 6 and np.all(cell["x"][:8] == 0.0)
    with pytest.raises(RuntimeError):
        ob.run(_small_cfg(tmp_path, "tag=two", "seed=1"))                           # never mixes configurations


@pytest.mark.parametrize("kind", ["eig", "uniform"])
def test_pool_design_uses_recorded_trials_once(jax_env: None, kind: str) -> None:
    from pfns4neurostim.evaluation import reconstruction as rc

    cfg = ob.load_config(CONFIG.format("pool_hbmep_bipolar"))
    x = np.linspace(20.0, 400.0, 15)                                                # [S] uA
    y = 300.0 * ob.simulate_responses(x / 4.0, TRUTH, np.random.default_rng(0))
    task = ReconTask(task_id="toy/onmep", dataset="toy", axes=("amplitude",), X_sites=x[:, None],
                     trials=tuple(np.array([v]) for v in y))
    model = om.OnmepModel(**{**cfg["model"], "num_warmup": 150, "num_samples": 100})
    prop = ob.Proposer({"kind": kind}, model, cfg)
    steps, seq = ob.run_pool_design(task, prop, model, rep=0, seed=42, budget=9, n_init=5, requery=False,
                                    x_rule="fraction_of_max", min_sites=5, floor_nats=-20.0)
    assert len(set(seq.site_indices)) == 9 and len(steps) == 5
    np.testing.assert_allclose(seq.values, y[seq.site_indices])
    expected = rc.init_rng(task, 0, 42).choice(15, size=5, replace=False)
    assert seq.site_indices[:5] == expected.tolist()                                # the BED run's own initial design
    assert np.all(steps["lpd_mean"] >= steps["heldout_log_density"] - 1e-12)        # the floor only raises
    assert steps[["rmse_norm_all", "r2_all", "lpd_mean"]].notna().all().all()


def test_config_rejects_unknown_keys_and_designs() -> None:
    with pytest.raises(KeyError):
        ob.load_config(CONFIG.format("simulated"), ["budgett=3"])
    with pytest.raises(ValueError):
        ob.load_config(CONFIG.format("pool_ninds_apb"), ["run_designs=[ml_pest]"])
