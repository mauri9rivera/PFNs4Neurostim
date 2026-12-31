"""BED Step 9: the moved predictive helpers, the fantasy estimators and the four BED acquisitions.

* the helpers moved from ``analysis/bayes_update.py`` reproduce golden values recorded before the move, and the Hyp C
  identity fingerprint is unchanged;
* EIG and IMSE through the generic estimator match independently coded GP closed forms on GP-fixed (EPIG converges
  to its closed form as K grows);
* a toy engine whose post-fantasy variance depends on y exercises the averaging over strata (the GP check cannot);
* the BED scores never refit the loop's surrogate, honour the candidate subsample and the flat-context rule;
* one slow test runs the TabPFN refit engine for real.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pfns4neurostim.acquisition.base import BOState, acquire
from pfns4neurostim.acquisition.registry import ACQUISITION_REGISTRY, BED_ACQUISITIONS, build_acquisition
from pfns4neurostim.models import predictive as P
from pfns4neurostim.models.fantasy import (GP_CLOSED_FORM_ESTIMATOR, GP_CLOSED_FORM_UNUSED_PARAMS, GPFrozenEngine,
                                           eig_components, fantasy_eig, fantasy_eig_mixture, fantasy_epig, fantasy_imse,
                                           fantasy_imse_mixture, gp_closed_form, predictive_variance, uses_gp_closed_form)
from pfns4neurostim.models.registry import build_surrogate

GP_FIXED = {"lengthscale": 0.3, "outputscale": 1.0, "noise": 0.05}
MECHANISM_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "experiment" / "mechanism_bayes_update_nhp.yaml"


# ---------------------------------------------------------------------------
# Moved helpers: golden values recorded on 2026-11-25 before the move, and the Hyp C identity
# ---------------------------------------------------------------------------
def test_gauss_strata_golden() -> None:
    y, w = P.gauss_strata_nodes(0.3, 1.7, 5)
    np.testing.assert_allclose(y, [-2.0796763234663715, -0.6042352112569433, 0.3, 1.2042352112569439,
                                   2.6796763234663707], rtol=0, atol=1e-14)
    np.testing.assert_allclose(w, 0.2)


def test_bar_helpers_golden() -> None:
    """Same criterion and logits as ``tests/analysis/test_strata_quadrature.py``."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tabpfn")
    from tabpfn.architectures.base.bar_distribution import FullSupportBarDistribution  # noqa: PLC0415

    n_bars = 300

    def criterion() -> Any:
        inner = torch.linspace(-3.0, 3.0, n_bars - 1)
        return FullSupportBarDistribution(torch.cat([torch.tensor([-60.0]), inner, torch.tensor([60.0])]))

    def logits(tail: float = 1e-3) -> Any:
        x = torch.linspace(-3.0, 3.0, n_bars)
        p = torch.exp(-0.5 * ((x - 0.3) / 0.7) ** 2)
        p = p / p.sum() * (1.0 - 2.0 * tail)
        p[0], p[-1] = tail, tail
        return p.log()[None, :]                                            # [1, n_bars]

    golden = {"halfnormal": (0.3002355694770813, 15.602590785158611),
              "uniform": (0.3002355166375543, 3.0180551696308227),
              "central": (0.3008371950355272, 0.49284339144508743)}
    for measure, (m, v) in golden.items():
        mean, var = P.bar_moments(criterion(), logits(), measure)
        assert mean[0] == pytest.approx(m, rel=1e-12) and var[0] == pytest.approx(v, rel=1e-12)
    probs = torch.softmax(logits()[0].double(), -1)
    np.testing.assert_allclose(P.bar_strata_means(criterion(), probs, 0.01, 0.99, 5),
                               [-0.6292769953812729, -0.06500388462074164, 0.3009539247213923, 0.6668953259455201,
                                1.2309625181311425], rtol=1e-12)


def test_hyp_c_identity_fingerprint_unchanged() -> None:
    """Every code-derived part of a Hyp C bayes_update cell identity, hashed before the helpers moved (2026-11-25).

    The hash also covers the current content of ``mechanism_bayes_update_nhp.yaml``: a deliberate edit of that config
    changes it, and the expected value must then be re-recorded. A change here *without* such an edit is a bug.
    """
    from pfns4neurostim.analysis import bayes_update as B  # noqa: PLC0415
    from pfns4neurostim.evaluation.cache import cell_key  # noqa: PLC0415
    from pfns4neurostim.experiments import mechanism as M  # noqa: PLC0415

    cfg = M.load_mechanism_config(str(MECHANISM_CONFIG))
    p = cfg.params
    ident = {"engine_params": {e: [M._engine_params(e, p, d) for d in range(int(p["n_context_draws"]))]
                               for e in p["engines"]},
             **{k: p[k] for k in ("references", "anchors", "quadrature", "eps", "y_grid", "shared", "far_pitch")},
             "cdf_readouts": list(B.CDF_READOUTS),
             "revisits": [M._revisit_identity(p, int(t)) for t in cfg.context_sizes]}
    # Re-recorded 2026-12-24: gp_params / fixed_gp_params switched to Matern-5/2 + Adam (was 98beedcd8926).
    assert cell_key(ident) == "e3674409d1b6"


# ---------------------------------------------------------------------------
# Predictives
# ---------------------------------------------------------------------------
def test_gaussian_entropy_closed_form() -> None:
    g = P.GaussianPredictive(np.array([0.0, 1.0]), np.array([1.0, 4.0]))
    np.testing.assert_allclose(g.entropy("central"), 0.5 * np.log(2 * np.pi * np.e * np.array([1.0, 4.0])))


def test_bar_entropy_of_a_uniform_interior() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tabpfn")
    from tabpfn.architectures.base.bar_distribution import FullSupportBarDistribution  # noqa: PLC0415

    crit = FullSupportBarDistribution(torch.tensor([-50.0, 0.0, 1.0, 2.0, 4.0, 50.0]))   # 5 buckets
    p = torch.tensor([[1e-3, 0.25, 0.25, 0.497, 1e-3]])                    # interior density 0.25 / unit on [0, 4]
    h = P.bar_entropy(crit, p.log(), "central")
    assert h[0] == pytest.approx(np.log(4.0), abs=2e-3)                    # uniform on a width-4 interval
    with pytest.raises(ValueError, match="halfnormal"):
        P.bar_entropy(crit, p.log(), "halfnormal")
    y, w = P.BarSitePredictive(crit, p.log()).strata_nodes(0, 4, "central")
    np.testing.assert_allclose(y, [0.5, 1.5, 2.5, 3.5], atol=1e-2)          # quartile midpoints of U(0, 4)


# ---------------------------------------------------------------------------
# GP closed-form checks (generic estimator, frozen engine, independent formulas)
# ---------------------------------------------------------------------------
def _fitted_gp(seed: int = 0) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pool = rng.random((25, 2))                                             # [N, 2]
    obs = np.array([0, 3, 7, 7, 12])                                       # a repeat included
    y = np.sin(4 * pool[obs, 0]) + 0.1 * rng.standard_normal(len(obs))
    gp = build_surrogate("gp_naive", **GP_FIXED)
    gp.fit(pool[obs], y)
    return gp, pool, obs, y


def test_eig_matches_gp_closed_form() -> None:
    gp, pool, obs, y = _fitted_gp()
    engine = GPFrozenEngine(gp._model)
    engine.fit(pool[obs], y)
    eig = fantasy_eig(engine, pool, n_strata=8, tail_measure="central")
    hp = gp._model.hyperparameters()
    s_n2 = hp["noise"]
    s_f2 = np.diag(gp._model.posterior_covariance(pool))                  # latent posterior variance [N]
    s_y2 = s_f2 + s_n2
    closed = 0.5 * np.log(s_y2 ** 2 / (s_n2 * (s_y2 + s_f2)))
    np.testing.assert_allclose(eig, closed, rtol=1e-6, atol=1e-9)


def test_imse_matches_rank_one_update() -> None:
    gp, pool, obs, y = _fitted_gp(1)
    engine = GPFrozenEngine(gp._model)
    engine.fit(pool[obs], y)
    Q = pool[::2]                                                          # integration sites [M, 2]
    imse = fantasy_imse(engine, pool, Q, n_strata=4, tail_measure="central")
    s_n2 = gp._model.hyperparameters()["noise"]
    C = gp._model.posterior_covariance(np.vstack([Q, pool]))             # latent posterior cov over [Q; pool]
    M = len(Q)
    var_q = np.diag(C)[:M]                                                 # [M]
    c_qx = C[:M, M:]                                                       # [M, N]
    c_xx = np.diag(C)[M:]                                                  # [N]
    closed = np.mean(var_q[:, None] - c_qx ** 2 / (c_xx + s_n2)[None, :], axis=0) + s_n2   # [N]
    np.testing.assert_allclose(imse, closed, rtol=1e-6, atol=1e-9)


def _gp_epig_closed(gp: Any, pool: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """mean_q -1/2 log(1 - rho_xq^2), rho_xq the predictive correlation of y_x and y_q (noise included), shape [N]."""
    s_n2 = gp._model.hyperparameters()["noise"]
    C = gp._model.posterior_covariance(np.vstack([Q, pool]))             # latent posterior cov over [Q; pool]
    M = len(Q)
    c_qx = C[:M, M:]                                                       # [M, N]
    v_q = np.diag(C)[:M] + s_n2                                            # [M]
    v_x = np.diag(C)[M:] + s_n2                                            # [N]
    rho2 = c_qx ** 2 / (v_q[:, None] * v_x[None, :])                       # [M, N]
    return np.mean(-0.5 * np.log1p(-rho2), axis=0)


def test_epig_converges_to_gp_closed_form() -> None:
    gp, pool, obs, y = _fitted_gp(3)
    engine = GPFrozenEngine(gp._model)
    engine.fit(pool[obs], y)
    Q = pool[::3]                                                          # targets [M, 2]
    closed = _gp_epig_closed(gp, pool, Q)
    errs = {K: np.max(np.abs(fantasy_epig(engine, pool, Q, n_strata=K, tail_measure="central") - closed))
            for K in (4, 64)}
    assert errs[64] < 0.02 * closed.max() and errs[64] < errs[4]
    ranks = fantasy_epig(engine, pool, Q, n_strata=64, tail_measure="central")
    assert int(np.argmax(ranks)) == int(np.argmax(closed))


def test_gp_closed_form_reproduces_the_strata_estimator() -> None:
    """EIG and IMSE equal the strata estimator exactly (y-free GP update); EPIG equals the independent closed form
    and the K = 64 strata estimate to its tolerance (user, 2026-12-01: the GP scores in closed form)."""
    gp, pool, obs, y = _fitted_gp(4)
    engine = GPFrozenEngine(gp._model)
    engine.fit(pool[obs], y)
    Q = pool[::2]                                                          # [M, 2]
    np.testing.assert_allclose(gp_closed_form(engine, "eig", pool, Q),
                               fantasy_eig(engine, pool, n_strata=8, tail_measure="central"), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(gp_closed_form(engine, "imse", pool, Q),
                               fantasy_imse(engine, pool, Q, n_strata=4, tail_measure="central"), rtol=1e-6, atol=1e-9)
    closed = gp_closed_form(engine, "epig", pool, Q)
    np.testing.assert_allclose(closed, _gp_epig_closed(gp, pool, Q), rtol=1e-10, atol=1e-12)
    strata = fantasy_epig(engine, pool, Q, n_strata=64, tail_measure="central")
    assert np.max(np.abs(strata - closed)) < 0.02 * closed.max()
    with pytest.raises(ValueError, match="no closed form"):
        gp_closed_form(engine, "max_variance", pool, Q)


def test_gp_closed_form_conditions_on_the_engine_context() -> None:
    """The closed form reads the engine's own context, not the GP's fitted one."""
    gp, pool, obs, y = _fitted_gp(5)
    engine = GPFrozenEngine(gp._model)
    engine.fit(pool[obs[:3]], y[:3])                                       # a shorter context than the fit's
    s_n2 = gp._model.hyperparameters()["noise"]
    s_f2 = np.diag(gp._model.posterior_covariance(pool, X_train=pool[obs[:3]], y_train=y[:3]))
    s_y2 = s_f2 + s_n2
    np.testing.assert_allclose(gp_closed_form(engine, "eig", pool, pool),
                               0.5 * np.log(s_y2 ** 2 / (s_n2 * (s_y2 + s_f2))), rtol=1e-10)


@pytest.mark.parametrize("name", ["eig", "imse", "epig"])
def test_gp_bed_score_uses_the_closed_form(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A GP-family surrogate never reaches the strata estimators, and scores the closed form on the subsample."""
    import pfns4neurostim.acquisition.registry as R  # noqa: PLC0415

    def boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the GP must not use the K-strata estimator")

    for fn in ("fantasy_eig", "fantasy_imse", "fantasy_epig"):
        monkeypatch.setattr(R, fn, boom)
    gp, pool, obs, y = _fitted_gp(6)
    assert gp.family == "gp" and uses_gp_closed_form(gp.family, name)
    spec, params = build_acquisition(name, {"n_candidates": 10})
    state = BOState(tuple(int(i) for i in obs), tuple(float(v) for v in y), 0, 10, n_dims=2)
    scores = spec.score_fn(gp, pool, state, np.random.default_rng(3), params)
    chosen = np.flatnonzero(np.isfinite(scores))
    assert len(chosen) == 10
    engine = GPFrozenEngine(gp._model)
    engine.fit(pool[obs], y)
    want = gp_closed_form(engine, name, pool[chosen], pool)
    np.testing.assert_allclose(scores[chosen], -want if name == "imse" else want, rtol=1e-10)


def test_closed_form_rule_and_cell_identity() -> None:
    """GP fantasy rows carry the estimator and drop K / tail; every other row keeps its acquisition block."""
    from pfns4neurostim.experiments import bed_reconstruction as br  # noqa: PLC0415

    for crit in ("eig", "imse", "epig"):
        d = {"name": f"{crit}_gp", "kind": "active", "acquisition": crit, "params": {}, "models": ["gp_mll"]}
        block = br._identity_acquisition(d, "gp_mll")
        assert block["estimator"] == GP_CLOSED_FORM_ESTIMATOR
        assert not set(GP_CLOSED_FORM_UNUSED_PARAMS) & set(block["params"])
        pfn = {**d, "params": {"n_strata": 32}, "models": ["tabpfn_v2_5"]}
        assert br._identity_acquisition(pfn, "tabpfn_v2_5") == br._acquisition_block(pfn)
    mv = {"name": "max_variance_gp", "kind": "active", "acquisition": "max_variance", "params": {}, "models": ["gp_mll"]}
    assert br._identity_acquisition(mv, "gp_mll") == br._acquisition_block(mv)
    rnd = {"name": "random", "kind": "active", "acquisition": "random", "params": {}, "models": None}
    assert br._identity_acquisition(rnd, None) == br._acquisition_block(rnd)
    assert not uses_gp_closed_form("pfn", "epig") and not uses_gp_closed_form("gp", "max_entropy")


def test_epig_is_zero_when_the_fantasy_moves_nothing() -> None:
    X = np.zeros((3, 1))
    epig = fantasy_epig(ToyEngine(), X, X, n_strata=8, tail_measure="central")   # every fantasy has mean 0
    assert np.all(np.abs(epig) < 0.5)                                       # same-mean mixture: H[mix] >= mean H only
    assert np.all(epig >= -1e-6)


def test_bar_density_integrates_to_one() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tabpfn")
    from tabpfn.architectures.base.bar_distribution import FullSupportBarDistribution  # noqa: PLC0415

    crit = FullSupportBarDistribution(torch.linspace(-3.0, 3.0, 61))
    logits = torch.randn(2, 60, generator=torch.Generator().manual_seed(0))
    pred = P.BarSitePredictive(crit, logits)
    y = np.repeat(np.linspace(-3.5, 3.5, 70001)[:, None], 2, axis=1)       # [G, 2]
    for tail in P.ENTROPY_TAIL_MEASURES:
        mass = np.trapz(pred.density(y, tail), y, axis=0)
        np.testing.assert_allclose(mass, 1.0, atol=2e-3)
    with pytest.raises(ValueError):
        pred.density(y, "halfnormal")


# ---------------------------------------------------------------------------
# A y-dependent fantasy: the averaging over strata is exercised
# ---------------------------------------------------------------------------
class ToyEngine:
    """Gaussian predictive N(0, 1) at every site; after a fantasy y, the variance is exp(-y^2) + 0.1 everywhere."""

    name = "toy"

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.n_fits = getattr(self, "n_fits", 0) + 1

    def predictive(self, Q: np.ndarray) -> P.GaussianPredictive:
        return P.GaussianPredictive(np.zeros(len(Q)), np.ones(len(Q)))

    def fantasize(self, x: np.ndarray, ys: np.ndarray, Q: np.ndarray) -> list[P.GaussianPredictive]:
        return [P.GaussianPredictive(np.zeros(len(Q)), np.full(len(Q), np.exp(-yk ** 2) + 0.1)) for yk in ys]


def _toy_expected_eig() -> float:
    """H[N(0,1)] - E_y[1/2 log(2 pi e (exp(-y^2) + 0.1))], y ~ N(0, 1), by dense quadrature.

    The K -> infinity limit of the stored ``eig`` formula, not a mutual information: ToyEngine is incoherent.
    """
    y = np.linspace(-9, 9, 200001)
    pdf = np.exp(-0.5 * y ** 2) / np.sqrt(2 * np.pi)
    h1 = np.trapz(pdf * 0.5 * np.log(2 * np.pi * np.e * (np.exp(-y ** 2) + 0.1)), y)
    return 0.5 * np.log(2 * np.pi * np.e) - h1


def test_strata_averaging_converges_on_a_y_dependent_fantasy() -> None:
    X = np.zeros((3, 1))
    exact = _toy_expected_eig()
    errs = {K: abs(fantasy_eig(ToyEngine(), X, K, "central")[0] - exact) for K in (1, 8, 64)}
    assert errs[64] < 0.01 < errs[1] and errs[64] < errs[8] < errs[1]


def test_mixture_criteria_converge_to_the_gp_closed_forms() -> None:
    gp, pool, obs, y = _fitted_gp()
    engine = GPFrozenEngine(gp._model)
    engine.fit(pool[obs], y)
    for fn, name in ((lambda k: fantasy_eig_mixture(engine, pool, k, "central"), "eig_mixture"),
                     (lambda k: fantasy_imse_mixture(engine, pool, pool, k, "central"), "imse_mixture")):
        exact = gp_closed_form(engine, name, pool, pool)
        err = {k: float(np.abs(fn(k) / exact - 1.0).max()) for k in (8, 32, 128)}
        assert err[128] < err[32] < err[8] and err[128] < 0.01
    prior_var = float(np.mean(predictive_variance(engine, pool, "central")))
    np.testing.assert_allclose(gp_closed_form(engine, "imse_mixture", pool, pool),
                               prior_var - gp_closed_form(engine, "imse", pool, pool), rtol=1e-9)   # total variance
    np.testing.assert_allclose(gp_closed_form(engine, "eig_mixture", pool, pool),
                               gp_closed_form(engine, "eig", pool, pool))


def test_eig_components_bracket_the_latent_information_of_a_gp() -> None:
    """Replicate information <= I(y_x; f_x) <= description-length value, and no incoherence, for an exact GP."""
    gp, pool, obs, y = _fitted_gp()
    engine = GPFrozenEngine(gp._model)
    engine.fit(pool[obs], y)
    c = eig_components(engine, pool, 256, "central")
    s_n2 = engine.noise_variance()
    rho = 1.0 - s_n2 / predictive_variance(engine, pool, "central")               # [N] s_f^2 / s_y^2
    latent = -0.5 * np.log1p(-rho)
    np.testing.assert_allclose(c["eig_dl"], -0.5 * np.log1p(-rho ** 2) + rho / (1.0 + rho), rtol=0.01)
    assert (c["eig_mixture"] <= latent).all() and (latent <= c["eig_dl"]).all()
    assert np.abs(c["incoherence"]).max() < 0.01


def test_incoherent_engine_biases_eig_but_not_the_mixture_form() -> None:
    """ToyEngine's fantasies never move the mean and average a variance of about 0.68, against 1 before: incoherent."""
    c = eig_components(ToyEngine(), np.zeros((1, 1)), 64, "central")
    assert c["eig_mixture"][0] >= 0.0 and c["incoherence"][0] > 0.1
    assert c["eig"][0] == pytest.approx(c["eig_mixture"][0] + c["incoherence"][0])
    X = np.zeros((1, 1))
    np.testing.assert_allclose(fantasy_eig_mixture(ToyEngine(), X, 16, "central"),
                               fantasy_epig(ToyEngine(), X, X, 16, "central"))     # EPIG with the single target x
    assert fantasy_imse_mixture(ToyEngine(), X, X, 16, "central")[0] == 0.0        # no mean ever moves


# ---------------------------------------------------------------------------
# Scoring through the registry
# ---------------------------------------------------------------------------
class ToySurrogate:
    """Adapter stand-in: hands out ToyEngine and fails if anyone refits it."""

    def __init__(self) -> None:
        self.engine = ToyEngine()

    def fantasy_engine(self) -> ToyEngine:
        return self.engine

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        raise AssertionError("a BED score must never refit the loop's surrogate")


@pytest.mark.parametrize("name", BED_ACQUISITIONS)
def test_bed_scores_subsample_and_flat_rule(name: str) -> None:
    spec, params = build_acquisition(name, {"n_strata": 4, "n_candidates": 5})
    pool = np.linspace(0, 1, 12)[:, None]
    state = BOState((0, 3), (1.0, 2.0), 0, 10, n_dims=1)
    scores = spec.score_fn(ToySurrogate(), pool, state, np.random.default_rng(0), params)
    assert np.isfinite(scores).sum() == 5 and np.isneginf(scores).sum() == 7
    flat = BOState((0, 3), (1.0, 1.0), 0, 10, n_dims=1)
    assert (spec.score_fn(ToySurrogate(), pool, flat, np.random.default_rng(0), params) == 0).all()
    empty = BOState((), (), 0, 10, n_dims=1)
    assert (spec.score_fn(ToySurrogate(), pool, empty, np.random.default_rng(0), params) == 0).all()


def test_bed_params_validated() -> None:
    for bad in ({"tail_measure": "halfnormal"}, {"n_strata": 0}, {"n_candidates": -1}, {"fantasy_engine": "x"}):
        with pytest.raises(ValueError):
            build_acquisition("eig", bad)
    assert all(ACQUISITION_REGISTRY[n].needs_surrogate for n in BED_ACQUISITIONS)


@pytest.mark.parametrize("name", BED_ACQUISITIONS)
def test_gp_scores_leave_the_loop_surrogate_unchanged(name: str) -> None:
    gp, pool, obs, y = _fitted_gp(2)
    before = gp.predict_marginals(pool)
    spec, params = build_acquisition(name, {"n_strata": 4})
    state = BOState(tuple(int(i) for i in obs), tuple(float(v) for v in y), 0, 10, n_dims=2)
    res = acquire(spec.score_fn, gp, pool, state, np.random.default_rng(1), params)
    after = gp.predict_marginals(pool)
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    assert 0 <= res.index < len(pool)
    if name in ("max_variance", "max_entropy", "eig"):
        # homoscedastic GP: the three site-local criteria pick the same site
        sd = gp.predict_marginals(pool)[1]
        assert res.index in np.flatnonzero(np.isclose(sd, sd.max()))


# ---------------------------------------------------------------------------
# TabPFN refit engine (slow: real model)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_tabpfn_refit_engine_raw_scale_and_no_mutation() -> None:
    pytest.importorskip("tabpfn")
    rng = np.random.default_rng(0)
    pool = rng.random((20, 2))
    obs = np.arange(8)
    y = 1000.0 + np.sin(4 * pool[obs, 0])                                  # far from 0: raw-scale check
    pfn = build_surrogate("tabpfn_v2_5", random_state=0)
    pfn.fit(pool[obs], y)
    before = pfn.predict_marginals(pool)
    engine = pfn.fantasy_engine()
    engine.fit(pool[obs], y)
    var = engine.predictive(pool).variance("central")
    crit, logits = pfn.predict_bars(pool)
    mean, _ = P.bar_moments(crit, logits, "central")
    assert np.all(np.abs(mean - 1000.0) < 3.0) and np.all(var < 4.0)      # borders on the raw y scale
    spec, params = build_acquisition("eig", {"n_strata": 2, "n_candidates": 2})
    state = BOState(tuple(int(i) for i in obs), tuple(float(v) for v in y), 0, 10, n_dims=2)
    acquire(spec.score_fn, pfn, pool, state, np.random.default_rng(0), params)
    after = pfn.predict_marginals(pool)
    np.testing.assert_allclose(before[0], after[0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(before[1], after[1], rtol=0, atol=1e-6)


def _np(a: Any) -> np.ndarray:
    """A tensor or array as a float64 NumPy array."""
    return np.asarray(a.detach().cpu() if hasattr(a, "detach") else a, dtype=np.float64)


@pytest.mark.slow
@pytest.mark.parametrize("y_offset", [0.0, 1000.0])
def test_batched_refit_engine_reproduces_the_refit(y_offset: float) -> None:
    """One batched forward per candidate gives the refits' fantasies: bucket probabilities, borders and criteria.

    CPU, fp32 forward on both sides; the batch differs from K separate forwards only by float noise.
    """
    pytest.importorskip("tabpfn")
    from pfns4neurostim.models.fantasy import BatchedRefitEngine, RefitEngine  # noqa: PLC0415

    rng = np.random.default_rng(1)
    pool = rng.random((14, 2))
    obs = np.arange(7)
    y = y_offset + np.exp(rng.normal(size=obs.size))                       # skewed, as recruitment responses are
    pfn = build_surrogate("tabpfn_v2_5", random_state=0)
    pfn.fit(pool[obs], y)
    batched = pfn.fantasy_engine()
    assert isinstance(batched, BatchedRefitEngine)
    reference = batched.reference
    assert isinstance(reference, RefitEngine)
    batched.fit(pool[obs], y)
    ys = y_offset + np.array([0.05, 0.8, 2.5, 9.0])                         # inside and far outside the observed range
    for x in pool[[8, 12]]:
        got = batched.fantasize(x, ys, pool)
        want = reference.fantasize(x, ys, pool)
        for g, w in zip(got, want):
            np.testing.assert_allclose(g.criterion.borders.numpy(), w.criterion.borders.numpy(), rtol=1e-5, atol=1e-6)
            pg = _np(P._bar_probs(g.criterion, g.logits, "uniform"))        # [M, bars]
            pw = _np(P._bar_probs(w.criterion, w.logits, "uniform"))
            assert np.max(np.abs(pg - pw)) < 1e-4
            mg, vg = g.moments("central")
            mw, vw = w.moments("central")
            np.testing.assert_allclose(mg, mw, rtol=1e-4, atol=1e-4 * (1.0 + abs(y_offset)))
            np.testing.assert_allclose(vg, vw, rtol=1e-3, atol=1e-6)
    from pfns4neurostim.models.fantasy import fantasy_eig, fantasy_epig, fantasy_imse  # noqa: PLC0415

    cand = pool[7:]                                                          # the criteria agree as well
    for eng_a, eng_b in ((batched, reference),):
        np.testing.assert_allclose(fantasy_eig(eng_a, cand, 4, "central"), fantasy_eig(eng_b, cand, 4, "central"),
                                   rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(fantasy_imse(eng_a, cand, pool, 4, "central"),
                                   fantasy_imse(eng_b, cand, pool, 4, "central"), rtol=1e-3, atol=1e-6)
        np.testing.assert_allclose(fantasy_epig(eng_a, cand, pool, 4, "central"),
                                   fantasy_epig(eng_b, cand, pool, 4, "central"), rtol=1e-3, atol=1e-4)
