"""Kernel / optimizer as GP config params (2026-12-24): Matern-5/2 closed forms, legacy versions kept byte-identical.

Hyp A / B / C switch GP-MLL to Matern-5/2 fitted by Adam (100 steps, lr 0.08, one start) and GP-fixed to Matern-5/2;
BED keeps RBF + L-BFGS, so its version strings and cache identities must not move.
"""
from __future__ import annotations

import glob

import gpytorch
import numpy as np
import pytest
import torch

from pfns4neurostim.analysis import bayes_update as B
from pfns4neurostim.config import _load_group, load_experiment_config
from pfns4neurostim.models.gp.exact_gp import ExactGP
from pfns4neurostim.models.gp.surrogates import GPSurrogate, NaiveGPSurrogate
from pfns4neurostim.models.registry import (
    GP_MLL_LEGACY_VERSION,
    GP_NAIVE_LEGACY_VERSION,
    build_surrogate,
    model_version,
)

HYP_AB_CONFIGS = sorted(glob.glob("configs/experiment/hyp_a_*.yaml") + glob.glob("configs/experiment/stress_*.yaml"))
ADAM_MATERN = {"kernel": "matern52", "optimizer": "adam", "n_opt_steps": 100, "lr": 0.08, "n_restarts": 1}


def _data(n: int = 30, d: int = 2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A smooth 2-D test function on random [0, 1]^2 points, with a little noise."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))                                                         # [n, d]
    y = np.sin(3.0 * X[:, 0]) + np.cos(2.0 * X[:, 1]) + 0.05 * rng.standard_normal(n)  # [n]
    return X, y


def test_matern_closed_form_matches_gpytorch() -> None:
    """The float64 Matern-5/2 closed form equals gpytorch's kernel at ordinary lengthscales."""
    rng = np.random.default_rng(1)
    A, Bm = rng.random((17, 3)), rng.random((11, 3))                               # [17, 3], [11, 3]
    ls = np.array([0.2, 0.5, 1.3])
    hp = {"kernel": "matern52", "lengthscale": ls, "outputscale": 0.7}
    k = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=3).double()
    k.lengthscale = torch.as_tensor(ls)
    ref = 0.7 * k(torch.as_tensor(A), torch.as_tensor(Bm)).to_dense().detach().numpy()  # [17, 11]
    np.testing.assert_allclose(GPSurrogate._cov(A, Bm, hp), ref, rtol=1e-10, atol=1e-12)


def test_matern_closed_form_psd_at_extreme_lengthscale() -> None:
    """Direct differences keep the Matern Gram matrix PSD where the squared-distance identity cancels."""
    rng = np.random.default_rng(2)
    X = rng.random((60, 2))                                                        # [60, 2]
    hp = {"kernel": "matern52", "lengthscale": np.array([3e-9, 0.4]), "outputscale": 1.0}
    lam = np.linalg.eigvalsh(GPSurrogate._cov(X, X, hp))
    assert lam.min() > -1e-10 * lam.max()


def test_unknown_kernel_rejected() -> None:
    """A kernel key outside GP_KERNELS fails at construction and in the closed form."""
    with pytest.raises(ValueError):
        GPSurrogate(kernel="matern32")
    with pytest.raises(ValueError):
        GPSurrogate._cov(np.zeros((1, 1)), np.zeros((1, 1)), {"kernel": "periodic", "lengthscale": np.ones(1),
                                                              "outputscale": 1.0})


def test_matern_fit_closed_form_matches_gpytorch_predict() -> None:
    """After an Adam Matern fit, predict_frozen (closed form) equals the gpytorch predictive."""
    X, y = _data()
    gp = GPSurrogate(dtype="float64", noise_floor=1e-3, **ADAM_MATERN)
    gp.fit(X, y)
    assert gp.hyperparameters()["kernel"] == "matern52"
    assert isinstance(gp._model, ExactGP) and gp._model.kernel == "matern52"
    Q = np.random.default_rng(3).random((25, 2))                                    # [25, 2]
    mean, sd = gp.predict(Q)
    mean_cf, sd_cf = gp.predict_frozen(Q)
    np.testing.assert_allclose(mean_cf, mean, atol=1e-6)
    np.testing.assert_allclose(sd_cf, sd, atol=1e-6)


def test_matern_posterior_update_matches_recompute() -> None:
    """The frozen rank-one update equals recomputing the closed form on the augmented context (Matern)."""
    X, y = _data(n=20)
    gp = GPSurrogate(dtype="float64", noise_floor=1e-3, **ADAM_MATERN)
    gp.fit(X, y)
    Q = np.random.default_rng(4).random((15, 2))                                    # [15, 2]
    xs, ys = np.array([[0.3, 0.6]]), np.array([0.4])
    d_mean, d_sd = gp.posterior_update(xs, ys, Q)
    m0, s0 = gp.predict_frozen(Q)
    m1, s1 = gp.predict_frozen(Q, X_train=np.vstack([X, xs]), y_train=np.append(y, ys))
    np.testing.assert_allclose(d_mean[0], m1 - m0, atol=1e-9)
    np.testing.assert_allclose(d_sd[0], s1 - s0, atol=1e-9)


def test_gp_fixed_engine_matches_naive_surrogate_matern() -> None:
    """Hyp C's GP-fixed engine equals NaiveGPSurrogate with the same Matern kernel and fixed values."""
    X, y = _data(n=25)
    fixed = {"lengthscale": 0.6931471805599453, "outputscale": 1.0, "noise": 0.05, "kernel": "matern52"}
    eng = B.GPFixedEngine(**fixed)
    eng.fit(X, y)
    ref = NaiveGPSurrogate(**fixed)
    ref.fit(X, y)
    Q = np.random.default_rng(5).random((12, 2))                                    # [12, 2]
    m_ref, s_ref = ref.predict_frozen(Q)
    np.testing.assert_allclose(eng.latent_covariance(Q), ref.posterior_covariance(Q), atol=1e-8)
    m_ref_gp, s_ref_gp = ref.predict(Q)
    np.testing.assert_allclose(m_ref, m_ref_gp, atol=1e-6)
    np.testing.assert_allclose(s_ref, s_ref_gp, atol=1e-6)


def test_legacy_versions_unchanged() -> None:
    """RBF + L-BFGS keeps the pre-2026-12-24 version strings exactly; the Adam default gets its own."""
    assert model_version("gp_mll") == GP_MLL_LEGACY_VERSION
    assert model_version("gp_mll", {"kernel": "rbf", "optimizer": "lbfgs"}) == GP_MLL_LEGACY_VERSION
    assert model_version("gp_naive", _load_group("model", "gp_naive")["params"]) == GP_NAIVE_LEGACY_VERSION
    assert GP_MLL_LEGACY_VERSION == ("gpytorch ExactGP (RBF), converged L-BFGS MLL, float64, 5 starts ranked by "
                                     "train-mode NLML, noise floor 1e-3")
    assert GP_NAIVE_LEGACY_VERSION == "gpytorch ExactGP (RBF), fixed hyperparameters (ln 2, 1.0, 0.05)"
    default = model_version("gp_mll", _load_group("model", "gp_mll")["params"])
    assert "(RBF)" in default and "Adam MLL, 100 steps at lr 0.08" in default


def test_default_group_is_adam_rbf() -> None:
    """The project-wide GP-MLL default is Adam, 100 steps, lr 0.08, one start, on the RBF kernel (no kernel key)."""
    params = _load_group("model", "gp_mll")["params"]
    assert {k: params[k] for k in ("optimizer", "n_opt_steps", "lr", "n_restarts")} == {
        "optimizer": "adam", "n_opt_steps": 100, "lr": 0.08, "n_restarts": 1}
    assert "kernel" not in params and "kernel" not in _load_group("model", "gp_naive")["params"]


def test_bed_identity_keeps_lbfgs_cells_valid() -> None:
    """BED writes GP-MLL (RBF) under the pre-switch identity and version, whatever optimizer is configured."""
    from pfns4neurostim.experiments import bed_reconstruction as br

    legacy = {"n_opt_steps": 50, "lr": 1.0, "noise_floor": 1.0e-3, "n_restarts": 5}
    params = dict(_load_group("model", "gp_mll")["params"])
    assert br._identity_params("gp_mll", params) == legacy
    assert br._bed_model_version("gp_mll", params) == GP_MLL_LEGACY_VERSION
    matern = {**params, "kernel": "matern52"}
    assert br._identity_params("gp_mll", matern)["optimizer"] == "adam"
    assert br._bed_model_version("gp_mll", matern) == model_version("gp_mll", matern)
    assert br._identity_params("gp_naive", {"noise": 0.05}) == {"noise": 0.05}


@pytest.mark.parametrize("path", HYP_AB_CONFIGS)
def test_hyp_ab_configs_use_matern_adam(path: str) -> None:
    """Every Hyp A / B config resolves GP-MLL to Matern + Adam and GP-fixed to Matern, with a version naming both."""
    p = load_experiment_config(path).model_params
    assert {k: p["gp_mll"][k] for k in ADAM_MATERN} == ADAM_MATERN
    assert p["gp_naive"]["kernel"] == "matern52"
    assert "Matern-5/2" in model_version("gp_mll", p["gp_mll"]) and "Adam" in model_version("gp_mll", p["gp_mll"])
    assert "Matern-5/2" in model_version("gp_naive", p["gp_naive"])


def test_registry_builds_adam_matern() -> None:
    """build_surrogate forwards optimizer and kernel (the builder no longer hard-codes L-BFGS)."""
    s = build_surrogate("gp_mll", device="cpu", **ADAM_MATERN)._model
    assert s._optimizer == "adam" and s._kernel == "matern52" and s._n_restarts == 1
    assert build_surrogate("gp_mll", device="cpu")._model._optimizer == "lbfgs"
