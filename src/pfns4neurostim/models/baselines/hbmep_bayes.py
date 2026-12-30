"""hbMEP hierarchical Bayesian (NUTS) transductive fit: the BED reconstruction comparator of the paper's own method.

Tyagi et al. (2025, Brain Stimulation, doi 10.1016/j.brs.2025.09.008; arXiv 2407.08709) estimate recruitment curves
with a hierarchical Bayesian (HB) model run by NUTS. This module runs **that model from the paper's library**
(``libs/hbmep`` @ v0.9.0, ``hbmep.model.standard.StandardHB``, rectified-logistic curve, Gamma likelihood; the
``pfns4neurostim-hbmep`` environment) jointly over a *list* of recruitment curves, so it removes the declared
difference of :mod:`~pfns4neurostim.models.baselines.hbmep_curves` (per-curve maximum likelihood, no parameter
uncertainty). Design: the idea document's "Bayesian hbMEP baseline" (2026-12-05, amended 2026-12-06 after one timed fit,
user approved), as declared in ``configs/model/hbmep_bayes_rectified_logistic.yaml``.

**Hierarchy (declared).** ``StandardHB`` has two levels: scalar hyperpriors (``a_loc``, ``a_scale``, ``b_scale``,
``g_scale``, ``h_scale``, ``v_scale``, ``c1_scale``, ``c2_scale``) shared by every (feature, response) cell, then
per-cell curve and noise parameters, i.i.d. given the hyperpriors. Each curve of the fit is one feature level and the
fit has one response column. For the observed cells this is the same posterior as the paper's rat encoding (features
(participant, contact), responses = 6 muscles, ``J_RCML_000.toml``): cells are exchangeable given the hyperpriors and a
data-free cell integrates out. It avoids instantiating 8 x 8 x 6 = 384 cells for 96 observed ones, 5/6 of them masked
(38 min vs 6.4 min for the same fit, 2026-12-06).

**Units (declared).** The library's priors are written for TMS (intensity 0-100 % MSO, responses in mV), so
x enters as ``x_scale`` x the task's MinMax (0-100: ``a_loc ~ TruncatedNormal(50, 50)`` reads "% of the tested
range") and y as ``y / C``, ``C`` = the ``y_scale_quantile`` quantile over the curves of each curve's largest
**observed** response (the fitted pulses only: causal, nothing outside the fit enters; the median curve's maximum is
then 1, mV-like). Predictions and densities are mapped back to raw units (mean x C, SD x C, log density - log C).

**Predictive (the BED readouts).** With S posterior draws of a curve's parameters, at intensity x:
``mu_s = F(x; a_s, b_s, g_s, h_s, v_s)`` (``hbmep.functional.rectified_logistic`` with ``StandardHB``'s ``EPS``),
``(alpha_s, beta_s) = BaseModel.gamma_likelihood(mu_s, c1_s, c2_s)``. Posterior-predictive mean ``E_s[mu_s]``;
SD by the law of total variance, ``sqrt(E_s[mu_s / beta_s] + Var_s[mu_s])``; log predictive density of a response y
``log (1/S) sum_s Gamma(y; alpha_s, beta_s)`` (log-mean-exp over draws), the posterior-averaged Gamma density, never a
Gaussian summary. ``-inf`` for ``y <= 0`` (the Gamma's support), floored like every model downstream.

**MCMC and convergence (declared).** NumPyro NUTS through the library's ``hbmep.infer.run``: chains, warmup,
samples, thinning, target acceptance and tree depth from the config (the paper's real-data settings). Chains run in
parallel on host devices (``chain_method: parallel``); the process must expose ``num_chains`` CPU devices
(``XLA_FLAGS=--xla_force_host_platform_device_count=<n>`` before jax starts), else the fit raises instead of
silently running the chains one after the other. Per fit: max split R-hat, min bulk ESS over the sampled sites, and the
number of divergent transitions over EVERY post-warmup transition (sampled at thinning 1 and thinned here, since NumPyro
records divergences only at kept draws; the kept draws are unchanged). A fit beyond ``rhat_max`` / below ``ess_min`` / above ``divergences_max`` is **kept and
flagged** (``hb_converged = 0``), as declared on 2026-12-06 ("kept, flagged, reported with and without"); a NaN or
infinite draw raises. Since 2026-12-13 (user) the row's convergence criterion is the per-task flag on the SCORED
quantities (:meth:`HbmepBayesJointFit.scored_rhat` <= ``rhat_max``; ``hb_scored_converged`` in
:mod:`~pfns4neurostim.evaluation.joint_reconstruction`); ``hb_converged`` stays recorded and reported.

**Inputs.** Raw responses must be positive (Gamma support); a non-positive or non-finite observed response raises.
"""
from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
from scipy.special import gammaln, logsumexp

__all__ = ["HbmepBayesJointFit", "CURVES", "CHAIN_METHODS", "HB_DIAGNOSTIC_KEYS", "posterior_predictive",
           "log_mean_exp_gamma", "y_scale_constant"]

#: Curves of ``StandardHB`` this engine fits (method names of the library's model).
CURVES: tuple[str, ...] = ("rectified_logistic",)
#: NumPyro chain methods accepted.
CHAIN_METHODS: tuple[str, ...] = ("parallel", "sequential", "vectorized")
#: Keys of :meth:`HbmepBayesJointFit.fit_diagnostics` (the same set after every fit).
HB_DIAGNOSTIC_KEYS: tuple[str, ...] = (
    "hb_max_rhat", "hb_min_ess", "hb_divergences", "hb_converged", "hb_n_draws", "hb_n_curves", "hb_n_obs",
    "hb_y_scale", "hb_fit_time_s")
#: The curve parameters of one (feature, response) cell, in ``hbmep.functional`` argument order.
_CURVE_SITES: tuple[str, ...] = ("a", "b", "g", "h", "v")
#: Jitted ``(x, a, b, g, h, v, c1, c2) -> (mu, beta)`` of the library's curve and Gamma likelihood (built on first use).
_GAMMA_FN: Any = None


def y_scale_constant(y_list: Sequence[np.ndarray], quantile: float) -> float:
    """The response unit ``C``: a quantile over curves of each curve's largest observed response (module docstring).

    Args:
        y_list: Observed raw responses per curve, each shape [n_k] (> 0).
        quantile: Quantile over curves, in (0, 1].

    Returns:
        ``C`` (> 0).

    Raises:
        ValueError: On an empty list, an empty curve, a quantile outside (0, 1] or a non-positive result.
    """
    if not y_list or any(np.asarray(y).size == 0 for y in y_list):
        raise ValueError("y_scale_constant needs at least one curve and one response per curve.")
    if not 0.0 < float(quantile) <= 1.0:
        raise ValueError(f"y_scale_quantile must be in (0, 1], got {quantile}.")
    maxima = np.array([float(np.max(y)) for y in y_list])                          # [K]
    c = float(np.quantile(maxima, float(quantile)))
    if not (np.isfinite(c) and c > 0.0):
        raise ValueError(f"the response unit C = {c} is not positive.")
    return c


def log_mean_exp_gamma(y: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Log of the posterior-averaged Gamma density: ``log (1/S) sum_s Gamma(y_n; alpha_sn, beta_sn)``.

    Args:
        y: Responses, shape [N] (any value; ``y <= 0`` has density 0).
        alpha: Gamma shapes per draw, shape [S, N] (> 0).
        beta: Gamma rates per draw, shape [S, N] (> 0).

    Returns:
        Log density per response, shape [N]; ``-inf`` where ``y <= 0``.

    Raises:
        RuntimeError: On a non-finite or non-positive Gamma parameter, or a NaN / ``+inf`` result.
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)                                 # [N]
    alpha, beta = np.asarray(alpha, dtype=np.float64), np.asarray(beta, dtype=np.float64)   # [S, N]
    if alpha.shape != beta.shape or alpha.ndim != 2 or alpha.shape[1] != y.size:
        raise ValueError(f"alpha {alpha.shape} and beta {beta.shape} must both be [S, {y.size}].")
    if not (np.isfinite(alpha).all() and np.isfinite(beta).all() and (alpha > 0).all() and (beta > 0).all()):
        raise RuntimeError("non-finite or non-positive Gamma parameter in the posterior draws.")
    out = np.full(y.shape, -np.inf)                                                 # [N]
    pos = y > 0.0
    if pos.any():
        yp = y[pos]                                                                 # [P]
        a, b = alpha[:, pos], beta[:, pos]                                          # [S, P]
        logp = a * np.log(b) - gammaln(a) + (a - 1.0) * np.log(yp) - b * yp         # [S, P] Gamma(shape, rate)
        out[pos] = logsumexp(logp, axis=0) - math.log(alpha.shape[0])               # [P]
    if np.isnan(out).any() or np.isposinf(out).any():
        raise RuntimeError("the posterior-averaged Gamma log density is NaN or +inf.")
    return out


def posterior_predictive(mu: np.ndarray, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Posterior-predictive mean and SD of a Gamma response from per-draw ``(mu, beta)`` (law of total variance).

    Args:
        mu: Gamma means per draw, shape [S, N].
        beta: Gamma rates per draw, shape [S, N] (Gamma variance ``mu / beta``).

    Returns:
        ``(mean, std)``, each shape [N].

    Raises:
        RuntimeError: On a non-finite result.
    """
    mu, beta = np.asarray(mu, dtype=np.float64), np.asarray(beta, dtype=np.float64)   # [S, N]
    mean = mu.mean(axis=0)                                                          # [N]
    var = (mu / beta).mean(axis=0) + mu.var(axis=0)                                 # [N] E[Var] + Var[E]
    std = np.sqrt(np.maximum(var, 0.0))                                             # [N]
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise RuntimeError("non-finite posterior-predictive mean or SD.")
    return mean, std


class HbmepBayesJointFit:
    """``StandardHB`` (rectified-logistic, Gamma) fitted by NUTS jointly over a list of curves (module docstring).

    Not a per-task surrogate: :meth:`fit` takes every curve of a joint unit at once, and :meth:`predict` /
    :meth:`log_density` address one curve by its position in that list.

    Args:
        curve: One of :data:`CURVES`.
        x_scale: Intensity multiplier applied to the task's MinMax (100 = the priors' 0-100 range).
        y_scale_quantile: Quantile over curves of the largest observed response that defines ``C``.
        num_chains: NUTS chains.
        num_warmup: Warmup iterations per chain.
        num_samples: Sampling iterations per chain (before thinning).
        thinning: Keep every ``thinning``-th sample.
        target_accept_prob: NUTS target acceptance probability.
        max_tree_depth: NUTS maximum tree depth.
        chain_method: One of :data:`CHAIN_METHODS`.
        rhat_max: Largest split R-hat of a fit called converged.
        ess_min: Smallest bulk ESS of a fit called converged.
        divergences_max: Most divergent transitions of a fit called converged.
        progress_bar: NumPyro progress bar (off on Windows: its callback dies when the samples are collected).
        min_queries: Smallest prefix length fitted as a joint unit (read by the BED run's unit enumeration, not by the
            fit): ELPD snapshots below it are not fitted for this row (user, 2026-12-13: at 5 queries per curve the
            hierarchical posterior did not converge, max split R-hat 3.2).

    Raises:
        ValueError: On an unknown curve or chain method, or an out-of-range setting.
    """

    raw_y: bool = True

    def __init__(self, curve: str = "rectified_logistic", x_scale: float = 100.0, y_scale_quantile: float = 0.5,
                 num_chains: int = 4, num_warmup: int = 4000, num_samples: int = 4000, thinning: int = 4,
                 target_accept_prob: float = 0.8, max_tree_depth: int = 10, chain_method: str = "parallel",
                 rhat_max: float = 1.01, ess_min: float = 400.0, divergences_max: int = 0,
                 progress_bar: bool = False, min_queries: int = 1) -> None:
        if curve not in CURVES:
            raise ValueError(f"curve {curve!r} not in {CURVES}.")
        if chain_method not in CHAIN_METHODS:
            raise ValueError(f"chain_method {chain_method!r} not in {CHAIN_METHODS}.")
        if min(num_chains, num_warmup, num_samples, thinning, max_tree_depth) < 1 or num_samples < thinning:
            raise ValueError("chains, warmup, samples, thinning and tree depth must be >= 1, samples >= thinning.")
        if not (0.0 < target_accept_prob < 1.0 and x_scale > 0.0 and 0.0 < y_scale_quantile <= 1.0):
            raise ValueError("need 0 < target_accept_prob < 1, x_scale > 0 and 0 < y_scale_quantile <= 1.")
        if min_queries < 1:
            raise ValueError(f"min_queries must be >= 1, got {min_queries!r}.")
        if not (rhat_max >= 1.0 and ess_min >= 0.0 and divergences_max >= 0):
            raise ValueError("need rhat_max >= 1, ess_min >= 0 and divergences_max >= 0.")
        self._params: dict[str, Any] = {k: v for k, v in locals().items() if k != "self"}
        self._draws: dict[str, np.ndarray] | None = None
        self._chain_shape: tuple[int, int] = (0, 0)
        self._memo: tuple[tuple[int, bytes], np.ndarray, np.ndarray] | None = None
        self._y_scale: float = float("nan")
        self._diag: dict[str, float] = {}

    @property
    def params(self) -> dict[str, Any]:
        """Constructor arguments."""
        return dict(self._params)

    # --- fitting --------------------------------------------------------------
    def _check_devices(self) -> None:
        """Make ``num_chains`` host devices available for parallel chains, or raise (never run them serially)."""
        if self._params["chain_method"] != "parallel":
            return
        import numpyro  # noqa: PLC0415 - hbmep environment only

        numpyro.set_host_device_count(int(self._params["num_chains"]))   # effective only before jax starts
        import jax  # noqa: PLC0415

        n_dev = jax.local_device_count()
        if n_dev < int(self._params["num_chains"]):
            raise RuntimeError(
                f"chain_method 'parallel' needs {self._params['num_chains']} host devices, jax has {n_dev}: set "
                f"XLA_FLAGS=--xla_force_host_platform_device_count={self._params['num_chains']} before jax starts "
                "(the chains would otherwise run one after the other).")

    def fit(self, X_list: Sequence[np.ndarray], y_list: Sequence[np.ndarray], seed: int) -> None:
        """Run NUTS on every curve jointly.

        Args:
            X_list: Per curve, the observed intensities in the task's unit space (MinMax), shape [n_k, 1] or [n_k].
            y_list: Per curve, the observed raw responses, shape [n_k] (all > 0).
            seed: Seed of the NUTS key.

        Raises:
            ValueError: On mismatched lists or shapes, or a non-positive response.
            RuntimeError: On a non-finite input, missing host devices, or a NaN / infinite posterior draw.
        """
        if len(X_list) != len(y_list) or not X_list:
            raise ValueError(f"{len(X_list)} X arrays and {len(y_list)} y arrays; need the same, at least one.")
        xs, ys = [], []
        for k, (X, y) in enumerate(zip(X_list, y_list)):
            x = np.asarray(X, dtype=np.float64)
            x = x[:, 0] if x.ndim == 2 and x.shape[1] == 1 else x
            y = np.asarray(y, dtype=np.float64).reshape(-1)                         # [n_k]
            if x.ndim != 1 or x.size != y.size or y.size == 0:
                raise ValueError(f"curve {k}: X {np.shape(X)} and y {y.shape} must be [n] / [n, 1] and [n], n >= 1.")
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise RuntimeError(f"curve {k}: non-finite observed intensity or response.")
            if (y <= 0.0).any():
                raise ValueError(f"curve {k}: {int((y <= 0).sum())} non-positive response(s); the Gamma likelihood "
                                 "needs raw positive responses.")
            xs.append(x)
            ys.append(y)
        self._check_devices()
        import jax  # noqa: PLC0415
        from hbmep.infer import run as hb_run  # noqa: PLC0415 - the paper's library (libs/hbmep)
        from hbmep.model.standard import StandardHB  # noqa: PLC0415
        from hbmep.util import site  # noqa: PLC0415

        p = self._params
        c = y_scale_constant(ys, float(p["y_scale_quantile"]))
        intensity = (float(p["x_scale"]) * np.concatenate(xs))[:, None]            # [N, 1]
        features = np.concatenate([np.full(x.size, k, dtype=np.int64) for k, x in enumerate(xs)])[:, None]  # [N, 1]
        response = (np.concatenate(ys) / c)[:, None]                               # [N, 1]
        model = StandardHB()
        model.response = ["response"]
        model._model = getattr(model, p["curve"])
        # Collected at thinning 1 and thinned here: NumPyro records extra fields only at kept draws, so its own
        # thinning would count divergences on 1 in `thinning` transitions. The kept draws are NumPyro's own
        # (draws[thinning-1::thinning], identical to MCMC(thinning=...) for the same key; checked 2026-12-13).
        th = int(p["thinning"])
        mcmc_kw = {"num_chains": int(p["num_chains"]), "num_warmup": int(p["num_warmup"]),
                   "num_samples": int(p["num_samples"]), "thinning": 1,
                   "chain_method": str(p["chain_method"]), "progress_bar": bool(p["progress_bar"])}
        nuts_kw = {"target_accept_prob": float(p["target_accept_prob"]), "max_tree_depth": int(p["max_tree_depth"])}
        t0 = time.perf_counter()
        mcmc = hb_run(jax.random.key(int(seed)), model._model, intensity, features, response, nuts_kw=nuts_kw,
                      mcmc_kw=mcmc_kw, extra_fields=("diverging",))
        mu_site = str(site.mu)                                                      # per-observation mean: not kept
        grouped = {k: np.asarray(v[:, th - 1::th]) for k, v in mcmc.get_samples(group_by_chain=True).items()
                   if k != mu_site}                                                 # [C, D, ...], D = samples / th
        diverging = np.asarray(mcmc.get_extra_fields(group_by_chain=True)["diverging"])   # [C, samples]: every transition
        del mcmc
        fit_time = time.perf_counter() - t0                                         # after the draws are on the host
        self._finish(grouped, diverging, c, n_curves=len(xs), n_obs=int(response.shape[0]), fit_time=fit_time)

    def _finish(self, grouped: dict[str, np.ndarray], diverging: np.ndarray, y_scale: float, *, n_curves: int,
                n_obs: int, fit_time: float) -> None:
        """Check the draws, record the convergence diagnostics and keep the curve-parameter draws (flattened)."""
        from numpyro.diagnostics import effective_sample_size, split_gelman_rubin  # noqa: PLC0415
        from hbmep.util import site  # noqa: PLC0415

        bad = [k for k, v in grouped.items() if not np.isfinite(v).all()]
        if bad:
            raise RuntimeError(f"NaN / infinite posterior draws at site(s) {bad}.")
        names = {str(site.a): "a", str(site.b): "b", str(site.g): "g", str(site.h): "h", str(site.v): "v",
                 str(site.c1): "c1", str(site.c2): "c2"}
        missing = sorted(set(names) - set(grouped))
        if missing:
            raise RuntimeError(f"posterior lacks the curve site(s) {missing}; got {sorted(grouped)}.")
        # Every parameter site (hyperpriors, raw and scaled cell parameters); the per-observation mean is left out.
        monitored = [k for k in grouped if k != str(site.mu)]
        rhat = max(float(np.max(split_gelman_rubin(grouped[k]))) for k in monitored)
        ess = min(float(np.min(effective_sample_size(grouped[k]))) for k in monitored)
        n_div = int(np.asarray(diverging).sum())
        p = self._params
        converged = rhat <= float(p["rhat_max"]) and ess >= float(p["ess_min"]) and n_div <= int(p["divergences_max"])
        self._draws = {}
        self._memo = None
        for key, short in names.items():
            v = grouped[key]                                                        # [C, D, K, 1]
            self._draws[short] = v.reshape(v.shape[0] * v.shape[1], *v.shape[2:])[..., 0]   # [S, K]
        self._chain_shape = (int(grouped[str(site.a)].shape[0]), int(grouped[str(site.a)].shape[1]))
        self._y_scale = float(y_scale)
        self._diag = {"hb_max_rhat": rhat, "hb_min_ess": ess, "hb_divergences": float(n_div),
                      "hb_converged": float(converged), "hb_n_draws": float(self._draws["a"].shape[0]),
                      "hb_n_curves": float(n_curves), "hb_n_obs": float(n_obs), "hb_y_scale": float(y_scale),
                      "hb_fit_time_s": float(fit_time)}

    # --- prediction -----------------------------------------------------------
    def _gamma_draws(self, k: int, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-draw Gamma ``(mu, beta)`` of curve ``k`` at unit-space intensities, **model units** (y / C): [S, N]."""
        if self._draws is None:
            raise RuntimeError("HbmepBayesJointFit used before fit.")
        n_curves = self._draws["a"].shape[1]
        if not 0 <= int(k) < n_curves:
            raise IndexError(f"curve {k} outside the fit's {n_curves} curves.")
        import jax.numpy as jnp  # noqa: PLC0415
        from hbmep import functional as F  # noqa: PLC0415
        from hbmep.model import BaseModel  # noqa: PLC0415
        from hbmep.model.standard import EPS  # noqa: PLC0415

        x = np.asarray(X, dtype=np.float64)
        x = x[:, 0] if x.ndim == 2 and x.shape[1] == 1 else x
        if x.ndim != 1:
            raise ValueError(f"X must be [N] or [N, 1], got {np.shape(X)}.")
        memo_key = (int(k), x.tobytes())
        if self._memo is not None and self._memo[0] == memo_key:                    # scored_rhat after predict
            return self._memo[1], self._memo[2]
        global _GAMMA_FN
        if _GAMMA_FN is None:                                                       # one jit; one trace per shape
            import jax  # noqa: PLC0415

            def gamma_fn(xm: Any, a: Any, b: Any, g: Any, h: Any, v: Any, c1: Any, c2: Any) -> tuple[Any, Any]:
                mu = F.rectified_logistic(xm, a, b, g, h, v, EPS)                   # [S, N]
                _, beta = BaseModel.gamma_likelihood(mu, c1, c2)                    # [S, N]
                return mu, beta

            _GAMMA_FN = jax.jit(gamma_fn)
        xm = float(self._params["x_scale"]) * x[None, :]                            # [1, N] model units
        d = {name: self._draws[name][:, int(k)][:, None] for name in (*_CURVE_SITES, "c1", "c2")}   # [S, 1] each
        mu, beta = _GAMMA_FN(jnp.asarray(xm), *(jnp.asarray(d[s]) for s in (*_CURVE_SITES, "c1", "c2")))  # [S, N]
        mu, beta = np.asarray(mu, dtype=np.float64), np.asarray(beta, dtype=np.float64)
        if not (np.isfinite(mu).all() and np.isfinite(beta).all()):
            raise RuntimeError(f"curve {k}: non-finite Gamma mean or rate from the posterior draws.")
        self._memo = (memo_key, mu, beta)
        return mu, beta

    def predict(self, k: int, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posterior-predictive mean and SD of curve ``k`` in raw units (module docstring).

        Args:
            k: Curve position in the fitted list.
            X: Unit-space intensities, shape [N, 1] or [N].

        Returns:
            ``(mean, std)``, each shape [N], raw units.
        """
        mu, beta = self._gamma_draws(k, X)                                          # [S, N], [S, N]
        mean, std = posterior_predictive(mu, beta)                                  # [N], [N] model units
        return mean * self._y_scale, std * self._y_scale

    def log_density(self, k: int, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Log posterior-predictive density of raw responses of curve ``k`` (log-mean-exp over draws), raw units.

        Args:
            k: Curve position in the fitted list.
            X: Unit-space intensities, shape [N, 1] or [N].
            y: Raw responses, shape [N].

        Returns:
            Log density (nats, raw units), shape [N]; ``-inf`` for ``y <= 0``.
        """
        mu, beta = self._gamma_draws(k, X)                                          # [S, N]
        y = np.asarray(y, dtype=np.float64).reshape(-1)                             # [N]
        if y.size != mu.shape[1]:
            raise ValueError(f"X has {mu.shape[1]} rows and y {y.size} values; need the same.")
        return log_mean_exp_gamma(y / self._y_scale, beta * mu, beta) - math.log(self._y_scale)

    def log_likelihood_draws(self, k: int, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Per-draw Gamma log likelihood of raw responses of curve ``k``, raw units (the input of PSIS-LOO).

        Args:
            k: Curve position in the fitted list.
            X: Unit-space intensities, shape [N, 1] or [N].
            y: Raw responses (> 0), shape [N].

        Returns:
            Log densities, shape [C, D, N] (chains, kept draws, responses).
        """
        mu, beta = self._gamma_draws(k, X)                                          # [S, N]
        y = np.asarray(y, dtype=np.float64).reshape(-1) / self._y_scale             # [N]
        if y.size != mu.shape[1] or (y <= 0.0).any():
            raise ValueError("log_likelihood_draws needs one positive response per row of X.")
        a = beta * mu                                                               # [S, N]
        ll = a * np.log(beta) - gammaln(a) + (a - 1.0) * np.log(y) - beta * y - math.log(self._y_scale)   # [S, N]
        return ll.reshape(*self._chain_shape, -1)

    def scored_rhat(self, k: int, X: np.ndarray, y: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Split R-hat of the scored quantities of curve ``k``: ``mu`` at ``X`` and, given ``y``, the per-draw log density.

        Args:
            k: Curve position in the fitted list.
            X: Unit-space intensities, shape [N, 1] or [N].
            y: Raw responses at ``X``, shape [N], or None.

        Returns:
            ``(rhat_mu [N], rhat_logp [N or 0])``; the log-density R-hat is computed on responses > 0 only.
        """
        from numpyro.diagnostics import split_gelman_rubin  # noqa: PLC0415

        mu, beta = self._gamma_draws(k, X)                                          # [S, N]
        n_chains, n_draws = self._chain_shape
        r_mu = np.asarray(split_gelman_rubin(mu.reshape(n_chains, n_draws, -1)))  # [N]
        if y is None:
            return r_mu, np.zeros(0)
        y = np.asarray(y, dtype=np.float64).reshape(-1) / self._y_scale             # [N]
        pos = y > 0.0
        a, b = beta[:, pos] * mu[:, pos], beta[:, pos]                              # [S, P]
        logp = a * np.log(b) - gammaln(a) + (a - 1.0) * np.log(y[pos]) - b * y[pos]  # [S, P]
        r_lp = np.asarray(split_gelman_rubin(logp.reshape(n_chains, n_draws, -1)))  # [P]
        return r_mu, r_lp

    def fit_diagnostics(self) -> dict[str, float]:
        """Diagnostics of the last fit, keys :data:`HB_DIAGNOSTIC_KEYS`."""
        return dict(self._diag)
