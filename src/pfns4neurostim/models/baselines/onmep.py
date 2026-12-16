"""Bayesian adaptive design for neural recruitment curves (onMEP, arXiv 2610.15000): model, inference, acquisitions.

Independent implementation **from the paper's equations** (Tyagi et al. 2026). The authors' ``onmep`` and
``onmep-manuscript`` repositories are all rights reserved: nothing here was read, copied or translated from them. The
curve and the Gamma rate/shape come from the MIT-licensed hbMEP library (``libs/hbmep``), in which the paper says its
update model is implemented (section 4.5). Runs in the ``pfns4neurostim-hbmep`` environment (jax, numpyro).

**There is no Gaussian process in the method.** The surrogate is one parametric curve with Bayesian parameters; the
only "kernel" is the Nadaraya-Watson regression kernel inside the focused EIG (Eq 5, section 4.4.1). There is no
acquisition optimiser either: the next stimulus is the argmax over a discrete intensity grid.

* Model (Eq 11-12, Supp Fig S3c): ``y | x ~ Gamma(mu beta, beta)`` (shape, rate), ``beta = 1/c1 + 1/(c2 mu)``,
  ``mu = g + max(0, -v + (h + v) / (1 + (h/v) exp(-b (x - a))))``; independent priors on the five curve parameters
  ``a, b, g, h, v`` and the two noise parameters ``c1, c2`` (not hierarchical; ``hbmep.StandardHB`` has another prior).
* Outlier mixture (Supp Fig S4; used for the paper's real data only): ``y ~ (1-z) Gamma + z HalfNormal(10)``,
  ``z ~ Bernoulli(q)``, ``q ~ Uniform(0, 0.05)``; the acquisitions always use ``z = 0`` (section 4.3).
* Update: NUTS from scratch after every stimulus (section 4.4).
* Acquisitions, on the posterior draws: EIG about all seven parameters (Eq 3), EIG focused on a subset (Eq 4-5,
  section 4.4.1), expected variance reduction of one parameter (Eq 6-7).
* Comparison designs: nested quasi-random uniform (section 4.4.2, Supp Fig S8), ML-PEST (section 4.4.2, Supp Fig S9).

**A property of the EIG estimator worth knowing.** The paper uses *all* posterior draws for both Monte Carlo levels
(section 4.4: S1 = S2 = S3 = 1600), so the inner average over draws contains the draw that generated y. Conditionally on
the draws, Eq 3 is then exactly a Monte Carlo estimate (over y only) of the mutual information between y and a uniform
index over the S draws: its expectation is >= 0 and <= log S, and it is biased low, with the bias shrinking in S.

All acquisition sums are formed in log space, in float64, one intensity batch at a time.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import log_ndtr

__all__ = ["PARAMS", "CURVE_PARAMS", "PRIOR_FAMILIES", "ACQUISITIONS", "ONMEP_DIAGNOSTIC_KEYS", "Likelihood",
           "CurveLikelihood", "silverman_log_weights", "AcquisitionEvaluator", "OnmepModel", "curve_mean",
           "threshold_error", "predictive_error", "nested_uniform_sequence", "ml_pest_estimate"]

#: The five curve parameters (the paper's Omega), in ``hbmep.functional`` argument order.
CURVE_PARAMS: tuple[str, ...] = ("a", "b", "g", "h", "v")
#: All seven model parameters (the paper's theta = Omega + {c1, c2}), each on (0, inf).
PARAMS: tuple[str, ...] = (*CURVE_PARAMS, "c1", "c2")
#: Prior families of Supp Fig S3c: ``[loc, scale]`` truncated to (0, inf), and ``[scale]``.
PRIOR_FAMILIES: dict[str, int] = {"truncated_normal": 2, "half_normal": 1}
#: Acquisition criteria of the paper.
ACQUISITIONS: tuple[str, ...] = ("eig", "focused_eig", "evr")
#: Keys of :meth:`OnmepModel.fit_diagnostics` (the same set after every fit).
ONMEP_DIAGNOSTIC_KEYS: tuple[str, ...] = ("onmep_max_rhat", "onmep_min_ess", "onmep_divergences",
                                          "onmep_n_draws", "onmep_n_obs", "onmep_y_scale", "onmep_fit_time_s")
_Draws = Mapping[str, Any]


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------
class Likelihood(Protocol):
    """What the acquisition estimators need from a model: draw y and score y, broadcasting over parameter arrays."""

    def sample(self, key: Any, x: Any, theta: _Draws) -> Any:
        """One y per parameter draw at scalar intensity ``x``, shape of the parameter arrays."""
        ...

    def log_prob(self, y: Any, x: Any, theta: _Draws) -> Any:
        """``log p(y | x, theta)`` with numpy broadcasting between ``y`` and the parameter arrays."""
        ...


class CurveLikelihood:
    """The rectified-logistic curve with Gamma noise (Eq 11-12), without the outlier component (``z = 0``).

    Args:
        eps: Bandwidth of hbMEP's smooth rectifier; 0 = the hard ``max`` printed in Eq 12.
    """

    def __init__(self, eps: float) -> None:
        if not float(eps) >= 0.0:
            raise ValueError(f"eps must be >= 0, got {eps}.")
        self.eps = float(eps)

    def gamma(self, x: Any, theta: _Draws) -> tuple[Any, Any, Any]:
        """``(mu, alpha, beta)`` of the Gamma at ``x``: mean, shape, rate (broadcast shape of x and theta)."""
        from hbmep import functional as F  # noqa: PLC0415 - hbmep environment only
        from hbmep.model import BaseModel  # noqa: PLC0415

        mu = F.rectified_logistic(x, *(theta[k] for k in CURVE_PARAMS), self.eps)
        alpha, beta = BaseModel.gamma_likelihood(mu, theta["c1"], theta["c2"])
        return mu, alpha, beta

    def positive_gamma(self, x: Any, theta: _Draws) -> tuple[Any, Any, Any]:
        """:meth:`gamma` with a mean that rounding cannot make non-positive; for use on posterior draws.

        hbMEP computes its smooth maximum as ``t + (eps / ln 2) softplus(-t ln 2 / eps)``. Far below threshold the two
        terms cancel, so with a baseline ``g`` near 0 the mean can come out as about -1e-17 although it is positive, and
        the Gamma rate is then negative. There, and only there, the identical ``(eps / ln 2) softplus(t ln 2 / eps)`` is
        used. The sampler keeps hbMEP's own :meth:`gamma`.
        """
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415
        from hbmep import functional as F  # noqa: PLC0415 - hbmep environment only
        from hbmep.model import BaseModel  # noqa: PLC0415

        mu, alpha, beta = self.gamma(x, theta)
        if self.eps == 0.0:
            return mu, alpha, beta                                                  # hard maximum: mu >= g > 0
        width = self.eps / math.log(2.0)
        t = F.logistic_transform(x, *(theta[k] for k in ("a", "b", "h", "v")))
        exact = theta["g"] + width * jax.nn.softplus(t / width)
        rounded = mu <= 0.0
        alpha_exact, beta_exact = BaseModel.gamma_likelihood(exact, theta["c1"], theta["c2"])
        return (jnp.where(rounded, exact, mu), jnp.where(rounded, alpha_exact, alpha),
                jnp.where(rounded, beta_exact, beta))

    def sample(self, key: Any, x: Any, theta: _Draws) -> Any:
        """Draw y (through log-Gamma draws, so a small shape cannot round y to 0)."""
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        _, alpha, beta = self.positive_gamma(x, theta)
        return jnp.exp(jax.random.loggamma(key, alpha) - jnp.log(beta))

    def log_prob(self, y: Any, x: Any, theta: _Draws) -> Any:
        """Gamma(shape, rate) log density."""
        import jax.numpy as jnp  # noqa: PLC0415
        from jax.scipy.special import gammaln  # noqa: PLC0415

        _, alpha, beta = self.positive_gamma(x, theta)
        return alpha * jnp.log(beta) - gammaln(alpha) + (alpha - 1.0) * jnp.log(y) - beta * y


# ---------------------------------------------------------------------------
# Acquisition estimators
# ---------------------------------------------------------------------------
def silverman_log_weights(focused: np.ndarray) -> np.ndarray:
    """Log of the normalised Nadaraya-Watson weights of the focused EIG (section 4.4.1).

    Gaussian kernel with full bandwidth matrix ``H = h C``, ``C = Z Z^T / S`` the covariance of the focused draws in
    unconstrained space and ``h = (S (F + 2) / 4)^(-2 / (F + 4))`` (multivariate Silverman rule).

    Args:
        focused: Focused draws mapped to unconstrained space, shape [S, F].

    Returns:
        ``log K_tilde``, shape [S, S]; each row is normalised (``log k_tilde_r(phi^(s))`` at row s, column r).

    Raises:
        ValueError: If the covariance is singular (constant or collinear focused draws).
    """
    U = np.asarray(focused, dtype=np.float64)                                       # [S, F]
    if U.ndim != 2 or U.shape[0] < 2:
        raise ValueError(f"focused draws must be [S >= 2, F], got {U.shape}.")
    S, F = U.shape
    Z = U - U.mean(axis=0)                                                          # [S, F]
    C = Z.T @ Z / S                                                                 # [F, F]
    h = (S * (F + 2) / 4.0) ** (-2.0 / (F + 4))
    try:
        W = np.linalg.solve(np.linalg.cholesky(h * C), Z.T).T                       # [S, F] whitened by H
    except np.linalg.LinAlgError as err:
        raise ValueError("the focused draws have a singular covariance: no kernel bandwidth.") from err
    sq = (W ** 2).sum(axis=1)                                                       # [S]
    D = np.maximum(sq[:, None] + sq[None, :] - 2.0 * W @ W.T, 0.0)                  # [S, S] squared Mahalanobis
    logk = -0.5 * D                                                                 # [S, S]; diagonal 0 = row maximum
    return logk - np.log(np.exp(logk).sum(axis=1, keepdims=True))                   # sum >= 1: safe


class AcquisitionEvaluator:
    """The paper's Monte Carlo acquisition functions on a grid of candidate intensities.

    Args:
        likelihood: The model's likelihood.
        kind: One of :data:`ACQUISITIONS`.
        focus: Focused parameters (``focused_eig``: any non-empty strict subset of the parameters; ``evr``: exactly
            one, whose variance is reduced, i.e. ``f(theta) = theta[focus]``; ``eig``: must be empty).
        n_inner: S1 (and S3), the first ``n_inner`` draws; ``None`` = every draw (the paper).
        n_outer: S2, the first ``n_outer`` draws; ``None`` = every draw (the paper).
        batch_size: Candidates evaluated at once (memory only; the values do not depend on it).
        common_random_numbers: One random key for every candidate (a smoother acquisition curve) or one key each.
        unconstrain: Map to the unconstrained space of the focused EIG's kernel; default ``np.log`` (the parameters
            live on (0, inf)).

    Raises:
        ValueError: On an unknown kind or a focus that does not fit it.
    """

    def __init__(self, likelihood: Likelihood, kind: str, focus: Sequence[str] = (), n_inner: int | None = None,
                 n_outer: int | None = None, batch_size: int = 8, common_random_numbers: bool = True,
                 unconstrain: Callable[[np.ndarray], np.ndarray] = np.log) -> None:
        if kind not in ACQUISITIONS:
            raise ValueError(f"acquisition {kind!r} not in {ACQUISITIONS}.")
        focus = tuple(focus)
        if kind == "eig" and focus:
            raise ValueError("eig is about every parameter; use focused_eig for a subset.")
        if (kind == "focused_eig" and not focus) or (kind == "evr" and len(focus) != 1):
            raise ValueError(f"{kind} needs {'one focused parameter' if kind == 'evr' else 'focused parameters'}.")
        if int(batch_size) < 1 or any(n is not None and int(n) < 2 for n in (n_inner, n_outer)):
            raise ValueError("need batch_size >= 1 and n_inner, n_outer >= 2 (or None).")
        self.likelihood, self.kind, self.focus = likelihood, kind, focus
        self.n_inner, self.n_outer = n_inner, n_outer
        self.batch_size, self.common_random_numbers = int(batch_size), bool(common_random_numbers)
        self._unconstrain = unconstrain
        self._fn: Any = None

    def _build(self) -> Any:
        """Jitted ``(keys [M], x [M], outer {[S2]}, inner {[S1]}, extra) -> (value [M], se [M])``."""
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415
        from jax.scipy.special import logsumexp  # noqa: PLC0415

        lik, kind, focus = self.likelihood, self.kind, set(self.focus)

        def mean_se(terms: Any) -> tuple[Any, Any]:
            return jnp.mean(terms), jnp.std(terms) / jnp.sqrt(terms.shape[0])

        def one(key: Any, x: Any, outer: _Draws, inner: _Draws, extra: Any) -> tuple[Any, Any]:
            y = lik.sample(key, x, outer)                                           # [S2]
            L = lik.log_prob(y[:, None], x, {k: v[None, :] for k, v in inner.items()})   # [S2, S1]
            if kind == "evr":                                                       # Eq 6-7, f centred by its mean
                w = jax.nn.softmax(L, axis=1)                                       # [S2, S1] importance weights
                m1, m2 = w @ extra, w @ extra ** 2                                  # [S2], [S2]
                val, se = mean_se(m2 - m1 ** 2)
                return jnp.mean(extra ** 2) - val, se
            log_evidence = logsumexp(L, axis=1) - jnp.log(L.shape[1])               # [S2] Eq 2
            if kind == "eig":
                return mean_se(lik.log_prob(y, x, outer) - log_evidence)            # Eq 3
            # Eq 5: the focused value of outer draw s with the nuisance values of inner draw r.
            mixed = {k: (outer[k][:, None] if k in focus else inner[k][None, :]) for k in inner}
            log_cond = logsumexp(lik.log_prob(y[:, None], x, mixed) + extra, axis=1)     # [S2]
            return mean_se(log_cond - log_evidence)                                 # Eq 4

        def grid(keys: Any, xs: Any, outer: _Draws, inner: _Draws, extra: Any) -> tuple[Any, Any]:
            return jax.lax.map(lambda kx: one(kx[0], kx[1], outer, inner, extra), (keys, xs),
                               batch_size=self.batch_size)

        return jax.jit(grid)

    def __call__(self, draws: Mapping[str, np.ndarray], x_grid: np.ndarray, seed: int,
                 outer_draws: Mapping[str, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the acquisition on a candidate grid.

        Args:
            draws: Posterior draws per parameter, each shape [S].
            x_grid: Candidate intensities in model units, shape [M].
            seed: Seed of the simulated responses.
            outer_draws: Separate draws for the outer sum, each [S2] (textbook nested Monte Carlo, biased high);
                ``None`` = the same draws as the inner sum (the paper). Not available for ``focused_eig``, whose
                kernel matrix is defined on one common set.

        Returns:
            ``(value [M], standard error over the simulated responses [M])``; nats for the EIGs, squared units of the
            focused parameter for ``evr``.

        Raises:
            ValueError: On missing focused parameters or too few draws.
            RuntimeError: On a non-finite value.
        """
        import hbmep  # noqa: F401, PLC0415 - float64 and the CPU platform, set before jax starts
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        arrays = {k: np.asarray(v, dtype=np.float64) for k, v in draws.items()}     # [S] each
        out_arrays = (arrays if outer_draws is None
                      else {k: np.asarray(outer_draws[k], dtype=np.float64) for k in arrays})   # [S2] each
        if not set(self.focus) <= set(arrays) or (self.kind == "focused_eig" and set(self.focus) == set(arrays)):
            raise ValueError(f"focus {self.focus} must be a strict subset of the parameters {sorted(arrays)}.")
        if outer_draws is not None and self.kind == "focused_eig":
            raise ValueError("focused_eig uses one common set of draws (section 4.4.1: S2 = S3).")
        s_avail, s_out = next(iter(arrays.values())).size, next(iter(out_arrays.values())).size
        n_in, n_out = int(self.n_inner or s_avail), int(self.n_outer or s_out)
        if n_in > s_avail or n_out > s_out:
            raise ValueError(f"S1 = {n_in}, S2 = {n_out} requested from {s_avail} and {s_out} draws.")
        inner = {k: v[:n_in] for k, v in arrays.items()}
        outer = {k: v[:n_out] for k, v in out_arrays.items()}
        extra: np.ndarray = np.zeros(0)
        if self.kind == "focused_eig":
            if n_in != n_out:
                raise ValueError("focused_eig needs S2 = S3 (section 4.4.1).")
            extra = silverman_log_weights(np.stack([self._unconstrain(inner[k]) for k in self.focus], axis=1))  # [S, S]
        elif self.kind == "evr":
            f = inner[self.focus[0]]                                                # [S1]
            extra = f - f.mean()
        x = jnp.asarray(np.asarray(x_grid, dtype=np.float64).reshape(-1))           # [M]
        key = jax.random.key(int(seed))
        keys = jnp.broadcast_to(key, (x.size,)) if self.common_random_numbers else jax.random.split(key, x.size)
        if self._fn is None:
            self._fn = self._build()
        value, se = self._fn(keys, x, outer, inner, jnp.asarray(extra))
        value, se = np.asarray(value, dtype=np.float64), np.asarray(se, dtype=np.float64)   # [M], [M]
        if not (np.isfinite(value).all() and np.isfinite(se).all()):
            raise RuntimeError(f"{self.kind}: {int((~np.isfinite(value)).sum())} non-finite acquisition value(s).")
        return value, se


# ---------------------------------------------------------------------------
# Bayesian model, refitted by NUTS
# ---------------------------------------------------------------------------
class OnmepModel:
    """The paper's single-curve Bayesian model (Eq 11-12, Supp Fig S3c / S4), fitted from scratch by NUTS.

    Offers the raw-y reconstructor surface of :class:`~pfns4neurostim.models.baselines.hbmep_curves.HbmepCurveSurrogate`
    (``fit``, ``predict``, ``log_density``, ``fit_diagnostics``, ``params``, ``raw_y``) plus the posterior draws.

    The priors are written for % MSO and mV. ``x_scale`` multiplies the intensities given to :meth:`fit`; with
    ``y_rule = observed_max`` the responses are divided by the largest response **of that fit** (causal) before the
    priors see them. Predictions and densities come back in the caller's units, the draws stay in model units.

    Args:
        priors: ``{parameter: {family, args}}`` for every entry of :data:`PARAMS` (:data:`PRIOR_FAMILIES`).
        eps: Rectifier smoothing in the likelihood (see :class:`CurveLikelihood`).
        mixture: Outlier mixture of Supp Fig S4: ``null`` or ``{q_max, outlier_scale}``.
        num_chains: NUTS chains.
        num_warmup: Warmup iterations per chain.
        num_samples: Kept iterations per chain.
        target_accept_prob: NUTS target acceptance.
        max_tree_depth: NUTS maximum tree depth.
        chain_method: ``parallel`` (one host device per chain; an error when jax has fewer) or ``vectorized``.
        max_obs: Data are padded with masked rows to this length, so the sampler compiles once for a whole sequence;
            longer data are padded to the next multiple.
        x_scale: Multiplier of the intensities (1 when they are already % MSO).
        y_rule: ``identity`` (responses are mV) or ``observed_max``.
        seed: NUTS seed when :meth:`fit` is given none.

    Raises:
        ValueError: On an incomplete or malformed prior, or an out-of-range setting.
    """

    raw_y: bool = True

    def __init__(self, priors: Mapping[str, Mapping[str, Any]], eps: float, mixture: Mapping[str, float] | None,
                 num_chains: int, num_warmup: int, num_samples: int, target_accept_prob: float, max_tree_depth: int,
                 chain_method: str, max_obs: int, x_scale: float = 1.0,
                 y_rule: str = "identity", seed: int = 42) -> None:
        if set(priors) != set(PARAMS):
            raise ValueError(f"priors must name exactly {PARAMS}, got {sorted(priors)}.")
        for k, p in priors.items():
            if set(p) != {"family", "args"} or p["family"] not in PRIOR_FAMILIES \
                    or len(p["args"]) != PRIOR_FAMILIES[p["family"]] or not float(p["args"][-1]) > 0.0:
                raise ValueError(f"prior of {k!r} must be {{family, args}} with family in "
                                 f"{sorted(PRIOR_FAMILIES)} and a positive scale, got {dict(p)}.")
        if mixture is not None and (set(mixture) != {"q_max", "outlier_scale"} or not 0.0 < mixture["q_max"] < 1.0
                                    or not mixture["outlier_scale"] > 0.0):
            raise ValueError(f"mixture must be null or {{q_max in (0, 1), outlier_scale > 0}}, got {mixture}.")
        if min(num_chains, num_warmup, max_tree_depth, max_obs) < 1 or num_samples < 4:
            raise ValueError("chains, warmup, tree depth and max_obs must be >= 1 and num_samples >= 4.")
        if chain_method not in ("parallel", "vectorized"):
            raise ValueError(f"chain_method must be parallel or vectorized, got {chain_method!r}.")
        if y_rule not in ("identity", "observed_max") or not float(x_scale) > 0.0:
            raise ValueError(f"need y_rule identity | observed_max and x_scale > 0, got {y_rule!r}, {x_scale}.")
        self._params: dict[str, Any] = {k: v for k, v in locals().items() if k not in ("self", "k", "p")}
        self.likelihood = CurveLikelihood(eps)
        self._run: Any = None
        self._gamma_fn: Any = None
        self._draws: dict[str, np.ndarray] | None = None
        self._y_scale = float("nan")
        self._diag: dict[str, float] = {}

    @property
    def params(self) -> dict[str, Any]:
        """Constructor arguments."""
        return dict(self._params)

    @property
    def draws(self) -> dict[str, np.ndarray]:
        """Posterior draws of :data:`PARAMS` in model units, each shape [S] (chains concatenated).

        Raises:
            RuntimeError: Before :meth:`fit`.
        """
        if self._draws is None:
            raise RuntimeError("OnmepModel used before fit.")
        return {k: self._draws[k] for k in PARAMS}

    def _numpyro_model(self, x: Any, y: Any, observed: Any) -> None:
        """The NumPyro program: priors, curve, masked Gamma (or mixture) likelihood; x, y, observed have shape [m]."""
        import jax.numpy as jnp  # noqa: PLC0415
        import numpyro  # noqa: PLC0415
        import numpyro.distributions as dist  # noqa: PLC0415

        theta: dict[str, Any] = {}
        for k in PARAMS:
            prior = self._params["priors"][k]
            args = [float(v) for v in prior["args"]]
            d = dist.HalfNormal(*args) if prior["family"] == "half_normal" else dist.TruncatedNormal(*args, low=0.0)
            theta[k] = numpyro.sample(k, d)                                         # []
        _, alpha, beta = self.likelihood.gamma(x, theta)                            # [m], [m]
        obs = dist.Gamma(concentration=alpha, rate=beta)
        mix = self._params["mixture"]
        if mix is not None:                                                         # Supp Fig S4, z summed out
            q = numpyro.sample("q", dist.Uniform(0.0, float(mix["q_max"])))         # []
            weights = jnp.broadcast_to(jnp.stack([1.0 - q, q]), (*x.shape, 2))      # [m, 2]
            outlier = dist.HalfNormal(float(mix["outlier_scale"]) * jnp.ones_like(x))
            obs = dist.MixtureGeneral(dist.Categorical(probs=weights), [obs, outlier],
                                      support=dist.constraints.positive)
        with numpyro.handlers.mask(mask=observed):
            numpyro.sample("y", obs, obs=y)

    def _sampler(self) -> Any:
        """Compiled ``(chain keys [C], x [m], y [m], observed [m]) -> (draws {[C, D]}, diverging [C, D])``, built once.

        One single-chain NumPyro run per chain, mapped over the chain keys with the data as *arguments*. NumPyro's own
        ``MCMC(num_chains=C, chain_method="parallel")`` closes over the data and recompiles at every fit (3-4 s per step
        here, measured 2026-12-15); the chain keys are split the same way.
        """
        if self._run is None:
            import hbmep  # noqa: F401, PLC0415 - sets the CPU platform, host devices and float64 before jax starts
            import jax  # noqa: PLC0415
            from numpyro.infer import MCMC, NUTS  # noqa: PLC0415

            p = self._params
            if p["chain_method"] == "parallel" and jax.local_device_count() < int(p["num_chains"]):
                raise RuntimeError(f"chain_method 'parallel' needs {p['num_chains']} host devices, jax has "
                                   f"{jax.local_device_count()}: set XLA_FLAGS=--xla_force_host_platform_device_count="
                                   f"{p['num_chains']} before jax starts (chains would otherwise run in sequence).")

            def chain(key: Any, x: Any, y: Any, observed: Any) -> tuple[dict[str, Any], Any]:
                kernel = NUTS(self._numpyro_model, target_accept_prob=float(p["target_accept_prob"]),
                              max_tree_depth=int(p["max_tree_depth"]))
                mcmc = MCMC(kernel, num_warmup=int(p["num_warmup"]), num_samples=int(p["num_samples"]), num_chains=1,
                            progress_bar=False)
                mcmc.run(key, x, y, observed, extra_fields=("diverging",))
                return mcmc.get_samples(), mcmc.get_extra_fields()["diverging"]

            axes = (0, None, None, None)
            self._run = (jax.pmap(chain, in_axes=axes) if p["chain_method"] == "parallel"
                         else jax.jit(jax.vmap(chain, in_axes=axes)))
        return self._run

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int | None = None) -> None:
        """Sample the posterior given every observation so far.

        Args:
            X: Intensities (caller's units), shape [n] or [n, 1], >= 0 after scaling.
            y: Responses (caller's units), shape [n], all > 0.
            seed: NUTS seed; ``None`` = the constructor's.

        Raises:
            ValueError: On mismatched shapes, a negative intensity or a non-positive response.
            RuntimeError: On non-finite data or draws.
        """
        x = self._check_x(X) * float(self._params["x_scale"])                       # [n]
        y = np.asarray(y, dtype=np.float64).reshape(-1)                             # [n]
        if x.size != y.size or y.size == 0:
            raise ValueError(f"X has {x.size} rows and y {y.size} values; need the same, at least one.")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise RuntimeError("OnmepModel.fit received a non-finite intensity or response.")
        if (y <= 0.0).any() or (x < 0.0).any():
            raise ValueError("the model needs x >= 0 and raw responses > 0 (Gamma likelihood).")
        scale = float(y.max()) if self._params["y_rule"] == "observed_max" else 1.0
        n, pad = y.size, int(self._params["max_obs"])
        m = int(math.ceil(n / pad) * pad)
        xp, yp, obs = np.zeros(m), np.ones(m), np.zeros(m, dtype=bool)              # [m] padded with masked rows
        xp[:n], yp[:n], obs[:n] = x, y / scale, True
        sampler = self._sampler()
        import jax  # noqa: PLC0415
        from numpyro.diagnostics import effective_sample_size, split_gelman_rubin  # noqa: PLC0415

        t0 = time.perf_counter()
        key = jax.random.key(int(self._params["seed"] if seed is None else seed))
        samples, diverging = sampler(jax.random.split(key, int(self._params["num_chains"])), xp, yp, obs)
        grouped = {k: np.asarray(v, dtype=np.float64) for k, v in samples.items()}  # [C, D] each
        n_div = int(np.asarray(diverging).sum())
        fit_time = time.perf_counter() - t0
        bad = [k for k, v in grouped.items() if not np.isfinite(v).all()]
        if bad:
            raise RuntimeError(f"NaN / infinite posterior draws of {bad} at n = {n}.")
        rhat = max(float(split_gelman_rubin(v)) for v in grouped.values())
        ess = min(float(effective_sample_size(v)) for v in grouped.values())
        self._draws = {k: v.reshape(-1) for k, v in grouped.items()}                # [S]
        self._y_scale = scale
        self._diag = {"onmep_max_rhat": rhat, "onmep_min_ess": ess, "onmep_divergences": float(n_div),
                      "onmep_n_draws": float(self._draws["a"].size),
                      "onmep_n_obs": float(n), "onmep_y_scale": scale, "onmep_fit_time_s": fit_time}

    def fit_diagnostics(self) -> dict[str, float]:
        """Sampler record of the last fit (no pass / fail rule: the paper declares none), keys :data:`ONMEP_DIAGNOSTIC_KEYS`."""
        return dict(self._diag)

    @staticmethod
    def _check_x(X: np.ndarray) -> np.ndarray:
        """The single stimulation axis as [n]."""
        x = np.asarray(X, dtype=np.float64)
        x = x[:, 0] if x.ndim == 2 and x.shape[1] == 1 else x
        if x.ndim != 1:
            raise ValueError(f"OnmepModel has one stimulation axis; X has shape {np.shape(X)}.")
        return x

    def _gamma_draws(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-draw ``(mu, alpha, beta)`` at ``X`` in model units, each shape [S, N]."""
        import jax  # noqa: PLC0415

        if self._gamma_fn is None:
            self._gamma_fn = jax.jit(self.likelihood.positive_gamma)
        x = self._check_x(X)[None, :] * float(self._params["x_scale"])              # [1, N]
        out = self._gamma_fn(x, {k: v[:, None] for k, v in self.draws.items()})     # [S, N] each
        mu, alpha, beta = (np.asarray(v, dtype=np.float64) for v in out)
        if not (np.isfinite(mu).all() and np.isfinite(beta).all() and (alpha > 0).all()):
            raise RuntimeError("non-finite Gamma parameters from the posterior draws.")
        return mu, alpha, beta

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posterior-predictive mean and SD of a non-outlier response (law of total variance), caller's units.

        Args:
            X: Intensities, shape [N] or [N, 1].

        Returns:
            ``(mean, std)``, each shape [N].
        """
        mu, _, beta = self._gamma_draws(X)                                          # [S, N]
        std = np.sqrt((mu / beta).mean(axis=0) + mu.var(axis=0))                    # [N] E[Var] + Var[E]
        return mu.mean(axis=0) * self._y_scale, std * self._y_scale

    def predict_marginals(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Alias of :meth:`predict` (the surrogate protocol's name)."""
        return self.predict(X)

    def log_density(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Log posterior-predictive density of responses, the model's own likelihood averaged over the draws (Eq 2).

        Includes the outlier component when the model has one.

        Args:
            X: Intensities, shape [N] or [N, 1].
            y: Responses, shape [N].

        Returns:
            Nats per caller's response unit, shape [N]; ``-inf`` for ``y <= 0``.
        """
        from scipy.special import gammaln, logsumexp  # noqa: PLC0415

        _, alpha, beta = self._gamma_draws(X)                                       # [S, N]
        y = np.asarray(y, dtype=np.float64).reshape(-1) / self._y_scale             # [N]
        if y.size != alpha.shape[1]:
            raise ValueError(f"X has {alpha.shape[1]} rows and y {y.size} values; need the same.")
        out = np.full(y.shape, -np.inf)                                             # [N]
        pos = y > 0.0
        a, b, yp = alpha[:, pos], beta[:, pos], y[pos]                              # [S, P], [S, P], [P]
        lp = a * np.log(b) - gammaln(a) + (a - 1.0) * np.log(yp) - b * yp           # [S, P]
        mix = self._params["mixture"]
        if mix is not None:
            assert self._draws is not None
            q, s = self._draws["q"][:, None], float(mix["outlier_scale"])           # [S, 1]
            lp_out = 0.5 * math.log(2.0 / math.pi) - math.log(s) - 0.5 * (yp / s) ** 2   # [P] half-normal
            lp = np.logaddexp(np.log1p(-q) + lp, np.log(q) + lp_out)                # [S, P]
        out[pos] = logsumexp(lp, axis=0) - math.log(lp.shape[0]) - math.log(self._y_scale)
        if np.isnan(out).any() or np.isposinf(out).any():
            raise RuntimeError("the posterior-predictive log density is NaN or +inf.")
        return out


# ---------------------------------------------------------------------------
# Endpoints (section 4.3)
# ---------------------------------------------------------------------------
def curve_mean(x: np.ndarray, theta: Mapping[str, Any], zero_baseline: bool = False) -> np.ndarray:
    """The curve of Eq 12 with its hard rectifier, in numpy.

    Args:
        x: Intensities, broadcastable against the parameter arrays.
        theta: Curve parameters (scalars or arrays).
        zero_baseline: Set ``g = 0`` (the paper's Omega_0).

    Returns:
        ``F(x | Omega)``, the broadcast shape.
    """
    from scipy.special import expit  # noqa: PLC0415

    a, b, g, h, v = (np.asarray(theta[k], dtype=np.float64) for k in CURVE_PARAMS)
    rise = -v + (h + v) * expit(b * (np.asarray(x, dtype=np.float64) - a) - np.log(h) + np.log(v))
    return (0.0 if zero_baseline else g) + np.maximum(rise, 0.0)


def threshold_error(truth: Mapping[str, float], draws: Mapping[str, np.ndarray]) -> float:
    """``e_a = E |a - a_s|`` over the posterior draws (section 4.3): a posterior-expected loss, not a point error."""
    return float(np.mean(np.abs(float(truth["a"]) - np.asarray(draws["a"], dtype=np.float64))))


def predictive_error(truth: Mapping[str, float], draws: Mapping[str, np.ndarray], x_max: float, n_grid: int) -> float:
    """``e_y = E int_0^xmax |F(x | Omega_0) - F(x | Omega_0,s)| dx / h`` (section 4.3), in intensity units.

    Args:
        truth: True parameters.
        draws: Posterior draws, each shape [S].
        x_max: Upper integration limit (100 % MSO in the paper).
        n_grid: Trapezoid points (501 in the paper).

    Returns:
        The posterior-expected integrated absolute error, baselines removed, divided by the true ``h``.
    """
    x = np.linspace(0.0, float(x_max), int(n_grid))                                 # [G]
    true = curve_mean(x, truth, zero_baseline=True)                                 # [G]
    est = curve_mean(x[None, :], {k: np.asarray(draws[k])[:, None] for k in CURVE_PARAMS}, zero_baseline=True)  # [S, G]
    return float(trapezoid(np.abs(true - est), x, axis=1).mean() / float(truth["h"]))


# ---------------------------------------------------------------------------
# Comparison designs (section 4.4.2)
# ---------------------------------------------------------------------------
def nested_uniform_sequence(n: int, n_bits: int, shift: int, x_max: int) -> np.ndarray:
    """Nested quasi-random integer intensities: every prefix is roughly equispaced (section 4.4.2).

    A base-2 van der Corput sequence (the one-dimensional Halton sequence) on the integers ``0 .. 2^n_bits - 1`` with a
    digital (XOR) shift, values above ``x_max`` skipped. The paper names only "nested quasi-random sequences in SciPy";
    with ``n_bits = 7, shift = 77, x_max = 100`` this rule gives the very sets plotted in Supp Fig S8 (n = 3 .. 64).

    Args:
        n: Number of intensities.
        n_bits: Bits of the integer range.
        shift: Digital shift, in ``[0, 2^n_bits)``.
        x_max: Largest admissible intensity.

    Returns:
        Intensities in acquisition order, shape [n].

    Raises:
        ValueError: On a shift out of range or more intensities than the sequence holds.
    """
    size = 2 ** int(n_bits)
    if not 0 <= int(shift) < size:
        raise ValueError(f"shift must be in [0, {size}), got {shift}.")
    reversed_bits = np.array([int(format(i, f"0{int(n_bits)}b")[::-1], 2) for i in range(size)])    # [2^n_bits]
    seq = reversed_bits ^ int(shift)
    seq = seq[seq <= int(x_max)]
    if n > seq.size:
        raise ValueError(f"{n} intensities requested, the sequence holds {seq.size}.")
    return seq[: int(n)].astype(np.float64)


def ml_pest_estimate(x: np.ndarray, y: np.ndarray, cutoff: float, relative_spread: float, t_max: float, t_step: float,
                     plateau_tol: float) -> float:
    """Maximum-likelihood motor threshold of ML-PEST; the next stimulus is this estimate.

    This paper gives the 50 uV binarisation and the probit curve (Supp Fig S9) and otherwise uses "an existing
    implementation" from its reference [39] (Wang, Peterchev & Goetz 2023), whose text states the rest for the Awiszus
    (2003) method: spread ``s = 0.07 t``, the next stimulus is the maximum-likelihood ``t``, the mean over a plateau.

    Args:
        x: Intensities so far, shape [n].
        y: Responses so far, shape [n], in the units of ``cutoff``.
        cutoff: A response of at least this size counts as a motor response.
        relative_spread: ``s / t``.
        t_max: Upper end of the threshold grid (grid ``t_step, 2 t_step, .., t_max``).
        t_step: Grid step.
        plateau_tol: Log-likelihood distance from the maximum that still belongs to the plateau.

    Returns:
        The threshold estimate.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)                                 # [n]
    sign = np.where(np.asarray(y, dtype=np.float64).reshape(-1) >= float(cutoff), 1.0, -1.0)    # [n]
    t = np.arange(1, int(round(t_max / t_step)) + 1) * float(t_step)                # [T]
    z = (x[None, :] - t[:, None]) / (float(relative_spread) * t[:, None])           # [T, n]
    loglik = log_ndtr(sign[None, :] * z).sum(axis=1)                                # [T]
    if not np.isfinite(loglik).any():
        raise RuntimeError("ML-PEST: the likelihood is zero at every threshold.")
    return float(t[loglik >= loglik.max() - float(plateau_tol)].mean())
