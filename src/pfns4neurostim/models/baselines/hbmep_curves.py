"""hbMEP recruitment curves fitted by Gamma maximum likelihood: BED reconstruction comparators (Hyp D; user, 2026-12-02).

The curves and the noise model are those of Tyagi et al. (2025, Brain Stimulation, doi 10.1016/j.brs.2025.09.008;
arXiv 2407.08709), taken **from the paper's own library**, vendored at ``libs/hbmep`` @ v0.9.0 and installed in the
``pfns4neurostim-hbmep`` environment (it needs Python >= 3.11 and numpy < 2):

* ``rectified_logistic`` (``hbmep.functional``; the paper's Eq 4.1.5) with the rectifier smoothing ``eps`` of the
  library's ``StandardHB`` model (``hbmep.model.standard.EPS``, 1e-3; the paper's rat config ``J_RCML_000.toml`` does
  not override it), parameters ``a`` (threshold), ``b`` (growth), ``g`` (offset), ``h`` (offset to saturation),
  ``v`` (inflection location);
* ``logistic5`` (``hbmep.functional``), the paper's best sigmoid (``a`` = S50, ``v`` = asymmetry; ``v = 1`` is
  logistic-4, i.e. the Boltzmann form);
* the Gamma likelihood of ``hbmep.model.BaseModel.gamma_likelihood``: ``beta = 1/c1 + 1/(c2 mu)``,
  ``alpha = beta mu``, ``y ~ Gamma(alpha, beta)`` (shape-rate; mean ``mu``, variance ``mu / beta``).

**What differs from the paper (declared).** The paper fits these curves by NUTS, hierarchically (HB) or per curve
(nHB). Here each curve is fitted **by maximum likelihood** on the queried pulses only, at every query step of a BED
sequence (a posterior per step would cost thousands of MCMC runs). The point estimate is the MLE, not a posterior
mean, and the predictive SD is the Gamma noise only (``sqrt(mu / beta)``), with no parameter uncertainty. Out-of-sample
log density (ELPD) is scored with the fitted Gamma itself (:meth:`HbmepCurveSurrogate.log_density`; user, 2026-12-05),
not a Gaussian summary of it.

**Raw responses.** The Gamma likelihood needs positive responses on their own scale, so this comparator fits **raw
y** (``raw_y = True``): the reconstruction path does not apply the run's online y scaler to it
(``evaluation.reconstruction.fit_prefix``), and it can never drive a design (``run_active_design`` refuses it). A
non-positive observed response is an error. x is the task's MinMax (affine), which the curves absorb in ``a``, ``b``.

**Declared fitting rules** (every value reachable through the constructor, ``configs/model/hbmep_*.yaml``):

* parameters ``(a, log b, log g, log h, log v, log c1, log c2)``, box-bounded relative to the observed data:
  ``a`` in ``[min x - m_x ptp(x), max x + m_x ptp(x)]``; ``b ptp(x)`` in ``[b_min, b_max]``; ``g`` in
  ``[g_min_fraction min y, max y]``; ``h`` in ``[h_min_fraction ptp(y), h_max_factor max y]``; ``v`` in
  ``[v_min_fraction ptp(y), v_max_factor max y]`` (rectified-logistic, response units) or ``[v5_min, v5_max]``
  (logistic-5, unitless); ``c1 / max y`` and ``c2`` in ``[c_min, c_max]`` (``c1`` carries response units, ``c2`` is
  a squared coefficient of variation), which keeps the Gamma variance away from 0 near an exact fit;
* starts from data quantiles (``g0 = q_low(y)``, ``h0 = q_high(y) - g0``; ``a0`` the lowest level whose mean exceeds
  ``g0 + a_start_fraction h0`` for the rectified-logistic (threshold), ``g0 + h0 / 2`` for logistic-5 (S50);
  ``b0 ptp(x) = b_start``; ``v0`` = ``v_start_fraction h0`` or ``v5_start``; ``c1 = max y``, ``c2 = c2_start``),
  then ``n_restarts - 1`` seeded jittered restarts (``seed``, ``restart_jitter`` in each free coordinate's units);
* L-BFGS-B on the negative log-likelihood, value and gradient from jax (float64); data padded to a multiple of
  ``pad_bucket`` with zero weights so each curve compiles once per padded length;
* fallback (never silent): the constant-mean model ``mean(y)``, ``std = sqrt(var(y) (1 + 1/n))``, when
  ``n < min_points`` (default 8 = 7 parameters + 1), fewer than ``min_unique_x`` levels, a flat context, or no restart
  converging to a finite optimum; ``fit_diagnostics()['hbmep_fallback']`` is then 1.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln

__all__ = ["HbmepCurveSurrogate", "CURVES", "HBMEP_DIAGNOSTIC_KEYS"]

#: The curves this comparator fits (names of ``hbmep.functional``).
CURVES: tuple[str, ...] = ("rectified_logistic", "logistic5")
#: The keys :meth:`HbmepCurveSurrogate.fit_diagnostics` reports after every fit (the same set on every fit).
HBMEP_DIAGNOSTIC_KEYS: tuple[str, ...] = (
    "hbmep_fallback", "hbmep_nll", "hbmep_a", "hbmep_b", "hbmep_g", "hbmep_h", "hbmep_v", "hbmep_c1", "hbmep_c2",
    "hbmep_n_points", "hbmep_restarts_ok", "hbmep_at_bound")
_N_PARAMS: int = 7
_COMPILED: dict[tuple[str, float], Any] = {}


def _objective(curve: str, eps: float) -> Any:
    """Jitted ``(theta, x, y, w) -> (nll, grad)`` of one curve (cached per curve and eps)."""
    key = (curve, float(eps))
    if key in _COMPILED:
        return _COMPILED[key]
    import jax  # noqa: PLC0415 - the hbmep environment only
    import jax.numpy as jnp  # noqa: PLC0415
    from hbmep import functional as F  # noqa: PLC0415 - the paper's library (libs/hbmep)
    from hbmep.model import BaseModel  # noqa: PLC0415
    from jax.scipy.special import gammaln  # noqa: PLC0415

    def nll(theta: Any, x: Any, y: Any, w: Any) -> Any:
        a = theta[0]
        b, g, h, v, c1, c2 = (jnp.exp(theta[i]) for i in range(1, _N_PARAMS))
        if curve == "rectified_logistic":
            mu = F.rectified_logistic(x, a, b, g, h, v, eps)                            # [n]
        else:
            mu = F.logistic5(x, a, b, g, h, v)                                          # [n]
        alpha, beta = BaseModel.gamma_likelihood(mu, c1, c2)                            # [n], [n]
        logp = alpha * jnp.log(beta) - gammaln(alpha) + (alpha - 1.0) * jnp.log(y) - beta * y   # [n]
        return -jnp.sum(w * logp)

    fn = jax.jit(jax.value_and_grad(nll))
    _COMPILED[key] = fn
    return fn


def _curve_values(curve: str, eps: float, x: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(mu, beta)`` at x for parameters ``theta`` (float64 numpy): the Gamma mean and rate (variance ``mu / beta``)."""
    import jax.numpy as jnp  # noqa: PLC0415
    from hbmep import functional as F  # noqa: PLC0415
    from hbmep.model import BaseModel  # noqa: PLC0415

    a = float(theta[0])
    b, g, h, v, c1, c2 = (float(math.exp(t)) for t in theta[1:])
    xj = jnp.asarray(x, dtype=jnp.float64)
    mu = F.rectified_logistic(xj, a, b, g, h, v, eps) if curve == "rectified_logistic" else F.logistic5(xj, a, b, g, h, v)
    _, beta = BaseModel.gamma_likelihood(mu, c1, c2)
    return np.asarray(mu, dtype=np.float64), np.asarray(beta, dtype=np.float64)


class HbmepCurveSurrogate:
    """Per-curve Gamma maximum-likelihood fit of an hbMEP recruitment curve on one stimulation axis.

    Satisfies the ``fit`` / ``predict`` surface :class:`~pfns4neurostim.models.protocol.SurrogateAdapter` wraps. Every
    rule is in the module docstring.

    Args:
        curve: One of :data:`CURVES`.
        eps: Rectifier smoothing of the rectified-logistic; ``None`` = the library's ``StandardHB`` value.
        min_points: Fewest observations for a curve fit (below: fallback).
        min_unique_x: Fewest distinct observed levels for a curve fit.
        start_low_quantile: Quantile of y giving ``g0``.
        start_high_quantile: Quantile of y giving ``g0 + h0``.
        a_start_fraction: Fraction of ``h0`` above ``g0`` that marks the rectified-logistic's starting threshold.
        b_start: Starting ``b ptp(x)``.
        b_min: Lower bound of ``b ptp(x)``.
        b_max: Upper bound of ``b ptp(x)``.
        x_margin_fraction: ``m_x`` of the ``a`` bounds.
        g_min_fraction: Lower bound of ``g`` as a fraction of ``min(y)``.
        h_min_fraction: Lower bound of ``h`` as a fraction of ``ptp(y)``.
        h_max_factor: Upper bound of ``h`` as a multiple of ``max(y)``.
        v_start_fraction: Starting ``v / h0`` (rectified-logistic).
        v_min_fraction: Lower bound of ``v`` as a fraction of ``ptp(y)`` (rectified-logistic).
        v_max_factor: Upper bound of ``v`` as a multiple of ``max(y)`` (rectified-logistic).
        v5_start: Starting ``v`` (logistic-5).
        v5_min: Lower bound of ``v`` (logistic-5).
        v5_max: Upper bound of ``v`` (logistic-5).
        c2_start: Starting ``c2``.
        c_min: Lower bound of ``c1 / max(y)`` and ``c2``.
        c_max: Upper bound of ``c1 / max(y)`` and ``c2``.
        n_restarts: Optimiser starts (the data-relative start, then seeded jitters).
        restart_jitter: SD of the jitter added to each free coordinate of a restart.
        seed: Seed of the restart jitter.
        max_iter: L-BFGS-B iteration budget per start.
        pad_bucket: Data are padded to a multiple of this length (one compilation per padded length).
        std_floor_abs: Absolute floor of the predictive std.
        std_floor_fraction: Floor of the predictive std as a fraction of ``ptp(y)``.
        bound_rtol: Relative distance (of the bound interval) under which a parameter is reported at its bound.

    Raises:
        ValueError: On an unknown curve or inconsistent rule values.
    """

    raw_y: bool = True

    def __init__(self, curve: str, eps: float | None = None, min_points: int = 8, min_unique_x: int = 5,
                 start_low_quantile: float = 0.1, start_high_quantile: float = 0.9, a_start_fraction: float = 0.1,
                 b_start: float = 10.0, b_min: float = 0.1, b_max: float = 1000.0, x_margin_fraction: float = 0.5,
                 g_min_fraction: float = 0.01, h_min_fraction: float = 0.01, h_max_factor: float = 10.0,
                 v_start_fraction: float = 0.1, v_min_fraction: float = 1e-3, v_max_factor: float = 10.0,
                 v5_start: float = 1.0, v5_min: float = 0.05, v5_max: float = 20.0, c2_start: float = 0.1,
                 c_min: float = 1e-6, c_max: float = 1e3, n_restarts: int = 8, restart_jitter: float = 1.0,
                 seed: int = 42, max_iter: int = 500, pad_bucket: int = 16, std_floor_abs: float = 1e-9,
                 std_floor_fraction: float = 1e-3, bound_rtol: float = 1e-3) -> None:
        if curve not in CURVES:
            raise ValueError(f"curve {curve!r} not in {CURVES}.")
        if min_points < _N_PARAMS + 1 or n_restarts < 1 or pad_bucket < 1:
            raise ValueError(f"need min_points >= {_N_PARAMS + 1}, n_restarts >= 1, pad_bucket >= 1.")
        if not (0.0 <= start_low_quantile < start_high_quantile <= 1.0):
            raise ValueError("need 0 <= start_low_quantile < start_high_quantile <= 1.")
        if not (0.0 < b_min < b_start < b_max and 0.0 < v5_min < v5_start < v5_max and 0.0 < c_min < c_max):
            raise ValueError("inconsistent b / v5 / c bounds and starts.")
        if eps is None:
            from hbmep.model.standard import EPS  # noqa: PLC0415 - the library's StandardHB smoothing
            eps = float(EPS)
        self._params: dict[str, Any] = {k: v for k, v in locals().items() if k not in ("self", "EPS")}
        self._params["eps"] = float(eps)
        self._fitted = False
        self._theta: np.ndarray | None = None
        self._diag: dict[str, float] = {}
        self.fallback_reason: str | None = None

    @property
    def params(self) -> dict[str, Any]:
        """Constructor arguments (to build an identically configured copy)."""
        return dict(self._params)

    # --- fitting --------------------------------------------------------------
    def _set_fallback(self, y: np.ndarray, reason: str) -> None:
        n = y.size
        var = float(np.var(y, ddof=1)) if n > 1 else 0.0
        self._theta = None
        self._mean_const, self._var_const = float(np.mean(y)), var * (1.0 + 1.0 / n)
        self.fallback_reason = reason
        self._diag = {k: float("nan") for k in HBMEP_DIAGNOSTIC_KEYS}
        self._diag.update(hbmep_fallback=1.0, hbmep_n_points=float(n), hbmep_restarts_ok=0.0, hbmep_at_bound=0.0)

    def _starts_and_bounds(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Data-relative start and bounds of ``(a, log b, log g, log h, log v, log c1, log c2)``, each shape [7]."""
        p = self._params
        xr, yr, ymax, ymin = float(np.ptp(x)), float(np.ptp(y)), float(y.max()), float(y.min())
        g0 = max(float(np.quantile(y, p["start_low_quantile"])), p["g_min_fraction"] * ymin * 2.0)
        h0 = max(float(np.quantile(y, p["start_high_quantile"])) - g0, p["h_min_fraction"] * yr * 2.0)
        levels = np.unique(x)                                                       # [L]
        means = np.array([y[x == lv].mean() for lv in levels])                      # [L]
        rect = p["curve"] == "rectified_logistic"
        mark = g0 + (p["a_start_fraction"] if rect else 0.5) * h0
        reached = np.flatnonzero(means >= mark)
        a0 = float(levels[reached[0]]) if reached.size else float(np.median(x))
        if rect:
            v0, v_lo, v_hi = p["v_start_fraction"] * h0, p["v_min_fraction"] * yr, p["v_max_factor"] * ymax
        else:
            v0, v_lo, v_hi = p["v5_start"], p["v5_min"], p["v5_max"]
        mx = p["x_margin_fraction"]
        lo = np.array([x.min() - mx * xr, math.log(p["b_min"] / xr), math.log(p["g_min_fraction"] * ymin),
                       math.log(p["h_min_fraction"] * yr), math.log(v_lo), math.log(p["c_min"] * ymax),
                       math.log(p["c_min"])])                                       # [7]
        hi = np.array([x.max() + mx * xr, math.log(p["b_max"] / xr), math.log(ymax),
                       math.log(p["h_max_factor"] * ymax), math.log(v_hi), math.log(p["c_max"] * ymax),
                       math.log(p["c_max"])])                                       # [7]
        x0 = np.array([a0, math.log(p["b_start"] / xr), math.log(g0), math.log(h0), math.log(v0), math.log(ymax),
                       math.log(p["c2_start"])])                                    # [7]
        return np.clip(x0, lo, hi), lo, hi

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the curve by Gamma maximum likelihood, or the declared fallback.

        Args:
            X: Observed intensities, shape [n, 1] (one stimulation axis).
            y: Observed raw responses, shape [n] (all > 0).

        Raises:
            ValueError: If X has more than one column, the shapes disagree, or a response is not positive.
            RuntimeError: On a non-finite input.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]                                                          # [n, 1]
        if X.ndim != 2 or X.shape[1] != 1:
            raise ValueError(f"HbmepCurveSurrogate is one-dimensional; X has shape {X.shape}.")
        y = np.asarray(y, dtype=np.float64).reshape(-1)                             # [n]
        if X.shape[0] != y.size or y.size == 0:
            raise ValueError(f"X has {X.shape[0]} rows and y {y.size} values; need the same, at least one.")
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise RuntimeError("HbmepCurveSurrogate.fit received a non-finite X or y.")
        if (y <= 0.0).any():
            raise ValueError("the Gamma likelihood needs positive responses: fit raw y (raw_y), not a scaled copy.")
        x = X[:, 0]                                                                 # [n]
        p = self._params
        self._fitted = True
        self._floor = max(float(p["std_floor_abs"]), float(p["std_floor_fraction"]) * float(np.ptp(y)))
        n = y.size
        if n < p["min_points"]:
            self._set_fallback(y, f"n = {n} < min_points = {p['min_points']}")
            return
        if np.unique(x).size < p["min_unique_x"]:
            self._set_fallback(y, f"{np.unique(x).size} distinct levels < min_unique_x = {p['min_unique_x']}")
            return
        if float(np.ptp(y)) == 0.0:
            self._set_fallback(y, "flat context (ptp(y) = 0)")
            return
        x0, lo, hi = self._starts_and_bounds(x, y)
        size = int(math.ceil(n / p["pad_bucket"]) * p["pad_bucket"])
        xp = np.full(size, float(x[0]))                                             # [m] padded
        yp = np.full(size, float(y[0]))                                             # [m]
        wp = np.zeros(size)                                                         # [m] 0 = padding
        xp[:n], yp[:n], wp[:n] = x, y, 1.0
        fn = _objective(p["curve"], p["eps"])

        def value_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            val, grad = fn(theta, xp, yp, wp)
            return float(val), np.asarray(grad, dtype=np.float64)

        rng = np.random.default_rng(int(p["seed"]))
        starts = [x0] + [np.clip(x0 + p["restart_jitter"] * rng.standard_normal(x0.size), lo, hi)
                         for _ in range(int(p["n_restarts"]) - 1)]
        best, best_val, ok = None, math.inf, 0
        for s in starts:
            res = minimize(value_grad, s, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                           options={"maxiter": int(p["max_iter"])})
            if np.isfinite(res.fun) and np.isfinite(res.x).all():
                ok += 1
                if res.fun < best_val:
                    best, best_val = np.asarray(res.x, dtype=np.float64), float(res.fun)
        if best is None:
            self._set_fallback(y, "no restart reached a finite optimum")
            return
        width = hi - lo
        at_bound = bool(np.any((best - lo <= p["bound_rtol"] * width) | (hi - best <= p["bound_rtol"] * width)))
        self._theta = best
        self.fallback_reason = None
        a, (b, g, h, v, c1, c2) = float(best[0]), (float(math.exp(t)) for t in best[1:])
        self._diag = {"hbmep_fallback": 0.0, "hbmep_nll": best_val, "hbmep_a": a, "hbmep_b": b, "hbmep_g": g,
                      "hbmep_h": h, "hbmep_v": v, "hbmep_c1": c1, "hbmep_c2": c2, "hbmep_n_points": float(n),
                      "hbmep_restarts_ok": float(ok), "hbmep_at_bound": float(at_bound)}

    # --- prediction -----------------------------------------------------------
    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean (the fitted curve) and std (the Gamma noise, ``sqrt(mu / beta)``), raw units.

        Args:
            X: Candidate intensities, shape [N, 1].

        Returns:
            ``(mean, std)``, each shape [N]; std >= the declared floor.

        Raises:
            RuntimeError: If called before ``fit`` or on a non-finite result.
            ValueError: If X has more than one column.
        """
        if not self._fitted:
            raise RuntimeError("HbmepCurveSurrogate.predict called before fit.")
        x = self._check_x(X)                                                      # [N]
        if self._theta is None:
            mean, var = np.full(x.shape, self._mean_const), np.full(x.shape, self._var_const)   # [N], [N]
        else:
            mean, beta = _curve_values(self._params["curve"], self._params["eps"], x, self._theta)  # [N], [N]
            var = mean / beta                                                       # [N] Gamma variance
        std = np.maximum(np.sqrt(np.maximum(var, 0.0)), self._floor)                # [N]
        if not (np.isfinite(mean).all() and np.isfinite(std).all()):
            raise RuntimeError("HbmepCurveSurrogate.predict produced a non-finite mean or std.")
        return mean, std

    def quantiles(self, X: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """Quantiles of the density :meth:`log_density` scores (Gamma; Gaussian for the constant-mean fallback).

        Args:
            X: Intensities, shape [N, 1].
            probs: Probabilities in (0, 1), shape [Q].

        Returns:
            Quantiles in raw response units, shape [Q, N].

        Raises:
            RuntimeError: If called before ``fit``.
        """
        if not self._fitted:
            raise RuntimeError("HbmepCurveSurrogate.quantiles called before fit.")
        p = np.asarray(probs, dtype=np.float64)[:, None]                            # [Q, 1]
        if self._theta is None:
            mean, std = self.predict(X)                                             # [N], [N]
            return stats.norm.ppf(p, loc=mean, scale=std)                           # [Q, N]
        mu, beta = _curve_values(self._params["curve"], self._params["eps"], self._check_x(X), self._theta)   # [N], [N]
        return stats.gamma.ppf(p, a=beta * mu, scale=1.0 / beta)                    # [Q, N]

    def log_density(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Log predictive density of raw responses under the fitted model's **own** likelihood (ELPD scoring).

        A fitted curve is scored with its Gamma likelihood (``hbmep.model.BaseModel.gamma_likelihood``; the same
        density its maximum-likelihood objective maximises), so a response ``<= 0`` has density 0 (``-inf``). The
        constant-mean fallback has no Gamma parameters and is scored with its Gaussian (mean, ``predict``'s std),
        declared. The MLE carries no parameter uncertainty: this is a plug-in density, not a posterior predictive.

        Args:
            X: Intensities, shape [N, 1].
            y: Raw responses, shape [N].

        Returns:
            Log density per response (nats, raw response units), shape [N]; ``-inf`` where the density is 0.

        Raises:
            RuntimeError: If called before ``fit``, or on a NaN / ``+inf`` result.
            ValueError: If X has more than one column or the shapes disagree.
        """
        if not self._fitted:
            raise RuntimeError("HbmepCurveSurrogate.log_density called before fit.")
        x = self._check_x(X)                                                        # [N]
        y = np.asarray(y, dtype=np.float64).reshape(-1)                             # [N]
        if y.size != x.size:
            raise ValueError(f"X has {x.size} rows and y {y.size} values; need the same.")
        if self._theta is None:
            mean, std = self.predict(X)                                             # [N], [N]
            lpd = stats.norm.logpdf(y, loc=mean, scale=std)                         # [N]
        else:
            mu, beta = _curve_values(self._params["curve"], self._params["eps"], x, self._theta)    # [N], [N]
            alpha = beta * mu                                                       # [N] shape
            lpd = np.full(y.shape, -np.inf)                                         # [N] density 0 for y <= 0
            pos = y > 0.0
            lpd[pos] = (alpha[pos] * np.log(beta[pos]) - gammaln(alpha[pos])
                        + (alpha[pos] - 1.0) * np.log(y[pos]) - beta[pos] * y[pos])  # [P] Gamma(shape, rate)
        if np.isnan(lpd).any() or np.isposinf(lpd).any():
            raise RuntimeError("HbmepCurveSurrogate.log_density produced NaN or +inf.")
        return lpd

    @staticmethod
    def _check_x(X: np.ndarray) -> np.ndarray:
        """The single stimulation axis of ``X`` [N, 1] (or [N]), shape [N]."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]                                                          # [N, 1]
        if X.ndim != 2 or X.shape[1] != 1:
            raise ValueError(f"HbmepCurveSurrogate is one-dimensional; X has shape {X.shape}.")
        return X[:, 0]

    def fit_diagnostics(self) -> dict[str, float]:
        """Diagnostics of the last fit, keys :data:`HBMEP_DIAGNOSTIC_KEYS` (same set on every fit)."""
        return dict(self._diag)
