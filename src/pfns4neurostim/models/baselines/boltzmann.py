"""Four-parameter Boltzmann sigmoid: the parametric comparator of the NINDS TMS reconstruction (Hyp D, Step 10).

The curve of Sarkar et al. (Brain Sciences 2022, 12(10):1401) for a motor-evoked-potential input-output curve::

    MEP(x) = offset + (mep_max - offset) / (1 + exp((s50 - x) / k))

It is a **comparator model**, not the ground truth (user, 2026-11-26): it is fitted on the queried pulses only and
scored on the same raw-value ground truth as the GP and PFN surrogates. The paper reports no solver, starting values
or bounds, so every fitting rule below is declared here and reachable through the constructor (config
``configs/model/boltzmann.yaml``), before any result is read.

**Parametrisation.** ``theta = (offset, amp, s50, k)`` with ``amp = mep_max - offset >= 0`` and ``k > 0``, so the curve
is non-decreasing in x (an I/O curve). ``mep_max`` is reported as ``offset + amp``.

**Declared fitting rules.**

* *Loss:* least squares on y (``scipy.optimize.least_squares``, method ``trf``, ``loss='linear'`` by default,
  ``x_scale='jac'``). A robust loss can be chosen; its ``f_scale`` is then ``robust_scale_fraction * ptp(y)``, so the
  fit stays equivariant under an affine map of y.
* *Starting values (data quantiles):* ``offset0 = quantile(y, start_low_quantile)``,
  ``amp0 = quantile(y, start_high_quantile) - offset0`` (at least ``start_amp_min_fraction * ptp(y)``), ``s50_0`` = the
  lowest observed level whose mean response reaches ``offset0 + amp0 / 2`` (the median x if none does),
  ``k0 = start_slope_fraction * ptp(x)``.
* *Bounds (relative to the observed data):* ``offset`` in ``[min y - m_y * ptp(y), max y + m_y * ptp(y)]``,
  ``amp`` in ``[0, (1 + 2 m_y) * ptp(y)]``, ``s50`` in ``[min x - m_x * ptp(x), max x + m_x * ptp(x)]``,
  ``k`` in ``[slope_min_fraction * ptp(x), slope_max_fraction * ptp(x)]``.

  Because every start and bound is a function of the observed data, the fit is **equivariant under an increasing
  affine map of x and of y**: it gives the same curve whether it sees % MSO and mV, or the BO loop's MinMax-scaled X
  and causally z-scored y (``evaluation.bo_loop._fit_scaled``). No scale-specific constant enters.
* *Fallback (never silent):* the constant-mean model ``mean = mean(y)``, ``std = sqrt(var(y) * (1 + 1/n))``
  (the predictive of an i.i.d. Gaussian with unknown mean), floored, is used when ``n < min_points``, when fewer than
  ``min_unique_x`` distinct levels are observed, when ``ptp(y) == 0`` (a flat context), when the solver does not
  report success, or when the parameters or their covariance are non-finite. ``fit_diagnostics()['boltzmann_fallback']``
  is 1.0 then, and ``fallback_reason`` names the trigger. The default ``min_points = 5`` is the 4 parameters + 1, the
  smallest n with a residual degree of freedom.

**Declared predictive std (linearised / delta method).** ``s^2 = RSS / (n - 4)``;
``Cov(theta) = s^2 (J^T J)^+`` with J the residual Jacobian at the solution; at a candidate x with parameter gradient
``g(x)``, ``var(y_x) = s^2 + g(x)^T Cov g(x)``, floored at ``std_floor = max(std_floor_abs,
std_floor_fraction * ptp(y))``. The noise term is homoscedastic (MEP noise grows with the mean; this is a declared
simplification). The parameter term varies with x, so variance-driven designs (``max_variance``, ``eig``, ``imse``) are
not reduced to a constant: it is largest where the curve is uncertain (around s50 and outside the data).

**BED designs.** :meth:`BoltzmannSurrogate.fantasy_engine` returns a :class:`BoltzmannRefitEngine`: a fresh copy is
fitted on the context (plus the fantasy row) and its predictive is Gaussian, so ``max_variance``, ``max_entropy``,
``eig`` and ``imse`` all run on it (``models.fantasy.build_engine`` delegates to a model's own ``fantasy_engine``).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

from ..predictive import GaussianPredictive, SitePredictive

__all__ = ["BoltzmannSurrogate", "BoltzmannRefitEngine", "boltzmann_curve", "boltzmann_gradient",
           "BOLTZMANN_DIAGNOSTIC_KEYS"]

_N_PARAMS: int = 4                       # offset, amp, s50, k
_LOSSES: frozenset[str] = frozenset({"linear", "soft_l1", "huber", "cauchy", "arctan"})

#: The keys :meth:`BoltzmannSurrogate.fit_diagnostics` reports after every fit (the same set on the fitted and the
#: fallback path, as ``evaluation.bo_loop._record_fit`` requires). Undefined parameters of a fallback are NaN.
BOLTZMANN_DIAGNOSTIC_KEYS: tuple[str, ...] = (
    "boltzmann_fallback", "boltzmann_offset", "boltzmann_mep_max", "boltzmann_s50", "boltzmann_k",
    "boltzmann_resid_sd", "boltzmann_n_points", "boltzmann_nfev", "boltzmann_at_bound",
)


def boltzmann_curve(x: np.ndarray, offset: float, amp: float, s50: float, k: float) -> np.ndarray:
    """Evaluate ``offset + amp / (1 + exp((s50 - x) / k))``.

    Implements the 4-parameter Boltzmann sigmoid of Sarkar et al. (2022) with ``amp = mep_max - offset``.

    Args:
        x: Stimulation intensities, shape [N].
        offset: Lower asymptote.
        amp: ``mep_max - offset`` (>= 0).
        s50: Intensity at half amplitude.
        k: Slope parameter (> 0).

    Returns:
        Curve values, shape [N].
    """
    return offset + amp * expit((np.asarray(x, dtype=np.float64) - s50) / k)   # [N]


def boltzmann_gradient(x: np.ndarray, offset: float, amp: float, s50: float, k: float) -> np.ndarray:
    """Gradient of the curve with respect to ``(offset, amp, s50, k)`` at each x.

    Args:
        x: Intensities, shape [N].
        offset: Lower asymptote (the gradient does not depend on it).
        amp: Amplitude.
        s50: Half-amplitude intensity.
        k: Slope parameter.

    Returns:
        Gradient, shape [N, 4].
    """
    z = (np.asarray(x, dtype=np.float64) - s50) / k                    # [N]
    sig = expit(z)                                                     # [N]
    dsig = sig * (1.0 - sig)                                           # [N]
    return np.stack([np.ones_like(sig), sig, -amp * dsig / k, -amp * dsig * z / k], axis=1)   # [N, 4]


class BoltzmannSurrogate:
    """Least-squares Boltzmann sigmoid on one stimulation axis, with a delta-method predictive std.

    Satisfies the ``fit`` / ``predict`` surface :class:`~pfns4neurostim.models.protocol.SurrogateAdapter` wraps; the
    adapter supplies ``predict_marginals`` and ``supports_joint`` (False: family ``baseline``). Every rule is in the
    module docstring.

    Args:
        loss: ``scipy.optimize.least_squares`` loss (``linear`` = ordinary least squares).
        robust_scale_fraction: ``f_scale`` of a robust loss as a fraction of ``ptp(y)`` (unused for ``linear``).
        min_points: Fewest observations for a sigmoid fit (below: fallback).
        min_unique_x: Fewest distinct observed levels for a sigmoid fit (below: fallback).
        start_low_quantile: Quantile of y giving the starting offset.
        start_high_quantile: Quantile of y giving the starting ``offset + amp``.
        start_amp_min_fraction: Smallest starting amplitude, as a fraction of ``ptp(y)``.
        start_slope_fraction: Starting k as a fraction of ``ptp(x)``.
        y_margin_fraction: ``m_y`` of the offset / amplitude bounds.
        x_margin_fraction: ``m_x`` of the s50 bounds.
        slope_min_fraction: Lower k bound as a fraction of ``ptp(x)``.
        slope_max_fraction: Upper k bound as a fraction of ``ptp(x)``.
        std_floor_abs: Absolute floor of the predictive std.
        std_floor_fraction: Floor of the predictive std as a fraction of ``ptp(y)``.
        max_nfev: Largest number of function evaluations of the solver.
        bound_rtol: Relative distance (of the bound interval) under which a parameter is reported at its bound.

    Raises:
        ValueError: On an unknown loss or inconsistent rule values.
    """

    def __init__(
        self,
        loss: str = "linear",
        robust_scale_fraction: float = 0.1,
        min_points: int = 5,
        min_unique_x: int = 4,
        start_low_quantile: float = 0.1,
        start_high_quantile: float = 0.9,
        start_amp_min_fraction: float = 0.1,
        start_slope_fraction: float = 0.1,
        y_margin_fraction: float = 0.5,
        x_margin_fraction: float = 0.5,
        slope_min_fraction: float = 0.005,
        slope_max_fraction: float = 2.0,
        std_floor_abs: float = 1.0e-9,
        std_floor_fraction: float = 1.0e-3,
        max_nfev: int = 2000,
        bound_rtol: float = 1.0e-3,
    ) -> None:
        if loss not in _LOSSES:
            raise ValueError(f"loss must be one of {sorted(_LOSSES)}, got {loss!r}.")
        if min_points < _N_PARAMS + 1:
            raise ValueError(f"min_points must be >= {_N_PARAMS + 1} (a residual degree of freedom), got {min_points}.")
        if min_unique_x < 2:
            raise ValueError(f"min_unique_x must be >= 2, got {min_unique_x}.")
        if not 0.0 <= start_low_quantile < start_high_quantile <= 1.0:
            raise ValueError(f"need 0 <= start_low_quantile < start_high_quantile <= 1, got "
                             f"{start_low_quantile}, {start_high_quantile}.")
        if not 0.0 < slope_min_fraction < start_slope_fraction < slope_max_fraction:
            raise ValueError("need 0 < slope_min_fraction < start_slope_fraction < slope_max_fraction.")
        if min(y_margin_fraction, x_margin_fraction, robust_scale_fraction, start_amp_min_fraction) <= 0.0:
            raise ValueError("margins, robust_scale_fraction and start_amp_min_fraction must be > 0.")
        if std_floor_abs <= 0.0 or std_floor_fraction < 0.0:
            raise ValueError("std_floor_abs must be > 0 and std_floor_fraction >= 0.")
        self._params: dict[str, Any] = dict(
            loss=loss, robust_scale_fraction=robust_scale_fraction, min_points=min_points, min_unique_x=min_unique_x,
            start_low_quantile=start_low_quantile, start_high_quantile=start_high_quantile,
            start_amp_min_fraction=start_amp_min_fraction, start_slope_fraction=start_slope_fraction,
            y_margin_fraction=y_margin_fraction, x_margin_fraction=x_margin_fraction,
            slope_min_fraction=slope_min_fraction, slope_max_fraction=slope_max_fraction,
            std_floor_abs=std_floor_abs, std_floor_fraction=std_floor_fraction, max_nfev=max_nfev,
            bound_rtol=bound_rtol,
        )
        self._theta: np.ndarray | None = None          # [4] (offset, amp, s50, k) or None on fallback
        self._cov: np.ndarray | None = None            # [4, 4]
        self._s2: float = 0.0                          # residual variance (fitted) or var(y)(1 + 1/n) (fallback)
        self._mean_const: float = 0.0
        self._floor: float = std_floor_abs
        self._diag: dict[str, float] = {}
        self.fallback_reason: str | None = None
        self._fitted = False

    # --- fitting --------------------------------------------------------------
    @property
    def params(self) -> dict[str, Any]:
        """Constructor arguments (to build an identically configured copy)."""
        return dict(self._params)

    def _set_fallback(self, x: np.ndarray, y: np.ndarray, reason: str, nfev: int) -> None:
        """Constant-mean fallback (module docstring), flagged in the diagnostics."""
        n = y.size
        var = float(np.var(y, ddof=1)) if n > 1 else 0.0
        self._theta, self._cov = None, None
        self._mean_const = float(np.mean(y))
        self._s2 = var * (1.0 + 1.0 / n)
        self.fallback_reason = reason
        self._diag = {
            "boltzmann_fallback": 1.0, "boltzmann_offset": float("nan"), "boltzmann_mep_max": float("nan"),
            "boltzmann_s50": float("nan"), "boltzmann_k": float("nan"),
            "boltzmann_resid_sd": float(np.sqrt(var)), "boltzmann_n_points": float(n),
            "boltzmann_nfev": float(nfev), "boltzmann_at_bound": 0.0,
        }

    def _starts_and_bounds(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Data-relative starting values and bounds (module docstring), each shape [4]."""
        p = self._params
        xr, yr = float(np.ptp(x)), float(np.ptp(y))                               # both > 0 here
        my, mx = float(p["y_margin_fraction"]), float(p["x_margin_fraction"])
        lo = np.array([y.min() - my * yr, 0.0, x.min() - mx * xr, p["slope_min_fraction"] * xr])     # [4]
        hi = np.array([y.max() + my * yr, (1.0 + 2.0 * my) * yr, x.max() + mx * xr, p["slope_max_fraction"] * xr])
        off0 = float(np.quantile(y, p["start_low_quantile"]))
        amp0 = max(float(np.quantile(y, p["start_high_quantile"])) - off0, p["start_amp_min_fraction"] * yr)
        levels = np.unique(x)                                                      # [L] ascending
        level_means = np.array([y[x == v].mean() for v in levels])                 # [L]
        reached = np.flatnonzero(level_means >= off0 + 0.5 * amp0)
        s50_0 = float(levels[reached[0]]) if reached.size else float(np.median(x))
        k0 = p["start_slope_fraction"] * xr
        x0 = np.clip(np.array([off0, amp0, s50_0, k0]), lo, hi)                   # [4]
        return x0, lo, hi

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the sigmoid by least squares, or the declared fallback.

        Args:
            X: Observed intensities, shape [n, 1] (one stimulation axis).
            y: Observed responses, shape [n].

        Raises:
            ValueError: If X has more than one column or the shapes disagree.
            RuntimeError: On a non-finite input.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]                                                         # [n, 1]
        if X.ndim != 2 or X.shape[1] != 1:
            raise ValueError(f"BoltzmannSurrogate is one-dimensional; X has shape {X.shape}.")
        y = np.asarray(y, dtype=np.float64).reshape(-1)                            # [n]
        if X.shape[0] != y.size or y.size == 0:
            raise ValueError(f"X has {X.shape[0]} rows and y {y.size} values; need the same, at least one.")
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise RuntimeError("BoltzmannSurrogate.fit received a non-finite X or y.")
        x = X[:, 0]                                                                # [n]
        p = self._params
        self._fitted = True
        self._floor = max(float(p["std_floor_abs"]), float(p["std_floor_fraction"]) * float(np.ptp(y)))
        n = y.size
        if n < p["min_points"]:
            self._set_fallback(x, y, f"n = {n} < min_points = {p['min_points']}", 0)
            return
        if np.unique(x).size < p["min_unique_x"]:
            self._set_fallback(x, y, f"{np.unique(x).size} distinct levels < min_unique_x = {p['min_unique_x']}", 0)
            return
        if float(np.ptp(y)) == 0.0:
            self._set_fallback(x, y, "flat context (ptp(y) = 0)", 0)
            return
        x0, lo, hi = self._starts_and_bounds(x, y)
        kwargs: dict[str, Any] = {}
        if p["loss"] != "linear":
            kwargs["f_scale"] = float(p["robust_scale_fraction"]) * float(np.ptp(y))
        res = least_squares(
            lambda th: boltzmann_curve(x, *th) - y,                                # [n] residuals
            x0, jac=lambda th: boltzmann_gradient(x, *th), bounds=(lo, hi), method="trf", loss=p["loss"],
            x_scale="jac", max_nfev=int(p["max_nfev"]), **kwargs,
        )
        theta = np.asarray(res.x, dtype=np.float64)                                # [4]
        if res.status <= 0 or not np.isfinite(theta).all():
            self._set_fallback(x, y, f"solver failed (status {res.status}: {res.message})", int(res.nfev))
            return
        resid = boltzmann_curve(x, *theta) - y                                     # [n]
        s2 = float(resid @ resid) / (n - _N_PARAMS)
        J = boltzmann_gradient(x, *theta)                                          # [n, 4]
        cov = s2 * np.linalg.pinv(J.T @ J)                                         # [4, 4]
        if not (np.isfinite(cov).all() and np.isfinite(s2)):
            self._set_fallback(x, y, "non-finite parameter covariance", int(res.nfev))
            return
        width = hi - lo                                                            # [4]
        at_bound = bool(np.any((theta - lo <= p["bound_rtol"] * width) | (hi - theta <= p["bound_rtol"] * width)))
        self._theta, self._cov, self._s2 = theta, cov, s2
        self.fallback_reason = None
        self._diag = {
            "boltzmann_fallback": 0.0, "boltzmann_offset": float(theta[0]),
            "boltzmann_mep_max": float(theta[0] + theta[1]), "boltzmann_s50": float(theta[2]),
            "boltzmann_k": float(theta[3]), "boltzmann_resid_sd": float(np.sqrt(s2)),
            "boltzmann_n_points": float(n), "boltzmann_nfev": float(res.nfev), "boltzmann_at_bound": float(at_bound),
        }

    # --- prediction -----------------------------------------------------------
    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and std (delta method, or the fallback's constant model).

        Args:
            X: Candidate intensities, shape [N, 1].

        Returns:
            ``(mean, std)``, each shape [N]; std >= the declared floor.

        Raises:
            RuntimeError: If called before ``fit`` or on a non-finite result.
            ValueError: If X has more than one column.
        """
        if not self._fitted:
            raise RuntimeError("BoltzmannSurrogate.predict called before fit.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]                                                         # [N, 1]
        if X.ndim != 2 or X.shape[1] != 1:
            raise ValueError(f"BoltzmannSurrogate is one-dimensional; X has shape {X.shape}.")
        x = X[:, 0]                                                                # [N]
        if self._theta is None:
            mean = np.full(x.shape, self._mean_const)                              # [N]
            var = np.full(x.shape, self._s2)                                       # [N]
        else:
            mean = boltzmann_curve(x, *self._theta)                                # [N]
            g = boltzmann_gradient(x, *self._theta)                                # [N, 4]
            var = self._s2 + np.einsum("ni,ij,nj->n", g, self._cov, g)             # [N]
        std = np.maximum(np.sqrt(np.maximum(var, 0.0)), self._floor)               # [N]
        if not (np.isfinite(mean).all() and np.isfinite(std).all()):
            raise RuntimeError("BoltzmannSurrogate.predict produced a non-finite mean or std.")
        return mean, std

    def fit_diagnostics(self) -> dict[str, float]:
        """Diagnostics of the last fit, keys :data:`BOLTZMANN_DIAGNOSTIC_KEYS` (same set on every fit)."""
        return dict(self._diag)

    def fantasy_engine(self) -> "BoltzmannRefitEngine":
        """A new, unfitted fantasy engine refitting identically configured copies (never this instance)."""
        params = self.params
        return BoltzmannRefitEngine(lambda: BoltzmannSurrogate(**params))


class BoltzmannRefitEngine:
    """Fantasies by refitting a fresh Boltzmann on D + (x, y_k); Gaussian predictive (``models.fantasy`` protocol).

    Args:
        make: Returns a fresh, unfitted :class:`BoltzmannSurrogate` configured like the loop's.
        name: Engine name.
    """

    def __init__(self, make: Callable[[], BoltzmannSurrogate], name: str = "boltzmann_refit") -> None:
        self.make = make
        self.name = name
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Store the context D, shapes [t, D] and [t] (no model is fitted here)."""
        self._X = np.asarray(X, dtype=np.float64)                                  # [t, 1]
        self._y = np.asarray(y, dtype=np.float64)                                  # [t]

    def _gaussian(self, X: np.ndarray, y: np.ndarray, Q: np.ndarray) -> GaussianPredictive:
        """Gaussian predictive at ``Q`` of a fresh Boltzmann fitted on ``(X, y)``."""
        model = self.make()
        model.fit(X, y)
        mean, std = model.predict(np.asarray(Q, dtype=np.float64))                 # [M], [M]
        return GaussianPredictive(mean, std ** 2)

    def predictive(self, Q: np.ndarray) -> SitePredictive:
        """Predictive at ``Q`` [M, 1] from a fresh fit on D."""
        if self._X is None or self._y is None:
            raise RuntimeError("BoltzmannRefitEngine.predictive called before fit.")
        return self._gaussian(self._X, self._y, Q)

    def fantasize(self, x: np.ndarray, ys: np.ndarray, Q: np.ndarray) -> list[SitePredictive]:
        """Predictive at ``Q`` after adding ``(x, ys[k])`` to the context, one per k."""
        if self._X is None or self._y is None:
            raise RuntimeError("BoltzmannRefitEngine.fantasize called before fit.")
        X = np.vstack([self._X, np.asarray(x, dtype=np.float64).reshape(1, -1)])  # [t + 1, 1]
        return [self._gaussian(X, np.append(self._y, float(yk)), Q) for yk in np.atleast_1d(ys)]
