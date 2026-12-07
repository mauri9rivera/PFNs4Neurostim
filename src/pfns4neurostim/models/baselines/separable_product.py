"""Separable product baseline: additive in log y, one smooth curve per axis (Hyp D reconstruction, E4 / E2 bar).

``log y(x) = mu + sum_a f_a(x_a)``, i.e. ``y`` is a product of one-dimensional curves. It is the bar a surrogate must
clear before a PFN-over-GP gap is read (BED memo §2.1: 68-88 % of the in-house log variance is separable).

**Representation (declared, coordinate-free).** Each axis curve ``f_a`` is piecewise linear on ``n_nodes`` equally spaced
nodes of the unit interval (the task's MinMax space, :func:`~pfns4neurostim.evaluation.reconstruction.unit_sites`), so
the model never needs to know which levels exist: a level that has not been observed is filled by the penalties, and the
fit is the same whichever sites are later predicted (batch-invariant). With ``n_nodes`` equal to the number of levels
and levels on the nodes this is the 1 + sum(n_a - 1) parameter level model (19 for 7 x 7 x 7); the default 21 nodes
resolves unevenly spaced levels (the in-house grids are not equally spaced) at a cost of more nodes than data, which the
penalties absorb.

**Penalised least squares.** ``theta = argmin ||z - B theta||^2 + curvature * sum_a int f_a''^2 + slope * sum_a int
f_a'^2 + ridge ||theta||^2`` (intercept unpenalised except for ``ridge``), z = log of the floored responses. The
curvature term leaves straight lines free, so an unobserved stretch is bridged by a cubic-spline-like interpolation and
**extrapolated linearly in log y** (this can grow fast after ``exp``; it is the behaviour of the model, not a bug). The
small slope term makes an axis with a single observed level flat (no information about its slope) and shrinks a slope
the data do determine only negligibly. ``ridge`` fixes the constant shared by the intercept and the curves.

**y handling.** The model fits **raw responses** (``raw_y``; the online y scaler is ignored, as for the hbMEP
comparators): the online min-max scaler maps the smallest observation to exactly 0, which has no logarithm, and the
model is exactly equivariant to a positive rescaling of y (the floor below is relative), so nothing is lost. A response
below ``floor_fraction * max(y)`` is replaced by that floor before the log; ``max(y) <= 0`` raises.

**Back-transform.** ``back_transform: lognormal_mean`` (default) predicts ``exp(m + s^2 / 2)`` with ``s^2`` the residual
variance of the log fit (``RSS / (n - edf)``, floored at ``sigma_floor^2``; ``edf`` = trace of the smoother), the
arithmetic mean of the responses, which is what the half-B site means estimate; ``median`` predicts ``exp(m)``. The
predictive SD is the log-normal SD ``mean * sqrt(exp(s^2) - 1)``: residual noise only, parameter uncertainty is ignored
(descriptive; no E4 endpoint uses it).
"""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["BACK_TRANSFORMS", "SeparableProductSurrogate"]

#: Valid ``back_transform`` values.
BACK_TRANSFORMS: tuple[str, ...] = ("lognormal_mean", "median")


class SeparableProductSurrogate:
    """Additive-in-log-y baseline with one penalised piecewise-linear curve per axis.

    ``fit`` / ``predict`` follow the legacy-surrogate interface the registry's adapter wraps (family ``baseline``).

    Args:
        n_nodes: Equally spaced nodes per axis on [0, 1] (>= 3).
        curvature_penalty: Weight of the integrated squared second derivative of each curve (>= 0).
        slope_penalty: Weight of the integrated squared first derivative (> 0 makes a single observed level flat).
        ridge: Weight of ``||theta||^2`` (> 0; fixes the shared constant).
        floor_fraction: Responses are floored at this fraction of the largest observed response before the log (> 0).
        sigma_floor: Floor of the log-scale residual SD (> 0).
        back_transform: One of :data:`BACK_TRANSFORMS`.
    """

    raw_y: bool = True            # fits raw responses; the reconstruction path skips the online y scaler

    def __init__(
        self,
        n_nodes: int = 21,
        curvature_penalty: float = 1.0e-2,
        slope_penalty: float = 1.0e-4,
        ridge: float = 1.0e-8,
        floor_fraction: float = 1.0e-3,
        sigma_floor: float = 0.05,
        back_transform: str = "lognormal_mean",
    ) -> None:
        if int(n_nodes) < 3:
            raise ValueError(f"n_nodes must be >= 3, got {n_nodes!r}.")
        if float(curvature_penalty) < 0 or float(slope_penalty) < 0:
            raise ValueError("curvature_penalty and slope_penalty must be >= 0.")
        if float(ridge) <= 0 or float(floor_fraction) <= 0 or float(sigma_floor) <= 0:
            raise ValueError("ridge, floor_fraction and sigma_floor must be > 0.")
        if back_transform not in BACK_TRANSFORMS:
            raise ValueError(f"back_transform must be one of {BACK_TRANSFORMS}, got {back_transform!r}.")
        self.n_nodes = int(n_nodes)
        self.curvature_penalty = float(curvature_penalty)
        self.slope_penalty = float(slope_penalty)
        self.ridge = float(ridge)
        self.floor_fraction = float(floor_fraction)
        self.sigma_floor = float(sigma_floor)
        self.back_transform = back_transform
        self._theta: np.ndarray | None = None        # [1 + A * M]
        self._sigma: float = float("nan")
        self._edf: float = float("nan")
        self._n_axes: int = 0

    # ------------------------------------------------------------------
    @property
    def params(self) -> dict[str, Any]:
        """Constructor parameters (for tests and logs)."""
        return {"n_nodes": self.n_nodes, "curvature_penalty": self.curvature_penalty,
                "slope_penalty": self.slope_penalty, "ridge": self.ridge, "floor_fraction": self.floor_fraction,
                "sigma_floor": self.sigma_floor, "back_transform": self.back_transform}

    def _design(self, X: np.ndarray) -> np.ndarray:
        """Hat-basis design matrix [N, 1 + A * M]: intercept, then each axis's two interpolation weights."""
        X = np.asarray(X, dtype=np.float64)                                  # [N, A]
        if X.ndim != 2 or X.shape[1] != self._n_axes:
            raise ValueError(f"expected X of shape [N, {self._n_axes}], got {X.shape}.")
        if not np.isfinite(X).all():
            raise ValueError("non-finite coordinates.")
        m = self.n_nodes
        pos = np.clip(X, 0.0, 1.0) * (m - 1)                                 # [N, A] node coordinates
        lo = np.minimum(np.floor(pos).astype(int), m - 2)                    # [N, A]
        frac = pos - lo                                                      # [N, A]
        B = np.zeros((X.shape[0], 1 + self._n_axes * m))                     # [N, 1 + A M]
        B[:, 0] = 1.0
        rows = np.arange(X.shape[0])
        for a in range(self._n_axes):
            B[rows, 1 + a * m + lo[:, a]] = 1.0 - frac[:, a]
            B[rows, 1 + a * m + lo[:, a] + 1] = frac[:, a]
        return B

    def _penalty(self) -> np.ndarray:
        """Penalty matrix [1 + A M, 1 + A M]: curvature and slope energy of every curve, plus the ridge."""
        m = self.n_nodes
        h = 1.0 / (m - 1)
        d1 = (np.eye(m, k=1)[:-1] - np.eye(m)[:-1]) / h                      # [M-1, M] first differences / h
        d2 = (np.eye(m)[:-2] - 2.0 * np.eye(m, k=1)[:-2] + np.eye(m, k=2)[:-2]) / h ** 2   # [M-2, M]
        # Integrated squares of a piecewise-linear curve: sum of squared (scaled) differences times the node spacing.
        block = h * (self.slope_penalty * d1.T @ d1) + h * self.curvature_penalty * d2.T @ d2   # [M, M]
        size = 1 + self._n_axes * m
        P = self.ridge * np.eye(size)
        for a in range(self._n_axes):
            P[1 + a * m:1 + (a + 1) * m, 1 + a * m:1 + (a + 1) * m] += block
        return P

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the penalised additive log model.

        Args:
            X: Coordinates in the unit hypercube, shape [n, A].
            y: Raw responses, shape [n].

        Raises:
            ValueError: On a shape mismatch, no observation, non-finite values or a non-positive maximum response.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)                      # [n]
        if X.ndim != 2 or X.shape[0] != y.size or y.size == 0:
            raise ValueError(f"need X [n, A] and y [n] with n >= 1, got {X.shape} and {y.shape}.")
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError("non-finite observations.")
        if float(y.max()) <= 0.0:
            raise ValueError("separable_product needs a positive maximum response (log model).")
        self._n_axes = X.shape[1]
        z = np.log(np.maximum(y, self.floor_fraction * float(y.max())))      # [n]
        B = self._design(X)                                                  # [n, 1 + A M]
        gram = B.T @ B                                                       # [1 + A M, 1 + A M]
        A = gram + self._penalty()
        self._theta = np.linalg.solve(A, B.T @ z)                            # [1 + A M]
        edf = float(np.trace(np.linalg.solve(A, gram)))
        resid = z - B @ self._theta                                          # [n]
        dof = max(y.size - edf, 1.0)
        self._edf = edf
        self._sigma = float(max(np.sqrt(float(resid @ resid) / dof), self.sigma_floor))
        if not np.isfinite(self._theta).all():
            raise RuntimeError("separable_product: non-finite coefficients.")

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and SD in raw response units.

        Args:
            X: Coordinates in the unit hypercube, shape [N, A] (values outside [0, 1] are clipped).

        Returns:
            ``(mean, std)``, each shape [N].

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self._theta is None:
            raise RuntimeError("SeparableProductSurrogate.predict called before fit.")
        m_log = self._design(X) @ self._theta                                # [N]
        s2 = self._sigma ** 2
        shift = 0.5 * s2 if self.back_transform == "lognormal_mean" else 0.0
        mean = np.exp(m_log + shift)                                         # [N]
        std = mean * np.sqrt(np.expm1(s2))                                   # [N]
        if not (np.isfinite(mean).all() and np.isfinite(std).all()):
            raise RuntimeError("separable_product: non-finite prediction (log-linear extrapolation overflowed).")
        return mean, std

    def fit_diagnostics(self) -> dict[str, float]:
        """Residual SD in log units and the effective degrees of freedom of the last fit."""
        return {"separable_sigma_log": self._sigma, "separable_edf": self._edf}
