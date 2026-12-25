"""The forecasters of the drift track (Hyp E, task-plan Step 3), on the stimulation index (log 2026-11-28).

Implements the contract of :mod:`pfns4neurostim.models.forecast` (``DriftForecaster`` / ``ForecastPredictive`` /
``DRIFT_MODEL_KEYS``); the experiment (Step 4) builds a forecaster with :func:`build_drift_model` and reads its
identity with :func:`drift_model_version`.

Predictives
-----------
:class:`GaussianPredictive` (GPs, persistence) and :class:`BarPredictive` (TabPFN). The bar predictive's CDF is **tail
convention A** (log 2026-11-25): uniform mass inside the interior buckets and **half-normal outer buckets**, the density
TabPFN is trained with and the one ``criterion.mean`` / ``criterion.variance`` integrate. With borders ``b_0 < ... < b_B``
(buckets ``0 .. B - 1``), outer masses ``p_0`` and ``p_{B-1}`` and ``HN(s)`` the half-normal of scale ``s``::

    y <= b_1       F(y) = p_0 * (1 - HN(s_L).cdf(b_1 - y))                 left tail hangs off the INNER edge b_1
    b_1 <= y <= b_{B-1}   F(y) = (mass below bucket k) + p_k (y - b_k) / (b_{k+1} - b_k)   uniform inside bucket k
    y >= b_{B-1}   F(y) = 1 - p_{B-1} * (1 - HN(s_R).cdf(y - b_{B-1}))     right tail hangs off the inner edge b_{B-1}

with ``s_L`` / ``s_R`` from ``halfnormal_with_p_weight_before(bucket_width_0)`` / ``(bucket_width_{B-1})``, i.e. half of
an outer bucket's mass lies within one bucket width of its inner edge. ``bar_cdf`` / ``criterion.cdf`` are **not** this:
the installed ``BarDistribution.cdf`` is linear inside the two outer buckets and clamps to 0 / 1 at the outermost borders
(convention B), so ``F(b_0) = 0`` instead of ``p_0 / 2``.

Forecasters
-----------
================  =========================================================================================
``tabpfn_v2_5_t``   TabPFN-2.5 on ``[X, t]``, t forced numeric
``tabpfn_v2_5``     TabPFN-2.5 on ``X`` only
``tabpfn_recency``  ``tabpfn_v2_5`` fitted on the context rows with ``t > t.max() - window`` only
``gp_static``       neural_drift package GP, ``Scale(M52-ARD(x))``, t ignored
``gp_drift``        ``Scale(M52-ARD(x)) + Scale(M52-ARD'(x) * Matern52(t))``
``gp_forget``       ``Scale(M52-ARD(x) * Matern12(t))``
``persistence``     mean of each electrode's last ``n_hits`` hits, shrunk to the mean of the last ``window``
``gp_periodic_fixed``    ``Scale(M52-ARD(x) * Matern12(t) * Periodic(t))``, period fixed to ``period_stimulations`` (960)
``gp_periodic_learned``  the same kernel, period learned by type-II ML from gpytorch's default initialisation
================  =========================================================================================

The two periodic rows (2026-12-17) serve the multi-session synthetic benchmark
(``experiments/drift_forecast_sessions.py``), where t is the cumulative stimulation index ``tau = s * J + j`` (no clock,
2026-12-18); ``period_stimulations`` is read in units of t, and its default 960 is one session.

TabPFN rows see raw y (TabPFN standardises internally). GP rows are the neural_drift package's GP (reverted 2026-11-25
from the converged multi-start L-BFGS engine, user decision): Adam from gpytorch defaults, 100 steps at lr 0.08, one start,
no priors, the context subsampled to 1,500 points, y standardised on the context and the predictive mapped back to the
raw-EMG scale before any score (``models/gp/drift_gp.py``).
"""
from __future__ import annotations

import importlib.metadata
import math
from typing import Any, Mapping

import numpy as np
from scipy import special, stats

from .forecast import DRIFT_MODEL_KEYS, DriftForecaster, ForecastPredictive, PredictiveKind

__all__ = [
    "GaussianPredictive", "BarPredictive", "TabPFNForecaster", "GPForecaster", "PersistenceForecaster",
    "build_drift_model", "drift_model_version", "DRIFT_PARAM_DEFAULTS", "TABPFN_INFERENCE_CONFIG",
    "ELECTRODE_KEY_DECIMALS",
]

#: ``inference_config`` handed to ``TabPFNRegressor`` so that the time column is always read as a numeric feature. By
#: default tabpfn 6.3.2 marks a column categorical when it has fewer than 4 distinct values and more than 100 rows, which
#: hit the sweep index at the first origins (log 2026-11-25); the stimulation index has one value per row, so the
#: override is now only a guard.
TABPFN_INFERENCE_CONFIG: dict[str, Any] = {"MIN_UNIQUE_FOR_NUMERICAL_FEATURES": 1}

#: Decimals the electrode positions are rounded to when they are used as identities (persistence). Positions are
#: MinMax-scaled grid coordinates, deterministic floats; this only absorbs the last bits of round-off.
ELECTRODE_KEY_DECIMALS: int = 9

#: Every parameter of every model, with its default. A key outside a model's entry raises (``_resolve_params``).
DRIFT_PARAM_DEFAULTS: dict[str, dict[str, Any]] = {
    "tabpfn_v2_5_t": {"n_estimators": 8},
    "tabpfn_v2_5": {"n_estimators": 8},
    "tabpfn_recency": {"n_estimators": 8, "window": 320},        # 320 stimulations = 5 rat3 sweeps (log 2026-11-28)
    # the neural_drift package's GP settings (stage_models.py: iters 100, lr 0.08, max_n 1500), reverted 2026-11-25
    "gp_static": {"adam_steps": 100, "lr": 0.08, "max_context": 1500},
    "gp_drift": {"adam_steps": 100, "lr": 0.08, "max_context": 1500},
    "gp_forget": {"adam_steps": 100, "lr": 0.08, "max_context": 1500},
    "persistence": {"n_hits": 3, "window": 320, "shrinkage": 1.0, "residual_horizon": 64},
    # synthetic drift v2 (2026-12-17): the forgetting kernel times a periodic one; the fixed row's period is one session
    # of 960 stimulations (2026-12-18: no clock, the session is the only period left); context cap 2,500 points, the
    # synthetic v2 cap (user, 2026-12-17), the only benchmark these rows run in
    "gp_periodic_fixed": {"adam_steps": 100, "lr": 0.08, "max_context": 2500, "period_stimulations": 960},
    "gp_periodic_learned": {"adam_steps": 100, "lr": 0.08, "max_context": 2500},
}


# ---------------------------------------------------------------------------------------------------------------------
# Predictives
# ---------------------------------------------------------------------------------------------------------------------

def _check_levels(u: np.ndarray) -> np.ndarray:
    """Validate probability levels: finite, strictly inside (0, 1), returned as float64 [L]."""
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    if u.size == 0 or not ((u > 0.0) & (u < 1.0)).all():
        raise ValueError(f"ppf levels must be non-empty and lie strictly in (0, 1), got {u}.")
    return u


def _broadcast_grid(ys: np.ndarray, m: int) -> np.ndarray:
    """Evaluation grid of shape [G] or [M, G] as float64 [M, G]."""
    ys = np.asarray(ys, dtype=np.float64)
    if ys.ndim == 1:
        out = np.broadcast_to(ys[None, :], (m, ys.shape[0]))
    elif ys.ndim == 2 and ys.shape[0] == m:
        out = ys
    else:
        raise ValueError(f"cdf grid must have shape [G] or [{m}, G], got {ys.shape}.")
    if not np.isfinite(out).all():
        raise ValueError("cdf grid holds non-finite values.")
    return out


class GaussianPredictive:
    """Independent Gaussians at M query points (observation noise included), raw-EMG scale.

    Args:
        mean: Means, shape [M].
        sd: Standard deviations, shape [M]; strictly positive.

    Raises:
        ValueError: On shape mismatch, non-finite values or a non-positive SD (a zero-width predictive has no CDF).
    """

    kind: PredictiveKind = "gaussian"

    def __init__(self, mean: np.ndarray, sd: np.ndarray) -> None:
        mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        sd = np.asarray(sd, dtype=np.float64).reshape(-1)
        if mean.shape != sd.shape:
            raise ValueError(f"mean {mean.shape} and sd {sd.shape} must have the same shape.")
        if not (np.isfinite(mean).all() and np.isfinite(sd).all()):
            raise ValueError("GaussianPredictive: non-finite mean or sd.")
        if not (sd > 0.0).all():
            raise ValueError(f"GaussianPredictive: sd must be > 0 everywhere, min is {sd.min():.3e}.")
        self._mean, self._sd = mean, sd

    @property
    def mean(self) -> np.ndarray:
        """Predictive mean, shape [M]."""
        return self._mean

    @property
    def sd(self) -> np.ndarray:
        """Predictive standard deviation, shape [M]."""
        return self._sd

    def cdf(self, ys: np.ndarray) -> np.ndarray:
        """``P(Y_m <= ys)``, float64 [M, G] (``ys``: [G] shared or [M, G])."""
        grid = _broadcast_grid(ys, len(self._mean))                                   # [M, G]
        return stats.norm.cdf((grid - self._mean[:, None]) / self._sd[:, None])       # [M, G]

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Quantiles at levels ``u``, float64 [M, L]."""
        z = stats.norm.ppf(_check_levels(u))                                          # [L]
        return self._mean[:, None] + self._sd[:, None] * z[None, :]                   # [M, L]

    def in_outer_bucket(self, y: np.ndarray) -> np.ndarray:
        """All ``False``: a Gaussian has no outer bucket. Shape [M]."""
        y = np.asarray(y).reshape(-1)
        if y.shape != self._mean.shape:
            raise ValueError(f"y must have shape {self._mean.shape}, got {y.shape}.")
        return np.zeros(y.shape, dtype=bool)


class BarPredictive:
    """TabPFN's bar-distribution predictive under tail convention A (see the module docstring), float64 throughout.

    Args:
        criterion: The ``FullSupportBarDistribution`` of the prediction; its borders are in raw-y units and shared by the
            M query points.
        logits: Bar logits, shape [M, B] (a torch tensor).

    Raises:
        ValueError: On inconsistent shapes or fewer than 3 buckets.
        RuntimeError: If the criterion's moments or the probabilities are not finite.
    """

    kind: PredictiveKind = "bars"

    def __init__(self, criterion: Any, logits: Any) -> None:
        import torch  # noqa: PLC0415 - heavy import, load on demand

        from .pfn.tabpfn import _bar_distribution_moments  # noqa: PLC0415 - imports tabpfn, load on demand

        with torch.no_grad():
            probs = torch.softmax(logits.detach().to(torch.float64), dim=-1).cpu().numpy()   # [M, B]
            borders = criterion.borders.detach().to(torch.float64).cpu().numpy()             # [B + 1]
        if probs.ndim != 2 or probs.shape[1] != borders.shape[0] - 1:
            raise ValueError(f"logits {tuple(logits.shape)} do not match {borders.shape[0] - 1} buckets.")
        if probs.shape[1] < 3:
            raise ValueError("a bar predictive needs at least 3 buckets (two outer, one interior).")
        if not (np.isfinite(probs).all() and np.isfinite(borders).all()):
            raise RuntimeError("BarPredictive: non-finite probabilities or borders.")
        if (np.diff(borders) < 0).any():
            raise ValueError("BarPredictive: borders are not sorted.")
        mean, sd = _bar_distribution_moments(criterion, logits.detach())                    # [M], [M] (criterion's own)
        self._mean, self._sd = mean.astype(np.float64), sd.astype(np.float64)
        self._probs = probs                                                                  # [M, B]
        self._borders = borders                                                              # [B + 1]
        self._cum = np.cumsum(probs, axis=1)                                                 # [M, B] inclusive
        self._cum_before = np.concatenate([np.zeros((probs.shape[0], 1)), self._cum[:, :-1]], axis=1)  # [M, B]
        widths = np.diff(borders)                                                            # [B]
        if not (widths[0] > 0.0 and widths[-1] > 0.0):
            raise ValueError("outer buckets must have positive width.")
        half_normal_median = float(stats.halfnorm.ppf(0.5))                                  # icdf(0.5) of HN(1)
        self._scale_left = float(widths[0]) / half_normal_median
        self._scale_right = float(widths[-1]) / half_normal_median
        self._widths = widths

    @property
    def mean(self) -> np.ndarray:
        """The criterion's own mean, shape [M]."""
        return self._mean

    @property
    def sd(self) -> np.ndarray:
        """The criterion's own standard deviation, shape [M]."""
        return self._sd

    @property
    def inner_borders(self) -> tuple[float, float]:
        """``(b_1, b_{B-1})``: where the half-normal outer buckets hang off (the first / last interior border)."""
        return float(self._borders[1]), float(self._borders[-2])

    def cdf(self, ys: np.ndarray) -> np.ndarray:
        """``P(Y_m <= ys)`` under tail convention A, float64 [M, G], non-decreasing along G.

        Args:
            ys: Evaluation points, shape [G] (shared) or [M, G].

        Returns:
            The CDF, shape [M, G].
        """
        m = self._probs.shape[0]
        grid = _broadcast_grid(ys, m)                                                        # [M, G]
        b, p = self._borders, self._probs
        b_lo, b_hi = float(b[1]), float(b[-2])
        out = np.empty(grid.shape, dtype=np.float64)                                          # [M, G]
        left, right = grid < b_lo, grid >= b_hi
        inner = ~(left | right)
        rows = np.broadcast_to(np.arange(m)[:, None], grid.shape)                            # [M, G]
        sqrt2 = math.sqrt(2.0)
        # left tail: p_0 * survival of HN at the distance below b_1
        out[left] = np.broadcast_to(p[:, :1], grid.shape)[left] * special.erfc(
            (b_lo - grid[left]) / (self._scale_left * sqrt2)
        )
        # right tail: 1 - p_last * survival of HN at the distance above b_{B-1}
        out[right] = 1.0 - np.broadcast_to(p[:, -1:], grid.shape)[right] * special.erfc(
            (grid[right] - b_hi) / (self._scale_right * sqrt2)
        )
        # interior: uniform inside the bucket; side='right' never selects a zero-width bucket (its mass sits in the
        # step from one bucket to the next), so the share below is a division by a positive width
        y_in = grid[inner]
        k = np.searchsorted(b, y_in, side="right") - 1                                       # bucket of each point
        r_in = rows[inner]
        out[inner] = self._cum_before[r_in, k] + p[r_in, k] * (y_in - b[k]) / self._widths[k]
        return np.clip(out, 0.0, 1.0)

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Quantiles consistent with :meth:`cdf` (its exact inverse), float64 [M, L].

        Args:
            u: Levels in (0, 1), shape [L].

        Returns:
            The quantiles, shape [M, L].
        """
        u = _check_levels(u)                                                                 # [L]
        m, n_bars = self._probs.shape
        b = self._borders
        b_lo, b_hi = float(b[1]), float(b[-2])
        out = np.empty((m, u.shape[0]), dtype=np.float64)
        sqrt2 = math.sqrt(2.0)
        for i in range(m):
            cum, cum_before = self._cum[i], self._cum_before[i]
            p_first, p_last = self._probs[i, 0], self._probs[i, -1]
            tail_left = u <= p_first
            tail_right = u > cum[n_bars - 2]
            inner = ~(tail_left | tail_right)
            row = np.empty(u.shape[0], dtype=np.float64)
            if tail_left.any():
                ratio = np.clip(u[tail_left] / p_first, 0.0, 1.0)
                row[tail_left] = b_lo - self._scale_left * sqrt2 * special.erfcinv(ratio)
            if tail_right.any():
                ratio = np.clip((1.0 - u[tail_right]) / p_last, np.finfo(np.float64).tiny, 1.0)
                row[tail_right] = b_hi + self._scale_right * sqrt2 * special.erfcinv(ratio)
            if inner.any():
                k = np.searchsorted(cum, u[inner], side="left").clip(1, n_bars - 2)          # first bucket reaching u
                share = (u[inner] - cum_before[k]) / self._probs[i, k]
                row[inner] = b[k] + share * self._widths[k]
            out[i] = row
        if not np.isfinite(out).all():
            raise RuntimeError("BarPredictive.ppf produced non-finite quantiles.")
        return out

    def in_outer_bucket(self, y: np.ndarray) -> np.ndarray:
        """Whether each observation lies below the first interior border or above the last, bool [M]."""
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if y.shape != self._mean.shape:
            raise ValueError(f"y must have shape {self._mean.shape}, got {y.shape}.")
        b_lo, b_hi = self.inner_borders
        return (y < b_lo) | (y > b_hi)


# ---------------------------------------------------------------------------------------------------------------------
# Shared input handling
# ---------------------------------------------------------------------------------------------------------------------

def _check_context(X: np.ndarray, t: np.ndarray, y: np.ndarray, who: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and return float64 ``(X [N, D], t [N], y [N])``; fails fast on NaN / Inf, shape errors, constant y."""
    X = np.asarray(X, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] != t.shape[0] or t.shape != y.shape or X.shape[0] == 0:
        raise ValueError(f"{who}.fit: inconsistent shapes X {X.shape}, t {t.shape}, y {y.shape}.")
    for name, arr in (("X", X), ("t", t), ("y", y)):
        if not np.isfinite(arr).all():
            raise ValueError(f"{who}.fit: {int((~np.isfinite(arr)).sum())} non-finite entries in {name}.")
    if float(np.ptp(y)) == 0.0:
        raise ValueError(f"{who}.fit: constant y over the context ({y.shape[0]} rows, value {y[0]:.6g}); nothing to forecast from.")
    return X, t, y


def _check_query(X: np.ndarray, t: np.ndarray, who: str) -> tuple[np.ndarray, np.ndarray]:
    """Validate a query set; returns float64 ``(X [M, D], t [M])``."""
    X = np.asarray(X, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] != t.shape[0]:
        raise ValueError(f"{who}.predict: inconsistent shapes X {X.shape}, t {t.shape}.")
    if not (np.isfinite(X).all() and np.isfinite(t).all()):
        raise ValueError(f"{who}.predict: non-finite query inputs.")
    return X, t


def _json_safe(diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    """Plain-python diagnostics; NaN / Inf become None so the dict serialises as strict JSON."""
    out: dict[str, Any] = {}
    for key, value in diagnostics.items():
        if isinstance(value, (float, np.floating)):
            out[key] = float(value) if math.isfinite(float(value)) else None
        elif isinstance(value, (np.integer,)):
            out[key] = int(value)
        else:
            out[key] = value
    return out


# ---------------------------------------------------------------------------------------------------------------------
# TabPFN rows
# ---------------------------------------------------------------------------------------------------------------------

class TabPFNForecaster:
    """TabPFN-2.5 as a drift forecaster: ``tabpfn_v2_5_t``, ``tabpfn_v2_5`` and ``tabpfn_recency``.

    Features are ``[X, t]`` (``use_time``) or ``X``; y is raw. ``window`` restricts the context to the rows with
    ``t > t.max() - window`` (``tabpfn_recency``). The time column is forced numeric with
    :data:`TABPFN_INFERENCE_CONFIG`, and the fit raises if TabPFN nevertheless infers it categorical.

    Args:
        key: Registry key.
        version: Version string.
        device: Torch device for TabPFN.
        seed: ``random_state`` of the regressor (preprocessing / ensemble sampling).
        n_estimators: Ensemble members.
        use_time: Whether t enters as a feature.
        window: Context kept, in units of t (stimulations), or None for all of it.
    """

    def __init__(
        self,
        key: str,
        version: str,
        *,
        device: str,
        seed: int,
        n_estimators: int,
        use_time: bool,
        window: int | None = None,
    ) -> None:
        self.key = key
        self.version = version
        self._device, self._seed, self._n_estimators = device, int(seed), int(n_estimators)
        self._use_time, self._window = use_time, window
        self._reg: Any = None
        self._diag: dict[str, Any] = {}

    def _features(self, X: np.ndarray, t: np.ndarray) -> np.ndarray:
        """``[X, t]`` or ``X``, shape [N, D + 1] or [N, D]."""
        return np.column_stack([X, t]) if self._use_time else X

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        """Condition TabPFN on the (windowed) context.

        Args:
            X: Electrode positions, shape [N, D].
            t: Stimulation index, shape [N].
            y: Raw-EMG responses, shape [N].

        Raises:
            ValueError: On non-finite inputs or constant y.
            RuntimeError: If the time column is inferred categorical.
        """
        X, t, y = _check_context(X, t, y, self.key)
        n_all = int(y.shape[0])
        if self._window is not None:
            keep = t > t.max() - self._window                                   # [N]
            X, t, y = X[keep], t[keep], y[keep]
            if float(np.ptp(y)) == 0.0:
                raise ValueError(f"{self.key}.fit: constant y over the last {self._window} stimulations.")
        feats = self._features(X, t)                                            # [N', D (+1)]
        if self._reg is None:
            from tabpfn import TabPFNRegressor  # noqa: PLC0415 - heavy import, load on demand

            self._reg = TabPFNRegressor(
                device=self._device,
                n_estimators=self._n_estimators,
                random_state=self._seed,
                ignore_pretraining_limits=True,
                inference_config=dict(TABPFN_INFERENCE_CONFIG),
            )
        self._reg.fit(feats, y)
        categorical = [int(i) for i in getattr(self._reg, "inferred_categorical_indices_", [])]
        if self._use_time and (feats.shape[1] - 1) in categorical:
            raise RuntimeError(
                f"{self.key}.fit: TabPFN inferred the time column categorical ({categorical}) on "
                f"{feats.shape[0]} rows; the numeric override did not take effect."
            )
        self._diag = {
            "tabpfn_n_context": int(feats.shape[0]),
            "tabpfn_n_context_full": n_all,
            "tabpfn_n_features": int(feats.shape[1]),
            "tabpfn_n_categorical": len(categorical),
            "tabpfn_n_estimators": self._n_estimators,
        }

    def predict(self, X: np.ndarray, t: np.ndarray) -> BarPredictive:
        """Bar-distribution predictive at the query points.

        Args:
            X: Electrode positions, shape [M, D].
            t: Stimulation index of each query, shape [M].

        Returns:
            A :class:`BarPredictive` on the raw-EMG scale.
        """
        if self._reg is None:
            raise RuntimeError(f"{self.key}.predict called before fit.")
        X, t = _check_query(X, t, self.key)
        out = self._reg.predict(self._features(X, t), output_type="full")
        return BarPredictive(out["criterion"], out["logits"])

    def fit_diagnostics(self) -> dict[str, Any]:
        """Context size, feature count and number of categorical features of the last fit."""
        return dict(self._diag)


# ---------------------------------------------------------------------------------------------------------------------
# GP rows
# ---------------------------------------------------------------------------------------------------------------------

class GPForecaster:
    """The GP rows: ``gp_static``, ``gp_drift``, ``gp_forget`` (the neural_drift package's GP, reverted 2026-11-25) and
    the periodic ``gp_periodic_fixed`` / ``gp_periodic_learned`` (2026-12-17) on the same engine.

    A thin adapter of :class:`~pfns4neurostim.models.gp.drift_gp.PackageSpaceTimeGP`: Matern-5/2 ARD in space, Adam from
    gpytorch defaults for ``adam_steps`` steps at ``lr``, one start, no priors, the context subsampled to ``max_context``
    points, time scaled to [0, 1] over the context window, y standardised on the context; the predictive includes the
    observation noise and is returned on the raw-EMG scale. Exact Cholesky up to ``max_context`` (see the engine module
    for the two declared deviations from the package).

    Args:
        key: Registry key.
        version: Version string.
        device: Torch device of the GP (float64 on it).
        seed: Seed of the context subsample.
        kind: ``'static'``, ``'drift'`` (the package's ``additive``), ``'forget'``, ``'periodic_fixed'`` or
            ``'periodic_learned'``.
        adam_steps: Adam steps.
        lr: Adam learning rate.
        max_context: Context subsample size.
        period: ``'periodic_fixed'`` only: the fixed period, in units of t (stimulations).
    """

    _PACKAGE_KIND: dict[str, str] = {"static": "static", "drift": "additive", "forget": "forget",
                                     "periodic_fixed": "periodic_fixed", "periodic_learned": "periodic_learned"}

    def __init__(
        self,
        key: str,
        version: str,
        *,
        device: str,
        seed: int,
        kind: str,
        adam_steps: int,
        lr: float,
        max_context: int,
        period: float | None = None,
    ) -> None:
        if kind not in self._PACKAGE_KIND:
            raise ValueError(f"kind must be one of {sorted(self._PACKAGE_KIND)}, got {kind!r}.")
        self._period = None if period is None else float(period)
        self.key = key
        self.version = version
        self._device = device
        self._seed, self._kind = int(seed), kind
        self._steps, self._lr, self._max_context = int(adam_steps), float(lr), int(max_context)
        self._gp: Any = None
        self._diag: dict[str, Any] = {}

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        """Fit the GP on the context.

        Args:
            X: Electrode positions, shape [N, D].
            t: Stimulation index, shape [N].
            y: Raw-EMG responses, shape [N].

        Raises:
            ValueError: On non-finite inputs or constant y.
            RuntimeError: On a non-finite loss.
        """
        from .gp.drift_gp import PackageSpaceTimeGP  # noqa: PLC0415 - gpytorch, on demand

        X, t, y = _check_context(X, t, y, self.key)
        if not float(y.std()) > 0.0:
            raise ValueError(f"{self.key}.fit: constant y in the context.")
        self._gp = PackageSpaceTimeGP(
            self._PACKAGE_KIND[self._kind], adam_steps=self._steps, lr=self._lr, max_context=self._max_context,
            seed=self._seed, device=self._device, period=self._period,
        )
        self._gp.fit(X, t, y)
        diag: dict[str, Any] = self._gp.fit_diagnostics()
        diag["gp_device"] = self._device
        self._diag = _json_safe(diag)

    def predict(self, X: np.ndarray, t: np.ndarray) -> GaussianPredictive:
        """Gaussian predictive of a new observation at each query point, raw-EMG scale.

        Args:
            X: Electrode positions, shape [M, D].
            t: Stimulation index of each query, shape [M].

        Returns:
            A :class:`GaussianPredictive`.
        """
        if self._gp is None:
            raise RuntimeError(f"{self.key}.predict called before fit.")
        X, t = _check_query(X, t, self.key)
        mean, sd = self._gp.predict(X, t)                                              # [M], [M] raw scale, noise incl.
        return GaussianPredictive(mean, sd)

    def fit_diagnostics(self) -> dict[str, Any]:
        """Fitted hyperparameters (time lengthscale in units of t), subsample record and the fixed-budget convergence record."""
        return dict(self._diag)


# ---------------------------------------------------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------------------------------------------------

class PersistenceForecaster:
    """Mean of each electrode's last ``n_hits`` hits, shrunk toward the mean of the last ``window`` of the context.

    With t the stimulation index (log 2026-11-28): for electrode ``e`` with ``n_e <= n_hits`` latest hits of sum ``S_e``
    up to ``t_end``, the forecast is ``(S_e + lambda * g) / (n_e + lambda)`` with ``g`` the mean of y over
    ``t_end - window < t <= t_end`` and ``lambda`` = ``shrinkage``; an electrode never hit gets ``g``. The predictive is
    Gaussian with SD = RMS of the honest residual over the last ``residual_horizon``: the map built with
    ``t_end = t.max() - residual_horizon`` against the observations after it (the forecast horizon). Electrode identity
    is the row of X (positions lie on a fixed grid), rounded to :data:`ELECTRODE_KEY_DECIMALS`.

    Args:
        key: Registry key.
        version: Version string.
        n_hits: Latest hits averaged per electrode.
        window: Length (units of t) of the recent stretch whose mean ``g`` the electrode means shrink toward.
        shrinkage: ``lambda`` > 0.
        residual_horizon: Length (units of t) of the stretch the residual SD is measured on.
    """

    def __init__(self, key: str, version: str, *, n_hits: int, window: int, shrinkage: float,
                 residual_horizon: int) -> None:
        if shrinkage <= 0.0:
            raise ValueError(f"shrinkage must be > 0, got {shrinkage}.")
        if min(n_hits, window, residual_horizon) < 1:
            raise ValueError(f"n_hits, window and residual_horizon must be >= 1, got {n_hits}, {window}, "
                             f"{residual_horizon}.")
        self.key = key
        self.version = version
        self._n_hits, self._window, self._lam = int(n_hits), int(window), float(shrinkage)
        self._horizon = int(residual_horizon)
        self._index: dict[tuple[float, ...], int] = {}
        self._map: np.ndarray | None = None
        self._global = float("nan")
        self._sd = float("nan")
        self._diag: dict[str, Any] = {}

    def _window_map(
        self, codes: np.ndarray, y: np.ndarray, t: np.ndarray, t_end: float, n_electrodes: int,
    ) -> tuple[np.ndarray, float, int]:
        """Shrunk means of each electrode's last ``n_hits`` hits ``[E]``, the recent mean ``g`` and its row count."""
        recent = (t > t_end - self._window) & (t <= t_end)
        if not recent.any():
            raise ValueError(f"{self.key}: no observation in the window ending at t = {t_end}.")
        g = float(y[recent].mean())
        past = np.flatnonzero(t <= t_end)
        order = past[np.lexsort((-t[past], codes[past]))]                            # by electrode, latest first
        rank = np.arange(order.size) - np.searchsorted(codes[order], codes[order])  # position within its electrode
        last = order[rank < self._n_hits]                                            # each electrode's latest hits
        sums = np.bincount(codes[last], weights=y[last], minlength=n_electrodes)     # [E]
        counts = np.bincount(codes[last], minlength=n_electrodes).astype(np.float64)  # [E]
        return (sums + self._lam * g) / (counts + self._lam), g, int(recent.sum())

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        """Build the electrode map and the residual SD over the last ``residual_horizon``.

        Args:
            X: Electrode positions, shape [N, D].
            t: Stimulation index, shape [N].
            y: Raw-EMG responses, shape [N].

        Raises:
            ValueError: If the context does not reach past the residual horizon, or the residual SD is zero.
        """
        X, t, y = _check_context(X, t, y, self.key)
        if float(t.max() - t.min()) < self._horizon:
            raise ValueError(f"{self.key}.fit: the context spans less than residual_horizon = {self._horizon}.")
        keys = np.round(X, ELECTRODE_KEY_DECIMALS)
        uniq, codes = np.unique(keys, axis=0, return_inverse=True)                   # [E, D], [N]
        codes = codes.reshape(-1)
        self._index = {tuple(row): i for i, row in enumerate(uniq.tolist())}
        e = uniq.shape[0]
        t_max = float(t.max())
        self._map, self._global, n_window = self._window_map(codes, y, t, t_max, e)
        cut = t_max - self._horizon
        prev, _, _ = self._window_map(codes, y, t, cut, e)                           # [E] built from t <= cut
        last = t > cut
        resid = y[last] - prev[codes[last]]                                          # [n_last]
        self._sd = float(np.sqrt(np.mean(resid ** 2)))
        if not (math.isfinite(self._sd) and self._sd > 0.0):
            raise ValueError(f"{self.key}.fit: one-step residual SD is {self._sd}; the predictive would have zero width.")
        self._diag = {
            "persistence_sd": self._sd, "persistence_window_rows": n_window,
            "persistence_n_electrodes": int(e), "persistence_window_mean": self._global,
        }

    def predict(self, X: np.ndarray, t: np.ndarray) -> GaussianPredictive:
        """Gaussian predictive with the window-map mean and the one-step residual SD.

        Args:
            X: Electrode positions, shape [M, D].
            t: Stimulation index of each query (unused: persistence forecasts the same map for any t), shape [M].

        Returns:
            A :class:`GaussianPredictive`.
        """
        if self._map is None:
            raise RuntimeError(f"{self.key}.predict called before fit.")
        X, _ = _check_query(X, t, self.key)
        keys = np.round(X, ELECTRODE_KEY_DECIMALS).tolist()
        mean = np.array(
            [self._map[self._index[tuple(k)]] if tuple(k) in self._index else self._global for k in keys],
            dtype=np.float64,
        )                                                                            # [M]
        return GaussianPredictive(mean, np.full(mean.shape, self._sd))

    def fit_diagnostics(self) -> dict[str, Any]:
        """One-step residual SD and window size of the last fit."""
        return dict(self._diag)


# ---------------------------------------------------------------------------------------------------------------------
# Factory and version strings
# ---------------------------------------------------------------------------------------------------------------------

def _resolve_params(key: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Defaults of ``key`` updated by ``params``.

    Raises:
        ValueError: On an unknown model key or a parameter the model does not take.
    """
    if key not in DRIFT_PARAM_DEFAULTS or key not in DRIFT_MODEL_KEYS:
        raise ValueError(f"unknown drift model {key!r}; expected one of {DRIFT_MODEL_KEYS}.")
    resolved = dict(DRIFT_PARAM_DEFAULTS[key])
    unknown = sorted(set(params or {}) - set(resolved))
    if unknown:
        raise ValueError(f"{key}: unknown parameter(s) {unknown}; it takes {sorted(resolved)}.")
    resolved.update(params or {})
    return resolved


def _tabpfn_installed_version() -> str:
    """Installed ``tabpfn`` distribution version."""
    return importlib.metadata.version("tabpfn")


def drift_model_version(key: str, params: Mapping[str, Any] | None = None) -> str:
    """Version string (P0.1) of one drift forecaster: new, and specific about every setting that moves its output.

    Args:
        key: One of ``DRIFT_MODEL_KEYS``.
        params: The model's config parameters (defaults fill the rest); unknown keys raise.

    Returns:
        The version string.

    Raises:
        ValueError: On an unknown key or parameter.
    """
    p = _resolve_params(key, params)
    if key in ("tabpfn_v2_5_t", "tabpfn_v2_5", "tabpfn_recency"):
        features = "[X, t] with t = stimulation index, forced numeric" if key == "tabpfn_v2_5_t" else "X only"
        window = f", context = last {p['window']} stimulations" if key == "tabpfn_recency" else ""
        return (
            f"drift-forecast TabPFN-2.5 (tabpfn {_tabpfn_installed_version()}, default checkpoint), {features}{window}, "
            f"n_estimators={p['n_estimators']}, ignore_pretraining_limits, inference_config="
            f"{TABPFN_INFERENCE_CONFIG}, raw y, bar predictive under tail convention A (half-normal outer buckets)"
        )
    if key == "persistence":
        return (
            f"drift-forecast persistence: mean of each electrode's last {p['n_hits']} hits shrunk to the mean of the "
            f"last {p['window']} stimulations (lambda={p['shrinkage']}), Gaussian sd = RMS residual over the last "
            f"{p['residual_horizon']} stimulations"
        )
    kernel = {
        "gp_static": "Scale(M52-ARD(x)), t ignored",
        "gp_drift": "Scale(M52-ARD(x)) + Scale(M52-ARD'(x) * Matern52(t))",
        "gp_forget": "Scale(M52-ARD(x) * Matern12(t)) [TV-GP forgetting kernel]",
        "gp_periodic_fixed": (f"Scale(M52-ARD(x) * Matern12(t) * Periodic(t)), period fixed to "
                              f"{p.get('period_stimulations')} units of t (stimulations; converted to scaled-t units per "
                              f"fit, frozen)"),
        "gp_periodic_learned": ("Scale(M52-ARD(x) * Matern12(t) * Periodic(t)), period learned by type-II ML from "
                                "gpytorch's default initialisation (no hint)"),
    }[key]
    return (
        f"drift-forecast gpytorch ExactGP, neural_drift package GP, {kernel}, constant mean, type-II ML by Adam from "
        f"gpytorch defaults (steps={p['adam_steps']}, lr={p['lr']}), one start, no priors, float64, context subsampled to "
        f"{p['max_context']} points (seeded), t scaled to [0, 1] over the context window, y standardised on the "
        f"context (sd + 1e-9), predictive = latent + noise variance; deviations from the package: exact Cholesky up to "
        f"{p['max_context']} rows (package: CG above 800) and exact predictive variance (package: fast_pred_var)"
    )


def build_drift_model(
    key: str, *, device: str, seed: int, params: Mapping[str, Any] | None = None,
) -> DriftForecaster:
    """Construct one drift forecaster.

    Args:
        key: One of ``DRIFT_MODEL_KEYS``.
        device: Torch device. TabPFN rows and GP rows (float64) run on it.
        seed: Seeds every stochastic piece (TabPFN ``random_state``, GP context subsample).
        params: The model's config parameters (see :data:`DRIFT_PARAM_DEFAULTS`); unknown keys raise.

    Returns:
        A :class:`~pfns4neurostim.models.forecast.DriftForecaster` carrying ``key`` and ``version``.

    Raises:
        ValueError: On an unknown key or parameter.
    """
    p = _resolve_params(key, params)
    version = drift_model_version(key, params)
    if key in ("tabpfn_v2_5_t", "tabpfn_v2_5", "tabpfn_recency"):
        return TabPFNForecaster(
            key, version, device=device, seed=seed, n_estimators=p["n_estimators"],
            use_time=key == "tabpfn_v2_5_t", window=p.get("window"),
        )
    if key == "persistence":
        return PersistenceForecaster(key, version, n_hits=p["n_hits"], window=p["window"], shrinkage=p["shrinkage"],
                                     residual_horizon=p["residual_horizon"])
    return GPForecaster(
        key, version, device=device, seed=seed, kind=key.removeprefix("gp_"), adam_steps=p["adam_steps"], lr=p["lr"],
        max_context=p["max_context"], period=p.get("period_stimulations"),
    )
