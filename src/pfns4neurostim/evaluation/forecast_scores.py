"""Proper scores for next-sweep forecasts (drift track, Hyp E, task-plan Step 4).

Model-agnostic: every function reads a forecast only through :class:`~pfns4neurostim.models.forecast.ForecastPredictive`
(``kind``, ``mean``, ``sd``, ``cdf``, ``ppf``, ``in_outer_bucket``), so a Gaussian predictive (GP, persistence) and a
bar-distribution predictive (TabPFN) are scored by the same code on the same raw-EMG scale.

* :func:`crps`: the continuous ranked probability score of the predictive at one observation (lower is better). Closed
  form for a Gaussian (Gneiting and Raftery 2007, Eq. 21); for a bar distribution the quantile-score integral
  ``CRPS = 2 int_0^1 QS_u(F^-1(u), y) du`` (Gneiting and Raftery 2007, Eq. 9 and Laio and Tamea 2007) on a midpoint
  level grid, which needs no y grid and so no truncation of the half-normal outer buckets.
* :func:`causal_bin_log_score`: the log of the predictive mass of the bin holding the observation, on bins whose edges are
  quantiles of the *context* responses only (the drift package's rule; causal: no future information in the bins).
* :func:`pit`: the continuous probability integral transform ``F(y)``.
"""
from __future__ import annotations

import math

import numpy as np

from ..models.forecast import ForecastPredictive

__all__ = ["crps", "crps_gaussian", "crps_quantile", "causal_bin_log_score", "pit"]


def _check_observations(pred: ForecastPredictive, y: np.ndarray) -> np.ndarray:
    """Return ``y`` as float64 [M] after checking it is finite and matches the predictive's size.

    Args:
        pred: The predictive.
        y: Observations, shape [M].

    Returns:
        ``y`` as a float64 array, shape [M].

    Raises:
        ValueError: On a shape mismatch.
        RuntimeError: On NaN / Inf in ``y``.
    """
    y = np.asarray(y, dtype=np.float64)  # [M]
    m = np.asarray(pred.mean).shape[0]
    if y.shape != (m,):
        raise ValueError(f"y has shape {y.shape}, the predictive has {m} query points")
    if not np.isfinite(y).all():
        raise RuntimeError(f"{int((~np.isfinite(y)).sum())} non-finite observation(s) passed to a forecast score")
    return y


def crps_gaussian(mean: np.ndarray, sd: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Closed-form CRPS of a Gaussian predictive.

    Implements Eq. 21 of Gneiting and Raftery (2007), ``sd * (z (2 Phi(z) - 1) + 2 phi(z) - 1 / sqrt(pi))`` with
    ``z = (y - mean) / sd``; a zero ``sd`` degenerates to ``|y - mean|``.

    Args:
        mean: Predictive means, shape [M].
        sd: Predictive standard deviations (>= 0), shape [M].
        y: Observations, shape [M].

    Returns:
        CRPS per query point, float64, shape [M].

    Raises:
        RuntimeError: If any input is non-finite or an ``sd`` is negative.
    """
    mean, sd, y = (np.asarray(a, dtype=np.float64) for a in (mean, sd, y))  # [M] each
    if not (np.isfinite(mean).all() and np.isfinite(sd).all() and np.isfinite(y).all()):
        raise RuntimeError("non-finite mean, sd or observation in a Gaussian CRPS")
    if (sd < 0).any():
        raise RuntimeError(f"negative predictive sd (min {sd.min():.3g}) in a Gaussian CRPS")
    from scipy.special import ndtr  # noqa: PLC0415 - scipy only needed by the scores

    safe = np.where(sd > 0, sd, 1.0)                                    # [M]
    z = (y - mean) / safe                                               # [M]
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)               # [M]
    out = safe * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))  # [M]
    return np.where(sd > 0, out, np.abs(y - mean))


def crps_quantile(pred: ForecastPredictive, y: np.ndarray, n_levels: int) -> np.ndarray:
    """CRPS from the predictive quantiles: ``2 int_0^1 (1{y < q_u} - u) (q_u - y) du`` by the midpoint rule.

    The levels are ``u_i = (i + 1/2) / n_levels``; the integrand is continuous in ``u`` (a kink where ``q_u = y``), so
    the rule converges as ``O(n_levels^-2)``.

    Args:
        pred: The predictive; only ``ppf`` is used.
        y: Observations, shape [M].
        n_levels: Number of quantile levels (>= 2).

    Returns:
        CRPS per query point, float64, shape [M].

    Raises:
        ValueError: If ``n_levels < 2``.
        RuntimeError: If the quantiles are non-finite.
    """
    if n_levels < 2:
        raise ValueError(f"crps_levels must be >= 2, got {n_levels}")
    y = _check_observations(pred, y)
    u = (np.arange(n_levels, dtype=np.float64) + 0.5) / n_levels        # [L]
    q = np.asarray(pred.ppf(u), dtype=np.float64)                       # [M, L]
    if q.shape != (y.shape[0], n_levels) or not np.isfinite(q).all():
        raise RuntimeError(f"predictive ppf returned shape {q.shape} with non-finite values for {y.shape[0]} points")
    below = (y[:, None] < q).astype(np.float64)                         # [M, L]
    qs = (below - u[None, :]) * (q - y[:, None])                        # [M, L] pinball loss at each level
    return 2.0 * qs.mean(axis=1)                                        # [M]


def crps(pred: ForecastPredictive, y: np.ndarray, n_levels: int) -> np.ndarray:
    """CRPS of a predictive: closed form for ``kind == 'gaussian'``, quantile-score integral for ``'bars'``.

    Args:
        pred: The predictive at M query points.
        y: One observation per query point, shape [M].
        n_levels: Quantile levels of the integral (used only for ``'bars'``).

    Returns:
        CRPS per query point, float64, shape [M].

    Raises:
        ValueError: On an unknown predictive ``kind``.
    """
    y = _check_observations(pred, y)
    if pred.kind == "gaussian":
        return crps_gaussian(pred.mean, pred.sd, y)
    if pred.kind == "bars":
        return crps_quantile(pred, y, n_levels)
    raise ValueError(f"unknown predictive kind {pred.kind!r}")


def causal_bin_log_score(
    pred: ForecastPredictive,
    y: np.ndarray,
    context_y: np.ndarray,
    n_bins: int,
    floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Log predictive mass of the observation's bin, on bins fixed by the context responses.

    The edges are the unique quantiles of ``context_y`` at ``linspace(0, 1, n_bins + 1)`` with the outer edges moved to
    ``-inf`` / ``+inf`` (the drift package's rule), so every observation lies in some bin and nothing from the forecast
    target enters the bins. The mass is ``F(e_{b+1}) - F(e_b)`` from ``pred.cdf``, floored at ``floor`` before the log.

    Args:
        pred: The predictive at M query points.
        y: One observation per query point, shape [M].
        context_y: Responses of the context, shape [N].
        n_bins: Number of quantile bins (ties in the context reduce it).
        floor: Smallest mass entering the log.

    Returns:
        ``(log_score, floored)``: the log score per query point, shape [M], and whether the floor bound, bool, shape [M].

    Raises:
        ValueError: If ``n_bins < 1``, ``floor`` is not in (0, 1), or the context has a single distinct value.
        RuntimeError: If the predictive's CDF is non-finite.
    """
    if n_bins < 1:
        raise ValueError(f"log_score_bins must be >= 1, got {n_bins}")
    if not 0.0 < floor < 1.0:
        raise ValueError(f"log_score_floor must be in (0, 1), got {floor}")
    y = _check_observations(pred, y)
    context_y = np.asarray(context_y, dtype=np.float64)                 # [N]
    edges = np.unique(np.quantile(context_y, np.linspace(0.0, 1.0, n_bins + 1)))  # [K+1]
    if edges.size < 2:
        raise ValueError("the context responses have a single distinct value: no bins can be formed")
    edges[0], edges[-1] = -np.inf, np.inf
    k = edges.size - 1                                                  # number of bins
    m = y.shape[0]
    cdf = np.zeros((m, k + 1))                                          # [M, K+1] F at every edge
    cdf[:, k] = 1.0
    if k > 1:
        inner = np.asarray(pred.cdf(edges[1:-1]), dtype=np.float64)     # [M, K-1]
        if inner.shape != (m, k - 1) or not np.isfinite(inner).all():
            raise RuntimeError(f"predictive cdf returned shape {inner.shape} with non-finite values")
        cdf[:, 1:k] = inner
    b = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, k - 1)  # [M] bin of each observation
    rows = np.arange(m)
    mass = np.clip(cdf[rows, b + 1] - cdf[rows, b], 0.0, 1.0)           # [M]
    floored = mass < floor                                              # [M]
    return np.log(np.maximum(mass, floor)), floored


def pit(pred: ForecastPredictive, y: np.ndarray) -> np.ndarray:
    """Continuous probability integral transform ``F_m(y_m)``.

    Args:
        pred: The predictive at M query points.
        y: One observation per query point, shape [M].

    Returns:
        PIT values in [0, 1], float64, shape [M].

    Raises:
        RuntimeError: If the predictive's CDF is non-finite.
    """
    y = _check_observations(pred, y)
    p = np.asarray(pred.cdf(y[:, None]), dtype=np.float64)              # [M, 1]
    if p.shape != (y.shape[0], 1) or not np.isfinite(p).all():
        raise RuntimeError(f"predictive cdf returned shape {p.shape} with non-finite values")
    return np.clip(p[:, 0], 0.0, 1.0)
