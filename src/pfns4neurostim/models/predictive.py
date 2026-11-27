"""Per-site predictive distributions and their quadrature: the model-agnostic layer under the BED criteria.

Two kinds of predictive exist in the package: a Gaussian (a GP with point hyperparameters) and a bar distribution
(TabPFN's ``FullSupportBarDistribution`` head). Both expose the same three readouts, per query site:

* ``variance(tail_measure)``: the predictive variance of y;
* ``entropy(tail_measure)``: the differential entropy of y on the raw y scale (nats);
* ``strata_nodes(site, K)``: ``K`` deterministic equal-mass strata (their conditional means, equal weights), the
  quadrature the fantasy estimators average over.

A new predictive family (e.g. TabICL's quantile predictive) joins by implementing :class:`SitePredictive`; nothing
in :mod:`~pfns4neurostim.models.fantasy` assumes bars or Gaussians.

The pure helpers :func:`bar_moments`, :func:`bar_strata_means` and :func:`gauss_strata_nodes` moved here from
``analysis/bayes_update.py`` on 2026-11-25 (BED Step 9) so that ``acquisition/`` never imports ``analysis/``; their code is
unchanged and the Hyp C engines import them from here.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy.special import ndtri

__all__ = ["TAIL_MEASURES", "DEFAULT_TAIL_MEASURE", "ENTROPY_TAIL_MEASURES", "SitePredictive", "GaussianPredictive",
           "BarSitePredictive", "bar_moments", "bar_strata_means", "bar_entropy", "gauss_strata_nodes"]

#: Tail conventions of a bar-distribution predictive. TabPFN's regression head is 5000 buckets, uniform inside every interior
#: bucket; the two outer buckets are ~60-260 predictive SDs wide and hold 1e-6 .. 2e-4 of the mass, so what happens inside them is a
#: convention of the criterion, not a belief of the network, and it decides every readout that is a second moment (research_design
#: section 4, 2026-10-28):
#:   halfnormal  half-normal tails (``criterion.mean`` / ``variance``: the training density; the pre-2026-10-28 behaviour, the default)
#:   uniform     outer buckets uniform on their finite width (``icdf`` / ``cdf`` / sampling)
#:   central     outer buckets dropped, interior renormalised (user 2026-10-28; the amended OMEGA measure; G8 convention C)
TAIL_MEASURES: tuple[str, ...] = ("halfnormal", "uniform", "central")
DEFAULT_TAIL_MEASURE: str = "halfnormal"
#: Tail measures with a bar entropy: the half-normal tails' entropy is not implemented, so it raises rather than
#: silently using another convention.
ENTROPY_TAIL_MEASURES: tuple[str, ...] = ("uniform", "central")


def bar_moments(criterion: Any, logits: Any, tail_measure: str = DEFAULT_TAIL_MEASURE) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of bar distributions under a tail convention (:data:`TAIL_MEASURES`).

    ``halfnormal`` is the criterion's own ``mean`` / ``variance``. ``uniform`` takes every bucket, the outer two included,
    uniform on its finite width; ``central`` drops the outer buckets and renormalises the interior.

    Args:
        criterion: ``FullSupportBarDistribution`` the logits belong to.
        logits: Bar logits, shape [M, bars].
        tail_measure: One of :data:`TAIL_MEASURES`.

    Returns:
        ``(mean [M], variance [M])`` as float64.

    Raises:
        ValueError: On an unknown measure.
        RuntimeError: If a moment is not finite.
    """
    import torch  # noqa: PLC0415

    if tail_measure not in TAIL_MEASURES:
        raise ValueError(f"bar_moments: tail_measure must be one of {TAIL_MEASURES}, got {tail_measure!r}.")
    if tail_measure == "halfnormal":
        from .pfn.tabpfn import _bar_distribution_moments  # noqa: PLC0415

        mean, sd = _bar_distribution_moments(criterion, logits)
        return mean.astype(np.float64), sd.astype(np.float64) ** 2
    with torch.no_grad():
        p = _bar_probs(criterion, logits, tail_measure)                            # [M, bars]
        b = criterion.borders.double().to(p.device)                                # [bars + 1]
        lo, hi = b[:-1], b[1:]
        m1 = (p * (lo + hi) / 2).sum(-1)                                           # [M]
        m2 = (p * (lo ** 2 + lo * hi + hi ** 2) / 3).sum(-1)                       # [M]
        var = (m2 - m1 ** 2).clamp_min(0.0)
    mean_np, var_np = m1.cpu().numpy(), var.cpu().numpy()
    if not (np.isfinite(mean_np).all() and np.isfinite(var_np).all()):
        raise RuntimeError(f"bar_moments({tail_measure}): non-finite moments.")
    return mean_np, var_np


def _bar_probs(criterion: Any, logits: Any, tail_measure: str) -> Any:
    """Bucket probabilities [M, bars] (float64 torch) under ``uniform`` (all buckets) or ``central`` (outer dropped)."""
    import torch  # noqa: PLC0415

    p = torch.softmax(torch.as_tensor(logits).to(criterion.borders.device).double(), -1)   # [M, bars]
    if tail_measure == "central":
        p = p.clone()
        p[:, 0] = 0.0
        p[:, -1] = 0.0
        p = p / p.sum(-1, keepdim=True)
    return p


def bar_entropy(criterion: Any, logits: Any, tail_measure: str) -> np.ndarray:
    """Differential entropy (nats) of bar distributions, uniform inside every bucket, on the criterion's y scale.

    ``H = -sum_i p_i log(p_i / w_i)`` over the buckets kept by the tail measure, ``w_i`` the bucket width.

    Args:
        criterion: ``FullSupportBarDistribution``.
        logits: Bar logits, shape [M, bars].
        tail_measure: One of :data:`ENTROPY_TAIL_MEASURES`.

    Returns:
        Entropies, shape [M], float64.

    Raises:
        ValueError: On a tail measure without a bar entropy (``halfnormal``).
        RuntimeError: On a non-finite entropy.
    """
    import torch  # noqa: PLC0415

    if tail_measure not in ENTROPY_TAIL_MEASURES:
        raise ValueError(f"bar_entropy: tail_measure must be one of {ENTROPY_TAIL_MEASURES}, got {tail_measure!r} "
                         "(the half-normal tails' entropy is not implemented).")
    with torch.no_grad():
        p = _bar_probs(criterion, logits, tail_measure)                            # [M, bars]
        b = criterion.borders.double().to(p.device)                                # [bars + 1]
        w = (b[1:] - b[:-1]).clamp_min(1e-300)                                     # [bars]
        terms = torch.where(p > 0, p * (torch.log(p.clamp_min(1e-300)) - torch.log(w)), torch.zeros_like(p))
        h = (-terms.sum(-1)).cpu().numpy()                                         # [M]
    if not np.isfinite(h).all():
        raise RuntimeError("bar_entropy: non-finite entropy.")
    return h


def bar_strata_means(criterion: Any, probs: Any, lo_u: float, hi_u: float, K: int) -> np.ndarray:
    """Exact conditional means of ``K`` equal-mass strata of a bar distribution between two cumulative levels.

    Uniform inside every bucket; zero-mass and zero-width buckets contribute nothing.

    Args:
        criterion: ``FullSupportBarDistribution`` (only its borders are read).
        probs: Bucket probabilities at one site, shape [bars], float64 torch tensor.
        lo_u: Lower cumulative level of the mass to stratify.
        hi_u: Upper cumulative level.
        K: Number of strata.

    Returns:
        Conditional means, shape [K].
    """
    import torch  # noqa: PLC0415

    b = criterion.borders.double().to(probs.device)                                # [bars + 1]
    c = torch.cumsum(probs, -1)                                                    # [bars]
    c0 = c - probs                                                                 # [bars]
    edges = lo_u + (hi_u - lo_u) * torch.arange(int(K) + 1, dtype=torch.float64, device=probs.device) / int(K)   # [K + 1]
    a = torch.maximum(c0[:, None], edges[None, :-1])                               # [bars, K]
    e = torch.minimum(c[:, None], edges[None, 1:])                                 # [bars, K]
    m = (e - a).clamp_min(0.0)                                                     # [bars, K] mass of a bucket in a stratum
    frac = torch.where(probs[:, None] > 0, ((a + e) / 2 - c0[:, None]) / probs[:, None].clamp_min(1e-300), torch.zeros_like(m))
    y = b[:-1, None] + (b[1:] - b[:-1])[:, None] * frac.clamp(0.0, 1.0)            # [bars, K]
    out = ((m * y).sum(0) / m.sum(0).clamp_min(1e-300)).cpu().numpy()              # [K]
    if not np.isfinite(out).all():
        raise RuntimeError("bar_strata_means: non-finite stratum means.")
    return out


def gauss_strata_nodes(mu: float, sd: float, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact conditional means of ``K`` equal-mass strata of ``N(mu, sd^2)``.

    Args:
        mu: Mean.
        sd: Standard deviation.
        K: Number of strata.

    Returns:
        ``(y [K], w [K])`` with equal weights ``1 / K``.
    """
    z = ndtri(np.arange(int(K) + 1) / int(K))                                      # [K + 1], +-inf at the ends
    pdf = np.where(np.isfinite(z), np.exp(-0.5 * np.where(np.isfinite(z), z, 0.0) ** 2) / np.sqrt(2.0 * np.pi), 0.0)
    return mu + sd * int(K) * (pdf[:-1] - pdf[1:]), np.full(int(K), 1.0 / int(K))


@runtime_checkable
class SitePredictive(Protocol):
    """Per-site predictive of y at ``M`` query sites."""

    def variance(self, tail_measure: str) -> np.ndarray:
        """Predictive variance of y, shape [M]."""
        ...

    def entropy(self, tail_measure: str) -> np.ndarray:
        """Differential entropy of y on the raw y scale (nats), shape [M]."""
        ...

    def strata_nodes(self, site: int, K: int, tail_measure: str) -> tuple[np.ndarray, np.ndarray]:
        """``(y [K], w [K])``: conditional means of ``K`` equal-mass strata at one site, equal weights."""
        ...

    def moments(self, tail_measure: str) -> tuple[np.ndarray, np.ndarray]:
        """``(mean [M], variance [M])`` of y."""
        ...

    def density(self, y: np.ndarray, tail_measure: str) -> np.ndarray:
        """Predictive density of y on a per-site grid ``y`` [G, M] (column m at site m), shape [G, M]."""
        ...


class GaussianPredictive:
    """Independent Gaussian predictive per site (tail measures do not apply and are ignored).

    Args:
        mean: Predictive means, shape [M].
        var: Predictive variances of y (noise included), shape [M].

    Raises:
        RuntimeError: On a non-finite or negative variance.
    """

    def __init__(self, mean: np.ndarray, var: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float64).reshape(-1)                 # [M]
        self.var = np.asarray(var, dtype=np.float64).reshape(-1)                   # [M]
        if not (np.isfinite(self.mean).all() and np.isfinite(self.var).all()) or (self.var <= 0).any():
            raise RuntimeError("GaussianPredictive: non-finite mean or non-positive variance.")

    def variance(self, tail_measure: str) -> np.ndarray:
        """Predictive variance of y, shape [M] (``tail_measure`` does not apply)."""
        return self.var.copy()

    def entropy(self, tail_measure: str) -> np.ndarray:
        """Gaussian differential entropy 1/2 log(2 pi e var) (nats), shape [M]."""
        return 0.5 * np.log(2.0 * np.pi * np.e * self.var)

    def strata_nodes(self, site: int, K: int, tail_measure: str) -> tuple[np.ndarray, np.ndarray]:
        """Exact Gaussian equal-mass strata at one site (:func:`gauss_strata_nodes`): ``(y [K], w [K])``."""
        return gauss_strata_nodes(float(self.mean[site]), float(np.sqrt(self.var[site])), K)

    def moments(self, tail_measure: str) -> tuple[np.ndarray, np.ndarray]:
        """``(mean [M], variance [M])`` (``tail_measure`` does not apply)."""
        return self.mean.copy(), self.var.copy()

    def density(self, y: np.ndarray, tail_measure: str) -> np.ndarray:
        """Gaussian density on a per-site grid ``y`` [G, M], shape [G, M]."""
        z = (np.asarray(y, dtype=np.float64) - self.mean[None, :]) / np.sqrt(self.var)[None, :]   # [G, M]
        return np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi * self.var)[None, :]


class BarSitePredictive:
    """Bar-distribution predictive (TabPFN's head) at ``M`` sites.

    Strata cover the mass the tail measure keeps: ``central`` stratifies the interior buckets only (renormalised),
    ``uniform`` every bucket.

    Args:
        criterion: ``FullSupportBarDistribution`` whose borders are on the raw y scale.
        logits: Bar logits, shape [M, bars].
    """

    def __init__(self, criterion: Any, logits: Any) -> None:
        self.criterion = criterion
        self.logits = logits

    def variance(self, tail_measure: str) -> np.ndarray:
        """Bar-distribution variance under ``tail_measure`` (:func:`bar_moments`), shape [M]."""
        return bar_moments(self.criterion, self.logits, tail_measure)[1]

    def entropy(self, tail_measure: str) -> np.ndarray:
        """Bar-distribution entropy on the raw y scale (:func:`bar_entropy`), shape [M]."""
        return bar_entropy(self.criterion, self.logits, tail_measure)

    def strata_nodes(self, site: int, K: int, tail_measure: str) -> tuple[np.ndarray, np.ndarray]:
        """Equal-mass strata of the buckets ``tail_measure`` keeps, at one site: ``(y [K], w [K])``.

        Raises:
            ValueError: For ``halfnormal`` (no strata over half-normal tails).
        """
        if tail_measure not in ENTROPY_TAIL_MEASURES:
            raise ValueError(f"BarSitePredictive.strata_nodes: tail_measure must be one of {ENTROPY_TAIL_MEASURES}, "
                             f"got {tail_measure!r}.")
        probs = _bar_probs(self.criterion, self.logits[site:site + 1], tail_measure)[0]   # [bars]
        return bar_strata_means(self.criterion, probs, 0.0, 1.0, int(K)), np.full(int(K), 1.0 / int(K))

    def moments(self, tail_measure: str) -> tuple[np.ndarray, np.ndarray]:
        """``(mean [M], variance [M])`` under ``tail_measure`` (:func:`bar_moments`)."""
        return bar_moments(self.criterion, self.logits, tail_measure)

    def density(self, y: np.ndarray, tail_measure: str) -> np.ndarray:
        """Piecewise-constant bar density (``p_i / w_i`` in bucket i) on a per-site grid ``y`` [G, M], shape [G, M].

        Zero outside the borders and, under ``central``, inside the two dropped outer buckets.

        Raises:
            ValueError: For ``halfnormal`` (its tails are not piecewise constant).
        """
        import torch  # noqa: PLC0415

        if tail_measure not in ENTROPY_TAIL_MEASURES:
            raise ValueError(f"BarSitePredictive.density: tail_measure must be one of {ENTROPY_TAIL_MEASURES}, "
                             f"got {tail_measure!r}.")
        with torch.no_grad():
            p = _bar_probs(self.criterion, self.logits, tail_measure)                # [M, bars]
            b = self.criterion.borders.double().to(p.device)                         # [bars + 1]
            dens = p / (b[1:] - b[:-1]).clamp_min(1e-300)[None, :]                   # [M, bars]
            yt = torch.as_tensor(np.asarray(y, dtype=np.float64), device=p.device).T.contiguous()   # [M, G]
            idx = torch.searchsorted(b, yt, right=True) - 1                          # [M, G] bucket index
            inside = (idx >= 0) & (idx < dens.shape[1])
            out = torch.gather(dens, 1, idx.clamp(0, dens.shape[1] - 1)) * inside    # [M, G]
        return out.T.cpu().numpy()
