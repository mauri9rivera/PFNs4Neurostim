"""Out-of-sample log predictive density of a BED reconstruction (user, 2026-12-01; after Tyagi et al. 2025).

Tyagi et al. (2025, Brain Stimulation, "Hierarchical Bayesian estimation of motor-evoked potential recruitment curves
yields accurate and robust estimates") compare recruitment-curve models by their expected log pointwise predictive
density (ELPD). Here the same quantity scores a reconstructor fitted on the first ``t`` queries of a stored design
sequence: the log density of every **recorded trial that was not used in the fit** (out of sample: other trials at a
queried site count, the queried trials themselves do not), on the **raw response scale**.

* A Gaussian-marginal reconstructor (GP-MLL with its observation noise, the observed mean, the Boltzmann comparator) is
  scored with the Gaussian density of its raw-scale marginal (:func:`~.reconstruction.predict_raw`).
* A bar-distribution reconstructor (TabPFN) is scored with its **own** full-support bar density (half-normal tails,
  ``FullSupportBarDistribution.forward``), not a Gaussian summary: the shape is what the density judges. The bars live
  in the space the model was fitted in (the online y scaler's), so the raw-scale log density adds the Jacobian
  ``-log(scale)`` of the affine scaler. A log y scaler has no such bar mapping and is refused.
* A raw-y reconstructor that exposes ``log_density(X, y)`` (the hbMEP Gamma comparators) is scored with its **own**
  likelihood on the raw scale (user, 2026-12-05): a Gaussian built from a Gamma's mean and SD is not the model.
  ``log_density`` is accepted only from a raw-y model (no scaler, so no Jacobian).

**Zero-density rule (user, 2026-12-05: constant floor).** TabPFN-2.5's far-tail predictive is a comb: buckets with
exactly zero mass sit between buckets of tiny mass (left when the ensemble members' bars are mapped back to the common
grid), so a rare far-tail trial scores ``-inf``; a Gamma gives ``-inf`` to a response ``<= 0``. Every model's per-trial
log density is floored at a declared ``floor_nats`` on the task's **range-normalised** scale, i.e. at
``floor_nats - log(ptp(task.targets()))`` in raw units (the same range that normalises RMSE), so the floor means the
same thing on every task. Every floored trial is counted (``n_floored``; ``n_neginf`` of them were ``-inf``). NaN and
``+inf`` still raise.

Densities in raw units carry the task's unit, so absolute ELPDs are not comparable across tasks; differences between
reconstructors on the same task are (the unit cancels). The figure therefore reads paired differences.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, NamedTuple, Sequence

import numpy as np
from scipy import stats

from ..data.bed_tasks import ReconTask
from ..data.preprocessing import OnlineYScaler
from . import reconstruction as rc

__all__ = ["DENSITY_RULE", "FlooredDensity", "heldout_trials", "raw_log_density", "raw_log_density_heldout",
           "floor_log_density_span", "floor_log_density", "log_density_heldout"]

#: Version of the scoring rule, stored with every ELPD row: a cached table scored under another rule is stale.
DENSITY_RULE: str = "lpd-2026-12-05: bars | own log_density (raw y) | Gaussian; range-normalised constant floor"


class FlooredDensity(NamedTuple):
    """Per-trial log density after the floor, and how many trials the floor touched."""

    lpd: np.ndarray      # [N] nats, raw response units, >= the floor
    n_floored: int       # trials raised to the floor (finite or -inf)
    n_neginf: int        # of which were -inf before the floor


def heldout_trials(task: ReconTask, seq: rc.QuerySequence, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Every recorded trial not among the first ``t`` queries: ``(site index [N], value [N])``.

    Args:
        task: The task.
        seq: The design sequence.
        t: Prefix length.

    Returns:
        Site indices and raw values of the out-of-sample trials.

    Raises:
        ValueError: If no trial is left out (nothing to score).
    """
    used = {(int(s), int(k)) for s, k in zip(seq.site_indices[: int(t)], seq.trial_indices[: int(t)])}
    sites: list[int] = []
    values: list[float] = []
    for s, trials in enumerate(task.trials):
        for k, v in enumerate(np.asarray(trials, dtype=np.float64)):
            if (s, k) not in used:
                sites.append(s)
                values.append(float(v))
    if not sites:
        raise ValueError(f"{task.task_id}: every recorded trial is in the first {t} queries; nothing to score.")
    return np.asarray(sites, dtype=int), np.asarray(values, dtype=np.float64)


def _bar_log_density(surrogate: Any, scaler: Any, X: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
    """Raw-scale log density of ``y_raw`` [N] under the bar predictive at ``X`` [N, D], shape [N]."""
    import torch  # noqa: PLC0415

    if scaler.active and not isinstance(scaler, OnlineYScaler):
        raise ValueError("log density of a bar predictive under a log y scaler is not defined here (affine only).")
    criterion, logits = surrogate.predict_bars(np.asarray(X, dtype=np.float64))     # logits [N, bars]
    y_fit = scaler.transform(y_raw) if scaler.active else np.asarray(y_raw, dtype=np.float64)   # [N]
    with torch.no_grad():
        yt = torch.as_tensor(y_fit, dtype=logits.dtype, device=logits.device)        # [N]
        nll = criterion(logits, yt)                                                  # [N]
    lpd = -nll.double().cpu().numpy()                                                # [N], fitted y space
    if scaler.active:
        lpd = lpd - np.log(float(scaler.scale))                                      # Jacobian to raw units
    return lpd


def raw_log_density(surrogate: Any, scaler: Any, X: np.ndarray, y: np.ndarray, label: str, t: int = 0) -> np.ndarray:
    """Unfloored raw-scale log density of ``y`` at ``X`` under an already fitted surrogate (the one scoring rule).

    Dispatches on what the surrogate offers: its own bar density (TabPFN), its own ``log_density`` (raw-y model), else
    the Gaussian of its raw-scale marginal. Shared by the BED held-out score and the synthetic test-set evaluation.

    Args:
        surrogate: A fitted reconstructor (``predict_marginals``; ``predict_bars`` / ``log_density`` when it has them).
        scaler: The y scaler the surrogate was fitted under (:func:`~.reconstruction.fit_prefix` returns it).
        X: Coordinates in the fit's unit space, shape [N, D].
        y: Raw responses, shape [N].
        label: Name of the task, for error messages.
        t: Number of fitted observations, for error messages.

    Returns:
        Log predictive density (nats, raw response units), shape [N]; may hold ``-inf``, never NaN or ``+inf``.

    Raises:
        RuntimeError: On a NaN or ``+inf`` log density or a non-finite prediction.
        ValueError: If a model offering ``log_density`` was fitted on scaled y.
    """
    inner = getattr(surrogate, "_model", surrogate)                                  # the adapter's wrapped model
    if callable(getattr(inner, "predict_bars", None)):                               # TabPFN: its own bar density
        lpd = _bar_log_density(inner, scaler, X, y)
    elif callable(getattr(inner, "log_density", None)):                              # its own likelihood, raw y
        if scaler.active:
            raise ValueError(f"{label}: log_density is accepted only from a raw-y model (no y scaler).")
        lpd = np.asarray(inner.log_density(X, y), dtype=np.float64)                  # [N]
    else:                                                                            # Gaussian marginal, raw units
        mean, std = rc.predict_raw(SimpleNamespace(task_id=label), surrogate, scaler, X, t)   # [N], [N]
        lpd = stats.norm.logpdf(y, loc=mean, scale=std)                              # [N]
    lpd = np.asarray(lpd, dtype=np.float64)
    if np.isnan(lpd).any() or np.isposinf(lpd).any():
        raise RuntimeError(f"{label} t={t}: {int((np.isnan(lpd) | np.isposinf(lpd)).sum())} NaN / +inf "
                           "log density value(s).")
    return lpd


def raw_quantiles(surrogate: Any, scaler: Any, X: np.ndarray, probs: Sequence[float], label: str, t: int = 0
                  ) -> np.ndarray:
    """Raw-scale quantiles of the predictive that :func:`raw_log_density` scores (same dispatch: bars, own, Gaussian).

    Args:
        surrogate: A fitted reconstructor.
        scaler: The y scaler it was fitted under.
        X: Coordinates in the fit's unit space, shape [N, D].
        probs: Probabilities in (0, 1), length Q.
        label: Name of the task, for error messages.
        t: Number of fitted observations, for error messages.

    Returns:
        Quantiles in raw response units, shape [Q, N].

    Raises:
        RuntimeError: On a non-finite quantile.
        ValueError: On a probability outside (0, 1) or a scaler the model's predictive cannot be mapped back from.
    """
    p = np.asarray(probs, dtype=np.float64)                                          # [Q]
    if not ((p > 0.0) & (p < 1.0)).all():
        raise ValueError(f"{label}: quantile probabilities must lie in (0, 1), got {p.tolist()}.")
    inner = getattr(surrogate, "_model", surrogate)                                  # the adapter's wrapped model
    if callable(getattr(inner, "predict_bars", None)):                               # TabPFN: its own bars
        if scaler.active and not isinstance(scaler, OnlineYScaler):
            raise ValueError("quantiles of a bar predictive under a log y scaler are not defined here (affine only).")
        criterion, logits = inner.predict_bars(np.asarray(X, dtype=np.float64))      # logits [N, bars]
        q = np.stack([criterion.icdf(logits, float(v)).double().cpu().numpy().reshape(-1) for v in p])   # [Q, N]
        if scaler.active:
            q = q * float(scaler.scale) + float(scaler.offset)
    elif callable(getattr(inner, "quantiles", None)):                                # its own likelihood, raw y
        if scaler.active:
            raise ValueError(f"{label}: quantiles are accepted only from a raw-y model (no y scaler).")
        q = np.asarray(inner.quantiles(X, p), dtype=np.float64)                      # [Q, N]
    else:                                                                            # Gaussian marginal, raw units
        mean, std = rc.predict_raw(SimpleNamespace(task_id=label), surrogate, scaler, X, t)   # [N], [N]
        q = stats.norm.ppf(p[:, None], loc=mean, scale=std)                          # [Q, N]
    if not np.isfinite(q).all():
        raise RuntimeError(f"{label} t={t}: non-finite predictive quantile(s).")
    return q


def raw_log_density_heldout(task: ReconTask, seq: rc.QuerySequence, t: int, surrogate: Any, online_y: str
                            ) -> np.ndarray:
    """Refit ``surrogate`` on the first ``t`` queries and return the unfloored log density of every out-of-sample trial.

    Args:
        task: The task.
        seq: The design sequence.
        t: Prefix length.
        surrogate: A fresh reconstructor (``fit`` and ``predict_marginals``; ``predict_bars`` for a bar model;
            ``log_density`` for a raw-y model with its own likelihood).
        online_y: The run's y scaler mode.

    Returns:
        Log predictive density (nats, raw response units) of each trial of :func:`heldout_trials`, shape [N]; may hold
        ``-inf`` (zero density), never NaN or ``+inf``.

    Raises:
        RuntimeError: On a NaN or ``+inf`` log density.
        ValueError: If a model offering ``log_density`` was fitted on scaled y.
    """
    sites, y = heldout_trials(task, seq, t)                                          # [N], [N]
    scaler = rc.fit_prefix(task, seq, t, surrogate, online_y)
    X = rc.unit_sites(task)[sites]                                                   # [N, D]
    return raw_log_density(surrogate, scaler, X, y, task.task_id, t)


def floor_log_density_span(lpd: np.ndarray, span: float, floor_nats: float, label: str) -> FlooredDensity:
    """Apply the declared constant floor given the range that normalises the scale (module docstring).

    Args:
        lpd: Unfloored per-trial log density in raw units, shape [N] (``-inf`` allowed).
        span: The range the floor is expressed against (the task's target range), > 0.
        floor_nats: Floor in nats on the range-normalised scale (finite).
        label: Name of the task, for error messages.

    Returns:
        The floored densities and the counts.

    Raises:
        ValueError: If ``floor_nats`` is not finite or ``span`` is not positive.
        RuntimeError: On a NaN or ``+inf`` input.
    """
    if not np.isfinite(floor_nats):
        raise ValueError(f"floor_nats must be finite, got {floor_nats}.")
    if not span > 0.0:
        raise ValueError(f"{label}: the targets have zero range; the floor has no scale.")
    lpd = np.asarray(lpd, dtype=np.float64)                                          # [N]
    if np.isnan(lpd).any() or np.isposinf(lpd).any():
        raise RuntimeError(f"{label}: NaN / +inf log density before the floor.")
    floor_raw = float(floor_nats) - float(np.log(span))
    below = lpd < floor_raw                                                          # [N]
    return FlooredDensity(lpd=np.where(below, floor_raw, lpd), n_floored=int(below.sum()),
                          n_neginf=int(np.isneginf(lpd).sum()))


def floor_log_density(lpd: np.ndarray, task: ReconTask, floor_nats: float) -> FlooredDensity:
    """Apply the declared constant floor on the task's range-normalised scale (module docstring).

    Args:
        lpd: Unfloored per-trial log density in raw units, shape [N] (``-inf`` allowed).
        task: The task (its target range sets the raw-unit floor).
        floor_nats: Floor in nats on the range-normalised scale (finite).

    Returns:
        The floored densities and the counts.

    Raises:
        ValueError: If ``floor_nats`` is not finite or the task's targets have zero range.
        RuntimeError: On a NaN or ``+inf`` input.
    """
    return floor_log_density_span(lpd, float(np.ptp(task.targets())), floor_nats, task.task_id)


def log_density_heldout(task: ReconTask, seq: rc.QuerySequence, t: int, surrogate: Any, online_y: str,
                        floor_nats: float) -> FlooredDensity:
    """Refit on the first ``t`` queries and score every out-of-sample trial, floored (the ELPD of one fit).

    Args:
        task: The task.
        seq: The design sequence.
        t: Prefix length.
        surrogate: A fresh reconstructor (see :func:`raw_log_density_heldout`).
        online_y: The run's y scaler mode.
        floor_nats: The declared floor (nats, range-normalised scale).

    Returns:
        The floored per-trial log density (shape [N]) and the floor counts.
    """
    return floor_log_density(raw_log_density_heldout(task, seq, t, surrogate, online_y), task, floor_nats)
