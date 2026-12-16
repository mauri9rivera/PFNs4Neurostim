"""Acquisition registry: types, their parameter dataclasses, and their scoring functions.

Implements the **P0.2** config schema::

    acquisition:
      type: ucb                 # ts_marginal | ts_joint | ucb | ei | pi | greedy | random | native
                                # | max_variance | max_entropy | eig | imse (BED, Hyp D)
      params: {kappa: 2.0}      # only this type's parameters; unknown keys raise
      schedules:                # optional; each key must be a param of this type
        kappa: {kind: cosine, start: 7.5, end: 0.6}

Every type declares a frozen params dataclass, so an unknown or misspelled
parameter fails at config-load time rather than being silently ignored. Each
params object can report its *resolved* value at a given step, which is what the
tidy CSV logs (``acq_param_<name>``).

Closed forms follow Jones et al. (1998) for EI and Kushner (1964) for PI, using
the surrogate's predictive marginals so GP and PFN get the identical rule. **Exception (2026-10-27, user):** a surrogate that exposes a
bar-distribution predictive (``has_bar_predictive``: TabPFN-2.5 unless its ``acquisition_form`` model param is ``moments``) is scored with
the closed forms over its own bars (``models.pfn.bar_acquisition``: ``FullSupportBarDistribution`` EI / PI and the ``Phi(kappa)`` quantile
for UCB), the exact analogue of the Gaussian forms for a GP. The incumbent rules are unchanged.

The four **BED criteria** (Hyp D, task plan Step 9, 2026-11-25) score information, not reward, through the
model-agnostic fantasy primitive in ``models/fantasy.py``: every family is scored by the same estimator, a GP
with frozen hyperparameters, a PFN by refitting a fresh copy of itself.
"""
from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, field, fields
from typing import Any, Callable

import numpy as np
from scipy import stats

from ..models.pfn.bar_acquisition import bar_ei, bar_pi, bar_ucb  # tabpfn is imported lazily inside
from ..models.fantasy import (BED_LOGGER_NAME, GPFrozenEngine, fantasy_eig, fantasy_eig_mixture, fantasy_epig,
                              fantasy_imse, fantasy_imse_mixture, gp_closed_form, predictive_entropy, predictive_variance, uses_gp_closed_form)
from ..models.predictive import TAIL_MEASURES
from ..models.protocol import marginals
from .base import BOState
from .schedules import Schedule, build_schedule

__all__ = [
    "AcquisitionSpec",
    "ACQUISITION_REGISTRY",
    "build_acquisition",
    "available_acquisitions",
    "AcqParams",
    "EIParams",
    "PIParams",
    "UCBParams",
    "TSMarginalParams",
    "TSJointParams",
    "GreedyParams",
    "RandomParams",
    "NativeParams",
    "BEDParams",
    "BED_ACQUISITIONS",
]


# ---------------------------------------------------------------------------
# Parameter dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AcqParams:
    """Base for acquisition parameters, with optional per-parameter schedules.

    Attributes:
        schedules: Mapping parameter name -> :class:`~.schedules.Schedule`.
    """

    schedules: dict[str, Schedule] = field(default_factory=dict, repr=False)

    def value(self, name: str, state: BOState) -> float:
        """Return a parameter's value at this step, applying any schedule.

        Args:
            name: Parameter name.
            state: Loop state, supplying step index and dimensionality.

        Returns:
            The (possibly annealed) parameter value.
        """
        schedule = self.schedules.get(name)
        if schedule is None:
            return float(getattr(self, name))
        return schedule.value(state.step, state.n_steps, n_dims=state.n_dims)

    def resolved(self, state: BOState) -> dict[str, float]:
        """Return every parameter's value at this step, for logging.

        Args:
            state: Loop state.

        Returns:
            Mapping parameter name -> value at this step. Non-numeric parameters (e.g. EI's ``incumbent`` rule) are
            constant over a run and recorded in the cell identity and the resolved config, so they are not logged
            per step.
        """
        return {
            f.name: self.value(f.name, state)
            for f in fields(self)
            if f.name != "schedules" and not isinstance(getattr(self, f.name), str)
        }


#: EI incumbent rules. ``best_observed`` (default since 2026-10-23, user): the best observation so far, in the
#: surrogate's y space. ``best_predicted``: the best predicted mean at the observed sites (the rule until 2026-10-23).
EI_INCUMBENTS: tuple[str, ...] = ("best_observed", "best_predicted")


@dataclass(frozen=True)
class EIParams(AcqParams):
    """Expected Improvement. ``xi`` is the exploration offset added to the incumbent; ``incumbent`` its rule."""

    xi: float = 0.0
    incumbent: str = "best_observed"

    def __post_init__(self) -> None:
        """Refuse an unknown incumbent rule at config-load time."""
        if self.incumbent not in EI_INCUMBENTS:
            raise ValueError(f"ei.incumbent must be one of {list(EI_INCUMBENTS)}, got {self.incumbent!r}.")


@dataclass(frozen=True)
class PIParams(AcqParams):
    """Probability of Improvement. ``xi`` is the exploration offset."""

    xi: float = 0.0


@dataclass(frozen=True)
class UCBParams(AcqParams):
    """Upper Confidence Bound. ``kappa`` weights the predictive standard deviation."""

    kappa: float = 2.0


@dataclass(frozen=True)
class TSMarginalParams(AcqParams):
    """Marginal Thompson sampling. ``temperature`` scales the predictive variance."""

    temperature: float = 1.0


@dataclass(frozen=True)
class TSJointParams(AcqParams):
    """Joint Thompson sampling (GP only). ``temperature`` scales the posterior variance."""

    temperature: float = 1.0


@dataclass(frozen=True)
class GreedyParams(AcqParams):
    """Pure exploitation: no parameters."""


@dataclass(frozen=True)
class RandomParams(AcqParams):
    """Uniform random acquisition: no parameters."""


@dataclass(frozen=True)
class NativeParams(AcqParams):
    """The model's own acquisition rule (end-to-end BO models): no parameters here.

    The rule's settings (e.g. PFNs4BO's criterion) belong to the model, are set in its
    ``model_params`` and enter the cache identity there.
    """


#: The BED criteria (Hyp D): information-driven, scored through a fantasy engine.
BED_ACQUISITIONS: tuple[str, ...] = ("max_variance", "max_entropy", "eig", "imse", "epig", "eig_mixture", "imse_mixture")
#: Fantasy engines a BED criterion may use. ``deployed`` = the family's deployed update: GP hyperparameters frozen
#: within the step, PFN refit on D + (x, y) with the fantasy row last (one-pager, Hyp D "Fantasy engines").
FANTASY_ENGINES: tuple[str, ...] = ("deployed",)


@dataclass(frozen=True)
class BEDParams(AcqParams):
    """Parameters shared by the BED criteria (every field enters the cell identity).

    Attributes:
        n_strata: K, the equal-mass strata of p(y_x | D) averaged over by ``eig``, ``imse`` and ``epig``. Default 32 for
            every surrogate (user, 2026-12-01; was 64): the 2026-11-30 sizing ranked candidates at K 32 as at K 64
            (median Spearman >= 0.99, worst >= 0.90). For a frozen-hyperparameter GP, EIG and IMSE do not depend on K.
        tail_measure: Tail convention of a bar predictive (``central`` = G8 convention C, primary; ``uniform`` =
            convention A, the sensitivity). ``halfnormal`` has no entropy and is refused.
        n_candidates: Candidates scored per step, drawn without replacement from the pool with the step's generator;
            0 scores every candidate. Unscored candidates get -inf and are never selected. Sized on the 5d_rat pilot.
        fantasy_engine: One of :data:`FANTASY_ENGINES`.
    """

    n_strata: int = 32
    tail_measure: str = "central"
    n_candidates: int = 0
    fantasy_engine: str = "deployed"

    def __post_init__(self) -> None:
        """Refuse an invalid setting at config-load time."""
        if int(self.n_strata) < 1 or int(self.n_strata) != self.n_strata:
            raise ValueError(f"n_strata must be a positive integer, got {self.n_strata!r}.")
        if self.tail_measure not in TAIL_MEASURES or self.tail_measure == "halfnormal":
            raise ValueError(f"tail_measure must be 'central' or 'uniform', got {self.tail_measure!r}.")
        if int(self.n_candidates) < 0 or int(self.n_candidates) != self.n_candidates:
            raise ValueError(f"n_candidates must be a non-negative integer, got {self.n_candidates!r}.")
        if self.fantasy_engine not in FANTASY_ENGINES:
            raise ValueError(f"fantasy_engine must be one of {list(FANTASY_ENGINES)}, got {self.fantasy_engine!r}.")


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------
def _score_ei(
    surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator, params: EIParams
) -> np.ndarray:
    """Expected Improvement over the incumbent (Jones et al., 1998, Eq. 15).

    The incumbent follows ``params.incumbent``. ``best_observed`` (default since 2026-10-23, user) is the best
    observation so far, taken in the surrogate's own y space (``state.fit_values``, i.e. after the online y scaler),
    as in Jones et al. (1998) and Prior Labs' TabPFN BO mode. ``best_predicted`` is the best predicted mean at the
    observed sites, the rule until 2026-10-23: it was meant to avoid the upward bias of the running max of noisy
    observations, but with TabPFN's smooth predictive it sits low, inflates every candidate's improvement and makes EI
    over-exploit (research_design §4, 2026-10-22: +0.117 / +0.112 recommended regret and -0.20 / -0.30 R² on NHP /
    5d_rat against the best-observed rule).

    Args:
        surrogate: Fitted surrogate.
        X_pool: Candidates, shape [N, D].
        state: Loop state.
        rng: Unused (EI is deterministic given the posterior).
        params: EI parameters.

    Returns:
        EI per candidate, shape [N].
    """
    mean, std = marginals(surrogate, X_pool)                       # [N], [N]
    xi = params.value("xi", state)
    observed = np.asarray(state.observed_indices, dtype=int)
    if params.incumbent == "best_observed" and observed.size:
        incumbent = state.incumbent_fit_value
    elif observed.size:
        incumbent = float(np.max(mean[observed]))
    else:
        incumbent = float(np.max(mean))
    if getattr(surrogate, "has_bar_predictive", False):
        criterion, logits = surrogate.predict_bars(X_pool)         # criterion, [N, bars]
        return bar_ei(criterion, logits, incumbent + xi)           # [N]
    gap = mean - incumbent - xi                                    # [N]
    safe = np.maximum(std, 1e-12)                                  # [N]
    z = gap / safe                                                 # [N]
    ei = gap * stats.norm.cdf(z) + safe * stats.norm.pdf(z)        # [N]
    # Where the posterior is deterministic, EI collapses to the raw improvement.
    return np.where(std > 1e-12, ei, np.maximum(gap, 0.0))


def _score_pi(
    surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator, params: PIParams
) -> np.ndarray:
    """Probability of Improvement (Kushner, 1964).

    Args:
        surrogate: Fitted surrogate.
        X_pool: Candidates, shape [N, D].
        state: Loop state.
        rng: Unused.
        params: PI parameters.

    Returns:
        Improvement probability per candidate, shape [N].
    """
    mean, std = marginals(surrogate, X_pool)                       # [N], [N]
    xi = params.value("xi", state)
    observed = np.asarray(state.observed_indices, dtype=int)
    incumbent = float(np.max(mean[observed])) if observed.size else float(np.max(mean))
    if getattr(surrogate, "has_bar_predictive", False):
        criterion, logits = surrogate.predict_bars(X_pool)         # criterion, [N, bars]
        return bar_pi(criterion, logits, incumbent + xi)           # [N]
    safe = np.maximum(std, 1e-12)                                  # [N]
    return stats.norm.cdf((mean - incumbent - xi) / safe)


def _score_ucb(
    surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator, params: UCBParams
) -> np.ndarray:
    """Upper Confidence Bound, ``mean + kappa * std``.

    Args:
        surrogate: Fitted surrogate.
        X_pool: Candidates, shape [N, D].
        state: Loop state (supplies the step for any kappa schedule).
        rng: Unused.
        params: UCB parameters.

    Returns:
        UCB per candidate, shape [N].
    """
    kappa = params.value("kappa", state)
    if getattr(surrogate, "has_bar_predictive", False):
        criterion, logits = surrogate.predict_bars(X_pool)         # criterion, [N, bars]
        return bar_ucb(criterion, logits, kappa)                   # [N]
    mean, std = marginals(surrogate, X_pool)                       # [N], [N]
    return mean + kappa * std


def _score_ts_marginal(
    surrogate: Any,
    X_pool: np.ndarray,
    state: BOState,
    rng: np.random.Generator,
    params: TSMarginalParams,
) -> np.ndarray:
    """Marginal Thompson sampling: independent per-site predictive draws.

    The symmetric headline TS for both model families (task #4, 2026-09-17): a GP
    draws from N(mu_i, sigma_i^2 + sigma_n^2) and a PFN from its bar distribution,
    which is the same *family* of object — the per-site predictive.

    Args:
        surrogate: Fitted surrogate.
        X_pool: Candidates, shape [N, D].
        state: Loop state.
        rng: Seeded generator.
        params: TS parameters.

    Returns:
        One sampled value per candidate, shape [N].
    """
    return surrogate.sample_marginal(X_pool, rng, temperature=params.value("temperature", state))


def _score_ts_joint(
    surrogate: Any,
    X_pool: np.ndarray,
    state: BOState,
    rng: np.random.Generator,
    params: TSJointParams,
) -> np.ndarray:
    """Joint Thompson sampling: one draw from the joint latent posterior (GP only).

    Args:
        surrogate: Fitted surrogate with a tractable joint posterior.
        X_pool: Candidates, shape [N, D].
        state: Loop state.
        rng: Seeded generator.
        params: TS parameters.

    Returns:
        One sampled function per candidate, shape [N].

    Raises:
        NotImplementedError: For a surrogate without a joint posterior (every PFN).
    """
    return surrogate.sample_joint(X_pool, rng, temperature=params.value("temperature", state))


def _score_greedy(
    surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator, params: GreedyParams
) -> np.ndarray:
    """Pure exploitation: the predictive mean.

    Args:
        surrogate: Fitted surrogate.
        X_pool: Candidates, shape [N, D].
        state: Unused.
        rng: Unused.
        params: Unused.

    Returns:
        Predictive mean per candidate, shape [N].
    """
    mean, _ = marginals(surrogate, X_pool)                         # [N]
    return mean


def _score_random(
    surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator, params: RandomParams
) -> np.ndarray:
    """Uniform random acquisition, independent of the surrogate.

    Args:
        surrogate: Unused.
        X_pool: Candidates, shape [N, D].
        state: Unused.
        rng: Seeded generator.
        params: Unused.

    Returns:
        Uniform random scores, shape [N].
    """
    return rng.random(X_pool.shape[0])


def _score_native(
    surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator, params: NativeParams
) -> np.ndarray:
    """Delegate to the model's own acquisition surface (end-to-end BO models).

    Args:
        surrogate: Fitted model that owns its query decision.
        X_pool: Candidates, shape [N, D].
        state: Unused.
        rng: Seeded generator, forwarded to the model.
        params: Unused.

    Returns:
        The model's preference per candidate, shape [N].

    Raises:
        NotImplementedError: For a plain surrogate with no native policy.
    """
    return surrogate.policy_scores(X_pool, rng)


def _bed_score(
    surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator, params: BEDParams, criterion: str
) -> np.ndarray:
    """Score the pool by one BED criterion; higher is better.

    The context is the loop's own: X = ``X_pool[observed_indices]`` (repeats kept) and y = ``state.fit_values`` (the
    surrogate's y space; ``observed_values`` without an online scaler). The fantasy engine conditions its own copy
    of the model on it, so the loop's surrogate is never refitted.

    **Flat context rule (declared):** with no observation, or when every observed y is equal, the predictive carries
    no information about where y varies, so every candidate scores 0 and ``select_argmax``'s random tie-break picks
    the query (a uniform draw).

    **GP closed form (user, 2026-12-01):** for a GP-family surrogate, ``eig`` / ``imse`` / ``epig`` are computed by
    :func:`~pfns4neurostim.models.fantasy.gp_closed_form` instead of the K-strata estimator
    (:func:`~pfns4neurostim.models.fantasy.uses_gp_closed_form`, the rule the cell identity also reads). The candidate
    subsample and the flat-context rule are unchanged, so the step generator draws the same candidates.

    Args:
        surrogate: Fitted surrogate (adapter) exposing ``fantasy_engine()``.
        X_pool: Candidates, shape [N, D]; also the IMSE integration sites and the EPIG targets.
        state: Loop state.
        rng: Step generator (draws the candidate subsample).
        params: BED parameters.
        criterion: One of :data:`BED_ACQUISITIONS`.

    Returns:
        Scores, shape [N]; -inf outside the candidate subsample. IMSE is returned negated.
    """
    X_pool = np.asarray(X_pool, dtype=np.float64)                    # [N, D]
    y = np.asarray(state.fit_values or state.observed_values, dtype=np.float64)   # [t]
    if y.size == 0 or float(np.ptp(y)) == 0.0:
        return np.zeros(len(X_pool))
    X = X_pool[np.asarray(state.observed_indices, dtype=int)]        # [t, D]
    n = int(params.n_candidates)
    chosen = np.sort(rng.choice(len(X_pool), size=n, replace=False)) if 0 < n < len(X_pool) else np.arange(len(X_pool))
    log = logging.getLogger(BED_LOGGER_NAME)
    timed = log.isEnabledFor(logging.INFO)
    torch = sys.modules.get("torch") if timed else None              # never imported here: only if a model loaded it
    cuda = torch is not None and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    engine = surrogate.fantasy_engine()
    engine.fit(X, y)
    cand = X_pool[chosen]                                            # [n, D]
    closed = uses_gp_closed_form(str(getattr(surrogate, "family", "")), criterion)
    if closed and not isinstance(engine, GPFrozenEngine):
        raise RuntimeError(f"{criterion}: a GP-family surrogate must score through GPFrozenEngine for the closed form, "
                           f"got {type(engine).__name__}.")
    if criterion == "max_variance":
        vals = predictive_variance(engine, cand, params.tail_measure)
    elif criterion == "max_entropy":
        vals = predictive_entropy(engine, cand, params.tail_measure)
    elif closed:
        vals = gp_closed_form(engine, criterion, cand, X_pool)
        if criterion == "imse":
            vals = -vals                                             # lower IMSE is better, as for the strata path
    elif criterion == "eig":
        vals = fantasy_eig(engine, cand, int(params.n_strata), params.tail_measure)
    elif criterion == "imse":
        vals = -fantasy_imse(engine, cand, X_pool, int(params.n_strata), params.tail_measure)
    elif criterion == "epig":
        vals = fantasy_epig(engine, cand, X_pool, int(params.n_strata), params.tail_measure)
    elif criterion == "eig_mixture":
        vals = fantasy_eig_mixture(engine, cand, int(params.n_strata), params.tail_measure)
    elif criterion == "imse_mixture":
        vals = fantasy_imse_mixture(engine, cand, X_pool, int(params.n_strata), params.tail_measure)
    else:
        raise ValueError(f"Unknown BED criterion {criterion!r}.")
    if timed:
        peak = f"{torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB GPU peak" if cuda else "no CUDA"
        k = ", closed form" if closed else (f", K = {int(params.n_strata)}" if criterion not in ("max_variance", "max_entropy")
                                            else "")
        log.info("%s step %d/%d: t = %d, %d candidate(s)%s, %.2f s on %s (%s), %s", criterion, state.step + 1,
                 state.n_steps, len(y), len(cand), k, time.perf_counter() - t_start, engine.name,
                 getattr(engine, "device_used", "n/a"), peak)
    out = np.full(len(X_pool), -np.inf)                              # [N]
    out[chosen] = vals
    return out


def _score_max_variance(surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator,
                        params: BEDParams) -> np.ndarray:
    """Predictive variance of y (BED site-local criterion)."""
    return _bed_score(surrogate, X_pool, state, rng, params, "max_variance")


def _score_max_entropy(surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator,
                       params: BEDParams) -> np.ndarray:
    """Predictive differential entropy of y on the raw y scale (BED site-local criterion)."""
    return _bed_score(surrogate, X_pool, state, rng, params, "max_entropy")


def _score_eig(surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator,
               params: BEDParams) -> np.ndarray:
    """EIG = I(y_x; y'_x) by the fantasy estimator (BED site-local criterion)."""
    return _bed_score(surrogate, X_pool, state, rng, params, "eig")


def _score_imse(surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator,
                params: BEDParams) -> np.ndarray:
    """Negative integrated predictive variance over the pool after a fantasy observation (BED integrated criterion)."""
    return _bed_score(surrogate, X_pool, state, rng, params, "imse")


def _score_epig(surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator,
                params: BEDParams) -> np.ndarray:
    """EPIG = mean over the pool of I(y_x; y_q) by the fantasy estimator (BED integrated criterion)."""
    return _bed_score(surrogate, X_pool, state, rng, params, "epig")


def _score_eig_mixture(surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator,
                       params: BEDParams) -> np.ndarray:
    """Replicate information from the fantasy mixture, never negative (BED site-local criterion, 2026-12-15)."""
    return _bed_score(surrogate, X_pool, state, rng, params, "eig_mixture")


def _score_imse_mixture(surrogate: Any, X_pool: np.ndarray, state: BOState, rng: np.random.Generator,
                        params: BEDParams) -> np.ndarray:
    """Variance over the pool explained by a fantasy observation (BED integrated criterion, 2026-12-15)."""
    return _bed_score(surrogate, X_pool, state, rng, params, "imse_mixture")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AcquisitionSpec:
    """Registry entry for one acquisition type.

    Attributes:
        name: Registry key, used as ``acquisition.type`` and as ``acq_type``.
        params_cls: Frozen dataclass of this type's parameters.
        score_fn: Scoring function.
        needs_joint: Whether it requires a surrogate with a joint posterior.
        needs_surrogate: Whether the surrogate is consulted at all.
        needs_native_policy: Whether the model must own its query decision
            (:class:`~pfns4neurostim.models.protocol.NativePolicy`); such a model serves
            only this type, and this type only such models.
        description: One line for help output and captions.
    """

    name: str
    params_cls: type[AcqParams]
    score_fn: Callable[..., np.ndarray]
    needs_joint: bool = False
    needs_surrogate: bool = True
    needs_native_policy: bool = False
    description: str = ""


ACQUISITION_REGISTRY: dict[str, AcquisitionSpec] = {
    "ei": AcquisitionSpec("ei", EIParams, _score_ei, description="Expected Improvement"),
    "pi": AcquisitionSpec("pi", PIParams, _score_pi, description="Probability of Improvement"),
    "ucb": AcquisitionSpec("ucb", UCBParams, _score_ucb, description="Upper Confidence Bound"),
    "ts_marginal": AcquisitionSpec(
        "ts_marginal",
        TSMarginalParams,
        _score_ts_marginal,
        description="Marginal Thompson sampling (GP and PFN headline)",
    ),
    "ts_joint": AcquisitionSpec(
        "ts_joint",
        TSJointParams,
        _score_ts_joint,
        needs_joint=True,
        description="Joint Thompson sampling (GP-only reference row)",
    ),
    "greedy": AcquisitionSpec("greedy", GreedyParams, _score_greedy, description="Pure exploitation"),
    "random": AcquisitionSpec(
        "random",
        RandomParams,
        _score_random,
        needs_surrogate=False,
        description="Uniform random acquisition",
    ),
    "native": AcquisitionSpec(
        "native",
        NativeParams,
        _score_native,
        needs_native_policy=True,
        description="The model's own acquisition rule (end-to-end BO models, e.g. PFNs4BO)",
    ),
    "max_variance": AcquisitionSpec("max_variance", BEDParams, _score_max_variance,
                                    description="BED: maximum predictive variance"),
    "max_entropy": AcquisitionSpec("max_entropy", BEDParams, _score_max_entropy,
                                   description="BED: maximum predictive entropy"),
    "eig": AcquisitionSpec("eig", BEDParams, _score_eig, description="BED: expected information gain I(y_x; y'_x)"),
    "imse": AcquisitionSpec("imse", BEDParams, _score_imse,
                            description="BED: minimum integrated predictive variance after a fantasy observation"),
    "epig": AcquisitionSpec("epig", BEDParams, _score_epig,
                            description="BED: expected predictive information gain about y over the pool"),
    "eig_mixture": AcquisitionSpec("eig_mixture", BEDParams, _score_eig_mixture,
                                   description="BED: replicate information I(y_x; y'_x), coherent mixture form"),
    "imse_mixture": AcquisitionSpec("imse_mixture", BEDParams, _score_imse_mixture,
                                    description="BED: maximum variance over the pool explained by a fantasy observation"),
}


def available_acquisitions() -> list[str]:
    """Return every registered acquisition type name, sorted."""
    return sorted(ACQUISITION_REGISTRY)


def build_acquisition(
    acq_type: str,
    params: dict[str, Any] | None = None,
    schedules: dict[str, Any] | None = None,
) -> tuple[AcquisitionSpec, AcqParams]:
    """Validate and instantiate an acquisition type with its parameters.

    Args:
        acq_type: Registered type name.
        params: Parameter values; unknown keys raise (P0.2).
        schedules: Per-parameter schedule specs; each key must be a parameter of
            this type.

    Returns:
        ``(spec, params_instance)``.

    Raises:
        KeyError: If the type is not registered.
        ValueError: If a parameter or schedule key is not declared by the type.
    """
    if acq_type not in ACQUISITION_REGISTRY:
        raise KeyError(
            f"Unknown acquisition type {acq_type!r}. Registered: {available_acquisitions()}."
        )
    spec = ACQUISITION_REGISTRY[acq_type]
    declared = {f.name for f in fields(spec.params_cls) if f.name != "schedules"}

    given = dict(params or {})
    unknown = set(given) - declared
    if unknown:
        raise ValueError(
            f"acquisition.params has key(s) {sorted(unknown)} which {acq_type!r} does "
            f"not declare; allowed: {sorted(declared)}."
        )

    sched_specs = dict(schedules or {})
    unknown_sched = set(sched_specs) - declared
    if unknown_sched:
        raise ValueError(
            f"acquisition.schedules has key(s) {sorted(unknown_sched)} which {acq_type!r} "
            f"does not declare; allowed: {sorted(declared)}."
        )
    built = {name: build_schedule(spec_) for name, spec_ in sched_specs.items()}
    return spec, spec.params_cls(schedules=built, **given)
