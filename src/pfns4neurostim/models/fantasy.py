"""The model-agnostic fantasy primitive and the BED criteria built on it (Hyp D, task plan Step 9).

A **fantasy engine** conditions a model on the context D and answers two questions, both as a
:class:`~.predictive.SitePredictive`:

* ``predictive(Q)``: the predictive at sites Q given D;
* ``fantasize(x, ys, Q)``: for each value y_k in ``ys``, the predictive at Q after adding the one observation
  (x, y_k) to D.

The criteria below are written once over that interface, so every model family is scored by the same estimator
(research_design section 2, Hyp D; one-pager ``docs/ideas/bed-and-drift-exploration.md``), **with one exception since
2026-12-01 (user): a GP with frozen hyperparameters scores ``eig``, ``imse`` and ``epig`` in closed form**
(:func:`gp_closed_form`, :func:`uses_gp_closed_form`), with no K strata. For EIG and IMSE this changes no value (the
strata estimator is already exact for a frozen GP: its post-fantasy variance does not depend on the fantasy y); for
EPIG the GP gets the exact value, the K -> infinity limit of the strata estimator, while a bar-predictive model
(TabPFN, which has no joint covariance) keeps the K-strata estimate:

* ``max_variance`` / ``max_entropy``: the predictive variance / differential entropy of y at each candidate.
* ``eig``: EIG(x) = I(y_x; y'_x), the information an observation at x carries about a replicate at x::

      EIG(x) = H[y_x | D] - sum_k w_k H[y'_x | D + (x, y_k)]

  with (y_k, w_k) the K equal-mass strata of p(y_x | D). For a GP with frozen hyperparameters this equals the
  closed form 1/2 log(s_y^4 / (s_n^2 (s_y^2 + s_f^2))), s_y^2 = s_f^2 + s_n^2 (the Step 9 check).
  For a model whose predictions are **not** coherent under its own updates (a PFN refit from scratch) this is not an
  information quantity: EIG = JS + (H[y_x | D] - H[mixture]), JS the term below; the bracket has either sign
  (:func:`eig_components`). Kept so that the stored designs stay reproducible; new PFN designs use ``eig_mixture``.
* ``eig_mixture`` (2026-12-15): the same information from the K fantasy predictives alone::

      EIG_mix(x) = H[ sum_k w_k p(y'_x | D + (x, y_k)) ] - sum_k w_k H[ p(y'_x | D + (x, y_k)) ]

  a Jensen-Shannon divergence, so non-negative for any model: the mutual information of the joint
  p(y_x | D) p(y'_x | D + (x, y_x)), up to the strata quadrature. It is ``epig`` with the single target q = x, and
  equals ``eig`` (as K grows) for a coherent model such as the frozen GP.
* ``imse_mixture`` (2026-12-15): mean_q Var_k[ E(y_q | D + (x, y_k)) ], the variance of y that the observation explains;
  **higher is better**. For a coherent model the law of total variance makes it the prior variance minus ``imse``; for a
  PFN the two differ by mean_q (Var[y_q | D] - Var[mixture_q]), which varies with x.
* ``imse``: the predictive variance of y averaged over the integration sites Q after a fantasy observation at x,
  averaged over the strata; **lower is better**, so its acquisition score is the negative.
* ``epig``: expected predictive information gain (Smith et al. 2023, AISTATS; the in-context form of Frey 2026,
  arXiv 2611.07886, "EPIC", there for classification), the information an observation at x carries about y at
  each target site q, averaged over the targets Q::

      EPIG(x) = mean_q ( H[ sum_k w_k p(y_q | D + (x, y_k)) ] - sum_k w_k H[ p(y_q | D + (x, y_k)) ] )

  The first term is the entropy of the strata mixture (the pre-query predictive at q, as the strata see it). Each
  TabPFN refit rescales its own bar borders, so the K fantasy predictives share no buckets: both terms are computed
  on one numeric grid per target site (:data:`EPIG_GRID_POINTS` points over the components' mean +/-
  :data:`EPIG_GRID_HALF_WIDTH_SD` SD), so the grid's discretisation bias is common to both and largely cancels. For a
  GP with frozen hyperparameters it tends, as K grows, to the closed form mean_q -1/2 log(1 - rho_xq^2), rho_xq the
  predictive correlation of y_x and y_q.

Engines (both in the cell identity through the acquisition params):

* :class:`GPFrozenEngine`: a fitted :class:`~.gp.surrogates.GPSurrogate`; its hyperparameters stay frozen within
  the step (fitted on D by the loop, refitted between steps), the fantasy is the exact closed-form conditioning.
* :class:`RefitEngine`: a fresh copy of a bar-predictive surrogate (TabPFN) refitted on D + (x, y_k), the fantasy
  row appended last: the deployed update. The copy is made from the loop's surrogate, so seed, softmax
  temperature and ensemble size are the deployed ones, and the "before" entropy comes from a fresh fit on D by the
  same engine. The loop's surrogate is never refitted.

Both engines and the estimators read entropies on the raw y scale of the fit (``fit_values``), never comparing
values across models; only the ranking within a step is used.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from .predictive import BarSitePredictive, GaussianPredictive, SitePredictive

__all__ = ["FantasyEngine", "GPFrozenEngine", "RefitEngine", "BatchedRefitEngine", "build_engine", "predictive_variance",
           "predictive_entropy", "fantasy_eig", "fantasy_imse", "fantasy_epig", "fantasy_eig_mixture",
           "fantasy_imse_mixture", "eig_components", "gp_closed_form", "uses_gp_closed_form",
           "GP_CLOSED_FORM_CRITERIA", "GP_CLOSED_FORM_ESTIMATOR", "GP_CLOSED_FORM_UNUSED_PARAMS", "EPIG_GRID_POINTS",
           "EPIG_GRID_HALF_WIDTH_SD", "BED_LOGGER_NAME"]

#: Logger of the BED acquisition path. Silent unless an entry point attaches a handler (``--bed-log``): ``INFO`` = one
#: line per acquisition step, ``DEBUG`` = also one line per scored candidate of a fantasy criterion (2026-11-30, the
#: Narval GPU pilot timed out with no record of where its two hours went).
BED_LOGGER_NAME: str = "pfns4neurostim.bed"
LOGGER: logging.Logger = logging.getLogger(BED_LOGGER_NAME)

#: Grid points per target site of the numeric entropies of ``epig``.
EPIG_GRID_POINTS: int = 2049
#: Half-width of that grid, in predictive SDs beyond the extreme component means.
EPIG_GRID_HALF_WIDTH_SD: float = 8.0

#: BED criteria a GP-family surrogate scores in closed form instead of the K-strata estimator (user, 2026-12-01).
GP_CLOSED_FORM_CRITERIA: tuple[str, ...] = ("eig", "imse", "epig", "eig_mixture", "imse_mixture")
#: Cell-identity tag of that estimator; change it whenever :func:`gp_closed_form` changes a value.
GP_CLOSED_FORM_ESTIMATOR: str = "gp_closed_form_v1"
#: BED parameters the closed form does not read; they leave the cell identity of such a design, so a later change of
#: K or of the bar tail convention never re-keys a GP row.
GP_CLOSED_FORM_UNUSED_PARAMS: tuple[str, ...] = ("n_strata", "tail_measure")


def uses_gp_closed_form(family: str, criterion: str) -> bool:
    """Whether a design of ``criterion`` scored by a ``family`` surrogate uses :func:`gp_closed_form`.

    The one rule shared by the acquisition dispatch (``acquisition.registry``) and the cell identity
    (``experiments.bed_reconstruction``), so the two can never disagree.

    Args:
        family: Model family of the design's surrogate (``models.registry.ModelSpec.family``).
        criterion: BED acquisition type.

    Returns:
        True for a GP-family surrogate and a criterion in :data:`GP_CLOSED_FORM_CRITERIA`.
    """
    return family == "gp" and criterion in GP_CLOSED_FORM_CRITERIA


@runtime_checkable
class FantasyEngine(Protocol):
    """A model conditioned on a context, probed with one extra observation at a time."""

    name: str

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Condition on the context, shapes [t, D] and [t]."""
        ...

    def predictive(self, Q: np.ndarray) -> SitePredictive:
        """Predictive at ``Q`` [M, D] given the context."""
        ...

    def fantasize(self, x: np.ndarray, ys: np.ndarray, Q: np.ndarray) -> list[SitePredictive]:
        """One predictive at ``Q`` per value in ``ys`` [K], each after adding ``(x, ys[k])`` [D] to the context."""
        ...


class GPFrozenEngine:
    """Exact GP fantasies with the hyperparameters the surrogate was fitted with (frozen within the step).

    Args:
        gp: A fitted stationary :class:`~.gp.surrogates.GPSurrogate` (read-only: only ``predict_frozen`` is called).
        name: Engine name.
    """

    device_used: str = "cpu"               # closed form in NumPy / float64 (logging only)

    def __init__(self, gp: Any, name: str = "gp_frozen") -> None:
        self.gp = gp
        self.name = name
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Store the context D, shapes [t, D] and [t] (no model is fitted here)."""
        self._X = np.asarray(X, dtype=np.float64)                                  # [t, D]
        self._y = np.asarray(y, dtype=np.float64)                                  # [t]

    def _gaussian(self, Q: np.ndarray, X: np.ndarray, y: np.ndarray) -> GaussianPredictive:
        """GP predictive at ``Q`` conditioned on ``(X, y)`` with the surrogate's fitted hyperparameters."""
        mean, sd = self.gp.predict_frozen(np.asarray(Q, dtype=np.float64), X_train=X, y_train=y)   # [M], [M]
        return GaussianPredictive(mean, sd ** 2)

    def predictive(self, Q: np.ndarray) -> GaussianPredictive:
        """Closed-form GP predictive at ``Q`` [M, D] given D, frozen hyperparameters."""
        if self._X is None or self._y is None:
            raise RuntimeError("GPFrozenEngine.predictive called before fit.")
        return self._gaussian(Q, self._X, self._y)

    def fantasize(self, x: np.ndarray, ys: np.ndarray, Q: np.ndarray) -> list[SitePredictive]:
        """Closed-form predictive at ``Q`` after adding ``(x, ys[k])``, one per k (hyperparameters frozen)."""
        if self._X is None or self._y is None:
            raise RuntimeError("GPFrozenEngine.fantasize called before fit.")
        X = np.vstack([self._X, np.asarray(x, dtype=np.float64).reshape(1, -1)])  # [t + 1, D]
        return [self._gaussian(Q, X, np.append(self._y, float(yk))) for yk in np.atleast_1d(ys)]

    def latent_covariance(self, A: np.ndarray) -> np.ndarray:
        """Latent posterior covariance over ``A`` [M, D] given this engine's context, shape [M, M]."""
        if self._X is None or self._y is None:
            raise RuntimeError("GPFrozenEngine.latent_covariance called before fit.")
        return np.asarray(self.gp.posterior_covariance(np.asarray(A, dtype=np.float64), X_train=self._X,
                                                       y_train=self._y), dtype=np.float64)

    def noise_variance(self) -> float:
        """Observation-noise variance of the fitted GP (the y scale of the fit)."""
        return float(self.gp.hyperparameters()["noise"])


class RefitEngine:
    """Fantasies by refitting a fresh copy of the surrogate on D + (x, y_k), the fantasy row last.

    Args:
        make: Returns a fresh, unfitted surrogate configured exactly like the loop's (``fit`` + ``predict_bars``).
        name: Engine name.
    """

    def __init__(self, make: Callable[[], Any], name: str = "refit") -> None:
        self.make = make
        self.name = name
        self.device_used = "n/a"           # the regressor's configured device, after the first refit (logging only)
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Store the context D, shapes [t, D] and [t] (no model is fitted here)."""
        self._X = np.asarray(X, dtype=np.float64)                                  # [t, D]
        self._y = np.asarray(y, dtype=np.float64)                                  # [t]

    def _bars(self, X: np.ndarray, y: np.ndarray, Q: np.ndarray) -> BarSitePredictive:
        """Bar predictive at ``Q`` of a fresh surrogate fitted on ``(X, y)``."""
        model = self.make()
        model.fit(X, y)
        self.device_used = str(getattr(getattr(model, "_model", None), "device", "n/a"))
        criterion, logits = model.predict_bars(np.asarray(Q, dtype=np.float64))   # logits [M, bars]
        return BarSitePredictive(criterion, logits)

    def predictive(self, Q: np.ndarray) -> BarSitePredictive:
        """Bar predictive at ``Q`` [M, D] from a fresh fit on D (same engine as the fantasies)."""
        if self._X is None or self._y is None:
            raise RuntimeError("RefitEngine.predictive called before fit.")
        return self._bars(self._X, self._y, Q)

    def fantasize(self, x: np.ndarray, ys: np.ndarray, Q: np.ndarray) -> list[SitePredictive]:
        """Bar predictive at ``Q`` from a fresh fit on D + ``(x, ys[k])`` (fantasy row last), one per k."""
        if self._X is None or self._y is None:
            raise RuntimeError("RefitEngine.fantasize called before fit.")
        X = np.vstack([self._X, np.asarray(x, dtype=np.float64).reshape(1, -1)])  # [t + 1, D]
        return [self._bars(X, np.append(self._y, float(yk)), Q) for yk in np.atleast_1d(ys)]


#: Added to the y SD exactly as ``TabPFNRegressor.fit`` does (``y_train_std_ = std + 1e-20``, tabpfn 6.3.2).
TABPFN_STD_EPS: float = 1e-20


class BatchedRefitEngine:
    """The deployed TabPFN refit on D + (x, y_k), computed for every k of a candidate in ONE batched forward pass.

    Why it is the same update as :class:`RefitEngine` (2026-11-27). A refit on D + (x, y_k) (i) fits the feature
    preprocessing on the inputs D + x, which do not depend on y (checked on the deployed config: one estimator, no
    target transform), so it is the same for every k; (ii) standardises y with its mean and SD over D + y_k (+1e-20); and
    (iii) maps the bar borders by that affine transform. So the preprocessing is fitted once per candidate on D + x, the
    K standardised target vectors run as one batch through the network (:class:`~.pfn.tabpfn.FrozenTabPFN`), and each
    fantasy gets its own raw-scale borders. ``tests/models/test_fantasy.py`` checks it against :class:`RefitEngine`.

    Why it exists: a public-API refit costs ~0.17 s, all per-call overhead (measured 2026-11-27, RTX 3060 and CPU alike),
    and an EIG / IMSE / EPIG step needs K x candidates of them (1,664 on SPARC 9: ~5 min per step).

    Args:
        make_regressor: Returns an unfitted ``TabPFNRegressor`` configured exactly like the loop surrogate's.
        make_refit: Returns a fresh surrogate (``fit`` + ``predict_bars``) for the before-query predictive and for a
            context whose targets would all be equal (TabPFN fits a constant model there; the batch cannot).
        name: Engine name.
    """

    def __init__(self, make_regressor: Callable[[], Any], make_refit: Callable[[], Any],
                 name: str = "batched_refit") -> None:
        self.make_regressor = make_regressor
        self.reference = RefitEngine(make_refit, name="refit")
        self.name = name
        self.device_used = "n/a"           # the network's device, known after the first batched forward (logging only)
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Store the context D, shapes [t, D] and [t] (no model is fitted here)."""
        self._X = np.asarray(X, dtype=np.float64)                                  # [t, D]
        self._y = np.asarray(y, dtype=np.float64)                                  # [t]
        self.reference.fit(self._X, self._y)

    def predictive(self, Q: np.ndarray) -> BarSitePredictive:
        """Bar predictive at ``Q`` [M, D] from a public-API fit on D (one per step: no batching needed)."""
        if self._X is None:
            raise RuntimeError("BatchedRefitEngine.predictive called before fit.")
        out = self.reference.predictive(Q)
        if self.device_used == "n/a":      # before any batched forward, report the reference refit's device
            self.device_used = self.reference.device_used
        return out

    def fantasize(self, x: np.ndarray, ys: np.ndarray, Q: np.ndarray) -> list[SitePredictive]:
        """Bar predictive at ``Q`` after adding ``(x, ys[k])`` (fantasy row last), every k in one forward pass.

        Raises:
            RuntimeError: If called before fit, or if the fitted config has a target transform (then the fantasies would
                not share their preprocessing, and this engine would not reproduce the refit).
        """
        import torch  # noqa: PLC0415 - heavy import

        from .pfn.tabpfn import FrozenTabPFN  # noqa: PLC0415 - heavy import

        if self._X is None or self._y is None:
            raise RuntimeError("BatchedRefitEngine.fantasize called before fit.")
        ys = np.atleast_1d(np.asarray(ys, dtype=np.float64))                       # [K]
        X_aug = np.vstack([self._X, np.asarray(x, dtype=np.float64).reshape(1, -1)])   # [t + 1, D]
        Y = np.hstack([np.tile(self._y, (ys.size, 1)), ys[:, None]])               # [K, t + 1]
        if np.any(np.ptp(Y, axis=1) == 0.0):                                       # constant context: TabPFN's own path
            return self.reference.fantasize(x, ys, Q)
        frozen = FrozenTabPFN(regressor=self.make_regressor())
        frozen.fit(X_aug, Y[0])                                                    # features depend on X_aug only
        self.device_used = str(frozen.device)
        if frozen._member.config.target_transform is not None:                     # noqa: SLF001 - pinned internal
            raise RuntimeError("BatchedRefitEngine needs a config without a target transform; use RefitEngine.")
        mean = Y.mean(axis=1)                                                      # [K]
        std = Y.std(axis=1) + TABPFN_STD_EPS                                       # [K]
        Z = torch.as_tensor((Y - mean[:, None]) / std[:, None], dtype=torch.float32, device=frozen.device)  # [K, t+1]
        logp = frozen.forward(None, None, frozen.transform_x(np.asarray(Q, dtype=np.float64)), y_ctx=Z)  # [K, M, bars]
        from tabpfn.architectures.base.bar_distribution import FullSupportBarDistribution  # noqa: PLC0415

        zb = frozen._znorm_borders.detach().cpu().double()                         # noqa: SLF001 - [bars + 1]
        return [BarSitePredictive(FullSupportBarDistribution(zb * float(sd) + float(mu)).float(), logp[k].detach().cpu())
                for k, (mu, sd) in enumerate(zip(mean, std))]


def build_engine(model: Any, family: str) -> FantasyEngine:
    """The deployed fantasy engine of a surrogate: GP frozen for the GP family, refit for a bar-predictive model.

    Args:
        model: The wrapped surrogate (``SurrogateAdapter``'s model), fitted on D by the loop.
        family: ``'gp'`` or ``'pfn'``.

    Returns:
        An unfitted engine (call ``fit`` with the context).

    Raises:
        NotImplementedError: For a family or model without a fantasy engine (e.g. a deep-kernel GP, a baseline,
            or a PFN without a bar predictive).
    """
    own = getattr(model, "fantasy_engine", None)
    if callable(own):                      # a model that defines its own engine (e.g. the Boltzmann comparator)
        return own()
    if family == "gp" and callable(getattr(model, "predict_frozen", None)):
        model.hyperparameters()            # raises NotImplementedError for a non-stationary GP
        return GPFrozenEngine(model)
    if family == "pfn" and callable(getattr(model, "predict_bars", None)) and hasattr(model, "_model"):
        from sklearn.base import clone  # noqa: PLC0415

        template = model

        def make() -> Any:
            return type(template)(clone(template._model), acquisition_form=template.acquisition_form)

        def make_regressor() -> Any:
            return clone(template._model)

        # The deployed update, batched (2026-11-27); RefitEngine stays its reference (tests/models/test_fantasy.py).
        if int(getattr(template._model, "n_estimators", 0)) == 1:
            return BatchedRefitEngine(make_regressor, make)
        return RefitEngine(make)
    raise NotImplementedError(f"No fantasy engine for a {family!r} surrogate of type {type(model).__name__}.")


def _log_candidate(criterion: str, engine: FantasyEngine, i: int, n: int, n_strata: int, t0: float, t_start: float
                   ) -> None:
    """One DEBUG line after candidate ``i`` of ``n``: its own wall clock and the step's running total."""
    if LOGGER.isEnabledFor(logging.DEBUG):
        now = time.perf_counter()
        LOGGER.debug("%s candidate %d/%d: %.2f s (K = %d, %s, %s; %.1f s so far)", criterion, i + 1, n, now - t0,
                     n_strata, engine.name, getattr(engine, "device_used", "n/a"), now - t_start)


def predictive_variance(engine: FantasyEngine, X_cand: np.ndarray, tail_measure: str) -> np.ndarray:
    """Predictive variance of y at every candidate, shape [N]."""
    return np.asarray(engine.predictive(X_cand).variance(tail_measure), dtype=np.float64)


def predictive_entropy(engine: FantasyEngine, X_cand: np.ndarray, tail_measure: str) -> np.ndarray:
    """Differential entropy of y at every candidate (nats, raw y scale), shape [N]."""
    return np.asarray(engine.predictive(X_cand).entropy(tail_measure), dtype=np.float64)


def fantasy_eig(engine: FantasyEngine, X_cand: np.ndarray, n_strata: int, tail_measure: str) -> np.ndarray:
    """EIG(x) = H[y_x | D] - E_k H[y'_x | D + (x, y_k)] at every candidate (nats), shape [N].

    Args:
        engine: Fitted fantasy engine.
        X_cand: Candidates, shape [N, D].
        n_strata: K, the equal-mass strata of p(y_x | D).
        tail_measure: Tail convention of a bar predictive (ignored by a Gaussian one).

    Returns:
        EIG per candidate.

    Raises:
        RuntimeError: On a non-finite value.
    """
    X_cand = np.asarray(X_cand, dtype=np.float64)                                  # [N, D]
    base = engine.predictive(X_cand)
    h0 = np.asarray(base.entropy(tail_measure), dtype=np.float64)                  # [N]
    h1 = np.empty(len(X_cand))                                                     # [N]
    t_start = time.perf_counter()
    for i, x in enumerate(X_cand):
        t0 = time.perf_counter()
        ys, w = base.strata_nodes(i, int(n_strata), tail_measure)                   # [K], [K]
        post = engine.fantasize(x, ys, x[None, :])                                  # K predictives at x
        h1[i] = float(np.dot(w, [float(p.entropy(tail_measure)[0]) for p in post]))
        _log_candidate("eig", engine, i, len(X_cand), int(n_strata), t0, t_start)
    out = h0 - h1
    if not np.isfinite(out).all():
        raise RuntimeError(f"fantasy_eig: {int((~np.isfinite(out)).sum())} non-finite value(s).")
    return out


def fantasy_imse(engine: FantasyEngine, X_cand: np.ndarray, Q: np.ndarray, n_strata: int,
                 tail_measure: str) -> np.ndarray:
    """Integrated predictive variance over ``Q`` after a fantasy observation at each candidate, shape [N].

    IMSE(x) = E_k [ mean_q Var[y_q | D + (x, y_k)] ], with (y_k, w_k) the strata of p(y_x | D). Lower is better.

    Args:
        engine: Fitted fantasy engine.
        X_cand: Candidates, shape [N, D].
        Q: Integration sites, shape [M, D].
        n_strata: K.
        tail_measure: Tail convention of a bar predictive (ignored by a Gaussian one).

    Returns:
        IMSE per candidate.

    Raises:
        RuntimeError: On a non-finite value.
    """
    X_cand = np.asarray(X_cand, dtype=np.float64)                                  # [N, D]
    Q = np.asarray(Q, dtype=np.float64)                                            # [M, D]
    base = engine.predictive(X_cand)
    out = np.empty(len(X_cand))                                                    # [N]
    t_start = time.perf_counter()
    for i, x in enumerate(X_cand):
        t0 = time.perf_counter()
        ys, w = base.strata_nodes(i, int(n_strata), tail_measure)                   # [K], [K]
        post = engine.fantasize(x, ys, Q)
        out[i] = float(np.dot(w, [float(np.mean(p.variance(tail_measure))) for p in post]))
        _log_candidate("imse", engine, i, len(X_cand), int(n_strata), t0, t_start)
    if not np.isfinite(out).all():
        raise RuntimeError(f"fantasy_imse: {int((~np.isfinite(out)).sum())} non-finite value(s).")
    return out


def _grid_entropy(density: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Differential entropy -int f log f by the trapezoid rule along axis 0 of a per-site grid; f, y [G, M] -> [M]."""
    integrand = np.where(density > 0.0, density * np.log(np.where(density > 0.0, density, 1.0)), 0.0)   # [G, M]
    return -np.trapz(integrand, y, axis=0)


def _mixture_information(post: Sequence[SitePredictive], w: np.ndarray, tail_measure: str) -> np.ndarray:
    """H[sum_k w_k p_k] - sum_k w_k H[p_k] at every site (nats), both entropies on one grid per site.

    Args:
        post: The K fantasy predictives, each over the same M sites.
        w: Strata weights, shape [K].
        tail_measure: Tail convention of a bar predictive.

    Returns:
        The generalised Jensen-Shannon divergence per site, shape [M].

    Raises:
        RuntimeError: On a non-positive fantasy variance.
    """
    mom = [p.moments(tail_measure) for p in post]
    mean = np.stack([np.asarray(m, dtype=np.float64) for m, _ in mom])              # [K, M]
    var = np.stack([np.asarray(v, dtype=np.float64) for _, v in mom])               # [K, M]
    if not (var > 0.0).all():
        raise RuntimeError("_mixture_information: non-positive fantasy variance.")
    half = EPIG_GRID_HALF_WIDTH_SD * np.sqrt(var)                                   # [K, M]
    lo, hi = (mean - half).min(0), (mean + half).max(0)                             # [M], [M]
    y = lo[None, :] + (hi - lo)[None, :] * np.linspace(0.0, 1.0, EPIG_GRID_POINTS)[:, None]   # [G, M]
    dens = np.stack([p.density(y, tail_measure) for p in post])                     # [K, G, M]
    mix = np.tensordot(w, dens, axes=1)                                             # [G, M]
    return _grid_entropy(mix, y) - w @ np.stack([_grid_entropy(d, y) for d in dens])   # [M]


def eig_components(engine: FantasyEngine, X_cand: np.ndarray, n_strata: int, tail_measure: str
                   ) -> dict[str, np.ndarray]:
    """The exact split of ``eig`` into information and incoherence, and the description-length upper bracket.

    With q_0 the predictive of y_x on D, q_k the predictive of a replicate on D + (x, y_k) and m = sum_k w_k q_k:

    * ``eig`` = H[q_0] - sum_k w_k H[q_k] (the stored criterion);
    * ``eig_mixture`` = H[m] - sum_k w_k H[q_k] >= 0;
    * ``incoherence`` = ``eig`` - ``eig_mixture`` = H[q_0] - H[m], zero for a coherent model as K grows;
    * ``eig_dl`` = sum_k w_k log( q_k(y_k) / q_0(y_k) ), the model-side expectation of the description-length reward of
      Elmoznino et al. 2026 (arXiv 2606.19476, Eq. 4 with Eq. 6). For an exact Bayesian predictive their Theorem 4 and
      data processing give ``eig_mixture`` <= I(y_x; theta | D) <= ``eig_dl``; a PFN is not guaranteed to satisfy this.
      It is the one component allowed to be infinite or NaN: a log density ratio is undefined where a bar predictive
      puts exactly zero mass, which happens when a stratum mean falls in a gap of a multimodal predictive.

    Args:
        engine: Fitted fantasy engine.
        X_cand: Candidates, shape [N, D].
        n_strata: K.
        tail_measure: Tail convention of a bar predictive.

    Returns:
        The four quantities above in nats, each of shape [N].

    Raises:
        RuntimeError: On a non-finite value of any component but ``eig_dl``.
    """
    X_cand = np.asarray(X_cand, dtype=np.float64)                                  # [N, D]
    base = engine.predictive(X_cand)
    h0 = np.asarray(base.entropy(tail_measure), dtype=np.float64)                  # [N]
    out = {k: np.empty(len(X_cand)) for k in ("eig", "eig_mixture", "incoherence", "eig_dl")}
    nodes = [base.strata_nodes(i, int(n_strata), tail_measure) for i in range(len(X_cand))]
    y_nodes = np.stack([np.asarray(ys, dtype=np.float64) for ys, _ in nodes], axis=1)   # [K, N]
    with np.errstate(divide="ignore"):
        log_q0 = np.log(base.density(y_nodes, tail_measure))                       # [K, N], -inf at zero density
    for i, x in enumerate(X_cand):
        ys, w = y_nodes[:, i], np.asarray(nodes[i][1], dtype=np.float64)            # [K], [K]
        post = engine.fantasize(x, ys, x[None, :])                                  # K predictives at x
        out["eig"][i] = h0[i] - float(np.dot(w, [float(p.entropy(tail_measure)[0]) for p in post]))
        out["eig_mixture"][i] = float(_mixture_information(post, w, tail_measure)[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            log_qk = np.log([float(p.density(np.array([[yk]]), tail_measure)[0, 0]) for p, yk in zip(post, ys)])   # [K]
            out["eig_dl"][i] = float(np.dot(w, log_qk - log_q0[:, i]))
    out["incoherence"] = out["eig"] - out["eig_mixture"]
    for name, v in out.items():
        if name != "eig_dl" and not np.isfinite(v).all():
            raise RuntimeError(f"eig_components: {int((~np.isfinite(v)).sum())} non-finite {name} value(s).")
    return out


def fantasy_eig_mixture(engine: FantasyEngine, X_cand: np.ndarray, n_strata: int, tail_measure: str) -> np.ndarray:
    """Replicate information from the fantasy predictives alone, H[mixture] - mean H, shape [N]; never negative.

    Args:
        engine: Fitted fantasy engine.
        X_cand: Candidates, shape [N, D].
        n_strata: K.
        tail_measure: Tail convention of a bar predictive.

    Returns:
        EIG_mix per candidate (nats).

    Raises:
        RuntimeError: On a non-finite value or a non-positive fantasy variance.
    """
    X_cand = np.asarray(X_cand, dtype=np.float64)                                  # [N, D]
    base = engine.predictive(X_cand)
    out = np.empty(len(X_cand))                                                    # [N]
    t_start = time.perf_counter()
    for i, x in enumerate(X_cand):
        t0 = time.perf_counter()
        ys, w = base.strata_nodes(i, int(n_strata), tail_measure)                   # [K], [K]
        post = engine.fantasize(x, ys, x[None, :])                                  # K predictives at x
        out[i] = float(_mixture_information(post, np.asarray(w, dtype=np.float64), tail_measure)[0])
        _log_candidate("eig_mixture", engine, i, len(X_cand), int(n_strata), t0, t_start)
    if not np.isfinite(out).all():
        raise RuntimeError(f"fantasy_eig_mixture: {int((~np.isfinite(out)).sum())} non-finite value(s).")
    return out


def fantasy_imse_mixture(engine: FantasyEngine, X_cand: np.ndarray, Q: np.ndarray, n_strata: int,
                         tail_measure: str) -> np.ndarray:
    """Explained variance mean_q Var_k[E(y_q | D + (x, y_k))] at each candidate, shape [N]; **higher is better**.

    Args:
        engine: Fitted fantasy engine.
        X_cand: Candidates, shape [N, D].
        Q: Integration sites, shape [M, D].
        n_strata: K.
        tail_measure: Tail convention of a bar predictive.

    Returns:
        Explained variance per candidate, in squared y units.

    Raises:
        RuntimeError: On a non-finite value.
    """
    X_cand = np.asarray(X_cand, dtype=np.float64)                                  # [N, D]
    Q = np.asarray(Q, dtype=np.float64)                                            # [M, D]
    base = engine.predictive(X_cand)
    out = np.empty(len(X_cand))                                                    # [N]
    t_start = time.perf_counter()
    for i, x in enumerate(X_cand):
        t0 = time.perf_counter()
        ys, w = base.strata_nodes(i, int(n_strata), tail_measure)                   # [K], [K]
        w = np.asarray(w, dtype=np.float64)                                         # [K]
        mean = np.stack([np.asarray(p.moments(tail_measure)[0], dtype=np.float64)
                         for p in engine.fantasize(x, ys, Q)])                      # [K, M]
        out[i] = float(np.mean(w @ (mean - w @ mean) ** 2))
        _log_candidate("imse_mixture", engine, i, len(X_cand), int(n_strata), t0, t_start)
    if not np.isfinite(out).all():
        raise RuntimeError(f"fantasy_imse_mixture: {int((~np.isfinite(out)).sum())} non-finite value(s).")
    return out


def fantasy_epig(engine: FantasyEngine, X_cand: np.ndarray, Q: np.ndarray, n_strata: int,
                 tail_measure: str) -> np.ndarray:
    """EPIG(x) = mean_q I(y_x; y_q) by the fantasy estimator (module docstring, ``epig``), shape [N] (nats).

    Args:
        engine: Fitted fantasy engine.
        X_cand: Candidates, shape [N, D].
        Q: Target sites, shape [M, D].
        n_strata: K, the equal-mass strata of p(y_x | D).
        tail_measure: Tail convention of a bar predictive (ignored by a Gaussian one).

    Returns:
        EPIG per candidate.

    Raises:
        RuntimeError: On a non-finite value or a non-positive fantasy variance.
    """
    X_cand = np.asarray(X_cand, dtype=np.float64)                                  # [N, D]
    Q = np.asarray(Q, dtype=np.float64)                                            # [M, D]
    base = engine.predictive(X_cand)
    out = np.empty(len(X_cand))                                                    # [N]
    t_start = time.perf_counter()
    for i, x in enumerate(X_cand):
        t0 = time.perf_counter()
        ys, w = base.strata_nodes(i, int(n_strata), tail_measure)                   # [K], [K]
        w = np.asarray(w, dtype=np.float64)                                         # [K]
        post = engine.fantasize(x, ys, Q)                                           # K predictives at Q
        out[i] = float(np.mean(_mixture_information(post, w, tail_measure)))
        _log_candidate("epig", engine, i, len(X_cand), int(n_strata), t0, t_start)
    if not np.isfinite(out).all():
        raise RuntimeError(f"fantasy_epig: {int((~np.isfinite(out)).sum())} non-finite value(s).")
    return out


def gp_closed_form(engine: GPFrozenEngine, criterion: str, X_cand: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """EIG, IMSE or EPIG of a frozen-hyperparameter GP in closed form, shape [N] (user, 2026-12-01).

    With C the latent posterior covariance over ``[Q; X_cand]`` given the engine's context, s_n^2 the noise variance,
    s_f^2(x) = C_xx and s_y^2 = s_f^2 + s_n^2 (the module docstring's forms, checked in ``tests/models/test_fantasy.py``):

    * ``eig``:  1/2 log(s_y^4 / (s_n^2 (s_y^2 + s_f^2))) = I(y_x; y'_x), equal to :func:`fantasy_eig` at any K;
    * ``imse``: mean_q (C_qq - C_qx^2 / (C_xx + s_n^2)) + s_n^2, equal to :func:`fantasy_imse` at any K (lower is better;
      the acquisition negates it, as for the strata estimator);
    * ``epig``: mean_q -1/2 log(1 - rho_xq^2), rho_xq^2 = C_qx^2 / ((C_qq + s_n^2)(C_xx + s_n^2)), the limit of
      :func:`fantasy_epig` as K grows;
    * ``eig_mixture``: the same value as ``eig`` (a GP is coherent); ``imse_mixture``: mean_q C_qx^2 / (C_xx + s_n^2),
      the limits of their strata estimators as K grows (higher is better for both).

    Args:
        engine: Fitted :class:`GPFrozenEngine`.
        criterion: One of :data:`GP_CLOSED_FORM_CRITERIA`.
        X_cand: Candidates, shape [N, D].
        Q: Integration sites (``imse``) or targets (``epig``), shape [M, D]; unused by ``eig``.

    Returns:
        The criterion per candidate, in the units of the strata estimator.

    Raises:
        ValueError: For a criterion without a closed form here.
        RuntimeError: On a non-finite value or a non-positive variance.
    """
    if criterion not in GP_CLOSED_FORM_CRITERIA:
        raise ValueError(f"gp_closed_form: no closed form for {criterion!r}; expected one of {GP_CLOSED_FORM_CRITERIA}.")
    X_cand = np.asarray(X_cand, dtype=np.float64)                                  # [N, D]
    s_n2 = engine.noise_variance()
    if not s_n2 > 0.0:
        raise RuntimeError(f"gp_closed_form: non-positive noise variance {s_n2!r}.")
    if criterion in ("eig", "eig_mixture"):
        s_f2 = np.diag(engine.latent_covariance(X_cand))                           # [N] latent
        s_y2 = s_f2 + s_n2                                                         # [N] predictive
        out = 0.5 * np.log(s_y2 ** 2 / (s_n2 * (s_y2 + s_f2)))                     # [N]
    else:
        Q = np.asarray(Q, dtype=np.float64)                                        # [M, D]
        M = len(Q)
        C = engine.latent_covariance(np.vstack([Q, X_cand]))                       # [M + N, M + N]
        var = np.diag(C)                                                           # [M + N] latent
        c_qx = C[:M, M:]                                                           # [M, N]
        v_q, v_x = var[:M] + s_n2, var[M:] + s_n2                                  # [M], [N] predictive
        if not ((v_q > 0.0).all() and (v_x > 0.0).all()):
            raise RuntimeError("gp_closed_form: non-positive predictive variance.")
        if criterion == "imse":
            out = np.mean(var[:M, None] - c_qx ** 2 / v_x[None, :], axis=0) + s_n2  # [N]
        elif criterion == "imse_mixture":
            out = np.mean(c_qx ** 2 / v_x[None, :], axis=0)                        # [N]
        else:
            rho2 = c_qx ** 2 / (v_q[:, None] * v_x[None, :])                       # [M, N]
            out = np.mean(-0.5 * np.log1p(-rho2), axis=0)                          # [N]
    if not np.isfinite(out).all():
        raise RuntimeError(f"gp_closed_form ({criterion}): {int((~np.isfinite(out)).sum())} non-finite value(s).")
    return out
