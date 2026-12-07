"""The surrogate interface every model must satisfy, and an adapter that supplies it.

The acquisition layer talks to exactly three capabilities:

* ``fit(X, y)`` — condition on the observations so far.
* ``predict_marginals(X) -> (mean, std)`` — the per-site predictive marginals.
  Every surrogate has these; a PFN's come from its bar distribution, a GP's from
  its predictive posterior.
* ``sample_joint(X, rng, temperature) -> [N]`` — one draw from the **joint**
  posterior, keeping inter-site correlations. Only the GP family can do this:
  a PFN's query rows do not attend to each other, so it exposes marginals only
  (task #4 decision, 2026-09-17). ``supports_joint`` says which is which, and
  ``ts_joint`` raises a clear error rather than silently degrading to marginals.
* ``policy_scores(X, rng) -> [N]`` — **optional**, for *end-to-end BO models* that own
  their query decision (PFNs4BO): the model's own acquisition surface over the pool.
  ``has_native_policy`` says which models have it, and the ``native`` acquisition type
  delegates to it, so such a model runs through the same loop, mask, tie-break and
  bookkeeping as any surrogate + acquisition pair, with no model-specific branch.

:class:`SurrogateAdapter` wraps the legacy classes in ``src/models/regressors.py``
and presents this interface. It is the single seam between the new acquisition
code and the old model code; task #1 Step 3 moves the classes into ``models/gp/``
and ``models/pfn/`` and the adapter body shrinks to nothing.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = ["SurrogateModel", "NativePolicy", "LegacySurrogateModel", "SurrogateAdapter", "marginals"]


@runtime_checkable
class SurrogateModel(Protocol):
    """Structural interface required of every surrogate."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Condition the surrogate on observed data.

        Args:
            X: Observed coordinates, shape [n, D].
            y: Observed responses, shape [n].
        """
        ...

    def predict_marginals(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return predictive mean and standard deviation per candidate.

        Args:
            X: Candidate coordinates, shape [N, D].

        Returns:
            ``(mean, std)``, each shape [N].
        """
        ...

    @property
    def supports_joint(self) -> bool:
        """Whether :meth:`sample_joint` is available."""
        ...


@runtime_checkable
class NativePolicy(Protocol):
    """Optional capability of an end-to-end BO model: it scores the pool itself."""

    def policy_scores(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Score every candidate with the model's own acquisition rule.

        Called after :meth:`SurrogateModel.fit`, so the model already holds the context.

        Args:
            X: Candidate coordinates, shape [N, D].
            rng: Seeded generator, for models whose rule is stochastic.

        Returns:
            One value per candidate, shape [N]; higher is preferred.
        """
        ...


class SurrogateAdapter:
    """Presents a legacy surrogate through the :class:`SurrogateModel` interface.

    Args:
        model: A legacy surrogate exposing ``fit``/``predict`` and optionally
            ``predict_ts`` (joint) and ``predict_ts_marginal``.
        key: Canonical model key, for error messages.
        family: ``'pfn'``, ``'gp'`` or ``'baseline'``.
    """

    def __init__(self, model: Any, key: str, family: str) -> None:
        self._model = model
        self.key = key
        self.family = family

    # --- core interface -----------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Condition the wrapped model on observed data.

        Args:
            X: Observed coordinates, shape [n, D].
            y: Observed responses, shape [n].
        """
        self._model.fit(X, y)

    def fit_diagnostics(self) -> dict[str, float]:
        """Fit diagnostics of the wrapped model, or ``{}`` when it exposes none.

        Lets the tidy row record what a GP's marginal-likelihood fit converged to without the runner
        knowing which model family it is holding (added 2026-09-27).

        Returns:
            Scalar diagnostics; empty for a surrogate with no hyperparameters to report.
        """
        inner = getattr(self._model, "fit_diagnostics", None)
        return dict(inner()) if callable(inner) else {}

    def predict_marginals(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return predictive mean and standard deviation per candidate.

        Args:
            X: Candidate coordinates, shape [N, D].

        Returns:
            ``(mean, std)``, each shape [N], as float64 arrays.

        Raises:
            RuntimeError: If the model returns non-finite summaries.
        """
        mean, std = self._model.predict(X)
        mean = np.asarray(mean, dtype=np.float64)   # [N]
        std = np.asarray(std, dtype=np.float64)     # [N]
        if not (np.isfinite(mean).all() and np.isfinite(std).all()):
            raise RuntimeError(
                f"{self.key}.predict_marginals returned non-finite values "
                f"({int((~np.isfinite(mean)).sum())} in mean, "
                f"{int((~np.isfinite(std)).sum())} in std)."
            )
        return mean, std

    @property
    def has_bar_predictive(self) -> bool:
        """True when EI / PI / UCB are to be scored over the wrapped model's bar distribution (``acquisition_form == 'bars'``)."""
        return callable(getattr(self._model, "predict_bars", None)) and getattr(self._model, "acquisition_form", "moments") == "bars"

    def predict_bars(self, X: np.ndarray) -> tuple[Any, Any]:
        """Return the wrapped model's bar distribution at the candidates.

        Args:
            X: Candidate coordinates, shape [N, D].

        Returns:
            ``(criterion, logits)`` with logits of shape [N, bars].

        Raises:
            NotImplementedError: If the model has no bar predictive.
        """
        if not self.has_bar_predictive:
            raise NotImplementedError(f"{self.key!r} has no bar-distribution predictive.")
        return self._model.predict_bars(X)

    @property
    def raw_y(self) -> bool:
        """Whether the wrapped model fits raw responses (the reconstruction path then skips the online y scaler; the
        hbMEP Gamma comparators, 2026-12-02)."""
        return bool(getattr(self._model, "raw_y", False))

    def fantasy_engine(self) -> Any:
        """A new, unfitted fantasy engine for the BED criteria (:mod:`~pfns4neurostim.models.fantasy`).

        The engine conditions its own copy of the model, so scoring never refits the model this adapter wraps.

        Returns:
            :class:`~pfns4neurostim.models.fantasy.GPFrozenEngine` for a fitted stationary GP,
            :class:`~pfns4neurostim.models.fantasy.BatchedRefitEngine` for a one-estimator TabPFN (the deployed refit,
            batched), :class:`~pfns4neurostim.models.fantasy.RefitEngine` for another bar-predictive PFN.

        Raises:
            NotImplementedError: For a model without a fantasy engine.
        """
        from .fantasy import build_engine  # noqa: PLC0415

        return build_engine(self._model, self.family)

    @property
    def supports_joint(self) -> bool:
        """True for the GP family, whose posterior has a tractable joint draw."""
        return self.family == "gp" and hasattr(self._model, "predict_ts")

    # --- native policy (end-to-end BO models) --------------------------------
    @property
    def has_native_policy(self) -> bool:
        """True when the wrapped model owns its query decision (:class:`NativePolicy`)."""
        return isinstance(self._model, NativePolicy)

    def policy_scores(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Score every candidate with the wrapped model's own acquisition rule.

        Args:
            X: Candidate coordinates, shape [N, D].
            rng: Seeded generator.

        Returns:
            One value per candidate, shape [N]; higher is preferred.

        Raises:
            NotImplementedError: If the model has no native policy.
            RuntimeError: If the scores are non-finite or of the wrong length.
        """
        if not self.has_native_policy:
            raise NotImplementedError(
                f"Acquisition 'native' needs a model that owns its query decision; "
                f"{self.key!r} is a plain surrogate. Pair it with ei, ucb or ts_marginal."
            )
        scores = np.asarray(self._model.policy_scores(X, rng), dtype=np.float64)   # [N]
        if scores.shape != (X.shape[0],) or not np.isfinite(scores).all():
            raise RuntimeError(
                f"{self.key}.policy_scores must return {X.shape[0]} finite values, "
                f"got shape {scores.shape} with {int((~np.isfinite(scores)).sum())} non-finite."
            )
        return scores

    # --- Thompson sampling --------------------------------------------------
    def sample_marginal(self, X: np.ndarray, rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
        """Draw independent per-site samples from the predictive marginals.

        Uses the model's own sampler when it has one, and falls back to a Gaussian draw from
        ``predict_marginals`` otherwise. In order of preference: ``sample_marginal(X, rng, temperature)``
        (the external wrappers that invert a quantile function or sample a bar distribution: TabICL, Causilo,
        the bucketized classifiers), ``predict_ts_marginal`` (the GP family), ``predict_ts`` (TabPFN's bar
        distribution). Until 2026-10-03 only the last two were looked up, so the first group's own samplers
        were never called and their Thompson draws were Gaussian from (mean, std).

        Args:
            X: Candidate coordinates, shape [N, D].
            rng: Seeded generator.
            temperature: Variance scaling; 1.0 is the exact predictive spread.

        Returns:
            One sampled value per candidate, shape [N].

        Raises:
            ValueError: If ``temperature`` is not positive.
            RuntimeError: If the sampler returns non-finite values.
        """
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        own = getattr(self._model, "sample_marginal", None)
        native = getattr(self._model, "predict_ts_marginal", None)
        if native is None and self.family != "gp":
            # PFN surrogates expose per-site draws under the plain name.
            native = getattr(self._model, "predict_ts", None)
        if own is not None:
            samples = np.asarray(own(X, rng, temperature=temperature), dtype=np.float64)
        elif native is not None:
            samples = np.asarray(native(X, temperature=temperature), dtype=np.float64)
        else:
            mean, std = self.predict_marginals(X)
            samples = rng.normal(mean, np.sqrt(temperature) * std)
        if not np.isfinite(samples).all():
            raise RuntimeError(f"{self.key}.sample_marginal produced non-finite samples.")
        return samples

    def sample_joint(self, X: np.ndarray, rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
        """Draw one sample from the joint posterior over all candidates.

        Args:
            X: Candidate coordinates, shape [N, D].
            rng: Seeded generator (used to seed the model's torch generator).
            temperature: Variance scaling.

        Returns:
            One sampled function value per candidate, shape [N].

        Raises:
            NotImplementedError: If this surrogate has no joint posterior. PFNs
                land here by construction: their query rows do not attend to each
                other, so ``ts_joint`` is a GP-only reference row.
            ValueError: If ``temperature`` is not positive.
        """
        if not self.supports_joint:
            raise NotImplementedError(
                f"ts_joint requires a surrogate with a tractable joint posterior; "
                f"{self.key!r} (family {self.family!r}) exposes marginals only. "
                "PFN query rows do not attend to each other, so joint Thompson "
                "sampling is a GP-only reference row (task #4, 2026-09-17). "
                "Use acquisition type 'ts_marginal' for a symmetric comparison."
            )
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        import torch  # noqa: PLC0415 - only needed on the GP path

        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(rng.integers(0, 2**31 - 1)))
        samples = np.asarray(
            self._model.predict_ts(X, temperature=temperature, generator=generator),
            dtype=np.float64,
        )
        if not np.isfinite(samples).all():
            raise RuntimeError(f"{self.key}.sample_joint produced non-finite samples.")
        return samples

    # --- passthrough --------------------------------------------------------
    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Alias of :meth:`predict_marginals`, for code still using the old name."""
        return self.predict_marginals(X)

    @property
    def wrapped(self) -> Any:
        """The underlying legacy surrogate (for tests and diagnostics)."""
        return self._model

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SurrogateAdapter({self.key!r}, family={self.family!r})"


def marginals(surrogate: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Get predictive marginals from an adapter or a bare legacy surrogate.

    Args:
        surrogate: Adapter or legacy surrogate.
        X: Candidate coordinates, shape [N, D].

    Returns:
        ``(mean, std)``, each shape [N].
    """
    if hasattr(surrogate, "predict_marginals"):
        return surrogate.predict_marginals(X)
    mean, std = surrogate.predict(X)
    return np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)


# ---------------------------------------------------------------------------
# Legacy protocol (moved from src/models/regressors.py at task #1 Step 3)
# ---------------------------------------------------------------------------
# The pre-restructure loop checks a different surface: fit/predict plus the
# acquisition-specific predict_ucb / predict_ts / predict_ts_marginal. The new
# SurrogateModel above is narrower on purpose - acquisition lives in
# `pfns4neurostim.acquisition`, not on the model - so both are kept, with this
# one used only by `legacy_code.bo_loops`.

# ---------------------------------------------------------------------------
# SurrogateModel protocol — unified interface for all BO surrogate models
# ---------------------------------------------------------------------------

@runtime_checkable
class LegacySurrogateModel(Protocol):
    """Protocol for Bayesian optimisation surrogate models.

    Any surrogate (GP, vanilla TabPFN, finetuned TabPFN, LoRA TabPFN) must
    implement these two methods to be used with ``run_bo_loop()``.

    The ``predict_ucb`` method is optional: surrogates that implement native
    bar-distribution UCB (TabPFN variants) should override it; surrogates
    that do not (GP) will fall back to the ``mean + kappa * std`` formula
    computed by ``run_bo_loop`` from the ``predict`` return values.
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit or update the surrogate on observed data.

        For GP surrogates this trains kernel hyperparameters via marginal
        likelihood. For TabPFN surrogates this stores in-context examples
        (no gradient updates).

        Args:
            X: Feature matrix of observed points, shape [N, D].
            y: Response vector of observed targets, shape [N].
        """
        ...

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return predictive mean and standard deviation.

        Args:
            X: Query feature matrix, shape [M, D].

        Returns:
            Tuple of (mean, std), each shape [M].
        """
        ...

    def predict_ucb(
        self,
        X: np.ndarray,
        kappa: float,
        t: int,
        n_steps: int,
    ) -> np.ndarray:
        """Return UCB acquisition values for each candidate in X.

        Surrogates with native uncertainty representations (e.g. the TabPFN
        bar-distribution) should override this for a more accurate UCB.
        The default implementation (used by ``run_bo_loop`` when the surrogate
        does not override) computes ``mean + kappa * std``.

        Args:
            X: Candidate feature matrix, shape [M, D].
            kappa: Current UCB exploration coefficient.
            t: Current BO step index (0-indexed), used for annealing.
            n_steps: Total number of BO steps (``budget - n_init``).

        Returns:
            UCB values, shape [M].
        """
        ...

    def predict_ts(self, X: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Return one Thompson Sample value for each candidate in X.

        Draws a single function sample from the surrogate's predictive
        distribution.  For GP, this is an exact draw from the joint posterior
        MVN.  For TabPFN, this samples a bin from the temperature-scaled
        bar distribution at each candidate independently.

        Args:
            X: Candidate feature matrix, shape [M, D].
            temperature: Softmax temperature for bar-distribution sampling
                (TabPFN only).  ``1.0`` = exact predictive distribution;
                ``<1.0`` = sharper / greedier; ``>1.0`` = more uniform.
                Ignored for GP (posterior is uniquely determined by kernel).

        Returns:
            Thompson sample values, shape [M].
        """
        ...
