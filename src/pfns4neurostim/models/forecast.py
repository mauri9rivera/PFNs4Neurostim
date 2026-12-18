"""Forecasting interface for the drift track (Hyp E, task-plan Steps 3-4).

The shared contract between the drift forecasters (``models/drift.py``, Step 3) and the rolling-origin forecast
experiment (``experiments/drift_forecast.py``, Step 4). Neither side imports the other's internals; both import only
this module. It defines no model and no score.

Inputs of every forecaster, for one EMG channel (implant x muscle):

- ``X``: electrode positions MinMax-scaled over the **full** electrode grid (known before any trial, so causal),
  shape [N, 2], in [0, 1].
- ``t``: the stimulation delivery index ``j`` (0, 1, 2, ...), float, shape [N] (log 2026-11-28; the sweep index
  until then); in the multi-session synthetic harness (``experiments/drift_forecast_sessions.py``) the cumulative
  stimulation index ``tau = s * J + j`` (no clock, 2026-12-18). Never rescaled by the caller: each model owns its
  time encoding.
- ``y``: the response on the raw-EMG scale, shape [N]. Each model owns its own y transform, which must be causal
  (fitted on the context only) and inverted before the predictive is returned.

The predictive is the distribution of a **new observation** (observation noise included), on the raw-EMG scale.

Construction (implemented in ``models/drift.py``)::

    build_drift_model(key: str, *, device: str, seed: int, params: Mapping[str, Any]) -> DriftForecaster
    drift_model_version(key: str, params: Mapping[str, Any]) -> str

``key`` is one of :data:`DRIFT_MODEL_KEYS`; ``params`` holds that model's settings from the experiment config (an
unknown key raises). The experiment imports ``models.drift`` lazily, so it can be tested against fakes.
"""
from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

__all__ = ["DRIFT_MODEL_KEYS", "DRIFT_PREDICTIVE_KIND", "ForecastPredictive", "DriftForecaster", "PredictiveKind"]

PredictiveKind = Literal["bars", "gaussian"]

#: Every drift forecaster (logs 2026-11-25, 2026-11-28). ``tabpfn_v2_5_t`` / ``tabpfn_v2_5``: TabPFN-2.5 with / without
#: t; ``tabpfn_recency``: TabPFN-2.5 without t on the last stimulations only; ``gp_static`` / ``gp_drift`` /
#: ``gp_forget``: the neural_drift package GP with no time / an additive Matern-5/2 time term / a Matern-1/2 forgetting
#: kernel; ``persistence``: each electrode's last hits shrunk to the recent mean (a reference forecast);
#: ``gp_periodic_fixed`` / ``gp_periodic_learned``: the forgetting kernel times a periodic kernel in t, period fixed
#: (one session) or learned (synthetic drift v2, 2026-12-17; appended so no existing order moves).
DRIFT_MODEL_KEYS: tuple[str, ...] = (
    "tabpfn_v2_5_t", "tabpfn_v2_5", "tabpfn_recency", "gp_static", "gp_drift", "gp_forget", "persistence",
    "gp_periodic_fixed", "gp_periodic_learned",
)

#: Predictive family of each forecaster. A Gaussian predictive is fully described by its mean and SD, so its quantiles
#: are derived from those; a bar predictive is not, so the experiment stores the quantiles it needs (2026-11-26).
DRIFT_PREDICTIVE_KIND: dict[str, PredictiveKind] = {
    "tabpfn_v2_5_t": "bars", "tabpfn_v2_5": "bars", "tabpfn_recency": "bars",
    "gp_static": "gaussian", "gp_drift": "gaussian", "gp_forget": "gaussian", "persistence": "gaussian",
    "gp_periodic_fixed": "gaussian", "gp_periodic_learned": "gaussian",
}


@runtime_checkable
class ForecastPredictive(Protocol):
    """Predictive distribution at M query points, raw-EMG scale."""

    kind: PredictiveKind

    @property
    def mean(self) -> np.ndarray:
        """Predictive mean, shape [M]."""
        ...

    @property
    def sd(self) -> np.ndarray:
        """Predictive standard deviation, shape [M]."""
        ...

    def cdf(self, ys: np.ndarray) -> np.ndarray:
        """``P(Y_m <= ys)``.

        Args:
            ys: Evaluation points, shape [G] (shared by every query point) or [M, G] (one row per point).

        Returns:
            float64, shape [M, G], non-decreasing along G. For ``kind == 'bars'`` this is tail convention A
            (uniform mass inside the interior buckets, half-normal outer buckets: TabPFN's own density).
        """
        ...

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Quantiles at levels ``u`` in (0, 1).

        Args:
            u: Levels, shape [L].

        Returns:
            float64, shape [M, L].
        """
        ...

    def in_outer_bucket(self, y: np.ndarray) -> np.ndarray:
        """Whether each observation falls in an outer (tail) bucket of its predictive.

        Args:
            y: One observation per query point, shape [M].

        Returns:
            bool, shape [M]; all ``False`` for ``kind == 'gaussian'``.
        """
        ...


@runtime_checkable
class DriftForecaster(Protocol):
    """A model that forecasts the next stimulations of one channel from the stimulations seen so far."""

    #: Registry key (e.g. ``'tabpfn_v2_5_t'``), written to every result row.
    key: str
    #: Version string (P0.1), written to every result row and to the cell identity.
    version: str

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        """Condition on the context.

        Args:
            X: Electrode positions in [0, 1], shape [N, 2].
            t: Stimulation index, shape [N].
            y: Raw-EMG responses, shape [N].
        """
        ...

    def predict(self, X: np.ndarray, t: np.ndarray) -> ForecastPredictive:
        """Predictive of a new observation at each query point.

        Args:
            X: Electrode positions in [0, 1], shape [M, 2].
            t: Stimulation index of each query, shape [M].

        Returns:
            The predictive at the M points.
        """
        ...

    def fit_diagnostics(self) -> dict[str, Any]:
        """Scalar diagnostics of the last fit (empty for models without a fit), JSON-serialisable."""
        ...
