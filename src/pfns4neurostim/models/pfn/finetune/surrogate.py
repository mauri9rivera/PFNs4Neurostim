"""The finetuned TabPFN surrogate with the forgetting guard (finetuning plan, Risk 3).

A model finetuned on one-dimensional recruitment curves must never serve as a reconstruction or deployment row on two-
or three-dimensional tasks. :class:`OneDimensionalTabPFNSurrogate` refuses inputs with more than one feature at ``fit``
and at every ``predict*`` entry point, unless the run declares ``forgetting_probe: true`` (only the forgetting check,
plan Step 9, does).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ..tabpfn import TabPFNSurrogate

__all__ = ["OneDimensionalTabPFNSurrogate"]

#: Number of input features the finetuning prior covers.
SUPPORTED_N_FEATURES = 1


class OneDimensionalTabPFNSurrogate(TabPFNSurrogate):
    """``TabPFNSurrogate`` that refuses multi-feature inputs unless ``forgetting_probe`` is set.

    Args:
        model: A ``TabPFNRegressor`` carrying the finetuned weights.
        acquisition_form: ``'bars'`` or ``'moments'`` (as :class:`TabPFNSurrogate`).
        forgetting_probe: If True the guard is off, so the model can be run outside its finetuning prior.
        row: Registry name used in the error message.
    """

    def __init__(self, model: Any, acquisition_form: str = "bars", *, forgetting_probe: bool = False,
                 row: str = "tabpfn_v2_5_rcft") -> None:
        if not isinstance(forgetting_probe, bool):
            raise ValueError(f"{row}: forgetting_probe must be true or false, got {forgetting_probe!r}.")
        super().__init__(model, acquisition_form=acquisition_form)
        self.forgetting_probe = forgetting_probe
        self._row = row

    def _check_features(self, X: np.ndarray) -> None:
        """Raise unless ``X`` ([N, D]) has one feature or the forgetting probe is declared."""
        n_features = X.shape[1] if np.ndim(X) == 2 else SUPPORTED_N_FEATURES
        if n_features > SUPPORTED_N_FEATURES and not self.forgetting_probe:
            raise ValueError(
                f"{self._row} was finetuned on one-dimensional recruitment curves and refuses an input with "
                f"{n_features} features. Only the forgetting check may run it on multi-dimensional tasks: set "
                f"model_params.{self._row}.forgetting_probe: true (finetuning plan, Risk 3 and Step 9).")

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Guarded :meth:`TabPFNSurrogate.fit`."""
        self._check_features(X)
        super().fit(X, y)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Guarded :meth:`TabPFNSurrogate.predict`."""
        self._check_features(X)
        return super().predict(X)

    def predict_bars(self, X: np.ndarray) -> tuple[Any, torch.Tensor]:
        """Guarded :meth:`TabPFNSurrogate.predict_bars`."""
        self._check_features(X)
        return super().predict_bars(X)

    def predict_ucb(self, X: np.ndarray, kappa: float, t: int, n_steps: int) -> np.ndarray:
        """Guarded :meth:`TabPFNSurrogate.predict_ucb`."""
        self._check_features(X)
        return super().predict_ucb(X, kappa, t, n_steps)

    def predict_ts(self, X: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Guarded :meth:`TabPFNSurrogate.predict_ts`."""
        self._check_features(X)
        return super().predict_ts(X, temperature=temperature)
