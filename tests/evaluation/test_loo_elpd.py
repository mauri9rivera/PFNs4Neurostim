"""Leave-one-out ELPD (``evaluation/loo_elpd.py``): the refits leave the pulse out; sums, SEs and paired differences."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.evaluation import loo_elpd as L


def _task() -> ReconTask:
    return ReconTask(task_id="d/a", dataset="d", axes=("x",), X_sites=np.array([[0.0], [1.0], [2.0]]),
                     trials=(np.array([0.1, 0.2]), np.array([0.5]), np.array([1.0])), meta={}, labels={})


def test_loo_task_refits_without_the_scored_pulse(monkeypatch: pytest.MonkeyPatch) -> None:
    class Spy:
        fits: list[np.ndarray] = []

        def fit(self, X: np.ndarray, y: np.ndarray) -> None:
            assert len(X) == len(y) == 3
            self.fits.append(y)

    scored: list[float] = []

    def density(s: Spy, scaler: object, X: np.ndarray, y: np.ndarray, task_id: str, n: int) -> np.ndarray:
        scored.append(float(y[0]))
        return np.array([-1.0])

    monkeypatch.setattr(L, "raw_log_density", density)
    spy = Spy()
    out = L.loo_task(_task(), lambda: spy, "none", -20.0)
    assert scored == [0.1, 0.2, 0.5, 1.0]
    for y_out, y_fit in zip(scored, spy.fits):
        np.testing.assert_allclose(sorted([y_out, *y_fit]), [0.1, 0.2, 0.5, 1.0])
    assert out[["site", "trial"]].values.tolist() == [[0, 0], [0, 1], [1, 0], [2, 0]] and not out["floored"].any()


def _rows(lpd: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"task_id": ["a", "a", "b"], "site": [0, 1, 0], "trial": 0, "value": [1.0, 2.0, 3.0], "lpd": lpd})


def test_summarise_loo_sums_and_pairs() -> None:
    a, b = np.array([1.0, 2.0, 4.0]), np.array([0.0, 2.0, 3.0])
    out = L.summarise_loo({"b": _rows(list(b)).sample(frac=1, random_state=0), "a": _rows(list(a))}, ["b", "a"])
    assert out["model"].tolist() == ["a", "b"] and out["elpd"].tolist() == [7.0, 5.0]
    np.testing.assert_allclose(out["se"], [np.sqrt(3 * a.var(ddof=1)), np.sqrt(3 * b.var(ddof=1))])
    np.testing.assert_allclose(out["delta_se"], [0.0, np.sqrt(3 * (b - a).var(ddof=1))])
    assert out["delta"].tolist() == [0.0, -2.0] and set(out["n_curves"]) == {2}


def test_summarise_loo_rejects_different_pulses_and_non_finite_scores() -> None:
    with pytest.raises(ValueError, match="same pulses"):
        L.summarise_loo({"a": _rows([1, 2, 3]), "b": _rows([1, 2, 3]).iloc[:2]}, ["a", "b"])
    with pytest.raises(ValueError, match="non-finite"):
        L.summarise_loo({"a": _rows([1, np.inf, 3])}, ["a"])
