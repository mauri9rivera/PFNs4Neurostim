"""Separable product baseline: recovery, unseen-level filling, flat axis, scale equivariance, floor rule, registry."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from pfns4neurostim.models.baselines.separable_product import SeparableProductSurrogate
from pfns4neurostim.models.registry import MODEL_REGISTRY, build_surrogate, model_version


def _grid(levels: tuple[int, ...] = (6, 5, 4)) -> np.ndarray:
    """Full factorial grid on the unit cube, shape [prod(levels), len(levels)]."""
    axes = [np.linspace(0.0, 1.0, n) for n in levels]
    return np.asarray(list(itertools.product(*axes)))                    # [S, A]


def _truth(X: np.ndarray) -> np.ndarray:
    """A product of smooth 1-D curves (additive in log y)."""
    return np.exp(0.8 * X[:, 0] + 1.5 * X[:, 1] * (1.0 - X[:, 1]) - 0.5 * X[:, 2])   # [S]


def test_recovers_a_noise_free_product_on_all_sites() -> None:
    X = _grid()
    y = _truth(X)
    model = SeparableProductSurrogate(back_transform="median")
    model.fit(X, y)
    mean, std = model.predict(X)
    assert np.max(np.abs(np.log(mean) - np.log(y))) < 0.05
    assert np.all(std > 0) and np.isfinite(std).all()


def test_fills_a_level_never_observed_by_interpolation() -> None:
    X = _grid()
    y = _truth(X)
    keep = ~np.isclose(X[:, 1], 0.5)                                     # drop the whole middle level of axis 1
    model = SeparableProductSurrogate(back_transform="median")
    model.fit(X[keep], y[keep])
    mean, _ = model.predict(X)
    unseen = ~keep
    assert np.max(np.abs(np.log(mean[unseen]) - np.log(y[unseen]))) < 0.15


def test_single_observed_level_gives_a_flat_curve_on_that_axis() -> None:
    X = _grid()
    y = _truth(X)
    keep = np.isclose(X[:, 0], 0.0)                                      # one level of axis 0 only
    model = SeparableProductSurrogate(back_transform="median")
    model.fit(X[keep], y[keep])
    mean, _ = model.predict(X)
    for lvl in np.unique(X[:, 0]):
        assert np.allclose(np.log(mean[np.isclose(X[:, 0], lvl)]), np.log(mean[np.isclose(X[:, 0], 0.0)]), atol=1e-2)


def test_equivariant_to_a_positive_rescaling_of_y() -> None:
    X = _grid()
    y = _truth(X) * (1.0 + 0.1 * np.sin(np.arange(X.shape[0])))
    a, b = SeparableProductSurrogate(), SeparableProductSurrogate()
    a.fit(X, y)
    b.fit(X, 1e-4 * y)
    ma, sa = a.predict(X)
    mb, sb = b.predict(X)
    assert np.allclose(1e-4 * ma, mb, rtol=1e-6) and np.allclose(1e-4 * sa, sb, rtol=1e-6)


def test_floor_rule_makes_non_positive_responses_finite_and_a_non_positive_maximum_raises() -> None:
    X = _grid()
    y = _truth(X)
    y[::7] = 0.0
    y[3] = -1.0
    model = SeparableProductSurrogate(floor_fraction=1e-3)
    model.fit(X, y)
    mean, std = model.predict(X)
    assert np.isfinite(mean).all() and np.isfinite(std).all() and np.all(mean > 0)
    with pytest.raises(ValueError, match="positive maximum"):
        model.fit(X, -np.abs(y) - 1.0)


def test_back_transform_lognormal_mean_exceeds_median_and_validation() -> None:
    X = _grid()
    y = _truth(X) * np.exp(0.3 * np.random.default_rng(0).standard_normal(X.shape[0]))
    med, mean_model = SeparableProductSurrogate(back_transform="median"), SeparableProductSurrogate()
    med.fit(X, y)
    mean_model.fit(X, y)
    assert np.all(mean_model.predict(X)[0] > med.predict(X)[0])
    with pytest.raises(ValueError):
        SeparableProductSurrogate(back_transform="mode")
    with pytest.raises(ValueError):
        SeparableProductSurrogate(n_nodes=2)
    with pytest.raises(RuntimeError, match="before fit"):
        SeparableProductSurrogate().predict(X)


def test_batch_invariant_prediction_and_registry_entry() -> None:
    X = _grid()
    y = _truth(X)
    model = build_surrogate("separable_product")
    model.fit(X[::2], y[::2])
    full, _ = model.predict_marginals(X)
    sub, _ = model.predict_marginals(X[:10])
    assert np.allclose(full[:10], sub)
    assert model.raw_y is True and model.family == "baseline"
    assert "separable product" in model_version("separable_product") and MODEL_REGISTRY["separable_product"].supports == ("random",)
    d = model.fit_diagnostics()
    assert d["separable_sigma_log"] > 0 and d["separable_edf"] > 1
