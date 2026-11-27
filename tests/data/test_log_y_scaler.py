"""LogYScaler (reconstruction log y modes, 2026-11-27): round trip, log-normal back-mapping, fail-fast, factory."""
from __future__ import annotations

import numpy as np
import pytest

from pfns4neurostim.data.preprocessing import (
    LOG_Y_MODES,
    RECON_Y_MODES,
    LogYScaler,
    OnlineYScaler,
    make_recon_y_scaler,
)


def test_transform_is_zscored_log() -> None:
    y = np.array([0.01, 0.1, 1.0, 10.0, 100.0])                   # [5], four decades
    z = LogYScaler("log").fit(y).transform(y)
    assert np.allclose(z.mean(), 0.0) and np.allclose(z.std(), 1.0)
    assert np.allclose(np.diff(z), np.diff(z)[0])                 # equal steps per decade


@pytest.mark.parametrize("mode", LOG_Y_MODES)
def test_zero_sd_round_trips(mode: str) -> None:
    y = np.array([0.02, 0.5, 3.0, 7.5])
    s = LogYScaler(mode).fit(y)
    point, sd = s.inverse_marginals(s.transform(y), np.zeros_like(y))
    assert np.allclose(point, y) and np.allclose(sd, 0.0)


def test_lognormal_moments() -> None:
    s = LogYScaler("log_mean").fit(np.array([1.0, np.e ** 2]))      # log y = {0, 2}: offset 1, scale 1
    mean, sd = s.inverse_marginals(np.array([0.0]), np.array([0.5]))
    mu, v = 1.0, 0.25
    assert np.isclose(mean[0], np.exp(mu + v / 2))
    assert np.isclose(sd[0], np.sqrt((np.exp(v) - 1) * np.exp(2 * mu + v)))
    median, sd_med = LogYScaler("log").fit(np.array([1.0, np.e ** 2])).inverse_marginals(np.array([0.0]),
                                                                                         np.array([0.5]))
    assert np.isclose(median[0], np.exp(mu)) and np.isclose(sd_med[0], sd[0])


def test_lognormal_mean_matches_monte_carlo() -> None:
    rng = np.random.default_rng(0)
    s = LogYScaler("log_mean").fit(np.array([0.1, 1.0, 10.0]))
    mean, sd = s.inverse_marginals(np.array([0.3]), np.array([0.4]))
    draws = s.offset + s.scale * rng.normal(0.3, 0.4, size=400_000)   # log units
    assert np.isclose(np.exp(draws).mean(), mean[0], rtol=1e-2)
    assert np.isclose(np.exp(draws).std(), sd[0], rtol=2e-2)


def test_constant_observations_keep_unit_scale() -> None:
    s = LogYScaler("log").fit(np.array([2.0, 2.0, 2.0]))
    assert s.scale == 1.0 and np.isclose(s.offset, np.log(2.0))


@pytest.mark.parametrize("bad", [np.array([1.0, 0.0]), np.array([1.0, -0.5])])
def test_non_positive_fails_fast(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        LogYScaler("log").fit(bad)


def test_non_finite_fails_fast() -> None:
    with pytest.raises(RuntimeError, match="non-finite"):
        LogYScaler("log").fit(np.array([1.0, np.nan]))


def test_factory() -> None:
    assert set(RECON_Y_MODES) == {"none", "minmax", "zscore", "log", "log_mean"}
    assert isinstance(make_recon_y_scaler("log"), LogYScaler)
    assert isinstance(make_recon_y_scaler("zscore"), OnlineYScaler)
    with pytest.raises(ValueError):
        make_recon_y_scaler("sqrt")
    with pytest.raises(ValueError):
        OnlineYScaler("log")                                         # the BO loop never accepts a log mode
