"""The matched fast / slow tracking run (Hyp E, Step 18): series pairing, cell identity, share followed and delay."""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.data.synthetic_drift_tracking import TARGET_SESSION, SpeedSeries, build_speed_series
from pfns4neurostim.experiments import drift_tracking_speed as dt

CONFIG = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "experiment", "drift_tracking_speed.yaml")


@pytest.fixture(scope="module")
def loaded() -> tuple[Any, dict[str, Any], list[SpeedSeries]]:
    """The shipped config with one patient per operation, and its series."""
    os.chdir(os.path.join(os.path.dirname(__file__), "..", ".."))
    cfg, tracking = dt.load_tracking_config(CONFIG)
    small = {**tracking, "n_patients": 1}
    return cfg, small, build_speed_series(cfg.block, small, cfg.seed)


def test_run_directory_sits_inside_stage1(loaded: Any) -> None:
    cfg = loaded[0]
    assert cfg.run_dir.replace("\\", "/") == "output/neural-drift/drift-synthetic-sessions/forecast/stage1/tracking-speed"


def test_speeds_share_everything_but_the_duration(loaded: Any) -> None:
    _, tracking, series = loaded
    assert len(series) == len(tracking["operations"]) * len(tracking["durations"])
    for a, b in zip(series[::2], series[1::2]):
        assert (a.operation, a.muscle) == (b.operation, b.muscle) and a.duration < b.duration
        assert np.array_equal(a.trials["electrode"], b.trials["electrode"])
        assert np.array_equal(a.before, b.before) and np.array_equal(a.after, b.after)
        pre = a.trials["t"].to_numpy() <= a.onset
        assert np.array_equal(a.trials["y"].to_numpy()[pre], b.trials["y"].to_numpy()[pre])
        for s in (a, b):                                                        # the change ends inside the session
            assert np.allclose(s.truth[TARGET_SESSION, -1], s.after) and np.allclose(s.truth[0, 0], s.before)


def test_cells_carry_the_tracking_cohort_and_see_no_future(loaded: Any) -> None:
    cfg, tracking, series = loaded
    channels = dt.tracking_channels(series, dt._origins(tracking))
    versions = {name: "v" for name in cfg.rows}
    specs = dt.enumerate_session_cells(cfg, channels, versions, {c.implant: "tracking:x" for c in channels})
    assert len(specs) == len(channels) * len(cfg.rows) and not any(s.rule_binds for s in specs)
    assert {s.identity["data_cohort"] for s in specs} == {"tracking:x"}


def _grid(series: list[SpeedSeries], origins: list[int], lag: int) -> pd.DataFrame:
    """A model whose map is the true map ``lag`` stimulations earlier."""
    rows = []
    for s in series:
        flat = s.truth.reshape(-1, s.truth.shape[2])                            # [S * J, E]
        n_stim = s.truth.shape[1]
        for j0 in origins:
            t = TARGET_SESSION * n_stim + j0
            rows += [dict(implant=dt.implant_of(s.operation, s.speed), muscle=s.muscle, j0=j0, model="m", electrode=e,
                          grid_mean=flat[t - lag, e], truth=flat[t, e]) for e in range(flat.shape[1])]
    return pd.DataFrame(rows)


def test_share_followed_and_delay_recover_a_known_lag(loaded: Any) -> None:
    _, tracking, series = loaded
    origins = list(range(192, 897, 8))
    table = dt.tracking_table(_grid(series, origins, lag=0), series)
    assert np.allclose(table["followed"], table["truth_followed"]) and np.allclose(table["map_rmse_changed"], 0.0)
    assert table["truth_followed"].min() == pytest.approx(0.0, abs=1e-9)
    assert table["truth_followed"].max() == pytest.approx(1.0)
    lagged = dt.delay_table(dt.tracking_table(_grid(series, origins, lag=64), series), series)
    assert np.allclose(lagged["delay"], 64.0, atol=8.0)                         # one origin step


def test_never_following_has_no_delay(loaded: Any) -> None:
    _, tracking, series = loaded
    grid = _grid(series, dt._origins(tracking), lag=0)
    for s in series:
        row = (grid["implant"] == dt.implant_of(s.operation, s.speed)) & (grid["muscle"] == s.muscle)
        grid.loc[row, "grid_mean"] = s.before[grid.loc[row, "electrode"]]
    assert dt.delay_table(dt.tracking_table(grid, series), series)["delay"].isna().all()


def test_first_crossing() -> None:
    x = np.array([0.0, 10.0, 20.0])
    assert dt._first_crossing(x, np.array([0.0, 1.0, 1.0]), 0.5) == 5.0
    assert dt._first_crossing(x, np.array([0.6, 1.0, 1.0]), 0.5) == 0.0
    assert np.isnan(dt._first_crossing(x, np.array([0.0, 0.1, 0.2]), 0.5))
