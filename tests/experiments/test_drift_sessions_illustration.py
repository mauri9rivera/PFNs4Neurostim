"""Forecast illustrations of the synthetic drift benchmark v2: refit times, contexts (no later trial), cohorts, tables."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.evaluation.cache import cell_key
from pfns4neurostim.experiments import drift_forecast_sessions as ds
from pfns4neurostim.experiments import drift_sessions_illustration as di

import test_drift_forecast_sessions as fake
from test_drift_forecast import factory, fake_version

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "experiment" / "drift_sessions_illustration.yaml"
#: Three refits of the four fake sessions of 12 stimulations: T = 40 (draw00), so refits at 13, 27 and 40.
BLOCK: dict[str, Any] = {"n_refits": 3, "map_refits": [1, 3], "patients": {"null": 1, "swap": 1}, "n_top": 2, "n_random": 2}
ROWS = ["tabpfn_v2_5_t", "gp_static_latest"]


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ds.SessionsConfig:
    """The fake Stage 1 config, restricted as :func:`di.load_illustration_config` does, on the stub generator."""
    monkeypatch.setattr(ds, "sessions_module", lambda: fake.STUB)
    monkeypatch.setattr(di, "sessions_module", lambda: fake.STUB)
    out = ds.load_sessions_config(fake.write_config(tmp_path))
    out.raw["run_models"], out.raw["implants"] = list(ROWS), ["msynth_null_shuffle", "msynth_swap_shuffle"]
    return out


def _run(cfg: ds.SessionsConfig, log: list[tuple[Any, ...]], block: dict[str, Any] = BLOCK, **kw: Any) -> str | None:
    return di.run(cfg, block, series=fake.fake_series(), build_model=factory(log), model_version=fake_version, **kw)


def _stage1(cfg: ds.SessionsConfig) -> None:
    fake.run_fake(cfg, [])


def test_shipped_config_and_refit_times() -> None:
    cfg, block = di.load_illustration_config(str(CONFIG))
    assert cfg.rows == ["tabpfn_v2_5_t", "gp_drift_latest"] and cfg.raw["tag"] == "stage1"
    assert sum(block["patients"].values()) == 8 and block["map_refits"] == [2, 4, 6, 8]
    n_stim, lo, hi = cfg.block["session_length"], *cfg.block["origin_range"]
    for j0 in range(lo, hi + 1):                              # no refit of any patient can cross a session's end
        taus = di.refit_times(16 * n_stim + j0, block["n_refits"])
        assert taus[-1] == 16 * n_stim + j0 and len(taus) == 8 and np.ptp(np.diff(taus)) <= 1
        assert all(t % n_stim + cfg.horizon <= n_stim for t in taus)


def test_no_later_trial_enters_a_refit(cfg: ds.SessionsConfig) -> None:
    _stage1(cfg)
    log: list[tuple[Any, ...]] = []
    _run(cfg, log)
    fits, preds = [c for c in log if c[0] == "fit"], [c for c in log if c[0] == "predict"]
    assert len(fits) == len(preds) == 2 * 2 * 2               # 2 patients x 2 models x 2 earlier refits, none for the last
    assert [c[1] for c in fits] == ["tabpfn_v2_5_t"] * 4 + ["gp_static"] * 4                       # models in config order
    for (_, model, _, t, _), (_, _, _, t_pred) in zip(fits, preds):
        tau = int(t_pred[-1])
        assert tau in (13, 27) and np.all(t_pred[fake.HORIZON:] == tau)                          # the grid is at tau
        first = 0 if model == "tabpfn_v2_5_t" else max(0, tau - fake.CAP)
        assert np.array_equal(np.sort(t), np.arange(first, tau))                                 # every trial before tau


def test_cohorts_separate_the_earlier_refits_from_stage1(cfg: ds.SessionsConfig) -> None:
    channels = di.illustrated_channels(cfg, BLOCK, fake.fake_series())
    versions = {n: fake_version(cfg.row(n)["model"], cfg.row(n)["params"]) for n in cfg.rows}
    earlier, last = di.enumerate_refit_cells(cfg, BLOCK, channels, versions)
    assert all(s.identity["data_cohort"].startswith(di.COHORT + ":") for s in earlier)
    stage1 = {cell_key(s.identity) for s in ds.enumerate_session_cells(cfg, channels, versions)}
    assert {cell_key(s.identity) for s in last} <= stage1
    assert not {cell_key(s.identity) for s in earlier} & stage1
    assert all(s.history == s.channel.target_session for s in earlier + last)


def test_controls_are_skipped(cfg: ds.SessionsConfig) -> None:
    channels = di.illustrated_channels(cfg, BLOCK, fake.fake_series())
    assert [(c.condition, c.muscle) for c in channels] == [("null", "draw00"), ("swap", "draw00")]
    with pytest.raises(ValueError, match="only 1 non-control"):                                  # draw02 is a control
        di.illustrated_channels(cfg, {**BLOCK, "patients": {"null": 1, "swap": 2}}, fake.fake_series())


def test_a_horizon_crossing_a_session_end_is_refused(cfg: ds.SessionsConfig) -> None:
    channel = di.illustrated_channels(cfg, BLOCK, fake.fake_series())[0]
    with pytest.raises(ValueError, match="change n_refits"):
        di.refit_channels(channel, 4, fake.HORIZON)                                              # tau = 10, 20, 30, 40


def test_tables_and_the_stage1_check(cfg: ds.SessionsConfig) -> None:
    with pytest.raises(RuntimeError, match="run Stage 1 first"):
        _run(cfg, [])
    _stage1(cfg)
    before = {p.name: p.read_bytes() for p in (Path(cfg.run_dir) / "tables").iterdir()}
    config = (Path(cfg.run_dir) / "config.yaml").read_bytes()
    _run(cfg, [])
    tdir = Path(cfg.run_dir) / "tables"
    assert all((tdir / name).read_bytes() == data for name, data in before.items())              # Stage 1 untouched
    assert (Path(cfg.run_dir) / "config.yaml").read_bytes() == config
    refits = pd.read_csv(tdir / "illustration_refits.csv", keep_default_na=False, na_values=[""])
    grid = pd.read_csv(tdir / "illustration_grid.csv.gz", keep_default_na=False, na_values=[""])
    assert len(refits) == 2 * 2 * 3 and len(grid) == len(refits) * fake.N_E
    assert refits.groupby("refit")["t_origin"].unique().map(list).to_dict() == {1: [13.0], 2: [27.0], 3: [40.0]}
    stage1 = pd.read_csv(tdir / "grid.csv.gz", keep_default_na=False, na_values=[""])
    with pytest.raises(ValueError, match="differs from the forecast"):
        stage1.assign(grid_mean=stage1["grid_mean"] + 1.0).to_csv(tdir / "grid.csv.gz", index=False)
        _run(cfg, [])


def test_trace_electrodes_are_deterministic_and_disjoint(cfg: ds.SessionsConfig) -> None:
    channel = di.illustrated_channels(cfg, BLOCK, fake.fake_series())[0]
    top, drawn = di.trace_electrodes(channel, 2, 2, seed=42)
    assert top == [5, 4]                                                                         # truth rises in electrode
    assert len(set(top + drawn)) == 4 and (top, drawn) == di.trace_electrodes(channel, 2, 2, seed=42)
    channel.truth[...] = 1.0
    assert di.trace_electrodes(channel, 2, 2, seed=42)[0] == [0, 1]                              # ties: the lower index
