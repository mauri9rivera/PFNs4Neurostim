"""Forecast illustrations of the synthetic drift benchmark v2: refit times, contexts (no later trial), cohorts, tables."""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from pfns4neurostim.evaluation.cache import cell_key
from pfns4neurostim.experiments import drift_forecast_sessions as ds
from pfns4neurostim.experiments import drift_sessions_figures as figs
from pfns4neurostim.experiments import drift_sessions_illustration as di

import test_drift_forecast_sessions as fake
from test_drift_forecast import factory, fake_version

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "experiment" / "drift_sessions_illustration.yaml"
#: Three refits of the four fake sessions of 12 stimulations: T = 40 (draw00), so refits at 13, 27 and 40.
BLOCK: dict[str, Any] = {"n_refits": 3, "map_refits": [1, 3], "patients": {"null": 1, "swap": 1}, "n_top": 2, "n_random": 2,
                         "last_change": {"step": 2, "n_before": 2, "n_after": 5, "min_after": 2, "map_steps": [-2, 0, 1],
                                         "patients": {}}}
#: The same with the refits around the last change: origin 4 of 12 stimulations, horizon 4, so j = 0, 2, 4, 6, 8.
CHANGE_BLOCK: dict[str, Any] = {**BLOCK, "last_change": {**BLOCK["last_change"], "patients": {"swap": 1}}}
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


@pytest.fixture
def completed_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """draw00's swap runs from 38 to 41: after the first dense refit (36), complete at the last one (44)."""
    monkeypatch.setitem(fake.SWAP_EVENTS, "draw00", (38.0, 3.0, False))


def _stage1(cfg: ds.SessionsConfig) -> None:
    fake.run_fake(cfg, [])


def test_shipped_config_and_refit_times() -> None:
    cfg, block = di.load_illustration_config(str(CONFIG))
    assert cfg.rows == ["tabpfn_v2_5_t", "gp_drift_latest"] and cfg.raw["tag"] == "stage1"
    assert sum(block["patients"].values()) == 8 and block["map_refits"] == [2, 4, 6, 8]
    assert block["last_change"]["step"] == cfg.horizon == 64 and block["last_change"]["patients"] == {"swap": 3, "migration": 3}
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


@pytest.mark.parametrize("edit, match", [
    ({"map_steps": [-2, 2]}, "map_steps"), ({"map_steps": [1, 0]}, "map_steps"), ({"min_after": 7}, "min_after"),
    ({"patients": {"null": 1}}, "local events"), ({"extra": 1}, "needs exactly"),
])
def test_a_bad_last_change_block_is_refused(edit: dict[str, Any], match: str, tmp_path: Path) -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["base_config"] = str(CONFIG.parent / Path(raw["base_config"]).name)
    raw["illustration"]["last_change"].update(edit)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        di.load_illustration_config(str(tmp_path / "c.yaml"))


@pytest.mark.parametrize("onset, duration, edit, kept", [
    (38.0, 3.0, {}, True),
    (36.0, 3.0, {}, False),                                   # already begun at the first refit (36)
    (38.0, 7.0, {}, False),                                   # still running at the last one (44)
    (38.0, 3.0, {"min_after": 3}, False),                     # only two refits fit after the origin
    (38.0, 3.0, {"n_before": 3}, False),                      # the first refit would fall in the previous session
])
def test_last_change_patients_are_chosen_on_timing(
    cfg: ds.SessionsConfig, monkeypatch: pytest.MonkeyPatch, onset: float, duration: float, edit: dict[str, int], kept: bool
) -> None:
    monkeypatch.setitem(fake.SWAP_EVENTS, "draw00", (onset, duration, False))
    block = {**CHANGE_BLOCK, "last_change": {**CHANGE_BLOCK["last_change"], **edit}}
    if kept:
        channels = di.last_change_channels(cfg, block, fake.fake_series())
        assert [(c.condition, c.muscle, c.origin) for c in channels] == [("swap", "draw00", 4)]
        assert di.change_steps(channels[0], block["last_change"], fake.HORIZON) == [-2, -1, 0, 1, 2]
    else:
        with pytest.raises(ValueError, match="only 0 of 1"):
            di.last_change_channels(cfg, block, fake.fake_series())


def test_refits_around_the_last_change(cfg: ds.SessionsConfig, completed_event: None) -> None:
    _stage1(cfg)
    log: list[tuple[Any, ...]] = []
    _run(cfg, [])                                                                  # the uniform refits, cached from here on
    tdir = Path(cfg.run_dir) / "tables"
    def contents() -> dict[str, bytes]:                                            # gzip headers carry the write time
        return {p.name: gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes() for p in tdir.iterdir()}

    before = contents()
    _run(cfg, log, CHANGE_BLOCK)
    fits, preds = [c for c in log if c[0] == "fit"], [c for c in log if c[0] == "predict"]
    assert [int(p[3][-1]) for p in preds] == [36, 38, 42, 44] * 2                  # 40 is the Stage 1 cell, never refitted
    for (_, model, _, t, _), pred in zip(fits, preds):
        tau = int(pred[3][-1])
        first = 0 if model == "tabpfn_v2_5_t" else tau - fake.CAP
        assert np.array_equal(np.sort(t), np.arange(first, tau))                   # every trial before tau, none after
    after = contents()
    assert {name: after[name] for name in before} == before                        # the other tables are unchanged
    refits = pd.read_csv(tdir / "illustration_change_refits.csv")
    grid = pd.read_csv(tdir / "illustration_change_grid.csv.gz")
    assert len(refits) == 2 * 5 and len(grid) == len(refits) * fake.N_E
    assert refits.groupby("step")["t_origin"].unique().map(list).to_dict() == {-2: [36.0], -1: [38.0], 0: [40.0], 1: [42.0],
                                                                                  2: [44.0]}
    truth = fake.fake_series()["msynth_swap_shuffle"].truth["draw00"].reshape(-1, fake.N_E)
    for (_, t), g in grid.groupby(["row", "t_origin"]):
        assert np.allclose(g.sort_values("electrode")["truth"], truth[int(t)])
    stage1 = pd.read_csv(tdir / "grid.csv.gz", keep_default_na=False, na_values=[""])
    own = stage1[(stage1["condition"] == "swap") & (stage1["muscle"] == "draw00") & (stage1["history"] == 3)]
    for row, g in grid[grid["step"] == 0].groupby("row"):
        assert np.allclose(g["grid_mean"], own.loc[own["row"] == row, "grid_mean"])


def test_change_cells_never_collide_with_stage1(cfg: ds.SessionsConfig, completed_event: None) -> None:
    channels = di.last_change_channels(cfg, CHANGE_BLOCK, fake.fake_series())
    versions = {n: fake_version(cfg.row(n)["model"], cfg.row(n)["params"]) for n in cfg.rows}
    around, origin = di.enumerate_change_cells(cfg, CHANGE_BLOCK, channels, versions)
    stage1 = {cell_key(s.identity) for s in ds.enumerate_session_cells(cfg, channels, versions)}
    keys = [cell_key(s.identity) for specs in around.values() for s in specs]
    assert sorted(around) == [-2, -1, 1, 2] and len(set(keys)) == len(keys) == 2 * 4 and not set(keys) & stage1
    assert {cell_key(s.identity) for s in origin} <= stage1


def test_last_change_figure_data(cfg: ds.SessionsConfig, completed_event: None) -> None:
    _stage1(cfg)
    _run(cfg, [], CHANGE_BLOCK)
    channel = di.last_change_channels(cfg, CHANGE_BLOCK, fake.fake_series())[0]
    tables = figs.load_tables(cfg.run_dir, ("illustration_change_refits", "illustration_change_grid"))
    lc = figs._last_change(cfg, channel, CHANGE_BLOCK, *tables.values())
    assert lc.tau.tolist() == [36, 38, 40, 42, 44] and list(lc.shown) == [0, 2, 3, 4] and list(lc.maps) == ["tabpfn_v2_5_t",
                                                                                                            "gp_static"]
    series = channel.truth.reshape(-1, fake.N_E)
    assert np.allclose(lc.truth, series[36:45]) and lc.hits["t"].min() == 36 and lc.hits["t"].max() == 43
    assert lc.truth_followed[-1] == pytest.approx(1.0) and lc.truth_followed[37 - 36] == pytest.approx(0.0)   # before = 37
    change = series[44] - series[37]
    share = (lc.maps["gp_static"][1] - series[37]) @ change / (change @ change)
    assert lc.followed["gp_static"][1] == pytest.approx(share)
    with pytest.raises(ValueError, match="run the experiment first"):
        figs._last_change(cfg, channel, CHANGE_BLOCK, tables["illustration_change_refits"].query("step != 1"),
                          tables["illustration_change_grid"])
    with pytest.raises(ValueError, match="not the one that was forecast"):
        grid = tables["illustration_change_grid"]
        figs._last_change(cfg, channel, CHANGE_BLOCK, tables["illustration_change_refits"], grid.assign(truth=grid["truth"] + 1))
