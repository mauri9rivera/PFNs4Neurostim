"""Multi-session synthetic drift forecast (synthetic drift v2, Step 18 Stage 1): cells, context rules, identities, tables.

A hand-built fake ``SyntheticSessionSeries`` and a stubbed generator module (cohort and condition helpers), with the fake
forecasters of ``test_drift_forecast.py``: nothing here depends on ``data/synthetic_drift_sessions.py`` or on a real model.
The first tests pin the cell identities of the single-session harness (v1 synthetic and spinal), which the shared
``fit_and_score`` refactor of 2026-12-17 must leave byte-identical.
"""
from __future__ import annotations

import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from pfns4neurostim.evaluation.cache import cell_key
from pfns4neurostim.experiments import drift_forecast as df_mod
from pfns4neurostim.experiments import drift_forecast_sessions as ds

import test_drift_forecast as v1
import test_drift_forecast_synthetic as v1s
from test_drift_forecast import GRID, factory, fake_version
from test_drift_forecast_synthetic import FakeNoise

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "experiment" / "drift_forecast_sessions_synthetic.yaml"

# --------------------------------------------------------------------------------------------- v1 identity pins
#: Models of the pinned v1 cells (fake params, so the pin does not move with the real defaults).
PIN_MODELS = {"tabpfn_v2_5_t": {"bias": 0.0}, "gp_drift": {"bias": 0.5}}
#: ``cell_key`` of the first two cells (origin 2) of the v1 fixtures, computed on the code before 2026-12-17.
PINNED_SPINAL = [("tabpfn_v2_5_t", 2, "bfef1ac9c3af"), ("gp_drift", 2, "855c133502c1")]
PINNED_SYNTHETIC = [("tabpfn_v2_5_t", 2, "4ecbfb74e485"), ("gp_drift", 2, "499da84c3755")]
#: ``cell_key`` of the real version strings of the seven v1 rows at the params of both v1 configs (tabpfn 6.3.2).
PINNED_VERSIONS = "95c2728c536f"


def _pinned_cells(cfg: df_mod.DriftForecastConfig, channels: list[df_mod.ChannelData]) -> list[tuple[str, int, str]]:
    cfg.raw["models"], cfg.raw["run_models"] = PIN_MODELS, None
    specs = df_mod.enumerate_cells(cfg, channels, {m: fake_version(m, p) for m, p in PIN_MODELS.items()})
    return [(s.model, s.origin, cell_key(s.identity)) for s in specs[:2]]


def test_v1_spinal_cell_identity_is_pinned(tmp_path: Path) -> None:
    cfg = df_mod.load_drift_forecast_config(v1.write_config(tmp_path))
    channels = df_mod.build_channels(v1.sessions()["synthA"], ["m0"], v1.WINDOW)
    assert _pinned_cells(cfg, channels) == PINNED_SPINAL


def test_v1_synthetic_cell_identity_is_pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(df_mod, "synthetic_module", lambda: types.SimpleNamespace(**v1s.STUB_GENERATOR))
    cfg = df_mod.load_drift_forecast_config(v1s.write_synthetic_config(tmp_path))
    channels = df_mod.build_channels(v1s.synthetic_sessions()[v1s.IMPLANTS[0]], ["draw00"], v1.WINDOW)
    assert _pinned_cells(cfg, channels) == PINNED_SYNTHETIC


def test_v1_model_versions_are_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    from pfns4neurostim.models import drift as dm

    monkeypatch.setattr(dm, "_tabpfn_installed_version", lambda: "6.3.2")
    for name in ("drift_forecast_spinal.yaml", "drift_forecast_synthetic.yaml"):
        raw = yaml.safe_load((REPO / "configs" / "experiment" / name).read_text(encoding="utf-8"))
        assert cell_key({k: dm.drift_model_version(k, p) for k, p in raw["models"].items()}) == PINNED_VERSIONS, name


# ---------------------------------------------------------------------------------------------------------- fakes
N_S, N_J = 4, 12                  # sessions x stimulations
N_E = GRID.shape[0]               # 6 electrodes
SPACING, DURATION = 24.0, 1.0
CAP = 20
DRAWS = ("draw00", "draw02")      # a gap, as the generator keeps original draw indices
IMPLANTS = ("msynth_null_shuffle", "msynth_trend_shuffle")
BLOCK = {"n_sessions": N_S, "session_length": N_J, "marker": 1,
         "conditions": {"null": {"type": "null"}, "trend": {"type": "trend"}}}
FAKE_COHORT = "fake-sessions-1"


def _condition_of(implant: str, block: dict[str, Any]) -> str:
    return implant.split("_")[1]


def _condition_block(block: dict[str, Any], condition: str) -> dict[str, Any]:
    return {**{k: v for k, v in block.items() if k != "conditions"}, "condition": block["conditions"][condition]}


STUB = types.SimpleNamespace(COHORT=FAKE_COHORT, condition_of=_condition_of, condition_block=_condition_block)


@dataclass(frozen=True, eq=False)
class FakeSeries:
    implant: str
    emg_names: tuple[str, ...]
    ch2xy: np.ndarray
    trials: pd.DataFrame
    truth: dict[str, np.ndarray]
    noise: FakeNoise
    drifted: dict[str, np.ndarray]
    events: pd.DataFrame


def make_series(implant: str, seed: int) -> FakeSeries:
    """Each session delivers every electrode twice (shuffled); truth rises in electrode, session and j."""
    rng, noise = np.random.default_rng(seed), FakeNoise()
    s_idx, j_idx, e_idx = np.meshgrid(np.arange(N_S), np.arange(N_J), np.arange(N_E), indexing="ij")
    truth_map = noise.mean(1.0 + 0.5 * e_idx + 0.1 * s_idx + 0.01 * j_idx)                       # [S, J, E]
    drifted = np.zeros((N_S, N_E), dtype=bool)
    drifted[2:, ::2] = True
    frames, truth, flags = [], {}, {}
    for d in DRAWS:
        for s in range(N_S):
            order = np.concatenate([rng.permutation(N_E) for _ in range(N_J // N_E)])           # [J]
            j = np.arange(N_J)
            mu = truth_map[s, j, order]
            frames.append(pd.DataFrame({
                "muscle": d, "session": s, "j": j, "t": s * SPACING + j * DURATION / N_J, "electrode": order,
                "p0": GRID[order, 0], "p1": GRID[order, 1], "y": noise.sample(noise.signal_from_truth(mu), rng),
                "mu": mu}))
        truth[d], flags[d] = truth_map, drifted
    trials = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=seed)              # any row order
    return FakeSeries(implant, DRAWS, GRID.copy(), trials, truth, noise, flags, pd.DataFrame())


def fake_series() -> dict[str, FakeSeries]:
    return {name: make_series(name, i) for i, name in enumerate(IMPLANTS)}


@pytest.fixture(autouse=True)
def stub_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ds, "sessions_module", lambda: STUB)


def write_config(tmp_path: Path, **edits: Any) -> str:
    """The real config, shrunk to the fake series: histories 0 / 1 / 3, origins 4 / 6, horizon 4, cap 20."""
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    gp = {"bias": 0.2, "max_context": CAP}
    raw.update(implants=list(IMPLANTS), output_root=str(tmp_path / "out"), cells_root=str(tmp_path / "cells"),
               device="cpu", histories=[0, 1, 3], origins=[4, 6], horizon=4, synthetic_sessions=dict(BLOCK),
               models={"tabpfn_v2_5_t": {"model": "tabpfn_v2_5_t", "context_rule": None, "params": {"bias": 0.0}},
                       "gp_static_latest": {"model": "gp_static", "context_rule": "latest", "params": dict(gp)},
                       "gp_static_stratified": {"model": "gp_static", "context_rule": "stratified", "params": dict(gp)},
                       "gp_forget_plain": {"model": "gp_forget", "context_rule": None, "params": dict(gp)}})
    raw["scores"] = {**raw["scores"], "expected_quantiles": 8}
    raw.update(edits)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


def run_fake(cfg: ds.SessionsConfig, log: list[tuple[Any, ...]], **kw: Any) -> str | None:
    return ds.run(cfg, series=fake_series(), build_model=factory(log), model_version=fake_version, **kw)


def read_tables(run_dir: str) -> dict[str, pd.DataFrame]:
    tdir = Path(run_dir) / "tables"
    return {n: pd.read_csv(tdir / (f"{n}.csv.gz" if n in ds.GZ_TABLES else f"{n}.csv"), keep_default_na=False,
                        na_values=[""]) for n in ("obs", "origins", "grid")}   # condition "null" stays a string


@pytest.fixture(scope="module")
def fake_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[ds.SessionsConfig, list[tuple[Any, ...]], dict[str, Any]]:
    mp = pytest.MonkeyPatch()
    mp.setattr(ds, "sessions_module", lambda: STUB)
    try:
        cfg = ds.load_sessions_config(write_config(tmp_path_factory.mktemp("sessions_run")))
        log: list[tuple[Any, ...]] = []
        run_dir = run_fake(cfg, log)
        return cfg, log, read_tables(str(run_dir))
    finally:
        mp.undo()


# ---------------------------------------------------------------------------------------------------- context rules
def test_even_quotas_splits_evenly_with_the_remainder_to_the_most_recent() -> None:
    assert ds.even_quotas(np.array([960] * 16), 1780).tolist() == [111] * 12 + [112] * 4
    assert ds.even_quotas(np.array([5, 5, 5]), 16).tolist() == [5, 5, 5]          # never more than a group holds
    assert ds.even_quotas(np.array([2, 10, 10]), 15).tolist() == [2, 6, 7]        # a small group passes its share on
    assert ds.even_quotas(np.array([3, 3]), 0).tolist() == [0, 0]


def test_select_context_latest_and_stratified() -> None:
    session = np.repeat([0, 1, 2, 3], 10)                                          # target = 3, 10 rows each
    t = np.arange(40, dtype=float)
    rng = np.random.default_rng(0)
    assert ds.select_context(session, t, 3, "latest", 50, rng).tolist() == list(range(40))   # under the cap: everything
    assert ds.select_context(session, t, 3, "latest", 15, rng).tolist() == list(range(25, 40))
    keep = ds.select_context(session, t, 3, "stratified", 22, np.random.default_rng(1))
    assert keep.size == 22 and set(range(30, 40)) <= set(keep.tolist())           # every target-session row
    assert np.bincount(session[keep], minlength=4).tolist() == [4, 4, 4, 10]
    again = ds.select_context(session, t, 3, "stratified", 22, np.random.default_rng(1))
    assert np.array_equal(keep, again)                                            # seeded
    with pytest.raises(ValueError, match="exceed the cap"):
        ds.select_context(session, t, 3, "stratified", 8, rng)
    with pytest.raises(ValueError, match="unknown context rule"):
        ds.select_context(session, t, 3, "uniform", 8, rng)


# ------------------------------------------------------------------------------------------------------------ config
def test_the_real_config_loads_with_the_declared_lineup() -> None:
    cfg = ds.load_sessions_config(str(CONFIG))
    assert cfg.raw["histories"] == [0, 1, 2, 4, 8, 16] and cfg.raw["origins"] == [240, 480, 720] and cfg.horizon == 64
    assert cfg.run_dir.replace("\\", "/") == "output/neural-drift/drift-synthetic-sessions/forecast/stage1"
    gps = ("gp_static", "gp_drift", "gp_forget", "gp_periodic_fixed", "gp_periodic_learned")
    assert cfg.rows == ["tabpfn_v2_5_t"] + [f"{g}_{r}" for g in gps for r in ("latest", "stratified")]
    for name in cfg.rows[1:]:
        assert cfg.row(name)["params"]["max_context"] == 2500 and cfg.row(name)["context_rule"] in ds.CONTEXT_RULES
    assert cfg.row("gp_periodic_fixed_latest")["params"]["period_hours"] == 24.0
    v1_block = yaml.safe_load((REPO / "configs" / "experiment" / "drift_forecast_synthetic.yaml").read_text())["synthetic"]
    assert cfg.block["generator"] == v1_block["generator"] and cfg.block["noise"] == v1_block["noise"]
    assert (cfg.block["n_sessions"], cfg.block["session_length"], cfg.block["n_draws"]) == (17, 960, 20)


def test_config_validation(tmp_path: Path) -> None:
    base = yaml.safe_load(Path(write_config(tmp_path)).read_text(encoding="utf-8"))

    def load(raw: dict[str, Any]) -> None:
        p = tmp_path / "x.yaml"
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        ds.load_sessions_config(str(p))

    row = base["models"]["gp_static_latest"]
    for bad, match in [({"experiment": "drift_forecast"}, "experiment must be"),
                       ({"histories": [0, 4]}, "past sessions"),
                       ({"origins": [10]}, "exceeds session_length"),
                       ({"histories": []}, "non-empty list"),
                       ({"models": {"r": {**row, "context_rule": "uniform"}}}, "context_rule"),
                       ({"models": {"r": {**row, "params": {"bias": 0.0}}}}, "max_context"),
                       ({"models": {"r": {**row, "model": "gp_mll"}}}, "unknown model"),
                       ({"models": {"r": {"model": "gp_static", "params": {}}}}, "exactly the keys"),
                       ({"run_models": ["nope"]}, "not a subset"),
                       ({"extra": 1}, "unknown key")]:
        with pytest.raises(ValueError, match=match):
            load({**base, **bad})
    ds.load_sessions_config(write_config(tmp_path), ["histories=[0]", "origins=[6]"])   # --set works on the lists


# -------------------------------------------------------------------------------------------------------------- cells
def test_cells_identity_collapses_when_no_rule_binds(tmp_path: Path) -> None:
    cfg = ds.load_sessions_config(write_config(tmp_path))
    channels = ds.build_session_channels(fake_series()[IMPLANTS[0]], "null", ["draw00"])
    versions = {n: fake_version(cfg.row(n)["model"], cfg.row(n)["params"]) for n in cfg.rows}
    specs = ds.enumerate_session_cells(cfg, channels, versions)
    assert len(specs) == 3 * 2 * 4
    by = {(s.history, s.origin, s.row): s for s in specs}
    for (h, j0) in [(0, 4), (0, 6), (1, 4), (1, 6)]:                               # 4, 6, 16, 18 points <= 20
        a, b = by[(h, j0, "gp_static_latest")], by[(h, j0, "gp_static_stratified")]
        assert a.identity == b.identity and "context_rule" not in a.identity and not a.rule_binds
    for j0 in (4, 6):                                                              # 40, 42 points > 20: the rule binds
        a, b = by[(3, j0, "gp_static_latest")], by[(3, j0, "gp_static_stratified")]
        assert a.rule_binds and cell_key(a.identity) != cell_key(b.identity)
        assert a.identity["context_rule"] == {"rule": "latest", "cap": CAP, "version": ds.CONTEXT_RULE_VERSION}
        assert {k: v for k, v in a.identity.items() if k != "context_rule"} == \
            {k: v for k, v in b.identity.items() if k != "context_rule"}
        assert "context_rule" not in by[(3, j0, "gp_forget_plain")].identity       # no rule: the GP's own subsample
    ident = by[(0, 4, "tabpfn_v2_5_t")].identity
    assert ident["data_cohort"].startswith(FAKE_COHORT + ":") and ident["stored_quantiles"] == pytest.approx([0.1, 0.9])
    assert ident["experiment"] == "drift_forecast_sessions" and ident["history"] == 0 and ident["origin"] == 4
    assert "row" not in ident
    other = ds.cell_cohort({**BLOCK, "conditions": {**BLOCK["conditions"], "trend": {"type": "trend", "x": 1}}},
                           IMPLANTS[0])
    assert other == ident["data_cohort"]                                           # another condition's edit: same cell


def test_contexts_targets_and_clock(fake_run: Any) -> None:
    cfg, log, _ = fake_run
    fits = [c for c in log if c[0] == "fit"]
    preds = [c for c in log if c[0] == "predict"]
    # unique cells per channel: tabpfn 6 + gp_forget 6 + gp_static (4 shared + 2 x 2 binding) = 20; 2 implants x 2 draws
    assert len(fits) == len(preds) == 4 * 20
    sizes = sorted({c[3].size for c in fits if c[1] == "tabpfn_v2_5_t"})
    assert sizes == [4, 6, 16, 18, 40, 42]                                         # h * 12 + j0: the full context
    assert max(c[3].size for c in fits if c[1] == "gp_static") == CAP
    for _, _, _, t, _ in fits:                                                      # causal in clock time
        assert t.max() < (N_S - 1) * SPACING + 6 * DURATION / N_J
    for _, _, X, t in preds:                                                       # 4 targets, then the grid at t(S-1, j0)
        assert X.shape[0] == 4 + N_E
        j0 = round((t[4] - (N_S - 1) * SPACING) * N_J / DURATION)
        assert np.allclose(t[:4], (N_S - 1) * SPACING + np.arange(j0, j0 + 4) * DURATION / N_J)
        assert np.allclose(t[4:], (N_S - 1) * SPACING + j0 * DURATION / N_J)


def test_tables(fake_run: Any) -> None:
    cfg, _, t = fake_run
    obs, origins, grid = t["obs"], t["origins"], t["grid"]
    n_cells = len(IMPLANTS) * len(DRAWS) * 3 * 2 * 4
    assert len(origins) == n_cells and len(obs) == 4 * n_cells and len(grid) == N_E * n_cells
    for col in ("condition", "muscle", "history", "origin", "row", "model", "context_rule", "rule_binds", "n_context",
                "fit_s", "predict_s", "regret_true", "pick_drifted"):
        assert col in origins, col
    for col in ("drifted", "mu", "mean_err", "exp_crps", "exp_log_score", "q_lo", "q_hi", "t", "steps_ahead"):
        assert col in obs, col
    assert set(origins["condition"]) == {"null", "trend"}
    assert (origins["regret_true"].between(0.0, 1.0)).all() and origins["n_context"].max() == 42
    binds = origins[origins["rule_binds"]]
    assert set(binds["history"]) == {3} and (binds["n_context"] == CAP).all() and (binds["n_context_full"] > CAP).all()
    shared = origins[(origins["row"].str.startswith("gp_static")) & ~origins["rule_binds"]]
    pair = shared.pivot_table(index=["implant", "muscle", "history", "origin"], columns="row", values="crps_sum")
    assert np.allclose(pair["gp_static_latest"], pair["gp_static_stratified"])  # one cell, two rows
    exp_drift = np.zeros(N_E, dtype=bool)
    exp_drift[::2] = True
    assert (obs["drifted"] == exp_drift[obs["electrode"]]).all()                  # drifted[S - 1, electrode]
    assert (obs["steps_ahead"].between(1, 4)).all()
    assert np.allclose(obs["mean_err"], obs["mean"] - obs["mu"])


def test_rerun_hits_the_cache(tmp_path: Path) -> None:
    cfg = ds.load_sessions_config(write_config(tmp_path))
    log: list[tuple[Any, ...]] = []
    run_fake(cfg, log)
    n_first = sum(c[0] == "fit" for c in log)
    run_fake(cfg, log)
    assert sum(c[0] == "fit" for c in log) == n_first


def test_dry_run_counts_the_shared_cells(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = ds.load_sessions_config(write_config(tmp_path))
    assert run_fake(cfg, [], dry_run=True) is None
    out = capsys.readouterr().out
    assert "gp_static_latest: 24 cells, 0 cached, 16 rule-free" in out
    assert "cells: 96, unique cells: 80" in out
