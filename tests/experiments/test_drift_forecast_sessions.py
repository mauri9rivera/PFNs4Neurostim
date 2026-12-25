"""Multi-session synthetic drift forecast (synthetic drift v2, Step 18 Stage 1): cells, context rules, identities, tables.

A hand-built fake ``SyntheticSessionSeries`` (contract 2026-12-18: ``t = tau``, one origin per patient, a control flag,
``target_changed`` and a target event in the local condition) and a stubbed generator module (cohort and condition
helpers), with the fake forecasters of ``test_drift_forecast.py``: nothing here depends on
``data/synthetic_drift_sessions.py`` or on a real model, except the one ``slow`` test at the end, which checks the real
config block against the real generator.
The first tests pin the cell identities of the single-session harness (v1 synthetic and spinal), which the shared
``fit_and_score`` refactor of 2026-12-17 must leave byte-identical.
"""
from __future__ import annotations

import dataclasses
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from pfns4neurostim.data.synthetic_drift_sessions import ramp_progress as sds_ramp_progress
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
HORIZON = 4
CAP = 20
DRAWS = ("draw00", "draw02")      # a gap, as the generator keeps original draw indices
ORIGINS = {"draw00": 4, "draw02": 6}   # one j0 per patient, the same in every condition (matched origins)
IMPLANTS = ("msynth_null_shuffle", "msynth_trend_shuffle", "msynth_swap_shuffle")
BLOCK = {"n_sessions": N_S, "session_length": N_J, "horizon": HORIZON, "marker": 1,
         "conditions": {"null": {"type": "null"}, "trend": {"type": "trend"}, "swap": {"type": "swap"}}}
FAKE_COHORT = "fake-sessions-1"
TAU0 = {d: (N_S - 1) * N_J + j0 for d, j0 in ORIGINS.items()}            # tau(S - 1, j0): 40 and 42
#: swap: draw00 is mid-transition at j0 (onset 30, duration 20: progress 0.5), draw02 is a control (onset inside the horizon)
SWAP_EVENTS = {"draw00": (30.0, 20.0, False), "draw02": (TAU0["draw02"] + 1.0, 2.0, True)}
#: The fake target_changed flag of every channel (electrodes 1 and 4).
CHANGED = np.isin(np.arange(N_E), [1, 4])


def _condition_of(implant: str, block: dict[str, Any]) -> str:
    return implant.split("_")[1]


def _condition_block(block: dict[str, Any], condition: str) -> dict[str, Any]:
    return {**{k: v for k, v in block.items() if k != "conditions"}, "condition": block["conditions"][condition]}


STUB = types.SimpleNamespace(COHORT=FAKE_COHORT, condition_of=_condition_of, condition_block=_condition_block,
                             ramp_progress=sds_ramp_progress)   # the real ramp: the harness has no copy of it


@dataclass(frozen=True, eq=False)
class FakeSeries:
    implant: str
    emg_names: tuple[str, ...]
    ch2xy: np.ndarray
    trials: pd.DataFrame
    truth: dict[str, np.ndarray]
    noise: FakeNoise
    drifted: dict[str, np.ndarray]
    target_changed: dict[str, dict[int, np.ndarray]]
    origins: dict[str, dict[int, int]]
    controls: dict[str, dict[int, bool]]
    events: pd.DataFrame


LAST = N_S - 1


def _per_target(values: dict[str, Any], session: int = LAST) -> dict[str, dict[int, Any]]:
    """Wrap a per-patient value as the generator's per-target-session mapping (one target session)."""
    return {d: {session: v} for d, v in values.items()}


def _events(implant: str) -> pd.DataFrame:
    """The swap implant carries a past event and a target event per draw; the others carry none."""
    if _condition_of(implant, BLOCK) != "swap":
        return pd.DataFrame()
    rows = []
    for d, (onset, duration, _) in SWAP_EVENTS.items():
        rows.append({"muscle": d, "kind": "swap", "onset": 2.0, "duration": 8.0, "is_target": False,
                     "target_session": None})
        rows.append({"muscle": d, "kind": "swap", "onset": onset, "duration": duration, "is_target": True,
                     "target_session": LAST})
    frame = pd.DataFrame(rows)
    frame["target_session"] = frame["target_session"].astype("Int64")
    return frame


def make_series(implant: str, seed: int) -> FakeSeries:
    """Each session delivers every electrode twice (shuffled); truth rises in electrode, session and j; t = tau."""
    rng, noise = np.random.default_rng(seed), FakeNoise()
    s_idx, j_idx, e_idx = np.meshgrid(np.arange(N_S), np.arange(N_J), np.arange(N_E), indexing="ij")
    truth_map = noise.mean(1.0 + 0.5 * e_idx + 0.1 * s_idx + 0.01 * j_idx)                       # [S, J, E]
    drifted = np.zeros((N_S, N_E), dtype=bool)
    drifted[2:, ::2] = True
    local = _condition_of(implant, BLOCK) == "swap"
    frames, truth, flags = [], {}, {}
    for d in DRAWS:
        for s in range(N_S):
            order = np.concatenate([rng.permutation(N_E) for _ in range(N_J // N_E)])           # [J]
            j = np.arange(N_J)
            mu = truth_map[s, j, order]
            frames.append(pd.DataFrame({
                "muscle": d, "session": s, "j": j, "t": (s * N_J + j).astype(float), "electrode": order,
                "p0": GRID[order, 0], "p1": GRID[order, 1], "y": noise.sample(noise.signal_from_truth(mu), rng),
                "mu": mu}))
        truth[d], flags[d] = truth_map, drifted
    trials = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=seed)              # any row order
    controls = {d: local and SWAP_EVENTS[d][2] for d in DRAWS}
    return FakeSeries(implant, DRAWS, GRID.copy(), trials, truth, noise, flags,
                      _per_target({d: CHANGED.copy() for d in DRAWS}), _per_target(ORIGINS), _per_target(controls),
                      _events(implant))


def fake_series() -> dict[str, FakeSeries]:
    return {name: make_series(name, i) for i, name in enumerate(IMPLANTS)}


@pytest.fixture(autouse=True)
def stub_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ds, "sessions_module", lambda: STUB)


def write_config(tmp_path: Path, **edits: Any) -> str:
    """The real config, shrunk to the fake series: histories 0 / 1 / 3, horizon 4, cap 20."""
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    gp = {"bias": 0.2, "max_context": CAP}
    raw.update(implants=list(IMPLANTS), output_root=str(tmp_path / "out"), cells_root=str(tmp_path / "cells"),
               device="cpu", histories=[0, 1, 3], horizon=HORIZON, synthetic_sessions=dict(BLOCK),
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
    assert cfg.raw["histories"] == [0, 1, 2, 4, 8, 16] and cfg.horizon == 64 == cfg.block["horizon"]
    assert "origins" not in cfg.raw and cfg.block["origin_range"] == [64, 896]
    assert cfg.run_dir.replace("\\", "/") == "output/neural-drift/drift-synthetic-sessions/forecast/stage1"
    gps = ("gp_static", "gp_drift", "gp_forget", "gp_periodic_fixed", "gp_periodic_learned")
    assert cfg.rows == ["tabpfn_v2_5_t"] + [f"{g}_{r}" for g in gps for r in ("latest", "stratified")]
    for name in cfg.rows[1:]:
        assert cfg.row(name)["params"]["max_context"] == 2500 and cfg.row(name)["context_rule"] in ds.CONTEXT_RULES
    for rule in ("latest", "stratified"):
        assert cfg.row(f"gp_periodic_fixed_{rule}")["params"]["period_stimulations"] == cfg.block["session_length"]
    v1_block = yaml.safe_load((REPO / "configs" / "experiment" / "drift_forecast_synthetic.yaml").read_text())["synthetic"]
    assert cfg.block["generator"] == v1_block["generator"] and cfg.block["noise"] == v1_block["noise"]
    assert (cfg.block["n_sessions"], cfg.block["session_length"], cfg.block["n_draws"]) == (17, 960, 20)
    conditions = ["null", "swap", "migration", "fatigue", "trend", "baseline"]
    assert list(cfg.block["conditions"]) == conditions
    assert cfg.raw["implants"] == [f"msynth_{c}_shuffle" for c in conditions]
    assert cfg.raw["tag"] == "stage1"


def test_config_validation(tmp_path: Path) -> None:
    base = yaml.safe_load(Path(write_config(tmp_path)).read_text(encoding="utf-8"))

    def load(raw: dict[str, Any]) -> None:
        p = tmp_path / "x.yaml"
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        ds.load_sessions_config(str(p))

    row = base["models"]["gp_static_latest"]
    for bad, match in [({"experiment": "drift_forecast"}, "experiment must be"),
                       ({"histories": [0, 4]}, "past sessions"),
                       ({"horizon": 5}, "differs from synthetic_sessions.horizon"),
                       ({"synthetic_sessions": {k: v for k, v in BLOCK.items() if k != "horizon"}}, "horizon"),
                       ({"origins": [4]}, "unknown key"),                  # the origin is the patient's own j0 now
                       ({"histories": []}, "non-empty list"),
                       ({"models": {"r": {**row, "context_rule": "uniform"}}}, "context_rule"),
                       ({"models": {"r": {**row, "params": {"bias": 0.0}}}}, "max_context"),
                       ({"models": {"r": {**row, "model": "gp_mll"}}}, "unknown model"),
                       ({"models": {"r": {"model": "gp_static", "params": {}}}}, "exactly the keys"),
                       ({"run_models": ["nope"]}, "not a subset"),
                       ({"extra": 1}, "unknown key")]:
        with pytest.raises(ValueError, match=match):
            load({**base, **bad})
    ds.load_sessions_config(write_config(tmp_path), ["histories=[0]"])            # --set works on the lists


# --------------------------------------------------------------------------------------------------------- channels
def test_channels_carry_origin_control_and_target_event() -> None:
    series = fake_series()
    swap = ds.build_session_channels(series["msynth_swap_shuffle"], "swap", None, local=True, horizon=HORIZON)
    assert [(c.muscle, c.origin, c.control) for c in swap] == [("draw00", 4, False), ("draw02", 6, True)]
    assert (swap[0].onset, swap[0].duration) == SWAP_EVENTS["draw00"][:2] and swap[0].has_target_event
    null = ds.build_session_channels(series["msynth_null_shuffle"], "null", ["draw02"], local=False, horizon=HORIZON)
    assert null[0].origin == 6 and not null[0].control and not null[0].has_target_event
    assert np.array_equal(null[0].target_changed, CHANGED)


def test_channels_fail_fast_on_an_inconsistent_series() -> None:
    good = make_series("msynth_swap_shuffle", 0)

    def build(series: FakeSeries, local: bool = True, horizon: int = HORIZON) -> None:
        ds.build_session_channels(series, "swap", None, local=local, horizon=horizon)

    with pytest.raises(ValueError, match="target event"):                         # a local series must carry one
        build(dataclasses.replace(good, events=pd.DataFrame()))
    with pytest.raises(ValueError, match="target event"):                         # a global one must not
        build(dataclasses.replace(good, controls=_per_target({d: False for d in DRAWS})), local=False)
    with pytest.raises(ValueError, match="contradicts control"):                  # control onset outside the horizon
        build(dataclasses.replace(good, controls=_per_target({d: True for d in DRAWS})))
    with pytest.raises(ValueError, match="does not fit"):
        build(dataclasses.replace(good, origins=_per_target({**ORIGINS, "draw02": N_J - HORIZON + 1})))
    with pytest.raises(ValueError, match="target_changed"):
        build(dataclasses.replace(good, target_changed=_per_target({d: CHANGED[:3] for d in DRAWS})))
    with pytest.raises(ValueError, match="different target sessions"):
        build(dataclasses.replace(good, origins=_per_target(ORIGINS, 1)))
    shifted = good.trials.assign(t=good.trials["t"] + 0.5)
    with pytest.raises(ValueError, match="column t is not tau"):
        build(dataclasses.replace(good, trials=shifted))
    null = make_series("msynth_null_shuffle", 0)
    with pytest.raises(ValueError, match="a control in the non-local"):
        ds.build_session_channels(dataclasses.replace(null, controls=_per_target({d: True for d in DRAWS})), "null",
                                  None, local=False, horizon=HORIZON)


# -------------------------------------------------------------------------------------------------------------- cells
def test_cells_identity_collapses_when_no_rule_binds(tmp_path: Path) -> None:
    cfg = ds.load_sessions_config(write_config(tmp_path))
    channels = ds.build_session_channels(fake_series()[IMPLANTS[0]], "null", ["draw00"], local=False, horizon=HORIZON)
    versions = {n: fake_version(cfg.row(n)["model"], cfg.row(n)["params"]) for n in cfg.rows}
    specs = ds.enumerate_session_cells(cfg, channels, versions)
    assert len(specs) == 3 * 4 and {s.origin for s in specs} == {ORIGINS["draw00"]}
    by = {(s.history, s.row): s for s in specs}
    for h in (0, 1):                                                               # 4, 16 points <= 20
        a, b = by[(h, "gp_static_latest")], by[(h, "gp_static_stratified")]
        assert a.identity == b.identity and "context_rule" not in a.identity and not a.rule_binds
    a, b = by[(3, "gp_static_latest")], by[(3, "gp_static_stratified")]           # 40 points > 20: the rule binds
    assert a.rule_binds and cell_key(a.identity) != cell_key(b.identity)
    assert a.identity["context_rule"] == {"rule": "latest", "cap": CAP, "version": ds.CONTEXT_RULE_VERSION}
    assert {k: v for k, v in a.identity.items() if k != "context_rule"} == \
        {k: v for k, v in b.identity.items() if k != "context_rule"}
    assert "context_rule" not in by[(3, "gp_forget_plain")].identity               # no rule: the GP's own subsample
    ident = by[(0, "tabpfn_v2_5_t")].identity
    assert ident["data_cohort"].startswith(FAKE_COHORT + ":") and ident["stored_quantiles"] == pytest.approx([0.1, 0.9])
    assert ident["experiment"] == "drift_forecast_sessions" and ident["history"] == 0 and ident["origin"] == 4
    assert ident["target_session"] == LAST
    assert ident["cache_version"] == ds.SESSIONS_CACHE_VERSION and "row" not in ident
    other = ds.cell_cohort({**BLOCK, "conditions": {**BLOCK["conditions"], "trend": {"type": "trend", "x": 1}}},
                           IMPLANTS[0])
    assert other == ident["data_cohort"]                                           # another condition's edit: same cell


def test_contexts_targets_and_time(fake_run: Any) -> None:
    cfg, log, _ = fake_run
    fits = [c for c in log if c[0] == "fit"]
    preds = [c for c in log if c[0] == "predict"]
    # unique cells per channel: tabpfn 3 + gp_forget 3 + gp_static (2 shared + 2 binding) = 10; 3 implants x 2 draws
    assert len(fits) == len(preds) == 6 * 10
    sizes = sorted({c[3].size for c in fits if c[1] == "tabpfn_v2_5_t"})
    assert sizes == [4, 6, 16, 18, 40, 42]                                         # h * 12 + j0: the full context
    assert max(c[3].size for c in fits if c[1] == "gp_static") == CAP
    assert max(c[3].max() for c in fits) < max(TAU0.values())                    # causal in tau
    j0s = set()
    for _, _, X, t in preds:                                                       # 4 targets, then the grid at tau(S-1, j0)
        assert X.shape[0] == HORIZON + N_E
        j0 = int(t[HORIZON] - (N_S - 1) * N_J)
        j0s.add(j0)
        assert np.array_equal(t[:HORIZON], (N_S - 1) * N_J + np.arange(j0, j0 + HORIZON))
        assert np.all(t[HORIZON:] == (N_S - 1) * N_J + j0)
    assert j0s == set(ORIGINS.values())
    for _, _, _, t, _ in fits:                                                      # the context ends before its origin
        assert t.max() < max(TAU0.values())


def test_tables(fake_run: Any) -> None:
    cfg, _, t = fake_run
    obs, origins, grid = t["obs"], t["origins"], t["grid"]
    n_cells = len(IMPLANTS) * len(DRAWS) * 3 * 4
    assert len(origins) == n_cells and len(obs) == HORIZON * n_cells and len(grid) == N_E * n_cells
    for col in ("condition", "muscle", "history", "j0", "row", "model", "context_rule", "rule_binds", "n_context",
                "fit_s", "predict_s", "regret_true", "pick_drifted", "control", "onset", "duration", "progress_at_j0",
                "complete_at_j0"):
        assert col in origins, col
    assert "origin" not in origins and "origin" not in obs
    for col in ("drifted", "target_changed", "mu", "mean_err", "exp_crps", "exp_log_score", "q_lo", "q_hi", "t",
                "steps_ahead", "j0"):
        assert col in obs, col
    assert set(origins["condition"]) == {"null", "trend", "swap"}
    assert (origins.groupby("muscle")["j0"].unique().map(list).to_dict()
            == {d: [j0] for d, j0 in ORIGINS.items()})                           # one j0 per patient, every condition
    assert (origins["regret_true"].between(0.0, 1.0)).all() and origins["n_context"].max() == 42
    binds = origins[origins["rule_binds"]]
    assert set(binds["history"]) == {3} and (binds["n_context"] == CAP).all() and (binds["n_context_full"] > CAP).all()
    shared = origins[(origins["row"].str.startswith("gp_static")) & ~origins["rule_binds"]]
    pair = shared.pivot_table(index=["implant", "muscle", "history", "j0"], columns="row", values="crps_sum")
    assert np.allclose(pair["gp_static_latest"], pair["gp_static_stratified"])  # one cell, two rows
    exp_drift = np.zeros(N_E, dtype=bool)
    exp_drift[::2] = True
    assert (obs["drifted"] == exp_drift[obs["electrode"]]).all()                  # drifted[S - 1, electrode]
    assert (obs["target_changed"] == CHANGED[obs["electrode"]]).all()             # target_changed[electrode]
    assert (grid["target_changed"] == CHANGED[grid["electrode"]]).all()
    assert (obs["steps_ahead"].between(1, HORIZON)).all()
    assert np.allclose(obs["mean_err"], obs["mean"] - obs["mu"])
    # the target event: swap only; draw00 is half-way through its ramp at j0, draw02 is a control (not started)
    glob = origins[origins["condition"] != "swap"]
    assert not glob["control"].any() and glob[["onset", "duration", "progress_at_j0", "complete_at_j0"]].isna().all().all()
    swap = origins[origins["condition"] == "swap"].groupby("muscle").first()
    assert swap.loc["draw00", "progress_at_j0"] == pytest.approx(0.5) and not swap.loc["draw00", "control"]
    assert swap.loc["draw00", "onset"] == 30.0 and swap.loc["draw00", "duration"] == 20.0
    assert str(swap.loc["draw00", "complete_at_j0"]) == "False"
    assert swap.loc["draw02", "control"] and swap.loc["draw02", "progress_at_j0"] == 0.0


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
    assert "gp_static_latest: 18 cells, 0 cached, 12 rule-free" in out
    assert "cells: 72, unique cells: 60" in out


# ------------------------------------------------------------------------------------- needs the real generator
@pytest.mark.slow
def test_the_real_block_passes_the_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Integration with ``data/synthetic_drift_sessions.py`` (contract §3): the YAML block, cohort, time and origins.

    Marked slow only so the routine suite never depends on the generator module's state; it builds no series.
    """
    from pfns4neurostim.data import synthetic_drift_sessions as gen

    monkeypatch.setattr(ds, "sessions_module", lambda: gen)
    cfg = ds.load_sessions_config(str(CONFIG))
    gen.validate_sessions_block(cfg.block)
    assert gen.COHORT == "synthetic-drift-sessions-2026-12-18"
    assert ds.cell_cohort(cfg.block, "msynth_swap_shuffle").startswith(gen.COHORT + ":")
    for implant in cfg.raw["implants"]:
        assert cfg.block["conditions"][gen.condition_of(implant, cfg.block)]["type"] in (
            "null", "swap", "local_migration", "fatigue", "trend", "baseline")
    tau = gen.session_time(cfg.block)                                              # [S, J]
    s, j = np.meshgrid(np.arange(17), np.arange(960), indexing="ij")
    assert tau.shape == (17, 960) and np.array_equal(tau, (s * 960 + j).astype(float))
    lo, hi = cfg.block["origin_range"]
    assert cfg.block["target_sessions"] == [16]                                    # phase 1: the last session
    origins = [gen.patient_origins(cfg.block, cfg.seed, d)[16] for d in range(20)]
    assert all(lo <= j0 <= hi for j0 in origins) and len(set(origins)) > 1


# ------------------------------------------------------------------------------------------- several target sessions
def _two_targets(implant: str = "msynth_null_shuffle") -> FakeSeries:
    """The null fake series with target sessions 1 and 3 (origins 4 and 6)."""
    base = make_series(implant, 0)
    origins = {d: {1: 4, LAST: 6} for d in DRAWS}
    return dataclasses.replace(base, origins=origins, controls={d: {1: False, LAST: False} for d in DRAWS},
                               target_changed={d: {1: CHANGED.copy(), LAST: CHANGED.copy()} for d in DRAWS})


def test_one_channel_per_target_session() -> None:
    chans = ds.build_session_channels(_two_targets(), "null", None, local=False, horizon=HORIZON)
    assert [(c.muscle, c.target_session, c.origin) for c in chans] == [
        ("draw00", 1, 4), ("draw00", LAST, 6), ("draw02", 1, 4), ("draw02", LAST, 6)]


def test_cells_skip_histories_beyond_the_target_session(tmp_path: Path) -> None:
    cfg = ds.load_sessions_config(write_config(tmp_path))                          # histories 0 / 1 / 3
    chans = ds.build_session_channels(_two_targets(), "null", ["draw00"], local=False, horizon=HORIZON)
    versions = {n: fake_version(cfg.row(n)["model"], cfg.row(n)["params"]) for n in cfg.rows}
    specs = ds.enumerate_session_cells(cfg, chans, versions)
    pairs = sorted({(sp.channel.target_session, sp.history) for sp in specs})
    assert pairs == [(1, 0), (1, 1), (LAST, 0), (LAST, 1), (LAST, 3)]               # h = 3 > s = 1 is skipped
    early = next(sp for sp in specs if sp.channel.target_session == 1 and sp.history == 1)
    late = next(sp for sp in specs if sp.channel.target_session == LAST and sp.history == 1
                and sp.row == early.row)
    assert early.identity["target_session"] == 1 and cell_key(early.identity) != cell_key(late.identity)
    ctx, tgt = ds._masks(early.channel, 1, 4, HORIZON)
    s_all, j_all = early.channel.trials["session"].to_numpy(), early.channel.trials["j"].to_numpy()
    assert set(s_all[ctx]) == {0, 1} and (j_all[ctx & (s_all == 1)] < 4).all()      # session 0 + session 1 before j0
    assert (s_all[tgt] == 1).all() and sorted(j_all[tgt]) == [4, 5, 6, 7]           # nothing after session 1
    assert early.n_context_full == N_J + 4
