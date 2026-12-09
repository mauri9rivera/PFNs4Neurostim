"""Synthetic dataset of the drift forecast (Hyp E, Step 16): truth columns, three ground truths, expected scores, cohort.

Hand-built synthetic sessions (a log-normal fake noise with a constant floor, truth rising in electrode and time) run
through ``run(sessions=..., build_model=FakeModel)``; the generator module is stubbed for its cohort string, so nothing here
depends on ``data/synthetic_drift.py`` except the optional end-to-end test at the bottom.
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
from scipy.stats import norm

from pfns4neurostim.evaluation import forecast_scores as fs
from pfns4neurostim.evaluation.cache import cell_key
from pfns4neurostim.experiments import drift_forecast as df_mod
from pfns4neurostim.models.forecast import DRIFT_MODEL_KEYS
from pfns4neurostim.visualization import style

from test_drift_forecast import (CONFIG, GRID, WINDOW, FakePredictive, factory, fake_version, make_session, run_fake,
                                 sessions, tables, write_config)

FLOOR, SIGMA, N_QUANTILES = 0.05, 0.3, 16
IMPLANTS = ("synth_gain_sweeps", "synth_null_shuffle")
#: The scenarios of IMPLANTS, as in a real synthetic block (the replot splits the no-drift ones off by type).
SCENARIOS = {"gain": {"type": "gain"}, "null": {"type": "null"}}
DRAWS = ("draw00", "draw01")
FAKE_COHORT = "fake-synthetic-1"


def _stub_scenario_of(implant: str, block: dict[str, Any]) -> str:
    """Scenario of a fake implant ``synth_<scenario>_<protocol>`` (the stub blocks carry no protocol list)."""
    return implant.split("_")[1]


def _stub_scenario_block(block: dict[str, Any], scenario: str) -> dict[str, Any]:
    """Everything but the other scenarios, like ``synthetic_drift.scenario_block`` on a block without a generator."""
    return {**{k: v for k, v in block.items() if k != "scenarios"}, "scenario": {scenario: block["scenarios"][scenario]}}


#: The generator stub: its cohort and the per-scenario stamp helpers (2026-12-08).
STUB_GENERATOR: dict[str, Any] = {"COHORT": FAKE_COHORT, "scenario_of": _stub_scenario_of,
                                  "scenario_block": _stub_scenario_block}
SPINAL_OBS_COLUMNS = ["implant", "muscle", "model", "model_version", "origin", "window", "j", "steps_ahead", "electrode", "y",
                      "mean", "sd", "crps", "log_score", "log_floored", "pit", "outer", "q_lo", "q_hi"]
SPINAL_ORIGINS_COLUMNS = ["implant", "muscle", "model", "origin", "n_targets", "crps_sum", "pick", "pick_gt", "regret_rel",
                          "pick_has_gt", "device"]


class FakeNoise:
    """``y = signal * LN(-s^2/2, s) + floor``: the interface of ``synthetic_drift.NoiseModel`` with a constant floor."""

    def __init__(self, floor: float = FLOOR, sigma: float = SIGMA) -> None:
        self.floor, self.sigma = floor, sigma

    def mean(self, signal: np.ndarray) -> np.ndarray:
        return np.asarray(signal, float) + self.floor

    def signal_from_truth(self, truth: np.ndarray) -> np.ndarray:
        return np.asarray(truth, float) - self.floor

    def ppf(self, u: np.ndarray, signal: np.ndarray) -> np.ndarray:
        return np.asarray(signal, float) * np.exp(-self.sigma ** 2 / 2 + self.sigma * norm.ppf(np.asarray(u, float))) + self.floor

    def sample(self, signal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return np.asarray(signal, float) * np.exp(-self.sigma ** 2 / 2 + self.sigma * rng.standard_normal(np.shape(signal))) \
            + self.floor


@dataclass(frozen=True)
class FakeSyntheticSession:
    implant: str
    emg_names: tuple[str, ...]
    ch2xy: np.ndarray
    trials: pd.DataFrame
    truth: dict[str, np.ndarray]
    noise: FakeNoise


def make_synthetic_session(implant: str, draws: tuple[str, ...], n_sweeps: int, seed: int) -> FakeSyntheticSession:
    """One sweep (every electrode once, shuffled) per window; truth = floor + 1 + 0.5 e + 0.05 j, so electrode 5 is best."""
    rng, noise = np.random.default_rng(seed), FakeNoise()
    n_e, n_j = GRID.shape[0], n_sweeps * GRID.shape[0]
    truth_map = noise.mean(1.0 + 0.5 * np.arange(n_e)[None, :] + 0.05 * np.arange(n_j)[:, None])         # [J, E]
    frames, truth = [], {}
    for d in draws:
        order = np.concatenate([rng.permutation(n_e) for _ in range(n_sweeps)])                           # [J]
        j = np.arange(n_j)
        y = noise.sample(noise.signal_from_truth(truth_map[j, order]), rng)
        frames.append(pd.DataFrame({"muscle": d, "j": j, "electrode": order, "p0": GRID[order, 0], "p1": GRID[order, 1],
                                    "y": y, "mu": truth_map[j, order]}))
        truth[d] = truth_map
    return FakeSyntheticSession(implant, draws, GRID.copy(), pd.concat(frames, ignore_index=True), truth, noise)


def synthetic_sessions() -> dict[str, FakeSyntheticSession]:
    return {name: make_synthetic_session(name, DRAWS, 7, seed) for seed, name in enumerate(IMPLANTS)}


@pytest.fixture(autouse=True)
def stub_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(df_mod, "synthetic_module", lambda: types.SimpleNamespace(**STUB_GENERATOR))


def write_synthetic_config(tmp_path: Path, **edits: Any) -> str:
    """The synthetic config: the spinal fixture config with the synthetic dataset, block, future window and quadrature."""
    path = write_config(tmp_path)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw.update(dataset="synthetic", synthetic={"n_draws": 2, "marker": 1, "scenarios": SCENARIOS}, implants=list(IMPLANTS),
               gt_future_window_stimulations=WINDOW)
    raw["scores"] = {**raw["scores"], "expected_quantiles": N_QUANTILES}
    raw.update(edits)
    Path(path).write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def run_synthetic(cfg: df_mod.DriftForecastConfig, log: list[tuple[Any, ...]], **kw: Any) -> str | None:
    return df_mod.run(cfg, sessions=synthetic_sessions(), build_model=factory(log), model_version=fake_version, **kw)


@pytest.fixture(scope="module")
def synth_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[df_mod.DriftForecastConfig, dict[str, pd.DataFrame]]:
    mp = pytest.MonkeyPatch()
    mp.setattr(df_mod, "synthetic_module", lambda: types.SimpleNamespace(**STUB_GENERATOR))
    try:
        cfg = df_mod.load_drift_forecast_config(write_synthetic_config(tmp_path_factory.mktemp("synth_run")))
        run_synthetic(cfg, [])
        return cfg, tables(cfg.run_dir)
    finally:
        mp.undo()


# ------------------------------------------------------------------------------------------------------ config
def test_synthetic_config_keys_and_dataset_rules(tmp_path: Path) -> None:
    cfg = df_mod.load_drift_forecast_config(write_synthetic_config(tmp_path))
    assert cfg.dataset == "synthetic" and cfg.run_dir == str(tmp_path / "out" / "baseline")
    base = yaml.safe_load(Path(write_synthetic_config(tmp_path)).read_text(encoding="utf-8"))

    def load(raw: dict[str, Any]) -> None:
        p = tmp_path / "x.yaml"
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        df_mod.load_drift_forecast_config(str(p))

    with pytest.raises(ValueError, match="dataset must be"):
        load({**base, "dataset": "other"})
    with pytest.raises(ValueError, match="non-empty synthetic"):
        load({**base, "synthetic": None})
    with pytest.raises(ValueError, match="gt_future_window_stimulations"):
        load({**base, "gt_future_window_stimulations": 0})
    with pytest.raises(ValueError, match="expected_quantiles"):
        load({**base, "scores": {k: v for k, v in base["scores"].items() if k != "expected_quantiles"}})
    with pytest.raises(ValueError, match="context_sampling"):
        load({**base, "context_sampling": {"method": "sobol", "n_per_window": [2], "n_draws": 1, "include_full_array": True}})
    spinal = {**base, "dataset": "spinal"}
    with pytest.raises(ValueError, match="only apply to dataset 'synthetic'"):
        load(spinal)                                                    # the synthetic-only keys are set
    for key in ("synthetic", "gt_future_window_stimulations"):
        spinal = {k: v for k, v in spinal.items() if k != key}
    spinal["scores"] = {k: v for k, v in spinal["scores"].items() if k != "expected_quantiles"}
    load(spinal)                                                        # a spinal config needs none of them


def test_the_real_synthetic_config_loads() -> None:
    cfg = df_mod.load_drift_forecast_config(str(CONFIG.with_name("drift_forecast_synthetic.yaml")))
    assert cfg.dataset == "synthetic" and cfg.window == 64 and cfg.raw["gt_window_stimulations"] == 128
    assert cfg.raw["gt_future_window_stimulations"] == 128 and cfg.raw["scores"]["expected_quantiles"] == 64
    assert cfg.raw["synthetic"]["n_draws"] == 20 and cfg.model_keys == list(DRIFT_MODEL_KEYS)
    block = cfg.raw["synthetic"]
    assert block["protocols"] == ["sweeps", "shuffle"]           # the hashed block keeps both protocols ...
    assert cfg.raw["implants"] == [f"synth_{s}_shuffle" for s in block["scenarios"]]   # ... the first run is shuffle only


# ------------------------------------------------------------------------------------------------- cell identity
def test_synthetic_identity_has_a_hashed_cohort_and_truth_scores(tmp_path: Path) -> None:
    path = write_synthetic_config(tmp_path)
    cfg = df_mod.load_drift_forecast_config(path)
    ch = df_mod.build_channels(synthetic_sessions()[IMPLANTS[0]], ["draw00"], WINDOW)
    versions = {m: fake_version(m, cfg.raw["models"][m]) for m in cfg.model_keys}
    ident = df_mod.enumerate_cells(cfg, ch, versions)[0].identity
    cohort = df_mod.data_cohort("synthetic", cfg.raw["synthetic"], IMPLANTS[0])
    assert ident["data_cohort"] == cohort and cohort.startswith(FAKE_COHORT + ":") and len(cohort.split(":")[1]) == 12
    assert ident["truth_scores"] == {"expected_quantiles": N_QUANTILES}
    # any change the implant's scenario depends on, and of the quadrature size, makes a different cell; table-only
    # settings and the OTHER scenarios do not (per-scenario stamp, 2026-12-08)
    assert df_mod.data_cohort("synthetic", {**cfg.raw["synthetic"], "marker": 2}, IMPLANTS[0]) != cohort
    other = {**SCENARIOS, "null": {"type": "null", "edited": 1}}
    assert df_mod.data_cohort("synthetic", {**cfg.raw["synthetic"], "scenarios": other}, IMPLANTS[0]) == cohort
    assert df_mod.data_cohort("synthetic", {**cfg.raw["synthetic"], "scenarios": other}, IMPLANTS[1]) != \
        df_mod.data_cohort("synthetic", cfg.raw["synthetic"], IMPLANTS[1])
    assert df_mod.data_cohort("synthetic", cfg.raw["synthetic"]) != cohort          # the run stamp digests the whole block
    cfg_q = df_mod.load_drift_forecast_config(path, ["scores.expected_quantiles=8"])
    cfg_s = df_mod.load_drift_forecast_config(path, ["synthetic.marker=2"])
    cfg_f = df_mod.load_drift_forecast_config(path, ["gt_future_window_stimulations=3"])
    keys = [cell_key(df_mod.enumerate_cells(c, ch, versions)[0].identity) for c in (cfg, cfg_q, cfg_s, cfg_f)]
    assert keys[0] != keys[1] and keys[0] != keys[2] and keys[0] == keys[3]
    with pytest.raises(ValueError, match="synthetic needs"):
        df_mod.data_cohort("synthetic", None)


def test_channels_must_match_the_dataset(tmp_path: Path) -> None:
    spinal = df_mod.load_drift_forecast_config(write_config(tmp_path))
    synth = df_mod.load_drift_forecast_config(write_synthetic_config(tmp_path))
    with pytest.raises(RuntimeError, match="does not match"):                    # a spinal run given synthetic sessions
        df_mod.run(spinal, sessions={i: s for i, s in zip(spinal.raw["implants"], synthetic_sessions().values())},
                   build_model=factory([]), model_version=fake_version)
    with pytest.raises(RuntimeError, match="does not match"):
        df_mod.run(synth, sessions={i: s for i, s in zip(synth.raw["implants"], sessions().values())},
                   build_model=factory([]), model_version=fake_version)


def test_a_trials_mu_that_is_not_the_truth_fails_fast() -> None:
    s = make_synthetic_session("synth_gain_sweeps", ("draw00",), 4, 0)
    bad = FakeSyntheticSession(s.implant, s.emg_names, s.ch2xy, s.trials.assign(mu=s.trials["mu"] + 1.0), s.truth, s.noise)
    with pytest.raises(ValueError, match="mu is not truth"):
        df_mod.build_channels(bad, None, WINDOW)
    no_mu = FakeSyntheticSession(s.implant, s.emg_names, s.ch2xy, s.trials.drop(columns="mu"), s.truth, s.noise)
    with pytest.raises(ValueError, match="needs a truth map"):
        df_mod.build_channels(no_mu, None, WINDOW)
    ch = df_mod.build_channels(s, None, WINDOW)[0]
    assert ch.truth.shape == (4 * WINDOW, GRID.shape[0]) and ch.noise is s.noise
    assert df_mod.build_channels(sessions()["synthA"], None, WINDOW)[0].truth is None      # spinal: no truth, no noise


def test_load_sessions_dispatches_on_the_dataset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    built = synthetic_sessions()
    seen: list[tuple[Any, int]] = []

    def build_sessions(block: Any, seed: int) -> dict[str, FakeSyntheticSession]:
        seen.append((block, seed))
        return built

    monkeypatch.setattr(df_mod, "synthetic_module", lambda: types.SimpleNamespace(**STUB_GENERATOR, build_sessions=build_sessions))
    cfg = df_mod.load_drift_forecast_config(write_synthetic_config(tmp_path))
    out = df_mod.load_sessions(cfg.raw)
    assert set(out) == set(IMPLANTS) and seen == [(cfg.raw["synthetic"], cfg.seed)]
    assert set(df_mod.load_sessions(cfg.raw, [IMPLANTS[0]])) == {IMPLANTS[0]}
    with pytest.raises(ValueError, match="not built"):
        df_mod.load_sessions({**cfg.raw, "implants": ["synth_missing_sweeps"]})
    with pytest.raises(ValueError, match="unknown dataset"):
        df_mod.load_sessions({**cfg.raw, "dataset": "other"})


# ------------------------------------------------------------------------------------------------------- tables
def test_synthetic_tables_gain_the_truth_columns_and_spinal_tables_do_not(
    synth_run: tuple[df_mod.DriftForecastConfig, dict[str, pd.DataFrame]], tmp_path: Path
) -> None:
    _, t = synth_run
    assert list(t["obs"].columns) == SPINAL_OBS_COLUMNS + ["mu", "mean_err", "exp_crps", "exp_log_score"]
    assert list(t["origins"].columns) == SPINAL_ORIGINS_COLUMNS + ["regret_true", "true_has_gt", "regret_future", "future_has_gt"]
    spinal = df_mod.load_drift_forecast_config(write_config(tmp_path))
    run_fake(spinal, [])
    st = tables(spinal.run_dir)
    assert list(st["obs"].columns) == SPINAL_OBS_COLUMNS and list(st["origins"].columns) == SPINAL_ORIGINS_COLUMNS


def test_mu_and_mean_error_are_the_truth_at_each_target(synth_run: tuple[df_mod.DriftForecastConfig, dict[str, pd.DataFrame]]) -> None:
    _, t = synth_run
    obs = t["obs"]
    truth = synthetic_sessions()["synth_gain_sweeps"].truth["draw00"]
    o = obs[(obs["implant"] == "synth_gain_sweeps") & (obs["muscle"] == "draw00")]
    np.testing.assert_allclose(o["mu"], truth[o["j"], o["electrode"]])
    np.testing.assert_allclose(o["mean_err"], o["mean"] - o["mu"])
    assert np.isfinite(obs[["mu", "mean_err", "exp_crps", "exp_log_score"]].to_numpy()).all()
    assert (obs["exp_crps"] > 0).all() and (obs["exp_log_score"] <= 0).all()


def test_expected_crps_in_the_table_is_the_quadrature_of_the_noise_quantiles(
    synth_run: tuple[df_mod.DriftForecastConfig, dict[str, pd.DataFrame]]
) -> None:
    _, t = synth_run
    obs = t["obs"]
    o = obs[(obs["implant"] == "synth_null_shuffle") & (obs["model"] == "gp_static")].iloc[:40]
    u = (np.arange(N_QUANTILES) + 0.5) / N_QUANTILES
    y_q = FakeNoise().ppf(u[None, :], (o["mu"].to_numpy() - FLOOR)[:, None])                          # [40, Q]
    want = fs.crps_gaussian(np.repeat(o["mean"].to_numpy()[:, None], N_QUANTILES, 1),
                            np.repeat(o["sd"].to_numpy()[:, None], N_QUANTILES, 1), y_q).mean(axis=1)
    np.testing.assert_allclose(o["exp_crps"], want, rtol=1e-12)


def test_regret_true_future_and_symmetric_use_their_own_ground_truth(
    synth_run: tuple[df_mod.DriftForecastConfig, dict[str, pd.DataFrame]]
) -> None:
    _, t = synth_run
    o = t["origins"]
    sess = synthetic_sessions()["synth_gain_sweeps"]
    r = o[(o["implant"] == "synth_gain_sweeps") & (o["muscle"] == "draw00") & (o["origin"] == 2) & (o["model"] == "gp_static")].iloc[0]
    assert r["pick"] == 3                                                    # the fake picks the first electrode with p0 = 1
    # true: electrode 5 is best at T + 1 = 18, the pick 3 is one electrode-step of 0.5 x 2 below it, the range is 0.5 x 5
    assert r["regret_true"] == pytest.approx((5 - 3) * 0.5 / (5 * 0.5)) and r["true_has_gt"]
    ch = df_mod.build_channels(sess, ["draw00"], WINDOW)[0]
    grid = np.eye(GRID.shape[0])[int(r["pick"])]                             # any map whose argmax is the recorded pick
    future = df_mod.window_ground_truth(ch.trials, 18, 18 + WINDOW - 1, GRID.shape[0])                # T + 1 .. T + F
    assert r["regret_future"] == pytest.approx(df_mod.electrode_choice(grid, future)[2])
    sym = df_mod.window_ground_truth(ch.trials, *df_mod.symmetric_window(18, WINDOW), GRID.shape[0])
    assert r["regret_rel"] == pytest.approx(df_mod.electrode_choice(grid, sym)[2])
    # the three differ: the truth is noiseless, the windows are noisy and cover different stimulations
    assert len({round(r["regret_true"], 9), round(r["regret_future"], 9), round(r["regret_rel"], 9)}) > 1


# ------------------------------------------------------------------------------------------------- cache behaviour
def test_synthetic_cells_live_under_their_own_dataset_and_rerun_from_the_cache(tmp_path: Path) -> None:
    path = write_synthetic_config(tmp_path)
    cfg = df_mod.load_drift_forecast_config(path)
    log: list[tuple[Any, ...]] = []
    run_synthetic(cfg, log)
    assert len(list((tmp_path / "cells" / "synthetic" / "drift_forecast").glob("*.json"))) > 0
    assert not (tmp_path / "cells" / "spinal").exists()
    log.clear()
    run_synthetic(cfg, log)
    assert log == []
    cfg2 = df_mod.load_drift_forecast_config(path, ["synthetic.marker=2"])
    run_synthetic(cfg2, log)
    assert {c[1] for c in log if c[0] == "fit"} == set(DRIFT_MODEL_KEYS)        # a changed block never reuses a cell
    with open(tmp_path / "out" / "baseline" / "config.yaml", encoding="utf-8") as fh:
        resolved = yaml.safe_load(fh)
    assert resolved["resolved"]["data_cohort"] == df_mod.data_cohort("synthetic", cfg2.raw["synthetic"])


# ------------------------------------------------------------------------------------------------ expected score
class BarsFake(FakePredictive):
    kind = "bars"


@pytest.mark.parametrize("fake", [FakePredictive, BarsFake])
def test_expected_score_is_the_mean_of_the_scores_at_every_noise_quantile(fake: type) -> None:
    rng = np.random.default_rng(0)
    m = 5
    pred = fake(rng.normal(1.0, 0.3, m), rng.uniform(0.2, 0.6, m))
    context_y = rng.normal(1.0, 0.5, 40)
    y_q = rng.normal(1.0, 0.5, (m, 7))
    exp_crps, exp_ls = fs.expected_score(pred, y_q, context_y, 200, 5, 1e-12)
    want_crps = np.mean([fs.crps(pred, y_q[:, i], 200) for i in range(7)], axis=0)
    want_ls = np.mean([fs.causal_bin_log_score(pred, y_q[:, i], context_y, 5, 1e-12)[0] for i in range(7)], axis=0)
    np.testing.assert_allclose(exp_crps, want_crps, rtol=1e-10)
    np.testing.assert_allclose(exp_ls, want_ls, rtol=1e-12)
    with pytest.raises(ValueError, match="y_q has shape"):
        fs.expected_score(pred, y_q[:3], context_y, 200, 5, 1e-12)
    with pytest.raises(RuntimeError, match="non-finite"):
        fs.expected_score(pred, np.where(np.arange(7)[None, :] == 0, np.nan, y_q), context_y, 200, 5, 1e-12)


def test_expected_crps_and_log_score_match_a_monte_carlo_estimate_for_a_gaussian_predictive() -> None:
    noise, rng = FakeNoise(), np.random.default_rng(1)
    signal = np.array([0.5, 1.5, 3.0])
    pred = FakePredictive(np.array([0.6, 1.4, 2.5]), np.array([0.3, 0.4, 0.8]))
    context_y = noise.sample(np.repeat(np.linspace(0.3, 3.0, 60), 3), rng)
    u = (np.arange(256) + 0.5) / 256
    exp_crps, exp_ls = fs.expected_score(pred, noise.ppf(u[None, :], signal[:, None]), context_y, 1000, 10, 1e-12)
    n_mc = 100_000
    y = noise.sample(np.repeat(signal[:, None], n_mc, 1), rng)                                       # [3, n_mc]
    mc_crps = np.stack([fs.crps_gaussian(np.full(n_mc, m), np.full(n_mc, s), y[i])
                        for i, (m, s) in enumerate(zip(pred.mean, pred.sd))]).mean(axis=1)
    np.testing.assert_allclose(exp_crps, mc_crps, rtol=1e-2)
    many = FakePredictive(np.repeat(pred.mean, n_mc), np.repeat(pred.sd, n_mc))                       # [3 n_mc]
    mc_ls = fs.causal_bin_log_score(many, y.ravel(), context_y, 10, 1e-12)[0].reshape(3, n_mc).mean(axis=1)
    np.testing.assert_allclose(exp_ls, mc_ls, atol=0.02)


# ---------------------------------------------------------------------------- end to end with the real generator
def test_real_generator_runs_end_to_end_and_replots_deterministically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pfns4neurostim.data.synthetic_drift")
    monkeypatch.undo()                                                    # the real generator, not the stub
    from pfns4neurostim.experiments.drift_forecast_figures import replot

    path = CONFIG.with_name("drift_forecast_synthetic.yaml")
    cfg = df_mod.load_drift_forecast_config(str(path), [
        "synthetic.n_draws=2", "implants=[synth_null_sweeps,synth_gain_shuffle]", "device=cpu", "output_root=" + str(tmp_path / "out"),
        "cells_root=" + str(tmp_path / "cells"), "bootstrap.n_boot=50", "scores.expected_quantiles=8"])
    cfg.raw["models"] = {k: {"bias": 0.1 * i} for i, k in enumerate(DRIFT_MODEL_KEYS)}      # the fakes' params
    run_dir = df_mod.run(cfg, build_model=factory([]), model_version=fake_version)
    t = tables(run_dir)
    assert {"regret_true", "regret_future"} <= set(t["origins"].columns) and (t["obs"]["exp_crps"] > 0).all()
    paths = replot(run_dir)
    audit_a = pd.read_csv(Path(run_dir) / "tables" / "audit_regret.csv")
    paths_b = replot(run_dir)                                             # sessions rebuilt again: same data, same tables
    pd.testing.assert_frame_equal(audit_a, pd.read_csv(Path(run_dir) / "tables" / "audit_regret.csv"))
    assert paths == paths_b and {Path(p).suffix for p in paths} == {".csv", ".svg"}


# ----------------------------------------------------------------------------------------------------------- replot
def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def test_synthetic_replot_writes_the_audit_tables_the_figures_and_illustrations(
    synth_run: tuple[df_mod.DriftForecastConfig, dict[str, pd.DataFrame]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from pfns4neurostim.experiments.drift_forecast_figures import replot

    cfg, _ = synth_run
    run_dir = Path(cfg.run_dir)
    monkeypatch.setattr(df_mod, "synthetic_module", lambda: types.SimpleNamespace(
        COHORT=FAKE_COHORT, build_sessions=lambda block, seed: synthetic_sessions()))   # the sessions are rebuilt, not passed
    before = {f: (run_dir / "tables" / f).read_bytes() for f in ("obs.csv.gz", "origins.csv", "channel_scores.csv")}
    paths = replot(str(run_dir))
    audit = {n: pd.read_csv(run_dir / "tables" / f"{n}.csv")
             for n in ("audit_regret", "audit_rank_agreement", "audit_contrasts", "audit_error_by_steps")}
    figures = _files(run_dir / "figures")
    assert {"truth_maps.svg", "regret_by_ground_truth.svg", "mean_error_by_steps_ahead.svg"} <= set(figures)
    # one illustration per channel, on the stimulation index only (2026-12-09: no stimulation_sweep/ for synthetic
    # runs); the candidates table stays spinal only
    obs = pd.read_csv(run_dir / "tables" / "obs.csv.gz")
    channels = obs[["implant", "muscle"]].drop_duplicates()
    illus = [f for f in figures if f.startswith("forecast_illustration/")]
    assert len(illus) == len(channels) and {f.split("/")[1] for f in illus} == {"time_sweep"}
    assert not any(f.startswith("stimulation_sweep/") for f in figures)
    assert not (run_dir / "figures" / "forecast_illustration" / "candidates.csv").exists()
    assert {Path(p).suffix for p in paths} == {".csv", ".svg"} and {Path(f).suffix for f in figures} == {".svg"}
    # the tables of the run itself are never rewritten by a replot
    assert before == {f: (run_dir / "tables" / f).read_bytes() for f in before}
    # deterministic: a second replot gives the same audit tables
    replot(str(run_dir))
    for name, first in audit.items():
        pd.testing.assert_frame_equal(first, pd.read_csv(run_dir / "tables" / f"{name}.csv"))
    # the audit has every ground truth, restricted or not, for each implant x model
    reg = audit["audit_regret"]
    assert set(reg["ground_truth"]) == {"symmetric", "future", "true"} and set(reg["restricted"]) == {False, True}
    assert set(reg["implant"]) == set(IMPLANTS) and set(audit["audit_contrasts"]["b"]) == {"gp_drift", "gp_forget"}


def test_synthetic_replot_fails_fast_on_a_changed_recording_or_cohort(
    synth_run: tuple[df_mod.DriftForecastConfig, dict[str, pd.DataFrame]], tmp_path: Path
) -> None:
    import shutil

    from pfns4neurostim.experiments.drift_forecast_figures import replot

    cfg, _ = synth_run
    bad = synthetic_sessions()
    trials = bad[IMPLANTS[0]].trials
    trials.loc[trials.index[60], "y"] += 1.0
    with pytest.raises(RuntimeError, match="differ from the run"):
        replot(cfg.run_dir, sessions=bad)
    copy_dir = tmp_path / "run"
    shutil.copytree(cfg.run_dir, copy_dir)
    raw = yaml.safe_load((copy_dir / "config.yaml").read_text(encoding="utf-8"))
    raw["synthetic"]["marker"] = 99                                       # a different generator block than the run recorded
    (copy_dir / "config.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(RuntimeError, match="data cohort"):
        replot(str(copy_dir), sessions=synthetic_sessions())


# ------------------------------------------------------------------------------------------------ progress view
def test_progress_counts_cached_and_claimed_cells_per_scenario_and_protocol(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    block = {"n_draws": 2, "scenarios": {"null": {}, "gain": {}, "swap_fast": {}}, "protocols": ["sweeps", "shuffle"]}
    path = write_synthetic_config(tmp_path, synthetic=block)
    run_synthetic(df_mod.load_drift_forecast_config(path, ["run_models=[persistence]"]), [], cells_only=True)
    cfg = df_mod.load_drift_forecast_config(path)
    sessions = synthetic_sessions()
    channels = [ch for i in cfg.raw["implants"] for ch in df_mod.build_channels(sessions[i], None, cfg.window)]
    specs = df_mod.enumerate_cells(cfg, channels, {m: fake_version(m, cfg.raw["models"][m]) for m in cfg.model_keys})
    claimed = next(s for s in specs if s.model == "gp_static")
    claim = df_mod.cell_path(cfg.raw["cells_root"], "synthetic", "drift_forecast", df_mod.cell_key(claimed.identity))
    Path(claim + df_mod.CLAIM_SUFFIX).write_text("{}", encoding="utf-8")

    progress = df_mod.cell_progress(cfg, specs, cfg.raw["cells_root"])
    per_model = progress.groupby("model")[["n_cells", "n_done", "n_running"]].sum()
    n_model = len(specs) // len(cfg.model_keys)
    assert per_model.loc["persistence"].tolist() == [n_model, n_model, 0]
    assert per_model.loc["gp_static"].tolist() == [n_model, 0, 1]
    assert per_model.drop(index=["persistence", "gp_static"])["n_done"].sum() == 0

    assert run_synthetic(cfg, [], dry_run=True, progress_bar_width=10) is None
    out = capsys.readouterr().out
    gain_row = next(line for line in out.splitlines() if line.startswith("gain "))
    assert gain_row.count("[") == 1 and "(not in this run)" in gain_row          # sweeps in the run, shuffle not
    assert "(not in this run)" in next(line for line in out.splitlines() if line.startswith("swap_fast "))
    total = f"{int(per_model['n_done'].sum())}/{len(specs)}"
    assert total in next(line for line in out.splitlines() if line.startswith("TOTAL"))
