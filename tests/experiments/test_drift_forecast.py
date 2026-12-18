"""Rolling-origin drift forecast (Hyp E, Step 4): causality, shared origins, cache, scores, tables, config.

Every test that runs the experiment uses fake forecasters (Gaussian predictive, no GP / TabPFN) and synthetic sessions, so
nothing here needs the models of ``models/drift.py`` or the recorded data (one optional test reads ``data/spinal``).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.stats import norm

from pfns4neurostim.data.loaders import spinal_ordered
from pfns4neurostim.data.loaders.spinal_ordered import OrderedSpinalSession
from pfns4neurostim.evaluation import forecast_scores as fs
from pfns4neurostim.evaluation.cache import cell_key
from pfns4neurostim.experiments import drift_forecast as df_mod
from pfns4neurostim.models.forecast import DRIFT_MODEL_KEYS, DRIFT_PREDICTIVE_KIND

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "experiment" / "drift_forecast_spinal.yaml"
GRID = np.array([[i, j] for i in range(2) for j in range(3)], dtype=float)  # 6 electrodes on a 2 x 3 grid
WINDOW = GRID.shape[0]   # the synthetic sessions deliver one sweep of 6 per window, so windows coincide with sweeps
#: The seven rows of the pre-registered single-session configs (the periodic GP rows of 2026-12-17 are not among them).
V1_LINEUP: list[str] = list(DRIFT_MODEL_KEYS[:7])


# ----------------------------------------------------------------------------------------------------------- fakes
class FakePredictive:
    """Gaussian predictive (ForecastPredictive protocol)."""

    kind = "gaussian"

    def __init__(self, mean: np.ndarray, sd: np.ndarray) -> None:
        self._mean, self._sd = mean, sd

    @property
    def mean(self) -> np.ndarray:
        return self._mean

    @property
    def sd(self) -> np.ndarray:
        return self._sd

    def cdf(self, ys: np.ndarray) -> np.ndarray:
        ys = np.asarray(ys, float)
        ys = np.broadcast_to(ys, (self._mean.size, ys.shape[-1])) if ys.ndim == 1 else ys
        return norm.cdf(ys, self._mean[:, None], self._sd[:, None])

    def ppf(self, u: np.ndarray) -> np.ndarray:
        return norm.ppf(np.asarray(u, float)[None, :], self._mean[:, None], self._sd[:, None])

    def in_outer_bucket(self, y: np.ndarray) -> np.ndarray:
        return np.zeros(self._mean.size, dtype=bool)


class FakeModel:
    """Predicts ctx mean + bias + a position term; logs every fit and predict call it receives."""

    def __init__(self, key: str, seed: int, params: Mapping[str, Any], log: list[tuple[Any, ...]]) -> None:
        self.key, self.seed, self.params, self.log = key, seed, dict(params), log
        self.version = fake_version(key, params)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        self.log.append(("fit", self.key, X.copy(), t.copy(), y.copy()))
        self._y = y.copy()

    def predict(self, X: np.ndarray, t: np.ndarray) -> FakePredictive:
        self.log.append(("predict", self.key, X.copy(), t.copy()))
        mean = self._y.mean() + self.params["bias"] + 0.3 * X[:, 0] * self._y.std()
        return FakePredictive(mean, np.full(X.shape[0], self._y.std() + 0.1))

    def fit_diagnostics(self) -> dict[str, Any]:
        return {"n_fit": np.int64(len(self._y)), "bias": np.float64(self.params["bias"])}


def fake_version(key: str, params: Mapping[str, Any]) -> str:
    return f"fake-1:{key}:{sorted(params.items())}"


def factory(log: list[tuple[Any, ...]], fail_key: str | None = None) -> Any:
    def build(key: str, *, device: str, seed: int, params: Mapping[str, Any]) -> FakeModel:
        assert isinstance(seed, int) and device in ("cpu", "cuda")
        if key == fail_key:
            raise RuntimeError("boom")
        return FakeModel(key, seed, params, log)
    return build


def make_session(implant: str, muscles: list[str], n_sweeps: int, seed: int) -> OrderedSpinalSession:
    """Synthetic session: every sweep visits each electrode once, drift in sweep, electrode effect, noise."""
    rng = np.random.default_rng(seed)
    n_e = GRID.shape[0]
    rows = []
    j = 0
    for s in range(n_sweeps):
        for e in rng.permutation(n_e):
            for m, name in enumerate(muscles):
                y = 1.0 + 0.5 * e + 0.2 * s * (m + 1) + rng.normal(0, 0.1)
                rows.append(dict(j=j, sweep=s, sweep_start=float(s), sweep_complete=True, rep_package=s, electrode=int(e),
                                 p0=GRID[e, 0], p1=GRID[e, 1], emg=m, muscle=name, y=y, isvalid=1.0))
            j += 1
    return OrderedSpinalSession(implant=implant, response="evoked", emg_names=tuple(muscles), ch2xy=GRID.copy(),
                                fs=1000.0, onset=10, resp_region=(20, 30), trials=pd.DataFrame(rows))


def sessions() -> dict[str, OrderedSpinalSession]:
    return {"synthA": make_session("synthA", ["m0", "m1"], 7, 0), "synthB": make_session("synthB", ["m0", "m1", "m2"], 6, 1)}


def write_config(tmp_path: Path, **edits: Any) -> str:
    """The real config with synthetic implants, tmp output / cache roots, cpu device, small bootstrap, fake params."""
    with open(CONFIG, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw.update(implants=["synthA", "synthB"], output_root=str(tmp_path / "out"), cells_root=str(tmp_path / "cells"),
               device="cpu", window=WINDOW, origins={"first": 2, "stride": 1}, gt_window_stimulations=WINDOW)
    raw["models"] = {k: {"bias": 0.1 * i} for i, k in enumerate(V1_LINEUP)}
    raw["bootstrap"] = {"n_boot": 200, "ci_level": 0.9}
    raw.update(edits)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


def run_fake(cfg: df_mod.DriftForecastConfig, log: list[tuple[Any, ...]], **kw: Any) -> str | None:
    return df_mod.run(cfg, sessions=sessions(), build_model=factory(log, kw.pop("fail_key", None)),
                      model_version=fake_version, **kw)


def tables(run_dir: str) -> dict[str, pd.DataFrame]:
    tdir = os.path.join(run_dir, "tables")
    return {n: pd.read_csv(os.path.join(tdir, f"{n}.csv.gz" if n in ("obs", "grid") else f"{n}.csv"))
            for n in ("obs", "origins", "channel_scores", "channel_contrasts", "contrasts", "pit_hist", "grid")}


# ------------------------------------------------------------------------------------------------- pure functions
def test_scale_xy_uses_the_full_grid_extent() -> None:
    out = df_mod.scale_xy(np.array([[0.0, 0.0], [1.0, 2.0], [1.0, 1.0]]), GRID)
    np.testing.assert_allclose(out, [[0, 0], [1, 1], [1, 0.5]])
    with pytest.raises(ValueError):
        df_mod.scale_xy(np.zeros((1, 2)), np.array([[0.0, 0.0], [0.0, 1.0]]))


def test_origins_for() -> None:
    assert df_mod.origins_for(6, 2, 1) == [2, 3, 4, 5]
    assert df_mod.origins_for(9, 2, 3) == [2, 5, 8]
    assert df_mod.origins_for(2, 2, 1) == []


def test_window_ground_truth_and_clipping() -> None:
    trials = pd.DataFrame({"j": [0, 1, 2, 3, 4, 5, 6], "electrode": [0, 1, 0, 1, 0, 2, 0], "y": [1.0, 5, 3, 7, 5, 9, 100]})
    # inclusive bounds [0, 4]: the hits of j = 0..4
    np.testing.assert_allclose(df_mod.window_ground_truth(trials, 0, 4, 4), [3.0, 6.0, np.nan, np.nan])
    # bounds [4, 8], clipped to the hits that exist (4, 5, 6)
    np.testing.assert_allclose(df_mod.window_ground_truth(trials, 4, 8, 4), [(5 + 100) / 2, np.nan, 9.0, np.nan])
    # the symmetric bounds of the in-vivo rule (+-half of a centre) reproduce the pre-bounds result exactly
    assert df_mod.symmetric_window(2, 2) == (0, 4)
    rng = np.random.default_rng(0)
    many = pd.DataFrame({"j": np.arange(300), "electrode": rng.integers(0, 6, 300), "y": rng.random(300)})
    for centre, half in ((0, 40), (150, 40), (299, 128), (64, 0)):
        old = many[(many["j"] - centre).abs() <= half]
        sums = np.bincount(old["electrode"], weights=old["y"], minlength=6)
        counts = np.bincount(old["electrode"], minlength=6)
        np.testing.assert_array_equal(df_mod.window_ground_truth(many, *df_mod.symmetric_window(centre, half), 6),
                                      np.where(counts > 0, sums / np.maximum(counts, 1), np.nan))


def test_electrode_choice_pick_and_regret() -> None:
    gt = np.array([1.0, 4.0, 2.0, np.nan, 3.0])
    pick, pick_gt, regret, has = df_mod.electrode_choice(np.array([0.1, 0.9, 0.5, 0.2, 0.3]), gt)
    assert (pick, pick_gt, regret, has) == (1, 4.0, 0.0, True)
    pick, pick_gt, regret, has = df_mod.electrode_choice(np.array([0.1, 0.2, 0.9, 0.2, 0.3]), gt)
    assert pick == 2 and pick_gt == 2.0 and regret == pytest.approx((4 - 2) / (4 - 1)) and has
    # the pick has no ground truth: flagged, never imputed; the range is over the defined electrodes only
    pick, pick_gt, regret, has = df_mod.electrode_choice(np.array([0.1, 0.2, 0.3, 0.9, 0.3]), gt)
    assert pick == 3 and not has and np.isnan(pick_gt) and np.isnan(regret)
    with pytest.raises(ValueError):
        df_mod.electrode_choice(np.zeros(3), np.array([1.0, 1.0, np.nan]))
    with pytest.raises(RuntimeError):
        df_mod.electrode_choice(np.array([np.nan, 0.0]), np.array([1.0, 2.0]))


def test_bootstrap_mean_ci_hand_values() -> None:
    rng = np.random.default_rng(0)
    assert df_mod.bootstrap_mean_ci(np.array([0.3, 0.3, 0.3]), 100, 0.9, rng) == (pytest.approx(0.3), pytest.approx(0.3))
    # two units {0, 1}: the resampled mean is 0 / 0.5 / 1 w.p. 1/4, 1/2, 1/4, so the 99 % interval is [0, 1]
    lo, hi = df_mod.bootstrap_mean_ci(np.array([0.0, 1.0]), 4000, 0.99, np.random.default_rng(1))
    assert (lo, hi) == (0.0, 1.0)
    # the interval is reproducible from the generator and brackets the mean of a larger sample
    v = np.array([0.1, 0.4, -0.2, 0.3, 0.0, 0.2])
    a = df_mod.bootstrap_mean_ci(v, 500, 0.9, np.random.default_rng(7))
    assert a == df_mod.bootstrap_mean_ci(v, 500, 0.9, np.random.default_rng(7))
    assert a[0] < v.mean() < a[1]


# ------------------------------------------------------------------------------------------------------ config
def test_real_config_loads_and_lists_the_declared_models() -> None:
    cfg = df_mod.load_drift_forecast_config(str(CONFIG))
    assert cfg.model_keys == V1_LINEUP
    assert cfg.raw["origins"] == {"first": 1, "stride": 1} and cfg.raw["response"] == "evoked"
    assert cfg.window == 64 and cfg.raw["gt_window_stimulations"] == 128
    assert cfg.device_of("gp_static") == "cuda" and cfg.device_of("persistence") == "cpu"
    assert {(c["a"], c["b"]) for c in cfg.raw["contrasts"]} >= {("tabpfn_v2_5_t", "gp_static"), ("tabpfn_v2_5_t", "tabpfn_v2_5")}


@pytest.mark.parametrize("name, expected", [
    ("drift_forecast_spinal.yaml", "output/neural-drift/spinal-drift/baseline"),
    ("drift_forecast_context_sensitivity_spinal.yaml", "output/neural-drift/spinal-drift/context_sensitivity"),
    ("drift_forecast_synthetic.yaml", "output/neural-drift/drift-synthetic/forecast/recalibrated"),
])
def test_shipped_configs_write_to_output_root_slash_tag(name: str, expected: str) -> None:
    """The run directory is ``<output_root>/<tag>``: the dataset is already part of ``output_root``."""
    cfg = df_mod.load_drift_forecast_config(str(REPO / "configs" / "experiment" / name))
    assert cfg.run_dir.replace("\\", "/") == expected


def test_config_overrides_and_rejections(tmp_path: Path) -> None:
    cfg = df_mod.load_drift_forecast_config(str(CONFIG), ["implants=[rat3_C6_300uA]", "run_models=[gp_static]",
                                                         "models.gp_static.adam_steps=2"])
    assert cfg.raw["implants"] == ["rat3_C6_300uA"] and cfg.model_keys == ["gp_static"]
    with pytest.raises(KeyError):
        df_mod.load_drift_forecast_config(str(CONFIG), ["nonexistent=1"])
    base = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    def load(raw: dict[str, Any]) -> None:
        p = tmp_path / "x.yaml"
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        df_mod.load_drift_forecast_config(str(p))

    unknown = {**base, "surprise": 1}
    with pytest.raises(ValueError, match="unknown key"):
        load(unknown)
    missing = {k: v for k, v in base.items() if k != "bootstrap"}
    with pytest.raises(ValueError, match="missing key"):
        load(missing)
    with pytest.raises(ValueError, match="unknown key"):
        load({**base, "scores": {**base["scores"], "extra": 1}})
    with pytest.raises(ValueError, match="unknown model"):
        load({**base, "models": {**base["models"], "mystery": {}}})
    with pytest.raises(ValueError, match="not in models"):
        bad = copy.deepcopy(base)
        del bad["models"]["gp_drift"]
        load(bad)                                                      # a contrast names the removed model
    with pytest.raises(ValueError, match="experiment must be"):
        load({**base, "experiment": "other"})
    with pytest.raises(ValueError, match="subset"):
        load({**base, "run_models": ["persistence", "nope"]})


# --------------------------------------------------------------------------------------------- end to end (fakes)
def test_end_to_end_causality_origins_and_tables(tmp_path: Path) -> None:
    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path))
    log: list[tuple[Any, ...]] = []
    run_dir = run_fake(cfg, log)
    sess = sessions()

    # causality: t is the stimulation index; every fit sees exactly j <= T = (k + 1) W - 1 (whole windows), the targets
    # are j in (T, T + W] and the grid is queried at t = T + 1
    fits = [c for c in log if c[0] == "fit"]
    preds = [c for c in log if c[0] == "predict"]
    assert len(fits) == len(preds) > 0
    n_grid = GRID.shape[0]
    for f, p in zip(fits, preds):
        T = int(f[3].max())
        assert (T + 1) % WINDOW == 0
        np.testing.assert_array_equal(np.sort(f[3]), np.arange(T + 1))
        tgt = p[3][:-n_grid]
        assert (tgt > T).all() and (tgt <= T + WINDOW).all() and (p[3][-n_grid:] == T + 1).all()
        assert np.isfinite(f[2]).all() and f[2].min() >= 0 and f[2].max() <= 1          # X in [0, 1]
        np.testing.assert_allclose(p[2][-n_grid:], df_mod.scale_xy(GRID, GRID))         # grid queries at t = T + 1

    # one origin set for every model of a channel, equal to the declared origins
    t = tables(run_dir)
    for (implant, muscle), grp in t["origins"].groupby(["implant", "muscle"]):
        expected = df_mod.origins_for(sess[implant].n_sweeps - 1, 2, 1)
        for model, g in grp.groupby("model"):
            assert sorted(g["origin"]) == expected, (implant, muscle, model)
    assert set(t["origins"]["model"]) == set(V1_LINEUP)
    # n cells = channels x origins x models
    n_cells = sum(len(sess[i].emg_names) * (sess[i].n_sweeps - 3) for i in sess) * len(V1_LINEUP)
    assert len(t["origins"]) == n_cells

    # obs: target = every trial of sweep k + 1 of that channel; scores are the closed form on the stored mean / sd
    obs = t["obs"]
    assert (obs["window"] == obs["origin"] + 1).all()
    assert obs["steps_ahead"].between(1, WINDOW).all()
    np.testing.assert_array_equal(obs["steps_ahead"], obs["j"] - (obs["origin"] + 1) * WINDOW + 1)
    np.testing.assert_allclose(obs["crps"], fs.crps_gaussian(obs["mean"].to_numpy(), obs["sd"].to_numpy(), obs["y"].to_numpy()))
    np.testing.assert_allclose(obs["pit"], norm.cdf(obs["y"], obs["mean"], obs["sd"]))
    assert obs.groupby(["implant", "muscle", "model", "origin"]).size().eq(GRID.shape[0]).all()
    assert not obs["outer"].any() and np.isfinite(obs[["mean", "sd", "crps", "log_score", "pit"]].to_numpy()).all()
    # the central 80 % interval: Gaussian rows derive it from mean / sd, bar rows store the predictive's own ppf (the
    # fakes are Gaussian, so both routes give the same numbers here)
    np.testing.assert_allclose(obs["q_lo"], norm.ppf(0.1, obs["mean"], obs["sd"]), rtol=1e-12)
    np.testing.assert_allclose(obs["q_hi"], norm.ppf(0.9, obs["mean"], obs["sd"]), rtol=1e-12)

    # channel scores: summed CRPS and coverage recomputed from obs
    cs = t["channel_scores"].set_index(["implant", "muscle", "model"])
    for key, g in obs.groupby(["implant", "muscle", "model"]):
        assert cs.loc[key, "crps_sum"] == pytest.approx(g["crps"].sum())
        assert cs.loc[key, "n_targets"] == len(g)
        assert cs.loc[key, "pit_coverage"] == pytest.approx(g["pit"].between(0.1, 0.9).mean())
    assert (cs["n_pick_no_gt"] == 0).all()                            # complete synthetic sweeps: every pick has a GT

    # contrasts: per implant, mean over channels of log(sum CRPS a / sum CRPS b), equal weights, with an interval
    con = t["contrasts"]
    assert set(zip(con["a"], con["b"])) == {(c["a"], c["b"]) for c in cfg.raw["contrasts"]}
    for _, r in con.iterrows():
        chans = sess[r["implant"]].emg_names
        lr = [np.log(cs.loc[(r["implant"], m, r["a"]), "crps_sum"] / cs.loc[(r["implant"], m, r["b"]), "crps_sum"])
              for m in chans]
        assert r["n_channels"] == len(chans)
        assert r["mean_log_ratio"] == pytest.approx(np.mean(lr))
        assert r["ci_low"] <= r["mean_log_ratio"] <= r["ci_high"] or len(chans) < 3
        assert r["ci_low"] >= min(lr) - 1e-12 and r["ci_high"] <= max(lr) + 1e-12
    assert len(t["channel_contrasts"]) == len(cfg.raw["contrasts"]) * sum(len(sess[i].emg_names) for i in sess)

    # PIT histogram counts every target of every implant x model
    ph = t["pit_hist"]
    assert (ph.groupby(["implant", "model"])["count"].sum() == ph.groupby(["implant", "model"])["n"].first()).all()
    assert ph["bin"].max() == 9

    # resolved config
    with open(os.path.join(run_dir, "config.yaml"), encoding="utf-8") as fh:
        resolved = yaml.safe_load(fh)
    assert resolved["resolved"]["data_cohort"] == spinal_ordered.COHORT
    assert set(resolved["resolved"]["model_versions"]) == set(V1_LINEUP)


def test_electrode_choice_columns_use_the_window_ground_truth(tmp_path: Path) -> None:
    """The fake predicts a mean increasing in X[:, 0]; electrode choice must be one with p0 = max, and the regret hand-checked."""
    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path, run_models=["gp_static"]))
    run_dir = run_fake(cfg, [])
    o = tables(run_dir)["origins"]
    assert (GRID[o["pick"].to_numpy(int), 0] == 1.0).all()            # electrodes 3, 4, 5 have p0 = 1; ties -> the first (3)
    assert (o["pick"] == 3).all()
    ch = df_mod.build_channels(sessions()["synthA"], ["m0"], WINDOW)[0]
    r = o[(o["implant"] == "synthA") & (o["muscle"] == "m0") & (o["origin"] == 2)].iloc[0]
    gt = df_mod.window_ground_truth(ch.trials, *df_mod.symmetric_window(3 * WINDOW, WINDOW), 6)   # origin 2: T + 1 = 3 W
    assert r["regret_rel"] == pytest.approx((gt.max() - gt[3]) / (gt.max() - gt.min()))


def test_rerun_hits_the_cache_and_a_param_change_misses(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    cfg = df_mod.load_drift_forecast_config(path)
    log: list[tuple[Any, ...]] = []
    run_fake(cfg, log)
    n_first = len(log)
    assert n_first > 0
    first = tables(cfg.run_dir)["channel_scores"]

    log.clear()
    run_fake(cfg, log)
    assert log == []                                                  # every cell served from the cache: no refit
    pd.testing.assert_frame_equal(first, tables(cfg.run_dir)["channel_scores"])

    cfg2 = df_mod.load_drift_forecast_config(path, ["models.gp_static.bias=9.0"])
    log.clear()
    run_fake(cfg2, log)
    refit = {c[1] for c in log if c[0] == "fit"}
    assert refit == {"gp_static"}                                     # only the changed model is recomputed

    cfg3 = df_mod.load_drift_forecast_config(path, ["seed=7"])
    log.clear()
    run_fake(cfg3, log)
    assert {c[1] for c in log if c[0] == "fit"} == set(V1_LINEUP)   # the seed is part of the identity

    cfg4 = df_mod.load_drift_forecast_config(path, ["device=cuda", "accept_devices=[]"])
    log.clear()
    run_fake(cfg4, log)
    on_default = {m for m in V1_LINEUP if m not in (cfg.raw["model_devices"] or {})}
    assert {c[1] for c in log if c[0] == "fit"} == on_default          # so is the device (models on the default one)


def test_cache_identity_ignores_table_only_settings(tmp_path: Path) -> None:
    """pit_bins / gt window / bootstrap only shape the tables (cache hit); pit_coverage sets the stored quantile levels
    of the bar-predictive rows (miss for those only); log_score_bins changes the stored scores (miss)."""
    path = write_config(tmp_path)
    log: list[tuple[Any, ...]] = []
    cfg = df_mod.load_drift_forecast_config(path)
    run_fake(cfg, log)
    log.clear()
    cfg2 = df_mod.load_drift_forecast_config(path, ["scores.pit_bins=5", "gt_window_stimulations=2", "bootstrap.n_boot=50"])
    run_fake(cfg2, log)
    assert log == []
    cfg2b = df_mod.load_drift_forecast_config(path, ["scores.pit_coverage=0.9"])
    run_fake(cfg2b, log)
    assert {c[1] for c in log if c[0] == "fit"} == {m for m in V1_LINEUP if DRIFT_PREDICTIVE_KIND[m] == "bars"}
    log.clear()
    cfg3 = df_mod.load_drift_forecast_config(path, ["scores.log_score_bins=5"])
    run_fake(cfg3, log)
    assert {c[1] for c in log if c[0] == "fit"} == set(V1_LINEUP)


def test_split_runs_share_the_cache(tmp_path: Path) -> None:
    """A run limited to one implant / model subset caches cells that the full run then reuses."""
    path = write_config(tmp_path)
    log: list[tuple[Any, ...]] = []
    part = df_mod.load_drift_forecast_config(path, ["implants=[synthA]", "run_models=[gp_static, persistence]", "tag=part"])
    run_fake(part, log)
    assert {c[1] for c in log if c[0] == "fit"} == {"gp_static", "persistence"}
    n_part = len([c for c in log if c[0] == "fit"])
    log.clear()
    run_fake(df_mod.load_drift_forecast_config(path), log)
    fits = [c for c in log if c[0] == "fit"]
    n_total = sum(len(s.emg_names) * (s.n_sweeps - 3) for s in sessions().values()) * len(V1_LINEUP)
    assert len(fits) == n_total - n_part


def test_dry_run_counts_cells_and_fits_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path, run_models=["gp_static"]))
    log: list[tuple[Any, ...]] = []
    assert run_fake(cfg, log, dry_run=True) is None
    out = capsys.readouterr().out
    n = sum(len(s.emg_names) * (s.n_sweeps - 3) for s in sessions().values())
    assert f"gp_static: {n} cells, 0 cached, {n} to compute" in out and log == []
    run_fake(cfg, log)
    run_fake(cfg, log, dry_run=True)
    assert f"gp_static: {n} cells, {n} cached, 0 to compute" in capsys.readouterr().out


def test_a_failed_cell_writes_no_tables_but_keeps_finished_cells(tmp_path: Path) -> None:
    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path))
    log: list[tuple[Any, ...]] = []
    with pytest.raises(RuntimeError, match="cell\\(s\\) failed"):
        run_fake(cfg, log, fail_key="gp_forget")
    assert not os.path.isdir(os.path.join(cfg.run_dir, "tables"))
    log.clear()
    run_fake(cfg, log)                                                # resumes: only the failed model is fitted
    assert {c[1] for c in log if c[0] == "fit"} == {"gp_forget"}


def test_cell_identity_fields(tmp_path: Path) -> None:
    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path))
    ch = df_mod.build_channels(sessions()["synthA"], ["m0"], WINDOW)
    versions = {m: fake_version(m, cfg.raw["models"][m]) for m in cfg.model_keys}
    specs = df_mod.enumerate_cells(cfg, ch, versions)
    ident = specs[0].identity
    assert set(ident) == {"cache_version", "experiment", "data_cohort", "response", "implant", "muscle", "origin", "model",
                          "model_version", "params", "scores", "window", "seed", "device"}
    assert set(ident["scores"]) == {"crps_levels", "log_score_bins", "log_score_floor"}
    assert len({cell_key(s.identity) for s in specs}) == len(specs)


#: Cell identities and keys captured from the code BEFORE the synthetic arm was added (2026-12-07): the in-vivo cache
#: (``output/cells/spinal/drift_forecast``) stays valid only while these never change.
PRE_SYNTHETIC_FIXTURE_IDENTITY: dict[str, Any] = {
    "cache_version": 2, "data_cohort": "spinal-ordered-2026-11-25", "device": "cpu", "experiment": "drift_forecast",
    "implant": "synthA", "model": "gp_static", "model_version": "fake-1:gp_static:[('bias', 0.30000000000000004)]",
    "muscle": "m0", "origin": 2, "params": {"bias": 0.30000000000000004}, "response": "evoked",
    "scores": {"crps_levels": 1000, "log_score_bins": 10, "log_score_floor": 1e-12}, "seed": 42, "window": 6}
PRE_SYNTHETIC_FIXTURE_KEYS: dict[str, str] = {"gp_static": "ef389bce03f4", "tabpfn_v2_5_t": "bfef1ac9c3af"}
PRE_SYNTHETIC_REAL_CONFIG_KEYS: dict[str, str] = {"gp_static": "2f798a14614f", "tabpfn_v2_5_t": "e795abe973a7"}


def test_spinal_cell_identity_is_byte_identical_to_the_pre_synthetic_code(tmp_path: Path) -> None:
    """Guards the in-vivo cache: dict, key and cache path of a spinal cell must not move (no cache-version bump)."""
    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path))
    ch = df_mod.build_channels(sessions()["synthA"], ["m0"], WINDOW)
    versions = {m: fake_version(m, cfg.raw["models"][m]) for m in cfg.model_keys}
    specs = {(s.model, s.origin): s for s in df_mod.enumerate_cells(cfg, ch, versions)}
    assert specs[("gp_static", 2)].identity == PRE_SYNTHETIC_FIXTURE_IDENTITY
    for model, key in PRE_SYNTHETIC_FIXTURE_KEYS.items():
        assert cell_key(specs[(model, 2)].identity) == key
    # the real, unmodified spinal YAML (its own params and devices; one line, `dataset: spinal`, was added to it)
    real = df_mod.load_drift_forecast_config(str(CONFIG), [f"window={WINDOW}"])
    real_ch = df_mod.build_channels(make_session("rat3_C6_300uA", ["m0"], 5, 0), ["m0"], WINDOW)
    real_specs = {(s.model, s.origin): s for s in df_mod.enumerate_cells(
        real, real_ch, {m: f"v:{m}" for m in real.model_keys})}
    for model, key in PRE_SYNTHETIC_REAL_CONFIG_KEYS.items():
        assert cell_key(real_specs[(model, 1)].identity) == key
    assert "truth_scores" not in real_specs[("gp_static", 1)].identity
    # the cache path segment: <cells_root>/spinal/drift_forecast/<key>.json
    run_fake(cfg, [])
    root = tmp_path / "cells" / "spinal" / "drift_forecast"
    assert (root / f"{PRE_SYNTHETIC_FIXTURE_KEYS['gp_static']}.json").is_file()
    assert cfg.run_dir == str(tmp_path / "out" / "baseline")


def test_lanes_compute_cells_without_tables_then_a_plain_run_assembles(tmp_path: Path) -> None:
    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path))
    log: list[tuple[Any, ...]] = []
    lane = df_mod.run(cfg, sessions=sessions(), build_model=factory(log, None), model_version=fake_version,
                      cells_only=True, claim_ttl_s=600.0)
    assert lane == cfg.run_dir and not os.path.isdir(os.path.join(cfg.run_dir, "tables"))
    n_fits = len([c for c in log if c[0] == "fit"])
    assert n_fits > 0
    run_fake(cfg, log)                                                 # every cell cached: no new fit, tables written
    assert len([c for c in log if c[0] == "fit"]) == n_fits
    assert os.path.isfile(os.path.join(cfg.run_dir, "tables", "channel_scores.csv"))
    with pytest.raises(ValueError, match="cells_only"):
        df_mod.run(cfg, sessions=sessions(), build_model=factory(log, None), model_version=fake_version,
                   claim_ttl_s=600.0)


def test_failing_causality_guard_and_flat_context_are_loud(tmp_path: Path) -> None:
    """A degenerate channel (constant y) must raise rather than score on empty bins."""
    s = make_session("flat", ["m0"], 5, 3)
    s.trials["y"] = 1.0
    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path, implants=["flat"]))
    with pytest.raises(RuntimeError, match="cell\\(s\\) failed"):
        df_mod.run(cfg, sessions={"flat": s}, build_model=factory([]), model_version=fake_version)


# ------------------------------------------------------------------------------------------ recorded data (optional)
@pytest.mark.skipif(not (REPO / "data" / "spinal" / "rat3_C6_300uA.pkl").exists(), reason="data/spinal absent")
def test_recorded_rat3_c6_with_fake_models(tmp_path: Path) -> None:
    cfg = df_mod.load_drift_forecast_config(
        write_config(tmp_path, implants=["rat3_C6_300uA"], data_root=str(REPO / "data"), muscles=None,
                     run_models=["gp_static", "persistence"]))
    log: list[tuple[Any, ...]] = []
    df_mod.run(cfg, build_model=factory(log), model_version=fake_version)
    t = tables(cfg.run_dir)
    assert set(t["origins"]["model"]) == {"gp_static", "persistence"}
    s = spinal_ordered.load_ordered_session("rat3_C6_300uA", data_root=str(REPO / "data"))
    assert sorted(t["origins"]["origin"].unique()) == df_mod.origins_for(int(s.trials["j"].max()) // WINDOW, 2, 1)
    for f in (c for c in log if c[0] == "fit"):
        assert f[2].min() >= 0.0 and f[2].max() <= 1.0 and np.isfinite(f[4]).all()


# ------------------------------------------------------------------------------------------------ stored quantiles
def test_only_bar_predictive_cells_store_quantiles_and_key_them() -> None:
    cfg = df_mod.load_drift_forecast_config(str(CONFIG), [f"window={WINDOW}"])
    channels = df_mod.build_channels(next(iter(sessions().values())), None, WINDOW)
    specs = df_mod.enumerate_cells(cfg, channels[:1], {m: fake_version(m, cfg.raw["models"][m]) for m in V1_LINEUP})
    for spec in specs:
        if DRIFT_PREDICTIVE_KIND[spec.model] == "bars":
            assert spec.identity["stored_quantiles"] == pytest.approx([0.1, 0.9])
        else:
            assert "stored_quantiles" not in spec.identity
    log: list[tuple[Any, ...]] = []
    params = {m: {"bias": 0.0} for m in V1_LINEUP}
    cfg.raw["models"] = params
    for model in ("tabpfn_v2_5_t", "gp_static"):
        spec = next(s for s in specs if s.model == model)
        _, arrays = df_mod.compute_cell(spec, cfg, factory(log))
        assert ("q_lo" in arrays) == (model == "tabpfn_v2_5_t")


def test_a_gaussian_model_returning_a_bar_predictive_raises() -> None:
    class BarFake(FakePredictive):
        kind = "bars"

    class BarModel(FakeModel):
        def predict(self, X: np.ndarray, t: np.ndarray) -> FakePredictive:
            p = super().predict(X, t)
            return BarFake(p.mean, p.sd)

    cfg = df_mod.load_drift_forecast_config(str(CONFIG), [f"window={WINDOW}"])
    cfg.raw["models"] = {m: {"bias": 0.0} for m in V1_LINEUP}
    channels = df_mod.build_channels(next(iter(sessions().values())), None, WINDOW)
    spec = next(s for s in df_mod.enumerate_cells(cfg, channels[:1], {m: "v" for m in V1_LINEUP})
                if s.model == "gp_static")
    with pytest.raises(RuntimeError, match="declared Gaussian"):
        df_mod.compute_cell(spec, cfg, lambda key, *, device, seed, params: BarModel(key, seed, params, []))


# ------------------------------------------------------------------------------------------- context sampling (Sobol)
def _big_session_trials(n_sweeps: int = 6, side: int = 8) -> tuple[pd.DataFrame, np.ndarray]:
    grid = np.array([[i, j] for i in range(side) for j in range(side)], dtype=float)
    rows = [dict(window=s, electrode=e) for s in range(n_sweeps) for e in range(side * side)]
    return pd.DataFrame(rows), df_mod.scale_xy(grid, grid)


@pytest.mark.parametrize("n", [1, 10, 33, 63])
def test_sobol_mask_takes_n_distinct_electrodes_per_sweep(n: int) -> None:
    trials, gx = _big_session_trials()
    mask = df_mod.sobol_context_mask(trials, gx, n, seed=3)
    per_sweep = trials[mask].groupby("window")["electrode"].agg(["size", "nunique"])
    assert (per_sweep["size"] == n).all() and (per_sweep["nunique"] == n).all()
    np.testing.assert_array_equal(mask, df_mod.sobol_context_mask(trials, gx, n, seed=3))      # deterministic
    assert not np.array_equal(mask, df_mod.sobol_context_mask(trials, gx, n, seed=4))           # seed matters


def test_sobol_mask_is_causal_and_moves_between_sweeps() -> None:
    """A sweep's subset ignores later sweeps (truncating the session leaves it unchanged); sweeps differ."""
    trials, gx = _big_session_trials(n_sweeps=6)
    full = df_mod.sobol_context_mask(trials, gx, 10, seed=0)
    short = trials["window"] <= 3
    np.testing.assert_array_equal(full[short.to_numpy()], df_mod.sobol_context_mask(trials[short], gx, 10, seed=0))
    sets = [frozenset(trials.loc[full & (trials["window"] == s).to_numpy(), "electrode"]) for s in range(6)]
    assert len(set(sets)) == 6


def test_sobol_mask_spreads_points_over_the_array() -> None:
    """At n = 16 of 64, every 4 x 4 quadrant of the 8 x 8 array gets 4 electrodes in the first sweep."""
    trials, gx = _big_session_trials(n_sweeps=1)
    mask = df_mod.sobol_context_mask(trials, gx, 16, seed=7)
    chosen = gx[trials.loc[mask, "electrode"].to_numpy()]                          # [16, 2]
    quads = (chosen[:, 0] >= 0.5).astype(int) * 2 + (chosen[:, 1] >= 0.5).astype(int)
    assert np.bincount(quads, minlength=4).tolist() == [4, 4, 4, 4]


def test_sobol_mask_keeps_a_partial_sweep_whole() -> None:
    trials, gx = _big_session_trials(n_sweeps=2)
    trials = trials[(trials["window"] == 0) | (trials["electrode"] < 5)].reset_index(drop=True)  # sweep 1: 5 electrodes
    mask = df_mod.sobol_context_mask(trials, gx, 10, seed=0)
    assert mask[(trials["window"] == 1).to_numpy()].all()
    with pytest.raises(ValueError, match="n_per_window"):
        df_mod.sobol_context_mask(trials, gx, 0, seed=0)


def _sampling(n_per_window: list[int], n_draws: int = 2, full: bool = True) -> dict[str, Any]:
    return {"method": "sobol", "n_per_window": n_per_window, "n_draws": n_draws, "include_full_array": full}


def test_context_sampling_config_validation(tmp_path: Path) -> None:
    ok = df_mod.load_drift_forecast_config(write_config(tmp_path, context_sampling=_sampling([2, 4])))
    assert ok.raw["context_sampling"]["n_per_window"] == [2, 4]
    for bad in (_sampling([]), _sampling([2, 2]), _sampling([0]), {**_sampling([2]), "method": "random"},
                {**_sampling([2]), "n_draws": 0}, {"method": "sobol"}):
        with pytest.raises(ValueError, match="context_sampling"):
            df_mod.load_drift_forecast_config(write_config(tmp_path, context_sampling=bad))
    real = REPO / "configs" / "experiment" / "drift_forecast_context_sensitivity_spinal.yaml"
    cfg = df_mod.load_drift_forecast_config(str(real))
    assert cfg.raw["implants"] == ["rat3_C6_300uA", "rat2_C6_300uA", "rat1_midC4_500uA"]
    assert cfg.window == 64 and cfg.raw["gt_window_stimulations"] == 128
    assert cfg.raw["context_sampling"]["n_per_window"] == [10, 20, 30, 40, 50]


def test_full_array_cells_keep_the_baseline_identity(tmp_path: Path) -> None:
    base = df_mod.load_drift_forecast_config(write_config(tmp_path))
    sens = df_mod.load_drift_forecast_config(write_config(tmp_path, context_sampling=_sampling([2, 4], n_draws=2)))
    channels = df_mod.build_channels(sessions()["synthA"], None, WINDOW)
    versions = {m: fake_version(m, base.raw["models"][m]) for m in V1_LINEUP}
    b = df_mod.enumerate_cells(base, channels, versions)
    s = df_mod.enumerate_cells(sens, channels, versions)
    assert len(s) == len(b) * (1 + 2 * 2)
    full = [c for c in s if c.sampling is None]
    assert [cell_key(c.identity) for c in full] == [cell_key(c.identity) for c in b]
    sampled = [c for c in s if c.sampling is not None]
    assert all(c.identity["context_sampling"]["n_per_window"] == c.sampling[0] for c in sampled)
    assert len({cell_key(c.identity) for c in s}) == len(s)
    # every muscle of an implant gets the same subset
    m0 = next(c for c in sampled if c.channel.muscle == "m0" and c.sampling == (2, 1))
    m1 = next(c for c in sampled if c.channel.muscle == "m1" and c.sampling == (2, 1))
    np.testing.assert_array_equal(m0.channel.trials.loc[m0.context_mask, "j"], m1.channel.trials.loc[m1.context_mask, "j"])


def test_sampled_run_fits_on_the_subset_and_scores_the_whole_sweep(tmp_path: Path) -> None:
    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path, context_sampling=_sampling([2], n_draws=2)))
    log: list[tuple[Any, ...]] = []
    run_dir = run_fake(cfg, log)
    fits = [c for c in log if c[0] == "fit"]
    sizes = sorted({len(c[4]) for c in fits})
    # synthA has 2 muscles x 6 electrodes; at n = 2 a fit at origin k holds 2 (k + 1) rows, the full array 6 (k + 1)
    assert 2 * 3 in sizes and 6 * 3 in sizes
    t = tables(run_dir)
    assert set(t["channel_scores"]["sampling"]) == {"sobol", "full"}
    full = t["channel_scores"][t["channel_scores"]["sampling"] == "full"]
    assert set(full["n_per_window"]) == {GRID.shape[0]} and set(full["draw"]) == {0}
    # targets: the whole next sweep for every sampling
    n_t = t["obs"].groupby(["sampling", "n_per_window", "draw", "implant", "muscle", "model", "origin"]).size()
    assert n_t.nunique() == 1 and int(n_t.iloc[0]) == GRID.shape[0]
    assert set(t["contrasts"].groupby(["n_per_window", "draw"]).size()) == {len(cfg.raw["contrasts"]) * 2}


def test_sampled_run_replots_its_sensitivity_figure(tmp_path: Path) -> None:
    from pfns4neurostim.experiments.drift_forecast_figures import replot
    from pfns4neurostim.visualization import drift_forecast as viz

    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path, context_sampling=_sampling([2, 4], n_draws=2)))
    run_dir = run_fake(cfg, [])
    t = tables(run_dir)
    from pfns4neurostim.experiments.drift_forecast_figures import load_trials
    trials, _ = load_trials(dict(cfg.raw, data_root="unused"), ["synthA", "synthB"], sessions=sessions())
    ranges = viz.response_ranges(trials)
    sens = viz.context_sensitivity_table(t["channel_scores"], ranges)
    assert set(sens.loc[sens["sampling"] == "sobol", "n_draws"]) == {2}
    # absolute: mean over draws of crps_sum / n_targets / the channel's response range, no other model involved
    cs = t["channel_scores"]
    one = cs[(cs["implant"] == "synthA") & (cs["muscle"] == "m0") & (cs["model"] == "tabpfn_v2_5_t")
             & (cs["n_per_window"] == 2)]
    span = ranges.set_index(["implant", "muscle"]).loc[("synthA", "m0"), "response_range"]
    want = (one["crps_sum"] / one["n_targets"]).mean() / span
    got = sens[(sens["implant"] == "synthA") & (sens["muscle"] == "m0") & (sens["model"] == "tabpfn_v2_5_t")
               & (sens["n_per_window"] == 2)]["crps_per_range"].iloc[0]
    assert got == pytest.approx(want)
    # the x axis: the replot's recomputed masks are the run's own (same seed), so they keep what the cells were fitted on
    from pfns4neurostim.experiments.drift_forecast_figures import context_kept_per_window
    _, xy = load_trials(dict(cfg.raw, data_root="unused"), ["synthA", "synthB"], sessions=sessions())
    kept = context_kept_per_window(trials, xy, [2, 4], 2, cfg.seed)
    ch = df_mod.build_channels(sessions()["synthA"], None, int(cfg.raw["window"]))[0]
    masks = [df_mod.sobol_context_mask(ch.trials, ch.grid_X, 2, df_mod.seed_for(df_mod.CONTEXT_SEED_NAME, "synthA", 2, d,
                                                                                  base_seed=cfg.seed)) for d in range(2)]
    w = ch.trials["window"].to_numpy(int)
    want_kept = np.mean([np.bincount(w[m], minlength=w.max() + 1) for m in masks])
    got_kept = kept.set_index(["implant", "muscle", "n_per_window"]).loc[("synthA", ch.muscle, 2), "kept_per_window"]
    assert got_kept == pytest.approx(want_kept)
    full = kept[kept["n_per_window"] == GRID.shape[0]]
    assert (full["kept_per_window"] >= kept.groupby(["implant", "muscle"])["kept_per_window"].transform("max")
            [full.index]).all()
    ns, xs = viz.sensitivity_x(sens, kept)
    assert ns[-1] == GRID.shape[0] and (np.diff(xs) > 0).all()
    with pytest.raises(ValueError, match="kept lacks"):
        viz.sensitivity_x(sens, kept[kept["n_per_window"] != 2])
    paths = replot(run_dir, sessions=sessions())
    # synthA and synthB are two animals ("synthA", "synthB"): the pooled figure, then one per animal
    assert [os.path.basename(p) for p in paths] == ["context_sensitivity.svg", "context_sensitivity_synthA.svg",
                                                   "context_sensitivity_synthB.svg"]
    with pytest.raises(ValueError, match="n_per_window"):
        viz.context_sensitivity_table(cs.drop(columns="n_per_window"), ranges)


def test_a_cell_cached_on_another_accepted_device_is_reused_and_recorded(tmp_path: Path) -> None:
    """A lane computed gp_static on cuda; a run that would compute it on cpu takes the cached cell (accept_devices)."""
    lane = df_mod.load_drift_forecast_config(write_config(tmp_path, run_models=["gp_static"],
                                                          model_devices={"gp_static": "cuda"}))
    run_fake(lane, [], cells_only=True)
    log: list[tuple[Any, ...]] = []
    cfg = df_mod.load_drift_forecast_config(write_config(tmp_path, model_devices={"gp_static": "cpu"}))
    run_fake(cfg, log)
    assert "gp_static" not in {c[1] for c in log if c[0] == "fit"}
    o = tables(cfg.run_dir)["origins"]
    assert set(o.loc[o["model"] == "gp_static", "device"]) == {"cuda"}
    assert set(o.loc[o["model"] != "gp_static", "device"]) == {"cpu"}
    strict = df_mod.load_drift_forecast_config(write_config(tmp_path, model_devices={"gp_static": "cpu"},
                                                            accept_devices=[]))
    log.clear()
    run_fake(strict, log)
    assert "gp_static" in {c[1] for c in log if c[0] == "fit"}       # without accept_devices it is recomputed
