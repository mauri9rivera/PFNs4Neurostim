"""E1 (map vs optimum): hand-designed and Halton baselines, budget readouts, selective cross, and one tiny run."""
from __future__ import annotations

import itertools
import os
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from scipy import stats

from pfns4neurostim.acquisition.registry import build_acquisition
from pfns4neurostim.analysis import bed_budget_readouts as e1
from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.evaluation import reconstruction as rc
from pfns4neurostim.evaluation.cache import CellStore, cell_key
from pfns4neurostim.experiments import bed_reconstruction as br
from pfns4neurostim.models.registry import build_surrogate
from pfns4neurostim.seeding import rng_for

SEED = 7
GP_FIXED = {"lengthscale": 0.3, "outputscale": 1.0, "noise": 0.05}
AXES = ("w", "f", "d")
INHOUSE = "configs/experiment/bed_reconstruction_inhouse.yaml"
INHOUSE_E1 = "configs/experiment/bed_reconstruction_inhouse_e1.yaml"


def _grid(m: int, n_trials: int = 3, task_id: str = "toy/t0") -> ReconTask:
    """An m x m x m grid with unevenly spaced levels and a held-back truth."""
    levels = np.arange(m, dtype=float) ** 2
    X = np.array(list(itertools.product(levels, levels, levels)))                        # [m^3, 3]
    u = X / levels.max()
    truth = u[:, 0] + 0.5 * u[:, 1] * u[:, 2]                                            # [S]
    rng = np.random.default_rng(1)
    trials = tuple(t + 0.05 * rng.standard_normal(n_trials) for t in truth)
    return ReconTask(task_id=task_id, dataset="toy", axes=AXES, X_sites=X, trials=trials, truth=truth,
                     meta={"subject": "s0", "channel": task_id[-2:], "cohort": "toy-v1"})


def _ranks(task: ReconTask, sites: np.ndarray) -> np.ndarray:
    """Level index of every listed site on every axis, shape [n, D]."""
    return np.column_stack([np.searchsorted(np.unique(task.X_sites[:, j]), task.X_sites[sites, j]) for j in range(3)])


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------
def test_one_factor_is_three_lines_through_the_control() -> None:
    task, control = _grid(7), {"w": 3, "f": 4, "d": 1}
    sites = rc.one_factor_sites(task, control, 1)
    ranks = _ranks(task, sites)
    assert sites.size == 19 == len(set(sites.tolist()))
    off = (ranks != np.array([3, 4, 1])).sum(axis=1)                      # axes away from control
    assert off.max() == 1 and (off == 0).sum() == 1                       # the centre is measured once
    twice = rc.one_factor_sites(task, control, 2)
    assert np.array_equal(twice, np.concatenate([sites, sites]))          # one sweep after the other


@pytest.mark.parametrize("control,expected", [({"w": 3, "f": 3, "d": 3}, 49), ({"w": 3, "f": 4, "d": 1}, 60)])
def test_watson_pairwise_counts(control: dict[str, int], expected: int) -> None:
    """Three planes of 5x3 + 3x5 - 3x3 = 21 sites; the planes share 3 lines of 5 less 2 repeats of the centre, or 3 sites."""
    task = _grid(7)
    sites = rc.watson_pairwise_sites(task, control, [0, 2, 3, 4, 6], [0, 3, 6], 1)
    assert sites.size == expected == len(set(sites.tolist()))
    away = _ranks(task, sites) != np.array([control[a] for a in AXES])
    assert away.sum(axis=1).max() == 2                                    # never three factors away from control


def test_watson_block_levels_and_order() -> None:
    task = _grid(7)
    sites = rc.watson_pairwise_sites(task, {"w": 1, "f": 1, "d": 1}, [0, 2, 3, 4, 6], [0, 3, 6], 1)
    first = _ranks(task, sites[:15])                                      # block w x f, d at control
    assert first.tolist() == [[w, f, 1] for f in (0, 3, 6) for w in (0, 2, 3, 4, 6)]


def test_fixed_rules_reject_bad_declarations() -> None:
    task = _grid(4)
    good = {"w": 0, "f": 0, "d": 0}
    for control, repeats in (({"w": 0, "f": 0}, 1), ({**good, "d": 4}, 1), (good, 0), (good, 4)):
        with pytest.raises(ValueError):                                   # missing axis, level, repeats (3 trials a site)
            rc.one_factor_sites(task, control, repeats)
    with pytest.raises(ValueError):
        rc.watson_pairwise_sites(task, good, [0, 0, 1], [0, 1], 1)        # repeated level
    holed = ReconTask(task_id="h", dataset="toy", axes=AXES, X_sites=task.X_sites[1:], trials=task.trials[1:])
    with pytest.raises(ValueError, match="not a site"):                   # a declared condition is never dropped
        rc.one_factor_sites(holed, good, 1)


def test_halton_is_distinct_spread_and_reproducible() -> None:
    task = _grid(5)
    a = rc.halton_sites(task, 50, rng_for("h", 0), True)
    assert len(set(a.tolist())) == 50
    assert np.array_equal(a, rc.halton_sites(task, 50, rng_for("h", 0), True))
    assert not np.array_equal(a, rc.halton_sites(task, 50, rng_for("h", 1), True))
    assert np.array_equal(a[:20], rc.halton_sites(task, 20, rng_for("h", 0), True))      # a prefix is the shorter design
    counts = np.array([np.bincount(_ranks(task, a)[:, j], minlength=5) for j in range(3)])
    assert counts.min() >= 7 and counts.max() <= 13                       # 10 per level on average, uneven levels or not
    assert sorted(rc.halton_sites(task, 125, rng_for("h", 0), True)) == list(range(125))
    with pytest.raises(ValueError):
        rc.halton_sites(task, 126, rng_for("h", 0), True)


def test_halton_snaps_to_the_nearest_unused_site() -> None:
    """Plain Halton in 1-D is 0, 1/2, 1/4, 3/4: on 2 sites at ranks 0.25 / 0.75 it takes 0, then a tie, then none."""
    task = ReconTask(task_id="l", dataset="toy", axes=("x",), X_sites=np.array([[0.0], [9.0], [10.0], [11.0]]),
                     trials=tuple(np.array([1.0]) for _ in range(4)))
    # ranks 1/8, 3/8, 5/8, 7/8: 0 -> site 0; 1/2 ties sites 1 and 2 -> lowest; 1/4 -> 1 used, 0 used -> 2; 3/4 -> 3
    assert rc.halton_sites(task, 4, rng_for("x"), False).tolist() == [0, 1, 2, 3]


def test_ordered_design_is_scored_at_every_prefix() -> None:
    task = _grid(4)
    split = rc.split_task(task, 0.0, SEED)
    seq = rc.run_ordered_design(task, split, {"name": "halton", "scramble": True}, budget=10, n_init=3, requery=True,
                                rng=rng_for("o"))
    assert seq.eval_steps() == list(range(3, 11)) and set(seq.trial_indices) == {0}
    with pytest.raises(ValueError, match="held_out"):
        rc.run_ordered_design(task, rc.split_task(task, 0.25, SEED), {"name": "halton", "scramble": True}, budget=10,
                              n_init=3, requery=True, rng=rng_for("o"))


# ---------------------------------------------------------------------------
# Optimisation acquisitions inside the reconstruction loop
# ---------------------------------------------------------------------------
def test_ei_uses_the_scaled_incumbent_and_the_scaled_posterior() -> None:
    """The first acquired site equals Jones EI computed by hand on min-max scaled observations (incumbent 1)."""
    task = _grid(4)
    split = rc.split_task(task, 0.0, SEED)
    spec, params = build_acquisition("ei")
    gp = build_surrogate("gp_naive", **GP_FIXED)
    seq = rc.run_active_design(task, split, gp, spec, params, budget=6, n_init=5, requery=True, online_y="minmax",
                               rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for("a"))
    y = np.array(seq.values[:5])
    fresh = build_surrogate("gp_naive", **GP_FIXED)
    X = rc.unit_sites(task)
    fresh.fit(X[seq.site_indices[:5]], (y - y.min()) / np.ptp(y))
    mean, std = fresh.predict_marginals(X)
    z = (mean - 1.0) / std
    assert seq.site_indices[5] == int(np.argmax((mean - 1.0) * stats.norm.cdf(z) + std * stats.norm.pdf(z)))


def test_ts_joint_runs_on_a_gp_and_refuses_a_marginal_only_model() -> None:
    task = _grid(4)
    split = rc.split_task(task, 0.0, SEED)
    spec, params = build_acquisition("ts_joint")

    def go(surrogate: Any) -> rc.QuerySequence:
        return rc.run_active_design(task, split, surrogate, spec, params, budget=8, n_init=3, requery=True,
                                    online_y="minmax", rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for("a"))

    a, b = go(build_surrogate("gp_naive", **GP_FIXED)), go(build_surrogate("gp_naive", **GP_FIXED))
    assert a.site_indices == b.site_indices and len(a) == 8
    with pytest.raises(NotImplementedError):
        go(SimpleNamespace(supports_joint=False))


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------
def test_region_r2_by_hand() -> None:
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])      # variance 8.25
    regions = e1.region_sites(y, 0.1, 0.5)
    assert regions["top"].tolist() == [9] and regions["bottom"].tolist() == [0, 1, 2, 3, 4]
    pred = y.copy()
    pred[9] = 7.0                                                         # error 2 at the only top site
    pred[0] = 1.0                                                         # error 1 in the bottom half
    assert e1.region_r2(y, pred, regions["top"]) == pytest.approx(1.0 - 4.0 / 8.25)
    assert e1.region_r2(y, pred, regions["bottom"]) == pytest.approx(1.0 - 0.2 / 8.25)
    assert e1.region_r2(y, pred, np.arange(10)) == pytest.approx(rc.READOUTS["r2"](y, pred, pred, 1.0, 1))
    assert e1.region_sites(np.array([1.0, 1.0, 1.0, 0.0]), 0.25, 0.5)["top"].tolist() == [0]     # tie: lowest index
    assert e1.region_sites(np.arange(343.0), 0.1, 0.5)["bottom"].size == 172
    for top, bottom in ((0.0, 0.5), (0.6, 0.5), (0.01, 0.5)):
        with pytest.raises(ValueError):
            e1.region_sites(y, top, bottom)
    with pytest.raises(RuntimeError):
        e1.region_r2(y, np.full(10, np.nan), regions["top"])


def test_regrets_by_hand() -> None:
    y = np.array([0.0, 2.0, 6.0, 10.0])                                   # range 10, optimum 10
    out = e1.regrets(y, [0, 2, 2], np.array([0.0, 5.0, 1.0, 1.0]))        # recommends site 1
    assert out["recommended_regret"] == pytest.approx(0.8)
    assert out["best_queried_regret"] == pytest.approx(0.4)
    assert out["cumulative_regret"] == pytest.approx((10 + 4 + 4) / 10)
    flat = e1.regrets(y, [0], np.ones(4))                                 # no recommendation: a random pick's regret
    assert flat["recommended_regret"] == pytest.approx((10 - y.mean()) / 10) and flat["n_recommended"] == 4


def test_reference_and_coverage() -> None:
    task = ReconTask(task_id="r", dataset="toy", axes=("x",), X_sites=np.arange(4.0)[:, None],
                     trials=(np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([5.0, 3.0]), np.array([2.0, 4.0])),
                     truth=np.array([0.0, 1.0, 2.0, 3.0]))
    ref = e1.split_half_reference(task, 0.25, 0.5)                        # half-A means 0, 1, 4, 3; variance 1.25
    assert ref["recommended_regret"] == pytest.approx(1.0 / 3.0)          # picks site 2, truth 2 of [0, 3]
    assert ref["r2_all"] == pytest.approx(1.0 - 1.0 / 1.25) and ref["r2_top"] == ref["r2_bottom"] == 1.0
    assert e1.coverage(task, [0, 0, 1, 3]) == {"n_unique_sites": 3, "n_exhausted_sites": 1}
    no_truth = ReconTask(task_id="n", dataset="toy", axes=("x",), X_sites=task.X_sites, trials=task.trials)
    assert np.isnan(list(e1.split_half_reference(no_truth, 0.25, 0.5).values())).all()


def test_read_steps() -> None:
    assert e1.read_steps("active", 120, [20, 120], [19, 60]) == [19, 20, 60, 120]
    assert e1.read_steps("ordered", 50, [20, 120], [19, 60]) == [19, 20]
    assert e1.read_steps("fixed", 19, [20, 120], [19, 60]) == [19]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def toy_tasks(data_root: str) -> list[ReconTask]:
    """``TASK_BUILDERS`` entry of these tests."""
    return [_grid(4, task_id="toy/t0"), _grid(4, task_id="toy/t1")]


@pytest.fixture()
def config(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Write a tiny E1 config; call with overrides."""
    monkeypatch.setitem(br.TASK_BUILDERS, "toy", f"{__name__}:toy_tasks")
    control = {"w": 1, "f": 1, "d": 1}

    def write(**override: Any) -> str:
        raw: dict[str, Any] = {
            "experiment": "bed_reconstruction",
            "tasks": {"builder": "toy", "args": {}, "select": {}, "max_tasks": None}, "data_root": str(tmp_path),
            "output_root": str(tmp_path / "out"), "cells_root": str(tmp_path / "cells"), "condition": None, "tag": "e1",
            "seed": SEED, "device": "cpu", "n_reps": 2, "held_out": {"fraction": 0.0}, "requery": True,
            "online_y_scaler": "minmax", "budget": 12, "n_init": 3,
            "model_params": {"gp_naive": GP_FIXED, "gp_mll": {"n_opt_steps": 5}},
            "reconstructors": ["gp_naive", "gp_mll", "observed_mean"],
            "designs": [
                {"name": "random", "kind": "active", "acquisition": "random", "params": {}, "models": None},
                {"name": "max_variance", "kind": "active", "acquisition": "max_variance", "params": {},
                 "models": ["gp_naive"]},
                {"name": "ei", "kind": "active", "acquisition": "ei", "params": {}, "models": ["gp_naive"],
                 "device": "cpu"},
                {"name": "halton", "kind": "ordered", "rule": {"name": "halton", "scramble": True}},
                {"name": "one_factor", "kind": "fixed", "rule": {"name": "one_factor", "control": control, "repeats": 1}},
            ],
            "run_designs": None, "cross": ["ei"], "readouts": {"names": ["rmse_norm", "r2"], "min_sites": 5},
            "figures": {"formats": ["svg"], "readout": "rmse_norm_all", "curves_exclude": ["observed_mean"],
                        "fit_summary": None,
                        "illustration": {"designs": [], "reps": [0], "max_tasks": 1, "snapshots": ["budget"],
                                         "reconstructors": None, "interval": 0.8, "bands_2d": False,
                                         "layout_2d": "curves", "dense_points": 20, "check_atol": 1e-9, "device": "cpu",
                                         "workers": 1},
                        "elpd": None, "waveform_curves": None, "queries_to_tau": None,
                        "budget_readouts": {"budgets": [6, 12], "match_fixed_sizes": True, "top_fraction": 0.1,
                                            "bottom_fraction": 0.5, "regret": "recommended_regret", "device": "cpu",
                                            "workers": 1}},
        }
        for key, value in override.items():
            node, parts = raw, key.split("__")
            for part in parts[:-1]:
                node = node[part]
            node[parts[-1]] = value
        path = os.path.join(str(tmp_path), "cfg.yaml")
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(raw, fh)
        return path

    return write


def test_cross_replays_only_the_listed_designs(config: Any) -> None:
    def replays(path: str) -> dict[str, list[str]]:
        return {c.label: r for c, r in br.enumerate_cells(br.load_bed_reconstruction_config(path))}

    everyone = ["gp_naive", "gp_mll", "observed_mean"]
    listed = replays(config())
    assert listed["ei:gp_naive"] == everyone and listed["max_variance:gp_naive"] == ["gp_naive", "observed_mean"]
    assert listed["halton"] == listed["one_factor"] == listed["random"] == everyone
    assert replays(config(cross=False))["ei:gp_naive"] == ["gp_naive", "observed_mean"]
    assert replays(config(cross=True))["max_variance:gp_naive"] == everyone


@pytest.mark.parametrize("override", [
    {"cross": ["nope"]}, {"cross": ["random"]}, {"cross": []}, {"held_out__fraction": 0.25},
    {"figures__budget_readouts__budgets": [6, 13]}, {"figures__budget_readouts__budgets": [2, 6]},
    {"figures__budget_readouts__budgets": [12, 6]}, {"figures__budget_readouts__top_fraction": 0.7},
    {"figures__budget_readouts__regret": "regret"}, {"figures__budget_readouts": {"budgets": [6]}},
    {"designs": [{"name": "h", "kind": "ordered", "rule": {"name": "halton"}}], "cross": False},
    {"designs": [{"name": "h", "kind": "ordered", "rule": {"name": "sobol", "scramble": True}}], "cross": False},
    {"designs": [{"name": "r", "kind": "active", "acquisition": "random", "params": {}, "models": None, "device": 3}],
     "cross": False},
])
def test_invalid_configs_raise(config: Any, override: dict[str, Any]) -> None:
    br.load_bed_reconstruction_config(config())
    with pytest.raises(ValueError):
        br.load_bed_reconstruction_config(config(**override))


def test_design_device_enters_only_that_designs_identity(config: Any) -> None:
    cfg = br.load_bed_reconstruction_config(config())
    task = toy_tasks("")[0]
    split = rc.split_task(task, 0.0, SEED)
    cell = next(c for c, _ in br.enumerate_cells(cfg) if c.label == "ei:gp_naive")
    plain = {k: v for k, v in cell.design.items() if k != "device"}
    moved = {**plain, "device": "cuda"}

    def keys(design: dict[str, Any]) -> tuple[str, str]:
        d_id = br._design_identity(cfg, task, split, br.DesignCell(design, cell.model, cell.rep))
        return cell_key(d_id), cell_key(br._recon_identity(cfg, d_id, "gp_mll", design))

    assert keys(cell.design) == keys(plain)                               # same device: the same cell
    assert keys(moved)[0] != keys(plain)[0] and keys(moved)[1] != keys(plain)[1]


class _GlobalDraws:
    """A marginal-only surrogate whose Thompson draw uses torch's global generator, as TabPFN's does."""

    supports_joint = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """No state."""

    def sample_marginal(self, X: np.ndarray, rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
        """One draw per candidate, ignoring ``rng``."""
        return torch.rand(X.shape[0]).numpy()


def test_a_design_does_not_depend_on_what_ran_before(config: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ts = {"name": "ts", "kind": "active", "acquisition": "ts_marginal", "params": {}, "models": ["gp_naive"]}
    cfg = br.load_bed_reconstruction_config(config(designs=[ts], cross=False))
    monkeypatch.setattr(br, "_build", lambda *_: _GlobalDraws())
    task = toy_tasks("")[0]
    split = rc.split_task(task, 0.0, SEED)
    cells = [c for c, _ in br.enumerate_cells(cfg)]

    def sites(cell: br.DesignCell) -> list[int]:
        return br._run_design(cfg, task, split, cell)[1]["sequence"]["site_indices"]

    first = sites(cells[0])
    assert sites(cells[1])[3:] != first[3:]                               # another rep: another stream
    assert sites(cells[0]) == first                                       # same cell after other work: same design


def test_tiny_e1_run(config: Any) -> None:
    cfg = br.load_bed_reconstruction_config(config())
    run_dir = br.run(cfg)
    tdir = os.path.join(run_dir, "tables")
    table = pd.read_csv(os.path.join(tdir, "budget_readouts.csv"))
    cells = pd.read_csv(os.path.join(tdir, "cells.csv"))
    # per task: 2 reps x (random 3 + max_variance 2 + ei 3 + halton 3) sequential cells at t = 6, 10, 12; one_factor 3 at 10
    assert len(cells) == 2 * (2 * 11 + 3) and len(table) == 2 * (2 * 11 * 3 + 3)
    assert set(table.loc[table["design"] == "one_factor", "n_queries"]) == {10}           # 3 lines of 4 through a centre
    assert table["r2_gap"].abs().max() < 1e-6                                             # the refit reproduces the run
    assert set(table.loc[table["is_cross"], "design"]) == {"ei"}
    assert table["recommended_regret"].between(0.0, 1.0).all()
    halton = cells[cells["design"] == "halton"]
    assert halton["auc_rmse_norm_all"].notna().all() and set(halton["rep"]) == {0, 1}
    assert (table.loc[table["design"] == "halton", "n_unique_sites"] == table.loc[table["design"] == "halton",
                                                                                  "n_queries"]).all()
    svg = os.path.join(run_dir, "figures", "budget_readouts", "regret_r2_plane.svg")
    assert os.path.isfile(svg)
    stamp = os.path.getmtime(os.path.join(tdir, "budget_readouts.csv"))
    store = CellStore(str(cfg.raw["cells_root"]), only_cached=True)
    br.run(cfg, store)                                                    # assembled from the cache, refits reused
    assert store.not_cached == 0 and os.path.getmtime(os.path.join(tdir, "budget_readouts.csv")) == stamp


def test_inhouse_e1_inherits_the_baseline_designs() -> None:
    """The baseline's design entries are identical in E1, so its cells are the same cells; the tag is its own."""
    base, e1_cfg = (br.load_bed_reconstruction_config(p).raw for p in (INHOUSE, INHOUSE_E1))
    assert e1_cfg["designs"][: len(base["designs"])] == base["designs"]
    assert (base["tag"], e1_cfg["tag"]) == ("baseline", "e1")
    for key in ("budget", "n_init", "n_reps", "seed", "requery", "online_y_scaler", "readouts", "tasks", "reconstructors"):
        assert base[key] == e1_cfg[key], key
