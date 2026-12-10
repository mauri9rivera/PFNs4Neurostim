"""BED reconstruction module (Hyp D, task plan Step 10) and its runner.

* the held-out set is disjoint from the pool, protects fixed-rule sites, and is identical across cells and reps;
* ``requery`` semantics: false never re-queries; true serves the next trial in delivery order and exhausts a site;
* y scaling is causal: a later observation never changes an earlier prefix's prediction;
* the P1 ``structured`` rule picks exactly the declared sites in the declared order;
* the AUC endpoint on hand-built curves;
* the diagonal replay reproduces the design's own decisions; cell identities and the cache;
* a fast end-to-end run of the runner on a tiny synthetic task with GP-fixed and the observed-mean baseline.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from pfns4neurostim.acquisition.base import BOState
from pfns4neurostim.acquisition.registry import build_acquisition
from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.data.preprocessing import OnlineYScaler
from pfns4neurostim.evaluation import reconstruction as rc
from pfns4neurostim.evaluation.cache import CellStore, cell_key
from pfns4neurostim.experiments import bed_reconstruction as br
from pfns4neurostim.models.registry import build_surrogate
from pfns4neurostim.seeding import rng_for

GP_FIXED = {"lengthscale": 0.3, "outputscale": 1.0, "noise": 0.05}
SEED = 7


def _task(n_a: int = 7, n_b: int = 4, n_trials: int = 1, task_id: str = "toy/t0") -> ReconTask:
    """A smooth 2-D surface on an n_a x n_b grid, ``n_trials`` noisy trials per site (deterministic)."""
    a, b = np.meshgrid(np.linspace(0.0, 1.2, n_a), np.array([0.1, 0.2, 0.4, 0.8])[:n_b], indexing="ij")
    X = np.column_stack([a.ravel(), b.ravel()])                          # [S, 2]
    f = np.tanh(3.0 * X[:, 0] * X[:, 1] / 0.4)                           # [S]
    rng = np.random.default_rng(0)
    trials = tuple(f[i] + 0.05 * rng.standard_normal(n_trials) for i in range(X.shape[0]))
    return ReconTask(task_id=task_id, dataset="toy", axes=("current", "pulse_width"), X_sites=X, trials=trials,
                     meta={"subject": "s0", "channel": "c0", "cohort": "toy-v1"})


def _gp() -> Any:
    return build_surrogate("gp_naive", **GP_FIXED)


# ---------------------------------------------------------------------------
# Held-out split
# ---------------------------------------------------------------------------
def test_split_disjoint_shared_and_protected() -> None:
    task = _task()
    protected = rc.structured_sites(task, "current", [2, 4], 4)
    s1 = rc.split_task(task, 0.25, SEED, protected)
    s2 = rc.split_task(task, 0.25, SEED, protected)
    assert s1.held_out.size == 7 and s1.pool.size == 21
    assert np.intersect1d(s1.held_out, s1.pool).size == 0
    assert np.array_equal(np.union1d(s1.held_out, s1.pool), np.arange(task.n_sites))
    assert np.array_equal(s1.held_out, s2.held_out)                      # same task + seed -> same set, any cell
    assert np.intersect1d(s1.held_out, protected).size == 0
    other = rc.split_task(_task(task_id="toy/t1"), 0.25, SEED, protected)
    assert not np.array_equal(s1.held_out, other.held_out)               # keyed by task id
    with pytest.raises(ValueError):
        rc.split_task(task, -0.1, SEED)
    with pytest.raises(ValueError):
        rc.split_task(task, 0.9, SEED, protected)                        # not enough unprotected sites


def test_zero_fraction_scores_every_site_through_the_queries() -> None:
    task = _task()
    split = rc.split_task(task, 0.0, SEED)
    assert split.held_out.size == 0 and np.array_equal(split.pool, np.arange(task.n_sites))
    seq = rc.QuerySequence(kind="active", n_init=2, site_indices=[3, 7, 11], pool_indices=[3, 7, 11],
                           trial_indices=[0, 0, 0], values=[float(task.trials[i][0]) for i in (3, 7, 11)])
    rows = rc.reconstruct(task, split, seq, rc.ObservedMeanReconstructor(), online_y="none",
                          readouts=["rmse_norm"], min_sites=5)
    for row in rows:
        assert np.isnan(row["rmse_norm_heldout"]) and np.isfinite(row["rmse_norm_all"])
        assert row["n_unqueried"] == task.n_sites - row["n_queries"]


def test_held_out_identical_across_design_cells_and_never_queried() -> None:
    task = _task()
    split = rc.split_task(task, 0.25, SEED)
    spec, params = build_acquisition("random")
    for rep in range(3):
        seq = rc.run_active_design(task, split, None, spec, params, budget=10, n_init=2, requery=False,
                                   online_y="minmax", rng_init=rc.init_rng(task, rep, SEED),
                                   rng_acq=rng_for("acq", rep))
        assert not set(seq.site_indices) & set(split.held_out.tolist())


def test_initial_design_shared_by_every_active_design() -> None:
    task = _task()
    split = rc.split_task(task, 0.25, SEED)
    rnd = build_acquisition("random")
    mv = build_acquisition("max_variance")
    a = rc.run_active_design(task, split, None, *rnd, budget=5, n_init=3, requery=False, online_y="minmax",
                             rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for("a"))
    b = rc.run_active_design(task, split, _gp(), *mv, budget=5, n_init=3, requery=False, online_y="minmax",
                             rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for("b"))
    assert a.site_indices[:3] == b.site_indices[:3]


# ---------------------------------------------------------------------------
# requery
# ---------------------------------------------------------------------------
def test_requery_false_never_requeries() -> None:
    task = _task(n_trials=3)
    split = rc.split_task(task, 0.25, SEED)
    spec, params = build_acquisition("random")
    seq = rc.run_active_design(task, split, None, spec, params, budget=split.pool.size, n_init=2, requery=False,
                               online_y="minmax", rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for("x"))
    assert len(set(seq.site_indices)) == len(seq) == split.pool.size
    assert set(seq.trial_indices) == {0}
    assert all(v == task.trials[s][0] for s, v in zip(seq.site_indices, seq.values))
    with pytest.raises(ValueError):                                      # budget beyond the pool
        rc.run_active_design(task, split, None, spec, params, budget=split.pool.size + 1, n_init=2, requery=False,
                             online_y="minmax", rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for("x"))


def test_requery_true_serves_next_trial_and_exhausts() -> None:
    task = _task(n_a=2, n_b=2, n_trials=3)                               # 4 sites x 3 trials
    server = rc.TrialServer(task, requery=True)
    assert [server.draw(1) for _ in range(3)] == [(float(task.trials[1][k]), k) for k in range(3)]
    assert not server.available(1)
    with pytest.raises(RuntimeError):
        server.draw(1)
    once = rc.TrialServer(task, requery=False)
    once.draw(0)
    assert not once.available(0)
    # a full-capacity run under requery=true visits every trial of every pool site exactly once, in delivery order
    split = rc.TaskSplit(held_out=np.array([3]), pool=np.array([0, 1, 2]))
    spec, params = build_acquisition("random")
    seq = rc.run_active_design(task, split, None, spec, params, budget=9, n_init=1, requery=True, online_y="minmax",
                               rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for("r"))
    for site in (0, 1, 2):
        ks = [k for s, k in zip(seq.site_indices, seq.trial_indices) if s == site]
        assert ks == [0, 1, 2]


# ---------------------------------------------------------------------------
# Causal y scaling and replay
# ---------------------------------------------------------------------------
def test_reconstruction_is_causal() -> None:
    task = _task()
    split = rc.split_task(task, 0.25, SEED)
    spec, params = build_acquisition("random")
    seq = rc.run_active_design(task, split, None, spec, params, budget=8, n_init=2, requery=False, online_y="minmax",
                               rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for("c"))
    base = rc.reconstruct(task, split, seq, _gp(), online_y="minmax", readouts=["rmse_norm"], min_sites=5)
    later = rc.QuerySequence.from_dict(seq.to_dict())
    later.values[-1] = later.values[-1] + 100.0                          # a wild last observation
    changed = rc.reconstruct(task, split, later, _gp(), online_y="minmax", readouts=["rmse_norm"], min_sites=5)
    for a, b in zip(base[:-1], changed[:-1]):
        assert a["rmse_norm_heldout"] == pytest.approx(b["rmse_norm_heldout"], rel=0, abs=1e-12)
    assert base[-1]["rmse_norm_heldout"] != pytest.approx(changed[-1]["rmse_norm_heldout"])


def test_reconstruct_records_fit_diagnostics() -> None:
    """A surrogate's fit diagnostics reach every step row; the Boltzmann fallback flag is visible below min_points."""
    x = np.linspace(5.0, 100.0, 20)                                      # [S], 1-D intensity grid (Boltzmann is 1-D)
    f = 0.1 + 4.0 / (1.0 + np.exp((55.0 - x) / 6.0))                     # [S]
    task = ReconTask(task_id="toy/1d", dataset="toy", axes=("intensity",), X_sites=x[:, None],
                     trials=tuple(np.array([v]) for v in f), meta={"subject": "s0", "cohort": "toy-v1"})
    split = rc.split_task(task, 0.25, SEED)
    spec, params = build_acquisition("random")
    seq = rc.run_active_design(task, split, None, spec, params, budget=10, n_init=2, requery=False, online_y="minmax",
                               rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for("d"))
    rows = rc.reconstruct(task, split, seq, build_surrogate("boltzmann"), online_y="minmax", readouts=["rmse_norm"],
                          min_sites=5)
    col = f"{rc.DIAGNOSTIC_PREFIX}boltzmann_fallback"
    assert all(col in r for r in rows)
    assert rows[0][col] == 1.0                                       # 2 points < min_points: constant fallback
    summary = br._summary(rows, "active", ["rmse_norm_heldout"])
    assert 0.0 < summary["fallback_share"] <= 1.0


def test_diagonal_replay_reproduces_design_decisions() -> None:
    """A fresh GP-fixed refitted on each prefix (as the replay does) picks the same next site as the design did."""
    task = _task()
    split = rc.split_task(task, 0.25, SEED)
    spec, params = build_acquisition("max_variance")
    seq = rc.run_active_design(task, split, _gp(), spec, params, budget=8, n_init=2, requery=False,
                               online_y="minmax", rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for("d"))
    X_pool = rc.unit_sites(task)[split.pool]
    for t in range(seq.n_init, len(seq)):
        y = np.asarray(seq.values[:t])
        y_fit = OnlineYScaler("minmax").fit(y).transform(y)
        gp = _gp()
        gp.fit(X_pool[seq.pool_indices[:t]], y_fit)
        state = BOState(tuple(seq.pool_indices[:t]), tuple(seq.values[:t]), t - seq.n_init, len(seq) - seq.n_init,
                        2, tuple(float(v) for v in y_fit))
        scores = spec.score_fn(gp, X_pool, state, rng_for("unused"), params)
        scores[seq.pool_indices[:t]] = -np.inf
        best = np.flatnonzero(scores == np.max(scores))
        assert seq.pool_indices[t] in best


@pytest.mark.parametrize("criterion", ["eig", "imse", "epig", "max_entropy"])
def test_fantasy_criteria_run_on_the_pool_only(criterion: str) -> None:
    """EIG / IMSE / max_entropy (GP frozen engine) finish, stay in the pool, never repeat a site, and reproduce."""
    task = _task()
    split = rc.split_task(task, 0.25, SEED)
    spec, params = build_acquisition(criterion, {"n_strata": 8})

    def once() -> rc.QuerySequence:
        return rc.run_active_design(task, split, _gp(), spec, params, budget=8, n_init=2, requery=False,
                                    online_y="minmax", rng_init=rc.init_rng(task, 0, SEED), rng_acq=rng_for(criterion))

    a, b = once(), once()
    assert len(a) == 8 and len(set(a.site_indices)) == 8
    assert not set(a.site_indices) & set(split.held_out.tolist())
    assert a.site_indices == b.site_indices


# ---------------------------------------------------------------------------
# P1 rule and AUC
# ---------------------------------------------------------------------------
def test_structured_rule_picks_declared_sites() -> None:
    task = _task()
    X = task.X_sites
    sites = rc.structured_sites(task, "current", [2, 4], 2)
    cur = np.unique(X[:, 0])
    got = [tuple(X[i]) for i in sites]
    assert got == [(cur[2], 0.1), (cur[2], 0.8), (cur[4], 0.1), (cur[4], 0.8)]
    assert len(rc.structured_sites(task, "current", [2, 4], 4)) == 8
    mirrored = rc.structured_sites(task, "pulse_width", [0, 3], 7)
    assert [tuple(X[i]) for i in mirrored][:2] == [(cur[0], 0.1), (cur[1], 0.1)] and len(mirrored) == 14
    with pytest.raises(ValueError):
        rc.structured_sites(task, "current", [7], 2)
    split = rc.split_task(task, 0.25, SEED, sites)
    seq = rc.run_fixed_design(task, split, {"name": "structured", "fixed_axis": "current", "levels": [2, 4],
                                            "k_other": 2}, requery=False)
    assert seq.site_indices == sites.tolist() and seq.eval_steps() == [4]
    unprotected = rc.TaskSplit(held_out=sites[:1], pool=np.setdiff1d(np.arange(task.n_sites), sites[:1]))
    with pytest.raises(ValueError):
        rc.run_fixed_design(task, unprotected, {"name": "structured", "fixed_axis": "current", "levels": [2, 4],
                                                "k_other": 2}, requery=False)


def test_normalised_auc_hand_built() -> None:
    assert rc.normalised_auc([2, 3, 4], [1.0, 0.5, 0.0]) == pytest.approx(0.5)
    assert rc.normalised_auc([2, 4, 8], [0.3, 0.3, 0.3]) == pytest.approx(0.3)
    assert rc.normalised_auc([2, 4], [1.0, 0.0]) == pytest.approx(0.5)
    assert rc.normalised_auc([5], [0.2]) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        rc.normalised_auc([2, 2], [1.0, 1.0])
    with pytest.raises(ValueError):
        rc.normalised_auc([2, 3], [1.0, float("nan")])


def test_readouts_on_known_predictions() -> None:
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    pred = y + np.array([0.0, 0.1, -0.2, 0.3, -0.4, 0.5])
    std = np.abs(pred - y) + 1.0                                         # SD rank == |error| rank
    assert rc.READOUTS["rmse_norm"](y, pred, std, 10.0, 5) == pytest.approx(np.sqrt(np.mean((pred - y) ** 2)) / 10.0)
    assert rc.READOUTS["sigma_spearman"](y, pred, std, 10.0, 5) == pytest.approx(1.0)
    assert np.isnan(rc.READOUTS["sigma_spearman"](y[:3], pred[:3], std[:3], 10.0, 5))
    assert np.isnan(rc.READOUTS["rmse_norm"](y[:0], pred[:0], std[:0], 10.0, 5))


# ---------------------------------------------------------------------------
# Runner: identity, cache, end to end
# ---------------------------------------------------------------------------
def _write_config(tmp_path: Any, **override: Any) -> str:
    raw = {
        "experiment": "bed_reconstruction",
        "tasks": {"builder": "toy", "args": {}, "select": {"subject": None}, "max_tasks": None},
        "data_root": str(tmp_path), "output_root": str(tmp_path / "out"), "cells_root": str(tmp_path / "cells"),
        "condition": None, "tag": "t", "seed": SEED, "device": "cpu", "n_reps": 2, "held_out": {"fraction": 0.25}, "requery": False,
        "online_y_scaler": "minmax", "budget": 6, "n_init": 2,
        "model_params": {"gp_naive": GP_FIXED}, "reconstructors": ["gp_naive", "observed_mean"],
        "designs": [
            {"name": "random", "kind": "active", "acquisition": "random", "params": {}, "models": None},
            {"name": "max_variance", "kind": "active", "acquisition": "max_variance", "params": {},
             "models": ["gp_naive"]},
            {"name": "p1_k2", "kind": "fixed",
             "rule": {"name": "structured", "fixed_axis": "current", "levels": [2, 4], "k_other": 2}},
        ],
        "run_designs": None, "cross": True,
        "readouts": {"names": ["rmse_norm", "r2", "sigma_spearman"], "min_sites": 5},
        "figures": {"formats": ["svg"], "readout": "rmse_norm_heldout", "curves_exclude": ["observed_mean"],
                    "fit_summary": {"design_view": "deployment", "target_error": 0.3, "paired_model": "gp_naive", "paired_against": ["observed_mean"],
                                    "calibration_readout": "sigma_spearman_heldout"},
                    "illustration": {"designs": [], "reps": [0], "max_tasks": 1, "snapshots": ["n_init", "budget"],
                                     "reconstructors": None, "interval": 0.8, "bands_2d": False, "layout_2d": "curves",
                                     "dense_points": 20,
                                     "check_atol": 1e-9, "device": "cpu", "workers": 1},
                    "elpd": None, "waveform_curves": None, "queries_to_tau": None},
    }
    raw.update(override)
    path = os.path.join(str(tmp_path), "cfg.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    return path


@pytest.fixture()
def toy_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register a builder of two synthetic tasks under the name ``toy``."""
    monkeypatch.setitem(br.TASK_BUILDERS, "toy", f"{__name__}:toy_tasks")


def toy_tasks(data_root: str) -> list[ReconTask]:
    """``TASK_BUILDERS`` entry of the tests (signature ``builder(data_root, **args)``)."""
    return [_task(task_id="toy/t0"), _task(task_id="toy/t1")]


def test_config_rejects_unknown_and_inconsistent_keys(tmp_path: Any, toy_builder: None) -> None:
    br.load_bed_reconstruction_config(_write_config(tmp_path))
    with pytest.raises(ValueError):
        br.load_bed_reconstruction_config(_write_config(tmp_path, bogus=1))
    bad = [{"name": "mv", "kind": "active", "acquisition": "max_variance", "params": {}, "models": None}]
    with pytest.raises(ValueError):
        br.load_bed_reconstruction_config(_write_config(tmp_path, designs=bad))
    with pytest.raises(KeyError):
        br.load_bed_reconstruction_config(_write_config(tmp_path), ["not_a_key=1"])


def test_cell_identity_and_cache(tmp_path: Any, toy_builder: None) -> None:
    cfg = br.load_bed_reconstruction_config(_write_config(tmp_path))
    task = toy_tasks("")[0]
    split = rc.split_task(task, 0.25, SEED, rc.structured_sites(task, "current", [2, 4], 2))
    plan = br.enumerate_cells(cfg)
    ids = [br._design_identity(cfg, task, split, c) for c, _ in plan]
    assert len({cell_key(i) for i in ids}) == len(ids)                   # every design cell is distinct
    fixed = [i for i in ids if i["design_kind"] == "fixed"]
    assert len(fixed) == 1 and "rep" not in fixed[0]                     # P1 does not depend on the rep
    random_ids = [i for i in ids if i.get("acquisition", {}).get("type") == "random"]
    assert all(i["design_model"] is None for i in random_ids)            # no model in a model-free design
    r_a = br._recon_identity(cfg, ids[0], "gp_naive")
    r_b = br._recon_identity(cfg, ids[0], "observed_mean")
    assert cell_key(r_a) != cell_key(r_b) and r_a["design_key"] == cell_key(ids[0])
    cfg2 = br.load_bed_reconstruction_config(_write_config(tmp_path), ["held_out.fraction=0.3"])
    split2 = rc.split_task(task, 0.3, SEED, rc.structured_sites(task, "current", [2, 4], 2))
    assert cell_key(br._design_identity(cfg2, task, split2, plan[0][0])) != cell_key(ids[0])


def test_end_to_end_tiny(tmp_path: Any, toy_builder: None) -> None:
    cfg = br.load_bed_reconstruction_config(_write_config(tmp_path))
    run_dir = br.run(cfg)
    steps = pd.read_csv(os.path.join(run_dir, "tables", "steps.csv"))
    cells = pd.read_csv(os.path.join(run_dir, "tables", "cells.csv"))
    # 2 tasks x (2 reps x (random + max_variance) + 1 fixed) design cells x 2 reconstructors
    assert len(cells) == 2 * (2 * 2 + 1) * 2
    active = cells[cells["design_kind"] == "active"]
    assert active["auc_rmse_norm_heldout"].notna().all()
    assert cells.loc[cells["design_kind"] == "fixed", "auc_rmse_norm_heldout"].isna().all()
    assert set(steps.loc[steps["design_kind"] == "active", "n_queries"]) == set(range(2, 7))
    assert np.isfinite(steps["rmse_norm_heldout"]).all()
    # the held-out set is the same for every cell of a task
    held = pd.read_csv(os.path.join(run_dir, "tables", "held_out.csv"))
    assert held.groupby("task_id").size().eq(7).all()
    for name in ("error_curves_rmse_norm_heldout", "target_reach_rmse_norm_heldout",
                 "paired_difference_auc_rmse_norm_heldout", "calibration_sigma_spearman_heldout",
                 "design_matrix_auc_rmse_norm_heldout"):
        assert os.path.isfile(os.path.join(run_dir, "figures", f"{name}.svg")), name
    # a second run is served from the cache and gives identical tables
    store = CellStore(str(cfg.raw["cells_root"]))
    br.run(cfg, store)
    assert store.computed == 0 and store.hits > 0
    again = pd.read_csv(os.path.join(run_dir, "tables", "cells.csv"))
    pd.testing.assert_frame_equal(cells.drop(columns=["recon_fit_time_s", "design_step_time_s"]),
                                  again.drop(columns=["recon_fit_time_s", "design_step_time_s"]))


def test_shard_lanes_then_only_cached_assembly(tmp_path: Any, toy_builder: None) -> None:
    """Cluster path: two compute-only lanes split the tasks, then one --only-cached run assembles everything."""
    cfg = br.load_bed_reconstruction_config(_write_config(tmp_path))
    owned = [[t.task_id for t in br.shard_tasks(toy_tasks(""), (i, 2))] for i in range(2)]
    assert owned == [["toy/t0"], ["toy/t1"]]                             # disjoint, together every task
    for i in range(2):
        br.run(cfg, CellStore(str(cfg.raw["cells_root"])), shard=(i, 2))
    assert not os.path.isdir(os.path.join(cfg.run_dir, "tables"))        # lanes write no tables
    assert len(os.listdir(os.path.join(cfg.run_dir, "shards"))) == 2      # one provenance record per lane
    store = CellStore(str(cfg.raw["cells_root"]), only_cached=True)
    br.run(cfg, store)
    assert store.computed == 0 and store.not_cached == 0
    cells = pd.read_csv(os.path.join(cfg.run_dir, "tables", "cells.csv"))
    assert len(cells) == 2 * (2 * 2 + 1) * 2 and set(cells["task_id"]) == {"toy/t0", "toy/t1"}


def test_cli_rejects_only_cached_with_shard(tmp_path: Any, toy_builder: None) -> None:
    with pytest.raises(SystemExit):
        br.main(["--config", _write_config(tmp_path), "--only-cached", "--shard", "0/2"])


def test_parallel_prefetch_assembles_identical_tables(tmp_path: Any, toy_builder: None) -> None:
    """The threaded prefetch serves every cell of an assembly and changes nothing in the tables."""
    cfg = br.load_bed_reconstruction_config(_write_config(tmp_path))
    br.run(cfg, read_workers=0)
    serial = pd.read_csv(os.path.join(cfg.run_dir, "tables", "cells.csv"))
    store = CellStore(str(cfg.raw["cells_root"]), only_cached=True)
    br.run(cfg, store, read_workers=8)
    assert store.hits == len(serial) + 2 * (2 * 2 + 1) and store.not_cached == 0 and not store.preloaded
    parallel = pd.read_csv(os.path.join(cfg.run_dir, "tables", "cells.csv"))
    pd.testing.assert_frame_equal(serial, parallel)
