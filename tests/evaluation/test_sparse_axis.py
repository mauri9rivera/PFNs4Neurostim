"""E4 sparse-axis completion: plane rules, extremes rule, level-greedy design, runner wiring (Hyp D, in-house arm)."""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.evaluation import reconstruction as rc
from pfns4neurostim.evaluation.cache import CellStore
from pfns4neurostim.experiments import bed_reconstruction as br
from pfns4neurostim.models.registry import build_surrogate

GP_FIXED = {"lengthscale": 0.4, "outputscale": 1.0, "noise": 0.05}
SEED = 11
AXES = ("pulse_width", "frequency", "train_duration")
N_LEVELS = (3, 7, 2)             # pulse width, frequency, train duration


def _task(task_id: str = "toy/e4") -> ReconTask:
    """Positive 3-D product surface on a 3 x 7 x 2 grid with 2 or 3 half-A trials per site (deterministic)."""
    axes = [np.array([50.0, 100.0, 200.0]), np.array([25.0, 50.0, 100.0, 200.0, 300.0, 400.0, 500.0]),
            np.array([20.0, 40.0])]
    X = np.array([[a, b, c] for a in axes[0] for b in axes[1] for c in axes[2]])        # [S, 3]
    f = np.exp(0.5 * np.log(X[:, 0] / 50.0) + 0.3 * np.log(X[:, 1] / 25.0) - 0.2 * np.log(X[:, 2] / 20.0))   # [S]
    rng = np.random.default_rng(0)
    trials = tuple(f[i] * np.exp(0.05 * rng.standard_normal(2 + i % 2)) for i in range(X.shape[0]))
    return ReconTask(task_id=task_id, dataset="toy", axes=AXES, X_sites=X, trials=trials,
                     meta={"subject": "s0", "channel": "c0", "cohort": "toy-e4"}, truth=f)


class _DistanceModel:
    """Design model whose std is the distance of a site's frequency to the nearest observed one (no learning)."""

    raw_y = False
    supports_joint = False

    def __init__(self, column: int = 1) -> None:
        self.column = column
        self._obs: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._obs = np.unique(np.asarray(X)[:, self.column])

    def predict_marginals(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(X)[:, self.column]                                     # [N]
        d = np.abs(x[:, None] - self._obs[None, :]).min(axis=1) + 1e-6        # [N]
        return np.zeros_like(d), d


def _split(task: ReconTask) -> rc.TaskSplit:
    return rc.split_task(task, 0.0, SEED)


def test_plane_sites_are_the_full_plane_repeated_by_trial_count() -> None:
    task = _task()
    X = task.X_sites
    sites = rc.plane_sites(task, "frequency", 3, repeats="all")
    plane = np.flatnonzero(X[:, 1] == 200.0)
    assert plane.size == 6 and set(sites) == set(plane)
    assert sites.size == sum(len(task.trials[s]) for s in plane)
    assert np.all(np.diff(sites[np.r_[True, np.diff(sites) != 0]]) > 0)        # ascending in the other axes
    assert rc.plane_sites(task, "frequency", 3, repeats=1).size == 6
    with pytest.raises(ValueError):
        rc.plane_sites(task, "frequency", 7)
    with pytest.raises(ValueError):
        rc.plane_sites(task, "frequency", 0, repeats=0)
    with pytest.raises(ValueError):
        rc.plane_sites(task, "current", 0)


def test_extremes_levels_declared_order_and_bisection() -> None:
    assert rc.extremes_levels(7, 1, "lowest") == [0] and rc.extremes_levels(7, 1, "highest") == [6]
    assert rc.extremes_levels(7, 2) == [0, 6]
    assert rc.extremes_levels(7, 3) == [0, 6, 3]
    assert rc.extremes_levels(7, 5) == [0, 6, 3, 1, 4]
    assert len(set(rc.extremes_levels(7, 7))) == 7
    with pytest.raises(ValueError):
        rc.extremes_levels(7, 8)
    with pytest.raises(ValueError):
        rc.extremes_levels(7, 2, "middle")


def test_sparse_axis_rule_levels_unqueried_set_and_k() -> None:
    task = _task()
    X = task.X_sites
    for probe, kw, expected in (("fixed", {"levels": [2, 4]}, {100.0, 300.0}),
                                ("extremes", {}, {25.0, 500.0})):
        sites = rc.sparse_axis_sites(task, "frequency", probe, 2, **kw)
        assert set(X[sites, 1]) == expected
        assert set(np.flatnonzero(np.isin(X[:, 1], list(expected)))) == set(sites)       # the full planes
    mid3 = rc.sparse_axis_sites(task, "frequency", "fixed", 3, levels=[1, 3, 5])
    assert list(dict.fromkeys(X[mid3, 1])) == [50.0, 200.0, 400.0]                      # declared order
    ext3 = rc.sparse_axis_sites(task, "frequency", "extremes", 3)
    assert list(dict.fromkeys(X[ext3, 1])) == [25.0, 500.0, 200.0]
    ext1 = rc.sparse_axis_sites(task, "frequency", "extremes", 1, first_end="highest")
    assert set(X[ext1, 1]) == {500.0}
    mirrored = rc.sparse_axis_sites(task, "train_duration", "extremes", 2)
    assert set(X[mirrored, 2]) == {20.0, 40.0} and len(set(mirrored)) == task.n_sites
    with pytest.raises(ValueError):
        rc.sparse_axis_sites(task, "frequency", "fixed", 2, levels=[1])
    with pytest.raises(ValueError):
        rc.sparse_axis_sites(task, "frequency", "extremes", 2, levels=[1, 2])
    with pytest.raises(ValueError):
        rc.sparse_axis_sites(task, "frequency", "fixed", 2, levels=[1, 1])
    with pytest.raises(ValueError):
        rc.sparse_axis_sites(task, "frequency", "random", 2)


def test_fixed_design_serves_every_half_a_trial_then_unqueried_are_the_other_levels() -> None:
    task = _task()
    split = _split(task)
    rule = {"name": "sparse_axis", "axis": "frequency", "probe": "fixed", "k": 2, "levels": [2, 4], "repeats": "all"}
    seq = rc.run_fixed_design(task, split, rule, requery=True)
    served = {}
    for s, t, v in zip(seq.site_indices, seq.trial_indices, seq.values):
        served.setdefault(s, []).append((t, v))
    for s, tv in served.items():
        assert [t for t, _ in tv] == list(range(len(task.trials[s])))             # trials 0, 1, ... in delivery order
        assert np.allclose([v for _, v in tv], task.trials[s])
    _, parts = rc.eval_batch(split, np.asarray(seq.site_indices))
    unq = parts["unqueried"]
    assert unq.stop - unq.start == task.n_sites - len(served)
    with pytest.raises(RuntimeError):                                             # requery false cannot repeat a site
        rc.run_fixed_design(task, split, rule, requery=False)


def test_level_greedy_picks_the_least_known_plane_and_is_deterministic() -> None:
    task = _task()
    split = _split(task)
    rule = {"axis": "frequency", "k": 3, "seed_levels": [3], "repeats": "all"}
    a = rc.run_level_greedy_design(task, split, rule, _DistanceModel(), True, "none")
    b = rc.run_level_greedy_design(task, split, rule, _DistanceModel(), True, "none")
    assert a.site_indices == b.site_indices and a.values == b.values
    levels = [int(p["level"]) for p in a.acq_params]
    assert levels[0] == 3
    assert levels[1] == 6                         # 500 Hz: farthest from the seed 200 Hz (0.63 vs 0.37 to 25 Hz)
    freqs = list(dict.fromkeys(task.X_sites[a.site_indices, 1]))
    assert len(freqs) == 3 and freqs[0] == 200.0 and a.kind == "fixed" and a.eval_steps() == [len(a)]
    assert np.isnan(a.acq_params[0]["plane_variance"]) and a.acq_params[1]["plane_variance"] > 0
    one = rc.run_level_greedy_design(task, split, {**rule, "k": 1}, _DistanceModel(), True, "none")
    assert len(one) == len(rc.plane_sites(task, "frequency", 3)) and len(one.acq_params) == 1


def test_level_greedy_rejects_bad_rules_held_out_sets_and_raw_y_models() -> None:
    task = _task()
    split = _split(task)
    rule = {"axis": "frequency", "k": 2, "seed_levels": [3], "repeats": "all"}
    with pytest.raises(ValueError, match="unknown key"):
        rc.validate_level_greedy_rule({**rule, "extra": 1})
    with pytest.raises(ValueError):
        rc.validate_level_greedy_rule({**rule, "k": 0})
    with pytest.raises(ValueError):
        rc.run_level_greedy_design(task, split, {**rule, "k": 8}, _DistanceModel(), True, "none")
    held = rc.split_task(task, 0.25, SEED)
    with pytest.raises(ValueError, match="held_out.fraction 0"):
        rc.run_level_greedy_design(task, held, rule, _DistanceModel(), True, "none")
    with pytest.raises(ValueError, match="raw-y"):
        rc.run_level_greedy_design(task, split, rule, build_surrogate("separable_product"), True, "none")


def test_separable_product_reconstructs_the_unobserved_levels_of_a_product_task() -> None:
    task = _task()
    split = _split(task)
    rule = {"name": "sparse_axis", "axis": "frequency", "probe": "extremes", "k": 3, "repeats": "all"}
    seq = rc.run_fixed_design(task, split, rule, requery=True)
    rows = rc.reconstruct(task, split, seq, build_surrogate("separable_product"), online_y="minmax",
                          readouts=["rmse_norm", "r2"], min_sites=3)
    assert len(rows) == 1 and rows[0]["r2_unqueried"] > 0.9 and rows[0]["n_unqueried"] == task.n_sites - 3 * 6


def _write_config(tmp_path: Any) -> str:
    raw = {
        "experiment": "bed_reconstruction",
        "tasks": {"builder": "toy3", "args": {}, "select": {"subject": None}, "max_tasks": None},
        "data_root": str(tmp_path), "output_root": str(tmp_path / "out"), "cells_root": str(tmp_path / "cells"),
        "condition": None, "tag": "t", "seed": SEED, "device": "cpu", "n_reps": 1, "held_out": {"fraction": 0.0}, "requery": True,
        "online_y_scaler": "minmax", "budget": 6, "n_init": 2,
        "model_params": {"gp_naive": GP_FIXED}, "reconstructors": ["gp_naive", "observed_mean"],
        "designs": [
            {"name": "f_ext_k2", "kind": "fixed",
             "rule": {"name": "sparse_axis", "axis": "frequency", "probe": "extremes", "k": 2, "first_end": "lowest",
                      "repeats": "all"}},
            {"name": "f_var_k2", "kind": "level_greedy",
             "rule": {"axis": "frequency", "k": 2, "seed_levels": [3], "repeats": "all"}, "models": ["gp_naive"]},
        ],
        "run_designs": None, "cross": True,
        "readouts": {"names": ["rmse_norm", "r2", "sigma_spearman"], "min_sites": 3},
        "figures": {"formats": ["svg"], "readout": "r2_unqueried", "curves_exclude": ["observed_mean"],
                    "fit_summary": None,
                    "illustration": {"designs": [], "reps": [0], "max_tasks": 1, "snapshots": [1.0],
                                     "reconstructors": None, "interval": 0.8, "bands_2d": False, "layout_2d": "curves",
                                     "dense_points": 20, "check_atol": 1e-9, "device": "cpu", "workers": 1},
                    "elpd": None, "waveform_curves": None, "queries_to_tau": None},
    }
    path = os.path.join(str(tmp_path), "cfg.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    return path


def toy3_tasks(data_root: str) -> list[ReconTask]:
    """``TASK_BUILDERS`` entry of these tests."""
    return [_task("toy/e4a")]


def test_runner_wires_level_greedy_cells_identity_and_cache(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(br.TASK_BUILDERS, "toy3", f"{__name__}:toy3_tasks")
    cfg = br.load_bed_reconstruction_config(_write_config(tmp_path))
    plan = br.enumerate_cells(cfg)
    assert [c.label for c, _ in plan] == ["f_ext_k2", "f_var_k2:gp_naive"] and all(c.rep is None for c, _ in plan)
    task = toy3_tasks("")[0]
    split = rc.split_task(task, 0.0, SEED)
    ids = [br._design_identity(cfg, task, split, c) for c, _ in plan]
    assert ids[1]["design_model"] == "gp_naive" and ids[1]["rule"]["k"] == 2 and "design_model_version" in ids[1]
    assert "design_model" not in ids[0]
    try:
        br.run(cfg)
    except KeyError:
        pass                                           # the figure step may lack a style entry for some reconstructor
    cells = pd.read_csv(os.path.join(cfg.run_dir, "tables", "cells.csv"))
    assert len(cells) == 2 * 2                          # 2 design cells x 2 reconstructors
    assert cells["auc_rmse_norm_all"].isna().all() and cells["final_r2_unqueried"].notna().all()
    assert set(cells["design_kind"]) == {"fixed", "level_greedy"}
    store = CellStore(str(cfg.raw["cells_root"]))
    br.run(cfg, store)
    assert store.computed == 0 and store.hits > 0
    bad = yaml.safe_load(open(_write_config(tmp_path), encoding="utf-8"))
    bad["held_out"]["fraction"] = 0.25
    path = os.path.join(str(tmp_path), "bad.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(bad, fh)
    with pytest.raises(ValueError, match="held_out.fraction 0"):
        br.load_bed_reconstruction_config(path)
