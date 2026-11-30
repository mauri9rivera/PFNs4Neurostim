"""Reconstruction illustrations of the BED reconstruction runs (Hyp D, Step 10).

Checks that the refit the figures draw is the scored refit (``predict_prefix`` vs ``reconstruct``), the figure layouts
for a 1-D and a 2-D task, and the runner's files, ``candidates.csv``, stale-file removal and fail-fast checks.
"""
from __future__ import annotations

import copy
import glob
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402

from pfns4neurostim.data.bed_tasks import ReconTask  # noqa: E402
from pfns4neurostim.evaluation import reconstruction as rc  # noqa: E402
from pfns4neurostim.experiments import bed_reconstruction as br  # noqa: E402
from pfns4neurostim.experiments import bed_reconstruction_figures as brf  # noqa: E402
from pfns4neurostim.models.registry import build_surrogate  # noqa: E402
from pfns4neurostim.visualization import bed_reconstruction as viz  # noqa: E402

GP_FIXED = {"lengthscale": 0.3, "outputscale": 1.0, "noise": 0.05}
SEED = 7


def _task_2d(task_id: str = "toy2/t0") -> ReconTask:
    """A smooth surface on a 7 x 4 grid, one noisy trial per site (deterministic)."""
    a, b = np.meshgrid(np.linspace(0.0, 1.2, 7), np.array([0.1, 0.2, 0.4, 0.8]), indexing="ij")
    X = np.column_stack([a.ravel(), b.ravel()])                          # [28, 2]
    f = np.tanh(3.0 * X[:, 0] * X[:, 1] / 0.4)                           # [28]
    rng = np.random.default_rng(0)
    trials = tuple(np.array([f[i] + 0.05 * rng.standard_normal()]) for i in range(X.shape[0]))
    return ReconTask(task_id=task_id, dataset="toy", axes=("current", "pulse_width"), X_sites=X, trials=trials,
                     meta={"subject": "s0", "channel": "c0", "cohort": "toy-v1"},
                     labels={"current": "Current (mA)", "pulse_width": "Pulse width (ms)", "response": "Resp (mV)"})


def _task_1d(task_id: str = "toy1/t0") -> ReconTask:
    """A sigmoid I/O curve over 12 levels, three noisy pulses per level (deterministic)."""
    x = np.linspace(10.0, 100.0, 12)                                     # [12]
    f = 1.0 / (1.0 + np.exp(-(x - 55.0) / 8.0))                          # [12]
    rng = np.random.default_rng(1)
    trials = tuple(f[i] + 0.05 * rng.standard_normal(3) for i in range(x.size))
    return ReconTask(task_id=task_id, dataset="toy", axes=("intensity",), X_sites=x[:, None], trials=trials,
                     meta={"subject": "p0", "channel": "APB", "condition": "c"})


def _gp() -> Any:
    return build_surrogate("gp_naive", **GP_FIXED)


def _random_sequence(task: ReconTask, split: rc.TaskSplit, budget: int, requery: bool) -> rc.QuerySequence:
    from pfns4neurostim.acquisition.registry import build_acquisition

    spec, params = build_acquisition("random", {}, {})
    return rc.run_active_design(task, split, None, spec, params, budget=budget, n_init=2, requery=requery,
                                online_y="minmax", rng_init=rc.init_rng(task, 0, SEED),
                                rng_acq=np.random.default_rng(SEED))


# ---------------------------------------------------------------------------
# The refit path
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("make_task,requery", [(_task_1d, True), (_task_2d, False)])
def test_predict_prefix_equals_reconstruct(make_task: Any, requery: bool) -> None:
    task = make_task()
    split = rc.split_task(task, 0.25, SEED)
    seq = _random_sequence(task, split, budget=8, requery=requery)
    rows = {r["n_queries"]: r for r in rc.reconstruct(task, split, seq, _gp(), online_y="minmax",
                                                        readouts=["rmse_norm"], min_sites=4)}
    targets, scale = task.targets(), float(np.ptp(task.targets()))
    for t in (seq.eval_steps()[1], len(seq)):                            # a non-first prefix and the last
        # the batch reconstruct predicts (rc.eval_batch): a float32 GP is not batch-invariant to the last bits, so the
        # illustration scores on this exact batch too; checked on every site set
        eval_sites, parts = rc.eval_batch(split, np.asarray(seq.site_indices[:t]))
        assert np.array_equal(np.sort(eval_sites), np.arange(task.n_sites))   # every site exactly once
        mean, _ = rc.predict_prefix(task, seq, t, _gp(), "minmax", rc.unit_sites(task)[eval_sites])
        for name, sl in parts.items():
            rmse = float(np.sqrt(np.mean((mean[sl] - targets[eval_sites[sl]]) ** 2)) / scale)
            assert rmse == pytest.approx(rows[t][f"rmse_norm_{name}"], abs=1e-12)


def test_to_unit_maps_sites_like_unit_sites() -> None:
    task = _task_2d()
    np.testing.assert_array_equal(rc.to_unit(task, task.X_sites), rc.unit_sites(task))
    grid = brf.dense_grid(task, 15)                                      # [4 * 15, 2]
    u = rc.to_unit(task, grid)
    assert grid.shape == (60, 2) and u.min() >= 0.0 and u.max() <= 1.0
    with pytest.raises(ValueError):
        rc.to_unit(task, np.zeros((3, 1)))


def test_resolve_snapshots_rules() -> None:
    seq = rc.QuerySequence(kind="active", n_init=2, site_indices=list(range(10)), values=[0.0] * 10)
    assert brf.resolve_snapshots(seq, ["n_init", "mid", "budget"]) == [2, 6, 10]
    assert brf.resolve_snapshots(seq, ["budget", 4, "budget"]) == [4, 10]
    with pytest.raises(ValueError):
        brf.resolve_snapshots(seq, [1])
    fixed = rc.QuerySequence(kind="fixed", site_indices=[0, 1, 2], values=[0.0] * 3)
    assert brf.resolve_snapshots(fixed, ["n_init", "mid"]) == [3]


# ---------------------------------------------------------------------------
# Figure layouts
# ---------------------------------------------------------------------------
def _illustration(task: ReconTask, coverage: float | None) -> viz.ReconIllustration:
    split = rc.split_task(task, 0.25, SEED)
    seq = _random_sequence(task, split, budget=8, requery=len(task.axes) == 1)
    steps = pd.DataFrame([{**r, "reconstructor": m} for m in ("gp_naive", "observed_mean")
                          for r in rc.reconstruct(task, split, seq, _gp() if m == "gp_naive"
                                                  else rc.ObservedMeanReconstructor(), online_y="minmax",
                                                  readouts=["rmse_norm"], min_sites=4)])

    class _Cfg:
        raw = {"online_y_scaler": "minmax", "model_params": {"gp_naive": GP_FIXED}, "device": "cpu"}

    return brf.build_illustration(_Cfg(), task, split, seq, design_label="random", rep=0,
                                  reconstructors=["gp_naive", "observed_mean"], snapshots=[2, 5, 8],
                                  coverage=coverage, dense_points=25, stored=steps, check_atol=1e-12)


def _data_axes(fig: Any) -> list[Any]:
    return [ax for ax in fig.axes if ax.axison]


def test_figure_1d_one_panel_per_snapshot() -> None:
    fig = viz.plot_reconstruction_illustration(_illustration(_task_1d(), 0.8))
    assert len(_data_axes(fig)) == 3
    assert len(fig.axes) == 3 + 2                                         # + legend row + caption row


def test_figure_2d_measured_row_plus_one_row_per_reconstructor() -> None:
    fig = viz.plot_reconstruction_illustration(_illustration(_task_2d(), None))
    assert len(_data_axes(fig)) == (1 + 2) * 3


def test_figure_refuses_more_than_two_axes() -> None:
    X = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    task = ReconTask("toy3/t0", "toy", ("a", "b", "c"), X, (np.array([0.0]), np.array([1.0])))
    with pytest.raises(NotImplementedError):
        brf.dense_grid(task, 5)
    ill = _illustration(_task_2d(), None)
    bad = copy.copy(ill)
    object.__setattr__(bad, "axes", ("a", "b", "c"))
    with pytest.raises(NotImplementedError):
        viz.plot_reconstruction_illustration(bad)


# ---------------------------------------------------------------------------
# Runner: files, candidates, stale removal, fail-fast checks
# ---------------------------------------------------------------------------
def toy_tasks(data_root: str) -> list[ReconTask]:
    """``TASK_BUILDERS`` entry: one 2-D and one 1-D task."""
    return [_task_2d("toy/a2"), _task_1d("toy/b1")]


@pytest.fixture()
def toy_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(br.TASK_BUILDERS, "toy", f"{__name__}:toy_tasks")


def _config(tmp_path: Any, designs: list[str]) -> str:
    raw = {
        "experiment": "bed_reconstruction",
        "tasks": {"builder": "toy", "args": {}, "select": {"subject": None}, "max_tasks": None},
        "data_root": str(tmp_path), "output_root": str(tmp_path / "out"), "cells_root": str(tmp_path / "cells"),
        "tag": "t", "seed": SEED, "device": "cpu", "n_reps": 1, "held_out": {"fraction": 0.25}, "requery": True,
        "online_y_scaler": "minmax", "budget": 6, "n_init": 2,
        "model_params": {"gp_naive": GP_FIXED}, "reconstructors": ["gp_naive", "observed_mean"],
        "designs": [
            {"name": "random", "kind": "active", "acquisition": "random", "params": {}, "models": None},
            {"name": "max_variance", "kind": "active", "acquisition": "max_variance", "params": {},
             "models": ["gp_naive"]},
        ],
        "run_designs": None, "cross": True,
        "readouts": {"names": ["rmse_norm", "r2", "sigma_spearman"], "min_sites": 3},
        "figures": {"formats": ["svg"], "readout": "rmse_norm_all", "curves_exclude": None, "fit_summary": None,
                    "illustration": {"designs": designs, "reps": [0], "max_tasks": None,
                                     "snapshots": ["n_init", "mid", "budget"], "reconstructors": ["gp_naive"],
                                     "interval": 0.8, "bands_2d": True, "dense_points": 20, "check_atol": 1e-9}},
    }
    path = os.path.join(str(tmp_path), "cfg.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    return path


def test_runner_writes_figures_candidates_and_removes_stale(tmp_path: Any, toy_builder: None) -> None:
    cfg = br.load_bed_reconstruction_config(_config(tmp_path, ["random", "max_variance:gp_naive"]))
    run_dir = br.run(cfg)
    idir = os.path.join(run_dir, "figures", brf.ILLUSTRATION_DIR)
    svgs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(idir, "*.svg")))
    assert svgs == sorted(f"{brf.illustration_file(t, d, 0)}.svg" for t in ("toy/a2", "toy/b1")
                          for d in ("random", "max_variance:gp_naive"))
    cand = pd.read_csv(os.path.join(idir, brf.CANDIDATES_FILE))
    assert len(cand) == 4 and {"final_rmse_norm_all_gp_naive", "auc_rmse_norm_all_gp_naive",
                                "target_range", "n_sites", "file"} <= set(cand.columns)
    assert all(os.path.isfile(os.path.join(run_dir, "figures", f)) for f in cand["file"])
    # a stale figure is removed on replot; a narrower selection leaves only its own files
    stale = os.path.join(idir, "stale.svg")
    open(stale, "w", encoding="utf-8").close()
    narrower = br.load_bed_reconstruction_config(_config(tmp_path, ["random"])).raw["figures"]["illustration"]
    br.replot(run_dir, narrower)
    assert not os.path.exists(stale)
    assert len(glob.glob(os.path.join(idir, "*.svg"))) == 2
    # designs [] draws nothing and clears the folder
    br.replot(run_dir, {**narrower, "designs": []})
    assert not glob.glob(os.path.join(idir, "*.svg")) and not os.path.exists(os.path.join(idir, brf.CANDIDATES_FILE))


def test_runner_fails_fast_when_scores_differ(tmp_path: Any, toy_builder: None) -> None:
    cfg = br.load_bed_reconstruction_config(_config(tmp_path, []))
    run_dir = br.run(cfg)
    steps_path = os.path.join(run_dir, "tables", "steps.csv")
    steps = pd.read_csv(steps_path)
    steps["rmse_norm_all"] += 1e-3
    steps.to_csv(steps_path, index=False)
    block = {**cfg.raw["figures"]["illustration"], "designs": ["random"]}
    with pytest.raises(RuntimeError, match="differs from the stored"):
        br.replot(run_dir, block)


def test_config_rejects_bad_illustration_block(tmp_path: Any, toy_builder: None) -> None:
    with pytest.raises(ValueError):
        br.load_bed_reconstruction_config(_config(tmp_path, ["not_a_design"]))
    with pytest.raises(ValueError):
        br.load_bed_reconstruction_config(_config(tmp_path, []), ["figures.illustration.interval=1.5"])


def test_target_reach_is_monotone_and_counts_censored_cells() -> None:
    """A cell reaches the target at its first prefix at or below it and stays reached; one that never does counts as not."""
    from pfns4neurostim.visualization.bed_reconstruction import target_reach

    rows = []
    for task, errs in (("a", [0.5, 0.08, 0.2]), ("b", [0.5, 0.4, 0.3])):
        for t, e in zip((2, 3, 4), errs):
            rows.append({"task_id": task, "rep": 0, "design_label": "random", "reconstructor": "m",
                         "design_kind": "active", "n_queries": t, "rmse_norm_all": e})
    share = target_reach(pd.DataFrame(rows), "rmse_norm_all", 0.1).set_index("n_queries")["share"]
    assert share.to_dict() == {2: 0.0, 3: 0.5, 4: 0.5}


def test_deployment_view_and_paired_groups() -> None:
    """Off-diagonal cells leave the deployment view; pairing is same-queries on random, own-design on max_variance."""
    from pfns4neurostim.visualization.bed_reconstruction import deployment_view, paired_differences

    rows = []
    for design, dmodel in (("random", None), ("max_variance", "a"), ("max_variance", "b")):
        for recon in ("a", "b"):
            auc = {("random", "a"): 0.2, ("random", "b"): 0.3}.get((design, recon), 0.1 if recon == dmodel else 0.9)
            rows.append({"task_id": "t", "rep": 0, "design": design, "design_kind": "active", "design_model": dmodel,
                         "design_label": design if dmodel is None else f"{design}:{dmodel}", "reconstructor": recon,
                         "auc": auc})
    cells = pd.DataFrame(rows)
    kept = deployment_view(cells)
    assert len(kept) == 4 and set(kept["auc"]) == {0.2, 0.3, 0.1}          # the two off-diagonal 0.9 cells are gone
    diff = paired_differences(cells, "auc", "a", "b").set_index("group")["diff"]
    assert np.isclose(diff["random (same queries)"], -0.1)
    assert np.isclose(diff["max_variance (each on its own design)"], 0.0)
