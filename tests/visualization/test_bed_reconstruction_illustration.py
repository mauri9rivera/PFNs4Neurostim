"""Reconstruction illustrations of the BED reconstruction runs (Hyp D, Step 10).

Checks that the refit the figures draw is the scored refit (``predict_prefix`` vs ``reconstruct``), the figure layouts
for a 1-D and a 2-D task, and the runner's files, ``candidates.csv``, stale-file removal and fail-fast checks.
"""
from __future__ import annotations

import copy
import dataclasses

import matplotlib as mpl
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


def test_resolve_snapshots_fractions() -> None:
    """25/50/75/100 % of 10 queries: half-up rounding (2.5 -> 3, 7.5 -> 8); a tiny fraction rises to n_init."""
    seq = rc.QuerySequence(kind="active", n_init=2, site_indices=list(range(10)), values=[0.0] * 10)
    assert brf.resolve_snapshots(seq, [0.25, 0.5, 0.75, 1.0]) == [3, 5, 8, 10]
    assert brf.resolve_snapshots(seq, [0.05, 1.0]) == [2, 10]


# ---------------------------------------------------------------------------
# Figure layouts
# ---------------------------------------------------------------------------
def _illustration(task: ReconTask, coverage: float | None, layout_2d: str = "curves") -> viz.ReconIllustration:
    split = rc.split_task(task, 0.25, SEED)
    seq = _random_sequence(task, split, budget=8, requery=len(task.axes) == 1)
    steps = pd.DataFrame([{**r, "reconstructor": m} for m in ("gp_naive", "observed_mean")
                          for r in rc.reconstruct(task, split, seq, _gp() if m == "gp_naive"
                                                  else rc.ObservedMeanReconstructor(), online_y="minmax",
                                                  readouts=["rmse_norm"], min_sites=4)])

    class _Cfg:
        raw = {"online_y_scaler": "minmax", "model_params": {"gp_naive": GP_FIXED}, "device": "cpu"}

    members = {m: ("random", seq, steps) for m in ("gp_naive", "observed_mean")}   # model-free: one shared sequence
    return brf.build_illustration(_Cfg(), task, split, members, design="random", rep=0, snapshots=[2, 5, 8],
                                  coverage=coverage, dense_points=25, check_atol=1e-12, layout_2d=layout_2d)


def _data_axes(fig: Any) -> list[Any]:
    return [ax for ax in fig.axes if ax.axison]


def test_figure_1d_one_panel_per_snapshot() -> None:
    fig = viz.plot_reconstruction_illustration(_illustration(_task_1d(), 0.8))
    assert len(_data_axes(fig)) == 3
    assert len(fig.axes) == 3 + 1                                         # + legend row (no caption, 2026-12-01)
    assert not any(t.get_text().startswith("Each column") for t in fig.texts + [t for a in fig.axes for t in a.texts])
    assert fig._suptitle.get_text() == "p0 | random"                     # subject tag + design type only (2026-12-02)


def test_figure_1d_observed_mean_has_no_band() -> None:
    """Only gp_naive draws a band; the observed mean keeps its line but no band (user, 2026-12-01)."""
    fig = viz.plot_reconstruction_illustration(_illustration(_task_1d(), 0.8))
    for ax in _data_axes(fig):
        assert len([c for c in ax.collections if isinstance(c, mpl.collections.PolyCollection)]) == 1


def test_figure_2d_measured_row_plus_one_row_per_reconstructor() -> None:
    fig = viz.plot_reconstruction_illustration(_illustration(_task_2d(), None))
    assert len(_data_axes(fig)) == (1 + 2) * 3


def test_figure_2d_surfaces_measured_map_plus_one_map_per_reconstructor_and_snapshot() -> None:
    """``layout_2d: surfaces`` (user, 2026-12-04): predicted at the sites; the measured map once, then one heatmap per
    reconstructor x snapshot, one shared colour range (the measured targets)."""
    ill = _illustration(_task_2d(), None, "surfaces")
    assert np.array_equal(ill.X_dense, ill.X_sites)
    fig = viz.plot_reconstruction_illustration(ill)
    shown = [ax for ax in fig.axes if ax.get_visible() and ax.images]
    assert len(shown) == 1 + 2 * 3
    lims = {tuple(np.round(ax.images[0].get_clim(), 9)) for ax in shown}
    assert len(lims) == 1
    grid = shown[0].images[0].get_array()
    assert grid.shape == (4, 7)                                           # rows = pulse widths, columns = currents
    with pytest.raises(ValueError, match="layout_2d"):
        dataclasses.replace(ill, layout_2d="bogus")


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


def _config(tmp_path: Any, designs: Any, elpd: dict[str, Any] | None = None,
            waveform: dict[str, Any] | None = None, queries_to_tau: dict[str, Any] | None = None) -> str:
    raw = {
        "experiment": "bed_reconstruction",
        "tasks": {"builder": "toy", "args": {}, "select": {"subject": None}, "max_tasks": None},
        "data_root": str(tmp_path), "output_root": str(tmp_path / "out"), "cells_root": str(tmp_path / "cells"),
        "condition": None, "tag": "t", "seed": SEED, "device": "cpu", "n_reps": 1, "held_out": {"fraction": 0.25}, "requery": True,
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
                                     "interval": 0.8, "bands_2d": True, "layout_2d": "curves", "dense_points": 20, "check_atol": 1e-9,
                                     "device": "cpu", "workers": 1},
                    "elpd": elpd, "waveform_curves": waveform, "queries_to_tau": queries_to_tau},
    }
    path = os.path.join(str(tmp_path), "cfg.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    return path


def test_runner_writes_figures_candidates_and_removes_stale(tmp_path: Any, toy_builder: None) -> None:
    cfg = br.load_bed_reconstruction_config(_config(tmp_path, ["random", "max_variance:gp_naive"]))
    run_dir = br.run(cfg)
    idir = os.path.join(run_dir, "figures", brf.ILLUSTRATION_DIR)
    svgs = sorted(os.path.relpath(p, idir).replace(os.sep, "/") for p in glob.glob(os.path.join(idir, "**", "*.svg"),
                                                                                    recursive=True))
    assert svgs == sorted(f"{brf.design_dir(d)}/{brf.illustration_file(t, 0)}.svg" for t in ("toy/a2", "toy/b1")
                          for d in ("random", "max_variance"))         # one folder per design type (2026-12-02)
    assert ":" not in "".join(svgs)                                       # Windows-safe folder names
    cand = pd.read_csv(os.path.join(idir, brf.CANDIDATES_FILE))
    assert len(cand) == 4 and {"final_rmse_norm_all_gp_naive", "auc_rmse_norm_all_gp_naive", "design_label_gp_naive",
                                "target_range", "n_sites", "file"} <= set(cand.columns)
    own = cand[cand["design"] == "max_variance"]
    assert (own["design_label_gp_naive"] == "max_variance:gp_naive").all()
    assert all(os.path.isfile(os.path.join(run_dir, "figures", f)) for f in cand["file"])
    # a stale figure is removed on replot; a narrower selection leaves only its own files
    stale = os.path.join(idir, brf.design_dir("random"), "stale.svg")
    open(stale, "w", encoding="utf-8").close()
    outside = os.path.join(run_dir, "figures", "keep_me.svg")              # the cleanup never leaves the folder
    open(outside, "w", encoding="utf-8").close()
    narrower = br.load_bed_reconstruction_config(_config(tmp_path, ["random"])).raw["figures"]["illustration"]
    br.replot(run_dir, narrower)
    assert not os.path.exists(stale) and os.path.exists(outside)
    assert len(glob.glob(os.path.join(idir, "**", "*.svg"), recursive=True)) == 2
    assert not os.path.isdir(os.path.join(idir, brf.design_dir("max_variance")))   # emptied folder removed
    # designs "all" draws every design; [] draws nothing and clears the folder
    br.replot(run_dir, {**narrower, "designs": "all"})
    assert len(glob.glob(os.path.join(idir, "**", "*.svg"), recursive=True)) == 4
    br.replot(run_dir, {**narrower, "designs": []})
    assert not glob.glob(os.path.join(idir, "**", "*.svg"), recursive=True)
    assert not os.path.exists(os.path.join(idir, brf.CANDIDATES_FILE))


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


def test_own_design_groups_pair_each_model_with_its_own_design() -> None:
    """``eig`` (model a) and ``eig_gp`` (model b) make one ``eig`` group; random gives both the shared sequence; the
    excluded or undrawn model never appears; cross cells never enter (user, 2026-12-02)."""
    rows = [("random", "random", ""), ("eig:a", "eig", "a"), ("eig_gp:b", "eig", "b"), ("max_entropy:a", "max_entropy", "a")]
    combos = pd.DataFrame([{"task_id": "t", "rep": 0, "design_label": lab, "design_kind": "active", "design_type": typ,
                            "design_model": mdl} for lab, typ, mdl in rows])
    groups = {g["design"]: g["members"] for g in brf.own_design_groups(combos, ["a", "b"])}
    assert groups == {"random": {"a": "random", "b": "random"}, "eig": {"a": "eig:a", "b": "eig_gp:b"},
                      "max_entropy": {"a": "max_entropy:a"}}
    assert {g["design"] for g in brf.own_design_groups(combos, ["b"])} == {"random", "eig"}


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


def test_paired_groups_match_model_split_designs_by_acquisition() -> None:
    """``eig`` (TabPFN design) and ``eig_gp`` (GP design) pair as one own-design group through ``acq_type``."""
    from pfns4neurostim.visualization.bed_reconstruction import paired_differences

    rows = []
    for design, dmodel in (("random", None), ("eig", "a"), ("eig_gp", "b"), ("max_entropy", "a")):
        for recon in ("a", "b"):
            rows.append({"task_id": "t", "rep": 0, "design": design, "design_kind": "active", "design_model": dmodel,
                         "acq_type": "random" if dmodel is None else design.removesuffix("_gp"),
                         "design_label": design if dmodel is None else f"{design}:{dmodel}",
                         "reconstructor": recon, "auc": 0.1 if recon == "a" else 0.3})
    groups = set(paired_differences(pd.DataFrame(rows), "auc", "a", "b")["group"])
    assert groups == {"random (same queries)", "eig (each on its own design)"}   # max_entropy has no GP partner


def test_error_curves_band_switch() -> None:
    """The run's error-curve figure draws no IQR band (user, 2026-12-01); the calibration figure keeps one."""
    from pfns4neurostim.visualization.bed_reconstruction import plot_error_curves

    rows = [{"task_id": t, "rep": 0, "design_label": "random", "design_kind": "active", "reconstructor": "gp_mll",
             "n_queries": q, "rmse_norm_all": 0.1 * q + 0.01 * i} for i, t in enumerate("abc") for q in (2, 3, 4)]
    steps = pd.DataFrame(rows)

    def polys(fig: Any) -> list[Any]:
        return [c for c in fig.axes[0].collections if isinstance(c, mpl.collections.PolyCollection)]

    assert polys(plot_error_curves(steps, steps.iloc[0:0], "rmse_norm_all", band=False)) == []
    assert len(polys(plot_error_curves(steps, steps.iloc[0:0], "rmse_norm_all", band=True))) == 1


# ---------------------------------------------------------------------------
# ELPD (user, 2026-12-01)
# ---------------------------------------------------------------------------
def test_heldout_trials_leave_out_exactly_the_queried_trials() -> None:
    from pfns4neurostim.evaluation.predictive_density import heldout_trials

    task = _task_1d()
    split = rc.split_task(task, 0.0, SEED)
    seq = _random_sequence(task, split, budget=6, requery=True)
    sites, values = heldout_trials(task, seq, 4)
    n_all = sum(len(t) for t in task.trials)
    assert sites.size == n_all - 4
    used = set(zip(seq.site_indices[:4], seq.trial_indices[:4]))
    left = [(s, k) for s, tr in enumerate(task.trials) for k in range(len(tr)) if (s, k) not in used]
    assert np.allclose(values, [task.trials[s][k] for s, k in left])


def test_log_density_heldout_gaussian_matches_scipy() -> None:
    """A Gaussian reconstructor is scored with the normal log density of its raw-scale marginal."""
    from scipy import stats

    from pfns4neurostim.evaluation.predictive_density import heldout_trials, log_density_heldout

    task = _task_1d()
    split = rc.split_task(task, 0.0, SEED)
    seq = _random_sequence(task, split, budget=6, requery=True)
    scored = log_density_heldout(task, seq, 5, _gp(), "minmax", floor_nats=-1e6)    # a floor that never binds
    sites, y = heldout_trials(task, seq, 5)
    mean, std = rc.predict_prefix(task, seq, 5, _gp(), "minmax", rc.unit_sites(task)[sites])
    assert np.allclose(scored.lpd, stats.norm.logpdf(y, mean, std))
    assert scored.n_floored == 0 and scored.n_neginf == 0


def test_elpd_differences_paired_se() -> None:
    """Differences are paired per task against the row with the highest mean; the best row is 0 +/- 0."""
    from pfns4neurostim.visualization.bed_reconstruction import elpd_differences

    rows = []
    for task, (a, b) in {"t1": (-1.0, -1.5), "t2": (-2.0, -2.1), "t3": (-0.5, -1.4)}.items():
        for recon, v in (("a", a), ("b", b)):
            for rep in (0, 1):                                            # reps averaged per task first
                rows.append({"group": "same", "frac": 1.0, "t": 6, "task_id": task, "rep": rep,
                             "design_label": "random", "reconstructor": recon, "lpd_mean": v + 0.1 * (rep - 0.5)})
    d = elpd_differences(pd.DataFrame(rows)).set_index("reconstructor")
    assert d.loc["a", "diff"] == 0.0 and d.loc["a", "se"] == 0.0
    diffs = np.array([-0.5, -0.1, -0.9])
    assert np.isclose(d.loc["b", "diff"], diffs.mean())
    assert np.isclose(d.loc["b", "se"], diffs.std(ddof=1) / np.sqrt(3))


def test_runner_writes_elpd_table_and_figure(tmp_path: Any, toy_builder: None) -> None:
    elpd = {"snapshots": [0.5, 1.0], "designs": "deployment", "device": "cpu", "workers": 1, "floor_nats": -30.0}
    cfg = br.load_bed_reconstruction_config(_config(tmp_path, [], elpd))
    run_dir = br.run(cfg)
    table = pd.read_csv(os.path.join(run_dir, "tables", brf.ELPD_TABLE))
    assert set(table["group"]) == {"same", "own"} and set(table["frac"]) == {0.5, 1.0}
    assert np.isfinite(table["lpd_mean"]).all()
    assert (table["floor_nats"] == -30.0).all() and (table["n_floored"] >= table["n_neginf"]).all()
    own = table[table["group"] == "own"]
    assert (own["design_label"] == "max_variance:" + own["reconstructor"]).all()
    assert os.path.isfile(os.path.join(run_dir, "figures", "elpd.svg"))
    mtime = os.path.getmtime(os.path.join(run_dir, "tables", brf.ELPD_TABLE))
    br.replot(run_dir)                                                    # fresh table: reused, not recomputed
    assert os.path.getmtime(os.path.join(run_dir, "tables", brf.ELPD_TABLE)) == mtime
    stale = table.copy()                                                  # a cell whose sequence changed: recomputed
    stale.loc[0, "seq_hash"] = "000000000000"
    stale.to_csv(os.path.join(run_dir, "tables", brf.ELPD_TABLE), index=False)
    br.replot(run_dir)
    assert pd.read_csv(os.path.join(run_dir, "tables", brf.ELPD_TABLE))["seq_hash"].iloc[0] == table["seq_hash"].iloc[0]
    other = table.copy()                                                  # scored under another floor: recomputed
    other["floor_nats"] = -10.0
    other.to_csv(os.path.join(run_dir, "tables", brf.ELPD_TABLE), index=False)
    br.replot(run_dir)
    assert (pd.read_csv(os.path.join(run_dir, "tables", brf.ELPD_TABLE))["floor_nats"] == -30.0).all()
    with pytest.raises(ValueError):
        br.load_bed_reconstruction_config(_config(tmp_path, [], {**elpd, "snapshots": [1.5]}))
    for bad in (None, float("inf"), "low"):                               # the floor must be declared and finite
        with pytest.raises(ValueError):
            br.load_bed_reconstruction_config(_config(tmp_path, [], {**elpd, "floor_nats": bad}))
    without = {k: v for k, v in elpd.items() if k != "floor_nats"}
    with pytest.raises(ValueError):
        br.load_bed_reconstruction_config(_config(tmp_path, [], without))


# ---------------------------------------------------------------------------
# Waveform curves (user, 2026-12-02)
# ---------------------------------------------------------------------------
def test_runner_writes_waveform_curves(tmp_path: Any, toy_builder: None) -> None:
    """Best own design per surrogate; every refit reproduces steps.csv; D3 / D4 / D5 + error and reach figures; reuse."""
    from pfns4neurostim.visualization import style

    waveform = {"best_by": "auc_rmse_norm_all", "lower_is_better": True, "snapshot": 0.75, "reps": [0],
                "target_error": 0.05, "check_atol": 1e-9, "device": "cpu", "workers": 1}
    cfg = br.load_bed_reconstruction_config(_config(tmp_path, [], None, waveform))
    run_dir = br.run(cfg)
    tdir = os.path.join(run_dir, "tables")
    best = pd.read_csv(os.path.join(tdir, brf.WAVEFORM_BEST_TABLE))
    assert list(best["reconstructor"]) == ["gp_naive"]                    # the observed mean is never drawn
    cells = pd.read_csv(os.path.join(tdir, "cells.csv"))
    own = cells[(cells["reconstructor"] == "gp_naive") & (cells["design_kind"] == "active")]
    med = own.groupby("design_label")["auc_rmse_norm_all"].median()
    assert best["design_label"].iloc[0] == med.idxmin()
    errors = pd.read_csv(os.path.join(tdir, brf.WAVEFORM_ERRORS_TABLE))
    assert set(errors["design_label"]) == {med.idxmin()} and (errors["rmse_norm"] >= 0).all()
    assert set(errors["axis"]) == {"current", "pulse_width", "intensity"}
    maps = pd.read_csv(os.path.join(tdir, brf.WAVEFORM_MAPS_TABLE))
    assert set(maps["n_queries"]) == {5}                                  # 0.75 x 6 queries, half up -> 5
    wdir = os.path.join(run_dir, "figures", style.BED_WAVEFORM_DIR)
    # two subjects (s0, p0) -> one D3 per subject, D4 / D5 under the subject (user, 2026-12-04)
    for rel in ("error_curves_d3.svg", "target_reach_d3.svg", "gp_naive/D3_marginal_curves/s0.svg",
                "gp_naive/D3_marginal_curves/p0.svg", "gp_naive/D4_surfaces/s0/c0.svg",
                "gp_naive/D5_interactions/s0/c0.svg"):
        assert os.path.isfile(os.path.join(wdir, rel)), rel
    assert not os.path.isdir(os.path.join(wdir, "gp_naive", "D4_surfaces", "p0"))   # 1-D task: no D4 / D5
    mtime = os.path.getmtime(os.path.join(tdir, brf.WAVEFORM_ERRORS_TABLE))
    br.replot(run_dir)                                                    # fingerprint matches: tables reused
    assert os.path.getmtime(os.path.join(tdir, brf.WAVEFORM_ERRORS_TABLE)) == mtime
    with pytest.raises(ValueError):
        br.load_bed_reconstruction_config(_config(tmp_path, [], None, {**waveform, "snapshot": 1.5}))


def two_subject_tasks(data_root: str) -> list[ReconTask]:
    """``TASK_BUILDERS`` entry: two subjects sharing one channel name (2-D tasks; distinct surfaces)."""
    a, b = _task_2d("toy/s0c0"), _task_2d("toy/s1c0")
    b = ReconTask(task_id=b.task_id, dataset=b.dataset, axes=b.axes, X_sites=b.X_sites,
                  trials=tuple(2.0 * t + 1.0 for t in b.trials), meta={**b.meta, "subject": "s1"}, labels=b.labels)
    return [a, b]


def test_waveform_curves_keep_subjects_apart(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two subjects with the same channel: one D3 per subject, distinct D4 / D5 files, no cross-subject mixing."""
    import re

    from pfns4neurostim.visualization import style

    monkeypatch.setitem(br.TASK_BUILDERS, "toy", f"{__name__}:two_subject_tasks")
    waveform = {"best_by": "auc_rmse_norm_all", "lower_is_better": True, "snapshot": 0.75, "reps": [0],
                "target_error": 0.05, "check_atol": 1e-9, "device": "cpu", "workers": 1}
    run_dir = br.run(br.load_bed_reconstruction_config(_config(tmp_path, [], None, waveform)))
    wdir = os.path.join(run_dir, "figures", style.BED_WAVEFORM_DIR, "gp_naive")
    for subject in ("s0", "s1"):
        for rel in (f"D3_marginal_curves/{subject}.svg", f"D4_surfaces/{subject}/c0.svg",
                    f"D5_interactions/{subject}/c0.svg"):
            assert os.path.isfile(os.path.join(wdir, rel)), rel
    assert not os.path.isfile(os.path.join(wdir, "D3_marginal_curves.svg"))
    with open(os.path.join(wdir, "D3_marginal_curves", "s1.svg"), encoding="utf-8") as fh:
        text = fh.read()
    assert re.search(r">[^<]*s1[^<]*<", text) and not re.search(r">[^<]*s0[^<]*<", text)


def test_runner_writes_queries_to_tau(tmp_path: Any, toy_builder: None) -> None:
    """E2 block: tables of every cell and of the sweep, the two figures; a bad block is refused at load."""
    from pfns4neurostim.visualization import style

    e2 = {"readout": "r2_all", "tau": 0.5, "tau_grid": [0.2, 0.5, 0.8], "best_by": "auc_rmse_norm_all",
          "lower_is_better": True, "references": ["random"]}
    run_dir = br.run(br.load_bed_reconstruction_config(_config(tmp_path, [], None, None, e2)))
    tdir = os.path.join(run_dir, "tables")
    q = pd.read_csv(os.path.join(tdir, brf.E2_CELLS_TABLE))
    cells = pd.read_csv(os.path.join(tdir, "cells.csv"))
    assert len(q) == len(cells) and {"first", "sustained", "first_censored", "sustained_censored"} <= set(q.columns)
    assert ((q["sustained"] >= q["first"]) | q["sustained"].isna()).all()
    sweep = pd.read_csv(os.path.join(tdir, brf.E2_SWEEP_TABLE))
    assert set(sweep["tau"]) == {0.2, 0.5, 0.8} and set(sweep["crossing"]) == {"first", "sustained"}
    for f in ("reach_tau0.5.svg", "tau_sensitivity.svg"):
        assert os.path.isfile(os.path.join(run_dir, "figures", style.BED_E2_DIR, f)), f
    for bad in ({**e2, "tau": 0.6}, {**e2, "readout": "nope_all"}, {**e2, "tau_grid": [0.5]}):
        with pytest.raises(ValueError):
            br.load_bed_reconstruction_config(_config(tmp_path, [], None, None, bad))


def toy_ceiling_tasks(data_root: str) -> list[ReconTask]:
    """``TASK_BUILDERS`` entry: the toy tasks, each with a split-half ceiling in its meta (0.8 and 0.5)."""
    out = []
    for task, ceiling in zip(toy_tasks(data_root), ("0.8000", "0.5000")):
        out.append(dataclasses.replace(task, meta={**task.meta, "split_half_r2": ceiling}))
    return out


def test_runner_writes_relative_queries_to_tau(tmp_path: Any, toy_builder: None,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """``tau_relative_to``: the cells table records each task's absolute threshold = tau x its ceiling column."""
    e2 = {"readout": "r2_all", "tau": 0.5, "tau_relative_to": "split_half_r2", "tau_grid": [0.2, 0.5, 0.8],
          "best_by": "auc_rmse_norm_all", "lower_is_better": True, "references": ["random"]}
    with pytest.raises(KeyError, match="split_half_r2"):                  # the plain toy tasks carry no ceiling column
        br.run(br.load_bed_reconstruction_config(_config(tmp_path, [], None, None, e2)))
    for bad in ({**e2, "tau_relative_to": 3}, {**e2, "unknown_key": 1}):
        with pytest.raises(ValueError):
            br.load_bed_reconstruction_config(_config(tmp_path, [], None, None, bad))
    monkeypatch.setitem(br.TASK_BUILDERS, "toy", f"{__name__}:toy_ceiling_tasks")
    run_dir = br.run(br.load_bed_reconstruction_config(_config(tmp_path, [], None, None, e2)))
    q = pd.read_csv(os.path.join(run_dir, "tables", brf.E2_CELLS_TABLE))
    assert q.groupby("task_id")["threshold"].first().to_dict() == pytest.approx({"toy/a2": 0.4, "toy/b1": 0.25})
    sweep = pd.read_csv(os.path.join(run_dir, "tables", brf.E2_SWEEP_TABLE))
    assert sweep["relative"].all() and set(sweep["tau"]) == {0.2, 0.5, 0.8}


# ---------------------------------------------------------------------------
# hbMEP-paper style (user, 2026-12-09): queried / unqueried split, example selection, optional block keys, preview folder
# ---------------------------------------------------------------------------
from pfns4neurostim.visualization import style  # noqa: E402


def test_split_queried_trials_removes_each_queried_value_once() -> None:
    trials = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0]), np.array([6.0])]
    left = viz.split_queried_trials(trials, np.array([0, 0, 1, 2]), np.array([2.0, 3.0, 5.0, 6.0]), t=3)
    assert [v.tolist() for v in left] == [[1.0], [4.0], [6.0]]            # the 4th query (site 2) is not counted at t = 3
    again = viz.split_queried_trials(trials, np.array([0, 0]), np.array([2.0, 2.0]), t=1)
    assert [v.tolist() for v in again] == [[1.0, 3.0], [4.0, 5.0], [6.0]]
    with pytest.raises(ValueError, match="not among the recorded trials"):
        viz.split_queried_trials(trials, np.array([1]), np.array([9.0]), t=1)
    with pytest.raises(ValueError, match="outside"):
        viz.split_queried_trials(trials, np.array([1]), np.array([5.0]), t=2)


def test_hbmep_illustration_one_panel_per_model_and_snapshot_with_the_query_split_drawn() -> None:
    ill = _illustration(_task_1d(), 0.95)
    fig = viz.plot_reconstruction_illustration_hbmep(ill)
    panels = _data_axes(fig)
    assert len(panels) == 3 * 2                                           # snapshots (rows) x models (columns)
    n_trials = sum(len(t) for t in ill.trials)
    queried_color, pale_color = style.BED_HBMEP_QUERIED_COLOR, style.BED_HBMEP_UNQUERIED_COLOR
    for ax, snap in zip(panels, [s for s in ill.snapshots for _ in ill.reconstructors]):
        queried = [ln for ln in ax.lines if ln.get_color() == queried_color]
        pale = [ln for ln in ax.lines if ln.get_color() == pale_color]
        assert sum(len(ln.get_xdata()) for ln in queried) == snap.t
        assert sum(len(ln.get_xdata()) for ln in pale) == n_trials - snap.t
        assert any(ln.get_color() == style.BED_HBMEP_MEAN_LINE_COLOR for ln in ax.lines)   # black predictive mean
        assert len(ax.collections) == 1                                   # the grey band
    assert [ax.get_title() for ax in panels[:2]] == [style.model_label(m) for m in ill.reconstructors]


def test_hbmep_illustration_needs_a_band_and_a_1d_task() -> None:
    with pytest.raises(ValueError, match="interval"):
        viz.plot_reconstruction_illustration_hbmep(_illustration(_task_1d(), None))
    with pytest.raises(NotImplementedError, match="1-D"):
        viz.plot_reconstruction_illustration_hbmep(_illustration(_task_2d(), 0.95))


def test_default_illustration_style_is_unchanged_by_the_new_option() -> None:
    fig = viz.plot_reconstruction_illustration(_illustration(_task_1d(), 0.8))
    assert len(_data_axes(fig)) == 3 and fig._suptitle.get_text() == "p0 | random"


def _example_cells(values: dict[str, float], rep: int = 0, label: str = "random", recon: str = "m") -> pd.DataFrame:
    return pd.DataFrame([{"task_id": t, "rep": rep, "design_label": label, "reconstructor": recon, "final_rmse_norm_all": v}
                         for t, v in values.items()])


def _rule(**kw: Any) -> dict[str, Any]:
    return {"design_label": "random", "reconstructor": "m", "rep": 0, "readout": "final_rmse_norm_all",
            "percentiles": [25, 50, 75], **kw}


def test_example_tasks_are_the_nearest_to_the_declared_percentiles() -> None:
    cells = _example_cells({"t1": 0.1, "t2": 0.2, "t3": 0.4, "t4": 0.8, "t5": 1.0})
    out = brf.select_example_tasks(cells, _rule())
    # numpy percentiles of [0.1, 0.2, 0.4, 0.8, 1.0]: 25 -> 0.2, 50 -> 0.4, 75 -> 0.8 (positions 1, 2, 3)
    assert out["task_id"].tolist() == ["t2", "t3", "t4"]
    assert out["target"].tolist() == pytest.approx([0.2, 0.4, 0.8]) and out["value"].tolist() == [0.2, 0.4, 0.8]
    assert out["percentile"].tolist() == [25.0, 50.0, 75.0]


def test_example_selection_skips_a_task_already_chosen_and_breaks_ties_by_task_id() -> None:
    cells = _example_cells({"t1": 0.0, "t2": 1.0, "t3": 10.0})
    out = brf.select_example_tasks(cells, _rule(percentiles=[10, 20]))     # targets 1.0 and 2.0 ... recomputed below
    # percentiles of [0, 1, 10]: 10 -> 0.2 (nearest t1 = 0.0), 20 -> 0.4 (nearest t1 again, taken -> t2 = 1.0)
    assert out["task_id"].tolist() == ["t1", "t2"]
    tie = brf.select_example_tasks(_example_cells({"b": 0.0, "a": 2.0}), _rule(percentiles=[50]))
    assert tie["task_id"].tolist() == ["a"]                                # |0 - 1| = |2 - 1|: the smaller task id


def test_example_selection_uses_only_the_named_design_reconstructor_and_rep() -> None:
    cells = pd.concat([_example_cells({"t1": 0.1, "t2": 0.9}),
                       _example_cells({"t1": 5.0, "t2": 6.0}, rep=1), _example_cells({"t1": 7.0, "t2": 8.0}, label="eig"),
                       _example_cells({"t1": 9.0, "t2": 9.5}, recon="other")], ignore_index=True)
    out = brf.select_example_tasks(cells, _rule(percentiles=[0, 100]))
    assert out["value"].tolist() == [0.1, 0.9]
    with pytest.raises(ValueError, match="no cell of"):
        brf.select_example_tasks(cells, _rule(rep=3))
    with pytest.raises(ValueError, match="not a column"):
        brf.select_example_tasks(cells, _rule(readout="nope"))
    with pytest.raises(ValueError, match="cannot give"):
        brf.select_example_tasks(_example_cells({"t1": 0.1}), _rule(percentiles=[25, 75]))
    bad = _example_cells({"t1": 0.1, "t2": np.nan})
    with pytest.raises(ValueError, match="non-finite"):
        brf.select_example_tasks(bad, _rule())


_DESIGNS = [{"name": "random", "kind": "active", "acquisition": "random", "params": {}, "models": None}]
_BLOCK = {"designs": "all", "reps": [0], "max_tasks": None, "snapshots": [0.5, 1.0], "reconstructors": None,
          "interval": 0.95, "bands_2d": False, "layout_2d": "curves", "dense_points": 20, "check_atol": 0.01,
          "device": "cpu", "workers": 1}


def test_validation_accepts_the_optional_keys_and_still_rejects_unknown_ones() -> None:
    brf.validate_illustration(_BLOCK, _DESIGNS, ["m"], "cfg")             # no style, no examples: today's blocks
    brf.validate_illustration({**_BLOCK, "style": "hbmep", "examples": _rule()}, _DESIGNS, ["m"], "cfg")
    with pytest.raises(ValueError, match="unknown key"):
        brf.validate_illustration({**_BLOCK, "colour": "red"}, _DESIGNS, ["m"], "cfg")
    with pytest.raises(ValueError, match="style"):
        brf.validate_illustration({**_BLOCK, "style": "paper"}, _DESIGNS, ["m"], "cfg")
    with pytest.raises(ValueError, match="predictive band"):
        brf.validate_illustration({**_BLOCK, "style": "hbmep", "interval": None}, _DESIGNS, ["m"], "cfg")
    with pytest.raises(ValueError, match="max_tasks must be null"):
        brf.validate_illustration({**_BLOCK, "examples": _rule(), "max_tasks": 3}, _DESIGNS, ["m"], "cfg")


@pytest.mark.parametrize("bad, message", [
    ({"design_label": "eig"}, "design_label"), ({"reconstructor": "z"}, "reconstructor"), ({"rep": -1}, "rep"),
    ({"readout": ""}, "readout"), ({"percentiles": [25, 125]}, "percentiles"), ({"percentiles": [50, 50]}, "percentiles"),
    ({"percentiles": []}, "percentiles")])
def test_validate_examples_rejects_bad_rules(bad: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        brf.validate_examples(_rule(**bad), _DESIGNS, ["m"], "cfg")
    with pytest.raises(ValueError, match="missing"):
        brf.validate_examples({k: v for k, v in _rule().items() if k != "rep"}, _DESIGNS, ["m"], "cfg")


def toy_tasks_1d(data_root: str) -> list[ReconTask]:
    """``TASK_BUILDERS`` entry: three 1-D tasks with different noise (distinct final errors)."""
    out = []
    for k in range(3):
        x = np.linspace(10.0, 100.0, 12)
        f = 1.0 / (1.0 + np.exp(-(x - 55.0) / 8.0))
        rng = np.random.default_rng(10 + k)
        trials = tuple(f[i] + 0.05 * (k + 1) * rng.standard_normal(3) for i in range(x.size))
        out.append(ReconTask(task_id=f"toy1d/t{k}", dataset="toy", axes=("intensity",), X_sites=x[:, None], trials=trials,
                             meta={"subject": f"p{k}", "channel": "APB", "condition": "c"}))
    return out


def test_preview_folder_gets_the_hbmep_style_examples_and_the_runs_own_illustrations_are_untouched(
        tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(br.TASK_BUILDERS, "toy1d", f"{__name__}:toy_tasks_1d")
    path = _config(tmp_path, ["random"])
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["tasks"]["builder"] = "toy1d"
    raw["figures"]["illustration"]["reconstructors"] = ["gp_naive"]
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    run_dir = br.run(br.load_bed_reconstruction_config(path))
    idir = os.path.join(run_dir, "figures", brf.ILLUSTRATION_DIR)
    before = {p: os.path.getmtime(p) for p in glob.glob(os.path.join(idir, "**", "*.*"), recursive=True)}
    assert len(before) == 4                                               # 3 task figures + candidates.csv
    with open(os.path.join(run_dir, "config.yaml"), encoding="utf-8") as fh:
        resolved = yaml.safe_load(fh)
    cells = pd.read_csv(os.path.join(run_dir, "tables", "cells.csv"))
    rule = {"design_label": "random", "reconstructor": "gp_naive", "rep": 0, "readout": "final_rmse_norm_all",
            "percentiles": [0, 100]}
    block = {**raw["figures"]["illustration"], "style": "hbmep", "interval": 0.95, "examples": rule, "snapshots": [1.0]}
    preview = os.path.join(run_dir, "figures", "hbmep_style_preview")
    written = brf.write_illustrations(run_dir, resolved, block, ("svg",), out_dir=preview)
    svgs = sorted(p for p in written if p.endswith(".svg"))
    chosen = brf.select_example_tasks(cells, rule)
    assert len(svgs) == 2 and all(os.path.dirname(os.path.dirname(p)) == preview for p in svgs)
    cand = pd.read_csv(os.path.join(preview, brf.CANDIDATES_FILE))
    assert sorted(cand["task_id"]) == sorted(chosen["task_id"])
    assert dict(zip(cand["task_id"], cand["example_percentile"])) == dict(zip(chosen["task_id"], chosen["percentile"]))
    assert all(f.startswith("hbmep_style_preview/") for f in cand["file"])
    after = {p: os.path.getmtime(p) for p in glob.glob(os.path.join(idir, "**", "*.*"), recursive=True)}
    assert after == before                                                # the run's own illustrations were not touched


def test_models_illustration_draws_each_model_in_its_colour_with_the_target() -> None:
    ill = _illustration(_task_1d(), 0.8)
    fig = viz.plot_reconstruction_illustration_models(ill)
    panels = _data_axes(fig)
    assert len(panels) == 3 * 2                                           # snapshots (rows) x models (columns)
    target_color = style.BED_ILLUSTRATION_TARGET_COLOR
    for ax, model in zip(panels, [m for _ in ill.snapshots for m in ill.reconstructors]):
        color = mpl.colors.to_hex(style.model_color(model))
        assert any(mpl.colors.to_hex(ln.get_color()) == color for ln in ax.lines)   # the model's own mean
        assert any(ln.get_color() == target_color and ln.get_linestyle() == "--" for ln in ax.lines)
        n_bands = 0 if model in style.BED_ILLUSTRATION_NO_BAND else 1     # the observed mean has no band
        assert len(ax.collections) == n_bands
    assert [ax.get_title() for ax in panels[:2]] == [style.model_label(m) for m in ill.reconstructors]
    with pytest.raises(ValueError, match="models illustration style"):
        viz.plot_reconstruction_illustration_models(_illustration(_task_1d(), None))


def test_illustration_columns_follow_the_block_order() -> None:
    raw = {"reconstructors": ["gp_naive", "tabpfn_v2_5", "observed_mean"], "model_params": {}}
    cells = pd.DataFrame({"reconstructor": ["gp_naive", "tabpfn_v2_5", "observed_mean"]})
    assert brf._checked_recons("run", raw, {}, cells, None) == ["gp_naive", "tabpfn_v2_5", "observed_mean"]
    # a block that names its models draws them in its own order; a model the run lacks is dropped
    assert brf._checked_recons("run", raw, {}, cells, ["tabpfn_v2_5", "absent", "gp_naive"]) == ["tabpfn_v2_5", "gp_naive"]
