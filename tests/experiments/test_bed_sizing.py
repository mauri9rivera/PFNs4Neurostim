"""Tests of the BED GPU-sizing entry point and of the BED progress logging (task plan Steps 11 and 13, 2026-11-30).

Everything runs on GP-fixed (closed-form GPFrozenEngine), so no TabPFN or GPU is needed: the tests check the rows,
the reference-K agreement, the time budget, the projection arithmetic and that ``--bed-log`` modes print what they say.
"""
from __future__ import annotations

import csv
import logging
import os
from typing import Any

import numpy as np
import pytest
import yaml

from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.evaluation.bed_logging import configure_bed_logging
from pfns4neurostim.experiments.bed_sizing import (FANTASY_CRITERIA, PROJECTION_COLUMNS, SIZING_COLUMNS,
                                                   SizingContext, load_sizing, project_costs, run_sizing)
from pfns4neurostim.models.fantasy import GPFrozenEngine, fantasy_eig
from pfns4neurostim.models.registry import build_surrogate

GP_FIXED = {"lengthscale": 0.3, "outputscale": 1.0, "noise": 0.05}


def _task(task_id: str = "toy/t0", n_a: int = 7) -> ReconTask:
    """A smooth 2-D surface on an n_a x 4 grid, one noisy trial per site (deterministic)."""
    a, b = np.meshgrid(np.linspace(0.0, 1.2, n_a), np.array([0.1, 0.2, 0.4, 0.8]), indexing="ij")
    X = np.column_stack([a.ravel(), b.ravel()])                          # [S, 2]
    f = np.tanh(3.0 * X[:, 0] * X[:, 1] / 0.4)                           # [S]
    rng = np.random.default_rng(0)
    trials = tuple(np.array([f[i] + 0.05 * rng.standard_normal()]) for i in range(X.shape[0]))
    return ReconTask(task_id=task_id, dataset="toy", axes=("current", "pulse_width"), X_sites=X, trials=trials,
                     meta={"subject": "s0", "channel": "c0", "cohort": "toy-v1"})


def _ctx(budget: int = 10, n_init: int = 2, n_reps: int = 3) -> SizingContext:
    return SizingContext(build_model=lambda: build_surrogate("gp_naive", **GP_FIXED), online_y="none", requery=False,
                         held_out_fraction=0.0, seed=7, budget=budget, n_init=n_init, n_reps=n_reps,
                         protected=lambda task: ())


def _sizing(**over: Any) -> dict[str, Any]:
    base = {"model": "gp_naive", "criteria": ["eig", "imse", "epig"], "n_tasks": 1, "context_sizes": [3, 6],
            "n_strata": [4, 8], "reference_strata": 8, "max_candidates": 0, "tail_measure": "central",
            "time_budget_s": 600, "output_root": "unused", "tag": "test"}
    return {**base, **over}


def _read(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_load_sizing_accepts_the_shipped_config() -> None:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sizing = load_sizing(os.path.join(root, "configs", "bed_sizing", "tabpfn_v2_5.yaml"))
    assert sizing["reference_strata"] in sizing["n_strata"]


@pytest.mark.parametrize("bad", [{"extra_key": 1}, {"reference_strata": 128}, {"criteria": ["max_variance"]},
                                 {"context_sizes": [1, 5]}])
def test_load_sizing_refuses_bad_blocks(tmp_path: Any, bad: dict[str, Any]) -> None:
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(_sizing(**bad)), encoding="utf-8")
    with pytest.raises(ValueError):
        load_sizing(str(path))


def test_run_sizing_writes_one_row_per_measurement(tmp_path: Any) -> None:
    task = _task()
    paths = run_sizing(_ctx(), _sizing(), [task], [task, _task("toy/t1", n_a=5)], str(tmp_path))
    rows = _read(paths["sizing"])
    assert tuple(rows[0]) == SIZING_COLUMNS
    # per context size: max_variance + 3 criteria x 2 K
    assert len(rows) == 2 * (1 + 3 * 2)
    for t in ("3", "6"):
        sub = [r for r in rows if r["t"] == t]
        assert {int(r["n_candidates"]) for r in sub} == {28 - int(t)}
        for crit in FANTASY_CRITERIA:
            ref = [r for r in sub if r["criterion"] == crit and r["n_strata"] == "8"]
            other = [r for r in sub if r["criterion"] == crit and r["n_strata"] == "4"]
            assert ref and np.isnan(float(ref[0]["spearman_vs_ref"]))        # the reference is not compared to itself
            assert -1.0 <= float(other[0]["spearman_vs_ref"]) <= 1.0
            assert other[0]["top1_matches_ref"] in ("0.0", "1.0")
    assert all(r["device"] == "cpu" and r["engine"] == "gp_frozen" for r in rows)
    proj = _read(paths["projection"])
    assert tuple(proj[0]) == PROJECTION_COLUMNS
    assert {(r["criterion"], r["n_strata"]) for r in proj} == {(c, k) for c in FANTASY_CRITERIA for k in ("4", "8")}
    assert all(int(r["n_cells"]) == 2 * 3 for r in proj)                     # 2 tasks x 3 reps


def test_time_budget_stops_new_measurements(tmp_path: Any) -> None:
    task = _task()
    paths = run_sizing(_ctx(), _sizing(time_budget_s=0), [task], [task], str(tmp_path))
    assert _read(paths["sizing"]) == []


def test_projection_arithmetic() -> None:
    rows = [{"criterion": "eig", "n_strata": 8, "t": 2, "s_per_candidate": 1.0},
            {"criterion": "eig", "n_strata": 8, "t": 4, "s_per_candidate": 3.0},
            {"criterion": "max_variance", "n_strata": "", "t": 2, "s_per_candidate": 9.0}]
    ctx = _ctx(budget=5, n_init=2, n_reps=2)              # steps at t = 2, 3, 4
    proj = project_costs(rows, [10], ctx, max_candidates=0)
    # rates 1, 2, 3 s per candidate x candidates 8, 7, 6 = 8 + 14 + 18 = 40 s per cell
    assert len(proj) == 1 and proj[0]["cell_s_median"] == pytest.approx(40.0)
    assert proj[0]["total_gpu_h"] == pytest.approx(2 * 40.0 / 3600.0)
    capped = project_costs(rows, [10], ctx, max_candidates=5)
    assert capped[0]["cell_s_median"] == pytest.approx(1 * 5 + 2 * 5 + 3 * 5)


def _gp_engine() -> tuple[GPFrozenEngine, np.ndarray]:
    task = _task()
    X = (task.X_sites - task.X_sites.min(0)) / np.ptp(task.X_sites, axis=0)  # [S, 2]
    y = np.array([t[0] for t in task.trials])                                # [S]
    gp = build_surrogate("gp_naive", **GP_FIXED)
    gp.fit(X[:5], y[:5])
    engine = gp.fantasy_engine()
    engine.fit(X[:5], y[:5])
    return engine, X[5:9]


@pytest.mark.parametrize("mode, expect_lines", [("off", 0), ("step", 0), ("candidate", 4)])
def test_bed_log_modes(capsys: Any, mode: str, expect_lines: int) -> None:
    engine, cand = _gp_engine()
    try:
        configure_bed_logging(mode)
        fantasy_eig(engine, cand, 4, "central")
        out = capsys.readouterr().out
        assert sum("eig candidate" in line for line in out.splitlines()) == expect_lines
        if mode == "candidate":
            assert "K = 4" in out and "gp_frozen" in out and "cpu" in out
    finally:
        configure_bed_logging("off")
    assert logging.getLogger("pfns4neurostim.bed").level == logging.WARNING
