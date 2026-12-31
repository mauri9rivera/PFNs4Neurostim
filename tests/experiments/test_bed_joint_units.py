"""Joint units of the BED reconstruction run (hbMEP hierarchical Bayesian row; finetuning plan Step 13, 2026-12-13).

Covers the unit grid, the shard split, the cache identity (stable, member-keyed, shared by the plain and finetuning
runs, and leaving every existing cell's identity untouched), and a cache round trip of real units with a stand-in
engine, down to the ELPD rows.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.evaluation import reconstruction as rc
from pfns4neurostim.evaluation.cache import CellStore, cell_key, load_cell
from pfns4neurostim.experiments import bed_reconstruction as br
from pfns4neurostim.experiments.bed_reconstruction_figures import joint_elpd_rows
from pfns4neurostim.models import registry


REPO = Path(__file__).resolve().parents[2]
HB = "hbmep_bayes_rectified_logistic"


class FakeJoint:
    """A joint engine stand-in (no NUTS): curve k predicts the mean / SD of its own observed y, Gaussian density."""

    raw_y = True

    def __init__(self, **kwargs: Any) -> None:
        self.y: list[np.ndarray] = []

    def fit(self, X_list: Sequence[np.ndarray], y_list: Sequence[np.ndarray], seed: int) -> None:
        self.y = [np.asarray(y, dtype=float).copy() for y in y_list]

    def predict(self, k: int, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = np.asarray(X).shape[0]
        return np.full(n, self.y[k].mean()), np.full(n, self.y[k].std() + 0.1)

    def log_density(self, k: int, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        mean, std = self.predict(k, X)
        return stats.norm.logpdf(np.asarray(y, dtype=float), mean, std)

    def fit_diagnostics(self) -> dict[str, float]:
        return {"hb_max_rhat": 1.0, "hb_converged": 1.0}


def _cfg(name: str, *overrides: str) -> br.BedReconstructionConfig:
    return br.load_bed_reconstruction_config(str(REPO / "configs" / "experiment" / name), list(overrides))


@pytest.mark.parametrize("cond", ["monopolar", "bipolar"])
def test_hbmep_configs_carry_the_joint_row_as_units_not_cells(cond: str) -> None:
    cfg = _cfg(f"bed_reconstruction_hbmep_{cond}.yaml")
    assert br.joint_reconstructors(cfg.raw) == [HB]
    assert all(HB not in recons for _, recons in br.enumerate_cells(cfg))   # no per-task cell
    units = br.enumerate_joint_units(cfg)
    assert br.joint_snapshot_steps(cfg) == [5, 10, 15, 20]                     # the ELPD snapshots of every row
    assert br.joint_min_queries(cfg.raw, HB) == 10                             # user, 2026-12-13: t = 5 not fitted
    assert len(units) == 5 * 3 and {u.design["name"] for u in units} == {"random"}   # reps x snapshots >= 10
    assert sorted({u.t for u in units}) == [10, 15, 20]
    other = _cfg(f"bed_reconstruction_hbmep_{cond}.yaml", "reconstructors=[tabpfn_v2_5, observed_mean]")
    assert br.enumerate_joint_units(other) == []


def test_shards_split_the_units_disjointly() -> None:
    units = br.enumerate_joint_units(_cfg("bed_reconstruction_hbmep_monopolar.yaml"))
    lanes = [br.shard_joint_units(units, (i, 3)) for i in range(3)]
    flat = [u for lane in lanes for u in lane]
    assert sorted(map(repr, flat)) == sorted(map(repr, units)) and len(flat) == len(units)


def test_a_joint_row_cannot_drive_a_design_and_needs_the_elpd_block() -> None:
    with pytest.raises(ValueError, match="ELPD"):
        _cfg("bed_reconstruction_hbmep_monopolar.yaml", "figures.elpd=null")
    raw_designs = copy.deepcopy(_cfg("bed_reconstruction_hbmep_monopolar.yaml").raw["designs"])
    raw_designs[1]["models"] = [HB]
    with pytest.raises(ValueError, match="drive a design"):
        _cfg("bed_reconstruction_hbmep_monopolar.yaml", f"designs={json.dumps(raw_designs)}")


def _toy_tasks(n_tasks: int = 3, n_sites: int = 25) -> list[ReconTask]:
    out = []
    for k in range(n_tasks):
        x = np.linspace(10.0, 250.0, n_sites)                              # [S] uA
        y = 0.05 + (1.0 + k) / (1.0 + np.exp(-(x - 120.0) / 15.0)) + 0.01 * np.cos(x)
        out.append(ReconTask(task_id=f"hbmep_rat/toy/c{k}/amap0{k}/LADM", dataset="hbmep_rat", axes=("amplitude",),
                             X_sites=x[:, None], trials=tuple(np.array([v]) for v in y),
                             meta={"subject": f"amap0{k}", "cohort": "toy"}))
    return out


def _identities(cfg: br.BedReconstructionConfig, tasks: list[ReconTask]) -> list[dict[str, Any]]:
    unit = br.enumerate_joint_units(cfg)[0]
    cell = br.DesignCell(unit.design, None, unit.rep)
    keys = [(t.task_id, cell_key(br._design_identity(cfg, t, rc.split_task(t, 0.0, cfg.seed), cell))) for t in tasks]
    return [br._joint_identity(cfg, unit, keys), br._joint_identity(cfg, unit, list(reversed(keys)))]


def test_joint_identity_is_stable_member_keyed_and_shared_with_the_finetuning_run() -> None:
    tasks = _toy_tasks()
    plain = _cfg("bed_reconstruction_hbmep_monopolar.yaml")
    tuned = br.load_bed_reconstruction_config(
        str(REPO / "configs" / "experiment" / "finetuning" / "bed_reconstruction_hbmep_monopolar.yaml"))
    a, a_rev = _identities(plain, tasks)
    assert cell_key(a) == cell_key(a_rev) == cell_key(_identities(plain, tasks)[0])   # order-free, reproducible
    assert cell_key(_identities(tuned, tasks)[0]) == cell_key(a)          # output_root and extra rows never enter
    phase = _cfg("bed_reconstruction_hbmep_monopolar.yaml", f"reconstructors=[{HB}]", "run_designs=[random]",
                 "figures.curves_exclude=[]")
    assert cell_key(_identities(phase, tasks)[0]) == cell_key(a)          # the compute phase feeds the assembly
    assert cell_key(_identities(plain, tasks[:2])[0]) != cell_key(a)      # the pooled set is part of the identity
    seeded = _cfg("bed_reconstruction_hbmep_monopolar.yaml", "seed=7")
    assert cell_key(_identities(seeded, tasks)[0]) != cell_key(a)
    tweaked = _cfg("bed_reconstruction_hbmep_monopolar.yaml", f"model_params={{{HB}: {{num_warmup: 10}}}}")
    assert cell_key(_identities(tweaked, tasks)[0]) != cell_key(a)        # NUTS settings enter through the params


def test_adding_the_joint_row_leaves_every_existing_cell_identity_unchanged() -> None:
    with_hb = _cfg("bed_reconstruction_hbmep_monopolar.yaml")
    without = _cfg("bed_reconstruction_hbmep_monopolar.yaml", "reconstructors=[tabpfn_v2_5, gp_mll, observed_mean, "
                   "hbmep_rectified_logistic, hbmep_logistic5]")
    tasks = _toy_tasks(2)
    a = br._cell_requests(with_hb, tasks, br.enumerate_cells(with_hb))
    b = br._cell_requests(without, tasks, br.enumerate_cells(without))
    assert [cell_key(i) for _, _, i in a] == [cell_key(i) for _, _, i in b]


def test_joint_units_round_trip_through_the_cache_and_into_the_elpd_table(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def factory(device: str = "cpu", **kwargs: Any) -> FakeJoint:
        calls.append(1)
        return FakeJoint(**kwargs)

    spec = dataclasses.replace(registry.MODEL_REGISTRY[HB], factory=factory)
    monkeypatch.setitem(registry.MODEL_REGISTRY, HB, spec)
    cfg = _cfg("bed_reconstruction_hbmep_monopolar.yaml", "n_reps=1", "run_designs=[random]",
               f"model_params={{{HB}: {{min_queries: 1}}}}")              # every snapshot, to test the round trip
    tasks = _toy_tasks()
    store = CellStore(str(tmp_path / "cells"))
    served = br.run_joint_units(cfg, store, tasks, None)
    assert len(served) == 4 and len(calls) == 4 and not store.failures
    assert all(len(p["rows"]) == len(tasks) for _, p, _ in served)
    lane = br.run_joint_units(cfg, CellStore(str(tmp_path / "cells")), tasks, (1, 4))   # one lane: one unit, a hit
    assert [u.t for u, _, _ in lane] == [10] and len(calls) == 4
    again = CellStore(str(tmp_path / "cells"), only_cached=True)
    assert len(br.run_joint_units(cfg, again, tasks, None)) == 4 and again.hits == 4 and len(calls) == 4
    frames = br.joint_tables(cfg, tasks, served)
    assert len(frames["joint_steps"]) == 4 * len(tasks) and len(frames["joint_fits"]) == 4
    assert (frames["joint_steps"]["reconstructor"] == HB).all()
    assert (frames["joint_steps"]["design_label"] == "random").all()
    # ELPD rows from the stored densities: one per (task, rep, snapshot), floored on the range-normalised scale.
    run_dir = tmp_path / "run"
    os.makedirs(run_dir / "tables")
    for name, frame in frames.items():
        frame.to_csv(run_dir / "tables" / f"{name}.csv", index=False)
    seq_rows = []
    cell = br.DesignCell(served[0][0].design, None, 0)
    for task in tasks:
        split = rc.split_task(task, 0.0, cfg.seed)
        d_id = br._design_identity(cfg, task, split, cell)
        hit = load_cell(str(tmp_path / "cells"), task.dataset, br._DESIGN_EXPERIMENT, cell_key(d_id), d_id)
        assert hit is not None                                            # computed by the joint unit
        seq = rc.QuerySequence.from_dict(hit[1]["sequence"])
        seq_rows += [{"task_id": task.task_id, "rep": 0, "design_label": "random", "query": q,
                      "site": seq.site_indices[q], "trial": seq.trial_indices[q], "value": seq.values[q],
                      "is_init": q < seq.n_init} for q in range(len(seq))]
    sequences = pd.DataFrame(seq_rows)
    elpd = joint_elpd_rows(str(run_dir), sequences, [0.25, 0.5, 0.75, 1.0], -20.0, "rule")
    assert len(elpd) == len(tasks) * 4 and set(elpd["t"]) == {5, 10, 15, 20} and (elpd["group"] == "same").all()
    above = joint_elpd_rows(str(run_dir), sequences, [0.25, 0.5, 0.75, 1.0], -20.0, "rule", {HB: 10})
    assert set(above["t"]) == {10, 15, 20} and len(above) == len(tasks) * 3     # below the minimum: not a row
    lpd = frames["joint_lpd"]
    one = lpd[(lpd["task_id"] == tasks[0].task_id) & (lpd["n_queries"] == 10)]["lpd_raw"].to_numpy()
    floor_raw = -20.0 - np.log(np.ptp(tasks[0].targets()))
    row = elpd[(elpd["task_id"] == tasks[0].task_id) & (elpd["t"] == 10)].iloc[0]
    assert row["lpd_mean"] == pytest.approx(np.maximum(one, floor_raw).mean()) and row["n_trials"] == 25 - 10
    assert row["model_version"] == registry.model_version(HB)
    # A partial assembly (one snapshot's unit not cached) drops that snapshot's rows instead of failing.
    steps = frames["joint_steps"]
    steps[steps["n_queries"] != 15].to_csv(run_dir / "tables" / "joint_steps.csv", index=False)
    partial = joint_elpd_rows(str(run_dir), sequences, [0.25, 0.5, 0.75, 1.0], -20.0, "rule")
    assert len(partial) == len(tasks) * 3 and 15 not in set(partial["t"])
