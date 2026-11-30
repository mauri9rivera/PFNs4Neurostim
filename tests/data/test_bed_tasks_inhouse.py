"""In-house reconstruction tasks with split-half ground truth (Hyp D, 2026-11-30).

Synthetic tables check one task per channel, sites sorted by the three axes, the half split (disjoint, covering every
repetition, ceil / floor sizes, delivery order kept, reproducible and keyed by task), the ground truth = half-B mean,
re-query serving only half-A repetitions, the cohort carrying the split rule, and the fail-fast rules. ``select_tasks``
gets its ``task_id`` key checked here too. A last test builds the real file when it is present.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest

from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.data.bed_tasks_inhouse import AXES, build_inhouse_from_screening, build_inhouse_tasks, \
    split_half_indices
from pfns4neurostim.data.external.schema import AxisSpec, from_arrays
from pfns4neurostim.evaluation.reconstruction import TrialServer
from pfns4neurostim.experiments.bed_reconstruction import select_tasks

PW, FREQ, DUR = (50.0, 100.0), (25.0, 50.0), (20.0, 40.0)
SPECS = (AxisSpec("pulse_width", "us", "Pulse width (us)", PW), AxisSpec("frequency", "Hz", "Frequency (Hz)", FREQ),
         AxisSpec("train_duration", "ms", "Train duration (ms)", DUR))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _table(reps: dict[tuple[float, float, float], int] | None = None, channels: tuple[str, ...] = ("ECR", "FCU"),
           default_reps: int = 6) -> Any:
    """2 x 2 x 2 grid; response = 1000 * site index + 10 * channel index + repetition (decodable)."""
    rows: list[dict[str, Any]] = []
    sites = [(p, f, d) for p in PW for f in FREQ for d in DUR]
    for ci, ch in enumerate(channels):
        for si, site in enumerate(sites):
            n = (reps or {}).get(site, default_reps)
            for r in range(n):
                rows.append({"subject": "rCer1.5", "condition": "electrode 24", "channel": ch,
                             "pulse_width": site[0], "frequency": site[1], "train_duration": site[2],
                             "trial": r, "order": float(r), "time_s": np.nan,
                             "response": 1000.0 * si + 10.0 * ci + r})
    return from_arrays("inhouse_7x7x7x10", "test-cohort", SPECS, "Peak EMG", "file units", rows)


def test_split_half_indices_disjoint_cover_sizes() -> None:
    rng = np.random.default_rng(0)
    for n in (2, 3, 6, 7, 10):
        a, b = split_half_indices(n, rng)
        assert a.size == (n + 1) // 2 and b.size == n // 2
        assert set(a).isdisjoint(b) and set(a) | set(b) == set(range(n))
        assert np.all(np.diff(a) > 0) and np.all(np.diff(b) > 0)
    with pytest.raises(ValueError, match="cannot split"):
        split_half_indices(1, rng)


def test_one_task_per_channel_sorted_sites() -> None:
    tasks = build_inhouse_tasks(_table(), split_seed=42)
    assert [t.meta["channel"] for t in tasks] == ["ECR", "FCU"]
    for t in tasks:
        assert t.axes == AXES and t.X_sites.shape == (8, 3)
        assert [tuple(r) for r in t.X_sites] == sorted(tuple(r) for r in t.X_sites)
        assert t.meta["n_sites"] == "8" and t.meta["split_seed"] == "42"


def test_truth_is_half_b_mean_and_trials_are_half_a() -> None:
    task = build_inhouse_tasks(_table(), split_seed=42)[0]
    for i in range(task.n_sites):
        a = np.asarray(task.trials[i])
        si = int(a[0] // 1000)
        reps_a = (a - 1000.0 * si).astype(int)                                  # channel 0: repetition indices
        assert np.all(np.diff(reps_a) > 0)                                      # delivery order kept
        reps_b = sorted(set(range(6)) - set(reps_a))
        assert reps_a.size == 3 and len(reps_b) == 3
        assert task.targets()[i] == pytest.approx(1000.0 * si + np.mean(reps_b))


def test_split_reproducible_and_keyed() -> None:
    t1 = build_inhouse_tasks(_table(), split_seed=42)
    t2 = build_inhouse_tasks(_table(), split_seed=42)
    t3 = build_inhouse_tasks(_table(), split_seed=7)
    for x, y in zip(t1, t2):
        assert all(np.array_equal(a, b) for a, b in zip(x.trials, y.trials))
    assert any(not np.array_equal(a, b) for a, b in zip(t1[0].trials, t3[0].trials))
    assert t1[0].meta["cohort"] != t3[0].meta["cohort"] and "split-half(seed=42)" in t1[0].meta["cohort"]


def test_requery_serves_only_half_a() -> None:
    task = build_inhouse_tasks(_table(), split_seed=42)[0]
    server = TrialServer(task, requery=True)
    served = []
    while server.available(0):
        served.append(server.draw(0)[0])
    assert served == list(task.trials[0])                                       # half A only, in delivery order
    assert len(served) == 3 and not server.available(0)
    assert task.targets()[0] != pytest.approx(float(np.mean(served)))           # truth comes from the other half


def test_odd_and_minimum_repetitions() -> None:
    site = (PW[0], FREQ[0], DUR[0])
    task = build_inhouse_tasks(_table(reps={site: 7}), split_seed=1)[0]
    assert len(task.trials[0]) == 4
    with pytest.raises(ValueError, match="cannot split"):
        build_inhouse_tasks(_table(reps={site: 1}), split_seed=1)


def test_fail_fast_rules() -> None:
    with pytest.raises(ValueError, match="not in the table"):
        build_inhouse_tasks(_table(), split_seed=1, channels=["biceps"])
    sites, trials = np.array([[0.0], [1.0]]), (np.array([1.0]), np.array([2.0]))
    with pytest.raises(ValueError, match="truth must be"):
        ReconTask(task_id="x", dataset="d", axes=("a",), X_sites=sites, trials=trials, truth=np.array([1.0]))
    with pytest.raises(ValueError, match="non-finite ground truth"):
        ReconTask(task_id="x", dataset="d", axes=("a",), X_sites=sites, trials=trials, truth=np.array([1.0, np.nan]))


def test_targets_default_is_trial_mean() -> None:
    task = ReconTask(task_id="x", dataset="d", axes=("a",), X_sites=np.array([[0.0], [1.0]]),
                     trials=(np.array([1.0, 3.0]), np.array([2.0])))
    assert np.allclose(task.targets(), [2.0, 2.0])


def test_select_tasks_by_task_id() -> None:
    tasks = build_inhouse_tasks(_table(), split_seed=42)
    keep = [tasks[1].task_id]
    assert [t.task_id for t in select_tasks(tasks, {"task_id": keep}, None)] == keep
    with pytest.raises(ValueError, match="not built"):
        select_tasks(tasks, {"task_id": ["inhouse_7x7x7x10/none"]}, None)


@pytest.mark.skipif(not os.path.isfile(os.path.join(REPO, "data", "5d_waveform", "rCer1.5", "7x7x7x10_raw",
                                                    "5D_7x7x7_OutliersRemoved.mat")),
                    reason="in-house file not present")
def test_real_file_builds_four_tasks() -> None:
    tasks = build_inhouse_from_screening(os.path.join(REPO, "data"),
                                         os.path.join(REPO, "configs", "experiment",
                                                      "bed_screening_inhouse_7x7x7x10.yaml"), split_seed=42)
    assert len(tasks) == 4
    for t in tasks:
        assert t.n_sites == 343 and t.n_trials().min() >= 3
        assert 0.0 < float(t.meta["split_half_r2"]) < 1.0
