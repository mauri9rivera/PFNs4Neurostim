"""NINDS TMS reconstruction tasks (Hyp D, Step 10): one task per subject x target muscle, sites = intensity levels.

Synthetic BedTrials tables check the task count per condition, unique ascending sites, trials grouped by level and
ordered by delivery, the sham rule, per-task grids (a 17-level NT4-like grid next to a 20-level one), single-pulse
levels and the fail-fast rules. A last test checks the counts on the real screening tables when they are present.
"""
from __future__ import annotations

import os
from collections import Counter
from typing import Any, Sequence

import numpy as np
import pytest

from pfns4neurostim.data.bed_tasks_ninds import build_from_config, build_ninds_tasks, ninds_task_id
from pfns4neurostim.data.external.schema import AxisSpec, BedTrials, from_arrays, load_trials

GRID_20 = [float(v) for v in range(5, 101, 5)]
GRID_17 = [float(v) for v in range(20, 101, 5)]
AXES = (AxisSpec("intensity", "% MSO", "Intensity (% MSO)", tuple([0.0, *GRID_20])),)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _rows(subject: str, condition: str, grid: list[float], reps: int, rng: np.random.Generator,
          extra: Sequence[tuple[float, int]] = ()) -> list[dict[str, Any]]:
    """Pulses of one person in a random delivery order; ``extra`` = (level, pulses) added on top."""
    levels = [v for v in grid for _ in range(reps)] + [v for v, n in extra for _ in range(n)]
    perm = rng.permutation(len(levels))
    rows: list[dict[str, Any]] = []
    seen: Counter = Counter()
    for order, i in enumerate(perm):
        lv = levels[i]
        rows.append({"subject": subject, "condition": condition, "channel": "ADM", "intensity": lv,
                     "trial": seen[lv], "order": float(order), "time_s": np.nan,
                     "response": 1000.0 * lv + order})          # response encodes the level and the delivery order
        seen[lv] += 1
    return rows


def _table() -> BedTrials:
    rng = np.random.default_rng(0)
    rows = (_rows("ADM_a", "IOC", GRID_20, 3, rng) + _rows("ADM_b", "IOC", GRID_20, 3, rng, [(0.0, 2)])
            + _rows("ADM_c", "IOC", GRID_20[1:], 3, rng, [(5.0, 1)])
            + _rows("ADM_NT4_HV_01", "NT4", GRID_17, 6, rng))
    return from_arrays("ninds_tms", "test", AXES, "MEP peak-to-peak", "mV", rows)


def _by_subject(**kwargs: Any) -> dict[str, Any]:
    return {t.meta["subject"]: t for t in build_ninds_tasks(_table(), **kwargs)}


def test_task_count_per_condition_and_grids() -> None:
    tasks = build_ninds_tasks(_table(), drop_sham=True)
    assert Counter(t.meta["condition"] for t in tasks) == {"IOC": 3, "NT4": 1}
    by_subject = {t.meta["subject"]: t for t in tasks}
    assert by_subject["ADM_NT4_HV_01"].n_sites == 17 and by_subject["ADM_a"].n_sites == 20
    assert [t.task_id for t in tasks] == sorted(t.task_id for t in tasks)
    for t in tasks:
        x = t.X_sites[:, 0]
        assert t.X_sites.shape == (t.n_sites, 1) and t.axes == ("intensity",) and t.dataset == "ninds_tms"
        assert np.all(np.diff(x) > 0)                     # unique, ascending


def test_trials_grouped_by_level_and_in_delivery_order() -> None:
    for t in build_ninds_tasks(_table(), drop_sham=False):
        for level, vals in zip(t.X_sites[:, 0], t.trials):
            assert np.all(np.floor(vals / 1000.0) == level)        # every pulse of the site is at that level
            assert np.all(np.diff(vals) > 0)                       # delivery order (the order is the remainder)
        assert t.n_trials().sum() == int(t.meta["n_pulses"])


def test_sham_rule() -> None:
    kept, dropped = _by_subject(drop_sham=False)["ADM_b"], _by_subject(drop_sham=True)["ADM_b"]
    assert kept.n_sites == 21 and kept.X_sites[0, 0] == 0.0 and len(kept.trials[0]) == 2
    assert dropped.n_sites == 20 and 0.0 not in dropped.X_sites[:, 0]
    assert dropped.meta["sham"] == "dropped" and kept.meta["sham"] == "kept"


def test_single_pulse_level_kept_or_dropped_by_declared_minimum() -> None:
    one = _by_subject(drop_sham=True)["ADM_c"]
    assert one.n_trials()[0] == 1 and one.X_sites[0, 0] == 5.0
    two = _by_subject(drop_sham=True, min_pulses_per_level=2)["ADM_c"]
    assert two.X_sites[0, 0] == 10.0 and two.meta["dropped_levels"] == "5" and one.meta["dropped_levels"] == "none"


def test_targets_are_raw_means() -> None:
    t = build_ninds_tasks(_table(), drop_sham=True)[0]
    np.testing.assert_allclose(t.targets(), [np.mean(v) for v in t.trials])


def test_fail_fast() -> None:
    bt = _table()
    df = bt.trials.copy()
    df.loc[0, "order"] = np.nan
    with pytest.raises(ValueError, match="delivery order"):
        build_ninds_tasks(BedTrials(bt.source_id, bt.cohort, bt.axes, bt.response_name, bt.response_unit, df),
                          drop_sham=True)
    with pytest.raises(ValueError, match="not in the table"):
        build_ninds_tasks(bt, drop_sham=True, channels=["APB"])
    with pytest.raises(ValueError, match="drop_sham"):
        build_from_config({"data_root": "./data", "loader": {"name": "ninds_tms", "args": {}}, "tasks": {}})


def test_task_id_is_path_safe() -> None:
    assert ninds_task_id("IOC", "ADM_180712 0950/IOC000", "ADM") == "ninds_tms/IOC/ADM_180712-0950-IOC000/ADM"


@pytest.mark.parametrize("run,expected", [("apb", {"NT05": 6, "NT05A": 4, "NT05B": 9}),
                                          ("adm", {"IOC": 41, "NT4": 7})])
def test_real_screening_tables(run: str, expected: dict[str, int]) -> None:
    path = os.path.join(REPO, "output", "bed", "bed-screening", "ninds_tms", run, "baseline", "tables", "trials")
    if not os.path.isdir(path):
        pytest.skip(f"screening table {path} not present")
    tasks = build_ninds_tasks(load_trials(path), drop_sham=True)
    assert Counter(t.meta["condition"] for t in tasks) == expected
