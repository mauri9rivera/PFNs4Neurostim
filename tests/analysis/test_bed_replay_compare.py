"""Paired median difference of two reconstructors (``analysis/bed_replay_compare.py``), against hand-computed values."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.analysis.bed_replay_compare import paired_median_difference

# Per task and repetition, the readout of model "a" and model "b" at two query counts (design "random").
A = {"t1": [(1.0, 3.0), (2.0, 4.0)], "t2": [(2.0, 2.0), (2.0, 2.0)], "t3": [(5.0, 5.0), (7.0, 9.0)],
     "t4": [(0.0, 1.0), (0.0, 1.0)], "t5": [(3.0, 3.0), (3.0, 3.0)]}
B = {"t1": [(0.0, 1.0), (0.0, 1.0)], "t2": [(1.0, 1.0), (1.0, 1.0)], "t3": [(2.0, 2.0), (2.0, 2.0)],
     "t4": [(1.0, 1.0), (1.0, 1.0)], "t5": [(3.0, 3.0), (3.0, 3.0)]}


def _steps() -> pd.DataFrame:
    rows = []
    for model, table in (("a", A), ("b", B)):
        for task, reps in table.items():
            for rep, values in enumerate(reps):
                for n, v in zip((5, 8), values):
                    rows.append({"task_id": task, "rep": rep, "design": "random", "reconstructor": model,
                                 "n_queries": n, "r2_all": v})
    rows.append({"task_id": "t1", "rep": 0, "design": "eig", "reconstructor": "a", "n_queries": 5, "r2_all": 99.0})
    return pd.DataFrame(rows)


def _diff(**kw: object) -> pd.DataFrame:
    args = {"design": "random", "model": "a", "other": "b", "readout": "r2_all", "query_counts": [5, 8],
            "n_boot": 400, "level": 0.9, "seed": 1, **kw}
    return paired_median_difference(_steps(), **args)  # type: ignore[arg-type]


def test_median_of_the_per_task_paired_differences_matches_hand_computation() -> None:
    out = _diff().set_index("n_queries")
    # At 5 queries the per-task rep means are a = [1.5, 2, 6, 0, 3] and b = [0, 1, 2, 1, 3]; differences
    # [1.5, 1, 4, -1, 0] -> sorted [-1, 0, 1, 1.5, 4], median 1.0.
    assert out.loc[5, "median"] == pytest.approx(1.0)
    # At 8: a = [3.5, 2, 7, 1, 3], b = [1, 1, 2, 1, 3]; differences [2.5, 1, 5, 0, 0] -> median 1.0.
    assert out.loc[8, "median"] == pytest.approx(1.0)
    assert out["n_tasks"].tolist() == [5, 5]


def test_other_designs_do_not_leak_into_the_comparison() -> None:
    out = _diff(query_counts=[5])
    assert out["median"].iloc[0] == pytest.approx(1.0)                  # the 99.0 on design "eig" is ignored


def test_the_bootstrap_interval_is_ordered_within_the_range_of_the_differences_and_reproducible() -> None:
    first, second = _diff(), _diff()
    pd.testing.assert_frame_equal(first, second)
    assert (first["ci_lo"] <= first["median"]).all() and (first["median"] <= first["ci_hi"]).all()
    assert first["ci_lo"].min() >= -1.0 and first["ci_hi"].max() <= 5.0     # bounded by the observed differences
    assert not _diff(seed=2).equals(first)


def test_the_sign_is_model_minus_other() -> None:
    assert _diff(model="b", other="a")["median"].tolist() == pytest.approx([-1.0, -1.0])


def test_failures_are_explicit() -> None:
    with pytest.raises(ValueError, match="no z rows"):
        _diff(other="z")
    with pytest.raises(ValueError, match="not scored for both"):
        _diff(query_counts=[6])
    bad = _steps()
    bad.loc[0, "r2_all"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        paired_median_difference(bad, design="random", model="a", other="b", readout="r2_all", query_counts=[5],
                                 n_boot=10, level=0.9, seed=1)
    one = _steps()
    one = one[one["task_id"] == "t1"]
    with pytest.raises(ValueError, match="fewer than two"):
        paired_median_difference(one, design="random", model="a", other="b", readout="r2_all", query_counts=[5],
                                 n_boot=10, level=0.9, seed=1)
