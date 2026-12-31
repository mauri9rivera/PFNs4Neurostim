"""E2 queries-to-threshold (analysis/bed_threshold.py; user, 2026-12-04): first vs sustained crossing, censoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.analysis import bed_threshold as bt


def _steps(curves: dict[tuple[str, str], list[float]], n0: int = 2) -> pd.DataFrame:
    rows = []
    for (task, recon), vals in curves.items():
        for i, v in enumerate(vals):
            rows.append({"task_id": task, "rep": 0, "design_label": "random", "reconstructor": recon,
                         "n_queries": n0 + i, "r2_all": v})
    return pd.DataFrame(rows)


def test_first_sustained_and_censored() -> None:
    steps = _steps({("a", "m"): [0.1, 0.95, 0.8, 0.92, 0.93],   # crosses at 3, dips, stays from 5
                    ("b", "m"): [0.91, 0.92, 0.95, 0.99, 0.99],  # above from the start
                    ("c", "m"): [0.1, 0.2, 0.3, 0.4, 0.5]})      # never
    q = bt.queries_to_threshold(steps, "r2_all", 0.9).set_index("task_id")
    assert q.loc["a", "first"] == 3 and q.loc["a", "sustained"] == 5
    assert q.loc["b", "first"] == 2 and q.loc["b", "sustained"] == 2
    assert np.isnan(q.loc["c", "first"]) and q.loc["c", "first_censored"] and q.loc["c", "sustained_censored"]
    assert (q["n_last"] == 6).all()


def test_last_step_below_means_sustained_is_censored() -> None:
    q = bt.queries_to_threshold(_steps({("a", "m"): [0.95, 0.95, 0.5]}), "r2_all", 0.9).iloc[0]
    assert q["first"] == 2 and q["sustained_censored"]


def test_reach_share_keeps_censored_in_the_denominator() -> None:
    steps = _steps({("a", "m"): [0.1, 0.95], ("b", "m"): [0.1, 0.1]})
    share = bt.reach_share(bt.queries_to_threshold(steps, "r2_all", 0.9), [2, 3])
    first = share[share["crossing"] == "first"].set_index("n_queries")["share"]
    assert first[2] == 0.0 and first[3] == 0.5


def test_tau_sweep_censored_median_and_monotone_in_tau() -> None:
    steps = _steps({(t, "m"): list(np.linspace(0.0, 1.0, 11) * k) for t, k in (("a", 1.0), ("b", 0.95), ("c", 0.5))})
    systems = pd.DataFrame([{"reconstructor": "m", "design_label": "random", "design": "random", "role": "best"}])
    sw = bt.tau_sweep(steps, systems, "r2_all", [0.3, 0.6, 0.96])
    first = sw[sw["crossing"] == "first"].set_index("tau")
    assert first["median"].dropna().is_monotonic_increasing
    assert first.loc[0.96, "median_censored"] and first.loc[0.96, "censored_share"] == pytest.approx(2 / 3)
    assert not first.loc[0.3, "median_censored"]


def test_nan_readout_fails_fast() -> None:
    with pytest.raises(ValueError, match="NaN"):
        bt.queries_to_threshold(_steps({("a", "m"): [0.1, float("nan")]}), "r2_all", 0.9)


def test_system_cells_best_then_references() -> None:
    cells = pd.DataFrame({"design_label": ["random", "eig:m"]})
    best = pd.DataFrame([{"reconstructor": "m", "design_label": "eig:m", "design": "eig"}])
    s = bt.system_cells(cells, best, ["random"])
    assert list(s["role"]) == ["best", "reference"] and list(s["design_label"]) == ["eig:m", "random"]
    with pytest.raises(ValueError):
        bt.system_cells(cells, best, ["halton"])


# ---------------------------------------------------------------------------
# Relative threshold (user, 2026-12-16): threshold of task i = tau * ceiling_i
# ---------------------------------------------------------------------------
def test_relative_threshold_is_per_task_and_recorded() -> None:
    steps = _steps({("hi", "m"): [0.2, 0.5, 0.8, 0.95], ("lo", "m"): [0.2, 0.5, 0.8, 0.95]})
    q_abs = bt.queries_to_threshold(steps, "r2_all", 0.9).set_index("task_id")
    assert q_abs["first"].to_dict() == {"hi": 5, "lo": 5} and (q_abs["threshold"] == 0.9).all()
    q = bt.queries_to_threshold(steps, "r2_all", 0.9, {"hi": 1.0, "lo": 0.5}).set_index("task_id")
    assert q["threshold"].to_dict() == pytest.approx({"hi": 0.9, "lo": 0.45})   # lo: 0.5 >= 0.45 from the 2nd step
    assert q["first"].to_dict() == {"hi": 5, "lo": 3} and q["tau"].tolist() == [0.9, 0.9]
    assert not q["first_censored"].any()
    tight = bt.queries_to_threshold(steps, "r2_all", 0.9, {"hi": 2.0, "lo": 0.5}).set_index("task_id")
    assert np.isnan(tight.loc["hi", "first"]) and tight.loc["hi", "first_censored"]   # 1.8 is never reached


def test_relative_threshold_without_a_task_ceiling_fails_fast() -> None:
    steps = _steps({("a", "m"): [0.2, 0.9], ("b", "m"): [0.2, 0.9]})
    with pytest.raises(KeyError, match="'b'"):
        bt.queries_to_threshold(steps, "r2_all", 0.9, {"a": 1.0})


def test_task_ceilings_reads_one_value_per_task_and_refuses_undefined_ones() -> None:
    cells = pd.DataFrame({"task_id": ["a", "a", "b"], "split_half_r2": [0.9, 0.9, 0.5]})
    assert bt.task_ceilings(cells, "split_half_r2") == {"a": 0.9, "b": 0.5}
    for bad in (float("nan"), 0.0, -0.1):
        with pytest.raises(ValueError, match="undefined or <= 0"):
            bt.task_ceilings(cells.assign(split_half_r2=[0.9, 0.9, bad]), "split_half_r2")
    with pytest.raises(ValueError, match="not constant"):
        bt.task_ceilings(cells.assign(split_half_r2=[0.9, 0.8, 0.5]), "split_half_r2")
    with pytest.raises(KeyError):
        bt.task_ceilings(cells, "nope")


def test_tau_sweep_is_relative_to_the_ceiling() -> None:
    steps = _steps({("a", "m"): [0.1, 0.4, 0.7, 0.8], ("b", "m"): [0.1, 0.2, 0.3, 0.4]})
    systems = pd.DataFrame([{"reconstructor": "m", "design_label": "random", "design": "random", "role": "best"}])
    scale = {"a": 0.8, "b": 0.4}
    sw = bt.tau_sweep(steps, systems, "r2_all", [0.5, 1.0], scale)
    assert sw["relative"].all() and not bt.tau_sweep(steps, systems, "r2_all", [0.5]).loc[0, "relative"]
    first = sw[sw["crossing"] == "first"].set_index("tau")
    assert first.loc[0.5, "median"] == 3.0 and first.loc[1.0, "median"] == 5.0   # thresholds 0.4 / 0.2 and 0.8 / 0.4
    assert first.loc[1.0, "censored_share"] == 0.0
