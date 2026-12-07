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
