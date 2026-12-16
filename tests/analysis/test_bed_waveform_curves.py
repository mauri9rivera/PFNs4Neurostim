"""Screening views rebuilt from a reconstructed map (``analysis/bed_waveform_curves.py``; user, 2026-12-02)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.analysis import bed_waveform_curves as wc


def _grid() -> tuple[np.ndarray, np.ndarray]:
    """A 3 x 2 x 2 factorial grid and an additive map on it."""
    a, b, c = np.meshgrid([1.0, 2.0, 3.0], [10.0, 20.0], [0.5, 1.5], indexing="ij")
    X = np.column_stack([a.ravel(), b.ravel(), c.ravel()])               # [12, 3]
    values = X[:, 0] + 0.1 * X[:, 1] + X[:, 2]                           # [12]
    return X, values


def test_marginals_are_site_weighted_means() -> None:
    X, v = _grid()
    m = wc.map_marginals(v, X, ("a", "b", "c"))
    a = m[m["axis"] == "a"].set_index("level")
    # additive map: the marginal along a is a + mean(0.1 b) + mean(c) = a + 1.5 + 1.0
    np.testing.assert_allclose(a["mean"].to_numpy(), [3.5, 4.5, 5.5])
    assert (a["n"] == 4).all()


def test_pair_surfaces_have_the_screening_schema() -> None:
    X, v = _grid()
    p = wc.map_pair_surfaces(v, X, ("a", "b", "c"), "s", "cond", "ch")
    assert tuple(p.columns) == wc.PAIR_COLUMNS
    assert set(zip(p["axis_a"], p["axis_b"])) == {("a", "b"), ("a", "c"), ("b", "c")}
    ab = p[(p["axis_a"] == "a") & (p["axis_b"] == "b")]
    assert len(ab) == 6 and (ab["n"] == 2).all()
    with pytest.raises(ValueError):
        wc.map_pair_surfaces(v, X[:, :1], ("a",), "s", "c", "ch")


def test_marginal_errors_zero_on_truth_and_scaled_by_map_range() -> None:
    X, v = _grid()
    assert all(e == 0.0 for e in wc.marginal_errors(v, v, X, ("a", "b", "c")).values())
    err = wc.marginal_errors(v + 0.3, v, X, ("a", "b", "c"))            # a constant offset moves every marginal
    np.testing.assert_allclose(list(err.values()), 0.3 / np.ptp(v))
    with pytest.raises(ValueError):
        wc.marginal_errors(v, np.ones_like(v), X, ("a", "b", "c"))
    with pytest.raises(ValueError):
        wc.map_marginals(np.r_[v[:-1], np.nan], X, ("a", "b", "c"))


def test_best_designs_own_only_and_direction() -> None:
    rows = []
    for label, model, recon, auc in (("random", None, "a", 0.30), ("eig:a", "a", "a", 0.10), ("max_variance:a", "a", "a", 0.20),
                                     ("eig:a", "a", "b", 0.01),            # cross cell: never picked for b
                                     ("eig_gp:b", "b", "b", 0.25), ("random", None, "b", 0.20),
                                     ("random", None, "obs", 0.05)):
        rows.append({"design_label": label, "design": label.split(":")[0], "design_model": model,
                     "design_kind": "active", "reconstructor": recon, "auc": auc, "acq_type": label.split(":")[0]})
    best = wc.best_designs(pd.DataFrame(rows), "auc", True, exclude=["obs"]).set_index("reconstructor")
    assert best.loc["a", "design_label"] == "eig:a" and best.loc["a", "runner_up"] == "max_variance:a"
    assert best.loc["b", "design_label"] == "random"
    assert "obs" not in best.index
    high = wc.best_designs(pd.DataFrame(rows), "auc", False, exclude=["obs"]).set_index("reconstructor")
    assert high.loc["a", "design_label"] == "random"
    with pytest.raises(KeyError):
        wc.best_designs(pd.DataFrame(rows), "missing", True)


def test_marginal_reach_is_monotone_and_counts_censored() -> None:
    rows = []
    for task, errs in (("t1", [0.2, 0.04, 0.08]), ("t2", [0.2, 0.1, 0.09])):
        for n, e in zip((5, 6, 7), errs):
            rows.append({"task_id": task, "rep": 0, "reconstructor": "m", "axis": "a", "n_queries": n,
                         "rmse_norm": e})
    share = wc.marginal_reach(pd.DataFrame(rows), 0.05).set_index("n_queries")["share"]
    assert share.to_dict() == {5: 0.0, 6: 0.5, 7: 0.5}


def test_best_designs_leaves_out_dropped_and_superseded_criteria() -> None:
    def row(recon: str, acq: str, auc: float) -> dict[str, object]:
        return {"reconstructor": recon, "design_model": recon, "design_kind": "active", "design": acq,
                "design_label": f"{recon}:{acq}", "acq_type": acq, "auc": auc}

    pfn = [row("pfn", "epig", 0.1), row("pfn", "imse_mixture", 0.1), row("pfn", "eig", 0.2), row("pfn", "max_variance", 0.4)]
    cells = pd.DataFrame(pfn + [row("gp", "imse", 0.1), row("gp", "eig", 0.2)])
    best = wc.best_designs(cells, "auc", True).set_index("reconstructor")["acq_type"]
    assert best.to_dict() == {"pfn": "eig", "gp": "eig"}
    cells = pd.concat([cells, pd.DataFrame([row("pfn", "eig_mixture", 0.5)])], ignore_index=True)
    best = wc.best_designs(cells, "auc", True).set_index("reconstructor")["acq_type"]
    assert best.to_dict() == {"pfn": "max_variance", "gp": "eig"}            # the PFN's old eig no longer competes
