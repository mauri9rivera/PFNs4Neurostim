"""Context size, context placement and query intensities of the recruitment-curve prior (plan Step 2).

Spec: ``.research_assistant/docs/technical-notes/generator_spec.md`` Axes 7-9. The declared YAML is only read, never written;
"off" switches are tested on deep copies.
"""
from __future__ import annotations

import copy
import math
import os
from collections import Counter
from typing import Any

import numpy as np
import pytest
import yaml

from pfns4neurostim.data.recruitment_prior import placement as pl
from pfns4neurostim.data.recruitment_prior.sampling import draw_option

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PATH = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    """The declared generator config (read-only)."""
    with open(_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _only(block: dict[str, Any], option: str) -> dict[str, Any]:
    """Deep copy of an axis block with all weight on ``option``."""
    out = copy.deepcopy(block)
    out["weights"] = {name: (1.0 if name == option else 0.0) for name in out["weights"]}
    return out


def _grid_x(cfg: dict[str, Any], n: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    return pl.place_context(_only(cfg["placement"], "grid"), n, rng)


def test_draw_option_respects_weights_and_zero_weight() -> None:
    rng = np.random.default_rng(0)
    draws = Counter(draw_option({"a": 0.7, "b": 0.3, "never": 0.0}, rng) for _ in range(20000))
    assert "never" not in draws
    assert abs(draws["a"] / 20000 - 0.7) < 0.015


@pytest.mark.parametrize("weights", [{"a": 0.0, "b": 0.0}, {"a": -1.0, "b": 2.0}, {"a": float("nan"), "b": 1.0}])
def test_draw_option_rejects_bad_weights(weights: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        draw_option(weights, np.random.default_rng(0))


def test_context_size_regime_shares_and_ranges(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(1)
    draws = [pl.sample_context_size(cfg["context_size"], rng) for _ in range(20000)]
    counts = Counter(regime for regime, _ in draws)
    for regime, weight in cfg["context_size"]["weights"].items():
        assert abs(counts[regime] / len(draws) - weight) < 0.015, regime
        low, high = cfg["context_size"][regime]
        sizes = [n for r, n in draws if r == regime]
        assert min(sizes) == low and max(sizes) == high, "inclusive bounds are reached"
        assert all(isinstance(n, int) for n in sizes)


@pytest.mark.parametrize("regime", ["scarce", "budget", "dense"])
def test_context_size_can_be_switched_to_one_regime(cfg: dict[str, Any], regime: str) -> None:
    block = _only(cfg["context_size"], regime)
    rng = np.random.default_rng(2)
    low, high = block[regime]
    for _ in range(300):
        got, n = pl.sample_context_size(block, rng)
        assert got == regime and low <= n <= high


@pytest.mark.parametrize("n_total,n_pick", [(64, k) for k in (4, 6, 8, 12, 16, 24, 32, 48, 64)])
def test_nested_indices_match_python_round_and_are_distinct(n_total: int, n_pick: int) -> None:
    idx = pl.nested_indices(n_total, n_pick)
    assert idx.shape == (n_pick,) and idx[0] == 0 and idx[-1] == n_total - 1
    assert np.unique(idx).size == n_pick
    assert list(idx) == [round(i * (n_total - 1) / (n_pick - 1)) for i in range(n_pick)]


def test_nested_indices_distinct_for_every_pick_count() -> None:
    for n_total in (4, 7, 64):
        for n_pick in range(1, n_total + 1):
            assert np.unique(pl.nested_indices(n_total, n_pick)).size == n_pick
    with pytest.raises(ValueError):
        pl.nested_indices(5, 6)


def test_grid_x_lies_on_master_grid_and_respects_repeat_cap(cfg: dict[str, Any]) -> None:
    grid = cfg["placement"]["grid"]
    master, max_repeats, levels = grid["master_levels"], grid["max_repeats"], grid["levels"]
    master_x = np.linspace(0.0, 1.0, master)
    rng = np.random.default_rng(3)
    for n in range(3, 121):
        for _ in range(10):
            x, rec = _grid_x(cfg, n, rng)
            assert x.shape == (n,)
            assert np.isin(np.round(x * (master - 1)).astype(int), np.arange(master)).all()
            assert np.allclose(x, master_x[np.round(x * (master - 1)).astype(int)], atol=1e-12)
            k = rec["n_levels"]
            assert rec["placement"] == "grid" and k in levels
            assert math.ceil(n / k) <= max_repeats
            counts = Counter(np.round(x * (master - 1)).astype(int).tolist())
            assert max(counts.values()) <= rec["n_repeats"] <= max_repeats
            assert len(counts) == min(k, n)


def test_grid_with_more_levels_than_trials_gives_n_distinct_levels(cfg: dict[str, Any]) -> None:
    master = cfg["placement"]["grid"]["master_levels"]
    rng = np.random.default_rng(4)
    seen_k_gt_n = False
    for n in (3, 4, 5, 7, 12):
        for _ in range(200):
            x, rec = _grid_x(cfg, n, rng)
            if rec["n_levels"] > n:
                seen_k_gt_n = True
                assert np.unique(np.round(x * (master - 1))).size == n
                assert rec["n_repeats"] == 1
    assert seen_k_gt_n


def test_grid_k_is_uniform_over_the_feasible_level_counts(cfg: dict[str, Any]) -> None:
    n = 20      # ceil(20 / K) <= 8 holds for K >= 3, so every declared level count is feasible
    rng = np.random.default_rng(5)
    counts = Counter(_grid_x(cfg, n, rng)[1]["n_levels"] for _ in range(9000))
    assert set(counts) == set(cfg["placement"]["grid"]["levels"])
    assert all(abs(c / 9000 - 1 / 9) < 0.02 for c in counts.values())


def test_grid_trials_are_in_random_order(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(6)
    sorted_runs = sum(bool(np.all(np.diff(_grid_x(cfg, 24, rng)[0]) >= 0)) for _ in range(200))
    assert sorted_runs < 5


def test_grid_infeasible_context_size_raises(cfg: dict[str, Any]) -> None:
    block = _only(cfg["placement"], "grid")
    block["grid"]["levels"] = [4]
    with pytest.raises(ValueError, match="no grid level count"):
        pl.place_context(block, 120, np.random.default_rng(0))


def test_uniform_placement_in_unit_interval_with_absent_levels(cfg: dict[str, Any]) -> None:
    block = _only(cfg["placement"], "uniform")
    rng = np.random.default_rng(7)
    x, rec = pl.place_context(block, 5000, rng)
    assert x.shape == (5000,) and x.min() >= 0.0 and x.max() <= 1.0
    assert abs(x.mean() - 0.5) < 0.02 and abs(x.std() - math.sqrt(1 / 12)) < 0.01
    assert rec == {"placement": "uniform", "n_levels": None, "n_repeats": None}


def test_placement_mode_shares_match_weights(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(8)
    counts = Counter(pl.place_context(cfg["placement"], 10, rng)[1]["placement"] for _ in range(4000))
    assert set(counts) == {"grid", "uniform"}, "clustered has weight 0"
    assert abs(counts["grid"] / 4000 - 0.5) < 0.03


def test_clustered_placement_is_declared_but_not_built(cfg: dict[str, Any]) -> None:
    with pytest.raises(NotImplementedError, match="Stage 3"):
        pl.place_context(_only(cfg["placement"], "clustered"), 10, np.random.default_rng(0))


def test_unregistered_option_fails_loudly(cfg: dict[str, Any]) -> None:
    block = copy.deepcopy(cfg["placement"])
    block["weights"] = {"mystery": 1.0}
    with pytest.raises(KeyError, match="mystery"):
        pl.place_context(block, 10, np.random.default_rng(0))


def test_place_context_rejects_non_positive_n(cfg: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        pl.place_context(cfg["placement"], 0, np.random.default_rng(0))


def test_query_uniform_on_unit_interval(cfg: dict[str, Any]) -> None:
    x, rec = pl.sample_query(cfg["query"], np.random.default_rng(9))
    assert x.shape == (cfg["query"]["n_query"],) and x.min() >= 0.0 and x.max() <= 1.0
    assert rec == {"query_mode": "uniform"}


def test_query_around_rise_centres_on_the_onset_and_s50(cfg: dict[str, Any]) -> None:
    block = {**_only(cfg["query"], "around_rise"), "n_query": 20000}
    x, rec = pl.sample_query(block, np.random.default_rng(0), pl.RiseWindow(onset=0.3, s50=0.7, width=0.02))
    assert rec == {"query_mode": "around_rise", "query_centres": 2}
    low, high = x[x < 0.5], x[x >= 0.5]
    assert abs(low.size / x.size - 0.5) < 0.02
    assert low.mean() == pytest.approx(0.3, abs=1e-3) and high.mean() == pytest.approx(0.7, abs=1e-3)
    assert low.std() == pytest.approx(0.02, rel=0.03) and high.std() == pytest.approx(0.02, rel=0.03)


def test_query_around_rise_truncates_drops_far_centres_and_falls_back_to_uniform(cfg: dict[str, Any]) -> None:
    block = {**_only(cfg["query"], "around_rise"), "n_query": 20000}
    x, rec = pl.sample_query(block, np.random.default_rng(1), pl.RiseWindow(onset=0.99, s50=1.2, width=0.1))
    assert rec["query_centres"] == 1 and 0.0 <= x.min() and x.max() <= 1.0
    assert (x == 1.0).mean() < 1e-3 and x.mean() == pytest.approx(0.915, abs=0.005)   # truncated, nothing piled on the edge
    x, rec = pl.sample_query(block, np.random.default_rng(2), pl.RiseWindow(onset=1.1, s50=1.3, width=0.1))
    assert rec["query_centres"] == 0 and x.mean() == pytest.approx(0.5, abs=0.01) and x.std() == pytest.approx(12 ** -0.5, rel=0.02)
    with pytest.raises(ValueError, match="RiseWindow"):
        pl.sample_query(block, np.random.default_rng(0))


def test_same_seed_gives_identical_output(cfg: dict[str, Any]) -> None:
    def run(seed: int) -> list[Any]:
        rng = np.random.default_rng(seed)
        out: list[Any] = []
        for _ in range(30):
            regime, n = pl.sample_context_size(cfg["context_size"], rng)
            x, rec = pl.place_context(cfg["placement"], n, rng)
            q, qrec = pl.sample_query(cfg["query"], rng)
            out.append((regime, n, x.tolist(), rec, q.tolist(), qrec))
        return out

    assert run(11) == run(11)
    assert run(11) != run(12)
