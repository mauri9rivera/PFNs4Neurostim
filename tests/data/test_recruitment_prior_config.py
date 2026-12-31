"""The declared recruitment-curve generator config is internally consistent (plan Step 1, 2026-12-07).

No generator code exists yet (plan Steps 2-3). These checks pin the declaration itself, so a later edit that breaks a
mixture, a range or the grid rule fails here instead of inside a sampler. Spec:
``.research_assistant/docs/technical-notes/generator_spec.md``.
"""
from __future__ import annotations

import math
import os
from typing import Any

import pytest
import yaml

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PATH = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")

#: Axes whose ``weights`` keys must each name an option block of the same axis.
_AXES_WITH_OPTION_BLOCKS: tuple[str, ...] = (
    "family", "recruitment_moment", "magnitude", "outliers", "context_size", "placement",
)
#: Ranges sampled log-uniformly: both ends must be strictly positive.
_LOG_UNIFORM: tuple[tuple[str, ...], ...] = (
    ("family", "rectified_logistic", "inflection_over_rise"),
    ("family", "logistic5", "asymmetry"),
    ("family", "gp_warp", "lengthscale"),
    ("steepness", "rise_width"),
    ("magnitude", "raw", "peak"),
    ("noise", "c1_over_c2"),
    ("noise", "beyond_floor_sd"),
)


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    """Load the declared generator config."""
    with open(_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _get(cfg: dict[str, Any], keys: tuple[str, ...]) -> Any:
    node: Any = cfg
    for key in keys:
        node = node[key]
    return node


def _ranges(node: Any, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], list[float]]]:
    """Every two-element numeric list in the config, with its key path."""
    found: list[tuple[tuple[str, ...], list[float]]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            found += _ranges(value, path + (str(key),))
    elif (isinstance(node, list) and len(node) == 2
          and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in node)):
        found.append((path, node))
    return found


def test_header_states_the_blind_rule() -> None:
    with open(_PATH, encoding="utf-8") as fh:
        header = fh.read().split("\nname:", 1)[0]
    assert "BLIND RULE" in header and "NOT set or" in header


def test_every_mixture_sums_to_one(cfg: dict[str, Any]) -> None:
    for axis, block in cfg.items():
        if isinstance(block, dict) and "weights" in block:
            weights = block["weights"]
            assert all(w >= 0 for w in weights.values()), axis
            assert math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12), (axis, weights)


@pytest.mark.parametrize("axis", _AXES_WITH_OPTION_BLOCKS)
def test_every_weighted_option_has_a_block(cfg: dict[str, Any], axis: str) -> None:
    block = cfg[axis]
    missing = [opt for opt in block["weights"] if opt not in block]
    assert not missing, f"{axis}: weights name options with no block: {missing}"


def test_every_range_is_ordered(cfg: dict[str, Any]) -> None:
    for path, (low, high) in _ranges(cfg):
        assert low < high, f"{'.'.join(path)}: [{low}, {high}] is not an ordered range"


@pytest.mark.parametrize("keys", _LOG_UNIFORM, ids=lambda k: ".".join(k))
def test_log_uniform_ranges_are_positive(cfg: dict[str, Any], keys: tuple[str, ...]) -> None:
    low, high = _get(cfg, keys)
    assert 0 < low < high


def test_declared_session_answers(cfg: dict[str, Any]) -> None:
    """The values the user chose on 2026-12-07 (research log 2026-12-07 and the Step 1 confirmations)."""
    assert cfg["family"]["weights"] == {"rectified_logistic": 0.5, "logistic5": 0.5, "gp_warp": 0.0}
    assert cfg["recruitment_moment"]["weights"] == {"in_range": 0.80, "late": 0.10, "beyond": 0.05, "early": 0.05}
    assert cfg["context_size"]["weights"] == {"scarce": 0.5, "budget": 0.3, "dense": 0.2}
    assert cfg["placement"]["weights"] == {"grid": 0.5, "uniform": 0.5, "clustered": 0.0}
    assert cfg["query"]["weights"] == {"uniform": 1.0, "around_rise": 0.0}
    assert cfg["magnitude"]["weights"] == {"normalised": 1.0, "raw": 0.0}
    assert cfg["outliers"]["weights"] == {"none": 1.0, "some": 0.0}
    assert cfg["noise"]["snr_db"] == [-3.0, 20.0]
    assert cfg["noise"]["floor_share"] == [0.1, 0.9]


def test_context_regimes_tile_3_to_120(cfg: dict[str, Any]) -> None:
    regimes = [cfg["context_size"][name] for name in ("scarce", "budget", "dense")]
    assert regimes[0][0] == 3 and regimes[-1][1] == 120
    for (_, high), (low, _) in zip(regimes, regimes[1:]):
        assert low == high + 1, "context-size regimes must be contiguous and disjoint"


def test_in_range_moment_lies_inside_the_tested_range(cfg: dict[str, Any]) -> None:
    low, high = cfg["recruitment_moment"]["in_range"]["s50"]
    assert 0.0 <= low < high <= 1.0


def test_grid_has_a_level_count_for_every_context_size(cfg: dict[str, Any]) -> None:
    grid = cfg["placement"]["grid"]
    levels, max_repeats, master = grid["levels"], grid["max_repeats"], grid["master_levels"]
    assert max(levels) <= master
    n_max = cfg["context_size"]["dense"][1]
    for n in range(cfg["context_size"]["scarce"][0], n_max + 1):
        assert any(math.ceil(n / k) <= max_repeats for k in levels), f"no grid level count fits n = {n}"


def test_grid_level_indices_are_distinct(cfg: dict[str, Any]) -> None:
    """Each declared level count picks K distinct master-grid levels with round(linspace(0, master - 1, K))."""
    master = cfg["placement"]["grid"]["master_levels"]
    levels = sorted(cfg["placement"]["grid"]["levels"])
    sets = {k: {round(i * (master - 1) / (k - 1)) for i in range(k)} for k in levels}
    assert all(len(s) == k for k, s in sets.items()), "a level count collapses to duplicate indices"
