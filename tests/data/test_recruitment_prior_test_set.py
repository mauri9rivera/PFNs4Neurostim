"""The held-out test generator of the recruitment-curve prior (plan Step 7): fixed stratified context sizes."""
from __future__ import annotations

import collections
import copy
import os
from typing import Any

import numpy as np
import pytest
import yaml

from pfns4neurostim.data.recruitment_prior import placement as pl
from pfns4neurostim.data.recruitment_prior.generator import generator_id, sample_curve_task, task_rng

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
_TRAIN = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")
_TEST = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp_test.yaml")
#: The training generator's id when the Step 7 test mode was added (user-visible: shards and runs are named by it).
TRAIN_GENERATOR_ID = "759e57389c38"
SIZES = [5, 8, 10, 12, 20, 30]
N_TASKS = 60


@pytest.fixture(scope="module")
def train_cfg() -> dict[str, Any]:
    with open(_TRAIN, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def test_cfg() -> dict[str, Any]:
    with open(_TEST, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def tasks(test_cfg: dict[str, Any]) -> list[Any]:
    return [sample_curve_task(test_cfg, task_rng(test_cfg, "test", i), index=i, split="test") for i in range(N_TASKS)]


def test_training_generator_id_is_unchanged(train_cfg: dict[str, Any]) -> None:
    assert generator_id(train_cfg) == TRAIN_GENERATOR_ID
    assert "test_seed" not in train_cfg and "fixed" not in train_cfg["context_size"]


def test_test_config_differs_from_training_only_where_declared(train_cfg: dict[str, Any], test_cfg: dict[str, Any]) -> None:
    changed = set()
    for key in set(train_cfg) | set(test_cfg):
        if train_cfg.get(key) != test_cfg.get(key):
            changed.add(key)
    assert changed == {"name", "test_seed", "family", "recruitment_moment", "context_size"}
    assert test_cfg["test_seed"] == 44
    assert test_cfg["family"]["weights"] == {"rectified_logistic": 1.0, "logistic5": 0.0, "gp_warp": 0.0}
    train_w = train_cfg["recruitment_moment"]["weights"]
    test_w = test_cfg["recruitment_moment"]["weights"]
    assert test_w["beyond"] == 0.0
    kept = ("in_range", "late", "early")
    assert sum(test_w.values()) == pytest.approx(1.0, abs=1e-7)
    for case in kept:  # training weights renormalised over the kept cases
        assert test_w[case] == pytest.approx(train_w[case] / sum(train_w[c] for c in kept), abs=1e-7)
    assert test_cfg["noise"] == train_cfg["noise"] and test_cfg["outliers"] == train_cfg["outliers"]
    assert generator_id(test_cfg) != generator_id(train_cfg)


def test_fixed_sizes_are_stratified_by_task_index(tasks: list[Any]) -> None:
    assert [t.knobs["n_context"] for t in tasks] == [SIZES[i % 6] for i in range(N_TASKS)]
    assert all(t.x_context.size == t.knobs["n_context"] and t.knobs["context_regime"] == "fixed" for t in tasks)
    assert collections.Counter(t.knobs["n_context"] for t in tasks) == {n: N_TASKS // 6 for n in SIZES}


def test_family_purity_and_no_beyond_tasks(tasks: list[Any]) -> None:
    assert {t.knobs["family"] for t in tasks} == {"rectified_logistic"}
    cases = {t.knobs["moment_case"] for t in tasks}
    assert cases <= {"in_range", "late", "early"} and "in_range" in cases
    assert all("beyond_floor_sd" not in t.knobs and "snr_db_achieved" in t.knobs for t in tasks)  # beyond curves have no SNR


def test_fixed_mode_draws_nothing_from_the_stream() -> None:
    block = {"fixed": SIZES}
    rng = np.random.default_rng(0)
    before = rng.bit_generator.state
    assert pl.sample_context_size(block, rng, 7) == ("fixed", SIZES[7 % 6])
    assert rng.bit_generator.state == before


def test_context_size_block_validation() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="index"):
        pl.sample_context_size({"fixed": SIZES}, rng)
    with pytest.raises(ValueError, match="exactly one"):
        pl.sample_context_size({"fixed": SIZES, "weights": {"a": 1.0}}, rng, 0)
    with pytest.raises(ValueError, match="exactly one"):
        pl.sample_context_size({}, rng, 0)
    with pytest.raises(ValueError, match="positive integers"):
        pl.sample_context_size({"fixed": [5, 0]}, rng, 0)
    with pytest.raises(ValueError, match="positive integers"):
        pl.sample_context_size({"fixed": []}, rng, 0)


def test_test_tasks_are_deterministic_and_disjoint_from_other_streams(test_cfg: dict[str, Any]) -> None:
    a = sample_curve_task(test_cfg, task_rng(test_cfg, "test", 3), index=3, split="test")
    b = sample_curve_task(copy.deepcopy(test_cfg), task_rng(test_cfg, "test", 3), index=3, split="test")
    assert np.array_equal(a.y_query, b.y_query) and a.knobs == b.knobs
    other = sample_curve_task(test_cfg, task_rng(test_cfg, "validation", 3), index=3, split="validation")
    assert not np.array_equal(a.y_query, other.y_query)
