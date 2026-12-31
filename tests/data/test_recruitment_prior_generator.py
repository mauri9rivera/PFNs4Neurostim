"""The recruitment-curve task generator (plan Step 3): contract, reproducibility, records, switches, flat flag, fail fast.

Spec: ``.research_assistant/docs/technical-notes/generator_spec.md`` ("Sampling order for one task", "What is stored", "Tests
the generator must pass"). The declared YAML is only read, never written; every variant is a deep copy.
"""
from __future__ import annotations

import copy
import os
import re
from typing import Any, Callable

import numpy as np
import pytest
import yaml

from pfns4neurostim.data.recruitment_prior import axes, generator, noise
from pfns4neurostim.data.recruitment_prior.generator import (
    SPLITS, CurveTask, generator_id, sample_curve_task, task_rng,
)

_CFG = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "generator", "recruitment_prior_mvp.yaml")
N_TASKS = 300
N_SWITCH_TASKS = 200
#: Mean bias of the stored mean against the query trials, in units of the rise (averaged over many tasks).
BIAS_ATOL = 0.02
#: Share of typical (in-range) tasks that may carry the flat-context flag.
FLAT_SHARE_MAX = 0.02


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    """Load the declared generator config."""
    with open(_CFG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def tasks(cfg: dict[str, Any]) -> list[CurveTask]:
    """``N_TASKS`` train tasks drawn on the declared config."""
    return [sample_curve_task(cfg, task_rng(cfg, "train", i), i, "train") for i in range(N_TASKS)]


def _task(cfg: dict[str, Any], split: str = "train", index: int = 0) -> CurveTask:
    return sample_curve_task(cfg, task_rng(cfg, split, index), index, split)


def _force(cfg: dict[str, Any], block: str, option: str) -> dict[str, Any]:
    """Deep copy of ``cfg`` whose axis ``block`` has weight 1 on ``option`` and 0 elsewhere."""
    out = copy.deepcopy(cfg)
    out[block]["weights"] = {name: float(name == option) for name in out[block]["weights"]}
    return out


def _same(a: CurveTask, b: CurveTask) -> bool:
    arrays = ("x_context", "y_context", "x_query", "y_query", "mean_grid")
    return (all(np.array_equal(getattr(a, k), getattr(b, k)) for k in arrays) and a.knobs == b.knobs
            and a.threshold == b.threshold and a.s50 == b.s50 and a.flat_context_flag == b.flat_context_flag)


def _replay_head(cfg: dict[str, Any], split: str, index: int) -> tuple[Any, Any, noise.NoiseParams, np.ndarray]:
    """Replay the first draws of a task (curve, then noise) from its own stream: params, curve, solved noise, mu grid."""
    rng = task_rng(cfg, split, index)
    params, curve, _ = axes.sample_visible_curve(cfg, rng)
    grid = np.linspace(0.0, 1.0, int(cfg["store"]["mean_grid_points"]))        # [n_grid]
    mu_grid = curve(grid)                                                       # [n_grid]
    knobs = noise.sample_noise_knobs(cfg["noise"], params.moment_case, rng)
    return params, curve, noise.solve_noise(mu_grid, params.offset, knobs, cfg["noise"]), mu_grid


# ---------------------------------------------------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------------------------------------------------
def test_contract_shapes_dtypes_and_ranges(cfg: dict[str, Any], tasks: list[CurveTask]) -> None:
    n_query = int(cfg["query"]["n_query"])
    n_grid = int(cfg["store"]["mean_grid_points"])
    for i, t in enumerate(tasks):
        assert t.index == i and t.split == "train"
        low, high = cfg["context_size"][t.knobs["context_regime"]]
        assert low <= len(t.x_context) <= high
        assert t.knobs["n_context"] == len(t.x_context) == len(t.y_context)
        assert len(t.x_query) == len(t.y_query) == n_query
        assert t.mean_grid.shape == (n_grid,)
        for name in ("x_context", "y_context", "x_query", "y_query", "mean_grid"):
            arr = getattr(t, name)
            assert arr.dtype == np.float64 and np.isfinite(arr).all()
        for name in ("x_context", "x_query"):
            arr = getattr(t, name)
            assert arr.min() >= 0.0 and arr.max() <= 1.0
        assert (t.y_context > 0).all() and (t.y_query > 0).all() and (t.mean_grid > 0).all()
        assert isinstance(t.flat_context_flag, bool) and np.isfinite(t.threshold) and np.isfinite(t.s50)


def test_knob_values_are_plain_scalars(tasks: list[CurveTask]) -> None:
    for t in tasks:
        for key, value in t.knobs.items():
            assert type(value) in (float, int, str, bool), (key, type(value))
            if isinstance(value, float):
                assert np.isfinite(value), key


# ---------------------------------------------------------------------------------------------------------------------
# Reproducibility and streams
# ---------------------------------------------------------------------------------------------------------------------
def test_same_cell_is_identical_and_other_cells_differ(cfg: dict[str, Any]) -> None:
    a, b = _task(cfg, "train", 3), _task(cfg, "train", 3)
    assert _same(a, b)
    assert not _same(a, _task(cfg, "train", 4))
    assert not _same(a, _task(cfg, "validation", 3))


def test_train_and_validation_streams_differ_for_every_index(cfg: dict[str, Any]) -> None:
    for i in range(20):
        tr, va = _task(cfg, "train", i), _task(cfg, "validation", i)
        assert va.split == "validation"
        assert not np.array_equal(tr.y_query, va.y_query)
        assert not np.array_equal(tr.x_query, va.x_query)


def test_task_rng_is_the_documented_stream_and_rejects_unknown_split(cfg: dict[str, Any]) -> None:
    assert SPLITS == {"train": "seed", "validation": "validation_seed", "test": "test_seed"}
    assert task_rng(cfg, "train", 5).random() == task_rng(cfg, "train", 5).random()
    assert task_rng(cfg, "train", 5).random() != task_rng(cfg, "validation", 5).random()
    with pytest.raises(ValueError, match="split"):
        task_rng(cfg, "bogus", 0)
    with pytest.raises(ValueError, match="split"):
        sample_curve_task(cfg, task_rng(cfg, "train", 0), 0, "bogus")


def test_generator_id_stable_under_key_order_and_sensitive_to_values(cfg: dict[str, Any]) -> None:
    def reorder(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: reorder(obj[k]) for k in reversed(list(obj))}
        return obj

    gid = generator_id(cfg)
    assert re.fullmatch(r"[0-9a-f]{12}", gid)
    assert generator_id(reorder(cfg)) == gid
    assert generator_id(copy.deepcopy(cfg)) == gid
    changed = copy.deepcopy(cfg)
    changed["noise"]["snr_db"][1] = 20.5
    assert generator_id(changed) != gid
    reseeded = copy.deepcopy(cfg)
    reseeded["seed"] += 1
    assert generator_id(reseeded) != gid
    assert not _same(_task(cfg), _task(changed))


# ---------------------------------------------------------------------------------------------------------------------
# Stored mean and knob record
# ---------------------------------------------------------------------------------------------------------------------
def test_mean_grid_is_the_expected_response_of_the_curve(cfg: dict[str, Any]) -> None:
    for i in range(30):
        t = _task(cfg, "train", i)
        _, _, solved, mu_grid = _replay_head(cfg, "train", i)
        np.testing.assert_array_equal(t.mean_grid, noise.expected_response(mu_grid, solved))
        assert t.knobs["floor_mean"] == solved.floor_mean


def test_mean_grid_is_unbiased_against_the_trials(cfg: dict[str, Any], tasks: list[CurveTask]) -> None:
    bias = []
    grid = np.linspace(0.0, 1.0, int(cfg["store"]["mean_grid_points"]))
    for t in tasks:
        expected = np.interp(t.x_query, grid, t.mean_grid)                  # [n_query]
        bias.append(float(np.mean(t.y_query - expected)) / t.knobs["rise"])
    assert abs(float(np.mean(bias))) < BIAS_ATOL


def test_knob_record_has_every_step2_key_and_no_nan(cfg: dict[str, Any]) -> None:
    for i in range(60):
        t = _task(cfg, "train", i)
        params, curve, solved, mu_grid = _replay_head(cfg, "train", i)
        expected = set(params.knobs()) | set(solved.record()) | {"placement", "query_mode", "context_regime",
                                                                  "n_context", "n_resampled", "flat_context_flag"}
        expected |= {f"native_{k}" for k in curve.native_params()}
        if t.knobs["placement"] == "grid":
            expected |= {"n_levels", "n_repeats"}
        if solved.snr_db is not None:
            expected.add("snr_db_achieved")
        assert set(t.knobs) == expected, set(t.knobs) ^ expected
        assert t.knobs["flat_context_flag"] == t.flat_context_flag
        if "snr_db_achieved" in t.knobs:
            assert abs(t.knobs["snr_db_achieved"] - t.knobs["snr_db_target"]) < 1e-6   # solved exactly in expectation
        assert all(v == v for v in t.knobs.values())


def test_beyond_tasks_lack_snr_keys_and_others_have_them(cfg: dict[str, Any], tasks: list[CurveTask]) -> None:
    for t in tasks:
        has_snr = {"snr_db_target", "snr_db_achieved", "c1", "c2"} <= set(t.knobs)
        if t.knobs["moment_case"] == "beyond":
            assert not ({"snr_db_target", "snr_db_achieved", "c1", "c2", "floor_share", "c1_over_c2"} & set(t.knobs))
            assert "beyond_floor_sd" in t.knobs
        else:
            assert has_snr and "beyond_floor_sd" not in t.knobs
    beyond = [_task(_force(cfg, "recruitment_moment", "beyond"), "train", i) for i in range(20)]
    assert all("snr_db_achieved" not in t.knobs and t.knobs["moment_case"] == "beyond" for t in beyond)


# ---------------------------------------------------------------------------------------------------------------------
# Switches
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("block, option, knob", [
    ("family", "logistic5", "family"),
    ("family", "rectified_logistic", "family"),
    ("recruitment_moment", "in_range", "moment_case"),
    ("recruitment_moment", "late", "moment_case"),
    ("context_size", "dense", "context_regime"),
    ("placement", "uniform", "placement"),
    ("placement", "grid", "placement"),
    ("query", "uniform", "query_mode"),
    ("magnitude", "normalised", "magnitude_mode"),
])
def test_switching_an_axis_off_gives_one_value(cfg: dict[str, Any], block: str, option: str, knob: str) -> None:
    forced = _force(cfg, block, option)
    values = {_task(forced, "train", i).knobs[knob] for i in range(N_SWITCH_TASKS)}
    assert values == {option}


def test_degenerate_range_pins_a_continuous_knob(cfg: dict[str, Any]) -> None:
    forced = copy.deepcopy(cfg)
    forced["steepness"]["rise_width"] = [0.25, 0.25]
    forced["magnitude"]["normalised"]["offset"] = [0.1, 0.1]
    seen = [_task(forced, "train", i).knobs for i in range(N_SWITCH_TASKS)]
    assert {k["rise_width"] for k in seen} == {0.25} and {k["offset"] for k in seen} == {0.1}


# ---------------------------------------------------------------------------------------------------------------------
# Flat-context flag
# ---------------------------------------------------------------------------------------------------------------------
def test_flat_context_flag_follows_its_definition_on_every_task(cfg: dict[str, Any], tasks: list[CurveTask]) -> None:
    for t in tasks:
        flat = np.std(t.y_context) / t.knobs["rise"] < cfg["store"]["flat_context_sd"]
        assert t.flat_context_flag == flat


def test_flat_context_flag_is_set_on_a_constructed_flat_case(cfg: dict[str, Any]) -> None:
    flat = _force(cfg, "recruitment_moment", "beyond")
    flat["noise"]["beyond_floor_sd"] = [0.01, 0.01]            # smallest floor SD, in rise units
    flat["store"]["flat_context_sd"] = 0.1                     # large: any SD-0.01 context is flat
    tasks_flat = [_task(flat, "train", i) for i in range(50)]
    assert all(t.flat_context_flag and t.knobs["flat_context_flag"] for t in tasks_flat)
    assert all(len(t.y_query) == flat["query"]["n_query"] for t in tasks_flat)   # kept, never resampled
    flat["store"]["flat_context_sd"] = 1.0e-6
    assert not any(_task(flat, "train", i).flat_context_flag for i in range(50))


def test_flat_context_flag_is_rare_on_typical_in_range_tasks(cfg: dict[str, Any]) -> None:
    typical = _force(cfg, "recruitment_moment", "in_range")
    flags = [_task(typical, "train", i).flat_context_flag for i in range(N_SWITCH_TASKS)]
    assert np.mean(flags) <= FLAT_SHARE_MAX


# ---------------------------------------------------------------------------------------------------------------------
# Outliers, fail fast, record collisions
# ---------------------------------------------------------------------------------------------------------------------
def test_outliers_some_raises_not_implemented(cfg: dict[str, Any]) -> None:
    with pytest.raises(NotImplementedError, match="Stage 3"):
        _task(_force(cfg, "outliers", "some"))


@pytest.mark.parametrize("target, patched", [
    ("draw_responses", lambda mu, offset, params, rng: np.full(np.shape(mu), np.nan)),
    ("expected_response", lambda mu, params: np.full(np.shape(mu), np.inf)),
])
@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_non_finite_array_raises_naming_the_task(
    cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch, target: str, patched: Callable[..., np.ndarray]
) -> None:
    monkeypatch.setattr(generator.noise, target, patched)
    with pytest.raises(ValueError, match=r"task 7 \(validation\).*knobs"):
        sample_curve_task(cfg, task_rng(cfg, "validation", 7), 7, "validation")


def test_non_finite_knob_raises_naming_the_task(cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    original = noise.NoiseParams.record

    def bad_record(self: noise.NoiseParams) -> dict[str, float]:
        out = original(self)
        out["sigma_floor"] = float("nan")
        return out

    monkeypatch.setattr(noise.NoiseParams, "record", bad_record)
    with pytest.raises(ValueError, match=r"task 11 .*knob sigma_floor"):
        sample_curve_task(cfg, task_rng(cfg, "train", 11), 11, "train")


def test_colliding_knob_records_raise(cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    real = generator.placement.sample_query

    def colliding(cfg_query: dict[str, Any], rng: np.random.Generator, rise: Any = None) -> tuple[np.ndarray, dict[str, Any]]:
        x, record = real(cfg_query, rng, rise)
        record["family"] = "clash"
        return x, record

    monkeypatch.setattr(generator.placement, "sample_query", colliding)
    with pytest.raises(ValueError, match="'family'"):
        _task(cfg)
