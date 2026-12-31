"""The 2026-12-27 revision of the recruitment-curve prior: own baseline noise and 1-120 pulses per curve."""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
import yaml

from pfns4neurostim.data.recruitment_prior import noise as nz
from pfns4neurostim.data.recruitment_prior import placement as pl
from pfns4neurostim.data.recruitment_prior.generator import generator_id, sample_curve_task, task_rng

_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "generator")
FLOOR = "floor_sd_over_rise"


def _load(name: str) -> dict[str, Any]:
    with open(os.path.join(_DIR, f"recruitment_prior_{name}.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _changed(cfg: dict[str, Any]) -> set[str]:
    base = _load("mvp")
    return {k for k in set(base) | set(cfg) if base.get(k) != cfg.get(k)}


def test_earlier_generators_keep_their_ids() -> None:
    assert generator_id(_load("mvp")) == "759e57389c38"
    assert generator_id(_load("mvp_test")) == "80d0b1c3869d"
    assert generator_id(_load("noise_free")) == "27747e6bc0b5"


@pytest.mark.parametrize("name,axes", [("quiet_baseline", {"noise"}), ("uniform_pulses", {"context_size"}),
                                       ("quiet_uniform", {"noise", "context_size"})])
def test_each_version_changes_only_its_own_axis(name: str, axes: set[str]) -> None:
    cfg = _load(name)
    assert _changed(cfg) == {"name"} | axes
    if "noise" in axes:
        base = _load("mvp")["noise"]
        assert {k for k in set(base) | set(cfg["noise"]) if base.get(k) != cfg["noise"].get(k)} == {
            "floor_share", FLOOR, "beyond_floor_sd"}
        assert cfg["noise"][FLOOR] == cfg["noise"]["beyond_floor_sd"] == [0.0001, 0.2]
    if "context_size" in axes:
        assert cfg["context_size"] == {"weights": {"uniform": 1.0}, "uniform": [1, 120]}


def test_version_d_is_version_c_with_queries_near_the_rise() -> None:
    c, d = _load("quiet_uniform"), _load("near_rise")
    assert generator_id(c) == "b80399de514d"
    assert {k for k in set(c) | set(d) if c.get(k) != d.get(k)} == {"name", "query"}
    assert d["query"] == {**c["query"], "weights": {"uniform": 0.5, "around_rise": 0.5}}
    modes = []
    for i in range(400):
        t = sample_curve_task(d, task_rng(d, "train", i), index=i)
        modes.append(t.knobs["query_mode"])
        assert ("query_centres" in t.knobs) == (modes[-1] == "around_rise")
        if t.knobs.get("query_centres") == 2 and t.knobs["rise_width"] < 0.1:
            level = t.knobs["offset"] + t.knobs["floor_mean"] + 0.1 * t.knobs["rise"]
            grid = np.linspace(0.0, 1.0, t.mean_grid.size)
            onset = float(np.interp(level, t.mean_grid, grid))      # the 10 % point of the true curve, not the parameter a
            near = np.minimum(np.abs(t.x_query - onset), np.abs(t.x_query - t.s50))
            assert np.median(near) < 1.5 * t.knobs["rise_width"]
    assert abs(modes.count("around_rise") / 400 - 0.5) < 0.1


def test_baseline_sd_and_rise_noise_meet_their_own_targets() -> None:
    cfg = _load("quiet_baseline")["noise"]
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 100)
    for rise in (1.0, 5.0):
        mu = 0.1 + rise / (1.0 + np.exp(-12.0 * (x - 0.9)))      # only part of the rise is in range
        knobs = nz.sample_noise_knobs(cfg, "late", rng)
        assert set(knobs) == {"snr_db", FLOOR, "c1_over_c2"}
        p = nz.solve_noise(mu, 0.1, knobs, cfg, rise=rise)
        assert p.floor_sd == pytest.approx(knobs[FLOOR] * rise)  # the full rise, not its visible part
        gamma = float(np.mean(nz.gamma_variance(mu, 0.1, p)))
        assert 10.0 * np.log10(np.var(mu) / gamma) == pytest.approx(knobs["snr_db"], abs=1e-6)
        assert nz.analytic_snr_db(mu, 0.1, p) <= knobs["snr_db"]
        assert "floor_share" not in p.record() and p.record()[FLOOR] == knobs[FLOOR]


def test_baseline_trials_have_the_drawn_sd() -> None:
    cfg = _load("quiet_baseline")["noise"]
    mu = np.linspace(0.1, 1.1, 100)
    p = nz.solve_noise(mu, 0.1, {"snr_db": 5.0, FLOOR: 0.01, "c1_over_c2": 1.0}, cfg, rise=1.0)
    y = nz.draw_responses(np.full(60000, 0.1), 0.1, p, np.random.default_rng(1))
    assert y.std() == pytest.approx(0.01, rel=0.03)


def test_exactly_one_baseline_setting_even_for_beyond_curves() -> None:
    quiet, old = _load("quiet_baseline")["noise"], _load("mvp")["noise"]
    neither = {k: v for k, v in old.items() if k != "floor_share"}
    for bad in ({**quiet, "floor_share": [0.1, 0.9]}, neither):
        for case in ("in_range", "beyond"):
            with pytest.raises(ValueError, match="exactly one"):
                nz.sample_noise_knobs(bad, case, np.random.default_rng(0))
    mu = np.linspace(0.1, 1.1, 50)
    knobs = {"snr_db": 5.0, FLOOR: 0.01, "c1_over_c2": 1.0}
    with pytest.raises(ValueError, match="positive rise"):
        nz.solve_noise(mu, 0.1, knobs, quiet)
    with pytest.raises(ValueError, match="twice"):
        nz.solve_noise(mu, 0.1, {**knobs, "floor_share": 0.5}, quiet, rise=1.0)


def test_pulse_counts_are_uniform_from_1_to_120() -> None:
    cfg, rng = _load("quiet_uniform"), np.random.default_rng(2)
    n = np.array([pl.sample_context_size(cfg["context_size"], rng)[1] for _ in range(24000)])
    counts = np.bincount(n, minlength=121)[1:]
    assert n.min() == 1 and n.max() == 120 and counts.sum() == 24000
    assert (np.abs(counts - 200) < 5 * np.sqrt(200)).all()


def test_one_pulse_tasks_are_always_flat_and_every_size_can_be_placed() -> None:
    cfg = _load("quiet_uniform")
    for n in range(1, 121):
        one = {**cfg, "context_size": {"weights": {"uniform": 1.0}, "uniform": [n, n]}}
        task = sample_curve_task(one, task_rng(one, "train", n), index=n)
        assert task.x_context.size == n and (n > 1 or task.flat_context_flag)


def test_test_set_is_the_quiet_generator_with_fixed_sizes() -> None:
    cfg, quiet = _load("quiet_test"), _load("quiet_baseline")
    assert {k for k in set(cfg) | set(quiet) if cfg.get(k) != quiet.get(k)} == {
        "name", "test_seed", "family", "recruitment_moment", "context_size"}
    assert cfg["context_size"] == {"fixed": [5, 8, 12, 20, 30, 60, 100]} and cfg["test_seed"] == 45
    assert cfg["recruitment_moment"]["weights"]["beyond"] == 0.0
    assert cfg["family"]["weights"]["rectified_logistic"] == 1.0
