"""Synthetic drift v2 (Step 18 Stage 1): multi-session generator of ``data/synthetic_drift_sessions.py``.

The ``generator`` and ``noise`` blocks come from the shipped v1 config; the series is cut to a 4 x 4 array, 64
stimulations and 4 sessions so every test is fast. Contract: ``docs/synthetic_drift_v2_contract.md``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from pfns4neurostim.data import synthetic_drift as sd
from pfns4neurostim.data import synthetic_drift_sessions as sds
from pfns4neurostim.seeding import rng_for

REPO = Path(__file__).resolve().parents[2]
V1_CONFIG = REPO / "configs" / "experiment" / "drift_forecast_synthetic.yaml"
SEED = 11
SIDE = 4
N_STIM = 64
N_SESSIONS = 4


def _block(**changes: Any) -> dict[str, Any]:
    """A small ``synthetic_sessions:`` block (contract section 2, rescaled to a 64-stimulation, 4-session series)."""
    with open(V1_CONFIG, "r", encoding="utf-8") as handle:
        v1 = yaml.safe_load(handle)["synthetic"]
    local = {"share": 0.3333333333, "min_territories": 2, "min_effect_electrodes": 1.0, "event_tries": 16}
    fast = {"speed": "fast", "event_probability": 0.5, "force_target_event": False, "cross_range": [16, 48],
            "width": 8}
    slow = {"speed": "slow", "centre_session_range": [1, 2], "width_sessions": 1}
    jump = {"jump_log_mean": 0.871, "jump_log_sd": 0.592}
    block = {
        "n_draws": 2, "max_draws": 30, "n_sessions": N_SESSIONS, "session_length": N_STIM,
        "session_spacing_hours": 24.0, "session_duration_hours": 1.0, "n_electrodes_side": SIDE, "drifted_rtol": 1e-3,
        "protocols": ["shuffle"], "generator": copy.deepcopy(v1["generator"]), "noise": copy.deepcopy(v1["noise"]),
        "conditions": {
            "null": {"type": "null"},
            "swap_fast": {"type": "swap", **fast, **local},
            "swap_slow": {"type": "swap", **slow, **local},
            "migration_fast": {"type": "local_migration", **fast, **local, **jump},
            "migration_slow": {"type": "local_migration", **slow, **local, **jump},
            "fatigue": {"type": "fatigue", "depth_log2": 0.5, "tau_stimulations": 20},
            "trend": {"type": "trend", "total_log2": -0.75},
            "baseline": {"type": "baseline", "sd_log2": 0.25},
        },
    }
    block.update(changes)
    return block


@pytest.fixture(scope="module")
def block() -> dict[str, Any]:
    return _block()


@pytest.fixture(scope="module")
def series(block: dict[str, Any]) -> dict[str, sds.SyntheticSessionSeries]:
    return sds.build_series(block, SEED)


@pytest.fixture(scope="module")
def xy() -> np.ndarray:
    return sd.electrode_grid(SIDE)


def _base(block: dict[str, Any], muscle: str, xy: np.ndarray) -> sd.G5Draw:
    """The v1 base map of a muscle ``draw<d>``."""
    params = sd.G5Params.from_config(block["generator"])
    return sd.draw_g5(params, rng_for("drift_synthetic_map", int(muscle[4:]), base_seed=SEED), xy)


def _signal(arm: sds.SyntheticSessionSeries, muscle: str) -> np.ndarray:
    return arm.noise.signal_from_truth(arm.truth[muscle])                                       # [S, J, E]


# ---------------------------------------------------------------------------------------------------------------
# Validation and small API
# ---------------------------------------------------------------------------------------------------------------
def test_valid_block_passes(block: dict[str, Any]) -> None:
    sds.validate_sessions_block(block)


@pytest.mark.parametrize("mutate", [
    lambda b: b.update(extra=1),
    lambda b: b.pop("session_spacing_hours"),
    lambda b: b["conditions"]["swap_fast"].update(typo=1),
    lambda b: b["conditions"]["swap_fast"].pop("event_tries"),
    lambda b: b["conditions"]["swap_slow"].update(event_probability=0.5),
    lambda b: b["conditions"]["fatigue"].update(speed="fast"),
    lambda b: b["conditions"]["swap_fast"].update(speed="medium"),
    lambda b: b["conditions"].update(bad={"type": "gain"}),
    lambda b: b["conditions"]["swap_fast"].update(force_target_event="no"),
    lambda b: b["conditions"]["swap_fast"].update(cross_range=[16, N_STIM]),
    lambda b: b["conditions"]["swap_slow"].update(centre_session_range=[2, 1]),
    lambda b: b["conditions"]["swap_fast"].update(min_territories=1),
    lambda b: b["conditions"]["swap_fast"].update(event_probability=1.5),
    lambda b: b["conditions"].update({None: {"type": "null"}}),
    lambda b: b.update(session_duration_hours=30.0),
    lambda b: b.update(drifted_rtol=0.0),
    lambda b: b.update(protocols=["zigzag"]),
    lambda b: b["generator"].update(unknown=1),
    lambda b: b["noise"].pop("floor"),
])
def test_invalid_block_raises(mutate: Any) -> None:
    bad = _block()
    mutate(bad)
    with pytest.raises(ValueError):
        sds.validate_sessions_block(bad)


def test_condition_of_and_block(block: dict[str, Any]) -> None:
    assert sds.condition_of("msynth_swap_fast_shuffle", block) == "swap_fast"
    with pytest.raises(ValueError):
        sds.condition_of("synth_swap_fast_shuffle", block)
    cell = sds.condition_block(block, "trend")
    assert set(cell) == {"generator", "noise", "n_sessions", "session_length", "session_spacing_hours",
                         "session_duration_hours", "n_electrodes_side", "drifted_rtol", "condition"}
    assert cell["condition"] == {"trend": block["conditions"]["trend"]}


def test_clock_formula(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries]) -> None:
    t = sds.session_clock(block)
    assert t.shape == (N_SESSIONS, N_STIM)
    s, j = 2, 40
    assert t[s, j] == pytest.approx(s * 24.0 + j * 1.0 / N_STIM)
    trials = series["msynth_null_shuffle"].trials
    np.testing.assert_allclose(trials["t"], t[trials["session"], trials["j"]])
    assert list(trials.columns) == ["muscle", "session", "j", "t", "electrode", "p0", "p1", "y", "mu"]


# ---------------------------------------------------------------------------------------------------------------
# Series-wide invariants
# ---------------------------------------------------------------------------------------------------------------
def test_determinism(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries]) -> None:
    again = sds.build_series(block, SEED, conditions=["swap_fast", "baseline"])
    for implant in again:
        assert again[implant].trials.equals(series[implant].trials)
        assert again[implant].events.equals(series[implant].events)
    other = sds.build_series(block, SEED + 1, conditions=["baseline"])["msynth_baseline_shuffle"]
    assert not np.allclose(other.trials["y"], series["msynth_baseline_shuffle"].trials["y"])


def test_every_arm_has_n_draws_and_mu_is_truth(series: dict[str, sds.SyntheticSessionSeries]) -> None:
    assert len(series) == 8
    for arm in series.values():
        assert len(arm.emg_names) == 2
        for muscle, frame in arm.trials.groupby("muscle"):
            truth = arm.truth[muscle]
            assert truth.shape == (N_SESSIONS, N_STIM, SIDE * SIDE)
            np.testing.assert_array_equal(frame["mu"], truth[frame["session"], frame["j"], frame["electrode"]])
            assert (frame["y"] > 0).all()
            # shuffle: each electrode equally often per session
            counts = frame.groupby(["session", "electrode"]).size()
            assert (counts == N_STIM // (SIDE * SIDE)).all()


def test_base_maps_equal_v1_draws(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries],
                                  xy: np.ndarray) -> None:
    arm = series["msynth_null_shuffle"]
    for muscle in arm.emg_names:
        base = sd.evaluate(_base(block, muscle, xy), xy)
        np.testing.assert_array_equal(arm.truth[muscle], np.broadcast_to(arm.noise.mean(base), arm.truth[muscle].shape))
        assert not arm.drifted[muscle].any()
    assert arm.events.empty and list(arm.events.columns) == list(sds._EVENT_COLUMNS)


def test_drifted_matches_definition(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries],
                                    xy: np.ndarray) -> None:
    for implant, arm in series.items():
        scope = sds.CONDITION_TYPES[block["conditions"][sds.condition_of(implant, block)]["type"]].scope
        for muscle in arm.emg_names:
            if scope == "global":
                assert arm.drifted[muscle].all()
                continue
            base = sd.evaluate(_base(block, muscle, xy), xy)                                   # [E]
            dev = np.abs(_signal(arm, muscle) - base).max(axis=1)                              # [S, E]
            np.testing.assert_array_equal(arm.drifted[muscle], dev > block["drifted_rtol"] * base + 1e-12)


# ---------------------------------------------------------------------------------------------------------------
# Global operations
# ---------------------------------------------------------------------------------------------------------------
def _log2_ratio(block: dict[str, Any], arm: sds.SyntheticSessionSeries, muscle: str, xy: np.ndarray) -> np.ndarray:
    base = sd.evaluate(_base(block, muscle, xy), xy)                                           # [E]
    return np.log2(_signal(arm, muscle) / base)                                                # [S, J, E]


def test_fatigue(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries], xy: np.ndarray) -> None:
    arm = series["msynth_fatigue_shuffle"]
    j = np.arange(N_STIM)
    expected = -0.5 * (1.0 - np.exp(-j / 20.0))                                                # [J]
    for muscle in arm.emg_names:
        ratio = _log2_ratio(block, arm, muscle, xy)
        np.testing.assert_allclose(ratio[:, 0, :], 0.0, atol=1e-12)                            # each session starts at base
        np.testing.assert_allclose(ratio, np.broadcast_to(expected[None, :, None], ratio.shape), atol=1e-9)


def test_trend(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries], xy: np.ndarray) -> None:
    arm = series["msynth_trend_shuffle"]
    t = sds.session_clock(block)
    expected = -0.75 * (t - t[0, 0]) / (t[-1, -1] - t[0, 0])                                   # [S, J]
    for muscle in arm.emg_names:
        ratio = _log2_ratio(block, arm, muscle, xy)
        np.testing.assert_allclose(ratio, np.broadcast_to(expected[..., None], ratio.shape), atol=1e-9)
        g = ratio[..., 0].reshape(-1)                                                          # clock order
        assert (np.diff(g) < 0).all()
        assert g[-1] == pytest.approx(-0.75)


def test_baseline(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries], xy: np.ndarray) -> None:
    arm = series["msynth_baseline_shuffle"]
    for muscle in arm.emg_names:
        ratio = _log2_ratio(block, arm, muscle, xy)
        b = ratio[:, 0, 0]                                                                     # [S]
        np.testing.assert_allclose(ratio, np.broadcast_to(b[:, None, None], ratio.shape), atol=1e-9)
        rows = arm.events[arm.events["muscle"] == muscle].sort_values("session")
        assert list(rows["session"]) == list(range(N_SESSIONS))
        np.testing.assert_allclose([json.loads(p)["log2_gain"] for p in rows["params"]], b, atol=1e-9)


# ---------------------------------------------------------------------------------------------------------------
# Local operations
# ---------------------------------------------------------------------------------------------------------------
def test_fast_events_reset_and_meet_min_effect(series: dict[str, sds.SyntheticSessionSeries], xy: np.ndarray) -> None:
    for name in ("swap_fast", "migration_fast"):
        arm = series[f"msynth_{name}_shuffle"]
        for muscle in arm.emg_names:
            signal = _signal(arm, muscle)
            rows = arm.events[arm.events["muscle"] == muscle]
            event_sessions = set(rows["session"])
            for s in range(N_SESSIONS):
                if s not in event_sessions:
                    np.testing.assert_allclose(signal[s], signal[s, :1].repeat(N_STIM, 0), rtol=0, atol=1e-12)
                    assert not arm.drifted[muscle][s].any()
            for _, ev in rows.iterrows():
                moved = sd.best_displacement(signal[ev["session"]], xy)
                assert moved == pytest.approx(ev["best_moved_electrodes"]) and moved >= 1.0
                assert isinstance(ev["territories"], tuple) and len(ev["territories"]) >= 2


def test_slow_events_meet_min_effect(series: dict[str, sds.SyntheticSessionSeries], xy: np.ndarray) -> None:
    for name in ("swap_slow", "migration_slow"):
        arm = series[f"msynth_{name}_shuffle"]
        for muscle in arm.emg_names:
            signal = _signal(arm, muscle).reshape(-1, SIDE * SIDE)                               # [S * J, E]
            ev = arm.events[arm.events["muscle"] == muscle]
            assert len(ev) == 1 and ev["session"].iloc[0] == -1
            moved = sd.best_displacement(signal, xy)
            assert moved >= 1.0 and moved == pytest.approx(ev["best_moved_electrodes"].iloc[0])


def test_swap_k2_equal_masses_at_crossing(xy: np.ndarray) -> None:
    centre = 32
    block = _block()
    block["conditions"]["swap_fast"].update(cross_range=[centre, centre], share=0.01, min_effect_electrodes=0.0,
                                            event_probability=1.0)
    arm = sds.build_series(block, SEED, conditions=["swap_fast"])["msynth_swap_fast_shuffle"]
    for muscle in arm.emg_names:
        draw = _base(block, muscle, xy)
        terr = sd.territory_of(draw, xy)
        signal = _signal(arm, muscle)
        rows = arm.events[arm.events["muscle"] == muscle]
        assert len(rows) == N_SESSIONS
        for _, ev in rows.iterrows():
            a, b = ev["territories"]
            at = signal[ev["session"], centre]                                                  # [E]
            assert at[terr == a].sum() == pytest.approx(at[terr == b].sum(), rel=1e-9)
            end = signal[ev["session"], -1]
            assert not np.isclose(end[terr == a].sum(), end[terr == b].sum())


def test_k_cycle_permutes_masses(block: dict[str, Any], xy: np.ndarray) -> None:
    draw = _base(block, "draw00", xy)
    mass = sd.territory_mass(draw, xy)
    chosen = np.flatnonzero(mass > 0)[:3]
    offsets, params = sds._swap_plan(draw, chosen, mass)
    after = np.bincount(sd.territory_of(draw, xy), weights=sd.evaluate(draw, xy, log2_gain=offsets),
                        minlength=draw.n_territories)
    np.testing.assert_allclose(after[chosen], mass[np.roll(chosen, -1)])
    assert params["cycle"] == [int(c) for c in chosen]


def _toy_draw() -> sd.G5Draw:
    """Two narrow peaks in a 2-territory map (left seed gain 1, right seed gain 4) on an 8 x 8 grid."""
    return sd.G5Draw(
        centres=np.array([[1.0, 1.0], [6.0, 6.0]]), sds=np.full((2, 2), 0.1), amps=np.array([1.0, 1.0]),
        rots=np.zeros(2), parents=np.array([[1.0, 1.0]]), background_amp=0.0, background_width=1.0,
        seeds=np.array([[1.0, 1.0], [6.0, 6.0]]), gain=np.array([1.0, 4.0]), silent=np.zeros(2, dtype=bool),
        scale=1.0,
    )


def test_peak_shift_evaluator_zero_shift_equals_evaluate(block: dict[str, Any], xy: np.ndarray) -> None:
    draw = _base(block, "draw00", xy)
    shifted = sd.evaluate_peak_shifts(draw, xy, np.zeros((3, draw.centres.shape[0], 2)))
    np.testing.assert_allclose(shifted, np.broadcast_to(sd.evaluate(draw, xy), shifted.shape), rtol=1e-14, atol=0)


def test_local_migration_is_local_and_borders_fixed() -> None:
    draw = _toy_draw()
    grid = sd.electrode_grid(8)
    shifts = np.zeros((1, 2, 2))
    shifts[0, 0] = [2.0, 2.0]                                                                  # peak 0 -> (3, 3)
    moved = sd.evaluate_peak_shifts(draw, grid, shifts)[0]                                     # [E]
    base = sd.evaluate(draw, grid)
    far = np.linalg.norm(grid - [1.0, 1.0], axis=1) > 4.0                                     # tails underflow to 0
    far &= np.linalg.norm(grid - [3.0, 3.0], axis=1) > 4.0
    np.testing.assert_array_equal(moved[far], base[far])                                       # outside reach: unchanged
    terr = sd.territory_of(draw, grid)
    # peak 0 lands on (3, 3), still in territory 0 (gain 1); push it across the border to (5, 5): territory 1, gain 4
    e33, e55 = 3 * 8 + 3, 5 * 8 + 5
    assert moved[e33] == pytest.approx(1.0)
    shifts[0, 0] = [4.0, 4.0]
    across = sd.evaluate_peak_shifts(draw, grid, shifts)[0]
    assert terr[e55] == 1 and across[e55] == pytest.approx(4.0)


def test_migration_plan_moves_toward_nearest_seed() -> None:
    draw = _toy_draw()
    spec = {"jump_log_mean": 0.0, "jump_log_sd": 0.0}                 # r = 1 exactly
    disp, params = sds._migration_plan(draw, np.array([0]), spec, np.random.default_rng(0))
    np.testing.assert_allclose(disp[0], np.array([1.0, 1.0]) / np.sqrt(2.0))
    np.testing.assert_array_equal(disp[1], 0.0)
    assert params["n_peaks_moved"] == 1


def test_fast_event_probability_and_forcing(block: dict[str, Any], xy: np.ndarray) -> None:
    n_sessions, n_stim = 200, 16
    spec = dict(block["conditions"]["swap_fast"], cross_range=[4, 12], width=4, min_effect_electrodes=0.0)
    clock = np.arange(n_sessions)[:, None] * 24.0 + np.arange(n_stim)[None, :] / n_stim
    draw = _base(block, "draw00", xy)
    _, events = sds._fast_local(draw, xy, spec, clock, np.random.default_rng(3))
    assert abs(len(events) - 0.5 * n_sessions) < 30                                           # ~4 SD of Binomial(200, .5)
    assert len({e["session"] for e in events}) == len(events)
    _, never = sds._fast_local(draw, xy, dict(spec, event_probability=0.0), clock, np.random.default_rng(3))
    assert never == []
    _, forced = sds._fast_local(draw, xy, dict(spec, event_probability=0.0, force_target_event=True), clock,
                                np.random.default_rng(3))
    assert [e["session"] for e in forced] == [n_sessions - 1] and json.loads(forced[0]["params"])["forced"]


def test_min_effect_drops_and_replaces_draws(block: dict[str, Any]) -> None:
    kept = sds.build_series(block, SEED, conditions=["swap_slow"])["msynth_swap_slow_shuffle"].emg_names
    feasible = [d for d, r in sds._condition_draws(block, SEED, "swap_slow", {}) if not isinstance(r, str)][:2]
    assert kept == tuple(f"draw{d:02d}" for d in feasible)
    strict = _block()
    strict["conditions"]["swap_slow"]["min_effect_electrodes"] = 100.0
    reasons = [r for _, r in sds._condition_draws(strict, SEED, "swap_slow", {})]
    assert all(isinstance(r, str) and ("min_effect" in r or "eligible" in r) for r in reasons)
    with pytest.raises(ValueError, match="kept 0 < n_draws"):
        sds.build_series(strict, SEED, conditions=["swap_slow"])


def test_unknown_condition_raises(block: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="unknown condition"):
        sds.build_series(block, SEED, conditions=["drift"])
