"""Synthetic drift v2, phase 1 (Step 18 Stage 1): multi-session generator of ``data/synthetic_drift_sessions.py``.

The ``generator`` and ``noise`` blocks come from the shipped v1 config; the series is cut to a 6 x 6 array, 72
stimulations and 4 sessions (durations and origins rescaled) so every test is fast. Contract:
``docs/synthetic_drift_v2_contract.md`` (2026-12-18).
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from pfns4neurostim.data import synthetic_drift as sd
from pfns4neurostim.data import synthetic_drift_sessions as sds
from pfns4neurostim.seeding import rng_for

REPO = Path(__file__).resolve().parents[2]
V1_CONFIG = REPO / "configs" / "experiment" / "drift_forecast_synthetic.yaml"
SEED = 11
SIDE = 6
N_STIM = 72
N_SESSIONS = 4
HORIZON = 8
N_DRAWS = 4
LOCAL = ("swap", "migration")


def _block(**changes: Any) -> dict[str, Any]:
    """A small ``synthetic_sessions:`` block (contract section 2, rescaled to 72 stimulations and 4 sessions)."""
    with open(V1_CONFIG, "r", encoding="utf-8") as handle:
        v1 = yaml.safe_load(handle)["synthetic"]
    local = {"share": 0.3333333333, "min_territories": 2, "event_rate": 0.5, "duration_range": [2, 128],
             "origin_u_range": [0.05, 1.0], "origin_overshoot": 1.25, "min_effect_electrodes": 1.0,
             "activation_floor": 0.4, "event_tries": 16}
    block = {
        "n_draws": N_DRAWS, "max_draws": 80, "n_sessions": N_SESSIONS, "session_length": N_STIM,
        "n_electrodes_side": SIDE, "drifted_rtol": 1e-3, "protocols": ["shuffle"], "origin_range": [8, 60],
        "horizon": HORIZON, "control_share": 0.5, "control_duration_range": [2, 8], "target_sessions": [N_SESSIONS - 1],
        "generator": copy.deepcopy(v1["generator"]), "noise": copy.deepcopy(v1["noise"]),
        "conditions": {
            "null": {"type": "null"},
            "swap": {"type": "swap", **local},
            "migration": {"type": "local_migration", **local, "jump_log_mean": 0.871, "jump_log_sd": 0.592,
                          "direction_neighbours": 3, "exit_share": 0.075},
            "fatigue": {"type": "fatigue", "depth_log2": 0.5, "sd_log2": 0.25, "tau_range": [5, 80]},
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


def _events(arm: sds.SyntheticSessionSeries, muscle: str) -> list[dict[str, Any]]:
    """A muscle's events in time order, params decoded."""
    rows = arm.events[arm.events["muscle"] == muscle].sort_values("onset")
    return [{**row, "params": json.loads(row["params"])} for row in rows.to_dict("records")]


def _tau0(arm: sds.SyntheticSessionSeries, muscle: str, session: int = N_SESSIONS - 1) -> int:
    return session * N_STIM + arm.origins[muscle][session]


def _ctx(time: np.ndarray, j0: int, control: bool, horizon: int, durations: tuple[float, float]) -> sds.PatientContext:
    """A single-target context on the last session (phase 1)."""
    return sds.PatientContext(time, (time.shape[0] - 1,), (j0,), (control,), horizon, durations)


# ---------------------------------------------------------------------------------------------------------------
# Validation and small API
# ---------------------------------------------------------------------------------------------------------------
def test_valid_block_passes(block: dict[str, Any]) -> None:
    sds.validate_sessions_block(block)
    sds.validate_sessions_block(_block(origin_range=[8, N_STIM - HORIZON]))          # the last admissible origin


@pytest.mark.parametrize("mutate", [
    lambda b: b.update(extra=1),
    lambda b: b.pop("horizon"),
    lambda b: b.pop("control_duration_range"),
    lambda b: b.update(session_spacing_hours=24.0),                                       # the clock is gone
    lambda b: b["conditions"]["swap"].update(typo=1),
    lambda b: b["conditions"]["swap"].pop("event_tries"),
    lambda b: b["conditions"]["swap"].update(exit_share=0.1),                            # migration-only key
    lambda b: b["conditions"]["migration"].pop("direction_neighbours"),
    lambda b: b["conditions"]["swap"].update(speed="fast"),                              # the speeds are gone
    lambda b: b["conditions"]["fatigue"].update(share=0.3),
    lambda b: b["conditions"].update(bad={"type": "gain"}),
    lambda b: b["conditions"].update({None: {"type": "null"}}),
    lambda b: b.update(origin_range=[8, N_STIM - HORIZON + 1]),                         # origin + horizon > J
    lambda b: b.update(origin_range=[30, 20]),
    lambda b: b.update(origin_range=[8.0, 60]),
    lambda b: b.update(horizon=0),
    lambda b: b.update(control_share=1.5),
    lambda b: b.update(control_duration_range=[0, 8]),
    lambda b: b["conditions"]["swap"].update(duration_range=[0, 128]),
    lambda b: b["conditions"]["swap"].update(duration_range=[128, 2]),
    lambda b: b["conditions"]["swap"].update(event_rate=0.0),
    lambda b: b["conditions"]["swap"].update(event_rate=10.0),                           # mean gap J / rate - E[D] < 0
    lambda b: b["conditions"]["swap"].update(origin_overshoot=0.0),
    lambda b: b["conditions"]["swap"].update(origin_u_range=[-0.1, 1.0]),
    lambda b: b["conditions"]["swap"].update(min_territories=1),
    lambda b: b["conditions"]["swap"].update(activation_floor=-0.1),
    lambda b: b["conditions"]["swap"].update(event_tries=0),
    lambda b: b["conditions"]["migration"].update(exit_share=1.5),
    lambda b: b["conditions"]["migration"].update(direction_neighbours=0),
    lambda b: b["conditions"]["migration"].update(jump_log_sd=float("nan")),
    lambda b: b["conditions"]["fatigue"].update(tau_range=[0, 80]),
    lambda b: b["conditions"]["fatigue"].update(tau_range=[80, 5]),
    lambda b: b["conditions"]["fatigue"].update(sd_log2=-0.1),
    lambda b: b["conditions"]["fatigue"].update(tau_stimulations=20),                     # the fixed rate is gone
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
    assert sds.condition_of("msynth_swap_shuffle", block) == "swap"
    with pytest.raises(ValueError):
        sds.condition_of("synth_swap_shuffle", block)
    cell = sds.condition_block(block, "trend")
    assert set(cell) == {"generator", "noise", "n_sessions", "session_length", "n_electrodes_side", "drifted_rtol",
                         "origin_range", "horizon", "control_share", "control_duration_range", "target_sessions",
                         "condition"}
    assert cell["condition"] == {"trend": block["conditions"]["trend"]}
    assert sds.COHORT == "synthetic-drift-sessions-2026-12-18"


def test_session_time(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries]) -> None:
    tau = sds.session_time(block)
    assert tau.shape == (N_SESSIONS, N_STIM) and tau.dtype == float
    assert tau[2, 40] == 2 * N_STIM + 40
    trials = series["msynth_null_shuffle"].trials
    np.testing.assert_array_equal(trials["t"], trials["session"] * N_STIM + trials["j"])
    assert list(trials.columns) == ["muscle", "session", "j", "t", "electrode", "p0", "p1", "y", "mu"]


def test_ramp_shape() -> None:
    tau = np.arange(0, 40, dtype=float)
    c = sds.ramp_progress(tau, 10.0, 20.0)
    assert (c[tau <= 10] == 0.0).all() and (c[tau >= 30] == 1.0).all()                  # finite support, exact
    inside = (tau > 10) & (tau < 30)
    assert ((c[inside] > 0.0) & (c[inside] < 1.0)).all() and (np.diff(c) >= 0).all()
    assert c[20] == pytest.approx(0.5)
    np.testing.assert_allclose(c[inside], 0.5 * (1 - np.cos(np.pi * (tau[inside] - 10) / 20)))
    np.testing.assert_allclose(c[10:31] + c[30:9:-1], 1.0)                               # half-cosine symmetry


def test_is_control_positions() -> None:
    assert [p for p in range(20) if sds.is_control(p, 0, 1, 0.1)] == [9, 19]              # phase 1 rule
    assert [p for p in range(4) if sds.is_control(p, 0, 1, 0.5)] == [1, 3]
    assert not any(sds.is_control(p, 0, 1, 0.0) for p in range(20))
    pairs = {t: [p for p in range(20) if sds.is_control(p, t, 4, 0.1)] for t in range(4)}  # phase 2: 4 targets
    assert all(len(v) == 2 for v in pairs.values())                                         # 10 % per target session
    flat = [p for v in pairs.values() for p in v]
    assert len(set(flat)) == 8                                                               # each from other patients
    assert pairs[0] == [9, 19]                                                               # target 0 = phase 1 rule


# ---------------------------------------------------------------------------------------------------------------
# Series-wide invariants
# ---------------------------------------------------------------------------------------------------------------
def test_determinism(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries]) -> None:
    again = sds.build_series(block, SEED, conditions=["migration", "baseline"])
    for implant in again:
        assert again[implant].trials.equals(series[implant].trials)
        assert again[implant].events.equals(series[implant].events)
        assert again[implant].origins == series[implant].origins
    other = sds.build_series(block, SEED + 1, conditions=["baseline"])["msynth_baseline_shuffle"]
    assert not np.allclose(other.trials["y"], series["msynth_baseline_shuffle"].trials["y"])


def test_prefix_is_stable(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries]) -> None:
    small = sds.build_series(_block(n_draws=2), SEED, conditions=["swap"])["msynth_swap_shuffle"]
    full = series["msynth_swap_shuffle"]
    assert small.emg_names == full.emg_names[:2]
    for muscle in small.emg_names:
        np.testing.assert_array_equal(small.truth[muscle], full.truth[muscle])
        assert small.controls[muscle] == full.controls[muscle]


def test_every_arm_has_n_draws_and_mu_is_truth(series: dict[str, sds.SyntheticSessionSeries]) -> None:
    assert len(series) == 6
    for arm in series.values():
        assert len(arm.emg_names) == N_DRAWS
        assert set(arm.origins) == set(arm.controls) == set(arm.target_changed) == set(arm.emg_names)
        for muscle in arm.emg_names:
            assert set(arm.origins[muscle]) == set(arm.controls[muscle]) == {N_SESSIONS - 1}
        for muscle, frame in arm.trials.groupby("muscle"):
            truth = arm.truth[muscle]
            assert truth.shape == (N_SESSIONS, N_STIM, SIDE * SIDE) and truth.dtype == np.float64
            np.testing.assert_array_equal(frame["mu"], truth[frame["session"], frame["j"], frame["electrode"]])
            assert (frame["y"] > 0).all()
            counts = frame.groupby(["session", "electrode"]).size()                     # shuffle: equal counts
            assert (counts == N_STIM // (SIDE * SIDE)).all()


def test_base_maps_equal_v1_draws(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries],
                                  xy: np.ndarray) -> None:
    arm = series["msynth_null_shuffle"]
    for muscle in arm.emg_names:
        base = sd.evaluate(_base(block, muscle, xy), xy)
        np.testing.assert_array_equal(arm.truth[muscle], np.broadcast_to(arm.noise.mean(base), arm.truth[muscle].shape))
        assert not arm.drifted[muscle].any() and not arm.target_changed[muscle][N_SESSIONS - 1].any()
    assert arm.events.empty and list(arm.events.columns) == list(sds._EVENT_COLUMNS)


def test_drifted_matches_definition(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries],
                                    xy: np.ndarray) -> None:
    for implant, arm in series.items():
        scope = sds.CONDITION_TYPES[block["conditions"][sds.condition_of(implant, block)]["type"]].scope
        for muscle in arm.emg_names:
            if scope == "global":
                assert arm.drifted[muscle].all() and arm.target_changed[muscle][N_SESSIONS - 1].all()
                continue
            base = sd.evaluate(_base(block, muscle, xy), xy)                                   # [E]
            dev = np.abs(_signal(arm, muscle) - base).max(axis=1)                              # [S, E]
            np.testing.assert_array_equal(arm.drifted[muscle], dev > block["drifted_rtol"] * base + 1e-12)


def test_origins_matched_across_conditions(block: dict[str, Any],
                                           series: dict[str, sds.SyntheticSessionSeries]) -> None:
    seen: dict[str, int] = {}
    for arm in series.values():
        for muscle, origins in arm.origins.items():
            assert origins == sds.patient_origins(block, SEED, int(muscle[4:]))
            j0 = origins[N_SESSIONS - 1]
            assert 8 <= j0 <= 60 and isinstance(j0, int)
            assert seen.setdefault(muscle, j0) == j0
    assert len({sds.patient_origins(block, SEED, d)[N_SESSIONS - 1] for d in range(40)}) > 10   # vary across patients


def test_controls_by_kept_position(series: dict[str, sds.SyntheticSessionSeries]) -> None:
    for name, arm in series.items():
        flags = [arm.controls[m][N_SESSIONS - 1] for m in arm.emg_names]
        if any(name == f"msynth_{c}_shuffle" for c in LOCAL):
            assert flags == [sds.is_control(p, 0, 1, 0.5) for p in range(N_DRAWS)]
            assert sum(flags) == math.floor(N_DRAWS * 0.5)
        else:
            assert not any(flags)


# ---------------------------------------------------------------------------------------------------------------
# Global operations
# ---------------------------------------------------------------------------------------------------------------
def _log2_ratio(block: dict[str, Any], arm: sds.SyntheticSessionSeries, muscle: str, xy: np.ndarray) -> np.ndarray:
    base = sd.evaluate(_base(block, muscle, xy), xy)                                           # [E]
    return np.log2(_signal(arm, muscle) / base)                                                # [S, J, E]


def test_fatigue_level_and_rate_per_session(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries],
                                            xy: np.ndarray) -> None:
    arm = series["msynth_fatigue_shuffle"]
    j = np.arange(N_STIM)
    for muscle in arm.emg_names:
        ratio = _log2_ratio(block, arm, muscle, xy)                                            # [S, J, E]
        rows = _events(arm, muscle)
        assert [(r["kind"], r["onset"]) for r in rows] == [("fatigue", s * N_STIM) for s in range(N_SESSIONS)]
        level = np.array([r["params"]["log2_gain"] for r in rows])                             # [S]
        tau = np.array([r["params"]["tau_stimulations"] for r in rows])                        # [S]
        assert len(set(level)) == len(set(tau)) == N_SESSIONS                                  # both redrawn every session
        assert (tau >= 5.0).all() and (tau <= 80.0).all()
        np.testing.assert_allclose(ratio[:, 0, :], np.broadcast_to(level[:, None], ratio[:, 0, :].shape), atol=1e-9)
        expected = level[:, None] - 0.5 * (1.0 - np.exp(-j[None, :] / tau[:, None]))           # [S, J]
        np.testing.assert_allclose(ratio, np.broadcast_to(expected[..., None], ratio.shape), atol=1e-9)


def test_trend_endpoints(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries], xy: np.ndarray) -> None:
    arm = series["msynth_trend_shuffle"]
    tau = sds.session_time(block)
    expected = -0.75 * tau / tau[-1, -1]                                                       # [S, J]
    for muscle in arm.emg_names:
        ratio = _log2_ratio(block, arm, muscle, xy)
        np.testing.assert_allclose(ratio, np.broadcast_to(expected[..., None], ratio.shape), atol=1e-9)
        g = ratio[..., 0].reshape(-1)                                                          # tau order
        assert g[0] == pytest.approx(0.0, abs=1e-12) and g[-1] == pytest.approx(-0.75)
        assert (np.diff(g) < 0).all()                                                          # continuous across sessions


def test_baseline_per_session(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries],
                              xy: np.ndarray) -> None:
    arm = series["msynth_baseline_shuffle"]
    for muscle in arm.emg_names:
        ratio = _log2_ratio(block, arm, muscle, xy)
        b = ratio[:, 0, 0]                                                                     # [S]
        np.testing.assert_allclose(ratio, np.broadcast_to(b[:, None, None], ratio.shape), atol=1e-9)
        assert len(np.unique(np.round(b, 9))) == N_SESSIONS                                   # redrawn every session
        rows = _events(arm, muscle)
        assert [r["onset"] for r in rows] == [s * N_STIM for s in range(N_SESSIONS)]
        np.testing.assert_allclose([r["params"]["log2_gain"] for r in rows], b, atol=1e-9)


# ---------------------------------------------------------------------------------------------------------------
# Local operations: timing
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", LOCAL)
def test_events_sequential_and_target_last(series: dict[str, sds.SyntheticSessionSeries], name: str) -> None:
    arm = series[f"msynth_{name}_shuffle"]
    assert set(arm.events.columns) == set(sds._EVENT_COLUMNS)
    for muscle in arm.emg_names:
        rows = _events(arm, muscle)
        assert [r["is_target"] for r in rows] == [False] * (len(rows) - 1) + [True]
        assert rows[0]["onset"] >= 0.0
        for prev, nxt in zip(rows[:-1], rows[1:]):
            assert prev["onset"] + prev["duration"] <= nxt["onset"]                          # never overlap
        assert float(rows[-1]["onset"]).is_integer()


@pytest.mark.parametrize("name", LOCAL)
def test_target_onset_rule(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries], name: str) -> None:
    arm = series[f"msynth_{name}_shuffle"]
    for muscle in arm.emg_names:
        target = _events(arm, muscle)[-1]
        tau0 = _tau0(arm, muscle)
        if arm.controls[muscle][N_SESSIONS - 1]:
            assert tau0 <= target["onset"] < tau0 + HORIZON                                   # inside the horizon
            assert 2.0 <= target["duration"] <= 8.0
            assert target["params"]["control_offset"] == target["onset"] - tau0
        else:
            u = target["params"]["u"]
            assert 0.05 <= u <= 1.0 and target["onset"] < tau0                                # onset before j0
            assert target["onset"] == math.floor(tau0 - u * 1.25 * target["duration"])
            assert 2.0 <= target["duration"] <= 128.0
            assert sds.ramp_progress(np.array([tau0]), target["onset"], target["duration"])[0] > 0.0


def test_target_timing_distribution() -> None:
    spec = dict(_block()["conditions"]["swap"], duration_range=[8, 1920])                   # the contract's full scale
    time = np.arange(17 * 960, dtype=float).reshape(17, 960)
    rng = np.random.default_rng(0)
    complete = []
    for _ in range(2000):
        ctx = _ctx(time, int(rng.integers(64, 897)), False, 64, (8.0, 64.0))
        onset, duration, _ = sds._target_timing(spec, ctx, 0, 0.0, rng)
        c = float(sds.ramp_progress(np.array([ctx.tau0(0)]), onset, duration)[0])
        assert 0 <= onset < ctx.tau0(0) and c > 0.0
        complete.append(c == 1.0)
    assert abs(np.mean(complete) - 0.2 / 0.95) < 0.04                                        # P(u * 1.25 >= 1)


def test_target_onset_infeasible_raises() -> None:
    spec = dict(_block()["conditions"]["swap"], duration_range=[1000, 1000], event_tries=3)
    ctx = _ctx(np.arange(2 * 72, dtype=float).reshape(2, 72), 10, False, 8, (2.0, 8.0))
    with pytest.raises(sd.InfeasibleDraw, match="target onset < 0"):
        sds._target_timing(spec, ctx, 0, 0.0, np.random.default_rng(0))


def test_renewal_rate_and_sequence() -> None:
    spec = dict(_block()["conditions"]["swap"], duration_range=[8, 1920], event_rate=0.5)
    timings = sds._past_timings(spec, 0.0, 3_000_000, 960, np.random.default_rng(1))
    rate = len(timings) / (3_000_000 / 960)
    assert abs(rate - 0.5) < 0.03
    ends = [o + d for o, d in timings]
    assert all(e <= o for e, (o, _) in zip(ends[:-1], timings[1:])) and ends[-1] <= 3_000_000


# ---------------------------------------------------------------------------------------------------------------
# Local operations: effects
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["swap", "local_migration"])
def test_ramp_persists_across_session_boundary(block: dict[str, Any], xy: np.ndarray, kind: str) -> None:
    draw = _base(block, "draw01", xy)
    time = np.arange(3 * N_STIM, dtype=float).reshape(3, N_STIM)
    onset, duration = N_STIM - 10.0, 20.0                                                     # spans sessions 0 -> 1
    if kind == "swap":
        delta = np.zeros(draw.n_territories)
        delta[: 2] = [1.0, -1.0]
        full = sd.evaluate(draw, xy, log2_gain=delta)
    else:
        delta = np.full_like(draw.centres, 0.7)
        full = sd.evaluate_peak_shifts(draw, xy, delta[None])[0]
    signal = sds._local_signal(draw, xy, kind, time, [(onset, duration)], [delta]).reshape(-1, xy.shape[0])
    base = sd.evaluate(draw, xy)
    np.testing.assert_allclose(signal[: int(onset) + 1], np.broadcast_to(base, (int(onset) + 1, base.size)), rtol=1e-12)
    np.testing.assert_allclose(signal[int(onset + duration):],
                               np.broadcast_to(full, (signal.shape[0] - int(onset + duration), base.size)), rtol=1e-12)
    # the transition continues at the next session's start: tau = J is mid-ramp, not reset to base
    c = sds.ramp_progress(np.array([N_STIM]), onset, duration)[0]
    assert 0.0 < c < 1.0
    assert not np.allclose(signal[N_STIM], base) and not np.allclose(signal[N_STIM], full)


@pytest.mark.parametrize("name", LOCAL)
def test_effects_persist_between_events(series: dict[str, sds.SyntheticSessionSeries], name: str) -> None:
    arm = series[f"msynth_{name}_shuffle"]
    for muscle in arm.emg_names:
        flat = _signal(arm, muscle).reshape(-1, SIDE * SIDE)                                  # [T, E]
        rows = _events(arm, muscle)
        bounds = [math.ceil(r["onset"] + r["duration"]) for r in rows]
        starts = [math.floor(r["onset"]) for r in rows[1:]] + [flat.shape[0] - 1]
        for done, nxt in zip(bounds, starts):
            if done < nxt:                                                                     # a still stretch
                np.testing.assert_allclose(flat[done: nxt + 1], np.broadcast_to(flat[done], (nxt + 1 - done, flat.shape[1])),
                                           rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", LOCAL)
def test_acceptance_rules_hold(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries], xy: np.ndarray,
                               name: str) -> None:
    arm = series[f"msynth_{name}_shuffle"]
    for muscle in arm.emg_names:
        flat = _signal(arm, muscle).reshape(-1, SIDE * SIDE)                                  # [T, E]
        base_max = sd.evaluate(_base(block, muscle, xy), xy).max()
        rows = _events(arm, muscle)
        prev_end = 0.0
        for row in rows:
            assert row["max_ratio"] >= 0.4                                                    # every event
            if row["is_target"]:                                                               # minimum effect: target only
                assert row["best_moved_electrodes"] >= 1.0
            before, after = math.floor(row["onset"]), math.ceil(row["onset"] + row["duration"])
            if before >= prev_end and after < flat.shape[0]:
                moved = sd.best_displacement(np.stack([flat[before], flat[after]]), xy)
                assert moved == pytest.approx(row["best_moved_electrodes"])
                assert flat[after].max() / base_max == pytest.approx(row["max_ratio"], rel=1e-9)
            prev_end = row["onset"] + row["duration"]


def test_swap_cycles_current_masses(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries],
                                    xy: np.ndarray) -> None:
    arm = series["msynth_swap_shuffle"]
    for muscle in arm.emg_names:
        draw = _base(block, muscle, xy)
        offsets = np.zeros(draw.n_territories)
        for row in _events(arm, muscle):
            cycle = np.array(row["params"]["cycle"])
            assert tuple(cycle) == row["territories"] and len(cycle) >= 2
            before = sd.territory_mass(replace(draw, gain=draw.gain * np.exp2(offsets)), xy)
            offsets[cycle] += row["params"]["offsets_log2"]
            after = sd.territory_mass(replace(draw, gain=draw.gain * np.exp2(offsets)), xy)
            np.testing.assert_allclose(after[cycle], before[np.roll(cycle, -1)], rtol=1e-9)


def _replay_migration(block: dict[str, Any], arm: sds.SyntheticSessionSeries, muscle: str,
                      xy: np.ndarray) -> list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]]:
    """Replay a muscle's migration events: (row, owned mask, positions before, positions after) per event."""
    draw = _base(block, muscle, xy)
    owner = sd.peak_territory(draw)
    dist = np.linalg.norm(draw.seeds[:, None] - draw.seeds[None], axis=-1)
    np.fill_diagonal(dist, np.inf)
    position = draw.centres.copy()
    out = []
    for row in _events(arm, muscle):
        p = row["params"]
        after = position.copy()
        for terr, r, direction, target in zip(row["territories"], p["jumps"], p["directions"], p["targets"]):
            assert target in np.argsort(dist[terr], kind="stable")[:3]                       # one of 3 nearest seeds
            owned = owner == terr
            if direction is None:
                assert not owned.any()
                continue
            toward = draw.seeds[target] - position[owned].mean(axis=0)                         # from the current centroid
            np.testing.assert_allclose(direction, toward / np.linalg.norm(toward), atol=1e-12)
            after[owned] += r * np.asarray(direction)
        out.append((row, np.isin(owner, row["territories"]), position, after))
        position = after
    return out


def _outside(position: np.ndarray) -> np.ndarray:
    low, high = -0.5, SIDE - 0.5
    excess = np.maximum(low - position, 0.0) + np.maximum(position - high, 0.0)
    return np.linalg.norm(excess, axis=1)


@pytest.mark.parametrize("exit_share", [0.0, 1.0])
def test_migration_exit_rule(xy: np.ndarray, exit_share: float) -> None:
    block = _block(n_draws=3)
    block["conditions"]["migration"]["exit_share"] = exit_share
    arm = sds.build_series(block, SEED, conditions=["migration"])["msynth_migration_shuffle"]
    realised = 0
    for muscle in arm.emg_names:
        for row, moved, before, after in _replay_migration(block, arm, muscle, xy):
            p = row["params"]
            pushed = bool((_outside(after[moved]) > _outside(before[moved])).any())
            assert p["exit"] is bool(exit_share) and p["exit_realised"] is pushed
            assert p["n_off_array"] == int((_outside(after) > 0).sum())
            if exit_share == 0.0:
                assert not pushed                                                              # never further out
            else:
                realised += pushed
                if not pushed:                                                                 # fallback: 16 tries used
                    assert row["tries"] == 16 and p["failed_tries"].get("no_exit", 0) >= 1
    if exit_share == 1.0:
        assert realised > 0


def test_migration_directions_replay(block: dict[str, Any], series: dict[str, sds.SyntheticSessionSeries],
                                    xy: np.ndarray) -> None:
    arm = series["msynth_migration_shuffle"]
    for muscle in arm.emg_names:
        assert _replay_migration(block, arm, muscle, xy)


@pytest.mark.parametrize("name", LOCAL)
def test_target_changed_definition(series: dict[str, sds.SyntheticSessionSeries], name: str) -> None:
    arm = series[f"msynth_{name}_shuffle"]
    for muscle in arm.emg_names:
        flat = _signal(arm, muscle).reshape(-1, SIDE * SIDE)
        onset = int(_events(arm, muscle)[-1]["onset"])
        end = _tau0(arm, muscle) + HORIZON - 1
        expected = np.abs(flat[end] - flat[onset]) > 1e-3 * flat[onset]
        np.testing.assert_array_equal(arm.target_changed[muscle][N_SESSIONS - 1], expected)
        if onset < end:
            assert arm.target_changed[muscle][N_SESSIONS - 1].any() or not arm.controls[muscle][N_SESSIONS - 1]


def test_activation_floor_drops_every_draw() -> None:
    strict = _block(n_draws=1, max_draws=3)
    strict["conditions"]["swap"].update(activation_floor=50.0, min_effect_electrodes=0.0)   # only the floor can fail
    reasons = [sds._realise_draw(strict, SEED, "swap", d, {}, (False,)) for d in range(3)]
    assert all(isinstance(r, str) and ("'activation_floor': 16" in r or "eligible" in r) for r in reasons)
    assert any("activation_floor" in r for r in reasons)
    with pytest.raises(ValueError, match="kept 0 < n_draws"):
        sds.build_series(strict, SEED, conditions=["swap"])


def test_min_effect_drops_and_replaces_draws(block: dict[str, Any],
                                             series: dict[str, sds.SyntheticSessionSeries]) -> None:
    kept: list[int] = []
    for d in range(block["max_draws"]):
        if not isinstance(sds._realise_draw(block, SEED, "migration", d, {}, (sds.is_control(len(kept), 0, 1, 0.5),)),
                          str):
            kept.append(d)
        if len(kept) == N_DRAWS:
            break
    assert series["msynth_migration_shuffle"].emg_names == tuple(f"draw{d:02d}" for d in kept)
    strict = _block(n_draws=1, max_draws=3)
    strict["conditions"]["migration"]["min_effect_electrodes"] = 100.0
    reasons = [sds._realise_draw(strict, SEED, "migration", d, {}, (False,)) for d in range(3)]
    assert all(isinstance(r, str) and ("min_effect" in r or "eligible" in r) for r in reasons)
    assert all("past event" not in r for r in reasons if isinstance(r, str))   # minimum effect gates the target only


def test_past_events_skip_the_minimum_effect(series: dict[str, sds.SyntheticSessionSeries]) -> None:
    events = pd.concat([series[f"msynth_{name}_shuffle"].events for name in LOCAL])
    past = events[~events["is_target"].astype(bool)]
    assert (past["best_moved_electrodes"] < 1.0).any()    # some accepted past events leave the best electrode in place


def test_unknown_condition_raises(block: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="unknown condition"):
        sds.build_series(block, SEED, conditions=["drift"])


# ---------------------------------------------------------------------------------------------------------------
# Several target sessions (phase 2 snapshots, 2026-12-20)
# ---------------------------------------------------------------------------------------------------------------
MULTI = (1, 3)


@pytest.fixture(scope="module")
def multi() -> dict[str, sds.SyntheticSessionSeries]:
    return sds.build_series(_block(target_sessions=list(MULTI)), SEED, conditions=["null", "swap", "migration", "trend"])


@pytest.mark.parametrize("bad", [[], [3, 1], [1, 1], [0, 4], [-1], [1.0], [True], 3])
def test_target_sessions_validated(bad: Any) -> None:
    with pytest.raises(ValueError, match="target_sessions"):
        sds.validate_sessions_block(_block(target_sessions=bad))


def test_more_targets_than_the_control_period_raise() -> None:
    with pytest.raises(ValueError, match="control rule"):
        sds.validate_sessions_block(_block(target_sessions=[1, 2, 3]))                     # control_share 0.5: P = 2


def test_multi_origins_and_controls(multi: dict[str, sds.SyntheticSessionSeries]) -> None:
    block = _block(target_sessions=list(MULTI))
    for name, arm in multi.items():
        local = any(name == f"msynth_{c}_shuffle" for c in LOCAL)
        for p, muscle in enumerate(arm.emg_names):
            origins = arm.origins[muscle]
            assert origins == sds.patient_origins(block, SEED, int(muscle[4:])) and set(origins) == set(MULTI)
            assert arm.controls[muscle] == {s: local and sds.is_control(p, t, len(MULTI), 0.5)
                                            for t, s in enumerate(MULTI)}
            assert set(arm.target_changed[muscle]) == set(MULTI)
    first = {m: sds.patient_origins(_block(), SEED, int(m[4:]))[N_SESSIONS - 1] for m in multi["msynth_null_shuffle"].emg_names}
    assert all(multi["msynth_null_shuffle"].origins[m][MULTI[0]] == j0 for m, j0 in first.items())  # same first draw


@pytest.mark.parametrize("name", LOCAL)
def test_multi_one_target_event_per_session(multi: dict[str, sds.SyntheticSessionSeries], name: str) -> None:
    arm = multi[f"msynth_{name}_shuffle"]
    for muscle in arm.emg_names:
        rows = _events(arm, muscle)
        targets = [r for r in rows if r["is_target"]]
        assert [r["target_session"] for r in targets] == list(MULTI)
        assert all(pd.isna(r["target_session"]) for r in rows if not r["is_target"])
        assert rows[-1]["is_target"]                                                         # nothing after the last
        for prev, nxt in zip(rows[:-1], rows[1:]):
            assert prev["onset"] + prev["duration"] <= nxt["onset"]                          # never overlap
        for k, (session, target) in enumerate(zip(MULTI, targets)):
            tau0 = _tau0(arm, muscle, session)
            if arm.controls[muscle][session]:
                assert tau0 <= target["onset"] < tau0 + HORIZON
            else:
                assert target["onset"] < tau0 and sds.ramp_progress(np.array([tau0]), target["onset"],
                                                                    target["duration"])[0] > 0.0
            if k:                                                                            # after the previous horizon
                assert target["onset"] >= _tau0(arm, muscle, MULTI[k - 1]) + HORIZON
                later = [r for r in rows if not r["is_target"] and r["onset"] < target["onset"]
                         and r["onset"] > targets[k - 1]["onset"]]
                assert all(r["onset"] >= _tau0(arm, muscle, MULTI[k - 1]) + HORIZON for r in later)


@pytest.mark.parametrize("name", LOCAL)
def test_multi_target_changed_definition(multi: dict[str, sds.SyntheticSessionSeries], name: str) -> None:
    arm = multi[f"msynth_{name}_shuffle"]
    for muscle in arm.emg_names:
        flat = _signal(arm, muscle).reshape(-1, SIDE * SIDE)
        targets = [r for r in _events(arm, muscle) if r["is_target"]]
        for session, target in zip(MULTI, targets):
            onset, end = int(target["onset"]), _tau0(arm, muscle, session) + HORIZON - 1
            expected = np.abs(flat[end] - flat[onset]) > 1e-3 * flat[onset]
            np.testing.assert_array_equal(arm.target_changed[muscle][session], expected)


def test_multi_global_and_null_flags(multi: dict[str, sds.SyntheticSessionSeries]) -> None:
    for muscle in multi["msynth_null_shuffle"].emg_names:
        assert not any(v.any() for v in multi["msynth_null_shuffle"].target_changed[muscle].values())
    for muscle in multi["msynth_trend_shuffle"].emg_names:
        assert all(v.all() for v in multi["msynth_trend_shuffle"].target_changed[muscle].values())
