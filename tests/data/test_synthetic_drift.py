"""Synthetic drift benchmark (Hyp E, Step 16): G5 generator, noise model, scenarios, delivery protocols, sessions.

Every test uses the shipped A3 config's ``synthetic:`` block (cut to a short session), so the config is validated too;
nothing needs recorded data.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from scipy.stats import spearmanr

from pfns4neurostim.data import synthetic_drift as sd
from pfns4neurostim.seeding import rng_for

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "experiment" / "drift_synthetic_noise_a3.yaml"
SEED = 7
N_STIM = 192                      # three 64-electrode blocks
N_ELEC = 64
T_MID = 96


def _block(**changes: Any) -> dict[str, Any]:
    """The shipped ``synthetic:`` block cut to a 192-stimulation session and 6 draws, with top-level overrides."""
    with open(CONFIG, "r", encoding="utf-8") as handle:
        block = yaml.safe_load(handle)["synthetic"]
    block.update(n_draws=6, session_length=N_STIM)
    block["scenarios"]["gain"].update(t_mid=T_MID, width=48)
    block["scenarios"]["migration"].update(t_jump=T_MID, walk_every=32)
    block["scenarios"]["swap_fast"].update(t_cross=T_MID, width=16)
    block["scenarios"]["swap_slow"].update(t_cross=T_MID, width=96)
    block.update(changes)
    return block


@pytest.fixture(scope="module")
def block() -> dict[str, Any]:
    return _block()


@pytest.fixture(scope="module")
def sessions(block: dict[str, Any]) -> dict[str, sd.SyntheticDriftSession]:
    return sd.build_sessions(block, SEED)


@pytest.fixture(scope="module")
def xy() -> np.ndarray:
    return sd.electrode_grid(8)


def _draw(block: dict[str, Any], index: int, xy: np.ndarray, **generator: Any) -> sd.G5Draw:
    params = sd.G5Params.from_config({**block["generator"], **generator})
    return sd.draw_g5(params, rng_for("drift_synthetic_map", index, base_seed=SEED), xy)


def _signal(name: str, block: dict[str, Any], draw: sd.G5Draw, xy: np.ndarray, index: int = 0,
            **controls: Any) -> np.ndarray:
    spec = {**block["scenarios"][name], **controls}
    return sd.SCENARIOS[spec["type"]](draw, xy, spec, N_STIM, rng_for("scenario", name, index, base_seed=SEED))


# ---------------------------------------------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------------------------------------------
def test_grid_is_the_spinal_8x8_integer_grid(xy: np.ndarray) -> None:
    assert xy.shape == (64, 2)
    assert set(np.unique(xy[:, 0])) == set(range(8)) == set(np.unique(xy[:, 1]))


def test_same_seed_same_draw(block: dict[str, Any], xy: np.ndarray) -> None:
    a, b, c = _draw(block, 3, xy), _draw(block, 3, xy), _draw(block, 4, xy)
    for field in ("centres", "sds", "amps", "rots", "parents", "seeds", "gain", "silent"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    assert a.scale == b.scale
    assert not np.array_equal(a.centres, c.centres) or a.centres.shape != c.centres.shape
    np.testing.assert_array_equal(sd.evaluate(a, xy), sd.evaluate(b, xy))


def test_top_electrodes_of_the_base_map_average_one(block: dict[str, Any], xy: np.ndarray) -> None:
    n = block["generator"]["top_level_electrodes"]
    for index in range(5):
        mu = sd.evaluate(_draw(block, index, xy), xy)
        assert np.sort(mu)[::-1][:n].mean() == pytest.approx(1.0)


def test_g2_shares_the_peaks_of_g5_and_has_no_territory_jumps(block: dict[str, Any]) -> None:
    line = np.stack([np.linspace(0.0, 7.0, 70001), np.full(70001, 3.3)], axis=1)       # fine line across the array
    grid = sd.electrode_grid(8)
    g5_jumps, g2_jumps = [], []
    for index in range(10):
        g5, g2 = _draw(block, index, grid), _draw(block, index, grid, territories=False)
        np.testing.assert_array_equal(g5.centres, g2.centres)     # same seed -> same peaks, only the gain differs
        assert g2.n_territories == 1 and np.all(g2.gain == 1.0) and not g2.silent.any()
        g5_jumps.append(np.abs(np.diff(sd.evaluate(g5, line))).max())
        g2_jumps.append(np.abs(np.diff(sd.evaluate(g2, line))).max())
    assert max(g2_jumps) < 5e-3                                    # a sum of Gaussians has bounded slope
    assert sum(j > 5e-2 for j in g5_jumps) >= 5                    # Voronoi borders cut through the peaks


def test_rigid_shift_moves_peaks_and_territories_together(block: dict[str, Any], xy: np.ndarray) -> None:
    draw = _draw(block, 1, xy)
    shift = np.array([1.5, -0.5])
    fine = np.array([[3.2, 4.1], [1.0, 6.0], [5.5, 2.5]])
    np.testing.assert_allclose(sd.evaluate(draw, fine + shift, shift=shift), sd.evaluate(draw, fine), atol=1e-12)
    np.testing.assert_array_equal(sd.territory_of(draw, fine + shift, shift), sd.territory_of(draw, fine))


# ---------------------------------------------------------------------------------------------------------------
# Noise model
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def noise(block: dict[str, Any]) -> sd.NoiseModel:
    return sd.NoiseModel(sigma=0.4, floor_sigma=0.5, floor=0.05, ppf_nodes=32, ppf_iterations=40)


@pytest.mark.parametrize("mu", [0.0, 0.005, 0.05, 0.5, 5.0])
def test_noise_is_strictly_positive_and_its_mean_is_the_truth(noise: sd.NoiseModel, mu: float) -> None:
    y = noise.sample(np.full(400_000, mu), np.random.default_rng(0))
    assert (y > 0).all()
    assert y.mean() == pytest.approx(float(noise.mean(mu)), rel=0.01)
    assert float(noise.mean(mu)) == pytest.approx(mu + noise.floor)


@pytest.mark.parametrize("mu", [0.0, 0.005, 0.05, 0.5, 5.0])
def test_ppf_matches_the_sampler_and_inverts_the_cdf(noise: sd.NoiseModel, mu: float) -> None:
    u = np.array([0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98])
    y = noise.sample(np.full(400_000, mu), np.random.default_rng(1))
    q = noise.ppf(u, np.full(u.shape, mu))
    np.testing.assert_allclose(q, np.quantile(y, u), rtol=0.02)
    np.testing.assert_allclose(noise.cdf(q, np.full(u.shape, mu)), u, atol=1e-6)


def test_ppf_is_monotone_and_broadcasts(noise: sd.NoiseModel) -> None:
    u = np.linspace(0.01, 0.99, 50)
    q = noise.ppf(u[None, :], np.array([0.0, 0.3, 2.0])[:, None])          # [3, 50]
    assert q.shape == (3, 50)
    assert (np.diff(q, axis=1) > 0).all()
    assert (np.diff(q, axis=0) > 0).all()                                    # larger signal, larger quantile
    with pytest.raises(ValueError):
        noise.ppf(np.array([0.0, 0.5]), np.array([1.0, 1.0]))


def test_signal_from_truth_inverts_mean_and_rejects_non_truths(noise: sd.NoiseModel) -> None:
    mu = np.array([0.0, 0.2, 3.0])
    np.testing.assert_allclose(noise.signal_from_truth(noise.mean(mu)), mu, atol=1e-12)
    with pytest.raises(ValueError):
        noise.signal_from_truth(np.array([noise.floor / 2]))
    with pytest.raises(ValueError):
        noise.sample(np.array([-0.1]), np.random.default_rng(0))
    with pytest.raises(ValueError):
        noise.sample(np.array([np.nan]), np.random.default_rng(0))


def test_noise_model_validates_its_parameters() -> None:
    with pytest.raises(ValueError):
        sd.NoiseModel(sigma=0.4, floor_sigma=0.5, floor=0.0, ppf_nodes=32, ppf_iterations=40)
    with pytest.raises(ValueError):
        sd.NoiseModel.from_config({"sigma": 0.4, "floor_sigma": 0.5, "floor": 0.1})


# ---------------------------------------------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------------------------------------------
def test_null_truth_is_constant_in_time(sessions: dict[str, sd.SyntheticDriftSession]) -> None:
    for protocol in sd.PROTOCOLS:
        for truth in sessions[f"synth_null_{protocol}"].truth.values():
            assert truth.shape == (N_STIM, N_ELEC)
            np.testing.assert_array_equal(truth, np.tile(truth[0], (N_STIM, 1)))


def test_gain_changes_the_rank_map_by_the_declared_log2_amount(block: dict[str, Any], xy: np.ndarray) -> None:
    draw = _draw(block, 0, xy)
    mu = _signal("gain", block, draw, xy, jitter_log2=0.0, delta_top_log2=2.0, delta_floor_log2=-2.0, n_top=1,
                 time_course="linear")
    top = int(np.argmax(sd.territory_mass(draw, xy)))
    in_top = sd.territory_of(draw, xy) == top
    np.testing.assert_allclose(mu[0], sd.evaluate(draw, xy), atol=1e-12)
    np.testing.assert_allclose(mu[-1][in_top] / mu[0][in_top], 4.0, rtol=1e-9)           # s(J - 1) = 1
    np.testing.assert_allclose(mu[-1][~in_top] / np.maximum(mu[0][~in_top], 1e-300), 0.25, rtol=1e-6)
    assert spearmanr(mu[0], mu[-1]).statistic < 0.99                                        # the rank map changed


def test_gain_sigmoid_course_is_centred_and_has_the_declared_span() -> None:
    j = np.array([T_MID - 24.0, T_MID, T_MID + 24.0])
    s = sd._logistic(j, float(T_MID), 48.0)
    assert s[1] == pytest.approx(0.5)
    assert s[0] == pytest.approx(0.1, abs=1e-9) and s[2] == pytest.approx(0.9, abs=1e-9)    # 10-90 % span = width


def test_migration_jumps_the_declared_distance_and_stays_still_before_the_jump(
    block: dict[str, Any], xy: np.ndarray
) -> None:
    """2026-12-08: the jump is a distance in electrodes (log-normal; here degenerate at 2), not a target correlation."""
    draw = _draw(block, 0, xy)
    controls = dict(walk_step=0.0, jump_log_mean=float(np.log(2.0)), jump_log_sd=0.0, min_effect_electrodes=0.0)
    mu = _signal("migration", block, draw, xy, **controls)
    spec = {**block["scenarios"]["migration"], **controls}
    jump, _, _ = sd._migration_jump(draw, xy, spec, rng_for("scenario", "migration", 0, base_seed=SEED))
    assert np.linalg.norm(jump) == pytest.approx(2.0)
    np.testing.assert_array_equal(mu[:T_MID], np.tile(mu[0], (T_MID, 1)))
    np.testing.assert_allclose(mu[T_MID], sd.evaluate(draw, xy, shift=jump), atol=1e-12)
    np.testing.assert_allclose(mu[T_MID:], np.tile(mu[T_MID], (N_STIM - T_MID, 1)), atol=1e-12)   # no walk: stays at the jump


def test_migration_walk_is_reflected_inside_the_box() -> None:
    low, high = np.array([-1.0, -2.0]), np.array([1.0, 0.5])
    x = np.array([[1.3, 0.2], [-1.7, -4.0], [0.0, 0.0], [3.1, 3.1]])
    folded = np.stack([sd._reflect(v, low, high) for v in x])
    assert ((folded >= low) & (folded <= high)).all()
    np.testing.assert_allclose(folded[0], [0.7, 0.2])
    np.testing.assert_allclose(folded[2], [0.0, 0.0])


def test_migration_without_room_or_below_the_minimum_effect_is_infeasible(block: dict[str, Any], xy: np.ndarray) -> None:
    draw = _draw(block, 0, xy)
    with pytest.raises(sd.InfeasibleDraw, match="room"):
        _signal("migration", block, draw, xy, jump_log_mean=float(np.log(50.0)), jump_log_sd=0.0)
    with pytest.raises(sd.InfeasibleDraw, match="min_effect"):
        _signal("migration", block, draw, xy, min_effect_electrodes=100.0)


def test_best_displacement_is_the_grid_distance_of_the_first_and_last_argmax(xy: np.ndarray) -> None:
    signal = np.zeros((3, N_ELEC))
    signal[0, 0], signal[-1, 9] = 1.0, 1.0                               # electrode 0 -> electrode 9
    assert sd.best_displacement(signal, xy) == pytest.approx(float(np.linalg.norm(xy[0] - xy[9])))
    assert sd.best_displacement(np.ones((3, N_ELEC)), xy) == 0.0


def test_every_kept_migration_and_swap_draw_reaches_the_minimum_effect(
    block: dict[str, Any], sessions: dict[str, sd.SyntheticDriftSession], xy: np.ndarray
) -> None:
    for name, spec in block["scenarios"].items():
        if "min_effect_electrodes" not in spec:
            continue
        s = sessions[f"synth_{name}_shuffle"]
        for truth in s.truth.values():
            assert sd.best_displacement(truth, xy) >= float(spec["min_effect_electrodes"])


def test_swap_masses_cross_exactly_at_t_cross(block: dict[str, Any], xy: np.ndarray) -> None:
    draw = _draw(block, 0, xy)
    a, b, delta = sd._swap_pairs(draw, xy)[0]                          # no minimum effect: the first pair is used
    assert delta >= 0.0
    terr = sd.territory_of(draw, xy)
    for name in ("swap_fast", "swap_slow"):
        mu = _signal(name, block, draw, xy, min_effect_electrodes=0.0)
        mass = np.stack([np.bincount(terr, weights=row, minlength=draw.n_territories) for row in mu])   # [J, M]
        assert mass[0, a] > mass[0, b]                                      # A is the top territory at the start
        assert mass[T_MID, a] == pytest.approx(mass[T_MID, b], rel=1e-9)   # equal exactly at t_cross
        assert mass[-1, a] < mass[-1, b]                                    # swapped by the end
        assert mass[-1, a] == pytest.approx(mass[0, b], rel=0.1)            # the masses exchange (s(0), s(J) ~ 0, 1)
    fast = _signal("swap_fast", block, draw, xy, min_effect_electrodes=0.0)
    slow = _signal("swap_slow", block, draw, xy, min_effect_electrodes=0.0)
    assert np.abs(fast[T_MID - 32] - fast[0]).max() < np.abs(slow[T_MID - 32] - slow[0]).max() + 1.0
    assert np.abs(fast[T_MID + 40] - fast[-1]).max() < np.abs(slow[T_MID + 40] - slow[-1]).max()   # fast has finished


# ---------------------------------------------------------------------------------------------------------------
# Sessions: truth, positivity, protocols, pairing
# ---------------------------------------------------------------------------------------------------------------
def test_session_layout_matches_the_harness_contract(block: dict[str, Any],
                                                     sessions: dict[str, sd.SyntheticDriftSession]) -> None:
    assert set(sessions) == {f"synth_{s}_{p}" for s in block["scenarios"] for p in block["protocols"]}
    s = sessions["synth_gain_sweeps"]
    assert s.implant == "synth_gain_sweeps"
    assert list(s.trials.columns) == ["muscle", "j", "electrode", "p0", "p1", "y", "mu"]
    assert set(s.trials["muscle"]) == set(s.emg_names)
    assert all(m.startswith("draw") for m in s.emg_names)
    assert len(s.trials) == len(s.emg_names) * N_STIM
    assert s.ch2xy.shape == (N_ELEC, 2)
    t = s.trials[s.trials["muscle"] == s.emg_names[0]].sort_values("j")
    np.testing.assert_array_equal(t[["p0", "p1"]].to_numpy(float), s.ch2xy[t["electrode"].to_numpy(int)])
    np.testing.assert_array_equal(t["mu"].to_numpy(), s.truth[s.emg_names[0]][t["j"], t["electrode"]])


def test_responses_are_positive_and_unbiased_around_the_truth(sessions: dict[str, sd.SyntheticDriftSession]) -> None:
    for s in sessions.values():
        assert (s.trials["y"] > 0).all()
        signal = s.noise.signal_from_truth(s.trials["mu"].to_numpy())
        sd_y = np.sqrt(signal ** 2 * np.expm1(s.noise.sigma ** 2) + s.noise.floor ** 2 * np.expm1(s.noise.floor_sigma ** 2))
        z = (s.trials["y"].to_numpy() - s.trials["mu"].to_numpy()) / sd_y
        assert abs(z.mean()) < 5.0 / np.sqrt(len(z))                       # standardised residuals are centred
        assert z.std() == pytest.approx(1.0, abs=0.15)


def test_truth_equals_noise_mean_of_the_signal(block: dict[str, Any], sessions: dict[str, sd.SyntheticDriftSession],
                                               xy: np.ndarray) -> None:
    s = sessions["synth_migration_sweeps"]
    muscle = s.emg_names[0]
    d = int(muscle[len("draw"):])
    signal = _signal("migration", block, _draw(block, d, xy), xy, index=d)
    np.testing.assert_allclose(s.truth[muscle], s.noise.mean(signal))
    np.testing.assert_allclose(s.truth[muscle] - s.noise.floor, signal, atol=1e-12)


def test_sweeps_visit_each_electrode_once_per_block_and_shuffle_n_reps_times(
    sessions: dict[str, sd.SyntheticDriftSession]
) -> None:
    for muscle in sessions["synth_null_sweeps"].emg_names:
        order = sessions["synth_null_sweeps"].trials.query("muscle == @muscle").sort_values("j")["electrode"].to_numpy()
        for start in range(0, N_STIM, N_ELEC):
            assert sorted(order[start:start + N_ELEC]) == list(range(N_ELEC))
        shuffled = sessions["synth_null_shuffle"].trials.query("muscle == @muscle").sort_values("j")["electrode"]
        np.testing.assert_array_equal(np.bincount(shuffled.to_numpy(), minlength=N_ELEC), N_STIM // N_ELEC)
    assert not np.array_equal(sessions["synth_null_sweeps"].trials["electrode"], sessions["synth_null_shuffle"].trials["electrode"])


def test_shuffle_needs_a_whole_number_of_copies() -> None:
    with pytest.raises(ValueError):
        sd.delivery_order("shuffle", 64, 100, np.random.default_rng(0))
    with pytest.raises(ValueError):
        sd.delivery_order("rotate", 64, 128, np.random.default_rng(0))
    assert sd.delivery_order("sweeps", 64, 100, np.random.default_rng(0)).shape == (100,)


def test_pairing_same_draw_is_the_same_map_and_order_everywhere(sessions: dict[str, sd.SyntheticDriftSession]) -> None:
    ref = sessions["synth_null_sweeps"]
    for name, s in sessions.items():
        # a draw index kept by two scenarios is the same base map at j = 0 (a swap's logistic is not exactly 0 at j = 0:
        # s(0) <= 1.2 %, so a few % at most) and the same delivery order
        for muscle in set(s.emg_names) & set(ref.emg_names):
            np.testing.assert_allclose(s.truth[muscle][0], ref.truth[muscle][0], rtol=0.05 if "swap" in name else 1e-9)
            if name.endswith("_sweeps"):
                np.testing.assert_array_equal(s.trials.query("muscle == @muscle")["electrode"],
                                              ref.trials.query("muscle == @muscle")["electrode"])
    # noise is drawn per scenario: not shared
    assert not np.array_equal(sessions["synth_gain_sweeps"].trials["y"], ref.trials["y"])


def test_sessions_are_reproducible_and_depend_on_the_seed(block: dict[str, Any],
                                                          sessions: dict[str, sd.SyntheticDriftSession]) -> None:
    again = sd.build_sessions(block, SEED)
    other = sd.build_sessions(block, SEED + 1)
    np.testing.assert_array_equal(again["synth_swap_slow_shuffle"].trials["y"], sessions["synth_swap_slow_shuffle"].trials["y"])
    assert not np.array_equal(other["synth_swap_slow_shuffle"].trials["y"], sessions["synth_swap_slow_shuffle"].trials["y"])


def test_a_dropped_draw_is_replaced_in_its_own_scenario_only() -> None:
    """2026-12-08 (user): every scenario keeps n_draws draws; a dropped draw leaves its scenario only."""
    harsh = _block(n_draws=8)
    harsh["generator"].update(silent_probability=0.4, territory_count_range=[3, 4])
    kept, dropped = sd.feasible_draws(harsh, SEED)
    assert any(dropped.values())
    for name in harsh["scenarios"]:
        assert len(kept[name]) == 8 and not set(kept[name]) & set(dropped[name])
        assert set(kept[name]) | set(dropped[name]) == set(range(max(kept[name]) + 1))   # tried in order, no skip
    assert kept["null"] == list(range(8)) and not dropped["null"]                     # never infeasible
    sessions = sd.build_sessions(harsh, SEED)
    for name in harsh["scenarios"]:
        expected = tuple(f"draw{d:02d}" for d in kept[name])             # original indices: a dropped one leaves a gap
        for protocol in harsh["protocols"]:
            assert sessions[f"synth_{name}_{protocol}"].emg_names == expected


def test_a_scenario_short_of_draws_raises() -> None:
    impossible = _block()
    impossible["generator"].update(territory_count_range=[1, 1])          # one territory: a swap cannot exist
    with pytest.raises(ValueError, match="max_draws"):
        sd.build_sessions(impossible, SEED)


# ---------------------------------------------------------------------------------------------------------------
# Strict validation
# ---------------------------------------------------------------------------------------------------------------
def test_the_shipped_block_validates(block: dict[str, Any]) -> None:
    sd.validate_synthetic_block(block)


@pytest.mark.parametrize("mutate", [
    lambda b: b.update(extra=1),
    lambda b: b.pop("session_length"),
    lambda b: b["generator"].update(extra=1),
    lambda b: b["generator"].pop("silent_factor"),
    lambda b: b["noise"].update(extra=1),
    lambda b: b["noise"].pop("floor"),
    lambda b: b["scenarios"].update(odd={"type": "wobble"}),
    lambda b: b["scenarios"]["gain"].update(extra=1),
    lambda b: b["scenarios"]["gain"].update(min_effect_electrodes=1.0),
    lambda b: b["scenarios"]["swap_fast"].pop("width"),
    lambda b: b["scenarios"]["gain"].update(time_course="step"),
    lambda b: b["scenarios"].update({None: {"type": None}}),
    lambda b: b.update(protocols=["sweeps", "rotate"]),
    lambda b: b.update(n_draws=0),
    lambda b: b.update(max_draws=b["n_draws"] - 1),
    lambda b: b.pop("max_draws"),
    lambda b: b["scenarios"]["migration"].update(target_correlation=0.8),
    lambda b: b["scenarios"]["swap_slow"].pop("min_effect_electrodes"),
    lambda b: b["scenarios"]["swap_slow"].update(min_effect_electrodes=-1.0),
    lambda b: b["generator"].update(parents_range=[3, 1]),
    lambda b: b["generator"].update(silent_probability=1.5),
])
def test_unknown_missing_or_invalid_keys_raise(mutate: Any) -> None:
    bad = copy.deepcopy(_block())
    mutate(bad)
    with pytest.raises(ValueError):
        sd.validate_synthetic_block(bad)
    with pytest.raises(ValueError):
        sd.build_sessions(bad, SEED)


def test_scenario_block_keeps_only_what_a_scenario_depends_on(block: dict[str, Any]) -> None:
    """2026-12-08 per-scenario cache: n_draws, max_draws, protocols and the other scenarios are left out."""
    part = sd.scenario_block(block, "null")
    assert set(part) == {"generator", "noise", "session_length", "n_electrodes_side", "scenario"}
    assert part["scenario"] == {"null": block["scenarios"]["null"]}
    assert sd.scenario_of("synth_swap_fast_shuffle", block) == "swap_fast"
    with pytest.raises(ValueError):
        sd.scenario_of("synth_swap_shuffle", block)


def test_migration_jump_must_fall_inside_the_session(block: dict[str, Any], xy: np.ndarray) -> None:
    with pytest.raises(ValueError):
        _signal("migration", block, _draw(block, 0, xy), xy, t_jump=N_STIM)
