"""A3 noise gate of the synthetic drift benchmark: successive-difference estimators, fit, gate, run, config.

Estimator tests use trial tables with known noise (and a strong slow drift); one smoke test reads the recorded drift
sessions and is skipped where ``data/spinal`` is absent.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from pfns4neurostim.analysis import drift_noise as dn
from pfns4neurostim.data import synthetic_drift as sd

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "experiment" / "drift_synthetic_noise_a3.yaml"
N_ELEC = 24
N_EXTREME = 4
HITS = 60
SIGMA_TOP = 0.2
SIGMA_FLOOR = 0.5


def _trials(
    drift: float = 1.0, add_sd: float | None = None, seed: int = 0, muscle: str = "m0"
) -> tuple[pd.DataFrame, np.ndarray]:
    """One channel: electrode ``e`` has level ``a_e``; the top 4 get multiplicative log-normal noise, the rest the floor.

    Args:
        drift: Gain at the end of the session relative to the start (a slow geometric ramp).
        add_sd: If given, additive Gaussian noise of this SD on every trial instead (for the SNR test).
        seed: Seed.
        muscle: Muscle name.

    Returns:
        ``(trials, levels)``: the trial table (``muscle``, ``j``, ``electrode``, ``y``) and the electrode levels.
    """
    rng = np.random.default_rng(seed)
    levels = np.concatenate([np.full(N_EXTREME, 10.0) * (1 + 0.1 * np.arange(N_EXTREME)),
                             np.linspace(3.0, 1.0, N_ELEC - 2 * N_EXTREME), np.full(N_EXTREME, 0.1)])      # [E]
    order = np.concatenate([rng.permutation(N_ELEC) for _ in range(HITS)])                                  # [J]
    j = np.arange(order.size)
    gain = drift ** (j / j.max())
    mean = levels[order] * gain
    if add_sd is None:
        sigma = np.where(levels[order] >= 10.0, SIGMA_TOP, SIGMA_FLOOR)
        y = mean * np.exp(-sigma ** 2 / 2 + sigma * rng.standard_normal(j.size))
    else:
        y = mean + add_sd * rng.standard_normal(j.size)
    return pd.DataFrame({"muscle": muscle, "j": j, "electrode": order, "y": y}), levels


def _table(trials: pd.DataFrame, robust: bool = True) -> pd.DataFrame:
    return dn.channel_noise_table(trials, N_EXTREME, robust=robust, min_repeated_fraction=0.9)


@pytest.mark.parametrize("robust", [True, False])
def test_sigma_is_recovered_and_survives_a_strong_slow_drift(robust: bool) -> None:
    for drift in (1.0, 5.0):                                     # a 5x gain ramp would wreck a within-electrode SD
        row = _table(_trials(drift=drift)[0], robust).iloc[0]
        assert row["sigma_top"] == pytest.approx(SIGMA_TOP, rel=0.2)
        assert row["floor_sigma"] == pytest.approx(SIGMA_FLOOR, rel=0.2)
        assert row["cv_top"] == pytest.approx(np.sqrt(np.expm1(row["sigma_top"] ** 2)))
        assert row["n_pairs_top"] == N_EXTREME * (HITS - 1) and row["n_dropped_top"] == 0
        assert row["hits_median"] == HITS and row["n_stim"] == N_ELEC * HITS


def test_floor_fraction_is_floor_over_top_level() -> None:
    row = _table(_trials()[0]).iloc[0]
    assert row["floor_frac"] == pytest.approx(0.1 / np.mean(10.0 * (1 + 0.1 * np.arange(N_EXTREME))), rel=0.2)


def test_nonpositive_responses_are_excluded_and_counted() -> None:
    trials, _ = _trials()
    top_electrode = trials.loc[trials["electrode"] == 0].index[:3]
    trials.loc[top_electrode[0], "y"] = -1.0
    trials.loc[top_electrode[2], "y"] = 0.0
    row = _table(trials).iloc[0]
    assert row["n_dropped_top"] == 3                              # hit 0 has no pair before it; hit 2 spoils two pairs
    assert row["n_pairs_top"] + row["n_dropped_top"] == N_EXTREME * (HITS - 1)


def test_successive_difference_snr_matches_the_true_snr_and_ignores_drift() -> None:
    add_sd = 0.5
    trials, levels = _trials(add_sd=add_sd)
    true_db = 10 * np.log10(np.var(levels) / add_sd ** 2)
    assert _table(trials).iloc[0]["snr_db"] == pytest.approx(true_db, abs=1.0)
    drifting, _ = _trials(add_sd=add_sd, drift=1.5)               # gain drift: within-site variance inflates, differences do not
    row = _table(drifting).iloc[0]
    assert row["snr_db_within"] < row["snr_db"]
    assert row["noise"] == pytest.approx(add_sd ** 2, rel=0.2)


def test_signal_below_noise_is_a_status_not_a_nan_in_disguise() -> None:
    hits = 20
    y = np.tile(np.array([9.0, 11.0]), N_ELEC * hits // 2)                    # every electrode alternates: equal means
    order = np.repeat(np.arange(N_ELEC), hits)                                # electrode e hits at j = e * hits + k
    trials = pd.DataFrame({"muscle": "m0", "j": np.arange(order.size), "electrode": order, "y": y})
    row = _table(trials).iloc[0]
    assert row["status"] == "signal_below_noise" and np.isnan(row["snr_db"]) and row["noise"] == pytest.approx(2.0)


def test_too_few_electrodes_raise() -> None:
    trials, _ = _trials()
    with pytest.raises(ValueError):
        dn.channel_noise_table(trials, N_ELEC, robust=True, min_repeated_fraction=0.9)


def test_fit_noise_block_solves_the_floor_and_refuses_an_impossible_one() -> None:
    invivo = pd.DataFrame({"sigma_top": [0.1, 0.3, 0.2], "floor_sigma": [0.4, 0.6, 0.5], "floor_frac": [0.02, 0.04, 0.03]})
    fit = dn.fit_noise_block(invivo, floor_level=0.01)
    assert fit["sigma"] == pytest.approx(0.2) and fit["floor_sigma"] == pytest.approx(0.5)
    # forward model: the floor_frac of the synthetic y is (m_fl + floor) / (1 + floor)
    assert (0.01 + fit["floor"]) / (1 + fit["floor"]) == pytest.approx(0.03)
    with pytest.raises(RuntimeError):
        dn.fit_noise_block(invivo, floor_level=0.05)


def _gate_inputs(synthetic_snr: dict[str, list[float]], status: str = "ok") -> tuple[pd.DataFrame, pd.DataFrame]:
    invivo = pd.DataFrame({"snr_db": [2.0, 10.0, 18.0], "status": "ok"})
    synthetic = pd.DataFrame([{"protocol": p, "snr_db": v, "status": status} for p, vs in synthetic_snr.items() for v in vs])
    return invivo, synthetic


def test_gate_passes_inside_and_fails_outside_the_invivo_range() -> None:
    inside = list(np.linspace(4.0, 16.0, 20))
    result = dn.evaluate_gate(*_gate_inputs({"sweeps": inside, "shuffle": inside}), [0.05, 0.95])
    assert result["pass"] and result["invivo_range_db"] == [2.0, 18.0]
    assert result["per_protocol"]["sweeps"]["fraction_inside"] == 1.0
    too_clean = inside[:-3] + [25.0, 26.0, 27.0]                  # the upper quantile leaves the range
    result = dn.evaluate_gate(*_gate_inputs({"sweeps": inside, "shuffle": too_clean}), [0.05, 0.95])
    assert not result["pass"] and result["per_protocol"]["sweeps"]["pass"] and not result["per_protocol"]["shuffle"]["pass"]


def test_gate_counts_signal_below_noise_as_failure_and_refuses_inapplicable_snr() -> None:
    invivo, synthetic = _gate_inputs({"sweeps": [5.0 + 0.1 * k for k in range(20)]})
    assert dn.evaluate_gate(invivo, synthetic, [0.05, 0.95])["pass"]
    synthetic.loc[0, ["snr_db", "status"]] = [np.nan, "signal_below_noise"]
    result = dn.evaluate_gate(invivo, synthetic, [0.05, 0.95])
    assert not result["pass"] and result["per_protocol"]["sweeps"]["n_below_noise"] == 1
    assert np.isfinite(result["per_protocol"]["sweeps"]["quantile_db"]).all()
    synthetic.loc[1, "status"] = "not_applicable"
    with pytest.raises(RuntimeError):
        dn.evaluate_gate(invivo, synthetic, [0.05, 0.95])


# ---------------------------------------------------------------------------------------------------------------
# Config and the end-to-end run
# ---------------------------------------------------------------------------------------------------------------
def _small_config(tmp_path: Path, **updates: Any) -> Path:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["output_root"] = str(tmp_path)
    raw["synthetic"].update(n_draws=4, session_length=320)        # five 64-electrode blocks
    scenarios = raw["synthetic"]["scenarios"]                     # every scenario is built, so each must fit the session
    scenarios["gain"].update(t_mid=160, width=80)
    scenarios["migration"].update(t_jump=160, walk_every=32)
    scenarios["swap_fast"].update(t_cross=160, width=16)
    scenarios["swap_slow"].update(t_cross=160, width=160)
    raw["estimator"]["min_repeated_fraction"] = 0.9
    raw.update(updates)
    out = tmp_path / "cfg.yaml"
    out.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return out


class _FakeSession:
    def __init__(self, trials: pd.DataFrame) -> None:
        self.trials = trials


def _fake_invivo(seed: int = 3) -> dict[str, _FakeSession]:
    """Two 'implants' of five synthetic-null-like channels each, with their own noise (stand-ins for recordings)."""
    with open(CONFIG, "r", encoding="utf-8") as handle:
        block = yaml.safe_load(handle)["synthetic"]
    block.update(n_draws=5, session_length=320, scenarios={"null": {"type": "null"}}, protocols=["shuffle", "sweeps"])
    block["noise"].update(sigma=0.25, floor_sigma=0.6, floor=0.1)
    sessions = sd.build_sessions(block, seed)
    return {"fake_a": _FakeSession(sessions["synth_null_shuffle"].trials), "fake_b": _FakeSession(sessions["synth_null_sweeps"].trials)}


def test_shipped_config_loads_and_strict_keys_are_enforced(tmp_path: Path) -> None:
    cfg = dn.load_drift_noise_config(str(CONFIG))
    assert cfg.run_dir.replace("\\", "/").endswith("output/neural-drift/drift-synthetic/a3_noise")
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    bad_variants = [
        {**raw, "extra": 1},
        {k: v for k, v in raw.items() if k != "pass_rule"},
        {**raw, "estimator": {**raw["estimator"], "extra": 1}},
        {**raw, "experiment": "drift_forecast"},
        {**raw, "pass_rule": {"synthetic_quantiles": [0.9, 0.1]}},
        {**raw, "synthetic": {**raw["synthetic"], "scenarios": {"gain": raw["synthetic"]["scenarios"]["gain"]}}},   # no null
        {**raw, "synthetic": {**raw["synthetic"], "oops": 1}},
    ]
    for i, variant in enumerate(bad_variants):
        path = tmp_path / f"bad{i}.yaml"
        path.write_text(yaml.safe_dump(copy.deepcopy(variant)), encoding="utf-8")
        with pytest.raises(ValueError):
            dn.load_drift_noise_config(str(path))
    with pytest.raises(KeyError):
        dn.load_drift_noise_config(str(CONFIG), ["estimator.no_such_key=1"])


def test_run_writes_tables_and_a_consistent_result(tmp_path: Path) -> None:
    cfg = dn.load_drift_noise_config(str(_small_config(tmp_path, use_fitted_noise=True)))
    result = dn.run(cfg, sessions=_fake_invivo())
    run_dir = Path(cfg.run_dir)
    for name in ("invivo_channels.csv", "synthetic_channels.csv", "summary.csv", "a3_result.json", "config.yaml"):
        assert (run_dir / name).is_file()
    on_disk = json.loads((run_dir / "a3_result.json").read_text(encoding="utf-8"))
    assert on_disk["pass"] == result["pass"] and set(on_disk["per_protocol"]) == {"sweeps", "shuffle"}
    assert on_disk["noise_used"]["sigma"] == pytest.approx(on_disk["fit"]["sigma"])         # fitted noise was used
    assert on_disk["noise_used"]["ppf_nodes"] == 32 and not on_disk["declared_matches_fit"]
    invivo = pd.read_csv(run_dir / "invivo_channels.csv")
    assert len(invivo) == 10 and set(invivo["implant"]) == {"fake_a", "fake_b"}
    synthetic = pd.read_csv(run_dir / "synthetic_channels.csv")
    assert set(synthetic["implant"]) == {"synth_null_sweeps", "synth_null_shuffle"}
    # the fit reproduces the stand-in recordings' noise (sigma 0.25 on the top electrodes of a noisy map)
    assert on_disk["fit"]["sigma"] == pytest.approx(0.25, rel=0.3)


def test_declared_noise_is_used_when_the_fit_is_switched_off(tmp_path: Path) -> None:
    cfg = dn.load_drift_noise_config(str(_small_config(tmp_path, use_fitted_noise=False)))
    result = dn.run(cfg, sessions=_fake_invivo())
    assert result["noise_used"] == result["noise_declared"]


@pytest.mark.skipif(not (REPO / "data" / "spinal" / "rat3_C6_300uA.pkl").is_file(), reason="recorded drift sessions absent")
def test_recorded_data_smoke(tmp_path: Path) -> None:
    cfg = dn.load_drift_noise_config(str(_small_config(tmp_path)))
    result = dn.run(cfg)
    assert result["n_invivo_channels"] > 0 and np.isfinite(result["invivo_range_db"]).all()
    assert result["fit"]["sigma"] > 0 and result["fit"]["floor"] > 0


def test_sigma_fit_median_snr_hits_the_invivo_median(tmp_path: Path) -> None:
    cfg = dn.load_drift_noise_config(str(_small_config(tmp_path, use_fitted_noise=True)))
    result = dn.run(cfg, sessions=_fake_invivo())
    detail = result["sigma_fit"]
    assert detail["target"] == "median_snr"
    assert detail["synthetic_median_snr_db"] == pytest.approx(detail["invivo_median_snr_db"],
                                                              abs=cfg.raw["sigma_fit"]["tolerance_db"])
    synthetic = pd.read_csv(Path(cfg.run_dir) / "synthetic_channels.csv")
    assert synthetic["snr_db"].median() == pytest.approx(detail["invivo_median_snr_db"], abs=0.05)


def test_sigma_fit_median_sigma_keeps_the_invivo_sigma(tmp_path: Path) -> None:
    path = _small_config(tmp_path, use_fitted_noise=True)
    cfg = dn.load_drift_noise_config(str(path), ["sigma_fit.target=median_sigma"])
    result = dn.run(cfg, sessions=_fake_invivo())
    assert result["fit"]["sigma"] == pytest.approx(result["sigma_fit"]["invivo_median_sigma_top"])
    assert "synthetic_median_snr_db" not in result["sigma_fit"]


def test_sigma_fit_rejects_a_bracket_that_misses_the_target(tmp_path: Path) -> None:
    path = _small_config(tmp_path, use_fitted_noise=True)
    cfg = dn.load_drift_noise_config(str(path), ["sigma_fit.bracket=[0.5,1.0]"])
    with pytest.raises(RuntimeError, match="does not enclose"):
        dn.run(cfg, sessions=_fake_invivo())
    with pytest.raises(ValueError):
        dn.load_drift_noise_config(str(path), ["sigma_fit.target=mean_snr"])
