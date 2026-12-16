"""Gamma-plus-floor noise of the recruitment-curve prior, solved for an SNR target (plan Step 2, Axis 5).

The achieved SNR is measured through the package's own definition: a real ``ChannelData`` of repeated trials per grid
site goes through :func:`pfns4neurostim.data.snr.achieved_snr_db`. Curve means here are plain logistics so that the
tests do not depend on ``families.py``. The declared YAML is only read.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
from typing import Any

import numpy as np
import pytest
import yaml

from pfns4neurostim.data.channels import ChannelData
from pfns4neurostim.data.recruitment_prior import noise as nz
from pfns4neurostim.data.snr import achieved_snr_db

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PATH = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")
_N_GRID = 100          # store.mean_grid_points
_N_REPEATS = 64        # trials per grid site in the achieved-SNR check
_N_DRAWS = 1000


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    """The declared generator config (read-only)."""
    with open(_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _logistic_mean(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """A logistic recruitment curve on a [0, 1] grid with random steepness and moment, rise 1, random offset."""
    x = np.linspace(0.0, 1.0, _N_GRID)
    s50 = rng.uniform(0.1, 0.9)
    width = math.exp(rng.uniform(math.log(0.02), math.log(1.0)))
    growth = 2.0 * math.log(9.0) / width                       # 10 % to 90 % of the rise spans `width`
    g = rng.uniform(0.0, 0.2)
    return g + 1.0 / (1.0 + np.exp(-growth * (x - s50))), g


def _channel(y_gt: np.ndarray, y_trials: np.ndarray) -> ChannelData:
    n = y_gt.shape[0]
    return ChannelData(dataset="synthetic_neurostim", subject=0, emg=0, X_pool=np.linspace(0, 1, n)[:, None],
                       Y_trials=y_trials, y_gt=y_gt, ch2xy=np.arange(n)[:, None], grid_shape=(n,))


def _repeat_draws(mu: np.ndarray, g: float, params: nz.NoiseParams, n_rep: int, rng: np.random.Generator) -> np.ndarray:
    """``n_rep`` independent trials at every site of ``mu``, shape [n_rep, N] (one vectorised call)."""
    return nz.draw_responses(np.tile(mu, n_rep), g, params, rng).reshape(n_rep, mu.size)


def _solved(cfg: dict[str, Any], rng: np.random.Generator, case: str = "in_range") -> tuple[np.ndarray, float, nz.NoiseParams]:
    mu, g = _logistic_mean(rng)
    knobs = nz.sample_noise_knobs(cfg["noise"], case, rng)
    return mu, g, nz.solve_noise(mu, g, knobs, cfg["noise"])


def test_knobs_are_inside_declared_ranges(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(0)
    draws = [nz.sample_noise_knobs(cfg["noise"], "in_range", rng) for _ in range(2000)]
    for key in ("snr_db", "floor_share", "c1_over_c2"):
        low, high = cfg["noise"][key]
        vals = np.array([d[key] for d in draws])
        assert vals.min() >= low and vals.max() <= high
    assert abs(np.mean([d["snr_db"] for d in draws]) - 8.5) < 0.5            # uniform in dB
    assert abs(np.median([d["c1_over_c2"] for d in draws]) - 1.0) < 0.2      # log-uniform around 1
    for case in ("late", "early"):
        assert set(nz.sample_noise_knobs(cfg["noise"], case, rng)) == {"snr_db", "floor_share", "c1_over_c2"}
    with pytest.raises(ValueError, match="moment_case"):
        nz.sample_noise_knobs(cfg["noise"], "sideways", rng)


def test_analytic_snr_equals_target_exactly(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(1)
    for _ in range(_N_DRAWS):
        mu, g, params = _solved(cfg, rng)
        assert nz.analytic_snr_db(mu, g, params) == pytest.approx(params.snr_db, abs=1e-8)


def test_achieved_snr_within_half_a_db_of_target_via_channel_data(cfg: dict[str, Any]) -> None:
    """Median over 1,000 draws, in total and per SNR bin and per floor-share bin (data/snr.py definition)."""
    rng = np.random.default_rng(2)
    targets, achieved, shares = [], [], []
    for _ in range(_N_DRAWS):
        mu, g, params = _solved(cfg, rng)
        y_gt = nz.expected_response(mu, params)                                  # [N]
        trials = _repeat_draws(mu, g, params, _N_REPEATS, rng).T                 # [N, R]
        targets.append(params.snr_db)
        achieved.append(achieved_snr_db(_channel(y_gt, trials)))
        shares.append(params.floor_share)
    err = np.array(achieved) - np.array(targets)
    snr, share = np.array(targets), np.array(shares)
    assert abs(np.median(err)) < 0.5
    snr_lo, snr_hi = cfg["noise"]["snr_db"]
    snr_edges = np.linspace(snr_lo, snr_hi, 5)
    for lo, hi in zip(snr_edges[:-1], snr_edges[1:]):
        sel = (snr >= lo) & (snr <= hi)
        assert sel.sum() > 50 and abs(np.median(err[sel])) < 0.5, (lo, hi)
    share_lo, share_hi = cfg["noise"]["floor_share"]
    share_edges = np.linspace(share_lo, share_hi, 5)
    for lo, hi in zip(share_edges[:-1], share_edges[1:]):
        sel = (share >= lo) & (share <= hi)
        assert sel.sum() > 50 and abs(np.median(err[sel])) < 0.5, (lo, hi)


def test_variance_split_and_expected_response(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(3)
    mu, g, params = _solved(cfg, rng)
    n_draw = 60000
    y = _repeat_draws(mu, g, params, n_draw, rng)                                 # [R, N]
    # E[y] = mu + m0 (4 standard errors)
    se = np.sqrt(nz.noise_variance(mu, g, params) / n_draw)
    assert (np.abs(y.mean(axis=0) - nz.expected_response(mu, params)) < 5.0 * se + 1e-12).all()
    # total variance per site
    assert np.allclose(y.var(axis=0, ddof=1), nz.noise_variance(mu, g, params), rtol=0.1)
    # analytic shares of the grid-averaged noise power
    total = float(np.mean(nz.noise_variance(mu, g, params)))
    assert nz.floor_variance(params) / total == pytest.approx(params.floor_share, rel=1e-9)
    assert float(np.mean(nz.gamma_variance(mu, g, params))) / total == pytest.approx(1.0 - params.floor_share, rel=1e-9)
    # empirical Gamma share: shrink the floor to nothing and measure what is left
    no_floor = dataclasses.replace(params, floor_mean=1e-12)
    y_r = _repeat_draws(mu, g, no_floor, n_draw, rng)                             # [R, N]
    empirical_gamma = float(np.mean(y_r.var(axis=0, ddof=1)))
    assert empirical_gamma / total == pytest.approx(1.0 - params.floor_share, rel=0.08)
    assert (total - empirical_gamma) / total == pytest.approx(params.floor_share, abs=0.08)


def test_floor_only_where_rise_is_below_eps(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(4)
    mu, g, params = _solved(cfg, rng)
    flat = np.full(50000, g + 0.5 * params.rise_eps)                              # d < rise_eps everywhere
    y = nz.draw_responses(flat, g, params, rng)
    assert y.mean() == pytest.approx(g + params.floor_mean, rel=0.03)
    assert y.std() == pytest.approx(params.floor_sd, rel=0.05)
    assert nz.gamma_variance(flat, g, params).max() == 0.0


def test_r_is_exactly_zero_below_rise_eps_and_responses_positive(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(5)
    for offset in (0.0, 0.15):
        for _ in range(200):
            mu, _, _ = _solved(cfg, rng)
            mu = np.concatenate([[offset, offset + 0.5e-6], offset + mu - mu.min()])      # d = 0, d < eps, then a rise
            knobs = nz.sample_noise_knobs(cfg["noise"], "in_range", rng)
            params = nz.solve_noise(mu, offset, knobs, cfg["noise"])
            no_floor = dataclasses.replace(params, floor_mean=1e-15)                      # leave r only
            y_r = nz.draw_responses(mu, offset, no_floor, rng)
            assert np.abs(y_r[:2] - offset).max() < 1e-10, "r = 0 where the rise is below eps"
            assert (y_r[2:] > offset).any()
            y = nz.draw_responses(mu, offset, params, rng)
            assert np.isfinite(y).all() and (y > 0.0).all()
            assert (y[:2] >= offset).all()


def test_beyond_curves_have_floor_noise_only(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(6)
    low, high = cfg["noise"]["beyond_floor_sd"]
    sds, offset = [], 0.1
    mu = np.full(_N_GRID, offset)
    for _ in range(300):
        knobs = nz.sample_noise_knobs(cfg["noise"], "beyond", rng)
        assert set(knobs) == {"beyond_floor_sd"}
        params = nz.solve_noise(mu, offset, knobs, cfg["noise"])
        assert not params.gamma_on and params.c1 is None and params.c2 is None
        assert low <= params.floor_sd <= high
        rec = params.record()
        assert "snr_db_target" not in rec and "c1" not in rec and "floor_share" not in rec
        assert all(isinstance(v, float) and math.isfinite(v) for v in rec.values())
        sds.append(params.floor_sd)
    assert abs(np.median(np.log(sds)) - 0.5 * (math.log(low) + math.log(high))) < 0.25
    params = nz.solve_noise(mu, offset, {"beyond_floor_sd": 0.2}, cfg["noise"])
    y = nz.draw_responses(np.full(60000, offset), offset, params, rng)
    assert y.std() == pytest.approx(0.2, rel=0.03)
    assert y.mean() == pytest.approx(nz.expected_response(np.array([offset]), params)[0], rel=0.01)
    assert float(np.var(y)) == pytest.approx(nz.floor_variance(params), rel=0.06)
    with pytest.raises(ValueError, match="flat"):
        nz.analytic_snr_db(mu, offset, params)


def test_record_has_every_sampled_value_for_gamma_curves(cfg: dict[str, Any]) -> None:
    mu, g, params = _solved(cfg, np.random.default_rng(7))
    rec = params.record()
    assert {"snr_db_target", "floor_share", "c1_over_c2", "c1", "c2", "sigma_floor"} <= set(rec)
    assert rec["c1"] / rec["c2"] == pytest.approx(rec["c1_over_c2"])
    assert rec["sigma_floor"] == pytest.approx(params.floor_sd)


def test_same_seed_gives_identical_draws(cfg: dict[str, Any]) -> None:
    def run(seed: int) -> list[Any]:
        rng = np.random.default_rng(seed)
        mu, g, params = _solved(cfg, rng)
        return [params.record(), nz.draw_responses(mu, g, params, rng).tolist()]

    assert run(8) == run(8)
    assert run(8) != run(9)


def test_fails_fast_on_bad_inputs(cfg: dict[str, Any]) -> None:
    rng = np.random.default_rng(10)
    mu, g, params = _solved(cfg, rng)
    knobs = nz.sample_noise_knobs(cfg["noise"], "in_range", rng)
    bad = mu.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        nz.solve_noise(bad, g, knobs, cfg["noise"])
    with pytest.raises(ValueError, match="non-finite"):
        nz.draw_responses(np.where(np.arange(mu.size) == 0, np.inf, mu), g, params, rng)
    with pytest.raises(ValueError, match="non-finite"):
        nz.solve_noise(mu, float("nan"), knobs, cfg["noise"])
    with pytest.raises(ValueError, match="flat"):
        nz.solve_noise(np.full(10, 0.3), 0.3, knobs, cfg["noise"])
    with pytest.raises(ValueError, match="below the offset"):
        nz.draw_responses(mu - 1.0, g, params, rng)
    with pytest.raises(ValueError, match="flat"):      # a rise below rise_eps is flat for the SNR definition
        nz.solve_noise(np.concatenate([np.zeros(10), np.full(10, 0.5 * cfg["noise"]["rise_eps"])]), 0.0, knobs, cfg["noise"])
    with pytest.raises(ValueError, match="floor_share"):
        nz.solve_noise(mu, g, {**knobs, "floor_share": 1.0}, cfg["noise"])
    with pytest.raises(ValueError, match="lack"):
        nz.solve_noise(mu, g, {"snr_db": 5.0}, cfg["noise"])
    with pytest.raises(RuntimeError, match="non-positive"):
        nz.solve_noise(mu, g, {"beyond_floor_sd": 0.0}, cfg["noise"])


def test_noise_can_be_collapsed_to_a_single_snr(cfg: dict[str, Any]) -> None:
    """Off switch: a degenerate SNR range pins the target (the YAML is only copied)."""
    pinned = copy.deepcopy(cfg["noise"])
    pinned["snr_db"] = [5.0, 5.0 + 1e-9]
    rng = np.random.default_rng(11)
    for _ in range(20):
        mu, g = _logistic_mean(rng)
        params = nz.solve_noise(mu, g, nz.sample_noise_knobs(pinned, "in_range", rng), pinned)
        assert nz.analytic_snr_db(mu, g, params) == pytest.approx(5.0, abs=1e-6)


def test_noise_free_share(cfg: dict[str, Any]) -> None:
    """The declared share of curves has y = mu exactly; without the key nothing is drawn and nothing changes."""
    noisy, free = cfg["noise"], {**cfg["noise"], "noise_free_share": 0.1}
    rng = np.random.default_rng(12)
    draws = [nz.sample_noise_knobs(free, "in_range", rng) for _ in range(4000)]
    assert np.mean([d == {"noise_free": 1.0} for d in draws]) == pytest.approx(0.1, abs=0.02)
    assert set(nz.sample_noise_knobs({**free, "noise_free_share": 1.0}, "beyond", rng)) == {"beyond_floor_sd"}
    assert (nz.sample_noise_knobs(noisy, "late", np.random.default_rng(3))
            != nz.sample_noise_knobs({**free, "noise_free_share": 0.0}, "late", np.random.default_rng(3)))   # one extra draw

    mu, g = _logistic_mean(rng)
    g = max(g, 0.05)
    mu = mu - mu.min() + g
    params = nz.solve_noise(mu, g, {"noise_free": 1.0}, free)
    assert np.allclose(nz.draw_responses(mu, g, params, rng), mu, rtol=0, atol=1e-12)
    assert np.array_equal(nz.expected_response(mu, params), mu) and not nz.noise_variance(mu, g, params).any()
    assert params.record() == {"sigma_floor": 0.0, "floor_mean": 0.0, "floor_cv": noisy["floor_cv"], "noise_free": 1.0}
    with pytest.raises(ValueError, match="infinite"):
        nz.analytic_snr_db(mu, g, params)
    with pytest.raises(ValueError, match="no other keys"):
        nz.solve_noise(mu, g, {"noise_free": 1.0, "snr_db": 5.0}, free)
    with pytest.raises(ValueError, match="noise_free_share"):
        nz.sample_noise_knobs({**free, "noise_free_share": 1.5}, "in_range", rng)
