"""Synthetic-only validation of the prior-predictive check estimator (plan Step 4).

Committed with the declaration and BEFORE the check reads any real response: the estimator must recover what the
generator put in on curves where the truth is known, and the read-out must run end to end on synthetic stand-ins.
"""
from __future__ import annotations

import copy
import os
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.analysis import recruitment_prior_check as ppc
from pfns4neurostim.seeding import rng_for

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CHECK = os.path.join(_ROOT, "configs", "generator", "prior_predictive_check_mvp.yaml")
N_DRAWS = 300
DENSE_LEVELS = 64
DENSE_REPEATS = 4
S50_MEDIAN_ATOL = 0.02          # dense, high-SNR, in-range curves
WIDTH_MEDIAN_RTOL = 0.2
SNR_MEDIAN_ATOL_DB = 1.0
SNR_TARGET_DB = 10.0
HIGH_SNR_DB = 25.0


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    cwd = os.getcwd()
    os.chdir(_ROOT)
    try:
        return ppc.load_check_config(_CHECK)
    finally:
        os.chdir(cwd)


def _design(levels: int, repeats: int) -> ppc.TaskDesign:
    return ppc.TaskDesign(group="synthetic_test", task_id=f"dense_{levels}x{repeats}",
                          x=np.linspace(0.0, 1.0, levels), counts=np.full(levels, repeats, dtype=np.int64))


def _generator(cfg: dict[str, Any], *, case: str, s50: list[float] | None = None, width: list[float] | None = None,
               snr_db: list[float] | None = None) -> dict[str, Any]:
    gen = copy.deepcopy(cfg["generator"])
    gen["recruitment_moment"]["weights"] = {k: float(k == case) for k in gen["recruitment_moment"]["weights"]}
    if s50 is not None:
        gen["recruitment_moment"][case]["s50"] = s50
    if width is not None:
        gen["steepness"]["rise_width"] = width
    if snr_db is not None:
        gen["noise"]["snr_db"] = snr_db
    return gen


def _stats(cfg: dict[str, Any], gen: dict[str, Any], design: ppc.TaskDesign, n: int = N_DRAWS) -> pd.DataFrame:
    rows = []
    for m in range(n):
        trials, truth = ppc.synthetic_trials(gen, design, rng_for("ppc-test", design.task_id, m))
        rows.append({**ppc.curve_statistics(design.x, trials, cfg["statistics"]), **truth})
    return pd.DataFrame(rows)


def test_header_declares_before_reading() -> None:
    with open(_CHECK, encoding="utf-8") as fh:
        header = fh.read().split("\nname:", 1)[0]
    assert "DECLARED BEFORE ANY REAL RESPONSE WAS READ" in header and "REPORTED, not gated" in header


def test_crossing_interpolates_linearly() -> None:
    x = np.array([0.0, 0.5, 1.0])
    u = np.array([0.0, 0.2, 1.0])
    assert ppc.crossing(x, u, 0.6) == pytest.approx(0.75)
    assert ppc.crossing(x, u, 0.0) == 0.0


def test_s50_and_width_recovered_on_dense_high_snr_curves(cfg: dict[str, Any]) -> None:
    gen = _generator(cfg, case="in_range", s50=[0.3, 0.7], width=[0.1, 0.3], snr_db=[HIGH_SNR_DB, HIGH_SNR_DB])
    df = _stats(cfg, gen, _design(DENSE_LEVELS, DENSE_REPEATS))
    assert not df["flat"].any()
    assert np.median(np.abs(df["s50_hat"] - df["s50_true"])) < S50_MEDIAN_ATOL
    assert np.median(np.abs(df["width_hat"] / df["rise_width_true"] - 1.0)) < WIDTH_MEDIAN_RTOL


def test_bias_corrected_snr_recovers_the_target(cfg: dict[str, Any]) -> None:
    gen = _generator(cfg, case="in_range", s50=[0.3, 0.7], width=[0.1, 0.3], snr_db=[SNR_TARGET_DB, SNR_TARGET_DB])
    df = _stats(cfg, gen, _design(DENSE_LEVELS, DENSE_REPEATS))
    assert (df["snr_method"] == "bias_corrected").all()
    assert abs(np.median(df["snr_db_hat"].astype(float)) - SNR_TARGET_DB) < SNR_MEDIAN_ATOL_DB


def test_single_trial_designs_fall_back_to_the_residual_snr(cfg: dict[str, Any]) -> None:
    gen = _generator(cfg, case="in_range")
    df = _stats(cfg, gen, _design(DENSE_LEVELS, 1), n=50)
    assert set(df["snr_method"]) <= {"residual", "residual_below_noise"}


def test_never_recruited_curves_read_as_flat(cfg: dict[str, Any]) -> None:
    df = _stats(cfg, _generator(cfg, case="beyond"), _design(DENSE_LEVELS, DENSE_REPEATS))
    assert df["flat"].mean() > 0.9


def test_saturation_rule_separates_early_rises_from_late_ones(cfg: dict[str, Any]) -> None:
    early = _stats(cfg, _generator(cfg, case="in_range", s50=[0.2, 0.4], width=[0.05, 0.1],
                                   snr_db=[HIGH_SNR_DB, HIGH_SNR_DB]), _design(DENSE_LEVELS, DENSE_REPEATS))
    late = _stats(cfg, _generator(cfg, case="late", s50=[1.1, 1.3], snr_db=[HIGH_SNR_DB, HIGH_SNR_DB]),
                  _design(DENSE_LEVELS, DENSE_REPEATS))
    assert early["saturated"].astype(float).mean() > 0.95
    assert late.loc[~late["flat"], "saturated"].astype(float).mean() < 0.05


def test_end_to_end_on_synthetic_stand_ins(cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Any
                                           ) -> None:
    """run_check -> percentiles -> summarise -> figure, with synthetic curves standing in for the real tasks."""
    small = copy.deepcopy(cfg)
    small["synthetic"]["n_synthetic_per_task"] = 30
    designs = [ppc.TaskDesign(group=g, task_id=f"{g}/{i}", x=np.linspace(0, 1, 8 + i), counts=np.full(8 + i, 2))
               for g in ("hbmep_monopolar", "ninds_apb") for i in range(4)]

    def fake_real(_cfg: Any, _root: str) -> list[tuple[ppc.TaskDesign, list[np.ndarray]]]:
        return [(d, ppc.synthetic_trials(cfg["generator"], d, rng_for("stand-in", d.task_id))[0]) for d in designs]

    monkeypatch.setattr(ppc, "real_designs", fake_real)
    tidy, curves = ppc.run_check(small, "unused")
    assert len(tidy) == len(designs) * (1 + 30)
    assert set(tidy["source"]) == set(ppc.SOURCES)
    pct = ppc.percentiles(tidy, cfg["readout"])
    ok = pct[pct["status"] == "ok"]
    assert ok["percentile"].between(0, 1).all()
    summary = ppc.summarise(tidy, pct)
    assert {"flat_share", "saturated_share", "inside_band_s50_hat"} <= set(summary["quantity"])

    from pfns4neurostim.visualization.recruitment_prior import prior_predictive_check
    paths = prior_predictive_check(tidy, curves, summary, str(tmp_path))
    assert paths and all(p.endswith(".svg") and os.path.exists(p) for p in paths)
