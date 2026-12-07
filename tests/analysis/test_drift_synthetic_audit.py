"""Three-ground-truth audit of the synthetic drift benchmark: hand-built ``origins`` / ``obs`` tables with known answers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.analysis import drift_synthetic_audit as audit

BOOT = dict(n_boot=300, ci_level=0.9, seed=0)
MODELS = ("tabpfn_v2_5_t", "gp_drift", "gp_forget")
IMPLANT = "synth_swap_fast_sweeps"
BASE = {"tabpfn_v2_5_t": 0.1, "gp_drift": 0.2, "gp_forget": 0.3}


def make_tables(n_draws: int = 6, n_origins: int = 4, n_steps: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """True regret: tabpfn 0.1 < gp_drift 0.2 < gp_forget 0.3; the symmetric ground truth reverses the order (0.4 - base).

    The symmetric ground truth is undefined at origin 0 and the future one at origin 1.
    """
    rng = np.random.default_rng(0)
    rows, obs = [], []
    for d in range(n_draws):
        for m in MODELS:
            for k in range(n_origins):
                shift = 0.01 * rng.standard_normal()
                rows.append({"implant": IMPLANT, "muscle": f"draw{d:02d}", "model": m, "origin": k,
                             "regret_true": BASE[m] + shift, "true_has_gt": True,
                             "regret_rel": 0.4 - BASE[m] + shift if k != 0 else np.nan, "pick_has_gt": k != 0,
                             "regret_future": BASE[m] + shift if k != 1 else np.nan, "future_has_gt": k != 1})
                for s in range(1, n_steps + 1):
                    obs.append({"implant": IMPLANT, "muscle": f"draw{d:02d}", "model": m, "origin": k, "j": 10 * k + s,
                                "steps_ahead": s, "mu": 1.0 + 0.1 * s + d, "mean_err": BASE[m] * s * (1 if d % 2 else -1),
                                "exp_crps": BASE[m] + 0.01 * s})
    return pd.DataFrame(rows), pd.DataFrame(obs)


def test_split_implant() -> None:
    assert audit.split_implant("synth_swap_fast_sweeps") == ("swap_fast", "sweeps")
    assert audit.split_implant("synth_null_shuffle") == ("null", "shuffle")
    for bad in ("rat3_C6_300uA", "synth_sweeps", "synth__sweeps"):
        with pytest.raises(ValueError, match="not a synthetic implant"):
            audit.split_implant(bad)


def test_regret_table_estimates_intervals_and_defined_shares() -> None:
    origins, _ = make_tables()
    t = audit.regret_table(origins, **BOOT)
    assert len(t) == len(MODELS) * 3 * 2 and set(t["scenario"]) == {"swap_fast"} and set(t["protocol"]) == {"sweeps"}
    g = t.set_index(["model", "ground_truth", "restricted"])
    assert g.loc[("gp_drift", "true", False), "has_gt_rate"] == 1.0
    assert g.loc[("gp_drift", "symmetric", False), "has_gt_rate"] == pytest.approx(3 / 4)
    assert g.loc[("gp_drift", "future", False), "has_gt_rate"] == pytest.approx(3 / 4)
    assert g.loc[("gp_drift", "true", True), "has_gt_rate"] == pytest.approx(2 / 4)      # origins 2 and 3 have all three
    for model in MODELS:
        r = g.loc[(model, "true", False)]
        assert r["ci_low"] <= r["mean_regret"] <= r["ci_high"] and r["n_draws"] == 6
    assert g.loc[("tabpfn_v2_5_t", "true", False), "mean_regret"] == pytest.approx(0.1, abs=0.02)
    # the restricted mean uses origins 2 and 3 only: recompute it by hand for one model
    sub = origins[(origins["model"] == "gp_forget") & origins["origin"].isin([2, 3])]
    want = sub.groupby("muscle")["regret_rel"].mean().mean()
    assert g.loc[("gp_forget", "symmetric", True), "mean_regret"] == pytest.approx(want)
    pd.testing.assert_frame_equal(t, audit.regret_table(origins, **BOOT))              # seeded: reproducible


def test_rank_agreement_is_one_for_the_same_ranking_and_minus_one_for_the_reversed() -> None:
    origins, _ = make_tables()
    tau = audit.rank_agreement_table(audit.regret_table(origins, **BOOT)).set_index(["restricted", "ground_truth"])
    assert tau.loc[(False, "future"), "kendall_tau"] == pytest.approx(1.0)              # same order as the true one
    assert tau.loc[(False, "symmetric"), "kendall_tau"] == pytest.approx(-1.0)          # reversed
    assert set(tau["n_models"]) == {3} and set(tau["reference"]) == {"true"}


def test_contrasts_are_paired_differences_with_the_sign_of_the_better_model() -> None:
    origins, obs = make_tables()
    c = audit.contrast_table(origins, obs, **BOOT).set_index(["b", "metric"])
    assert set(c.index.get_level_values("metric")) == {"regret_symmetric", "regret_future", "regret_true",
                                                       "abs_err_per_range", "exp_crps_per_range"}
    r = c.loc[("gp_drift", "regret_true")]
    assert r["a"] == "tabpfn_v2_5_t" and r["mean_diff"] == pytest.approx(-0.1, abs=0.01) and r["ci_high"] < 0   # a is better
    assert c.loc[("gp_forget", "regret_true"), "mean_diff"] == pytest.approx(-0.2, abs=0.01)
    assert c.loc[("gp_drift", "regret_symmetric"), "mean_diff"] == pytest.approx(0.1, abs=0.01)   # the reversed ground truth
    assert (c["n_draws"] == 6).all()
    # a contrast whose model was not run is left out
    only = audit.contrast_table(origins[origins["model"] != "gp_forget"], obs, **BOOT)
    assert set(only["b"]) == {"gp_drift"}


def test_error_by_steps_normalises_by_the_truth_range_and_averages_over_draws() -> None:
    _, obs = make_tables()
    e = audit.error_by_steps_table(obs)
    assert set(e["steps_ahead"]) == {1, 2, 3} and set(e["scenario"]) == {"swap_fast"}
    # channel d: mu spans 1.1 + d .. 1.3 + d over its targets, so the range is 0.2; tabpfn has |error| 0.1 s at step s
    row = e[(e["model"] == "tabpfn_v2_5_t") & (e["steps_ahead"] == 2)].iloc[0]
    assert row["abs_err_mean"] == pytest.approx(0.1 * 2 / 0.2) and row["n_draws"] == 6
    assert row["err_mean"] == pytest.approx(0.0, abs=1e-12)                              # signs alternate over draws (3 + 3)
    with pytest.raises(RuntimeError, match="constant"):
        audit.error_by_steps_table(obs.assign(mu=1.0))


def test_audit_tables_and_missing_columns() -> None:
    origins, obs = make_tables()
    out = audit.audit_tables(origins, obs, **BOOT)
    assert set(out) == {"audit_regret", "audit_rank_agreement", "audit_contrasts", "audit_error_by_steps"}
    with pytest.raises(ValueError, match="not a synthetic drift-forecast run"):
        audit.regret_table(origins.drop(columns="regret_true"), **BOOT)
