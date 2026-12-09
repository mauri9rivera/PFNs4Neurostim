"""*Within-session drift tracking* figure (Hyp E, Step 7): the rank table and the assembled figure."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_drift_forecast_figures as base  # noqa: E402 - same test directory (rootdir import)
from pfns4neurostim.visualization import style
from pfns4neurostim.visualization import drift_tracking as dt


def _scores() -> pd.DataFrame:
    """Two channels x three models with hand-set scores."""
    rows = []
    for muscle, vals in (("m0", {"a": (1.0, -1.0, 0.80, 0.0), "b": (2.0, -2.0, 0.70, 0.1), "c": (3.0, -3.0, 0.95, 0.2)}),
                         ("m1", {"a": (2.0, -1.0, 0.85, 0.3), "b": (1.0, -2.0, 0.80, 0.1), "c": (3.0, -0.5, 0.60, 0.1)})):
        for model, (crps, ls, cov, reg) in vals.items():
            rows.append(dict(implant="imp", muscle=muscle, model=model, crps_sum=crps, mean_log_score=ls, pit_coverage=cov,
                             mean_regret_rel=reg))
    return pd.DataFrame(rows)


def test_rank_table_hand_values() -> None:
    t = dt.rank_table(_scores(), 0.8, models=["a", "b", "c"])
    # crps: m0 a1 b2 c3, m1 b1 a2 c3 -> a 1.5, b 1.5, c 3
    np.testing.assert_allclose(t["crps"], [1.5, 1.5, 3.0])
    # log score (higher better): m0 a1 b2 c3, m1 c1 a2 b3 -> a 1.5, b 2.5, c 2
    np.testing.assert_allclose(t["log_score"], [1.5, 2.5, 2.0])
    # |coverage - 0.8|: m0 a 0, b .1, c .15 -> 1 2 3; m1 b 0, a .05, c .2 -> a 2, b 1, c 3
    np.testing.assert_allclose(t["pit"], [1.5, 1.5, 3.0])
    # regret: m0 a1 b2 c3; m1 b, c tie (1.5), a 3 -> a 2, b 1.75, c 2.25
    np.testing.assert_allclose(t["regret"], [2.0, 1.75, 2.25])
    assert t.attrs["n_channels"] == 2 and list(t.columns) == [k for k, _, _ in style.DRIFT_RANK_METRICS]


def test_rank_table_refuses_a_channel_missing_a_model() -> None:
    s = _scores()
    with pytest.raises(ValueError, match="lack"):
        dt.rank_table(s[~((s["muscle"] == "m1") & (s["model"] == "c"))], 0.8, models=["a", "b", "c"])


def _per_sweep(implants: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for implant in implants:
        for muscle in ("m0", "m1"):
            for s in range(base.N_S):
                rows.append(dict(implant=implant, muscle=muscle, sweep=s, sweep_complete=s != 1,
                                 sweep_mean_rel=0.1 * s - (3.0 if s == 0 else 0.0)))
    return pd.DataFrame(rows)


def test_drift_tracking_figure_renders(tmp_path: Path) -> None:
    """Two rows: (a) sweep means of the chosen implant beside (b) the rank matrix, then (c) the example forecast."""
    t = base.make_tables()
    cf = base.make_cf()
    fig = dt.plot_drift_tracking(_per_sweep(("imp_a", "imp_b")), cf, t["channel_scores"], nominal_coverage=0.8,
                                 sweep_mean_implants=["imp_b"], example_models=("tabpfn_v2_5_t", "gp_static"),
                                 example_n_top=2, score_models=("tabpfn_v2_5_t", "gp_static", "gp_drift"),
                                 provisional_implants=("imp_b",))
    assert len(fig.axes) == 4                                                    # (c): one panel per top electrode
    ax_a, ax_b, ax_c, ax_c2 = fig.axes
    assert ax_c.get_xlabel() == style.axis_label("stimulation") and ax_c2.get_title().endswith("2nd best (#4)")
    texts = [tx.get_text() for ax in fig.axes for tx in ax.texts]
    assert {"(a)", "(b)", "(c)"} <= set(texts) and "(d)" not in texts
    assert style.DRIFT_PROVISIONAL_MARK in ax_a.get_title()                     # imp_b, the only (a) implant
    # (a) and (b) share the top row; (c) sits below both
    pa, pb, pc = (ax.get_position() for ax in (ax_a, ax_b, ax_c))
    assert abs(pa.y0 - pb.y0) < 0.05 and pc.y1 < min(pa.y0, pb.y0) and pb.x0 > pa.x1
    assert abs(ax_c2.get_position().y0 - pc.y0) < 0.05 and ax_c2.get_position().x0 > pc.x1
    rank_rows = [tl.get_text() for tl in ax_b.get_yticklabels()]
    assert rank_rows == [style.model_label(m) for m in ("tabpfn_v2_5_t", "gp_static", "gp_drift")]
    assert any(tx.get_text() == style.DRIFT_PROVISIONAL_NOTE for tx in fig.texts)
    out = style.save_figure(fig, str(tmp_path), "tracking")
    assert Path(out[0]).suffix == ".svg"


def test_drift_tracking_rejects_a_model_not_run_on_the_example() -> None:
    t = base.make_tables()
    with pytest.raises(ValueError, match="not run"):
        dt.plot_drift_tracking(_per_sweep(("imp_a",)), base.make_cf(models=("gp_static",)), t["channel_scores"],
                               nominal_coverage=0.8, example_models=("tabpfn_v2_5_t",))
    with pytest.raises(ValueError, match="sweep_mean_implants"):
        dt.plot_drift_tracking(_per_sweep(("imp_a",)), base.make_cf(), t["channel_scores"], nominal_coverage=0.8,
                               sweep_mean_implants=["nope"], example_models=("gp_static",))


def test_forecast_ranks_pools_then_one_panel_per_implant() -> None:
    s = pd.concat([_scores().assign(implant="rat3_C6_300uA"), _scores().assign(implant="rat2_C6_300uA")],
                  ignore_index=True)
    names = {"a": "tabpfn_v2_5_t", "b": "gp_static", "c": "gp_drift"}               # labels come from style
    s = s.assign(model=s["model"].map(names))
    models = list(names.values())
    fig = dt.plot_forecast_ranks(s, nominal_coverage=0.8, models=models)
    panels = [ax for ax in fig.axes if ax.images]
    assert len(panels) == 3
    assert panels[0].get_title().startswith(style.DRIFT_RANK_POOLED_NAME)
    pooled = dt.rank_table(s, 0.8, models=models).to_numpy(float)
    np.testing.assert_allclose(panels[0].images[0].get_array(), pooled)
    one = dt.rank_table(s[s["implant"] == "rat2_C6_300uA"], 0.8, models=models).to_numpy(float)
    np.testing.assert_allclose(panels[2].images[0].get_array(), one)


def test_forecast_ranks_layout_puts_panels_in_rows_with_square_cells() -> None:
    """Synthetic layout (2026-12-08): drift scenarios on row 1, then no drift and the drift scenarios pooled."""
    s = pd.concat([_scores().assign(implant=i) for i in ("synth_null_shuffle", "synth_gain_shuffle",
                                                          "synth_swap_fast_shuffle")], ignore_index=True)
    names = {"a": "tabpfn_v2_5_t", "b": "gp_static", "c": "gp_drift"}
    s = s.assign(model=s["model"].map(names))
    models, drift = list(names.values()), ["synth_gain_shuffle", "synth_swap_fast_shuffle"]
    layout = [[(i, [i]) for i in drift], [("No drift", ["synth_null_shuffle"]), ("Drift", drift)]]
    fig = dt.plot_forecast_ranks(s, nominal_coverage=0.8, models=models, layout=layout)
    panels = [ax for ax in fig.axes if ax.images]
    assert [ax.get_title().split("\n")[0] for ax in panels] == [*drift, "No drift", "Drift"]
    assert all(ax.get_aspect() == 1.0 for ax in panels)
    pooled = dt.rank_table(s[s["implant"].isin(drift)], 0.8, models=models).to_numpy(float)
    np.testing.assert_allclose(panels[-1].images[0].get_array(), pooled)
    with pytest.raises(ValueError, match="none of"):
        dt.plot_forecast_ranks(s, nominal_coverage=0.8, models=models, layout=[[("x", ["nope"])]])
