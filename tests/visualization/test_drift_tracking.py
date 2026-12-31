"""*Spinal drift* and *Synthetic drift* figures (Hyp E): the rank table and the assembled figures."""
from __future__ import annotations

from dataclasses import replace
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


# ----------------------------------------------------------------------------------- Synthetic drift (2026-12-09)
def test_example_electrodes_early_late_then_next_best() -> None:
    truth = np.zeros((10, 5))
    truth[:, 0] = np.linspace(2.0, 0.0, 10)          # best at the start, fades
    truth[:, 3] = np.linspace(0.0, 2.5, 10)          # best at the end
    truth[:, 1] = 1.1                                # next best by session mean
    truth[:, 2] = 0.5
    assert dt.example_electrodes(truth) == (0, 3, 1)
    with pytest.raises(ValueError, match="does not move"):
        dt.example_electrodes(np.tile(np.arange(5.0), (4, 1)))


def _synthetic_example() -> "dt.ChannelForecast":
    """The base channel with an exact truth whose best electrode moves (#5 at the start, #0 at the end)."""
    cf = base.make_cf(models=("tabpfn_v2_5_t", "gp_static", "gp_drift"))
    truth = np.repeat(cf.gt, cf.window, axis=0)                                  # [S * window, E]
    truth[-1, 0] = truth.max() + 1.0
    return replace(cf, truth=truth)


def test_synthetic_drift_figure_renders(tmp_path: Path) -> None:
    """(a) a 2 x 2 grid of truth maps beside (b) the rank matrix, then (c) three example electrodes."""
    cf = _synthetic_example()
    t = base.make_tables()
    maps = [(name, cf.truth) for name in ("No drift", "Gain", "Migration", "Swap")]
    fig = dt.plot_synthetic_drift(maps, base.GRID, t["channel_scores"], cf, nominal_coverage=0.8,
                                  example_title="Example: Migration, draw00",
                                  example_models=("tabpfn_v2_5_t", "gp_static"),
                                  score_models=("tabpfn_v2_5_t", "gp_static", "gp_drift"))
    titles = [ax.get_title() for ax in fig.axes]
    assert sum(tt.startswith(("No drift", "Gain", "Migration", "Swap")) for tt in titles) == 4
    assert titles[0].endswith("stimulation 0") and titles[1].endswith(f"stimulation {cf.truth.shape[0] - 1}")
    early, late, _ = dt.example_electrodes(cf.truth)
    assert any(tt.endswith(style.SYNTHETIC_DRIFT_EXAMPLE_TITLES[0].format(electrode=early)) for tt in titles)
    assert any(tt.endswith(style.SYNTHETIC_DRIFT_EXAMPLE_TITLES[1].format(electrode=late)) for tt in titles)
    texts = [tx.get_text() for ax in fig.axes for tx in ax.texts]
    assert {"(a)", "(b)", "(c)"} <= set(texts)
    # panel (c): no forecast-origin lines, no window ground truth (2026-12-09), the exact truth kept
    example_axes = [ax for ax in fig.axes if ax.get_xlabel() == style.axis_label("stimulation")]
    assert len(example_axes) == 3
    for ax in example_axes:
        assert not ax.patches or all(type(p).__name__ != "StepPatch" for p in ax.patches)
        assert not any(ln.get_linestyle() == "-" and ln.get_color() == style.NEUTRAL_GREY for ln in ax.get_lines())
    legend = [tx.get_text() for tx in fig.legends[0].get_texts()]
    assert style.SYNTHETIC_DRIFT_TRUTH_LABEL in legend and not any("Ground truth" in lab for lab in legend)
    assert not any("Forecast origin" in lab for lab in legend)
    assert Path(style.save_figure(fig, str(tmp_path), "synthetic")[0]).suffix == ".svg"


def test_synthetic_drift_refuses_a_wrong_map_count_or_an_example_without_truth() -> None:
    cf = _synthetic_example()
    t = base.make_tables()
    with pytest.raises(ValueError, match=r"panel \(a\) holds"):
        dt.plot_synthetic_drift([("No drift", cf.truth)], base.GRID, t["channel_scores"], cf, nominal_coverage=0.8,
                                example_title="x", example_models=("gp_static",))
    with pytest.raises(ValueError, match="exact truth"):
        dt.plot_synthetic_drift([("m", cf.truth)] * 4, base.GRID, t["channel_scores"], replace(cf, truth=None),
                                nominal_coverage=0.8, example_title="x", example_models=("gp_static",))


@pytest.mark.parametrize("name, keys", [("spinal_drift.yaml", "_TRACKING_KEYS"), ("synthetic_drift.yaml", "_SYNTHETIC_KEYS")])
def test_paper_drift_configs_carry_exactly_their_builders_keys(name: str, keys: str) -> None:
    """Each configs/paper drift YAML names its builder's kind and holds exactly that builder's keys."""
    import yaml

    from pfns4neurostim.experiments import drift_forecast_figures as dff

    cfg = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "paper" / name).read_text(encoding="utf-8"))
    assert set(cfg) == getattr(dff, keys) and cfg["kind"] in dff.DRIFT_FIGURE_BUILDERS
