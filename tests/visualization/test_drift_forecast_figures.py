"""Drift-forecast figures (Hyp E) on small synthetic tables: every figure renders, one illustration per channel, the
candidates table has one row per channel, and the drift model identities in ``style.py`` hold.

The end-to-end replot of a (fake-model) run is in ``tests/experiments/test_drift_forecast_replot.py``.
"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from pfns4neurostim.analysis import drift_forecast as df_an  # noqa: E402
from pfns4neurostim.visualization import drift_forecast as viz  # noqa: E402
from pfns4neurostim.visualization import style  # noqa: E402

GRID = np.array([[i, j] for i in range(2) for j in range(3)], dtype=int)      # 6 electrodes on a 2 x 3 grid
N_E, N_S = GRID.shape[0], 8
ORIGINS = np.arange(2, N_S - 1)
MODELS = ("tabpfn_v2_5_t", "gp_static", "gp_drift", "persistence")


def make_cf(implant: str = "rat3_C5_200uA", muscle: str = "Left Biceps", models: tuple[str, ...] = MODELS,
            seed: int = 0) -> viz.ChannelForecast:
    """A channel with a rising response, a model-specific forecast bias and a few out-of-axis measurements."""
    rng = np.random.default_rng(seed)
    sweeps = np.arange(N_S)
    base = 1.0 + 0.5 * np.arange(N_E)[None, :] + 0.2 * sweeps[:, None]          # [S, E]
    measured = base + rng.normal(0, 0.05, base.shape)
    measured[3, N_E - 1] += 5.0                                                 # above the axis (best electrode)
    measured[4, :] = np.nan                                                     # a sweep nobody stimulated
    gt = base.copy()
    mean = {m: base[ORIGINS + 1] + 0.1 * i for i, m in enumerate(models)}
    lo = {m: v - 0.25 for m, v in mean.items()}
    hi = {m: v + 0.3 for m, v in mean.items()}
    pick = {m: np.full(ORIGINS.size, N_E - 1 - (i % 2)) for i, m in enumerate(models)}
    regret = {m: np.linspace(0.0, 0.3, ORIGINS.size) for m in models}
    log_score = {m: np.full(ORIGINS.size, -1.0 - i) for i, m in enumerate(models)}
    seen = np.stack([base[: k + 1].mean(axis=0) for k in ORIGINS])               # [K, E]
    # one hit per electrode per window, electrode e at stimulation s * N_E + e (window = N_E)
    s_idx, e_idx = np.nonzero(np.isfinite(measured))
    hits = pd.DataFrame({"j": s_idx * N_E + e_idx, "electrode": e_idx, "y": measured[s_idx, e_idx]})
    targets = pd.DataFrame([dict(model=m, origin=int(k), j=int((k + 1) * N_E + e), electrode=e, mean=mean[m][ki, e],
                                 q_lo=lo[m][ki, e], q_hi=hi[m][ki, e])
                            for m in models for ki, k in enumerate(ORIGINS) for e in range(N_E)])
    grid_mean = {m: v + 0.05 for m, v in mean.items()}                          # [K, E] at T + 1, != target means
    return viz.ChannelForecast(implant, muscle, GRID, sweeps, measured, gt, ORIGINS, mean, lo, hi, pick, regret,
                               log_score, seen, 1, 0.8, N_E, hits=hits, targets=targets, grid_mean=grid_mean)


def make_tables(implants: tuple[str, ...] = ("imp_a", "imp_b"), muscles: tuple[str, ...] = ("m0", "m1", "m2"),
                models: tuple[str, ...] = MODELS, with_nan_regret: bool = True) -> dict[str, pd.DataFrame]:
    """Score, origin, contrast and PIT tables with the columns of the experiment's tables."""
    rng = np.random.default_rng(1)
    rows, orows, hist = [], [], []
    for implant in implants:
        for muscle in muscles:
            for i, m in enumerate(models):
                rows.append(dict(implant=implant, muscle=muscle, model=m, n_targets=N_E * ORIGINS.size,
                                 crps_sum=float(rng.uniform(0.5, 2.0)) * (1 + 0.1 * i),
                                 mean_log_score=float(-1 - i - rng.random()), mean_regret_rel=float(rng.random() * 0.3),
                                 pit_coverage=float(0.7 + 0.2 * rng.random())))
                for k in ORIGINS:
                    orows.append(dict(implant=implant, muscle=muscle, model=m, origin=int(k), pick=int(k) % N_E,
                                      regret_rel=float(rng.random() * 0.2), n_targets=N_E,
                                      crps_sum=float(rng.uniform(0.1, 0.5)) * (1 + 0.1 * i)))
        for m in models:
            counts = rng.integers(5, 20, size=10)
            hist += [dict(implant=implant, model=m, bin=b, count=int(c), n=int(counts.sum())) for b, c in enumerate(counts)]
    origins = pd.DataFrame(orows)
    if with_nan_regret:
        origins.loc[0, "regret_rel"] = np.nan
    scores = pd.DataFrame(rows)
    c_rows, cc_rows = [], []
    pairs = [("named", "tabpfn_v2_5_t", "gp_static"), ("extra", "gp_drift", "gp_static")]
    for role, a, b in pairs:
        if a not in models or b not in models:
            continue
        for implant in implants:
            piv = scores[scores["implant"] == implant].pivot(index="muscle", columns="model", values="crps_sum")
            lr = np.log(piv[a] / piv[b])
            cc_rows += [dict(implant=implant, role=role, a=a, b=b, muscle=mu, log_ratio=float(v)) for mu, v in lr.items()]
            c_rows.append(dict(implant=implant, role=role, a=a, b=b, n_channels=len(lr), mean_log_ratio=float(lr.mean()),
                               ci_low=float(lr.min()), ci_high=float(lr.max()), ci_level=0.95, n_boot=10))
    return {"channel_scores": scores, "origins": origins, "pit_hist": pd.DataFrame(hist),
            "contrasts": pd.DataFrame(c_rows, columns=["implant", "role", "a", "b", "n_channels", "mean_log_ratio", "ci_low",
                                                       "ci_high", "ci_level", "n_boot"]),
            "channel_contrasts": pd.DataFrame(cc_rows, columns=["implant", "role", "a", "b", "muscle", "log_ratio"])}


def save(fig: matplotlib.figure.Figure, tmp_path: Path, name: str) -> list[str]:
    paths = style.save_figure(fig, str(tmp_path), name)
    assert paths == [str(tmp_path / f"{name}.svg")] and os.path.getsize(paths[0]) > 1000
    assert [p.suffix for p in tmp_path.iterdir()] == [".svg"] or all(p.suffix == ".svg" for p in tmp_path.iterdir())
    return paths


# ------------------------------------------------------------------------------------------- illustration
class TestIllustration:
    def test_renders_one_svg_with_the_package_layout(self, tmp_path: Path) -> None:
        fig = viz.plot_channel_illustration(make_cf())
        titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
        assert titles[:3] == ["best electrode (#5)", "2nd best (#4)", "3rd best (#3)"]
        # 3 top panels, 2 rows x (data seen, ground truth, 3 models) maps, a colorbar and the footer
        assert len(fig.axes) == 3 + 2 * (2 + 3) + 1 + 1
        assert fig.axes[0].get_xlabel() == style.axis_label("stimulation")
        assert not [t for ax in fig.axes for t in ax.texts]                          # no caption on the stimulation index
        save(fig, tmp_path, "ill")
        fig = viz.plot_channel_illustration(make_cf(), x_axis="window")
        assert len(fig.axes) == 4 + 2 * (2 + 3 + 1) + 1 + 1                          # measured ... data seen; + mean panel
        text = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
        assert "not causal" in text and "central 80 % interval" in text and "quantiles of its bar distribution" in text

    def test_model_labels_and_colours_come_from_style(self) -> None:
        fig = viz.plot_channel_illustration(make_cf())
        labels = {t.get_text() for t in fig.axes[-1].get_legend().get_texts()}
        for m in style.DRIFT_ILLUSTRATION_MODELS:
            assert any(style.model_label(m) in lab for lab in labels), m
        assert not any("80 % interval" in lab and "band" in lab for lab in labels)   # an SD band, never an "interval"
        line_colors = {ln.get_color() for ax in fig.axes[:3] for ln in ax.lines}
        assert {style.model_color(m) for m in style.DRIFT_ILLUSTRATION_MODELS} <= line_colors

    def test_only_present_models_are_drawn(self) -> None:
        cf = make_cf(models=("gp_static", "gp_drift"))
        fig = viz.plot_channel_illustration(cf)
        assert len(fig.axes) == 3 + 2 * (2 + 2) + 1 + 1
        with pytest.raises(ValueError, match="none of"):
            viz.plot_channel_illustration(cf, models=("tabpfn_v2_5_t",))

    def test_map_origins_and_n_top(self) -> None:
        cf = make_cf()
        fig = viz.plot_channel_illustration(cf, map_origins=[3], n_top=2)
        assert [ax.get_title() for ax in fig.axes[:2]] == ["best electrode (#5)", "2nd best (#4)"]
        with pytest.raises(ValueError, match="not in the channel"):
            viz.plot_channel_illustration(cf, map_origins=[99])
        with pytest.raises(ValueError, match="n_top"):
            viz.plot_channel_illustration(cf, n_top=0)

    def test_ring_sits_on_the_models_pick_and_star_on_the_ground_truth_best(self) -> None:
        cf = make_cf()
        fig = viz.plot_channel_illustration(cf, map_origins=[ORIGINS[-1]])
        maps = [ax for ax in fig.axes if len(ax.collections) == 3
                and isinstance(ax.collections[0], matplotlib.collections.QuadMesh)]   # mesh + star + ring
        assert len(maps) == 3
        star = maps[0].collections[1].get_offsets()[0]
        np.testing.assert_allclose(star, GRID[int(np.nanargmax(cf.gt[ORIGINS[-1] + 1]))])
        ring = maps[0].collections[2].get_offsets()[0]
        np.testing.assert_allclose(ring, GRID[int(cf.pick["tabpfn_v2_5_t"][-1])])

    def test_top_row_draws_every_hit_at_its_stimulation_and_every_forecast_at_its_target(self) -> None:
        """Each hit of the best electrode is a dot at its own stimulation index (the out-of-range one included), and
        each model's line passes through its targets of that electrode; nothing is drawn where nothing was delivered."""
        cf = make_cf(models=("gp_static",))
        fig = viz.plot_channel_illustration(cf, models=["gp_static"], unit_scale=False)
        ax, best = fig.axes[0], N_E - 1
        dots = [ln for ln in ax.lines if ln.get_marker() == "o" and ln.get_linestyle() == "None"][0]
        h = cf.hits[cf.hits["electrode"] == best].sort_values("j")
        np.testing.assert_array_equal(dots.get_xdata(), h["j"])
        np.testing.assert_allclose(dots.get_ydata(), h["y"])
        assert ax.get_ylim()[1] >= h["y"].max()                                    # the outlier hit is inside the axis
        line = [ln for ln in ax.lines if ln.get_color() == style.model_color("gp_static")][0]
        t = cf.targets[(cf.targets["electrode"] == best)].sort_values("j")
        np.testing.assert_array_equal(line.get_xdata(), t["j"])
        np.testing.assert_allclose(line.get_ydata(), t["mean"])
        origin_lines = [ln for ln in ax.lines if ln.get_xdata()[0] == ln.get_xdata()[-1]]
        assert sorted(ln.get_xdata()[0] for ln in origin_lines) == [(k + 1) * N_E for k in ORIGINS]

    def test_window_axis_keeps_the_mean_panel_and_off_axis_triangles(self) -> None:
        fig = viz.plot_channel_illustration(make_cf(), x_axis="window")
        assert [ax.get_title() for ax in fig.axes[:4]] == ["best electrode (#5)", "2nd best (#4)", "3rd best (#3)",
                                                             "mean of the 3 best"]
        assert fig.axes[0].get_xlabel() == style.axis_label("window")
        assert style.DRIFT_OFFSCALE_MARKERS[1] in {ln.get_marker() for ax in fig.axes[:4] for ln in ax.lines}
        with pytest.raises(ValueError, match="x_axis"):
            viz.plot_channel_illustration(make_cf(), x_axis="sweep")

    def test_channel_forecast_requires_the_hit_and_target_columns(self) -> None:
        cf = make_cf()
        with pytest.raises(ValueError, match="targets lacks columns"):
            replace(cf, targets=cf.targets.drop(columns="q_lo"))

    def test_undefined_ground_truth_everywhere_raises(self) -> None:
        cf = make_cf()
        bad = replace(cf, gt=np.full_like(cf.gt, np.nan))
        with pytest.raises(ValueError, match="undefined everywhere"):
            viz.plot_channel_illustration(bad)

    @pytest.mark.parametrize("unit_scale", [False, True])
    def test_band_is_the_stored_interval(self, unit_scale: bool) -> None:
        """The top-row band of the best electrode spans the model's stored lo / hi bounds (on the drawn scale)."""
        cf = make_cf(models=("gp_static",))
        fig = viz.plot_channel_illustration(cf, models=["gp_static"], unit_scale=unit_scale)
        band = fig.axes[0].collections[0].get_paths()[0].vertices                       # fill_between polygon
        best = int(np.argmax(np.nanmean(cf.gt, 0)))
        a, b = (np.nanmin(cf.measured), np.nanmax(cf.measured)) if unit_scale else (0.0, 1.0)
        span = b - a if unit_scale else 1.0
        assert band[:, 1].min() == pytest.approx((cf.lo["gp_static"][:, best].min() - a) / span)
        assert band[:, 1].max() == pytest.approx((cf.hi["gp_static"][:, best].max() - a) / span)
        assert fig.axes[0].get_ylabel() == style.axis_label("emg_response_unit" if unit_scale else "emg_response")

    def test_unit_scaled_maps_measured_to_0_1_and_keeps_scores(self) -> None:
        cf = make_cf()
        u = viz.unit_scaled(cf)
        assert np.nanmin(u.measured) == pytest.approx(0.0) and np.nanmax(u.measured) == pytest.approx(1.0)
        span = np.nanmax(cf.measured) - np.nanmin(cf.measured)
        for m in cf.mean:
            np.testing.assert_allclose(u.hi[m] - u.lo[m], (cf.hi[m] - cf.lo[m]) / span)
            np.testing.assert_array_equal(u.pick[m], cf.pick[m])
            np.testing.assert_array_equal(u.log_score[m], cf.log_score[m])
        flat = replace(cf, measured=np.full_like(cf.measured, 2.0))
        with pytest.raises(ValueError, match="no spread"):
            viz.unit_scaled(flat)

    def test_unordered_interval_and_bad_coverage_raise(self) -> None:
        cf = make_cf()
        with pytest.raises(ValueError, match="lo > hi"):
            replace(cf, lo=cf.hi, hi=cf.lo)
        with pytest.raises(ValueError, match="coverage"):
            replace(cf, coverage=1.0)

    def test_channel_forecast_validates_shapes(self) -> None:
        cf = make_cf()
        with pytest.raises(ValueError, match="measured has shape"):
            replace(cf, measured=cf.measured[:-1])

    def test_cells_without_a_forecast_are_grey_and_the_pick_ring_is_still_drawn(self, tmp_path: Path) -> None:
        """A partial target sweep leaves electrodes without a forecast: NaN cells, grey, and a pick that may sit on one."""
        cf = make_cf()
        mean = {m: v.copy() for m, v in cf.mean.items()}
        mean["gp_static"][-1, [0, int(cf.pick["gp_static"][-1])]] = np.nan          # last origin: the pick itself is NaN
        cf = replace(cf, mean=mean)
        fig = viz.plot_channel_illustration(cf, map_origins=[ORIGINS[-1]], x_axis="window")
        maps = [ax for ax in fig.axes if len(ax.collections) == 3
                and isinstance(ax.collections[0], matplotlib.collections.QuadMesh)]
        gp = [ax for ax in maps if ax.get_title().startswith("GP static")][0]
        assert gp.collections[0].get_array().mask.sum() == 2                         # the two NaN cells are masked
        assert gp.collections[0].get_cmap()(np.ma.masked)[:3] == matplotlib.colors.to_rgb(style.NEUTRAL_GREY)
        np.testing.assert_allclose(gp.collections[2].get_offsets()[0], GRID[int(cf.pick["gp_static"][-1])])   # ring drawn
        save(fig, tmp_path, "nan_cells")

    def test_stimulation_maps_are_the_full_grid_forecast_after_the_data_seen(self) -> None:
        """On the stimulation index every model map is grid_mean at T + 1 (no grey cell, even where the target means are
        NaN), the first map is the data seen through T, and labels count stimulations."""
        cf = make_cf()
        mean = {m: v.copy() for m, v in cf.mean.items()}
        mean["gp_static"][-1, :2] = np.nan                                           # targets missed: maps unaffected
        cf = replace(cf, mean=mean)
        k = int(ORIGINS[-1])
        fig = viz.plot_channel_illustration(cf, map_origins=[k], unit_scale=False)
        maps = [ax for ax in fig.axes if ax.collections and isinstance(ax.collections[0], matplotlib.collections.QuadMesh)]
        assert len(maps) == 2 + len(style.DRIFT_ILLUSTRATION_MODELS)
        t = (k + 1) * N_E - 1
        assert maps[0].get_title() == style.DRIFT_ILLUSTRATION_TEXT["map_seen_stimulation"].format(t=t)
        assert maps[0].get_ylabel() == style.DRIFT_ILLUSTRATION_TEXT["row_label_stimulation"].format(t=t, t1=t + 1)
        assert not any("window" in ax.get_title() for ax in maps)
        gp = [ax for ax in maps if ax.get_title().startswith(style.model_label("gp_static"))][0]
        arr = gp.collections[0].get_array()
        assert not np.ma.getmaskarray(arr).any()
        want = viz._grid_image(cf.grid_mean["gp_static"][-1], GRID)
        np.testing.assert_allclose(np.ma.getdata(arr).ravel(), np.ma.getdata(want).ravel())

    def test_stimulation_maps_need_a_complete_grid_mean(self) -> None:
        cf = make_cf()
        with pytest.raises(ValueError, match="need grid_mean"):
            viz.plot_channel_illustration(replace(cf, grid_mean=None))
        viz.plot_channel_illustration(replace(cf, grid_mean=None), x_axis="window")   # the window view does not
        holed = {m: v.copy() for m, v in cf.grid_mean.items()}
        holed["gp_static"][0, 0] = np.nan
        with pytest.raises(ValueError, match="every electrode"):
            replace(cf, grid_mean=holed)
        with pytest.raises(ValueError, match="grid_mean models"):
            replace(cf, grid_mean={"gp_static": cf.grid_mean["gp_static"]})

    def test_one_illustration_per_channel(self, tmp_path: Path) -> None:
        channels = [make_cf("imp_a", m, seed=i) for i, m in enumerate(("m0", "m1", "m2"))]
        for cf in channels:
            style.save_figure(viz.plot_channel_illustration(cf), str(tmp_path), f"{cf.implant}__{cf.muscle}")
        assert sorted(p.name for p in tmp_path.iterdir()) == [f"imp_a__m{i}.svg" for i in range(3)]


# ------------------------------------------------------------------------------------------- summary figures
class TestSummaries:
    def test_score_strip_renders_without_a_crps_ratio(self, tmp_path: Path) -> None:
        t = make_tables()
        fig = viz.plot_forecast_scores(t["channel_scores"], nominal_coverage=0.8)
        assert len(fig.axes) == len(style.DRIFT_SCORE_PANELS)
        assert not any("CRPS" in ax.get_xlabel() for ax in fig.axes)
        ylabels = [tl.get_text() for tl in fig.axes[0].get_yticklabels()]
        assert ylabels == [style.model_label(m) for m in MODELS]
        save(fig, tmp_path, "scores")

    def test_score_strip_draws_one_row_per_group(self) -> None:
        t = make_tables()
        fig = viz.plot_forecast_scores(t["channel_scores"], nominal_coverage=0.8,
                                       groups=[("Drift", ["imp_b"]), ("No drift", ["imp_a"])])
        assert len(fig.axes) == 2 * len(style.DRIFT_SCORE_PANELS)
        n = len(style.DRIFT_SCORE_PANELS)
        assert [fig.axes[0].get_title(loc="left"), fig.axes[n].get_title(loc="left")] == ["Drift", "No drift"]
        with pytest.raises(ValueError, match="name no implant"):
            viz.plot_forecast_scores(t["channel_scores"], nominal_coverage=0.8, groups=[("x", ["nope"])])

    def test_response_ranges_match_the_display_scale(self) -> None:
        trials = pd.DataFrame(dict(implant="i", muscle="m", window=[0, 0, 0, 1, 1], electrode=[0, 0, 1, 0, 1],
                                   y=[1.0, 3.0, 5.0, 4.0, 10.0]))
        r = viz.response_ranges(trials)
        # (sweep, electrode) means: 2, 5, 4, 10 -> span 8
        assert r.to_dict("records") == [dict(implant="i", muscle="m", response_range=8.0)]
        with pytest.raises(ValueError, match="non-finite"):
            viz.response_ranges(trials.assign(y=[1.0, np.nan, 5.0, 4.0, 10.0]))

    def test_crps_per_range_is_absolute_and_refuses_a_missing_range(self) -> None:
        t = make_tables()["channel_scores"]
        ranges = t[["implant", "muscle"]].drop_duplicates().assign(response_range=2.0)
        out = viz.crps_per_range(t, ranges)
        np.testing.assert_allclose(out["crps_per_range"], t["crps_sum"] / t["n_targets"] / 2.0)
        with pytest.raises(ValueError, match="response range"):
            viz.crps_per_range(t, ranges.iloc[1:])

    def test_crps_over_session_one_panel_per_implant(self, tmp_path: Path) -> None:
        t = make_tables()
        ranges = t["channel_scores"][["implant", "muscle"]].drop_duplicates().assign(response_range=2.0)
        fig = viz.plot_crps_over_session(t["origins"], ranges, window=64, models=("tabpfn_v2_5_t", "gp_static", "absent"))
        assert len(fig.axes) == 2
        x = fig.axes[0].lines[0].get_xdata()
        np.testing.assert_array_equal(x, ORIGINS + 1)                          # the forecast window
        y = fig.axes[0].lines[0].get_ydata()
        on_j = viz.plot_crps_over_session(t["origins"], ranges, window=64, x_axis="stimulation",
                                          models=("tabpfn_v2_5_t", "gp_static"))
        np.testing.assert_array_equal(on_j.axes[0].lines[0].get_xdata(), 64 * (ORIGINS + 1))   # T + 1, same values
        np.testing.assert_array_equal(on_j.axes[0].lines[0].get_ydata(), y)
        assert on_j.axes[0].get_xlabel() == style.axis_label("forecast_stimulation")
        with pytest.raises(ValueError, match="x_axis"):
            viz.plot_crps_over_session(t["origins"], ranges, window=64, x_axis="sweep")
        assert [ln.get_label() for ln in fig.axes[0].lines] == [style.model_label(m) for m in ("tabpfn_v2_5_t", "gp_static")]
        save(fig, tmp_path, "session")
        with pytest.raises(ValueError, match="none of"):
            viz.plot_crps_over_session(t["origins"], ranges, window=64, models=("absent",))

    def test_pit_histograms_one_panel_per_implant_and_model(self, tmp_path: Path) -> None:
        t = make_tables()
        fig = viz.plot_pit_histograms(t["pit_hist"])
        assert len(fig.axes) == 2 * len(MODELS)
        first = fig.axes[0].patches
        assert len(first) == 10                                              # the histogram bars (10 PIT bins)
        save(fig, tmp_path, "pit")

    def test_cumulative_regret_counts_the_undefined_picks(self, tmp_path: Path) -> None:
        t = make_tables(with_nan_regret=True)
        fig = viz.plot_cumulative_regret(t["origins"], window=64)
        notes = [tx.get_text() for ax in fig.axes for tx in ax.texts]
        assert notes == [style.DRIFT_REGRET_UNDEFINED_NOTE.format(n=1)] * 2              # its implant + the pooled panel
        assert len(fig.axes) == t["origins"]["implant"].nunique() + 1
        # the running sum of a model line ends at the mean over channels of its total relative regret
        d = t["origins"][(t["origins"]["implant"] == "imp_a") & (t["origins"]["model"] == MODELS[0])]
        want = d.assign(r=d["regret_rel"].fillna(style.DRIFT_REGRET_UNDEFINED_VALUE)).groupby("muscle")["r"].sum().mean()
        line = [ln for ln in fig.axes[0].lines if ln.get_label() == style.model_label(MODELS[0])][0]
        assert line.get_ydata()[-1] == pytest.approx(want)
        save(fig, tmp_path, "regret")

    def test_cumulative_regret_one_channel_has_no_band(self) -> None:
        t = make_tables(implants=("imp_a",), muscles=("m0",), with_nan_regret=False)
        fig = viz.plot_cumulative_regret(t["origins"], window=64)
        assert not [c for c in fig.axes[0].collections]

    def test_cumulative_regret_pooled_panel_and_band_free_models(self) -> None:
        """The pooled panel's line at forecast number k is the mean over every channel of its running sum after k
        forecasts; GP static has a line but no band."""
        t = make_tables(with_nan_regret=False)
        o = t["origins"]
        model = [m for m in MODELS if m not in style.DRIFT_REGRET_NO_BAND_MODELS][0]
        fig = viz.plot_cumulative_regret(o, window=64,
                                         models=[model, "gp_static"] if "gp_static" in set(o["model"]) else [model])
        pooled = fig.axes[-1]
        line = pooled.lines[0]
        d = o[o["model"] == model].sort_values("origin")
        per_channel = d.groupby(["implant", "muscle"])["regret_rel"].apply(lambda r: r.cumsum().to_numpy())
        k_max = min(len(v) for v in per_channel)
        want = np.mean([v[k_max - 1] for v in per_channel])
        assert line.get_xdata()[k_max - 1] == k_max and line.get_ydata()[k_max - 1] == pytest.approx(want)
        if "gp_static" in set(o["model"]):
            for ax in fig.axes:
                assert len(ax.collections) == 1                                          # only the other model's band


# ------------------------------------------------------------------------------------------- candidates
def make_trials(implants: tuple[str, ...] = ("imp_a", "imp_b"), muscles: tuple[str, ...] = ("m0", "m1", "m2")) -> pd.DataFrame:
    rows = []
    for ii, implant in enumerate(implants):
        for mi, muscle in enumerate(muscles):
            for s in range(N_S):
                for e in range(N_E):
                    # m0 rises monotonically, m1 falls, m2 is flat: |rho| = 1, 1, undefined
                    y = (1.0 + 0.3 * s) * (e + 1) if mi == 0 else (3.0 - 0.2 * s) * (e + 1) if mi == 1 else float(e + 1)
                    rows.append(dict(implant=implant, muscle=muscle, window=s, electrode=e, y=y))
    return pd.DataFrame(rows)


class TestCandidates:
    def _table(self, **kw: object) -> pd.DataFrame:
        t = make_tables()
        return df_an.candidates_table(make_trials(), t["channel_scores"], t["origins"], a="tabpfn_v2_5_t", b="gp_static",
                                      gp_models=("gp_static", "gp_drift"), n_top=3, quarter_fraction=0.25, **kw)

    def test_one_row_per_channel_sorted_by_score(self) -> None:
        c = self._table()
        assert len(c) == 6 and set(zip(c["implant"], c["muscle"])) == {(i, m) for i in ("imp_a", "imp_b") for m in ("m0", "m1", "m2")}
        assert c["score"].is_monotonic_decreasing and list(c["rank_overall"]) == list(range(1, 7))
        assert sorted(c.groupby("implant")["rank_in_implant"].apply(list).iloc[0]) == [1, 2, 3]

    def test_drift_magnitude_columns(self) -> None:
        c = self._table().set_index(["implant", "muscle"])
        assert c.loc[("imp_a", "m0"), "rho_top"] == pytest.approx(1.0) and c.loc[("imp_a", "m1"), "rho_top"] == pytest.approx(-1.0)
        assert np.isnan(c.loc[("imp_a", "m2"), "rho_top"])                     # a flat channel has no monotonicity
        assert c.loc[("imp_a", "m0"), "fold_last_first"] > 1.0 > c.loc[("imp_a", "m1"), "fold_last_first"]
        assert c.loc[("imp_a", "m2"), "fold_last_first"] == pytest.approx(1.0)

    def test_named_contrast_columns_match_the_tables(self) -> None:
        t = make_tables()
        c = self._table().set_index(["implant", "muscle"])
        s = t["channel_scores"].set_index(["implant", "muscle", "model"])
        key = ("imp_b", "m1")
        want = s.loc[(*key, "tabpfn_v2_5_t"), "mean_log_score"] - s.loc[(*key, "gp_static"), "mean_log_score"]
        assert c.loc[key, "logscore_gap"] == pytest.approx(want)
        cc = t["channel_contrasts"]
        lr = cc[(cc["implant"] == "imp_b") & (cc["muscle"] == "m1") & (cc["role"] == "named")]["log_ratio"].iloc[0]
        assert c.loc[key, "crps_log_ratio"] == pytest.approx(lr)
        best_gp = max(s.loc[(*key, m), "mean_log_score"] for m in ("gp_static", "gp_drift"))
        assert c.loc[key, "logscore_gap_vs_best_gp"] == pytest.approx(
            s.loc[(*key, "tabpfn_v2_5_t"), "mean_log_score"] - best_gp)
        assert 0.0 <= c.loc[key, "pick_disagreement"] <= 1.0

    def test_held_implants_keep_their_numbers_but_are_not_ranked(self) -> None:
        t = make_tables()
        kw = dict(a="tabpfn_v2_5_t", b="gp_static", gp_models=("gp_static", "gp_drift"), n_top=3, quarter_fraction=0.25)
        free = df_an.candidates_table(make_trials(), t["channel_scores"], t["origins"], **kw)
        held = df_an.candidates_table(make_trials(), t["channel_scores"], t["origins"], held_implants=("imp_a",), **kw)
        assert len(held) == len(free) == 6 and not free["held"].any()
        h = held[held["held"]]
        assert set(h["implant"]) == {"imp_a"} and h["score"].isna().all() and h["rank_overall"].isna().all()
        assert h["rank_in_implant"].isna().all() and h["rho_top"].notna().sum() >= 2           # numbers kept
        assert list(held["held"]) == [False] * 3 + [True] * 3                                # held rows sort last
        live = held[~held["held"]]
        assert list(live["rank_overall"]) == [1, 2, 3] and live["score"].is_monotonic_decreasing
        assert set(live["implant"]) == {"imp_b"}

    def test_missing_models_give_nan_not_an_error(self) -> None:
        t = make_tables(models=("gp_static", "gp_drift"))
        c = df_an.candidates_table(make_trials(), t["channel_scores"], t["origins"], a="tabpfn_v2_5_t", b="gp_static",
                                   gp_models=("gp_static", "gp_drift"), n_top=3, quarter_fraction=0.25)
        assert len(c) == 6 and c["logscore_gap"].isna().all() and c["crps_log_ratio"].isna().all()
        flat = c["muscle"] == "m2"                                             # no monotonicity, no gap: unranked
        assert c.loc[~flat, "score"].notna().all() and c.loc[flat, "score"].isna().all()

    def test_argument_validation(self) -> None:
        with pytest.raises(ValueError, match="n_top"):
            df_an.drift_magnitude(make_trials(), 0, 0.25)
        with pytest.raises(ValueError, match="quarter_fraction"):
            df_an.drift_magnitude(make_trials(), 3, 0.9)


# ------------------------------------------------------------------------------------------- style identities
class TestDriftModelStyle:
    EXPECTED = {"tabpfn_v2_5_t": "TabPFN-2.5 + t", "tabpfn_v2_5": "TabPFN-2.5", "tabpfn_recency": "TabPFN-recency", "gp_static": "GP static",
                "gp_drift": "GP drift", "gp_forget": "GP forget", "gp_periodic_fixed": "GP periodic (960)",
                "gp_periodic_learned": "GP periodic (learned)", "persistence": "Persistence"}

    def test_labels_families_and_order(self) -> None:
        for key, label in self.EXPECTED.items():
            assert style.model_label(key) == label
        fam = {k: style.model_style(k).family for k in self.EXPECTED}
        assert fam == {"tabpfn_v2_5_t": "pfn", "tabpfn_v2_5": "pfn", "tabpfn_recency": "pfn", "gp_static": "gp", "gp_drift": "gp",
                       "gp_forget": "gp", "gp_periodic_fixed": "gp", "gp_periodic_learned": "gp", "persistence": "baseline"}
        assert set(style.DRIFT_MODEL_ORDER) == set(self.EXPECTED)
        assert style.model_color("persistence") == style.NEUTRAL_GREY
        assert style.model_style("tabpfn_v2_5_t").linestyle == "-" and style.model_style("gp_static").linestyle != "-"

    def test_adding_the_drift_models_moved_no_existing_colour(self) -> None:
        pinned = {"tabpfn_v2_5": "#0072B2", "gp_mll": "#D55E00", "gp_naive": "#7B970C", "gp_bayes": "#F15555",
                  "gp_oracle": "#943838", "gp_mll_frozen": "#DF9068", "gp_deep_kernel": "#5C5923", "gp_mll_lbfgs": "#CA982B"}
        for key, color in pinned.items():
            assert style.model_color(key) == color, key

    def test_drift_gps_are_distinct_from_each_other_and_from_the_gp_anchor(self) -> None:
        drift_gps = ("gp_static", "gp_drift", "gp_forget", "gp_periodic_fixed", "gp_periodic_learned")
        cols = [style.model_color(k) for k in drift_gps]
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                assert style.perceptual_distance(cols[i], cols[j]) >= 25.0
            assert style.perceptual_distance(cols[i], style.ANCHOR_GP) >= 25.0

    def test_implant_colours_are_an_ordered_series(self) -> None:
        c = style.implant_colors(["a", "b", "c", "d"])
        assert len(set(c.values())) == 4 and list(c) == ["a", "b", "c", "d"]
        assert style.implant_colors(["only"]) == {"only": style.implant_colors(["only", "x"])["only"]}



def test_cumulative_regret_on_the_stimulation_index_is_the_window_figure_relabelled() -> None:
    """x = window * (origin + 1) on every panel (the pooled one aligned on T + 1); the y values do not change."""
    o = make_tables(with_nan_regret=True)["origins"]
    a = viz.plot_cumulative_regret(o, window=64)
    b = viz.plot_cumulative_regret(o, window=64, x_axis="stimulation")
    for ax_a, ax_b in zip(a.axes[:-1], b.axes[:-1]):
        for la, lb in zip(ax_a.lines, ax_b.lines):
            np.testing.assert_array_equal(lb.get_xdata(), 64 * np.asarray(la.get_xdata()))
            np.testing.assert_allclose(lb.get_ydata(), la.get_ydata())
        assert ax_b.get_xlabel() == style.axis_label("forecast_stimulation")
    first = o["origin"].min()                                   # every synthetic channel starts at the same origin
    for la, lb in zip(a.axes[-1].lines, b.axes[-1].lines):
        np.testing.assert_array_equal(lb.get_xdata(), 64 * (np.asarray(la.get_xdata()) + first))
        np.testing.assert_allclose(lb.get_ydata(), la.get_ydata())
    assert b.axes[-1].get_title() == style.DRIFT_POOLED_TITLE_STIMULATION.format(n=o[["implant", "muscle"]]
                                                                              .drop_duplicates().shape[0])


# ------------------------------------------------------------------------------------------- synthetic truth (2026-12-08)
def _with_truth(cf: viz.ChannelForecast) -> viz.ChannelForecast:
    """The channel with an exact truth (the window ground truth repeated per stimulation) and a true regret."""
    truth = np.repeat(cf.gt, cf.window, axis=0)                                  # [S * window, E]
    return replace(cf, truth=truth, regret_true={m: v + 0.01 for m, v in cf.regret.items()})


def test_truth_by_window_averages_each_window_and_is_none_without_truth() -> None:
    cf = make_cf()
    assert viz.truth_by_window(cf) is None
    np.testing.assert_allclose(viz.truth_by_window(_with_truth(cf)), cf.gt)


def test_a_truth_of_the_wrong_shape_or_a_missing_model_is_refused() -> None:
    cf = make_cf()
    with pytest.raises(ValueError, match="truth has shape"):
        replace(cf, truth=np.ones((2, N_E)))
    with pytest.raises(ValueError, match="regret_true models"):
        replace(_with_truth(cf), regret_true={MODELS[0]: np.zeros(ORIGINS.size)})


@pytest.mark.parametrize("x_axis", list(style.DRIFT_ILLUSTRATION_X_AXES))
def test_a_synthetic_illustration_draws_one_more_map_per_row(x_axis: str) -> None:
    cf = make_cf()
    n_plain = len(viz.plot_channel_illustration(cf, x_axis=x_axis).axes)
    fig = viz.plot_channel_illustration(_with_truth(cf), x_axis=x_axis)
    assert len(fig.axes) == n_plain + 2                                          # two map rows, one truth map each
    titles = [ax.get_title() for ax in fig.axes]
    assert sum(t.startswith("true expected response") for t in titles) == 2
    assert any("(true " in t for t in titles)


def test_cumulative_true_regret_sums_its_own_column_and_pools_a_named_group() -> None:
    """Synthetic view (2026-12-08): the true regret's running sum, the pooled panel restricted to the drift implants."""
    o = make_tables()["origins"]
    o = o.assign(regret_true=o["regret_rel"].fillna(0.0) * 2.0)
    fig = viz.plot_cumulative_regret(o, window=64, regret_col="regret_true", pooled=("Drift", ["imp_b"]))
    assert fig.get_suptitle() == style.DRIFT_FORECAST_VIEW_TITLES["regret_true"]
    pooled = fig.axes[2]
    assert pooled.get_title().startswith("Drift: 3 channels")
    assert fig.axes[0].get_ylabel() == style.axis_label("cum_regret_true")
    with pytest.raises(ValueError, match="no column"):
        viz.plot_cumulative_regret(o.drop(columns="regret_true"), window=64, regret_col="regret_true")
    with pytest.raises(ValueError, match="pooled implants"):
        viz.plot_cumulative_regret(o, window=64, regret_col="regret_true", pooled=("x", ["nope"]))


def test_cumulative_regret_groups_draw_only_the_pooled_panels() -> None:
    """Synthetic true-regret view (2026-12-08): one pooled panel per group, no per-implant panel, legend kept."""
    o = make_tables()["origins"]
    o = o.assign(regret_true=o["regret_rel"].fillna(0.0))
    implants = list(dict.fromkeys(o["implant"]))
    fig = viz.plot_cumulative_regret(o, window=64, regret_col="regret_true",
                                     groups=[("Drift", implants[1:]), ("Static", implants[:1])])
    titles = [ax.get_title() for ax in fig.axes]
    assert len(titles) == 2 and titles[0].startswith("Drift:") and titles[1].startswith("Static:")
    assert fig.legends and fig.legends[0].get_texts()
    with pytest.raises(ValueError, match="pooled implants"):
        viz.plot_cumulative_regret(o, window=64, regret_col="regret_true", groups=[("x", ["nope"])])


# ------------------------------------------------------------------------------- T + 1 forecast line (2026-12-09)
def test_t1_forecast_line_is_grid_mean_at_the_first_stimulation_of_every_refit() -> None:
    """Every refit gives the electrode a forecast, stimulated or not: the line is grid_mean at (origin + 1) * window."""
    cf = make_cf(models=("gp_static",))
    fig, ax = style.figure("single")
    viz.draw_hit_track(ax, cf, ["gp_static"], 2, title=None, y_key=None, t1_forecast=True)
    (line,) = [ln for ln in ax.get_lines() if ln.get_color() == style.model_color("gp_static")]
    np.testing.assert_array_equal(line.get_xdata(), (ORIGINS + 1) * cf.window)
    np.testing.assert_allclose(line.get_ydata(), cf.grid_mean["gp_static"][:, 2])


def test_t1_forecast_needs_the_grid_table_and_the_stimulation_axis() -> None:
    cf = make_cf()
    fig, ax = style.figure("single")
    with pytest.raises(ValueError, match="grid table"):
        viz.draw_hit_track(ax, replace(cf, grid_mean=None), list(MODELS), 0, title=None, y_key=None, t1_forecast=True)
    with pytest.raises(ValueError, match="stimulation-index view only"):
        viz.plot_channel_illustration(cf, x_axis="window", t1_forecast=True)
    fig = viz.plot_channel_illustration(cf, t1_forecast=True)
    labels = [t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()]
    assert sum("forecast at T + 1" in lab for lab in labels) == len(style.DRIFT_ILLUSTRATION_MODELS)
