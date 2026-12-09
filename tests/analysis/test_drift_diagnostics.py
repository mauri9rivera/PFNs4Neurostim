"""Drift diagnostics (Hyp E): per-sweep tables, map similarity and the figures, on synthetic trial tables.

The synthetic sessions have known gains, baseline SDs and slopes, so every column of the per-sweep table has an exact
expected value. A recorded-data smoke run of the whole experiment is skipped where ``data/spinal`` is absent.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from pfns4neurostim.analysis import drift_diagnostics as dd  # noqa: E402
from pfns4neurostim.visualization import drift as viz  # noqa: E402
from pfns4neurostim.visualization import style  # noqa: E402

N_ELEC = 24
N_EXTREME = 4
GAINS = np.array([1.0, 2.0, 0.5, 1.0, 4.0])            # one value per sweep
WINDOW_MS = 20.0
REPO = Path(__file__).resolve().parents[2]
LAG_EDGES = [1, 4, 16, 64, 256, 1024]


def _session(gains: np.ndarray = GAINS, partial: dict[int, int] | None = None, implant: str = "imp",
             muscles: tuple[str, ...] = ("m0", "m1")) -> pd.DataFrame:
    """Trial table with y = a_e * g_s, baseline SD = 1 (2 in sweep 3) and slope = 0.05 per ms.

    Args:
        gains: Gain of each sweep.
        partial: ``{sweep: n_electrodes}`` for sweeps that visit only their first electrodes.
        implant: Implant name.
        muscles: Muscle names.
    """
    rows = []
    a = 1.0 + np.arange(N_ELEC, dtype=float)                       # [N] electrode strengths
    j = 0
    for s, g in enumerate(gains):
        n = (partial or {}).get(s, N_ELEC)
        for e in range(n):
            for m_i, m in enumerate(muscles):
                rows.append({"implant": implant, "muscle": m, "sweep": s, "sweep_start": float(s),
                             "sweep_complete": n == N_ELEC, "electrode": e, "j": j,
                             "y": a[e] * g * (1 + m_i), "baseline_sd": 2.0 if s == 3 else 1.0,
                             "baseline_slope": 0.05, "window_ms": WINDOW_MS})
            j += 1
    return pd.DataFrame(rows)


class TestPerSweep:
    def test_gain_and_floor_recover_the_sweep_gains(self) -> None:
        P = dd.per_sweep_table(_session(), N_EXTREME)
        expected = np.log2(GAINS / GAINS.mean())
        for _, d in P.groupby("muscle"):
            np.testing.assert_allclose(d["gain_rel"], expected, atol=1e-12)
            np.testing.assert_allclose(d["floor_rel"], expected, atol=1e-12)
            np.testing.assert_allclose(d["sweep_mean_rel"], expected, atol=1e-12)
        assert P["gain_rel_defined"].all() and (P["n_top"] == N_EXTREME).all()

    def test_baseline_columns(self) -> None:
        P = dd.per_sweep_table(_session(), N_EXTREME)
        np.testing.assert_allclose(P["baseline_sd_rel"], np.where(P["sweep"] == 3, 1.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(P["baseline_slope_rel"], 0.05 * WINDOW_MS / 1.0, atol=1e-12)

    def test_partial_sweep_counts(self) -> None:
        P = dd.per_sweep_table(_session(partial={1: N_ELEC // 2}), N_EXTREME)
        row = P[(P["muscle"] == "m0") & (P["sweep"] == 1)].iloc[0]
        assert not row["sweep_complete"]
        assert row["n_trials"] == N_ELEC // 2
        assert row["n_floor"] == N_EXTREME and row["n_top"] == 0     # the first electrodes are the weakest
        assert np.isnan(row["gain_rel"]) and not row["gain_rel_defined"]

    def test_non_positive_ratio_is_flagged_not_dropped(self) -> None:
        T = _session()
        T.loc[T["sweep"] == 2, "y"] *= -0.01                          # sweep 2 negative everywhere
        P = dd.per_sweep_table(T, N_EXTREME)
        s2 = P[P["sweep"] == 2]
        assert s2["gain_rel"].isna().all() and not s2["gain_rel_defined"].any()
        assert len(P) == len(GAINS) * 2

    def test_missing_column_raises(self) -> None:
        with pytest.raises(ValueError, match="lacks columns"):
            dd.per_sweep_table(_session().drop(columns="window_ms"), N_EXTREME)

    def test_overlapping_sets_raise(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            dd.electrode_ranks(_session(), N_ELEC // 2 + 1)


class TestMapSimilarity:
    def test_proportional_maps_have_rho_one(self) -> None:
        S = dd.map_similarity_table(_session(), min_common=8)
        assert S["defined"].all()
        np.testing.assert_allclose(S["rho"], 1.0)
        n = len(GAINS)
        assert len(S) == 2 * n * (n + 1) // 2

    def test_partial_sweep_common_electrodes(self) -> None:
        S = dd.map_similarity_table(_session(partial={1: 6}), min_common=8)
        pair = S[(S["sweep_a"] == 0) & (S["sweep_b"] == 1)]
        assert (pair["n_common"] == 6).all() and not pair["defined"].any() and pair["rho"].isna().all()

    def test_repeated_electrode_in_a_block_is_averaged(self) -> None:
        T = _session()
        extra = T.iloc[:1].assign(y=T.iloc[0]["y"] + 100.0)               # sweep 0, electrode 0 stimulated again
        S0 = dd.map_similarity_table(T, min_common=8)
        T2 = pd.concat([T, extra], ignore_index=True)
        S = dd.map_similarity_table(T2, min_common=8)
        M = T2[(T2["muscle"] == T.iloc[0]["muscle"]) & (T2["sweep"] == 0) & (T2["electrode"] == 0)]["y"]
        assert len(M) == 2                                                  # the map uses their mean
        row = S[(S["muscle"] == T.iloc[0]["muscle"]) & (S["sweep_a"] == 0) & (S["sweep_b"] == 1)].iloc[0]
        row0 = S0[(S0["muscle"] == T.iloc[0]["muscle"]) & (S0["sweep_a"] == 0) & (S0["sweep_b"] == 1)].iloc[0]
        assert row["n_common"] == row0["n_common"] and row["rho"] < row0["rho"]

    def test_block_sessions_are_labelled_blocks(self) -> None:
        T = _session().assign(time_axis="blocks")
        P = dd.per_sweep_table(T, N_EXTREME)
        assert set(P["time_axis"]) == {"blocks"} and (P["n_electrodes"] == N_ELEC).all()
        S = dd.map_similarity_table(T, min_common=8)
        fig = viz.plot_channel_drift(P, S, "imp", "m0")
        assert fig.axes[0].get_xlabel() == style.axis_label("block")
        matplotlib.pyplot.close(fig)
        fig = viz.plot_response_drift(P, S, dd.similarity_by_lag(S))
        assert any(ax.get_xlabel() == style.axis_label("block_lag") for ax in fig.axes)
        matplotlib.pyplot.close(fig)

    def test_similarity_by_lag(self) -> None:
        L = dd.similarity_by_lag(dd.map_similarity_table(_session(), min_common=8))
        n = len(GAINS)
        assert sorted(L["lag"].unique()) == list(range(1, n))
        lag1 = L[(L["muscle"] == "m0") & (L["lag"] == 1)].iloc[0]
        assert lag1["n_pairs"] == n - 1 and lag1["mean_rho"] == pytest.approx(1.0)


class TestFigures:
    def test_figures_render(self) -> None:
        T = pd.concat([_session(implant="a", partial={1: N_ELEC // 2}), _session(implant="b")], ignore_index=True)
        T.loc[(T["implant"] == "a") & (T["sweep"] == 0), "y"] *= 1e-4      # an onset below the axis floor
        P = dd.per_sweep_table(T, N_EXTREME)
        S = dd.map_similarity_table(T, min_common=8)
        L = dd.similarity_by_lag(S)
        for fig in (viz.plot_response_drift(P, S, L), viz.plot_recording_track(P), viz.plot_sweep_means(P)):
            assert len(fig.axes) >= 2
            matplotlib.pyplot.close(fig)

    def test_sweep_means_rows(self) -> None:
        T = pd.concat([_session(implant=i) for i in ("a", "b", "c")], ignore_index=True)
        P = dd.per_sweep_table(T, N_EXTREME)
        fig = viz.plot_sweep_means(P, [["a", "b"], ["c"]])
        assert sum(ax.get_title() != "" for ax in fig.axes) == 3
        matplotlib.pyplot.close(fig)
        for bad in ([["a", "b"]], [["a", "b"], ["c", "a"]], [["a", "b", "c", "z"]]):
            with pytest.raises(ValueError, match="exactly once"):
                viz.plot_sweep_means(P, bad)

    def test_channel_figure_uses_the_summary_gain_range(self) -> None:
        T = pd.concat([_session(implant="ratA_x"), _session(implant="ratB_y")], ignore_index=True)
        T.loc[T["sweep"] == 0, "y"] *= 1e-3                               # far below the -0.5 floor
        P = dd.per_sweep_table(T, N_EXTREME)
        S = dd.map_similarity_table(T, min_common=8)
        fig = viz.plot_channel_drift(P, S, "ratA_x", "m0")
        gain_ax, matrix_ax = fig.axes[0], fig.axes[1]
        assert gain_ax.get_ylim() == pytest.approx(style.DRIFT_LOG2_YLIM)
        assert style.DRIFT_THIS_CHANNEL_LABEL in [ln.get_label() for ln in gain_ax.lines]
        n_sweeps = P.loc[P["implant"] == "ratA_x", "sweep"].nunique()
        assert matrix_ax.images[0].get_array().shape == (n_sweeps, n_sweeps)
        matplotlib.pyplot.close(fig)
        with pytest.raises(ValueError, match="no per-sweep"):
            viz.plot_channel_drift(P, S, "ratA_x", "nope")

    def test_replot_writes_one_summary_set_per_animal_and_one_figure_per_channel(self, tmp_path: Path) -> None:
        from pfns4neurostim.experiments.drift_diagnostics import CHANNEL_DIR, TIME_VIEW_DIR, VIEW_DIR, replot
        T = pd.concat([_session(implant=i) for i in ("ratA_x", "ratA_y", "ratB_z")], ignore_index=True)
        P = dd.per_sweep_table(T, N_EXTREME)
        S = dd.map_similarity_table(T, min_common=8)
        PT = dd.per_trial_table(T, N_EXTREME)
        tdir = tmp_path / "tables"
        tdir.mkdir()
        tables = (("per_sweep.csv", P), ("map_similarity.csv", S), ("similarity_by_lag.csv", dd.similarity_by_lag(S)),
                  ("per_trial.csv.gz", PT), ("time_track.csv.gz", dd.time_track_table(PT, 8, 1)),
                  ("variogram.csv", dd.variogram_table(T, LAG_EDGES)))
        for name, df in tables:
            df.to_csv(tdir / name, index=False)
        replot(str(tmp_path), ["svg"], 8, 1, {"ratA": [["ratA_x"], ["ratA_y"]]})
        n_channels = len(P[["implant", "muscle"]].drop_duplicates())
        for sub, views in ((VIEW_DIR, ("response_drift", "recording_track", "sweep_means")),
                           (TIME_VIEW_DIR, ("response_drift", "recording_track", "hit_raster"))):
            top = {f for f in os.listdir(tmp_path / "figures" / sub) if f.endswith(".svg")}
            assert top == {f"{v}_{r}.svg" for v in views for r in ("ratA", "ratB")}
            assert len(os.listdir(tmp_path / "figures" / sub / CHANNEL_DIR)) == n_channels
        matplotlib.pyplot.close("all")

    def test_gain_axis_range_is_fixed(self) -> None:
        T = _session()
        T.loc[T["sweep"] == 0, "y"] *= 1e-3                               # far below the -0.5 floor
        P = dd.per_sweep_table(T, N_EXTREME)
        fig = viz.plot_recording_track(P)
        assert fig.axes[0].get_ylim() == pytest.approx(style.DRIFT_LOG2_YLIM)
        matplotlib.pyplot.close(fig)

    def test_implant_label(self) -> None:
        assert viz.implant_label("rat3_C4_300uA") == "rat3 C4 300 µA"
        assert viz.implant_label("ratX_C9_1uA") == "ratX C9 1uA"


class TestStimulationIndex:
    """per_trial / time_track / variogram tables and the time_sweep figures (user, 2026-12-01)."""

    def test_per_trial_ratio_is_the_sweep_gain_over_its_mean(self) -> None:
        T = _session()
        PT = dd.per_trial_table(T, N_EXTREME)
        sweep = T.set_index(["muscle", "j"])["sweep"]
        want = GAINS[sweep.loc[list(zip(PT["muscle"], PT["j"]))].to_numpy()] / GAINS.mean()
        np.testing.assert_allclose(PT["ratio"], want, rtol=1e-12)
        assert PT["ratio_defined"].all() and (PT.groupby("muscle")["electrode_rank"].min() == 1).all()
        np.testing.assert_allclose(PT["baseline_slope_rel"], 0.05 * WINDOW_MS / 1.0)

    def test_per_trial_refuses_a_repeated_index(self) -> None:
        T = _session()
        with pytest.raises(ValueError, match="two trials"):
            dd.per_trial_table(pd.concat([T, T.iloc[:1]], ignore_index=True), N_EXTREME)

    def test_time_track_width_one_is_each_top_hit_and_a_whole_session_window_is_zero(self) -> None:
        PT = dd.per_trial_table(_session(), N_EXTREME)
        one = dd.time_track_table(PT, 1, 1)
        m0 = PT[PT["muscle"] == "m0"].set_index("j")
        t0 = one[one["muscle"] == "m0"].set_index("j")
        top = m0["top"].astype(bool)
        np.testing.assert_allclose(t0.loc[top, "gain_rel"], np.log2(m0.loc[top, "ratio"]), atol=1e-12)
        assert t0.loc[~top, "gain_rel"].isna().all() and not t0.loc[~top, "gain_rel_defined"].any()
        whole = dd.time_track_table(PT, 10 * len(m0), 1)                 # every window holds the whole session
        np.testing.assert_allclose(whole["gain_rel"], 0.0, atol=1e-12)
        few = dd.time_track_table(PT, 1, 2)                               # one hit per window < min_hits
        assert few["gain_rel"].isna().all()
        with pytest.raises(ValueError, match=">= 1"):
            dd.time_track_table(PT, 0, 1)

    def test_variogram_over_all_pairs_is_exactly_one(self) -> None:
        T = _session()
        V = dd.variogram_table(T, [1, 10_000])                            # one bin holding every pair
        np.testing.assert_allclose(V["gamma"], 1.0, rtol=1e-12)
        assert (V["n_electrodes"] == N_ELEC).all() and (V["n_excluded"] == 0).all()
        n_hits = len(GAINS)
        assert (V["n_pairs"] == N_ELEC * n_hits * (n_hits - 1) // 2).all()

    def test_variogram_bins_and_errors(self) -> None:
        T = _session()
        V = dd.variogram_table(T, LAG_EDGES)
        assert ((V["lag_mean"] >= V["lag_lo"]) & (V["lag_mean"] < V["lag_hi"])).all()
        assert V.groupby("muscle")["n_pairs"].sum().eq(N_ELEC * 10).all()   # 5 hits -> 10 pairs per electrode
        T2 = T.copy()
        T2.loc[T2["electrode"] == 0, "y"] = 1.0                            # a constant electrode is excluded
        assert (dd.variogram_table(T2, LAG_EDGES)["n_excluded"] == 1).all()
        with pytest.raises(ValueError, match="strictly increasing"):
            dd.variogram_table(T, [4, 2])
        with pytest.raises(ValueError, match="last edge"):
            dd.variogram_table(T, [1, 8])

    def test_time_sweep_figures_render(self) -> None:
        T = pd.concat([_session(implant="a"), _session(implant="b")], ignore_index=True)
        T.loc[(T["implant"] == "a") & (T["sweep"] == 0), "y"] *= 1e-4      # an onset below the axis floor
        PT = dd.per_trial_table(T, N_EXTREME)
        TR = dd.time_track_table(PT, 8, 1)
        V = dd.variogram_table(T, LAG_EDGES)
        fig = viz.plot_response_drift_time(TR, V, 8, 1)
        assert fig.axes[0].get_ylim() == pytest.approx(style.DRIFT_LOG2_YLIM)
        assert fig.axes[0].get_xlabel() == style.axis_label("stimulation")
        assert any(ax.get_xscale() == "log" for ax in fig.axes)
        matplotlib.pyplot.close(fig)
        fig = viz.plot_recording_track_time(TR, 8)
        assert len(fig.axes) == 3 * 2
        matplotlib.pyplot.close(fig)
        fig = viz.plot_hit_raster(PT, [["a"], ["b"]])
        assert fig.axes[0].images[0].get_array().shape == (2, PT[PT["implant"] == "a"]["j"].nunique())
        matplotlib.pyplot.close(fig)
        with pytest.raises(ValueError, match="exactly once"):
            viz.plot_hit_raster(PT, [["a"]])
        fig = viz.plot_channel_drift_time(PT, TR, V, "a", "m0", 8, 1)
        assert style.DRIFT_THIS_CHANNEL_LABEL in [ln.get_label() for ln in fig.axes[0].lines]
        matplotlib.pyplot.close(fig)
        with pytest.raises(ValueError, match="missing"):
            viz.plot_channel_drift_time(PT, TR, V, "a", "nope", 8, 1)

    def test_sparse_variogram_bins_are_hidden_and_counted(self) -> None:
        T = _session(implant="a")
        PT = dd.per_trial_table(T, N_EXTREME)
        V = dd.variogram_table(T, LAG_EDGES)
        fig = viz.plot_response_drift_time(dd.time_track_table(PT, 8, 1), V, 8, N_ELEC + 1)   # every bin too thin
        note = style.DRIFT_VARIOGRAM_HIDDEN_NOTE.format(n=len(V), m=N_ELEC + 1)
        assert note in [t.get_text() for ax in fig.axes for t in ax.texts]
        matplotlib.pyplot.close(fig)


def test_recorded_run(tmp_path: Path) -> None:
    """The whole experiment on the four rat3 sessions, written to a temporary output root."""
    if not os.path.isfile(REPO / "data" / "spinal" / "rat3_C4_300uA.pkl"):
        pytest.skip("data/spinal not available")
    from pfns4neurostim.experiments.drift_diagnostics import load_drift_diagnostics_config, run

    cfg = load_drift_diagnostics_config(str(REPO / "configs" / "experiment" / "drift_diagnostics_spinal.yaml"),
                                        [f"data_root={REPO / 'data'}", f"output_root={tmp_path}"])
    run_dir = run(cfg)
    P = pd.read_csv(os.path.join(run_dir, "tables", "per_sweep.csv"))
    assert sorted(P["implant"].unique()) == sorted(cfg.raw["implants"])
    c4 = P[P["implant"] == "rat3_C4_300uA"]
    assert c4.loc[~c4["sweep_complete"], "sweep"].unique().tolist() == [1]
    tdir = os.path.join(run_dir, "figures", "time_sweep")
    assert set(os.listdir(tdir)) == {f"{v}_{r}.svg" for v in ("response_drift", "recording_track", "hit_raster")
                                     for r in {viz.rat_of(i) for i in cfg.raw["implants"]}} | {"per_channel_drift"}
    fdir = os.path.join(run_dir, "figures", "stimulation_sweep")
    rats = {viz.rat_of(i) for i in cfg.raw["implants"]}
    assert set(os.listdir(fdir)) == {f"{v}_{r}.svg" for v in ("response_drift", "recording_track", "sweep_means")
                                     for r in rats} | {"per_channel_drift"}
    blocks = P[P["implant"].isin(cfg.raw["block_implants"])]
    assert set(blocks["time_axis"]) == {"blocks"} and set(P.loc[P["implant"].str.startswith("rat3"), "time_axis"]) == {"sweeps"}
    channels = P[["implant", "muscle"]].drop_duplicates()
    assert len(os.listdir(os.path.join(fdir, "per_channel_drift"))) == len(channels)


# ---------------------------------------------------------------------------------- A2 drift magnitude (2026-12-08)
def _moving_peak(n_blocks: int = 4, block: int = 16, shift_at: int = 2) -> pd.DataFrame:
    """A 4 x 4 grid swept once per block; the peak sits on electrode 0 and jumps to electrode 15 at ``shift_at``."""
    rows = []
    for b in range(n_blocks):
        best = 0 if b < shift_at else 15
        for e in range(block):
            rows.append(dict(implant="imp", muscle="m", j=b * block + e, electrode=e, p0=e % 4, p1=e // 4,
                             y=10.0 if e == best else float(e % 5), mu=0.0))
    return pd.DataFrame(rows)


def test_drift_magnitude_follows_the_best_electrode() -> None:
    t = dd.drift_magnitude_table(_moving_peak(), block_stimulations=16, horizon_stimulations=64, min_common=8)
    r = t.iloc[0]
    assert (r["n_blocks"], r["span_stimulations"]) == (4, 48)
    assert (r["best_first"], r["best_last"], r["n_best_changes"]) == (0, 15, 1)
    assert r["best_displacement"] == pytest.approx(np.hypot(3, 3)) == r["best_max_excursion"]
    assert r["rho_defined"] and r["rho_first_last"] < 1.0


def test_drift_magnitude_horizon_cuts_blocks_and_rejects_bad_sizes() -> None:
    t = dd.drift_magnitude_table(_moving_peak(), block_stimulations=16, horizon_stimulations=32, min_common=8)
    assert t.iloc[0]["n_blocks"] == 2 and t.iloc[0]["n_best_changes"] == 0           # the jump is past the horizon
    with pytest.raises(ValueError, match="horizon"):
        dd.drift_magnitude_table(_moving_peak(), block_stimulations=16, horizon_stimulations=16, min_common=8)
    with pytest.raises(ValueError, match="lack columns"):
        dd.drift_magnitude_table(_moving_peak().drop(columns="p0"), 16, 64, 8)
