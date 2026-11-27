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
        from pfns4neurostim.experiments.drift_diagnostics import CHANNEL_DIR, replot
        T = pd.concat([_session(implant=i) for i in ("ratA_x", "ratA_y", "ratB_z")], ignore_index=True)
        P = dd.per_sweep_table(T, N_EXTREME)
        S = dd.map_similarity_table(T, min_common=8)
        tdir = tmp_path / "tables"
        tdir.mkdir()
        for name, df in (("per_sweep", P), ("map_similarity", S), ("similarity_by_lag", dd.similarity_by_lag(S))):
            df.to_csv(tdir / f"{name}.csv", index=False)
        replot(str(tmp_path), ["svg"], {"ratA": [["ratA_x"], ["ratA_y"]]})
        top = {f for f in os.listdir(tmp_path / "figures") if f.endswith(".svg")}
        want = {f"{v}_{r}.svg" for v in ("response_drift", "recording_track", "sweep_means") for r in ("ratA", "ratB")}
        assert top == want
        n_channels = len(P[["implant", "muscle"]].drop_duplicates())
        assert len(os.listdir(tmp_path / "figures" / CHANNEL_DIR)) == n_channels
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
    fdir = os.path.join(run_dir, "figures")
    rats = {viz.rat_of(i) for i in cfg.raw["implants"]}
    assert set(os.listdir(fdir)) == {f"{v}_{r}.svg" for v in ("response_drift", "recording_track", "sweep_means")
                                     for r in rats} | {"per_channel_drift"}
    blocks = P[P["implant"].isin(cfg.raw["block_implants"])]
    assert set(blocks["time_axis"]) == {"blocks"} and set(P.loc[P["implant"].str.startswith("rat3"), "time_axis"]) == {"sweeps"}
    channels = P[["implant", "muscle"]].drop_duplicates()
    assert len(os.listdir(os.path.join(fdir, "per_channel_drift"))) == len(channels)
