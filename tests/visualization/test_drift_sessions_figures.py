"""Figures and derived tables of the synthetic drift benchmark v2 (Hyp E, Step 18), on small hand-made tables."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from pfns4neurostim.experiments import drift_sessions_figures as figs  # noqa: E402
from pfns4neurostim.visualization import drift_sessions as viz  # noqa: E402
from pfns4neurostim.visualization import style  # noqa: E402

N_E = 4
MODELS = {"tabpfn_v2_5_t": None, "gp_static_latest": "latest", "gp_static_stratified": "stratified"}
#: Error of every electrode of the predicted map per history (the truth spans exactly 2).
MAP_ERROR = {0: 0.4, 2: 0.2}


@pytest.fixture(autouse=True)
def close_figures() -> None:
    """Close every figure a test opened."""
    yield
    plt.close("all")


@pytest.fixture
def tables() -> dict[str, pd.DataFrame]:
    """Three patients of the null and swap conditions, histories 0 and 2, one capped GP under both rules."""
    origins, obs, grid = [], [], []
    truth = np.linspace(1.0, 3.0, N_E)                                          # [E]
    for cond in ("null", "swap"):
        for p in range(3):
            for h, err in MAP_ERROR.items():
                for row, rule in MODELS.items():
                    model = row.replace("_latest", "").replace("_stratified", "")
                    key = dict(condition=cond, implant=f"msynth_{cond}_shuffle", muscle=f"draw{p:02d}", target_session=2,
                               history=h, row=row, model=model, context_rule=rule)
                    crps = (1.0 if h == 0 else 0.8) * (1.0 if model.startswith("tab") else 2.0)
                    crps *= 1.5 if row.endswith("stratified") and h else 1.0
                    local = cond == "swap"
                    origins.append(dict(key, j0=5, rule_binds=rule is not None and h == 2, control=local and p == 2,
                                        duration=10.0 * (p + 1) if local else np.nan, device="cuda",
                                        progress_at_j0=0.3 * p if local else np.nan, n_context=10 + 100 * h + p,
                                        mean_exp_crps=crps, crps_sum=4 * crps, mean_log_score=-crps, regret_true=0.1, fit_s=1.0, predict_s=0.5))
                    for j in range(4):                                          # 3 of 4 inside the interval
                        obs.append(dict(key, j=j, electrode=j, y=0.0 if j else 9.0, mu=0.0, mean=0.0, q_lo=-1.0, q_hi=1.0,
                                        pit=(j + 0.5) / 4))
                    for e in range(N_E):
                        grid.append(dict(key, electrode=e, truth=truth[e], grid_mean=truth[e] + err,
                                         target_changed=local and e == 0))
    return {"origins": pd.DataFrame(origins), "obs": pd.DataFrame(obs), "grid": pd.DataFrame(grid)}


def test_cell_metrics_values(tables: dict[str, pd.DataFrame]) -> None:
    m = figs.cell_metrics(tables)
    assert len(m) == len(tables["origins"])
    assert np.allclose(m["map_rmse_rel"], m["history"].map(MAP_ERROR) / 2.0)
    assert np.allclose(m["coverage80"], 0.75)
    tab = m[m["model"] == "tabpfn_v2_5_t"]
    assert np.allclose(tab["exp_crps_vs_h0"], tab["history"].map({0: 1.0, 2: 0.8}))


def test_cell_metrics_refuses_duplicates_and_missing_rows(tables: dict[str, pd.DataFrame]) -> None:
    o = tables["origins"]
    with pytest.raises(ValueError, match="duplicate"):
        figs.cell_metrics({**tables, "origins": pd.concat([o, o.iloc[:1]])})
    with pytest.raises(ValueError, match="no rows"):
        figs.cell_metrics({**tables, "obs": tables["obs"][tables["obs"]["history"] == 0]})


def test_summary_figures_render(tables: dict[str, pd.DataFrame]) -> None:
    m = figs.cell_metrics(tables)
    main = figs._one_rule(m[~m["control"]], "latest")
    assert not main.duplicated(["condition", "muscle", "history", "model"]).any()
    last = main[main["history"] == 2]
    rank = viz.plot_rank_matrix(last, nominal_coverage=0.8, history=2)
    # Regret is drawn for the local condition only (pre-registered header).
    n_columns = [len(ax.get_xticks()) for ax in rank.axes[:2]]
    assert n_columns == [len(style.DRIFT_RANK_METRICS) - 1, len(style.DRIFT_RANK_METRICS)]
    ticks = [t.get_text() for t in rank.axes[1].get_xticklabels()]
    assert ticks == ["Summed CRPS \u2193", "Log score \u2191", "|PIT cov. - nominal| \u2193", "Pick regret \u2193"]
    assert rank.axes[-1].get_ylabel() == "Mean rank \u2193 (1 = best)"
    scores = viz.plot_scores_by_condition(last, nominal_coverage=0.8, history=2)
    labels = [ax.get_xlabel() for ax in scores.axes[-4:]]
    assert ["\u2193" in x for x in labels] == [True, True, False, True] and "(target 0.80)" in labels[2]
    sweep = viz.plot_history_sweep(main, nominal_coverage=0.8, cap_from=2)
    assert "\u2193" in sweep.axes[0].get_ylabel() and "(target 0.80)" in sweep.axes[4].get_ylabel()
    assert "\u2193" in viz.plot_history_gain(main, cap_from=2).axes[0].get_ylabel()
    pit = viz.plot_pit(tables["obs"][tables["obs"]["row"] != "gp_static_stratified"], history=2)
    assert pit.axes[-1].get_xlabel() == "PIT (flat = calibrated)"
    assert viz.plot_compute_time(main, cap=210).axes[0].get_ylabel() == "Fit + predict time \u2193 (s)"


def _series_forecast(n_sessions: int = 4, n_stim: int = 10) -> viz.SeriesForecast:
    """Four refits of one patient whose map rises over time; the model is 0.5 too high everywhere."""
    tau = np.array([8, 16, 24, 32])                                             # [K]
    t = np.arange(tau[-1] + 1)
    truth = 1.0 + 0.1 * t[:, None] + np.arange(N_E)[None, :]                    # [T + 1, E]
    hits = pd.DataFrame({"t": t[:-1], "electrode": t[:-1] % N_E, "y": 1.0})
    return viz.SeriesForecast("swap", "draw03", n_stim, n_sessions, truth, hits, [(3, "a"), (2, "b"), (0, "c"), (1, "d")], tau,
                              [1, 3], {"tabpfn_v2_5_t": truth[tau] + 0.5, "gp_drift": truth[tau][:, ::-1]},
                              {m: np.array([0.0, 0.25, 0.0, 1.0]) for m in ("tabpfn_v2_5_t", "gp_drift")},
                              {m: np.full(4, 0.5) for m in ("tabpfn_v2_5_t", "gp_drift")})


def test_forecast_illustration_layout() -> None:
    sf = _series_forecast()
    fig = viz.plot_forecast_illustration(sf)
    maps = [ax for ax in fig.axes if ax.images]
    assert len(maps) == 3 * 2 and len({ax.images[0].norm for ax in maps}) == 1                 # one colour scale
    assert [ax.get_ylabel() for ax in maps[::2]] == ["Truth", "TabPFN-2.5 + t", "GP drift"]
    assert [ax.get_title() for ax in maps[:2]] == ["Stimulation 16 (session 2 of 4)", "Stimulation 32 (session 4 of 4)"]
    assert maps[2].get_title() == "Regret \u2193 0.25, map error \u2193 0.50"
    assert np.allclose(np.asarray(maps[1].images[0].get_array()).ravel(), sf.truth[32])
    traces = [ax for ax in fig.axes if ax.get_title() in "abcd" and ax.get_title()]
    assert len(traces) == 4
    dashed = [line for line in traces[0].lines if line.get_linestyle() == "--" and len(line.get_xdata()) == 2]
    assert [line.get_xdata()[0] for line in dashed] == [10, 20, 30]                            # every session start
    marks = [line for line in traces[0].lines if line.get_marker() == "v"]
    assert len(marks) == 1 and list(marks[0].get_xdata()) == [16, 32]
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert {"Start of a session", "Time of the maps above"} <= set(legend)


def test_forecast_illustration_refuses_a_non_finite_map() -> None:
    sf = _series_forecast()
    sf.maps["gp_drift"][3, 0] = np.nan
    with pytest.raises(RuntimeError, match="not finite"):
        viz.plot_forecast_illustration(sf)


def _last_change() -> viz.LastChange:
    """Five refits (t = 20, 24, .. 36) around a change from 22.5 to 26.5; the model lags the truth by one refit."""
    tau, t = np.arange(20, 37, 4), np.arange(20, 37)                            # [K], [W]
    share = np.clip((t - 22.5) / 4.0, 0.0, 1.0)                                 # [W]
    truth = 2.0 + share[:, None] * (np.arange(N_E) - 1.5)[None, :]              # [W, E]
    lag = np.array([0.0, 0.0, 0.375, 1.0, 1.0])                                 # [K]
    maps = {"tabpfn_v2_5_t": 2.0 + lag[:, None] * (np.arange(N_E) - 1.5)[None, :]}
    hits = pd.DataFrame({"t": t[:-1], "electrode": t[:-1] % N_E, "y": 1.0})
    return viz.LastChange("migration", "draw02", 22.5, 4.0, truth, hits, [(3, "a"), (0, "b"), (1, "c")], tau, [0, 1, 4],
                          maps, {m: np.zeros(5) for m in maps}, {m: np.full(5, 0.5) for m in maps}, share,
                          {m: lag for m in maps})


def test_last_change_layout() -> None:
    lc = _last_change()
    fig = viz.plot_last_change(lc)
    maps = [ax for ax in fig.axes if ax.images]
    assert len(maps) == 2 * 3 and len({ax.images[0].norm for ax in maps}) == 1
    assert [ax.get_title() for ax in maps[:3]] == ["2 stimulations before the change", "2 after the change began",
                                                   "14 after the change began"]
    assert np.allclose(np.asarray(maps[1].images[0].get_array()).ravel(), lc.truth[4])
    traces = [ax for ax in fig.axes if ax.get_title() in ("a", "b", "c", style.DRIFT_SESSIONS_SHARE_TITLE)]
    assert len(traces) == 4 and all(len(ax.patches) == 1 for ax in traces)                      # the change is shaded
    label = style.model_label("tabpfn_v2_5_t")
    model = [line for line in traces[3].lines if label in str(line.get_label())]
    assert len(model) == 1 and np.allclose(model[0].get_ydata(), lc.followed["tabpfn_v2_5_t"])
    assert np.allclose(model[0].get_xdata(), lc.tau - lc.onset)
    marks = [line for line in traces[0].lines if line.get_marker() == "v"]
    assert len(marks) == 1 and np.allclose(marks[0].get_xdata(), [-2.5, 1.5, 13.5])
    lc.maps["tabpfn_v2_5_t"][4, 0] = np.nan
    with pytest.raises(RuntimeError, match="not finite"):
        viz.plot_last_change(lc)


def test_history_gain_refuses_to_clip_a_mean(tables: dict[str, pd.DataFrame]) -> None:
    m = figs._one_rule(figs.cell_metrics(tables), "latest").assign(exp_crps_vs_h0=5.0)
    with pytest.raises(ValueError, match="outside"):
        viz.plot_history_gain(m, cap_from=2)


def test_bootstrap_ci() -> None:
    mean, lo, hi = viz.bootstrap_ci(np.array([1.0, 2.0, 3.0, np.nan]))
    assert mean == 2.0 and 1.0 <= lo < 2.0 < hi <= 3.0
    assert np.isnan(viz.bootstrap_ci(np.array([np.nan]))).all()
