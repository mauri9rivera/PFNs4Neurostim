"""BED screening: schema validation, bias-corrected SNR, the analysis tables, the figures and the runner.

Everything runs on small synthetic tables with known answers; the runner test registers a synthetic loader,
so no data file is read.
"""
from __future__ import annotations

import os
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import yaml

from pfns4neurostim.analysis import bed_screening as bs
from pfns4neurostim.data.external import registry
from pfns4neurostim.data.external.schema import AxisSpec, BedTrials, from_arrays, load_trials, save_trials
from pfns4neurostim.data.snr import bias_corrected_snr
from pfns4neurostim.experiments import bed_screening as runner
from pfns4neurostim.visualization import bed_screening as viz

AXES = (AxisSpec("amp", "uA", "Amplitude (uA)", (1.0, 2.0, 3.0)), AxisSpec("pw", "us", "Pulse width (us)"))


def make_table(reps: int = 4, drift: float = 0.0, drop: tuple[float, float] | None = None, seed: int = 0,
               order: bool = True) -> BedTrials:
    """Two channels on a 3 x 2 grid: response = amp * pw (+ drift * order) + noise; ch_b = 2 * ch_a."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    k = 0
    for r in range(reps):                    # repetition blocks, as delivered: drift spreads across sites
        for amp, pw in ((a, p) for a in (1.0, 2.0, 3.0) for p in (10.0, 20.0)):
            if drop == (amp, pw):
                continue
            base = amp * pw + drift * k + rng.normal(0, 1.0)
            for ch, scale in (("ch_a", 1.0), ("ch_b", 2.0)):
                rows.append({"subject": "s1", "condition": "", "channel": ch, "amp": amp, "pw": pw, "trial": r,
                             "order": float(k) if order else np.nan, "time_s": np.nan, "response": scale * base})
            k += 1
    return from_arrays("synthetic", "test-cohort", AXES, "Response", "a.u.", rows)


def test_schema_validation() -> None:
    bt = make_table()
    bad = bt.trials.copy()
    bad.loc[0, "response"] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        BedTrials("x", "c", AXES, "R", "u", bad)
    with pytest.raises(ValueError, match="duplicate"):
        BedTrials("x", "c", AXES, "R", "u", pd.concat([bt.trials, bt.trials.iloc[:1]]))
    off = bt.trials.copy()
    off.loc[0, "amp"] = 9.0
    with pytest.raises(ValueError, match="declared levels"):
        BedTrials("x", "c", AXES, "R", "u", off)
    with pytest.raises(ValueError, match="unexpected"):
        BedTrials("x", "c", AXES, "R", "u", bt.trials.assign(extra=1))


def test_trial_bank_and_roundtrip(tmp_path: Any) -> None:
    bt = make_table(drop=(3.0, 20.0))
    sites, Y = bt.trial_bank("s1", "", "ch_a")
    assert Y.shape == (5, 4) and list(sites.columns) == ["amp", "pw"]
    save_trials(bt, str(tmp_path))
    back = load_trials(str(tmp_path))
    assert back.axis_names == ["amp", "pw"] and len(back.trials) == len(bt.trials)
    assert back.trials["condition"].eq("").all()


def test_bias_corrected_snr_known_answer() -> None:
    rng = np.random.default_rng(1)
    signal_sd, noise_sd, N, R = 2.0, 1.0, 4000, 3
    Y = rng.normal(0, signal_sd, (N, 1)) + rng.normal(0, noise_sd, (N, R))      # [N, R]
    out = bias_corrected_snr(Y, 0.5)
    assert out["status"] == "ok"
    assert out["snr_db"] == pytest.approx(10 * np.log10(signal_sd ** 2 / noise_sd ** 2), abs=0.3)
    naive = 10 * np.log10(np.var(Y.mean(1)) / np.mean(np.var(Y, 1, ddof=1)))
    assert naive > out["snr_db"]                       # the uncorrected estimate is biased upward
    single = np.full((10, 3), np.nan)
    single[:, 0] = 1.0
    assert bias_corrected_snr(single, 0.5)["status"] == "not_applicable"
    assert bias_corrected_snr(rng.normal(0, 1, (500, 4)), 0.5)["status"] in ("signal_below_noise", "ok")


def test_coverage_and_curves() -> None:
    bt = make_table(drop=(3.0, 20.0))
    cov = bs.coverage(bt)
    assert cov.loc[0, "n_declared"] == 6 and cov.loc[0, "n_filled"] == 5
    assert cov.loc[0, "filled_fraction"] == pytest.approx(5 / 6)
    curves = bs.marginal_curves(bt)
    assert set(curves["axis"]) == {"amp", "pw"}
    surf = bs.pair_surfaces(bt)
    assert len(surf) == 5 * 2                            # 5 filled cells x 2 channels, one axis pair


def test_order_trend_detects_drift_and_reports_missing_order() -> None:
    drifted = bs.order_trend(make_table(reps=6, drift=0.5), min_trials=10)
    assert (drifted["spearman"] > 0.5).all() and (drifted["status"] == "ok").all()
    flat = bs.order_trend(make_table(order=False), min_trials=10)
    assert (flat["status"] == "no_order").all() and flat["spearman"].isna().all()


def test_single_trial_design_statuses_and_per_subject_coverage() -> None:
    """One trial per site (hbMEP-like), subjects on different amplitude grids of an undeclared axis."""
    rows = [{"subject": s, "condition": "", "channel": "ch", "amp": 1.0, "pw": pw, "trial": 0, "order": float(k),
             "time_s": np.nan, "response": 1.0 + k} for s, grid in (("s1", (10.0, 20.0)), ("s2", (5.0, 6.0, 7.0)))
            for k, pw in enumerate(grid)]
    bt = from_arrays("synthetic", "c", AXES, "R", "u", rows)
    cov = bs.coverage(bt).set_index("subject")
    assert cov.loc["s1", "n_declared"] == 3 * 2 and cov.loc["s2", "n_declared"] == 3 * 3   # pw counted per subject
    assert bs.order_residuals(bt).empty
    assert (bs.order_trend(bt, min_trials=1)["status"] == "single_trial_sites").all()
    site = bs.site_stats(bt)
    figs = [viz.plot_mean_sd(site, bs.mean_sd_slopes(site, 3)), viz.plot_order(bs.order_residuals(bt),
                                                                              bs.order_trend(bt, 1)),
            viz.plot_reliability(bs.reliability(bt, 5, 0.5, 42), bs.reliability_population(bs.reliability(bt, 5, 0.5, 42)))]
    assert all(f is None for f in figs)                           # nothing to show: no figure at all


def test_reliability_agreement_and_slopes() -> None:
    bt = make_table(reps=6)
    rel = bs.reliability(bt, n_splits=20, min_repeated_fraction=0.5, base_seed=42)
    assert (rel["reliability_status"] == "ok").all() and (rel["spearman_brown"] > 0.9).all()
    again = bs.reliability(bt, n_splits=20, min_repeated_fraction=0.5, base_seed=42)
    pd.testing.assert_frame_equal(rel, again)            # reproducible
    agree = bs.channel_agreement(bt, min_sites=3)
    assert agree.loc[0, "spearman"] == pytest.approx(1.0)
    slopes = bs.mean_sd_slopes(bs.site_stats(bt), min_sites=100)
    assert (slopes["status"] == "too_few_sites").all()


def test_figures_build() -> None:
    bt = make_table(reps=6)
    site = bs.site_stats(bt)
    labels = {a.name: a.label for a in bt.axes}
    surf = bs.pair_surfaces(bt)
    rel = bs.reliability(bt, 10, 0.5, 42)
    figs = [viz.plot_coverage(bs.coverage(bt), site),
            viz.plot_marginal_curves(bs.marginal_curves(bt), bs.population_curves(bt, 50, 0.5), labels, bt.response_label),
            viz.plot_surfaces(surf, "s1", "", "ch_a", labels, bt.response_label),
            viz.plot_interactions(surf, "s1", "", "ch_a", labels, bt.response_label),
            viz.plot_mean_sd(site, bs.mean_sd_slopes(site, 3)),
            viz.plot_order(bs.order_residuals(bt), bs.order_trend(bt, 10)),
            viz.plot_reliability(rel, bs.reliability_population(rel)),
            viz.plot_agreement(bs.channel_agreement(bt, 3), "s1", "")]
    assert all(f.axes for f in figs)


def test_runner_end_to_end_and_replot(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry.LOADERS, "synthetic", lambda **kw: make_table(reps=6))
    cfg_path = tmp_path / "bed_screening_synthetic.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "experiment": "bed_screening", "loader": {"name": "synthetic", "args": {}}, "data_root": str(tmp_path),
        "output_root": str(tmp_path / "out"), "condition": None, "tag": "baseline", "seed": 42,
        "analysis": {"n_splits": 10, "min_repeated_fraction": 0.5, "min_sites": 3, "min_order_trials": 10,
                     "population_grid_points": 50, "population_min_subject_fraction": 0.5},
        "figures": {"focus": {"subject": None, "condition": None, "channel": None}, "formats": ["svg"]},
    }), encoding="utf-8")
    assert runner.main(["--config", str(cfg_path)]) == 0
    run_dir = tmp_path / "out" / "synthetic" / "baseline"
    assert len(os.listdir(run_dir / "figures")) == 8
    for f in os.listdir(run_dir / "figures"):
        os.remove(run_dir / "figures" / f)
    assert runner.main(["--config", str(cfg_path), "--replot"]) == 0
    assert len(os.listdir(run_dir / "figures")) == 8
    # a view that is not applicable writes nothing and removes its stale file
    monkeypatch.setattr(viz, "plot_agreement", lambda *a, **k: None)
    assert runner.main(["--config", str(cfg_path), "--replot"]) == 0
    assert "D9_agreement.svg" not in os.listdir(run_dir / "figures")
    with pytest.raises(KeyError, match="does not exist"):
        runner.load_bed_screening_config(str(cfg_path), ["analysis.bogus=1"])


def test_population_curves_average_subjects_on_a_common_grid() -> None:
    """Two subjects on different amplitude grids: the population curve averages them only where both exist."""
    rows = [{"subject": s, "condition": c, "channel": ch, "amp": a, "pw": 10.0, "trial": 0, "order": np.nan,
             "time_s": np.nan, "response": slope * a * (2.0 if ch == "B" else 1.0)}
            for s, c, slope, grid in (("s1", "x", 1.0, (1.0, 2.0, 3.0)), ("s2", "y", 3.0, (2.0, 3.0)))
            for a in grid for ch in ("A", "B")]
    axes = (AxisSpec("amp", "uA", "Amplitude (uA)"), AxisSpec("pw", "us", "Pulse width (us)"))
    pop = bs.population_curves(from_arrays("synthetic", "c", axes, "R", "u", rows), max_grid_points=50, min_subject_fraction=0.5)
    a_all = pop[(pop["by"] == "channel") & (pop["channel"] == "A")].set_index("level")
    assert a_all.loc[1.0, "mean"] == pytest.approx(1.0) and a_all.loc[1.0, "n_subjects"] == 1   # s2 starts at 2
    assert a_all.loc[2.0, "mean"] == pytest.approx((2.0 + 6.0) / 2) and a_all.loc[2.0, "n_subjects"] == 2
    assert a_all["relative"].max() == pytest.approx(1.0)
    by_cond = pop[(pop["by"] == "condition") & (pop["channel"] == "B")]
    assert set(by_cond["category"]) == {"x", "y"}
    assert by_cond[(by_cond["category"] == "y")].set_index("level").loc[3.0, "mean"] == pytest.approx(18.0)
    dense = bs.population_curves(from_arrays("synthetic", "c", axes, "R", "u", rows), max_grid_points=2, min_subject_fraction=0.5)
    assert sorted(dense["level"].unique()) == [1.0, 3.0]                  # evenly spaced grid when levels exceed it
    strict = bs.population_curves(from_arrays("synthetic", "c", axes, "R", "u", rows), 50, 1.0)
    assert 1.0 not in set(strict.loc[strict["by"] == "channel", "level"])  # only s1 reaches 1.0: dropped


def test_reliability_population_summarises_subjects() -> None:
    rel = pd.DataFrame({"subject": ["a", "b", "c"], "condition": "", "channel": "ch",
                        "spearman_brown": [0.5, 0.7, np.nan], "reliability_status": ["ok", "ok", "not_applicable: x"],
                        "snr_db": [np.nan] * 3, "snr_status": ["not_applicable: single"] * 3})
    pop = bs.reliability_population(rel).set_index("quantity")
    assert pop.loc["spearman_brown", "median"] == pytest.approx(0.6) and pop.loc["spearman_brown", "n_ok"] == 2
    assert pop.loc["snr_db", "status"] == "single" and np.isnan(pop.loc["snr_db", "median"])


def test_task_curves_split_names_and_curves() -> None:
    """Each split value is one task: ``names`` and ``format`` build its name, the curve is the task's own trials."""
    bt = make_table(reps=3)
    tasks = bs.task_curves(bt, [{"column": "pw", "names": {10: "lo", 20: "hi"}}])
    assert sorted(tasks["task"].unique()) == ["hi", "lo"]
    assert set(tasks["task_label"]) == {"hi", "lo"}
    lo = tasks[(tasks["task"] == "lo") & (tasks["channel"] == "ch_a")].sort_values("level")
    assert lo["level"].tolist() == [1.0, 2.0, 3.0] and (lo["n"] == 3).all()          # 3 repetitions per amp
    assert lo["mean"].iloc[0] == pytest.approx(1.0 * 10.0, abs=5.0)                    # response = amp * pw + noise
    fmt = bs.task_curves(bt, [{"column": "pw", "format": "P{:g}"}])
    assert sorted(fmt["task"].unique()) == ["P10", "P20"]
    assert bs.split_columns([{"column": "pw"}, "condition"]) == ["pw", "condition"]
    with pytest.raises(ValueError, match="first axis"):
        bs.task_curves(bt, ["amp"])
    with pytest.raises(ValueError, match="unknown"):
        bs.task_curves(bt, ["nope"])
    with pytest.raises(ValueError, match="both name themselves"):                      # one name for two values
        bs.task_curves(bt, [{"column": "pw", "format": "x"}])


def test_task_figures_one_per_task_with_a_row_per_channel() -> None:
    bt = make_table(reps=3)
    tasks = bs.task_curves(bt, [{"column": "pw", "names": {10: "lo", 20: "hi"}}])
    figs = viz.plot_task_curves(tasks, "Amplitude (uA)", bt.response_label, ["x"])
    assert list(figs) == ["lo", "hi"]                                                    # split-value order
    assert all(len(f.axes) == tasks["channel"].nunique() for f in figs.values())     # rows = channels, one column
    assert figs["lo"].get_figheight() > 2 * figs["lo"].get_figwidth() * 0.4          # height grows with the rows


def test_runner_splits_d3_into_a_folder_of_tasks(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry.LOADERS, "synthetic", lambda **kw: make_table(reps=6))
    cfg = {
        "experiment": "bed_screening", "loader": {"name": "synthetic", "args": {}}, "data_root": str(tmp_path),
        "output_root": str(tmp_path / "out"), "condition": None, "tag": "baseline", "seed": 42,
        "analysis": {"n_splits": 10, "min_repeated_fraction": 0.5, "min_sites": 3, "min_order_trials": 10,
                     "population_grid_points": 50, "population_min_subject_fraction": 0.5,
                     "d3_split_by": [{"column": "pw", "format": "P{:g}"}]},
        "figures": {"focus": {"subject": None, "condition": None, "channel": None}, "formats": ["svg"]},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_dir = tmp_path / "out" / "synthetic" / "baseline"
    figures = run_dir / "figures"
    figures.mkdir(parents=True)
    (figures / "D3_marginal_curves.svg").write_text("stale")
    assert runner.main(["--config", str(path)]) == 0
    assert not (figures / "D3_marginal_curves.svg").exists()                              # the combined figure is gone
    assert sorted(os.listdir(figures / "D3_marginal_curves")) == ["marginal_curves_P10.svg", "marginal_curves_P20.svg"]
    (figures / "D3_marginal_curves" / "marginal_curves_old.svg").write_text("stale")
    assert runner.main(["--config", str(path), "--replot"]) == 0                          # replot from the tables alone
    assert sorted(os.listdir(figures / "D3_marginal_curves")) == ["marginal_curves_P10.svg", "marginal_curves_P20.svg"]
    del cfg["analysis"]["d3_split_by"]                                                    # key absent: unchanged behaviour
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert runner.main(["--config", str(path)]) == 0
    assert (figures / "D3_marginal_curves.svg").exists()
    assert not (run_dir / "tables" / "task_curves.csv").exists()


AXES3 = (AxisSpec("amp", "uA", "Amplitude (uA)"), AxisSpec("pw", "us", "Pulse width (us)"),
         AxisSpec("freq", "Hz", "Frequency (Hz)"))


def make_between_subject_table() -> BedTrials:
    """Three subjects on a 3 x 2 grid, one frequency each (s1: 10 Hz, s2: 5 Hz, s3: 10 Hz): a between-subject axis."""
    rows: list[dict[str, Any]] = []
    for subject, freq in (("s1", 10.0), ("s2", 5.0), ("s3", 10.0)):
        for amp in (1.0, 2.0, 3.0):
            for pw in (10.0, 20.0):
                rows.append({"subject": subject, "condition": "site", "channel": "ch_a", "amp": amp, "pw": pw,
                             "freq": freq, "trial": 0, "order": np.nan, "time_s": np.nan,
                             "response": amp * pw * (freq / 5.0)})
    return from_arrays("synthetic", "test-cohort", AXES3, "Response", "a.u.", rows)


def test_d5_row_subjects_one_per_level_first_in_sorted_order() -> None:
    site = bs.site_stats(make_between_subject_table())
    assert bs.d5_row_subjects(site, "freq", "site", "ch_a", "s1") == [(5.0, "s2"), (10.0, "s1")]
    assert bs.d5_row_subjects(site, "freq", "site", "ch_a", "s3") == [(5.0, "s2"), (10.0, "s3")]   # focus wins its level
    assert bs.d5_row_subjects(site, "freq", "site", "ch_a", "s2")[1] == (10.0, "s1")            # else first sorted
    with pytest.raises(KeyError, match="not a metric axis"):
        bs.d5_row_subjects(site, "nope", "site", "ch_a", "s1")
    with pytest.raises(ValueError, match="No site"):
        bs.d5_row_subjects(site, "freq", "other", "ch_a", "s1")


def test_d4_d5_drop_pairs_with_a_single_level_axis_and_d5_rows_follow_the_levels() -> None:
    bt = make_between_subject_table()
    labels = {a.name: a.label for a in bt.axes}
    surf, site = bs.pair_surfaces(bt), bs.site_stats(bt)
    d5 = viz.plot_interactions(surf, "s1", "site", "ch_a", labels, bt.response_label)
    assert len(d5.axes) == 2                                     # only (amp, pw): both freq pairs are degenerate for s1
    assert len(viz.plot_surfaces(surf, "s1", "site", "ch_a", labels, bt.response_label).axes) == 2   # heatmap + colorbar
    rows = bs.d5_row_subjects(site, "freq", "site", "ch_a", "s1")
    one = viz.plot_interaction_rows(site, bt.axis_names, "freq", rows[:1], "site", "ch_a", labels, bt.response_label)
    two = viz.plot_interaction_rows(site, bt.axis_names, "freq", rows, "site", "ch_a", labels, bt.response_label)
    assert len(one.axes) == 2 and len(two.axes) == 4             # a row of two panels per frequency level
    assert two.get_figheight() > one.get_figheight()             # height grows with the rows
    titles = [ax.get_title(loc="left") for ax in two.axes if ax.get_title(loc="left")]
    assert titles == ["Frequency (Hz) = 5: s2", "Frequency (Hz) = 10: s1"]                     # the subject is named
    five = [ln.get_ydata().tolist() for ln in two.axes[0].lines]
    assert five[0] == [10.0, 20.0, 30.0]                         # s2 at 5 Hz: response = amp * pw, series = pw
    ten = [ln.get_ydata().tolist() for ln in two.axes[2].lines]
    assert ten[0] == [20.0, 40.0, 60.0]                          # s1 at 10 Hz: twice as large
    flat = make_table()                                          # no pair with two varying axes after dropping the row axis
    assert viz.plot_interaction_rows(bs.site_stats(flat), flat.axis_names, "amp", [(1.0, "s1")], "", "ch_a",
                                     {}, "r") is None


def test_runner_d5_row_axis_records_rows_and_replots(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry.LOADERS, "synthetic", lambda **kw: make_between_subject_table())
    cfg = {
        "experiment": "bed_screening", "loader": {"name": "synthetic", "args": {}}, "data_root": str(tmp_path),
        "output_root": str(tmp_path / "out"), "condition": None, "tag": "baseline", "seed": 42,
        "analysis": {"n_splits": 10, "min_repeated_fraction": 0.5, "min_sites": 3, "min_order_trials": 10,
                     "population_grid_points": 50, "population_min_subject_fraction": 0.5, "d5_row_axis": "freq"},
        "figures": {"focus": {"subject": None, "condition": None, "channel": None}, "formats": ["svg"]},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert runner.main(["--config", str(path)]) == 0
    run_dir = tmp_path / "out" / "synthetic" / "baseline"
    resolved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert resolved["resolved"]["d5_rows"] == [[5.0, "s2"], [10.0, "s1"]]
    d5 = run_dir / "figures" / "D5_interactions.svg"
    assert d5.exists()
    d5.unlink()
    assert runner.main(["--config", str(path), "--replot"]) == 0
    assert d5.exists()


AXES_WAVE = (AxisSpec("pulse_width", "us", "Pulse width (us)"), AxisSpec("frequency", "Hz", "Frequency (Hz)"),
             AxisSpec("train_duration", "ms", "Train duration (ms)"))


def make_waveform_table(reps: int = 3) -> BedTrials:
    """Two channels on a 3 x 2 x 4 waveform grid (response = pw * f * d, ch_b twice ch_a), ``reps`` noisy trials."""
    rng = np.random.default_rng(0)
    rows: list[dict[str, Any]] = []
    for r in range(reps):
        for pw in (50.0, 100.0, 200.0):
            for f in (25.0, 100.0):
                for d in (20.0, 40.0, 80.0, 100.0):
                    base = pw * f * d * 1e-6 + rng.normal(0, 0.01)
                    for ch, scale in (("ch a", 1.0), ("ch b", 2.0)):
                        rows.append({"subject": "s1", "condition": "e1", "channel": ch, "pulse_width": pw,
                                     "frequency": f, "train_duration": d, "trial": r, "order": float(r),
                                     "time_s": np.nan, "response": scale * base})
    return from_arrays("synthetic", "test-cohort", AXES_WAVE, "Response", "a.u.", rows)


def test_interaction_slices_have_a_panel_per_level_of_the_third_axis() -> None:
    bt = make_waveform_table()
    site = bs.site_stats(bt)
    labels = {a.name: a.label for a in bt.axes}
    fig = viz.plot_interaction_slices(site, bt.axis_names, "pulse_width", "s1", "e1", "ch a", labels, "Response")
    visible = [ax for ax in fig.axes if ax.get_visible()]
    # Rows: (series frequency, panels duration: 4) and (series duration, panels frequency: 2) -> 6 panels shown.
    assert len(visible) == 4 + 2
    assert visible[0].get_title() == "Train duration: 20 ms" and visible[1].get_title() == "40 ms"
    assert len(visible[0].get_lines()) >= 2                                   # one series line per frequency
    assert viz.plot_interaction_slices(site, bt.axis_names[:2], "pulse_width", "s1", "e1", "ch a", labels,
                                       "Response") is None                   # needs exactly three axes
    with pytest.raises(ValueError, match="x_axis"):
        viz.plot_interaction_slices(site, bt.axis_names, "amp", "s1", "e1", "ch a", labels, "Response")


def test_pulse_count_figure_checks_its_counts() -> None:
    bt = make_waveform_table()
    site = bs.site_stats(bt)
    labels = {a.name: a.label for a in bt.axes}
    with pytest.raises(ValueError, match="pulse counts"):
        viz.plot_pulse_count(site, np.ones(len(site) - 1), "pulse_width", labels, "Response")
    fig = viz.plot_pulse_count(site, np.ones(len(site)), "pulse_width", labels, "Response")
    assert [ax.get_title() for ax in fig.axes if ax.get_visible()] == ["ch a", "ch b"]


def test_runner_per_channel_writes_one_task_per_channel(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry.LOADERS, "synthetic", lambda **kw: make_waveform_table())
    cfg = {
        "experiment": "bed_screening", "loader": {"name": "synthetic", "args": {}}, "data_root": str(tmp_path),
        "output_root": str(tmp_path / "out"), "condition": None, "tag": "baseline", "seed": 42,
        "analysis": {"n_splits": 10, "min_repeated_fraction": 0.5, "min_sites": 3, "min_order_trials": 10,
                     "population_grid_points": 50, "population_min_subject_fraction": 0.5,
                     "pulse_count_axes": {"frequency": "frequency", "duration": "train_duration",
                                          "series": "pulse_width"}},
        "figures": {"focus": {"subject": None, "condition": None, "channel": None}, "per_channel": True,
                    "formats": ["svg"]},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    figures = tmp_path / "out" / "synthetic" / "baseline" / "figures"
    (figures / "D5_interactions").mkdir(parents=True)
    (figures / "D5_interactions" / "gone_channel.svg").write_text("stale")
    (figures / "D4_surfaces.svg").write_text("stale")
    assert runner.main(["--config", str(path)]) == 0
    for view in ("D4_surfaces", "D5_interactions"):
        assert sorted(os.listdir(figures / view)) == ["ch_a.svg", "ch_b.svg"]        # stale channel removed
        assert not (figures / f"{view}.svg").exists()                                # focus figure replaced
    for ch in ("ch_a", "ch_b"):
        assert sorted(os.listdir(figures / "D10_interaction_slices" / ch)) == [
            "frequency.svg", "pulse_width.svg", "train_duration.svg"]
    assert (figures / "D11_pulse_count.svg").exists()
    del cfg["figures"]["per_channel"], cfg["analysis"]["pulse_count_axes"]          # absent: unchanged behaviour
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert runner.main(["--config", str(path)]) == 0                                # a fresh run: --replot keeps the run's config
    assert (figures / "D4_surfaces.svg").exists() and not (figures / "D11_pulse_count.svg").exists()


def test_cross_session_matches_shared_sites_and_finds_the_best_channel() -> None:
    bt = make_waveform_table()
    ref_rows = bt.trials[bt.trials["pulse_width"] != 200.0].copy()                     # reference: a sub-grid
    ref_rows["channel"] = ref_rows["channel"].map({"ch a": "ch b", "ch b": "ch a"})     # swapped names
    ref_rows.loc[ref_rows["channel"] == "ch a", "response"] *= -1.0                     # 'ch a' anti-correlated
    ref = BedTrials("ref", "ref-cohort", bt.axes, "Response", "a.u.", ref_rows.reset_index(drop=True))
    sites = bs.cross_session_sites(bt, ref, decimals=3)
    assert len(sites) == 2 * 2 * (2 * 2 * 4)                                           # 2 x 2 pairs, 16 shared sites
    agree = bs.cross_session_agreement(sites, min_sites=5)
    best = agree[agree["best_for_channel"]]
    assert dict(zip(best["channel"], best["ref_channel"])) == {"ch a": "ch b", "ch b": "ch b"}
    fig = viz.plot_cross_session(agree, sites, "ref", "a.u.", "a.u.")
    assert fig is not None
    other = BedTrials("x", "c", AXES, "Response", "a.u.", make_table().trials)
    with pytest.raises(ValueError, match="Axes differ"):
        bs.cross_session_sites(bt, other, decimals=3)
