"""``--replot`` of the drift forecast (Hyp E): a fake-model run on synthetic sessions is replotted from its tables.

The run, the sessions and the fake forecasters are those of ``test_drift_forecast.py``; nothing here fits a model, reads
``data/`` or needs a GPU.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
import yaml

matplotlib.use("Agg")

from pfns4neurostim.experiments import drift_forecast as df_mod  # noqa: E402
from pfns4neurostim.experiments import drift_forecast_figures as ff  # noqa: E402

from test_drift_forecast import GRID, run_fake, sessions, write_config  # noqa: E402  (sibling test module)

N_CHANNELS = 2 + 3          # synthA has 2 muscles, synthB 3


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    out = run_fake(df_mod.load_drift_forecast_config(write_config(tmp_path_factory.mktemp("drift_fig_run"))), [])
    assert out is not None
    return out


def files(root: str) -> list[str]:
    return sorted(os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/") for d, _, fs in os.walk(root) for f in fs)


def test_replot_writes_every_figure_one_illustration_per_channel_and_only_svg(run_dir: str) -> None:
    written = ff.replot(run_dir, sessions=sessions())
    rel = files(os.path.join(run_dir, "figures"))
    top = {"forecast_scores.svg", "forecast_ranks.svg", "pit_histograms.svg"} | {
        f"{sub}/{name}.svg" for sub in ("time_sweep", "stimulation_sweep") for name in ("cumulative_regret",
                                                                                        "crps_over_session")}
    assert "contrasts.svg" not in rel and "crps_by_steps_ahead.svg" not in rel     # removed 2026-11-27 / 11-30
    ill = [f for f in rel if f.startswith("forecast_illustration/") and f.endswith(".svg")]
    assert top <= set(rel) and len(ill) == 2 * N_CHANNELS                       # time_sweep/ + stimulation_sweep/
    assert {f.split("/")[1] for f in ill} == {"time_sweep", "stimulation_sweep"}
    assert "forecast_illustration/candidates.csv" in rel
    assert {os.path.splitext(f)[1] for f in rel} == {".svg", ".csv"}                   # never a PNG or a PDF
    assert len(written) == len(rel) and all(os.path.getsize(p) > 0 for p in written)
    assert ff.illustration_file("synthA", "m0") + ".svg" in [os.path.basename(f) for f in ill]


def test_candidates_table_has_one_row_per_channel_and_points_to_the_figures(run_dir: str) -> None:
    ff.replot(run_dir, sessions=sessions())
    c = pd.read_csv(os.path.join(run_dir, "figures", "forecast_illustration", ff.CANDIDATES_FILE))
    assert len(c) == N_CHANNELS and set(zip(c["implant"], c["muscle"])) == {("synthA", "m0"), ("synthA", "m1"),
                                                                           ("synthB", "m0"), ("synthB", "m1"), ("synthB", "m2")}
    for sub in ("time_sweep", "stimulation_sweep"):
        assert all(os.path.isfile(os.path.join(run_dir, "figures", f)) for f in c[f"file_{sub}"])
    # the fake responses rise linearly with time, so every channel drifts upward and the ranks are 1..n
    assert (c["rho_top"] > 0.9).all() and (c["fold_last_first"] > 1.0).all()
    assert list(c["rank_overall"]) == list(range(1, N_CHANNELS + 1))


def test_replot_does_not_change_the_run_tables(run_dir: str) -> None:
    tdir = os.path.join(run_dir, "tables")
    before = {f: Path(tdir, f).read_bytes() for f in os.listdir(tdir)}
    ff.replot(run_dir, sessions=sessions())
    assert {f: Path(tdir, f).read_bytes() for f in os.listdir(tdir)} == before


def test_channel_forecasts_reproduce_the_tables(run_dir: str) -> None:
    cfg, t = ff.load_run(run_dir)
    trials, xy = ff.load_trials(cfg, ["synthA", "synthB"], sessions=sessions())
    channels = ff.build_channel_forecasts(trials, xy, t, int(cfg["gt_window_stimulations"]),
                                          float(cfg["scores"]["pit_coverage"]), int(cfg["window"]))
    assert [(c.implant, c.muscle) for c in channels][:2] == [("synthA", "m0"), ("synthA", "m1")] and len(channels) == N_CHANNELS
    cf = channels[0]
    obs = t["obs"]
    row = obs[(obs["implant"] == "synthA") & (obs["muscle"] == "m0") & (obs["model"] == "gp_static")].iloc[7]
    k = int(np.flatnonzero(cf.origins == row["origin"])[0])
    assert cf.mean["gp_static"][k, int(row["electrode"])] == pytest.approx(row["mean"])
    assert cf.lo["gp_static"][k, int(row["electrode"])] == pytest.approx(row["q_lo"])
    assert cf.hi["gp_static"][k, int(row["electrode"])] == pytest.approx(row["q_hi"])
    assert cf.coverage == pytest.approx(0.8)
    assert cf.measured[int(row["window"]), int(row["electrode"])] == pytest.approx(row["y"])
    assert not np.isnan(cf.mean["gp_static"]).any()                                    # synthetic windows are complete
    o = t["origins"]
    po = o[(o["implant"] == "synthA") & (o["muscle"] == "m0") & (o["model"] == "gp_static")].set_index("origin")
    np.testing.assert_array_equal(cf.pick["gp_static"], po.loc[cf.origins, "pick"].to_numpy())
    np.testing.assert_allclose(cf.regret["gp_static"], po.loc[cf.origins, "regret_rel"].to_numpy())
    np.testing.assert_array_equal(cf.xy, GRID.astype(int))
    # the data seen at an origin is the per-electrode mean of windows <= origin, from windows the tables do not hold
    tr = trials[(trials["implant"] == "synthA") & (trials["muscle"] == "m0") & (trials["window"] <= cf.origins[0])]
    np.testing.assert_allclose(cf.seen[0], tr.groupby("electrode")["y"].mean().reindex(range(GRID.shape[0])).to_numpy())
    # grid table (2026-12-02): every electrode of every origin, its argmax the recorded pick
    g = t["grid"]
    assert len(g) == len(o) * GRID.shape[0]
    gm = cf.grid_mean["gp_static"]                                                       # [K, E]
    assert gm.shape == (cf.origins.size, GRID.shape[0]) and np.isfinite(gm).all()
    np.testing.assert_array_equal(np.argmax(gm, axis=1), cf.pick["gp_static"])
    row = g[(g["implant"] == "synthA") & (g["muscle"] == "m0") & (g["model"] == "gp_static")].iloc[3]
    assert gm[int(np.flatnonzero(cf.origins == row["origin"])[0]), int(row["electrode"])] == pytest.approx(row["grid_mean"])


def test_a_grid_table_that_disagrees_with_the_picks_fails_fast(run_dir: str) -> None:
    cfg, t = ff.load_run(run_dir)
    trials, xy = ff.load_trials(cfg, ["synthA", "synthB"], sessions=sessions())
    args = (int(cfg["gt_window_stimulations"]), float(cfg["scores"]["pit_coverage"]), int(cfg["window"]))
    g = t["grid"].copy()
    first = g.index[(g["implant"] == "synthA") & (g["muscle"] == "m0") & (g["model"] == "gp_static")
                    & (g["origin"] == g["origin"].min())]
    g.loc[first[0], "grid_mean"] = g.loc[first, "grid_mean"].max() + 1.0 if g.loc[first, "grid_mean"].idxmax() != first[0] \
        else g.loc[first, "grid_mean"].min() - 1.0
    with pytest.raises(RuntimeError, match="argmax differs"):
        ff.build_channel_forecasts(trials, xy, {**t, "grid": g}, *args)
    with pytest.raises(RuntimeError, match="misses an origin or electrode"):
        ff.build_channel_forecasts(trials, xy, {**t, "grid": t["grid"].drop(index=first[1])}, *args)


def test_replot_fails_fast_on_recordings_that_differ_from_the_run(run_dir: str) -> None:
    bad = sessions()
    t = bad["synthA"].trials
    t.loc[t.index[60], "y"] += 1.0
    with pytest.raises(RuntimeError, match="differ from the run's"):
        ff.replot(run_dir, sessions=bad)


def test_replot_fails_fast_on_a_ground_truth_that_does_not_reproduce_the_regret(run_dir: str, tmp_path: Path) -> None:
    import shutil

    copy_dir = tmp_path / "run"
    shutil.copytree(run_dir, copy_dir)
    cfg_path = copy_dir / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["gt_window_stimulations"] = int(cfg["gt_window_stimulations"]) + 12   # a different window than the run scored
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(RuntimeError, match="regret recomputed"):
        ff.replot(str(copy_dir), sessions=sessions())


def test_replot_refuses_a_run_without_tables_and_a_changed_loader_cohort(run_dir: str, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Run without --replot"):
        ff.replot(str(tmp_path / "nothing"))
    import shutil

    copy_dir = tmp_path / "run"
    shutil.copytree(run_dir, copy_dir)
    cfg_path = copy_dir / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["resolved"]["data_cohort"] = "an-older-cohort"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(RuntimeError, match="data cohort"):
        ff.replot(str(copy_dir), sessions=sessions())


def test_cli_replot_flags_never_start_a_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def boom(*a: Any, **k: Any) -> None:
        raise AssertionError("a run was started")

    monkeypatch.setattr(df_mod, "run", boom)
    with pytest.raises(SystemExit):                                       # --run-dir without --replot
        df_mod.main(["--run-dir", str(tmp_path)])
    with pytest.raises(SystemExit):                                       # --replot with --dry-run
        df_mod.main(["--config", "x.yaml", "--replot", "--dry-run"])
    with pytest.raises(SystemExit):                                       # nothing to replot
        df_mod.main(["--replot"])
    with pytest.raises(FileNotFoundError):                                # replot of an absent run: reads, never runs
        df_mod.main(["--run-dir", str(tmp_path / "absent"), "--replot"])
