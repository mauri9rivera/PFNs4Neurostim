"""Figures of the finished synthetic drift benchmark v2 runs, from their tables alone (no refit).

::

    python -m pfns4neurostim drift_forecast_sessions --config configs/experiment/drift_forecast_sessions_synthetic.yaml --replot
    python -m pfns4neurostim drift_tracking_speed --config configs/experiment/drift_tracking_speed.yaml --replot
    python -m pfns4neurostim drift_sessions_illustration --config configs/experiment/drift_sessions_illustration.yaml --replot

The illustrations need the trials and the exact truth, which the tables do not hold: the series are rebuilt from the config
(deterministic) and checked against the true maps stored with the forecasts. Control patients (the change starts
inside the forecast horizon) are left out of every summary, as the pre-registered header splits them off.
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..data.synthetic_drift_tracking import TARGET_SESSION, SpeedSeries, build_speed_series
from ..visualization import drift_sessions as viz
from ..visualization import style
from .drift_forecast_sessions import SessionChannel, SessionsConfig, load_channels, load_series
from .drift_sessions_illustration import (
    change_steps,
    illustrated_channels,
    last_change_channels,
    trace_electrodes,
)
from .drift_sessions_read import write_read_tables
from .drift_tracking_speed import implant_of

__all__ = ["load_tables", "cell_metrics", "session_figures", "illustration_figures", "tracking_figures", "SUMMARY_HISTORY",
           "MAIN_RULE"]

#: History of the one-history figures (the longest), and the GP context rule they show.
SUMMARY_HISTORY: int = 16
MAIN_RULE: str = "latest"
_KEY: list[str] = ["condition", "muscle", "target_session", "history", "row"]


def load_tables(run_dir: str, names: Sequence[str]) -> dict[str, pd.DataFrame]:
    """Read tables of a run; the condition ``null`` stays a string.

    Args:
        run_dir: Run directory.
        names: File names under ``tables/`` without extension.

    Returns:
        ``{name: table}``.

    Raises:
        FileNotFoundError: If a table does not exist.
    """
    out = {}
    for name in names:
        base = os.path.join(run_dir, "tables", name)
        path = next((p for p in (f"{base}.csv", f"{base}.csv.gz") if os.path.exists(p)), None)
        if path is None:
            raise FileNotFoundError(f"{base}.csv[.gz] does not exist: run the experiment first")
        out[name] = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
    return out


def cell_metrics(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per forecast (patient x condition x history x model row) with every plotted score.

    The response range of a patient x condition is the spread of its true map at the origin.

    Args:
        tables: ``origins``, ``obs`` and ``grid``.

    Returns:
        ``origins`` plus ``exp_crps_rel``, ``map_rmse_rel``, ``coverage80``, ``pit_coverage``,
        ``mean_regret_rel``, ``exp_crps_vs_h0`` and ``seconds``.

    Raises:
        ValueError: On duplicate cells or a missing match between the tables.
    """
    o, obs, grid = tables["origins"].copy(), tables["obs"], tables["grid"]
    if o.duplicated(_KEY).any():
        raise ValueError("duplicate cells in origins")
    cover = obs.assign(c=obs["y"].between(obs["q_lo"], obs["q_hi"])).groupby(_KEY)["c"].mean().rename("coverage80")
    g = grid.assign(sq=(grid["grid_mean"] - grid["truth"]) ** 2)
    by = g.groupby(_KEY)
    span = (by["truth"].max() - by["truth"].min()).rename("response_range")
    error = (np.sqrt(by["sq"].mean()) / span).rename("map_rmse_rel")
    out = o.merge(pd.concat([cover, span, error], axis=1).reset_index(), on=_KEY, how="left", validate="one_to_one")
    if out[["coverage80", "response_range", "map_rmse_rel"]].isna().any().any():
        raise ValueError("a cell of origins has no rows in obs or grid")
    out["exp_crps_rel"] = out["mean_exp_crps"] / out["response_range"]
    out["pit_coverage"], out["mean_regret_rel"] = out["coverage80"], out["regret_true"]
    out["seconds"] = out["fit_s"] + out["predict_s"]
    ref = out[out["history"] == 0].set_index(["condition", "muscle", "target_session", "row"])["mean_exp_crps"]
    at = pd.MultiIndex.from_frame(out[["condition", "muscle", "target_session", "row"]])
    out["exp_crps_vs_h0"] = out["mean_exp_crps"].to_numpy() / ref.reindex(at).to_numpy()
    return out


def _one_rule(table: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Rows of models without a context rule and of the capped models under ``rule`` (one row per model)."""
    return table[table["context_rule"].isna() | (table["context_rule"] == rule)]


def session_figures(cfg: SessionsConfig) -> list[str]:
    """Draw the summary figures of a finished single-target ``drift_forecast_sessions`` run and write its summary tables.

    The forecast illustrations need refits of their own: :func:`illustration_figures`.

    Args:
        cfg: The run's config.

    Returns:
        Written paths.

    Raises:
        ValueError: If the run forecasts several target sessions (the phase 2 snapshots need their own views).
    """
    if len(cfg.block["target_sessions"]) != 1:
        raise ValueError("these figures read one target session per patient; the snapshots run needs its own views")
    tables = load_tables(cfg.run_dir, ("origins", "obs", "grid"))
    fdir, nominal = os.path.join(cfg.run_dir, "figures"), float(cfg.raw["scores"]["pit_coverage"])
    cells = cell_metrics(tables)
    kept = cells[~cells["control"]]
    main = _one_rule(kept, MAIN_RULE)
    last = main[main["history"] == SUMMARY_HISTORY]
    cap_from = int(kept.loc[kept["rule_binds"], "history"].min())
    cap = int(kept.loc[kept["rule_binds"], "n_context"].max())
    pit = _one_rule(tables["obs"], MAIN_RULE)
    pit = pit[pit["history"] == SUMMARY_HISTORY].merge(last[_KEY], on=_KEY)
    figures = {
        "rank_matrix": viz.plot_rank_matrix(last, nominal_coverage=nominal, history=SUMMARY_HISTORY),
        "scores_by_condition": viz.plot_scores_by_condition(last, nominal_coverage=nominal, history=SUMMARY_HISTORY),
        "history_sweep": viz.plot_history_sweep(main, nominal_coverage=nominal, cap_from=cap_from),
        "history_gain": viz.plot_history_gain(main, cap_from=cap_from),
        "pit_histograms": viz.plot_pit(pit, history=SUMMARY_HISTORY),
        "compute_time": viz.plot_compute_time(main[main["device"] == "cuda"], cap),
    }
    paths = [p for name, fig in figures.items() for p in style.save_figure(fig, fdir, name)]
    cells.drop(columns=["model_version"]).to_csv(os.path.join(cfg.run_dir, "tables", "cell_metrics.csv"), index=False)
    channels = [ch for ch in load_channels(cfg) if np.isfinite(ch.onset)]
    return paths + write_read_tables(cells, channels, os.path.join(cfg.run_dir, "tables"))


def _series_forecast(channel: SessionChannel, block: Mapping[str, Any], seed: int, rows: Sequence[str],
                     refits: pd.DataFrame, grid: pd.DataFrame) -> viz.SeriesForecast:
    """The illustration data of one patient, checked against the true maps stored with its forecasts.

    Args:
        channel: Its Stage 1 channel.
        block: Illustration block.
        seed: Base seed (random electrodes).
        rows: Model rows drawn, in order.
        refits: The patient's rows of ``illustration_refits``.
        grid: The patient's rows of ``illustration_grid``.

    Returns:
        The data of :func:`.drift_sessions.plot_forecast_illustration`.

    Raises:
        ValueError: If a refit or a model is missing, or the rebuilt series is not the one that was forecast.
    """
    where = f"{channel.implant}/{channel.muscle}"
    n_refits, n_e = int(block["n_refits"]), channel.truth.shape[2]
    tau = np.sort(refits["t_origin"].unique()).astype(int)                                     # [K]
    truth = channel.truth.reshape(-1, n_e)[:tau[-1] + 1]                                       # [T + 1, E]
    maps, regret, error = {}, {}, {}
    for row in rows:
        r = refits[refits["row"] == row].sort_values("refit")
        g = grid[grid["row"] == row].sort_values(["refit", "electrode"])
        if tau.size != n_refits or len(r) != n_refits or len(g) != n_refits * n_e:
            raise ValueError(f"{where}: {row} has {len(r)} of {n_refits} refits in the tables; run the experiment first")
        if not np.allclose(g["truth"].to_numpy(float).reshape(n_refits, n_e), truth[tau]):
            raise ValueError(f"{where}: the rebuilt series is not the one that was forecast")
        model = str(r["model"].iloc[0])
        maps[model] = g["grid_mean"].to_numpy(float).reshape(n_refits, n_e)                    # [K, E]
        regret[model], error[model] = r["regret_true"].to_numpy(float), r["map_rmse_rel"].to_numpy(float)
    if int(block["n_top"]) > len(style.DRIFT_SESSIONS_TOP_TITLES):
        raise ValueError(f"n_top must be at most {len(style.DRIFT_SESSIONS_TOP_TITLES)}, got {block['n_top']}")
    top, drawn = trace_electrodes(channel, int(block["n_top"]), int(block["n_random"]), seed)
    electrodes = [(e, title.format(electrode=e)) for e, title in zip(top, style.DRIFT_SESSIONS_TOP_TITLES)]
    electrodes += [(e, style.DRIFT_SESSIONS_RANDOM_TITLE.format(electrode=e)) for e in drawn]
    trials = channel.trials
    return viz.SeriesForecast(
        channel.condition, channel.muscle, channel.session_length, channel.n_sessions, truth,
        trials.loc[trials["t"] < tau[-1], ["t", "electrode", "y"]], electrodes, tau,
        [int(k) - 1 for k in block["map_refits"]], maps, regret, error)


def _change_electrodes(before: np.ndarray, change: np.ndarray) -> list[tuple[int, str]]:
    """``(electrode, title)`` of the largest rise, the largest drop and the best electrode that barely changes.

    Args:
        before: True map before the change, shape [E].
        change: True map after the change minus ``before``, shape [E].
    """
    drop, rise = int(np.argmin(change)), int(np.argmax(change))
    stable = np.where(np.abs(change) <= np.quantile(np.abs(change), 0.25), before, -np.inf)    # [E]
    return [(rise, f"Largest rise (#{rise})"), (drop, f"Largest drop (#{drop})"),
            (int(np.argmax(stable)), f"Barely changes (#{int(np.argmax(stable))})")]


def _last_change(cfg: SessionsConfig, channel: SessionChannel, block: Mapping[str, Any], refits: pd.DataFrame,
                 grid: pd.DataFrame) -> viz.LastChange:
    """The refits around one patient's last change, checked against the true maps stored with its forecasts.

    Args:
        cfg: Config of ``drift_sessions_illustration.load_illustration_config``.
        channel: Its Stage 1 channel.
        block: Illustration block.
        refits: The patient's rows of ``illustration_change_refits``.
        grid: The patient's rows of ``illustration_change_grid``.

    Returns:
        The data of :func:`.drift_sessions.plot_last_change`.

    Raises:
        ValueError: If a refit or a model is missing, or the rebuilt series is not the one that was forecast.
    """
    where, n_e = f"{channel.implant}/{channel.muscle}", channel.truth.shape[2]
    change_block = block["last_change"]
    steps = change_steps(channel, change_block, cfg.horizon)
    origin = channel.target_session * channel.session_length + channel.origin
    tau = origin + int(change_block["step"]) * np.array(steps)                                 # [K]
    series = channel.truth.reshape(-1, n_e)                                                    # [S * J, E]
    before = series[int(np.ceil(channel.onset)) - 1]                                           # [E]
    change = series[tau[-1]] - before                                                          # [E]
    size = float(change @ change)
    truth = series[tau[0]:tau[-1] + 1]                                                         # [W, E]
    maps, regret, error, followed = {}, {}, {}, {}
    for row in cfg.rows:
        r = refits[refits["row"] == row].sort_values("step")
        g = grid[grid["row"] == row].sort_values(["step", "electrode"])
        if r["step"].tolist() != steps or len(g) != len(steps) * n_e:
            raise ValueError(f"{where}: {row} has the steps {r['step'].tolist()}, not {steps}; run the experiment first")
        if not np.allclose(g["truth"].to_numpy(float).reshape(-1, n_e), series[tau]):
            raise ValueError(f"{where}: the rebuilt series is not the one that was forecast")
        model = str(r["model"].iloc[0])
        maps[model] = g["grid_mean"].to_numpy(float).reshape(-1, n_e)                          # [K, E]
        regret[model], error[model] = r["regret_true"].to_numpy(float), r["map_rmse_rel"].to_numpy(float)
        followed[model] = (maps[model] - before) @ change / size                               # [K]
    trials = channel.trials
    shown = [steps.index(int(k)) for k in change_block["map_steps"]] + [len(steps) - 1]
    return viz.LastChange(
        channel.condition, channel.muscle, channel.onset, channel.duration, truth,
        trials.loc[trials["t"].between(tau[0], tau[-1], inclusive="left"), ["t", "electrode", "y"]],
        _change_electrodes(before, change), tau, shown, maps, regret, error, (truth - before) @ change / size, followed)


def illustration_figures(cfg: SessionsConfig, block: Mapping[str, Any]) -> list[str]:
    """Draw the forecast illustrations of a finished run.

    One figure per patient over its whole series into ``<run_dir>/figures/forecast_illustration``, and one per patient of
    the ``last_change`` block around its last change into ``<run_dir>/figures/last_change_illustration``.

    Args:
        cfg: Config of ``drift_sessions_illustration.load_illustration_config``.
        block: Its illustration block.

    Returns:
        Written paths.
    """
    def own_rows(tables: Mapping[str, pd.DataFrame], channel: SessionChannel) -> list[pd.DataFrame]:
        return [t[(t["implant"] == channel.implant) & (t["muscle"] == channel.muscle)] for t in tables.values()]

    tables, series = load_tables(cfg.run_dir, ("illustration_refits", "illustration_grid")), load_series(cfg)
    paths: list[str] = []
    for channel in illustrated_channels(cfg, block, series):
        own = own_rows(tables, channel)
        fig = viz.plot_forecast_illustration(_series_forecast(channel, block, cfg.seed, cfg.rows, *own))
        paths += style.save_figure(fig, os.path.join(cfg.run_dir, "figures", "forecast_illustration"),
                                   f"{channel.condition}__{channel.muscle}")
    changed = last_change_channels(cfg, block, series)
    if changed:
        tables = load_tables(cfg.run_dir, ("illustration_change_refits", "illustration_change_grid"))
    for channel in changed:
        fig = viz.plot_last_change(_last_change(cfg, channel, block, *own_rows(tables, channel)))
        paths += style.save_figure(fig, os.path.join(cfg.run_dir, "figures", "last_change_illustration"),
                                   f"{channel.condition}__{channel.muscle}")
    return paths


def _tracking_example(pair: Sequence[SpeedSeries], grid: pd.DataFrame) -> viz.TrackingExample:
    """The illustration data of one patient x operation."""
    first = pair[0]
    change = first.after - first.before                                                        # [E]
    parts = []
    for s in pair:
        g = grid[(grid["implant"] == implant_of(s.operation, s.speed)) & (grid["muscle"] == s.muscle)]
        parts.append(g[["model", "j0", "electrode", "grid_mean"]].assign(speed=s.speed))
    n_stim = first.truth.shape[1]
    return viz.TrackingExample(
        first.operation, first.muscle,
        _change_electrodes(first.before, change),
        {s.speed: s.truth[TARGET_SESSION] for s in pair},
        {s.speed: s.trials[s.trials["session"] == TARGET_SESSION] for s in pair},
        {s.speed: (s.onset - TARGET_SESSION * n_stim, s.onset - TARGET_SESSION * n_stim + s.duration) for s in pair},
        pd.concat(parts, ignore_index=True))


def tracking_figures(cfg: SessionsConfig, tracking: Mapping[str, Any]) -> list[str]:
    """Draw the figures of a finished ``drift_tracking_speed`` run into ``<run_dir>/figures``.

    Args:
        cfg: Its session config.
        tracking: Its tracking block.

    Returns:
        Written paths.
    """
    tables = load_tables(cfg.run_dir, ("grid", "tracking", "delays"))
    series = build_speed_series(cfg.block, tracking, cfg.seed)
    fdir = os.path.join(cfg.run_dir, "figures")
    rows = []
    for s in series:
        change = s.after - s.before                                                            # [E]
        path = (s.truth[TARGET_SESSION] - s.before) @ change / float(change @ change)          # [J]
        rows.append(pd.DataFrame({"operation": s.operation, "speed": s.speed, "followed": path,
                                  "since_onset": np.arange(path.size) + TARGET_SESSION * path.size - s.onset}))
    lo = tables["tracking"]["since_onset"].min()
    truth = pd.concat(rows).groupby(["operation", "speed", "since_onset"], as_index=False)["followed"].mean()
    truth = truth[truth["since_onset"].between(lo, tables["tracking"]["since_onset"].max())]
    paths = style.save_figure(viz.plot_tracking_curves(tables["tracking"], truth), fdir, "tracking_curves")
    paths += style.save_figure(viz.plot_tracking_delay(tables["delays"]), fdir, "tracking_delay")
    groups: dict[tuple[str, str], list[SpeedSeries]] = {}
    for s in series:
        groups.setdefault((s.operation, s.muscle), []).append(s)
    for (operation, muscle), pair in groups.items():
        paths += style.save_figure(viz.plot_tracking_illustration(_tracking_example(pair, tables["grid"])),
                                   os.path.join(fdir, "tracking_illustration"), f"{operation}__{muscle}")
    return paths
