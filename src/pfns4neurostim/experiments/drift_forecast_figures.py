"""Figures of a drift-forecast run, rebuilt from its tables (Hyp E): the ``--replot`` of ``drift_forecast``.

::

    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_spinal.yaml --replot
    python -m pfns4neurostim drift_forecast --run-dir output/drift/spinal/baseline --replot

Fits nothing and touches no GPU or cell cache. Reads ``<run_dir>/tables/`` and the run's own ``config.yaml`` (implants,
response rule, data root, ground-truth window, nominal PIT coverage), and re-reads the ordered recordings only for what
the tables do not hold: the responses of the sweeps before the first origin, the electrode grid positions, and the
window ground truth. Two consistency checks fail fast: the loaded responses must equal the run's ``y`` on every target,
and the relative regret recomputed from the loaded ground truth and each model's pick must equal ``origins.csv``.

Writes ``<run_dir>/figures/``: ``forecast_scores``, ``crps_over_session``, ``pit_histograms``, ``cumulative_regret``
and, in ``forecast_illustration/``, one figure per EMG channel plus ``candidates.csv`` (the sortable gallery index); a
context-sampling run writes ``context_sensitivity`` only. CRPS is drawn as a fraction of each channel's response range
(absolute; the contrast figure was removed 2026-11-27, ``contrasts.csv`` is still written by the run). SVG unless the
user asks for another format.
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from ..analysis.drift_forecast import candidates_table
from ..data.loaders import spinal_ordered
from ..visualization import drift_forecast as viz
from ..visualization import style
from .drift_forecast import window_ground_truth

__all__ = [
    "TABLE_NAMES",
    "HELD_IMPLANTS",
    "load_run",
    "load_trials",
    "build_channel_forecasts",
    "check_consistency",
    "illustration_file",
    "replot",
]

TABLE_NAMES: tuple[str, ...] = ("obs", "origins", "channel_scores", "channel_contrasts", "contrasts", "pit_hist")
#: Sub-folder of ``figures/`` holding the per-channel illustrations and the candidates table.
ILLUSTRATION_DIR: str = "forecast_illustration"
CANDIDATES_FILE: str = "candidates.csv"
#: Figure of a context-sampling run (the per-channel illustrations and candidates are drawn for whole-array runs only).
SENSITIVITY_FIGURE: str = "context_sensitivity"
#: Implants whose candidate rows stay unranked (drawn, numbers kept). Empty since 2026-11-26: the user kept rat3 C4
#: 300 uA's first 96 stimulations in the data pending the collaborator's answer (task plan Step 2); ``--held-implants``
#: holds implants out again.
HELD_IMPLANTS: tuple[str, ...] = ()
_TRIAL_COLUMNS: tuple[str, ...] = ("implant", "muscle", "j", "sweep", "electrode", "p0", "p1", "y")


def load_run(run_dir: str) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Read a run's resolved config and tables.

    Args:
        run_dir: ``<output_root>/spinal/<tag>``.

    Returns:
        ``(config, tables)``; ``tables`` has the keys of :data:`TABLE_NAMES`.

    Raises:
        FileNotFoundError: If the run has no ``config.yaml`` or ``tables/``.
    """
    cfg_path, tdir = os.path.join(run_dir, "config.yaml"), os.path.join(run_dir, "tables")
    if not os.path.isfile(cfg_path) or not os.path.isdir(tdir):
        raise FileNotFoundError(f"--replot: {run_dir} has no config.yaml / tables/. Run without --replot first.")
    with open(cfg_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    tables = {n: pd.read_csv(os.path.join(tdir, f"{n}.csv.gz" if n == "obs" else f"{n}.csv")) for n in TABLE_NAMES}
    return cfg, tables


def load_trials(
    cfg: Mapping[str, Any],
    implants: Sequence[str],
    *,
    data_root: str | None = None,
    sessions: Mapping[str, spinal_ordered.OrderedSpinalSession] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Re-read the ordered recordings of the run's implants (no fit).

    Args:
        cfg: The run's resolved config.
        implants: Implants to load (those present in the run's tables).
        data_root: Overrides the config's ``data_root``.
        sessions: Pre-built sessions (tests); default loads them with the run's response rule.

    Returns:
        ``(trials, xy)``: every trial (columns ``implant, muscle, j, sweep, electrode, p0, p1, y``) and each implant's
        integer grid positions, shape [E, 2].

    Raises:
        RuntimeError: If the loader's cohort differs from the one the run recorded (its responses may differ).
    """
    recorded = cfg.get("resolved", {}).get("data_cohort")
    if recorded is not None and recorded != spinal_ordered.COHORT:
        raise RuntimeError(f"the run used data cohort {recorded!r} but the loader is {spinal_ordered.COHORT!r}; "
                           "the replot would draw different responses than the run scored")
    root = str(cfg["data_root"]) if data_root is None else data_root
    parts, xy = [], {}
    for implant in implants:
        s = sessions[implant] if sessions is not None else spinal_ordered.load_ordered_session(
            implant, data_root=root, response=cfg["response"])
        parts.append(s.trials[list(_TRIAL_COLUMNS[1:])].assign(implant=implant)[list(_TRIAL_COLUMNS)])
        xy[implant] = np.asarray(s.ch2xy).astype(int)                                  # [E, 2]
    return pd.concat(parts, ignore_index=True), xy


def check_consistency(
    trials: pd.DataFrame,
    obs: pd.DataFrame,
    origins: pd.DataFrame,
    n_electrodes: Mapping[str, int],
    gt_half_width: int,
    *,
    rtol: float,
) -> None:
    """Fail fast if the loaded recordings are not the ones the run scored.

    Two checks: every target observation of ``obs`` has the loaded trial's ``y`` and electrode (same ``j``), and the
    relative regret recomputed from the loaded window ground truth and each pick equals ``origins['regret_rel']``
    (NaN where the pick has no ground truth).

    Args:
        trials: Loaded trials.
        obs: ``obs`` table.
        origins: ``origins`` table.
        n_electrodes: Electrode count per implant.
        gt_half_width: The run's ``gt_window_sweeps``.
        rtol: Relative tolerance of the comparisons.

    Raises:
        RuntimeError: On the first mismatch, naming the channel.
    """
    key = ["implant", "muscle", "j"]
    first = obs[obs["model"] == obs["model"].iloc[0]][key + ["y", "electrode"]]
    merged = first.merge(trials[key + ["y", "electrode"]], on=key, how="left", suffixes=("", "_loaded"))
    if merged["y_loaded"].isna().any():
        raise RuntimeError(f"{int(merged['y_loaded'].isna().sum())} target observations have no loaded trial (same j)")
    bad = ~np.isclose(merged["y"], merged["y_loaded"], rtol=rtol, atol=0.0) | (merged["electrode"] != merged["electrode_loaded"])
    if bad.any():
        row = merged[bad].iloc[0]
        raise RuntimeError(f"loaded responses differ from the run's at {int(bad.sum())} targets, first "
                           f"{row['implant']}/{row['muscle']} j={int(row['j'])}: run y={row['y']!r}, loaded "
                           f"y={row['y_loaded']!r}")
    for (implant, muscle), tr in trials.groupby(["implant", "muscle"], sort=False):
        sel = origins[(origins["implant"] == implant) & (origins["muscle"] == muscle)]
        gts = {int(k): window_ground_truth(tr, int(k), n_electrodes[implant], gt_half_width)
               for k in sel["origin"].unique()}
        for r in sel.itertuples():
            gt = gts[int(r.origin)]
            g = gt[int(r.pick)]
            regret = (np.nanmax(gt) - g) / (np.nanmax(gt) - np.nanmin(gt)) if np.isfinite(g) else np.nan
            if not np.isclose(regret, r.regret_rel, rtol=rtol, atol=rtol, equal_nan=True):
                raise RuntimeError(f"{implant}/{muscle} {r.model} origin {r.origin}: regret recomputed from the loaded "
                                   f"ground truth is {regret!r}, the run's table has {r.regret_rel!r}")


def _by_sweep(tr: pd.DataFrame, sweeps: np.ndarray, n_electrodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Per sweep and electrode, the sum and count of ``y``, each shape [S, E]."""
    pos = np.searchsorted(sweeps, tr["sweep"].to_numpy())                       # [N]
    sums = np.zeros((sweeps.size, n_electrodes))
    counts = np.zeros((sweeps.size, n_electrodes))
    np.add.at(sums, (pos, tr["electrode"].to_numpy(int)), tr["y"].to_numpy(float))
    np.add.at(counts, (pos, tr["electrode"].to_numpy(int)), 1.0)
    return sums, counts


def build_channel_forecasts(
    trials: pd.DataFrame,
    xy: Mapping[str, np.ndarray],
    tables: Mapping[str, pd.DataFrame],
    gt_half_width: int,
    coverage: float,
) -> list[viz.ChannelForecast]:
    """One :class:`~pfns4neurostim.visualization.drift_forecast.ChannelForecast` per channel of the run.

    Args:
        trials: Loaded trials of the run's implants.
        xy: Integer grid positions per implant, shape [E, 2].
        tables: The run's tables (``obs`` and ``origins`` are used).
        gt_half_width: The run's ``gt_window_sweeps``; the ground truth at sweep ``s`` is
            :func:`~pfns4neurostim.experiments.drift_forecast.window_ground_truth` of origin ``s - 1``.
        coverage: Nominal coverage of the ``q_lo`` / ``q_hi`` interval (the run's ``scores.pit_coverage``).

    Returns:
        The channels, in the order of ``obs``.

    Raises:
        ValueError: If ``obs`` has no ``q_lo`` / ``q_hi`` columns (a run that predates the stored interval bounds).
    """
    obs, origins = tables["obs"], tables["origins"]
    missing = sorted({"q_lo", "q_hi"} - set(obs.columns))
    if missing:
        raise ValueError(f"obs.csv.gz lacks {missing}: the run predates the stored predictive-interval bounds "
                         "(2026-11-26); rerun the forecast to refresh its tables")
    out = []
    for (implant, muscle), o in obs.groupby(["implant", "muscle"], sort=False):
        tr = trials[(trials["implant"] == implant) & (trials["muscle"] == muscle)]
        pos_xy = xy[implant]                                                      # [E, 2]
        n_e = pos_xy.shape[0]
        sweeps = np.sort(tr["sweep"].unique())                                    # [S]
        sums, counts = _by_sweep(tr, sweeps, n_e)
        measured = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)    # [S, E]
        gt = np.stack([window_ground_truth(tr, int(s) - 1, n_e, gt_half_width) for s in sweeps])   # [S, E]
        ks = np.sort(o["origin"].unique())                                        # [K]
        cum_sums, cum_counts = np.cumsum(sums, axis=0), np.cumsum(counts, axis=0)   # [S, E]
        at = np.searchsorted(sweeps, ks)                                          # [K] row of each origin
        seen = np.where(cum_counts[at] > 0, cum_sums[at] / np.maximum(cum_counts[at], 1), np.nan)   # [K, E]
        mean, lo, hi, pick, regret, log_score = {}, {}, {}, {}, {}, {}
        sel_origins = origins[(origins["implant"] == implant) & (origins["muscle"] == muscle)]
        for model, om in o.groupby("model", sort=False):
            ki = np.searchsorted(ks, om["origin"].to_numpy())
            cell = om.groupby([ki, om["electrode"].to_numpy(int)])[["mean", "q_lo", "q_hi"]].mean()
            idx = np.array(cell.index.tolist())                                   # [n, 2]
            for name, table in (("mean", mean), ("q_lo", lo), ("q_hi", hi)):
                arr = np.full((ks.size, n_e), np.nan)                             # [K, E]
                arr[idx[:, 0], idx[:, 1]] = cell[name].to_numpy()
                table[model] = arr
            po = sel_origins[sel_origins["model"] == model].set_index("origin").reindex(ks)
            pick[model] = po["pick"].to_numpy(int)
            regret[model] = po["regret_rel"].to_numpy(float)
            log_score[model] = om.groupby("origin")["log_score"].mean().reindex(ks).to_numpy(float)
        out.append(viz.ChannelForecast(implant, muscle, pos_xy, sweeps, measured, gt, ks, mean, lo, hi, pick,
                                       regret, log_score, seen, gt_half_width, coverage))
    return out


def illustration_file(implant: str, muscle: str) -> str:
    """File stem of one channel's illustration (``<implant>__<muscle with underscores>``)."""
    return f"{implant}__{muscle.replace(' ', '_')}"


def replot(
    run_dir: str,
    formats: Sequence[str] = ("svg",),
    *,
    data_root: str | None = None,
    sessions: Mapping[str, spinal_ordered.OrderedSpinalSession] | None = None,
    illustration_models: Sequence[str] | None = None,
    map_origins: Sequence[int] | None = None,
    candidate_n_top: int = 10,
    candidate_block_fraction: float = 0.25,
    held_implants: Sequence[str] | None = None,
    check_rtol: float = 1e-9,
) -> list[str]:
    """Rebuild every figure and the candidates table of a drift-forecast run from its tables (no model fit).

    Args:
        run_dir: Run directory.
        formats: Figure formats (SVG only unless the user asks for another).
        data_root: Overrides the run config's ``data_root``.
        sessions: Pre-built sessions (tests).
        illustration_models: Models of the per-channel illustration; default :data:`style.DRIFT_ILLUSTRATION_MODELS`.
        map_origins: The two map-row origins of the illustrations; default early and last.
        candidate_n_top: Strongest electrodes whose drift the candidates table measures.
        candidate_block_fraction: First / last block fraction of the candidates table's fold.
        held_implants: Implants left unranked in the candidates table; default :data:`HELD_IMPLANTS`.
        check_rtol: Tolerance of the consistency checks.

    Returns:
        Written paths (figures and the candidates table).

    Raises:
        FileNotFoundError: If the run has no tables.
        RuntimeError: If the recordings are not the ones the run scored (:func:`check_consistency`).
    """
    cfg, t = load_run(run_dir)
    implants = list(dict.fromkeys(t["obs"]["implant"]))
    trials, xy = load_trials(cfg, implants, data_root=data_root, sessions=sessions)
    ranges = viz.response_ranges(trials)
    if cfg.get("context_sampling") is not None:                       # context-size sensitivity: its own figure only
        fig = viz.plot_context_sensitivity(t["channel_scores"], ranges,
                                           nominal_coverage=float(cfg["scores"]["pit_coverage"]))
        return style.save_figure(fig, os.path.join(run_dir, "figures"), SENSITIVITY_FIGURE, formats=tuple(formats))
    half = int(cfg["gt_window_sweeps"])
    check_consistency(trials, t["obs"], t["origins"], {i: x.shape[0] for i, x in xy.items()}, half, rtol=check_rtol)
    fdir, idir = os.path.join(run_dir, "figures"), os.path.join(run_dir, "figures", ILLUSTRATION_DIR)
    fmts = tuple(formats)
    nominal = float(cfg["scores"]["pit_coverage"])
    written: list[str] = []

    figures = {"forecast_scores": lambda: viz.plot_forecast_scores(t["channel_scores"], nominal_coverage=nominal),
               "crps_over_session": lambda: viz.plot_crps_over_session(t["origins"], ranges),
               "pit_histograms": lambda: viz.plot_pit_histograms(t["pit_hist"]),
               "cumulative_regret": lambda: viz.plot_cumulative_regret(t["origins"])}
    for name, make in figures.items():
        written += style.save_figure(make(), fdir, name, formats=fmts)

    channels = build_channel_forecasts(trials, xy, t, half, nominal)
    for cf in channels:
        fig = viz.plot_channel_illustration(cf, models=illustration_models, map_origins=map_origins)
        written += style.save_figure(fig, idir, illustration_file(cf.implant, cf.muscle), formats=fmts)

    named = next((c for c in cfg["contrasts"] if c["role"] == "named"), None)
    a, b = (named["a"], named["b"]) if named else style.DRIFT_NAMED_CONTRAST
    gp_models = [m for m in dict.fromkeys(t["channel_scores"]["model"]) if style.model_style(m).family == "gp"]
    cand = candidates_table(trials, t["channel_scores"], t["origins"], a=a, b=b, gp_models=gp_models,
                            n_top=candidate_n_top, quarter_fraction=candidate_block_fraction,
                            held_implants=HELD_IMPLANTS if held_implants is None else held_implants)
    cand["file"] = [f"{ILLUSTRATION_DIR}/{illustration_file(i, m)}.{fmts[0]}"
                    for i, m in zip(cand["implant"], cand["muscle"])]
    os.makedirs(idir, exist_ok=True)
    path = os.path.join(idir, CANDIDATES_FILE)
    cand.to_csv(path, index=False)
    written.append(path)
    return written


_TRACKING_KEYS: frozenset[str] = frozenset({
    "diagnostics_run", "forecast_run", "sweep_mean_implants", "example", "example_models", "example_n_top", "score_models",
    "provisional_implants", "data_root", "out_dir", "name", "formats", "panel_letters"})


def build_drift_tracking(config_path: str, *, out_dir: str | None = None,
                         sessions: Mapping[str, spinal_ordered.OrderedSpinalSession] | None = None) -> list[str]:
    """Render the *Within-session drift tracking* figure from a ``configs/paper`` YAML (no model fit).

    Args:
        config_path: YAML with the run directories, the example channel and the layout switches.
        out_dir: Overrides the config's ``out_dir``.
        sessions: Pre-built sessions (tests).

    Returns:
        Written paths.

    Raises:
        ValueError: On an unknown or missing config key, or an example channel the forecast run does not hold.
    """
    from ..visualization.drift_tracking import plot_drift_tracking  # noqa: PLC0415 - keeps this module's import light

    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    unknown, missing = set(cfg) - _TRACKING_KEYS, _TRACKING_KEYS - set(cfg)
    if unknown or missing:
        raise ValueError(f"{config_path}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
    per_sweep = pd.read_csv(os.path.join(str(cfg["diagnostics_run"]), "tables", "per_sweep.csv"))
    run_cfg, t = load_run(str(cfg["forecast_run"]))
    implant, muscle = cfg["example"]["implant"], cfg["example"]["muscle"]
    if not ((t["obs"]["implant"] == implant) & (t["obs"]["muscle"] == muscle)).any():
        raise ValueError(f"{config_path}: the forecast run has no channel {implant}/{muscle}")
    trials, xy = load_trials(run_cfg, [implant], data_root=cfg["data_root"], sessions=sessions)
    half, nominal = int(run_cfg["gt_window_sweeps"]), float(run_cfg["scores"]["pit_coverage"])
    one = {name: (df[(df["implant"] == implant) & (df["muscle"] == muscle)] if "muscle" in df else df)
           for name, df in t.items()}
    example = next(cf for cf in build_channel_forecasts(trials, xy, one, half, nominal) if cf.muscle == muscle)
    fig = plot_drift_tracking(per_sweep, example, t["channel_scores"], nominal_coverage=nominal,
                              sweep_mean_implants=cfg["sweep_mean_implants"], example_models=list(cfg["example_models"]),
                              example_n_top=int(cfg["example_n_top"]), score_models=list(cfg["score_models"]),
                              provisional_implants=list(cfg["provisional_implants"]),
                              panel_letters=bool(cfg["panel_letters"]))
    return style.save_figure(fig, out_dir or str(cfg["out_dir"]), str(cfg["name"]), formats=tuple(cfg["formats"]))
