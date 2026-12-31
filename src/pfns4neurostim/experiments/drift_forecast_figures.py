"""Figures of a drift-forecast run, rebuilt from its tables (Hyp E): the ``--replot`` of ``drift_forecast``.

::

    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_spinal.yaml --replot
    python -m pfns4neurostim drift_forecast --run-dir output/neural-drift/spinal-drift/baseline --replot

Fits nothing and touches no GPU or cell cache. Reads ``<run_dir>/tables/`` and the run's own ``config.yaml`` (implants,
response rule, data root, ground-truth window, nominal PIT coverage), and re-reads the ordered recordings only for what
the tables do not hold: the responses of the windows before the first origin, the electrode grid positions, and the
window ground truth. Two consistency checks fail fast: the loaded responses must equal the run's ``y`` on every target,
and the relative regret recomputed from the loaded ground truth and each model's pick must equal ``origins.csv``.

Writes ``<run_dir>/figures/``: ``forecast_scores``, ``forecast_ranks``, ``pit_histograms``; ``crps_over_session`` and
``cumulative_regret`` once per x axis, in ``time_sweep/`` (stimulation index) and ``stimulation_sweep/`` (window count;
a synthetic run adds ``cumulative_regret_true``, the regret against the exact truth at T + 1, in two pooled panels, drift
scenarios and no drift; ``cumulative_regret`` pools only its drift scenarios in the last regret panel)
and, in ``forecast_illustration/``, one figure per EMG channel in each of ``time_sweep/`` (top row on the stimulation
index) and ``stimulation_sweep/`` (one point per window; a synthetic run draws one per scenario x draw), plus
``candidates.csv`` (the sortable gallery index, spinal runs only); a
context-sampling run writes ``context_sensitivity`` (every channel pooled) and, with several animals,
``context_sensitivity_<animal>`` per animal. CRPS is drawn as a fraction of each channel's response range
(absolute; the contrast figure was removed 2026-11-27, ``contrasts.csv`` is still written by the run). SVG unless the
user asks for another format.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from ..analysis.drift_forecast import candidates_table
from ..analysis.drift_synthetic_audit import audit_tables, split_implant
from ..visualization import drift_forecast as viz
from ..visualization import style
from ..visualization.drift import rat_of
from ..visualization.drift_synthetic import plot_mean_error_by_steps_ahead, plot_regret_by_ground_truth, plot_truth_maps
from ..visualization.drift_tracking import plot_forecast_ranks
from ..seeding import seed_for
from .drift_forecast import (CONTEXT_SEED_NAME, GZ_TABLES, DriftSession, data_cohort, load_sessions, scale_xy,
                             sobol_context_mask, symmetric_window, window_ground_truth)

__all__ = [
    "TABLE_NAMES",
    "HELD_IMPLANTS",
    "load_run",
    "load_trials",
    "build_channel_forecasts",
    "check_data_cohort",
    "check_consistency",
    "illustration_file",
    "context_kept_per_window",
    "cell_timings",
    "build_context_latency",
    "replot",
]

TABLE_NAMES: tuple[str, ...] = ("obs", "origins", "channel_scores", "channel_contrasts", "contrasts", "pit_hist")
#: Read when present: ``grid`` (each cell's mean over the whole grid at T + 1, written since 2026-12-02) feeds the
#: stimulation-index illustration maps; a context-sampling run never draws them.
OPTIONAL_TABLES: tuple[str, ...] = ("grid",)
#: Sub-folder of ``figures/`` holding the per-channel illustrations and the candidates table.
ILLUSTRATION_DIR: str = "forecast_illustration"
CANDIDATES_FILE: str = "candidates.csv"
#: Figure of a context-sampling run (the per-channel illustrations and candidates are drawn for whole-array runs only).
SENSITIVITY_FIGURE: str = "context_sensitivity"
#: Implants whose candidate rows stay unranked (drawn, numbers kept). Empty since 2026-11-26: the user kept rat3 C4
#: 300 uA's first 96 stimulations in the data pending the collaborator's answer (task plan Step 2); ``--held-implants``
#: holds implants out again.
HELD_IMPLANTS: tuple[str, ...] = ()
_TRIAL_COLUMNS: tuple[str, ...] = ("implant", "muscle", "j", "window", "electrode", "p0", "p1", "y")


def load_run(run_dir: str) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Read a run's resolved config and tables.

    Args:
        run_dir: ``<output_root>/<tag>`` (e.g. ``output/neural-drift/spinal-drift/baseline``).

    Returns:
        ``(config, tables)``; ``tables`` has the keys of :data:`TABLE_NAMES`, plus those of :data:`OPTIONAL_TABLES`
        the run wrote.

    Raises:
        FileNotFoundError: If the run has no ``config.yaml`` or ``tables/``.
    """
    cfg_path, tdir = os.path.join(run_dir, "config.yaml"), os.path.join(run_dir, "tables")
    if not os.path.isfile(cfg_path) or not os.path.isdir(tdir):
        raise FileNotFoundError(f"--replot: {run_dir} has no config.yaml / tables/. Run without --replot first.")
    with open(cfg_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    def path(name: str) -> str:
        return os.path.join(tdir, f"{name}.csv.gz" if name in GZ_TABLES else f"{name}.csv")

    tables = {n: pd.read_csv(path(n)) for n in TABLE_NAMES}
    tables.update({n: pd.read_csv(path(n)) for n in OPTIONAL_TABLES if os.path.isfile(path(n))})
    return cfg, tables


def check_data_cohort(cfg: Mapping[str, Any]) -> None:
    """Fail fast if the loader / generator no longer produces the data the run scored.

    Args:
        cfg: The run's resolved config.

    Raises:
        RuntimeError: If the cohort recorded in ``cfg['resolved']`` differs from the current one (spinal: the loader's
            cohort; synthetic: the generator's, plus the digest of the run's ``synthetic`` block).
    """
    recorded = cfg.get("resolved", {}).get("data_cohort")
    current = data_cohort(cfg["dataset"], cfg.get("synthetic"))
    if recorded is not None and recorded != current:
        raise RuntimeError(f"the run used data cohort {recorded!r} but the loader is {current!r}; "
                           "the replot would draw different responses than the run scored")


def load_trials(
    cfg: Mapping[str, Any],
    implants: Sequence[str],
    *,
    data_root: str | None = None,
    sessions: Mapping[str, DriftSession] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Re-read the ordered recordings of the run's implants, or rebuild its synthetic sessions (no fit).

    Args:
        cfg: The run's resolved config.
        implants: Implants to load (those present in the run's tables).
        data_root: Overrides the config's ``data_root``.
        sessions: Pre-built sessions (tests); default loads them with the run's response rule (spinal) or rebuilds them
            from the config's ``synthetic`` block (synthetic).

    Returns:
        ``(trials, xy)``: every trial (columns ``implant, muscle, j, window, electrode, p0, p1, y``) and each implant's
        integer grid positions, shape [E, 2].

    Raises:
        RuntimeError: If the loader's cohort differs from the one the run recorded (its responses may differ).
    """
    check_data_cohort(cfg)
    loaded = sessions if sessions is not None else load_sessions(cfg, implants, data_root=data_root)
    parts, xy = [], {}
    for implant in implants:
        s = loaded[implant]
        tr = s.trials.assign(implant=implant, window=s.trials["j"] // int(cfg["window"]))
        parts.append(tr[list(_TRIAL_COLUMNS)])
        xy[implant] = np.asarray(s.ch2xy).astype(int)                                  # [E, 2]
    return pd.concat(parts, ignore_index=True), xy


def check_consistency(
    trials: pd.DataFrame,
    obs: pd.DataFrame,
    origins: pd.DataFrame,
    n_electrodes: Mapping[str, int],
    gt_half_width: int,
    window: int,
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
        gt_half_width: The run's ``gt_window_stimulations``.
        window: The run's ``window`` (stimulations per window).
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
        gts = {int(k): window_ground_truth(tr, *symmetric_window((int(k) + 1) * window, gt_half_width),
                                           n_electrodes[implant])
               for k in sel["origin"].unique()}
        for r in sel.itertuples():
            gt = gts[int(r.origin)]
            g = gt[int(r.pick)]
            regret = (np.nanmax(gt) - g) / (np.nanmax(gt) - np.nanmin(gt)) if np.isfinite(g) else np.nan
            if not np.isclose(regret, r.regret_rel, rtol=rtol, atol=rtol, equal_nan=True):
                raise RuntimeError(f"{implant}/{muscle} {r.model} origin {r.origin}: regret recomputed from the loaded "
                                   f"ground truth is {regret!r}, the run's table has {r.regret_rel!r}")


def _by_window(tr: pd.DataFrame, windows: np.ndarray, n_electrodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Per window and electrode, the sum and count of ``y``, each shape [S, E]."""
    pos = np.searchsorted(windows, tr["window"].to_numpy())                       # [N]
    sums = np.zeros((windows.size, n_electrodes))
    counts = np.zeros((windows.size, n_electrodes))
    np.add.at(sums, (pos, tr["electrode"].to_numpy(int)), tr["y"].to_numpy(float))
    np.add.at(counts, (pos, tr["electrode"].to_numpy(int)), 1.0)
    return sums, counts


def _grid_means(
    grid: pd.DataFrame,
    implant: str,
    muscle: str,
    ks: np.ndarray,
    n_electrodes: int,
    picks: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Per model, the predicted mean at every electrode at ``T + 1`` of each origin, shape [K, E].

    Args:
        grid: The run's ``grid`` table.
        implant: Implant id.
        muscle: Muscle name.
        ks: The channel's origins, ascending, shape [K].
        n_electrodes: Electrodes of the array.
        picks: Per model, the pick recorded in ``origins`` at each origin, shape [K].

    Returns:
        ``{model: [K, E]}`` for every model of ``picks``.

    Raises:
        RuntimeError: If a (model, origin, electrode) is missing or repeated, or an argmax differs from the pick.
    """
    g = grid[(grid["implant"] == implant) & (grid["muscle"] == muscle)]
    out = {}
    for model, pick in picks.items():
        gm = g[g["model"] == model]
        if gm.duplicated(["origin", "electrode"]).any():
            raise RuntimeError(f"{implant}/{muscle} {model}: repeated (origin, electrode) rows in the grid table")
        arr = gm.pivot(index="origin", columns="electrode", values="grid_mean").reindex(index=ks, columns=np.arange(n_electrodes)).to_numpy(float)   # [K, E]
        if not np.isfinite(arr).all():
            raise RuntimeError(f"{implant}/{muscle} {model}: the grid table misses an origin or electrode")
        if not np.array_equal(np.argmax(arr, axis=1), pick):
            raise RuntimeError(f"{implant}/{muscle} {model}: the grid table's argmax differs from the recorded picks")
        out[model] = arr
    return out


def build_channel_forecasts(
    trials: pd.DataFrame,
    xy: Mapping[str, np.ndarray],
    tables: Mapping[str, pd.DataFrame],
    gt_half_width: int,
    coverage: float,
    window: int,
    truth: Mapping[tuple[str, str], np.ndarray] | None = None,
) -> list[viz.ChannelForecast]:
    """One :class:`~pfns4neurostim.visualization.drift_forecast.ChannelForecast` per channel of the run.

    Args:
        trials: Loaded trials of the run's implants.
        xy: Integer grid positions per implant, shape [E, 2].
        tables: The run's tables (``obs`` and ``origins`` are used, and ``grid`` when present: each channel's
            ``grid_mean``, checked against the recorded picks).
        gt_half_width: The run's ``gt_window_stimulations``; the ground truth at window ``s`` is
            :func:`~pfns4neurostim.experiments.drift_forecast.window_ground_truth` centred on its first stimulation
            ``s * window`` (``T + 1`` of origin ``s - 1``).
        coverage: Nominal coverage of the ``q_lo`` / ``q_hi`` interval (the run's ``scores.pit_coverage``).
        window: The run's ``window`` (stimulations per window).
        truth: Synthetic runs only: the exact truth per ``(implant, muscle)``, shape [J, E] each; with it each channel
            also carries the run's ``regret_true``.

    Returns:
        The channels, in the order of ``obs``.

    Raises:
        ValueError: If ``obs`` has no ``q_lo`` / ``q_hi`` columns (a run that predates the stored interval bounds).
        RuntimeError: If a ``grid`` table does not cover every (model, origin, electrode) of a channel, or its argmax
            is not the pick recorded in ``origins``.
    """
    obs, origins, grid = tables["obs"], tables["origins"], tables.get("grid")
    missing = sorted({"q_lo", "q_hi"} - set(obs.columns))
    if missing:
        raise ValueError(f"obs.csv.gz lacks {missing}: the run predates the stored predictive-interval bounds "
                         "(2026-11-26); rerun the forecast to refresh its tables")
    out = []
    for (implant, muscle), o in obs.groupby(["implant", "muscle"], sort=False):
        tr = trials[(trials["implant"] == implant) & (trials["muscle"] == muscle)]
        pos_xy = xy[implant]                                                      # [E, 2]
        n_e = pos_xy.shape[0]
        windows = np.sort(tr["window"].unique())                                    # [S]
        sums, counts = _by_window(tr, windows, n_e)
        measured = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)    # [S, E]
        gt = np.stack([window_ground_truth(tr, *symmetric_window(int(s) * window, gt_half_width), n_e)
                       for s in windows])                                         # [S, E]
        ks = np.sort(o["origin"].unique())                                        # [K]
        cum_sums, cum_counts = np.cumsum(sums, axis=0), np.cumsum(counts, axis=0)   # [S, E]
        at = np.searchsorted(windows, ks)                                          # [K] row of each origin
        seen = np.where(cum_counts[at] > 0, cum_sums[at] / np.maximum(cum_counts[at], 1), np.nan)   # [K, E]
        mean, lo, hi, pick, regret, log_score = {}, {}, {}, {}, {}, {}
        tr_truth = None if truth is None else truth[(implant, muscle)]                # [J, E]
        regret_true: dict[str, np.ndarray] | None = None if tr_truth is None else {}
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
            if regret_true is not None:
                regret_true[model] = po["regret_true"].to_numpy(float)
            log_score[model] = om.groupby("origin")["log_score"].mean().reindex(ks).to_numpy(float)
        grid_mean = None if grid is None else _grid_means(grid, implant, muscle, ks, n_e, pick)
        out.append(viz.ChannelForecast(implant, muscle, pos_xy, windows, measured, gt, ks, mean, lo, hi, pick,
                                       regret, log_score, seen, gt_half_width, coverage, window,
                                       hits=tr[["j", "electrode", "y"]].reset_index(drop=True),
                                       targets=o[["model", "origin", "j", "electrode", "mean", "q_lo", "q_hi"]]
                                       .reset_index(drop=True), grid_mean=grid_mean, truth=tr_truth,
                                       regret_true=regret_true))
    return out


def illustration_file(implant: str, muscle: str) -> str:
    """File stem of one channel's illustration (``<implant>__<muscle with underscores>``)."""
    return f"{implant}__{muscle.replace(' ', '_')}"


def context_kept_per_window(
    trials: pd.DataFrame,
    xy: Mapping[str, np.ndarray],
    n_per_window: Sequence[int],
    n_draws: int,
    seed: int,
) -> pd.DataFrame:
    """Stimulations each context size keeps per window, per channel: the run's own Sobol masks, recomputed.

    The masks are :func:`~pfns4neurostim.experiments.drift_forecast.sobol_context_mask` with the run's seeds, so they are
    the contexts the cells were fitted on. A rat3 sweep window holds 64 distinct electrodes, so n electrodes keep n
    stimulations; a block window repeats electrodes (~41 distinct in 64), so n electrodes keep more than n.

    Args:
        trials: :func:`load_trials` rows (columns ``implant``, ``muscle``, ``window``, ``electrode``).
        xy: Grid positions per implant, shape [E, 2].
        n_per_window: The run's ``context_sampling.n_per_window``.
        n_draws: The run's ``context_sampling.n_draws``.
        seed: The run's base seed.

    Returns:
        One row per (implant, muscle, n_per_window) with ``kept_per_window``: kept stimulations per window, mean over
        the channel's non-empty windows and the draws. The whole array is the row with ``n_per_window`` = the array's
        electrode count (every stimulation kept).
    """
    rows = []
    for (implant, muscle), tr in trials.groupby(["implant", "muscle"], sort=False):
        w = tr["window"].to_numpy(int)                                                   # [N]
        present = np.bincount(w) > 0                                                     # [W]
        grid = scale_xy(xy[implant], xy[implant])                                        # [E, 2]
        rows.append(dict(implant=implant, muscle=muscle, n_per_window=int(grid.shape[0]),
                         kept_per_window=float(np.bincount(w)[present].mean())))
        for n in n_per_window:
            counts = [np.bincount(w[sobol_context_mask(tr, grid, int(n), seed_for(CONTEXT_SEED_NAME, implant, int(n), d,
                                                                                    base_seed=seed))],
                                  minlength=present.size)[present]
                      for d in range(int(n_draws))]                                     # n_draws x [W_present]
            rows.append(dict(implant=implant, muscle=muscle, n_per_window=int(n),
                             kept_per_window=float(np.mean(counts))))
    return pd.DataFrame(rows)


def _sensitivity_figures(
    channel_scores: pd.DataFrame,
    ranges: pd.DataFrame,
    kept: pd.DataFrame,
    nominal_coverage: float,
    fdir: str,
    formats: tuple[str, ...],
    name: str = SENSITIVITY_FIGURE,
    models: Sequence[str] | None = None,
) -> list[str]:
    """Context-size sensitivity figures: every channel pooled, then one per animal when the run has several.

    Args:
        channel_scores: ``channel_scores`` of a context-sampling run.
        ranges: Response range per channel (:func:`~pfns4neurostim.visualization.drift_forecast.response_ranges`).
        kept: :func:`context_kept_per_window` of the run.
        nominal_coverage: Nominal central PIT coverage.
        fdir: ``figures/`` of the run.
        formats: Figure formats.
        name: Basename of the pooled figure; the per-animal figures append ``_<animal>``.
        models: Models drawn; default :data:`style.DRIFT_MODEL_ORDER` filtered to those present.

    Returns:
        Written paths: ``<name>`` (pooled) and ``<name>_<animal>`` per animal.
    """
    written = style.save_figure(viz.plot_context_sensitivity(channel_scores, ranges, kept,
                                                             nominal_coverage=nominal_coverage, models=models),
                                fdir, name, formats=formats)
    animals = channel_scores["implant"].map(rat_of)
    if animals.nunique() > 1:
        for animal in dict.fromkeys(animals):
            fig = viz.plot_context_sensitivity(channel_scores[animals == animal], ranges, kept,
                                               nominal_coverage=nominal_coverage, models=models)
            written += style.save_figure(fig, fdir, f"{name}_{animal}", formats=formats)
    return written


def build_context_sensitivity(run_dir: str, out_dir: str, name: str, formats: Sequence[str] = ("svg",),
                              *, data_root: str | None = None, models: Sequence[str] | None = None) -> list[str]:
    """The context-size sensitivity figures of a context-sampling run, written under another name and folder.

    Same tables, same masks and same drawing as the run's own ``--replot`` (:func:`replot`); used by the archival
    figure *Drift forecast with fewer stimulations per window* (``configs/paper``).

    Args:
        run_dir: A drift-forecast run with a ``context_sampling`` block.
        out_dir: Destination directory.
        name: Basename of the pooled figure (per animal: ``<name>_<animal>``).
        formats: Figure formats.
        data_root: Overrides the run config's ``data_root``.
        models: Models drawn; default :data:`style.DRIFT_MODEL_ORDER` filtered to those present.

    Returns:
        Written paths.

    Raises:
        ValueError: If the run is not a context-sampling run.
    """
    cfg, t = load_run(run_dir)
    block = cfg.get("context_sampling")
    if block is None:
        raise ValueError(f"{run_dir}: not a context-sampling run (no context_sampling block).")
    implants = list(dict.fromkeys(t["obs"]["implant"]))
    trials, xy = load_trials(cfg, implants, data_root=data_root)
    kept = context_kept_per_window(trials, xy, block["n_per_window"], int(block["n_draws"]), int(cfg["seed"]))
    return _sensitivity_figures(t["channel_scores"], viz.response_ranges(trials), kept,
                                float(cfg["scores"]["pit_coverage"]), out_dir, tuple(formats), name=name,
                                models=models)


#: Table written under ``<run_dir>/tables/`` by :func:`cell_timings`: the cached timing of every forecast of the run
#: (scanning the cell cache is slow, so it is read once and the figure is rebuilt from the table).
TIMING_TABLE: str = "cell_timing"
_ORIGIN_KEYS: tuple[str, ...] = ("implant", "muscle", "model", "origin", "sampling", "n_per_window", "draw", "device")


def cell_timings(run_dir: str, cfg: Mapping[str, Any], origins: pd.DataFrame, *, cells_root: str | None = None,
                 refresh: bool = False) -> pd.DataFrame:
    """The recorded time of every forecast of a run, read from the cell cache (``fit_s``, ``predict_s``, ``host``).

    Each row of ``origins.csv`` is one cached cell; its payload holds the context size, the fit and predict time
    (``compute_cell``) and the host it ran on. A cell matches a row on implant, muscle, model, origin, context
    sampling (``n_per_window``, draw; the whole array has none) and device, among the cells of the run's data cohort,
    seed and window. The result is written to ``tables/cell_timing.csv`` and read from there afterwards.

    Args:
        run_dir: The drift-forecast run.
        cfg: Its resolved config.
        origins: Its ``origins`` table.
        cells_root: Overrides the run's ``cells_root``.
        refresh: Rescan the cache even if the table exists.

    Returns:
        One row per origin row: the keys of ``origins`` plus ``n_context``, ``fit_s``, ``predict_s``, ``node``,
        ``cuda_device``, ``cpu``.

    Raises:
        FileNotFoundError: If the cache folder is missing.
        RuntimeError: If an origin row has no cell, or several.
    """
    path = os.path.join(run_dir, "tables", f"{TIMING_TABLE}.csv")
    if os.path.isfile(path) and not refresh:
        return pd.read_csv(path)
    folder = os.path.join(cells_root or str(cfg["cells_root"]), str(cfg["dataset"]), str(cfg["experiment"]))
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"cell cache {folder} not found (run from the checkout that holds output/cells).")
    cohort = cfg.get("resolved", {}).get("data_cohort") or data_cohort(cfg["dataset"], cfg.get("synthetic"))
    implants, models = set(origins["implant"]), set(origins["model"])
    rows = []
    for f in glob.glob(os.path.join(folder, "*.json")):
        with open(f, "r", encoding="utf-8") as handle:
            cell = json.load(handle)
        ident, pay = cell["identity"], cell["payload"]
        if (str(ident.get("data_cohort")) != str(cohort) or str(ident.get("seed")) != str(cfg["seed"])
                or str(ident.get("window")) != str(cfg["window"]) or ident.get("implant") not in implants
                or ident.get("model") not in models):
            continue
        cs, host = pay.get("context_sampling"), pay.get("host") or {}
        rows.append({
            "implant": pay["implant"], "muscle": pay["muscle"], "model": pay["model"], "origin": int(pay["origin"]),
            "sampling": "full" if cs is None else "sobol",
            "n_per_window": np.nan if cs is None else int(cs["n_per_window"]),
            "draw": 0 if cs is None else int(cs["draw"]), "device": ident["device"],
            "n_context": int(pay["n_context"]), "fit_s": float(pay["fit_s"]), "predict_s": float(pay["predict_s"]),
            "node": host.get("node"), "cuda_device": host.get("cuda_device"), "cpu": host.get("cpu"),
        })
    cells = pd.DataFrame(rows)
    keys = origins[list(_ORIGIN_KEYS)].copy()
    keys["n_per_window"] = keys["n_per_window"].where(keys["sampling"] != "full")       # whole array: no sampling key
    keys["draw"] = keys["draw"].where(keys["sampling"] != "full", 0)
    merged = keys.merge(cells, on=list(_ORIGIN_KEYS), how="left", indicator=True)
    missing = int((merged["_merge"] != "both").sum())
    if missing or len(merged) != len(keys):
        raise RuntimeError(f"{run_dir}: {missing} origin rows without a cached cell, {len(merged) - len(keys)} "
                           "matched by several cells.")
    out = merged.drop(columns="_merge")
    out.to_csv(path, index=False)
    return out


def build_context_latency(run_dir: str, out_dir: str, name: str, formats: Sequence[str] = ("svg",), *,
                          data_root: str | None = None, cells_root: str | None = None,
                          bin_points: int, models: Sequence[str] | None = None) -> list[str]:
    """*Forecast accuracy and latency against context size* (draft): the CRPS column beside the cached latency.

    Args:
        run_dir: A drift-forecast run with a ``context_sampling`` block.
        out_dir: Destination directory.
        name: Basename of the figure.
        formats: Figure formats.
        data_root: Overrides the run config's ``data_root``.
        cells_root: Overrides the run config's ``cells_root`` (only read when ``tables/cell_timing.csv`` is missing).
        bin_points: Context-size bin width of the latency panel, in stimulations.
        models: Models drawn; default :data:`style.DRIFT_MODEL_ORDER` filtered to those present.

    Returns:
        Written paths.

    Raises:
        ValueError: If the run is not a context-sampling run.
    """
    cfg, t = load_run(run_dir)
    block = cfg.get("context_sampling")
    if block is None:
        raise ValueError(f"{run_dir}: not a context-sampling run (no context_sampling block).")
    implants = list(dict.fromkeys(t["obs"]["implant"]))
    trials, xy = load_trials(cfg, implants, data_root=data_root)
    kept = context_kept_per_window(trials, xy, block["n_per_window"], int(block["n_draws"]), int(cfg["seed"]))
    timing = cell_timings(run_dir, cfg, t["origins"], cells_root=cells_root)
    caps = {int(v["max_context"]) for k, v in cfg["models"].items() if k.startswith("gp_") and "max_context" in v}
    if len(caps) > 1:
        raise ValueError(f"{run_dir}: the GPs have different max_context {sorted(caps)}; one reference line expected.")
    fig = viz.plot_context_latency(t["channel_scores"], viz.response_ranges(trials), kept, timing,
                                   nominal_coverage=float(cfg["scores"]["pit_coverage"]), bin_points=bin_points,
                                   gp_context_cap=caps.pop() if caps else None, models=models)
    return style.save_figure(fig, out_dir, name, formats=tuple(formats))


def replot(
    run_dir: str,
    formats: Sequence[str] = ("svg",),
    *,
    data_root: str | None = None,
    sessions: Mapping[str, DriftSession] | None = None,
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
    dataset = cfg["dataset"]
    if dataset == "synthetic" and sessions is None:                    # rebuilt once: the truth maps need them too
        check_data_cohort(cfg)
        sessions = load_sessions(cfg, implants)
    trials, xy = load_trials(cfg, implants, data_root=data_root, sessions=sessions)
    ranges = viz.response_ranges(trials)
    if cfg.get("context_sampling") is not None:                       # context-size sensitivity: its own figures only
        block = cfg["context_sampling"]
        kept = context_kept_per_window(trials, xy, block["n_per_window"], int(block["n_draws"]), int(cfg["seed"]))
        return _sensitivity_figures(t["channel_scores"], ranges, kept, float(cfg["scores"]["pit_coverage"]),
                                    os.path.join(run_dir, "figures"), tuple(formats))
    half, window = int(cfg["gt_window_stimulations"]), int(cfg["window"])
    check_consistency(trials, t["obs"], t["origins"], {i: x.shape[0] for i, x in xy.items()}, half, window,
                      rtol=check_rtol)
    fdir, idir = os.path.join(run_dir, "figures"), os.path.join(run_dir, "figures", ILLUSTRATION_DIR)
    fmts = tuple(formats)
    nominal = float(cfg["scores"]["pit_coverage"])
    written: list[str] = []

    # Synthetic runs report the no-drift scenario apart from the drift scenarios (user, 2026-12-08).
    null, drift = synthetic_null_split(cfg, implants) if dataset == "synthetic" else ([], implants)
    score_groups = rank_layout = None
    if null:
        score_groups = [(style.DRIFT_SYNTHETIC_DRIFT_GROUP, drift), (style.DRIFT_SYNTHETIC_NULL_GROUP, null)]
        rank_layout = [[(_synthetic_name(i), [i]) for i in drift],
                       [(style.DRIFT_SYNTHETIC_NULL_GROUP, null), (style.DRIFT_SYNTHETIC_DRIFT_GROUP, drift)]]
    figures = {"forecast_scores": lambda: viz.plot_forecast_scores(t["channel_scores"], nominal_coverage=nominal,
                                                                   groups=score_groups),
               "forecast_ranks": lambda: plot_forecast_ranks(t["channel_scores"], nominal_coverage=nominal,
                                                             layout=rank_layout),
               "pit_histograms": lambda: viz.plot_pit_histograms(t["pit_hist"])}
    for name, make in figures.items():
        written += style.save_figure(make(), fdir, name, formats=fmts)
    # The two per-origin figures, once per x axis (user, 2026-12-01): time_sweep/ on the stimulation index (each
    # forecast at its first target stimulation T + 1), stimulation_sweep/ on the window count; same values.
    # Synthetic runs pool only the drift scenarios in the last regret panel, and add the regret against the exact
    # truth at T + 1 (cumulative_regret_true; user, 2026-12-08), drawn as two pooled panels: every drift scenario, then
    # the no-drift scenario.
    pooled = (style.DRIFT_SYNTHETIC_DRIFT_GROUP, drift) if null else None
    for x_axis, sub in style.DRIFT_ILLUSTRATION_X_AXES.items():
        per_origin = {"crps_over_session": lambda: viz.plot_crps_over_session(t["origins"], ranges, window=window,
                                                                              x_axis=x_axis),
                      "cumulative_regret": lambda: viz.plot_cumulative_regret(t["origins"], window=window, x_axis=x_axis,
                                                                              pooled=pooled)}
        if dataset == "synthetic":
            per_origin["cumulative_regret_true"] = lambda: viz.plot_cumulative_regret(
                t["origins"], window=window, x_axis=x_axis, regret_col="regret_true", groups=score_groups)
        for name, make in per_origin.items():
            written += style.save_figure(make(), os.path.join(fdir, sub), name, formats=fmts)

    # One illustration per channel, for both datasets (synthetic: one channel per scenario x draw, 2026-12-08).
    truth = None if dataset != "synthetic" else {(i, m): arr for i, s in sessions.items() for m, arr in s.truth.items()}
    for cf in build_channel_forecasts(trials, xy, t, half, nominal, window, truth=truth):
        for x_axis, sub in style.DRIFT_ILLUSTRATION_X_AXES.items():
            fig = viz.plot_channel_illustration(cf, models=illustration_models, map_origins=map_origins, x_axis=x_axis)
            written += style.save_figure(fig, os.path.join(idir, sub), illustration_file(cf.implant, cf.muscle),
                                         formats=fmts)
    if dataset == "synthetic":
        return written + _replot_synthetic(cfg, t, sessions, run_dir, fmts)

    named = next((c for c in cfg["contrasts"] if c["role"] == "named"), None)
    a, b = (named["a"], named["b"]) if named else style.DRIFT_NAMED_CONTRAST
    gp_models = [m for m in dict.fromkeys(t["channel_scores"]["model"]) if style.model_style(m).family == "gp"]
    cand = candidates_table(trials, t["channel_scores"], t["origins"], a=a, b=b, gp_models=gp_models,
                            n_top=candidate_n_top, quarter_fraction=candidate_block_fraction,
                            held_implants=HELD_IMPLANTS if held_implants is None else held_implants)
    for sub in style.DRIFT_ILLUSTRATION_X_AXES.values():
        cand[f"file_{sub}"] = [f"{ILLUSTRATION_DIR}/{sub}/{illustration_file(i, m)}.{fmts[0]}"
                               for i, m in zip(cand["implant"], cand["muscle"])]
    os.makedirs(idir, exist_ok=True)
    path = os.path.join(idir, CANDIDATES_FILE)
    cand.to_csv(path, index=False)
    written.append(path)
    return written


def synthetic_null_split(cfg: Mapping[str, Any], implants: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split a synthetic run's implants into the no-drift scenario(s) and the drift scenarios.

    A scenario is no-drift when its config ``type`` is ``'null'`` (``synthetic.scenarios.<name>.type``).

    Args:
        cfg: The run's resolved config (``dataset: synthetic``).
        implants: Implant ids ``synth_<scenario>_<protocol>``, in run order.

    Returns:
        ``(null implants, drift implants)``, each in run order.

    Raises:
        KeyError: If an implant's scenario is not in the config's scenarios.
    """
    scenarios = cfg["synthetic"]["scenarios"]
    is_null = {i: scenarios[split_implant(i)[0]]["type"] == "null" for i in implants}
    return [i for i in implants if is_null[i]], [i for i in implants if not is_null[i]]


def _synthetic_name(implant: str) -> str:
    """Display name of a synthetic implant: scenario and protocol (:data:`style.DRIFT_SYNTHETIC_PANEL_TITLE`)."""
    scenario, protocol = split_implant(implant)
    return style.DRIFT_SYNTHETIC_PANEL_TITLE.format(
        scenario=style.DRIFT_SYNTHETIC_SCENARIO_LABELS.get(scenario, scenario.replace("_", " ")),
        protocol=style.DRIFT_SYNTHETIC_PROTOCOL_LABELS.get(protocol, protocol))


def _replot_synthetic(
    cfg: Mapping[str, Any],
    tables: Mapping[str, pd.DataFrame],
    sessions: Mapping[str, DriftSession],
    run_dir: str,
    formats: tuple[str, ...],
) -> list[str]:
    """The synthetic run's own outputs: the three-ground-truth audit tables and the three synthetic figures.

    The per-channel illustrations are drawn by :func:`replot` for both datasets; the candidates table is spinal only
    (it ranks recorded channels against the held-out implants).

    Args:
        cfg: The run's resolved config.
        tables: The run's tables.
        sessions: The rebuilt synthetic sessions (the truth maps are drawn from them).
        run_dir: Run directory; ``audit_*.csv`` go to ``tables/`` and the figures to ``figures/``.
        formats: Figure formats.

    Returns:
        Written paths (audit tables, then figures).
    """
    boot = cfg["bootstrap"]
    audit = audit_tables(tables["origins"], tables["obs"], n_boot=int(boot["n_boot"]), ci_level=float(boot["ci_level"]),
                         seed=int(cfg["seed"]))
    written = []
    for name, df in audit.items():
        path = os.path.join(run_dir, "tables", f"{name}.csv")
        df.to_csv(path, index=False)
        written.append(path)
    fdir = os.path.join(run_dir, "figures")
    figures = {"truth_maps": lambda: plot_truth_maps(sessions),
               "regret_by_ground_truth": lambda: plot_regret_by_ground_truth(audit["audit_regret"]),
               "mean_error_by_steps_ahead": lambda: plot_mean_error_by_steps_ahead(audit["audit_error_by_steps"])}
    for name, make in figures.items():
        written += style.save_figure(make(), fdir, name, formats=formats)
    return written


_TRACKING_KEYS: frozenset[str] = frozenset({
    "diagnostics_run", "forecast_run", "sweep_mean_implants", "example", "example_models", "example_n_top", "score_models",
    "provisional_implants", "data_root", "out_dir", "name", "formats", "panel_letters"})


def build_drift_tracking(config_path: str, *, out_dir: str | None = None,
                         sessions: Mapping[str, DriftSession] | None = None) -> list[str]:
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
    half, nominal = int(run_cfg["gt_window_stimulations"]), float(run_cfg["scores"]["pit_coverage"])
    one = {name: (df[(df["implant"] == implant) & (df["muscle"] == muscle)] if "muscle" in df else df)
           for name, df in t.items()}
    example = next(cf for cf in build_channel_forecasts(trials, xy, one, half, nominal, int(run_cfg["window"]))
                   if cf.muscle == muscle)
    fig = plot_drift_tracking(per_sweep, example, t["channel_scores"], nominal_coverage=nominal,
                              sweep_mean_implants=cfg["sweep_mean_implants"], example_models=list(cfg["example_models"]),
                              example_n_top=int(cfg["example_n_top"]), score_models=list(cfg["score_models"]),
                              provisional_implants=list(cfg["provisional_implants"]),
                              panel_letters=bool(cfg["panel_letters"]))
    return style.save_figure(fig, out_dir or str(cfg["out_dir"]), str(cfg["name"]), formats=tuple(cfg["formats"]))
