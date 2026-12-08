"""Drift diagnostics of the rat3 spinal sessions: descriptive tables and figures (Hyp E, task-plan Step 2).

::

    python -m pfns4neurostim drift_diagnostics --config configs/experiment/drift_diagnostics_spinal.yaml
    python -m pfns4neurostim drift_diagnostics --config configs/experiment/drift_diagnostics_spinal.yaml --replot

Writes ``<output_root>/spinal/<tag>/``: ``config.yaml`` (resolved, with the loader cohort), ``tables/`` (the ordered
trial table and the ``per_sweep``, ``map_similarity`` and ``similarity_by_lag`` tables) and
``figures/stimulation_sweep/`` (views aggregated per sweep or 64-stimulation block) and ``figures/time_sweep/`` (the
same views on the stimulation index: running gain and temporal variogram, recording track, hit raster; user,
2026-12-01): in each, the summary views once per animal, named ``<view>_<animal>`` (e.g. ``response_drift_rat3.svg``),
and in ``per_channel_drift/`` one figure per EMG channel (``<implant>__<muscle>.svg``; user, 2026-11-27). ``--replot``
rebuilds the figures from ``tables/`` alone. Nothing here is a test: there is no criterion, null or
decision (log 2026-11-25, "pure diagnosis").
"""
from __future__ import annotations

import argparse
import copy
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import pandas as pd
import yaml

from ..analysis import drift_diagnostics as dd
from ..config import apply_overrides
from ..data.loaders import spinal_ordered
from ..seeding import set_seed
from ..visualization import drift as viz
from ..visualization import style

__all__ = ["CHANNEL_DIR", "DriftDiagnosticsConfig", "channel_file", "load_drift_diagnostics_config", "main", "run", "VIEW_DIR",
           "TIME_VIEW_DIR", "replot", "run_synthetic", "replot_synthetic", "MAGNITUDE_FILE", "MAGNITUDE_FIGURE"]

#: Keys per ``dataset`` (2026-12-08: the synthetic run measures A2's drift magnitude only).
_KEYS_BY_DATASET: dict[str, dict[str, set[str]]] = {
    "spinal": {
        "": {"experiment", "dataset", "implants", "block_implants", "response", "data_root", "output_root", "tag",
             "seed", "analysis", "figures"},
        "analysis": {"n_extreme", "min_common", "track_width", "track_min_hits", "variogram_edges", "magnitude"},
        "analysis.magnitude": {"block_stimulations", "horizon_stimulations"},
        "figures": {"formats", "sweep_means_rows", "variogram_min_electrodes"},
    },
    "synthetic": {
        "": {"experiment", "dataset", "forecast_config", "invivo_run", "output_root", "tag", "seed", "analysis",
             "figures"},
        "analysis": {"min_common", "magnitude"},
        "analysis.magnitude": {"block_stimulations", "horizon_stimulations"},
        "figures": {"formats"},
    },
}
#: The A2 table (both datasets) and its figure (synthetic runs, against the recorded run's table).
MAGNITUDE_FILE: str = "drift_magnitude.csv"
MAGNITUDE_FIGURE: str = "drift_magnitude"
#: Tables of a run and their file names (the two per-stimulation tables are compressed).
_TABLES: dict[str, str] = {"per_sweep": "per_sweep.csv", "map_similarity": "map_similarity.csv",
                           "similarity_by_lag": "similarity_by_lag.csv", "per_trial": "per_trial.csv.gz",
                           "time_track": "time_track.csv.gz", "variogram": "variogram.csv"}
#: Sub-folders of ``figures/`` (user, 2026-12-01; the forecast illustrations' names): the views aggregated per sweep /
#: 64-stimulation block, and the views on the stimulation index.
VIEW_DIR: str = style.DRIFT_ILLUSTRATION_X_AXES["window"]
TIME_VIEW_DIR: str = style.DRIFT_ILLUSTRATION_X_AXES["stimulation"]
#: Sub-folder of ``figures/<VIEW_DIR>/`` and ``figures/<TIME_VIEW_DIR>/`` holding one figure per EMG channel.
CHANNEL_DIR: str = "per_channel_drift"


@dataclass(frozen=True)
class DriftDiagnosticsConfig:
    """Resolved drift-diagnostics config (every value from the YAML or ``--set``)."""

    raw: dict[str, Any]

    @property
    def dataset(self) -> str:
        return str(self.raw["dataset"])

    @property
    def run_dir(self) -> str:
        return os.path.join(str(self.raw["output_root"]), self.dataset, str(self.raw["tag"]))

    @property
    def formats(self) -> tuple[str, ...]:
        return tuple(self.raw["figures"]["formats"])

    @property
    def track_width(self) -> int:
        return int(self.raw["analysis"]["track_width"])

    @property
    def variogram_min_electrodes(self) -> int:
        return int(self.raw["figures"]["variogram_min_electrodes"])

    @property
    def sweep_means_rows(self) -> dict[str, list[list[str]]]:
        """Sweep-mean heatmap row layout per animal (an animal not listed gets one row)."""
        rows = self.raw["figures"]["sweep_means_rows"] or {}
        return {str(rat): [list(r) for r in layout] for rat, layout in rows.items()}


def _check_keys(raw: dict[str, Any], path: str) -> None:
    dataset = raw.get("dataset")
    if dataset not in _KEYS_BY_DATASET:
        raise ValueError(f"{path}: dataset must be one of {sorted(_KEYS_BY_DATASET)}, got {dataset!r}.")
    for scope, allowed in _KEYS_BY_DATASET[dataset].items():
        node: Any = raw
        for part in [p for p in scope.split(".") if p]:
            node = node.get(part, {}) if isinstance(node, dict) else {}
        if not isinstance(node, dict):
            raise ValueError(f"{path}: {scope!r} must be a mapping.")
        unknown, missing = set(node) - allowed, allowed - set(node)
        if unknown:
            raise ValueError(f"{path}: unknown key(s) {sorted(unknown)} under {scope or 'top level'!r}.")
        if missing:
            raise ValueError(f"{path}: missing key(s) {sorted(missing)} under {scope or 'top level'!r}.")


def load_drift_diagnostics_config(path: str, overrides: Sequence[str] | None = None) -> DriftDiagnosticsConfig:
    """Load, override and validate a drift-diagnostics config.

    Args:
        path: YAML path.
        overrides: Dotted ``key=value`` overrides (never invent keys).

    Returns:
        The resolved config.

    Raises:
        ValueError: On a missing / unknown key, a wrong ``experiment`` value or an unknown ``response``.
    """
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if overrides:
        raw = apply_overrides(raw, list(overrides))
    _check_keys(raw, path)
    if raw["experiment"] != "drift_diagnostics":
        raise ValueError(f"{path}: experiment must be 'drift_diagnostics', got {raw['experiment']!r}.")
    if raw["dataset"] == "synthetic":
        return DriftDiagnosticsConfig(copy.deepcopy(raw))
    if raw["response"] not in ("evoked", "filtered"):
        raise ValueError(f"{path}: response must be 'evoked' or 'filtered', got {raw['response']!r}.")
    if not raw["implants"]:
        raise ValueError(f"{path}: implants is empty.")
    stray = set(raw["block_implants"] or []) - set(raw["implants"])
    if stray:
        raise ValueError(f"{path}: block_implants {sorted(stray)} are not in implants.")
    rows = raw["figures"]["sweep_means_rows"]
    if rows is not None and not isinstance(rows, dict):
        raise ValueError(f"{path}: figures.sweep_means_rows must map an animal (e.g. rat3) to its rows, or be null.")
    return DriftDiagnosticsConfig(copy.deepcopy(raw))


def load_trials(cfg: DriftDiagnosticsConfig) -> pd.DataFrame:
    """Load every configured implant in delivery order into one trial table.

    Args:
        cfg: Resolved config.

    Returns:
        The concatenated trial table, with ``implant``, ``window_ms`` (pre-onset window length) and ``time_axis``
        (``sweeps`` or ``blocks``, :data:`~pfns4neurostim.data.loaders.spinal_ordered.TimeAxis`) columns added.
    """
    parts = []
    blocks = set(cfg.raw["block_implants"] or [])
    for implant in cfg.raw["implants"]:
        axis = "blocks" if implant in blocks else "sweeps"
        s = spinal_ordered.load_ordered_session(implant, data_root=str(cfg.raw["data_root"]),
                                                response=cfg.raw["response"], time_axis=axis)
        parts.append(s.trials.assign(implant=implant, window_ms=s.onset / s.fs * 1e3, time_axis=axis))
    return pd.concat(parts, ignore_index=True)


def run(cfg: DriftDiagnosticsConfig) -> str:
    """Load the sessions, compute the tables, write tables and figures.

    Args:
        cfg: Resolved config.

    Returns:
        The run directory.
    """
    set_seed(int(cfg.raw["seed"]))
    if cfg.dataset == "synthetic":
        return run_synthetic(cfg)
    trials = load_trials(cfg)
    a = cfg.raw["analysis"]
    sim = dd.map_similarity_table(trials, int(a["min_common"]))
    per_trial = dd.per_trial_table(trials, int(a["n_extreme"]))
    tables = {
        "per_sweep": dd.per_sweep_table(trials, int(a["n_extreme"])),
        "map_similarity": sim,
        "similarity_by_lag": dd.similarity_by_lag(sim),
        "per_trial": per_trial,
        "time_track": dd.time_track_table(per_trial, int(a["track_width"]), int(a["track_min_hits"])),
        "variogram": dd.variogram_table(trials, [float(e) for e in a["variogram_edges"]]),
    }
    tdir = os.path.join(cfg.run_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    trials.to_csv(os.path.join(tdir, "trials.csv.gz"), index=False)
    for name, df in tables.items():
        df.to_csv(os.path.join(tdir, _TABLES[name]), index=False)
    _magnitude(trials, a, ("y",)).to_csv(os.path.join(tdir, MAGNITUDE_FILE), index=False)
    resolved = copy.deepcopy(cfg.raw)
    resolved["resolved"] = {"data_cohort": spinal_ordered.COHORT}
    with open(os.path.join(cfg.run_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False, allow_unicode=True)
    replot(cfg.run_dir, cfg.formats, cfg.track_width, cfg.variogram_min_electrodes, cfg.sweep_means_rows)
    return cfg.run_dir


def _magnitude(trials: pd.DataFrame, analysis: Mapping[str, Any], values: Sequence[str]) -> pd.DataFrame:
    """The A2 table of ``trials`` for each response column in ``values`` (stacked)."""
    m = analysis["magnitude"]
    return pd.concat([dd.drift_magnitude_table(trials, int(m["block_stimulations"]), int(m["horizon_stimulations"]),
                                               int(analysis["min_common"]), value_col=v) for v in values],
                     ignore_index=True)


def run_synthetic(cfg: DriftDiagnosticsConfig) -> str:
    """A2 on the synthetic sessions: the drift-magnitude table on the delivered responses and on the truth.

    The sessions are rebuilt from ``forecast_config`` (the synthetic forecast run's own config, so A2 measures the
    sessions that run scored; generation is deterministic), and the cohort is recorded.

    Args:
        cfg: Resolved config (``dataset: synthetic``).

    Returns:
        The run directory.
    """
    from .drift_forecast import data_cohort, load_drift_forecast_config, load_sessions  # noqa: PLC0415 - heavy

    fcfg = load_drift_forecast_config(str(cfg.raw["forecast_config"]))
    sessions = load_sessions(fcfg.raw)
    trials = pd.concat([s.trials.assign(implant=i) for i, s in sessions.items()], ignore_index=True)
    tdir = os.path.join(cfg.run_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    _magnitude(trials, cfg.raw["analysis"], ("y", "mu")).to_csv(os.path.join(tdir, MAGNITUDE_FILE), index=False)
    resolved = copy.deepcopy(cfg.raw)
    resolved["resolved"] = {"data_cohort": data_cohort("synthetic", fcfg.raw["synthetic"])}
    with open(os.path.join(cfg.run_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False, allow_unicode=True)
    replot_synthetic(cfg)
    return cfg.run_dir


def replot_synthetic(cfg: DriftDiagnosticsConfig) -> list[str]:
    """The A2 figure of a synthetic run, against the recorded run's table (``invivo_run``).

    Args:
        cfg: Resolved config (``dataset: synthetic``).

    Returns:
        Written figure paths.

    Raises:
        FileNotFoundError: If either run lacks its ``drift_magnitude.csv`` (rerun the recorded run without --replot).
    """
    from ..visualization.drift_synthetic import plot_drift_magnitude  # noqa: PLC0415 - heavy

    paths = [os.path.join(cfg.run_dir, "tables", MAGNITUDE_FILE),
             os.path.join(str(cfg.raw["invivo_run"]), "tables", MAGNITUDE_FILE)]
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} is missing: run that drift_diagnostics config without --replot first.")
    synthetic, invivo = (pd.read_csv(p, keep_default_na=False, na_values=[""]) for p in paths)
    m = cfg.raw["analysis"]["magnitude"]
    fig = plot_drift_magnitude(invivo, synthetic, block_stimulations=int(m["block_stimulations"]),
                               horizon_stimulations=int(m["horizon_stimulations"]))
    return style.save_figure(fig, os.path.join(cfg.run_dir, "figures"), MAGNITUDE_FIGURE, formats=cfg.formats)


def channel_file(implant: str, muscle: str) -> str:
    """File stem of one channel's figure (``<implant>__<muscle with underscores>``)."""
    return f"{implant}__{muscle.replace(' ', '_')}"


def replot(
    run_dir: str,
    formats: Sequence[str],
    track_width: int,
    variogram_min_electrodes: int,
    sweep_means_rows: Mapping[str, Sequence[Sequence[str]]] | None = None,
) -> list[str]:
    """Rebuild every figure from a run's ``tables/``: per-sweep views in ``figures/<VIEW_DIR>/``, stimulation-index
    views in ``figures/<TIME_VIEW_DIR>/``.

    Args:
        run_dir: Run directory.
        formats: Figure formats (SVG only unless the user asks for another).
        track_width: The run's ``analysis.track_width`` (stimulation-index titles).
        variogram_min_electrodes: Fewest electrodes behind a drawn variogram bin (``figures.variogram_min_electrodes``).
        sweep_means_rows: Row layout of the sweep-mean heatmap and of the hit raster per animal (implants per row); an
            animal not listed gets one row.

    Returns:
        Written figure paths.

    Raises:
        FileNotFoundError: If the run has no tables (run without ``--replot`` first).
    """
    tdir = os.path.join(run_dir, "tables")
    if not os.path.isdir(tdir):
        raise FileNotFoundError(f"--replot: no tables under {tdir}. Run without --replot first.")
    t = {name: pd.read_csv(os.path.join(tdir, f)) for name, f in _TABLES.items()}
    layouts = dict(sweep_means_rows or {})
    written: list[str] = []
    fdir = os.path.join(run_dir, "figures", VIEW_DIR)
    tfdir = os.path.join(run_dir, "figures", TIME_VIEW_DIR)
    fmts = tuple(formats)
    per_rat = t["per_sweep"]["implant"].map(viz.rat_of)
    for rat in dict.fromkeys(per_rat):
        implants = set(t["per_sweep"].loc[per_rat == rat, "implant"])
        sub = {name: df[df["implant"].isin(implants)] for name, df in t.items()}
        figs = {
            "response_drift": lambda: viz.plot_response_drift(sub["per_sweep"], sub["map_similarity"],
                                                              sub["similarity_by_lag"]),
            "recording_track": lambda: viz.plot_recording_track(sub["per_sweep"]),
            "sweep_means": lambda: viz.plot_sweep_means(sub["per_sweep"], layouts.get(rat)),
        }
        time_figs = {
            "response_drift": lambda: viz.plot_response_drift_time(sub["time_track"], sub["variogram"], track_width,
                                                           variogram_min_electrodes),
            "recording_track": lambda: viz.plot_recording_track_time(sub["time_track"], track_width),
            "hit_raster": lambda: viz.plot_hit_raster(sub["per_trial"], layouts.get(rat)),
        }
        for name, make in figs.items():
            written.extend(style.save_figure(make(), fdir, f"{name}_{rat}", formats=fmts))
        for name, make in time_figs.items():
            written.extend(style.save_figure(make(), tfdir, f"{name}_{rat}", formats=fmts))
    cdir = os.path.join(fdir, CHANNEL_DIR)
    for implant, muscle in t["per_sweep"][["implant", "muscle"]].drop_duplicates().itertuples(index=False):
        fig = viz.plot_channel_drift(t["per_sweep"], t["map_similarity"], implant, muscle)
        written.extend(style.save_figure(fig, cdir, channel_file(implant, muscle), formats=fmts))
        fig = viz.plot_channel_drift_time(t["per_trial"], t["time_track"], t["variogram"], implant, muscle, track_width,
                                          variogram_min_electrodes)
        written.extend(style.save_figure(fig, os.path.join(tfdir, CHANNEL_DIR), channel_file(implant, muscle),
                                         formats=fmts))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m pfns4neurostim drift_diagnostics``).

    Args:
        argv: Arguments.

    Returns:
        Exit code.
    """
    p = argparse.ArgumentParser(prog="pfns4neurostim drift_diagnostics", description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides")
    p.add_argument("--replot", action="store_true", help="rebuild figures from the run's tables only")
    args = p.parse_args(list(argv) if argv is not None else None)
    cfg = load_drift_diagnostics_config(args.config, args.set)
    if args.replot and cfg.dataset == "synthetic":
        for path in replot_synthetic(cfg):
            print(path)
        return 0
    if args.replot:
        for path in replot(cfg.run_dir, cfg.formats, cfg.track_width, cfg.variogram_min_electrodes,
                           cfg.sweep_means_rows):
            print(path)
        return 0
    print(run(cfg))
    return 0
