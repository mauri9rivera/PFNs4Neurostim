"""Tracking of fast and slow changes on the same patient (Hyp E, task-plan Step 18; exploratory, 2026-12-25).

::

    python -m pfns4neurostim drift_tracking_speed --config configs/experiment/drift_tracking_speed.yaml
    python -m pfns4neurostim drift_tracking_speed --config configs/experiment/drift_tracking_speed.yaml --dry-run
    python -m pfns4neurostim drift_tracking_speed --config configs/experiment/drift_tracking_speed.yaml --replot

The series are those of ``data/synthetic_drift_tracking.py``; cells, scores and tables are those of
``drift_forecast_sessions`` (same model rows, same cache), with rolling origins through the target session. The cohort
stamp holds the whole generating specification, so these cells never collide with Stage 1's. Writes
``<output_root>/<tag>/{config.yaml, tables/{obs,origins,grid,tracking,delays}.csv*}`` and the figures.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from ..data.synthetic_drift_tracking import TARGET_SESSION, SpeedSeries, build_speed_series
from ..evaluation.cache import CellStore, cell_key, load_cell
from ..seeding import set_seed
from .drift_forecast_sessions import (
    _CELL_DATASET,
    _CELL_EXPERIMENT,
    GZ_TABLES,
    SessionCellSpec,
    SessionChannel,
    SessionsConfig,
    _cached_elsewhere,
    _default_model_hooks,
    assemble_session_tables,
    compute_session_cell,
    enumerate_session_cells,
    load_sessions_config,
)

__all__ = ["load_tracking_config", "tracking_channels", "tracking_table", "delay_table", "run", "main"]

COHORT: str = "synthetic-drift-tracking-2026-12-25"
EXPERIMENT: str = "drift_tracking_speed"
_KEYS: frozenset[str] = frozenset({"experiment", "base_config", "output_root", "tag", "run_models", "tracking"})
_TRACKING_KEYS: frozenset[str] = frozenset({"operations", "durations", "onset", "origins", "n_patients", "max_draws"})
#: Past sessions in every context (the unchanged first session).
_HISTORY: int = 1
#: Share of the change whose first crossing defines the delay.
HALF_CHANGE: float = 0.5


def load_tracking_config(path: str, overrides: Sequence[str] | None = None) -> tuple[SessionsConfig, dict[str, Any]]:
    """Load the tracking config and the session config it is based on.

    Args:
        path: YAML path.
        overrides: Dotted ``key=value`` overrides applied to the **base** config (``device``, ``cells_root``, ...).

    Returns:
        ``(session config with this run's rows, tag and history, tracking block)``.

    Raises:
        ValueError: On an unknown / missing key or an origin that does not fit the session.
    """
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if set(raw) != _KEYS or raw["experiment"] != EXPERIMENT:
        raise ValueError(f"{path}: expected exactly the keys {sorted(_KEYS)} and experiment {EXPERIMENT!r}")
    tracking = raw["tracking"]
    if set(tracking) != _TRACKING_KEYS or set(tracking["origins"]) != {"first", "last", "step"}:
        raise ValueError(f"{path}: tracking needs exactly {sorted(_TRACKING_KEYS)}, origins first / last / step")
    base = load_sessions_config(raw["base_config"], [
        f"output_root={raw['output_root']}", f"tag={raw['tag']}", f"histories=[{_HISTORY}]",
        f"run_models=[{','.join(raw['run_models'])}]", *(overrides or [])])
    origins = _origins(tracking)
    if origins[0] < 0 or origins[-1] + base.horizon > int(base.block["session_length"]):
        raise ValueError(f"{path}: origins {origins} + horizon {base.horizon} do not fit the session")
    return base, copy.deepcopy(tracking)


def _origins(tracking: Mapping[str, Any]) -> list[int]:
    """The rolling origins of the target session."""
    o = tracking["origins"]
    return list(range(int(o["first"]), int(o["last"]) + 1, int(o["step"])))


def implant_of(operation: str, speed: str) -> str:
    """Implant id of one operation x speed arm."""
    return f"mtrack_{operation}_{speed}_shuffle"


def tracking_channels(series: Sequence[SpeedSeries], origins: Sequence[int]) -> list[SessionChannel]:
    """One :class:`SessionChannel` per series and origin.

    Args:
        series: The matched series.
        origins: Origins in the target session.

    Returns:
        The channels, in (series, origin) order.
    """
    out: list[SessionChannel] = []
    for s in series:
        side = int(round(np.sqrt(s.truth.shape[2])))
        grid = np.stack(np.divmod(np.arange(side * side), side), axis=1).astype(float) / (side - 1)     # [E, 2]
        X = s.trials[["p0", "p1"]].to_numpy(float) / (side - 1)                                         # [N, 2]
        drifted = np.stack([np.zeros_like(s.changed), s.changed])                                       # [2, E]
        for j0 in origins:
            out.append(SessionChannel(implant_of(s.operation, s.speed), f"{s.operation}_{s.speed}", s.muscle, s.trials,
                                      X, grid, s.truth, drifted, s.changed, s.noise, TARGET_SESSION, int(j0), False,
                                      s.onset, s.duration))
    return out


def tracking_table(grid: pd.DataFrame, series: Sequence[SpeedSeries]) -> pd.DataFrame:
    """Share of the change followed and map errors, one row per (operation, speed, patient, origin, model).

    The share is the projection ``<map - before, after - before> / |after - before|^2`` over all electrodes: 0 for the old
    map, 1 for the new one. ``truth_followed`` is the same for the true map at the origin.

    Args:
        grid: The run's ``grid`` table.
        series: The series it was computed on.

    Returns:
        The table, with ``since_onset`` (stimulations from onset to origin) and errors relative to the range of the old map.
    """
    rows: list[dict[str, Any]] = []
    by_key = {(implant_of(s.operation, s.speed), s.muscle): s for s in series}
    for (implant, muscle, j0, model), g in grid.groupby(["implant", "muscle", "j0", "model"], sort=False):
        s = by_key[(implant, muscle)]
        g = g.sort_values("electrode")
        pred, true = g["grid_mean"].to_numpy(float), g["truth"].to_numpy(float)                  # [E], [E]
        change = s.after - s.before                                                             # [E]
        size, span = float(change @ change), float(np.ptp(s.before))
        err = pred - true                                                                       # [E]
        rows.append({
            "operation": s.operation, "speed": s.speed, "muscle": muscle, "model": model, "j0": int(j0),
            "duration": s.duration,
            "since_onset": float(TARGET_SESSION * s.truth.shape[1] + j0 - s.onset),
            "followed": float((pred - s.before) @ change) / size, "truth_followed": float((true - s.before) @ change) / size,
            "map_rmse_changed": float(np.sqrt(np.mean(err[s.changed] ** 2))) / span,
            "map_rmse_stable": float(np.sqrt(np.mean(err[~s.changed] ** 2))) / span if (~s.changed).any() else np.nan,
        })
    return pd.DataFrame(rows)


def _first_crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """First ``x`` at which the piecewise-linear ``y(x)`` rises to ``level`` (NaN if never)."""
    above = np.flatnonzero(y >= level)
    if above.size == 0:
        return float("nan")
    i = int(above[0])
    if i == 0:
        return float(x[0])
    return float(x[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))


def delay_table(tracking: pd.DataFrame, series: Sequence[SpeedSeries]) -> pd.DataFrame:
    """Delay of each model behind the truth at half of the change (contract in the config header).

    The truth's crossing is read on its own stimulation-by-stimulation trajectory, the model's between its origins (from the
    last origin at or before the onset).

    Args:
        tracking: :func:`tracking_table` output.
        series: The series.

    Returns:
        One row per (operation, speed, patient, model): ``truth_half``, ``model_half``, ``delay`` (NaN: never reached).
    """
    rows: list[dict[str, Any]] = []
    for s in series:
        n_stim = s.truth.shape[1]
        change = s.after - s.before                                                             # [E]
        path = (s.truth[TARGET_SESSION] - s.before) @ change / float(change @ change)           # [J]
        x = np.arange(n_stim, dtype=float) + TARGET_SESSION * n_stim - s.onset                  # [J]
        truth_half = _first_crossing(x, path, HALF_CHANGE)
        d = tracking[(tracking["operation"] == s.operation) & (tracking["speed"] == s.speed)
                     & (tracking["muscle"] == s.muscle)]
        for model, g in d.groupby("model", sort=False):
            g = g.sort_values("since_onset")
            g = g[g["since_onset"] >= g.loc[g["since_onset"] <= 0, "since_onset"].max()]
            half = _first_crossing(g["since_onset"].to_numpy(float), g["followed"].to_numpy(float), HALF_CHANGE)
            rows.append({"operation": s.operation, "speed": s.speed, "muscle": s.muscle, "model": model,
                         "truth_half": truth_half, "model_half": half, "delay": half - truth_half})
    return pd.DataFrame(rows)


def run(cfg: SessionsConfig, tracking: Mapping[str, Any], *, dry_run: bool = False, cells_only: bool = False,
        claim_ttl_s: float | None = None, muscles: Sequence[str] | None = None) -> str | None:
    """Compute (or load) the cells and write the tables.

    Args:
        cfg: Session config of :func:`load_tracking_config`.
        tracking: Its tracking block.
        dry_run: Print the cached share only.
        cells_only: Compute cells only (a lane).
        claim_ttl_s: Claim lifetime of a work-pool lane.
        muscles: Restrict a lane to these patients (``draw..``).

    Returns:
        The run directory, or None for a dry run.
    """
    if muscles is not None and not (cells_only or dry_run):
        raise ValueError("muscles restricts a lane; the tables need every patient")
    build_model, model_version = _default_model_hooks()
    series = build_speed_series(cfg.block, tracking, cfg.seed)
    channels = tracking_channels(series, _origins(tracking))
    if muscles is not None:
        channels = [c for c in channels if c.muscle in set(muscles)]
    block = cfg.block
    cohort = f"{COHORT}:" + cell_key({
        "tracking": {k: tracking[k] for k in ("durations", "onset")}, "generator": block["generator"],
        "noise": block["noise"], "session_length": block["session_length"], "side": block["n_electrodes_side"],
        "drifted_rtol": block["drifted_rtol"], "conditions": {o: block["conditions"][o] for o in tracking["operations"]}})
    versions = {name: model_version(cfg.row(name)["model"], cfg.row(name)["params"]) for name in cfg.rows}
    specs = enumerate_session_cells(cfg, channels, versions, {c.implant: cohort for c in channels})
    if any(s.rule_binds for s in specs):
        raise ValueError("a tracking context exceeds a GP cap: the models would not see the same data")
    root = str(cfg.raw["cells_root"])
    if dry_run:
        cached = sum(_cached_elsewhere(cfg, s) is not None or load_cell(
            root, _CELL_DATASET, _CELL_EXPERIMENT, cell_key(s.identity), s.identity) is not None for s in specs)
        print(f"{len(series)} series, {len(specs)} cells, {cached} cached; patients "
              f"{sorted({(s.operation, s.muscle) for s in series})}")
        return None
    set_seed(cfg.seed)
    store = CellStore(root=root, claim_ttl_s=claim_ttl_s)
    done: list[tuple[SessionCellSpec, dict[str, Any], dict[str, Any]]] = []
    for spec in specs:
        res = _cached_elsewhere(cfg, spec) or store.run(
            _CELL_DATASET, _CELL_EXPERIMENT, spec.identity, spec.label,
            lambda s=spec: compute_session_cell(s, cfg, build_model))
        if res is not None and not cells_only:
            done.append((spec, res[0], res[1]))
    print(f"cells: {store.computed} computed, {store.hits} cached, {store.claimed_elsewhere} claimed by another lane, "
          f"{len(store.failures)} failed", flush=True)
    store.raise_if_failed()
    if cells_only:
        return cfg.run_dir
    tables = assemble_session_tables(done, cfg)
    tables["tracking"] = tracking_table(tables["grid"], series)
    tables["delays"] = delay_table(tables["tracking"], series)
    tdir = os.path.join(cfg.run_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(os.path.join(tdir, f"{name}.csv.gz" if name in GZ_TABLES else f"{name}.csv"), index=False)
    resolved = {**copy.deepcopy(cfg.raw), "experiment": EXPERIMENT, "tracking": dict(tracking),
                "resolved": {"data_cohort": cohort, "model_versions": versions}}
    with open(os.path.join(cfg.run_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(json.loads(json.dumps(resolved, default=str)), handle, sort_keys=False, allow_unicode=True)
    return cfg.run_dir


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m pfns4neurostim drift_tracking_speed``).

    Args:
        argv: Arguments.

    Returns:
        Exit code.
    """
    p = argparse.ArgumentParser(prog="pfns4neurostim drift_tracking_speed", description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True, help="tracking YAML")
    p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides of the base session config")
    p.add_argument("--muscles", nargs="*", default=None, help="with --cells-only / --dry-run: patients of this lane")
    p.add_argument("--dry-run", action="store_true", help="print the cached share; fit nothing")
    p.add_argument("--cells-only", action="store_true", help="compute the cells only (a lane)")
    p.add_argument("--claim-ttl", type=float, default=None, help="with --cells-only: claim lifetime in seconds")
    p.add_argument("--replot", action="store_true", help="draw the figures of the finished run")
    args = p.parse_args(list(argv) if argv is not None else None)
    if args.claim_ttl is not None and not args.cells_only:
        p.error("--claim-ttl requires --cells-only")
    cfg, tracking = load_tracking_config(args.config, args.set)
    if args.replot:
        from .drift_sessions_figures import tracking_figures  # noqa: PLC0415 - lazy: matplotlib

        print("\n".join(tracking_figures(cfg, tracking)))
        return 0
    out = run(cfg, tracking, dry_run=args.dry_run, cells_only=args.cells_only, claim_ttl_s=args.claim_ttl,
              muscles=args.muscles)
    if out is not None:
        print(out)
    return 0
