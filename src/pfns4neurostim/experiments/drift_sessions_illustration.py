"""Forecast illustrations of the synthetic drift benchmark v2: a few Stage 1 patients, refitted through their whole series.

::

    python -m pfns4neurostim drift_sessions_illustration --config configs/experiment/drift_sessions_illustration.yaml --dry-run
    python -m pfns4neurostim drift_sessions_illustration --config configs/experiment/drift_sessions_illustration.yaml
    python -m pfns4neurostim drift_sessions_illustration --config configs/experiment/drift_sessions_illustration.yaml --replot

Refit ``k`` of ``K`` forecasts the whole electrode grid at ``tau_k = round(k * T / K)`` from every earlier trial, ``T``
being the time of the patient's Stage 1 origin. Cells, context rule and cache are those of ``drift_forecast_sessions``: refit
``k`` is a cell whose target session is the session of ``tau_k`` and whose history is every session before it. Refits before
the last carry this module's cohort; the last one **is** the Stage 1 cell of the longest history, which must be cached and is
checked against Stage 1's tables. The harness also scores the ``horizon`` stimulations after ``tau_k`` inside that session
(not drawn); a ``tau_k`` too close to a session's end is refused, which cannot happen when ``K`` divides the past sessions.

**Around the last change** (``illustration.last_change``, 2026-12-31). The last refit above falls during or just after the
target event, before most electrodes were stimulated again, so it cannot show whether a model adapts. For a few patients
with a local event the model is therefore also refitted every ``step`` stimulations around its Stage 1 origin (same cells,
same cohort rule; step 0 is the Stage 1 cell). Patients are taken in order among those whose session leaves room to see the
change completed and ``min_after`` refits after the origin: a rule on timing only, never on a forecast.

Writes into the Stage 1 run directory: ``tables/illustration_{refits.csv,grid.csv.gz}``,
``tables/illustration_change_{refits.csv,grid.csv.gz}``, ``config_illustration.yaml`` and the figures
``figures/forecast_illustration/`` and ``figures/last_change_illustration/``. Nothing of Stage 1 is overwritten.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from ..evaluation.cache import CellStore, cell_key, load_cell
from ..seeding import rng_for, set_seed
from .drift_forecast import ModelFactory, VersionFn
from .drift_forecast_sessions import (
    _CELL_DATASET,
    _CELL_EXPERIMENT,
    LOCAL_TYPES,
    SessionCellSpec,
    SessionChannel,
    SessionsConfig,
    _cached_elsewhere,
    _default_model_hooks,
    assemble_session_tables,
    build_session_channels,
    cell_cohort,
    compute_session_cell,
    enumerate_session_cells,
    load_series,
    load_sessions_config,
    sessions_module,
)

__all__ = ["load_illustration_config", "refit_times", "illustrated_channels", "refit_channels", "enumerate_refit_cells",
           "change_steps", "last_change_channels", "enumerate_change_cells", "trace_electrodes", "run", "main"]

COHORT: str = "synthetic-drift-illustration-2026-12-28"
EXPERIMENT: str = "drift_sessions_illustration"
_KEYS: frozenset[str] = frozenset({"experiment", "base_config", "run_models", "illustration"})
_BLOCK_KEYS: frozenset[str] = frozenset({"n_refits", "map_refits", "patients", "n_top", "n_random", "last_change"})
_CHANGE_KEYS: frozenset[str] = frozenset({"step", "n_before", "n_after", "min_after", "map_steps", "patients"})
_ELECTRODE_SEED_NAME: str = "drift_sessions_illustration_electrodes"
#: Columns that name one refit of one model in the tables.
REFIT_KEY: list[str] = ["implant", "muscle", "target_session", "row"]


def load_illustration_config(path: str, overrides: Sequence[str] | None = None) -> tuple[SessionsConfig, dict[str, Any]]:
    """Load the illustration config and the Stage 1 config it is based on.

    Args:
        path: YAML path.
        overrides: Dotted ``key=value`` overrides of the **base** config (``run_models``, ``cells_root``, ...).

    Returns:
        ``(Stage 1 config restricted to this run's implants and rows, illustration block)``.

    Raises:
        ValueError: On an unknown / missing key, a map refit outside ``1 .. n_refits``, a map step no patient is
            guaranteed to have, an unknown condition, a last-change patient of a condition without local events or a
            base config that forecasts several target sessions.
    """
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if set(raw) != _KEYS or raw["experiment"] != EXPERIMENT:
        raise ValueError(f"{path}: expected exactly the keys {sorted(_KEYS)} and experiment {EXPERIMENT!r}")
    block = raw["illustration"]
    if set(block) != _BLOCK_KEYS:
        raise ValueError(f"{path}: illustration needs exactly {sorted(_BLOCK_KEYS)}")
    maps = list(block["map_refits"])
    if not maps or sorted(set(maps)) != maps or maps[0] < 1 or maps[-1] > int(block["n_refits"]):
        raise ValueError(f"{path}: map_refits {maps} must increase within 1 .. n_refits = {block['n_refits']}")
    change = block["last_change"]
    if set(change) != _CHANGE_KEYS:
        raise ValueError(f"{path}: illustration.last_change needs exactly {sorted(_CHANGE_KEYS)}")
    steps, n_before, min_after = list(change["map_steps"]), int(change["n_before"]), int(change["min_after"])
    if not steps or sorted(set(steps)) != steps or steps[0] < -n_before or steps[-1] >= min_after:
        raise ValueError(f"{path}: map_steps {steps} must increase within -n_before .. min_after - 1 = {-n_before} .. "
                         f"{min_after - 1} (the last refit is always drawn)")
    if int(change["step"]) < 1 or n_before < 1 or not 1 <= min_after <= int(change["n_after"]):
        raise ValueError(f"{path}: last_change needs step >= 1, n_before >= 1 and 1 <= min_after <= n_after")
    cfg = load_sessions_config(raw["base_config"], [f"run_models=[{','.join(raw['run_models'])}]", *(overrides or [])])
    if len(cfg.block["target_sessions"]) != 1:
        raise ValueError(f"{path}: the base config must forecast one target session per patient")
    by_condition = {sessions_module().condition_of(i, cfg.block): i for i in cfg.raw["implants"]}
    unknown = set(block["patients"]) - set(by_condition)
    if unknown:
        raise ValueError(f"{path}: patients names condition(s) {sorted(map(str, unknown))} the base config does not run")
    not_local = [c for c in change["patients"]
                 if c not in block["patients"] or cfg.block["conditions"][c]["type"] not in LOCAL_TYPES]
    if not_local:
        raise ValueError(f"{path}: last_change patients of {not_local}: only illustrated conditions with local events")
    cfg.raw["implants"] = [by_condition[c] for c in block["patients"]]
    return cfg, copy.deepcopy(block)


def refit_times(t_last: int, n_refits: int) -> list[int]:
    """Uniformly spaced refit times ``round(k * t_last / n_refits)``, ``k = 1 .. n_refits`` (the last is ``t_last``).

    Args:
        t_last: Time of the last refit (stimulations from the start of the series).
        n_refits: Number of refits.

    Returns:
        The times, increasing.
    """
    return [round(k * t_last / n_refits) for k in range(1, n_refits + 1)]


def illustrated_channels(
    cfg: SessionsConfig, block: Mapping[str, Any], series: Mapping[str, Any]
) -> list[SessionChannel]:
    """The Stage 1 channels drawn: the first non-control patients of each condition.

    Args:
        cfg: Config of :func:`load_illustration_config`.
        block: Its illustration block.
        series: Series per implant.

    Returns:
        The channels, in config order.

    Raises:
        ValueError: If a condition has fewer non-control patients than asked for.
    """
    out: list[SessionChannel] = []
    for implant in cfg.raw["implants"]:
        condition, channels = _non_control_channels(cfg, implant, series)
        kept = channels[:int(block["patients"][condition])]
        if len(kept) != int(block["patients"][condition]):
            raise ValueError(f"{implant}: only {len(kept)} non-control patients of {block['patients'][condition]}")
        out += kept
    return out


def _non_control_channels(cfg: SessionsConfig, implant: str, series: Mapping[str, Any]) -> tuple[str, list[SessionChannel]]:
    """``(condition, its non-control Stage 1 channels in file order)`` of an implant."""
    condition = sessions_module().condition_of(implant, cfg.block)
    local = cfg.block["conditions"][condition]["type"] in LOCAL_TYPES
    channels = build_session_channels(series[implant], condition, None, local=local, horizon=cfg.horizon)
    return condition, [c for c in channels if not c.control]


def _at(channel: SessionChannel, session: int, origin: int) -> SessionChannel:
    """The channel moved to another refit; the Stage 1 target event belongs to its own origin only, so it is dropped."""
    return dataclasses.replace(channel, target_session=session, origin=origin, control=False, onset=float("nan"),
                               duration=float("nan"), target_changed=np.zeros_like(channel.target_changed))


def change_steps(channel: SessionChannel, change: Mapping[str, Any], horizon: int) -> list[int]:
    """Steps ``k`` of the refits ``origin + k * step`` around a patient's last change that fit its target session.

    Args:
        channel: Stage 1 channel.
        change: The ``last_change`` block.
        horizon: Stimulations the harness scores after each origin.

    Returns:
        The steps, increasing, within ``-n_before .. n_after``; 0 is the Stage 1 origin.
    """
    return [k for k in range(-int(change["n_before"]), int(change["n_after"]) + 1)
            if 0 <= channel.origin + k * int(change["step"]) <= channel.session_length - horizon]


def last_change_channels(cfg: SessionsConfig, block: Mapping[str, Any], series: Mapping[str, Any]) -> list[SessionChannel]:
    """The Stage 1 channels refitted around their last change: the first eligible non-control patients per condition.

    Eligible: every refit before the origin fits the session, the first one precedes the change, at least ``min_after``
    refits follow the origin, and the change is complete at the last one. No forecast enters the rule.

    Args:
        cfg: Config of :func:`load_illustration_config`.
        block: Its illustration block.
        series: Series per implant.

    Returns:
        The channels, in config order.

    Raises:
        ValueError: If a condition has fewer eligible patients than asked for.
    """
    change, out = block["last_change"], []
    step, n_before, min_after = (int(change[k]) for k in ("step", "n_before", "min_after"))

    def eligible(c: SessionChannel) -> bool:
        steps, t0 = change_steps(c, change, cfg.horizon), c.target_session * c.session_length + c.origin
        return (steps[0] == -n_before and steps[-1] >= min_after and t0 + steps[0] * step < c.onset
                and c.onset + c.duration <= t0 + steps[-1] * step)

    for implant in cfg.raw["implants"]:
        condition, channels = _non_control_channels(cfg, implant, series)
        wanted = int(change["patients"].get(condition, 0))
        kept = [c for c in channels if eligible(c)][:wanted] if wanted else []
        if len(kept) != wanted:
            raise ValueError(f"{implant}: only {len(kept)} of {wanted} patients have room around their last change")
        out += kept
    return out


def refit_channels(channel: SessionChannel, n_refits: int, horizon: int) -> list[SessionChannel]:
    """One channel per refit of a Stage 1 channel; the last is the Stage 1 channel itself.

    The Stage 1 target event belongs to the last origin only, so the earlier refits carry none.

    Args:
        channel: Stage 1 channel.
        n_refits: Number of refits.
        horizon: Stimulations the harness scores after each origin.

    Returns:
        The channels, in time order.

    Raises:
        ValueError: If the horizon of a refit crosses the end of its session.
    """
    n_stim = channel.session_length
    out: list[SessionChannel] = []
    for tau in refit_times(channel.target_session * n_stim + channel.origin, n_refits)[:-1]:
        session, j = divmod(tau, n_stim)
        if j + horizon > n_stim:
            raise ValueError(f"{channel.implant}/{channel.muscle}: the refit at stimulation {tau} leaves {n_stim - j} "
                             f"stimulations in session {session}, fewer than the horizon {horizon}; change n_refits")
        out.append(_at(channel, session, j))
    return out + [channel]


def _full_history_cells(
    cfg: SessionsConfig, channels: Sequence[SessionChannel], versions: Mapping[str, str], *, stage1: bool
) -> list[SessionCellSpec]:
    """Cells of every row with every earlier session as history, models in config order (then the order of ``channels``).

    Args:
        cfg: Resolved config.
        channels: Channels, one per refit.
        versions: Version string per row.
        stage1: Whether these are Stage 1's own cells (its cohort) or this module's.
    """
    if not channels:
        return []
    cohorts = None if stage1 else {c.implant: f"{COHORT}:{cell_cohort(cfg.block, c.implant)}" for c in channels}
    full = SessionsConfig({**cfg.raw, "histories": sorted({c.target_session for c in channels})})
    specs = [s for s in enumerate_session_cells(full, channels, versions, cohorts) if s.history == s.channel.target_session]
    return sorted(specs, key=lambda s: cfg.rows.index(s.row))                     # stable


def enumerate_change_cells(
    cfg: SessionsConfig, block: Mapping[str, Any], channels: Sequence[SessionChannel], versions: Mapping[str, str]
) -> tuple[dict[int, list[SessionCellSpec]], list[SessionCellSpec]]:
    """Cells of the refits around the last change.

    Args:
        cfg: Resolved config.
        block: Illustration block.
        channels: Channels of :func:`last_change_channels`.
        versions: Version string per row.

    Returns:
        ``({step: cells of that step}, Stage 1 cells = step 0)``; the dict holds the non-zero steps only.
    """
    change = block["last_change"]
    by_step: dict[int, list[SessionChannel]] = {}
    for c in channels:
        for k in change_steps(c, change, cfg.horizon):
            if k:
                by_step.setdefault(k, []).append(_at(c, c.target_session, c.origin + k * int(change["step"])))
    return ({k: _full_history_cells(cfg, by_step[k], versions, stage1=False) for k in sorted(by_step)},
            _full_history_cells(cfg, channels, versions, stage1=True))


def enumerate_refit_cells(
    cfg: SessionsConfig, block: Mapping[str, Any], channels: Sequence[SessionChannel], versions: Mapping[str, str]
) -> tuple[list[SessionCellSpec], list[SessionCellSpec]]:
    """Every cell of the run, models in config order (so the first model is finished before the next starts).

    Args:
        cfg: Resolved config.
        block: Illustration block.
        channels: Stage 1 channels of the drawn patients.
        versions: Version string per row.

    Returns:
        ``(cells of the earlier refits, Stage 1 cells of the last refit)``.
    """
    refits = [refit_channels(c, int(block["n_refits"]), cfg.horizon) for c in channels]
    return (_full_history_cells(cfg, [c for r in refits for c in r[:-1]], versions, stage1=False),
            _full_history_cells(cfg, [r[-1] for r in refits], versions, stage1=True))


def trace_electrodes(channel: SessionChannel, n_top: int, n_random: int, seed: int) -> tuple[list[int], list[int]]:
    """Electrodes of the trace panels: the best of the true map averaged over the drawn time, and random others.

    Args:
        channel: Stage 1 channel (the drawn time ends at its origin).
        n_top: Best electrodes (ties: the lower index first).
        n_random: Electrodes drawn without replacement among the others.
        seed: Base seed; the draw is keyed by the patient.

    Returns:
        ``(top, random)`` electrode indices.
    """
    t_last = channel.target_session * channel.session_length + channel.origin
    mean = channel.truth.reshape(-1, channel.truth.shape[2])[:t_last].mean(axis=0)                 # [E]
    ranked = np.argsort(-mean, kind="stable")                                                    # [E]
    rng = rng_for(_ELECTRODE_SEED_NAME, channel.implant, channel.muscle, base_seed=seed)
    drawn = rng.choice(np.sort(ranked[n_top:]), n_random, replace=False)
    return [int(e) for e in ranked[:n_top]], [int(e) for e in drawn]


def _check_against_stage1(cfg: SessionsConfig, grid: pd.DataFrame) -> None:
    """The last refit's maps must be those of the Stage 1 tables.

    Raises:
        ValueError: If a forecast or true map is missing there or differs.
    """
    from .drift_sessions_figures import load_tables  # noqa: PLC0415 - lazy: matplotlib

    stage1 = load_tables(cfg.run_dir, ("grid",))["grid"]
    key = [*REFIT_KEY, "history", "electrode"]
    both = grid.merge(stage1[[*key, "grid_mean", "truth"]], on=key, how="left", suffixes=("", "_stage1"))
    if not (np.allclose(both["grid_mean"], both["grid_mean_stage1"]) and np.allclose(both["truth"], both["truth_stage1"])):
        raise ValueError("the last refit differs from the forecast in the Stage 1 tables")


def run(
    cfg: SessionsConfig,
    block: Mapping[str, Any],
    *,
    dry_run: bool = False,
    cells_only: bool = False,
    series: Mapping[str, Any] | None = None,
    build_model: ModelFactory | None = None,
    model_version: VersionFn | None = None,
) -> str | None:
    """Compute (or load) the refits and write their tables next to Stage 1's.

    Args:
        cfg: Config of :func:`load_illustration_config`.
        block: Its illustration block.
        dry_run: Print the cached share per model only.
        cells_only: Compute the cells only.
        series: Pre-built series per implant (tests).
        build_model: Forecaster factory (tests).
        model_version: Version function (tests).

    Returns:
        The run directory, or None for a dry run.

    Raises:
        RuntimeError: If a Stage 1 cell of the last refit is not cached, or a cell failed.
    """
    if build_model is None or model_version is None:
        default_build, default_version = _default_model_hooks()
        build_model, model_version = build_model or default_build, model_version or default_version
    series = series if series is not None else load_series(cfg)
    channels, changed = illustrated_channels(cfg, block, series), last_change_channels(cfg, block, series)
    versions = {name: model_version(cfg.row(name)["model"], cfg.row(name)["params"]) for name in cfg.rows}
    earlier, last = enumerate_refit_cells(cfg, block, channels, versions)
    around, origin = enumerate_change_cells(cfg, block, changed, versions)
    new = earlier + [s for specs in around.values() for s in specs]
    stage1 = {cell_key(s.identity): s for s in last + origin}                     # a patient may be in both sets
    root = str(cfg.raw["cells_root"])

    def cached(spec: SessionCellSpec) -> tuple[dict[str, Any], dict[str, Any]] | None:
        return _cached_elsewhere(cfg, spec) or load_cell(root, _CELL_DATASET, _CELL_EXPERIMENT, cell_key(spec.identity),
                                                         spec.identity)

    if dry_run:
        print("patients: " + ", ".join(f"{c.condition}/{c.muscle}" for c in channels))
        print("around the last change: " + ", ".join(
            f"{c.condition}/{c.muscle} (steps {change_steps(c, block['last_change'], cfg.horizon)})" for c in changed))
        for name in cfg.rows:
            own, old = [s for s in new if s.row == name], [s for s in stage1.values() if s.row == name]
            print(f"{name}: {len(own)} refits, {sum(cached(s) is not None for s in own)} cached; {len(old)} "
                  f"Stage 1 cells, {sum(cached(s) is not None for s in old)} cached")
        return None
    done = {key: cached(s) for key, s in stage1.items()}
    missing = [stage1[key].label for key, hit in done.items() if hit is None]
    if missing:
        raise RuntimeError(f"Stage 1 cells of the last refit are not cached (run Stage 1 first): {missing}")
    set_seed(cfg.seed)
    store = CellStore(root=root)
    for spec in sorted(new, key=lambda s: cfg.rows.index(s.row)):                 # the first model is finished first
        done[cell_key(spec.identity)] = _cached_elsewhere(cfg, spec) or store.run(
            _CELL_DATASET, _CELL_EXPERIMENT, spec.identity, spec.label,
            lambda s=spec: compute_session_cell(s, cfg, build_model))
    print(f"cells: {store.computed} computed, {store.hits} cached, {len(stage1)} from Stage 1, {len(store.failures)} failed",
          flush=True)
    store.raise_if_failed()
    if cells_only:
        return cfg.run_dir

    from .drift_sessions_figures import cell_metrics  # noqa: PLC0415 - lazy: matplotlib

    def assemble(specs: Sequence[SessionCellSpec]) -> dict[str, pd.DataFrame]:
        return assemble_session_tables([(s, *done[cell_key(s.identity)]) for s in specs], cfg)

    tables = assemble([*last, *earlier])
    grid = tables["grid"]
    final = {(s.channel.implant, s.channel.muscle, s.channel.target_session) for s in last}
    _check_against_stage1(cfg, grid[pd.MultiIndex.from_frame(grid[REFIT_KEY[:3]]).isin(final)])
    refits = cell_metrics(tables)
    refits["refit"] = refits.groupby(["implant", "muscle", "row"])["t_origin"].rank().astype(int)
    grid = grid.merge(refits[[*REFIT_KEY, "refit", "t_origin"]], on=REFIT_KEY, validate="many_to_one")
    columns = ["condition", "implant", "muscle", "row", "model", "refit", "target_session", "j0", "t_origin"]
    tdir = os.path.join(cfg.run_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    scores = ["n_context", "n_context_full", "rule_binds", "regret_true", "map_rmse_rel", "seconds", "device", "model_version"]
    refits[[*columns, *scores]].to_csv(os.path.join(tdir, "illustration_refits.csv"), index=False)
    grid[[*columns, "electrode", "grid_mean", "truth"]].to_csv(os.path.join(tdir, "illustration_grid.csv.gz"), index=False)
    if changed:
        columns[columns.index("refit")] = "step"
        parts = []
        for k, specs in sorted({**around, 0: origin}.items()):                    # one step at a time: one cell per key
            tables = assemble(specs)
            if k == 0:
                _check_against_stage1(cfg, tables["grid"])
            refits = cell_metrics(tables).assign(step=k)
            grid = tables["grid"].merge(refits[[*REFIT_KEY, "step", "t_origin"]], on=REFIT_KEY, validate="many_to_one")
            parts.append((refits[[*columns, *scores]], grid[[*columns, "electrode", "grid_mean", "truth"]]))
        pd.concat([r for r, _ in parts]).to_csv(os.path.join(tdir, "illustration_change_refits.csv"), index=False)
        pd.concat([g for _, g in parts]).to_csv(os.path.join(tdir, "illustration_change_grid.csv.gz"), index=False)
    resolved = {**copy.deepcopy(cfg.raw), "experiment": EXPERIMENT, "illustration": dict(block),
                "resolved": {"data_cohort": f"{COHORT}:{cell_cohort(cfg.block)}", "model_versions": versions}}
    with open(os.path.join(cfg.run_dir, "config_illustration.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(json.loads(json.dumps(resolved, default=str)), handle, sort_keys=False, allow_unicode=True)
    return cfg.run_dir


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m pfns4neurostim drift_sessions_illustration``).

    Args:
        argv: Arguments.

    Returns:
        Exit code.
    """
    p = argparse.ArgumentParser(prog="pfns4neurostim drift_sessions_illustration", description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True, help="illustration YAML")
    p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides of the base session config")
    p.add_argument("--dry-run", action="store_true", help="print the cached share; fit nothing")
    p.add_argument("--cells-only", action="store_true", help="compute the cells only; write no tables")
    p.add_argument("--replot", action="store_true", help="draw the figures from the tables")
    args = p.parse_args(list(argv) if argv is not None else None)
    cfg, block = load_illustration_config(args.config, args.set)
    if args.replot:
        from .drift_sessions_figures import illustration_figures  # noqa: PLC0415 - lazy: matplotlib

        print("\n".join(illustration_figures(cfg, block)))
        return 0
    out = run(cfg, block, dry_run=args.dry_run, cells_only=args.cells_only)
    if out is not None:
        print(out)
    return 0
