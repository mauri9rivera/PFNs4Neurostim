"""BED screening run: descriptive views of one dataset before any surrogate (Hyp D, task plan Step 12).

::

    python -m pfns4neurostim bed_screening --config configs/experiment/bed_screening_5d_rat.yaml
    python -m pfns4neurostim bed_screening --config configs/experiment/bed_screening_5d_rat.yaml --replot

Writes ``<output_root>/<loader>[/<condition>]/<tag>/`` (the loader name is the table's ``source_id``): ``config.yaml``
(resolved), ``tables/`` (the trial table and one CSV per view) and ``figures/`` (one SVG per view that has something to
show; a view not applicable to the dataset writes no figure, its table says why).
``--replot`` rebuilds the figures from ``tables/`` alone.

The focus subject / condition / channel of the single-channel views (D4, D5, D9) default to the first in sorted
order: a declared rule, never a choice made by looking at responses.
"""
from __future__ import annotations

import argparse
import copy
import functools
import glob
import os
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import pandas as pd
import yaml

from ..analysis import bed_screening as bs
from ..config import apply_overrides
from ..data.external import registry
from ..data.external.schema import BedTrials, load_trials, save_trials
from ..seeding import set_seed
from ..visualization import bed_screening as viz
from ..visualization import style

__all__ = ["BedScreeningConfig", "load_bed_screening_config", "main", "run", "replot"]

_KEYS: dict[str, set[str]] = {
    "": {"experiment", "loader", "data_root", "output_root", "condition", "tag", "seed", "analysis", "figures"},
    "loader": {"name", "args"},
    "analysis": {"n_splits", "min_repeated_fraction", "min_sites", "min_order_trials", "population_grid_points",
                 "population_min_subject_fraction", "d3_split_by", "d5_row_axis", "pulse_count_axes",
                 "cross_session"},
    "figures": {"focus", "formats", "per_channel"},
    "figures.focus": {"subject", "condition", "channel"},
}
#: Keys a config may leave out (absent = the behaviour before the key existed). ``analysis.d3_split_by``: list of
#: columns (a metric axis or ``condition``; entry = name or ``{column, names, format}``, see
#: :func:`..analysis.bed_screening.task_curves`) that split D3 into one figure per task, written to
#: ``figures/D3_marginal_curves/marginal_curves_<task>.svg`` instead of the single ``D3_marginal_curves.svg``.
#: ``analysis.d5_row_axis``: a metric axis whose levels become the rows of D5 (each row: the first subject, in sorted
#: order, that has the level; see :func:`..analysis.bed_screening.d5_row_subjects`); those subjects are recorded under
#: ``resolved.d5_rows`` of the run's ``config.yaml``. Absent: D5 draws the focus subject only.
#: ``figures.per_channel`` (user, 2026-11-30): every channel of the focus subject and condition is its own task: D4 and
#: D5 become folders with one figure per channel (``figures/D4_surfaces/<channel>.svg``), and D10 (the interaction
#: curves at every level of the third axis, three metric axes only) is written as ``figures/D10_interaction_slices/
#: <channel>/<x axis>.svg``. ``analysis.pulse_count_axes``: ``{frequency, duration, series}`` axis names; adds D11
#: (site mean vs pulses per train, ``floor(f * d / 1000) + 1``, coloured by the series axis).
#: ``analysis.cross_session``: ``{loader, args, decimals}`` of a reference recording with the same axes; adds D12
#: (Spearman of site means over the shared sites for every channel pair; tables ``cross_session_sites`` and
#: ``cross_session``).
_OPTIONAL: dict[str, set[str]] = {"analysis": {"d3_split_by", "d5_row_axis", "pulse_count_axes",
                                               "cross_session"},
                                  "figures": {"per_channel"}}
_D3_DIR: str = "D3_marginal_curves"
_D3_PREFIX: str = "marginal_curves_"
_TASK_TABLE: str = "task_curves"
_PER_CHANNEL_VIEWS: tuple[str, ...] = ("D4_surfaces", "D5_interactions")
_SLICE_DIR: str = "D10_interaction_slices"
_D11: str = "D11_pulse_count"
_D12: str = "D12_cross_session"
_CROSS_TABLES: tuple[str, ...] = ("cross_session_sites", "cross_session")
_TABLES: tuple[str, ...] = ("site_stats", "coverage", "marginal_curves", "population_curves", "pair_surfaces",
                            "mean_sd_slopes", "order_residuals", "order_trend", "reliability", "reliability_population",
                            "channel_agreement", "screening_summary")


@dataclass(frozen=True)
class BedScreeningConfig:
    """Resolved screening config (every value from the YAML or ``--set``)."""

    raw: dict[str, Any]

    @property
    def loader(self) -> str:
        return str(self.raw["loader"]["name"])

    @property
    def loader_args(self) -> dict[str, Any]:
        return dict(self.raw["loader"]["args"] or {})

    @property
    def analysis(self) -> dict[str, Any]:
        return dict(self.raw["analysis"])

    @property
    def focus(self) -> dict[str, Any]:
        return dict(self.raw["figures"]["focus"])

    @property
    def formats(self) -> tuple[str, ...]:
        return tuple(self.raw["figures"]["formats"])


def _check_keys(raw: dict[str, Any], path: str) -> None:
    for scope, allowed in _KEYS.items():
        node: Any = raw
        for part in [p for p in scope.split(".") if p]:
            node = node.get(part, {}) if isinstance(node, dict) else {}
        if not isinstance(node, dict):
            raise ValueError(f"{path}: {scope!r} must be a mapping.")
        unknown = set(node) - allowed
        missing = allowed - set(node) - _OPTIONAL.get(scope, set())
        if unknown:
            raise ValueError(f"{path}: unknown key(s) {sorted(unknown)} under {scope or 'top level'!r}.")
        if missing:
            raise ValueError(f"{path}: missing key(s) {sorted(missing)} under {scope or 'top level'!r}.")


def load_bed_screening_config(path: str, overrides: Sequence[str] | None = None) -> BedScreeningConfig:
    """Load, override and validate a screening config.

    Args:
        path: YAML path.
        overrides: Dotted ``key=value`` overrides (never invent keys).

    Returns:
        The resolved config.

    Raises:
        ValueError: On a missing / unknown key, a wrong ``experiment`` value or an unknown loader.
    """
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if overrides:
        raw = apply_overrides(raw, list(overrides))
    _check_keys(raw, path)
    if raw["experiment"] != "bed_screening":
        raise ValueError(f"{path}: experiment must be 'bed_screening', got {raw['experiment']!r}.")
    if raw["loader"]["name"] not in registry.LOADERS:
        raise ValueError(f"{path}: unknown loader {raw['loader']['name']!r}; registered {sorted(registry.LOADERS)}.")
    return BedScreeningConfig(copy.deepcopy(raw))


def _run_dir(cfg: BedScreeningConfig) -> str:
    """``<output_root>/<loader>[/<condition>]/<tag>`` (hierarchical, as the reconstruction runs; user, 2026-12-09)."""
    from .bed_reconstruction import run_path  # noqa: PLC0415

    return run_path(str(cfg.raw["output_root"]), cfg.loader, cfg.raw["condition"], str(cfg.raw["tag"]))


def _resolve_focus(cfg: BedScreeningConfig, bt: BedTrials) -> dict[str, str]:
    focus = cfg.focus
    df = bt.trials
    subject = focus["subject"] if focus["subject"] is not None else sorted(df["subject"].unique())[0]
    df = df[df["subject"] == subject]
    condition = focus["condition"] if focus["condition"] is not None else sorted(df["condition"].unique())[0]
    df = df[df["condition"] == condition]
    channel = focus["channel"] if focus["channel"] is not None else sorted(df["channel"].unique())[0]
    if df[df["channel"] == channel].empty:
        raise ValueError(f"Focus {(subject, condition, channel)} has no trials.")
    return {"subject": str(subject), "condition": str(condition), "channel": str(channel)}


def run(cfg: BedScreeningConfig) -> str:
    """Load the dataset, compute every view's table, write tables and figures.

    Args:
        cfg: Resolved config.

    Returns:
        The run directory.

    Raises:
        ValueError: If ``loader.args`` repeats ``data_root`` (it is set once, at the top level), or the loader
            returns a table whose ``source_id`` is not its registry name.
    """
    set_seed(int(cfg.raw["seed"]))
    if "data_root" in cfg.loader_args:
        raise ValueError("Set data_root at the top level of the config, not under loader.args.")
    bt = registry.load(cfg.loader, data_root=str(cfg.raw["data_root"]), **cfg.loader_args)
    if bt.source_id != cfg.loader:
        raise ValueError(f"Loader {cfg.loader!r} returned source_id {bt.source_id!r}; they must match.")
    a = cfg.analysis
    site = bs.site_stats(bt)
    cov = bs.coverage(bt)
    rel = bs.reliability(bt, int(a["n_splits"]), float(a["min_repeated_fraction"]), int(cfg.raw["seed"]))
    tables = {
        "site_stats": site, "coverage": cov, "marginal_curves": bs.marginal_curves(bt),
        "population_curves": bs.population_curves(bt, int(a["population_grid_points"]),
                                                   float(a["population_min_subject_fraction"])),
        "reliability_population": bs.reliability_population(rel),
        "pair_surfaces": bs.pair_surfaces(bt), "mean_sd_slopes": bs.mean_sd_slopes(site, int(a["min_sites"])),
        "order_residuals": bs.order_residuals(bt), "order_trend": bs.order_trend(bt, int(a["min_order_trials"])),
        "reliability": rel, "channel_agreement": bs.channel_agreement(bt, int(a["min_sites"])),
        "screening_summary": bs.screening_summary(bt, cov, rel),
    }
    run_dir = _run_dir(cfg)
    tdir = os.path.join(run_dir, "tables")
    save_trials(bt, os.path.join(tdir, "trials"))
    split_by = a.get("d3_split_by")
    task_path = os.path.join(tdir, f"{_TASK_TABLE}.csv")
    if split_by:
        tables[_TASK_TABLE] = bs.task_curves(bt, split_by)
    elif os.path.isfile(task_path):                           # a table left by an earlier split run
        os.remove(task_path)
    cross = a.get("cross_session")
    for name in _CROSS_TABLES:                                # tables of an earlier run with the check
        stale = os.path.join(tdir, f"{name}.csv")
        if not cross and os.path.isfile(stale):
            os.remove(stale)
    if cross:
        ref = registry.load(str(cross["loader"]), data_root=str(cfg.raw["data_root"]), **dict(cross["args"] or {}))
        sites = bs.cross_session_sites(bt, ref, int(cross["decimals"]))
        tables["cross_session_sites"] = sites
        tables["cross_session"] = bs.cross_session_agreement(sites, int(a["min_sites"])).assign(
            reference=ref.source_id, reference_cohort=ref.cohort)
    for name, df in tables.items():
        df.to_csv(os.path.join(tdir, f"{name}.csv"), index=False)
    resolved = copy.deepcopy(cfg.raw)
    resolved["resolved"] = {"source_id": bt.source_id, "cohort": bt.cohort, "focus": _resolve_focus(cfg, bt)}
    row_axis = a.get("d5_row_axis")
    if row_axis:                                  # D5 with one row per level of an axis: record each row's subject
        fc = resolved["resolved"]["focus"]
        resolved["resolved"]["d5_rows"] = [
            [level, subject] for level, subject in
            bs.d5_row_subjects(site, str(row_axis), fc["condition"], fc["channel"], fc["subject"])]
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False, allow_unicode=True)
    replot(run_dir, cfg.formats)
    return run_dir


def replot(run_dir: str, formats: Sequence[str]) -> list[str]:
    """Rebuild every figure from a run's ``tables/`` and ``config.yaml``.

    Args:
        run_dir: Run directory.
        formats: Figure formats.

    Returns:
        Written figure paths.
    """
    with open(os.path.join(run_dir, "config.yaml"), "r", encoding="utf-8") as handle:
        resolved = yaml.safe_load(handle)
    focus = resolved["resolved"]["focus"]
    tdir = os.path.join(run_dir, "tables")
    bt = load_trials(os.path.join(tdir, "trials"))
    t = {name: pd.read_csv(os.path.join(tdir, f"{name}.csv"), dtype={"subject": str, "condition": str,
                                                                        "channel": str, "channel_a": str,
                                                                        "channel_b": str, "category": str}, keep_default_na=False,
                           na_values=[""]) for name in _TABLES}
    for name in t:
        if "condition" in t[name].columns:
            t[name]["condition"] = t[name]["condition"].fillna("")
    labels = {a.name: a.label for a in bt.axes}
    fdir = os.path.join(run_dir, "figures")
    f = (focus["subject"], focus["condition"], focus["channel"])
    split_by = (resolved.get("analysis") or {}).get("d3_split_by")
    row_axis = (resolved.get("analysis") or {}).get("d5_row_axis")
    task_figs: dict[str, Any] = {}
    if split_by:                                  # D3 split into tasks: a folder of figures replaces the single one
        first = bt.axis_names[0]
        tasks = pd.read_csv(os.path.join(tdir, f"{_TASK_TABLE}.csv"), dtype={"task": str, "task_label": str,
                                                                              "subject": str, "condition": str,
                                                                              "channel": str}, keep_default_na=False,
                            na_values=[""])
        tasks["condition"] = tasks["condition"].fillna("")
        averaged = [n for n in bt.axis_names[1:] if n not in bs.split_columns(split_by)]
        task_figs = viz.plot_task_curves(tasks, labels.get(first, first), bt.response_label, averaged)
    figs = {
        "D1_coverage": viz.plot_coverage(t["coverage"], t["site_stats"]),
        "D3_marginal_curves": None if split_by else viz.plot_marginal_curves(t["marginal_curves"], t["population_curves"],
                                                                             labels, bt.response_label),
        "D4_surfaces": viz.plot_surfaces(t["pair_surfaces"], *f, labels, bt.response_label),
        "D5_interactions": (
            viz.plot_interaction_rows(t["site_stats"], bt.axis_names, str(row_axis),
                                      [(float(lv), str(sj)) for lv, sj in resolved["resolved"]["d5_rows"]],
                                      f[1], f[2], labels, bt.response_label)
            if row_axis else viz.plot_interactions(t["pair_surfaces"], *f, labels, bt.response_label)),
        "D6_mean_sd": viz.plot_mean_sd(t["site_stats"], t["mean_sd_slopes"]),
        "D7_order": viz.plot_order(t["order_residuals"], t["order_trend"]),
        "D8_reliability": viz.plot_reliability(t["reliability"], t["reliability_population"]),
        "D9_agreement": viz.plot_agreement(t["channel_agreement"], f[0], f[1]),
    }
    figs[_D12] = None
    cross_path = os.path.join(tdir, "cross_session.csv")
    if (resolved.get("analysis") or {}).get("cross_session") and os.path.isfile(cross_path):
        str_cols = {"channel": str, "ref_channel": str}
        agree = pd.read_csv(cross_path, dtype=str_cols)
        sites = pd.read_csv(os.path.join(tdir, "cross_session_sites.csv"), dtype=str_cols)
        ref_name = f"{agree['reference'].iloc[0]} ({agree['reference_cohort'].iloc[0]})"
        figs[_D12] = viz.plot_cross_session(agree, sites, ref_name, bt.response_unit, bt.response_unit)
    per_channel = bool((resolved.get("figures") or {}).get("per_channel"))
    count_axes = (resolved.get("analysis") or {}).get("pulse_count_axes")
    figs[_D11] = None
    if count_axes:
        site = t["site_stats"]
        counts = bs.pulse_count(site[count_axes["frequency"]].to_numpy(), site[count_axes["duration"]].to_numpy())
        figs[_D11] = viz.plot_pulse_count(site, counts, str(count_axes["series"]), labels, bt.response_label)
    channel_figs: dict[str, Callable[[], Any]] = {}
    if per_channel:                          # one task per channel: D4 / D5 become folders, plus D10
        for name in _PER_CHANNEL_VIEWS:
            figs[name] = None                # the single focus-channel figure is replaced by the folder
        chans = sorted(t["site_stats"].loc[(t["site_stats"]["subject"] == f[0])
                                           & (t["site_stats"]["condition"] == f[1]), "channel"].unique())
        for ch in chans:
            slug = bs._slug(ch)
            # Built lazily: each figure is saved and closed before the next one is drawn.
            channel_figs[os.path.join(fdir, "D4_surfaces", slug)] = functools.partial(
                viz.plot_surfaces, t["pair_surfaces"], f[0], f[1], ch, labels, bt.response_label)
            channel_figs[os.path.join(fdir, "D5_interactions", slug)] = functools.partial(
                viz.plot_interactions, t["pair_surfaces"], f[0], f[1], ch, labels, bt.response_label)
            for x_axis in bt.axis_names:
                channel_figs[os.path.join(fdir, _SLICE_DIR, slug, x_axis)] = functools.partial(
                    viz.plot_interaction_slices, t["site_stats"], bt.axis_names, x_axis, f[0], f[1], ch, labels,
                    bt.response_label)
    written: list[str] = []
    for name, fig in figs.items():
        if fig is None:                      # nothing to show for this dataset: no figure, and no stale one left
            for ext in formats:
                stale = os.path.join(fdir, f"{name}.{ext}")
                if os.path.isfile(stale):
                    os.remove(stale)
            continue
        written.extend(style.save_figure(fig, fdir, name, formats=tuple(formats)))
    for stem, build in channel_figs.items():
        fig = build()
        if fig is not None:
            written.extend(style.save_figure(fig, os.path.dirname(stem), os.path.basename(stem),
                                             formats=tuple(formats)))
    if per_channel:                          # channels of an earlier run that are gone now
        kept = {os.path.normcase(os.path.abspath(p)) for p in written}
        for folder in (*_PER_CHANNEL_VIEWS, _SLICE_DIR):
            for stale in glob.glob(os.path.join(fdir, folder, "**", "*.*"), recursive=True):
                if os.path.normcase(os.path.abspath(stale)) not in kept:
                    os.remove(stale)
    if task_figs:
        tdir_out = os.path.join(fdir, _D3_DIR)
        for task, fig in task_figs.items():
            written.extend(style.save_figure(fig, tdir_out, f"{_D3_PREFIX}{task}", formats=tuple(formats)))
        kept = {os.path.normcase(os.path.basename(path)) for path in written}
        for stale in glob.glob(os.path.join(tdir_out, f"{_D3_PREFIX}*")):      # tasks of an earlier split
            if os.path.normcase(os.path.basename(stale)) not in kept:
                os.remove(stale)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m pfns4neurostim bed_screening``).

    Args:
        argv: Arguments.

    Returns:
        Exit code.
    """
    p = argparse.ArgumentParser(prog="pfns4neurostim bed_screening", description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides")
    p.add_argument("--replot", action="store_true", help="rebuild figures from the run's tables only")
    args = p.parse_args(list(argv) if argv is not None else None)
    cfg = load_bed_screening_config(args.config, args.set)
    if args.replot:
        for path in replot(_run_dir(cfg), cfg.formats):
            print(path)
        return 0
    print(run(cfg))
    return 0
