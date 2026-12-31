"""Drafts of the archival-paper figures, each rendered from one ``configs/paper/<title>.yaml`` (no experiment re-run).

Figures are named by title, never by number (research_design section 0 figure plan). A config names its ``kind``:

* ``bo_overview``          -- *NHP exploration and reconstruction*: (A) the user's setup graphic (placeholder), (B) ground
  truth vs each model's posterior mean after ``t`` BO queries on one channel, (C, D) exploration and R^2 curves.
* ``bo_grid``              -- *Spinal and rat-cortical exploration and reconstruction*: one row per dataset, one column
  per BO outcome.
* ``stress_regimes``       -- *NHP stress regimes (in vivo)*: row 1 what each knob does to one real channel, row 2 R^2 and
  row 3 exploration against each knob's x-axis.
* ``active_reconstruction`` -- *Active reconstruction (BED)*: an example recruitment curve, Watson-style interaction
  curves, then per dataset (columns) the R^2 convergence, the paired effect of a PFN- vs GP-driven design and E2 (the
  share of tasks that reached the dataset's declared R^2 threshold by each query count). Every surrogate is drawn on its
  best own design, resolved per dataset from the run's tables by one declared rule.
* ``finetuned_replay``     -- *TabPFN-2.5-RC against TabPFN-2.5 on real recruitment curves* and *Active designs with
  TabPFN-2.5-RC*: the finetuned model against its untouched base on the real recruitment datasets (random design:
  convergence, paired median difference, ELPD), then the active designs of both and of GP-MLL. The finetuned rows may be
  absent from the tables (placeholders and a printed note), so the same command re-renders once they exist.
* ``hbmep_style_comparison`` -- *hbMEP-style comparison on the hbMEP rat data*: the paper-style ELPD panels and example
  fits at declared percentiles, written into each run's ``figures/<preview_dir>/`` (the run's own figures are untouched).
* ``reconstructions_across_models`` -- *Reconstructions across models*: example curves at declared percentiles, one
  panel per model (columns, in model colours) and query count (rows), written into each run's ``figures/<gallery_dir>/``.
* ``drift_context_sensitivity`` -- *Drift forecast with fewer stimulations per window*: the context-sampling run's own
  figures, under the paper name.

The built workshop items (*Multi-PFN benchmark table*, *How TabPFN updates*) are re-rendered by
``scripts/workshop_figures.py`` from ``configs/paper/workshop_items.yaml``; *Within-session drift tracking* by
``scripts/drift_tracking_figure.py``.

    python scripts/paper_figures.py --config configs/paper/nhp_exploration_and_reconstruction.yaml
"""
from __future__ import annotations

import copy
import os
from typing import Any, Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from ..analysis import bed_threshold as E2
from ..analysis.bed_elpd import elpd_by_system, paired_elpd
from ..analysis.bed_replay_compare import paired_median_difference
from ..analysis.bed_waveform_curves import best_designs
from ..visualization import paper as P
from ..visualization import stress as ST
from ..visualization import style as S
from ..visualization import traces as T
from ..visualization import workshop as W

__all__ = ["KINDS", "load_paper_config", "render"]

#: Keys every paper config carries, whatever its kind.
_COMMON_KEYS: frozenset[str] = frozenset({"kind", "name", "out_dir", "formats"})
#: Columns of ``steps.csv`` the BED panels read besides the readout (the file is large; nothing else is loaded).
_STEP_COLUMNS: tuple[str, ...] = ("task_id", "rep", "design", "design_label", "reconstructor", "n_queries")
#: Columns of ``cells.csv`` the best-design rule reads besides its metric.
_CELL_COLUMNS: tuple[str, ...] = ("reconstructor", "design", "design_label", "design_kind", "design_model", "acq_type")


def load_paper_config(path: str) -> dict[str, Any]:
    """Read a ``configs/paper`` YAML and check its kind's keys (an unknown or missing key raises, never ignored).

    Args:
        path: The YAML.

    Returns:
        The config.

    Raises:
        ValueError: On an unknown kind, or keys that do not match the kind's.
    """
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    kind = cfg.get("kind")
    if kind not in KINDS:
        raise ValueError(f"{path}: kind {kind!r} is not one of {sorted(KINDS)}.")
    want = _COMMON_KEYS | KINDS[kind][1]
    unknown, missing = set(cfg) - want, want - set(cfg)
    if unknown or missing:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}.")
    return cfg


def _series(cfg: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(model, acq_label)`` pairs of a config's ``series`` (a mapping model -> acquisition label)."""
    return [(str(m), str(a)) for m, a in dict(cfg["series"]).items()]


def _legend(container: Any, axes: Sequence[Any], ncol: int, extra: Sequence[Any] = ()) -> None:
    """One deduplicated legend under ``container`` from the handles of ``axes`` (plus ``extra`` proxies)."""
    handles: dict[str, Any] = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if not lab.startswith("_"):
                handles.setdefault(lab, h)
    for h in extra:
        handles.setdefault(h.get_label(), h)
    if handles:
        container.legend(list(handles.values()), list(handles), loc="outside lower center", ncol=ncol, frameon=False,
                         fontsize=S.FONT_SIZES["legend"])


def _letters(cfg: Mapping[str, Any], axes: Sequence[Any]) -> None:
    """Panel letters A, B, ... (the plan names the panels by capital letter)."""
    S.panel_letters(axes, template="{}", uppercase=True, x=float(cfg["letter_xy"][0]), y=float(cfg["letter_xy"][1]))


# ---------------------------------------------------------------------------
# NHP exploration and reconstruction / Spinal and rat-cortical exploration and reconstruction
# ---------------------------------------------------------------------------
def render_bo_overview(cfg: dict[str, Any], out_dir: str) -> list[str]:
    """*NHP exploration and reconstruction*: (A) placeholder, (B) the task maps, (C, D) the BO curves.

    (B) is :func:`workshop.draw_task_maps` on the cache of :func:`workshop.compute_task_maps` (computed on first use:
    every model with its own acquisition, as the benchmark ran it). (C, D) are :func:`paper.draw_trace_curves` on the
    benchmark run's trajectories.

    Args:
        cfg: The config (``run``, ``series``, ``fields``, ``task``, ``placeholder``, ``width``, ``height``,
            ``row_heights``, ``map_fraction``, ``letter_xy``, ``legend_ncol``).
        out_dir: Destination directory.

    Returns:
        Written paths.
    """
    S.apply_style()
    ex = W.load_task_maps(cfg["task"])
    frame = T.load_trace_frame(str(cfg["run"]))
    if frame is None:
        raise FileNotFoundError(f"{cfg['run']}: no trajectories.pkl")
    fig = plt.figure(figsize=(S.FIG_WIDTHS[cfg["width"]], float(cfg["height"])), layout=S.LAYOUT_ENGINE)
    top, bottom = fig.subfigures(2, 1, height_ratios=[float(h) for h in cfg["row_heights"]])
    left, right = top.subfigures(1, 2, width_ratios=[1.0 - float(cfg["map_fraction"]), float(cfg["map_fraction"])])
    ax_a = left.subplots()
    P.placeholder(ax_a, str(cfg["placeholder"]))
    maps = np.atleast_1d(right.subplots(1, 1 + len(cfg["task"]["models"])))
    W.draw_task_maps(right, maps, ex, cfg["task"])
    marks = W.task_map_legend_handles(cfg["task"])
    right.legend(handles=marks, loc="outside lower center", ncol=len(marks), frameon=False,
                 fontsize=S.FONT_SIZES["legend"])
    curves = np.atleast_1d(bottom.subplots(1, len(cfg["fields"])))
    for ax, field in zip(curves, cfg["fields"]):
        P.draw_trace_curves(ax, frame, str(field), _series(cfg))
    _legend(bottom, curves, int(cfg["legend_ncol"]))
    _letters(cfg, [ax_a, maps[0], *curves])
    return S.save_figure(fig, out_dir, str(cfg["name"]), formats=tuple(cfg["formats"]))


def render_bo_grid(cfg: dict[str, Any], out_dir: str) -> list[str]:
    """*Spinal and rat-cortical exploration and reconstruction*: rows = datasets, columns = BO outcomes.

    Args:
        cfg: The config (``runs`` dataset -> run directory, ``row_titles``, ``series``, ``fields``, ``width``,
            ``panel_aspect``, ``letter_xy``, ``legend_ncol``).
        out_dir: Destination directory.

    Returns:
        Written paths.
    """
    runs = dict(cfg["runs"])
    fields = list(cfg["fields"])
    fig, axes = S.figure(cfg["width"], nrows=len(runs), ncols=len(fields), squeeze=False,
                         panel_aspect=float(cfg["panel_aspect"]), layout=S.LAYOUT_ENGINE)
    for i, (dataset, run) in enumerate(runs.items()):
        frame = T.load_trace_frame(str(run))
        if frame is None:
            raise FileNotFoundError(f"{run}: no trajectories.pkl")
        for j, field in enumerate(fields):
            P.draw_trace_curves(axes[i][j], frame, str(field), _series(cfg))
            axes[i][j].set_title(str(cfg["row_titles"][dataset]), fontsize=S.FONT_SIZES["title"])
    _legend(fig, list(axes.flat), int(cfg["legend_ncol"]))
    _letters(cfg, list(axes.flat))
    return S.save_figure(fig, out_dir, str(cfg["name"]), formats=tuple(cfg["formats"]))


# ---------------------------------------------------------------------------
# NHP stress regimes (in vivo)
# ---------------------------------------------------------------------------
def _knob_from_run(run_dir: str) -> tuple[str, dict[str, Any]]:
    """The knob type and parameters a stress run recorded in its resolved ``config.yaml``."""
    with open(os.path.join(run_dir, "config.yaml"), encoding="utf-8") as fh:
        rc = yaml.safe_load(fh)
    return str(rc["knob"]["type"]), dict(rc["knob"].get("params") or {})


def _draw_schematics(axes: Sequence[Any], container: Any, knobs: Mapping[str, str], block: Mapping[str, Any]) -> None:
    """Row 1 of the stress figure: each knob applied to one real channel at one level, by the knob's own code."""
    from ..data.channels import load_channel  # noqa: PLC0415
    from ..data.stress import build_knob  # noqa: PLC0415
    from ..seeding import seed_for  # noqa: PLC0415

    ch = block["channel"]
    channel = load_channel(str(ch["dataset"]), int(ch["subject"]), int(ch["emg"]), data_root=str(ch["data_root"]),
                           normalization=str(ch["normalization"]))
    order = np.argsort(channel.y_gt)                                                   # [N], low to high
    sites = order[np.linspace(0, order.size - 1, int(block["n_sites"])).round().astype(int)]
    color = plt.get_cmap(S.LEVEL_CMAP)(float(block["level_color"]))
    for ax, (knob, run) in zip(axes, knobs.items()):
        name, params = _knob_from_run(run)
        level = float(block["levels"][knob])
        k = build_knob(name, levels=[level], **params)
        rng = np.random.default_rng(seed_for("paper_schematic", channel.label, name, level,
                                             base_seed=int(block["seed"])))
        stressed = k.apply(channel, level, rng)
        # db: the K2 SNR shift of an amplification level, -20 log10(alpha) (K2ChannelNoiseKnob.solve_level inverted)
        label = str(block["labels"][knob]).format(level=level, db=-20.0 * np.log10(level) if level > 0 else 0.0)
        if k.alters == "trials":
            P.draw_trial_strip(ax, channel.y_gt, channel.Y_trials, stressed.Y_trials, sites,
                               nominal_label=str(block["nominal_label"]), stressed_label=label,
                               stressed_color=color, changed_only=bool(block["changed_only"].get(knob, False)))
            ax.legend(loc=str(block["legend_loc"]), frameon=False, fontsize=S.FONT_SIZES["annotation"],
                      handletextpad=0.2, borderaxespad=0.2)
        else:
            im = P.draw_failure_map(ax, channel.y_gt, channel.ch2xy, stressed.failure_time, failed_label=label)
            container.colorbar(im, ax=ax, shrink=float(block["colorbar_shrink"]), label=S.axis_label("y_gt_z"))
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False,   # under the array, not on it
                      fontsize=S.FONT_SIZES["annotation"], handletextpad=0.2, borderaxespad=0.2)
    if block.get("stamp"):
        container.suptitle(f"DRAFT: {block['stamp']}", x=0.99, ha="right", color=S.DRAFT_STAMP_COLOR,
                           fontsize=S.FONT_SIZES["annotation"], fontweight="bold")


def render_stress_regimes(cfg: dict[str, Any], out_dir: str) -> list[str]:
    """*NHP stress regimes (in vivo)*, 3 x 3: row 1 schematics, then one row per metric, one column per knob.

    Rows 2-3 are the workshop panels (:func:`stress.degradation_panel`, G2-gated as in
    :func:`workshop.render_stress_regimes`); row 1 applies each knob, through its registry class and the parameters its
    run recorded, to one real channel (:func:`_draw_schematics`).

    Args:
        cfg: The config (``knobs``, ``knob_titles``, ``models``, ``metrics``, ``min_snr_db``, ``default_marker_knobs``,
            ``schematic``, ``width``, ``height``, ``row_heights``, ``letter_xy``, ``legend_ncol``).
        out_dir: Destination directory.

    Returns:
        Written paths.
    """
    S.apply_style()
    knobs, metrics = dict(cfg["knobs"]), list(cfg["metrics"])
    fig = plt.figure(figsize=(S.FIG_WIDTHS[cfg["width"]], float(cfg["height"])), layout=S.LAYOUT_ENGINE)
    top, bottom = fig.subfigures(2, 1, height_ratios=[float(h) for h in cfg["row_heights"]])
    schem = np.atleast_1d(top.subplots(1, len(knobs)))
    _draw_schematics(schem, top, knobs, cfg["schematic"])
    grid = np.atleast_2d(bottom.subplots(len(metrics), len(knobs), sharex="col", sharey="row"))   # [metric, knob]
    pending: list[str] = []
    for k, (knob, run) in enumerate(knobs.items()):
        raw = W._read_tidy_runs(run)
        gate = W.current_models(raw)
        shown = [m for m in cfg["models"] if gate.get(m, False)]
        pending += [m for m in cfg["models"] if m in gate and not gate[m] and m not in pending]
        df, _ = ST.prepare_sweep_frame(raw[raw["model"].isin(shown)], cfg["min_snr_db"])
        marked = knob in cfg["default_marker_knobs"]
        for m, metric in enumerate(metrics):
            ax = grid[m][k]
            ST.degradation_panel(ax, df, knob=knob, metric=metric, models=shown, show_channels=False,
                                 label_nominal=marked and m == 0, mark_default=marked, annotate_clip=False)
            if k:
                ax.set_ylabel("")
            if m < len(metrics) - 1:
                ax.set_xlabel("")
        schem[k].set_title(str(cfg["knob_titles"][knob]), fontsize=S.FONT_SIZES["title"])
    _legend(bottom, list(grid.flat), int(cfg["legend_ncol"]), extra=[W._pending_proxy(m) for m in pending])
    _letters(cfg, [*schem, *grid.flat])
    return S.save_figure(fig, out_dir, str(cfg["name"]), formats=tuple(cfg["formats"]))


# ---------------------------------------------------------------------------
# Active reconstruction (BED)
# ---------------------------------------------------------------------------
def _bed_run(run_dir: str, device: str | None = None) -> tuple[Any, dict[str, Any]]:
    """A BED run's config object (models moved to ``device`` when given) and its raw resolved config."""
    from .bed_reconstruction import BedReconstructionConfig  # noqa: PLC0415
    from .bed_reconstruction_figures import _on_device  # noqa: PLC0415

    with open(os.path.join(run_dir, "config.yaml"), encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw.pop("resolved", None)
    raw = _on_device(raw, device) if device else copy.deepcopy(raw)
    return BedReconstructionConfig(raw), raw


def _task(cfg: Any, task_id: str) -> Any:
    """One task of a BED run, rebuilt from the data (the run config's builder)."""
    from .bed_reconstruction import build_tasks  # noqa: PLC0415

    found = [t for t in build_tasks(cfg) if t.task_id == task_id]
    if not found:
        raise ValueError(f"task {task_id!r} is not built by this run's config.")
    return found[0]


def resolve_systems(cells: pd.DataFrame, reconstructors: Sequence[str], selection: Mapping[str, Any]) -> pd.DataFrame:
    """The systems drawn for one run: each surrogate on its best own design, then each on the reference designs.

    The best own design is :func:`~pfns4neurostim.analysis.bed_waveform_curves.best_designs` (the rule every BED run's
    config declares), computed over the drawn surrogates only: the comparators (hbMEP curves, observed mean) never
    compete for, or appear among, the drawn systems.

    Args:
        cells: ``tables/cells.csv`` of a run (:data:`_CELL_COLUMNS` and the rule's metric).
        reconstructors: The surrogates drawn, in drawing order.
        selection: ``{metric, lower_is_better, references}``.

    Returns:
        ``reconstructor, design_label, design, acq_type, role`` (``best`` rows in drawing order, then ``reference``
        rows), the same columns whatever the run.

    Raises:
        ValueError: If a drawn surrogate has no own active design, or a reference design is not in the run.
    """
    drawn = [str(r) for r in reconstructors]
    others = sorted(set(cells["reconstructor"].astype(str)) - set(drawn))
    best = best_designs(cells, str(selection["metric"]), bool(selection["lower_is_better"]), exclude=others)
    absent = [r for r in drawn if r not in set(best["reconstructor"])]
    if absent:
        raise ValueError(f"no own active design for {absent}.")
    systems = E2.system_cells(cells, best, [str(r) for r in selection["references"]])
    acq = dict(zip(best["design_label"], best["acq_type"]))
    systems["acq_type"] = [acq.get(lab, lab) for lab in systems["design_label"]]                 # a reference: itself
    systems = systems[systems["reconstructor"].isin(drawn)]
    rank = systems["role"].map({"best": 0, "reference": 1}) * len(drawn) + systems["reconstructor"].map(
        {r: i for i, r in enumerate(drawn)})
    return systems.assign(_rank=rank).sort_values("_rank", kind="stable").drop(columns="_rank").reset_index(drop=True)


def declared_tau(config_path: str | None, readout: str) -> float | None:
    """The E2 threshold a BED experiment config declares (``figures.queries_to_tau.tau``), or None if it declares none.

    Args:
        config_path: The experiment YAML (``configs/experiment/bed_reconstruction_*.yaml``), or None.
        readout: The readout this figure scores; must be the one the config declares.

    Returns:
        ``tau``, or None when the config has no ``queries_to_tau`` block (E2 not declared for that dataset). Also None
        when the block declares a per-task *relative* threshold (``tau_relative_to``, 2026-12-16): the paper reach
        panel draws one absolute tau for all tasks, so it shows the "not declared" placeholder for such a dataset
        instead of a wrong absolute line (relative reach is read from the run's ``tables/e2_*.csv``).

    Raises:
        ValueError: If the declared readout differs from ``readout``.
    """
    if config_path is None:
        return None
    with open(config_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    block = (raw.get("figures") or {}).get("queries_to_tau")
    if not block:
        return None
    if str(block["readout"]) != readout:
        raise ValueError(f"{config_path}: E2 readout {block['readout']!r} is not {readout!r}.")
    if block.get("tau_relative_to") is not None:
        return None
    return float(block["tau"])


def system_series(systems: pd.DataFrame, spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Drawing series of the systems: linestyle and legend text by role (``best`` or ``reference``).

    Args:
        systems: :func:`resolve_systems` output.
        spec: ``{best: {linestyle, legend}, reference: {linestyle, legend}}``; a legend is formatted with ``model`` and
            ``design`` (the design name, e.g. ``random``).

    Returns:
        One ``{reconstructor, design, design_label, reference, linestyle, legend}`` per system, in order.
    """
    out = []
    for row in systems.itertuples():
        block = spec[str(row.role)]
        model = S.model_label(str(row.reconstructor))
        out.append({"reconstructor": str(row.reconstructor), "design": str(row.design),
                    "design_label": str(row.design_label), "reference": row.role == "reference",
                    "linestyle": block["linestyle"], "legend": str(block["legend"]).format(model=model, design=row.design)})
    return out


def reach_by_system(steps: pd.DataFrame, systems: pd.DataFrame, readout: str, tau: float, crossing: str) -> pd.DataFrame:
    """E2 share reached by each query count for every system (censored cells stay in the denominator).

    Args:
        steps: Steps of the run (:data:`~pfns4neurostim.analysis.bed_threshold.CELL_KEYS`, ``n_queries``, ``readout``).
        systems: :func:`resolve_systems` output.
        readout: Per-step score column, higher is better.
        tau: Declared threshold.
        crossing: One of :data:`~pfns4neurostim.analysis.bed_threshold.CROSSINGS`.

    Returns:
        ``reconstructor, design_label, crossing, n_queries, share, n_cells``.

    Raises:
        ValueError: On an unknown ``crossing``.
    """
    if crossing not in E2.CROSSINGS:
        raise ValueError(f"crossing {crossing!r} is not one of {E2.CROSSINGS}.")
    mine = steps.merge(systems[["reconstructor", "design_label"]], on=["reconstructor", "design_label"])
    grid = sorted(int(n) for n in mine["n_queries"].unique())
    reach = E2.reach_share(E2.queries_to_threshold(mine, readout, tau), grid)
    return reach[reach["crossing"] == crossing]


def _draw_recruitment(ax: Any, block: Mapping[str, Any], selection: Mapping[str, Any]) -> None:
    """One 1-D task refitted on each surrogate's best own design at one snapshot (the run's illustration code)."""
    from ..evaluation import reconstruction as rc  # noqa: PLC0415
    from ..visualization import bed_reconstruction as bviz  # noqa: PLC0415
    from . import bed_reconstruction_figures as bf  # noqa: PLC0415

    run = str(block["run"])
    cfg, raw = _bed_run(run, str(block["device"]))
    task = _task(cfg, str(block["task_id"]))
    protected = sorted({int(s) for r in cfg.fixed_rules() for s in rc.fixed_rule_sites(task, r)})
    split = rc.split_task(task, float(raw["held_out"]["fraction"]), cfg.seed, protected)
    tdir = os.path.join(run, "tables")
    cells = pd.read_csv(os.path.join(tdir, "cells.csv"))
    systems = resolve_systems(cells, list(block["reconstructors"]), selection)
    own = systems[systems["role"] == "best"].set_index("reconstructor")["design_label"]          # recon -> label
    sequences = pd.read_csv(os.path.join(tdir, "sequences.csv"))
    steps = pd.read_csv(os.path.join(tdir, "steps.csv"))
    rep = int(block["rep"])
    members = {}
    for recon in block["reconstructors"]:
        mine = cells[(cells["task_id"] == task.task_id) & (cells["rep"] == rep)
                     & (cells["design_label"] == own[recon]) & (cells["reconstructor"] == recon)]
        if mine.empty:
            raise ValueError(f"{run}: no {recon} cell on design {own[recon]!r} for {task.task_id} rep {rep}.")
        label = str(mine["design_label"].iloc[0])
        seq = bf._sequence(task, split, sequences[(sequences["task_id"] == task.task_id) & (sequences["rep"] == rep)
                                                  & (sequences["design_label"] == label)], "active")
        stored = steps[(steps["task_id"] == task.task_id) & (steps["rep"] == rep) & (steps["design_label"] == label)]
        members[recon] = (label, seq, stored)
    snap = bf.resolve_snapshots(next(iter(members.values()))[1], [float(block["snapshot"])])
    ill = bf.build_illustration(cfg, task, split, members, design=str(own.iloc[0]).partition(":")[0], rep=rep, snapshots=snap,
                                coverage=float(block["interval"]), dense_points=int(block["dense_points"]),
                                check_atol=float(block["check_atol"]))
    ill = bviz.as_percent_of_max(ill)
    bviz._panel_1d(ax, ill, ill.snapshots[0], bviz.interval_z(float(block["interval"])))
    ax.set_xlabel(ill.axis_labels[0])
    ax.set_ylabel(ill.response_label)
    ax.set_title(str(block["title"]).format(t=ill.snapshots[0].t, total=len(next(iter(members.values()))[1])),
                 fontsize=S.FONT_SIZES["title"])


def _draw_interactions(axes: Sequence[Any], block: Mapping[str, Any]) -> None:
    """Interaction curves of the truth map and of each surrogate's stored predicted map (``waveform_maps.csv``)."""
    from ..analysis.bed_waveform_curves import map_pair_surfaces  # noqa: PLC0415
    from ..data.bed_tasks import RESPONSE_LABEL_KEY  # noqa: PLC0415

    run = str(block["run"])
    cfg, _ = _bed_run(run)
    task = _task(cfg, str(block["task_id"]))
    maps = pd.read_csv(os.path.join(run, "tables", "waveform_maps.csv"))
    meta = task.meta
    names = (meta.get("subject", ""), meta.get("condition", ""), meta.get("channel", ""))
    panels = [(str(block["truth_title"]), map_pair_surfaces(task.targets(), task.X_sites, task.axes, *names))]
    for recon in block["reconstructors"]:
        part = maps[(maps["task_id"] == task.task_id) & (maps["reconstructor"] == recon)
                    & (maps["rep"] == int(block["rep"]))].sort_values("site")
        if part.empty:
            raise ValueError(f"{run}: waveform_maps.csv has no {recon} map of {task.task_id}.")
        title = str(block["model_title"]).format(model=S.model_label(recon),
                                                 design=str(part["design_label"].iloc[0]).split(":")[0],
                                                 t=int(part["n_queries"].iloc[0]), total=int(part["n_total"].iloc[0]))
        panels.append((title, map_pair_surfaces(part["mean"].to_numpy(float), task.X_sites, task.axes, *names)))
    x_axis, s_axis = str(block["x_axis"]), str(block["series_axis"])
    for i, (ax, (title, pairs)) in enumerate(zip(axes, panels)):
        P.draw_interaction_curves(ax, pairs, x_axis, s_axis, label_levels=i == 0,
                                  level_format=str(block["level_format"]))
        ax.set_title(title, fontsize=S.FONT_SIZES["title"])
        ax.set_xlabel(task.labels.get(x_axis, S.axis_label(x_axis)))
        ax.set_xscale(str(block["x_scale"]))
    axes[0].set_ylabel(task.labels.get(RESPONSE_LABEL_KEY, S.axis_label("bed_response")))
    for ax in axes[1:]:
        ax.sharey(axes[0])
        ax.tick_params(labelleft=False)
    handles, labels = axes[0].get_legend_handles_labels()                              # the levels, labelled once
    axes[-1].legend(handles, labels, title=task.labels.get(s_axis, s_axis), loc="center left",
                    bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=S.FONT_SIZES["annotation"],
                    title_fontsize=S.FONT_SIZES["annotation"], ncol=1, handlelength=1.0, borderaxespad=0.2,
                    labelspacing=0.2)


def render_active_reconstruction(cfg: dict[str, Any], out_dir: str) -> list[str]:
    """*Active reconstruction (BED)*: example curves, then R^2 convergence and E2 per dataset.

    Rows: (1) the recruitment example and the Watson-style interaction curves; (2) R^2 vs queries; (3) E2, the share of
    tasks (x reps) at ``R^2 >= tau`` by each query count, ``tau`` read from the dataset's experiment config (a
    placeholder when it declares none). Rows 2-3 draw each surrogate on its best own design (:func:`resolve_systems`,
    one declared rule) and on the reference designs; the design name is written in the row-2 panel, never in the
    legend. No cross reconstruction (a surrogate on the other's design) is drawn (user, 2026-12-05).

    Args:
        cfg: The config (``recruitment``, ``interactions``, ``datasets`` each ``{run, title, tau_config}``,
            ``best_design`` ``{metric, lower_is_better, references}``, ``convergence`` ``{reconstructors, best,
            reference, design_note, floor}``, ``reach``
            ``{readout, crossing, ylim}``, ``width``, ``height``, ``row_heights``, ``letter_xy``, ``legend_ncol``).
        out_dir: Destination directory.

    Returns:
        Written paths.
    """
    S.apply_style()
    datasets = list(cfg["datasets"])
    conv_cfg, reach_cfg, selection = cfg["convergence"], cfg["reach"], cfg["best_design"]
    readout, metric = str(reach_cfg["readout"]), str(selection["metric"])
    fig = plt.figure(figsize=(S.FIG_WIDTHS[cfg["width"]], float(cfg["height"])), layout=S.LAYOUT_ENGINE)
    rows = fig.subfigures(3, 1, height_ratios=[float(h) for h in cfg["row_heights"]])
    ex = np.atleast_1d(rows[0].subplots(1, 1 + 1 + len(cfg["interactions"]["reconstructors"])))
    _draw_recruitment(ex[0], cfg["recruitment"], selection)
    _draw_interactions(list(ex[1:]), cfg["interactions"])
    conv = np.atleast_1d(rows[1].subplots(1, len(datasets)))
    reach_axes = np.atleast_1d(rows[2].subplots(1, len(datasets)))
    for j, d in enumerate(datasets):
        tables = os.path.join(str(d["run"]), "tables")
        cells = pd.read_csv(os.path.join(tables, "cells.csv"), usecols=lambda c: c in {*_CELL_COLUMNS, metric})
        systems = resolve_systems(cells, list(conv_cfg["reconstructors"]), selection)
        steps = pd.read_csv(os.path.join(tables, "steps.csv"), usecols=[*_STEP_COLUMNS, readout])
        steps = steps[steps["reconstructor"].isin(list(conv_cfg["reconstructors"]))]
        shown = set(zip(systems["reconstructor"], systems["design_label"]))
        drawn = steps[[pair in shown for pair in zip(steps["reconstructor"], steps["design_label"])]]  # the systems
        series = system_series(systems, conv_cfg)
        P.draw_r2_convergence(conv[j], drawn, series, floor=float(conv_cfg["floor"]))
        notes = [(str(r.reconstructor), str(conv_cfg["design_note"]).format(design=r.acq_type))
                 for r in systems[systems["role"] == "best"].itertuples()]
        P.draw_design_note(conv[j], notes)
        conv[j].set_title(str(d["title"]), fontsize=S.FONT_SIZES["title"])
        tau = declared_tau(d["tau_config"], readout)
        if tau is None:
            P.placeholder(reach_axes[j], S.PAPER_TAU_NOT_DECLARED_TEXT)
        else:
            reach = reach_by_system(drawn, systems, readout, tau, str(reach_cfg["crossing"]))
            P.draw_queries_reach(reach_axes[j], reach, series, tau=tau, ylim=reach_cfg["ylim"])
        if j:
            for ax in (conv[j], reach_axes[j]):
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
    _legend(rows[1], conv, int(cfg["legend_ncol"]))
    _letters(cfg, [*ex, *conv, *reach_axes])
    return S.save_figure(fig, out_dir, str(cfg["name"]), formats=tuple(cfg["formats"]))


# ---------------------------------------------------------------------------
# TabPFN-2.5-RC against TabPFN-2.5 on real recruitment curves / Active designs with TabPFN-2.5-RC
# ---------------------------------------------------------------------------
#: Columns of ``steps.csv`` the replay figures read besides the readouts.
_REPLAY_STEP_COLUMNS: tuple[str, ...] = ("task_id", "rep", "design", "design_label", "reconstructor", "n_queries")
#: The two paired metrics of the random-design figure (keys of ``random_design.readouts``).
_PAIRED_METRICS: tuple[str, ...] = ("r2", "nrmse")


def _replay_steps(run_dir: str, readouts: Sequence[str]) -> pd.DataFrame:
    """The columns of a run's ``steps.csv`` the replay figures read (the file is large; nothing else is loaded)."""
    wanted = {*_REPLAY_STEP_COLUMNS, *readouts}
    return pd.read_csv(os.path.join(run_dir, "tables", "steps.csv"), usecols=lambda c: c in wanted)


def _has_rows(steps: pd.DataFrame, reconstructor: str, design: str) -> bool:
    """Whether the run holds ``reconstructor`` rows on ``design`` (the finetuned row appears once it has been run)."""
    return bool(((steps["reconstructor"] == reconstructor) & (steps["design"] == design)).any())


def _note_absent(run_dir: str, reconstructor: str, design: str) -> None:
    """Say, once per run and model, that a model's rows are not in the tables yet (the panel is then a placeholder)."""
    print(f"[paper_figures] {run_dir}: no {reconstructor} rows on design {design!r} yet; its panels are placeholders.",
          flush=True)


def _replay_series(models: Sequence[str], design: str) -> list[dict[str, Any]]:
    """Drawing series of ``models`` on one design (colour and linestyle from the model's style)."""
    return [{"reconstructor": m, "design": design, "linestyle": S.model_style(m).linestyle,
             "legend": S.PAPER_REPLAY_MODEL_LEGEND.format(model=S.model_label(m))} for m in models]


def _render_replay_random(cfg: Mapping[str, Any], out_dir: str) -> list[str]:
    """*TabPFN-2.5-RC against TabPFN-2.5 on real recruitment curves*: four rows by one column per dataset.

    Rows: all-site R^2 against queries and all-site nRMSE against queries (median and IQR over tasks, the read-out window
    shaded); the median paired difference RC minus untouched at the declared query counts with its bootstrap CI (R^2 and
    nRMSE); ELPD against the share of the budget. All on one model-free design (random), so both models reconstruct the
    same queries. A dataset without RC rows draws the untouched model and placeholders.

    Args:
        cfg: The ``finetuned_replay`` config.
        out_dir: Destination directory.

    Returns:
        Written paths.
    """
    blk, rc, base, design = cfg["random_design"], str(cfg["finetuned"]), str(cfg["untouched"]), None
    design = str(blk["design"])
    datasets, readouts = list(cfg["datasets"]), dict(blk["readouts"])
    boot, elpd_blk = blk["bootstrap"], blk["elpd"]
    fig = plt.figure(figsize=(S.FIG_WIDTHS[cfg["width"]], float(blk["height"])), layout=S.LAYOUT_ENGINE)
    rows = fig.subfigures(4, 1, height_ratios=[float(h) for h in blk["row_heights"]])
    axes = [np.atleast_1d(row.subplots(1, len(datasets))) for row in rows]                   # [row][dataset]
    for j, d in enumerate(datasets):
        run = str(d["run"])
        steps = _replay_steps(run, list(readouts.values()))
        have = _has_rows(steps, rc, design)
        if not have:
            _note_absent(run, rc, design)
        series = _replay_series([m for m in (base, rc) if _has_rows(steps, m, design)], design)
        P.draw_convergence(axes[0][j], steps, series, value=readouts["r2"], ylabel=S.axis_label("r2_all_median"),
                           ylim=[float(blk["floor"]), 1.0], window=blk["window"])
        P.draw_convergence(axes[1][j], steps, series, value=readouts["nrmse"],
                           ylabel=S.axis_label("rmse_norm_all_median"), ylim=[0.0, None], window=blk["window"])
        axes[0][j].set_title(str(d["title"]), fontsize=S.FONT_SIZES["title"])
        tables = {m: paired_median_difference(steps, design=design, model=rc, other=base, readout=readouts[m],
                                              query_counts=[int(n) for n in blk["query_counts"]],
                                              n_boot=int(boot["n_boot"]), level=float(boot["level"]),
                                              seed=int(boot["seed"])) for m in _PAIRED_METRICS} if have else {}
        elpd_path = os.path.join(run, "tables", "elpd.csv")
        elpd = pd.read_csv(elpd_path) if os.path.exists(elpd_path) else None
        if have:
            P.draw_paired_median_difference(axes[2][j], tables, model=rc, other=base, level=float(boot["level"]))
        else:
            P.placeholder(axes[2][j], S.PAPER_REPLAY_NO_ROWS_TEXT.format(model=S.model_label(rc)))
        has_elpd = (elpd is not None and rc in set(elpd.loc[elpd["group"] == elpd_blk["group"], "reconstructor"]))
        if has_elpd:
            table = paired_elpd(elpd, rows=[base, rc], snapshots=[float(f) for f in elpd_blk["fractions"]],
                                snapshot_key="frac", group=str(elpd_blk["group"]), n_sem=float(elpd_blk["n_sem"]))
            P.draw_elpd_by_fraction(axes[3][j], table, [base, rc])
        else:
            P.placeholder(axes[3][j], S.PAPER_REPLAY_NO_ROWS_TEXT.format(model=S.model_label(rc)))
        if j:
            axes[0][j].set_ylabel("")
            axes[0][j].tick_params(labelleft=False)                  # the R^2 axis is the same fixed range everywhere
    _legend(rows[1], [*axes[0], *axes[1]], int(cfg["legend_ncol"]))
    _legend(rows[2], list(axes[2]), len(_PAIRED_METRICS))
    _letters(cfg, [ax for row in axes for ax in row])
    return S.save_figure(fig, out_dir, str(blk["name"]), formats=tuple(cfg["formats"]))


def _render_replay_active(cfg: Mapping[str, Any], out_dir: str) -> list[str]:
    """*Active designs with TabPFN-2.5-RC*, one figure per entry of ``active_designs.figures`` (one per criterion).

    Args:
        cfg: The ``finetuned_replay`` config; ``active_designs`` holds the shared settings and ``figures``, a list of
            ``{name, systems}``.
        out_dir: Destination directory.

    Returns:
        Written paths, in the order of ``figures``.
    """
    shared = {k: v for k, v in cfg["active_designs"].items() if k != "figures"}
    written: list[str] = []
    for fig_spec in cfg["active_designs"]["figures"]:
        written += _render_replay_active_one(cfg, {**shared, **fig_spec}, out_dir)
    return written


def _render_replay_active_one(cfg: Mapping[str, Any], blk: Mapping[str, Any], out_dir: str) -> list[str]:
    """One active-design figure: R^2 and nRMSE against queries, E2, and ELPD, one column per dataset.

    Each system of ``blk["systems"]`` is a reconstructor on its OWN design for one criterion (named explicitly, not
    resolved by the best-design rule: the same criterion run by each surrogate), drawn solid; each
    system's reconstructor on the shared reference design (random) is drawn lighter and thinner. Row 3 is E2: the share of
    tasks (x reps) at ``R^2 >= tau`` by each query count, ``tau`` from the dataset's experiment config. Row 4 is the
    held-out log predictive density of the same systems (mean +/- SEM) at ``blk["elpd"]["fractions"]`` of the budget; on
    their own designs the systems are scored on different held-out trials, so no difference between them is tested. A
    system with no rows in a run (not computed yet) is left out of that column, with a printed note.

    Args:
        cfg: The ``finetuned_replay`` config.
        blk: The shared ``active_designs`` settings merged with one ``figures`` entry (``name``, ``systems``).
        out_dir: Destination directory.

    Returns:
        Written paths.
    """
    datasets = list(cfg["datasets"])
    reach_cfg, ref_design = blk["reach"], str(blk["reference_design"])
    readouts = dict(blk["readouts"])
    fig = plt.figure(figsize=(S.FIG_WIDTHS[cfg["width"]], float(blk["height"])), layout=S.LAYOUT_ENGINE)
    rows = fig.subfigures(4, 1, height_ratios=[float(h) for h in blk["row_heights"]])
    axes = [np.atleast_1d(row.subplots(1, len(datasets))) for row in rows]                   # [row][dataset]
    for j, d in enumerate(datasets):
        run = str(d["run"])
        steps = _replay_steps(run, list(readouts.values()))
        series, systems = [], []
        for spec in blk["systems"]:
            recon, design = str(spec["reconstructor"]), str(spec["design"])
            if not _has_rows(steps, recon, design):
                _note_absent(run, recon, design)
                continue
            label = steps.loc[(steps["reconstructor"] == recon) & (steps["design"] == design), "design_label"].unique()
            systems.append({"reconstructor": recon, "design_label": str(label[0]), "design": design})
            series.append({"reconstructor": recon, "design": design, "design_label": str(label[0]), "linestyle": "-",
                           "legend": S.PAPER_REPLAY_ACTIVE_LEGEND.format(model=S.model_label(recon), design=design)})
        for spec in list(systems):                                   # the shared reference of each drawn reconstructor
            recon = spec["reconstructor"]
            if _has_rows(steps, recon, ref_design):
                label = steps.loc[(steps["reconstructor"] == recon) & (steps["design"] == ref_design),
                                  "design_label"].unique()
                systems.append({"reconstructor": recon, "design_label": str(label[0]), "design": ref_design})
                series.append({"reconstructor": recon, "design": ref_design, "design_label": str(label[0]),
                               "linestyle": "-", "reference": True,
                               "legend": S.PAPER_REPLAY_REFERENCE_LEGEND.format(model=S.model_label(recon),
                                                                                design=ref_design)})
        if not systems:                                              # none of this figure's systems is in the run yet
            names = ", ".join(S.model_label(str(spec["reconstructor"])) for spec in blk["systems"])
            for row in axes:
                P.placeholder(row[j], S.PAPER_REPLAY_NO_ROWS_TEXT.format(model=names))
            axes[0][j].set_title(str(d["title"]), fontsize=S.FONT_SIZES["title"])
            continue
        P.draw_convergence(axes[0][j], steps, series, value=readouts["r2"], ylabel=S.axis_label("r2_all_median"),
                           ylim=[float(blk["floor"]), 1.0])
        P.draw_convergence(axes[1][j], steps, series, value=readouts["nrmse"],
                           ylabel=S.axis_label("rmse_norm_all_median"), ylim=[0.0, None])
        axes[0][j].set_title(str(d["title"]), fontsize=S.FONT_SIZES["title"])
        tau = declared_tau(d["tau_config"], str(reach_cfg["readout"]))
        if tau is None:
            P.placeholder(axes[2][j], S.PAPER_TAU_NOT_DECLARED_TEXT)
        else:
            frame = pd.DataFrame(systems)
            drawn = steps.merge(frame[["reconstructor", "design_label"]], on=["reconstructor", "design_label"])
            reach = reach_by_system(drawn, frame, str(reach_cfg["readout"]), tau, str(reach_cfg["crossing"]))
            P.draw_queries_reach(axes[2][j], reach, series, tau=tau, ylim=reach_cfg["ylim"])
        elpd = pd.read_csv(os.path.join(run, "tables", "elpd.csv"))
        P.draw_elpd_by_system(axes[3][j], elpd_by_system(elpd, pd.DataFrame(systems), blk["elpd"]["fractions"]), series)
        if j:
            axes[0][j].set_ylabel("")
            axes[0][j].tick_params(labelleft=False)
            axes[3][j].set_ylabel("")
            axes[2][j].set_ylabel("")
            axes[2][j].tick_params(labelleft=False)                  # E2's share axis is 0-100 % everywhere
    _legend(rows[1], [*axes[0], *axes[1]], int(cfg["legend_ncol"]))
    _letters(cfg, [ax for row in axes for ax in row])
    return S.save_figure(fig, out_dir, str(blk["name"]), formats=tuple(cfg["formats"]))


def render_finetuned_replay(cfg: dict[str, Any], out_dir: str) -> list[str]:
    """*TabPFN-2.5-RC against TabPFN-2.5 on real recruitment curves* and *Active designs with TabPFN-2.5-RC*.

    Two figures from one config (the finetuned model and its untouched base, four real-recruitment datasets): the
    random-design comparison (:func:`_render_replay_random`) and the active designs (:func:`_render_replay_active`).
    Both read the runs' tables only; the finetuned rows may be absent (placeholders, a printed note), so the same
    command re-renders once the runs have been computed.

    Args:
        cfg: The config (``datasets`` each ``{run, title, tau_config}``, ``finetuned``, ``untouched``, ``random_design``,
            ``active_designs``, ``width``, ``letter_xy``, ``legend_ncol``).
        out_dir: Destination directory.

    Returns:
        Written paths.
    """
    S.apply_style()
    return _render_replay_random(cfg, out_dir) + _render_replay_active(cfg, out_dir)


# ---------------------------------------------------------------------------
# hbMEP-style comparison on the hbMEP rat data
# ---------------------------------------------------------------------------
def render_hbmep_style_comparison(cfg: dict[str, Any], out_dir: str) -> list[str]:
    """*hbMEP-style comparison on the hbMEP rat data*: per run, the paper-style ELPD panels and example fits.

    Writes into each run's own ``figures/<preview_dir>/`` (the figures belong to the run, so ``out_dir`` is not used):
    ``<name>_elpd`` (:func:`~pfns4neurostim.visualization.bed_reconstruction.plot_elpd_hbmep_style`) and, under
    ``<examples_dir>/``, the example fits in the hbMEP illustration style at the tasks the declared percentile rule picks
    (:func:`~pfns4neurostim.experiments.bed_reconstruction_figures.select_example_tasks`). The run's own
    ``reconstruction_illustration`` folder is never touched. A model with no rows in the run (the finetuned one, before
    it has been run) is left out, with a printed note. The example fits refit the models on CPU (run the command with
    ``CUDA_VISIBLE_DEVICES`` empty) and the hbMEP comparators need the ``pfns4neurostim-hbmep`` environment.

    Args:
        cfg: The config (``datasets`` each ``{run, title}``, ``preview_dir``, ``examples_dir``, ``elpd``,
            ``illustration``).
        out_dir: Unused.

    Returns:
        Written paths.
    """
    from ..visualization import bed_reconstruction as bviz  # noqa: PLC0415
    from .bed_reconstruction_figures import write_illustrations  # noqa: PLC0415

    S.apply_style()
    written: list[str] = []
    for d in cfg["datasets"]:
        run = str(d["run"])
        tables = os.path.join(run, "tables")
        present = set(pd.read_csv(os.path.join(tables, "cells.csv"), usecols=["reconstructor"])["reconstructor"])
        for model in [*cfg["elpd"]["rows"], *cfg["illustration"]["reconstructors"]]:
            if model not in present:
                print(f"[paper_figures] {run}: no {model} rows yet; left out of the hbMEP-style figures.", flush=True)
        preview = os.path.join(run, "figures", str(cfg["preview_dir"]))
        elpd_blk = cfg["elpd"]
        fig = bviz.plot_elpd_hbmep_style(
            pd.read_csv(os.path.join(tables, "elpd.csv")), rows=[m for m in elpd_blk["rows"] if m in present],
            snapshots=list(elpd_blk["snapshots"]), snapshot_key=str(elpd_blk["snapshot_key"]),
            group=str(elpd_blk["group"]), n_sem=float(elpd_blk["n_sem"]))
        written += S.save_figure(fig, preview, f"{cfg['name']}_elpd", formats=tuple(cfg["formats"]))
        with open(os.path.join(run, "config.yaml"), encoding="utf-8") as fh:
            resolved = yaml.safe_load(fh)
        block = {**cfg["illustration"],
                 "reconstructors": [m for m in cfg["illustration"]["reconstructors"] if m in present]}
        written += write_illustrations(run, resolved, block, tuple(cfg["formats"]),
                                       out_dir=os.path.join(preview, str(cfg["examples_dir"])))
    return written


# ---------------------------------------------------------------------------
# Reconstructions across models
# ---------------------------------------------------------------------------
def render_reconstructions_across_models(cfg: dict[str, Any], out_dir: str) -> list[str]:
    """*Reconstructions across models*: per run, example curves with one panel per model and query count.

    For each dataset, the run's models are refitted on the stored query prefixes of the example tasks the declared
    percentile rule picks and drawn with the ``models`` illustration style
    (:func:`~pfns4neurostim.visualization.bed_reconstruction.plot_reconstruction_illustration_models`). Each dataset entry
    may override keys of the shared ``illustration`` block (its query counts, its model list). The figures go to the
    run's own ``figures/<gallery_dir>/`` (cleared and rewritten); ``reconstruction_illustration`` is never touched. A
    listed model with no rows in the run is left out, with a printed note.

    Args:
        cfg: The config (``datasets`` each ``{run, title}`` plus an optional ``illustration`` override mapping,
            ``gallery_dir``, ``illustration``).
        out_dir: Unused.

    Returns:
        Written paths.

    Raises:
        ValueError: If a dataset override names a key the illustration block does not have.
    """
    from .bed_reconstruction_figures import write_illustrations  # noqa: PLC0415

    S.apply_style()
    written: list[str] = []
    for d in cfg["datasets"]:
        run = str(d["run"])
        override = dict(d.get("illustration") or {})
        unknown = set(override) - set(cfg["illustration"])
        if unknown:
            raise ValueError(f"{run}: illustration override key(s) {sorted(unknown)} are not in the shared block.")
        block = {**cfg["illustration"], **override}
        present = set(pd.read_csv(os.path.join(run, "tables", "cells.csv"), usecols=["reconstructor"])["reconstructor"])
        for model in block["reconstructors"]:
            if model not in present:
                print(f"[paper_figures] {run}: no {model} rows; left out of the reconstruction gallery.", flush=True)
        block["reconstructors"] = [m for m in block["reconstructors"] if m in present]
        with open(os.path.join(run, "config.yaml"), encoding="utf-8") as fh:
            resolved = yaml.safe_load(fh)
        written += write_illustrations(run, resolved, block, tuple(cfg["formats"]),
                                       out_dir=os.path.join(run, "figures", str(cfg["gallery_dir"])))
    return written


# ---------------------------------------------------------------------------
# Drift forecast with fewer stimulations per window
# ---------------------------------------------------------------------------
def render_drift_context_sensitivity(cfg: dict[str, Any], out_dir: str) -> list[str]:
    """*Drift forecast with fewer stimulations per window*: the context-sampling run's figures under the paper name.

    Args:
        cfg: The config (``run``, ``data_root``).
        out_dir: Destination directory.

    Returns:
        Written paths (pooled, then one per animal).
    """
    from .drift_forecast_figures import build_context_sensitivity  # noqa: PLC0415

    return build_context_sensitivity(str(cfg["run"]), out_dir, str(cfg["name"]), tuple(cfg["formats"]),
                                     data_root=cfg["data_root"])


#: kind -> (renderer, the keys its config carries besides :data:`_COMMON_KEYS`).
KINDS: dict[str, tuple[Callable[[dict[str, Any], str], list[str]], frozenset[str]]] = {
    "bo_overview": (render_bo_overview, frozenset({
        "run", "series", "fields", "task", "placeholder", "width", "height", "row_heights", "map_fraction",
        "letter_xy", "legend_ncol"})),
    "bo_grid": (render_bo_grid, frozenset({
        "runs", "row_titles", "series", "fields", "width", "panel_aspect", "letter_xy", "legend_ncol"})),
    "stress_regimes": (render_stress_regimes, frozenset({
        "knobs", "knob_titles", "models", "metrics", "min_snr_db", "default_marker_knobs", "schematic", "width",
        "height", "row_heights", "letter_xy", "legend_ncol"})),
    "active_reconstruction": (render_active_reconstruction, frozenset({
        "recruitment", "interactions", "datasets", "best_design", "convergence", "reach", "width",
        "height", "row_heights", "letter_xy", "legend_ncol"})),
    "finetuned_replay": (render_finetuned_replay, frozenset({
        "datasets", "finetuned", "untouched", "random_design", "active_designs", "width", "letter_xy", "legend_ncol"})),
    "hbmep_style_comparison": (render_hbmep_style_comparison, frozenset({
        "datasets", "preview_dir", "examples_dir", "elpd", "illustration"})),
    "reconstructions_across_models": (render_reconstructions_across_models, frozenset({
        "datasets", "gallery_dir", "illustration"})),
    "drift_context_sensitivity": (render_drift_context_sensitivity, frozenset({"run", "data_root"})),
}


def render(config_path: str, out_dir: str | None = None) -> list[str]:
    """Render the figure a ``configs/paper`` YAML describes.

    Args:
        config_path: The YAML.
        out_dir: Overrides the config's ``out_dir``.

    Returns:
        Written paths.
    """
    cfg = load_paper_config(config_path)
    with S.scaled_fonts(1.0):
        return KINDS[cfg["kind"]][0](cfg, out_dir or str(cfg["out_dir"]))
