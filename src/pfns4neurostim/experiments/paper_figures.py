"""Drafts of the archival-paper figures, each rendered from one ``configs/paper/<title>.yaml`` (no experiment re-run).

Figures are named by title, never by number (research_design section 0 figure plan). A config names its ``kind``:

* ``bo_overview``          -- *NHP exploration and reconstruction*: (A) the user's setup graphic (placeholder), (B) ground
  truth vs each model's posterior mean after ``t`` BO queries on one channel, (C, D) exploration and R^2 curves.
* ``bo_grid``              -- *Spinal and rat-cortical exploration and reconstruction*: one row per dataset, one column
  per BO outcome.
* ``stress_regimes``       -- *NHP stress regimes (in vivo)*: row 1 what each knob does to one real channel, row 2 R^2 and
  row 3 exploration against each knob's x-axis.
* ``recruitment_surrogates`` -- *Surrogates for BED in recruitment curves*: one curve fitted by each model, leave-one-out
  ELPD per dataset (after Tyagi et al. 2025, Fig. 3), R^2 against queries on the shared random design.
* ``hbmep_style_comparison`` -- *hbMEP-style comparison on the hbMEP rat data*: the paper-style ELPD panels and example
  fits at declared percentiles, written into each run's ``figures/<preview_dir>/`` (the run's own figures are untouched).
* ``reconstructions_across_models`` -- *Reconstructions across models*: example curves at declared percentiles, one
  panel per model (columns, in model colours) and query count (rows), written into each run's ``figures/<gallery_dir>/``.
* ``drift_context_sensitivity`` -- *Drift forecast with fewer stimulations per window*: the context-sampling run's own
  figures, under the paper name.

The built workshop items (*Multi-PFN benchmark table*, *How TabPFN updates*) are re-rendered by
``scripts/workshop_figures.py`` from ``configs/paper/workshop_items.yaml``; *Spinal drift* and *Synthetic drift* by
``scripts/drift_tracking_figure.py``.

    python scripts/paper_figures.py --config configs/paper/nhp_exploration_and_reconstruction.yaml
"""
from __future__ import annotations

import glob
import os
from typing import Any, Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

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
def _task(cfg: Any, task_id: str) -> Any:
    """One task of a BED run, rebuilt from the data (the run config's builder)."""
    from .bed_reconstruction import build_tasks  # noqa: PLC0415

    found = [t for t in build_tasks(cfg) if t.task_id == task_id]
    if not found:
        raise ValueError(f"task {task_id!r} is not built by this run's config.")
    return found[0]


def _replay_steps(run: str | Sequence[str], readouts: Sequence[str]) -> pd.DataFrame:
    """The columns of the run(s)' ``steps.csv`` the replay figures read (the file is large; nothing else is loaded)."""
    from .bed_reconstruction_figures import read_run_table  # noqa: PLC0415

    wanted = {*_STEP_COLUMNS, *readouts}
    return read_run_table(run, "steps", usecols=lambda c: c in wanted)


# ---------------------------------------------------------------------------
# Surrogates for BED in recruitment curves
# ---------------------------------------------------------------------------
def per_curve_r2(steps: pd.DataFrame, design: str, readout: str) -> pd.DataFrame:
    """R^2 per curve, model and query count on one design, repetitions averaged.

    Args:
        steps: ``steps.csv`` rows.
        design: The design.
        readout: Step readout column.

    Returns:
        ``task_id, n_queries`` index, one column per reconstructor.
    """
    rows = steps[steps["design"] == design]
    return rows.groupby(["task_id", "n_queries", "reconstructor"])[readout].mean().unstack("reconstructor")


def largest_gap_count(steps: pd.DataFrame, design: str, readout: str, gap: Mapping[str, Any]) -> tuple[int, pd.Series]:
    """The query count with the largest median R^2 gap between two models (median over curves, repetitions averaged).

    Args:
        steps: ``steps.csv`` rows of the example dataset.
        design: The shared design.
        readout: Step readout column.
        gap: ``{model, other, min_queries}``; the gap is ``model - other`` and only counts ``>= min_queries`` compete.

    Returns:
        ``(t, median gap per query count)``; ties go to the smaller count.

    Raises:
        ValueError: If no query count is eligible.
    """
    wide = per_curve_r2(steps, design, readout)
    diff = (wide[str(gap["model"])] - wide[str(gap["other"])]).dropna()
    diff = diff[diff.index.get_level_values("n_queries") >= int(gap["min_queries"])]
    if diff.empty:
        raise ValueError(f"largest_gap_count: no query count >= {gap['min_queries']} holds both models.")
    medians = diff.groupby("n_queries").median()                                             # [Q]
    return int(medians.idxmax()), medians


def read_loo(block: Mapping[str, Any], dataset: str, models: Sequence[str]) -> dict[str, pd.DataFrame]:
    """Pointwise leave-one-out rows of each model on one dataset (``scripts/bed_loo_elpd.py``; shards stacked).

    ``block`` holds ``dir``, ``files`` (model -> file stem) and optionally ``model_dirs`` (model -> its own folder, e.g. one
    checkpoint's).

    Raises:
        FileNotFoundError: If a model has no file.
    """
    out: dict[str, pd.DataFrame] = {}
    for m in models:
        folder = str(dict(block.get("model_dirs") or {}).get(m, block["dir"]))
        stem = os.path.join(folder, dataset, str(dict(block["files"]).get(m, m)))
        paths = [f"{stem}.csv"] if os.path.exists(f"{stem}.csv") else sorted(glob.glob(f"{glob.escape(stem)}.*of*.csv"))
        if not paths:
            raise FileNotFoundError(f"no leave-one-out rows at {stem}*.csv; run scripts/bed_loo_elpd.py.")
        out[m] = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    return out


def loo_models(block: Mapping[str, Any], dataset: str, models: Sequence[str], datasets: Sequence[str]) -> list[str]:
    """The models scored on one dataset: ``block["only"]`` (model -> dataset keys) limits a model to some datasets.

    Raises:
        ValueError: If ``only`` names an unknown model or dataset.
    """
    only = {str(m): [str(k) for k in keys] for m, keys in dict(block.get("only") or {}).items()}
    unknown = (set(only) - set(models)) | {k for keys in only.values() for k in keys if k not in datasets}
    if unknown:
        raise ValueError(f"elpd.only: unknown model(s) or dataset(s) {sorted(unknown)}.")
    return [m for m in models if m not in only or dataset in only[m]]


def _draw_examples(container: Any, axes: Sequence[Any], cfg: Mapping[str, Any], steps: pd.DataFrame,
                   dataset: Mapping[str, Any]) -> None:
    """Row 1: the config's example curve refitted by every model on the same first ``t`` random pulses."""
    from ..evaluation import reconstruction as rc  # noqa: PLC0415
    from . import bed_reconstruction_figures as bf  # noqa: PLC0415
    from .bed_reconstruction import BedReconstructionConfig  # noqa: PLC0415

    blk, design, readout = cfg["examples"], str(cfg["design"]), str(cfg["r2"]["readout"])
    task_id, rep = str(blk["task_id"]), int(blk["rep"])
    t, medians = largest_gap_count(steps, design, readout, blk["gap"])
    run = next(r for r in dataset["runs"] if task_id in set(_replay_steps(r, [])["task_id"]))
    raw = bf.read_run_config(run)
    raw.pop("resolved")
    bed = BedReconstructionConfig(bf._on_device(raw, str(blk["device"])))
    task = _task(bed, task_id)
    split = rc.split_task(task, float(raw["held_out"]["fraction"]), bed.seed, [])
    seqs, stored = (x[(x["task_id"] == task_id) & (x["rep"] == rep) & (x["design_label"] == design)]
                    for x in (bf.read_run_table(run, "sequences"), bf.read_run_table(run, "steps")))
    seq = bf._sequence(task, split, seqs, "active")
    ill = bf.build_illustration(bed, task, split, {m: (design, seq, stored) for m in cfg["models"]}, design=design, rep=rep,
                                snapshots=[t], coverage=float(blk["interval"]), dense_points=int(blk["dense_points"]),
                                check_atol=float(blk["check_atol"]),
                                interval_coverages=np.linspace(0.0, float(blk["interval"]), int(blk["shades"]) + 1)[1:])
    here = steps[(steps["task_id"] == task_id) & (steps["rep"] == rep) & (steps["n_queries"] == t)]
    scores = here.set_index("reconstructor")[readout].to_dict()
    print(f"[paper_figures] example {task_id}, rep {rep}, t = {t} of {len(seq)}; median gap per query count: "
          f"{medians.round(3).to_dict()}", flush=True)
    print(f"[paper_figures] R^2 of the example: { {m: round(v, 3) for m, v in scores.items()} }", flush=True)
    P.draw_recruitment_examples(axes, ill, scores)
    container.suptitle(S.PAPER_RECRUITMENT_NOTE.format(title=dataset["title"], t=t, total=len(seq),
                                                       percent=100.0 * t / len(seq)), fontsize=S.FONT_SIZES["title"])
    container.supxlabel(ill.axis_labels[0], fontsize=S.FONT_SIZES["axis_label"])


def render_recruitment_surrogates(cfg: dict[str, Any], out_dir: str) -> list[str]:
    """*Surrogates for BED in recruitment curves*: example fits, leave-one-out ELPD, R^2 against queries.

    Row 1 has one panel per model, rows 2 and 3 one per dataset. Every rule is in the config header.

    Args:
        cfg: The config.
        out_dir: Destination directory.

    Returns:
        Written paths.
    """
    from ..evaluation.loo_elpd import summarise_loo  # noqa: PLC0415

    S.apply_style()
    models, datasets = [str(m) for m in cfg["models"]], list(cfg["datasets"])
    design, r2 = str(cfg["design"]), cfg["r2"]
    first = {str(m): int(n) for m, n in dict(r2["first_query"]).items()}
    fig = plt.figure(figsize=(S.FIG_WIDTHS[cfg["width"]], float(cfg["height"])), layout=S.LAYOUT_ENGINE)
    rows = fig.subfigures(3, 1, height_ratios=[float(h) for h in cfg["row_heights"]])
    top = np.atleast_1d(rows[0].subplots(1, len(models), sharex=True, sharey=True))
    mid = np.atleast_1d(rows[1].subplots(1, len(datasets)))
    low = np.atleast_1d(rows[2].subplots(1, len(datasets), sharey=True))
    for j, d in enumerate(datasets):
        steps = pd.concat([_replay_steps(r, [str(r2["readout"])]) for r in d["runs"]], ignore_index=True)
        steps = steps[(steps["design"] == design) & steps["reconstructor"].isin(models)]
        if str(d["key"]) == str(cfg["examples"]["dataset"]):
            _draw_examples(rows[0], top, cfg, steps, d)
        scored = loo_models(cfg["elpd"], str(d["key"]), models, [str(x["key"]) for x in datasets])
        table = summarise_loo(read_loo(cfg["elpd"], str(d["key"]), scored), scored)
        print(f"[paper_figures] {d['key']} leave-one-out ELPD\n{table.round(1).to_string(index=False)}", flush=True)
        P.draw_loo_elpd(mid[j], table, order=cfg["elpd"]["order"], title=str(d["title"]), model_labels=j == 0)
        shown = steps[steps["n_queries"] >= steps["reconstructor"].map(first).fillna(0)]
        series = [{"reconstructor": m, "design": design, "linestyle": S.model_style(m).linestyle,
                   "legend": S.PAPER_RECRUITMENT_LEGEND.get(m, S.model_label(m)),
                   "color": S.PAPER_RECRUITMENT_COLORS.get(m, S.model_color(m))} for m in models]
        P.draw_convergence(low[j], shown, series, value=str(r2["readout"]),
                           ylabel=S.axis_label("r2_all_median") if j == 0 else "", ylim=r2["ylim"],
                           band=bool(r2["band"]))
        low[j].set_title(str(d["title"]), fontsize=S.FONT_SIZES["title"])
    handles, labels = mid[0].get_legend_handles_labels()
    rows[1].legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False,
                   title=S.PAPER_LOO_XLABEL, title_fontsize=S.FONT_SIZES["axis_label"])
    _legend(rows[2], list(low), int(cfg["legend_ncol"]))
    _letters(cfg, [top[0], mid[0], low[0]])
    return S.save_figure(fig, out_dir, str(cfg["name"]), formats=tuple(cfg["formats"]))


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
    from .bed_reconstruction_figures import (  # noqa: PLC0415
        read_run_config, read_run_table, run_list, write_illustrations)

    S.apply_style()
    written: list[str] = []
    for d in cfg["datasets"]:
        runs = run_list(d["run"])
        run = runs[0]
        resolved = read_run_config(runs)
        present = set(resolved["reconstructors"])
        for model in [*cfg["elpd"]["rows"], *cfg["illustration"]["reconstructors"]]:
            if model not in present:
                print(f"[paper_figures] {run}: no {model} rows yet; left out of the hbMEP-style figures.", flush=True)
        preview = os.path.join(run, "figures", str(cfg["preview_dir"]))
        elpd_blk = cfg["elpd"]
        fig = bviz.plot_elpd_hbmep_style(
            read_run_table(runs, "elpd"), rows=[m for m in elpd_blk["rows"] if m in present],
            snapshots=list(elpd_blk["snapshots"]), snapshot_key=str(elpd_blk["snapshot_key"]),
            group=str(elpd_blk["group"]), n_sem=float(elpd_blk["n_sem"]))
        written += S.save_figure(fig, preview, f"{cfg['name']}_elpd", formats=tuple(cfg["formats"]))
        block = {**cfg["illustration"],
                 "reconstructors": [m for m in cfg["illustration"]["reconstructors"] if m in present]}
        written += write_illustrations(run, resolved, block, tuple(cfg["formats"]),
                                       out_dir=os.path.join(preview, str(cfg["examples_dir"])), runs=runs)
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
    from .bed_reconstruction_figures import (  # noqa: PLC0415
        read_run_config, run_list, write_illustrations)

    S.apply_style()
    written: list[str] = []
    for d in cfg["datasets"]:
        runs = run_list(d["run"])
        run = runs[0]
        override = dict(d.get("illustration") or {})
        unknown = set(override) - set(cfg["illustration"])
        if unknown:
            raise ValueError(f"{run}: illustration override key(s) {sorted(unknown)} are not in the shared block.")
        block = {**cfg["illustration"], **override}
        resolved = read_run_config(runs)
        present = set(resolved["reconstructors"])
        for model in block["reconstructors"]:
            if model not in present:
                print(f"[paper_figures] {run}: no {model} rows; left out of the reconstruction gallery.", flush=True)
        block["reconstructors"] = [m for m in block["reconstructors"] if m in present]
        written += write_illustrations(run, resolved, block, tuple(cfg["formats"]),
                                       out_dir=os.path.join(run, "figures", str(cfg["gallery_dir"])), runs=runs)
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
        Written paths (one figure: every channel pooled, then one row per animal).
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
    "recruitment_surrogates": (render_recruitment_surrogates, frozenset({
        "models", "design", "examples", "elpd", "r2", "datasets", "width", "height", "row_heights", "letter_xy",
        "legend_ncol"})),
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
