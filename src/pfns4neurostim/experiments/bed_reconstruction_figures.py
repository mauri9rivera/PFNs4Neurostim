"""Refit-based figures of a BED reconstruction run (Hyp D, Step 10): illustrations and the ELPD comparison.

::

    python -m pfns4neurostim bed_reconstruction --config configs/experiment/bed_reconstruction_ninds_apb.yaml --replot

The tables hold readouts, not predictions, so every drawn snapshot **refits** the reconstructors on the first t queries
of a stored design sequence through :func:`~pfns4neurostim.evaluation.reconstruction.fit_prefix` /
:func:`~pfns4neurostim.evaluation.reconstruction.predict_raw` -- the very path :func:`~pfns4neurostim.evaluation.
reconstruction.reconstruct` scores with (same X MinMax, same causal online y scaler, predictions mapped back to raw
units). Everything that defines the refit (task builder and its arguments, data root, held-out fraction, seed, fixed
rules, model parameters, y scaler) is read from the **run's own** ``config.yaml``, except the compute device of the
refits (``device`` of each block: a replot must not compete with GPU lanes; user, 2026-12-01); only the selection of what
to draw may come from the command line's config. Checks fail fast: the rebuilt held-out split equals ``held_out.csv``,
every stored query value equals the rebuilt task's recorded trial, and the refitted all-site nRMSE at every drawn
snapshot equals ``steps.csv`` (within ``check_atol``: refits on another device differ by ~1e-3 of the range); a
reconstructor whose registry version differs from the run's recorded one is refused (G2).

**Illustrations** (``figures.illustration``) write ``<run_dir>/figures/reconstruction_illustration/<design type>/``,
one sub-folder per design type (user, 2026-12-02; was one per design label): the acquisition type of an active design,
the design name of a fixed one. Each figure draws every reconstructor on its OWN design only -- TabPFN-2.5 on ``eig``,
GP-MLL on ``eig_gp`` in ``eig/`` -- and every reconstructor on the shared sequence of a model-free design (random, P1);
the cross cells (one model's queries reconstructed by another) are never drawn. Reconstructors in
:data:`style.BED_ILLUSTRATION_EXCLUDE` (the observed mean) are never drawn. One figure per drawn (task, rep), named
``<task id>__r<rep>`` (a fixed design has no rep suffix; unsafe characters become ``_`` / ``-``), plus
``candidates.csv`` at the top of the folder, the sortable gallery index. Every stale figure under that folder is removed
before a rebuild. Selection: ``designs`` (``all``, or design names / ``name:model`` labels; ``[]`` draws nothing),
``reps``, ``max_tasks`` (first N tasks in run order, null = all), ``snapshots`` (``n_init``, ``mid``, ``budget``, an
integer prefix length, or a fraction in (0, 1] of the sequence length: rounded half up, then raised to the first
scored step; a fixed design is drawn at its full size only), ``reconstructors`` (null = all), ``interval`` (band
coverage, null = none), ``bands_2d``, ``dense_points``, ``check_atol``, ``device`` and ``workers`` (processes, one task
at a time each).

**Optional illustration keys** (user, 2026-12-09; absent = the rendering above, unchanged): ``style`` (``default``, or
``hbmep``: one panel per model and snapshot in the style of the hbMEP paper, queried pulses grey, other pulses pale, a
black mean and a grey band; :func:`~pfns4neurostim.visualization.bed_reconstruction.plot_reconstruction_illustration_hbmep`;
or ``models``: the same grid with each model's mean and band in its own colour and the target as a dashed line,
:func:`~pfns4neurostim.visualization.bed_reconstruction.plot_reconstruction_illustration_models`)
and ``examples`` (the tasks drawn are those at declared percentiles of one reconstructor's final readout on one design and
repetition, :func:`select_example_tasks`; replaces the ``max_tasks`` slice, which must then be null). The ``out_dir``
argument of :func:`write_illustrations` redirects the figures (and the stale-figure clearing) to another folder, so a
preview never touches the run's own illustrations.

**ELPD** (``figures.elpd``, user 2026-12-01, after Tyagi et al. 2025): per active cell and snapshot fraction, the log
density of every recorded trial not used in the fit (:mod:`~pfns4neurostim.evaluation.predictive_density`), stored as
``tables/elpd.csv`` (reused while its model versions, snapshot fractions, floor and density rule match the run) and
drawn as ``figures/elpd.svg``. Rows: ``same`` = model-free active designs (random) reconstructed by every
reconstructor (the same queries: the surrogate alone), ``own`` = each model on its own design (the deployed system).
Keys: ``snapshots`` (fractions), ``designs`` (``deployment``: the two groups; ``random_only``: the ``same`` group),
``device``, ``workers``, ``floor_nats`` (the declared per-trial floor on the range-normalised scale; user,
2026-12-05: constant floor; every row counts the floored trials).

**Waveform curves** (``figures.waveform_curves``, user 2026-12-02; in-house 3-D sweep, SPARC 9 2-D grids since
2026-12-04): the screening views D3 / D4 / D5 rebuilt from each surrogate's predicted map on its best own design, with
the D3 marginal-curve error and target reach over queries (:func:`write_waveform_curves`). A run with several subjects
draws one D3 per subject and D4 / D5 per subject x channel.

**2-D illustration layout** (``figures.illustration.layout_2d``, user 2026-12-04): ``curves`` (response vs the first
axis, one line per level of the second) or ``surfaces`` (the map as heatmaps on the site grid, predicted at the sites).
"""
from __future__ import annotations

import copy
import glob
import hashlib
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..data.bed_tasks import RESPONSE_LABEL_KEY, ReconTask
from ..evaluation import reconstruction as rc
from ..visualization import bed_reconstruction as viz
from ..visualization import style

__all__ = [
    "ILLUSTRATION_DIR",
    "CANDIDATES_FILE",
    "ILLUSTRATION_KEYS",
    "ILLUSTRATION_OPTIONAL_KEYS",
    "ELPD_KEYS",
    "ELPD_TABLE",
    "SNAPSHOT_TOKENS",
    "ALL_DESIGNS",
    "validate_illustration",
    "validate_elpd",
    "validate_examples",
    "select_example_tasks",
    "illustration_file",
    "design_dir",
    "resolve_snapshots",
    "dense_grid",
    "build_illustration",
    "own_design_groups",
    "write_illustrations",
    "write_elpd",
    "joint_elpd_rows",
    "validate_waveform",
    "write_waveform_curves",
]

#: Sub-folder of ``figures/`` holding the illustrations (one sub-folder per design) and their candidates table.
ILLUSTRATION_DIR: str = "reconstruction_illustration"
CANDIDATES_FILE: str = "candidates.csv"
#: Keys of the ``figures.illustration`` block (all required).
ILLUSTRATION_KEYS: frozenset[str] = frozenset({
    "designs", "reps", "max_tasks", "snapshots", "reconstructors", "interval", "bands_2d", "layout_2d",
    "dense_points", "check_atol", "device", "workers"})
#: Keys of the ``figures.illustration`` block that may be absent (absent = the default style, the ``max_tasks`` slice).
ILLUSTRATION_OPTIONAL_KEYS: frozenset[str] = frozenset({"style", "examples"})
#: Illustration styles drawn as one panel per (snapshot, model) -> their figure function; any other style is the
#: multi-model overlay. Both need a predictive band (``interval``).
_GRID_STYLES: dict[str, Any] = {"hbmep": viz.plot_reconstruction_illustration_hbmep,
                                "models": viz.plot_reconstruction_illustration_models}
#: Keys of the ``figures.elpd`` block (all required).
ELPD_KEYS: frozenset[str] = frozenset({"snapshots", "designs", "device", "workers", "floor_nats"})
#: The ELPD design selections.
ELPD_DESIGNS: tuple[str, ...] = ("deployment", "random_only")
#: The derived ELPD table under ``tables/``.
ELPD_TABLE: str = "elpd.csv"
#: Named snapshot rules (anything else must be an integer prefix length or a fraction in (0, 1]).
SNAPSHOT_TOKENS: tuple[str, ...] = ("n_init", "mid", "budget")
#: ``figures.illustration.designs`` value that selects every design of the run.
ALL_DESIGNS: str = "all"
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _is_fraction(rule: Any) -> bool:
    """A float snapshot rule in (0, 1] (a fraction of the sequence length)."""
    return isinstance(rule, float) and 0.0 < rule <= 1.0


def _check_device_workers(block: Mapping[str, Any], name: str, where: str) -> None:
    if not isinstance(block["device"], str) or not block["device"]:
        raise ValueError(f"{where}: figures.{name}.device must be a device string (e.g. cpu).")
    if not isinstance(block["workers"], int) or block["workers"] < 1:
        raise ValueError(f"{where}: figures.{name}.workers must be an integer >= 1.")


def validate_illustration(block: Mapping[str, Any], designs: Sequence[Mapping[str, Any]],
                          reconstructors: Sequence[str], where: str) -> None:
    """Check a ``figures.illustration`` block against the run's designs and reconstructors.

    Args:
        block: The block.
        designs: The config's design blocks (all of them, run or not).
        reconstructors: The config's reconstructors.
        where: Config path, for the messages.

    Raises:
        ValueError: On a missing / unknown key, an unknown design / label / reconstructor, a bad snapshot rule, an
            interval outside (0, 1), fewer than two dense points, a negative tolerance, a bad device or worker count.
    """
    if not isinstance(block, Mapping):
        raise ValueError(f"{where}: figures.illustration must be a mapping.")
    unknown = set(block) - ILLUSTRATION_KEYS - ILLUSTRATION_OPTIONAL_KEYS
    missing = ILLUSTRATION_KEYS - set(block)
    if unknown or missing:
        raise ValueError(f"{where}: figures.illustration unknown key(s) {sorted(unknown)}, missing {sorted(missing)}.")
    if block.get("style", "default") not in style.BED_ILLUSTRATION_STYLES:
        raise ValueError(f"{where}: figures.illustration.style must be one of {list(style.BED_ILLUSTRATION_STYLES)}.")
    if block.get("style") in _GRID_STYLES and block["interval"] is None:
        raise ValueError(f"{where}: figures.illustration.style {block['style']} draws a predictive band; set interval.")
    if block.get("examples") is not None:
        validate_examples(block["examples"], designs, reconstructors, where)
        if block["max_tasks"] is not None:
            raise ValueError(f"{where}: figures.illustration.examples selects the tasks; max_tasks must be null.")
    if block["designs"] != ALL_DESIGNS:
        known = {str(d["name"]) for d in designs}
        known |= {f"{d['name']}:{m}" for d in designs if d.get("kind") == "active" for m in (d.get("models") or [])}
        bad = [d for d in (block["designs"] or []) if str(d) not in known]
        if bad:
            raise ValueError(f"{where}: figures.illustration.designs {bad} are neither design names nor labels "
                             f"({sorted(known)}) nor {ALL_DESIGNS!r}.")
    if not all(isinstance(r, int) and r >= 0 for r in (block["reps"] or [])):
        raise ValueError(f"{where}: figures.illustration.reps must be a list of non-negative integers.")
    if block["max_tasks"] is not None and int(block["max_tasks"]) < 1:
        raise ValueError(f"{where}: figures.illustration.max_tasks must be >= 1 or null.")
    snaps = list(block["snapshots"] or [])
    ok = [s in SNAPSHOT_TOKENS or (isinstance(s, int) and not isinstance(s, bool) and s >= 1) or _is_fraction(s)
          for s in snaps]
    if not snaps or not all(ok):
        raise ValueError(f"{where}: figures.illustration.snapshots must list {list(SNAPSHOT_TOKENS)}, integers >= 1 "
                         "or fractions in (0, 1].")
    recons = block["reconstructors"]
    if recons is not None and not set(recons) <= set(reconstructors):
        raise ValueError(f"{where}: figures.illustration.reconstructors {recons} not a subset of {list(reconstructors)}.")
    if block["interval"] is not None and not 0.0 < float(block["interval"]) < 1.0:
        raise ValueError(f"{where}: figures.illustration.interval must be in (0, 1) or null.")
    if not isinstance(block["bands_2d"], bool):
        raise ValueError(f"{where}: figures.illustration.bands_2d must be a boolean.")
    if block["layout_2d"] not in style.BED_ILLUSTRATION_LAYOUTS:
        raise ValueError(f"{where}: figures.illustration.layout_2d must be one of {list(style.BED_ILLUSTRATION_LAYOUTS)}.")
    if int(block["dense_points"]) < 2 or float(block["check_atol"]) < 0.0:
        raise ValueError(f"{where}: figures.illustration needs dense_points >= 2 and check_atol >= 0.")
    _check_device_workers(block, "illustration", where)


def validate_examples(block: Mapping[str, Any], designs: Sequence[Mapping[str, Any]], reconstructors: Sequence[str],
                      where: str) -> None:
    """Check a ``figures.illustration.examples`` block (the example-task rule of :func:`select_example_tasks`).

    Args:
        block: The block: ``design_label``, ``reconstructor``, ``rep``, ``readout``, ``percentiles``.
        designs: The config's design blocks.
        reconstructors: The config's reconstructors.
        where: Config path, for the messages.

    Raises:
        ValueError: On a missing / unknown key, a design label or reconstructor the run does not declare, a negative
            repetition, an empty readout name or percentiles that are not distinct numbers in [0, 100].
    """
    if not isinstance(block, Mapping):
        raise ValueError(f"{where}: figures.illustration.examples must be a mapping or null.")
    unknown, missing = set(block) - set(style.BED_EXAMPLE_KEYS), set(style.BED_EXAMPLE_KEYS) - set(block)
    if unknown or missing:
        raise ValueError(f"{where}: figures.illustration.examples unknown key(s) {sorted(unknown)}, "
                         f"missing {sorted(missing)}.")
    labels = {str(d["name"]) for d in designs}
    labels |= {f"{d['name']}:{m}" for d in designs if d.get("kind") == "active" for m in (d.get("models") or [])}
    if str(block["design_label"]) not in labels:
        raise ValueError(f"{where}: figures.illustration.examples.design_label {block['design_label']!r} is not a "
                         f"design name or label ({sorted(labels)}).")
    if block["reconstructor"] not in set(reconstructors):
        raise ValueError(f"{where}: figures.illustration.examples.reconstructor {block['reconstructor']!r} is not "
                         f"one of {list(reconstructors)}.")
    if isinstance(block["rep"], bool) or not isinstance(block["rep"], int) or block["rep"] < 0:
        raise ValueError(f"{where}: figures.illustration.examples.rep must be a non-negative integer.")
    if not isinstance(block["readout"], str) or not block["readout"]:
        raise ValueError(f"{where}: figures.illustration.examples.readout must be a cells.csv column name.")
    pct = list(block["percentiles"] or [])
    if (not pct or any(isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= float(p) <= 100.0
                       for p in pct) or len(set(pct)) != len(pct)):
        raise ValueError(f"{where}: figures.illustration.examples.percentiles must be distinct numbers in [0, 100].")


def select_example_tasks(cells: pd.DataFrame, examples: Mapping[str, Any]) -> pd.DataFrame:
    """The example tasks of a run: those at declared percentiles of one reconstructor's readout on one design.

    The rule is fixed before anything is plotted. For ``examples`` = ``{design_label, reconstructor, rep, readout,
    percentiles}``: take that reconstructor's ``readout`` (a ``cells.csv`` column, one value per task at the given
    repetition) on that design; for each percentile ``q`` (``numpy.percentile``, linear interpolation) pick the task whose
    value is nearest to it. A task already chosen for an earlier percentile is skipped, the next nearest taking its place;
    ties go to the lexicographically smaller task id, so the selection is deterministic.

    Args:
        cells: ``tables/cells.csv`` of a run.
        examples: The rule (see :func:`validate_examples`).

    Returns:
        One row per percentile, in the declared order: ``percentile``, ``task_id``, ``value`` (the task's readout),
        ``target`` (the percentile of the readout over tasks).

    Raises:
        ValueError: If the rule's column is absent, it selects no task, a task has a non-finite value, or there are fewer
            tasks than percentiles.
    """
    readout = str(examples["readout"])
    if readout not in cells.columns:
        raise ValueError(f"examples.readout {readout!r} is not a column of the cells table.")
    mine = cells[(cells["design_label"].astype(str) == str(examples["design_label"]))
                 & (cells["reconstructor"].astype(str) == str(examples["reconstructor"]))
                 & (cells["rep"].astype(int) == int(examples["rep"]))]
    if mine.empty:
        raise ValueError(f"no cell of {examples['reconstructor']} on design {examples['design_label']!r} at rep "
                         f"{examples['rep']} to select example tasks from.")
    per_task = mine.groupby("task_id")[readout].mean().sort_index()           # one value per task
    values = per_task.to_numpy(dtype=float)                                     # [n_tasks]
    if not np.isfinite(values).all():
        raise ValueError(f"examples.readout {readout!r} has non-finite values on the selecting cells.")
    pct = [float(p) for p in examples["percentiles"]]
    if len(per_task) < len(pct):
        raise ValueError(f"{len(per_task)} task(s) cannot give {len(pct)} distinct example tasks.")
    taken: set[str] = set()
    out: list[dict[str, Any]] = []
    for q in pct:
        target = float(np.percentile(values, q))
        order = np.lexsort((np.arange(len(values)), np.abs(values - target)))   # nearest first; ties: task-id order
        pick = next(i for i in order if str(per_task.index[i]) not in taken)
        taken.add(str(per_task.index[pick]))
        out.append({"percentile": q, "task_id": str(per_task.index[pick]), "value": float(values[pick]),
                    "target": target})
    return pd.DataFrame(out)


def validate_elpd(block: Mapping[str, Any] | None, where: str) -> None:
    """Check a ``figures.elpd`` block (``None`` = no ELPD figure).

    Raises:
        ValueError: On a missing / unknown key, a snapshot outside (0, 1], an unknown design selection, a non-finite
            ``floor_nats``, a bad device or worker count.
    """
    if block is None:
        return
    if not isinstance(block, Mapping):
        raise ValueError(f"{where}: figures.elpd must be a mapping or null.")
    unknown, missing = set(block) - ELPD_KEYS, ELPD_KEYS - set(block)
    if unknown or missing:
        raise ValueError(f"{where}: figures.elpd unknown key(s) {sorted(unknown)}, missing {sorted(missing)}.")
    snaps = list(block["snapshots"] or [])
    if not snaps or not all(_is_fraction(float(s)) for s in snaps):
        raise ValueError(f"{where}: figures.elpd.snapshots must list fractions in (0, 1].")
    if block["designs"] not in ELPD_DESIGNS:
        raise ValueError(f"{where}: figures.elpd.designs must be one of {list(ELPD_DESIGNS)}.")
    floor = block["floor_nats"]
    if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not np.isfinite(float(floor)):
        raise ValueError(f"{where}: figures.elpd.floor_nats must be a finite number (nats, range-normalised scale).")
    _check_device_workers(block, "elpd", where)


def design_dir(design: str) -> str:
    """Folder of one design type's illustrations: its name with unsafe characters (``:`` included) replaced."""
    return style.BED_ILLUSTRATION_DESIGN_DIR.format(design=_UNSAFE.sub("-", design))


def illustration_file(task_id: str, rep: int) -> str:
    """File stem of one illustration inside its design folder: ``<task id>__r<rep>`` (no suffix for a fixed design)."""
    stem = _UNSAFE.sub("_", task_id).strip("_")
    return stem if int(rep) < 0 else f"{stem}__r{int(rep)}"


def resolve_snapshots(seq: rc.QuerySequence, rules: Sequence[Any]) -> list[int]:
    """Prefix lengths to draw: the declared rules resolved on this sequence, deduplicated, ascending.

    A fraction ``f`` gives ``floor(f * T + 0.5)`` (T = sequence length), raised to the first scored step and then to
    the next scored step at or above it.

    Args:
        seq: The design sequence.
        rules: Entries of :data:`SNAPSHOT_TOKENS`, integer prefix lengths, or fractions in (0, 1].

    Returns:
        Prefix lengths, each a scored step of the sequence (a fixed design: its full size only).

    Raises:
        ValueError: If an integer rule is not a scored step of the sequence.
    """
    steps = seq.eval_steps()
    if seq.kind == "fixed":
        return [len(seq)]
    first, last = steps[0], len(seq)
    named = {"n_init": first, "mid": int(round(0.5 * (first + last))), "budget": last}
    out: set[int] = set()
    for rule in rules:
        if _is_fraction(rule):
            t = max(first, int(math.floor(float(rule) * last + 0.5)))
            t = next(s for s in steps if s >= t)
        else:
            t = named[rule] if rule in named else int(rule)
            if t not in steps:
                raise ValueError(f"snapshot {rule!r} -> t={t} is not a scored step ({steps[0]}..{steps[-1]}).")
        out.add(t)
    return sorted(out)


def dense_grid(task: ReconTask, n_points: int) -> np.ndarray:
    """Dense prediction grid in raw units: ``n_points`` along ``axes[0]`` (its min to max), at every level of ``axes[1]``.

    Args:
        task: The task (1 or 2 axes).
        n_points: Points per curve.

    Returns:
        Coordinates, shape [n_points, 1] (1-D) or [L * n_points, 2] (2-D, level-major).

    Raises:
        NotImplementedError: For more than two axes.
    """
    X = np.asarray(task.X_sites, dtype=np.float64)                    # [S, D]
    if X.shape[1] > 2:
        raise NotImplementedError(f"{task.task_id}: illustrations draw 1-D and 2-D tasks only ({task.axes}).")
    x = np.linspace(X[:, 0].min(), X[:, 0].max(), int(n_points))      # [G0]
    if X.shape[1] == 1:
        return x[:, None]                                             # [G0, 1]
    levels = np.unique(X[:, 1])                                       # [L]
    return np.column_stack([np.tile(x, levels.size), np.repeat(levels, x.size)])   # [L * G0, 2]


def _fallback(surrogate: Any) -> bool:
    """Whether the last fit fell back (any ``*_fallback`` fit diagnostic > 0, e.g. the Boltzmann comparator's)."""
    diagnostics = getattr(surrogate, "fit_diagnostics", None)
    if not callable(diagnostics):
        return False
    return any(k.endswith("fallback") and float(v) > 0.0 for k, v in diagnostics().items())


def build_illustration(
    cfg: Any,
    task: ReconTask,
    split: rc.TaskSplit,
    members: Mapping[str, tuple[str, rc.QuerySequence, pd.DataFrame]],
    *,
    design: str,
    rep: int,
    snapshots: Sequence[int],
    coverage: float | None,
    dense_points: int,
    check_atol: float,
    layout_2d: str = "curves",
) -> viz.ReconIllustration:
    """Refit every reconstructor on its own design sequence at every snapshot and collect what one illustration draws.

    Args:
        cfg: The run's :class:`~pfns4neurostim.experiments.bed_reconstruction.BedReconstructionConfig`.
        task: The rebuilt task.
        split: Its held-out split.
        members: Per reconstructor (drawing order): its design label, its stored design sequence (values from the
            rebuilt task) and the ``steps.csv`` rows of (task, rep, that label) -- the scored all-site nRMSE per
            reconstructor and t.
        design: Design type (the figure's folder and title).
        rep: Repetition (-1 for a fixed design).
        snapshots: Prefix lengths (scored steps of every member's sequence).
        coverage: Band coverage, or None.
        dense_points: Points per curve of the dense grid.
        check_atol: Tolerance of the refit-vs-stored check.
        layout_2d: 2-D layout (:data:`style.BED_ILLUSTRATION_LAYOUTS`); ``surfaces`` predicts at the sites instead of
            on the dense grid.

    Returns:
        The illustration data.

    Raises:
        RuntimeError: If a refitted all-site nRMSE differs from the stored one by more than ``check_atol``.
    """
    from .bed_reconstruction import _build  # noqa: PLC0415 - avoids an import cycle with the runner

    online_y = str(cfg.raw["online_y_scaler"])
    X_unit = rc.unit_sites(task)                                      # [S, D]
    surfaces = layout_2d == "surfaces" and len(task.axes) == 2
    X_dense = (np.asarray(task.X_sites, dtype=np.float64) if surfaces   # [S, D]: the map at the sites
               else dense_grid(task, dense_points))                   # [G, D]
    X_dense_unit = rc.to_unit(task, X_dense)                          # [G, D]
    targets = task.targets()                                          # [S]
    scale = float(np.ptp(targets))
    reconstructors = list(members)
    sites = {r: np.asarray(members[r][1].site_indices, dtype=int) for r in reconstructors}   # [T] each
    snaps: list[viz.ReconSnapshot] = []
    for t in snapshots:
        mean, std, rmse, fell_back = {}, {}, {}, {}
        for recon in reconstructors:
            design_label, seq, stored = members[recon]
            eval_sites, parts = rc.eval_batch(split, sites[recon][:t])   # [S], the batch reconstruct predicts
            surrogate = _build(cfg, recon)
            scaler = rc.fit_prefix(task, seq, t, surrogate, online_y)
            m_eval, _ = rc.predict_raw(task, surrogate, scaler, X_unit[eval_sites], t)   # [S]
            scored = parts[rc.PRIMARY_SITE_SET]
            err = m_eval[scored] - targets[eval_sites[scored]]
            rmse[recon] = float(np.sqrt(np.mean(err ** 2)) / scale)
            row = stored[(stored["reconstructor"] == recon) & (stored["n_queries"] == t)]
            if row.empty:
                raise RuntimeError(f"{task.task_id} {design_label} rep={rep}: steps.csv has no {recon} row at t={t}.")
            want = float(row[f"rmse_norm_{rc.PRIMARY_SITE_SET}"].iloc[0])
            if not np.isclose(rmse[recon], want, rtol=0.0, atol=check_atol):
                raise RuntimeError(f"{task.task_id} {design_label} rep={rep} {recon} t={t}: refitted nRMSE "
                                   f"{rmse[recon]!r} differs from the stored {want!r} (atol {check_atol}).")
            mean[recon], std[recon] = rc.predict_raw(task, surrogate, scaler, X_dense_unit, t)   # [G], [G]
            fell_back[recon] = _fallback(surrogate)
        snaps.append(viz.ReconSnapshot(int(t), mean, std, rmse, fell_back))
    labels = [task.labels.get(a, style.axis_label(a)) for a in task.axes]
    return viz.ReconIllustration(
        task_id=task.task_id, meta=dict(task.meta), design=design, rep=int(rep), axes=tuple(task.axes),
        axis_labels=tuple(labels), response_label=task.labels.get(RESPONSE_LABEL_KEY, style.axis_label("bed_response")),
        X_sites=np.asarray(task.X_sites, dtype=np.float64), trials=tuple(task.trials), targets=targets,
        held_out=split.held_out, query_sites=sites,
        query_values={r: np.asarray(members[r][1].values, dtype=np.float64) for r in reconstructors},
        X_dense=X_dense, snapshots=tuple(snaps), reconstructors=tuple(reconstructors), coverage=coverage,
        online_y=online_y, layout_2d=layout_2d)


def _sequence(task: ReconTask, split: rc.TaskSplit, rows: pd.DataFrame, kind: str) -> rc.QuerySequence:
    """Rebuild a stored sequence from its ``sequences.csv`` rows, checking every value against the task's trials."""
    rows = rows.sort_values("query")
    sites = rows["site"].to_numpy(dtype=int)                          # [T]
    trials = rows["trial"].to_numpy(dtype=int)                        # [T]
    values = np.array([float(task.trials[s][k]) for s, k in zip(sites, trials)])   # [T]
    if not np.allclose(values, rows["value"].to_numpy(dtype=float), rtol=1e-12, atol=0.0):
        raise RuntimeError(f"{task.task_id}: the rebuilt task's trials differ from the stored query values; the data "
                           "changed since the run.")
    position = {int(s): i for i, s in enumerate(split.pool)}
    return rc.QuerySequence(kind=kind, n_init=int(rows["is_init"].sum()) if kind == "active" else 0,
                            pool_indices=[position[int(s)] for s in sites], site_indices=[int(s) for s in sites],
                            trial_indices=[int(k) for k in trials], values=[float(v) for v in values])


def _selected(cells: pd.DataFrame, block: Mapping[str, Any], task_order: Sequence[str]) -> pd.DataFrame:
    """The (task, rep, design label, kind, design type, design model) combinations the block selects, in run order.

    The design type is the acquisition type of an active design (``acq_type``; the design name when the column is
    absent) and the design name of a fixed one; the design model is empty for a model-free design.
    """
    cells = cells.copy()
    acq = cells["acq_type"] if "acq_type" in cells.columns else cells["design"]
    cells["design_type"] = np.where(cells["design_kind"] == "active", acq.astype(str), cells["design"].astype(str))
    model = cells["design_model"] if "design_model" in cells.columns else pd.Series(np.nan, index=cells.index)
    cells["design_model"] = model.where(model.notna() & (model.astype(str) != ""), "")
    combos = cells[["task_id", "rep", "design", "design_label", "design_kind", "design_type",
                    "design_model"]].drop_duplicates()
    if block["designs"] != ALL_DESIGNS:
        wanted = {str(d) for d in (block["designs"] or [])}
        combos = combos[combos["design"].astype(str).isin(wanted) | combos["design_label"].astype(str).isin(wanted)]
    reps = {int(r) for r in (block["reps"] or [])}
    combos = combos[(combos["design_kind"] == "fixed") | combos["rep"].astype(int).isin(reps)]
    tasks = [t for t in task_order if t in set(combos["task_id"])]
    if block.get("examples") is not None:                    # the declared percentile rule replaces the slice
        chosen = list(select_example_tasks(cells, block["examples"])["task_id"])
        tasks = [t for t in chosen if t in set(combos["task_id"])]
    elif block["max_tasks"] is not None:
        tasks = tasks[: int(block["max_tasks"])]
    rank = {t: i for i, t in enumerate(tasks)}
    combos = combos[combos["task_id"].isin(tasks)].copy()
    combos["_rank"] = combos["task_id"].map(rank)
    return combos.sort_values(["_rank", "design_type", "rep", "design_label"]).drop(columns="_rank")


def own_design_groups(combos: pd.DataFrame, recons: Sequence[str]) -> list[dict[str, Any]]:
    """One illustration per (task, rep, design type): every reconstructor on its own design (user, 2026-12-02).

    A model design (``design_model`` set) contributes its own model only, when that model is drawn; a model-free
    design contributes every drawn reconstructor (they share its sequence). Cross cells are never drawn.

    Args:
        combos: :func:`_selected` rows.
        recons: Reconstructors to draw, in drawing order.

    Returns:
        Per group: ``task_id``, ``rep``, ``design`` (type), ``design_kind`` and ``members`` (reconstructor -> design
        label, in ``recons`` order); groups with no drawn reconstructor are skipped.

    Raises:
        ValueError: If a reconstructor has two own designs of one type in one (task, rep).
    """
    out: list[dict[str, Any]] = []
    for (task_id, rep, design), g in combos.groupby(["task_id", "rep", "design_type"], sort=False):
        members: dict[str, str] = {}
        for c in g.to_dict("records"):
            owners = [r for r in recons if r == c["design_model"]] if c["design_model"] else list(recons)
            for r in owners:
                if r in members:
                    raise ValueError(f"{task_id} rep={rep} {design}: {r} has two own designs "
                                     f"({members[r]}, {c['design_label']}).")
                members[r] = str(c["design_label"])
        if members:
            out.append({"task_id": task_id, "rep": int(rep), "design": str(design),
                        "design_kind": str(g["design_kind"].iloc[0]),
                        "members": {r: members[r] for r in recons if r in members}})
    return out


def _on_device(raw: Mapping[str, Any], device: str) -> dict[str, Any]:
    """Copy of a run config whose models all run on ``device`` (refits only; the cells' identities are not touched)."""
    out = copy.deepcopy(dict(raw))
    out["device"] = device
    out["model_params"] = {m: {**dict(p or {}), "device": device} for m, p in (out.get("model_params") or {}).items()}
    return out


# --- worker-side state: one build of the run's tasks per process --------------------------------------------------
_WORKER: dict[str, Any] = {}


def _worker_init(raw: dict[str, Any], task_ids: Sequence[str], tables: dict[str, pd.DataFrame]) -> None:
    """Build the config, the selected tasks and their splits once per worker process."""
    from .bed_reconstruction import BedReconstructionConfig, build_tasks  # noqa: PLC0415

    import torch  # noqa: PLC0415
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // max(1, int(raw.get("_workers", 1)))))
    cfg = BedReconstructionConfig(raw)
    wanted = set(task_ids)
    tasks = {t.task_id: t for t in build_tasks(cfg) if t.task_id in wanted}
    splits = {}
    for tid, task in tasks.items():
        protected = sorted({int(s) for r in cfg.fixed_rules() for s in rc.fixed_rule_sites(task, r)})
        splits[tid] = rc.split_task(task, float(raw["held_out"]["fraction"]), cfg.seed, protected)
    _WORKER.update(cfg=cfg, tasks=tasks, splits=splits, **tables)


def _map(fn: Any, jobs: Sequence[Any], raw: dict[str, Any], task_ids: Sequence[str],
         tables: dict[str, pd.DataFrame], workers: int) -> list[Any]:
    """Run ``fn`` over ``jobs`` in ``workers`` processes (in this process when 1), results in job order."""
    raw = {**raw, "_workers": int(workers)}
    if int(workers) <= 1:
        _worker_init(raw, task_ids, tables)
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=int(workers), initializer=_worker_init,
                             initargs=(raw, list(task_ids), tables)) as pool:
        return list(pool.map(fn, jobs))


def _check_split(task_id: str, held: pd.DataFrame) -> None:
    stored_held = np.sort(held.loc[held["task_id"] == task_id, "site"].to_numpy(dtype=int))
    if not np.array_equal(stored_held, _WORKER["splits"][task_id].held_out):
        raise RuntimeError(f"{task_id}: the rebuilt held-out split differs from held_out.csv.")


def _illustrate_task(job: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    """Worker: every selected (design type, rep) illustration of one task, each model on its own design."""
    cfg, task_id = _WORKER["cfg"], job["task_id"]
    task, split = _WORKER["tasks"][task_id], _WORKER["splits"][task_id]
    cells, steps, sequences = _WORKER["cells"], _WORKER["steps"], _WORKER["sequences"]
    _check_split(task_id, _WORKER["held"])
    written: list[str] = []
    rows_out: list[dict[str, Any]] = []
    for grp in job["groups"]:
        rep_mask = (sequences["task_id"] == task_id) & (sequences["rep"] == grp["rep"])
        members: dict[str, tuple[str, rc.QuerySequence, pd.DataFrame]] = {}
        snap_sets: dict[str, list[int]] = {}
        for recon, label in grp["members"].items():
            seq = _sequence(task, split, sequences[rep_mask & (sequences["design_label"] == label)],
                            grp["design_kind"])
            stored = steps[(steps["task_id"] == task_id) & (steps["rep"] == grp["rep"])
                           & (steps["design_label"] == label)]
            members[recon] = (label, seq, stored)
            snap_sets[recon] = resolve_snapshots(seq, job["snapshots"])
        snaps = next(iter(snap_sets.values()))
        if any(s != snaps for s in snap_sets.values()):
            raise RuntimeError(f"{task_id} rep={grp['rep']} {grp['design']}: the own designs resolve to different "
                               f"snapshots ({snap_sets}); one figure needs one set.")
        band = job["coverage"] if (len(task.axes) == 1 or job["bands_2d"]) else None
        ill = build_illustration(cfg, task, split, members, design=grp["design"], rep=grp["rep"], snapshots=snaps,
                                 coverage=band, dense_points=job["dense_points"], check_atol=job["check_atol"],
                                 layout_2d=job["layout_2d"])
        sub = design_dir(grp["design"])
        stem = illustration_file(task_id, grp["rep"])
        draw = _GRID_STYLES.get(job["style"], viz.plot_reconstruction_illustration)
        written += style.save_figure(draw(ill), os.path.join(job["idir"], sub), stem, formats=job["formats"])
        row: dict[str, Any] = {"task_id": task_id, "design": grp["design"], "rep": grp["rep"],
                               "design_kind": grp["design_kind"], **dict(task.meta), "n_sites": task.n_sites,
                               "n_heldout": int(split.held_out.size),
                               "n_queries": max(len(m[1]) for m in members.values()),
                               "target_range": float(np.ptp(task.targets())),
                               "snapshots": ",".join(str(t) for t in snaps)}
        for r, (label, _, _) in members.items():
            mine = cells[(cells["task_id"] == task_id) & (cells["rep"] == grp["rep"])
                         & (cells["design_label"] == label) & (cells["reconstructor"] == r)]
            row[f"design_label_{r}"] = label
            row[f"final_rmse_norm_all_{r}"] = float(mine["final_rmse_norm_all"].iloc[0])
            row[f"auc_rmse_norm_all_{r}"] = float(mine["auc_rmse_norm_all"].iloc[0])
        if job["example_percentiles"]:
            row["example_percentile"] = job["example_percentiles"][task_id]
        row["file"] = f"{job['rel_dir']}/{sub}/{stem}.{job['formats'][0]}"        # relative to figures/
        rows_out.append(row)
        print(f"[bed_reconstruction] illustration {sub}/{stem}", flush=True)
    return written, rows_out


def _clear_illustrations(idir: str, formats: Sequence[str]) -> None:
    """Remove every figure (any depth) and the candidates table under ``idir``, then the emptied sub-folders.

    Nothing outside ``idir`` is touched.
    """
    for ext in formats:
        for path in glob.glob(os.path.join(idir, "**", f"*.{ext}"), recursive=True):
            os.remove(path)
    if os.path.isfile(os.path.join(idir, CANDIDATES_FILE)):
        os.remove(os.path.join(idir, CANDIDATES_FILE))
    for root, dirs, files in sorted(os.walk(idir), key=lambda w: -len(w[0])):
        if root != idir and not dirs and not files:
            os.rmdir(root)


def _run_tables(run_dir: str) -> dict[str, pd.DataFrame]:
    tdir = os.path.join(run_dir, "tables")
    return {name: pd.read_csv(os.path.join(tdir, f"{fname}.csv"))
            for name, fname in (("cells", "cells"), ("steps", "steps"), ("sequences", "sequences"),
                                ("held", "held_out"))}


def _checked_recons(run_dir: str, raw: Mapping[str, Any], run_meta: Mapping[str, Any], cells: pd.DataFrame,
                    wanted: Sequence[str] | None) -> list[str]:
    from .bed_reconstruction import _version  # noqa: PLC0415

    run_recons = [r for r in raw["reconstructors"] if r in set(cells["reconstructor"])]
    # Drawing order: the block's own list when it names one (its columns, in the order the config declares), else the
    # run's reconstructor order.
    recons = run_recons if wanted is None else [r for r in wanted if r in run_recons]
    recorded = run_meta.get("model_versions", {})
    changed = [r for r in recons if r in recorded and recorded[r] != _version(raw, r)]
    if changed:
        raise RuntimeError(f"{run_dir}: reconstructor version(s) changed since the run ({changed}); the refit would not "
                           "reproduce the stored scores (G2). Rerun the reconstruction first.")
    return recons


def write_illustrations(run_dir: str, resolved: Mapping[str, Any], block: Mapping[str, Any] | None,
                        formats: Sequence[str], out_dir: str | None = None) -> list[str]:
    """Rebuild the illustrations and ``candidates.csv`` of a run (no-op when ``block`` is None).

    Args:
        run_dir: Run directory.
        resolved: The run's ``config.yaml`` (with its ``resolved`` block).
        block: The ``figures.illustration`` selection, or None to leave the folder untouched.
        formats: Figure formats.
        out_dir: Folder to write into (and to clear of stale figures) instead of
            ``<run_dir>/figures/reconstruction_illustration``, e.g. a preview folder under ``figures/``; the run's own
            illustrations are then never touched.

    Returns:
        Written paths.

    Raises:
        RuntimeError: On a reconstructor version change since the run, or a failed consistency check.
    """
    if block is None:
        return []
    raw = copy.deepcopy(dict(resolved))
    run_meta = raw.pop("resolved", {}) or {}
    validate_illustration(block, raw["designs"], raw["reconstructors"], os.path.join(run_dir, "config.yaml"))
    idir = os.path.join(run_dir, "figures", ILLUSTRATION_DIR) if out_dir is None else out_dir
    os.makedirs(idir, exist_ok=True)
    _clear_illustrations(idir, formats)
    if not block["designs"]:
        return []
    tables = _run_tables(run_dir)
    recons = [r for r in _checked_recons(run_dir, raw, run_meta, tables["cells"], block["reconstructors"])
              if r not in style.BED_ILLUSTRATION_EXCLUDE]
    combos = _selected(tables["cells"], block, list(run_meta.get("task_ids") or
                                                    dict.fromkeys(tables["cells"]["task_id"])))
    if combos.empty:
        return []
    example_percentiles = ({str(r.task_id): float(r.percentile)
                            for r in select_example_tasks(tables["cells"], block["examples"]).itertuples()}
                           if block.get("examples") is not None else {})
    common = {"snapshots": list(block["snapshots"]), "recons": recons, "idir": idir, "formats": tuple(formats),
              "style": str(block.get("style", "default")), "example_percentiles": example_percentiles,
              "rel_dir": os.path.relpath(idir, os.path.join(run_dir, "figures")).replace(os.sep, "/"),
              "coverage": None if block["interval"] is None else float(block["interval"]),
              "bands_2d": bool(block["bands_2d"]), "layout_2d": str(block["layout_2d"]),
              "dense_points": int(block["dense_points"]),
              "check_atol": float(block["check_atol"])}
    groups = own_design_groups(combos, recons)
    if not groups:
        return []
    by_task: dict[str, list[dict[str, Any]]] = {}
    for grp in groups:
        by_task.setdefault(grp["task_id"], []).append(grp)
    jobs = [{**common, "task_id": tid, "groups": g} for tid, g in by_task.items()]
    results = _map(_illustrate_task, jobs, _on_device(raw, str(block["device"])), [j["task_id"] for j in jobs],
                   tables, int(block["workers"]))
    written = [p for w, _ in results for p in w]
    path = os.path.join(idir, CANDIDATES_FILE)
    pd.DataFrame([r for _, rows in results for r in rows]).to_csv(path, index=False)
    return written + [path]


# ---------------------------------------------------------------------------
# ELPD (user, 2026-12-01)
# ---------------------------------------------------------------------------
def _elpd_cells(cells: pd.DataFrame, designs: str) -> pd.DataFrame:
    """Active cells of the ELPD groups: ``same`` (model-free designs, every reconstructor), ``own`` (diagonal)."""
    act = cells[cells["design_kind"] == "active"]
    free = act["design_model"].isna() | (act["design_model"].astype(str) == "")
    same = act[free].assign(group="same")
    if designs == "random_only":
        return same
    own = act[~free & (act["design_model"].astype(str) == act["reconstructor"].astype(str))].assign(group="own")
    return pd.concat([same, own], ignore_index=True)


def _sequence_fingerprint(rows: pd.DataFrame) -> str:
    """Short hash of one stored query sequence (site and trial of every query, in order): the ELPD table is stale when
    a cell's sequence changed (e.g. a re-keyed design recomputed under the same label)."""
    rows = rows.sort_values("query")
    text = ";".join(f"{int(s)}:{int(k)}" for s, k in zip(rows["site"], rows["trial"]))
    return hashlib.sha1(text.encode("ascii")).hexdigest()[:12]


def _elpd_task(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker: the out-of-sample log density of every selected cell of one task at every snapshot fraction."""
    from ..evaluation.predictive_density import DENSITY_RULE, log_density_heldout  # noqa: PLC0415
    from .bed_reconstruction import _build, _version  # noqa: PLC0415

    cfg, task_id = _WORKER["cfg"], job["task_id"]
    task, split = _WORKER["tasks"][task_id], _WORKER["splits"][task_id]
    sequences = _WORKER["sequences"]
    _check_split(task_id, _WORKER["held"])
    out: list[dict[str, Any]] = []
    for c in job["cells"]:
        rows = sequences[(sequences["task_id"] == task_id) & (sequences["rep"] == c["rep"])
                         & (sequences["design_label"] == c["design_label"])]
        seq = _sequence(task, split, rows, "active")
        for frac in job["fracs"]:
            t = resolve_snapshots(seq, [float(frac)])[0]
            scored = log_density_heldout(task, seq, t, _build(cfg, c["reconstructor"]),
                                         str(cfg.raw["online_y_scaler"]), float(job["floor_nats"]))
            lpd = scored.lpd                                                         # [N] floored
            out.append({"group": c["group"], "frac": float(frac), "t": int(t), "task_id": task_id,
                        "rep": int(c["rep"]), "design_label": c["design_label"], "reconstructor": c["reconstructor"],
                        "lpd_mean": float(lpd.mean()), "lpd_sum": float(lpd.sum()), "n_trials": int(lpd.size),
                        "n_floored": scored.n_floored, "n_neginf": scored.n_neginf,
                        "floor_nats": float(job["floor_nats"]), "density_rule": DENSITY_RULE,
                        "model_version": _version(cfg.raw, c["reconstructor"]), "seq_hash": _sequence_fingerprint(rows)})
    print(f"[bed_reconstruction] elpd {task_id}: {len(out)} row(s)", flush=True)
    return out


def joint_elpd_rows(run_dir: str, sequences: pd.DataFrame, fracs: Sequence[float], floor_nats: float,
                    density_rule: str, min_queries: Mapping[str, int] | None = None) -> pd.DataFrame:
    """ELPD rows of the joint-unit reconstructors, from ``tables/joint_lpd.csv`` (no refit; 2026-12-13).

    A joint-unit row (the hbMEP hierarchical Bayesian fit) pools every task, so it cannot be refitted per task like the
    other rows: its unfloored per-trial log densities were stored when the joint units ran
    (:func:`~pfns4neurostim.experiments.bed_reconstruction.joint_tables`). Each snapshot fraction is resolved on the
    cell's stored sequence (:func:`resolve_snapshots`, as for every row), the declared floor is applied on the task's
    range-normalised scale (``target_range`` of ``joint_steps.csv``), and the row joins the ``same`` group (the
    joint rows replay model-free designs only).

    Args:
        run_dir: Run directory.
        sequences: ``tables/sequences.csv``.
        fracs: The block's snapshot fractions.
        floor_nats: The declared floor.
        density_rule: The scoring rule recorded with every ELPD row.
        min_queries: Per reconstructor, the smallest prefix length it is fitted at; snapshots below it are not
            planned, so they are neither rows nor counted as missing (absent reconstructor: 1).

    Returns:
        Rows with the columns of ``elpd.csv`` (empty when the run has no joint tables). A snapshot whose joint unit is
        not in the tables (a partial ``--only-cached`` assembly) is skipped and counted in a printed warning.
    """
    from ..evaluation.predictive_density import floor_log_density_span  # noqa: PLC0415

    tdir = os.path.join(run_dir, "tables")
    lpd_path, steps_path = os.path.join(tdir, "joint_lpd.csv"), os.path.join(tdir, "joint_steps.csv")
    if not (os.path.isfile(lpd_path) and os.path.isfile(steps_path)):
        return pd.DataFrame()
    lpd, steps = pd.read_csv(lpd_path), pd.read_csv(steps_path)
    if lpd.empty or steps.empty:
        return pd.DataFrame()
    keys = ["task_id", "rep", "design_label", "reconstructor"]
    out: list[dict[str, Any]] = []
    missing = 0
    for (task_id, rep, label, recon), cell in steps.groupby(keys, sort=True):
        rows = sequences[(sequences["task_id"] == task_id) & (sequences["rep"] == rep)
                         & (sequences["design_label"] == label)]
        seq = rc.QuerySequence(kind="active", n_init=int(rows["is_init"].sum()),
                               site_indices=[int(s) for s in rows.sort_values("query")["site"]])
        trials = lpd[(lpd["task_id"] == task_id) & (lpd["rep"] == rep) & (lpd["design_label"] == label)
                     & (lpd["reconstructor"] == recon)]
        for frac in fracs:
            t = resolve_snapshots(seq, [float(frac)])[0]
            if t < int((min_queries or {}).get(recon, 1)):  # below the row's declared minimum: never fitted
                continue
            here = cell[cell["n_queries"] == t]
            if here.empty:                                # that unit is not cached yet (partial assembly)
                missing += 1
                continue
            values = trials.loc[trials["n_queries"] == t, "lpd_raw"].to_numpy(dtype=float)   # [N]
            scored = floor_log_density_span(values, float(here["target_range"].iloc[0]), floor_nats, str(task_id))
            out.append({"group": "same", "frac": float(frac), "t": int(t), "task_id": task_id, "rep": int(rep),
                        "design_label": label, "reconstructor": recon, "lpd_mean": float(scored.lpd.mean()),
                        "lpd_sum": float(scored.lpd.sum()), "n_trials": int(scored.lpd.size),
                        "n_floored": scored.n_floored, "n_neginf": scored.n_neginf, "floor_nats": float(floor_nats),
                        "density_rule": density_rule, "model_version": str(here["reconstructor_version"].iloc[0]),
                        "seq_hash": _sequence_fingerprint(rows)})
    if missing:
        print(f"[bed_reconstruction] WARNING: {missing} joint-unit ELPD row(s) missing (their units are not cached); "
              "the joint rows are partial.", flush=True)
    return pd.DataFrame(out)


def write_elpd(run_dir: str, resolved: Mapping[str, Any], block: Mapping[str, Any] | None, formats: Sequence[str],
               exclude: Sequence[str] = ()) -> list[str]:
    """Compute (or reuse) ``tables/elpd.csv`` and draw ``figures/elpd`` (no-op when ``block`` is None).

    The table is reused when it holds exactly the selected cells with their current query sequences (fingerprint),
    the block's snapshot fractions and floor, the current density rule
    (:data:`~pfns4neurostim.evaluation.predictive_density.DENSITY_RULE`) and the current model version of every
    reconstructor; otherwise every selected cell is refitted (on ``block['device']``). Each row counts the trials the
    floor touched (``n_floored``, ``n_neginf``). Joint-unit reconstructors are never refitted: their rows are rebuilt
    from ``tables/joint_lpd.csv`` on every call (:func:`joint_elpd_rows`) and kept out of the freshness check.

    Args:
        run_dir: Run directory.
        resolved: The run's ``config.yaml`` (with its ``resolved`` block).
        block: The ``figures.elpd`` block, or None.
        formats: Figure formats.
        exclude: Reconstructors left out of the figure (kept in the table).

    Returns:
        Written paths (table and figure).
    """
    if block is None:
        return []
    from ..evaluation.predictive_density import DENSITY_RULE  # noqa: PLC0415
    from .bed_reconstruction import _version, is_joint_reconstructor  # noqa: PLC0415

    raw = copy.deepcopy(dict(resolved))
    run_meta = raw.pop("resolved", {}) or {}
    validate_elpd(block, os.path.join(run_dir, "config.yaml"))
    tables = _run_tables(run_dir)
    sel = _elpd_cells(tables["cells"], str(block["designs"]))
    recons = _checked_recons(run_dir, raw, run_meta, tables["cells"], None)
    sel = sel[sel["reconstructor"].isin(recons)]
    fracs = sorted(float(f) for f in block["snapshots"])
    path = os.path.join(run_dir, "tables", ELPD_TABLE)
    table = pd.read_csv(path) if os.path.isfile(path) else None
    had_joint = False
    if table is not None:                                 # joint-unit rows are rebuilt below, never refitted here
        is_joint = table["reconstructor"].astype(str).map(is_joint_reconstructor)
        had_joint = bool(is_joint.any())
        table = table[~is_joint].reset_index(drop=True)
    seqs = tables["sequences"]
    want = {(str(c.task_id), int(c.rep), str(c.design_label), str(c.reconstructor),
             _sequence_fingerprint(seqs[(seqs["task_id"] == c.task_id) & (seqs["rep"] == c.rep)
                                        & (seqs["design_label"] == c.design_label)]))
            for c in sel[["task_id", "rep", "design_label", "reconstructor"]].drop_duplicates().itertuples()}
    floor = float(block["floor_nats"])
    fresh = (table is not None and {"seq_hash", "floor_nats", "density_rule"} <= set(table.columns)
             and set(table["floor_nats"].astype(float)) == {floor}
             and set(table["density_rule"].astype(str)) == {DENSITY_RULE}
             and sorted(table["frac"].unique().tolist()) == fracs
             and all(_version(raw, r) == v for r, v in table[["reconstructor", "model_version"]].drop_duplicates()
                     .itertuples(index=False))
             and len(table) == len(want) * len(fracs)
             and {(str(r.task_id), int(r.rep), str(r.design_label), str(r.reconstructor), str(r.seq_hash))
                  for r in table.itertuples()} == want)
    if not fresh:
        keys = ["task_id", "rep", "design_label", "reconstructor", "group"]
        jobs = [{"task_id": tid, "fracs": fracs, "floor_nats": floor,
                 "cells": g[keys].drop_duplicates().to_dict("records")}
                for tid, g in sel.groupby("task_id", sort=False)]
        results = _map(_elpd_task, jobs, _on_device(raw, str(block["device"])), [j["task_id"] for j in jobs],
                       tables, int(block["workers"]))
        table = pd.DataFrame([r for rows in results for r in rows])
    from .bed_reconstruction import joint_min_queries, joint_reconstructors  # noqa: PLC0415 - avoids an import cycle

    minima = {r: joint_min_queries(raw, r) for r in joint_reconstructors(raw)}
    joint = joint_elpd_rows(run_dir, tables["sequences"], fracs, floor, DENSITY_RULE, minima)
    if not joint.empty:
        table = pd.concat([table, joint], ignore_index=True)
    if not fresh or had_joint or not joint.empty:         # a fresh table without joint rows is left untouched
        table.to_csv(path, index=False)
    fig = viz.plot_elpd(table, exclude)
    return [path] + style.save_figure(fig, os.path.join(run_dir, "figures"), "elpd", formats=tuple(formats))


# ---------------------------------------------------------------------------
# Waveform curves: the screening views D3 / D4 / D5 rebuilt from each surrogate's predicted map (user, 2026-12-02)
# ---------------------------------------------------------------------------
#: Keys of the ``figures.waveform_curves`` block (all required).
WAVEFORM_KEYS: frozenset[str] = frozenset({
    "best_by", "lower_is_better", "snapshot", "reps", "target_error", "check_atol", "device", "workers"})
#: Derived tables under ``tables/``: per-step marginal errors, the drawn maps, the best-design pick, the fingerprint.
WAVEFORM_ERRORS_TABLE: str = "waveform_errors.csv"
WAVEFORM_MAPS_TABLE: str = "waveform_maps.csv"
WAVEFORM_BEST_TABLE: str = "waveform_best_designs.csv"
WAVEFORM_FINGERPRINT: str = "waveform_curves.json"


def validate_waveform(block: Mapping[str, Any] | None, where: str) -> None:
    """Check a ``figures.waveform_curves`` block (``None`` = no waveform-curve figures).

    Raises:
        ValueError: On a missing / unknown key, a snapshot outside (0, 1], an empty or negative rep list, a
            non-positive target, a negative tolerance, a bad device or worker count.
    """
    if block is None:
        return
    if not isinstance(block, Mapping):
        raise ValueError(f"{where}: figures.waveform_curves must be a mapping or null.")
    unknown, missing = set(block) - WAVEFORM_KEYS, WAVEFORM_KEYS - set(block)
    if unknown or missing:
        raise ValueError(f"{where}: figures.waveform_curves unknown key(s) {sorted(unknown)}, missing {sorted(missing)}.")
    if not isinstance(block["best_by"], str) or not isinstance(block["lower_is_better"], bool):
        raise ValueError(f"{where}: figures.waveform_curves needs best_by (a cells.csv column) and lower_is_better.")
    if not _is_fraction(float(block["snapshot"])):
        raise ValueError(f"{where}: figures.waveform_curves.snapshot must be a fraction in (0, 1].")
    reps = list(block["reps"] or [])
    if not reps or not all(isinstance(r, int) and r >= 0 for r in reps):
        raise ValueError(f"{where}: figures.waveform_curves.reps must list non-negative integers.")
    if not float(block["target_error"]) > 0.0 or (block["check_atol"] is not None and float(block["check_atol"]) < 0.0):
        raise ValueError(f"{where}: figures.waveform_curves needs target_error > 0 and check_atol >= 0 or null.")
    _check_device_workers(block, "waveform_curves", where)


def _waveform_task(job: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Worker: refit every selected cell of one task at every scored step; marginal errors, and the drawn maps.

    Every refit predicts the very batch :func:`~pfns4neurostim.evaluation.reconstruction.reconstruct` scored, and its
    all-site nRMSE is checked against ``steps.csv`` (``check_atol``) before its map is used.
    """
    from ..analysis.bed_waveform_curves import marginal_errors  # noqa: PLC0415
    from .bed_reconstruction import _build  # noqa: PLC0415

    cfg, task_id = _WORKER["cfg"], job["task_id"]
    task, split = _WORKER["tasks"][task_id], _WORKER["splits"][task_id]
    sequences, steps = _WORKER["sequences"], _WORKER["steps"]
    _check_split(task_id, _WORKER["held"])
    online_y = str(cfg.raw["online_y_scaler"])
    X_unit = rc.unit_sites(task)                                      # [S, D]
    truth = task.targets()                                            # [S]
    scale = float(np.ptp(truth))
    errors: list[dict[str, Any]] = []
    maps: list[dict[str, Any]] = []
    for c in job["cells"]:
        recon, label, rep = str(c["reconstructor"]), str(c["design_label"]), int(c["rep"])
        rows = sequences[(sequences["task_id"] == task_id) & (sequences["rep"] == rep)
                         & (sequences["design_label"] == label)]
        seq = _sequence(task, split, rows, "active")
        seq_hash = _sequence_fingerprint(rows)
        stored = steps[(steps["task_id"] == task_id) & (steps["rep"] == rep) & (steps["design_label"] == label)
                       & (steps["reconstructor"] == recon)].set_index("n_queries")
        t_snap = resolve_snapshots(seq, [float(job["snapshot"])])[0]
        sites = np.asarray(seq.site_indices, dtype=int)                # [T]
        for t in seq.eval_steps():
            eval_sites, parts = rc.eval_batch(split, sites[:t])        # [S]
            surrogate = _build(cfg, recon)
            scaler = rc.fit_prefix(task, seq, t, surrogate, online_y)
            m_eval, _ = rc.predict_raw(task, surrogate, scaler, X_unit[eval_sites], t)   # [S]
            pred = np.empty(task.n_sites, dtype=float)                 # [S], site order
            pred[eval_sites] = m_eval
            scored = parts[rc.PRIMARY_SITE_SET]
            rmse = float(np.sqrt(np.mean((m_eval[scored] - truth[eval_sites[scored]]) ** 2)) / scale)
            want = float(stored.loc[t, f"rmse_norm_{rc.PRIMARY_SITE_SET}"])
            atol = job["check_atol"]
            if atol is not None and not np.isclose(rmse, want, rtol=0.0, atol=float(atol)):
                raise RuntimeError(f"{task_id} {label} rep={rep} {recon} t={t}: refitted nRMSE {rmse!r} differs from "
                                   f"the stored {want!r} (atol {atol}).")
            for axis, err in marginal_errors(pred, truth, task.X_sites, task.axes).items():
                errors.append({"task_id": task_id, "rep": rep, "design_label": label, "reconstructor": recon,
                               "n_queries": int(t), "axis": axis, "rmse_norm": err, "rmse_norm_map": rmse,
                               "rmse_norm_map_stored": want, "refit_gap": rmse - want, "seq_hash": seq_hash})
            if t == t_snap and rep in job["draw_reps"]:
                maps += [{"task_id": task_id, "rep": rep, "design_label": label, "reconstructor": recon,
                          "n_queries": int(t), "n_total": len(seq), "site": int(s), "mean": float(v)}
                         for s, v in enumerate(pred)]
    print(f"[bed_reconstruction] waveform curves {task_id}: {len(job['cells'])} cell(s)", flush=True)
    return errors, maps


def _waveform_fingerprint(sel: pd.DataFrame, seqs: pd.DataFrame, block: Mapping[str, Any], raw: Mapping[str, Any]) -> str:
    """Hash of what the waveform tables depend on: the selected cells and their sequences, model versions, the block."""
    from .bed_reconstruction import _version  # noqa: PLC0415

    parts = sorted(
        f"{c.task_id}|{int(c.rep)}|{c.design_label}|{c.reconstructor}|{_version(raw, c.reconstructor)}|"
        + _sequence_fingerprint(seqs[(seqs["task_id"] == c.task_id) & (seqs["rep"] == c.rep)
                                     & (seqs["design_label"] == c.design_label)])
        for c in sel.itertuples())
    parts.append(f"snapshot={float(block['snapshot'])}|reps={sorted(int(r) for r in block['reps'])}")
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def write_waveform_curves(run_dir: str, resolved: Mapping[str, Any], block: Mapping[str, Any] | None,
                          formats: Sequence[str]) -> list[str]:
    """The screening views D3 / D4 / D5 rebuilt from each surrogate's predicted map, and how far off they are.

    Each surrogate (the observed mean excluded) is taken on its **best own active design**: the design label with the
    best median ``best_by`` over every task and rep (``lower_is_better`` gives the direction), written to
    ``tables/waveform_best_designs.csv``. Every cell of that design is refitted at every scored step (``device``,
    ``workers``); its all-site nRMSE must reproduce ``steps.csv`` within ``check_atol`` (``null``: not enforced, the
    gap is recorded as ``refit_gap`` -- e.g. GP-MLL cells computed on another machine, whose hyperparameter fit can land
    on another optimum; user 2026-12-02 for the diagnostic in-house run). From each refit:

    * the nRMSE of every D3 marginal curve against the truth's (site-weighted, over the truth map's range):
      ``tables/waveform_errors.csv`` -> ``figures/waveform_curves/error_curves_d3`` and ``target_reach_d3``
      (``target_error``; both surrogates in one figure);
    * at the ``snapshot`` fraction, for each rep in ``reps``, the predicted map (``tables/waveform_maps.csv``) ->
      ``figures/waveform_curves/<surrogate>/`` ``D3_marginal_curves``, ``D4_surfaces/<channel>``,
      ``D5_interactions/<channel>`` (D4 on the truth's colour range, D5 on the truth's y range). With several subjects
      (SPARC 9), one D3 per subject (``D3_marginal_curves/<subject>``, rows = its channels) and D4 / D5 under
      ``<view>/<subject>/<channel>`` (user, 2026-12-04).

    The tables are reused while the fingerprint (selected cells, their sequences, model versions, snapshot, reps)
    matches ``tables/waveform_curves.json``. Every stale figure under ``figures/waveform_curves/`` is removed first.

    Args:
        run_dir: Run directory.
        resolved: The run's ``config.yaml`` (with its ``resolved`` block).
        block: The ``figures.waveform_curves`` block, or None.
        formats: Figure formats.

    Returns:
        Written paths (tables and figures).

    Raises:
        RuntimeError: On a reconstructor version change since the run, or a refit that does not reproduce its score.
    """
    if block is None:
        return []
    import json  # noqa: PLC0415

    from ..analysis import bed_screening as bs  # noqa: PLC0415
    from ..analysis import bed_waveform_curves as wc  # noqa: PLC0415
    from ..visualization import bed_screening as sviz  # noqa: PLC0415
    from ..visualization import bed_waveform_curves as wviz  # noqa: PLC0415
    from .bed_reconstruction import BedReconstructionConfig, build_tasks  # noqa: PLC0415

    raw = copy.deepcopy(dict(resolved))
    run_meta = raw.pop("resolved", {}) or {}
    validate_waveform(block, os.path.join(run_dir, "config.yaml"))
    tables = _run_tables(run_dir)
    cells = tables["cells"]
    recons = [r for r in _checked_recons(run_dir, raw, run_meta, cells, None)
              if r not in style.BED_ILLUSTRATION_EXCLUDE]
    best = wc.best_designs(cells[cells["reconstructor"].isin(recons)], str(block["best_by"]),
                           bool(block["lower_is_better"]))
    tdir = os.path.join(run_dir, "tables")
    written = [os.path.join(tdir, WAVEFORM_BEST_TABLE)]
    best.to_csv(written[0], index=False)
    pick = dict(zip(best["reconstructor"].astype(str), best["design_label"].astype(str)))
    keep = [pick.get(str(r)) == str(lab) for r, lab in zip(cells["reconstructor"], cells["design_label"])]
    sel = cells[keep][["task_id", "rep", "design_label", "reconstructor"]].drop_duplicates()
    fp = _waveform_fingerprint(sel, tables["sequences"], block, raw)
    paths = {k: os.path.join(tdir, f) for k, f in (("errors", WAVEFORM_ERRORS_TABLE), ("maps", WAVEFORM_MAPS_TABLE),
                                                   ("fp", WAVEFORM_FINGERPRINT))}
    fresh = all(os.path.isfile(p) for p in paths.values())
    if fresh:
        with open(paths["fp"], "r", encoding="utf-8") as fh:
            fresh = json.load(fh).get("fingerprint") == fp
    if not fresh:
        draw = sorted(int(r) for r in block["reps"])
        jobs = [{"task_id": tid, "snapshot": float(block["snapshot"]), "draw_reps": draw,
                 "check_atol": None if block["check_atol"] is None else float(block["check_atol"]),
                 "cells": g.to_dict("records")}
                for tid, g in sel.groupby("task_id", sort=False)]
        results = _map(_waveform_task, jobs, _on_device(raw, str(block["device"])), [j["task_id"] for j in jobs],
                       tables, int(block["workers"]))
        pd.DataFrame([r for e, _ in results for r in e]).to_csv(paths["errors"], index=False)
        pd.DataFrame([r for _, m in results for r in m]).to_csv(paths["maps"], index=False)
        with open(paths["fp"], "w", encoding="utf-8") as fh:
            json.dump({"fingerprint": fp}, fh)
    written += [paths["errors"], paths["maps"], paths["fp"]]
    errors, maps = pd.read_csv(paths["errors"]), pd.read_csv(paths["maps"])

    wdir = os.path.join(run_dir, "figures", style.BED_WAVEFORM_DIR)
    os.makedirs(wdir, exist_ok=True)
    _clear_illustrations(wdir, formats)
    tasks = {t.task_id: t for t in build_tasks(BedReconstructionConfig(raw)) if t.task_id in set(sel["task_id"])}
    first = next(iter(tasks.values()))
    labels = {a: t.labels.get(a, style.axis_label(a)) for t in tasks.values() for a in t.axes}
    response = first.labels.get(RESPONSE_LABEL_KEY, style.axis_label("bed_response"))
    names = {r: str(best.set_index("reconstructor").loc[r, "design"]) for r in pick}
    fmt = tuple(formats)
    written += style.save_figure(wviz.plot_marginal_error_curves(errors, names, labels), wdir, "error_curves_d3",
                                 formats=fmt)
    written += style.save_figure(
        wviz.plot_marginal_reach(wc.marginal_reach(errors, float(block["target_error"])), float(block["target_error"]),
                                 names, labels), wdir, "target_reach_d3", formats=fmt)
    def _subject(task: ReconTask) -> str:
        return str(task.meta.get("subject", task.task_id))

    def _channel(task: ReconTask) -> str:
        return str(task.meta.get("channel", task.task_id))

    by_subject: dict[str, list[str]] = {}
    for tid, task in tasks.items():
        by_subject.setdefault(_subject(task), []).append(tid)
    multi = len(by_subject) > 1                                       # SPARC 9: 7 rats; in-house: one (names kept)
    truth_key = "truth" if first.truth is not None else "truth_recorded"
    truth_marg, truth_pairs = {}, {}
    for tid, task in tasks.items():
        truth_marg[tid] = wc.map_marginals(task.targets(), task.X_sites, task.axes).assign(channel=_channel(task))
        if len(task.axes) >= 2:                                       # D4 / D5 need a pair of axes
            truth_pairs[tid] = wc.map_pair_surfaces(task.targets(), task.X_sites, task.axes, _subject(task),
                                                    str(task.meta.get("condition", "")), _channel(task))
    reps = sorted(int(r) for r in block["reps"])
    for recon, label in pick.items():
        rdir = os.path.join(wdir, recon)
        model = style.model_label(recon)
        for rep in reps:
            part = maps[(maps["reconstructor"] == recon) & (maps["rep"] == rep)]
            if part.empty:
                continue
            t_draw, total = int(part["n_queries"].iloc[0]), int(part["n_total"].iloc[0])
            suffix = "" if len(reps) == 1 else f"__r{rep}"
            for subject, tids in by_subject.items():
                sub_slug = bs._slug(subject)
                pred_marg = []
                for tid in tids:
                    task = tasks[tid]
                    pm = part[part["task_id"] == tid].sort_values("site")["mean"].to_numpy(dtype=float)   # [S]
                    channel, condition = _channel(task), str(task.meta.get("condition", ""))
                    pred_marg.append(wc.map_marginals(pm, task.X_sites, task.axes).assign(channel=channel))
                    if tid not in truth_pairs:
                        continue
                    pairs = wc.map_pair_surfaces(pm, task.X_sites, task.axes, subject, condition, channel)
                    lo, hi = float(truth_pairs[tid]["mean"].min()), float(truth_pairs[tid]["mean"].max())
                    pad = style.BED_WAVEFORM_D5_YPAD * (hi - lo)
                    head = {"subject": subject, "channel": channel, "model": model, "design": names[recon],
                            "t": t_draw, "total": total}
                    slug = bs._slug(channel) + suffix
                    sub = (sub_slug,) if multi else ()
                    fig4 = sviz.plot_surfaces(pairs, subject, condition, channel, labels, response,
                                              title=style.BED_WAVEFORM_TITLE.format(view=style.BED_VIEW_TITLES["D4"],
                                                                                    **head), vlim=(lo, hi))
                    if fig4 is not None:
                        written += style.save_figure(fig4, os.path.join(rdir, "D4_surfaces", *sub), slug, formats=fmt)
                    fig5 = sviz.plot_interactions(pairs, subject, condition, channel, labels, response,
                                                  title=style.BED_WAVEFORM_TITLE.format(
                                                      view=style.BED_VIEW_TITLES["D5"], **head),
                                                  ylim=(lo - pad, hi + pad))
                    if fig5 is not None:
                        written += style.save_figure(fig5, os.path.join(rdir, "D5_interactions", *sub), slug,
                                                     formats=fmt)
                truth_sub = pd.concat([truth_marg[t] for t in tids], ignore_index=True)
                fig3 = wviz.plot_marginal_reconstruction(truth_sub, pd.concat(pred_marg, ignore_index=True), recon,
                                                         names[recon], subject, t_draw, total, rep, labels, response,
                                                         truth_key=truth_key)
                if multi:
                    written += style.save_figure(fig3, os.path.join(rdir, "D3_marginal_curves"), sub_slug + suffix,
                                                 formats=fmt)
                else:
                    written += style.save_figure(fig3, rdir, f"D3_marginal_curves{suffix}", formats=fmt)
        print(f"[bed_reconstruction] waveform curves {recon} on {label}", flush=True)
    return written



# ---------------------------------------------------------------------------
# E2: queries to a reconstruction threshold (user, 2026-12-04)
# ---------------------------------------------------------------------------
#: Keys of the ``figures.queries_to_tau`` block (all required).
QUERIES_TO_TAU_KEYS: frozenset[str] = frozenset({
    "readout", "tau", "tau_grid", "best_by", "lower_is_better", "references"})
#: Derived tables under ``tables/``: every cell at the declared tau, the tau sweep of the drawn systems, the systems.
E2_CELLS_TABLE: str = "e2_queries_to_tau.csv"
E2_SWEEP_TABLE: str = "e2_tau_sweep.csv"
E2_SYSTEMS_TABLE: str = "e2_systems.csv"


def validate_queries_to_tau(block: Mapping[str, Any] | None, readouts: Sequence[str], where: str) -> None:
    """Check a ``figures.queries_to_tau`` block (``None`` = no E2 tables or figures).

    Args:
        block: The block.
        readouts: The run's computed ``<readout>_<set>`` columns.
        where: Config path, for the messages.

    Raises:
        ValueError: On a missing / unknown key, a readout the run does not compute, a tau outside the grid, an empty or
            unsorted grid, or a bad selection rule.
    """
    if block is None:
        return
    if not isinstance(block, Mapping):
        raise ValueError(f"{where}: figures.queries_to_tau must be a mapping or null.")
    unknown, missing = set(block) - QUERIES_TO_TAU_KEYS, QUERIES_TO_TAU_KEYS - set(block)
    if unknown or missing:
        raise ValueError(f"{where}: figures.queries_to_tau unknown key(s) {sorted(unknown)}, missing {sorted(missing)}.")
    if block["readout"] not in readouts:
        raise ValueError(f"{where}: figures.queries_to_tau.readout {block['readout']!r} not in {sorted(readouts)}.")
    grid = [float(t) for t in (block["tau_grid"] or [])]
    if len(grid) < 2 or grid != sorted(set(grid)):
        raise ValueError(f"{where}: figures.queries_to_tau.tau_grid must list at least two increasing thresholds.")
    if float(block["tau"]) not in grid:
        raise ValueError(f"{where}: figures.queries_to_tau.tau {block['tau']} must be one of tau_grid {grid}.")
    if not isinstance(block["best_by"], str) or not isinstance(block["lower_is_better"], bool):
        raise ValueError(f"{where}: figures.queries_to_tau needs best_by (a cells.csv column) and lower_is_better.")
    if not all(isinstance(r, str) for r in (block["references"] or [])):
        raise ValueError(f"{where}: figures.queries_to_tau.references must list design labels.")


def write_queries_to_tau(run_dir: str, block: Mapping[str, Any] | None, formats: Sequence[str]) -> list[str]:
    """E2 tables and figures: queries to ``readout >= tau`` per cell, on each surrogate's best own design.

    Tables (``tables/``): :data:`E2_CELLS_TABLE` (every cell of the run at the declared tau, both crossings: the full
    design table), :data:`E2_SYSTEMS_TABLE` (the drawn systems and the selection), :data:`E2_SWEEP_TABLE` (the tau sweep
    of the drawn systems). Figures (``figures/<style.BED_E2_DIR>/``): ``reach_tau<tau>`` (share reached by each query
    count) and ``tau_sensitivity`` (the sweep, secondary; user 2026-12-04). The observed mean is never drawn.

    Args:
        run_dir: Run directory.
        block: The ``figures.queries_to_tau`` block, or None.
        formats: Figure formats.

    Returns:
        Written paths.
    """
    if block is None:
        return []
    from ..analysis import bed_threshold as bt  # noqa: PLC0415
    from ..analysis.bed_waveform_curves import best_designs  # noqa: PLC0415
    from ..visualization import bed_threshold as tviz  # noqa: PLC0415

    tables = _run_tables(run_dir)
    steps, cells = tables["steps"], tables["cells"]
    readout, tau = str(block["readout"]), float(block["tau"])
    drawn = cells[~cells["reconstructor"].isin(style.BED_ILLUSTRATION_EXCLUDE)]
    best = best_designs(drawn, str(block["best_by"]), bool(block["lower_is_better"]))
    systems = bt.system_cells(cells, best, list(block["references"] or []))
    tdir = os.path.join(run_dir, "tables")
    q_all = bt.queries_to_threshold(steps, readout, tau)
    meta = cells[list(bt.CELL_KEYS) + [c for c in ("design", "design_model", "design_kind") if c in cells]]
    q_all = q_all.merge(meta.drop_duplicates(list(bt.CELL_KEYS)), on=list(bt.CELL_KEYS), how="left")
    sweep = bt.tau_sweep(steps, systems, readout, [float(t) for t in block["tau_grid"]])
    paths = [os.path.join(tdir, f) for f in (E2_CELLS_TABLE, E2_SYSTEMS_TABLE, E2_SWEEP_TABLE)]
    q_all.to_csv(paths[0], index=False)
    systems.merge(best[["reconstructor", "design_label", "metric", "median", "runner_up", "runner_up_median"]],
                  on=["reconstructor", "design_label"], how="left").to_csv(paths[1], index=False)
    sweep.to_csv(paths[2], index=False)
    edir = os.path.join(run_dir, "figures", style.BED_E2_DIR)
    os.makedirs(edir, exist_ok=True)
    _clear_illustrations(edir, formats)
    budget = int(steps["n_queries"].max())
    q_sys = q_all.merge(systems[["reconstructor", "design_label"]], on=["reconstructor", "design_label"])
    share = bt.reach_share(q_sys, range(int(steps["n_queries"].min()), budget + 1))
    label = style.axis_label(readout).replace("\n", " ")
    fmt = tuple(formats)
    paths += style.save_figure(tviz.plot_threshold_reach(share, systems, tau, label), edir, f"reach_tau{tau:g}",
                               formats=fmt)
    paths += style.save_figure(tviz.plot_tau_sensitivity(sweep, systems, tau, label, budget), edir,
                               "tau_sensitivity", formats=fmt)
    return paths
