"""Reconstruction illustrations of a BED reconstruction run (Hyp D, Step 10): the per-task figures of ``--replot``.

::

    python -m pfns4neurostim bed_reconstruction --config configs/experiment/bed_reconstruction_ninds_apb.yaml --replot
    python -m pfns4neurostim bed_reconstruction --config configs/experiment/bed_reconstruction_ninds_apb.yaml --set tag=smoke --replot

The tables hold readouts, not predictions, so every drawn snapshot **refits** the reconstructors on the first t queries
of a stored design sequence through :func:`~pfns4neurostim.evaluation.reconstruction.fit_prefix` /
:func:`~pfns4neurostim.evaluation.reconstruction.predict_raw` -- the very path :func:`~pfns4neurostim.evaluation.
reconstruction.reconstruct` scores with (same X MinMax, same causal online y scaler, predictions mapped back to raw
units). Everything that defines the refit (task builder and its arguments, data root, held-out fraction, seed, fixed
rules, model parameters, y scaler) is read from the **run's own** ``config.yaml``; only the selection of what to draw
(``figures.illustration``) may come from the command line's config. Three checks fail fast: the rebuilt held-out split
equals ``held_out.csv``, every stored query value equals the rebuilt task's recorded trial, and the refitted held-out
nRMSE at every drawn snapshot equals ``steps.csv`` (within ``check_atol``); a reconstructor whose registry version
differs from the run's recorded one is refused (G2).

Writes ``<run_dir>/figures/reconstruction_illustration/``: one figure per drawn (task, design label, rep), named
``<task id>__<design label>__r<rep>`` (a fixed design has no rep suffix; ``/`` and ``:`` become ``_`` / ``-``), and
``candidates.csv``, the sortable gallery index (one row per figure: task meta, site counts, target range and, per
reconstructor, the stored final held-out nRMSE and AUC). Stale files of that folder are removed before a rebuild.

**Declared selection** (``figures.illustration``; small by default so a large run does not write thousands of files):
``designs`` (design names or ``name:model`` labels; ``[]`` draws nothing), ``reps``, ``max_tasks`` (first N tasks of the
run, in run order), ``snapshots`` (``n_init`` = the first scored prefix, ``mid`` = the rounded midpoint between it and
the sequence length, ``budget`` = the full sequence, or integers; a fixed design is drawn at its full size only),
``reconstructors`` (null = every one of the run), ``interval`` (central coverage of the bands, null = none),
``bands_2d`` (bands on 2-D tasks), ``dense_points`` (prediction grid per curve) and ``check_atol``.
"""
from __future__ import annotations

import copy
import glob
import os
import re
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
    "SNAPSHOT_TOKENS",
    "validate_illustration",
    "illustration_file",
    "resolve_snapshots",
    "dense_grid",
    "build_illustration",
    "write_illustrations",
]

#: Sub-folder of ``figures/`` holding the illustrations and their candidates table.
ILLUSTRATION_DIR: str = "reconstruction_illustration"
CANDIDATES_FILE: str = "candidates.csv"
#: Keys of the ``figures.illustration`` block (all required).
ILLUSTRATION_KEYS: frozenset[str] = frozenset({
    "designs", "reps", "max_tasks", "snapshots", "reconstructors", "interval", "bands_2d", "dense_points",
    "check_atol"})
#: Named snapshot rules (anything else must be an integer prefix length).
SNAPSHOT_TOKENS: tuple[str, ...] = ("n_init", "mid", "budget")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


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
            interval outside (0, 1), fewer than two dense points or a negative tolerance.
    """
    if not isinstance(block, Mapping):
        raise ValueError(f"{where}: figures.illustration must be a mapping.")
    unknown, missing = set(block) - ILLUSTRATION_KEYS, ILLUSTRATION_KEYS - set(block)
    if unknown or missing:
        raise ValueError(f"{where}: figures.illustration unknown key(s) {sorted(unknown)}, missing {sorted(missing)}.")
    known = {str(d["name"]) for d in designs}
    known |= {f"{d['name']}:{m}" for d in designs if d.get("kind") == "active" for m in (d.get("models") or [])}
    bad = [d for d in (block["designs"] or []) if str(d) not in known]
    if bad:
        raise ValueError(f"{where}: figures.illustration.designs {bad} are neither design names nor labels "
                         f"({sorted(known)}).")
    if not all(isinstance(r, int) and r >= 0 for r in (block["reps"] or [])):
        raise ValueError(f"{where}: figures.illustration.reps must be a list of non-negative integers.")
    if block["max_tasks"] is not None and int(block["max_tasks"]) < 1:
        raise ValueError(f"{where}: figures.illustration.max_tasks must be >= 1 or null.")
    snaps = list(block["snapshots"] or [])
    if not snaps or not all(s in SNAPSHOT_TOKENS or (isinstance(s, int) and s >= 1) for s in snaps):
        raise ValueError(f"{where}: figures.illustration.snapshots must list {list(SNAPSHOT_TOKENS)} or integers >= 1.")
    recons = block["reconstructors"]
    if recons is not None and not set(recons) <= set(reconstructors):
        raise ValueError(f"{where}: figures.illustration.reconstructors {recons} not a subset of {list(reconstructors)}.")
    if block["interval"] is not None and not 0.0 < float(block["interval"]) < 1.0:
        raise ValueError(f"{where}: figures.illustration.interval must be in (0, 1) or null.")
    if not isinstance(block["bands_2d"], bool):
        raise ValueError(f"{where}: figures.illustration.bands_2d must be a boolean.")
    if int(block["dense_points"]) < 2 or float(block["check_atol"]) < 0.0:
        raise ValueError(f"{where}: figures.illustration needs dense_points >= 2 and check_atol >= 0.")


def illustration_file(task_id: str, design_label: str, rep: int) -> str:
    """File stem of one illustration: ``<task id>__<design label>__r<rep>`` (no rep suffix for a fixed design)."""
    stem = f"{_UNSAFE.sub('_', task_id).strip('_')}__{_UNSAFE.sub('-', design_label)}"
    return stem if int(rep) < 0 else f"{stem}__r{int(rep)}"


def resolve_snapshots(seq: rc.QuerySequence, rules: Sequence[Any]) -> list[int]:
    """Prefix lengths to draw: the declared rules resolved on this sequence, deduplicated, ascending.

    Args:
        seq: The design sequence.
        rules: Entries of :data:`SNAPSHOT_TOKENS` or integer prefix lengths.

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
    seq: rc.QuerySequence,
    *,
    design_label: str,
    rep: int,
    reconstructors: Sequence[str],
    snapshots: Sequence[int],
    coverage: float | None,
    dense_points: int,
    stored: pd.DataFrame,
    check_atol: float,
) -> viz.ReconIllustration:
    """Refit every reconstructor at every snapshot and collect what one illustration draws.

    Args:
        cfg: The run's :class:`~pfns4neurostim.experiments.bed_reconstruction.BedReconstructionConfig`.
        task: The rebuilt task.
        split: Its held-out split.
        seq: The stored design sequence (values from the rebuilt task).
        design_label: Design label.
        rep: Repetition (-1 for a fixed design).
        reconstructors: Reconstructors to refit.
        snapshots: Prefix lengths.
        coverage: Band coverage, or None.
        dense_points: Points per curve of the dense grid.
        stored: ``steps.csv`` rows of this (task, rep, design label): the scored held-out nRMSE per reconstructor and t.
        check_atol: Tolerance of the refit-vs-stored check.

    Returns:
        The illustration data.

    Raises:
        RuntimeError: If a refitted held-out nRMSE differs from the stored one by more than ``check_atol``.
    """
    from .bed_reconstruction import _build  # noqa: PLC0415 - avoids an import cycle with the runner

    online_y = str(cfg.raw["online_y_scaler"])
    X_unit = rc.unit_sites(task)                                      # [S, D]
    X_dense = dense_grid(task, dense_points)                          # [G, D]
    X_dense_unit = rc.to_unit(task, X_dense)                          # [G, D]
    targets = task.targets()                                          # [S]
    scale = float(np.ptp(targets))
    sites = np.asarray(seq.site_indices, dtype=int)                   # [T]
    snaps: list[viz.ReconSnapshot] = []
    for t in snapshots:
        eval_sites, parts = rc.eval_batch(split, sites[:t])            # [S], the batch reconstruct predicts
        mean, std, rmse, fell_back = {}, {}, {}, {}
        for recon in reconstructors:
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
        task_id=task.task_id, meta=dict(task.meta), design_label=design_label, rep=int(rep), axes=tuple(task.axes),
        axis_labels=tuple(labels), response_label=task.labels.get(RESPONSE_LABEL_KEY, style.axis_label("bed_response")),
        X_sites=np.asarray(task.X_sites, dtype=np.float64), trials=tuple(task.trials), targets=targets,
        held_out=split.held_out, query_sites=sites, query_values=np.asarray(seq.values, dtype=np.float64),
        X_dense=X_dense, snapshots=tuple(snaps), reconstructors=tuple(reconstructors), coverage=coverage,
        online_y=online_y)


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
    """The (task, rep, design label, kind) combinations the block selects, in run order."""
    wanted = {str(d) for d in (block["designs"] or [])}
    combos = cells[["task_id", "rep", "design", "design_label", "design_kind"]].drop_duplicates()
    combos = combos[combos["design"].astype(str).isin(wanted) | combos["design_label"].astype(str).isin(wanted)]
    reps = {int(r) for r in (block["reps"] or [])}
    combos = combos[(combos["design_kind"] == "fixed") | combos["rep"].astype(int).isin(reps)]
    tasks = [t for t in task_order if t in set(combos["task_id"])]
    if block["max_tasks"] is not None:
        tasks = tasks[: int(block["max_tasks"])]
    rank = {t: i for i, t in enumerate(tasks)}
    combos = combos[combos["task_id"].isin(tasks)].copy()
    combos["_rank"] = combos["task_id"].map(rank)
    return combos.sort_values(["_rank", "design_label", "rep"]).drop(columns="_rank")


def write_illustrations(run_dir: str, resolved: Mapping[str, Any], block: Mapping[str, Any] | None,
                        formats: Sequence[str]) -> list[str]:
    """Rebuild the illustrations and ``candidates.csv`` of a run (no-op when ``block`` is None).

    Args:
        run_dir: Run directory.
        resolved: The run's ``config.yaml`` (with its ``resolved`` block).
        block: The ``figures.illustration`` selection, or None to leave the folder untouched.
        formats: Figure formats.

    Returns:
        Written paths.

    Raises:
        RuntimeError: On a reconstructor version change since the run, or a failed consistency check.
    """
    if block is None:
        return []
    from .bed_reconstruction import BedReconstructionConfig, _version, build_tasks  # noqa: PLC0415

    raw = copy.deepcopy(dict(resolved))
    run_meta = raw.pop("resolved", {}) or {}
    validate_illustration(block, raw["designs"], raw["reconstructors"], os.path.join(run_dir, "config.yaml"))
    idir = os.path.join(run_dir, "figures", ILLUSTRATION_DIR)
    os.makedirs(idir, exist_ok=True)
    for ext in formats:                                               # stale figures of this folder only
        for path in glob.glob(os.path.join(idir, f"*.{ext}")):
            os.remove(path)
    if os.path.isfile(os.path.join(idir, CANDIDATES_FILE)):
        os.remove(os.path.join(idir, CANDIDATES_FILE))
    if not block["designs"]:
        return []
    cfg = BedReconstructionConfig(raw)
    tdir = os.path.join(run_dir, "tables")
    cells = pd.read_csv(os.path.join(tdir, "cells.csv"))
    steps = pd.read_csv(os.path.join(tdir, "steps.csv"))
    sequences = pd.read_csv(os.path.join(tdir, "sequences.csv"))
    held = pd.read_csv(os.path.join(tdir, "held_out.csv"))
    run_recons = [r for r in raw["reconstructors"] if r in set(cells["reconstructor"])]
    recons = [r for r in run_recons if block["reconstructors"] is None or r in block["reconstructors"]]
    recorded = run_meta.get("model_versions", {})
    changed = [r for r in recons if r in recorded and recorded[r] != _version(r)]
    if changed:
        raise RuntimeError(f"{run_dir}: reconstructor version(s) changed since the run ({changed}); the refit would not "
                           "reproduce the stored scores (G2). Rerun the reconstruction first.")
    combos = _selected(cells, block, list(run_meta.get("task_ids") or dict.fromkeys(cells["task_id"])))
    if combos.empty:
        return []
    tasks = {t.task_id: t for t in build_tasks(cfg) if t.task_id in set(combos["task_id"])}
    protected_rules = cfg.fixed_rules()
    coverage = None if block["interval"] is None else float(block["interval"])
    fmts = tuple(formats)
    written: list[str] = []
    candidates: list[dict[str, Any]] = []
    for task_id, group in combos.groupby("task_id", sort=False):
        task = tasks[task_id]
        protected = sorted({int(s) for r in protected_rules for s in rc.fixed_rule_sites(task, r)})
        split = rc.split_task(task, float(raw["held_out"]["fraction"]), cfg.seed, protected)
        stored_held = np.sort(held.loc[held["task_id"] == task_id, "site"].to_numpy(dtype=int))
        if not np.array_equal(stored_held, split.held_out):
            raise RuntimeError(f"{task_id}: the rebuilt held-out split differs from held_out.csv.")
        for c in group.itertuples():
            rows = sequences[(sequences["task_id"] == task_id) & (sequences["rep"] == c.rep)
                             & (sequences["design_label"] == c.design_label)]
            seq = _sequence(task, split, rows, str(c.design_kind))
            snaps = resolve_snapshots(seq, block["snapshots"])
            stored = steps[(steps["task_id"] == task_id) & (steps["rep"] == c.rep)
                           & (steps["design_label"] == c.design_label)]
            band = coverage if (len(task.axes) == 1 or block["bands_2d"]) else None
            ill = build_illustration(cfg, task, split, seq, design_label=str(c.design_label), rep=int(c.rep),
                                     reconstructors=recons, snapshots=snaps, coverage=band,
                                     dense_points=int(block["dense_points"]), stored=stored,
                                     check_atol=float(block["check_atol"]))
            stem = illustration_file(task_id, str(c.design_label), int(c.rep))
            written += style.save_figure(viz.plot_reconstruction_illustration(ill), idir, stem, formats=fmts)
            row: dict[str, Any] = {"task_id": task_id, "design_label": c.design_label, "rep": int(c.rep),
                                   "design_kind": c.design_kind, **dict(task.meta), "n_sites": task.n_sites,
                                   "n_heldout": int(split.held_out.size), "n_queries": len(seq),
                                   "target_range": float(np.ptp(task.targets())),
                                   "snapshots": ",".join(str(t) for t in snaps)}
            mine = cells[(cells["task_id"] == task_id) & (cells["rep"] == c.rep)
                         & (cells["design_label"] == c.design_label)].set_index("reconstructor")
            for r in recons:
                row[f"final_rmse_norm_all_{r}"] = float(mine.loc[r, "final_rmse_norm_all"])
                row[f"auc_rmse_norm_all_{r}"] = float(mine.loc[r, "auc_rmse_norm_all"])
            row["file"] = f"{ILLUSTRATION_DIR}/{stem}.{fmts[0]}"
            candidates.append(row)
            print(f"[bed_reconstruction] illustration {stem}", flush=True)
    path = os.path.join(idir, CANDIDATES_FILE)
    pd.DataFrame(candidates).to_csv(path, index=False)
    written.append(path)
    return written
