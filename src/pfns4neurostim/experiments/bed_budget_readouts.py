"""E1 readouts of a BED reconstruction run: R^2, region R^2 and regret at declared query counts (``figures.budget_readouts``).

The run's cells store scores, not predicted maps, so the readouts are **derived**: every reconstructor is refitted on the
first t queries of each stored sequence through the path that scored the run (``fit_prefix`` / ``predict_raw``, same
evaluation batch), and R^2, region R^2 and regret are read from that one map. Nothing here enters a cell identity, so the
stored cells of a run keep hitting. The refit's all-site R^2 is compared with ``steps.csv`` (``r2_gap``); the gap is
recorded, not enforced, because a refit on another device can move a GP hyperparameter fit to another optimum.

Block keys: ``budgets`` (query counts), ``match_fixed_sizes`` (also read every sequential design at the size of each
fixed design, so a 19-site design is compared at 19 queries), ``top_fraction`` / ``bottom_fraction`` (regions, by the
ground truth), ``regret`` (x axis of the figure), ``device`` and ``workers`` of the refits.

Writes ``tables/budget_readouts.csv`` (one row per cell and query count), ``budget_readouts_summary.csv``,
``budget_readouts_reference.csv`` (split-half reference per task) and ``figures/budget_readouts/regret_r2_plane``. The
refits are reused while the sequences, model settings and block are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..analysis import bed_budget_readouts as br1
from ..evaluation import reconstruction as rc
from ..visualization import style
from . import bed_reconstruction_figures as figs

__all__ = ["BUDGET_READOUTS_KEYS", "READOUTS_TABLE", "SUMMARY_TABLE", "REFERENCE_TABLE", "validate_budget_readouts",
           "write_budget_readouts"]

#: Keys of the ``figures.budget_readouts`` block (all required).
BUDGET_READOUTS_KEYS: frozenset[str] = frozenset({
    "budgets", "match_fixed_sizes", "top_fraction", "bottom_fraction", "regret", "device", "workers"})
READOUTS_TABLE: str = "budget_readouts.csv"
SUMMARY_TABLE: str = "budget_readouts_summary.csv"
REFERENCE_TABLE: str = "budget_readouts_reference.csv"
_FINGERPRINT: str = "budget_readouts.fingerprint.json"
_FIGURE: str = "regret_r2_plane"
_CELL_COLUMNS: tuple[str, ...] = ("task_id", "rep", "design", "design_label", "design_kind", "acq_type", "design_model",
                                  "reconstructor")


def validate_budget_readouts(block: Mapping[str, Any] | None, n_init: int, budget: int, where: str) -> None:
    """Check a ``figures.budget_readouts`` block (``None`` = no E1 tables or figure).

    Args:
        block: The block.
        n_init: The run's initial queries (no design is scored below).
        budget: The run's query budget.
        where: Config path, for the messages.

    Raises:
        ValueError: On a missing / unknown key, budgets that are not increasing integers in ``n_init .. budget``, a bad
            region fraction, an unknown regret or a bad device / worker count.
    """
    if block is None:
        return
    if not isinstance(block, Mapping) or set(block) != BUDGET_READOUTS_KEYS:
        raise ValueError(f"{where}: figures.budget_readouts must be null or hold exactly {sorted(BUDGET_READOUTS_KEYS)}.")
    budgets = block["budgets"]
    if (not isinstance(budgets, list) or not budgets or not all(type(b) is int for b in budgets)
            or budgets != sorted(set(budgets)) or budgets[0] < n_init or budgets[-1] > budget):
        raise ValueError(f"{where}: figures.budget_readouts.budgets must be increasing integers in [{n_init}, {budget}], "
                         f"got {budgets}.")
    if not isinstance(block["match_fixed_sizes"], bool):
        raise ValueError(f"{where}: figures.budget_readouts.match_fixed_sizes must be a boolean.")
    top, bottom = float(block["top_fraction"]), float(block["bottom_fraction"])
    if not (0.0 < top < 1.0 and 0.0 < bottom < 1.0 and top + bottom <= 1.0):
        raise ValueError(f"{where}: figures.budget_readouts fractions must lie in (0, 1) and sum to at most 1.")
    if block["regret"] not in br1.REGRETS:
        raise ValueError(f"{where}: figures.budget_readouts.regret must be one of {br1.REGRETS}.")
    figs._check_device_workers(block, "budget_readouts", where)


def _readout_task(job: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Worker: every readout row of one task."""
    from .bed_reconstruction import _build  # noqa: PLC0415 - avoids an import cycle with the runner

    state, task_id, block = figs._WORKER, job["task_id"], job["block"]
    cfg, task, split = state["cfg"], state["tasks"][task_id], state["splits"][task_id]
    figs._check_split(task_id, state["held"])
    targets, X_unit = task.targets(), rc.unit_sites(task)             # [S], [S, D]
    seqs = {k: g for k, g in state["sequences"][state["sequences"]["task_id"] == task_id].groupby(["rep", "design_label"])}
    stored = state["steps"][state["steps"]["task_id"] == task_id].set_index(
        ["rep", "design_label", "reconstructor", "n_queries"])["r2_all"]
    rows: list[dict[str, Any]] = []
    for c in job["cells"]:
        seq = figs._sequence(task, split, seqs[(c["rep"], c["design_label"])], c["design_kind"])
        surrogate = _build(cfg, c["reconstructor"])
        for t in br1.read_steps(c["design_kind"], len(seq), block["budgets"], job["matched"]):
            queried = seq.site_indices[:t]
            eval_sites, _ = rc.eval_batch(split, np.asarray(queried, dtype=int))             # [S] scoring order
            pred, _ = rc.predict_prefix(task, seq, t, surrogate, str(cfg.raw["online_y_scaler"]), X_unit[eval_sites])
            mean = np.empty(task.n_sites)                                                    # [S] site order
            mean[eval_sites] = pred
            scores = br1.map_scores(targets, queried, mean, float(block["top_fraction"]), float(block["bottom_fraction"]))
            r2_run = float(stored.loc[(c["rep"], c["design_label"], c["reconstructor"], t)])
            rows.append({**c, "channel": task.meta.get("channel", ""), "n_queries": t, "n_design": len(seq), **scores,
                         "r2_all_run": r2_run, "r2_gap": scores["r2_all"] - r2_run, **br1.coverage(task, queried)})
    return rows


def _fingerprint(cells: pd.DataFrame, sequences: pd.DataFrame, block: Mapping[str, Any], raw: Mapping[str, Any]) -> str:
    """Hash of everything the refits depend on (not ``workers`` or the figure's ``regret``)."""
    from .bed_reconstruction import _raw_model_params, _version  # noqa: PLC0415
    from ..models.registry import MODEL_REGISTRY  # noqa: PLC0415

    recons = sorted(cells["reconstructor"].unique())
    parts = {"cells": cells[list(_CELL_COLUMNS)].astype(str).values.tolist(),
             "sequences": sequences[["task_id", "rep", "design_label", "query", "site", "trial"]].to_csv(index=False),
             "models": {r: [_version(raw, r), _raw_model_params(raw, r) if r in MODEL_REGISTRY else None] for r in recons},
             "y": raw["online_y_scaler"], "block": {k: v for k, v in block.items() if k not in ("workers", "regret")}}
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def write_budget_readouts(run_dir: str, resolved: Mapping[str, Any], block: Mapping[str, Any] | None,
                          formats: Sequence[str]) -> list[str]:
    """Write the E1 tables and figure of a run (module docstring; no-op when ``block`` is None).

    Args:
        run_dir: Run directory (its ``tables/`` must exist).
        resolved: The run's ``config.yaml``.
        block: The ``figures.budget_readouts`` block, or None.
        formats: Figure formats.

    Returns:
        Written paths.
    """
    if block is None:
        return []
    from ..visualization.bed_budget_readouts import plot_regret_r2_plane  # noqa: PLC0415
    from .bed_reconstruction import BedReconstructionConfig, build_tasks  # noqa: PLC0415

    raw = {k: v for k, v in resolved.items() if k != "resolved"}
    validate_budget_readouts(block, int(raw["n_init"]), int(raw["budget"]), os.path.join(run_dir, "config.yaml"))
    tables = figs._run_tables(run_dir)
    cells = tables["cells"]
    figs._checked_recons(run_dir, raw, resolved.get("resolved") or {}, cells, None)
    cells = cells[list(_CELL_COLUMNS)].copy()
    driver = cells["design_model"].fillna("").astype(str)
    cells["design_type"] = np.where(cells["design_kind"] == "active", cells["acq_type"], cells["design"])
    # The observed mean is no surrogate: on a model's design it is a baseline, not a cross reconstruction.
    cells["is_cross"] = ((driver != "") & (driver != cells["reconstructor"].astype(str))
                         & ~cells["reconstructor"].isin(list(rc.BASELINE_RECONSTRUCTORS)))
    fixed = cells[~cells["design_kind"].isin(["active", "ordered"])]["design_label"].unique()
    sizes = tables["sequences"].groupby(["design_label", "task_id", "rep"]).size()
    matched = sorted({int(n) for lab in fixed for n in sizes.loc[lab]}) if block["match_fixed_sizes"] else []
    matched = [n for n in matched if n >= int(raw["n_init"])]         # no sequential design is scored below n_init

    tdir = os.path.join(run_dir, "tables")
    paths = {k: os.path.join(tdir, f) for k, f in (("table", READOUTS_TABLE), ("summary", SUMMARY_TABLE),
                                                   ("reference", REFERENCE_TABLE), ("fp", _FINGERPRINT))}
    fp = _fingerprint(cells, tables["sequences"], block, raw)
    fresh = os.path.isfile(paths["table"]) and os.path.isfile(paths["fp"])
    if fresh:
        with open(paths["fp"], encoding="utf-8") as fh:
            fresh = json.load(fh).get("fingerprint") == fp
    if not fresh:
        jobs = [{"task_id": tid, "cells": g.to_dict("records"), "matched": matched, "block": dict(block)}
                for tid, g in cells.groupby("task_id", sort=False)]
        rows = figs._map(_readout_task, jobs, figs._on_device(raw, str(block["device"])), [j["task_id"] for j in jobs],
                         tables, int(block["workers"]))
        pd.DataFrame([r for part in rows for r in part]).to_csv(paths["table"], index=False)
        with open(paths["fp"], "w", encoding="utf-8") as fh:
            json.dump({"fingerprint": fp}, fh)
    table = pd.read_csv(paths["table"])
    summary = br1.summarise(table)
    summary.to_csv(paths["summary"], index=False)
    wanted = set(cells["task_id"])
    reference = pd.DataFrame([{"task_id": t.task_id, "channel": t.meta.get("channel", ""),
                               **br1.split_half_reference(t, float(block["top_fraction"]), float(block["bottom_fraction"]))}
                              for t in build_tasks(BedReconstructionConfig(raw)) if t.task_id in wanted])
    reference.to_csv(paths["reference"], index=False)
    fig = plot_regret_r2_plane(summary, reference, str(block["regret"]), list(raw["figures"]["curves_exclude"] or []))
    worst = table.loc[table["r2_gap"].abs().idxmax()]
    print(f"[bed_reconstruction] budget readouts: {len(table)} row(s); largest R^2 gap to the run {worst['r2_gap']:+.4f} "
          f"({worst['reconstructor']} on {worst['design_label']}, t={int(worst['n_queries'])})", flush=True)
    return list(paths.values()) + style.save_figure(fig, os.path.join(run_dir, "figures", style.BED_E1_DIR), _FIGURE,
                                                    formats=tuple(formats))
