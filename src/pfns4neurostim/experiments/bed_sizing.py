"""GPU sizing of the BED fantasy criteria (Hyp D, task plan Step 11; written 2026-11-30).

The Narval GPU pilot of the fantasy criteria timed out at 2 h without finishing one design cell, so nothing measured
survived it. This entry point measures instead of running designs: for a few tasks of a BED reconstruction config, at a
few context sizes t, it scores every unobserved candidate once with each criterion (``eig``, ``imse``, ``epig``) at each
stratum count K, through the deployed fantasy engine of the design model, and writes one row per measurement **as soon
as it is taken** (``sizing.csv``):

* wall clock of the whole scoring call, and per candidate;
* GPU peak memory of the call (``torch.cuda.max_memory_allocated``) and the device the network ran on;
* agreement with the reference K (Spearman rank correlation of the candidate scores, and whether the top candidate is the
  same), so a smaller K can be validated against a reference K (the 2026-11-30 sizing against K = 64 set the
  ``BEDParams.n_strata`` default to 32 on 2026-12-01).

``max_variance`` (one predictive, no fantasy) is timed beside them as the floor. At the end, ``projection.csv``
extrapolates the cost of one design cell and of the whole config (every task x rep x design model) for each
(criterion, K): the per-candidate time is interpolated in t from the measurements and multiplied by the number of
candidates at each step of the config's own budget. The projection is an estimate for sizing an sbatch request, not a
result.

The context of a measurement is a uniform draw of t distinct pool sites (seeded by task and t) with their recorded
values, scaled by the config's ``online_y_scaler``: the same context the design loop would build after t queries of a
random design. Nothing here enters the cell cache.

    python -m pfns4neurostim bed_sizing --config configs/experiment/bed_reconstruction_sparc9_cervical.yaml --sizing configs/bed_sizing/sparc9_cervical.yaml --set device=cuda --bed-log candidate
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import yaml
from scipy import stats

from ..data.bed_tasks import ReconTask
from ..data.preprocessing import make_recon_y_scaler
from ..evaluation import reconstruction as rc
from ..evaluation.bed_logging import BED_LOG_MODES, configure_bed_logging, device_banner
from ..models.fantasy import fantasy_eig, fantasy_epig, fantasy_imse, predictive_variance
from ..seeding import rng_for, set_seed

__all__ = ["SIZING_KEYS", "FANTASY_CRITERIA", "SizingContext", "load_sizing", "measure_task", "project_costs",
           "run_sizing", "main"]

#: Keys of a sizing YAML (``configs/bed_sizing/``), all required.
SIZING_KEYS: frozenset[str] = frozenset({
    "model", "criteria", "n_tasks", "context_sizes", "n_strata", "reference_strata", "max_candidates",
    "tail_measure", "time_budget_s", "output_root", "tag",
})
#: Criteria that average over K fantasies per candidate.
FANTASY_CRITERIA: tuple[str, ...] = ("eig", "imse", "epig")

SIZING_COLUMNS: tuple[str, ...] = (
    "task_id", "pool_size", "t", "n_candidates", "criterion", "n_strata", "wall_s", "s_per_candidate",
    "gpu_peak_mib", "device", "engine", "spearman_vs_ref", "top1_matches_ref",
)
PROJECTION_COLUMNS: tuple[str, ...] = (
    "criterion", "n_strata", "s_per_candidate_min", "s_per_candidate_max", "cell_s_median", "cell_s_max", "n_cells",
    "total_gpu_h",
)


@dataclass(frozen=True)
class SizingContext:
    """What a measurement needs from the BED reconstruction config.

    Attributes:
        build_model: Returns a fresh design surrogate (adapter) of the sized model, on the run's device.
        online_y: y scaler mode of the design fits.
        requery: Trial-serving rule.
        held_out_fraction: Held-out share of each task's sites (the pool is the rest).
        seed: Base seed.
        budget: Total queries per design, ``n_init`` included.
        n_init: Initial queries.
        n_reps: Repetitions per design.
        protected: Returns a task's sites that are protected from the held-out set (the fixed designs' sites).
    """

    build_model: Callable[[], Any]
    online_y: str
    requery: bool
    held_out_fraction: float
    seed: int
    budget: int
    n_init: int
    n_reps: int
    protected: Callable[[ReconTask], Sequence[int]]


def load_sizing(path: str) -> dict[str, Any]:
    """Read and check a sizing YAML.

    Args:
        path: ``configs/bed_sizing/<name>.yaml``.

    Returns:
        The sizing block.

    Raises:
        ValueError: On an unknown or missing key, an unknown criterion, or a reference K that is not measured.
    """
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    unknown, missing = set(raw) - SIZING_KEYS, SIZING_KEYS - set(raw)
    if unknown or missing:
        raise ValueError(f"{path}: unknown key(s) {sorted(unknown)}, missing key(s) {sorted(missing)}.")
    bad = [c for c in raw["criteria"] if c not in FANTASY_CRITERIA]
    if bad:
        raise ValueError(f"{path}: criteria must be among {list(FANTASY_CRITERIA)}, got {bad}.")
    if int(raw["reference_strata"]) not in [int(k) for k in raw["n_strata"]]:
        raise ValueError(f"{path}: reference_strata {raw['reference_strata']} must be one of n_strata {raw['n_strata']}.")
    if min(int(t) for t in raw["context_sizes"]) < 2:
        raise ValueError(f"{path}: every context size must be >= 2 (a fantasy needs a non-flat context).")
    return raw


def _gpu() -> Any | None:
    """The torch module when a model has already imported it and a CUDA device is visible, else ``None``."""
    torch = sys.modules.get("torch")
    return torch if torch is not None and torch.cuda.is_available() else None


def _timed(fn: Callable[[], np.ndarray]) -> tuple[np.ndarray, float, float]:
    """Run ``fn`` and return ``(scores, wall seconds, GPU peak MiB or NaN)``."""
    torch = _gpu()
    if torch is not None:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    scores = np.asarray(fn(), dtype=np.float64)
    if torch is not None:
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    peak = float(torch.cuda.max_memory_allocated() / 2 ** 20) if torch is not None else float("nan")
    return scores, wall, peak


def _agreement(scores: np.ndarray, ref: np.ndarray | None) -> tuple[float, float]:
    """Spearman correlation with the reference scores and whether both pick the same top candidate (NaN without one)."""
    if ref is None or scores.size < 2:
        return float("nan"), float("nan")
    rho = stats.spearmanr(scores, ref).statistic
    return float(rho), float(int(np.argmax(scores)) == int(np.argmax(ref)))


def measure_task(task: ReconTask, ctx: SizingContext, sizing: dict[str, Any],
                 write: Callable[[dict[str, Any]], None], deadline: float) -> int:
    """Measure every (t, criterion, K) of one task; each row is handed to ``write`` as soon as it is taken.

    Args:
        task: The task.
        ctx: Settings from the reconstruction config.
        sizing: The sizing block.
        write: Called with each row (keys :data:`SIZING_COLUMNS`).
        deadline: ``time.perf_counter()`` value after which no new measurement starts.

    Returns:
        Rows written.
    """
    split = rc.split_task(task, ctx.held_out_fraction, ctx.seed, ctx.protected(task))
    pool = split.pool                                                               # [P]
    X_pool = rc.unit_sites(task)[pool]                                              # [P, D]
    tail = str(sizing["tail_measure"])
    ref_k = int(sizing["reference_strata"])
    ks = [ref_k] + sorted({int(k) for k in sizing["n_strata"]} - {ref_k}, reverse=True)   # reference first
    cap = int(sizing["max_candidates"])
    n_rows = 0
    for t in sorted(int(v) for v in sizing["context_sizes"]):
        if t >= pool.size or time.perf_counter() > deadline:
            continue
        rng = rng_for(task.task_id, "bed_sizing", t, base_seed=ctx.seed)
        observed = rng.choice(pool.size, size=t, replace=False)                     # [t] pool positions
        server = rc.TrialServer(task, ctx.requery)
        y_obs = np.array([server.draw(int(pool[p]))[0] for p in observed], dtype=np.float64)   # [t]
        if float(np.ptp(y_obs)) == 0.0:
            print(f"[bed_sizing] {task.task_id} t={t}: flat context, skipped", flush=True)
            continue
        scaler = make_recon_y_scaler(ctx.online_y)
        y_fit = scaler.fit(y_obs).transform(y_obs) if scaler.active else y_obs       # [t]
        X_ctx = X_pool[observed]                                                    # [t, D]
        free = np.setdiff1d(np.arange(pool.size), observed)                        # [P - t]
        if 0 < cap < free.size:
            free = np.sort(rng.choice(free, size=cap, replace=False))
        cand = X_pool[free]                                                         # [n, D]
        surrogate = ctx.build_model()
        surrogate.fit(X_ctx, y_fit)
        engine = surrogate.fantasy_engine()
        engine.fit(X_ctx, y_fit)
        base = {"task_id": task.task_id, "pool_size": int(pool.size), "t": t, "n_candidates": int(cand.shape[0])}

        def emit(criterion: str, k: int | None, wall: float, peak: float, rho: float, top1: float) -> None:
            write({**base, "criterion": criterion, "n_strata": "" if k is None else k, "wall_s": wall,
                   "s_per_candidate": wall / max(1, cand.shape[0]), "gpu_peak_mib": peak,
                   "device": getattr(engine, "device_used", "n/a"), "engine": engine.name,
                   "spearman_vs_ref": rho, "top1_matches_ref": top1})

        _, wall, peak = _timed(lambda: predictive_variance(engine, cand, tail))
        emit("max_variance", None, wall, peak, float("nan"), float("nan"))
        n_rows += 1
        for criterion in sizing["criteria"]:
            ref: np.ndarray | None = None
            for k in ks:
                if time.perf_counter() > deadline:
                    print(f"[bed_sizing] time budget reached; stopping before {criterion} K={k} on {task.task_id} "
                          f"t={t}", flush=True)
                    return n_rows
                if criterion == "eig":
                    fn = lambda k=k: fantasy_eig(engine, cand, k, tail)                         # noqa: E731
                elif criterion == "imse":
                    fn = lambda k=k: -fantasy_imse(engine, cand, X_pool, k, tail)              # noqa: E731
                else:
                    fn = lambda k=k: fantasy_epig(engine, cand, X_pool, k, tail)               # noqa: E731
                scores, wall, peak = _timed(fn)
                if k == ref_k:
                    ref = scores
                rho, top1 = _agreement(scores, None if k == ref_k else ref)
                emit(criterion, k, wall, peak, rho, top1)
                n_rows += 1
                print(f"[bed_sizing] {task.task_id} t={t} {criterion} K={k}: {wall:.1f} s for {cand.shape[0]} "
                      f"candidate(s), rho vs K={ref_k} {rho:.3f}", flush=True)
    return n_rows


def project_costs(rows: Sequence[dict[str, Any]], pool_sizes: Sequence[int], ctx: SizingContext,
                  max_candidates: int) -> list[dict[str, Any]]:
    """Extrapolate the GPU time of one design cell and of the whole config per (criterion, K).

    For each (criterion, K) the per-candidate time is interpolated linearly in t over the measured context sizes (held
    constant outside them); a step with context t scores ``min(pool - t, max_candidates or inf)`` candidates, and a cell
    runs t = n_init .. budget - 1. The config total is the sum over its tasks' pools, times ``n_reps``.

    Args:
        rows: Measurement rows (:data:`SIZING_COLUMNS`).
        pool_sizes: Pool size of every task of the config (not only the sized ones).
        ctx: Budget, n_init and n_reps of the config.
        max_candidates: Candidate cap per step (0 = every unobserved pool site), as the deployed ``n_candidates``.

    Returns:
        One row per (criterion, K) (:data:`PROJECTION_COLUMNS`); a single design model per cell.
    """
    groups: dict[tuple[str, int], dict[int, list[float]]] = {}
    for r in rows:
        if r["criterion"] not in FANTASY_CRITERIA:
            continue
        groups.setdefault((str(r["criterion"]), int(r["n_strata"])), {}).setdefault(int(r["t"]), []).append(
            float(r["s_per_candidate"]))
    out = []
    steps = np.arange(int(ctx.n_init), int(ctx.budget))                              # context size at each step
    for (criterion, k), by_t in sorted(groups.items()):
        ts = np.array(sorted(by_t), dtype=np.float64)
        per = np.array([float(np.mean(by_t[int(t)])) for t in ts], dtype=np.float64)
        rate = np.interp(steps, ts, per)                                            # [n_steps] s per candidate
        cells = []
        for pool in pool_sizes:
            n_cand = np.clip(int(pool) - steps, 0, None).astype(np.float64)         # [n_steps]
            if max_candidates > 0:
                n_cand = np.minimum(n_cand, float(max_candidates))
            cells.append(float(np.sum(rate * n_cand)))
        cells_arr = np.asarray(cells)
        out.append({"criterion": criterion, "n_strata": k, "s_per_candidate_min": float(per.min()),
                    "s_per_candidate_max": float(per.max()), "cell_s_median": float(np.median(cells_arr)),
                    "cell_s_max": float(cells_arr.max()), "n_cells": len(pool_sizes) * int(ctx.n_reps),
                    "total_gpu_h": float(cells_arr.sum() * int(ctx.n_reps) / 3600.0)})
    return out


def run_sizing(ctx: SizingContext, sizing: dict[str, Any], tasks: Sequence[ReconTask],
               all_tasks: Sequence[ReconTask], out_dir: str) -> dict[str, str]:
    """Measure the first ``n_tasks`` tasks, then project the cost of ``all_tasks``.

    Args:
        ctx: Settings from the reconstruction config.
        sizing: The sizing block.
        tasks: Tasks to measure.
        all_tasks: Every task of the config (for the projection).
        out_dir: Output folder (``sizing.csv``, ``projection.csv``).

    Returns:
        Paths written.
    """
    os.makedirs(out_dir, exist_ok=True)
    sizing_path = os.path.join(out_dir, "sizing.csv")
    deadline = time.perf_counter() + float(sizing["time_budget_s"])
    rows: list[dict[str, Any]] = []
    with open(sizing_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SIZING_COLUMNS))
        writer.writeheader()
        handle.flush()

        def write(row: dict[str, Any]) -> None:
            rows.append(row)
            writer.writerow(row)
            handle.flush()

        for task in tasks:
            measure_task(task, ctx, sizing, write, deadline)
    pools = [int(rc.split_task(t, ctx.held_out_fraction, ctx.seed, ctx.protected(t)).pool.size) for t in all_tasks]
    proj = project_costs(rows, pools, ctx, int(sizing["max_candidates"]))
    proj_path = os.path.join(out_dir, "projection.csv")
    with open(proj_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PROJECTION_COLUMNS))
        writer.writeheader()
        writer.writerows(proj)
    return {"sizing": sizing_path, "projection": proj_path}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m pfns4neurostim bed_sizing``).

    Args:
        argv: Arguments.

    Returns:
        Exit code.
    """
    from .bed_reconstruction import _build, build_tasks, load_bed_reconstruction_config  # noqa: PLC0415

    p = argparse.ArgumentParser(prog="pfns4neurostim bed_sizing", description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True, help="the BED reconstruction config whose tasks and settings are sized")
    p.add_argument("--sizing", required=True, help="configs/bed_sizing/<name>.yaml")
    p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides of the reconstruction config")
    p.add_argument("--bed-log", choices=sorted(BED_LOG_MODES), default="step",
                   help="progress lines to stdout (default 'step'; 'candidate' adds one per scored candidate)")
    args = p.parse_args(list(argv) if argv is not None else None)
    configure_bed_logging(args.bed_log)
    cfg = load_bed_reconstruction_config(args.config, args.set)
    sizing = load_sizing(args.sizing)
    set_seed(cfg.seed)
    banner = device_banner()
    print(f"[bed_sizing] {banner}", flush=True)
    model = str(sizing["model"])
    ctx = SizingContext(
        build_model=lambda: _build(cfg, model), online_y=str(cfg.raw["online_y_scaler"]),
        requery=bool(cfg.raw["requery"]), held_out_fraction=float(cfg.raw["held_out"]["fraction"]), seed=cfg.seed,
        budget=int(cfg.raw["budget"]), n_init=int(cfg.raw["n_init"]), n_reps=int(cfg.raw["n_reps"]),
        protected=lambda task: sorted({int(s) for r in cfg.fixed_rules() for s in rc.fixed_rule_sites(task, r)}))
    all_tasks = build_tasks(cfg)
    tasks = all_tasks[: int(sizing["n_tasks"])]
    out_dir = os.path.join(str(sizing["output_root"]), cfg.dataset, str(sizing["tag"]))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump({"sizing": sizing, "reconstruction_config": args.config, "overrides": list(args.set),
                        "device": banner, "budget": ctx.budget, "n_init": ctx.n_init, "n_reps": ctx.n_reps,
                        "n_tasks_in_config": len(all_tasks)}, handle, sort_keys=False)
    print(f"[bed_sizing] {len(tasks)} of {len(all_tasks)} task(s), model {model}, criteria {sizing['criteria']}, "
          f"K {sizing['n_strata']}, t {sizing['context_sizes']}", flush=True)
    for name, path in run_sizing(ctx, sizing, tasks, all_tasks, out_dir).items():
        print(f"[bed_sizing] {name}: {path}", flush=True)
    return 0
