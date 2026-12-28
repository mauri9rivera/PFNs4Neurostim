"""Prior-predictive check of the synthetic recruitment-curve prior (plan Step 4).

Declared in ``configs/generator/prior_predictive_check_mvp.yaml`` before any real response was read. The check compares
real recruitment curves (the tasks of the Step 8 replay: hbMEP rat and NINDS) with **design-matched** synthetic curves,
and it passes both through **one estimator** (:func:`curve_statistics`). Synthetic knob truths are never compared with
real estimates: the estimator's own error on a sparse, noisy design would otherwise read as a gap in the prior.

Per task, the estimator fits an increasing isotonic regression to the per-intensity means (weighted by trial count),
normalises it by its own range, and reads:

* ``s50_hat`` -- the intensity (MinMax units) where the fit crosses ``half_level`` of its range;
* ``width_hat`` -- the distance between the crossings of ``width_levels`` (10 % and 90 %);
* ``saturated`` -- whether the fit reaches ``saturation_level`` at an intensity ``<= 1 - saturation_tail``;
* ``snr_db_hat`` -- :func:`pfns4neurostim.data.snr.bias_corrected_snr` when enough intensities have repeated trials,
  else the residual SNR about the fit (``snr_method`` records which).

A task whose SNR is below ``flat_snr_db`` (or whose signal is below its noise) is ``flat``: no position, width or
saturation is read from it, and that is recorded rather than filled.

The read-out is reported, never gated (user, 2026-12-07): each real task's percentile among its own synthetic draws,
the share of real tasks inside the declared central band, and the flat and saturated shares on both sides.

Command line (one line)::

    python -m pfns4neurostim.analysis.recruitment_prior_check --config configs/generator/prior_predictive_check_mvp.yaml
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression

from pfns4neurostim.data.recruitment_prior import axes, noise
from pfns4neurostim.data.recruitment_prior.generator import generator_id
from pfns4neurostim.data.snr import bias_corrected_snr
from pfns4neurostim.seeding import rng_for

__all__ = [
    "STATISTICS", "SOURCES", "TaskDesign", "load_check_config", "isotonic_fit", "crossing", "curve_statistics",
    "normalised_fit", "real_designs", "synthetic_trials", "run_check", "percentiles", "summarise", "main",
]

#: Continuous statistics that get a percentile among the design-matched synthetic draws.
STATISTICS: tuple[str, ...] = ("s50_hat", "width_hat", "snr_db_hat")
#: Values of the tidy ``source`` column.
SOURCES: tuple[str, ...] = ("real", "synthetic")
_BC_SNR_STATUS_OK = "ok"
_BC_SNR_BELOW_NOISE = "signal_below_noise"
_BC_SNR_NOT_APPLICABLE = "not_applicable"
_DB_PER_DECADE = 10.0


@dataclass(frozen=True)
class TaskDesign:
    """The stimulation design of one real task, the only thing the synthetic side borrows from it.

    Attributes:
        group: Name of the real-task config the task comes from (a key of ``real_task_configs``).
        task_id: The task's id.
        x: Distinct intensities, MinMax to [0, 1], increasing, shape [S].
        counts: Trials per intensity, shape [S].
    """

    group: str
    task_id: str
    x: np.ndarray
    counts: np.ndarray


def load_check_config(path: str) -> dict[str, Any]:
    """Load the declared check config and the generator config it names.

    Args:
        path: Path of the check YAML.

    Returns:
        The check config, with the loaded generator config under ``'generator'``.
    """
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    with open(cfg["generator_config"], encoding="utf-8") as fh:
        cfg["generator"] = yaml.safe_load(fh)
    return cfg


# ----------------------------------------------------------------------------------------------------------------------
# The estimator (applied identically to real and synthetic tasks)
# ----------------------------------------------------------------------------------------------------------------------
def _site_means(x: np.ndarray, trials: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per-intensity means and trial counts, with fail-fast checks."""
    if len(trials) != len(x) or len(x) < 2:
        raise ValueError(f"need >= 2 intensities with one trial array each, got {len(x)} and {len(trials)}.")
    counts = np.array([len(t) for t in trials], dtype=np.int64)                   # [S]
    if (counts < 1).any():
        raise ValueError("every intensity needs at least one trial.")
    means = np.array([float(np.mean(t)) for t in trials], dtype=np.float64)       # [S]
    if not (np.isfinite(means).all() and np.isfinite(x).all()):
        raise ValueError("non-finite intensity or response.")
    return means, counts


def isotonic_fit(x: np.ndarray, means: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Increasing isotonic fit of the per-intensity means, weighted by trial count.

    Args:
        x: Intensities, increasing, shape [S].
        means: Mean response per intensity, shape [S].
        counts: Trials per intensity (weights), shape [S].

    Returns:
        The fit at ``x``, shape [S].
    """
    return IsotonicRegression(increasing=True).fit_transform(x, means, sample_weight=counts)   # [S]


def crossing(x: np.ndarray, u: np.ndarray, level: float) -> float:
    """First intensity where the piecewise-linear interpolation of ``u`` reaches ``level``.

    Args:
        x: Intensities, increasing, shape [S].
        u: Non-decreasing normalised fit with ``u[0] = 0`` and ``u[-1] = 1``, shape [S].
        level: Level in [0, 1].

    Returns:
        The crossing intensity.
    """
    i = int(np.argmax(u >= level))                 # first index at or above the level (exists: u[-1] = 1)
    if i == 0:
        return float(x[0])
    du = u[i] - u[i - 1]
    return float(x[i - 1] + (level - u[i - 1]) / du * (x[i] - x[i - 1]))


def normalised_fit(x: np.ndarray, trials: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    """The isotonic fit normalised to [0, 1] by its own range (``None`` if the fit is constant).

    Args:
        x: Intensities, increasing, shape [S].
        trials: Responses per intensity.

    Returns:
        The normalised fit, shape [S], or ``None``.
    """
    means, counts = _site_means(x, trials)
    fit = isotonic_fit(x, means, counts)                                            # [S]
    span = float(fit[-1] - fit[0])
    return None if span <= 0.0 else (fit - fit[0]) / span


def _snr(x: np.ndarray, trials: Sequence[np.ndarray], snr_cfg: Mapping[str, Any]) -> tuple[Optional[float], str]:
    """Signal-to-noise ratio of a task: bias-corrected when repeats allow, else residual about the isotonic fit.

    Returns:
        ``(snr_db, method)``; ``snr_db`` is ``None`` when the signal is not above the noise (``method`` says so).
    """
    counts = np.array([len(t) for t in trials])
    bank = np.full((len(trials), int(counts.max())), np.nan)                       # [S, R_max]
    for s, t in enumerate(trials):
        bank[s, : len(t)] = t
    bc = bias_corrected_snr(bank, float(snr_cfg["min_repeated_fraction"]))
    if bc["status"] == _BC_SNR_STATUS_OK:
        return float(bc["snr_db"]), "bias_corrected"
    if bc["status"] == _BC_SNR_BELOW_NOISE:
        return None, "bias_corrected_below_noise"
    if bc["status"] != _BC_SNR_NOT_APPLICABLE or snr_cfg["fallback"] != "residual_about_fit":
        raise ValueError(f"unexpected SNR status {bc['status']!r} or fallback {snr_cfg['fallback']!r}.")
    means, _ = _site_means(x, trials)
    fit = isotonic_fit(x, means, counts)                                            # [S]
    fit_per_trial = np.repeat(fit, counts)                                          # [n]
    y = np.concatenate([np.asarray(t, dtype=np.float64) for t in trials])           # [n]
    noise_power = float(np.mean((y - fit_per_trial) ** 2))
    signal_power = float(np.var(fit_per_trial))
    if noise_power <= 0.0 or signal_power <= 0.0:
        return None, "residual_below_noise"
    return _DB_PER_DECADE * float(np.log10(signal_power / noise_power)), "residual"


def curve_statistics(x: np.ndarray, trials: Sequence[np.ndarray], stats_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The declared statistics of one task (the same function for real and synthetic tasks).

    Args:
        x: Distinct intensities in [0, 1], increasing, shape [S].
        trials: Responses per intensity (``len(trials) == S``).
        stats_cfg: The ``statistics`` block of the check config.

    Returns:
        ``snr_db_hat`` (``None`` below the noise), ``snr_method``, ``flat`` and, for a non-flat task, ``s50_hat``,
        ``width_hat`` and ``saturated`` (``None`` for a flat one).
    """
    x = np.asarray(x, dtype=np.float64)
    snr_db, method = _snr(x, trials, stats_cfg["snr"])
    u = normalised_fit(x, trials)
    flat = snr_db is None or snr_db < float(stats_cfg["flat_snr_db"]) or u is None
    out: dict[str, Any] = {"snr_db_hat": snr_db, "snr_method": method, "flat": bool(flat),
                           "s50_hat": None, "width_hat": None, "saturated": None}
    if flat:
        return out
    low, high = (float(v) for v in stats_cfg["width_levels"])
    out["s50_hat"] = crossing(x, u, float(stats_cfg["half_level"]))
    out["width_hat"] = crossing(x, u, high) - crossing(x, u, low)
    out["saturated"] = bool(crossing(x, u, float(stats_cfg["saturation_level"]))
                            <= 1.0 - float(stats_cfg["saturation_tail"]))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Real designs and design-matched synthetic draws
# ----------------------------------------------------------------------------------------------------------------------
def real_designs(cfg: Mapping[str, Any], data_root: str) -> list[tuple[TaskDesign, list[np.ndarray]]]:
    """Build every real task of the declared replay configs, as (design, trials per intensity).

    Args:
        cfg: The check config.
        data_root: Root of the data folder (overrides each replay config's ``data_root``).

    Returns:
        One entry per task, in config then task order.
    """
    from pfns4neurostim.experiments.bed_reconstruction import build_tasks, load_bed_reconstruction_config  # noqa: PLC0415

    out: list[tuple[TaskDesign, list[np.ndarray]]] = []
    for group, path in cfg["real_task_configs"].items():
        recon_cfg = load_bed_reconstruction_config(path, [f"data_root={data_root}"])
        for task in build_tasks(recon_cfg):
            raw_x = np.asarray(task.X_sites, dtype=np.float64)                      # [S, D]
            if raw_x.shape[1] != 1:
                raise ValueError(f"{task.task_id}: the prior is one-dimensional, got {raw_x.shape[1]} axes.")
            order = np.argsort(raw_x[:, 0])
            xs = raw_x[order, 0]                                                    # [S]
            span = float(xs[-1] - xs[0])
            if span <= 0.0:
                raise ValueError(f"{task.task_id}: a single intensity cannot be MinMax-scaled.")
            trials = [np.asarray(task.trials[i], dtype=np.float64) for i in order]
            design = TaskDesign(group=group, task_id=task.task_id, x=(xs - xs[0]) / span,
                                counts=np.array([len(t) for t in trials], dtype=np.int64))
            out.append((design, trials))
    return out


def synthetic_trials(gen_cfg: Mapping[str, Any], design: TaskDesign, rng: np.random.Generator
                     ) -> tuple[list[np.ndarray], dict[str, Any]]:
    """One synthetic curve from the declared generator, observed on a real task's design.

    Args:
        gen_cfg: The generator config.
        design: The real task's intensities and trial counts.
        rng: The draw's random stream.

    Returns:
        ``(trials per intensity, truth)``; ``truth`` holds the curve's family, moment case, s50 and rise width.
    """
    params, curve, _ = axes.sample_visible_curve(gen_cfg, rng)
    grid = np.linspace(0.0, 1.0, int(gen_cfg["store"]["mean_grid_points"]))         # [n_grid]
    knobs = noise.sample_noise_knobs(gen_cfg["noise"], params.moment_case, rng)
    solved = noise.solve_noise(curve(grid), params.offset, knobs, gen_cfg["noise"], rise=params.rise)
    x_trials = np.repeat(design.x, design.counts)                                    # [n]
    y = noise.draw_responses(curve(x_trials), params.offset, solved, rng)          # [n]
    split = np.split(y, np.cumsum(design.counts)[:-1])
    truth = {"family": params.family, "moment_case": params.moment_case, "s50_true": params.s50,
             "rise_width_true": params.rise_width}
    return split, truth


def run_check(cfg: Mapping[str, Any], data_root: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Statistics of every real task and of its design-matched synthetic draws.

    Args:
        cfg: The check config (with ``'generator'`` loaded).
        data_root: Data folder.

    Returns:
        ``(tidy, curves)``: one row per (task, source, draw) with the statistics; and the normalised fits (long
        format) of the real tasks and of the first ``figure.synthetic_curves_per_task`` draws per task.
    """
    gen_cfg = cfg["generator"]
    syn = cfg["synthetic"]
    n_draws = int(syn["n_synthetic_per_task"])
    n_curves = int(cfg["figure"]["synthetic_curves_per_task"])
    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []

    def record(design: TaskDesign, source: str, draw: int, trials: Sequence[np.ndarray], extra: Mapping[str, Any]
               ) -> None:
        stats = curve_statistics(design.x, trials, cfg["statistics"])
        rows.append({"group": design.group, "task_id": design.task_id, "source": source, "draw": draw,
                     "n_sites": len(design.x), "n_trials": int(design.counts.sum()), **stats, **extra})
        if source == "real" or draw < n_curves:
            u = normalised_fit(design.x, trials)
            if u is not None:
                curves.extend({"group": design.group, "task_id": design.task_id, "source": source, "draw": draw,
                               "x": float(xi), "u": float(ui)} for xi, ui in zip(design.x, u))

    for design, trials in real_designs(cfg, data_root):
        record(design, "real", -1, trials, {})
        for m in range(n_draws):
            rng = rng_for(syn["seed_key"], design.group, design.task_id, m, base_seed=int(gen_cfg["seed"]))
            s_trials, truth = synthetic_trials(gen_cfg, design, rng)
            record(design, "synthetic", m, s_trials, truth)
    return pd.DataFrame(rows), pd.DataFrame(curves)


# ----------------------------------------------------------------------------------------------------------------------
# Read-out
# ----------------------------------------------------------------------------------------------------------------------
def percentiles(tidy: pd.DataFrame, readout: Mapping[str, Any]) -> pd.DataFrame:
    """Each non-flat real task's mid-rank percentile among its own non-flat synthetic draws, per statistic.

    Args:
        tidy: Output of :func:`run_check`.
        readout: The ``readout`` block.

    Returns:
        One row per (real task, statistic): ``percentile`` (NaN with ``status = 'too_few_synthetic'`` when fewer
        than ``min_synthetic_for_percentile`` non-flat draws exist), ``inside`` and ``n_synthetic``.
    """
    low, high = (float(v) for v in readout["central_band"])
    min_n = int(readout["min_synthetic_for_percentile"])
    out: list[dict[str, Any]] = []
    for (group, task_id), task in tidy.groupby(["group", "task_id"], sort=False):
        real = task[task["source"] == "real"].iloc[0]
        if bool(real["flat"]):
            continue
        syn = task[(task["source"] == "synthetic") & ~task["flat"].astype(bool)]
        for stat in STATISTICS:
            values = syn[stat].astype(float).to_numpy()                                   # [n_syn]
            row = {"group": group, "task_id": task_id, "statistic": stat, "real": float(real[stat]),
                   "n_synthetic": len(values)}
            if len(values) < min_n:
                row.update(percentile=float("nan"), inside=False, status="too_few_synthetic")
            else:
                pct = (np.sum(values < row["real"]) + 0.5 * np.sum(values == row["real"])) / len(values)
                row.update(percentile=float(pct), inside=bool(low <= pct <= high), status="ok")
            out.append(row)
    return pd.DataFrame(out)


def summarise(tidy: pd.DataFrame, pct: pd.DataFrame) -> pd.DataFrame:
    """Per config group: share of real tasks inside the band per statistic, and flat / saturated shares on both sides.

    Args:
        tidy: Output of :func:`run_check`.
        pct: Output of :func:`percentiles`.

    Returns:
        One row per (group, quantity): ``real``, ``synthetic`` (shares; ``synthetic`` empty for band shares) and the
        counts behind them.
    """
    rows: list[dict[str, Any]] = []
    for group, g in tidy.groupby("group", sort=False):
        real, syn = g[g["source"] == "real"], g[g["source"] == "synthetic"]
        rows.append({"group": group, "quantity": "flat_share", "real": float(real["flat"].mean()),
                     "synthetic": float(syn["flat"].mean()), "n_real": len(real), "n_synthetic": len(syn)})
        real_nf, syn_nf = real[~real["flat"].astype(bool)], syn[~syn["flat"].astype(bool)]
        rows.append({"group": group, "quantity": "saturated_share",
                     "real": float(real_nf["saturated"].astype(float).mean()) if len(real_nf) else float("nan"),
                     "synthetic": float(syn_nf["saturated"].astype(float).mean()) if len(syn_nf) else float("nan"),
                     "n_real": len(real_nf), "n_synthetic": len(syn_nf)})
        gp = pct[(pct["group"] == group) & (pct["status"] == "ok")] if len(pct) else pct
        for stat in STATISTICS:
            sp = gp[gp["statistic"] == stat] if len(gp) else gp
            rows.append({"group": group, "quantity": f"inside_band_{stat}",
                         "real": float(sp["inside"].mean()) if len(sp) else float("nan"), "synthetic": float("nan"),
                         "n_real": len(sp), "n_synthetic": float("nan")})
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the check (or rebuild its figure from the run's CSVs) and write the run directory.

    Args:
        argv: Command-line arguments.

    Returns:
        Exit code 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", required=True, help="Declared check YAML.")
    parser.add_argument("--data-root", default=None, help="Data folder (default: the config's data_root).")
    parser.add_argument("--replot", action="store_true", help="Rebuild the figure from the run's CSVs only.")
    args = parser.parse_args(argv)

    from pfns4neurostim.visualization.recruitment_prior import prior_predictive_check  # noqa: PLC0415

    cfg = load_check_config(args.config)
    run_dir = os.path.join(cfg["output_root"], generator_id(cfg["generator"]))
    if not args.replot:
        tidy, curves = run_check(cfg, args.data_root or cfg["data_root"])
        pct = percentiles(tidy, cfg["readout"])
        summary = summarise(tidy, pct)
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump({k: v for k, v in cfg.items()}, fh, sort_keys=False)
        for name, frame in (("tidy", tidy), ("curves", curves), ("percentiles", pct), ("summary", summary)):
            frame.to_csv(os.path.join(run_dir, f"{name}.csv"), index=False)
    tidy = pd.read_csv(os.path.join(run_dir, "tidy.csv"))
    curves = pd.read_csv(os.path.join(run_dir, "curves.csv"))
    summary = pd.read_csv(os.path.join(run_dir, "summary.csv"))
    for path in prior_predictive_check(tidy, curves, summary, run_dir):
        print(path)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
