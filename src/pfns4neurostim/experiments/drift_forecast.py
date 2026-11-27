"""Rolling-origin next-sweep forecasts of the rat3 spinal sessions (Hyp E, task-plan Step 4).

::

    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_spinal.yaml
    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_spinal.yaml --dry-run
    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_spinal.yaml --set implants=[rat3_C6_300uA] tag=c6
    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_spinal.yaml --replot
    python -m pfns4neurostim drift_forecast --run-dir output/drift/spinal/baseline --replot

For every channel (implant x muscle) and every forecast origin ``k`` (first, stride from the config), each model is fitted
on all trials of sweeps ``<= k`` and forecasts every stimulation of sweep ``k + 1`` (one sweep ahead). One origin set is
shared by every model. Scores (CRPS, causal-bin log score, PIT) are computed through
:class:`~pfns4neurostim.models.forecast.ForecastPredictive` only, so any forecaster honouring the contract of
``models/forecast.py`` runs here. Electrode choice (argmax of the predicted mean over the grid at ``t = k + 1``) is
scored against the +-1-sweep window ground truth.

**Cells.** One cell = (implant, muscle, model, origin), cached through :mod:`pfns4neurostim.evaluation.cache` under
``<cells_root>/spinal/drift_forecast/``; a re-run resumes, and ``implants`` / ``muscles`` / ``run_models`` split a run
over jobs. Cell identity: the cache version, the loader cohort, the response rule, implant, muscle, origin, the model key,
its version string and params, the score settings, the base seed and the device; for bar-predictive (TabPFN) rows also
the levels of the stored central-interval quantiles (``obs`` columns ``q_lo`` / ``q_hi``; Gaussian rows derive theirs
from the mean and SD).

Writes ``<output_root>/spinal/<tag>/``: ``config.yaml`` (resolved, with the loader cohort and model versions) and
``tables/`` (``obs.csv.gz``, ``origins.csv``, ``channel_scores.csv``, ``channel_contrasts.csv``, ``contrasts.csv``,
``pit_hist.csv``). A run writes no figures; ``--replot`` (module ``drift_forecast_figures``) rebuilds ``figures/`` from
the tables, fitting nothing (the *Within-session drift tracking* figure itself is task-plan Step 7). Nothing here is a
test: there is no margin, tie rule or verdict (log 2026-11-25, "pure diagnosis").
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from scipy.stats import qmc

from ..config import apply_overrides
from ..data.loaders import spinal_ordered
from ..evaluation import forecast_scores as fs
from ..evaluation.cache import CellStore, cell_key, load_cell
from ..models.forecast import DRIFT_MODEL_KEYS, DRIFT_PREDICTIVE_KIND, DriftForecaster
from ..seeding import rng_for, seed_for, set_seed

__all__ = [
    "DRIFT_FORECAST_CACHE_VERSION",
    "DriftForecastConfig",
    "ChannelData",
    "CellSpec",
    "load_drift_forecast_config",
    "origins_for",
    "scale_xy",
    "window_ground_truth",
    "electrode_choice",
    "build_channels",
    "band_levels",
    "enumerate_cells",
    "compute_cell",
    "bootstrap_mean_ci",
    "assemble_tables",
    "run",
    "main",
]

#: Bump to invalidate every cached drift-forecast cell (a change to the cell computation or its scoring).
DRIFT_FORECAST_CACHE_VERSION: int = 1
_DATASET: str = "spinal"
_CELL_EXPERIMENT: str = "drift_forecast"
_KEYS: dict[str, set[str]] = {
    "": {"experiment", "implants", "muscles", "response", "data_root", "output_root", "cells_root", "tag", "seed",
         "device", "origins", "gt_window_sweeps", "run_models", "models", "contrasts", "scores", "bootstrap",
         "context_sampling"},
    "origins": {"first", "stride"},
    "scores": {"crps_levels", "log_score_bins", "log_score_floor", "pit_bins", "pit_coverage"},
    "bootstrap": {"n_boot", "ci_level"},
}
_CONTRAST_KEYS: set[str] = {"a", "b", "role"}
_SAMPLING_KEYS: set[str] = {"method", "n_per_sweep", "n_draws", "include_full_array"}
#: Version of the context-sampling scheme (in the cell identity of every subsampled cell).
CONTEXT_SAMPLING_VERSION: int = 1
#: Sampling label of the cells fitted on the whole array (the baseline cells).
FULL_ARRAY: str = "full"
#: The score settings a cell's stored arrays depend on; ``pit_bins`` / ``pit_coverage`` only shape the tables, so
#: changing them never invalidates a cached cell.
_CELL_SCORE_KEYS: tuple[str, ...] = ("crps_levels", "log_score_bins", "log_score_floor")

ModelFactory = Callable[..., DriftForecaster]
VersionFn = Callable[[str, Mapping[str, Any]], str]


@dataclass(frozen=True)
class DriftForecastConfig:
    """Resolved drift-forecast config (every value from the YAML or ``--set``)."""

    raw: dict[str, Any]

    @property
    def run_dir(self) -> str:
        return os.path.join(str(self.raw["output_root"]), _DATASET, str(self.raw["tag"]))

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def model_keys(self) -> list[str]:
        """Models computed this run (``run_models``, or every configured model when it is null)."""
        run_models = self.raw["run_models"]
        return list(self.raw["models"]) if run_models is None else list(run_models)


def _check_keys(raw: dict[str, Any], path: str) -> None:
    """Raise on an unknown or missing key in any scope of the config."""
    for scope, allowed in _KEYS.items():
        node: Any = raw
        for part in [p for p in scope.split(".") if p]:
            node = node.get(part, {}) if isinstance(node, dict) else {}
        if not isinstance(node, dict):
            raise ValueError(f"{path}: {scope!r} must be a mapping.")
        unknown, missing = set(node) - allowed, allowed - set(node)
        if unknown:
            raise ValueError(f"{path}: unknown key(s) {sorted(unknown)} under {scope or 'top level'!r}.")
        if missing:
            raise ValueError(f"{path}: missing key(s) {sorted(missing)} under {scope or 'top level'!r}.")


def load_drift_forecast_config(path: str, overrides: Sequence[str] | None = None) -> DriftForecastConfig:
    """Load, override and validate a drift-forecast config.

    The model params are *not* validated here: they are passed verbatim to ``build_drift_model``, which rejects an
    unknown one.

    Args:
        path: YAML path.
        overrides: Dotted ``key=value`` overrides (never invent keys).

    Returns:
        The resolved config.

    Raises:
        ValueError: On a missing / unknown key, a wrong ``experiment`` value, an unknown ``response``, an unknown model
            key, a malformed contrast or an out-of-range score / bootstrap setting.
    """
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if overrides:
        raw = apply_overrides(raw, list(overrides))
    _check_keys(raw, path)
    if raw["experiment"] != "drift_forecast":
        raise ValueError(f"{path}: experiment must be 'drift_forecast', got {raw['experiment']!r}.")
    if raw["response"] not in ("evoked", "filtered"):
        raise ValueError(f"{path}: response must be 'evoked' or 'filtered', got {raw['response']!r}.")
    if not raw["implants"]:
        raise ValueError(f"{path}: implants is empty.")
    models = raw["models"]
    if not isinstance(models, dict) or not models:
        raise ValueError(f"{path}: models must be a non-empty mapping key -> params.")
    for key, params in models.items():
        if key not in DRIFT_MODEL_KEYS:
            raise ValueError(f"{path}: unknown model {key!r}; known: {list(DRIFT_MODEL_KEYS)}.")
        if not isinstance(params, dict):
            raise ValueError(f"{path}: models.{key} must be a mapping of params, got {params!r}.")
    if raw["run_models"] is not None and not set(raw["run_models"]) <= set(models):
        raise ValueError(f"{path}: run_models {raw['run_models']} not a subset of models {list(models)}.")
    for c in raw["contrasts"]:
        if not isinstance(c, dict) or set(c) != _CONTRAST_KEYS:
            raise ValueError(f"{path}: every contrast needs exactly the keys {sorted(_CONTRAST_KEYS)}, got {c!r}.")
        if c["a"] not in models or c["b"] not in models:
            raise ValueError(f"{path}: contrast {c!r} names a model that is not in models {list(models)}.")
    if int(raw["origins"]["first"]) < 1 or int(raw["origins"]["stride"]) < 1:
        raise ValueError(f"{path}: origins.first and origins.stride must be >= 1.")
    if int(raw["gt_window_sweeps"]) < 0:
        raise ValueError(f"{path}: gt_window_sweeps must be >= 0.")
    if not 0.0 < float(raw["bootstrap"]["ci_level"]) < 1.0 or int(raw["bootstrap"]["n_boot"]) < 1:
        raise ValueError(f"{path}: bootstrap needs n_boot >= 1 and ci_level in (0, 1).")
    if not 0.0 < float(raw["scores"]["pit_coverage"]) < 1.0 or int(raw["scores"]["pit_bins"]) < 1:
        raise ValueError(f"{path}: scores.pit_bins must be >= 1 and scores.pit_coverage in (0, 1).")
    _check_context_sampling(raw["context_sampling"], path)
    return DriftForecastConfig(copy.deepcopy(raw))


def _check_context_sampling(block: Any, path: str) -> None:
    """Validate ``context_sampling``: null (whole array) or a Sobol block.

    Raises:
        ValueError: On a malformed block.
    """
    if block is None:
        return
    if not isinstance(block, dict) or set(block) != _SAMPLING_KEYS:
        raise ValueError(f"{path}: context_sampling must be null or a mapping with exactly {sorted(_SAMPLING_KEYS)}.")
    if block["method"] != "sobol":
        raise ValueError(f"{path}: context_sampling.method must be 'sobol', got {block['method']!r}.")
    ns = block["n_per_sweep"]
    if not isinstance(ns, list) or not ns or any(not isinstance(n, int) or n < 1 for n in ns) or len(set(ns)) != len(ns):
        raise ValueError(f"{path}: context_sampling.n_per_sweep must be a list of distinct integers >= 1, got {ns!r}.")
    if not isinstance(block["n_draws"], int) or block["n_draws"] < 1:
        raise ValueError(f"{path}: context_sampling.n_draws must be an integer >= 1.")
    if not isinstance(block["include_full_array"], bool):
        raise ValueError(f"{path}: context_sampling.include_full_array must be true or false.")


@dataclass(frozen=True)
class ChannelData:
    """One EMG channel (implant x muscle) of one session, ready to forecast.

    Attributes:
        implant: Implant id.
        muscle: Muscle name.
        trials: The channel's trial rows in delivery order (columns ``j``, ``sweep``, ``electrode``, ``y``, ...),
            index reset.
        X: MinMax-scaled electrode positions of every trial, shape [N, 2].
        grid_X: MinMax-scaled positions of every electrode of the array, shape [E, 2] (row ``e`` = electrode ``e``).
    """

    implant: str
    muscle: str
    trials: pd.DataFrame
    X: np.ndarray
    grid_X: np.ndarray

    @property
    def last_sweep(self) -> int:
        return int(self.trials["sweep"].max())


@dataclass(frozen=True)
class CellSpec:
    """One cell of the grid: a channel, an origin and a model, with its cache identity.

    Attributes:
        sampling: ``(n_per_sweep, draw)`` of a Sobol-subsampled context, or None for the whole array.
        context_mask: Rows of ``channel.trials`` a subsampled context may use, shape [N]; None for every row.
    """

    channel: ChannelData
    origin: int
    model: str
    identity: dict[str, Any]
    sampling: tuple[int, int] | None = None
    context_mask: np.ndarray | None = None

    @property
    def label(self) -> str:
        tag = "" if self.sampling is None else f"/n={self.sampling[0]},draw={self.sampling[1]}"
        return f"{self.channel.implant}/{self.channel.muscle}/k={self.origin}/{self.model}{tag}"


def scale_xy(points: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """MinMax-scale electrode coordinates to [0, 1] over the full electrode grid.

    The extent is the grid's (known before any trial), so the scaling is causal.

    Args:
        points: Coordinates to scale, shape [M, 2].
        grid: Coordinates of every electrode of the array, shape [E, 2].

    Returns:
        Scaled coordinates, shape [M, 2].

    Raises:
        ValueError: If an axis of the grid has no extent.
    """
    points, grid = np.asarray(points, dtype=float), np.asarray(grid, dtype=float)  # [M, 2], [E, 2]
    lo, hi = grid.min(axis=0), grid.max(axis=0)                                    # [2]
    if (hi <= lo).any():
        raise ValueError(f"electrode grid has no extent on axis {np.flatnonzero(hi <= lo).tolist()}")
    return (points - lo) / (hi - lo)                                               # [M, 2]


def sobol_context_mask(trials: pd.DataFrame, grid_X: np.ndarray, n_per_sweep: int, seed: int) -> np.ndarray:
    """Rows of a session kept when only ``n_per_sweep`` electrodes are queried per sweep, chosen by Sobol points.

    One scrambled Sobol stream serves the whole session: sweep ``s`` takes points ``s * n .. (s + 1) * n - 1`` of it
    (every sweep index draws its ``n`` points, measured or not), so the electrodes of a sweep never depend on later
    sweeps and successive sweeps fill the array in a low-discrepancy order instead of repeating one pattern. Each point
    is snapped, in order, to the nearest electrode measured in that sweep and not yet taken (Euclidean, on the
    MinMax-scaled grid). A sweep with ``n`` or fewer measured electrodes keeps all of them. Every stimulation of a
    chosen electrode in the sweep is kept. Above about half the array the Sobol balance is mostly lost to the snapping
    (at ``n`` = 50 of 64 the subset is nearly the whole sweep).

    Args:
        trials: Trial rows of one channel (columns ``sweep``, ``electrode``); every channel of an implant has the same
            stimulations, so a seed derived from the implant gives every muscle the same subset.
        grid_X: MinMax-scaled electrode positions, shape [E, D]; row ``e`` is electrode ``e``.
        n_per_sweep: Electrodes queried per sweep.
        seed: Seed of the scrambled Sobol stream.

    Returns:
        Boolean mask over ``trials`` rows, shape [N].

    Raises:
        ValueError: If ``n_per_sweep`` < 1.
    """
    if n_per_sweep < 1:
        raise ValueError(f"n_per_sweep must be >= 1, got {n_per_sweep}")
    sweep = trials["sweep"].to_numpy(int)                                          # [N]
    electrode = trials["electrode"].to_numpy(int)                                  # [N]
    grid_X = np.asarray(grid_X, dtype=float)                                       # [E, D]
    sampler = qmc.Sobol(d=grid_X.shape[1], scramble=True, seed=np.random.default_rng(seed))
    keep = np.zeros(sweep.size, dtype=bool)                                        # [N]
    for s in range(int(sweep.max()) + 1):
        with warnings.catch_warnings():                                            # n need not be a power of 2
            warnings.filterwarnings("ignore", message=".*balance properties.*", category=UserWarning)
            points = sampler.random(n_per_sweep)                                   # [n, D]
        rows = np.flatnonzero(sweep == s)
        if rows.size == 0:
            continue
        free = [int(e) for e in np.unique(electrode[rows])]
        if len(free) <= n_per_sweep:
            chosen = free
        else:
            chosen = []
            for p in points:
                dist = ((grid_X[free] - p) ** 2).sum(axis=1)                       # [n_free]
                chosen.append(free.pop(int(np.argmin(dist))))
        keep[rows[np.isin(electrode[rows], chosen)]] = True
    return keep


def origins_for(last_sweep: int, first: int, stride: int) -> list[int]:
    """Forecast origins ``k``: ``first, first + stride, ...`` up to ``last_sweep - 1`` (sweep ``k + 1`` must exist).

    Args:
        last_sweep: Index of the session's last sweep.
        first: First origin.
        stride: Step between origins.

    Returns:
        The origins, ascending.
    """
    return list(range(first, last_sweep, stride))


def build_channels(
    session: spinal_ordered.OrderedSpinalSession, muscles: Sequence[str] | None
) -> list[ChannelData]:
    """Split a session into its EMG channels.

    Args:
        session: One implant in delivery order.
        muscles: Muscles to keep; ``None`` keeps every channel.

    Returns:
        One :class:`ChannelData` per kept muscle, in file order.

    Raises:
        ValueError: If a requested muscle is not in the session.
    """
    wanted = list(session.emg_names) if muscles is None else list(muscles)
    unknown = [m for m in wanted if m not in session.emg_names]
    if unknown:
        raise ValueError(f"{session.implant}: muscle(s) {unknown} not in {list(session.emg_names)}")
    grid_X = scale_xy(session.ch2xy, session.ch2xy)                                 # [E, 2]
    out = []
    for muscle in [m for m in session.emg_names if m in wanted]:
        df = session.trials[session.trials["muscle"] == muscle].sort_values("j").reset_index(drop=True)
        X = scale_xy(df[["p0", "p1"]].to_numpy(float), session.ch2xy)               # [N, 2]
        out.append(ChannelData(session.implant, muscle, df, X, grid_X))
    return out


def window_ground_truth(trials: pd.DataFrame, origin: int, n_electrodes: int, half_width: int) -> np.ndarray:
    """Per-electrode ground truth of the +-``half_width``-sweep window around the forecast sweep ``origin + 1``.

    Args:
        trials: The channel's trials (columns ``sweep``, ``electrode``, ``y``).
        origin: Forecast origin ``k``; the window is sweeps ``k + 1 - half_width .. k + 1 + half_width``, clipped to
            sweeps that exist.
        n_electrodes: Number of electrodes of the array.
        half_width: Half width of the window in sweeps.

    Returns:
        Mean ``y`` of each electrode over the window, shape [E]; NaN for an electrode with no trial in the window.
    """
    lo, hi = origin + 1 - half_width, origin + 1 + half_width
    w = trials[(trials["sweep"] >= lo) & (trials["sweep"] <= hi)]
    sums = np.bincount(w["electrode"].to_numpy(int), weights=w["y"].to_numpy(float), minlength=n_electrodes)  # [E]
    counts = np.bincount(w["electrode"].to_numpy(int), minlength=n_electrodes)                                # [E]
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def electrode_choice(grid_mean: np.ndarray, gt: np.ndarray) -> tuple[int, float, float, bool]:
    """Electrode a model would stimulate next, scored against the window ground truth.

    Args:
        grid_mean: Predicted mean at every electrode for the forecast sweep, shape [E].
        gt: Window ground truth per electrode, shape [E], NaN where undefined.

    Returns:
        ``(pick, pick_gt, regret_rel, has_gt)``: the argmax electrode, its ground truth, and
        ``(max GT - GT[pick]) / (max GT - min GT)`` over the electrodes with a defined GT. A pick without a defined GT
        has ``has_gt = False`` and NaN ``pick_gt`` / ``regret_rel`` (it is flagged, never imputed).

    Raises:
        RuntimeError: On a non-finite predicted mean.
        ValueError: If the ground truth has no spread (no electrode, or one value, defined).
    """
    grid_mean = np.asarray(grid_mean, dtype=float)                                  # [E]
    if not np.isfinite(grid_mean).all():
        raise RuntimeError("non-finite predicted mean over the electrode grid")
    defined = np.isfinite(gt)                                                       # [E]
    if defined.sum() < 2 or np.nanmax(gt) <= np.nanmin(gt):
        raise ValueError("the window ground truth has no spread; the relative regret is undefined")
    pick = int(np.argmax(grid_mean))
    if not defined[pick]:
        return pick, float("nan"), float("nan"), False
    gmax, gmin = float(np.nanmax(gt)), float(np.nanmin(gt))
    return pick, float(gt[pick]), (gmax - float(gt[pick])) / (gmax - gmin), True


def band_levels(cfg: DriftForecastConfig) -> tuple[float, float]:
    """Levels of the central ``scores.pit_coverage`` predictive interval, e.g. (0.1, 0.9) for 0.8.

    The same interval is the PIT-coverage diagnostic and the forecast band of the figures.
    """
    c = float(cfg.raw["scores"]["pit_coverage"])
    return (1.0 - c) / 2.0, (1.0 + c) / 2.0


def enumerate_cells(
    cfg: DriftForecastConfig, channels: Sequence[ChannelData], versions: Mapping[str, str]
) -> list[CellSpec]:
    """List every cell of the run, in (channel, origin, model) order, with its cache identity.

    Args:
        cfg: Resolved config.
        channels: Channels to forecast.
        versions: Model version string per model key (``drift_model_version``).

    Returns:
        The cells.
    """
    o = cfg.raw["origins"]
    block = cfg.raw["context_sampling"]
    samplings: list[tuple[int, int] | None]
    if block is None:
        samplings = [None]
    else:
        samplings = ([None] if block["include_full_array"] else []) + \
            [(int(n), d) for n in block["n_per_sweep"] for d in range(int(block["n_draws"]))]
    out: list[CellSpec] = []
    for ch, sampling in ((ch, s) for ch in channels for s in samplings):
        mask = None
        if sampling is not None:
            mask = sobol_context_mask(ch.trials, ch.grid_X, sampling[0],
                                      seed_for("drift_context_sobol", ch.implant, *sampling, base_seed=cfg.seed))
        for k in origins_for(ch.last_sweep, int(o["first"]), int(o["stride"])):
            for model in cfg.model_keys:
                params = cfg.raw["models"][model]
                identity = {
                    "cache_version": DRIFT_FORECAST_CACHE_VERSION,
                    "experiment": _CELL_EXPERIMENT,
                    "data_cohort": spinal_ordered.COHORT,
                    "response": cfg.raw["response"],
                    "implant": ch.implant,
                    "muscle": ch.muscle,
                    "origin": k,
                    "model": model,
                    "model_version": versions[model],
                    "params": copy.deepcopy(params),
                    "scores": {k: cfg.raw["scores"][k] for k in _CELL_SCORE_KEYS},
                    "seed": cfg.seed,
                    "device": cfg.raw["device"],
                }
                if DRIFT_PREDICTIVE_KIND[model] == "bars":
                    identity["stored_quantiles"] = list(band_levels(cfg))
                if sampling is not None:                                   # whole-array cells keep the baseline identity
                    identity["context_sampling"] = {"method": "sobol", "version": CONTEXT_SAMPLING_VERSION,
                                                    "n_per_sweep": sampling[0], "draw": sampling[1]}
                out.append(CellSpec(ch, k, model, identity, sampling, mask))
    return out


def _jsonable(obj: Any) -> Any:
    """Convert NumPy scalars / arrays in a diagnostics dict to plain Python for the cell JSON."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def compute_cell(
    spec: CellSpec, cfg: DriftForecastConfig, build_model: ModelFactory
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit one model on the sweeps ``<= k`` of one channel and score its forecast of sweep ``k + 1``.

    One ``predict`` call serves the held-out stimulations and the whole electrode grid at ``t = k + 1`` (the grid rows
    carry their own predicted mean as a placeholder observation, which is dropped before anything is stored).

    Args:
        spec: The cell.
        cfg: Resolved config.
        build_model: ``build_drift_model``-compatible factory ``(key, *, device, seed, params) -> DriftForecaster``.

    Returns:
        ``(payload, arrays)``: JSON scalars and fit diagnostics, and the per-target and per-electrode arrays.

    Raises:
        RuntimeError: If the context holds a trial from a later sweep, the target is not exactly sweep ``k + 1``, or a
            forecast / score is non-finite.
    """
    ch, k = spec.channel, spec.origin
    df = ch.trials
    ctx = (df["sweep"] <= k).to_numpy()                                           # [N]
    if spec.context_mask is not None:
        ctx &= spec.context_mask                                                  # the queried electrodes only
    tgt = (df["sweep"] == k + 1).to_numpy()                                       # [N] the whole target sweep
    X_ctx, t_ctx, y_ctx = ch.X[ctx], df.loc[ctx, "sweep"].to_numpy(float), df.loc[ctx, "y"].to_numpy(float)  # [Nc,2] [Nc] [Nc]
    X_tgt, y_tgt = ch.X[tgt], df.loc[tgt, "y"].to_numpy(float)                    # [Nt, 2] [Nt]
    t_tgt = df.loc[tgt, "sweep"].to_numpy(float)                                  # [Nt]
    past = (df["sweep"] <= k).to_numpy()                                          # [N]
    if ((spec.context_mask is None and t_ctx.size != int(past.sum()))
            or not np.array_equal(np.unique(t_ctx), np.unique(df.loc[past, "sweep"].to_numpy(float)))
            or t_ctx.max() != k or t_tgt.size == 0 or not (t_tgt == k + 1).all() or X_ctx.shape[0] != t_ctx.size):
        raise RuntimeError(f"{spec.label}: the context does not cover sweeps 0..{k} (and nothing later) or the target "
                           f"is not sweep {k + 1}")
    n_t, n_e = int(tgt.sum()), ch.grid_X.shape[0]

    extra = () if spec.sampling is None else ("sobol", *spec.sampling)            # whole array: the baseline seed
    cell_seed = seed_for(_CELL_EXPERIMENT, ch.implant, ch.muscle, spec.model, k, *extra, base_seed=cfg.seed)
    set_seed(cell_seed)
    t0 = time.perf_counter()
    model = build_model(spec.model, device=str(cfg.raw["device"]), seed=cell_seed, params=cfg.raw["models"][spec.model])
    model.fit(X_ctx, t_ctx, y_ctx)
    t_fit = time.perf_counter()
    pred = model.predict(np.vstack([X_tgt, ch.grid_X]), np.concatenate([t_tgt, np.full(n_e, k + 1.0)]))
    t_pred = time.perf_counter()

    mean, sd = np.asarray(pred.mean, dtype=float), np.asarray(pred.sd, dtype=float)  # [Nt + E]
    if mean.shape != (n_t + n_e,) or sd.shape != mean.shape or not (np.isfinite(mean).all() and np.isfinite(sd).all()):
        raise RuntimeError(f"{spec.label}: forecast has shape {mean.shape} / non-finite mean or sd")
    if DRIFT_PREDICTIVE_KIND[spec.model] == "gaussian" and pred.kind != "gaussian":
        raise RuntimeError(f"{spec.label}: declared Gaussian, but the predictive is {pred.kind!r}; its quantiles cannot be "
                           "derived from the mean and SD")
    s = cfg.raw["scores"]
    y_full = np.concatenate([y_tgt, mean[n_t:]])                                  # [Nt + E] grid rows: placeholders
    crps = fs.crps(pred, y_full, int(s["crps_levels"]))[:n_t]                     # [Nt]
    log_score, floored = fs.causal_bin_log_score(pred, y_full, y_ctx, int(s["log_score_bins"]),
                                                 float(s["log_score_floor"]))
    pit = fs.pit(pred, y_full)[:n_t]                                              # [Nt]
    outer = np.asarray(pred.in_outer_bucket(y_full), dtype=bool)[:n_t]            # [Nt]
    log_score, floored = log_score[:n_t], floored[:n_t]                           # [Nt]
    t_end = time.perf_counter()

    payload = {
        "implant": ch.implant, "muscle": ch.muscle, "model": spec.model, "model_version": model.version,
        "origin": k, "n_context": int(ctx.sum()), "n_targets": n_t,
        "context_sampling": None if spec.sampling is None else {"n_per_sweep": spec.sampling[0],
                                                                "draw": spec.sampling[1]},
        "crps_sum": float(crps.sum()), "n_floor_binds": int(floored.sum()), "n_outer": int(outer.sum()),
        "fit_diagnostics": _jsonable(model.fit_diagnostics()),
        "fit_s": t_fit - t0, "predict_s": t_pred - t_fit, "wall_s": t_end - t0,
    }
    arrays = {
        "j": df.loc[tgt, "j"].to_numpy(int), "electrode": df.loc[tgt, "electrode"].to_numpy(int),
        "y": y_tgt, "mean": mean[:n_t], "sd": sd[:n_t], "crps": crps, "log_score": log_score,
        "log_floored": floored, "pit": pit, "outer": outer, "grid_mean": mean[n_t:],
    }
    if DRIFT_PREDICTIVE_KIND[spec.model] == "bars":
        q = np.asarray(pred.ppf(np.asarray(band_levels(cfg))), dtype=float)[:n_t]   # [Nt, 2]
        if q.shape != (n_t, 2) or not np.isfinite(q).all() or (q[:, 0] > q[:, 1]).any():
            raise RuntimeError(f"{spec.label}: band quantiles have shape {q.shape} or are non-finite / unordered")
        arrays["q_lo"], arrays["q_hi"] = q[:, 0], q[:, 1]
    return payload, arrays


def bootstrap_mean_ci(values: np.ndarray, n_boot: int, ci_level: float, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean, resampling the units (channels) with replacement.

    Args:
        values: One value per unit, shape [n].
        n_boot: Number of resamples.
        ci_level: Coverage of the interval, in (0, 1).
        rng: Random generator.

    Returns:
        ``(low, high)`` percentile bounds of the resampled means.
    """
    values = np.asarray(values, dtype=float)                                      # [n]
    idx = rng.integers(0, values.size, size=(n_boot, values.size))                # [B, n]
    means = values[idx].mean(axis=1)                                              # [B]
    alpha = (1.0 - ci_level) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def _band_quantiles(
    spec: CellSpec, arr: Mapping[str, Any], z_lo: float, z_hi: float
) -> tuple[np.ndarray, np.ndarray]:
    """Lower / upper bound of the central predictive interval at each target, each shape [Nt].

    Gaussian rows: ``mean + z * sd`` (exact, nothing is stored). Bar rows: the quantiles stored by :func:`compute_cell`.

    Raises:
        RuntimeError: If a bar-predictive cell has no stored quantiles.
    """
    if DRIFT_PREDICTIVE_KIND[spec.model] == "gaussian":
        mean, sd = np.asarray(arr["mean"], dtype=float), np.asarray(arr["sd"], dtype=float)   # [Nt]
        return mean + z_lo * sd, mean + z_hi * sd
    if "q_lo" not in arr or "q_hi" not in arr:
        raise RuntimeError(f"{spec.label}: bar-predictive cell without stored quantiles")
    return np.asarray(arr["q_lo"], dtype=float), np.asarray(arr["q_hi"], dtype=float)


def assemble_tables(
    cells: Sequence[tuple[CellSpec, dict[str, Any], dict[str, Any]]], cfg: DriftForecastConfig
) -> dict[str, pd.DataFrame]:
    """Build the result tables from computed / cached cells.

    Args:
        cells: ``(spec, payload, arrays)`` of every cell of the run.
        cfg: Resolved config.

    Returns:
        ``obs``, ``origins``, ``channel_scores``, ``channel_contrasts``, ``contrasts`` and ``pit_hist`` tables.

    Raises:
        RuntimeError: If two models of one channel were run on different origin sets, or a CRPS sum is not positive.
    """
    sc, half = cfg.raw["scores"], int(cfg.raw["gt_window_sweeps"])
    z_lo, z_hi = (float(stats.norm.ppf(u)) for u in band_levels(cfg))
    obs_parts, origin_rows = [], []
    origin_sets: dict[tuple[str, str, str], set[int]] = {}
    for spec, payload, arr in cells:
        ch, k, model = spec.channel, spec.origin, spec.model
        origin_sets.setdefault((ch.implant, ch.muscle, model), set()).add(k)
        q_lo, q_hi = _band_quantiles(spec, arr, z_lo, z_hi)
        obs_parts.append(pd.DataFrame({
            "implant": ch.implant, "muscle": ch.muscle, "model": model, "model_version": payload["model_version"],
            "origin": k, "sweep": k + 1, "j": arr["j"], "electrode": arr["electrode"], "y": arr["y"],
            "mean": arr["mean"], "sd": arr["sd"], "crps": arr["crps"], "log_score": arr["log_score"],
            "log_floored": arr["log_floored"], "pit": arr["pit"], "outer": arr["outer"], "q_lo": q_lo, "q_hi": q_hi,
        }))
        gt = window_ground_truth(ch.trials, k, ch.grid_X.shape[0], half)          # [E]
        pick, pick_gt, regret, has_gt = electrode_choice(np.asarray(arr["grid_mean"]), gt)
        origin_rows.append({
            "implant": ch.implant, "muscle": ch.muscle, "model": model, "origin": k,
            "n_targets": payload["n_targets"], "crps_sum": payload["crps_sum"], "pick": pick, "pick_gt": pick_gt,
            "regret_rel": regret, "pick_has_gt": has_gt,
        })
    by_channel: dict[tuple[str, str], list[set[int]]] = {}
    for (implant, muscle, _model), ks in origin_sets.items():
        by_channel.setdefault((implant, muscle), []).append(ks)
    for key, sets in by_channel.items():
        if any(s != sets[0] for s in sets):
            raise RuntimeError(f"channel {key}: models were run on different origin sets")
    obs = pd.concat(obs_parts, ignore_index=True)
    origins = pd.DataFrame(origin_rows)

    lo, hi = (1.0 - float(sc["pit_coverage"])) / 2.0, (1.0 + float(sc["pit_coverage"])) / 2.0
    obs = obs.assign(in_cov=(obs["pit"] >= lo) & (obs["pit"] <= hi))
    g = obs.groupby(["implant", "muscle", "model"], sort=False)
    ch_scores = g.agg(
        model_version=("model_version", "first"), n_origins=("origin", "nunique"), n_targets=("y", "size"),
        crps_sum=("crps", "sum"), mean_log_score=("log_score", "mean"), n_floor_binds=("log_floored", "sum"),
        outer_share=("outer", "mean"), pit_coverage=("in_cov", "mean"),
    ).reset_index()
    ch_scores["mean_crps"] = ch_scores["crps_sum"] / ch_scores["n_targets"]
    reg = origins.groupby(["implant", "muscle", "model"], sort=False).agg(
        mean_regret_rel=("regret_rel", "mean"), n_pick_no_gt=("pick_has_gt", lambda s: int((~s).sum())),
    ).reset_index()
    ch_scores = ch_scores.merge(reg, on=["implant", "muscle", "model"], how="left")
    if (ch_scores["crps_sum"] <= 0).any():
        raise RuntimeError("a channel has a non-positive summed CRPS; the log ratio is undefined")

    hist_rows = []
    for (implant, model), grp in obs.groupby(["implant", "model"], sort=False):
        counts, _ = np.histogram(grp["pit"].to_numpy(float), bins=int(sc["pit_bins"]), range=(0.0, 1.0))
        hist_rows += [{"implant": implant, "model": model, "bin": b, "count": int(c), "n": int(counts.sum())}
                      for b, c in enumerate(counts)]

    cc_rows, c_rows = [], []
    boot = cfg.raw["bootstrap"]
    for c in cfg.raw["contrasts"]:
        a, b = c["a"], c["b"]
        for implant, imp in ch_scores.groupby("implant", sort=False):
            piv = imp.pivot(index="muscle", columns="model", values="crps_sum")
            if a not in piv or b not in piv:
                print(f"[contrast] skipped {a} vs {b} ({implant}): a model was not run", flush=True)
                continue
            piv = piv[[a, b]].dropna()
            lr = np.log(piv[a].to_numpy(float) / piv[b].to_numpy(float))          # [n_channels]
            for muscle, v in zip(piv.index, lr):
                cc_rows.append({"implant": implant, "role": c["role"], "a": a, "b": b, "muscle": muscle,
                                "log_ratio": float(v)})
            rng = rng_for("drift_forecast_bootstrap", implant, a, b, base_seed=cfg.seed)
            low, high = bootstrap_mean_ci(lr, int(boot["n_boot"]), float(boot["ci_level"]), rng)
            c_rows.append({
                "implant": implant, "role": c["role"], "a": a, "b": b, "n_channels": int(lr.size),
                "mean_log_ratio": float(lr.mean()), "ci_low": low, "ci_high": high, "ci_level": float(boot["ci_level"]),
                "n_boot": int(boot["n_boot"]),
            })
    contrast_cols = ["implant", "role", "a", "b", "n_channels", "mean_log_ratio", "ci_low", "ci_high", "ci_level",
                     "n_boot"]
    return {
        "obs": obs.drop(columns="in_cov"), "origins": origins, "channel_scores": ch_scores,
        "channel_contrasts": pd.DataFrame(cc_rows, columns=["implant", "role", "a", "b", "muscle", "log_ratio"]),
        "contrasts": pd.DataFrame(c_rows, columns=contrast_cols), "pit_hist": pd.DataFrame(hist_rows),
    }


def assemble_sampled_tables(
    cells: Sequence[tuple[CellSpec, dict[str, Any], dict[str, Any]]], cfg: DriftForecastConfig
) -> dict[str, pd.DataFrame]:
    """:func:`assemble_tables` per context sampling, stacked with ``sampling`` / ``n_per_sweep`` / ``draw`` columns.

    A run without ``context_sampling`` gets exactly :func:`assemble_tables`'s tables. Otherwise every (``n_per_sweep``,
    draw) group, and the whole-array group, is assembled on its own (so contrasts and origin-set checks never mix
    samplings) and tagged: ``sampling`` = ``'sobol'`` or ``'full'``, ``n_per_sweep`` (the array size for ``'full'``)
    and ``draw`` (0 for ``'full'``).

    Args:
        cells: ``(spec, payload, arrays)`` of every cell of the run.
        cfg: Resolved config.

    Returns:
        The tables of :func:`assemble_tables`.
    """
    if cfg.raw["context_sampling"] is None:
        return assemble_tables(cells, cfg)
    groups: dict[tuple[int, int] | None, list[tuple[CellSpec, dict[str, Any], dict[str, Any]]]] = {}
    for cell in cells:
        groups.setdefault(cell[0].sampling, []).append(cell)
    parts: dict[str, list[pd.DataFrame]] = {}
    for sampling, group in groups.items():
        n_e = group[0][0].channel.grid_X.shape[0]
        tag = {"sampling": FULL_ARRAY if sampling is None else "sobol",
               "n_per_sweep": n_e if sampling is None else sampling[0], "draw": 0 if sampling is None else sampling[1]}
        for name, df in assemble_tables(group, cfg).items():
            parts.setdefault(name, []).append(df.assign(**tag))
    return {name: pd.concat(dfs, ignore_index=True) for name, dfs in parts.items()}


def _default_model_hooks() -> tuple[ModelFactory, VersionFn]:
    """The real forecasters (imported lazily: ``models/drift.py`` pulls in torch, TabPFN and GPyTorch)."""
    from ..models.drift import build_drift_model, drift_model_version  # noqa: PLC0415 - lazy

    return build_drift_model, drift_model_version


def load_sessions(cfg: DriftForecastConfig) -> dict[str, spinal_ordered.OrderedSpinalSession]:
    """Load every configured implant in delivery order.

    Args:
        cfg: Resolved config.

    Returns:
        Session per implant id.
    """
    return {
        implant: spinal_ordered.load_ordered_session(
            implant, data_root=str(cfg.raw["data_root"]), response=cfg.raw["response"]
        )
        for implant in cfg.raw["implants"]
    }


def run(
    cfg: DriftForecastConfig,
    *,
    dry_run: bool = False,
    sessions: Mapping[str, spinal_ordered.OrderedSpinalSession] | None = None,
    build_model: ModelFactory | None = None,
    model_version: VersionFn | None = None,
) -> str | None:
    """Run (or resume) the rolling-origin forecasts and write the tables.

    Args:
        cfg: Resolved config.
        dry_run: Only print the number of cells per model and how many are cached; fit nothing.
        sessions: Pre-built sessions (tests); default loads ``cfg.raw['implants']``.
        build_model: Forecaster factory (tests); default ``models.drift.build_drift_model``.
        model_version: Version function (tests); default ``models.drift.drift_model_version``.

    Returns:
        The run directory, or ``None`` for a dry run.

    Raises:
        RuntimeError: If any cell failed (after the completed ones were cached; no tables are written then, so no
            table ever mixes models on different origin sets).
    """
    if build_model is None or model_version is None:
        default_build, default_version = _default_model_hooks()
        build_model, model_version = build_model or default_build, model_version or default_version
    sessions = dict(sessions) if sessions is not None else load_sessions(cfg)
    channels = [ch for implant in cfg.raw["implants"] for ch in build_channels(sessions[implant], cfg.raw["muscles"])]
    versions = {m: model_version(m, cfg.raw["models"][m]) for m in cfg.model_keys}
    specs = enumerate_cells(cfg, channels, versions)
    root = str(cfg.raw["cells_root"])

    if dry_run:
        for m in cfg.model_keys:
            ms = [s for s in specs if s.model == m]
            cached = sum(load_cell(root, _DATASET, _CELL_EXPERIMENT, cell_key(s.identity), s.identity) is not None
                         for s in ms)
            print(f"{m}: {len(ms)} cells, {cached} cached, {len(ms) - cached} to compute")
        print(f"channels: {len(channels)}, cells: {len(specs)}")
        return None

    set_seed(cfg.seed)
    store = CellStore(root=root)
    done: list[tuple[CellSpec, dict[str, Any], dict[str, Any]]] = []
    for spec in specs:
        res = store.run(_DATASET, _CELL_EXPERIMENT, spec.identity, spec.label,
                        lambda s=spec: compute_cell(s, cfg, build_model))
        if res is not None:
            done.append((spec, res[0], res[1]))
    print(f"cells: {store.computed} computed, {store.hits} cached, {len(store.failures)} failed", flush=True)
    store.raise_if_failed()

    tables = assemble_sampled_tables(done, cfg)
    tdir = os.path.join(cfg.run_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(os.path.join(tdir, f"{name}.csv.gz" if name == "obs" else f"{name}.csv"), index=False)
    resolved = copy.deepcopy(cfg.raw)
    resolved["resolved"] = {"data_cohort": spinal_ordered.COHORT, "model_versions": versions,
                            "cache_version": DRIFT_FORECAST_CACHE_VERSION}
    with open(os.path.join(cfg.run_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(json.loads(json.dumps(resolved, default=str)), handle, sort_keys=False, allow_unicode=True)
    return cfg.run_dir


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m pfns4neurostim drift_forecast``).

    Args:
        argv: Arguments.

    Returns:
        Exit code.
    """
    p = argparse.ArgumentParser(prog="pfns4neurostim drift_forecast", description=__doc__.split("\n")[0])
    p.add_argument("--config", help="experiment YAML (required unless --replot is given with --run-dir)")
    p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides")
    p.add_argument("--dry-run", action="store_true", help="print the cell counts and the cached share; fit nothing")
    p.add_argument("--replot", action="store_true",
                   help="rebuild the figures and the candidates table from the run's tables only; fits nothing")
    p.add_argument("--run-dir", help="with --replot: the run directory to replot (instead of --config's)")
    p.add_argument("--data-root", help="with --replot: overrides the run config's data_root")
    p.add_argument("--held-implants", nargs="*", default=None,
                   help="with --replot: implants left unranked in candidates.csv (default: none)")
    p.add_argument("--formats", nargs="+", default=["svg"], help="with --replot: figure formats (svg unless asked)")
    args = p.parse_args(list(argv) if argv is not None else None)
    if args.run_dir and not args.replot:
        p.error("--run-dir is only meaningful with --replot")
    if args.replot and args.dry_run:
        p.error("--replot and --dry-run are exclusive")
    if args.replot and args.run_dir:
        run_dir = args.run_dir
    elif args.config:
        run_dir = load_drift_forecast_config(args.config, args.set).run_dir
    else:
        p.error("--config is required (or --run-dir with --replot)")
    if args.replot:
        from .drift_forecast_figures import replot  # noqa: PLC0415 - lazy: matplotlib and the loader
        for path in replot(run_dir, args.formats, data_root=args.data_root, held_implants=args.held_implants):
            print(path)
        return 0
    cfg = load_drift_forecast_config(args.config, args.set)
    out = run(cfg, dry_run=args.dry_run)
    if out is not None:
        print(out)
    return 0
