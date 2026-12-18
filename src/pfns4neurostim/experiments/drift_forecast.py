"""Rolling-origin forecasts of the spinal drift sessions on the stimulation index (Hyp E; log 2026-11-28).

::

    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_spinal.yaml
    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_spinal.yaml --dry-run
    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_synthetic.yaml --progress
    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_spinal.yaml --set implants=[rat3_C6_300uA] tag=c6
    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_spinal.yaml --replot
    python -m pfns4neurostim drift_forecast --run-dir output/neural-drift/spinal-drift/baseline --replot
    python -m pfns4neurostim drift_forecast --config configs/experiment/drift_forecast_synthetic.yaml --set synthetic.n_draws=2

Time is the stimulation delivery index ``j`` (every model reads ``t = j``). The session is cut into consecutive windows
of ``window`` stimulations (64: one rat3 sweep; rat1 / rat2 have no sweeps, so a window is only a stretch of time). For
every channel (implant x muscle) and every origin ``k`` (in windows; first, stride from the config), each model is
fitted on all trials of windows ``<= k`` (``j <= T`` with ``T = (k + 1) * window - 1``) and forecasts each stimulation
of window ``k + 1`` at its own (electrode, ``j``): ``steps_ahead = j - T`` runs 1 .. ``window``. One origin set is shared
by every model. Scores (CRPS, causal-bin log score, PIT) are computed through
:class:`~pfns4neurostim.models.forecast.ForecastPredictive` only, so any forecaster honouring the contract of
``models/forecast.py`` runs here. Electrode choice (argmax of the predicted mean over the grid at ``t = T + 1``) is
scored against each electrode's mean over its hits within ``+-gt_window_stimulations`` of ``T + 1``.

**Datasets.** ``dataset: spinal`` reads the recorded sessions; ``dataset: synthetic`` generates the benchmark of
``data/synthetic_drift.py`` (exact truth E[y | electrode, j]; task-plan Step 16), one implant per scenario x delivery
protocol and one channel per prior draw. A synthetic run adds, per target, the expected CRPS and log score under the known
noise (``obs``: ``exp_crps``, ``exp_log_score``), the truth ``mu`` and the error ``mean_err = mean - mu``, and, per origin,
the pick regret against the exact truth at ``T + 1`` (``regret_true``) and against the future-only window
``[T + 1, T + gt_future_window_stimulations]`` (``regret_future``), each with a ``*_has_gt`` flag; ``regret_rel`` stays the
symmetric in-vivo window. The spinal tables have exactly the columns they had before (no cache-version bump: the spinal
cell identity is unchanged).

**Cells.** One cell = (implant, muscle, model, origin), cached through :mod:`pfns4neurostim.evaluation.cache` under
``<cells_root>/<dataset>/drift_forecast/``; a re-run resumes, and ``implants`` / ``muscles`` / ``run_models`` split a run
over jobs. Cell identity: the cache version, the data cohort (the loader's for spinal; the generator's plus a digest of the part
of the ``synthetic`` block the implant's scenario depends on, per scenario since 2026-12-08, which also adds ``truth_scores``), the response rule, implant, muscle, origin, the model key,
its version string and params, the score settings, the window length, the base seed and the model's device
(``model_devices``, else ``device``); for bar-predictive (TabPFN) rows also
the levels of the stored central-interval quantiles (``obs`` columns ``q_lo`` / ``q_hi``; Gaussian rows derive theirs
from the mean and SD).

Writes ``<output_root>/<tag>/`` (``output_root`` already names the dataset, e.g. ``output/neural-drift/spinal-drift``): ``config.yaml`` (resolved, with the loader cohort and model versions) and
``tables/`` (``obs.csv.gz``, ``origins.csv``, ``channel_scores.csv``, ``channel_contrasts.csv``, ``contrasts.csv``,
``pit_hist.csv``, ``grid.csv.gz``: each cell's predicted mean over the whole electrode grid at ``t = T + 1``). A run writes no figures; ``--replot`` (module ``drift_forecast_figures``) rebuilds ``figures/`` from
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
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from scipy.stats import qmc

from ..config import apply_overrides
from ..data.loaders import spinal_ordered
from ..evaluation import forecast_scores as fs
from ..evaluation.cache import CLAIM_SUFFIX, CellStore, cell_key, cell_path, load_cell
from ..models.forecast import DRIFT_MODEL_KEYS, DRIFT_PREDICTIVE_KIND, DriftForecaster
from ..seeding import rng_for, seed_for, set_seed

if TYPE_CHECKING:  # the generator module is imported lazily (:func:`synthetic_module`)
    from ..data.synthetic_drift import NoiseModel

__all__ = [
    "DRIFT_FORECAST_CACHE_VERSION",
    "DriftForecastConfig",
    "DriftSession",
    "ChannelData",
    "CellSpec",
    "load_drift_forecast_config",
    "origins_for",
    "scale_xy",
    "symmetric_window",
    "window_ground_truth",
    "electrode_choice",
    "data_cohort",
    "load_sessions",
    "check_channels_match_dataset",
    "observation_quantiles",
    "build_channels",
    "band_levels",
    "enumerate_cells",
    "cell_progress",
    "format_progress",
    "compute_cell",
    "fit_and_score",
    "bootstrap_mean_ci",
    "assemble_tables",
    "run",
    "main",
]

#: Bump to invalidate every cached drift-forecast cell (a change to the cell computation or its scoring).
DRIFT_FORECAST_CACHE_VERSION: int = 2       # 2: stimulation-index time axis (2026-11-28)
#: Tables written gzipped (the per-target and per-electrode ones).
GZ_TABLES: frozenset[str] = frozenset({"obs", "grid"})
#: Data sources: the recorded spinal sessions, or the synthetic benchmark (``data/synthetic_drift.py``; exact truth).
DATASETS: tuple[str, ...] = ("spinal", "synthetic")
_CELL_EXPERIMENT: str = "drift_forecast"
_KEYS: dict[str, set[str]] = {
    "": {"experiment", "dataset", "synthetic", "implants", "muscles", "response", "data_root", "output_root", "cells_root",
         "tag", "seed", "device", "model_devices", "accept_devices", "window", "origins", "gt_window_stimulations",
         "gt_future_window_stimulations", "run_models", "models", "contrasts", "scores", "bootstrap", "context_sampling"},
    "origins": {"first", "stride"},
    "scores": {"crps_levels", "log_score_bins", "log_score_floor", "pit_bins", "pit_coverage", "expected_quantiles"},
    "bootstrap": {"n_boot", "ci_level"},
}
#: Keys of :data:`_KEYS` that only the synthetic dataset has: required there, and absent (or null) for spinal runs, so
#: the pre-registered spinal configs stay as they were.
_SYNTHETIC_ONLY_KEYS: dict[str, set[str]] = {"": {"synthetic", "gt_future_window_stimulations"},
                                             "scores": {"expected_quantiles"}}
_CONTRAST_KEYS: set[str] = {"a", "b", "role"}
_SAMPLING_KEYS: set[str] = {"method", "n_per_window", "n_draws", "include_full_array"}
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
    def dataset(self) -> str:
        """Data source: ``'spinal'`` (recorded sessions) or ``'synthetic'`` (the generated benchmark)."""
        return str(self.raw["dataset"])

    @property
    def run_dir(self) -> str:
        return os.path.join(str(self.raw["output_root"]), str(self.raw["tag"]))

    @property
    def data_cohort(self) -> str:
        """Cohort stamp of this run's data (:func:`data_cohort`)."""
        return data_cohort(self.dataset, self.raw.get("synthetic"))

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def window(self) -> int:
        """Stimulations per window: the origin step and the forecast horizon."""
        return int(self.raw["window"])

    def device_of(self, model: str) -> str:
        """Device a model runs on: ``model_devices[model]``, else ``device``."""
        return str((self.raw["model_devices"] or {}).get(model, self.raw["device"]))

    def cached_elsewhere(self, root: str, spec: "CellSpec") -> tuple[dict[str, Any], dict[str, Any]] | None:
        """The cell computed on another device of ``accept_devices``, if one is cached (payload tagged ``device``).

        Float64 GP fits and TabPFN agree across devices to round-off, so a run may take a cell computed elsewhere
        (``accept_devices``; empty or null = never); every table row records the device its cell ran on.
        """
        for device in self.raw["accept_devices"] or []:
            if device == spec.identity["device"]:
                continue
            identity = {**spec.identity, "device": device}
            cell = load_cell(root, self.dataset, _CELL_EXPERIMENT, cell_key(identity), identity)
            if cell is not None:
                return {**cell[0], "device": device}, cell[1]
        return None

    @property
    def model_keys(self) -> list[str]:
        """Models computed this run (``run_models``, or every configured model when it is null)."""
        run_models = self.raw["run_models"]
        return list(self.raw["models"]) if run_models is None else list(run_models)


def _check_keys(raw: dict[str, Any], path: str) -> None:
    """Raise on an unknown or missing key in any scope of the config.

    The synthetic-only keys (:data:`_SYNTHETIC_ONLY_KEYS`) are allowed everywhere but required nowhere here:
    :func:`_check_dataset_keys` requires them for the synthetic dataset and forbids them for spinal.
    """
    for scope, allowed in _KEYS.items():
        node: Any = raw
        for part in [p for p in scope.split(".") if p]:
            node = node.get(part, {}) if isinstance(node, dict) else {}
        if not isinstance(node, dict):
            raise ValueError(f"{path}: {scope!r} must be a mapping.")
        unknown, missing = set(node) - allowed, allowed - _SYNTHETIC_ONLY_KEYS.get(scope, set()) - set(node)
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
    _check_dataset_keys(raw, path)
    if raw["response"] not in ("evoked", "filtered"):
        raise ValueError(f"{path}: response must be 'evoked' or 'filtered', got {raw['response']!r}.")
    if not raw["implants"]:
        raise ValueError(f"{path}: implants is empty.")
    if int(raw["window"]) < 1:
        raise ValueError(f"{path}: window must be >= 1 stimulation.")
    stray = set(raw["model_devices"] or {}) - set(DRIFT_MODEL_KEYS)
    if stray:
        raise ValueError(f"{path}: model_devices names unknown model(s) {sorted(stray)}.")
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
    if int(raw["gt_window_stimulations"]) < 0:
        raise ValueError(f"{path}: gt_window_stimulations must be >= 0.")
    if not 0.0 < float(raw["bootstrap"]["ci_level"]) < 1.0 or int(raw["bootstrap"]["n_boot"]) < 1:
        raise ValueError(f"{path}: bootstrap needs n_boot >= 1 and ci_level in (0, 1).")
    if not 0.0 < float(raw["scores"]["pit_coverage"]) < 1.0 or int(raw["scores"]["pit_bins"]) < 1:
        raise ValueError(f"{path}: scores.pit_bins must be >= 1 and scores.pit_coverage in (0, 1).")
    _check_context_sampling(raw["context_sampling"], path)
    return DriftForecastConfig(copy.deepcopy(raw))


def _check_dataset_keys(raw: dict[str, Any], path: str) -> None:
    """Validate ``dataset`` and the keys that depend on it.

    The inner keys of ``synthetic`` are validated by the generator (``data/synthetic_drift.py``), not here.

    Raises:
        ValueError: On an unknown dataset; for ``spinal``, a synthetic-only key that is set; for ``synthetic``, a missing or
            malformed ``synthetic`` block, future window or ``scores.expected_quantiles``, or a ``context_sampling`` block
            (the Sobol subsampling is an in-vivo analysis).
    """
    dataset = raw["dataset"]
    if dataset not in DATASETS:
        raise ValueError(f"{path}: dataset must be one of {list(DATASETS)}, got {dataset!r}.")
    given = {f"{scope}.{key}" if scope else key: (raw if not scope else raw[scope]).get(key)
             for scope, keys in _SYNTHETIC_ONLY_KEYS.items() for key in keys}
    if dataset == "spinal":
        stray = sorted(name for name, value in given.items() if value is not None)
        if stray:
            raise ValueError(f"{path}: {stray} only apply to dataset 'synthetic' (leave them out of a spinal config).")
        return
    if not isinstance(given["synthetic"], dict) or not given["synthetic"]:
        raise ValueError(f"{path}: dataset 'synthetic' needs a non-empty synthetic: block.")
    for name in ("gt_future_window_stimulations", "scores.expected_quantiles"):
        if not isinstance(given[name], int) or isinstance(given[name], bool) or given[name] < 1:
            raise ValueError(f"{path}: {name} must be an integer >= 1 for dataset 'synthetic', got {given[name]!r}.")
    if raw["context_sampling"] is not None:
        raise ValueError(f"{path}: context_sampling is only available for dataset 'spinal'.")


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
    ns = block["n_per_window"]
    if not isinstance(ns, list) or not ns or any(not isinstance(n, int) or n < 1 for n in ns) or len(set(ns)) != len(ns):
        raise ValueError(f"{path}: context_sampling.n_per_window must be a list of distinct integers >= 1, got {ns!r}.")
    if not isinstance(block["n_draws"], int) or block["n_draws"] < 1:
        raise ValueError(f"{path}: context_sampling.n_draws must be an integer >= 1.")
    if not isinstance(block["include_full_array"], bool):
        raise ValueError(f"{path}: context_sampling.include_full_array must be true or false.")


class DriftSession(Protocol):
    """What the harness reads of one implant in delivery order: a recorded spinal session or a synthetic one.

    :class:`~pfns4neurostim.data.loaders.spinal_ordered.OrderedSpinalSession` and
    :class:`~pfns4neurostim.data.synthetic_drift.SyntheticDriftSession` both satisfy it. A synthetic session also carries
    ``truth`` (``{muscle: [J, E]}``, the expected response E[y | x, j]) and ``noise`` (its observation model), which
    :func:`build_channels` picks up when present.
    """

    @property
    def implant(self) -> str:
        """Implant id."""
        ...

    @property
    def emg_names(self) -> tuple[str, ...]:
        """EMG channels (muscles; for the synthetic benchmark, prior draws), in file order."""
        ...

    @property
    def ch2xy(self) -> np.ndarray:
        """Grid coordinates of each electrode, shape [E, 2]."""
        ...

    @property
    def trials(self) -> pd.DataFrame:
        """Long table, one row per stimulation ``j`` and channel (columns ``muscle``, ``j``, ``electrode``, ``p0``,
        ``p1``, ``y``, ...)."""
        ...


@dataclass(frozen=True)
class ChannelData:
    """One EMG channel (implant x muscle) of one session, ready to forecast.

    Attributes:
        implant: Implant id.
        muscle: Muscle name.
        trials: The channel's trial rows in delivery order (columns ``j``, ``window`` = ``j // window``,
            ``electrode``, ``y``, ...; a synthetic channel also ``mu``, the truth E[y | electrode, j] of the trial),
            index reset.
        X: MinMax-scaled electrode positions of every trial, shape [N, 2].
        grid_X: MinMax-scaled positions of every electrode of the array, shape [E, 2] (row ``e`` = electrode ``e``).
        truth: Synthetic channels only: the expected response E[y | electrode, j] of every electrode at every stimulation,
            shape [J, E]; ``None`` for a recorded channel.
        noise: Synthetic channels only: the observation model (``signal_from_truth`` and ``ppf``); ``None`` for a recorded
            channel.
    """

    implant: str
    muscle: str
    trials: pd.DataFrame
    X: np.ndarray
    grid_X: np.ndarray
    truth: np.ndarray | None = None
    noise: "NoiseModel | None" = None

    @property
    def last_window(self) -> int:
        return int(self.trials["window"].max())


@dataclass(frozen=True)
class CellSpec:
    """One cell of the grid: a channel, an origin and a model, with its cache identity.

    Attributes:
        sampling: ``(n_per_window, draw)`` of a Sobol-subsampled context, or None for the whole array.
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


#: Relative tolerance of the check that a synthetic channel's ``mu`` column is its truth map at the delivered trials.
_TRUTH_RTOL: float = 1e-9
#: Name under which :func:`~pfns4neurostim.seeding.seed_for` seeds a channel's Sobol context stream.
CONTEXT_SEED_NAME: str = "drift_context_sobol"


def sobol_context_mask(trials: pd.DataFrame, grid_X: np.ndarray, n_per_window: int, seed: int) -> np.ndarray:
    """Rows of a session kept when only ``n_per_window`` electrodes are queried per window, chosen by Sobol points.

    One scrambled Sobol stream serves the whole session: window ``s`` takes points ``s * n .. (s + 1) * n - 1`` of it
    (every window index draws its ``n`` points, measured or not), so the electrodes of a window never depend on later
    windows and successive windows fill the array in a low-discrepancy order instead of repeating one pattern. Each point
    is snapped, in order, to the nearest electrode measured in that window and not yet taken (Euclidean, on the
    MinMax-scaled grid). A window with ``n`` or fewer measured electrodes keeps all of them. Every stimulation of a
    chosen electrode in the window is kept. Above about half the array the Sobol balance is mostly lost to the snapping
    (at ``n`` = 50 of 64 the subset is nearly the whole window).

    Args:
        trials: Trial rows of one channel (columns ``window``, ``electrode``); every channel of an implant has the same
            stimulations, so a seed derived from the implant gives every muscle the same subset.
        grid_X: MinMax-scaled electrode positions, shape [E, D]; row ``e`` is electrode ``e``.
        n_per_window: Electrodes queried per window.
        seed: Seed of the scrambled Sobol stream.

    Returns:
        Boolean mask over ``trials`` rows, shape [N].

    Raises:
        ValueError: If ``n_per_window`` < 1.
    """
    if n_per_window < 1:
        raise ValueError(f"n_per_window must be >= 1, got {n_per_window}")
    window = trials["window"].to_numpy(int)                                          # [N]
    electrode = trials["electrode"].to_numpy(int)                                  # [N]
    grid_X = np.asarray(grid_X, dtype=float)                                       # [E, D]
    sampler = qmc.Sobol(d=grid_X.shape[1], scramble=True, seed=np.random.default_rng(seed))
    keep = np.zeros(window.size, dtype=bool)                                        # [N]
    for s in range(int(window.max()) + 1):
        with warnings.catch_warnings():                                            # n need not be a power of 2
            warnings.filterwarnings("ignore", message=".*balance properties.*", category=UserWarning)
            points = sampler.random(n_per_window)                                   # [n, D]
        rows = np.flatnonzero(window == s)
        if rows.size == 0:
            continue
        free = [int(e) for e in np.unique(electrode[rows])]
        if len(free) <= n_per_window:
            chosen = free
        else:
            chosen = []
            for p in points:
                dist = ((grid_X[free] - p) ** 2).sum(axis=1)                       # [n_free]
                chosen.append(free.pop(int(np.argmin(dist))))
        keep[rows[np.isin(electrode[rows], chosen)]] = True
    return keep


def origins_for(last_window: int, first: int, stride: int) -> list[int]:
    """Forecast origins ``k``: ``first, first + stride, ...`` up to ``last_window - 1`` (window ``k + 1`` must exist).

    Args:
        last_window: Index of the session's last window.
        first: First origin.
        stride: Step between origins.

    Returns:
        The origins, ascending.
    """
    return list(range(first, last_window, stride))


def build_channels(session: DriftSession, muscles: Sequence[str] | None, window: int) -> list[ChannelData]:
    """Split a session into its EMG channels, each trial tagged with its window ``j // window``.

    A session with ``truth`` and ``noise`` attributes (synthetic) gives each channel its truth map and noise model.

    Args:
        session: One implant in delivery order.
        muscles: Muscles to keep; ``None`` keeps every channel.
        window: Stimulations per window.

    Returns:
        One :class:`ChannelData` per kept muscle, in file order.

    Raises:
        ValueError: If a requested muscle is not in the session, a synthetic channel lacks a truth map or a ``mu`` column,
            or its ``mu`` is not the truth map at the delivered trials.
    """
    wanted = list(session.emg_names) if muscles is None else list(muscles)
    unknown = [m for m in wanted if m not in session.emg_names]
    if unknown:
        raise ValueError(f"{session.implant}: muscle(s) {unknown} not in {list(session.emg_names)}")
    grid_X = scale_xy(session.ch2xy, session.ch2xy)                                 # [E, 2]
    out = []
    for muscle in [m for m in session.emg_names if m in wanted]:
        df = session.trials[session.trials["muscle"] == muscle].sort_values("j").reset_index(drop=True)
        df = df.assign(window=df["j"] // window)
        X = scale_xy(df[["p0", "p1"]].to_numpy(float), session.ch2xy)               # [N, 2]
        truth, noise = _synthetic_parts(session, muscle, df)
        out.append(ChannelData(session.implant, muscle, df, X, grid_X, truth, noise))
    return out


def _synthetic_parts(
    session: DriftSession, muscle: str, df: pd.DataFrame
) -> tuple[np.ndarray | None, "NoiseModel | None"]:
    """The truth map and noise model of one synthetic channel, or ``(None, None)`` for a recorded session.

    Raises:
        ValueError: If the session has ``truth`` / ``noise`` but this muscle has no truth map, the trials have no ``mu``
            column, or ``mu`` differs from ``truth[j, electrode]`` on the delivered trials (the two must be the same
            expected response, or the exact scores and the regret against the truth would disagree).
    """
    truth_map, noise = getattr(session, "truth", None), getattr(session, "noise", None)
    if truth_map is None and noise is None:
        return None, None
    if truth_map is None or noise is None or muscle not in truth_map or "mu" not in df:
        raise ValueError(f"{session.implant}/{muscle}: a synthetic channel needs a truth map, a noise model and a 'mu' column")
    truth = np.asarray(truth_map[muscle], dtype=float)                              # [J, E]
    j, e = df["j"].to_numpy(int), df["electrode"].to_numpy(int)                     # [N] each
    if not np.isfinite(truth).all() or not np.allclose(df["mu"].to_numpy(float), truth[j, e], rtol=_TRUTH_RTOL, atol=0.0):
        raise ValueError(f"{session.implant}/{muscle}: the trials' mu is not truth[j, electrode]")
    return truth, noise


def symmetric_window(centre: int, half_width: int) -> tuple[int, int]:
    """Inclusive bounds ``[centre - half_width, centre + half_width]`` of the in-vivo symmetric ground-truth window.

    Args:
        centre: Stimulation index the ground truth describes (``T + 1`` for origin ``T``).
        half_width: Half width in stimulations (``gt_window_stimulations``).

    Returns:
        ``(lo, hi)``.
    """
    return centre - half_width, centre + half_width


def window_ground_truth(trials: pd.DataFrame, lo: int, hi: int, n_electrodes: int) -> np.ndarray:
    """Per-electrode ground truth: the mean of each electrode's hits at stimulations ``lo <= j <= hi``.

    Args:
        trials: The channel's trials (columns ``j``, ``electrode``, ``y``).
        lo: First stimulation of the window (inclusive).
        hi: Last stimulation of the window (inclusive).
        n_electrodes: Number of electrodes of the array.

    Returns:
        Mean ``y`` of each electrode over the window, shape [E]; NaN for an electrode with no hit in it (flagged by the
        caller, never imputed).
    """
    w = trials[(trials["j"] >= lo) & (trials["j"] <= hi)]
    sums = np.bincount(w["electrode"].to_numpy(int), weights=w["y"].to_numpy(float), minlength=n_electrodes)  # [E]
    counts = np.bincount(w["electrode"].to_numpy(int), minlength=n_electrodes)                                # [E]
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def electrode_choice(grid_mean: np.ndarray, gt: np.ndarray) -> tuple[int, float, float, bool]:
    """Electrode a model would stimulate next, scored against the window ground truth.

    Args:
        grid_mean: Predicted mean at every electrode for the forecast window, shape [E].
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


def check_channels_match_dataset(cfg: DriftForecastConfig, channels: Sequence[ChannelData]) -> None:
    """Fail fast unless every channel has what the dataset needs: truth and noise (synthetic) or neither (spinal).

    Args:
        cfg: Resolved config.
        channels: The run's channels.

    Raises:
        RuntimeError: On the first channel whose truth map / noise model does not match ``cfg.dataset``.
    """
    for ch in channels:
        if (ch.truth is None) != (ch.noise is None) or (cfg.dataset == "synthetic") == (ch.truth is None):
            raise RuntimeError(f"{ch.implant}/{ch.muscle}: dataset {cfg.dataset!r} does not match the channel's truth map "
                               f"({ch.truth is not None}) and noise model ({ch.noise is not None})")


def synthetic_module() -> Any:
    """The generator module ``data/synthetic_drift.py`` (imported lazily: a spinal run never needs it).

    Returns:
        The module; it provides ``COHORT``, ``build_sessions(synthetic_block, seed)``, ``scenario_of`` and
        ``scenario_block`` (the per-scenario cell stamp).
    """
    from ..data import synthetic_drift  # noqa: PLC0415 - lazy

    return synthetic_drift


def data_cohort(dataset: str, synthetic: Mapping[str, Any] | None, implant: str | None = None) -> str:
    """Cohort stamp of a run's data (``implant=None``) or of one implant's cells (the data part of a cell identity).

    Spinal: the loader's ``spinal_ordered.COHORT`` (unchanged, so the in-vivo cache stays valid). Synthetic: the
    generator's ``COHORT`` plus a short digest. The **cell** stamp (``implant`` given) digests only what that implant's
    scenario depends on (``synthetic_drift.scenario_block``: generator, noise, session size, the scenario's own
    controls; per-scenario since 2026-12-08), so a changed parameter can never reuse a stale cell while editing one
    scenario keeps every other scenario's cells. The **run** stamp digests the whole block; it is what the resolved
    config records and what a replot checks before it rebuilds the sessions.

    Args:
        dataset: ``'spinal'`` or ``'synthetic'``.
        synthetic: The run's ``synthetic`` block (required for ``'synthetic'``).
        implant: A synthetic implant ``synth_<scenario>_<protocol>`` for its cell stamp; ``None`` for the run stamp.
            Ignored for spinal.

    Returns:
        The stamp.

    Raises:
        ValueError: On an unknown dataset, a synthetic dataset without its block, or an implant of no scenario.
    """
    if dataset == "spinal":
        return spinal_ordered.COHORT
    if dataset == "synthetic" and synthetic:
        gen = synthetic_module()
        if implant is None:
            return f"{gen.COHORT}:{cell_key(synthetic)}"
        return f"{gen.COHORT}:{cell_key(gen.scenario_block(synthetic, gen.scenario_of(implant, synthetic)))}"
    raise ValueError(f"no data cohort for dataset {dataset!r} (synthetic needs its synthetic: block)")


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
    cohorts: dict[str, str] = {}
    samplings: list[tuple[int, int] | None]
    if block is None:
        samplings = [None]
    else:
        samplings = ([None] if block["include_full_array"] else []) + \
            [(int(n), d) for n in block["n_per_window"] for d in range(int(block["n_draws"]))]
    out: list[CellSpec] = []
    for ch, sampling in ((ch, s) for ch in channels for s in samplings):
        mask = None
        if sampling is not None:
            mask = sobol_context_mask(ch.trials, ch.grid_X, sampling[0],
                                      seed_for(CONTEXT_SEED_NAME, ch.implant, *sampling, base_seed=cfg.seed))
        for k in origins_for(ch.last_window, int(o["first"]), int(o["stride"])):
            for model in cfg.model_keys:
                params = cfg.raw["models"][model]
                identity = {
                    "cache_version": DRIFT_FORECAST_CACHE_VERSION,
                    "experiment": _CELL_EXPERIMENT,
                    "data_cohort": cohorts.setdefault(ch.implant, data_cohort(cfg.dataset, cfg.raw.get("synthetic"),
                                                                              ch.implant)),
                    "response": cfg.raw["response"],
                    "implant": ch.implant,
                    "muscle": ch.muscle,
                    "origin": k,
                    "model": model,
                    "model_version": versions[model],
                    "params": copy.deepcopy(params),
                    "scores": {k: cfg.raw["scores"][k] for k in _CELL_SCORE_KEYS},
                    "window": cfg.window,
                    "seed": cfg.seed,
                    "device": cfg.device_of(model),
                }
                if DRIFT_PREDICTIVE_KIND[model] == "bars":
                    identity["stored_quantiles"] = list(band_levels(cfg))
                if cfg.dataset == "synthetic":                             # the cell also stores its expected scores
                    identity["truth_scores"] = {"expected_quantiles": int(cfg.raw["scores"]["expected_quantiles"])}
                if sampling is not None:                                  # whole-array cells keep the baseline identity
                    identity["context_sampling"] = {"method": "sobol", "version": CONTEXT_SAMPLING_VERSION,
                                                    "n_per_window": sampling[0], "draw": sampling[1]}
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
    """Fit one model on the windows ``<= k`` of one channel and score its forecast of window ``k + 1``.

    ``t`` is the stimulation index ``j``. One ``predict`` call serves the held-out stimulations, each at its own ``j``,
    and the whole electrode grid at ``t = T + 1`` (the grid rows carry their own predicted mean as a placeholder
    observation, which is dropped before anything is stored).

    Args:
        spec: The cell.
        cfg: Resolved config.
        build_model: ``build_drift_model``-compatible factory ``(key, *, device, seed, params) -> DriftForecaster``.

    Returns:
        ``(payload, arrays)``: JSON scalars and fit diagnostics, and the per-target and per-electrode arrays.

    Raises:
        RuntimeError: If the context holds a trial from a later window, the target is not exactly window ``k + 1``, or a
            forecast / score is non-finite.
    """
    ch, k = spec.channel, spec.origin
    df = ch.trials
    past = (df["window"] <= k).to_numpy()                                          # [N]
    ctx = past.copy()                                                             # [N]
    if spec.context_mask is not None:
        ctx &= spec.context_mask                                                  # the queried electrodes only
    tgt = (df["window"] == k + 1).to_numpy()                                       # [N] the whole target window
    T = (k + 1) * cfg.window - 1                                                  # last stimulation of the context
    X_ctx, t_ctx, y_ctx = ch.X[ctx], df.loc[ctx, "j"].to_numpy(float), df.loc[ctx, "y"].to_numpy(float)  # [Nc,2] [Nc] [Nc]
    X_tgt, y_tgt = ch.X[tgt], df.loc[tgt, "y"].to_numpy(float)                    # [Nt, 2] [Nt]
    t_tgt = df.loc[tgt, "j"].to_numpy(float)                                      # [Nt]
    if ((spec.context_mask is None and t_ctx.size != int(past.sum()))
            or not np.array_equal(np.unique(df.loc[ctx, "window"]), np.unique(df.loc[past, "window"]))
            or t_ctx.max() > T or t_tgt.size == 0 or not ((t_tgt > T) & (t_tgt <= T + cfg.window)).all()
            or X_ctx.shape[0] != t_ctx.size):
        raise RuntimeError(f"{spec.label}: the context does not cover windows 0..{k} (j <= {T}, nothing later) or a "
                           f"target lies outside j in ({T}, {T + cfg.window}]")
    extra = () if spec.sampling is None else ("sobol", *spec.sampling)            # whole array: the baseline seed
    cell_seed = seed_for(_CELL_EXPERIMENT, ch.implant, ch.muscle, spec.model, k, *extra, base_seed=cfg.seed)
    mu_tgt = df.loc[tgt, "mu"].to_numpy(float) if ch.noise is not None else None     # [Nt] synthetic only
    model, core, timing = fit_and_score(
        spec.label, spec.model, build_model, device=cfg.device_of(spec.model), seed=cell_seed,
        params=cfg.raw["models"][spec.model], scores=cfg.raw["scores"], levels=band_levels(cfg),
        context=(X_ctx, t_ctx, y_ctx), targets=(X_tgt, t_tgt, y_tgt), grid_X=ch.grid_X, t_grid=T + 1.0,
        noise=ch.noise, mu_tgt=mu_tgt,
    )
    payload = {
        "implant": ch.implant, "muscle": ch.muscle, "model": spec.model, "model_version": model.version,
        "origin": k, "n_context": int(ctx.sum()), "n_targets": int(tgt.sum()),
        "context_sampling": None if spec.sampling is None else {"n_per_window": spec.sampling[0],
                                                                "draw": spec.sampling[1]},
        "crps_sum": float(core["crps"].sum()), "n_floor_binds": int(core["log_floored"].sum()),
        "n_outer": int(core["outer"].sum()),
        "fit_diagnostics": _jsonable(model.fit_diagnostics()), **timing,
    }
    arrays = {
        "j": df.loc[tgt, "j"].to_numpy(int), "steps_ahead": t_tgt.astype(int) - T,
        "electrode": df.loc[tgt, "electrode"].to_numpy(int), **core,
    }
    return payload, arrays


def fit_and_score(
    label: str,
    model_key: str,
    build_model: ModelFactory,
    *,
    device: str,
    seed: int,
    params: Mapping[str, Any],
    scores: Mapping[str, Any],
    levels: tuple[float, float],
    context: tuple[np.ndarray, np.ndarray, np.ndarray],
    targets: tuple[np.ndarray, np.ndarray, np.ndarray],
    grid_X: np.ndarray,
    t_grid: float,
    noise: "NoiseModel | None" = None,
    mu_tgt: np.ndarray | None = None,
    y_bins: np.ndarray | None = None,
) -> tuple[DriftForecaster, dict[str, np.ndarray], dict[str, float]]:
    """Fit one forecaster on a context and score its forecast of the targets: the core every drift-forecast cell shares.

    One ``predict`` call serves the targets, each at its own ``t``, and the whole electrode grid at ``t_grid`` (the grid
    rows carry their own predicted mean as a placeholder observation, which is dropped before anything is returned).
    The global seeds are set to ``seed`` first.

    Args:
        label: Cell label (error messages).
        model_key: Drift model key (``DRIFT_PREDICTIVE_KIND``).
        build_model: ``build_drift_model``-compatible factory.
        device: Device of the model.
        seed: Cell seed (global seeds and the model's own).
        params: The model's params, passed verbatim to ``build_model``.
        scores: The ``scores`` block (``crps_levels``, ``log_score_bins``, ``log_score_floor``, and with ``noise``
            ``expected_quantiles``).
        levels: Levels of the stored central-interval quantiles of a bar predictive.
        context: ``(X [Nc, 2], t [Nc], y [Nc])`` the model is fitted on.
        targets: ``(X [Nt, 2], t [Nt], y [Nt])`` to forecast.
        grid_X: Scaled positions of every electrode, shape [E, 2].
        t_grid: Time at which the grid is forecast.
        noise: Synthetic observation model (adds the expected scores), or None.
        mu_tgt: Truth E[y] at each target, shape [Nt]; required with ``noise``.
        y_bins: Responses the causal log-score bins are built from, shape [Nb]; default the context's ``y``.

    Returns:
        ``(model, arrays, timing)``: the fitted model; ``y``, ``mean``, ``sd``, ``crps``, ``log_score``, ``log_floored``,
        ``pit``, ``outer`` (each [Nt]), ``grid_mean`` [E], bar rows ``q_lo`` / ``q_hi`` [Nt], synthetic ``exp_crps`` /
        ``exp_log_score`` [Nt]; and ``fit_s`` / ``predict_s`` / ``wall_s``.

    Raises:
        RuntimeError: If a forecast / score is non-finite or the predictive is not of the declared kind.
    """
    X_ctx, t_ctx, y_ctx = context
    X_tgt, t_tgt, y_tgt = targets
    y_bins = y_ctx if y_bins is None else y_bins
    n_t, n_e = int(y_tgt.shape[0]), grid_X.shape[0]
    set_seed(seed)
    t0 = time.perf_counter()
    model = build_model(model_key, device=device, seed=seed, params=params)
    model.fit(X_ctx, t_ctx, y_ctx)
    t_fit = time.perf_counter()
    pred = model.predict(np.vstack([X_tgt, grid_X]), np.concatenate([t_tgt, np.full(n_e, float(t_grid))]))
    t_pred = time.perf_counter()

    mean, sd = np.asarray(pred.mean, dtype=float), np.asarray(pred.sd, dtype=float)  # [Nt + E]
    if mean.shape != (n_t + n_e,) or sd.shape != mean.shape or not (np.isfinite(mean).all() and np.isfinite(sd).all()):
        raise RuntimeError(f"{label}: forecast has shape {mean.shape} / non-finite mean or sd")
    if DRIFT_PREDICTIVE_KIND[model_key] == "gaussian" and pred.kind != "gaussian":
        raise RuntimeError(f"{label}: declared Gaussian, but the predictive is {pred.kind!r}; its quantiles cannot be "
                           "derived from the mean and SD")
    s = scores
    y_full = np.concatenate([y_tgt, mean[n_t:]])                                  # [Nt + E] grid rows: placeholders
    crps = fs.crps(pred, y_full, int(s["crps_levels"]))[:n_t]                     # [Nt]
    log_score, floored = fs.causal_bin_log_score(pred, y_full, y_bins, int(s["log_score_bins"]),
                                                 float(s["log_score_floor"]))
    pit = fs.pit(pred, y_full)[:n_t]                                              # [Nt]
    outer = np.asarray(pred.in_outer_bucket(y_full), dtype=bool)[:n_t]            # [Nt]
    log_score, floored = log_score[:n_t], floored[:n_t]                           # [Nt]
    expected = None
    if noise is not None:                                                         # synthetic: the exact expected scores
        if mu_tgt is None:
            raise ValueError(f"{label}: a synthetic cell needs the truth mu of its targets")
        y_q = observation_quantiles(noise, mu_tgt, int(s["expected_quantiles"]))   # [Nt, Q]
        y_q_full = np.vstack([y_q, np.repeat(mean[n_t:, None], y_q.shape[1], axis=1)])  # [Nt + E, Q] grid: placeholders
        expected = tuple(a[:n_t] for a in fs.expected_score(pred, y_q_full, y_bins, int(s["crps_levels"]),
                                                            int(s["log_score_bins"]), float(s["log_score_floor"])))
    t_end = time.perf_counter()

    arrays = {
        "y": y_tgt, "mean": mean[:n_t], "sd": sd[:n_t], "crps": crps, "log_score": log_score,
        "log_floored": floored, "pit": pit, "outer": outer, "grid_mean": mean[n_t:],
    }
    if DRIFT_PREDICTIVE_KIND[model_key] == "bars":
        q = np.asarray(pred.ppf(np.asarray(levels)), dtype=float)[:n_t]            # [Nt, 2]
        if q.shape != (n_t, 2) or not np.isfinite(q).all() or (q[:, 0] > q[:, 1]).any():
            raise RuntimeError(f"{label}: band quantiles have shape {q.shape} or are non-finite / unordered")
        arrays["q_lo"], arrays["q_hi"] = q[:, 0], q[:, 1]
    if expected is not None:
        arrays["exp_crps"], arrays["exp_log_score"] = expected
    return model, arrays, {"fit_s": t_fit - t0, "predict_s": t_pred - t_fit, "wall_s": t_end - t0}


def observation_quantiles(noise: "NoiseModel", truth: np.ndarray, n_quantiles: int) -> np.ndarray:
    """Quantiles of the observation distribution at each trial, the nodes of the expected-score quadrature.

    The levels are ``(q + 1/2) / n_quantiles`` (deterministic: no sampling noise in the expected scores).

    Args:
        noise: The synthetic observation model; its ``ppf`` takes the signal, ``noise.signal_from_truth(truth)``.
        truth: Expected response E[y | electrode, j] of each trial (the ``mu`` column of the trials table), shape [N].
        n_quantiles: Number of quantile levels Q.

    Returns:
        ``noise.ppf`` at the levels, shape [N, Q].

    Raises:
        RuntimeError: If the model returns another shape or a non-finite quantile.
    """
    u = (np.arange(n_quantiles, dtype=float) + 0.5) / n_quantiles                   # [Q]
    signal = np.asarray(noise.signal_from_truth(truth), dtype=float)                # [N]
    y_q = np.asarray(noise.ppf(u[None, :], signal[:, None]), dtype=float)           # [N, Q]
    if y_q.shape != (signal.shape[0], n_quantiles) or not np.isfinite(y_q).all():
        raise RuntimeError(f"noise.ppf returned shape {y_q.shape} / non-finite values for {signal.shape[0]} trials x "
                           f"{n_quantiles} levels")
    return y_q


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
        ``obs``, ``origins``, ``channel_scores``, ``channel_contrasts``, ``contrasts``, ``pit_hist`` and ``grid`` tables;
        ``grid`` holds each cell's predicted mean at every electrode at ``t = T + 1`` (the map the pick is the argmax of;
        added 2026-12-02 for the illustrations' full forecast maps).

    Raises:
        RuntimeError: If two models of one channel were run on different origin sets, or a CRPS sum is not positive.
    """
    sc, half = cfg.raw["scores"], int(cfg.raw["gt_window_stimulations"])
    synthetic = cfg.dataset == "synthetic"
    z_lo, z_hi = (float(stats.norm.ppf(u)) for u in band_levels(cfg))
    obs_parts, origin_rows, grid_parts = [], [], []
    origin_sets: dict[tuple[str, str, str], set[int]] = {}
    for spec, payload, arr in cells:
        ch, k, model = spec.channel, spec.origin, spec.model
        origin_sets.setdefault((ch.implant, ch.muscle, model), set()).add(k)
        q_lo, q_hi = _band_quantiles(spec, arr, z_lo, z_hi)
        obs_row = {
            "implant": ch.implant, "muscle": ch.muscle, "model": model, "model_version": payload["model_version"],
            "origin": k, "window": k + 1, "j": arr["j"], "steps_ahead": arr["steps_ahead"],
            "electrode": arr["electrode"], "y": arr["y"],
            "mean": arr["mean"], "sd": arr["sd"], "crps": arr["crps"], "log_score": arr["log_score"],
            "log_floored": arr["log_floored"], "pit": arr["pit"], "outer": arr["outer"], "q_lo": q_lo, "q_hi": q_hi,
        }
        grid_mean = np.asarray(arr["grid_mean"], dtype=float)                       # [E] mean at t = T + 1
        grid_parts.append(pd.DataFrame({"implant": ch.implant, "muscle": ch.muscle, "model": model, "origin": k,
                                        "electrode": np.arange(grid_mean.size), "grid_mean": grid_mean}))
        first_target = (k + 1) * cfg.window                                         # T + 1
        n_e = ch.grid_X.shape[0]
        gt = window_ground_truth(ch.trials, *symmetric_window(first_target, half), n_e)   # [E] around T + 1
        pick, pick_gt, regret, has_gt = electrode_choice(grid_mean, gt)
        row = {
            "implant": ch.implant, "muscle": ch.muscle, "model": model, "origin": k,
            "n_targets": payload["n_targets"], "crps_sum": payload["crps_sum"], "pick": pick, "pick_gt": pick_gt,
            "regret_rel": regret, "pick_has_gt": has_gt, "device": payload.get("device", spec.identity["device"]),
        }
        if synthetic:                                                               # the three-ground-truth audit
            truth = ch.truth[arr["j"], arr["electrode"]]                            # [Nt] E[y | electrode, j] of each target
            obs_row.update(mu=truth, mean_err=arr["mean"] - truth, exp_crps=arr["exp_crps"],
                           exp_log_score=arr["exp_log_score"])
            last_future = first_target + int(cfg.raw["gt_future_window_stimulations"]) - 1   # T + F, inclusive
            for name, ground_truth in (("true", ch.truth[first_target]),                  # [E] E[y | electrode, T + 1]
                                       ("future", window_ground_truth(ch.trials, first_target, last_future, n_e))):
                _, _, row[f"regret_{name}"], row[f"{name}_has_gt"] = electrode_choice(grid_mean, ground_truth)
        obs_parts.append(pd.DataFrame(obs_row))
        origin_rows.append(row)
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
        "grid": pd.concat(grid_parts, ignore_index=True),
    }


def assemble_sampled_tables(
    cells: Sequence[tuple[CellSpec, dict[str, Any], dict[str, Any]]], cfg: DriftForecastConfig
) -> dict[str, pd.DataFrame]:
    """:func:`assemble_tables` per context sampling, stacked with ``sampling`` / ``n_per_window`` / ``draw`` columns.

    A run without ``context_sampling`` gets exactly :func:`assemble_tables`'s tables. Otherwise every (``n_per_window``,
    draw) group, and the whole-array group, is assembled on its own (so contrasts and origin-set checks never mix
    samplings) and tagged: ``sampling`` = ``'sobol'`` or ``'full'``, ``n_per_window`` (the array size for ``'full'``)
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
               "n_per_window": n_e if sampling is None else sampling[0], "draw": 0 if sampling is None else sampling[1]}
        for name, df in assemble_tables(group, cfg).items():
            parts.setdefault(name, []).append(df.assign(**tag))
    return {name: pd.concat(dfs, ignore_index=True) for name, dfs in parts.items()}


def _default_model_hooks() -> tuple[ModelFactory, VersionFn]:
    """The real forecasters (imported lazily: ``models/drift.py`` pulls in torch, TabPFN and GPyTorch)."""
    from ..models.drift import build_drift_model, drift_model_version  # noqa: PLC0415 - lazy

    return build_drift_model, drift_model_version


def load_sessions(
    raw: Mapping[str, Any], implants: Sequence[str] | None = None, *, data_root: str | None = None
) -> dict[str, DriftSession]:
    """Load, or for the synthetic dataset rebuild, the sessions of a run in delivery order.

    Used by the run and by ``--replot`` (which passes the run's resolved config), so both see the same data: spinal
    sessions are read from ``data_root`` with the run's response rule; synthetic ones are generated from the ``synthetic``
    block and the base seed (deterministic).

    Args:
        raw: Resolved config mapping (keys ``dataset``, ``implants``, ``response``, ``data_root``, ``synthetic``, ``seed``).
        implants: Implants to return; default every implant of ``raw``.
        data_root: Overrides ``raw['data_root']`` (spinal only).

    Returns:
        Session per implant id.

    Raises:
        ValueError: On an unknown dataset, or a synthetic implant the generator did not build.
    """
    wanted = list(raw["implants"] if implants is None else implants)
    if raw["dataset"] == "spinal":
        root = str(raw["data_root"]) if data_root is None else data_root
        return {i: spinal_ordered.load_ordered_session(i, data_root=root, response=raw["response"], time_axis="blocks")
                for i in wanted}
    if raw["dataset"] != "synthetic":
        raise ValueError(f"unknown dataset {raw['dataset']!r}; known: {list(DATASETS)}")
    built = synthetic_module().build_sessions(raw["synthetic"], int(raw["seed"]))
    missing = [i for i in wanted if i not in built]
    if missing:
        raise ValueError(f"implant(s) {missing} are not built by the synthetic block; it builds {sorted(built)}")
    return {i: built[i] for i in wanted}


def run(
    cfg: DriftForecastConfig,
    *,
    dry_run: bool = False,
    progress_bar_width: int | None = None,
    sessions: Mapping[str, DriftSession] | None = None,
    build_model: ModelFactory | None = None,
    model_version: VersionFn | None = None,
    cells_only: bool = False,
    claim_ttl_s: float | None = None,
) -> str | None:
    """Run (or resume) the rolling-origin forecasts and write the tables.

    Several lanes can share one run: each is started with ``cells_only`` and ``claim_ttl_s``, claims a missing cell
    before computing it, skips cells another lane holds, and writes no tables. A final plain run then finds every cell
    in the cache and writes the tables.

    Args:
        cfg: Resolved config.
        dry_run: Only print the number of cells per model and how many are cached; fit nothing.
        progress_bar_width: With ``dry_run``: print the :func:`format_progress` dashboard (bars of this width) instead
            of the per-model counts.
        cells_only: Compute (or find) the cells and stop: no tables, no ``config.yaml`` (a lane of a shared run).
        claim_ttl_s: Work-pool mode: claim lifetime in seconds (longer than the slowest cell); ``None`` computes
            every miss.
        sessions: Pre-built sessions (tests); default loads ``cfg.raw['implants']``.
        build_model: Forecaster factory (tests); default ``models.drift.build_drift_model``.
        model_version: Version function (tests); default ``models.drift.drift_model_version``.

    Returns:
        The run directory, or ``None`` for a dry run.

    Raises:
        RuntimeError: If any cell failed (after the completed ones were cached; no tables are written then, so no
            table ever mixes models on different origin sets).
        ValueError: If ``claim_ttl_s`` is given without ``cells_only`` (a lane skips claimed cells, so its tables
            would be incomplete).
    """
    if claim_ttl_s is not None and not cells_only:
        raise ValueError("claim_ttl_s (work-pool lanes) requires cells_only: a lane's tables would miss claimed cells")
    if build_model is None or model_version is None:
        default_build, default_version = _default_model_hooks()
        build_model, model_version = build_model or default_build, model_version or default_version
    sessions = dict(sessions) if sessions is not None else load_sessions(cfg.raw)
    channels = [ch for implant in cfg.raw["implants"]
                for ch in build_channels(sessions[implant], cfg.raw["muscles"], cfg.window)]
    check_channels_match_dataset(cfg, channels)
    versions = {m: model_version(m, cfg.raw["models"][m]) for m in cfg.model_keys}
    specs = enumerate_cells(cfg, channels, versions)
    root = str(cfg.raw["cells_root"])

    if dry_run and progress_bar_width is not None:
        print(format_progress(cfg, cell_progress(cfg, specs, root), progress_bar_width))
        return None
    if dry_run:
        for m in cfg.model_keys:
            ms = [s for s in specs if s.model == m]
            cached = sum(load_cell(root, cfg.dataset, _CELL_EXPERIMENT, cell_key(s.identity), s.identity) is not None
                         for s in ms)
            print(f"{m}: {len(ms)} cells, {cached} cached, {len(ms) - cached} to compute")
        print(f"channels: {len(channels)}, cells: {len(specs)}")
        return None

    set_seed(cfg.seed)
    store = CellStore(root=root, claim_ttl_s=claim_ttl_s)
    done: list[tuple[CellSpec, dict[str, Any], dict[str, Any]]] = []
    for spec in specs:
        res = cfg.cached_elsewhere(root, spec) or store.run(cfg.dataset, _CELL_EXPERIMENT, spec.identity, spec.label,
                                                            lambda s=spec: compute_cell(s, cfg, build_model))
        if res is not None and not cells_only:     # a lane keeps nothing: tens of thousands of cells exhaust host RAM
            done.append((spec, res[0], res[1]))
    print(f"cells: {store.computed} computed, {store.hits} cached, {store.claimed_elsewhere} claimed by another lane, "
          f"{len(store.failures)} failed", flush=True)
    store.raise_if_failed()
    if cells_only:
        return cfg.run_dir

    tables = assemble_sampled_tables(done, cfg)
    tdir = os.path.join(cfg.run_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(os.path.join(tdir, f"{name}.csv.gz" if name in GZ_TABLES else f"{name}.csv"), index=False)
    resolved = copy.deepcopy(cfg.raw)
    resolved["resolved"] = {"data_cohort": cfg.data_cohort, "model_versions": versions,
                            "cache_version": DRIFT_FORECAST_CACHE_VERSION}
    with open(os.path.join(cfg.run_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(json.loads(json.dumps(resolved, default=str)), handle, sort_keys=False, allow_unicode=True)
    return cfg.run_dir


#: Characters of a progress bar: computed, claimed by a running lane, still to compute.
_BAR_DONE, _BAR_RUNNING, _BAR_TODO = "#", ">", "-"


def cell_progress(cfg: DriftForecastConfig, specs: Sequence[CellSpec], root: str) -> pd.DataFrame:
    """Per implant and model: how many cells exist in the cache, are claimed by a running lane, or are still to compute.

    A cell counts as done when its ``.json`` and ``.pkl`` exist for its own device or one of ``accept_devices`` (the key
    is a hash of the full identity, so a file under that key was written for that identity); it counts as running when
    it is not done and a work-pool claim exists. Only file existence is checked: no cell is read, nothing is written.

    Args:
        cfg: Resolved config.
        specs: :func:`enumerate_cells` output.
        root: Cell cache root.

    Returns:
        Columns ``implant``, ``model``, ``n_cells``, ``n_done``, ``n_running`` (one row per implant x model, in grid
        order).
    """
    rows = []
    for spec in specs:
        devices = dict.fromkeys([spec.identity["device"], *(cfg.raw["accept_devices"] or [])])
        paths = [cell_path(root, cfg.dataset, _CELL_EXPERIMENT, cell_key({**spec.identity, "device": d}))
                 for d in devices]                                                   # .../<key>.json
        done = any(os.path.exists(j) and os.path.exists(j[:-len(".json")] + ".pkl") for j in paths)
        running = not done and any(os.path.exists(j + CLAIM_SUFFIX) for j in paths)
        rows.append({"implant": spec.channel.implant, "model": spec.model, "done": done, "running": running})
    table = pd.DataFrame(rows)
    return (table.groupby(["implant", "model"], sort=False)
            .agg(n_cells=("done", "size"), n_done=("done", "sum"), n_running=("running", "sum")).reset_index())


def _bar(done: int, running: int, total: int, width: int) -> str:
    """``[###>>-----]  42%    123/290``: the done, running and to-compute shares of ``total`` cells."""
    n_done = round(width * done / total) if total else 0
    n_run = min(width - n_done, round(width * running / total)) if total else 0
    bar = _BAR_DONE * n_done + _BAR_RUNNING * n_run + _BAR_TODO * (width - n_done - n_run)
    pct = 100.0 * done / total if total else 0.0
    return f"[{bar}] {pct:4.0f}% {done:>6}/{total:<6}"


def format_progress(cfg: DriftForecastConfig, progress: pd.DataFrame, bar_width: int) -> str:
    """Text dashboard of :func:`cell_progress`.

    A scenario x protocol grid (synthetic) or one row per implant (spinal), then one bar per model and the total.

    Args:
        cfg: Resolved config.
        progress: :func:`cell_progress` output.
        bar_width: Characters per bar.

    Returns:
        The dashboard, lines joined by newlines.
    """
    cols = ["n_cells", "n_done", "n_running"]

    def bar(r: pd.Series) -> str:
        return _bar(int(r["n_done"]), int(r["n_running"]), int(r["n_cells"]), bar_width)

    per_implant = progress.groupby("implant", sort=False)[cols].sum()
    legend = f"{_BAR_DONE} done  {_BAR_RUNNING} running (claimed)  {_BAR_TODO} to compute"
    lines = [f"drift_forecast cells: {cfg.dataset} / {cfg.raw['tag']}  ({cfg.raw['cells_root']})   {legend}", ""]
    if cfg.dataset == "synthetic":
        block = cfg.raw["synthetic"]
        protocols, scenarios = list(block["protocols"]), list(block["scenarios"])
        label = max(len("scenario"), *(len(sc) for sc in scenarios))
        cell_w = bar_width + 26
        lines.append(f"{'scenario':<{label}}  " + "".join(f"{p:<{cell_w}}" for p in protocols))
        for scenario in scenarios:
            row = []
            for protocol in protocols:
                implant = f"synth_{scenario}_{protocol}"
                text = bar(per_implant.loc[implant]) if implant in per_implant.index else "(not in this run)"
                row.append(f"{text:<{cell_w}}")
            lines.append(f"{scenario:<{label}}  " + "".join(row))
    else:
        label = max(len("implant"), *(len(i) for i in per_implant.index))
        lines.append(f"{'implant':<{label}}")
        lines += [f"{implant:<{label}}  {bar(r)}" for implant, r in per_implant.iterrows()]
    per_model = progress.groupby("model", sort=False)[cols].sum()
    label = max(len("model"), len("TOTAL"), *(len(m) for m in per_model.index))
    lines += ["", f"{'model':<{label}}"]
    lines += [f"{model:<{label}}  {bar(r)}" for model, r in per_model.iterrows()]
    lines += ["", f"{'TOTAL':<{label}}  {bar(per_model.sum())}"]
    return "\n".join(lines)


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
    p.add_argument("--progress", nargs="?", type=int, const=30, default=None, metavar="BAR_WIDTH",
                   help="read-only dashboard of computed / running / missing cells per scenario x protocol (synthetic) "
                        "or implant (spinal), per model and in total; fits nothing (default bar width 30)")
    p.add_argument("--replot", action="store_true",
                   help="rebuild the figures and the candidates table from the run's tables only; fits nothing")
    p.add_argument("--run-dir", help="with --replot: the run directory to replot (instead of --config's)")
    p.add_argument("--data-root", help="with --replot: overrides the run config's data_root")
    p.add_argument("--held-implants", nargs="*", default=None,
                   help="with --replot: implants left unranked in candidates.csv (default: none)")
    p.add_argument("--formats", nargs="+", default=["svg"], help="with --replot: figure formats (svg unless asked)")
    p.add_argument("--cells-only", action="store_true", help="compute the cells only; write no tables (a lane)")
    p.add_argument("--claim-ttl", type=float, default=None,
                   help="with --cells-only: work-pool lane, claim lifetime in seconds (longer than the slowest cell)")
    args = p.parse_args(list(argv) if argv is not None else None)
    if args.claim_ttl is not None and not args.cells_only:
        p.error("--claim-ttl requires --cells-only")
    if args.run_dir and not args.replot:
        p.error("--run-dir is only meaningful with --replot")
    if args.replot and (args.dry_run or args.progress is not None):
        p.error("--replot excludes --dry-run and --progress")
    if args.progress is not None and (args.cells_only or args.progress < 1):
        p.error("--progress needs a bar width >= 1 and excludes --cells-only")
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
    out = run(cfg, dry_run=args.dry_run or args.progress is not None, progress_bar_width=args.progress,
              cells_only=args.cells_only, claim_ttl_s=args.claim_ttl)
    if out is not None:
        print(out)
    return 0
