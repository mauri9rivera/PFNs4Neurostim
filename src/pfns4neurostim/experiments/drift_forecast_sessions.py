"""Multi-session forecasts of the synthetic drift benchmark v2 (Hyp E, Step 18; phase 1 2026-12-18, phase 2 2026-12-20).

::

    python -m pfns4neurostim drift_forecast_sessions --config configs/experiment/drift_forecast_sessions_synthetic.yaml
    python -m pfns4neurostim drift_forecast_sessions --config configs/experiment/drift_forecast_sessions_synthetic.yaml --dry-run
    python -m pfns4neurostim drift_forecast_sessions --config configs/experiment/drift_forecast_sessions_synthetic.yaml --set synthetic_sessions.n_draws=1 histories=[0,1]

The data are the series of ``data/synthetic_drift_sessions.py`` (``SyntheticSessionSeries``: ``S`` sessions of ``J``
stimulations per patient, one channel per prior draw, exact truth ``E[y | x, t]``, per target session one origin ``j0``,
one control flag and per-electrode ``target_changed`` flags, per-session ``drifted`` flags and the events table). There
is **no clock**: time is the cumulative stimulation index ``tau = s * J + j`` (column ``t``, in stimulations), read by
every model.

**Target sessions.** The block's ``target_sessions`` are forecast: phase 1 the last session only, phase 2 (snapshots,
user 2026-12-20) several, e.g. ``[4, 8, 12, 16]``. A channel is one (implant, muscle, target session ``s``).

**Cells.** One cell = (implant, muscle, target session ``s``, history ``h``, model row), for every configured ``h <= s``
(a larger history is skipped: there are only ``s`` past sessions); the origin is the patient's own ``j0_s =
series.origins[muscle][s]`` (drawn independently of the condition, so matched across conditions). The context is every
trial of sessions ``s - h .. s - 1`` plus the session-``s`` trials with ``j < j0``; the targets are the session-``s``
trials with ``j0 <= j < j0 + horizon``; the electrode grid is forecast at ``tau(s, j0)``. Later sessions never enter. Scores
are those of the v1 synthetic run (``drift_forecast.fit_and_score``: CRPS, causal-bin log score, PIT, exact expected CRPS
/ log score under the known noise, mean error against ``mu``); per target the table also carries ``drifted[s, electrode]``
and ``target_changed[s][electrode]``, and per cell the regret of the grid argmax against the true map at ``(s, j0)``, the
``control`` flag and, for the local conditions, that target session's target event's ``onset``,
``duration``, ramp progress ``progress_at_j0`` (the generator's ``ramp_progress``) and ``complete_at_j0``. The analysis splits on
``control`` and ``progress_at_j0``, not on ``drifted`` (nearly all True late in a local series). The causal log-score bins
are always built from the **full** context, so every row of a coordinate is scored on the same bins whatever context it
was fitted on.

**Model rows.** ``models:`` maps a row name to ``{model: <drift model key>, context_rule: null | latest | stratified,
params: {...}}``; ``params`` go verbatim to ``build_drift_model``. A context rule caps the context the model is fitted on
at the row's ``params.max_context`` **in the harness, before the fit** (the harness knows session membership, the GP does
not; the GP's own uniform subsample then never binds, and its behaviour for ``context_rule: null`` rows is unchanged):

- ``latest``: the ``max_context`` most recent trials by ``t``;
- ``stratified``: every target-session trial, the remainder split evenly across the past sessions (an indivisible
  remainder goes one trial each to the most recent sessions; a session too small for its share passes the rest on),
  uniform without replacement within each session, seeded per coordinate.

When the full context is ``<= max_context`` no rule binds: the cell identity then carries no rule, so the two rule rows
of a model share one cached cell (computed once).

**Cell identity:** cache version, experiment, data cohort (the generator's ``COHORT`` plus a digest of the implant's
``condition_block``), implant, muscle, target session, history, origin ``j0``, horizon, model key, version and params, the
cell score settings,
the expected-score quadrature, the base seed and device, the stored quantile levels of bar rows, and, only when it binds,
the context rule (rule, cap, version). Cached under ``<cells_root>/synthetic/drift_forecast_sessions/``.

Writes ``<output_root>/<tag>/``: ``config.yaml`` (resolved) and ``tables/`` (``obs.csv.gz``, ``origins.csv``,
``grid.csv.gz``); ``--replot`` draws the figures from them. Nothing here is a test (descriptive only).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from ..config import apply_overrides
from ..evaluation.cache import CellStore, cell_key, load_cell
from ..models.forecast import DRIFT_MODEL_KEYS, DRIFT_PREDICTIVE_KIND
from ..seeding import rng_for, seed_for, set_seed
from .drift_forecast import (ModelFactory, VersionFn, _band_quantiles, _default_model_hooks, _jsonable, electrode_choice,
                             fit_and_score, scale_xy)

if TYPE_CHECKING:  # the generator module is imported lazily (:func:`sessions_module`)
    from ..data.synthetic_drift import NoiseModel

__all__ = [
    "SESSIONS_CACHE_VERSION",
    "CONTEXT_RULES",
    "SessionsConfig",
    "SessionChannel",
    "SessionCellSpec",
    "load_sessions_config",
    "sessions_module",
    "cell_cohort",
    "build_session_channels",
    "even_quotas",
    "select_context",
    "enumerate_session_cells",
    "compute_session_cell",
    "assemble_session_tables",
    "run",
    "main",
]

#: Bump to invalidate every cached multi-session cell (2: phase 1 of 2026-12-18, cells store ``target_changed``; 3:
#: target sessions, 2026-12-20, the identity carries ``target_session``).
SESSIONS_CACHE_VERSION: int = 3
#: Context rules of the GP rows (contract §4).
CONTEXT_RULES: tuple[str, ...] = ("latest", "stratified")
#: Version of the context-rule implementation (in the identity of every cell whose rule binds).
CONTEXT_RULE_VERSION: int = 1
#: Seed name of the stratified selection stream.
CONTEXT_SEED_NAME: str = "drift_sessions_context"
_CELL_EXPERIMENT: str = "drift_forecast_sessions"
#: Cache sub-directory (``<cells_root>/<dataset>/<experiment>/``).
_CELL_DATASET: str = "synthetic"
GZ_TABLES: frozenset[str] = frozenset({"obs", "grid"})
_KEYS: dict[str, set[str]] = {
    "": {"experiment", "implants", "muscles", "output_root", "cells_root", "tag", "seed", "device", "model_devices",
         "accept_devices", "histories", "horizon", "run_models", "models", "scores", "synthetic_sessions"},
    "scores": {"crps_levels", "log_score_bins", "log_score_floor", "pit_coverage", "expected_quantiles"},
}
_ROW_KEYS: set[str] = {"model", "context_rule", "params"}
#: Score settings the stored arrays depend on (as v1's ``_CELL_SCORE_KEYS``).
_CELL_SCORE_KEYS: tuple[str, ...] = ("crps_levels", "log_score_bins", "log_score_floor")
#: Relative tolerance of the check that a channel's ``mu`` column is its truth at the delivered trials.
_TRUTH_RTOL: float = 1e-9
#: Condition types with local events (a target event per patient, contract §1.2); every other type has none.
LOCAL_TYPES: tuple[str, ...] = ("swap", "local_migration")


# ------------------------------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class SessionsConfig:
    """Resolved multi-session config (every value from the YAML or ``--set``)."""

    raw: dict[str, Any]

    @property
    def run_dir(self) -> str:
        return os.path.join(str(self.raw["output_root"]), str(self.raw["tag"]))

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def horizon(self) -> int:
        """Target stimulations per cell."""
        return int(self.raw["horizon"])

    @property
    def block(self) -> dict[str, Any]:
        """The ``synthetic_sessions`` block (validated by the generator)."""
        return self.raw["synthetic_sessions"]

    @property
    def rows(self) -> list[str]:
        """Model rows computed this run (``run_models``, or every configured row when it is null)."""
        run_models = self.raw["run_models"]
        return list(self.raw["models"]) if run_models is None else list(run_models)

    def row(self, name: str) -> dict[str, Any]:
        """The row ``{model, context_rule, params}``."""
        return self.raw["models"][name]

    def device_of(self, model: str) -> str:
        """Device a drift model key runs on: ``model_devices[model]``, else ``device``."""
        return str((self.raw["model_devices"] or {}).get(model, self.raw["device"]))

    def levels(self) -> tuple[float, float]:
        """Levels of the central ``scores.pit_coverage`` interval (the stored quantiles of bar rows)."""
        c = float(self.raw["scores"]["pit_coverage"])
        return (1.0 - c) / 2.0, (1.0 + c) / 2.0


def _int_list(value: Any, name: str, path: str, lo: int) -> list[int]:
    """A non-empty list of distinct integers ``>= lo``, else ValueError."""
    if (not isinstance(value, list) or not value or len(set(value)) != len(value)
            or any(not isinstance(v, int) or isinstance(v, bool) or v < lo for v in value)):
        raise ValueError(f"{path}: {name} must be a non-empty list of distinct integers >= {lo}, got {value!r}.")
    return [int(v) for v in value]


def load_sessions_config(path: str, overrides: Sequence[str] | None = None) -> SessionsConfig:
    """Load, override and validate a multi-session forecast config.

    The ``synthetic_sessions`` block is validated by the generator at run time, and the model params by
    ``build_drift_model``; this loader imports neither.

    Args:
        path: YAML path.
        overrides: Dotted ``key=value`` overrides (never invent keys).

    Returns:
        The resolved config.

    Raises:
        ValueError: On a missing / unknown key, a wrong ``experiment``, a malformed model row, a context rule without a
            ``params.max_context`` cap, a history outside the series, or a top-level ``horizon`` that is not the
            block's ``horizon``.
    """
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if overrides:
        raw = apply_overrides(raw, list(overrides))
    for scope, allowed in _KEYS.items():
        node = raw if not scope else raw.get(scope)
        if not isinstance(node, dict):
            raise ValueError(f"{path}: {scope or 'the config'!r} must be a mapping.")
        unknown, missing = set(node) - allowed, allowed - set(node)
        if unknown or missing:
            raise ValueError(f"{path}: unknown key(s) {sorted(unknown)} / missing key(s) {sorted(missing)} under "
                             f"{scope or 'top level'!r}.")
    if raw["experiment"] != _CELL_EXPERIMENT:
        raise ValueError(f"{path}: experiment must be {_CELL_EXPERIMENT!r}, got {raw['experiment']!r}.")
    if not raw["implants"]:
        raise ValueError(f"{path}: implants is empty.")
    block = raw["synthetic_sessions"]
    if not isinstance(block, dict) or not {"n_sessions", "session_length", "horizon"} <= set(block):
        raise ValueError(f"{path}: synthetic_sessions must be a mapping with n_sessions, session_length and horizon.")
    n_sessions = int(block["n_sessions"])
    histories = _int_list(raw["histories"], "histories", path, 0)
    if not isinstance(raw["horizon"], int) or isinstance(raw["horizon"], bool) or raw["horizon"] < 1:
        raise ValueError(f"{path}: horizon must be an integer >= 1.")
    if raw["horizon"] != block["horizon"]:
        raise ValueError(f"{path}: horizon {raw['horizon']} differs from synthetic_sessions.horizon "
                         f"{block['horizon']!r} (the generator places the control onsets inside the block's horizon).")
    if max(histories) > n_sessions - 1:
        raise ValueError(f"{path}: history {max(histories)} needs more than the {n_sessions - 1} past sessions.")
    stray = set(raw["model_devices"] or {}) - set(DRIFT_MODEL_KEYS)
    if stray:
        raise ValueError(f"{path}: model_devices names unknown model(s) {sorted(stray)}.")
    models = raw["models"]
    if not isinstance(models, dict) or not models:
        raise ValueError(f"{path}: models must be a non-empty mapping row -> {{model, context_rule, params}}.")
    for name, row in models.items():
        if not isinstance(row, dict) or set(row) != _ROW_KEYS:
            raise ValueError(f"{path}: models.{name} needs exactly the keys {sorted(_ROW_KEYS)}, got {row!r}.")
        if row["model"] not in DRIFT_MODEL_KEYS:
            raise ValueError(f"{path}: models.{name}: unknown model {row['model']!r}; known: {list(DRIFT_MODEL_KEYS)}.")
        if not isinstance(row["params"], dict):
            raise ValueError(f"{path}: models.{name}.params must be a mapping.")
        rule = row["context_rule"]
        if rule is not None and rule not in CONTEXT_RULES:
            raise ValueError(f"{path}: models.{name}.context_rule must be null or one of {list(CONTEXT_RULES)}.")
        cap = row["params"].get("max_context")
        if rule is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 1):
            raise ValueError(f"{path}: models.{name}: a context rule needs an integer params.max_context >= 1 (the cap).")
    if raw["run_models"] is not None and not set(raw["run_models"]) <= set(models):
        raise ValueError(f"{path}: run_models {raw['run_models']} not a subset of models {list(models)}.")
    if not 0.0 < float(raw["scores"]["pit_coverage"]) < 1.0:
        raise ValueError(f"{path}: scores.pit_coverage must lie in (0, 1).")
    q = raw["scores"]["expected_quantiles"]
    if not isinstance(q, int) or isinstance(q, bool) or q < 1:
        raise ValueError(f"{path}: scores.expected_quantiles must be an integer >= 1.")
    return SessionsConfig(copy.deepcopy(raw))


# --------------------------------------------------------------------------------------------------------------- data
def sessions_module() -> Any:
    """The generator module ``data/synthetic_drift_sessions.py`` (imported lazily).

    Returns:
        The module; it provides ``COHORT``, ``validate_sessions_block``, ``condition_of``, ``condition_block``,
        ``session_time``, ``patient_origins`` and ``build_series`` (contract §3).
    """
    from ..data import synthetic_drift_sessions  # noqa: PLC0415 - lazy

    return synthetic_drift_sessions


def cell_cohort(block: Mapping[str, Any], implant: str | None = None) -> str:
    """Cohort stamp of one implant's cells (its condition's block digest), or of the run (``implant=None``).

    Args:
        block: The ``synthetic_sessions`` block.
        implant: ``msynth_<condition>_<protocol>``, or None for the whole-block run stamp.

    Returns:
        ``f"{COHORT}:{digest}"``.
    """
    gen = sessions_module()
    if implant is None:
        return f"{gen.COHORT}:{cell_key(block)}"
    return f"{gen.COHORT}:{cell_key(gen.condition_block(block, gen.condition_of(implant, block)))}"


@dataclass(frozen=True)
class SessionChannel:
    """One channel (implant x draw) of a synthetic session series, ready to forecast.

    Attributes:
        implant: Implant id ``msynth_<condition>_<protocol>``.
        condition: Drift condition of the implant.
        muscle: Draw name.
        trials: The channel's trials sorted by (session, j), index reset (columns ``session``, ``j``, ``t``,
            ``electrode``, ``y``, ``mu``, ...); ``t = session * J + j`` (stimulations).
        X: MinMax-scaled electrode positions of every trial, shape [N, 2].
        grid_X: MinMax-scaled positions of every electrode, shape [E, 2].
        truth: E[y | x, t] of every electrode at every stimulation, shape [S, J, E].
        drifted: Whether each electrode's signal differs from the base map anywhere in each session, shape [S, E].
        target_changed: Whether each electrode's signal at the horizon's last stimulation differs from the map at the
            target onset (global: all True; null: all False), shape [E].
        noise: Observation model.
        target_session: The session ``s`` forecast.
        origin: The patient's origin ``j0`` in session ``s``.
        control: Whether the target onset lies inside the horizon (local conditions; False elsewhere).
        onset: The target event's onset in stimulations (NaN without a target event: null and global conditions).
        duration: The target event's duration in stimulations (NaN without a target event).
    """

    implant: str
    condition: str
    muscle: str
    trials: pd.DataFrame
    X: np.ndarray
    grid_X: np.ndarray
    truth: np.ndarray
    drifted: np.ndarray
    target_changed: np.ndarray
    noise: "NoiseModel"
    target_session: int
    origin: int
    control: bool
    onset: float
    duration: float

    @property
    def n_sessions(self) -> int:
        return int(self.truth.shape[0])

    @property
    def session_length(self) -> int:
        return int(self.truth.shape[1])

    @property
    def has_target_event(self) -> bool:
        """Whether the channel carries a target event (the local conditions)."""
        return bool(np.isfinite(self.onset))


def _target_event(series: Any, muscle: str, session: int, local: bool) -> tuple[float, float]:
    """``(onset, duration)`` of a channel's target event in target session ``session``, NaN for a condition without one.

    Raises:
        ValueError: If a local channel does not have exactly one target event for the session, or a non-local one has
            any.
    """
    events = series.events
    if events is None or len(events) == 0:
        rows = pd.DataFrame(columns=["onset", "duration"])
    else:
        rows = events[(events["muscle"] == muscle) & events["is_target"].astype(bool)
                      & (events["target_session"] == session).fillna(False).astype(bool)]
    if len(rows) != (1 if local else 0):
        raise ValueError(f"{series.implant}/{muscle}: {len(rows)} target event(s) for session {session}; a "
                         f"{'local' if local else 'non-local'} condition has {1 if local else 0}")
    if not local:
        return float("nan"), float("nan")
    onset, duration = float(rows["onset"].iloc[0]), float(rows["duration"].iloc[0])
    if not (np.isfinite(onset) and np.isfinite(duration) and onset >= 0.0 and duration > 0.0):
        raise ValueError(f"{series.implant}/{muscle}: target event onset {onset} / duration {duration} invalid")
    return onset, duration


def build_session_channels(
    series: Any, condition: str, muscles: Sequence[str] | None, *, local: bool, horizon: int
) -> list[SessionChannel]:
    """Split one ``SyntheticSessionSeries`` into its channels.

    Args:
        series: The series (fields ``implant``, ``emg_names``, ``ch2xy``, ``trials``, ``truth``, ``noise``,
            ``drifted``, ``target_changed``, ``origins``, ``controls``, ``events``; contract §3).
        condition: Its drift condition.
        muscles: Draws to keep; None keeps every draw.
        local: Whether the condition has local events (one target event per patient).
        horizon: Target stimulations per cell.

    Returns:
        One :class:`SessionChannel` per kept draw and target session, in file order then session order.

    Raises:
        ValueError: On an unknown draw, a truth / drifted / target_changed array of the wrong shape, a channel that does
            not deliver every stimulation of every session exactly once, a ``t`` column that is not ``session * J + j``,
            a ``mu`` column that is not ``truth[session, j, electrode]``, an origin whose horizon leaves the session, a
            target event missing (local) or present (otherwise), a control flag on a non-local condition, or a target
            onset on the wrong side of ``tau(s, j0)`` for the control flag.
    """
    wanted = list(series.emg_names) if muscles is None else list(muscles)
    unknown = [m for m in wanted if m not in series.emg_names]
    if unknown:
        raise ValueError(f"{series.implant}: draw(s) {unknown} not in {list(series.emg_names)}")
    grid_X = scale_xy(series.ch2xy, series.ch2xy)                                 # [E, 2]
    n_e = grid_X.shape[0]
    out = []
    for muscle in [m for m in series.emg_names if m in wanted]:
        truth = np.asarray(series.truth[muscle], dtype=float)                     # [S, J, E]
        drifted = np.asarray(series.drifted[muscle], dtype=bool)                  # [S, E]
        if truth.ndim != 3 or truth.shape[2] != n_e or drifted.shape != (truth.shape[0], n_e):
            raise ValueError(f"{series.implant}/{muscle}: truth {truth.shape} / drifted {drifted.shape} do not match "
                             f"[S, J, {n_e}] / [S, {n_e}]")
        df = (series.trials[series.trials["muscle"] == muscle].sort_values(["session", "j"]).reset_index(drop=True))
        s, j, e = (df[c].to_numpy(int) for c in ("session", "j", "electrode"))  # [N] each
        n_s, n_j = truth.shape[:2]
        if len(df) != n_s * n_j or not (np.array_equal(s, np.repeat(np.arange(n_s), n_j))
                                         and np.array_equal(j, np.tile(np.arange(n_j), n_s))):
            raise ValueError(f"{series.implant}/{muscle}: the trials do not deliver each of the {n_j} stimulations of "
                             f"each of the {n_s} sessions exactly once")
        if not np.array_equal(df["t"].to_numpy(float), (s * n_j + j).astype(float)):
            raise ValueError(f"{series.implant}/{muscle}: column t is not tau = session * {n_j} + j (stimulations)")
        if not np.isfinite(truth).all() or not np.allclose(df["mu"].to_numpy(float), truth[s, j, e],
                                                            rtol=_TRUTH_RTOL, atol=0.0):
            raise ValueError(f"{series.implant}/{muscle}: non-finite truth, or mu is not truth[session, j, electrode]")
        X = scale_xy(df[["p0", "p1"]].to_numpy(float), series.ch2xy)              # [N, 2]
        origins, controls = series.origins[muscle], series.controls[muscle]
        if set(origins) != set(controls) or set(origins) != set(series.target_changed[muscle]) or not origins:
            raise ValueError(f"{series.implant}/{muscle}: origins / controls / target_changed name different target "
                             f"sessions")
        for session in sorted(origins):
            where = f"{series.implant}/{muscle}/s={session}"
            if not 0 <= int(session) < n_s:
                raise ValueError(f"{where}: target session outside the {n_s} sessions")
            changed = np.asarray(series.target_changed[muscle][session], dtype=bool)   # [E]
            if changed.shape != (n_e,):
                raise ValueError(f"{where}: target_changed {changed.shape} does not match [{n_e}]")
            j0, control = origins[session], controls[session]
            if (not isinstance(j0, (int, np.integer)) or isinstance(j0, bool) or not 0 <= int(j0)
                    or int(j0) + horizon > n_j):
                raise ValueError(f"{where}: origin {j0!r} + horizon {horizon} does not fit a session of {n_j}")
            j0, control = int(j0), bool(control)
            if control and not local:
                raise ValueError(f"{where}: a control in the non-local condition {condition!r}")
            onset, duration = _target_event(series, muscle, int(session), local)
            tau0 = float(int(session) * n_j + j0)                                 # tau(s, j0)
            if local and control != (tau0 <= onset < tau0 + horizon):
                raise ValueError(f"{where}: target onset {onset} vs tau(s, j0) = {tau0} and horizon {horizon} "
                                 f"contradicts control = {control}")
            out.append(SessionChannel(series.implant, condition, muscle, df, X, grid_X, truth, drifted, changed,
                                      series.noise, int(session), j0, control, onset, duration))
    return out


# ---------------------------------------------------------------------------------------------------- context rules
def even_quotas(sizes: np.ndarray, budget: int) -> np.ndarray:
    """Split ``budget`` points as evenly as possible across groups of the given sizes (water-filling).

    Each round shares what is left evenly over the groups that still have room; an indivisible remainder goes one point
    each to the **last** groups (the most recent sessions, when the groups are ordered oldest first); a group smaller
    than its share is filled and passes the rest on.

    Args:
        sizes: Group sizes, shape [G], oldest first.
        budget: Points to place; at most ``sizes.sum()`` are placed.

    Returns:
        Points per group, shape [G], each ``<=`` its size, summing to ``min(budget, sizes.sum())``.
    """
    sizes = np.asarray(sizes, dtype=int)                                          # [G]
    quotas = np.zeros_like(sizes)                                                 # [G]
    remaining = min(int(budget), int(sizes.sum()))
    while remaining > 0:
        room = np.flatnonzero(quotas < sizes)
        share, extra = divmod(remaining, room.size)
        give = np.full(room.size, share, dtype=int)
        if extra:
            give[room.size - extra:] += 1                                         # the most recent groups
        give = np.minimum(give, sizes[room] - quotas[room])
        quotas[room] += give
        remaining -= int(give.sum())
    return quotas


def select_context(
    session: np.ndarray, t: np.ndarray, target_session: int, rule: str, cap: int, rng: np.random.Generator
) -> np.ndarray:
    """Rows of a context kept under a context rule (contract §4).

    Args:
        session: Session of each context row, shape [Nc].
        t: Time of each context row (``tau``, stimulations), shape [Nc].
        target_session: The target session (its rows are the in-session context).
        rule: ``'latest'`` (the ``cap`` most recent rows by ``t``) or ``'stratified'`` (every target-session row, the
            remainder split evenly across the past sessions by :func:`even_quotas`, uniform within a session).
        cap: Context size kept.
        rng: Generator of the stratified draw (unused by ``latest``).

    Returns:
        Sorted indices into the context, shape [min(Nc, cap)].

    Raises:
        ValueError: On an unknown rule, or a stratified context whose target-session rows alone exceed the cap.
    """
    session, t = np.asarray(session, dtype=int), np.asarray(t, dtype=float)      # [Nc], [Nc]
    if session.size <= cap:
        return np.arange(session.size)
    if rule == "latest":
        return np.sort(np.argsort(t, kind="stable")[-cap:])
    if rule != "stratified":
        raise ValueError(f"unknown context rule {rule!r}; known: {list(CONTEXT_RULES)}")
    own = np.flatnonzero(session == target_session)
    if own.size > cap:
        raise ValueError(f"stratified rule: {own.size} target-session rows exceed the cap {cap}")
    past = np.unique(session[session != target_session])                         # oldest first
    groups = [np.flatnonzero(session == s) for s in past]
    quotas = even_quotas(np.array([g.size for g in groups], dtype=int), cap - own.size)
    kept = [own] + [rng.choice(g, q, replace=False) for g, q in zip(groups, quotas) if q > 0]
    return np.sort(np.concatenate(kept))


# -------------------------------------------------------------------------------------------------------------- cells
@dataclass(frozen=True)
class SessionCellSpec:
    """One cell: a channel (which fixes the origin ``j0``), a history and a model row, with its cache identity.

    Attributes:
        origin: The channel's origin ``j0`` (``channel.origin``).
        row: Model row name (config key).
        model: Drift model key of the row.
        context_rule: The row's declared rule (None for a row without one).
        rule_binds: Whether the rule changes the context (full context > cap); False for a row without a rule.
        n_context_full: Size of the full context.
    """

    channel: SessionChannel
    history: int
    origin: int
    row: str
    model: str
    context_rule: str | None
    rule_binds: bool
    n_context_full: int
    identity: dict[str, Any]

    @property
    def label(self) -> str:
        return (f"{self.channel.implant}/{self.channel.muscle}/s={self.channel.target_session}/h={self.history}/"
                f"j0={self.origin}/{self.row}")


def _masks(ch: SessionChannel, history: int, origin: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean context and target masks over ``ch.trials``, each shape [N] (contract §4)."""
    target = ch.target_session
    s, j = ch.trials["session"].to_numpy(int), ch.trials["j"].to_numpy(int)      # [N] each
    ctx = ((s >= target - history) & (s <= target - 1)) | ((s == target) & (j < origin))
    tgt = (s == target) & (j >= origin) & (j < origin + horizon)
    return ctx, tgt


def _cohort_of(cohorts: dict[str, str], cfg: SessionsConfig, implant: str) -> str:
    """The implant's cohort stamp, computed once per implant (``cohorts`` is the memo)."""
    if implant not in cohorts:
        cohorts[implant] = cell_cohort(cfg.block, implant)
    return cohorts[implant]


def enumerate_session_cells(
    cfg: SessionsConfig, channels: Sequence[SessionChannel], versions: Mapping[str, str],
    data_cohorts: Mapping[str, str] | None = None,
) -> list[SessionCellSpec]:
    """Every cell of the run, in (channel, history, row) order, with its cache identity.

    The origin of a cell is its channel's ``j0``; a history larger than the channel's target session is skipped. The identity is built from the row's **model** (key, version, params),
    never from the row name, and carries the context rule only when it binds, so two rule rows of one model share a cell
    whenever the context fits the cap.

    Args:
        cfg: Resolved config.
        channels: Channels to forecast.
        versions: Version string per row (``drift_model_version(model, params)``).
        data_cohorts: Cohort stamp per implant for series this config's block does not describe
            (``drift_tracking_speed``); default :func:`cell_cohort` of each implant's condition.

    Returns:
        The cells.

    Raises:
        ValueError: If a history or a channel's origin does not fit its series.
    """
    cohorts: dict[str, str] = dict(data_cohorts or {})
    sc = cfg.raw["scores"]
    out: list[SessionCellSpec] = []
    for ch in channels:
        j0 = ch.origin
        for h in cfg.raw["histories"]:
            if h > ch.target_session:
                continue                                                          # only s past sessions exist
            if j0 + cfg.horizon > ch.session_length:
                raise ValueError(f"{ch.implant}/{ch.muscle}: origin {j0} + horizon {cfg.horizon} does not fit a "
                                 f"session of {ch.session_length}")
            n_full = int(_masks(ch, h, j0, cfg.horizon)[0].sum())
            for name in cfg.rows:
                row = cfg.row(name)
                model, rule, params = row["model"], row["context_rule"], row["params"]
                binds = rule is not None and n_full > int(params["max_context"])
                identity: dict[str, Any] = {
                    "cache_version": SESSIONS_CACHE_VERSION,
                    "experiment": _CELL_EXPERIMENT,
                    "data_cohort": _cohort_of(cohorts, cfg, ch.implant),
                    "implant": ch.implant,
                    "muscle": ch.muscle,
                    "target_session": int(ch.target_session),
                    "history": int(h),
                    "origin": int(j0),
                    "horizon": cfg.horizon,
                    "model": model,
                    "model_version": versions[name],
                    "params": copy.deepcopy(params),
                    "scores": {k: sc[k] for k in _CELL_SCORE_KEYS},
                    "truth_scores": {"expected_quantiles": int(sc["expected_quantiles"])},
                    "seed": cfg.seed,
                    "device": cfg.device_of(model),
                }
                if DRIFT_PREDICTIVE_KIND[model] == "bars":
                    identity["stored_quantiles"] = list(cfg.levels())
                if binds:                                              # a non-binding rule leaves the identity rule-free
                    identity["context_rule"] = {"rule": rule, "cap": int(params["max_context"]),
                                                "version": CONTEXT_RULE_VERSION}
                out.append(SessionCellSpec(ch, int(h), int(j0), name, model, rule, binds, n_full, identity))
    return out


def compute_session_cell(
    spec: SessionCellSpec, cfg: SessionsConfig, build_model: ModelFactory
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select the context, fit one model on it and score its forecast of the target stretch.

    Args:
        spec: The cell.
        cfg: Resolved config.
        build_model: ``build_drift_model``-compatible factory.

    Returns:
        ``(payload, arrays)``: JSON scalars and fit diagnostics, and the per-target and per-electrode arrays.

    Raises:
        RuntimeError: If the context reaches past ``tau(s, j0)``, the targets are not the ``horizon`` stimulations
            from ``j0``, or a forecast / score is non-finite.
    """
    ch, h, j0 = spec.channel, spec.history, spec.origin
    df, target = ch.trials, ch.target_session
    ctx, tgt = _masks(ch, h, j0, cfg.horizon)
    t_all = df["t"].to_numpy(float)                                               # [N] tau, stimulations
    s_all, j_all = df["session"].to_numpy(int), df["j"].to_numpy(int)             # [N]
    origin_row = np.flatnonzero((s_all == target) & (j_all == j0))
    if origin_row.size != 1:
        raise RuntimeError(f"{spec.label}: {origin_row.size} trials at (session {target}, j {j0}), expected one")
    t_origin = float(t_all[origin_row[0]])                                        # tau(s, j0): the grid's time
    ctx_rows = np.flatnonzero(ctx)                                                # [Nc_full]
    if (ctx_rows.size != spec.n_context_full or (ctx_rows.size and t_all[ctx_rows].max() >= t_origin)
            or not np.array_equal(j_all[tgt], np.arange(j0, j0 + cfg.horizon))):
        raise RuntimeError(f"{spec.label}: the context reaches tau(s, j0) or the targets are not "
                           f"j0 .. j0 + horizon - 1")
    rule_seed = None
    if spec.rule_binds:
        cap = int(cfg.row(spec.row)["params"]["max_context"])
        rng = rng_for(CONTEXT_SEED_NAME, spec.context_rule, ch.implant, ch.muscle, h, j0, base_seed=cfg.seed)
        keep = select_context(s_all[ctx_rows], t_all[ctx_rows], target, str(spec.context_rule), cap, rng)
        fit_rows = ctx_rows[keep]                                                 # [cap]
        rule_seed = ("rule", spec.context_rule)
    else:
        fit_rows = ctx_rows
    extra = () if rule_seed is None else rule_seed                                # a rule-free cell has a rule-free seed
    cell_seed = seed_for(_CELL_EXPERIMENT, ch.implant, ch.muscle, spec.model, h, j0, *extra, base_seed=cfg.seed)
    y_all = df["y"].to_numpy(float)                                               # [N]
    model, core, timing = fit_and_score(
        spec.label, spec.model, build_model, device=cfg.device_of(spec.model), seed=cell_seed,
        params=cfg.row(spec.row)["params"], scores=cfg.raw["scores"], levels=cfg.levels(),
        context=(ch.X[fit_rows], t_all[fit_rows], y_all[fit_rows]),
        targets=(ch.X[tgt], t_all[tgt], y_all[tgt]), grid_X=ch.grid_X, t_grid=t_origin,
        noise=ch.noise, mu_tgt=df.loc[tgt, "mu"].to_numpy(float), y_bins=y_all[ctx_rows],
    )
    electrode = df.loc[tgt, "electrode"].to_numpy(int)                            # [Nt]
    payload = {
        "implant": ch.implant, "muscle": ch.muscle, "model": spec.model, "model_version": model.version,
        "history": h, "origin": j0, "n_context": int(fit_rows.size), "n_context_full": int(ctx_rows.size),
        "context_rule": spec.context_rule if spec.rule_binds else None, "n_targets": int(tgt.sum()),
        "t_origin": t_origin, "crps_sum": float(core["crps"].sum()),
        "n_floor_binds": int(core["log_floored"].sum()), "n_outer": int(core["outer"].sum()),
        "fit_diagnostics": _jsonable(model.fit_diagnostics()), **timing,
    }
    arrays = {
        "j": j_all[tgt], "t": t_all[tgt], "steps_ahead": j_all[tgt] - j0 + 1, "electrode": electrode,
        "mu": df.loc[tgt, "mu"].to_numpy(float), "drifted": ch.drifted[target, electrode],
        "target_changed": ch.target_changed[electrode], **core,
    }
    return payload, arrays


# ------------------------------------------------------------------------------------------------------------- tables
def assemble_session_tables(
    cells: Sequence[tuple[SessionCellSpec, dict[str, Any], dict[str, Any]]], cfg: SessionsConfig
) -> dict[str, pd.DataFrame]:
    """The tidy tables of a run: ``obs`` (one row per target), ``origins`` (one row per cell), ``grid`` (per electrode).

    Row, declared rule and ``rule_binds`` come from the spec (two rule rows may share one payload); the origin ``j0``,
    the control flag and the target event come from the channel; everything measured comes from the payload / arrays.
    The origins table carries, per cell, ``j0``, ``control`` and, for a channel with a target event (local conditions),
    its ``onset`` and ``duration`` (stimulations), ``progress_at_j0 = c(tau(s, j0))`` (the generator's ``ramp_progress``) and
    ``complete_at_j0``; these four are empty for the null and global conditions.

    Args:
        cells: ``(spec, payload, arrays)`` of every cell.
        cfg: Resolved config.

    Returns:
        ``{'obs', 'origins', 'grid'}``.
    """
    z_band = tuple(float(stats.norm.ppf(u)) for u in cfg.levels())              # Gaussian rows: mean + z * sd
    obs_parts, origin_rows, grid_parts = [], [], []
    for spec, payload, arr in cells:
        ch = spec.channel
        key = {"condition": ch.condition, "implant": ch.implant, "muscle": ch.muscle,
               "target_session": ch.target_session, "history": spec.history,
               "j0": spec.origin, "row": spec.row, "model": spec.model, "context_rule": spec.context_rule,
               "rule_binds": spec.rule_binds}
        if ch.has_target_event:
            progress = float(sessions_module().ramp_progress(float(payload["t_origin"]), ch.onset, ch.duration))
            event = {"onset": ch.onset, "duration": ch.duration, "progress_at_j0": progress,
                     "complete_at_j0": bool(float(payload["t_origin"]) >= ch.onset + ch.duration)}
        else:
            event = {"onset": None, "duration": None, "progress_at_j0": None, "complete_at_j0": None}
        q_lo, q_hi = _band_quantiles(spec, arr, *z_band)
        mean = np.asarray(arr["mean"], dtype=float)                               # [Nt]
        obs_parts.append(pd.DataFrame({
            **key, "model_version": payload["model_version"], "n_context": payload["n_context"],
            "j": arr["j"], "t": arr["t"], "steps_ahead": arr["steps_ahead"], "electrode": arr["electrode"],
            "drifted": arr["drifted"], "target_changed": arr["target_changed"], "y": arr["y"], "mu": arr["mu"],
            "mean": mean, "mean_err": mean - arr["mu"],
            "sd": arr["sd"], "crps": arr["crps"], "log_score": arr["log_score"], "log_floored": arr["log_floored"],
            "pit": arr["pit"], "outer": arr["outer"], "q_lo": q_lo, "q_hi": q_hi, "exp_crps": arr["exp_crps"],
            "exp_log_score": arr["exp_log_score"],
        }))
        true_map = ch.truth[ch.target_session, spec.origin]                       # [E] E[y | electrode, tau(s, j0)]
        grid_mean = np.asarray(arr["grid_mean"], dtype=float)                     # [E]
        pick, pick_true, regret, _ = electrode_choice(grid_mean, true_map)
        origin_rows.append({
            **key, "control": ch.control, **event, "model_version": payload["model_version"],
            "n_context": payload["n_context"],
            "n_context_full": payload["n_context_full"], "n_targets": payload["n_targets"],
            "t_origin": payload["t_origin"], "crps_sum": payload["crps_sum"],
            "mean_crps": payload["crps_sum"] / payload["n_targets"],
            "mean_exp_crps": float(np.mean(arr["exp_crps"])), "mean_log_score": float(np.mean(arr["log_score"])),
            "n_floor_binds": payload["n_floor_binds"], "pick": pick, "pick_true": pick_true,
            "best_true": int(np.argmax(true_map)), "regret_true": regret,
            "pick_drifted": bool(ch.drifted[ch.target_session, pick]),
            "fit_s": payload["fit_s"], "predict_s": payload["predict_s"], "wall_s": payload["wall_s"],
            "device": payload.get("device", spec.identity["device"]),
        })
        grid_parts.append(pd.DataFrame({**key, "electrode": np.arange(grid_mean.size), "grid_mean": grid_mean,
                                        "truth": true_map, "drifted": ch.drifted[ch.target_session],
                                        "target_changed": ch.target_changed}))
    return {"obs": pd.concat(obs_parts, ignore_index=True), "origins": pd.DataFrame(origin_rows),
            "grid": pd.concat(grid_parts, ignore_index=True)}


# ---------------------------------------------------------------------------------------------------------------- run
def load_series(cfg: SessionsConfig) -> dict[str, Any]:
    """Build the series of the run's implants (only their conditions are generated).

    Only the conditions of ``cfg.raw['implants']`` are handed to ``build_series``, so a lane restricted to some implants
    (``--set implants=[...]``) never generates the other conditions.

    Args:
        cfg: Resolved config.

    Returns:
        ``SyntheticSessionSeries`` per implant.

    Raises:
        ValueError: If the generator does not build a requested implant.
    """
    gen = sessions_module()
    gen.validate_sessions_block(cfg.block)
    conditions = list(dict.fromkeys(gen.condition_of(i, cfg.block) for i in cfg.raw["implants"]))
    built = {s.implant: s for s in gen.build_series(cfg.block, cfg.seed, conditions=conditions).values()}
    missing = [i for i in cfg.raw["implants"] if i not in built]
    if missing:
        raise ValueError(f"implant(s) {missing} are not built by the synthetic_sessions block; it builds {sorted(built)}")
    return {i: built[i] for i in cfg.raw["implants"]}


def _cached_elsewhere(cfg: SessionsConfig, spec: SessionCellSpec) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The cell computed on another device of ``accept_devices``, if cached (as ``DriftForecastConfig.cached_elsewhere``)."""
    for device in cfg.raw["accept_devices"] or []:
        if device == spec.identity["device"]:
            continue
        identity = {**spec.identity, "device": device}
        cell = load_cell(str(cfg.raw["cells_root"]), _CELL_DATASET, _CELL_EXPERIMENT, cell_key(identity), identity)
        if cell is not None:
            return {**cell[0], "device": device}, cell[1]
    return None


def load_channels(cfg: SessionsConfig, series: Mapping[str, Any] | None = None) -> list[SessionChannel]:
    """Every channel of a run, in the order of its implants.

    Args:
        cfg: Resolved config.
        series: Pre-built series per implant; default built by the generator.

    Returns:
        The channels.
    """
    series = dict(series) if series is not None else load_series(cfg)
    gen = sessions_module()
    channels = []
    for implant in cfg.raw["implants"]:
        condition = gen.condition_of(implant, cfg.block)
        local = cfg.block["conditions"][condition]["type"] in LOCAL_TYPES
        channels += build_session_channels(series[implant], condition, cfg.raw["muscles"], local=local,
                                           horizon=cfg.horizon)
    return channels


def run(
    cfg: SessionsConfig,
    *,
    dry_run: bool = False,
    series: Mapping[str, Any] | None = None,
    build_model: ModelFactory | None = None,
    model_version: VersionFn | None = None,
    cells_only: bool = False,
    claim_ttl_s: float | None = None,
) -> str | None:
    """Run (or resume) the multi-session forecasts and write the tables.

    Args:
        cfg: Resolved config.
        dry_run: Print the cells per row, how many are cached and how many identities are shared; fit nothing.
        series: Pre-built series per implant (tests); default built by the generator.
        build_model: Forecaster factory (tests); default ``models.drift.build_drift_model``.
        model_version: Version function (tests); default ``models.drift.drift_model_version``.
        cells_only: Compute the cells only: no tables, no ``config.yaml`` (a lane of a shared run).
        claim_ttl_s: Work-pool lane: claim lifetime in seconds; requires ``cells_only``.

    Returns:
        The run directory, or None for a dry run.

    Raises:
        RuntimeError: If any cell failed (after the completed ones were cached).
        ValueError: If ``claim_ttl_s`` is given without ``cells_only``.
    """
    if claim_ttl_s is not None and not cells_only:
        raise ValueError("claim_ttl_s (work-pool lanes) requires cells_only: a lane's tables would miss claimed cells")
    if build_model is None or model_version is None:
        default_build, default_version = _default_model_hooks()
        build_model, model_version = build_model or default_build, model_version or default_version
    channels = load_channels(cfg, series)
    versions = {name: model_version(cfg.row(name)["model"], cfg.row(name)["params"]) for name in cfg.rows}
    specs = enumerate_session_cells(cfg, channels, versions)
    root = str(cfg.raw["cells_root"])

    if dry_run:
        for name in cfg.rows:
            rs = [s for s in specs if s.row == name]
            cached = sum(_cached_elsewhere(cfg, s) is not None or load_cell(
                root, _CELL_DATASET, _CELL_EXPERIMENT, cell_key(s.identity), s.identity) is not None for s in rs)
            shared = sum(s.context_rule is not None and not s.rule_binds for s in rs)
            print(f"{name}: {len(rs)} cells, {cached} cached, {shared} rule-free (shared with the other rule row)")
        print(f"channels: {len(channels)}, cells: {len(specs)}, unique cells: "
              f"{len({cell_key(s.identity) for s in specs})}")
        return None

    set_seed(cfg.seed)
    store = CellStore(root=root, claim_ttl_s=claim_ttl_s)
    done: list[tuple[SessionCellSpec, dict[str, Any], dict[str, Any]]] = []
    for spec in specs:
        res = _cached_elsewhere(cfg, spec) or store.run(_CELL_DATASET, _CELL_EXPERIMENT, spec.identity, spec.label,
                                                        lambda s=spec: compute_session_cell(s, cfg, build_model))
        if res is not None and not cells_only:
            done.append((spec, res[0], res[1]))
    print(f"cells: {store.computed} computed, {store.hits} cached, {store.claimed_elsewhere} claimed by another lane, "
          f"{len(store.failures)} failed", flush=True)
    store.raise_if_failed()
    if cells_only:
        return cfg.run_dir

    tables = assemble_session_tables(done, cfg)
    tdir = os.path.join(cfg.run_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(os.path.join(tdir, f"{name}.csv.gz" if name in GZ_TABLES else f"{name}.csv"), index=False)
    resolved = copy.deepcopy(cfg.raw)
    resolved["resolved"] = {"data_cohort": cell_cohort(cfg.block), "model_versions": versions,
                            "cache_version": SESSIONS_CACHE_VERSION, "context_rule_version": CONTEXT_RULE_VERSION}
    with open(os.path.join(cfg.run_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(json.loads(json.dumps(resolved, default=str)), handle, sort_keys=False, allow_unicode=True)
    return cfg.run_dir


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m pfns4neurostim drift_forecast_sessions``).

    Args:
        argv: Arguments.

    Returns:
        Exit code.
    """
    p = argparse.ArgumentParser(prog="pfns4neurostim drift_forecast_sessions", description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True, help="experiment YAML")
    p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides")
    p.add_argument("--dry-run", action="store_true", help="print the cell counts and the cached share; fit nothing")
    p.add_argument("--cells-only", action="store_true", help="compute the cells only; write no tables (a lane)")
    p.add_argument("--claim-ttl", type=float, default=None,
                   help="with --cells-only: work-pool lane, claim lifetime in seconds (longer than the slowest cell)")
    p.add_argument("--replot", action="store_true", help="draw the figures of the finished run from its tables")
    args = p.parse_args(list(argv) if argv is not None else None)
    if args.claim_ttl is not None and not args.cells_only:
        p.error("--claim-ttl requires --cells-only")
    cfg = load_sessions_config(args.config, args.set)
    if args.replot:
        from .drift_sessions_figures import session_figures  # noqa: PLC0415 - lazy: matplotlib

        print("\n".join(session_figures(cfg)))
        return 0
    out = run(cfg, dry_run=args.dry_run, cells_only=args.cells_only, claim_ttl_s=args.claim_ttl)
    if out is not None:
        print(out)
    return 0
