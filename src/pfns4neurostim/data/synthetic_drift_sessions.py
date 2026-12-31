"""Synthetic drift v2, phase 1 (Hyp E, Step 18 Stage 1): multi-session series of G5 maps with local and global drift.

Implements ``docs/synthetic_drift_v2_contract.md`` sections 1-3 (agreed 2026-12-18; it replaces the 2026-12-17 design with
an hours clock and fast / slow local conditions). A **patient** is one G5 base map of v1
(:func:`~pfns4neurostim.data.synthetic_drift.draw_g5`, seeded ``("drift_synthetic_map", d)``, so base maps equal v1's
draws). A **series** is ``n_sessions`` sessions of ``session_length = J`` stimulations joined end to end; time is the
cumulative stimulation index ``tau = s * J + j`` (:func:`session_time`). There is no clock: nothing happens between
sessions. Each condition of the ``synthetic_sessions:`` block applies one drift operation (registry
:data:`CONDITION_TYPES`):

- ``null``: the base map throughout.
- ``swap`` (local): a sequence of events; each moves ``k`` territories' log2 gains along a random ``k``-cycle of their
  **current** masses.
- ``local_migration`` (local): a sequence of events; each translates the peaks of ``k`` territories from their current
  centroid toward one of the territory's nearest other seeds, by a log-normal distance; borders stay fixed
  (:func:`~pfns4neurostim.data.synthetic_drift.evaluate_peak_shifts`).
- ``fatigue``, ``trend``, ``baseline`` (global): one log2 gain on every territory (fatigue: every session starts at its
  own N(0, sd^2) level and decays at its own rate; trend linear in ``tau``; baseline one N(0, sd^2) offset per session).

**Target sessions** (``target_sessions``, contract 1.1): the sessions whose origins are forecast. Phase 1 has one, the
last session; phase 2 (snapshots, user 2026-12-20) has several, e.g. ``[4, 8, 12, 16]``. Each target session ``s`` has
its own origin ``j0_s`` (:func:`patient_origins`).

**Local events** follow a finite half-cosine ramp :func:`ramp_progress` from their onset over their full duration ``D ~
LogUniform(duration_range)``, and their effects persist and accumulate. Every target session gets one **target event**,
placed from its origin: ``j0_s`` falls inside its transition, or, for a control (patient, target session) pair, its onset
falls inside the forecast horizon. Events never overlap: a target event starts after the previous target event has
completed and after the previous target's horizon has ended, and past events fill each gap with a sequential renewal
process (onsets at ``event_rate`` per session), starting from ``tau = 0`` before the first target and from that same bound
after each later one, so no past event starts inside a scored horizon. Each event is accepted on an activation floor and
(migration) an array-exit rule, and every target event also on a minimum effect, redrawn up to ``event_tries`` times; a
patient with an event that cannot be accepted is dropped from that condition and replaced by the next draw index (v1
``max_draws`` rule).

**Seeding** per coordinate (:func:`~pfns4neurostim.seeding.rng_for`): base map ``("drift_synthetic_map", d)``, origins
``("sessions_origin", d)`` (one draw per target session in order; independent of the condition: matched origins),
condition ``("sessions_condition", condition, d)``, delivery order ``("sessions_order", protocol, d, s)``, noise
``("sessions_noise", condition, protocol, d, s)``. Within a local condition stream every event's timing is drawn first
(every target event in order, then the renewal process of each gap in order), then each event's territories and
parameters in time order, so a retry never moves an event. With a single target session (phase 1) the draws are those of
the 2026-12-18 generator, so its series are unchanged.
"""
from __future__ import annotations

import json
import logging
import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..seeding import rng_for
from .synthetic_drift import (
    PROTOCOLS,
    G5Draw,
    G5Params,
    InfeasibleDraw,
    NoiseModel,
    best_displacement,
    delivery_order,
    draw_g5,
    electrode_grid,
    evaluate,
    evaluate_peak_shifts,
    evaluate_series,
    peak_territory,
    territory_mass,
)

__all__ = [
    "COHORT",
    "CONDITION_TYPES",
    "ConditionType",
    "ConditionResult",
    "PatientContext",
    "SyntheticSessionSeries",
    "validate_sessions_block",
    "condition_of",
    "condition_block",
    "session_time",
    "patient_origins",
    "is_control",
    "ramp_progress",
    "build_series",
]

#: Cohort stamp of this generator (conditions, time axis, seeding). Bump it whenever one of them changes; the harness
#: hashes it with :func:`condition_block` into every cell identity. The 2026-12-28 fatigue change keeps it: its new spec
#: keys already change the digest of the fatigue cells, and the other five conditions' series are unchanged.
COHORT: str = "synthetic-drift-sessions-2026-12-18"

_LOG = logging.getLogger(__name__)

_BLOCK_KEYS: frozenset[str] = frozenset({
    "n_draws", "max_draws", "n_sessions", "session_length", "n_electrodes_side", "drifted_rtol", "protocols",
    "origin_range", "horizon", "control_share", "control_duration_range", "target_sessions", "generator", "noise",
    "conditions",
})
#: Block keys a cell's data depends on besides its own condition (:func:`condition_block`): the origin and control keys
#: place the target event (and set ``origins`` / ``controls`` of every condition).
_CELL_DATA_KEYS: tuple[str, ...] = ("generator", "noise", "n_sessions", "session_length", "n_electrodes_side",
                                    "drifted_rtol", "origin_range", "horizon", "control_share", "control_duration_range",
                                    "target_sessions")
_LOCAL_KEYS: frozenset[str] = frozenset({
    "share", "min_territories", "event_rate", "duration_range", "origin_u_range", "origin_overshoot",
    "min_effect_electrodes", "activation_floor", "event_tries",
})
_MIGRATION_KEYS: frozenset[str] = frozenset({"jump_log_mean", "jump_log_sd", "direction_neighbours", "exit_share"})
_EVENT_COLUMNS: tuple[str, ...] = ("muscle", "kind", "onset", "duration", "is_target", "target_session", "territories",
                                   "params", "best_moved_electrodes", "max_ratio", "tries")
#: Half an electrode pitch: the array extent is ``[min(xy) - 0.5, max(xy) + 0.5]`` per axis (each electrode owns the
#: unit cell around it), so a peak is off the array once it leaves the cells of the edge electrodes (contract 1.2).
_ARRAY_HALF_PITCH: float = 0.5


# ----------------------------------------------------------------------------------------------------------------
# Validation helpers
# ----------------------------------------------------------------------------------------------------------------
def _exact(node: Any, allowed: frozenset[str], where: str) -> None:
    """Raise unless ``node`` is a mapping with exactly the keys ``allowed``.

    Args:
        node: The candidate mapping.
        allowed: The exact key set.
        where: Dotted location, for the message.

    Raises:
        ValueError: On a non-mapping, an unknown key or a missing key.
    """
    if not isinstance(node, Mapping):
        raise ValueError(f"synthetic_sessions{where} must be a mapping, got {type(node).__name__}.")
    unknown, missing = set(node) - allowed, allowed - set(node)
    if unknown:
        raise ValueError(f"synthetic_sessions{where}: unknown key(s) {sorted(unknown)}.")
    if missing:
        raise ValueError(f"synthetic_sessions{where}: missing key(s) {sorted(missing)}.")


def _number(value: Any, where: str) -> float:
    """A finite real number (bools refused).

    Args:
        value: Candidate.
        where: Dotted location, for the message.

    Returns:
        The value as a float.

    Raises:
        ValueError: On a non-number, a bool, NaN or Inf.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"synthetic_sessions{where} must be a finite number, got {value!r}.")
    return float(value)


def _integer(value: Any, where: str, minimum: int) -> int:
    """An integer ``>= minimum`` (bools and floats refused).

    Args:
        value: Candidate.
        where: Dotted location, for the message.
        minimum: Smallest admissible value.

    Returns:
        The value.

    Raises:
        ValueError: On a non-integer or a value below ``minimum``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"synthetic_sessions{where} must be an integer >= {minimum}, got {value!r}.")
    return int(value)


def _pair(value: Any, where: str, low: float, high: float, *, open_low: bool = False) -> tuple[float, float]:
    """Validate an ordered finite ``[a, b]`` pair with ``low <= a <= b <= high`` (``low < a`` when ``open_low``).

    Args:
        value: Candidate (list or tuple of two numbers).
        where: Dotted location, for the message.
        low: Smallest admissible value.
        high: Largest admissible value (``math.inf`` for none).
        open_low: Whether ``a`` must be strictly above ``low``.

    Returns:
        ``(a, b)`` as floats.

    Raises:
        ValueError: If it is not an ordered pair inside the bounds.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"synthetic_sessions{where} must be a [low, high] pair, got {value!r}.")
    a, b = _number(value[0], where), _number(value[1], where)
    if not (a > low if open_low else a >= low) or not a <= b <= high:
        bound = "<" if open_low else "<="
        raise ValueError(f"synthetic_sessions{where} must satisfy {low} {bound} low <= high <= {high}, got {value!r}.")
    return a, b


def _mean_log_uniform(low: float, high: float) -> float:
    """Mean of ``LogUniform(low, high)``: ``(b - a) / ln(b / a)``, ``a`` when the range is a point.

    Args:
        low: ``a > 0``.
        high: ``b >= a``.

    Returns:
        The mean.
    """
    return low if high == low else (high - low) / math.log(high / low)


@dataclass(frozen=True)
class PatientContext:
    """What a condition needs to know about one patient besides its base map.

    Attributes:
        time: ``tau`` of every stimulation, shape [S, J] (:func:`session_time`).
        sessions: The target sessions, increasing.
        j0s: The origin of each target session (:func:`patient_origins`), aligned with ``sessions``.
        controls: Whether each target event's onset falls inside its horizon (local conditions only), aligned with
            ``sessions``.
        horizon: Forecast horizon (stimulations).
        control_duration_range: ``[a, b]`` of a control target event's duration.
    """

    time: np.ndarray
    sessions: tuple[int, ...]
    j0s: tuple[int, ...]
    controls: tuple[bool, ...]
    horizon: int
    control_duration_range: tuple[float, float]

    def tau0(self, k: int) -> int:
        """``tau`` of the ``k``-th target's origin, ``sessions[k] * J + j0s[k]``.

        Args:
            k: Target index (position in ``sessions``).

        Returns:
            The origin's ``tau``.
        """
        return int(self.time[self.sessions[k], self.j0s[k]])


@dataclass(frozen=True, eq=False)
class ConditionResult:
    """One patient realised under one condition.

    Attributes:
        signal: Noiseless signal, shape [S, J, E].
        events: Event records (dicts with every :data:`_EVENT_COLUMNS` key but ``muscle``).
        target_onsets: Integer ``tau`` of each target event's onset by target session (local conditions), else empty.
    """

    signal: np.ndarray
    events: list[dict[str, Any]]
    target_onsets: dict[int, int]


ConditionFn = Callable[[G5Draw, np.ndarray, Mapping[str, Any], PatientContext, np.random.Generator], ConditionResult]


@dataclass(frozen=True)
class ConditionType:
    """One drift operation of the registry.

    Attributes:
        fn: ``(draw, xy, spec, context, rng) -> ConditionResult``; raises :class:`InfeasibleDraw`.
        scope: ``none`` (null), ``local`` (some territories) or ``global`` (one gain on every territory).
        keys: Exact spec keys besides ``type``.
    """

    fn: ConditionFn
    scope: str
    keys: frozenset[str]


def _validate_local(spec: Mapping[str, Any], where: str, n_stim: int) -> None:
    """Value ranges of a local condition spec (keys already checked).

    Args:
        spec: The condition spec.
        where: Dotted location, for the message.
        n_stim: ``J`` of the block.

    Raises:
        ValueError: On an out-of-range value.
    """
    kind = spec["type"]
    if not 0.0 < _number(spec["share"], f"{where}.share") <= 1.0:
        raise ValueError(f"synthetic_sessions{where}.share must be in (0, 1].")
    _integer(spec["min_territories"], f"{where}.min_territories", 2 if kind == "swap" else 1)
    rate = _number(spec["event_rate"], f"{where}.event_rate")
    if rate <= 0.0:
        raise ValueError(f"synthetic_sessions{where}.event_rate must be > 0.")
    low, high = _pair(spec["duration_range"], f"{where}.duration_range", 0.0, math.inf, open_low=True)
    gap = n_stim / rate - _mean_log_uniform(low, high)
    if gap <= 0.0:
        raise ValueError(f"synthetic_sessions{where}: the mean gap session_length / event_rate - E[D] = {gap:.1f} must be "
                         f"> 0 (events are sequential; lower event_rate or duration_range).")
    _pair(spec["origin_u_range"], f"{where}.origin_u_range", 0.0, math.inf)
    if _number(spec["origin_overshoot"], f"{where}.origin_overshoot") <= 0.0:
        raise ValueError(f"synthetic_sessions{where}.origin_overshoot must be > 0.")
    if _number(spec["min_effect_electrodes"], f"{where}.min_effect_electrodes") < 0.0:
        raise ValueError(f"synthetic_sessions{where}.min_effect_electrodes must be >= 0.")
    if _number(spec["activation_floor"], f"{where}.activation_floor") < 0.0:
        raise ValueError(f"synthetic_sessions{where}.activation_floor must be >= 0.")
    _integer(spec["event_tries"], f"{where}.event_tries", 1)
    if kind == "local_migration":
        _number(spec["jump_log_mean"], f"{where}.jump_log_mean")
        if _number(spec["jump_log_sd"], f"{where}.jump_log_sd") < 0.0:
            raise ValueError(f"synthetic_sessions{where}.jump_log_sd must be >= 0.")
        _integer(spec["direction_neighbours"], f"{where}.direction_neighbours", 1)
        if not 0.0 <= _number(spec["exit_share"], f"{where}.exit_share") <= 1.0:
            raise ValueError(f"synthetic_sessions{where}.exit_share must be in [0, 1].")


def _validate_condition(spec: Mapping[str, Any], name: str, n_stim: int) -> None:
    """Strictly validate one condition spec (exact keys for its type, value ranges).

    Args:
        spec: The condition spec.
        name: Condition name.
        n_stim: ``J`` of the block.

    Raises:
        ValueError: On an unknown type, an unknown or missing key or an out-of-range value.
    """
    where = f".conditions.{name}"
    if not isinstance(spec, Mapping) or spec.get("type") not in CONDITION_TYPES:
        raise ValueError(f"synthetic_sessions{where}: 'type' must be one of {list(CONDITION_TYPES)}, got {spec!r}.")
    kind = CONDITION_TYPES[spec["type"]]
    _exact(spec, kind.keys | {"type"}, where)
    if spec["type"] == "fatigue":
        _number(spec["depth_log2"], f"{where}.depth_log2")
        if _number(spec["sd_log2"], f"{where}.sd_log2") < 0.0:
            raise ValueError(f"synthetic_sessions{where}.sd_log2 must be >= 0.")
        _pair(spec["tau_range"], f"{where}.tau_range", 0.0, math.inf, open_low=True)
    elif spec["type"] == "trend":
        _number(spec["total_log2"], f"{where}.total_log2")
    elif spec["type"] == "baseline":
        if _number(spec["sd_log2"], f"{where}.sd_log2") < 0.0:
            raise ValueError(f"synthetic_sessions{where}.sd_log2 must be >= 0.")
    elif kind.scope == "local":
        _validate_local(spec, where, n_stim)


def validate_sessions_block(block: Mapping[str, Any]) -> None:
    """Strictly validate a ``synthetic_sessions:`` block (contract section 2): unknown or missing keys raise at every level.

    Args:
        block: The block.

    Raises:
        ValueError: On any unknown or missing key, an unknown condition type or protocol, an out-of-range value, an
            origin range whose last origin plus the horizon exceeds the session, or target sessions that are not
            increasing session indices (or more than the control rule can spread).
    """
    _exact(block, _BLOCK_KEYS, "")
    G5Params.from_config(block["generator"])
    NoiseModel.from_config(block["noise"])
    n_draws = _integer(block["n_draws"], ".n_draws", 1)
    if _integer(block["max_draws"], ".max_draws", 1) < n_draws:
        raise ValueError(f"synthetic_sessions: max_draws ({block['max_draws']}) must be >= n_draws ({n_draws}).")
    _integer(block["n_sessions"], ".n_sessions", 1)
    n_stim = _integer(block["session_length"], ".session_length", 2)
    _integer(block["n_electrodes_side"], ".n_electrodes_side", 2)
    if not _number(block["drifted_rtol"], ".drifted_rtol") > 0.0:
        raise ValueError(f"synthetic_sessions.drifted_rtol must be > 0, got {block['drifted_rtol']!r}.")
    protocols = block["protocols"]
    if not isinstance(protocols, (list, tuple)) or not protocols or set(protocols) - set(PROTOCOLS):
        raise ValueError(f"synthetic_sessions.protocols must be a non-empty list from {list(PROTOCOLS)}, "
                         f"got {protocols!r}.")
    horizon = _integer(block["horizon"], ".horizon", 1)
    origin = block["origin_range"]
    if not isinstance(origin, (list, tuple)) or len(origin) != 2:
        raise ValueError(f"synthetic_sessions.origin_range must be a [low, high] pair, got {origin!r}.")
    first, last = _integer(origin[0], ".origin_range", 0), _integer(origin[1], ".origin_range", 0)
    if first > last or last + horizon > n_stim:
        raise ValueError(f"synthetic_sessions.origin_range {list(origin)} must satisfy low <= high and high + horizon "
                         f"({horizon}) <= session_length ({n_stim}).")
    share = _number(block["control_share"], ".control_share")
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"synthetic_sessions.control_share must be in [0, 1], got {share}.")
    _pair(block["control_duration_range"], ".control_duration_range", 0.0, math.inf, open_low=True)
    n_sessions = int(block["n_sessions"])
    targets = block["target_sessions"]
    if (not isinstance(targets, (list, tuple)) or not targets
            or any(isinstance(v, bool) or not isinstance(v, int) for v in targets)
            or list(targets) != sorted(set(targets)) or targets[0] < 0 or targets[-1] > n_sessions - 1):
        raise ValueError(f"synthetic_sessions.target_sessions must be a non-empty, strictly increasing list of session "
                         f"indices in [0, {n_sessions - 1}], got {targets!r}.")
    if share > 0.0 and len(targets) > max(1, int(round(1.0 / share))):
        raise ValueError(f"synthetic_sessions: {len(targets)} target sessions exceed round(1 / control_share) = "
                         f"{int(round(1.0 / share))}, so the control rule cannot give each target its own patients.")
    conditions = block["conditions"]
    if not isinstance(conditions, Mapping) or not conditions:
        raise ValueError("synthetic_sessions.conditions must be a non-empty mapping name -> {type, ...}.")
    for name, spec in conditions.items():
        if not isinstance(name, str):
            raise ValueError(f"synthetic_sessions.conditions: names must be strings, got {name!r} (quote 'null').")
        _validate_condition(spec, name, n_stim)


# ----------------------------------------------------------------------------------------------------------------
# Small API
# ----------------------------------------------------------------------------------------------------------------
def condition_of(implant: str, block: Mapping[str, Any]) -> str:
    """The condition name of an implant ``f"msynth_{condition}_{protocol}"``.

    Args:
        implant: Implant name.
        block: The ``synthetic_sessions:`` block.

    Returns:
        The condition name.

    Raises:
        ValueError: If ``implant`` is not ``msynth_<condition>_<protocol>`` for a condition and protocol of the block.
    """
    for name in block["conditions"]:
        for protocol in block["protocols"]:
            if implant == f"msynth_{name}_{protocol}":
                return str(name)
    raise ValueError(f"{implant!r} is not an msynth_<condition>_<protocol> implant of this block")


def condition_block(block: Mapping[str, Any], condition: str) -> dict[str, Any]:
    """The part of a ``synthetic_sessions:`` block that one condition's cells depend on (v1 ``scenario_block`` analogue).

    ``n_draws``, ``max_draws``, the protocol list and the other conditions never change a cell's data (the draw,
    protocol and seed reach the cell identity through the implant, muscle and seed; a control is decided by its kept
    position, which only earlier draws of the same condition set), so they are left out.

    Args:
        block: The block.
        condition: A condition name of the block.

    Returns:
        ``{generator, noise, n_sessions, session_length, n_electrodes_side, drifted_rtol, origin_range, horizon,
        control_share, control_duration_range, target_sessions, condition: {name: spec}}``.

    Raises:
        ValueError: If the block has no such condition.
    """
    if condition not in block["conditions"]:
        raise ValueError(f"unknown condition {condition!r}; known: {list(block['conditions'])}.")
    return {**{k: block[k] for k in _CELL_DATA_KEYS}, "condition": {condition: block["conditions"][condition]}}


def session_time(block: Mapping[str, Any]) -> np.ndarray:
    """Time of every stimulation, the cumulative stimulation index ``tau = s * J + j`` (no clock; contract 1).

    Args:
        block: The ``synthetic_sessions:`` block.

    Returns:
        ``tau`` as floats, shape [S, J].
    """
    n_sessions, n_stim = int(block["n_sessions"]), int(block["session_length"])
    return np.arange(n_sessions * n_stim, dtype=float).reshape(n_sessions, n_stim)               # [S, J]


def patient_origins(block: Mapping[str, Any], seed: int, d: int) -> dict[int, int]:
    """The origins ``j0_s ~ U{origin_range}`` (inclusive, independent) of patient index ``d``, the same in every condition.

    One scalar draw per target session, in ``target_sessions`` order, from the stream ``("sessions_origin", d)``: the
    first target session gets the draw phase 1 gave its only (last) session.

    Args:
        block: The ``synthetic_sessions:`` block.
        seed: Base seed.
        d: Draw (patient) index.

    Returns:
        ``{target session: j0}``.
    """
    low, high = (int(v) for v in block["origin_range"])
    rng = rng_for("sessions_origin", d, base_seed=seed)
    return {int(s): int(rng.integers(low, high + 1)) for s in block["target_sessions"]}


def is_control(position: int, target: int, n_targets: int, control_share: float) -> bool:
    """Whether (kept patient ``position``, ``target``-th target session) of a local condition is a control (contract 1.1).

    With ``P = round(1 / control_share)`` and ``c = max(1, P // n_targets)``, the pair is a control iff
    ``(position + target * c + 1) % P == 0``: a ``1 / P`` share of the pairs, every target session getting the same
    number of controls, each from different patients (the shift ``c`` moves them; ``n_targets <= P`` is validated). With
    one target session this is phase 1's rule ``(position + 1) % P == 0``. ``control_share = 0`` means none.

    Args:
        position: 0-based position among the kept patients of the condition.
        target: 0-based index of the target session.
        n_targets: Number of target sessions.
        control_share: The block's ``control_share``.

    Returns:
        The control flag.
    """
    if control_share <= 0.0:
        return False
    period = max(1, int(round(1.0 / control_share)))
    shift = max(1, period // max(1, n_targets))
    return (position + target * shift + 1) % period == 0


def ramp_progress(tau: np.ndarray, onset: float, duration: float) -> np.ndarray:
    """Progress ``c(tau)`` of an event: 0 up to the onset, a half cosine over ``duration``, 1 afterwards (contract 1.2).

    ``c = (1 - cos(pi * (tau - onset) / duration)) / 2`` on ``(onset, onset + duration)``; the support is finite, so the
    onset and completion are exact (``c`` is exactly 0 and 1 outside).

    Args:
        tau: Times, any shape.
        onset: Onset ``o``.
        duration: Full duration ``D > 0``.

    Returns:
        ``c(tau)``, same shape as ``tau``.
    """
    x = np.clip((np.asarray(tau, dtype=float) - onset) / duration, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * x))


# ----------------------------------------------------------------------------------------------------------------
# Global operations
# ----------------------------------------------------------------------------------------------------------------
def _uniform_gain(draw: G5Draw, xy: np.ndarray, log2_gain: np.ndarray) -> np.ndarray:
    """Signal under one log2 gain on every territory at each stimulation.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        log2_gain: Gain at each stimulation, shape [T].

    Returns:
        Signal, shape [T, E].
    """
    return evaluate_series(draw, xy, log2_gain=np.repeat(log2_gain[:, None], draw.n_territories, axis=1))  # [T, E]


def _condition_null(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], ctx: PatientContext,
                    rng: np.random.Generator) -> ConditionResult:
    """No drift: the base map throughout.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: Condition spec (no parameters).
        ctx: Patient context.
        rng: Condition generator (unused).

    Returns:
        The base map at every stimulation, no events.
    """
    return ConditionResult(np.broadcast_to(evaluate(draw, xy), ctx.time.shape + (xy.shape[0],)).copy(), [], {})


def _session_event(draw: G5Draw, ctx: PatientContext, session: int, kind: str,
                   params: Mapping[str, float]) -> dict[str, Any]:
    """The event row of a level redrawn at the start of one session (onset ``s * J``, duration 0, every territory).

    Args:
        draw: Base map.
        ctx: Patient context.
        session: Session index ``s``.
        kind: Condition type.
        params: The session's parameters; ``log2_gain`` is its starting level.

    Returns:
        One row of the series' ``events`` table (without the muscle).
    """
    return {"kind": kind, "onset": float(ctx.time[session, 0]), "duration": 0.0, "is_target": False,
            "target_session": None, "territories": tuple(range(draw.n_territories)), "params": json.dumps(dict(params)),
            "best_moved_electrodes": 0.0, "max_ratio": float(np.exp2(params["log2_gain"])), "tries": 1}


def _condition_fatigue(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], ctx: PatientContext,
                       rng: np.random.Generator) -> ConditionResult:
    """Fatigue: ``log2 gain_s(j) = b_s - depth_log2 * (1 - exp(-j / tau_s))`` in session ``s`` (user, 2026-12-28).

    Every session starts at its own level ``b_s ~ N(0, sd_log2^2)`` (as the baseline condition) and decays at its own
    rate ``tau_s ~ LogUniform(tau_range)``: a small ``tau_s`` drops early and levels off, a large one declines almost
    linearly and ends the session before reaching ``depth_log2``. Nothing carries over between sessions.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: ``depth_log2``, ``sd_log2``, ``tau_range`` (stimulations).
        ctx: Patient context.
        rng: Condition generator (the ``S`` levels as one vector, then the ``S`` rates).

    Returns:
        The signal and one ``fatigue`` event per session (``log2_gain`` = ``b_s`` and ``tau_stimulations`` in params).
    """
    n_sessions, n_stim = ctx.time.shape
    j = np.arange(n_stim, dtype=float)                                                          # [J]
    levels = rng.normal(0.0, float(spec["sd_log2"]), n_sessions)                                # [S]
    low, high = (float(v) for v in spec["tau_range"])
    taus = [_log_uniform(rng, low, high) for _ in range(n_sessions)]
    signal = np.stack([_uniform_gain(draw, xy, b - float(spec["depth_log2"]) * (1.0 - np.exp(-j / tau)))
                       for b, tau in zip(levels, taus)])                                        # [S, J, E]
    events = [_session_event(draw, ctx, s, "fatigue", {"log2_gain": float(b), "tau_stimulations": tau})
              for s, (b, tau) in enumerate(zip(levels, taus))]
    return ConditionResult(signal, events, {})


def _condition_trend(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], ctx: PatientContext,
                     rng: np.random.Generator) -> ConditionResult:
    """Trend: log2 gain linear in ``tau``, 0 at the first stimulation and ``total_log2`` at the last of the series.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: ``total_log2``.
        ctx: Patient context.
        rng: Condition generator (unused).

    Returns:
        The signal, no events.
    """
    tau = ctx.time.reshape(-1)                                                                 # [T]
    gain = float(spec["total_log2"]) * (tau - tau[0]) / (tau[-1] - tau[0])                      # [T]
    return ConditionResult(_uniform_gain(draw, xy, gain).reshape(ctx.time.shape + (xy.shape[0],)), [], {})


def _condition_baseline(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], ctx: PatientContext,
                        rng: np.random.Generator) -> ConditionResult:
    """Baseline: a log2 gain ``b_s ~ N(0, sd_log2^2)`` per session (session 0 included), constant within the session.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: ``sd_log2``.
        ctx: Patient context.
        rng: Condition generator (the ``S`` offsets, one vector).

    Returns:
        The signal and one ``baseline`` event per session (onset ``s * J``, duration 0, ``log2_gain`` in params).
    """
    n_sessions, n_stim = ctx.time.shape
    offsets = rng.normal(0.0, float(spec["sd_log2"]), n_sessions)                               # [S]
    signal = np.stack([_uniform_gain(draw, xy, np.full(n_stim, b)) for b in offsets])           # [S, J, E]
    events = [_session_event(draw, ctx, s, "baseline", {"log2_gain": float(b)}) for s, b in enumerate(offsets)]
    return ConditionResult(signal, events, {})


# ----------------------------------------------------------------------------------------------------------------
# Local operations: timing
# ----------------------------------------------------------------------------------------------------------------
def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    """One draw of ``LogUniform(low, high)``.

    Args:
        rng: Generator.
        low: ``a > 0``.
        high: ``b >= a``.

    Returns:
        The draw.
    """
    return float(np.exp(rng.uniform(math.log(low), math.log(high))))


def _target_timing(spec: Mapping[str, Any], ctx: PatientContext, k: int, earliest: float,
                   rng: np.random.Generator) -> tuple[int, float, dict[str, Any]]:
    """Onset and duration of the ``k``-th target event (contract 1.2).

    Non-control: ``D ~ LogUniform(duration_range)``, ``u ~ U(origin_u_range)``, ``o = floor(tau0 - u * overshoot * D)``,
    redrawn up to ``event_tries`` times until ``o >= earliest``. Control: ``o = tau0 + U{0, ..., horizon - 1}`` and
    ``D ~ LogUniform(control_duration_range)``, which must also satisfy ``o >= earliest``.

    Args:
        spec: Local condition spec.
        ctx: Patient context.
        k: Target index (position in ``ctx.sessions``).
        earliest: Earliest allowed onset: 0 for the first target, else the later of the previous target event's
            completion and the end of the previous target's horizon (events never overlap).
        rng: Condition generator.

    Returns:
        ``(onset, duration, params)``; params record ``u`` or the control offset and the timing tries.

    Raises:
        InfeasibleDraw: If no draw gives ``o >= earliest`` (``event_tries`` tries for a non-control target).
    """
    tau0 = ctx.tau0(k)
    if ctx.controls[k]:
        offset = int(rng.integers(0, ctx.horizon))
        duration = _log_uniform(rng, *ctx.control_duration_range)
        if tau0 + offset < earliest:
            raise InfeasibleDraw(f"control target onset {tau0 + offset} before {earliest} (session {ctx.sessions[k]})")
        return tau0 + offset, duration, {"control_offset": offset, "timing_tries": 1}
    low, high = (float(v) for v in spec["duration_range"])
    u_low, u_high = (float(v) for v in spec["origin_u_range"])
    overshoot = float(spec["origin_overshoot"])
    tries = int(spec["event_tries"])
    for attempt in range(tries):
        duration = _log_uniform(rng, low, high)
        u = float(rng.uniform(u_low, u_high))
        onset = int(math.floor(tau0 - u * overshoot * duration))
        if onset >= earliest:
            return onset, duration, {"u": u, "timing_tries": attempt + 1}
    raise InfeasibleDraw(f"target onset < {earliest} in {tries} tries (session {ctx.sessions[k]}, j0 = {ctx.j0s[k]})")


def _past_timings(spec: Mapping[str, Any], start: float, target_onset: int, n_stim: int,
                  rng: np.random.Generator) -> list[tuple[float, float]]:
    """Past events of one gap: a sequential renewal process from ``start``, every event completing before the target onset.

    The gap from the previous completion (or from ``start``) is ``Exponential(J / event_rate - E[D])``, so that onsets
    come at ``event_rate`` per session; each event draws its own ``D ~ LogUniform(duration_range)``. The first event that
    would not complete by ``target_onset`` is discarded and the process stops.

    Args:
        spec: Local condition spec.
        start: Start of the gap (0, or the bound after the previous target, see :func:`_target_timing`).
        target_onset: Onset of the next target event.
        n_stim: ``J``.
        rng: Condition generator.

    Returns:
        ``[(onset, duration), ...]`` in time order (onsets are real numbers).
    """
    low, high = (float(v) for v in spec["duration_range"])
    mean_gap = n_stim / float(spec["event_rate"]) - _mean_log_uniform(low, high)
    out: list[tuple[float, float]] = []
    free = float(start)
    while True:
        onset = free + float(rng.exponential(mean_gap))
        duration = _log_uniform(rng, low, high)
        if onset + duration > target_onset:
            return out
        out.append((onset, duration))
        free = onset + duration


# ----------------------------------------------------------------------------------------------------------------
# Local operations: one event
# ----------------------------------------------------------------------------------------------------------------
def _candidates(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any]) -> tuple[np.ndarray, int]:
    """Eligible territories and the number ``k`` an event moves.

    ``k = max(min_territories, round(share * n_nonsilent))`` with ``n_nonsilent`` the number of eligible territories
    (non-silent and holding an electrode, i.e. positive base mass); halves round up.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: ``share``, ``min_territories``.

    Returns:
        ``(candidates, k)``.

    Raises:
        InfeasibleDraw: If fewer than ``k`` territories are eligible.
    """
    mass = territory_mass(draw, xy)                                                            # [M]
    candidates = np.flatnonzero(~draw.silent & (mass > 0.0))
    k = max(int(spec["min_territories"]), int(math.floor(float(spec["share"]) * candidates.size + 0.5)))
    if candidates.size < k:
        raise InfeasibleDraw(f"{candidates.size} eligible territories < k = {k}")
    return candidates, k


def _swap_plan(draw: G5Draw, xy: np.ndarray, chosen: np.ndarray,
               offsets: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Increment of the log2 offsets of a ``k``-cycle swap on the current map.

    Territory ``chosen[i]`` takes the current mass of ``chosen[(i + 1) % k]``: its offset moves by
    ``log2(mass_cur[pi(i)] / mass_cur[i])``, with ``mass_cur`` the v1 :func:`territory_mass` of the map with gains
    ``gain * 2^offsets``.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        chosen: The ``k`` territories in a random order (the order defines the cycle), shape [k].
        offsets: Accumulated log2 offsets before the event, shape [M].

    Returns:
        ``(delta, params)``: the offset increment of every territory, shape [M], and its record.

    Raises:
        InfeasibleDraw: If a chosen territory has no positive current mass.
    """
    mass = territory_mass(replace(draw, gain=draw.gain * np.exp2(offsets)), xy)                 # [M]
    if not (mass[chosen] > 0.0).all():
        raise InfeasibleDraw(f"swap: a chosen territory has zero current mass ({mass[chosen]})")
    target = np.roll(chosen, -1)                                                               # [k] pi(chosen[i])
    delta = np.zeros(draw.n_territories)                                                       # [M]
    delta[chosen] = np.log2(mass[target] / mass[chosen])
    return delta, {"cycle": [int(c) for c in chosen], "offsets_log2": [float(o) for o in delta[chosen]]}


def _migration_plan(draw: G5Draw, chosen: np.ndarray, spec: Mapping[str, Any], displacement: np.ndarray,
                    rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Increment of the peak displacements of a local migration on the current map.

    Each chosen territory draws ``r ~ LogNormal(jump_log_mean, jump_log_sd)`` electrodes and a target seed uniformly
    among its ``direction_neighbours`` nearest other seeds (silent ones included; all others when there are fewer); its
    peaks (:func:`peak_territory`, baseline ownership) move by ``r`` toward that seed from their **current** centroid. A
    territory owning no peak moves nothing (direction ``None``); a centroid on the target seed moves nothing either.

    Args:
        draw: Base map.
        chosen: The ``k`` territories, shape [k].
        spec: ``jump_log_mean``, ``jump_log_sd``, ``direction_neighbours``.
        displacement: Accumulated peak displacements before the event, shape [K, 2].
        rng: Condition generator.

    Returns:
        ``(delta, params)``: the displacement increment of every peak, shape [K, 2], and its record.

    Raises:
        InfeasibleDraw: If the map has a single territory seed.
    """
    if draw.n_territories < 2:
        raise InfeasibleDraw("local migration needs at least two territory seeds")
    jumps = rng.lognormal(float(spec["jump_log_mean"]), float(spec["jump_log_sd"]), chosen.size)   # [k]
    dist = np.linalg.norm(draw.seeds[:, None, :] - draw.seeds[None, :, :], axis=-1)            # [M, M]
    np.fill_diagonal(dist, np.inf)
    n_near = min(int(spec["direction_neighbours"]), draw.n_territories - 1)
    owner = peak_territory(draw)                                                               # [K]
    position = draw.centres + displacement                                                     # [K, 2]
    delta = np.zeros_like(draw.centres)                                                        # [K, 2]
    directions: list[Optional[list[float]]] = []
    targets: list[int] = []
    for terr, r in zip(chosen, jumps):
        near = np.argsort(dist[terr], kind="stable")[:n_near]                                  # [n_near]
        target = int(rng.choice(near))
        targets.append(target)
        owned = owner == terr                                                                  # [K]
        if not owned.any():
            directions.append(None)
            continue
        vector = draw.seeds[target] - position[owned].mean(axis=0)                             # [2]
        norm = float(np.linalg.norm(vector))
        direction = vector / norm if norm > 0.0 else np.zeros(2)                               # [2]
        delta[owned] = r * direction
        directions.append([float(direction[0]), float(direction[1])])
    params = {"jumps": [float(r) for r in jumps], "directions": directions, "targets": targets,
              "n_peaks_moved": int(np.isin(owner, chosen).sum())}
    return delta, params


def _outside(position: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Euclidean distance of each point to the array extent box (0 inside).

    Args:
        position: Points, shape [N, 2].
        low: Lower corner of the extent, shape [2].
        high: Upper corner of the extent, shape [2].

    Returns:
        Distances, shape [N].
    """
    excess = np.maximum(low - position, 0.0) + np.maximum(position - high, 0.0)                 # [N, 2]
    return np.linalg.norm(excess, axis=1)                                                      # [N]


@dataclass
class _LocalState:
    """Accumulated effect of the accepted events of one patient.

    Attributes:
        kind: ``swap`` or ``local_migration``.
        value: Log2 offsets [M] (swap) or peak displacements [K, 2] (migration).
        signal: The map under ``value``, shape [E].
    """

    kind: str
    value: np.ndarray
    signal: np.ndarray


def _state_map(draw: G5Draw, xy: np.ndarray, kind: str, value: np.ndarray) -> np.ndarray:
    """The map under an accumulated state.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        kind: ``swap`` or ``local_migration``.
        value: Log2 offsets [M] or peak displacements [K, 2].

    Returns:
        Signal, shape [E].
    """
    if kind == "swap":
        return evaluate(draw, xy, log2_gain=value)                                             # [E]
    return evaluate_peak_shifts(draw, xy, value[None, :, :])[0]                               # [E]


def _accept_event(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], state: _LocalState, candidates: np.ndarray,
                  k: int, base_max: float, target: bool,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Draw one event's territories and plan until it is accepted (contract 1.2, acceptance rules 1-3).

    Rule 1 (minimum effect) applies to the **target event only** (user, 2026-12-18): applied to every past event, the
    chance of a drop compounded over ~7 events, dropping 12 of 32 migration patients and biasing the kept ones toward
    fewer events (0.42 per session against the declared 0.5). Rules 2-3 guard the accumulated map and apply to every
    event.

    A migration event first draws ``exit ~ Bernoulli(exit_share)``. Each try draws ``k`` territories and the plan, and is
    accepted when (1) the noiseless best electrode before vs after the event moves ``>= min_effect_electrodes``, (2) the
    post-event maximum is ``>= activation_floor`` times the base maximum, and (3, migration) the exit rule holds: without
    ``exit`` no moved peak ends farther outside the array extent than it started (so a peak inside stays inside); with
    ``exit`` at least one moved peak does (it ends outside, pushed out or further out). When no exiting draw is found in
    ``event_tries``, the non-exiting draw passing 1-2 that moves the best electrode farthest is accepted with
    ``exit_realised = False``.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: Local condition spec.
        state: Accumulated state before the event.
        candidates: Eligible territories.
        k: Territories per event.
        base_max: Maximum of the base map over the electrodes.
        target: Whether this is the target event (rule 1 applies only then).
        rng: Condition generator.

    Returns:
        ``(chosen [k], delta, record)``: the record holds ``params`` (dict), ``best_moved_electrodes``, ``max_ratio`` and
        ``tries``.

    Raises:
        InfeasibleDraw: If no draw is accepted in ``event_tries`` tries.
    """
    kind = state.kind
    migration = kind == "local_migration"
    wants_exit = migration and bool(rng.uniform() < float(spec["exit_share"]))
    tries, floor = int(spec["event_tries"]), float(spec["min_effect_electrodes"])
    activation = float(spec["activation_floor"])
    low = xy.min(axis=0) - _ARRAY_HALF_PITCH                                                    # [2]
    high = xy.max(axis=0) + _ARRAY_HALF_PITCH                                                   # [2]
    failures: Counter[str] = Counter()
    fallback: Optional[tuple[np.ndarray, np.ndarray, dict[str, Any], float, float]] = None
    for attempt in range(tries):
        chosen = rng.choice(candidates, size=k, replace=False)                                 # [k] random order
        if migration:
            delta, params = _migration_plan(draw, chosen, spec, state.value, rng)
        else:
            delta, params = _swap_plan(draw, xy, chosen, state.value)
        after = _state_map(draw, xy, kind, state.value + delta)                                # [E]
        moved = best_displacement(np.stack([state.signal, after]), xy)
        ratio = float(after.max()) / base_max
        if target and moved < floor:
            failures["min_effect"] += 1
            continue
        if ratio < activation:
            failures["activation_floor"] += 1
            continue
        if migration:
            owned = np.isin(peak_territory(draw), chosen)                                      # [K]
            start = _outside(draw.centres[owned] + state.value[owned], low, high)              # [n_moved]
            end = _outside(draw.centres[owned] + state.value[owned] + delta[owned], low, high)  # [n_moved]
            pushed = bool((end > start).any())
            after_pos = draw.centres + state.value + delta                                     # [K, 2]
            params.update(exit=wants_exit, exit_realised=pushed,
                          n_off_array=int((_outside(after_pos, low, high) > 0.0).sum()))
            if wants_exit and not pushed:
                failures["no_exit"] += 1
                if fallback is None or moved > fallback[3]:
                    fallback = (chosen, delta, params, moved, ratio)
                continue
            if pushed and not wants_exit:
                failures["exit"] += 1
                continue
        params["failed_tries"] = dict(failures)
        return chosen, delta, {"params": params, "best_moved_electrodes": moved, "max_ratio": ratio,
                               "tries": attempt + 1}
    if fallback is not None:
        chosen, delta, params, moved, ratio = fallback
        params["failed_tries"] = dict(failures)
        return chosen, delta, {"params": params, "best_moved_electrodes": moved, "max_ratio": ratio, "tries": tries}
    raise InfeasibleDraw(f"{kind} event not accepted in {tries} tries ({dict(failures)})")


def _condition_local(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], ctx: PatientContext,
                     rng: np.random.Generator) -> ConditionResult:
    """A local condition (``swap`` or ``local_migration``): sequential persistent events, one target event per target session.

    Timing first (every target event in order from the origin rule, each starting after the previous target event and
    the previous horizon; then the renewal process of each gap in order), then each event's territories and plan in time
    order on the map left by the previous events (:func:`_accept_event`). The signal is the base map under
    ``sum_i c_i(tau) * delta_i`` (:func:`ramp_progress`): effects persist and accumulate, and a transition running at a
    session's end continues at the next session's start. Events after the last target are not generated.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: Local condition spec.
        ctx: Patient context.
        rng: Condition generator.

    Returns:
        The signal [S, J, E], the events (in time order) and the target onsets by target session.

    Raises:
        InfeasibleDraw: Too few eligible territories, an infeasible target onset, or an event not accepted.
    """
    kind = str(spec["type"])
    n_stim = ctx.time.shape[1]
    targets: list[tuple[int, float, dict[str, Any]]] = []
    starts: list[float] = []
    earliest = 0.0
    for t_idx in range(len(ctx.sessions)):
        onset, duration, params = _target_timing(spec, ctx, t_idx, earliest, rng)
        targets.append((onset, duration, params))
        starts.append(earliest)
        earliest = max(onset + duration, float(ctx.tau0(t_idx) + ctx.horizon))
    timings: list[tuple[float, float]] = []
    target_of: dict[int, int] = {}                                                # event index -> target index
    for t_idx, (onset, duration, _) in enumerate(targets):
        timings.extend(_past_timings(spec, starts[t_idx], onset, n_stim, rng))
        target_of[len(timings)] = t_idx
        timings.append((float(onset), duration))
    candidates, k = _candidates(draw, xy, spec)
    base = evaluate(draw, xy)                                                                  # [E]
    zero = np.zeros(draw.n_territories) if kind == "swap" else np.zeros_like(draw.centres)    # [M] or [K, 2]
    state = _LocalState(kind, zero, _state_map(draw, xy, kind, zero))
    deltas: list[np.ndarray] = []
    events: list[dict[str, Any]] = []
    for i, (onset, duration) in enumerate(timings):
        target = i in target_of
        try:
            chosen, delta, record = _accept_event(draw, xy, spec, state, candidates, k, float(base.max()), target, rng)
        except InfeasibleDraw as err:
            raise InfeasibleDraw(f"{'target' if target else f'past event {i}'}: {err}") from err
        value = state.value + delta
        state = _LocalState(kind, value, _state_map(draw, xy, kind, value))
        deltas.append(delta)
        params = {**record["params"], **(targets[target_of[i]][2] if target else {})}
        events.append({"kind": kind, "onset": float(onset), "duration": float(duration), "is_target": target,
                       "target_session": ctx.sessions[target_of[i]] if target else None,
                       "territories": tuple(int(c) for c in chosen), "params": json.dumps(params),
                       "best_moved_electrodes": float(record["best_moved_electrodes"]),
                       "max_ratio": float(record["max_ratio"]), "tries": int(record["tries"])})
    signal = _local_signal(draw, xy, kind, ctx.time, timings, deltas)                          # [S, J, E]
    return ConditionResult(signal, events, {ctx.sessions[t]: targets[t][0] for t in range(len(targets))})


def _local_signal(draw: G5Draw, xy: np.ndarray, kind: str, time: np.ndarray, timings: Sequence[tuple[float, float]],
                  deltas: Sequence[np.ndarray]) -> np.ndarray:
    """The signal of a local condition over the series: the base map under ``sum_i c_i(tau) * delta_i``.

    The sum runs event by event in time order (elementwise, no matrix product), so stimulations between transitions get
    bitwise-identical states. Migration is evaluated one session at a time to bound the [J, E, K, 2] intermediate.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        kind: ``swap`` or ``local_migration``.
        time: ``tau``, shape [S, J].
        timings: ``(onset, duration)`` of each event.
        deltas: Each event's increment, [M] (swap) or [K, 2] (migration).

    Returns:
        Signal, shape [S, J, E].
    """
    n_sessions, n_stim = time.shape
    if kind == "swap":
        tau = time.reshape(-1)                                                                 # [T]
        gain = np.zeros((tau.size, draw.n_territories))                                        # [T, M]
        for (onset, duration), delta in zip(timings, deltas):
            gain = gain + ramp_progress(tau, onset, duration)[:, None] * delta[None, :]       # [T, M]
        return evaluate_series(draw, xy, log2_gain=gain).reshape(n_sessions, n_stim, xy.shape[0])   # [S, J, E]
    out = np.empty((n_sessions, n_stim, xy.shape[0]))                                          # [S, J, E]
    for s in range(n_sessions):
        shifts = np.zeros((n_stim,) + draw.centres.shape)                                      # [J, K, 2]
        for (onset, duration), delta in zip(timings, deltas):
            shifts = shifts + ramp_progress(time[s], onset, duration)[:, None, None] * delta[None, :, :]   # [J, K, 2]
        out[s] = evaluate_peak_shifts(draw, xy, shifts)                                        # [J, E]
    return out


#: Condition registry: type -> operation (contract section 1).
CONDITION_TYPES: dict[str, ConditionType] = {
    "null": ConditionType(_condition_null, "none", frozenset()),
    "swap": ConditionType(_condition_local, "local", _LOCAL_KEYS),
    "local_migration": ConditionType(_condition_local, "local", _LOCAL_KEYS | _MIGRATION_KEYS),
    "fatigue": ConditionType(_condition_fatigue, "global", frozenset({"depth_log2", "sd_log2", "tau_range"})),
    "trend": ConditionType(_condition_trend, "global", frozenset({"total_log2"})),
    "baseline": ConditionType(_condition_baseline, "global", frozenset({"sd_log2"})),
}


# ----------------------------------------------------------------------------------------------------------------
# Series
# ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class SyntheticSessionSeries:
    """One (condition, protocol) arm: every kept patient as one muscle, over ``S`` sessions.

    Attributes:
        implant: ``f"msynth_{condition}_{protocol}"``.
        emg_names: One muscle per kept patient, ``f"draw{d:02d}"`` (original draw index; gaps kept).
        ch2xy: Electrode coordinates, shape [E, 2].
        trials: One row per (muscle, session, j): ``muscle``, ``session``, ``j`` (within session), ``t`` (``tau``, in
            stimulations), ``electrode``, ``p0``, ``p1``, ``y`` (delivered response), ``mu`` (the **truth** at that trial).
        truth: ``E[y | x, t]`` per muscle, shape [S, J, E].
        noise: The noise model; its methods take the signal ``noise.signal_from_truth(truth)``.
        drifted: Per muscle, bool [S, E]: the electrode's signal departs from the base map (relative tolerance
            ``drifted_rtol``) at some stimulation of session ``s``; all True under a global operation, all False under
            ``null``. Nearly all True late in a local series: **not** the analysis split.
        target_changed: Per muscle and target session ``s``, bool [E]: the signal at the horizon's last stimulation
            ``tau(s, j0_s + horizon - 1)`` departs (``drifted_rtol``) from the map at that target event's onset (local);
            all True (global), all False (null).
        origins: Per muscle, ``{target session: j0}``.
        controls: Per muscle, ``{target session: whether that target onset lies inside its horizon}`` (False outside
            local conditions).
        events: ``muscle``, ``kind``, ``onset`` (``tau``), ``duration``, ``is_target``, ``target_session`` (the target
            event's session, else missing), ``territories`` (tuple of ints; the
            cycle order for a swap), ``params`` (JSON: swap ``cycle`` / ``offsets_log2``; migration ``jumps``,
            ``directions``, ``targets``, ``exit``, ``exit_realised``, ``n_off_array``; the target's ``u`` or
            ``control_offset``), ``best_moved_electrodes``, ``max_ratio`` (post-event max / base max), ``tries``.
    """

    implant: str
    emg_names: tuple[str, ...]
    ch2xy: np.ndarray
    trials: pd.DataFrame
    truth: dict[str, np.ndarray]
    noise: NoiseModel
    drifted: dict[str, np.ndarray]
    target_changed: dict[str, dict[int, np.ndarray]]
    origins: dict[str, dict[int, int]]
    controls: dict[str, dict[int, bool]]
    events: pd.DataFrame


def _drifted(signal: np.ndarray, base: np.ndarray, scope: str, rtol: float) -> np.ndarray:
    """The ``drifted`` flag of one patient.

    Args:
        signal: Signal, shape [S, J, E].
        base: Base map, shape [E].
        scope: Condition scope (``none``, ``local``, ``global``).
        rtol: ``drifted_rtol``: an electrode is drifted when its signal departs from the base map by more than this
            fraction of the base value at some stimulation.

    Returns:
        Bool, shape [S, E].
    """
    if scope == "global":
        return np.ones((signal.shape[0], signal.shape[2]), dtype=bool)
    return (np.abs(signal - base[None, None, :]) > rtol * base[None, None, :]).any(axis=1)   # [S, E]


def _target_changed(result: ConditionResult, scope: str, ctx: PatientContext, rtol: float) -> dict[int, np.ndarray]:
    """The ``target_changed`` flags of one patient, one per target session (see :class:`SyntheticSessionSeries`).

    Args:
        result: The realised patient.
        scope: Condition scope.
        ctx: Patient context.
        rtol: ``drifted_rtol``.

    Returns:
        ``{target session: bool [E]}``.
    """
    n_elec = result.signal.shape[2]
    if scope != "local":
        return {s: np.full(n_elec, scope == "global") for s in ctx.sessions}
    flat = result.signal.reshape(-1, n_elec)                                                   # [T, E]
    out: dict[int, np.ndarray] = {}
    for t_idx, s in enumerate(ctx.sessions):
        at_onset = flat[int(result.target_onsets[s])]                                          # [E]
        at_end = flat[ctx.tau0(t_idx) + ctx.horizon - 1]                                       # [E]
        out[s] = np.abs(at_end - at_onset) > rtol * at_onset
    return out


def _realise_draw(block: Mapping[str, Any], seed: int, condition: str, d: int, maps: dict[int, G5Draw],
                  controls: tuple[bool, ...]) -> Union[tuple[ConditionResult, PatientContext], str]:
    """Realise draw index ``d`` under one condition.

    A draw's realisation depends on ``(seed, condition, d, controls)``; ``controls`` (one per target session) come from
    the draw's would-be kept position, so a dropped draw passes its position to the next index.

    Args:
        block: A validated ``synthetic_sessions:`` block.
        seed: Base seed.
        condition: Condition name.
        d: Draw index.
        maps: Cache of base maps by draw index (filled on the way, shared across conditions).
        controls: Whether each target session of this draw would be a control.

    Returns:
        ``(result, context)`` for a feasible draw, else the reason it was dropped.
    """
    xy = electrode_grid(int(block["n_electrodes_side"]))                                       # [E, 2]
    if d not in maps:
        maps[d] = draw_g5(G5Params.from_config(block["generator"]), rng_for("drift_synthetic_map", d, base_seed=seed),
                          xy)
    spec = block["conditions"][condition]
    low, high = (float(v) for v in block["control_duration_range"])
    origins = patient_origins(block, seed, d)
    sessions = tuple(int(s) for s in block["target_sessions"])
    ctx = PatientContext(time=session_time(block), sessions=sessions, j0s=tuple(origins[s] for s in sessions),
                         controls=controls, horizon=int(block["horizon"]), control_duration_range=(low, high))
    rng = rng_for("sessions_condition", condition, d, base_seed=seed)
    try:
        return CONDITION_TYPES[spec["type"]].fn(maps[d], xy, spec, ctx, rng), ctx
    except InfeasibleDraw as err:
        return str(err)


def build_series(
    block: Mapping[str, Any], seed: int, conditions: Optional[Sequence[str]] = None
) -> dict[str, SyntheticSessionSeries]:
    """Build every (condition, protocol) series of a ``synthetic_sessions:`` block.

    Each condition keeps ``n_draws`` patients: draw indices are tried in order and an infeasible one (too few eligible
    territories, a target onset before 0, an event not accepted in ``event_tries`` tries) is dropped from that condition
    only and replaced by the next index, up to ``max_draws``. In a local condition the pair (kept patient at position
    ``p``, target session) is a control iff :func:`is_control`; a dropped draw leaves its position to the next index. A protocol only changes the
    delivery order and the noise; the truth arrays are shared between the protocols of a condition.

    Args:
        block: The ``synthetic_sessions:`` block (validated here).
        seed: Base seed of every per-coordinate stream.
        conditions: Condition names to build (default: all, in block order); build one at a time to bound memory
            (the truth of one patient is float64 [S, J, E]).

    Returns:
        Series keyed by implant ``f"msynth_{condition}_{protocol}"``.

    Raises:
        ValueError: On an invalid block, an unknown condition, or a condition that cannot keep ``n_draws`` patients.
    """
    validate_sessions_block(block)
    names = list(block["conditions"]) if conditions is None else list(conditions)
    unknown = [c for c in names if c not in block["conditions"]]
    if unknown:
        raise ValueError(f"unknown condition(s) {unknown}; known: {list(block['conditions'])}.")
    noise = NoiseModel.from_config(block["noise"])
    xy = electrode_grid(int(block["n_electrodes_side"]))                                       # [E, 2]
    time = session_time(block)                                                                 # [S, J]
    n_sessions, n_stim = time.shape
    n_draws, n_elec = int(block["n_draws"]), xy.shape[0]
    rtol, share = float(block["drifted_rtol"]), float(block["control_share"])
    protocols = list(block["protocols"])
    sessions = tuple(int(s) for s in block["target_sessions"])
    session_idx = np.repeat(np.arange(n_sessions), n_stim)                                     # [S * J]
    j_idx = np.tile(np.arange(n_stim), n_sessions)                                             # [S * J]
    maps: dict[int, G5Draw] = {}
    out: dict[str, SyntheticSessionSeries] = {}
    for name in names:
        scope = CONDITION_TYPES[block["conditions"][name]["type"]].scope
        truth: dict[str, np.ndarray] = {}
        drifted: dict[str, np.ndarray] = {}
        changed: dict[str, dict[int, np.ndarray]] = {}
        origins: dict[str, dict[int, int]] = {}
        controls: dict[str, dict[int, bool]] = {}
        events: list[dict[str, Any]] = []
        frames: dict[str, list[pd.DataFrame]] = {p: [] for p in protocols}
        dropped: dict[int, str] = {}
        for d in range(int(block["max_draws"])):
            flags = tuple(scope == "local" and is_control(len(truth), t, len(sessions), share)
                          for t in range(len(sessions)))
            realised = _realise_draw(block, seed, name, d, maps, flags)
            if isinstance(realised, str):
                dropped[d] = realised
                continue
            result, ctx = realised
            signal = result.signal                                                             # [S, J, E]
            muscle = f"draw{d:02d}"
            drifted[muscle] = _drifted(signal, evaluate(maps[d], xy), scope, rtol)              # [S, E]
            changed[muscle] = _target_changed(result, scope, ctx, rtol)                         # {s: [E]}
            origins[muscle] = dict(zip(ctx.sessions, ctx.j0s))
            controls[muscle] = dict(zip(ctx.sessions, ctx.controls))
            events.extend({"muscle": muscle, **ev} for ev in result.events)
            truth[muscle] = noise.mean(signal)                                                 # [S, J, E]
            for protocol in protocols:
                order = np.stack([delivery_order(protocol, n_elec, n_stim,
                                                 rng_for("sessions_order", protocol, d, s, base_seed=seed))
                                  for s in range(n_sessions)])                                 # [S, J]
                y = np.stack([noise.sample(signal[s, np.arange(n_stim), order[s]],
                                           rng_for("sessions_noise", name, protocol, d, s, base_seed=seed))
                              for s in range(n_sessions)])                                     # [S, J]
                flat = order.reshape(-1)                                                       # [S * J]
                frames[protocol].append(pd.DataFrame({
                    "muscle": muscle, "session": session_idx, "j": j_idx, "t": time.reshape(-1),
                    "electrode": flat, "p0": xy[flat, 0].astype(int), "p1": xy[flat, 1].astype(int),
                    "y": y.reshape(-1), "mu": truth[muscle][session_idx, j_idx, flat],
                }))
            del signal, result
            if len(truth) == n_draws:
                break
        if len(truth) < n_draws:
            raise ValueError(f"synthetic_sessions condition {name!r} kept {len(truth)} < n_draws={n_draws} patients "
                             f"within max_draws={block['max_draws']}: {dropped}")
        if dropped:
            _LOG.warning("synthetic drift sessions: condition %s dropped draws %s (replaced): %s", name,
                         sorted(dropped), dropped)
        events_df = pd.DataFrame(events, columns=list(_EVENT_COLUMNS))
        events_df["target_session"] = events_df["target_session"].astype("Int64")
        for protocol in protocols:
            implant = f"msynth_{name}_{protocol}"
            out[implant] = SyntheticSessionSeries(
                implant=implant, emg_names=tuple(truth), ch2xy=xy.copy(),
                trials=pd.concat(frames[protocol], ignore_index=True), truth=truth, noise=noise,
                drifted=drifted, target_changed=changed, origins=origins, controls=controls, events=events_df.copy(),
            )
    return out
