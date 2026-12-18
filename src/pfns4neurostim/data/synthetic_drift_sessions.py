"""Synthetic drift v2 (Hyp E, Step 18 Stage 1): multi-session series of G5 maps with local and global drift.

Implements ``docs/synthetic_drift_v2_contract.md`` sections 1-3 (agreed 2026-12-17). A **patient** is one G5 base map of
v1 (:func:`~pfns4neurostim.data.synthetic_drift.draw_g5`, seeded ``("drift_synthetic_map", d)``, so base maps equal v1's
draws). A **series** is ``n_sessions`` sessions of ``session_length`` stimulations on a clock in hours,
``t = s * session_spacing_hours + j * session_duration_hours / session_length`` (:func:`session_clock`). Each condition of
the ``synthetic_sessions:`` block applies one drift operation (registry :data:`CONDITION_TYPES`):

- ``null``: the base map in every session.
- ``swap`` (local): ``k`` territories' log2 gains follow a random ``k``-cycle, territory ``i`` going
  ``0 -> log2(mass[pi(i)] / mass[i])`` along a logistic (``k = 2`` is v1's crossing, masses equal at the centre).
- ``local_migration`` (local): the peaks of ``k`` territories translate toward each territory's nearest other seed by a
  log-normal distance; borders stay fixed (:func:`~pfns4neurostim.data.synthetic_drift.evaluate_peak_shifts`).
- ``fatigue``, ``trend``, ``baseline`` (global): one log2 gain on every territory (fatigue within each session, trend
  linear in clock time, baseline one N(0, sd^2) offset per session).

Local operations come in two speeds: ``fast`` (per session, an event with probability ``event_probability`` whose logistic
runs in ``j`` and resets at the next session) and ``slow`` (one event per patient, logistic in clock time). Both declare a
**minimum effect** on the noiseless best electrode (v1 rule): a failing event is redrawn up to ``event_tries`` times, then
the patient is dropped from that condition and replaced by the next draw index (v1 ``max_draws`` rule).

**Seeding** per coordinate (:func:`~pfns4neurostim.seeding.rng_for`): base map ``("drift_synthetic_map", d)``, condition
``("sessions_condition", condition, d)``, delivery order ``("sessions_order", protocol, d, s)``, noise
``("sessions_noise", condition, protocol, d, s)``. Within the condition stream the occurrence of every fast event is drawn
first (all sessions at once), then the events' territories and parameters, so retries never move an event.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..seeding import rng_for
from .synthetic_drift import (
    PROTOCOLS,
    G5Draw,
    G5Params,
    InfeasibleDraw,
    NoiseModel,
    _logistic,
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
    "SyntheticSessionSeries",
    "validate_sessions_block",
    "condition_of",
    "condition_block",
    "session_clock",
    "build_series",
]

#: Cohort stamp of this generator (conditions, clock, seeding). Bump it whenever one of them changes; the harness hashes
#: it with :func:`condition_block` into every cell identity.
COHORT: str = "synthetic-drift-sessions-2026-12-17"


_LOG = logging.getLogger(__name__)

_BLOCK_KEYS: frozenset[str] = frozenset({
    "n_draws", "max_draws", "n_sessions", "session_length", "session_spacing_hours", "session_duration_hours",
    "n_electrodes_side", "drifted_rtol", "protocols", "generator", "noise", "conditions",
})
#: Block keys a cell's data depends on besides its own condition (:func:`condition_block`).
_CELL_DATA_KEYS: tuple[str, ...] = ("generator", "noise", "n_sessions", "session_length", "session_spacing_hours",
                                    "session_duration_hours", "n_electrodes_side", "drifted_rtol")
_LOCAL_COMMON: frozenset[str] = frozenset({"speed", "share", "min_territories", "min_effect_electrodes", "event_tries"})
_FAST_KEYS: frozenset[str] = frozenset({"event_probability", "force_target_event", "cross_range", "width"})
_SLOW_KEYS: frozenset[str] = frozenset({"centre_session_range", "width_sessions"})
_JUMP_KEYS: frozenset[str] = frozenset({"jump_log_mean", "jump_log_sd"})
_EVENT_COLUMNS: tuple[str, ...] = ("muscle", "session", "kind", "territories", "params", "best_moved_electrodes")
#: ``session`` value of an event that spans the whole series (slow events).
_SERIES_EVENT: int = -1

#: Signal of one patient under one condition [S, J, E], and its events (dicts without the ``muscle`` column).
ConditionResult = tuple[np.ndarray, list[dict[str, Any]]]
ConditionFn = Callable[[G5Draw, np.ndarray, Mapping[str, Any], np.ndarray, np.random.Generator], ConditionResult]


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


def _range_in(value: Any, low: float, high: float, where: str) -> tuple[float, float]:
    """Validate an ordered ``[a, b]`` pair with ``low <= a <= b <= high``.

    Args:
        value: Candidate (list or tuple of two numbers).
        low: Smallest admissible value.
        high: Largest admissible value.
        where: Dotted location, for the message.

    Returns:
        ``(a, b)`` as floats.

    Raises:
        ValueError: If it is not an ordered pair inside ``[low, high]``.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"synthetic_sessions{where} must be a [low, high] pair, got {value!r}.")
    a, b = float(value[0]), float(value[1])
    if not low <= a <= b <= high:
        raise ValueError(f"synthetic_sessions{where} must satisfy {low} <= low <= high <= {high}, got {value!r}.")
    return a, b


@dataclass(frozen=True)
class ConditionType:
    """One drift operation of the registry.

    Attributes:
        fn: ``(draw, xy, spec, clock [S, J], rng) -> (signal [S, J, E], events)``; raises :class:`InfeasibleDraw`.
        scope: ``none`` (null), ``local`` (some territories) or ``global`` (one gain on every territory).
        keys: Exact spec keys besides ``type``, per ``speed`` (``None`` for a type without a ``speed`` key).
    """

    fn: ConditionFn
    scope: str
    keys: Mapping[Optional[str], frozenset[str]]


def _spec_keys(spec: Mapping[str, Any], name: str) -> frozenset[str]:
    """The exact key set a condition spec must have (dispatch on ``type`` and, for local types, ``speed``).

    Args:
        spec: The condition spec.
        name: Condition name, for the message.

    Returns:
        The key set including ``type``.

    Raises:
        ValueError: On an unknown type or speed.
    """
    if not isinstance(spec, Mapping) or spec.get("type") not in CONDITION_TYPES:
        raise ValueError(f"synthetic_sessions.conditions.{name}: 'type' must be one of {list(CONDITION_TYPES)}, "
                         f"got {spec!r}.")
    kind = CONDITION_TYPES[spec["type"]]
    speed = spec.get("speed") if kind.scope == "local" else None
    if speed not in kind.keys:
        raise ValueError(f"synthetic_sessions.conditions.{name}.speed must be one of "
                         f"{[s for s in kind.keys if s is not None]}, got {speed!r}.")
    return kind.keys[speed] | {"type"}


def _validate_condition(spec: Mapping[str, Any], name: str, n_sessions: int, n_stim: int) -> None:
    """Strictly validate one condition spec (exact keys, value ranges).

    Args:
        spec: The condition spec.
        name: Condition name.
        n_sessions: ``S`` of the block.
        n_stim: ``J`` of the block.

    Raises:
        ValueError: On an unknown or missing key or an out-of-range value.
    """
    where = f".conditions.{name}"
    _exact(spec, _spec_keys(spec, name), where)
    kind = spec["type"]
    if kind == "fatigue" and float(spec["tau_stimulations"]) <= 0.0:
        raise ValueError(f"synthetic_sessions{where}.tau_stimulations must be > 0.")
    if kind == "baseline" and float(spec["sd_log2"]) < 0.0:
        raise ValueError(f"synthetic_sessions{where}.sd_log2 must be >= 0.")
    if CONDITION_TYPES[kind].scope != "local":
        return
    if not 0.0 < float(spec["share"]) <= 1.0:
        raise ValueError(f"synthetic_sessions{where}.share must be in (0, 1].")
    min_k = 2 if kind == "swap" else 1
    if int(spec["min_territories"]) < min_k:
        raise ValueError(f"synthetic_sessions{where}.min_territories must be >= {min_k} for {kind}.")
    if float(spec["min_effect_electrodes"]) < 0.0 or int(spec["event_tries"]) < 1:
        raise ValueError(f"synthetic_sessions{where}: min_effect_electrodes >= 0 and event_tries >= 1 required.")
    if kind == "local_migration" and float(spec["jump_log_sd"]) < 0.0:
        raise ValueError(f"synthetic_sessions{where}: jump_log_sd >= 0 required.")
    if spec["speed"] == "fast":
        if not 0.0 <= float(spec["event_probability"]) <= 1.0:
            raise ValueError(f"synthetic_sessions{where}.event_probability must be in [0, 1].")
        if not isinstance(spec["force_target_event"], bool):
            raise ValueError(f"synthetic_sessions{where}.force_target_event must be true or false.")
        _range_in(spec["cross_range"], 0.0, float(n_stim - 1), f"{where}.cross_range")
        if float(spec["width"]) <= 0.0:
            raise ValueError(f"synthetic_sessions{where}.width must be > 0.")
    else:
        if n_sessions < 2:
            raise ValueError(f"synthetic_sessions{where}: a slow event needs n_sessions >= 2.")
        _range_in(spec["centre_session_range"], 0.0, float(n_sessions - 1), f"{where}.centre_session_range")
        if float(spec["width_sessions"]) <= 0.0:
            raise ValueError(f"synthetic_sessions{where}.width_sessions must be > 0.")


def validate_sessions_block(block: Mapping[str, Any]) -> None:
    """Strictly validate a ``synthetic_sessions:`` block (contract section 2): unknown or missing keys raise at every level.

    Args:
        block: The block.

    Raises:
        ValueError: On any unknown or missing key, an unknown condition type, speed or protocol, or an out-of-range value.
    """
    _exact(block, _BLOCK_KEYS, "")
    G5Params.from_config(block["generator"])
    NoiseModel.from_config(block["noise"])
    n_sessions, n_stim = int(block["n_sessions"]), int(block["session_length"])
    if int(block["n_draws"]) < 1 or n_sessions < 1 or n_stim < 2 or int(block["n_electrodes_side"]) < 2:
        raise ValueError("synthetic_sessions: n_draws >= 1, n_sessions >= 1, session_length >= 2 and "
                         "n_electrodes_side >= 2 are required.")
    if not float(block["drifted_rtol"]) > 0.0:
        raise ValueError(f"synthetic_sessions.drifted_rtol must be > 0, got {block['drifted_rtol']!r}.")
    if int(block["max_draws"]) < int(block["n_draws"]):
        raise ValueError(f"synthetic_sessions: max_draws ({block['max_draws']}) must be >= n_draws ({block['n_draws']}).")
    spacing, duration = float(block["session_spacing_hours"]), float(block["session_duration_hours"])
    if not 0.0 < duration <= spacing:
        raise ValueError(f"synthetic_sessions: 0 < session_duration_hours <= session_spacing_hours required (sessions "
                         f"may not overlap), got {duration}, {spacing}.")
    protocols = block["protocols"]
    if not isinstance(protocols, (list, tuple)) or not protocols or set(protocols) - set(PROTOCOLS):
        raise ValueError(f"synthetic_sessions.protocols must be a non-empty list from {list(PROTOCOLS)}, "
                         f"got {protocols!r}.")
    conditions = block["conditions"]
    if not isinstance(conditions, Mapping) or not conditions:
        raise ValueError("synthetic_sessions.conditions must be a non-empty mapping name -> {type, ...}.")
    for name, spec in conditions.items():
        if not isinstance(name, str):
            raise ValueError(f"synthetic_sessions.conditions: names must be strings, got {name!r} (quote 'null').")
        _validate_condition(spec, name, n_sessions, n_stim)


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
    protocol and seed reach the cell identity through the implant, muscle and seed), so they are left out.

    Args:
        block: The block.
        condition: A condition name of the block.

    Returns:
        ``{generator, noise, n_sessions, session_length, session_spacing_hours, session_duration_hours,
        n_electrodes_side, condition: {name: spec}}``.

    Raises:
        ValueError: If the block has no such condition.
    """
    if condition not in block["conditions"]:
        raise ValueError(f"unknown condition {condition!r}; known: {list(block['conditions'])}.")
    return {**{k: block[k] for k in _CELL_DATA_KEYS}, "condition": {condition: block["conditions"][condition]}}


def session_clock(block: Mapping[str, Any]) -> np.ndarray:
    """Clock time (hours) of every stimulation: ``t = s * spacing + j * duration / session_length``.

    Args:
        block: The ``synthetic_sessions:`` block.

    Returns:
        ``t``, shape [S, J].
    """
    n_sessions, n_stim = int(block["n_sessions"]), int(block["session_length"])
    s = np.arange(n_sessions, dtype=float)[:, None]                                            # [S, 1]
    j = np.arange(n_stim, dtype=float)[None, :]                                                # [1, J]
    return s * float(block["session_spacing_hours"]) + j * float(block["session_duration_hours"]) / n_stim   # [S, J]


# ----------------------------------------------------------------------------------------------------------------
# Global operations
# ----------------------------------------------------------------------------------------------------------------
def _uniform_gain(draw: G5Draw, xy: np.ndarray, log2_gain: np.ndarray) -> np.ndarray:
    """Signal under one log2 gain on every territory at each stimulation.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        log2_gain: Gain at each stimulation, shape [J].

    Returns:
        Signal, shape [J, E].
    """
    return evaluate_series(draw, xy, log2_gain=np.repeat(log2_gain[:, None], draw.n_territories, axis=1))  # [J, E]


def _condition_null(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], clock: np.ndarray,
                    rng: np.random.Generator) -> ConditionResult:
    """No drift: the base map in every session.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: Condition spec (no controls).
        clock: Clock in hours, shape [S, J].
        rng: Condition generator (unused).

    Returns:
        ``(signal [S, J, E], [])``.
    """
    return np.broadcast_to(evaluate(draw, xy), clock.shape + (xy.shape[0],)).copy(), []


def _condition_fatigue(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], clock: np.ndarray,
                       rng: np.random.Generator) -> ConditionResult:
    """Fatigue: ``log2 gain(j) = -depth_log2 * (1 - exp(-j / tau_stimulations))`` in every session, full recovery.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: ``depth_log2``, ``tau_stimulations``.
        clock: Clock in hours, shape [S, J].
        rng: Condition generator (unused).

    Returns:
        ``(signal [S, J, E], [])``.
    """
    j = np.arange(clock.shape[1], dtype=float)                                                 # [J]
    gain = -float(spec["depth_log2"]) * (1.0 - np.exp(-j / float(spec["tau_stimulations"])))   # [J]
    session = _uniform_gain(draw, xy, gain)                                                    # [J, E]
    return np.broadcast_to(session, clock.shape + (xy.shape[0],)).copy(), []


def _condition_trend(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], clock: np.ndarray,
                     rng: np.random.Generator) -> ConditionResult:
    """Trend: log2 gain linear in clock time, ``total_log2`` between the first and last stimulation of the series.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: ``total_log2``.
        clock: Clock in hours, shape [S, J].
        rng: Condition generator (unused).

    Returns:
        ``(signal [S, J, E], [])``.
    """
    t0, t1 = float(clock[0, 0]), float(clock[-1, -1])
    gain = float(spec["total_log2"]) * (clock - t0) / (t1 - t0)                                 # [S, J]
    return np.stack([_uniform_gain(draw, xy, g) for g in gain]), []                            # [S, J, E]


def _condition_baseline(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], clock: np.ndarray,
                        rng: np.random.Generator) -> ConditionResult:
    """Baseline: a log2 gain ``b_s ~ N(0, sd_log2^2)`` per session (session 0 included), constant within the session.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: ``sd_log2``.
        clock: Clock in hours, shape [S, J].
        rng: Condition generator (the ``S`` offsets, one vector).

    Returns:
        ``(signal [S, J, E], events)``: one ``baseline`` event per session records ``b_s``.
    """
    n_sessions, n_stim = clock.shape
    offsets = rng.normal(0.0, float(spec["sd_log2"]), n_sessions)                               # [S]
    signal = np.stack([_uniform_gain(draw, xy, np.full(n_stim, b)) for b in offsets])           # [S, J, E]
    every = tuple(range(draw.n_territories))
    events = [{"session": s, "kind": "baseline", "territories": every,
               "params": json.dumps({"log2_gain": float(b)}), "best_moved_electrodes": 0.0}
              for s, b in enumerate(offsets)]
    return signal, events


# ----------------------------------------------------------------------------------------------------------------
# Local operations
# ----------------------------------------------------------------------------------------------------------------
def _candidates(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any]) -> tuple[np.ndarray, int, np.ndarray]:
    """Eligible territories and the number ``k`` an event moves.

    ``k = max(min_territories, round(share * n_nonsilent))`` with ``n_nonsilent`` the number of eligible territories
    (non-silent and holding an electrode); halves round up.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: ``share``, ``min_territories``.

    Returns:
        ``(candidates, k, mass)``: eligible territory indices, ``k``, and the mass of every territory [M].

    Raises:
        InfeasibleDraw: If fewer than ``k`` territories are eligible.
    """
    mass = territory_mass(draw, xy)                                                            # [M]
    candidates = np.flatnonzero(~draw.silent & (mass > 0.0))
    k = max(int(spec["min_territories"]), int(math.floor(float(spec["share"]) * candidates.size + 0.5)))
    if candidates.size < k:
        raise InfeasibleDraw(f"{candidates.size} eligible territories < k = {k}")
    return candidates, k, mass


def _swap_plan(draw: G5Draw, chosen: np.ndarray, mass: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Full log2 offsets of a ``k``-cycle swap: territory ``chosen[i]`` takes the mass of ``chosen[(i + 1) % k]``.

    Args:
        draw: Base map.
        chosen: The ``k`` territories in a random order (the order defines the cycle), shape [k].
        mass: Mass of every territory, shape [M].

    Returns:
        ``(offsets, params)``: the log2 offset of every territory at the end of the event, shape [M], and its record.
    """
    target = np.roll(chosen, -1)                                                               # [k] pi(chosen[i])
    offsets = np.zeros(draw.n_territories)                                                     # [M]
    offsets[chosen] = np.log2(mass[target] / mass[chosen])
    return offsets, {"cycle": [int(c) for c in chosen], "offsets_log2": [float(o) for o in offsets[chosen]]}


def _migration_plan(draw: G5Draw, chosen: np.ndarray, spec: Mapping[str, Any],
                    rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Full peak displacements of a local migration.

    Each chosen territory draws ``r ~ LogNormal(jump_log_mean, jump_log_sd)`` electrodes and moves toward its nearest
    other territory seed (silent ones included); its peaks (:func:`peak_territory`) translate by ``r * direction``.

    Args:
        draw: Base map.
        chosen: The ``k`` territories, shape [k].
        spec: ``jump_log_mean``, ``jump_log_sd``.
        rng: Condition generator.

    Returns:
        ``(displacement, params)``: the translation of every peak at the end of the event, shape [K, 2], and its record.

    Raises:
        InfeasibleDraw: If the map has a single territory or a seed coincides with its nearest neighbour.
    """
    if draw.n_territories < 2:
        raise InfeasibleDraw("local migration needs at least two territory seeds")
    jumps = rng.lognormal(float(spec["jump_log_mean"]), float(spec["jump_log_sd"]), chosen.size)   # [k]
    dist = np.linalg.norm(draw.seeds[:, None, :] - draw.seeds[None, :, :], axis=-1)            # [M, M]
    np.fill_diagonal(dist, np.inf)
    owner = peak_territory(draw)                                                               # [K]
    displacement = np.zeros_like(draw.centres)                                                 # [K, 2]
    directions: list[list[float]] = []
    for terr, r in zip(chosen, jumps):
        nearest = int(np.argmin(dist[terr]))
        if not dist[terr, nearest] > 0.0:
            raise InfeasibleDraw(f"territory {terr} shares its seed with territory {nearest}")
        direction = (draw.seeds[nearest] - draw.seeds[terr]) / dist[terr, nearest]               # [2]
        displacement[owner == terr] = r * direction
        directions.append([float(direction[0]), float(direction[1])])
    params = {"jumps": [float(r) for r in jumps], "directions": directions,
              "n_peaks_moved": int(np.isin(owner, chosen).sum())}
    return displacement, params


def _local_signal(draw: G5Draw, xy: np.ndarray, kind: str, plan: np.ndarray, course: np.ndarray) -> np.ndarray:
    """Signal along an event's course ``s`` (0 = base map, 1 = full effect).

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        kind: ``swap`` or ``local_migration``.
        plan: Territory log2 offsets [M] (swap) or peak displacements [K, 2] (migration).
        course: Event progress at each stimulation, shape [J].

    Returns:
        Signal, shape [J, E].
    """
    if kind == "swap":
        return evaluate_series(draw, xy, log2_gain=course[:, None] * plan[None, :])            # [J, E]
    return evaluate_peak_shifts(draw, xy, course[:, None, None] * plan[None, :, :])            # [J, E]


def _draw_event(draw: G5Draw, xy: np.ndarray, kind: str, spec: Mapping[str, Any], rng: np.random.Generator,
                candidates: np.ndarray, k: int, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Draw one event's territories and plan (the part a retry redraws, besides the logistic centre).

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        kind: ``swap`` or ``local_migration``.
        spec: Condition spec.
        rng: Condition generator.
        candidates: Eligible territories.
        k: Territories per event.
        mass: Territory masses, shape [M].

    Returns:
        ``(chosen [k], plan, params)``.
    """
    chosen = rng.choice(candidates, size=k, replace=False)                                     # [k] random order
    if kind == "swap":
        plan, params = _swap_plan(draw, chosen, mass)
    else:
        plan, params = _migration_plan(draw, chosen, spec, rng)
    return chosen, plan, params


def _fast_local(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], clock: np.ndarray,
                rng: np.random.Generator) -> ConditionResult:
    """Fast local events: in each session, with probability ``event_probability``, one event along a logistic in ``j``.

    The occurrence of every session is drawn first; ``force_target_event`` then forces the last session's. Each event
    draws ``k`` territories, its plan and a centre ``~ U(cross_range)`` (10-90 % span ``width``), and is redrawn up to
    ``event_tries`` times until the best electrode moves ``min_effect_electrodes`` between the first and last
    stimulation of its session. The map resets to the base map at the next session start.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: Fast local condition spec.
        clock: Clock in hours, shape [S, J].
        rng: Condition generator.

    Returns:
        ``(signal [S, J, E], events)``, one event per occurred session.

    Raises:
        InfeasibleDraw: Too few eligible territories, or an event fails the minimum effect ``event_tries`` times.
    """
    n_sessions, n_stim = clock.shape
    kind = str(spec["type"])
    occurs = rng.uniform(size=n_sessions) < float(spec["event_probability"])                    # [S]
    forced = bool(spec["force_target_event"])
    if forced:
        occurs[-1] = True
    candidates, k, mass = _candidates(draw, xy, spec)
    base = evaluate(draw, xy)                                                                  # [E]
    signal = np.broadcast_to(base, (n_sessions, n_stim, xy.shape[0])).copy()                   # [S, J, E]
    j = np.arange(n_stim, dtype=float)                                                         # [J]
    ends = np.array([0.0, n_stim - 1.0])                                                       # [2]
    low, high = (float(v) for v in spec["cross_range"])
    width, floor = float(spec["width"]), float(spec["min_effect_electrodes"])
    events: list[dict[str, Any]] = []
    for s in np.flatnonzero(occurs):
        moved, reasons = -1.0, 0
        for attempt in range(int(spec["event_tries"])):
            chosen, plan, params = _draw_event(draw, xy, kind, spec, rng, candidates, k, mass)
            centre = float(rng.uniform(low, high))
            moved = best_displacement(_local_signal(draw, xy, kind, plan, _logistic(ends, centre, width)), xy)
            if moved >= floor:
                break
            reasons += 1
        else:
            raise InfeasibleDraw(f"{kind} event in session {s} below "
                                 f"min_effect_electrodes {floor} in {reasons} tries (last moved {moved:.2f})")
        signal[s] = _local_signal(draw, xy, kind, plan, _logistic(j, centre, width))            # [J, E]
        params.update(centre=centre, width=width, tries=attempt + 1,
                      forced=bool(forced and s == n_sessions - 1))
        events.append({"session": int(s), "kind": kind, "territories": tuple(int(c) for c in chosen),
                       "params": json.dumps(params), "best_moved_electrodes": moved})
    return signal, events


def _slow_local(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], clock: np.ndarray,
                rng: np.random.Generator) -> ConditionResult:
    """Slow local event: one per patient, a logistic in clock time.

    The centre is ``c ~ U(centre_session_range)`` sessions, i.e. ``c * spacing`` hours (the start of session ``c`` for an
    integer ``c``), and the 10-90 % span is ``width_sessions * spacing`` hours. Redrawn up to ``event_tries`` times
    until the best electrode moves ``min_effect_electrodes`` between the first stimulation of session 0 and the last of
    the final session.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: Slow local condition spec.
        clock: Clock in hours, shape [S, J].
        rng: Condition generator.

    Returns:
        ``(signal [S, J, E], [event])`` with the event's session ``-1``.

    Raises:
        InfeasibleDraw: Too few eligible territories, or the event fails the minimum effect ``event_tries`` times.
    """
    kind = str(spec["type"])
    spacing = _spacing(clock)
    candidates, k, mass = _candidates(draw, xy, spec)
    ends = np.array([clock[0, 0], clock[-1, -1]])                                              # [2]
    low, high = (float(v) for v in spec["centre_session_range"])
    width_h, floor = float(spec["width_sessions"]) * spacing, float(spec["min_effect_electrodes"])
    moved, reasons = -1.0, 0
    for attempt in range(int(spec["event_tries"])):
        chosen, plan, params = _draw_event(draw, xy, kind, spec, rng, candidates, k, mass)
        centre_s = float(rng.uniform(low, high))
        ends_signal = _local_signal(draw, xy, kind, plan, _logistic(ends, centre_s * spacing, width_h))   # [2, E]
        moved = best_displacement(ends_signal, xy)
        if moved >= floor:
            break
        reasons += 1
    else:
        raise InfeasibleDraw(f"slow {kind} event below min_effect_electrodes {floor} in "
                             f"{reasons} tries (last moved {moved:.2f})")
    signal = np.stack([_local_signal(draw, xy, kind, plan, _logistic(t, centre_s * spacing, width_h))
                       for t in clock])                                                        # [S, J, E]
    params.update(centre_session=centre_s, centre_hours=centre_s * spacing, width_hours=width_h, tries=attempt + 1)
    event = {"session": _SERIES_EVENT, "kind": kind, "territories": tuple(int(c) for c in chosen),
             "params": json.dumps(params), "best_moved_electrodes": moved}
    return signal, [event]


def _spacing(clock: np.ndarray) -> float:
    """Session spacing in hours read off the clock (``t`` of session 1 minus session 0 at ``j = 0``).

    Args:
        clock: Clock in hours, shape [S, J].

    Returns:
        The spacing.

    Raises:
        ValueError: With a single session (no spacing; a slow event needs at least two sessions).
    """
    if clock.shape[0] < 2:
        raise ValueError("a slow event needs n_sessions >= 2.")
    return float(clock[1, 0] - clock[0, 0])


def _condition_local(draw: G5Draw, xy: np.ndarray, spec: Mapping[str, Any], clock: np.ndarray,
                     rng: np.random.Generator) -> ConditionResult:
    """Dispatch a local condition (``swap`` or ``local_migration``) on its ``speed``.

    Args:
        draw: Base map.
        xy: Electrode coordinates, shape [E, 2].
        spec: Local condition spec.
        clock: Clock in hours, shape [S, J].
        rng: Condition generator.

    Returns:
        ``(signal [S, J, E], events)``.
    """
    return (_fast_local if spec["speed"] == "fast" else _slow_local)(draw, xy, spec, clock, rng)


def _local_keys(extra: frozenset[str]) -> dict[Optional[str], frozenset[str]]:
    """Exact key sets of a local type for each speed, with ``extra`` type-specific keys."""
    return {"fast": _LOCAL_COMMON | _FAST_KEYS | extra, "slow": _LOCAL_COMMON | _SLOW_KEYS | extra}


#: Condition registry: type -> operation (contract section 1). Global types carry no ``speed`` key.
CONDITION_TYPES: dict[str, ConditionType] = {
    "null": ConditionType(_condition_null, "none", {None: frozenset()}),
    "swap": ConditionType(_condition_local, "local", _local_keys(frozenset())),
    "local_migration": ConditionType(_condition_local, "local", _local_keys(_JUMP_KEYS)),
    "fatigue": ConditionType(_condition_fatigue, "global", {None: frozenset({"depth_log2", "tau_stimulations"})}),
    "trend": ConditionType(_condition_trend, "global", {None: frozenset({"total_log2"})}),
    "baseline": ConditionType(_condition_baseline, "global", {None: frozenset({"sd_log2"})}),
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
        trials: One row per (muscle, session, j): ``muscle``, ``session``, ``j`` (within session), ``t`` (clock hours),
            ``electrode``, ``p0``, ``p1``, ``y`` (delivered response), ``mu`` (the **truth** at that trial).
        truth: ``E[y | x, t]`` per muscle, shape [S, J, E].
        noise: The noise model; its methods take the signal ``noise.signal_from_truth(truth)``.
        drifted: Per muscle, bool [S, E]: the electrode's signal departs from the base map (relative tolerance
            ``drifted_rtol`` of the block) at some stimulation of session ``s``; all True under a global operation, all False
            under ``null``.
        events: ``muscle``, ``session`` (``-1`` for a whole-series slow event), ``kind``, ``territories`` (tuple of
            ints; the cycle order for a swap), ``params`` (JSON string), ``best_moved_electrodes``.
    """

    implant: str
    emg_names: tuple[str, ...]
    ch2xy: np.ndarray
    trials: pd.DataFrame
    truth: dict[str, np.ndarray]
    noise: NoiseModel
    drifted: dict[str, np.ndarray]
    events: pd.DataFrame


def _drifted(signal: np.ndarray, base: np.ndarray, scope: str, rtol: float) -> np.ndarray:
    """The ``drifted`` flag of one patient.

    Args:
        signal: Signal, shape [S, J, E].
        base: Base map, shape [E].
        scope: Condition scope (``none``, ``local``, ``global``).
        rtol: ``drifted_rtol``: an electrode is drifted when its signal departs from the base map by more than this
            fraction of the base value at some stimulation (peak and logistic tails never vanish exactly).

    Returns:
        Bool, shape [S, E].
    """
    if scope == "global":
        return np.ones((signal.shape[0], signal.shape[2]), dtype=bool)
    return (np.abs(signal - base[None, None, :]) > rtol * base[None, None, :]).any(axis=1)   # [S, E]


def _condition_draws(
    block: Mapping[str, Any], seed: int, condition: str, maps: dict[int, G5Draw]
) -> Iterator[tuple[int, Union[ConditionResult, str]]]:
    """Realise one condition draw by draw (v1 ``_realise_draws`` replacement rule, lazily).

    Args:
        block: A validated ``synthetic_sessions:`` block.
        seed: Base seed.
        condition: Condition name.
        maps: Cache of base maps by draw index (filled on the way, shared across conditions).

    Yields:
        ``(d, result)`` for ``d = 0 .. max_draws - 1``: ``result`` is ``(signal [S, J, E], events)`` for a feasible
        draw, else the reason it was dropped.
    """
    params = G5Params.from_config(block["generator"])
    xy = electrode_grid(int(block["n_electrodes_side"]))                                       # [E, 2]
    clock = session_clock(block)                                                               # [S, J]
    spec = block["conditions"][condition]
    fn = CONDITION_TYPES[spec["type"]].fn
    for d in range(int(block["max_draws"])):
        if d not in maps:
            maps[d] = draw_g5(params, rng_for("drift_synthetic_map", d, base_seed=seed), xy)
        try:
            yield d, fn(maps[d], xy, spec, clock, rng_for("sessions_condition", condition, d, base_seed=seed))
        except InfeasibleDraw as err:
            yield d, str(err)


def build_series(
    block: Mapping[str, Any], seed: int, conditions: Optional[Sequence[str]] = None
) -> dict[str, SyntheticSessionSeries]:
    """Build every (condition, protocol) series of a ``synthetic_sessions:`` block.

    Each condition keeps ``n_draws`` patients: draw indices are tried in order and an infeasible one (too few eligible
    territories, an event below the minimum effect in ``event_tries`` tries) is dropped from that condition only and
    replaced by the next index, up to ``max_draws``. A protocol only changes the delivery order and the noise; the truth
    arrays are shared between the protocols of a condition.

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
    clock = session_clock(block)                                                               # [S, J]
    n_sessions, n_stim = clock.shape
    n_draws, n_elec = int(block["n_draws"]), xy.shape[0]
    protocols = list(block["protocols"])
    session_idx = np.repeat(np.arange(n_sessions), n_stim)                                     # [S * J]
    j_idx = np.tile(np.arange(n_stim), n_sessions)                                             # [S * J]
    maps: dict[int, G5Draw] = {}
    out: dict[str, SyntheticSessionSeries] = {}
    for name in names:
        scope = CONDITION_TYPES[block["conditions"][name]["type"]].scope
        truth: dict[str, np.ndarray] = {}
        drifted: dict[str, np.ndarray] = {}
        events: list[dict[str, Any]] = []
        frames: dict[str, list[pd.DataFrame]] = {p: [] for p in protocols}
        dropped: dict[int, str] = {}
        for d, result in _condition_draws(block, seed, name, maps):
            if isinstance(result, str):
                dropped[d] = result
                continue
            signal, draw_events = result                                                       # [S, J, E]
            muscle = f"draw{d:02d}"
            drifted[muscle] = _drifted(signal, evaluate(maps[d], xy), scope, float(block["drifted_rtol"]))  # [S, E]
            events.extend({"muscle": muscle, **ev} for ev in draw_events)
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
                    "muscle": muscle, "session": session_idx, "j": j_idx, "t": clock.reshape(-1),
                    "electrode": flat, "p0": xy[flat, 0].astype(int), "p1": xy[flat, 1].astype(int),
                    "y": y.reshape(-1), "mu": truth[muscle][session_idx, j_idx, flat],
                }))
            del signal
            if len(truth) == n_draws:
                break
        if len(truth) < n_draws:
            raise ValueError(f"synthetic_sessions condition {name!r} kept {len(truth)} < n_draws={n_draws} patients "
                             f"within max_draws={block['max_draws']}: {dropped}")
        if dropped:
            _LOG.warning("synthetic drift sessions: condition %s dropped draws %s (replaced): %s", name,
                         sorted(dropped), dropped)
        events_df = pd.DataFrame(events, columns=list(_EVENT_COLUMNS))
        for protocol in protocols:
            implant = f"msynth_{name}_{protocol}"
            out[implant] = SyntheticSessionSeries(
                implant=implant, emg_names=tuple(truth), ch2xy=xy.copy(),
                trials=pd.concat(frames[protocol], ignore_index=True), truth=truth, noise=noise,
                drifted=drifted, events=events_df.copy(),
            )
    return out
