"""Matched fast / slow series of the synthetic drift benchmark v2: one event per patient, only its duration differs.

One patient = one G5 base map of ``synthetic_drift_sessions`` and one event of a local operation (``swap`` or
``local_migration``), drawn and accepted by the Stage 1 rules for a target event. The series has two sessions: no change in
the first, the event in the second. Every random stream is keyed by the operation and the draw, never by the speed, so the
speeds of a patient share the map, the event, the delivery order and the noise variates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..seeding import rng_for
from .synthetic_drift import G5Params, InfeasibleDraw, NoiseModel, delivery_order, draw_g5, electrode_grid, evaluate
from .synthetic_drift_sessions import (
    CONDITION_TYPES,
    _accept_event,
    _candidates,
    _local_signal,
    _LocalState,
    _state_map,
    validate_sessions_block,
)

__all__ = ["SpeedSeries", "TARGET_SESSION", "N_SESSIONS", "build_speed_series"]

N_SESSIONS: int = 2
TARGET_SESSION: int = 1


@dataclass(frozen=True, eq=False)
class SpeedSeries:
    """One patient x operation x speed.

    Attributes:
        operation: Condition name in the base block.
        speed: Speed name.
        draw: Draw index (the base map of Stage 1's ``draw{d:02d}``).
        onset: Event onset ``tau`` (stimulations from the first session's start).
        duration: Event duration (stimulations).
        trials: ``session``, ``j``, ``t``, ``electrode``, ``p0``, ``p1``, ``y``, ``mu``; sorted by ``t``.
        truth: ``E[y | x, t]``, shape [2, J, E].
        before: Expected response before the event, shape [E].
        after: Expected response after the event, shape [E].
        changed: Whether the event changes the electrode's signal, shape [E].
        delta: The event's increment (log2 offsets [M] or peak displacements [K, 2]).
        noise: Observation model.
    """

    operation: str
    speed: str
    draw: int
    onset: float
    duration: float
    trials: pd.DataFrame
    truth: np.ndarray
    before: np.ndarray
    after: np.ndarray
    changed: np.ndarray
    delta: np.ndarray
    noise: NoiseModel

    @property
    def muscle(self) -> str:
        return f"draw{self.draw:02d}"


def build_speed_series(block: Mapping[str, Any], tracking: Mapping[str, Any], seed: int) -> list[SpeedSeries]:
    """Build every (operation, kept patient, speed) series.

    Args:
        block: The base config's ``synthetic_sessions`` block (generator, noise, event rules, electrode grid).
        tracking: The ``tracking`` block: ``operations``, ``durations``, ``onset``, ``n_patients``, ``max_draws``.
        seed: Base seed.

    Returns:
        The series in (operation, draw, speed) order.

    Raises:
        ValueError: On an unknown or non-local operation, an event that does not fit the session, or too few feasible draws.
    """
    validate_sessions_block(block)
    n_stim, onset = int(block["session_length"]), int(tracking["onset"])
    durations = {str(k): float(v) for k, v in tracking["durations"].items()}
    if not durations or min(durations.values()) <= 0 or not 0 < onset or onset + max(durations.values()) > n_stim:
        raise ValueError(f"tracking: onset {onset} and durations {durations} must fit a session of {n_stim}")
    xy = electrode_grid(int(block["n_electrodes_side"]))                                       # [E, 2]
    noise = NoiseModel.from_config(block["noise"])
    params = G5Params.from_config(block["generator"])
    time = np.arange(N_SESSIONS * n_stim, dtype=float).reshape(N_SESSIONS, n_stim)              # [2, J]
    tau_onset = float(TARGET_SESSION * n_stim + onset)
    out: list[SpeedSeries] = []
    for operation in tracking["operations"]:
        spec = block["conditions"].get(operation)
        if spec is None or CONDITION_TYPES[spec["type"]].scope != "local":
            raise ValueError(f"tracking.operations: {operation!r} is not a local condition of the base config")
        kind, kept = str(spec["type"]), 0
        for d in range(int(tracking["max_draws"])):
            if kept == int(tracking["n_patients"]):
                break
            draw = draw_g5(params, rng_for("drift_synthetic_map", d, base_seed=seed), xy)
            base = evaluate(draw, xy)                                                          # [E]
            zero = np.zeros(draw.n_territories) if kind == "swap" else np.zeros_like(draw.centres)   # [M] or [K, 2]
            state = _LocalState(kind, zero, _state_map(draw, xy, kind, zero))
            try:
                candidates, k = _candidates(draw, xy, spec)
                _, delta, _ = _accept_event(draw, xy, spec, state, candidates, k, float(base.max()), True,
                                            rng_for("tracking_event", operation, d, base_seed=seed))
            except InfeasibleDraw:
                continue
            kept += 1
            after = _state_map(draw, xy, kind, delta)                                          # [E]
            order = np.stack([delivery_order("shuffle", xy.shape[0], n_stim,
                                             rng_for("tracking_order", d, s, base_seed=seed))
                              for s in range(N_SESSIONS)])                                     # [2, J]
            flat = order.reshape(-1)                                                           # [2 * J]
            for speed, duration in durations.items():
                signal = _local_signal(draw, xy, kind, time, [(tau_onset, duration)], [delta])  # [2, J, E]
                truth = noise.mean(signal)                                                     # [2, J, E]
                s_idx, j_idx = np.repeat(np.arange(N_SESSIONS), n_stim), np.tile(np.arange(n_stim), N_SESSIONS)
                y = np.concatenate([noise.sample(signal[s, np.arange(n_stim), order[s]],
                                                 rng_for("tracking_noise", operation, d, s, base_seed=seed))
                                    for s in range(N_SESSIONS)])                               # [2 * J]
                trials = pd.DataFrame({
                    "session": s_idx, "j": j_idx, "t": time.reshape(-1), "electrode": flat,
                    "p0": xy[flat, 0].astype(int), "p1": xy[flat, 1].astype(int), "y": y,
                    "mu": truth[s_idx, j_idx, flat]})
                rtol = float(block["drifted_rtol"])
                out.append(SpeedSeries(operation, speed, d, tau_onset, duration, trials, truth, noise.mean(base),
                                       noise.mean(after), np.abs(after - base) > rtol * base, delta, noise))
        if kept < int(tracking["n_patients"]):
            raise ValueError(f"tracking: only {kept} feasible draws for {operation!r} in {tracking['max_draws']}")
    return out
