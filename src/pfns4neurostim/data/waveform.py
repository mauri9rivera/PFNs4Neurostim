"""Derived features of a stimulation pulse train (shared by BED loaders and the screening views).

Pure functions of the waveform parameters; no file is read here.
"""
from __future__ import annotations

import numpy as np

__all__ = ["pulse_count"]

_MS_PER_S: float = 1000.0
#: Slack in the pulse-count floor, so a Hz x ms product that lands just below an integer in floating point still
#: counts that pulse.
_COUNT_EPS: float = 1e-9


def pulse_count(frequency_hz: np.ndarray, duration_ms: np.ndarray) -> np.ndarray:
    """Pulses in a train, ``floor(f * d / 1000) + 1`` (a pulse at t = 0, then one per whole period).

    The rule reproduces the in-house 7 x 7 x 7 file's own count column on all 343 combinations (checked by its loader
    on every load).

    Args:
        frequency_hz: Frequencies (Hz).
        duration_ms: Train durations (ms), same shape.

    Returns:
        Pulse counts, same shape, float.
    """
    f = np.asarray(frequency_hz, dtype=np.float64)
    d = np.asarray(duration_ms, dtype=np.float64)
    return np.floor(f * d / _MS_PER_S + _COUNT_EPS) + 1.0
