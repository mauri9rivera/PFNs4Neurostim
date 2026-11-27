"""Achieved signal-to-noise ratio of a channel.

The K2 knob is reported against **achieved SNR (dB)**, never against the raw
amplification factor alpha (roadmap S2). SNR is defined per channel as the ratio
of across-site ground-truth response variance (the signal the optimizer must
resolve) to the mean within-site trial variance (the noise it must see through):

    SNR_dB = 10 * log10( Var_s[y_gt(s)] / mean_s[ Var_r[y(s, r)] ] )

Scaling the residuals by alpha multiplies the noise power by alpha^2, so the
achieved SNR shifts by exactly -20*log10(alpha) dB. That identity is the unit
test for the knob.
"""
from __future__ import annotations

import numpy as np

from .channels import ChannelData

__all__ = ["achieved_snr_db", "bias_corrected_snr", "per_site_snr_db", "noise_power", "signal_power"]


def bias_corrected_snr(Y_trials: np.ndarray, min_repeated_fraction: float) -> dict[str, float | str]:
    """Bias-corrected SNR of a trial bank, for the BED screening table (stated, not gated).

    :func:`signal_power` takes the variance of the site means, which also carries the
    noise of the mean itself (``noise / R``) and so inflates the SNR when sites have few
    repetitions. This estimator removes that term (BED plan, research log 2026-11-24)::

        signal = Var_s[ybar(s)] - mean_s[ s2(s) / R(s) ]
        noise  = mean_s[ s2(s) ]

    over the sites with at least two valid trials. :func:`achieved_snr_db` is left
    unchanged: it defines the K2 axis of the stress figures and their cached cells.

    Args:
        Y_trials: Trial bank, NaN at missing trials. Shape [N, R].
        min_repeated_fraction: Smallest fraction of sites with >= 2 trials for which the
            SNR is computed; below it the result is "not applicable".

    Returns:
        Dict with ``snr_db`` (NaN unless ``status == 'ok'``), ``signal``, ``noise``,
        ``repeated_fraction`` and ``status`` (``'ok'``, ``'not_applicable'`` or
        ``'signal_below_noise'``). NaN is returned only together with a status that names
        why, never silently.

    Raises:
        ValueError: If ``Y_trials`` is not 2-D or the fraction is outside (0, 1].
    """
    Y = np.asarray(Y_trials, dtype=np.float64)              # [N, R]
    if Y.ndim != 2:
        raise ValueError(f"bias_corrected_snr: Y_trials must be [N, R], got shape {Y.shape}.")
    if not 0.0 < min_repeated_fraction <= 1.0:
        raise ValueError(f"bias_corrected_snr: min_repeated_fraction must be in (0, 1], got {min_repeated_fraction}.")
    n_valid = np.sum(~np.isnan(Y), axis=1)                  # [N]
    observed = n_valid >= 1
    repeated = n_valid >= 2
    frac = float(repeated.sum() / max(int(observed.sum()), 1))
    out: dict[str, float | str] = {"snr_db": float("nan"), "signal": float("nan"), "noise": float("nan"),
                                   "repeated_fraction": frac, "status": "ok"}
    if frac < min_repeated_fraction or repeated.sum() < 2:
        out["status"] = "not_applicable"
        return out
    Yr = Y[repeated]                                        # [N_rep, R]
    means = np.nanmean(Yr, axis=1)                          # [N_rep]
    s2 = np.nanvar(Yr, axis=1, ddof=1)                      # [N_rep]
    noise = float(np.mean(s2))
    signal = float(np.var(means) - np.mean(s2 / n_valid[repeated]))
    if not (np.isfinite(noise) and np.isfinite(signal)):
        raise RuntimeError(f"bias_corrected_snr: non-finite powers (signal={signal}, noise={noise}).")
    out["signal"], out["noise"] = signal, noise
    if signal <= 0.0 or noise <= 0.0:
        out["status"] = "signal_below_noise"
        return out
    out["snr_db"] = 10.0 * float(np.log10(signal / noise))
    return out


def signal_power(channel: ChannelData) -> float:
    """Across-site variance of the ground-truth response.

    Args:
        channel: The channel.

    Returns:
        Signal power in squared standardized response units.
    """
    return float(np.var(np.asarray(channel.y_gt, dtype=np.float64)))


def noise_power(channel: ChannelData) -> float:
    """Mean within-site trial variance, ignoring invalid (NaN) trials.

    Args:
        channel: The channel.

    Returns:
        Noise power in squared standardized response units.

    Raises:
        RuntimeError: If no site has at least two valid trials, so within-site
            variance is undefined everywhere.
    """
    Y = np.asarray(channel.Y_trials, dtype=np.float64)     # [N, R]
    n_valid = np.sum(~np.isnan(Y), axis=1)                 # [N]
    usable = n_valid >= 2
    if not usable.any():
        raise RuntimeError(
            f"noise_power({channel.label}): no site has >= 2 valid trials, so "
            "within-site variance is undefined. Achieved SNR cannot be computed."
        )
    with np.errstate(invalid="ignore"):
        within = np.nanvar(Y[usable], axis=1, ddof=1)      # [N_usable]
    within = within[np.isfinite(within)]
    if within.size == 0:
        raise RuntimeError(f"noise_power({channel.label}): all within-site variances non-finite.")
    return float(np.mean(within))


def achieved_snr_db(channel: ChannelData) -> float:
    """Achieved SNR of a channel in decibels.

    Args:
        channel: The channel (nominal or stressed).

    Returns:
        ``10 * log10(signal_power / noise_power)``.

    Raises:
        RuntimeError: If either power is non-positive or the result is
            non-finite (silent NaN is never returned; see CLAUDE.md section 4).
    """
    sig = signal_power(channel)
    noise = noise_power(channel)
    if sig <= 0.0 or noise <= 0.0:
        raise RuntimeError(
            f"achieved_snr_db({channel.label}): non-positive power "
            f"(signal={sig:.4g}, noise={noise:.4g})."
        )
    value = 10.0 * float(np.log10(sig / noise))
    if not np.isfinite(value):
        raise RuntimeError(f"achieved_snr_db({channel.label}): non-finite result {value}.")
    return value


def per_site_snr_db(channel: ChannelData) -> np.ndarray:
    """Per-site SNR in dB, for the faint per-channel traces of the S2 figures.

    Uses the shared across-site signal power with each site's own trial
    variance, so the values say where in the map the noise dominates.

    Args:
        channel: The channel.

    Returns:
        Array of shape [N]; sites with fewer than two valid trials are NaN.
    """
    Y = np.asarray(channel.Y_trials, dtype=np.float64)     # [N, R]
    sig = signal_power(channel)
    out = np.full(Y.shape[0], np.nan, dtype=np.float64)    # [N]
    n_valid = np.sum(~np.isnan(Y), axis=1)                 # [N]
    with np.errstate(invalid="ignore"):
        within = np.nanvar(Y, axis=1, ddof=1)              # [N]
    ok = (n_valid >= 2) & np.isfinite(within) & (within > 0)
    out[ok] = 10.0 * np.log10(sig / within[ok])
    return out
