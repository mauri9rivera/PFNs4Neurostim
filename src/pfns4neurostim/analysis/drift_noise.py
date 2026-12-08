"""A3 gate of the synthetic drift benchmark: is the synthetic noise realistic? (Hyp E, task-plan Step 16, plan Step 1.)

The in-vivo drift sessions carry a slow gain change on top of trial noise, so a within-electrode variance would mix the two.
Every noise quantity here is therefore computed from **successive hits of the same electrode** (consecutive stimulations
of that electrode in delivery order): a slow drift cancels in the difference. The same estimators run on the in-vivo
channels and on the synthetic ``null`` channels (:func:`pfns4neurostim.data.synthetic_drift.build_sessions`), so the two
are comparable by construction.

Per channel (one muscle of one session):

* ``sigma_top`` -- multiplicative log-SD, from ``log y_{k+1} - log y_k`` over the ``n_extreme`` strongest electrodes
  (session-mean ranking, :func:`pfns4neurostim.analysis.drift_diagnostics.electrode_ranks`), SD / sqrt(2); the robust form is
  1.4826 x MAD about the median. Pairs with a non-positive ``y`` have no logarithm: they are excluded and **counted**
  (``n_dropped_*``), never silently.
* ``floor_sigma`` -- the same on the ``n_extreme`` weakest electrodes (a log-normal fit of the floor).
* ``floor_frac`` -- mean response of the floor electrodes over that of the top electrodes.
* ``snr_db`` -- the bias-corrected SNR of :func:`pfns4neurostim.data.snr.bias_corrected_snr`,
  ``signal = Var_e[ybar_e] - mean_e[s2_e / n_e]``, ``noise = mean_e[s2_e]``, with the within-site variance ``s2_e``
  replaced by the successive-difference estimator ``mean_pairs (y_{k+1} - y_k)^2 / 2``. ``snr_db_within`` is the plain
  within-site :func:`bias_corrected_snr` on the ``[electrode, hit]`` trial matrix, reported beside it (it carries drift).

The pass rule lives in the config header (``configs/experiment/drift_synthetic_noise_a3.yaml``) and is read from the
config; nothing here decides it. Run it with ``python -m pfns4neurostim drift_synthetic_noise --config <yaml>``.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from ..config import apply_overrides
from ..data import synthetic_drift as sd
from ..data.loaders import spinal_ordered
from ..data.snr import bias_corrected_snr
from .drift_diagnostics import electrode_ranks

__all__ = [
    "DriftNoiseConfig",
    "load_drift_noise_config",
    "channel_noise_table",
    "fit_noise_block",
    "floor_electrode_level",
    "solve_sigma_for_snr",
    "evaluate_gate",
    "run",
    "main",
]

_KEYS: dict[str, set[str]] = {
    "": {"experiment", "implants", "response", "data_root", "output_root", "tag", "seed", "use_fitted_noise",
         "sigma_fit", "estimator", "pass_rule", "synthetic"},
    "sigma_fit": {"target", "bracket", "tolerance_db", "max_iterations"},
    "estimator": {"n_extreme", "robust", "min_repeated_fraction"},
    "pass_rule": {"synthetic_quantiles"},
}
#: ``sigma_fit.target`` values: match the in-vivo median ``sigma_top``, or the in-vivo median successive-difference SNR.
SIGMA_TARGETS: tuple[str, ...] = ("median_sigma", "median_snr")
#: MAD to SD under a normal law.
_MAD_TO_SD: float = 1.4826
#: Outputs of a run: table name -> file name.
_TABLES: dict[str, str] = {"invivo_channels": "invivo_channels.csv", "synthetic_channels": "synthetic_channels.csv",
                           "summary": "summary.csv"}
_STATS: tuple[str, ...] = ("snr_db", "sigma_top", "floor_sigma", "floor_frac")


@dataclass(frozen=True)
class DriftNoiseConfig:
    """Resolved A3 config (every value from the YAML or ``--set``)."""

    raw: dict[str, Any]

    @property
    def run_dir(self) -> str:
        """``<output_root>/<tag>``."""
        return os.path.join(str(self.raw["output_root"]), str(self.raw["tag"]))


def load_drift_noise_config(path: str, overrides: Sequence[str] | None = None) -> DriftNoiseConfig:
    """Load, override and strictly validate an A3 config.

    Args:
        path: YAML path.
        overrides: Dotted ``key=value`` overrides (never invent keys).

    Returns:
        The resolved config.

    Raises:
        ValueError: On a missing or unknown key, a wrong ``experiment``, an unknown ``response``, bad estimator or
            pass-rule values, an invalid ``synthetic`` block, or no ``null`` scenario in it.
    """
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if overrides:
        raw = apply_overrides(raw, list(overrides))
    for scope, allowed in _KEYS.items():
        node = raw[scope] if scope else raw
        unknown, missing = set(node) - allowed, allowed - set(node)
        if unknown or missing:
            raise ValueError(f"{path}: unknown {sorted(unknown)} / missing {sorted(missing)} key(s) under "
                             f"{scope or 'top level'!r}.")
    if raw["experiment"] != "drift_synthetic_noise":
        raise ValueError(f"{path}: experiment must be 'drift_synthetic_noise', got {raw['experiment']!r}.")
    if raw["response"] not in ("evoked", "filtered") or not raw["implants"]:
        raise ValueError(f"{path}: response must be 'evoked' or 'filtered' and implants non-empty.")
    est = raw["estimator"]
    if int(est["n_extreme"]) < 1 or not isinstance(est["robust"], bool) or not 0.0 < float(est["min_repeated_fraction"]) <= 1.0:
        raise ValueError(f"{path}: estimator needs n_extreme >= 1, robust true/false, min_repeated_fraction in (0, 1].")
    q = raw["pass_rule"]["synthetic_quantiles"]
    if not (isinstance(q, list) and len(q) == 2 and 0.0 <= q[0] < q[1] <= 1.0):
        raise ValueError(f"{path}: pass_rule.synthetic_quantiles must be [low, high] with 0 <= low < high <= 1.")
    if not isinstance(raw["use_fitted_noise"], bool):
        raise ValueError(f"{path}: use_fitted_noise must be true or false.")
    fit = raw["sigma_fit"]
    bracket = fit["bracket"]
    if fit["target"] not in SIGMA_TARGETS or not (isinstance(bracket, list) and len(bracket) == 2
                                                  and 0.0 < float(bracket[0]) < float(bracket[1]))             or float(fit["tolerance_db"]) <= 0.0 or int(fit["max_iterations"]) < 1:
        raise ValueError(f"{path}: sigma_fit needs target in {SIGMA_TARGETS}, bracket [low, high] with 0 < low < high, "
                         "tolerance_db > 0 and max_iterations >= 1.")
    sd.validate_synthetic_block(raw["synthetic"])
    if not _null_scenarios(raw["synthetic"]):
        raise ValueError(f"{path}: synthetic.scenarios has no scenario of type 'null'; the gate is evaluated on it.")
    return DriftNoiseConfig(copy.deepcopy(raw))


def _null_scenarios(block: Mapping[str, Any]) -> list[str]:
    """Names of the scenarios of type ``null`` in a ``synthetic:`` block."""
    return [name for name, spec in block["scenarios"].items() if spec["type"] == "null"]


def _scale(log_diff: np.ndarray, robust: bool) -> float:
    """Scale of a symmetric sample of log differences: 1.4826 x MAD about the median (robust) or the sample SD.

    Args:
        log_diff: Log differences, shape [P].
        robust: Whether to use the MAD.

    Returns:
        The scale.

    Raises:
        RuntimeError: With fewer than two values.
    """
    if log_diff.size < 2:
        raise RuntimeError(f"a noise scale needs >= 2 successive-hit pairs, got {log_diff.size}.")
    if robust:
        return _MAD_TO_SD * float(np.median(np.abs(log_diff - np.median(log_diff))))
    return float(np.std(log_diff, ddof=1))


def _log_sigma(pairs: pd.DataFrame, robust: bool) -> tuple[float, int, int]:
    """Multiplicative log-SD of a set of successive-hit pairs.

    Args:
        pairs: Rows with ``y`` and ``y_prev``.
        robust: Whether to use the MAD.

    Returns:
        ``(sigma, n_pairs, n_dropped)``; pairs with a non-positive response are dropped and counted.
    """
    valid = ((pairs["y"] > 0) & (pairs["y_prev"] > 0)).to_numpy()                                  # [P]
    diff = np.log(pairs["y"].to_numpy(float)[valid]) - np.log(pairs["y_prev"].to_numpy(float)[valid])   # [P_valid]
    return _scale(diff, robust) / math.sqrt(2.0), int(valid.sum()), int((~valid).sum())


def _successive_difference_snr(
    group: pd.DataFrame, min_repeated_fraction: float
) -> tuple[float, float, float, str]:
    """Bias-corrected SNR with the successive-difference within-site variance (module docstring).

    Args:
        group: One channel's trials with ``electrode``, ``y``, ``y_prev``.
        min_repeated_fraction: Smallest share of electrodes with at least two hits.

    Returns:
        ``(snr_db, signal, noise, status)``; ``snr_db`` is NaN unless ``status == 'ok'`` (``'not_applicable'`` or
        ``'signal_below_noise'``).
    """
    hits = group.groupby("electrode")["y"].agg(["size", "mean"])                                   # [E, 2]
    diff2 = ((group["y"] - group["y_prev"]) ** 2 / 2.0).where(group["y_prev"].notna())            # [N]
    s2 = diff2.groupby(group["electrode"]).mean()                                                  # [E] NaN if one hit
    repeated = s2.notna()
    if repeated.sum() < 2 or repeated.sum() / len(hits) < min_repeated_fraction:
        return float("nan"), float("nan"), float("nan"), "not_applicable"
    n_e, ybar, s2_e = hits.loc[repeated, "size"].to_numpy(float), hits.loc[repeated, "mean"].to_numpy(float), s2[repeated].to_numpy(float)
    noise = float(np.mean(s2_e))
    signal = float(np.var(ybar) - np.mean(s2_e / n_e))
    if not (np.isfinite(noise) and np.isfinite(signal)):
        raise RuntimeError(f"non-finite successive-difference powers (signal={signal}, noise={noise}).")
    if signal <= 0.0 or noise <= 0.0:
        return float("nan"), signal, noise, "signal_below_noise"
    return 10.0 * math.log10(signal / noise), signal, noise, "ok"


def channel_noise_table(
    trials: pd.DataFrame, n_extreme: int, robust: bool, min_repeated_fraction: float
) -> pd.DataFrame:
    """One row per muscle: the successive-difference noise estimates, SNR and trial counts (module docstring).

    Args:
        trials: Trials with ``muscle``, ``j``, ``electrode`` (0-based) and ``y``; an
            :class:`~pfns4neurostim.data.loaders.spinal_ordered.OrderedSpinalSession` or synthetic ``trials`` table.
        n_extreme: Size of the top and floor electrode sets.
        robust: MAD-based (True) or SD-based log-scale estimates.
        min_repeated_fraction: Smallest share of electrodes with >= 2 hits for an SNR.

    Returns:
        Columns ``muscle``, ``n_stim``, ``hits_median``, ``sigma_top``, ``cv_top`` (``sqrt(exp(sigma^2) - 1)``),
        ``n_pairs_top``, ``n_dropped_top``, ``floor_sigma``, ``n_pairs_floor``, ``n_dropped_floor``, ``floor_frac``,
        ``signal``, ``noise``, ``snr_db``, ``status``, ``snr_db_within``, ``status_within``.

    Raises:
        ValueError: If a muscle has fewer than ``2 * n_extreme`` electrodes.
        RuntimeError: If a set has fewer than two usable pairs.
    """
    ranks = electrode_ranks(trials.assign(implant=""), n_extreme)[["muscle", "electrode", "top", "floor"]]
    df = trials.sort_values(["muscle", "electrode", "j"]).merge(ranks, on=["muscle", "electrode"], validate="m:1")
    df["y_prev"] = df.groupby(["muscle", "electrode"])["y"].shift(1)
    df["hit"] = df.groupby(["muscle", "electrode"]).cumcount()
    rows: list[dict[str, Any]] = []
    for muscle, g in df.groupby("muscle", sort=False):
        top, floor = g[g["top"] & g["y_prev"].notna()], g[g["floor"] & g["y_prev"].notna()]
        sigma_top, n_top, drop_top = _log_sigma(top, robust)
        floor_sigma, n_floor, drop_floor = _log_sigma(floor, robust)
        snr_db, signal, noise, status = _successive_difference_snr(g, min_repeated_fraction)
        matrix = np.full((int(g["electrode"].max()) + 1, int(g["hit"].max()) + 1), np.nan)         # [E, R]
        matrix[g["electrode"].to_numpy(int), g["hit"].to_numpy(int)] = g["y"].to_numpy(float)
        within = bias_corrected_snr(matrix, min_repeated_fraction)
        rows.append({
            "muscle": muscle, "n_stim": len(g), "hits_median": float(g.groupby("electrode").size().median()),
            "sigma_top": sigma_top, "cv_top": math.sqrt(math.expm1(sigma_top ** 2)),
            "n_pairs_top": n_top, "n_dropped_top": drop_top,
            "floor_sigma": floor_sigma, "n_pairs_floor": n_floor, "n_dropped_floor": drop_floor,
            "floor_frac": float(g.loc[g["floor"], "y"].mean() / g.loc[g["top"], "y"].mean()),
            "signal": signal, "noise": noise, "snr_db": snr_db, "status": status,
            "snr_db_within": within["snr_db"], "status_within": within["status"],
        })
    return pd.DataFrame(rows)


def floor_electrode_level(sessions: Mapping[str, sd.SyntheticDriftSession], n_extreme: int) -> float:
    """Median level of the floor electrodes of the ``j = 0`` signal maps, in units where the top electrodes average 1.

    The synthetic floor level is solved from the in-vivo ``floor_frac`` with this ``m_fl`` (:func:`fit_noise_block`).

    Args:
        sessions: Synthetic sessions (their signal is ``noise.signal_from_truth(truth)``).
        n_extreme: Size of the top and floor electrode sets.

    Returns:
        Median over channels of ``mean(floor electrodes) / mean(top electrodes)`` of the ``j = 0`` signal.
    """
    ratios = []
    for session in sessions.values():
        for truth in session.truth.values():
            signal = np.sort(session.noise.signal_from_truth(truth[0]))[::-1]                        # [E] descending
            ratios.append(float(signal[-n_extreme:].mean() / signal[:n_extreme].mean()))
    return float(np.median(ratios))


def fit_noise_block(invivo: pd.DataFrame, floor_level: float) -> dict[str, float]:
    """Noise parameters fitted from the in-vivo channels (medians over channels).

    ``sigma`` and ``floor_sigma`` are the medians of ``sigma_top`` and ``floor_sigma``. With ``r`` the median ``floor_frac``
    and ``m_fl`` the floor-electrode signal level of the maps, the synthetic ``floor_frac`` is
    ``(m_fl + floor) / (1 + floor)`` in units where the top electrodes' signal averages 1, so ``floor = (r - m_fl) / (1 - r)``.

    Args:
        invivo: :func:`channel_noise_table` rows of every in-vivo channel.
        floor_level: ``m_fl`` from :func:`floor_electrode_level`.

    Returns:
        ``{'sigma', 'floor_sigma', 'floor'}``.

    Raises:
        RuntimeError: If ``r`` is not in ``(m_fl, 1)``, so no positive floor exists.
    """
    r = float(invivo["floor_frac"].median())
    if not floor_level < r < 1.0:
        raise RuntimeError(f"no positive floor solves floor_frac={r:.4g} with floor-electrode level {floor_level:.4g}.")
    return {"sigma": float(invivo["sigma_top"].median()), "floor_sigma": float(invivo["floor_sigma"].median()),
            "floor": (r - floor_level) / (1.0 - r)}


def solve_sigma_for_snr(
    block: Mapping[str, Any],
    seed: int,
    null_keys: Sequence[str],
    estimator: Mapping[str, Any],
    target_db: float,
    sigma_fit: Mapping[str, Any],
) -> tuple[float, float]:
    """Multiplicative noise ``sigma`` at which the median synthetic ``null`` SNR equals ``target_db``.

    Bisection on ``log sigma`` inside ``sigma_fit['bracket']``; the rest of ``block['noise']`` (floor, floor_sigma) is
    held fixed. Every evaluation rebuilds the whole block with the same seed, so the draws, delivery orders and noise
    variates are common to all trial values (common random numbers) and the median SNR falls monotonically in ``sigma``.

    Args:
        block: The ``synthetic`` block, its ``noise`` already holding the fitted floor parameters.
        seed: The run seed.
        null_keys: Session keys of the ``null`` scenario (one per protocol); the median is pooled over them.
        estimator: The config's ``estimator`` block.
        target_db: SNR to reach (the in-vivo median).
        sigma_fit: The config's ``sigma_fit`` block (``bracket``, ``tolerance_db``, ``max_iterations``).

    Returns:
        ``(sigma, median_snr_db)`` at the solution.

    Raises:
        RuntimeError: If the bracket does not enclose the target, a synthetic channel has no valid SNR, or the
            bisection does not reach ``tolerance_db`` within ``max_iterations``.
    """
    def median_snr(sigma: float) -> float:
        built = sd.build_sessions({**block, "noise": {**block["noise"], "sigma": sigma}}, seed)
        table = _tabulate({k: built[k] for k in null_keys}, estimator)
        if (table["status"] != "ok").any():
            raise RuntimeError(f"sigma={sigma:.4g}: a synthetic null channel has no valid SNR ({set(table['status'])}).")
        return float(table["snr_db"].median())

    lo, hi = (math.log(float(b)) for b in sigma_fit["bracket"])
    snr_lo, snr_hi = median_snr(math.exp(lo)), median_snr(math.exp(hi))
    if not snr_hi <= target_db <= snr_lo:
        raise RuntimeError(f"sigma bracket {sigma_fit['bracket']} gives median SNR {snr_lo:.2f} .. {snr_hi:.2f} dB, "
                           f"which does not enclose the target {target_db:.2f} dB.")
    for _ in range(int(sigma_fit["max_iterations"])):
        mid = 0.5 * (lo + hi)
        snr = median_snr(math.exp(mid))
        if abs(snr - target_db) <= float(sigma_fit["tolerance_db"]):
            return math.exp(mid), snr
        lo, hi = (mid, hi) if snr > target_db else (lo, mid)
    raise RuntimeError(f"no sigma within {sigma_fit['tolerance_db']} dB of {target_db:.2f} dB after "
                       f"{sigma_fit['max_iterations']} halvings (last {snr:.2f} dB).")


def evaluate_gate(invivo: pd.DataFrame, synthetic: pd.DataFrame, quantiles: Sequence[float]) -> dict[str, Any]:
    """The pass rule of the config header: synthetic SNR quantiles inside the pooled in-vivo SNR range.

    A synthetic channel whose ``status`` is ``signal_below_noise`` (its SNR is below any in-vivo channel's) fails its
    protocol outright and is counted in ``n_below_noise``, so it can fail the gate but never hide from it; the quantiles
    are taken over the channels with a valid SNR.

    Args:
        invivo: In-vivo :func:`channel_noise_table` rows (with ``implant``).
        synthetic: Synthetic rows (with ``implant`` and ``protocol``).
        quantiles: ``[low, high]`` quantiles of the synthetic SNR.

    Returns:
        ``{'pass', 'invivo_range_db', 'per_protocol': {protocol: {...}}}``.

    Raises:
        RuntimeError: If no in-vivo channel has an SNR, or a synthetic channel is ``not_applicable``.
    """
    ok = invivo[invivo["status"] == "ok"]
    if ok.empty:
        raise RuntimeError("no in-vivo channel has a valid successive-difference SNR.")
    lo, hi = float(ok["snr_db"].min()), float(ok["snr_db"].max())
    if (synthetic["status"] == "not_applicable").any():
        raise RuntimeError("a synthetic channel has no applicable SNR (too few repeated electrodes).")
    result: dict[str, Any] = {"invivo_range_db": [lo, hi], "n_invivo_channels": int(len(ok)),
                              "n_invivo_not_ok": int(len(invivo) - len(ok)), "per_protocol": {}}
    for protocol, g in synthetic.groupby("protocol", sort=False):
        below_noise = int((g["status"] == "signal_below_noise").sum())
        snr = g.loc[g["status"] == "ok", "snr_db"].to_numpy(float)                                  # [n_valid]
        q_lo, q_hi = (float(np.quantile(snr, q)) for q in quantiles)
        result["per_protocol"][protocol] = {
            "n_channels": int(len(g)), "n_below_noise": below_noise, "quantile_db": [q_lo, q_hi],
            "fraction_inside": float(np.sum((snr >= lo) & (snr <= hi)) / len(g)),
            "pass": bool(below_noise == 0 and lo <= q_lo and q_hi <= hi),
        }
    result["pass"] = all(p["pass"] for p in result["per_protocol"].values())
    return result


def _summary(invivo: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    """Per implant (and pooled in vivo): number of channels and min / median / max of the A3 statistics."""
    groups = [("invivo_all", invivo)] + [(k, g) for k, g in invivo.groupby("implant", sort=False)] \
        + [(k, g) for k, g in synthetic.groupby("implant", sort=False)]
    rows = []
    for name, g in groups:
        row: dict[str, Any] = {"group": name, "n_channels": len(g)}
        for stat in _STATS:
            row.update({f"{stat}_min": g[stat].min(), f"{stat}_median": g[stat].median(), f"{stat}_max": g[stat].max()})
        rows.append(row)
    return pd.DataFrame(rows)


def _tabulate(sessions: Mapping[str, Any], est: Mapping[str, Any]) -> pd.DataFrame:
    """:func:`channel_noise_table` of every session, stacked with an ``implant`` column."""
    frames = [channel_noise_table(s.trials, int(est["n_extreme"]), bool(est["robust"]), float(est["min_repeated_fraction"]))
              .assign(implant=name) for name, s in sessions.items()]
    return pd.concat(frames, ignore_index=True)


def run(cfg: DriftNoiseConfig, sessions: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fit the noise from the in-vivo channels, build the synthetic nulls, evaluate the gate, write the run directory.

    Args:
        cfg: Resolved config.
        sessions: In-vivo sessions keyed by implant (anything with a ``trials`` table); ``None`` loads
            ``cfg.raw['implants']`` from disk in delivery order (``time_axis='blocks'``).

    Returns:
        The result dict written as ``a3_result.json``.

    Raises:
        FileNotFoundError: If a configured implant file is missing.
    """
    raw = cfg.raw
    est, block, seed = raw["estimator"], raw["synthetic"], int(raw["seed"])
    if sessions is None:
        sessions = {
            implant: spinal_ordered.load_ordered_session(implant, data_root=str(raw["data_root"]),
                                                         response=raw["response"], time_axis="blocks")
            for implant in raw["implants"]
        }
    invivo = _tabulate(sessions, est)

    null_keys = [f"synth_{name}_{protocol}" for name in _null_scenarios(block) for protocol in block["protocols"]]
    declared = dict(block["noise"])
    n_extreme = int(est["n_extreme"])
    # The whole block is built; each scenario keeps n_draws draws (a dropped draw is replaced in its scenario only,
    # 2026-12-08), so the null channels are draws 0 .. n_draws - 1.
    first = sd.build_sessions(block, seed)
    fit = fit_noise_block(invivo, floor_electrode_level({k: first[k] for k in null_keys}, n_extreme))
    invivo_median_snr = float(invivo.loc[invivo["status"] == "ok", "snr_db"].median())
    fit_detail: dict[str, Any] = {"target": raw["sigma_fit"]["target"], "invivo_median_snr_db": invivo_median_snr,
                                  "invivo_median_sigma_top": fit["sigma"]}
    if raw["sigma_fit"]["target"] == "median_snr":
        fit["sigma"], fit_detail["synthetic_median_snr_db"] = solve_sigma_for_snr(
            {**block, "noise": {**declared, **fit}}, seed, null_keys, est, invivo_median_snr, raw["sigma_fit"])
    noise_used = {**declared, **fit} if raw["use_fitted_noise"] else declared
    built = sd.build_sessions({**block, "noise": noise_used}, seed)
    null_sessions = {k: built[k] for k in null_keys}
    synthetic = _tabulate(null_sessions, est)
    synthetic["protocol"] = synthetic["implant"].str.rsplit("_", n=1).str[1]
    kept, dropped = sd.feasible_draws(block, seed)

    gate = evaluate_gate(invivo, synthetic, raw["pass_rule"]["synthetic_quantiles"])
    result: dict[str, Any] = {
        **gate, "rule": raw["pass_rule"], "use_fitted_noise": raw["use_fitted_noise"], "fit": fit,
        "sigma_fit": fit_detail,
        "noise_used": noise_used, "noise_declared": declared,
        "declared_matches_fit": all(math.isclose(float(declared[k]), fit[k], rel_tol=1e-3) for k in fit),
        "cohort": sd.COHORT, "n_draws_kept": {name: len(v) for name, v in kept.items()},
        "draws_dropped": {name: {str(k): v for k, v in d.items()} for name, d in dropped.items()},
        "invivo_trial_counts": {name: {"n_stim": int(g["n_stim"].iloc[0]), "hits_median": float(g["hits_median"].median())}
                                for name, g in invivo.groupby("implant", sort=False)},
    }
    os.makedirs(cfg.run_dir, exist_ok=True)
    tables = {"invivo_channels": invivo, "synthetic_channels": synthetic, "summary": _summary(invivo, synthetic)}
    for key, table in tables.items():
        table.to_csv(os.path.join(cfg.run_dir, _TABLES[key]), index=False)
    with open(os.path.join(cfg.run_dir, "a3_result.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    with open(os.path.join(cfg.run_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw, handle, sort_keys=False)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m pfns4neurostim drift_synthetic_noise``).

    Args:
        argv: Arguments.

    Returns:
        Exit code (0 when the run completed, whatever the gate said; read ``a3_result.json``).
    """
    p = argparse.ArgumentParser(prog="pfns4neurostim drift_synthetic_noise", description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides")
    args = p.parse_args(list(argv) if argv is not None else None)
    cfg = load_drift_noise_config(args.config, args.set)
    result = run(cfg)
    print(f"A3 gate: {'PASS' if result['pass'] else 'FAIL'}  (in-vivo SNR range {result['invivo_range_db'][0]:.2f} .. "
          f"{result['invivo_range_db'][1]:.2f} dB; tables and a3_result.json in {cfg.run_dir})")
    return 0
