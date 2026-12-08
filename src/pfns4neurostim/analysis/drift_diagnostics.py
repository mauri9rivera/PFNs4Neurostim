"""Descriptive drift diagnostics of the rat3 spinal sessions (Hyp E, task-plan Step 2), from the ordered trial table.

Two questions are kept apart, and neither is a test (the drift is asserted by the experimenter; log 2026-11-25,
"pure diagnosis"):

* **Does the response change across sweeps, in gain or in map shape?** After the drift package's dataset-selection
  panels (``docs/neural_drift/code/drpfn_neurostim/drift_autocorr.py``), recomputed on the unfiltered evoked peak, with
  the exact sweep segmentation of :mod:`pfns4neurostim.data.loaders.spinal_ordered` and without any criterion, null or
  decision.
* **Does the recording change?** The pre-onset baseline's SD and slope per sweep, and the **floor**: the peak of each
  muscle's weakest electrodes. No electrode is silent in the noise sense (on rat3 every electrode's median peak is
  >= 2 pre-onset SDs, median ~ 200, measured 2026-11-25), because the unfiltered trace carries a stimulus-locked offset
  after onset on every electrode; the floor tracks that offset plus background, i.e. the non-neural part of the peak.
  The package never looked at either.

Departures from the package, each forced by the evoked response: it is <= 0 on some trials (1.9 % of rat3 C4), so no
per-trial logarithm is taken. Gain is the log2 of a mean of per-electrode ratios to the electrode's session mean, and map
similarity is a rank (Spearman) correlation. A value whose logarithm is undefined is reported as ``NaN`` with an
explicit ``*_defined = False`` flag, never dropped silently.

All tables are tidy: one row per (implant, muscle, sweep), per (implant, muscle, sweep pair) or per (implant, muscle,
lag).

**Stimulation-index views** (user, 2026-12-01; the ``time_sweep`` figures). The tables above bin time into sweeps or
64-stimulation blocks. Three more tables keep the delivery index ``j``: :func:`per_trial_table` (each trial's response
relative to its electrode's session mean, and its recording track), :func:`time_track_table` (the per-sweep quantities
as running statistics over a centred window of stimulations; the width is a display choice, not a time step of any
model) and :func:`variogram_table`. A map-shape similarity needs every electrode measured at about the same time, which
the stimulation index gives only by binning; its binning-free counterpart is the standardised temporal variogram of each
electrode's own hits, the quantity the GP drift / forgetting time kernels model.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

__all__ = ["per_sweep_table", "map_similarity_table", "similarity_by_lag", "electrode_ranks", "per_trial_table",
           "time_track_table", "variogram_table", "drift_magnitude_table"]

_KEYS: tuple[str, ...] = ("implant", "muscle")


def _log2_ratio(num: np.ndarray, den: float) -> tuple[np.ndarray, np.ndarray]:
    """``log2(num / den)`` where both are positive; NaN and a ``False`` flag elsewhere.

    Args:
        num: Numerators, shape ``[S]``.
        den: Positive reference.

    Returns:
        ``(values, defined)``, each shape ``[S]``.
    """
    num = np.asarray(num, dtype=float)
    defined = np.isfinite(num) & (num > 0) & np.isfinite(den) & (den > 0)
    out = np.full(num.shape, np.nan)
    out[defined] = np.log2(num[defined] / den)
    return out, defined


def electrode_ranks(trials: pd.DataFrame, n_extreme: int) -> pd.DataFrame:
    """Rank each muscle's electrodes by session-mean y and mark the strongest and weakest ``n_extreme``.

    Args:
        trials: Ordered trial table with an ``implant`` column.
        n_extreme: Number of electrodes in each of the top and floor sets.

    Returns:
        One row per (implant, muscle, electrode): ``mean_y``, ``top``, ``floor``, ``electrode_rank`` (1 = strongest).

    Raises:
        ValueError: If a muscle has fewer than ``2 * n_extreme`` electrodes (the sets would overlap).
    """
    el = trials.groupby([*_KEYS, "electrode"])["y"].mean().rename("mean_y").reset_index()
    rank = el.groupby(list(_KEYS))["mean_y"].rank(method="first", ascending=False)
    size = el.groupby(list(_KEYS))["mean_y"].transform("size")
    if (size < 2 * n_extreme).any():
        raise ValueError(f"fewer than 2 x {n_extreme} electrodes in a muscle: top and floor sets would overlap")
    el["top"] = rank <= n_extreme
    el["floor"] = rank > size - n_extreme
    el["electrode_rank"] = rank.astype(int)
    return el


def per_sweep_table(trials: pd.DataFrame, n_extreme: int) -> pd.DataFrame:
    """Per (implant, muscle, sweep): response gain, sweep mean, recording track and floor.

    Columns (all relative quantities are log2 of a ratio to the muscle's session value, except the slope):

    * ``gain_rel`` — log2 of the mean, over the muscle's ``n_extreme`` strongest electrodes present in the sweep, of
      y / (that electrode's session-mean y). This is the package's "gain trajectory" without a per-trial log.
    * ``floor_rel`` — the same over the ``n_extreme`` weakest electrodes: the non-neural part of the peak.
    * ``sweep_mean_rel`` — log2(mean y over the sweep's trials / session-mean y): the package's heatmap quantity.
    * ``baseline_sd_rel`` — log2(median pre-onset SD over the sweep's trials / session median).
    * ``baseline_slope_rel`` — median pre-onset slope times the window length, in units of the session-median SD (how
      far the baseline moves across its window).

    Args:
        trials: Ordered trial table with an ``implant`` column (several implants allowed) and a ``window_ms`` column
            (the pre-onset window length, ms); an optional ``time_axis`` column (loader ``sweeps`` / ``blocks``) is
            carried into the table. In a block, an electrode stimulated twice counts twice in every trial mean.
        n_extreme: Size of the top (gain) and floor electrode sets (the package used 10 for the top set).

    Returns:
        The tidy per-sweep table, with ``*_defined`` flags for the logged columns and the counts behind each value.

    Raises:
        ValueError: If a required column is missing, or a top / floor electrode has a non-positive session mean (its
            ratio would be undefined).
    """
    need = {"implant", "muscle", "sweep", "sweep_start", "sweep_complete", "electrode", "y", "baseline_sd",
            "baseline_slope", "window_ms"}
    if not need <= set(trials.columns):
        raise ValueError(f"trial table lacks columns {sorted(need - set(trials.columns))}")
    ranks = electrode_ranks(trials, n_extreme)
    rows: list[pd.DataFrame] = []
    for (implant, muscle), d in trials.groupby(list(_KEYS), sort=True):
        r = ranks[(ranks["implant"] == implant) & (ranks["muscle"] == muscle)].set_index("electrode")
        sets = {"top": r.index[r["top"]], "floor": r.index[r["floor"]]}
        for name, idx in sets.items():
            if not (r.loc[idx, "mean_y"] > 0).all():
                raise ValueError(f"{implant} | {muscle}: a {name} electrode has a non-positive session-mean peak")
        d = d.assign(ratio=d["y"] / d["electrode"].map(r["mean_y"]))
        g = d.groupby("sweep")
        sweeps = np.array(sorted(d["sweep"].unique()))
        sd_session = float(d["baseline_sd"].median())
        out = pd.DataFrame({
            "implant": implant, "muscle": muscle, "sweep": sweeps,
            "sweep_start": g["sweep_start"].first().reindex(sweeps).to_numpy(),
            "sweep_complete": g["sweep_complete"].first().reindex(sweeps).to_numpy(),
            "n_trials": g.size().reindex(sweeps).to_numpy(),
            "n_electrodes": g["electrode"].nunique().reindex(sweeps).to_numpy(),
            "time_axis": d["time_axis"].iloc[0] if "time_axis" in d else "sweeps",
        })
        for name, col in (("top", "gain_rel"), ("floor", "floor_rel")):
            sub = d[d["electrode"].isin(sets[name])].groupby("sweep")
            out[f"n_{name}"] = sub.size().reindex(sweeps, fill_value=0).to_numpy()
            out[col], out[f"{col}_defined"] = _log2_ratio(sub["ratio"].mean().reindex(sweeps).to_numpy(), 1.0)
        out["sweep_mean_rel"], out["sweep_mean_rel_defined"] = _log2_ratio(
            g["y"].mean().reindex(sweeps).to_numpy(), float(d["y"].mean()))
        out["baseline_sd_rel"], out["baseline_sd_rel_defined"] = _log2_ratio(
            g["baseline_sd"].median().reindex(sweeps).to_numpy(), sd_session)
        out["baseline_slope_rel"] = (g["baseline_slope"].median().reindex(sweeps).to_numpy()
                                     * float(d["window_ms"].iloc[0]) / sd_session)
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def map_similarity_table(trials: pd.DataFrame, min_common: int) -> pd.DataFrame:
    """Spearman correlation of the electrode maps of every pair of sweeps, per (implant, muscle).

    A sweep's map is its y per electrode: one trial per electrode in a true sweep; in a fixed-length block (sessions
    without sweeps, loader ``time_axis='blocks'``) an electrode stimulated several times contributes its mean. Pairs
    are correlated over the electrodes both sweeps visited (fewer than all on rat3 C4's partial sweep, about 25 of 64
    for two rat1 / rat2 blocks).

    Args:
        trials: Ordered trial table with an ``implant`` column.
        min_common: Fewest shared electrodes for a correlation; below it the pair is NaN with ``defined = False``.

    Returns:
        One row per (implant, muscle, sweep_a, sweep_b), ``sweep_a <= sweep_b``: ``rho``, ``n_common``, ``defined``.

    """
    rows: list[dict[str, object]] = []
    for (implant, muscle), d in trials.groupby(list(_KEYS), sort=True):
        M = d.pivot_table(index="sweep", columns="electrode", values="y", aggfunc="mean")   # [S, N], NaN: not visited
        vals = M.to_numpy()
        sweeps = M.index.to_numpy()
        for a in range(len(sweeps)):
            for b in range(a, len(sweeps)):
                both = np.isfinite(vals[a]) & np.isfinite(vals[b])            # [N]
                n = int(both.sum())
                ok = n >= min_common
                rho = float(spearmanr(vals[a, both], vals[b, both])[0]) if ok else np.nan
                rows.append({"implant": implant, "muscle": muscle, "sweep_a": int(sweeps[a]),
                             "sweep_b": int(sweeps[b]), "rho": rho, "n_common": n, "defined": ok})
    return pd.DataFrame(rows)


def similarity_by_lag(sim: pd.DataFrame) -> pd.DataFrame:
    """Mean map similarity at each lag (in sweeps), per (implant, muscle), from :func:`map_similarity_table`.

    Args:
        sim: The map-similarity table.

    Returns:
        One row per (implant, muscle, lag >= 1): ``mean_rho`` over defined pairs and ``n_pairs``.
    """
    s = sim[(sim["sweep_b"] > sim["sweep_a"]) & sim["defined"]].assign(lag=lambda t: t["sweep_b"] - t["sweep_a"])
    return s.groupby([*_KEYS, "lag"])["rho"].agg(mean_rho="mean", n_pairs="size").reset_index()


def per_trial_table(trials: pd.DataFrame, n_extreme: int) -> pd.DataFrame:
    """Per (implant, muscle, stimulation j): the response relative to its electrode, and the recording track.

    Columns: ``j``, ``electrode``, ``ratio`` = y / (the electrode's session-mean y) (NaN with ``ratio_defined = False``
    if that mean is not positive), ``log2_ratio`` (NaN where the ratio is not positive; display only, never averaged),
    ``electrode_rank`` (1 = strongest session mean) and ``top`` / ``floor`` (the electrode is in the strongest / weakest
    ``n_extreme``, :func:`electrode_ranks`),
    ``baseline_sd``, ``baseline_sd_session`` (the channel's median) and ``baseline_slope_rel`` (slope times the
    pre-onset window, in session-median SDs, as in :func:`per_sweep_table`).

    Args:
        trials: Ordered trial table with ``implant`` and ``window_ms`` columns.
        n_extreme: Size of the top and floor electrode sets.

    Returns:
        One row per trial, sorted by implant, muscle and ``j``.

    Raises:
        ValueError: If a required column is missing or a channel repeats a stimulation index.
    """
    need = {"implant", "muscle", "j", "electrode", "y", "baseline_sd", "baseline_slope", "window_ms"}
    if not need <= set(trials.columns):
        raise ValueError(f"trial table lacks columns {sorted(need - set(trials.columns))}")
    if trials.duplicated([*_KEYS, "j"]).any():
        raise ValueError("a channel has two trials at one stimulation index j")
    ranks = electrode_ranks(trials, n_extreme).set_index([*_KEYS, "electrode"])
    d = trials[[*_KEYS, "j", "electrode", "y", "baseline_sd", "baseline_slope", "window_ms"]].join(
        ranks, on=[*_KEYS, "electrode"])
    ok = (d["mean_y"] > 0).to_numpy()                                           # [N]
    ratio = np.full(len(d), np.nan)
    ratio[ok] = d["y"].to_numpy(dtype=float)[ok] / d["mean_y"].to_numpy(dtype=float)[ok]
    positive = np.isfinite(ratio) & (ratio > 0)
    log2_ratio = np.full(len(d), np.nan)
    log2_ratio[positive] = np.log2(ratio[positive])
    sd_session = d.groupby(list(_KEYS))["baseline_sd"].transform("median")
    out = d[[*_KEYS, "j", "electrode", "electrode_rank", "top", "floor", "baseline_sd"]].assign(
        ratio=ratio, ratio_defined=ok, log2_ratio=log2_ratio, baseline_sd_session=sd_session,
        baseline_slope_rel=d["baseline_slope"] * d["window_ms"] / sd_session)
    return out.sort_values([*_KEYS, "j"], ignore_index=True)


def time_track_table(per_trial: pd.DataFrame, width: int, min_hits: int) -> pd.DataFrame:
    """Per (implant, muscle, j): the per-sweep quantities as running statistics over ``width`` stimulations around j.

    * ``gain_rel`` / ``floor_rel`` -- log2 of the mean ratio of the top / floor electrodes' hits in the window (the
      per-sweep definition without the sweep); NaN with ``*_defined = False`` if the mean is not positive or fewer than
      ``min_hits`` such hits fall in the window.
    * ``response_rel`` -- log2 of the mean ratio over every hit in the window (each hit relative to its own electrode,
      so which electrodes a window happens to hold does not enter).
    * ``baseline_sd_rel`` -- log2(running median pre-onset SD / session median); ``baseline_slope_rel`` -- the running
      median of the trial slopes.

    The window is centred (``width // 2`` stimulations on each side) and shrinks at the session's ends.

    Args:
        per_trial: :func:`per_trial_table`.
        width: Window width in stimulations (a display choice; config ``analysis.track_width``).
        min_hits: Fewest top / floor hits for a defined gain / floor value (config ``analysis.track_min_hits``).

    Returns:
        One row per stimulation of each channel, with ``n_top`` / ``n_floor`` (hits behind the value).

    Raises:
        ValueError: If ``width`` < 1 or ``min_hits`` < 1.
    """
    if width < 1 or min_hits < 1:
        raise ValueError(f"width and min_hits must be >= 1, got {width}, {min_hits}")
    roll = {"window": 2 * (width // 2) + 1, "center": True, "min_periods": 1}
    rows: list[pd.DataFrame] = []
    for (implant, muscle), d in per_trial.groupby(list(_KEYS), sort=True):
        d = d.set_index("j").sort_index()
        full = pd.RangeIndex(int(d.index.min()), int(d.index.max()) + 1)
        d = d.reindex(full)                                                     # one row per stimulation, [J]
        out = pd.DataFrame({"implant": implant, "muscle": muscle, "j": full.to_numpy()})
        for name, col in (("top", "gain_rel"), ("floor", "floor_rel"), ("all", "response_rel")):
            mask = d["ratio"].notna() if name == "all" else d[name].fillna(False).astype(bool)
            sel = d["ratio"].where(mask)                                        # [J]
            mean = sel.rolling(**roll).mean().to_numpy()
            n = sel.notna().astype(float).rolling(**roll).sum().to_numpy()
            out[col], out[f"{col}_defined"] = _log2_ratio(np.where(n >= min_hits, mean, np.nan), 1.0)
            out[f"n_{name}"] = n.astype(int)
        sd = d["baseline_sd"].rolling(**roll).median().to_numpy()
        out["baseline_sd_rel"], out["baseline_sd_rel_defined"] = _log2_ratio(
            sd, float(d["baseline_sd_session"].dropna().iloc[0]))
        out["baseline_slope_rel"] = d["baseline_slope_rel"].rolling(**roll).median().to_numpy()
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def variogram_table(trials: pd.DataFrame, edges: Sequence[float]) -> pd.DataFrame:
    """Standardised temporal variogram of each electrode's own hits, binned by the lag between hits, per channel.

    For every pair of hits of one electrode at stimulations ``j_a < j_b``, the semivariance ``(y_a - y_b)^2 / 2`` is
    divided by the electrode's response variance over its hits (``ddof = 1``), so that the mean over ALL of an
    electrode's pairs is exactly 1. Within a lag bin, the value is the mean over electrodes of each electrode's mean
    over its pairs in the bin (electrodes weighted equally). Below 1 at short lags: hits close in time are more alike
    than two random hits of the electrode (slow change); flat at 1: no temporal structure. Descriptive: no null band.

    Args:
        trials: Ordered trial table with an ``implant`` column.
        edges: Strictly increasing lag-bin edges in stimulations, bins ``[edges[i], edges[i + 1])``; the last edge must
            exceed the longest lag of every session.

    Returns:
        One row per (implant, muscle, bin) with at least one pair: ``lag_lo``, ``lag_hi``, ``lag_mean`` (mean lag of
        the bin's pairs), ``gamma``, ``n_electrodes``, ``n_pairs``, and ``n_excluded`` (electrodes with fewer than two
        hits or zero variance, left out).

    Raises:
        ValueError: If ``edges`` is not strictly increasing from >= 1, or a lag reaches the last edge.
    """
    e = np.asarray(edges, dtype=float)
    if e.ndim != 1 or e.size < 2 or e[0] < 1 or np.any(np.diff(e) <= 0):
        raise ValueError(f"variogram edges must be strictly increasing from >= 1, got {list(edges)}")
    n_bins = e.size - 1
    rows: list[dict[str, object]] = []
    for (implant, muscle), d in trials.groupby(list(_KEYS), sort=True):
        g_sum = np.zeros(n_bins)                         # sum over electrodes of their per-bin mean gamma, [B]
        n_el = np.zeros(n_bins, dtype=int)
        n_pairs = np.zeros(n_bins, dtype=int)
        lag_sum = np.zeros(n_bins)
        excluded = 0
        for _, de in d.groupby("electrode", sort=True):
            j = de["j"].to_numpy(dtype=float)                                   # [H] hits
            y = de["y"].to_numpy(dtype=float)
            var = float(np.var(y, ddof=1)) if y.size >= 2 else 0.0
            if not var > 0:
                excluded += 1
                continue
            a, b = np.triu_indices(y.size, k=1)                                # [P] pairs
            lag = np.abs(j[b] - j[a])
            if lag.max() >= e[-1]:
                raise ValueError(f"{implant} | {muscle}: a lag of {lag.max():.0f} reaches the last edge {e[-1]:.0f}")
            gamma = 0.5 * (y[a] - y[b]) ** 2 / var                              # [P]
            k = np.searchsorted(e, lag, side="right") - 1                       # [P] bin; -1 below the first edge
            keep = k >= 0
            cnt = np.bincount(k[keep], minlength=n_bins)                        # [B]
            has = cnt > 0
            g_sum[has] += np.bincount(k[keep], weights=gamma[keep], minlength=n_bins)[has] / cnt[has]
            n_el += has
            n_pairs += cnt
            lag_sum += np.bincount(k[keep], weights=lag[keep], minlength=n_bins)
        for i in np.flatnonzero(n_el > 0):
            rows.append({"implant": implant, "muscle": muscle, "lag_lo": float(e[i]), "lag_hi": float(e[i + 1]),
                         "lag_mean": lag_sum[i] / n_pairs[i], "gamma": g_sum[i] / n_el[i],
                         "n_electrodes": int(n_el[i]), "n_pairs": int(n_pairs[i]), "n_excluded": excluded})
    return pd.DataFrame(rows)


def drift_magnitude_table(
    trials: pd.DataFrame,
    block_stimulations: int,
    horizon_stimulations: int,
    min_common: int,
    value_col: str = "y",
) -> pd.DataFrame:
    """How much each channel's map changes over a fixed horizon: the A2 drift-magnitude measures (2026-12-08).

    The first ``horizon_stimulations`` of a session (or the whole session if shorter) are cut into consecutive blocks
    of ``block_stimulations``; incomplete trailing blocks are dropped. A block's map is each electrode's mean
    ``value_col`` over its hits in the block (NaN where not hit). Per channel, between the first and the last block:
    the Spearman map correlation (as :func:`map_similarity_table`), and where the best electrode (the map's argmax)
    sits; over all blocks: how often the best electrode changes between consecutive blocks and how far from its first
    position it ever gets. Distances are Euclidean on the grid positions ``(p0, p1)``, in electrode spacings.

    The same function measures recorded sessions (``value_col='y'``) and synthetic ones, on the delivered responses
    (``'y'``, comparable with the recordings: noise included) and on the exact truth of each hit (``'mu'``: the same
    binning without noise), so the noise's share of the apparent drift is visible. Descriptive: no criterion.

    Args:
        trials: Ordered trial table with ``implant``, ``muscle``, ``j``, ``electrode``, ``p0``, ``p1`` and ``value_col``.
        block_stimulations: Stimulations per block (> 0).
        horizon_stimulations: Stimulations measured from the session's start (>= ``2 * block_stimulations``).
        min_common: Fewest electrodes hit in both the first and the last block for a correlation.
        value_col: Response column.

    Returns:
        One row per (implant, muscle): ``value``, ``n_blocks``, ``span_stimulations`` (first to last block centre),
        ``rho_first_last``, ``n_common``, ``rho_defined``, ``best_first``, ``best_last``, ``best_displacement``,
        ``best_max_excursion``, ``n_best_changes``.

    Raises:
        ValueError: On a non-positive block, a horizon shorter than two blocks, or a missing column.
    """
    if block_stimulations <= 0 or horizon_stimulations < 2 * block_stimulations:
        raise ValueError(f"need block_stimulations > 0 and horizon_stimulations >= 2 blocks, got {block_stimulations}, "
                         f"{horizon_stimulations}")
    missing = sorted({*_KEYS, "j", "electrode", "p0", "p1", value_col} - set(trials.columns))
    if missing:
        raise ValueError(f"trials lack columns {missing}")
    rows: list[dict[str, object]] = []
    for (implant, muscle), d in trials.groupby(list(_KEYS), sort=True):
        n_stim = min(int(d["j"].max()) + 1, int(horizon_stimulations))
        n_blocks = n_stim // int(block_stimulations)
        if n_blocks < 2:
            continue                                          # session shorter than two blocks: nothing to compare
        d = d[d["j"] < n_blocks * block_stimulations].assign(block=lambda t: t["j"] // block_stimulations)
        pos = d.groupby("electrode")[["p0", "p1"]].first()                                   # [N, 2]
        M = d.pivot_table(index="block", columns="electrode", values=value_col, aggfunc="mean")   # [B, N]
        M = M.reindex(index=range(n_blocks))
        vals, electrodes = M.to_numpy(dtype=float), M.columns.to_numpy()
        xy = pos.reindex(electrodes).to_numpy(dtype=float)                                   # [N, 2]
        best = np.array([int(np.nanargmax(v)) if np.isfinite(v).any() else -1 for v in vals])   # [B] column index
        ok = best >= 0
        first, last = vals[0], vals[-1]
        both = np.isfinite(first) & np.isfinite(last)
        n_common = int(both.sum())
        rho_ok = n_common >= min_common
        rho = float(spearmanr(first[both], last[both])[0]) if rho_ok else np.nan
        b_ok = best[ok]
        dist_from_first = np.linalg.norm(xy[b_ok] - xy[b_ok[0]], axis=1) if b_ok.size else np.array([np.nan])
        rows.append({
            "implant": implant, "muscle": muscle, "value": value_col, "n_blocks": n_blocks,
            "span_stimulations": (n_blocks - 1) * int(block_stimulations),
            "rho_first_last": rho, "n_common": n_common, "rho_defined": rho_ok,
            "best_first": int(electrodes[b_ok[0]]) if b_ok.size else -1,
            "best_last": int(electrodes[b_ok[-1]]) if b_ok.size else -1,
            "best_displacement": float(dist_from_first[-1]), "best_max_excursion": float(dist_from_first.max()),
            "n_best_changes": int((np.diff(b_ok) != 0).sum()),
        })
    return pd.DataFrame(rows)
