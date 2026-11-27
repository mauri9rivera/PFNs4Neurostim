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
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

__all__ = ["per_sweep_table", "map_similarity_table", "similarity_by_lag", "electrode_ranks"]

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
        One row per (implant, muscle, electrode): ``mean_y``, ``top``, ``floor``.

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
