"""Candidate table of the drift-forecast illustrations (Hyp E): which EMG channel makes a good example figure.

The drift package ranked its channels for the per-channel illustration by (i) a monotone drift of the strongest
electrodes and (ii) a large gap between two models' forecast log score (``build_results.illustration_candidates``).
This is the same idea on our tables, descriptive only: it sorts the gallery of ``figures/forecast_illustration/`` and
gates nothing. Our estimand is the per-channel log ratio of summed CRPS, so it is a column next to the log-score gap,
and the pick disagreement says how often two models would stimulate different electrodes.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

__all__ = ["drift_magnitude", "candidates_table"]


def drift_magnitude(trials: pd.DataFrame, n_top: int, quarter_fraction: float) -> tuple[float, float, int]:
    """Drift of the strongest electrodes of one channel: monotonicity and size of the change over the session.

    Args:
        trials: One channel's trials (columns ``window``, ``electrode``, ``y``).
        n_top: Number of strongest electrodes (by their mean ``y`` over the session) averaged per window.
        quarter_fraction: Fraction of the windows forming the first and the last block of the fold.

    Returns:
        ``(rho, fold, n_windows)``: the Spearman correlation of the window mean of the top electrodes with the window
        index (NaN if undefined), the mean of the last block over the mean of the first block (NaN if the first is not
        positive), and the number of windows.

    Raises:
        ValueError: If ``n_top < 1`` or ``quarter_fraction`` is not in (0, 0.5].
    """
    if n_top < 1:
        raise ValueError(f"n_top must be >= 1, got {n_top}")
    if not 0.0 < quarter_fraction <= 0.5:
        raise ValueError(f"quarter_fraction must be in (0, 0.5], got {quarter_fraction}")
    top = trials.groupby("electrode")["y"].mean().nlargest(n_top).index                 # [<= n_top]
    window_mean = trials[trials["electrode"].isin(top)].groupby("window")["y"].mean()      # [S]
    n = int(window_mean.size)
    if n < 2:
        return float("nan"), float("nan"), n
    rho = float("nan")
    if n >= 3 and window_mean.nunique() >= 2:
        rho = float(spearmanr(window_mean.index.to_numpy(), window_mean.to_numpy()).statistic)
    q = max(1, int(round(n * quarter_fraction)))
    first, last = float(window_mean.iloc[:q].mean()), float(window_mean.iloc[-q:].mean())
    return rho, (last / first if first > 0 else float("nan")), n


def _score(scores: pd.DataFrame, implant: str, muscle: str, model: str, col: str) -> float:
    """One entry of ``channel_scores`` (NaN if that channel x model was not run)."""
    sel = scores[(scores["implant"] == implant) & (scores["muscle"] == muscle) & (scores["model"] == model)]
    return float(sel[col].iloc[0]) if len(sel) else float("nan")


def _pick_disagreement(origins: pd.DataFrame, implant: str, muscle: str, a: str, b: str) -> float:
    """Share of origins at which models ``a`` and ``b`` pick different electrodes (NaN if either was not run)."""
    sel = origins[(origins["implant"] == implant) & (origins["muscle"] == muscle)]
    pa = sel[sel["model"] == a].set_index("origin")["pick"]
    pb = sel[sel["model"] == b].set_index("origin")["pick"]
    common = pa.index.intersection(pb.index)
    return float((pa.loc[common] != pb.loc[common]).mean()) if len(common) else float("nan")


def candidates_table(
    trials: pd.DataFrame,
    channel_scores: pd.DataFrame,
    origins: pd.DataFrame,
    *,
    a: str,
    b: str,
    gp_models: Sequence[str],
    n_top: int,
    quarter_fraction: float,
    held_implants: Sequence[str] = (),
) -> pd.DataFrame:
    """One row per channel with the quantities that make it an illustrative example, sorted by ``score``.

    ``score`` is the mean of the percentile ranks (over all channels of the table) of ``|rho_top|`` and of the absolute
    log-score gap between ``a`` and ``b``; it is unsigned, so a channel where ``b`` leads ranks as high as one where
    ``a`` does (the signed gap and CRPS ratio are columns). A channel without an entry for a quantity has NaN there and
    ranks by the other.

    Args:
        trials: Trials of every channel (columns ``implant``, ``muscle``, ``window``, ``electrode``, ``y``).
        channel_scores: ``channel_scores`` table of the run.
        origins: ``origins`` table of the run.
        a: First model of the named gap (TabPFN-2.5 + t in the paper).
        b: Second model of the named gap (the GP without time).
        gp_models: GP models among which the best log score is the foil of ``a`` in ``logscore_gap_vs_best_gp``.
        n_top: Strongest electrodes averaged in the drift magnitude.
        quarter_fraction: Block fraction of the first-to-last fold.
        held_implants: Implants whose rows must not be read yet (rat3 C4 300 uA awaits the collaborator's answer
            on its first 96 stimulations). They keep their numbers but get ``held = True``, a NaN ``score`` and
            ranks, are left out of the percentile ranks of the others, and sort last.

    Returns:
        Columns ``implant, muscle, n_windows, rho_top, fold_last_first, logscore_gap, crps_log_ratio, regret_gap,
        logscore_gap_vs_best_gp, pick_disagreement, held, score, rank_in_implant, rank_overall``; rows sorted by
        ``score`` descending, held rows last (``rank_overall`` is 1 for the first row, NaN for held rows).
    """
    rows = []
    for (implant, muscle), tr in trials.groupby(["implant", "muscle"], sort=False):
        rho, fold, n_windows = drift_magnitude(tr, n_top, quarter_fraction)
        ls_a, ls_b = (_score(channel_scores, implant, muscle, m, "mean_log_score") for m in (a, b))
        cr_a, cr_b = (_score(channel_scores, implant, muscle, m, "crps_sum") for m in (a, b))
        rg_a, rg_b = (_score(channel_scores, implant, muscle, m, "mean_regret_rel") for m in (a, b))
        gp_ls = [_score(channel_scores, implant, muscle, m, "mean_log_score") for m in gp_models]
        gp_ls = [v for v in gp_ls if np.isfinite(v)]
        rows.append({
            "implant": implant, "muscle": muscle, "n_windows": n_windows, "rho_top": rho, "fold_last_first": fold,
            "logscore_gap": ls_a - ls_b,
            "crps_log_ratio": float(np.log(cr_a / cr_b)) if np.isfinite(cr_a) and np.isfinite(cr_b) else float("nan"),
            "regret_gap": rg_a - rg_b,
            "logscore_gap_vs_best_gp": ls_a - max(gp_ls) if gp_ls else float("nan"),
            "pick_disagreement": _pick_disagreement(origins, implant, muscle, a, b),
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table.assign(held=[], score=[], rank_in_implant=[], rank_overall=[])
    table["held"] = table["implant"].isin(list(held_implants))
    live = table[~table["held"]]
    pct = pd.concat([live["rho_top"].abs().rank(pct=True), live["logscore_gap"].abs().rank(pct=True)], axis=1)
    table["score"] = pct.mean(axis=1)                                    # NaN-skipping mean of the two ranks; NaN if held
    table = table.sort_values(["held", "score"], ascending=[True, False], kind="stable").reset_index(drop=True)
    ranked = ~table["held"] & table["score"].notna()
    table["rank_overall"] = np.where(ranked, np.cumsum(ranked), np.nan)
    table["rank_in_implant"] = np.where(ranked, ranked.groupby(table["implant"]).cumsum(), np.nan)
    return table
