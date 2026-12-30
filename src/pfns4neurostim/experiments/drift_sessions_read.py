"""Summary tables of a finished single-target ``drift_forecast_sessions`` run (synthetic drift benchmark v2, Stage 1).

Written by ``drift_forecast_sessions --replot`` beside the figures, from the per-forecast scores of
:func:`.drift_sessions_figures.cell_metrics` (no refit):

- ``read_history``: does a long history help the reference model more than each GP? Error with ``h`` past sessions relative
  to none, per patient, then the paired ratio between models.
- ``read_regret``: regret of the chosen electrode in the local conditions, with patient bootstrap intervals, the paired
  difference to the reference model, and :func:`previous_best` (keeping the electrode that was best before the change).
- ``read_progress`` / ``read_progress_rank``: the local conditions split by the drift's progress at the forecast origin.

Descriptive only (pre-registered header): percentile bootstraps over patients, no multiplicity correction. The header
declares the split on ``progress_at_j0`` but no cut-point: :data:`PROGRESS_CUT` was chosen on 2026-12-30 with the Stage 1
scores known, so the rank correlations, which need no cut, come first. ``previous_best`` was added at the same time and
reads the true map before the change, which no model sees.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..visualization.drift_sessions import bootstrap_ci
from .drift_forecast_sessions import SessionChannel

__all__ = ["PROGRESS_CUT", "REFERENCE_ROW", "PREVIOUS_BEST_ROW", "previous_best", "history_table", "regret_table",
           "progress_tables", "write_read_tables"]

#: Ramp progress separating forecasts made while the map is mostly the old one from those where it is mostly the new one.
PROGRESS_CUT: float = 0.5
#: The model every GP row is compared with, and the name of the no-model reference.
REFERENCE_ROW: str = "tabpfn_v2_5_t"
PREVIOUS_BEST_ROW: str = "previous_best"
#: Scores of the progress split (relative ones: patients differ in response range).
PROGRESS_SCORES: tuple[str, ...] = ("exp_crps_rel", "map_rmse_rel", "regret_true", "coverage80")
_PATIENT: list[str] = ["condition", "muscle"]


def previous_best(channels: Sequence[SessionChannel]) -> pd.DataFrame:
    """The map and the choice of someone who ignores the target change.

    Args:
        channels: Channels with a target event (local conditions).

    Returns:
        Per patient: ``regret_true`` at the forecast origin of the electrode that was best just before the change, and
        ``map_rmse_rel``, the distance between the two true maps over the current response range.

    Raises:
        ValueError: If a channel has no target event.
    """
    rows = []
    for ch in channels:
        if not np.isfinite(ch.onset):
            raise ValueError(f"{ch.implant}/{ch.muscle} has no target event")
        n_e = ch.truth.shape[2]
        now = ch.truth[ch.target_session, ch.origin]                                           # [E]
        before = ch.truth.reshape(-1, n_e)[int(np.floor(ch.onset))]                            # [E]
        span = float(now.max() - now.min())
        rows.append({"condition": ch.condition, "muscle": ch.muscle,
                     "regret_true": float(now.max() - now[int(np.argmax(before))]) / span,
                     "map_rmse_rel": float(np.sqrt(np.mean((before - now) ** 2))) / span})
    return pd.DataFrame(rows)


def _wide(cells: pd.DataFrame, value: str) -> pd.DataFrame:
    """Patients x model rows; raises when a model misses a patient."""
    wide = cells.pivot(index="muscle", columns="row", values=value)
    if wide.isna().any().any():
        raise ValueError(f"{value}: a model row misses a patient")
    return wide


def history_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Expected CRPS with past sessions relative to none, per condition, history and model row.

    Args:
        cells: Table of ``cell_metrics`` without the control patients.

    Returns:
        ``ratio`` (geometric mean over patients; below 1: past sessions help) and ``reference_vs_row`` (the reference
        model's ratio over the row's; below 1: history helps the reference model more), each with a 95 % interval, and
        ``n_reference_gains_more`` of ``n`` patients.
    """
    out = []
    for (condition, history), g in cells[cells["history"] > 0].groupby(["condition", "history"], sort=False):
        log = np.log(_wide(g, "exp_crps_vs_h0"))                                               # [P, rows]
        for row in log.columns:
            contrast = (log[REFERENCE_ROW] - log[row]).to_numpy()                              # [P]
            r, c = np.exp(bootstrap_ci(log[row].to_numpy())), np.exp(bootstrap_ci(contrast))
            out.append({"condition": condition, "history": history, "row": row, "n": len(log), "ratio": r[0],
                        "ratio_lo": r[1], "ratio_hi": r[2], "reference_vs_row": c[0], "reference_vs_row_lo": c[1],
                        "reference_vs_row_hi": c[2], "n_reference_gains_more": int((contrast < 0).sum())})
    return pd.DataFrame(out)


def regret_table(cells: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Regret of the chosen electrode in the local conditions.

    Args:
        cells: Table of ``cell_metrics`` without the control patients.
        reference: Table of :func:`previous_best`.

    Returns:
        Per condition, history and row: mean ``regret`` with a 95 % interval, ``n_best`` patients whose true best electrode
        was chosen, and the paired ``reference_minus_row`` (below 0: the reference model chooses better).
    """
    out = []
    local = cells[cells["condition"].isin(reference["condition"].unique())]
    for (condition, history), g in local.groupby(["condition", "history"], sort=False):
        wide = _wide(g, "regret_true")                                                         # [P, rows]
        stale = reference[reference["condition"] == condition].set_index("muscle")["regret_true"]
        wide[PREVIOUS_BEST_ROW] = stale.reindex(wide.index)
        if wide.isna().any().any():
            raise ValueError(f"{condition}: a patient has no previous-best reference")
        for row in wide.columns:
            m, d = bootstrap_ci(wide[row].to_numpy()), bootstrap_ci((wide[REFERENCE_ROW] - wide[row]).to_numpy())
            out.append({"condition": condition, "history": history, "row": row, "n": len(wide), "regret": m[0],
                        "regret_lo": m[1], "regret_hi": m[2], "n_best": int((wide[row] == 0.0).sum()),
                        "reference_minus_row": d[0], "reference_minus_row_lo": d[1], "reference_minus_row_hi": d[2]})
    return pd.DataFrame(out)


def progress_tables(cells: pd.DataFrame, reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of the local conditions against the drift's progress at the forecast origin.

    Args:
        cells: Table of ``cell_metrics``, control patients included.
        reference: Table of :func:`previous_best`.

    Returns:
        The scores' mean per condition, history, row and group (``control``: the change starts after the origin; ``early``
        and ``late``: progress below / from :data:`PROGRESS_CUT`), and Spearman's rho of each score with the progress over
        the non-control patients (``previous_best`` included in both, for the two scores it has).
    """
    local = cells[cells["condition"].isin(reference["condition"].unique())]
    first = local.drop_duplicates(_PATIENT + ["history"])[_PATIENT + ["history", "control", "progress_at_j0"]]
    stale = first.merge(reference, on=_PATIENT, how="left", validate="many_to_one").assign(row=PREVIOUS_BEST_ROW)
    table = pd.concat([local, stale], ignore_index=True)
    late = table["progress_at_j0"] >= PROGRESS_CUT
    table["group"] = np.where(table["control"], "control", np.where(late, "late", "early"))
    scores = list(PROGRESS_SCORES)
    means = table.groupby(["condition", "history", "row", "group"], sort=False).agg(
        n=("muscle", "size"), **{s: (s, "mean") for s in scores}).reset_index()
    ranks = []
    for key, g in table[~table["control"]].groupby(["condition", "history", "row"], sort=False):
        rho = {s: float(spearmanr(g["progress_at_j0"], g[s])[0]) if g[s].notna().all() else np.nan for s in scores}
        ranks.append({**dict(zip(("condition", "history", "row"), key)), "n": len(g), **rho})
    return means, pd.DataFrame(ranks)


def write_read_tables(cells: pd.DataFrame, channels: Sequence[SessionChannel], tables_dir: str) -> list[str]:
    """Write the summary tables.

    Args:
        cells: Table of ``cell_metrics``, control patients included.
        channels: Channels of the local conditions.
        tables_dir: Output directory.

    Returns:
        Written paths.
    """
    reference, kept = previous_best(channels), cells[~cells["control"]]
    means, ranks = progress_tables(cells, reference)
    tables = {"read_history": history_table(kept), "read_regret": regret_table(kept, reference),
              "read_progress": means, "read_progress_rank": ranks}
    paths = []
    for name, table in tables.items():
        paths.append(os.path.join(tables_dir, f"{name}.csv"))
        table.to_csv(paths[-1], index=False)
    return paths
