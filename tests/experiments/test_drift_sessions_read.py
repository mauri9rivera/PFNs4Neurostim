"""Summary tables of the synthetic drift benchmark v2 (Hyp E, Step 18), on small hand-made scores."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.experiments import drift_sessions_read as read

ROWS = (read.REFERENCE_ROW, "gp_drift_latest")
#: Regret per patient of each row at history 2; the 4th patient is a control.
REGRET = {read.REFERENCE_ROW: [0.0, 0.2, 0.4, 0.0], "gp_drift_latest": [0.0, 0.0, 0.0, 0.0]}
#: Expected CRPS at history 2 relative to history 0.
RATIO = {read.REFERENCE_ROW: 0.5, "gp_drift_latest": 0.8}
PROGRESS = [0.1, 0.5, 0.9, 0.0]


@pytest.fixture
def cells() -> pd.DataFrame:
    """Four patients (one control) of a global and a local condition, histories 0 and 2, two model rows."""
    rows = []
    for cond in ("null", "swap"):
        for p, progress in enumerate(PROGRESS):
            for h in (0, 2):
                for row in ROWS:
                    local = cond == "swap"
                    rows.append({"condition": cond, "muscle": f"draw{p:02d}", "history": h, "row": row,
                                 "control": local and p == 3, "progress_at_j0": progress if local else np.nan,
                                 "exp_crps_vs_h0": RATIO[row] if h else 1.0, "exp_crps_rel": progress,
                                 "map_rmse_rel": 1.0 - progress, "coverage80": 0.75, "regret_true": REGRET[row][p]})
    return pd.DataFrame(rows)


@pytest.fixture
def reference() -> pd.DataFrame:
    return pd.DataFrame({"condition": "swap", "muscle": [f"draw{p:02d}" for p in range(4)],
                         "regret_true": [0.0, 0.5, 1.0, 0.0], "map_rmse_rel": [0.1, 0.2, 0.3, 0.0]})


def test_previous_best_reads_the_map_at_the_onset() -> None:
    truth = np.tile([3.0, 1.0, 2.0], (2, 5, 1))                                 # [S, J, E]
    truth[1, 3:] = [2.0, 1.0, 5.0]                                              # new map from t = 8 on
    ch = SimpleNamespace(condition="swap", muscle="draw00", implant="i", onset=7.4, truth=truth, target_session=1, origin=4)
    r = read.previous_best([ch]).iloc[0]
    assert r["regret_true"] == pytest.approx(0.75) and r["map_rmse_rel"] > 0.0       # floor(7.4) = 7, still the old map
    ch.onset = 6.4
    r = read.previous_best([ch]).iloc[0]
    assert r["regret_true"] == pytest.approx(0.75)                              # (5 - 2) / (5 - 1)
    assert r["map_rmse_rel"] == pytest.approx(np.sqrt((1.0 + 9.0) / 3.0) / 4.0)
    ch.onset = np.nan
    with pytest.raises(ValueError, match="no target event"):
        read.previous_best([ch])


def test_history_table(cells: pd.DataFrame) -> None:
    t = read.history_table(cells[~cells["control"]]).set_index(["condition", "row"])
    assert set(t["history"]) == {2} and t.loc[("swap", ROWS[1]), "n"] == 3
    gp = t.loc[("null", "gp_drift_latest")]
    assert gp["ratio"] == pytest.approx(0.8) and gp["reference_vs_row"] == pytest.approx(0.5 / 0.8)
    assert gp["n_reference_gains_more"] == gp["n"] == 4


def test_regret_table(cells: pd.DataFrame, reference: pd.DataFrame) -> None:
    t = read.regret_table(cells[~cells["control"]], reference)
    assert set(t["condition"]) == {"swap"}
    t = t[t["history"] == 2].set_index("row")
    assert t.loc[ROWS[0], "regret"] == pytest.approx(0.2) and t.loc[ROWS[0], "n_best"] == 1
    assert t.loc[ROWS[1], "reference_minus_row"] == pytest.approx(0.2)
    assert t.loc[read.PREVIOUS_BEST_ROW, "regret"] == pytest.approx(0.5)
    assert t.loc[read.PREVIOUS_BEST_ROW, "reference_minus_row"] == pytest.approx(-0.3)
    with pytest.raises(ValueError, match="previous-best"):
        read.regret_table(cells[~cells["control"]], reference.iloc[1:])


def test_a_missing_forecast_is_refused(cells: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="misses a patient"):
        read.history_table(cells.drop(index=cells[(cells["history"] == 2)].index[0]))


def test_progress_tables(cells: pd.DataFrame, reference: pd.DataFrame) -> None:
    means, ranks = read.progress_tables(cells, reference)
    m = means[means["history"] == 2].set_index(["row", "group"])
    assert m.loc[(ROWS[0], "late"), "n"] == 2 and m.loc[(ROWS[0], "early"), "n"] == 1             # 0.5 counts as late
    assert m.loc[(ROWS[0], "control"), "n"] == 1
    assert m.loc[(ROWS[0], "late"), "regret_true"] == pytest.approx(0.3)
    assert m.loc[(read.PREVIOUS_BEST_ROW, "late"), "regret_true"] == pytest.approx(0.75)
    r = ranks[ranks["history"] == 2].set_index("row")
    assert r.loc[ROWS[0], "n"] == 3
    assert r.loc[ROWS[0], "exp_crps_rel"] == pytest.approx(1.0) and r.loc[ROWS[0], "map_rmse_rel"] == pytest.approx(-1.0)
    assert np.isnan(r.loc[read.PREVIOUS_BEST_ROW, "coverage80"])
