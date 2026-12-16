"""Paired ELPD in the hbMEP-paper style (``analysis/bed_elpd.py``), checked against hand-computed numbers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.analysis.bed_elpd import elpd_by_system, paired_elpd

# Four (task, rep) cells; per-cell lpd_mean of A, B, C at t = 10 (hand-computed statistics below).
CELLS = [("t1", 0), ("t1", 1), ("t2", 0), ("t2", 1)]
VALUES_T10 = {"A": [1.0, 2.0, 3.0, 4.0], "B": [0.0, 1.0, 3.0, 5.0], "C": [0.0, 0.0, 0.0, 0.0]}
VALUES_T20 = {"A": [2.0, 2.0, 2.0, 2.0], "B": [3.0, 3.0, 3.0, 3.0], "C": [0.0, 1.0, 0.0, 1.0]}


def _frame(values: dict[str, list[float]], t: int, frac: float, group: str = "same", design: str = "random"
           ) -> pd.DataFrame:
    rows = []
    for recon, vals in values.items():
        for (task, rep), v in zip(CELLS, vals):
            rows.append({"group": group, "frac": frac, "t": t, "task_id": task, "rep": rep, "design_label": design,
                         "reconstructor": recon, "lpd_mean": v})
    return pd.DataFrame(rows)


@pytest.fixture
def elpd() -> pd.DataFrame:
    return pd.concat([_frame(VALUES_T10, 10, 0.5), _frame(VALUES_T20, 20, 1.0)], ignore_index=True)


def _row(table: pd.DataFrame, recon: str) -> pd.Series:
    return table[table["reconstructor"] == recon].iloc[0]


def test_mean_sem_and_paired_difference_from_the_best_match_hand_computation(elpd: pd.DataFrame) -> None:
    table = paired_elpd(elpd, rows=["A", "B", "C"], snapshots=[10])
    a, b, c = (_row(table, r) for r in "ABC")
    # means: A 2.5, B 2.25, C 0; SEM = SD(ddof 1) / 2: A sqrt(5/3)/2, B sqrt(14.75/3)/2, C 0
    assert (a["mean"], b["mean"], c["mean"]) == pytest.approx((2.5, 2.25, 0.0))
    assert (a["sem"], b["sem"], c["sem"]) == pytest.approx((np.sqrt(5 / 3) / 2, np.sqrt(14.75 / 3) / 2, 0.0))
    assert a["best"] and not b["best"] and not c["best"]
    # best minus model: A-A = 0; A-B = [1, 1, 0, -1] (mean 0.25, SD sqrt(2.75/3)); A-C = [1, 2, 3, 4] (mean 2.5, SD sqrt(5/3))
    assert (a["delta"], b["delta"], c["delta"]) == pytest.approx((0.0, 0.25, 2.5))
    assert (a["delta_sem"], b["delta_sem"], c["delta_sem"]) == pytest.approx(
        (0.0, np.sqrt(2.75 / 3) / 2, np.sqrt(5 / 3) / 2))
    assert (a["n"], b["n"], c["n"]) == (4, 4, 4)


def test_clearly_worse_needs_the_difference_to_reach_three_standard_errors(elpd: pd.DataFrame) -> None:
    table = paired_elpd(elpd, rows=["A", "B", "C"], snapshots=[10])
    assert table["clearly_worse"].tolist() == [False, False, True]          # B: 0.25 < 3 x 0.479; C: 2.5 >= 3 x 0.645
    looser = paired_elpd(elpd, rows=["A", "B", "C"], snapshots=[10], n_sem=0.5)
    assert looser["clearly_worse"].tolist() == [False, True, True]          # B: 0.25 >= 0.5 x 0.479 = 0.239
    tighter = paired_elpd(elpd, rows=["A", "B", "C"], snapshots=[10], n_sem=0.6)
    assert tighter["clearly_worse"].tolist() == [False, False, True]        # B: 0.25 < 0.6 x 0.479 = 0.287
    never_self = paired_elpd(elpd, rows=["A", "B", "C"], snapshots=[10], n_sem=1e-6)
    assert never_self["clearly_worse"].tolist() == [False, True, True]      # the best is never "worse than itself"


def test_the_best_model_can_change_between_snapshots_and_the_sign_is_best_minus_model(elpd: pd.DataFrame) -> None:
    table = paired_elpd(elpd, rows=["A", "B", "C"], snapshots=[10, 20])
    late = table[table["snapshot"] == 20]
    assert late.set_index("reconstructor")["best"].to_dict() == {"A": False, "B": True, "C": False}
    # best B = 3 everywhere: B - A = 1 on every cell (SD 0), B - C = [3, 2, 3, 2]
    assert late.set_index("reconstructor")["delta"].to_dict() == pytest.approx({"A": 1.0, "B": 0.0, "C": 2.5})
    assert _row(late, "A")["delta_sem"] == pytest.approx(0.0)
    assert _row(late, "A")["clearly_worse"]                                   # delta > 0 and 1 >= 3 x 0


def test_rows_are_returned_in_the_requested_order_and_unlisted_models_do_not_take_part(elpd: pd.DataFrame) -> None:
    table = paired_elpd(elpd, rows=["C", "A"], snapshots=[10])
    assert table["reconstructor"].tolist() == ["C", "A"]
    assert _row(table, "A")["best"]                                           # B is not a row, so it cannot be the best
    assert _row(table, "C")["delta"] == pytest.approx(2.5)


def test_snapshot_can_be_named_by_fraction(elpd: pd.DataFrame) -> None:
    table = paired_elpd(elpd, rows=["A", "B"], snapshots=[0.5], snapshot_key="frac")
    assert table["t"].tolist() == [10, 10] and table["frac"].tolist() == [0.5, 0.5]


def test_only_cells_shared_by_every_row_are_used() -> None:
    frame = _frame(VALUES_T10, 10, 0.5)
    frame = frame[~((frame["reconstructor"] == "C") & (frame["task_id"] == "t2") & (frame["rep"] == 1))]
    table = paired_elpd(frame, rows=["A", "B", "C"], snapshots=[10])
    assert table["n"].tolist() == [3, 3, 3]
    # A on the three shared cells [1, 2, 3]: mean 2; the dropped cell (A = 4) does not count
    assert _row(table, "A")["mean"] == pytest.approx(2.0)


def test_the_group_filter_keeps_own_design_rows_out_of_a_random_design_comparison(elpd: pd.DataFrame) -> None:
    own = _frame({"A": [10.0] * 4, "B": [10.0] * 4}, 10, 0.5, group="own", design="max_variance:A")
    table = paired_elpd(pd.concat([elpd, own], ignore_index=True), rows=["A", "B"], snapshots=[10])
    assert _row(table, "A")["mean"] == pytest.approx(2.5)


def test_a_missing_snapshot_or_reconstructor_fails_clearly(elpd: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="t=8"):
        paired_elpd(elpd, rows=["A", "B"], snapshots=[8])
    with pytest.raises(ValueError, match="reconstructor"):
        paired_elpd(elpd, rows=["A", "Z"], snapshots=[10])
    with pytest.raises(ValueError, match="group 'own'"):
        paired_elpd(elpd, rows=["A", "B"], snapshots=[10], group="own")


def test_a_non_finite_value_is_never_swallowed(elpd: pd.DataFrame) -> None:
    elpd.loc[0, "lpd_mean"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        paired_elpd(elpd, rows=["A", "B"], snapshots=[10])


def test_a_model_on_two_designs_of_one_group_is_ambiguous(elpd: pd.DataFrame) -> None:
    extra = _frame({"A": [1.0] * 4}, 10, 0.5, design="other")
    with pytest.raises(ValueError, match="several designs"):
        paired_elpd(pd.concat([elpd, extra], ignore_index=True), rows=["A", "B"], snapshots=[10])


@pytest.mark.parametrize("kwargs", [{"snapshot_key": "step"}, {"n_sem": 0.0}, {"rows": []}])
def test_bad_arguments_raise(elpd: pd.DataFrame, kwargs: dict[str, object]) -> None:
    args: dict[str, object] = {"rows": ["A", "B"], "snapshots": [10], **kwargs}
    with pytest.raises(ValueError):
        paired_elpd(elpd, **args)  # type: ignore[arg-type]


def test_fewer_than_two_shared_cells_raise() -> None:
    frame = _frame(VALUES_T10, 10, 0.5)
    frame = frame[frame["task_id"] == "t1"].iloc[:1]
    with pytest.raises(ValueError, match="fewer than two"):
        paired_elpd(frame, rows=["A"], snapshots=[10])


def test_elpd_by_system_keeps_designs_of_one_model_apart_and_matches_hand_computation() -> None:
    table = pd.concat([_frame({"A": VALUES_T10["A"]}, 10, 0.5), _frame({"A": VALUES_T10["B"]}, 10, 0.5, "own", "eig:A"),
                       _frame({"A": VALUES_T10["C"]}, 10, 0.5, "own", "imse:A")], ignore_index=True)
    systems = pd.DataFrame({"reconstructor": ["A", "A"], "design_label": ["eig:A", "random"]})
    out = elpd_by_system(table, systems, [0.5])
    assert out["design_label"].tolist() == ["eig:A", "random"] and out["n"].tolist() == [4, 4]
    assert out["mean"].tolist() == pytest.approx([2.25, 2.5])
    assert out["sem"].tolist() == pytest.approx([np.sqrt(14.75 / 3) / 2, np.sqrt(5 / 3) / 2])


def test_elpd_by_system_fails_on_an_absent_system_or_snapshot_and_on_repeated_cells(elpd: pd.DataFrame) -> None:
    absent = pd.DataFrame({"reconstructor": ["A"], "design_label": ["eig:A"]})
    present = pd.DataFrame({"reconstructor": ["A"], "design_label": ["random"]})
    with pytest.raises(ValueError, match="0 cell"):
        elpd_by_system(elpd, absent, [0.5])
    with pytest.raises(ValueError, match="0 cell"):
        elpd_by_system(elpd, present, [0.25])
    with pytest.raises(ValueError, match="repeated"):
        elpd_by_system(pd.concat([elpd, elpd]), present, [0.5])
