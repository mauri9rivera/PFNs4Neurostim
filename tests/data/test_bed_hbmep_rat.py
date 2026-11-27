"""hbMEP rat SCS loader: sweep selection, position encoding, validity filter and the cohort stamp.

The synthetic CSV mimics the columns the loader reads, with known responses. One test reads the real file and
skips where it is absent (as on CI).
"""
from __future__ import annotations

import hashlib
import os
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.data.external import registry
from pfns4neurostim.data.external.fetch import STAMP_HEX_CHARS, raw_dir
from pfns4neurostim.data.loaders import bed_hbmep_rat as hb

REAL_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
MUSCLES = ["LBiceps", "LFCR"]
AMPLITUDES = [10, 20, 30]
#: position label -> (channel1 segment, laterality, channel2 segment, laterality); NaN = unused contact.
POSITIONS = {"-C5L": (np.nan, np.nan, "C5", "L"), "C5M-C5L": ("C5", "M", "C5", "L"),
             "C5L-C6L": ("C5", "L", "C6", "L"), "C6M-C7L": ("C6", "M", "C7", "L")}
N_BIPOLAR = 3
SHAM_ROWS = 4


def _frame(subjects: tuple[str, ...] = ("r1", "r2")) -> pd.DataFrame:
    """Per rat: a zero-amplitude 1.0 ms block, then ascending amplitude steps with every position once per step."""
    rows: list[dict[str, Any]] = []
    for s in subjects:
        t = 0.0
        specs = [(0, 1.0, "C5M-C5L")] * SHAM_ROWS + [(a, 0.4, p) for a in AMPLITUDES for p in POSITIONS]
        for amp, dur, pos in specs:
            t += 2.0
            s1, l1, s2, l2 = POSITIONS[pos]
            rows.append({"participant": s, "pulse_amplitude": amp, "pulse_duration": dur, "time_pulse": t,
                         "enabled": 1, "channel_failA": 0, "channel_failB": 0, "channel_fail_comb": 0,
                         "channel1_segment": s1, "channel1_laterality": l1, "channel2_segment": s2,
                         "channel2_laterality": l2, "compound_position": pos,
                         "LBiceps": amp * 0.01 + 0.1, "LFCR": amp * 0.02 + 0.2, "RBiceps": 99.0})
    return pd.DataFrame(rows)


def _write(root: Any, df: pd.DataFrame) -> str:
    path = os.path.join(raw_dir(str(root), hb._SOURCE_ID, hb._STAGE), hb._RAW_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _load(root: Any, subjects: list[str] | None = None, muscles: list[str] | None = None,
          configuration: str = "bipolar"):
    return hb.load_hbmep_rat(str(root), subjects or ["r1", "r2"], muscles or MUSCLES, 0.4, configuration)


def test_bipolar_task_orientation_and_known_values(tmp_path: Any) -> None:
    _write(tmp_path, _frame())
    bt = _load(tmp_path)
    t = bt.trials
    assert len(t) == 2 * len(AMPLITUDES) * N_BIPOLAR * len(MUSCLES)
    assert sorted(t["channel"].unique()) == sorted(MUSCLES)                 # RBiceps (off-target) is not a channel
    assert bt.axis_names == ["amplitude", "segment"] and bt.notes["rows_other_configuration"] == 2 * len(AMPLITUDES)
    assert bt.notes["rows_dropped_pulse_duration"] == 2 * SHAM_ROWS and bt.notes["rows_dropped_invalid"] == 0
    assert (t["trial"] == 0).all()                                          # one trial per site
    points = set(zip(t["condition"], t["segment"]))
    assert points == {("mediolateral", 5.0), ("rostrocaudal lateral", 5.0), ("diagonal", 6.0)}
    row = t[(t["subject"] == "r1") & (t["channel"] == "LFCR") & (t["amplitude"] == 20) & (t["condition"] == "diagonal")]
    assert row["response"].item() == pytest.approx(0.6)


def test_monopolar_task_axes(tmp_path: Any) -> None:
    _write(tmp_path, _frame())
    bt = _load(tmp_path, configuration="monopolar")
    t = bt.trials
    assert bt.axis_names == ["amplitude", "segment", "laterality"] and set(t["condition"]) == {"monopolar"}
    assert set(zip(t["segment"], t["laterality"])) == {(5.0, 1.0)}
    with pytest.raises(ValueError, match="configuration"):
        _load(tmp_path, configuration="tripolar")


def test_order_and_time_follow_delivery(tmp_path: Any) -> None:
    _write(tmp_path, _frame())
    t = _load(tmp_path).trials
    one = t[(t["subject"] == "r2") & (t["channel"] == "LBiceps")].sort_values("order")
    every = list(range(len(AMPLITUDES) * len(POSITIONS)))                   # delivery index over both kinds
    assert set(one["order"]) <= set(every) and len(one) == len(AMPLITUDES) * N_BIPOLAR   # sham rows do not count
    assert (np.diff(one["time_s"]) > 0).all() and (np.diff(one["amplitude"]) >= 0).all()


def test_invalid_rows_are_dropped_and_counted(tmp_path: Any) -> None:
    df = _frame()
    df.loc[df.index[SHAM_ROWS], "enabled"] = 0
    df.loc[df.index[SHAM_ROWS + 1], "channel_failB"] = 1
    _write(tmp_path, df)
    bt = _load(tmp_path)
    assert bt.notes["rows_dropped_invalid"] == 2
    assert len(bt.trials) == (2 * len(AMPLITUDES) * N_BIPOLAR - 1) * len(MUSCLES)   # one monopolar, one bipolar row


def test_subject_selection(tmp_path: Any) -> None:
    _write(tmp_path, _frame())
    assert set(_load(tmp_path, subjects=["r2"]).trials["subject"]) == {"r2"}


@pytest.mark.parametrize("kwargs", [{"subjects": ["nope"]}, {"muscles": ["LBiceps", "Gill"]}])
def test_unknown_subject_or_muscle_raises(tmp_path: Any, kwargs: dict[str, list[str]]) -> None:
    _write(tmp_path, _frame())
    with pytest.raises(ValueError, match="unknown"):
        _load(tmp_path, **kwargs)


def test_unknown_contact_code_raises(tmp_path: Any) -> None:
    df = _frame()
    df.loc[df["compound_position"] == "C5M-C5L", "channel1_laterality"] = "X"
    _write(tmp_path, df)
    with pytest.raises(ValueError, match="unknown segment or laterality"):
        _load(tmp_path)


def test_positions_with_the_same_contacts_raise(tmp_path: Any) -> None:
    df = _frame()
    clash = df[df["compound_position"] == "-C5L"].copy()
    clash["compound_position"] = "-C5L-bis"                                   # same contacts, another label
    _write(tmp_path, pd.concat([df, clash], ignore_index=True))
    with pytest.raises(ValueError, match="share a"):
        _load(tmp_path, configuration="monopolar")


def test_cohort_stamp_names_file_and_hash(tmp_path: Any) -> None:
    path = _write(tmp_path, _frame())
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    assert _load(tmp_path).cohort == f"rat_scs.csv@sha256:{digest[:STAMP_HEX_CHARS]}"


def test_registry_dispatch(tmp_path: Any) -> None:
    _write(tmp_path, _frame())
    bt = registry.load("hbmep_rat", data_root=str(tmp_path), subjects=["r1"], muscles=MUSCLES, pulse_duration_ms=0.4,
                       configuration="monopolar")
    assert bt.source_id == "hbmep_rat"


def test_real_file_counts() -> None:
    if not os.path.isfile(os.path.join(raw_dir(REAL_ROOT, hb._SOURCE_ID, hb._STAGE), hb._RAW_FILE)):
        pytest.skip("data/external/hbmep_rat not available")
    muscles = ["LBiceps", "LFCR", "LECR", "LTriceps", "LADM", "LDeltoid"]
    subjects = [f"amap0{i}" for i in range(1, 9)]
    mono = hb.load_hbmep_rat(REAL_ROOT, subjects, muscles, 0.4, "monopolar")
    bi = hb.load_hbmep_rat(REAL_ROOT, subjects, muscles, 0.4, "bipolar")
    assert mono.cohort.startswith("rat_scs.csv@sha256:7e2fb091") and mono.notes["rows_dropped_pulse_duration"] == 160
    assert len(mono.trials) + len(bi.trials) == 7516 * len(muscles)
    assert set(bi.trials["condition"]) == {"rostrocaudal medial", "rostrocaudal lateral", "mediolateral", "diagonal"}
    for bt in (mono, bi):
        assert bt.trials["subject"].nunique() == 8 and (bt.trials["trial"] == 0).all()
    per_rat = mono.trials.groupby("subject")["amplitude"].nunique()
    assert per_rat.min() == 50 and per_rat.max() == 51
