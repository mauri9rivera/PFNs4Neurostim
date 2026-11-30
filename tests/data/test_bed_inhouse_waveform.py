"""Tests for the in-house 7 x 7 x 7 x 10 waveform loader (``data/loaders/bed_inhouse_waveform.py``).

The pulse-count rule needs no data; the loader tests read ``data/5d_waveform/rCer1.5`` and skip where it is absent.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import scipy.io

from pfns4neurostim.data.external import registry
from pfns4neurostim.data.loaders import bed_inhouse_waveform as inhouse
from pfns4neurostim.data.loaders import rat_5d
from pfns4neurostim.data.waveform import pulse_count

DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
SUBJECT = "rCer1.5"
MAT = os.path.join(DATA_ROOT, "5d_waveform", SUBJECT, "7x7x7x10_raw", inhouse.MAT_NAME)


def test_pulse_count_rule() -> None:
    f = np.array([25.0, 25.0, 25.0, 100.0, 500.0, 300.0])
    d = np.array([20.0, 40.0, 100.0, 20.0, 250.0, 150.0])
    # 0.5 -> 1, 1 -> 2, 2.5 -> 3, 2 -> 3, 125 -> 126, 45 -> 46 (a pulse at t = 0, then one per whole period).
    np.testing.assert_array_equal(pulse_count(f, d), [1.0, 2.0, 3.0, 3.0, 126.0, 46.0])


def test_registered_under_its_source_id() -> None:
    assert "inhouse_7x7x7x10" in registry.LOADERS


@pytest.fixture(scope="module")
def raw() -> dict:
    if not os.path.isfile(MAT):
        pytest.skip("data/5d_waveform/rCer1.5 not available")
    return scipy.io.loadmat(MAT)


def test_loader_matches_the_file(raw: dict) -> None:
    bt = inhouse.load_inhouse_7x7x7x10(DATA_ROOT, SUBJECT, metric=0)
    df = bt.trials
    valid = np.asarray(raw["valid_own"]) == 1                                   # [E, C, R]
    usable = np.asarray(raw["flag_valid_emg"]).ravel().astype(bool)
    names = rat_5d.SUBJECTS[0].emg_names
    assert bt.source_id == "inhouse_7x7x7x10" and bt.cohort == inhouse.COHORT
    assert sorted(df["channel"].unique()) == sorted(n for n, u in zip(names, usable) if u)
    assert df["condition"].nunique() == 1
    for e, name in enumerate(names):
        assert (df["channel"] == name).sum() == int(valid[e].sum())             # only valid_own == 1 kept
    sites = df.drop_duplicates(subset=["channel", *bt.axis_names])
    assert sites.groupby("channel").size().eq(343).all()                         # full 7 x 7 x 7 per channel
    # One trial traced back to the raw array: emg_response is [R, E, C, M], valid_own is [E, C, R].
    e, c = 2, 100
    r = int(np.flatnonzero(valid[e, c])[0])
    pw, f, d = np.round(raw["stim_combinations"][c, :3], 3)
    row = df[(df["channel"] == names[e]) & (df["pulse_width"] == pw) & (df["frequency"] == f)
             & (df["train_duration"] == d) & (df["trial"] == r)]
    assert len(row) == 1
    assert row["response"].iloc[0] == raw["emg_response"][r, e, c, 0]


def test_loader_rejects_a_bad_metric_and_subject(raw: dict) -> None:
    with pytest.raises(ValueError, match="metric"):
        inhouse.load_inhouse_7x7x7x10(DATA_ROOT, SUBJECT, metric=len(inhouse.METRIC_NAMES))
    with pytest.raises(FileNotFoundError):
        inhouse.load_inhouse_7x7x7x10(DATA_ROOT, "no_such_rat", metric=0)
