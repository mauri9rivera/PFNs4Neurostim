"""SPARC 9 reconstruction tasks (Hyp D, task plan Step 10): one ReconTask per subject x measure x site x frequency.

A synthetic trial table checks the split, the site order, the delivery order of trials, the frequency moving into
``meta`` and the site-count assertion; one test reads the real cervical sessions when they are on disk (102 tasks).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pfns4neurostim.data.bed_tasks_sparc9 import build_sparc9_tasks, tasks_from_trials
from pfns4neurostim.data.external.schema import AxisSpec, BedTrials, from_arrays

ROOT = Path(__file__).resolve().parents[2]
CURRENTS = (0.0, 0.6, 1.2)
WIDTHS = (0.1, 0.8)


def _table(subjects: dict[str, float]) -> BedTrials:
    """Two channels, a 3 x 2 grid per session, one trial per site; ``subjects`` maps subject -> frequency."""
    rows = []
    for s, freq in subjects.items():
        order = 0
        for c in reversed(CURRENTS):                                    # delivery order differs from the site order
            for w in WIDTHS:
                for ch, gain in (("EMG", 1.0), ("CNAP_B", 10.0)):
                    rows.append({"subject": s, "condition": "cervical", "channel": ch, "current": c,
                                 "pulse_width": w, "frequency": freq, "trial": 0, "order": float(order),
                                 "time_s": np.nan, "response": gain * c * w + order * 1e-3})
                order += 1
    axes = (AxisSpec("current", "mA", "Current (mA)"), AxisSpec("pulse_width", "ms", "Pulse width (ms)"),
            AxisSpec("frequency", "Hz", "Frequency (Hz)"))
    return from_arrays("sparc9", "test-cohort", axes, "Response", "mixed", rows)


def test_one_task_per_subject_channel_frequency() -> None:
    tasks = tasks_from_trials(_table({"A": 10.0, "B": 5.0}), ["current", "pulse_width"], expected_sites=6)
    assert [t.task_id for t in tasks] == ["sparc9/cervical/A/CNAP_B/10Hz", "sparc9/cervical/A/EMG/10Hz",
                                          "sparc9/cervical/B/CNAP_B/5Hz", "sparc9/cervical/B/EMG/5Hz"]
    t = tasks[1]
    assert t.axes == ("current", "pulse_width")
    assert t.meta["frequency"] == "10" and t.meta["subject"] == "A" and t.meta["cohort"] == "test-cohort"
    np.testing.assert_array_equal(t.X_sites, [[c, w] for c in CURRENTS for w in WIDTHS])   # lexicographic
    assert all(len(tr) == 1 for tr in t.trials)
    np.testing.assert_allclose(t.targets(), [c * w + o * 1e-3 for c, w, o in
                                             [(c, w, (len(CURRENTS) - 1 - i) * len(WIDTHS) + j)
                                              for i, c in enumerate(CURRENTS) for j, w in enumerate(WIDTHS)]])


def test_channel_filter_and_site_assertion() -> None:
    bt = _table({"A": 10.0})
    tasks = tasks_from_trials(bt, ["current", "pulse_width"], expected_sites=None, channels=["EMG"])
    assert [t.meta["channel"] for t in tasks] == ["EMG"]
    with pytest.raises(ValueError):
        tasks_from_trials(bt, ["current", "pulse_width"], expected_sites=28)
    with pytest.raises(ValueError):
        tasks_from_trials(bt, ["current", "pulse_width"], expected_sites=6, channels=["nope"])
    with pytest.raises(ValueError):
        tasks_from_trials(bt, ["current", "amplitude"], expected_sites=6)


def test_frequency_must_be_constant_within_a_session() -> None:
    bt = _table({"A": 10.0})
    bt.trials.loc[bt.trials.index[0], "frequency"] = 5.0
    with pytest.raises(ValueError):
        tasks_from_trials(bt, ["current", "pulse_width"], expected_sites=None)


@pytest.mark.skipif(not os.path.isdir(ROOT / "data" / "external" / "sparc9" / "raw" / "primary"),
                    reason="SPARC 9 primary files not on disk")
def test_real_cervical_tasks() -> None:
    tasks = build_sparc9_tasks(str(ROOT / "data"), str(ROOT / "configs" / "experiment" /
                                                       "bed_screening_sparc9_cervical.yaml"),
                               ["current", "pulse_width"], 28)
    assert len(tasks) == 102                                             # 17 sessions x 6 measures (README)
    assert sorted({t.meta["frequency"] for t in tasks}) == ["10", "5"]
    assert all(t.n_sites == 28 and t.n_trials().max() == 1 for t in tasks)
    assert len({t.task_id for t in tasks}) == 102
