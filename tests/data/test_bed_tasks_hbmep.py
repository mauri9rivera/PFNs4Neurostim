"""hbMEP rat reconstruction tasks: site names, and the task counts of the README on the real file (skipped if absent)."""
from __future__ import annotations

import os

import numpy as np
import pytest

from pfns4neurostim.data.bed_tasks_hbmep import build_hbmep_from_screening, hbmep_site

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
_DATA = os.path.join(_ROOT, "data")
_HAS_FILE = os.path.isdir(os.path.join(_DATA, "external", "hbmep_rat"))


def test_site_names() -> None:
    assert hbmep_site("monopolar", {"segment": 6.0, "laterality": 1.0}) == "C6_lat"
    assert hbmep_site("monopolar", {"segment": 5.0, "laterality": 0.0}) == "C5_med"
    assert hbmep_site("rostrocaudal medial", {"segment": 7.0}) == "rostrocaudal-medial_C7"
    with pytest.raises(ValueError):
        hbmep_site("monopolar", {"segment": 5.0, "laterality": 2.0})


@pytest.mark.skipif(not _HAS_FILE, reason="hbMEP rat file not downloaded")
@pytest.mark.parametrize("configuration, n_tasks", [("monopolar", 360), ("bipolar", 540)])
def test_real_task_counts(configuration: str, n_tasks: int) -> None:
    cfg = os.path.join(_ROOT, "configs", "experiment", f"bed_screening_hbmep_rat_{configuration}.yaml")
    tasks = build_hbmep_from_screening(_DATA, cfg)
    assert len(tasks) == n_tasks
    assert len({t.task_id for t in tasks}) == n_tasks
    for t in tasks:
        assert t.axes == ("amplitude",)
        assert 50 <= t.n_sites <= 51
        assert np.all(np.diff(t.X_sites[:, 0]) > 0)                      # ascending, one site per amplitude
        assert np.all(t.n_trials() == 1)                                 # one pulse per (rat, site, amplitude)
        assert t.meta["cohort"]


@pytest.mark.skipif(not _HAS_FILE, reason="hbMEP rat file not downloaded")
def test_noise_block_restores_the_papers_pulse_count() -> None:
    tasks = [t for c in ("monopolar", "bipolar") for t in build_hbmep_from_screening(
        _DATA, os.path.join(_ROOT, "configs", "experiment", f"bed_screening_hbmep_rat_{c}.yaml"), include_noise_block=True)]
    assert len(tasks) == 900 and sum(int(t.n_trials().sum()) for t in tasks) == 46056      # Tyagi et al. 2025, Fig. 3e
