"""hbMEP human TMS reconstruction tasks: grouping by level and delivery order, and the counts on the real file."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.data.bed_tasks_hbmep_tms import build_hbmep_tms_from_screening, build_hbmep_tms_tasks
from pfns4neurostim.data.loaders.bed_hbmep_tms import load_hbmep_tms

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
_DATA = os.environ.get("PFNS4NEUROSTIM_DATA", os.path.join(_ROOT, "data"))
_FILE = os.path.join(_DATA, "external", "hbmep_human", "raw", "primary", "human_tms.csv")


def _write(root: str, ix: list[int]) -> None:
    folder = os.path.join(root, "external", "hbmep_human", "raw", "primary")
    os.makedirs(folder)
    pd.DataFrame({"participant": "P1", "participant_condition": "SCI", "case_invalid": [0, 0, 0, 1], "ix": ix,
                  "TMSInt": [40.0, 0.0, 40.0, 40.0], "PKPK_APB": [2.0, 0.1, 1.0, 9.0]}).to_csv(
        os.path.join(folder, "human_tms.csv"), index=False)


def test_levels_and_delivery_order(tmp_path: object) -> None:
    _write(str(tmp_path), [3, 2, 1, 4])
    (task,) = build_hbmep_tms_tasks(load_hbmep_tms(str(tmp_path), muscles=["APB"]))
    assert task.task_id == "hbmep_tms/SCI/P1/APB"
    assert task.X_sites[:, 0].tolist() == [0.0, 40.0]
    assert task.trials[1].tolist() == [1.0, 2.0]              # ix order; the invalid pulse is gone
    assert np.allclose(task.targets(), [0.1, 1.5])


def test_bad_input_raises(tmp_path: object) -> None:
    _write(str(tmp_path), [1, 1, 2, 3])
    with pytest.raises(ValueError, match="repeats"):
        load_hbmep_tms(str(tmp_path), muscles=["APB"])
    with pytest.raises(ValueError, match="unknown"):
        load_hbmep_tms(str(tmp_path), muscles=["Soleus"])


@pytest.mark.skipif(not os.path.isfile(_FILE), reason="hbMEP human file not downloaded")
def test_real_task_counts() -> None:
    tasks = build_hbmep_tms_from_screening(_DATA, os.path.join(_ROOT, "configs", "experiment", "bed_screening_hbmep_tms.yaml"))
    assert len(tasks) == len({t.task_id for t in tasks}) == 162
    assert sum(int(t.meta["n_pulses"]) for t in tasks) == 1843 * 6
    assert all(t.X_sites[0, 0] == 0.0 and len(t.trials[0]) == 7 for t in tasks)
