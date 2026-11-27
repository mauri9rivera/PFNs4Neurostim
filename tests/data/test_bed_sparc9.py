"""SPARC 9 BED loader: session discovery on the real downloaded metadata, and the ``.mat`` parsing and the full
load on synthetic MATLAB v7.3 files written with ``h5py``. No network."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.data.external import registry
from pfns4neurostim.data.external.fetch import long_path
from pfns4neurostim.data.loaders import bed_sparc9 as sp

_ROOT = Path(__file__).resolve().parents[2]
_REAL_META = _ROOT / "data" / "external" / "sparc9" / "raw" / "metadata"

FIELDS = {"current": "Ist_mat", "pulse_width": "tst_mat", "delivery_current": "Ist", "delivery_pulse_width": "tst",
          "responses": {"CNAP": "AUCmat_Ab", "EMG": "Vemg_mV_mat"}}
CUR, PW = (0.0, 0.6, 1.2), (0.1, 0.2)                                        # 3 x 2 surface
GROUP = "10 Hz Cervical VNS Parameter Sweep"
HOTSPOT = "10 Hz Hotspot GES Parameter Sweep"
SUBJECT = "A1_10Hz_LcVNS"
HOT_SUBJECT = "B1_10Hz_GastricStim"
PATTERN = r"^(?P<frequency>[0-9.]+) Hz (?P<site>.+)$"
SITE_NAMES = {"Cervical VNS": "cervical", "Hotspot GES": "hotspot"}


@pytest.mark.skipif(not (_REAL_META / "manifest.json").is_file(), reason="sparc9 metadata stage not downloaded")
def test_discovery_on_real_metadata() -> None:
    sessions = sp.discover_sessions(str(_REAL_META))
    assert len(sessions) == 48 and len({s.id for s in sessions}) == 48
    assert len({s.subject for s in sessions}) == 35
    counts = pd.Series([s.group for s in sessions]).value_counts().to_dict()
    assert counts == {"10 Hz Left Cervical VNS": 12, "10 Hz Ventral Gastric Branch VNS": 5,
                      "5 Hz Left Cervical VNS": 5, "10 Hz Ventral IMAIGLE Hotspot GES": 26}
    assert {s.site for s in sessions if "Hotspot" in s.group} == {"AntStim_ParPyl", "FSStim_ParGC"}
    folder_quirk = [s for s in sessions if s.subject == "SA2p1_3_SPARC_10Hz_LcVNS"]       # folder says LcVNS_10Hz
    assert len(folder_quirk) == 1 and set(folder_quirk[0].files) == {"derivatives", "ephys"}


def _surfaces(scale: float = 1.0) -> dict[str, np.ndarray]:
    """Variables of a derived file in HDF5 axis order: [I, P] surfaces and a delivery sequence (reverse cell order)."""
    cur, pw = np.meshgrid(CUR, PW, indexing="ij")                               # [3, 2] each
    resp = scale * np.arange(6.0).reshape(3, 2)                                 # [3, 2]
    return {"Ist_mat": cur, "tst_mat": pw, "AUCmat_Ab": resp, "Vemg_mV_mat": 2 * resp,
            "Ist": cur.ravel()[::-1][None, :], "tst": pw.ravel()[::-1][None, :]}


def _write_session(path: Path, variables: dict[str, np.ndarray]) -> None:
    path = Path(long_path(str(path)))                  # the pytest tmp dir plus the repository paths pass MAX_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as h5:
        for k, v in variables.items():
            h5[k] = v


def _tree(tmp_path: Path) -> str:
    """A fake dataset: one cervical session and one hotspot session, metadata + primary stage (derived files only)."""
    raw = tmp_path / "external" / "sparc9" / "raw"
    cervical = f"files/primary/{GROUP}/sub-{SUBJECT}"
    hot = f"files/primary/{HOTSPOT}/sub-{HOT_SUBJECT}/ses-B1_10Hz_AntStim_ParPyl"
    files = [{"path": f"{base}/{kind}/{stem}_{suffix}_data.mat"} for base, stem in
             ((cervical, SUBJECT), (hot, "B1_10Hz_AntStim_ParPyl"))
             for kind, suffix in (("derivatives", "derived"), ("ephys", "ephys"))]
    (raw / "metadata" / "metadata" / "records").mkdir(parents=True)
    (raw / "metadata" / "manifest.json").write_text(json.dumps({"files": files + [{"path": "files/README"}]}))
    pd.DataFrame({"localId": [f"sub-{SUBJECT}", f"sub-{HOT_SUBJECT}"]}).to_csv(
        raw / "metadata" / "metadata" / "records" / "subject.csv", index=False)
    _write_session(raw / "primary" / f"{cervical}/derivatives/{SUBJECT}_derived_data.mat", _surfaces())
    _write_session(raw / "primary" / f"{hot}/derivatives/B1_10Hz_AntStim_ParPyl_derived_data.mat", _surfaces(10.0))
    return str(tmp_path)


def _args(**over: Any) -> dict[str, Any]:
    base = dict(fields=FIELDS, response_name="R", response_unit="u", current_unit="mA", pulse_width_unit="ms",
                frequency_unit="Hz", group_pattern=PATTERN, site_names=SITE_NAMES, stage="primary", groups=None,
                sessions=None)
    base.update(over)
    return base


def test_load_surfaces_order_and_filters(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    bt = registry.load("sparc9", data_root=root, **_args())
    assert bt.cohort == sp.COHORT and bt.axis_names == ["current", "pulse_width", "frequency"]
    assert bt.axis("frequency").unit == "Hz" and bt.axis("frequency").levels is None
    df = bt.trials
    assert set(df["channel"]) == {"CNAP", "EMG"} and len(df) == 2 * 2 * 6 and (df["trial"] == 0).all()
    assert set(df["condition"]) == {"cervical", "hotspot / AntStim_ParPyl"}          # condition = site, not frequency
    assert set(df["frequency"]) == {10.0}                                           # parsed from "10 Hz ..."
    cer = df[(df["subject"] == SUBJECT) & (df["channel"] == "CNAP")]
    row = cer[(cer["current"] == 1.2) & (cer["pulse_width"] == 0.2)]
    assert row["response"].item() == 5.0 and row["order"].item() == 0.0          # last cell, delivered first
    assert sorted(cer["order"].tolist()) == list(range(6))
    only = sp.load_sparc9(root, **_args(sessions=[f"{HOT_SUBJECT}/AntStim_ParPyl"]))
    assert set(only.trials["subject"]) == {HOT_SUBJECT}
    with pytest.raises(ValueError, match="No session matches"):
        sp.load_sparc9(root, **_args(groups=["nope"]))


def test_frequency_is_between_subject_and_coverage_counts_one_level(tmp_path: Path) -> None:
    from pfns4neurostim.analysis import bed_screening as bs

    s5 = sp.Session("A2_5Hz_LcVNS", "5 Hz Cervical VNS", "", {})
    s10 = sp.Session("A1_10Hz_LcVNS", "10 Hz Cervical VNS", "", {})
    assert s5.parse_group(PATTERN, SITE_NAMES) == (5.0, "cervical")
    assert sp.Session("B", "2.5 Hz Hotspot GES", "AntStim", {}).parse_group(PATTERN, SITE_NAMES) == (
        2.5, "hotspot / AntStim")
    assert sp.Session("C", "10 Hz Other Site", "", {}).parse_group(PATTERN, SITE_NAMES)[1] == "Other Site"
    with pytest.raises(ValueError, match="does not match group_pattern"):
        sp.Session("D", "Cervical VNS", "", {}).parse_group(PATTERN, SITE_NAMES)
    assert s10.parse_group(PATTERN, SITE_NAMES)[0] == 10.0
    bt = registry.load("sparc9", data_root=_tree(tmp_path), **_args())
    cov = bs.coverage(bt)                                       # frequency has one level per subject: 3 x 2 x 1 cells
    assert (cov["n_declared"] == 6).all() and (cov["filled_fraction"] == 1.0).all()
    assert bs.screening_summary(bt, cov, bs.reliability(bt, 2, 0.5, 0))["axes"].iloc[0].endswith("frequency (1)")


def test_missing_field_lists_variables(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    fields = {**FIELDS, "responses": {"CNAP": "no_such_variable"}}
    with pytest.raises(KeyError, match=r"no_such_variable[\s\S]*Ist_mat"):
        sp.load_sparc9(root, **_args(fields=fields))
    with pytest.raises(ValueError, match="expected"):
        sp.load_sparc9(root, **_args(fields={k: v for k, v in FIELDS.items() if k != "delivery_pulse_width"}))


def test_shape_sequence_nonfinite_and_missing_files(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    mat = tmp_path / "bad.mat"
    _write_session(mat, {**_surfaces(), "Vemg_mV_mat": np.ones((2, 2))})
    with pytest.raises(ValueError, match="shapes differ"):
        sp.read_session_mat(str(mat), FIELDS)
    _write_session(mat, {**_surfaces(), "Ist": np.zeros((1, 6))})
    with pytest.raises(ValueError, match="exactly once"):
        sp.read_session_mat(str(mat), FIELDS)
    bad = _surfaces()
    bad["AUCmat_Ab"][0, 0] = np.nan
    _write_session(mat, bad)
    with pytest.raises(RuntimeError, match="non-finite"):
        sp.read_session_mat(str(mat), FIELDS)
    with pytest.raises(FileNotFoundError, match="not downloaded"):
        sp.load_sparc9(root, **_args(stage="probe"))


def test_discovery_rejects_folder_without_record(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    records = tmp_path / "external" / "sparc9" / "raw" / "metadata" / "metadata" / "records" / "subject.csv"
    pd.DataFrame({"localId": [f"sub-{SUBJECT}"]}).to_csv(records, index=False)
    with pytest.raises(ValueError, match="without a subject.csv record"):
        sp.load_sparc9(root, **_args())
