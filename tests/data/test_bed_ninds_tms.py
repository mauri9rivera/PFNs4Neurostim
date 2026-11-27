"""NINDS TMS loader and the CFS reader: synthetic CED files with known amplitudes, intensities and times.

No network. :func:`write_cfs` builds the byte layout :mod:`pfns4neurostim.data.external.cfs` parses (the layout
was checked on the real NINDS APB files on 2026-11-25), so these tests pin both the reader and the loader.
"""
from __future__ import annotations

import os
import struct
import zipfile
from typing import Any, Sequence

import numpy as np
import pytest

from pfns4neurostim.data.external import cfs, registry
from pfns4neurostim.data.external.fetch import raw_dir
from pfns4neurostim.data.loaders import bed_ninds_tms as tms

FS = 2000.0
STIM_MS = 20.0                       # stimulus 20 ms into each sweep
N_SAMPLES = 200                      # 100 ms at 2 kHz
WINDOW = (10.0, 55.0)
LEVELS = [5.0, 10.0, 15.0]
STAGE = "apb"
FAMILIES: dict[str, dict[str, Any]] = {
    "NT": {"pattern": r"^(?P<study>NT05[AB]?)\s*_", "intensity_variables": ["Power A"], "intensity_offset": 0.0,
           "intensity_scale": 1.0, "time_variable": "Start", "stimulus_ms": STIM_MS, "window_ms": list(WINDOW),
           "stimulus_candidates_ms": None},
    "TW": {"pattern": r"^(?P<study>TW1A)\d", "intensity_variables": ["State"], "intensity_offset": 0.0,
           "intensity_scale": 5.0, "time_variable": None, "stimulus_ms": STIM_MS, "window_ms": list(WINDOW),
           "stimulus_candidates_ms": None},
    "LAB": {"pattern": r"^IOC", "intensity_variables": ["Power A", "State"], "intensity_offset": 0.0,
            "intensity_scale": 1.0, "time_variable": None, "stimulus_ms": None, "window_ms": None, "stimulus_candidates_ms": None},
}


def _pascal(text: str, size: int) -> bytes:
    raw = text.encode("latin-1")[: size - 1]
    return bytes([len(raw)]) + raw + b"\x00" * (size - 1 - len(raw))


def write_cfs(channels: Sequence[str], frames: Sequence[dict[str, Any]], scale: float = 0.001) -> bytes:
    """A CFS file: int16 equally spaced channels, frame variables ``State`` (i2), ``Start`` (f4), ``Power A`` (f4).

    Each frame dict holds ``vars`` (name -> value) and ``data`` (channel -> samples in units, length N_SAMPLES).
    """
    n_ch, dvars = len(channels), [("State", 2, 0), ("Start", 5, 2), ("Power A", 5, 6)]
    var_area = 10
    head = bytearray(178)
    head[:8] = b"CEDFILE\""
    struct.pack_into("<3h", head, 42, n_ch, 0, len(dvars))
    chans = b"".join(_pascal(c, 22) + _pascal("V", 10) + _pascal("s", 10)
                     + struct.pack("<BBhh", 2, 0, 2 * n_ch, -1) for c in channels)   # interleaved int16
    descs = _pascal("", 22) + struct.pack("<h", 0) + _pascal("", 10) + struct.pack("<h", 0)  # file sentinel
    descs += b"".join(_pascal(n, 22) + struct.pack("<h", t) + _pascal("", 10) + struct.pack("<h", o)
                      for n, t, o in dvars)
    descs += _pascal("", 22) + struct.pack("<h", 0) + _pascal("", 10) + struct.pack("<h", var_area)
    buf = bytearray(head + chans + descs)
    sections = []
    for fr in frames:
        data = np.stack([np.round(np.asarray(fr["data"][c]) / scale) for c in channels], axis=1)  # [T, C]
        data_start = len(buf)
        buf += data.astype("<i2").tobytes()
        sec = len(buf)
        sec_head = struct.pack("<iiiH", 0, data_start, data.nbytes, 0) + b"\x00" * 16
        sec_head += b"".join(struct.pack("<iiffff", 2 * c, N_SAMPLES, scale, 0.0, 1.0 / FS, 0.0) for c in range(n_ch))
        v = fr["vars"]
        sec_head += struct.pack("<hff", int(v.get("State", 0)), float(v.get("Start", 0.0)), float(v.get("Power A", 0.0)))
        buf += sec_head
        sections.append(sec)
    table = len(buf)
    buf += struct.pack(f"<{len(sections)}i", *sections)
    struct.pack_into("<H", buf, 56, len(sections))
    struct.pack_into("<i", buf, 134, table)
    return bytes(buf)


def _sweep(amplitude: float, spike_ms: float = STIM_MS + 25.0) -> np.ndarray:
    """A biphasic spike (+a/2, -a/2) at ``spike_ms`` on a DC offset: peak-to-peak = a. [N_SAMPLES]."""
    y = np.full(N_SAMPLES, 0.5)
    k = int(round(spike_ms * FS / 1000.0))
    y[k], y[k + 1] = 0.5 + amplitude / 2, 0.5 - amplitude / 2
    return y


def _write_zip(root: str, members: dict[str, bytes]) -> None:
    raw = raw_dir(root, tms._SOURCE_ID, STAGE)
    os.makedirs(raw, exist_ok=True)
    with zipfile.ZipFile(os.path.join(raw, "APB.zip"), "w") as z:
        for name, content in members.items():
            z.writestr(name, content)


def _kwargs(root: str, exclude: dict[str, str] | None = None) -> dict[str, Any]:
    return {"data_root": root, "stage": STAGE, "archive": "APB.zip", "muscle_group": "APB",
            "channels": ["APB", "FDI"], "families": FAMILIES, "levels": LEVELS, "intensity_atol": 0.01,
            "exclude": exclude or {}}


def _sgrx(*cursors: tuple[int, float]) -> bytes:
    body = "".join(f'<VCur id="{i}" Pos="{p}" OldPos="0" LabMode="1"/>' for i, p in cursors)
    return f"<CEDResources><XInfo>{body}</XInfo></CEDResources>".encode()


def test_cfs_roundtrip_variables_and_scaled_samples() -> None:
    frames = [{"vars": {"State": 2, "Start": 1.5, "Power A": 10.0}, "data": {"A": _sweep(1.0), "B": _sweep(0.2)}}]
    f = cfs.parse_cfs(write_cfs(["A", "B"], frames))
    assert [c.name for c in f.channels] == ["A", "B"] and len(f.frames) == 1
    fr = f.frames[0]
    assert fr.variables == {"State": 2, "Start": pytest.approx(1.5), "Power A": pytest.approx(10.0)}
    np.testing.assert_allclose(fr.signals["B"], _sweep(0.2), atol=1e-3)
    assert fr.x_step["A"] == pytest.approx(1.0 / FS)


def test_cfs_rejects_bad_marker_and_truncation() -> None:
    good = write_cfs(["A"], [{"vars": {}, "data": {"A": _sweep(1.0)}}])
    with pytest.raises(ValueError, match="not a CFS"):
        cfs.parse_cfs(b"XXXX" + good[4:])
    with pytest.raises(ValueError, match="does not fit|outside the file"):
        cfs.parse_cfs(good[:300])


def test_peak_to_peak_offset_invariance_and_window() -> None:
    sweeps = np.stack([_sweep(a) for a in (1.0, 2.5, 0.0)])                 # [3, T]
    out = tms.mep_peak_to_peak(sweeps, FS, -STIM_MS, WINDOW)
    np.testing.assert_allclose(out, [1.0, 2.5, 0.0], atol=1e-12)
    sweeps[0, int(STIM_MS * FS / 1000)] += 100.0                             # artifact at the stimulus: outside
    assert tms.mep_peak_to_peak(sweeps, FS, -STIM_MS, WINDOW)[0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="outside the sweep"):
        tms.mep_peak_to_peak(sweeps, FS, -STIM_MS, (10.0, 500.0))
    sweeps[1, 3] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        tms.mep_peak_to_peak(sweeps, FS, -STIM_MS, WINDOW)


def test_load_two_families_through_synthetic_zip(tmp_path: Any) -> None:
    root = str(tmp_path)
    nt = [{"vars": {"State": 0, "Start": 2.0 + k, "Power A": lvl}, "data": {"APB": _sweep(a), "FDI": _sweep(a / 10)}}
          for k, (lvl, a) in enumerate([(10.0, 1.0), (5.0, 2.0), (15.0, 3.0), (10.0, 1.5)])]
    tw = [{"vars": {"State": s, "Start": 0.0}, "data": {"APB": _sweep(a), "FDI": _sweep(a)}}
          for s, a in [(1, 0.1), (1, 0.2), (2, 0.4), (3, 0.8)]]
    lab = [{"vars": {"State": 7, "Power A": lvl}, "data": {"APB": _sweep(1.0, spike_ms=80.0), "FDI": _sweep(1.0)}}
           for lvl in (5.0, 10.0)]                                         # MEP at 80 ms: only the lab window sees it
    _write_zip(root, {"g/NT05b _01_io.cfs": write_cfs(["APB", "FDI"], nt), "g/TW1A02_rest.cfs": write_cfs(["APB", "FDI"], tw),
                      "g/TW1A09_rest.txt": b"20\t0.1\n", "g/IOC1.cfs": write_cfs(["APB", "FDI"], lab),
                      "g/IOC1.sgrx": _sgrx((0, 0.2), (2, 0.09), (1, 0.07)),
                      "g/IOC2.cfs": write_cfs(["APB", "FDI"], lab), "g/IOC2.sgrx": _sgrx((0, 0.2)),
                      "g/IOC3.cfs": write_cfs(["APB", "FDI"], lab)})
    bt = registry.load("ninds_tms", **_kwargs(root, exclude={"IOC3": "declared"}))
    df = bt.trials
    assert set(df["subject"]) == {"APB_NT05b_01_io", "APB_TW1A02_rest", "APB_IOC1"}
    assert set(df["condition"]) == {"NT05B", "TW1A", "LAB"} and set(df["channel"]) == {"APB", "FDI"}
    lab_rows = df[(df["subject"] == "APB_IOC1") & (df["channel"] == "APB")]
    assert lab_rows["response"].to_numpy() == pytest.approx([1.0, 1.0], abs=2e-3)   # window 70-90 ms, cursors sorted
    assert bt.notes["skipped_no_lab_window"] == ["IOC2"] and bt.notes["excluded"] == {"IOC3": "declared"}
    assert bt.notes["intensity_variable_used"] == {"Power A": 2, "State": 1}
    a = df[(df["condition"] == "NT05B") & (df["channel"] == "APB")].sort_values("order")
    assert a["intensity"].tolist() == [10.0, 5.0, 15.0, 10.0] and a["trial"].tolist() == [0, 0, 0, 1]
    assert a["response"].to_numpy() == pytest.approx([1.0, 2.0, 3.0, 1.5], abs=2e-3)
    assert a["time_s"].tolist() == pytest.approx([2.0, 3.0, 4.0, 5.0])
    t = df[(df["condition"] == "TW1A") & (df["channel"] == "APB")].sort_values("order")
    assert t["intensity"].tolist() == [5.0, 5.0, 10.0, 15.0] and t["time_s"].isna().all()   # 5 * State
    assert bt.notes["skipped_amplitude_tables"] == ["TW1A09_rest.txt"]
    assert bt.notes["recordings_per_family"] == {"NT": 1, "TW": 1, "LAB": 1}


def _two_time_frames(spike_late_ms: float, spike_early_ms: float) -> list[dict[str, Any]]:
    """Four pulses; the 1st and 3rd have their spike at ``spike_early_ms``, the others at ``spike_late_ms``."""
    return [{"vars": {"Power A": lvl}, "data": {"APB": _sweep(a, spike_ms=sp)}}
            for lvl, a, sp in [(5.0, 1.0, spike_early_ms), (10.0, 2.0, spike_late_ms), (10.0, 3.0, spike_early_ms),
                               (15.0, 4.0, spike_late_ms)]]


def test_stimulus_candidates_follow_the_pulse_in_each_sweep(tmp_path: Any) -> None:
    """The window declared for the first candidate (the lab cursors) moves to the second when the pulse is there."""
    fam = {"LAB": {**FAMILIES["LAB"], "stimulus_candidates_ms": [60.0, 10.0]}}   # sweeps of 100 ms: spikes at 60 / 10 ms
    sgrx = _sgrx((1, 0.06), (2, 0.0975))                                         # lab window 60-97.5 ms, for the pulse at 60 ms
    _write_zip(str(tmp_path), {"IOC1.cfs": write_cfs(["APB"], _two_time_frames(spike_late_ms=70.0, spike_early_ms=20.0)),
                               "IOC1.sgrx": sgrx})
    kw = {**_kwargs(str(tmp_path)), "channels": ["APB"], "families": fam}
    bt = tms.load_ninds_tms(**kw)
    resp = bt.trials.sort_values("order")["response"].to_numpy()
    assert resp == pytest.approx([1.0, 2.0, 3.0, 4.0], abs=2e-3)                  # every pulse measured, not only the late ones
    assert bt.notes["pulses_per_stimulus_time"] == {"LAB@60ms": 2, "LAB@10ms": 2}
    fixed = tms.load_ninds_tms(**{**kw, "families": {"LAB": FAMILIES["LAB"]}})   # no candidates: the early pulses are missed
    assert fixed.trials.sort_values("order")["response"].to_numpy()[[0, 2]] == pytest.approx([0.0, 0.0], abs=2e-3)


def test_stimulus_candidates_validated_and_fail_fast(tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="two or more"):
        tms.load_ninds_tms(**{**_kwargs("."), "families": {"NT": {**FAMILIES["NT"], "stimulus_candidates_ms": [STIM_MS]}}})
    with pytest.raises(ValueError, match="must equal stimulus_ms"):
        tms.load_ninds_tms(**{**_kwargs("."), "families": {"NT": {**FAMILIES["NT"],
                                                                  "stimulus_candidates_ms": [STIM_MS + 5.0, 0.0]}}})
    sweeps = np.stack([_sweep(1.0, spike_ms=80.0), _sweep(0.0)])                 # [2, T]: a spike at 80 ms; a flat sweep
    sweeps[0, 5] += 3.0                                                          # a burst outside every region (5 ms)
    with pytest.raises(ValueError, match="tie"):
        tms.frame_stimulus_index(sweeps, FS, 0.0, [60.0, 10.0], span_ms=30.0)     # the flat sweep has no steepest region
    assert tms.frame_stimulus_index(sweeps[:1], FS, 0.0, [60.0, 10.0], span_ms=30.0).tolist() == [0]   # 80 ms in [60, 90]
    with pytest.raises(ValueError, match="overlap"):
        tms.frame_stimulus_index(sweeps[:1], FS, 0.0, [60.0, 10.0], span_ms=60.0)


def test_unmatched_file_off_level_and_missing_channel_raise(tmp_path: Any) -> None:
    one = [{"vars": {"Power A": lvl}, "data": {"APB": _sweep(1.0), "FDI": _sweep(1.0)}} for lvl in (5.0, 10.0)]
    _write_zip(str(tmp_path / "a"), {"XX01.cfs": write_cfs(["APB", "FDI"], one)})
    with pytest.raises(ValueError, match="exactly one must match"):
        tms.load_ninds_tms(**_kwargs(str(tmp_path / "a")))
    off = [{"vars": {"Power A": lvl}, "data": {"APB": _sweep(1.0), "FDI": _sweep(1.0)}} for lvl in (5.0, 7.0)]
    _write_zip(str(tmp_path / "b"), {"NT05_01.cfs": write_cfs(["APB", "FDI"], off)})
    with pytest.raises(ValueError, match="declared level"):
        tms.load_ninds_tms(**_kwargs(str(tmp_path / "b")))
    _write_zip(str(tmp_path / "c"), {"NT05_01.cfs": write_cfs(["APB"], [{"vars": {"Power A": lvl},
                                                                         "data": {"APB": _sweep(1.0)}} for lvl in (5.0, 10.0)])})
    with pytest.raises(KeyError, match="FDI"):
        tms.load_ninds_tms(**_kwargs(str(tmp_path / "c")))
    flat = [{"vars": {"Power A": 5.0}, "data": {"APB": _sweep(1.0), "FDI": _sweep(1.0)}}] * 2
    _write_zip(str(tmp_path / "d"), {"NT05_01.cfs": write_cfs(["APB", "FDI"], flat)})
    with pytest.raises(KeyError, match="varies"):
        tms.load_ninds_tms(**_kwargs(str(tmp_path / "d")))


def test_family_keys_and_exclude_validated(tmp_path: Any) -> None:
    bad = {"NT": {**FAMILIES["NT"], "extra": 1}}
    with pytest.raises(ValueError, match="expected"):
        tms.load_ninds_tms(**{**_kwargs("."), "families": bad})
    _write_zip(str(tmp_path), {"NT05_01.cfs": write_cfs(["APB", "FDI"], [{"vars": {"Power A": 5.0, "State": 1},
                                                                         "data": {"APB": _sweep(1.0), "FDI": _sweep(1.0)}}])})
    with pytest.raises(ValueError, match="do not exist"):
        tms.load_ninds_tms(**_kwargs(str(tmp_path), exclude={"nope": "x"}))


def test_sgrx_window_parsing() -> None:
    assert tms.sgrx_window_s(_sgrx((0, 0.2), (1, 5.16), (2, 5.01)).decode()) == (5.01, 5.16)
    assert tms.sgrx_window_s(_sgrx((0, 0.2)).decode()) is None
