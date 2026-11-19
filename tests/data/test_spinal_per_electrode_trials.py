"""Spinal sessions keep every trial of every electrode; unused repetition slots are masked per electrode.

Until 2026-11-18 ``legacy_io.load_data('spinal', ...)`` cut a session to the smallest per-electrode trial
count. The recorded files store an electrode's unused repetition slots as NaN, so the loader now derives
each electrode's own trial count from ``stim_channel`` and masks only the unused slots. These tests use a
small synthetic file (no recorded data needed).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from pfns4neurostim.data.legacy_io import SPINAL_PER_ELECTRODE_TRIALS_COHORT, load_data
from pfns4neurostim.data.preprocessing import preprocess_channel

N_EMG = 2
N_SLOTS = 6                 # repetition slots in the file
N_SAMPLES = 30
PULSE = 5                   # first stimulation sample
RESP_REGION = [10.0, 20.0]  # fractional positions, as in the real files
FS = 1000.0
SUBJECT_FILE = "rat0_C5_500uA.pkl"  # spinal subject 0


def _write_session(root: Path, n_trials: list[int], isvalid_override: dict | None = None) -> np.ndarray:
    """Write a synthetic spinal ``.pkl`` and return the true per-trial peaks ``[N, E, R]``.

    Args:
        root: Data root; the file goes to ``root/spinal/``.
        n_trials: Trials delivered at each electrode.
        isvalid_override: ``{(electrode, emg, slot): flag}`` for delivered trials (default 1).

    Returns:
        The peak each delivered trial was built with (NaN at unused slots).
    """
    n_elec = len(n_trials)
    peaks = np.full((n_elec, N_EMG, N_SLOTS), np.nan)
    evoked = np.full((n_elec, N_EMG, N_SLOTS, N_SAMPLES), np.nan)
    isvalid = np.full((n_elec, N_EMG, N_SLOTS), np.nan)
    for i, n in enumerate(n_trials):
        for e in range(N_EMG):
            for r in range(n):
                peaks[i, e, r] = 1.0 + i + 0.1 * r + 10 * e
                wave = np.full(N_SAMPLES, 0.5)                  # constant baseline offset
                wave[12] += peaks[i, e, r]                      # response spike inside the window
                evoked[i, e, r] = wave
                isvalid[i, e, r] = (isvalid_override or {}).get((i, e, r), 1)
    stim_channel = np.concatenate([np.full(n, i + 1) for i, n in enumerate(n_trials)])
    stim_profile = np.zeros(N_SAMPLES + 2)
    stim_profile[PULSE] = 1.0
    data = {
        "ch2xy": np.stack([np.arange(n_elec) // 2, np.arange(n_elec) % 2], axis=1).astype(float),
        "emgs": np.zeros((N_EMG, 3), dtype=object),
        "evoked_emg": np.zeros((N_EMG, 4)), "filtered_emg": np.zeros((N_EMG, 4)),
        "map": np.zeros((2, 2)), "parameters": {"nChan": [n_elec]},
        "resp_region": np.array(RESP_REGION), "sampFreqEMG": FS,
        "sorted_evoked": evoked, "sorted_filtered": evoked.copy(),
        "sorted_resp": peaks.copy(), "sorted_isvalid": isvalid,
        "sorted_respMean": np.zeros((n_elec, N_EMG)), "sorted_respSD": np.zeros((n_elec, N_EMG)),
        "stim_channel": stim_channel, "stimProfile": stim_profile,
    }
    (root / "spinal").mkdir(parents=True, exist_ok=True)
    with open(root / "spinal" / SUBJECT_FILE, "wb") as handle:
        pickle.dump(data, handle)
    return peaks


def test_every_electrode_keeps_all_its_trials(tmp_path: Path) -> None:
    """Unequal counts: nothing is cut to the minimum; only the unused slots are masked."""
    n_trials = [3, 5, 5, 2]
    peaks = _write_session(tmp_path, n_trials, isvalid_override={(1, 0, 4): 0, (2, 0, 0): -1})
    data = load_data("spinal", 0, data_root=str(tmp_path))

    assert data["n_trials"].tolist() == n_trials
    assert data["sorted_resp"].shape == (4, N_EMG, max(n_trials))            # slots beyond the maximum are dropped
    delivered = np.arange(max(n_trials))[None, None, :] < np.array(n_trials)[:, None, None]
    delivered = np.broadcast_to(delivered, data["sorted_isvalid"].shape)
    assert (data["sorted_isvalid"][~delivered] == 0).all()                    # unused slots are unusable
    assert np.isnan(data["sorted_resp"][~delivered]).all()
    # baseline (0.5) is removed, so each delivered trial's peak is the spike height it was built with
    assert np.allclose(data["sorted_resp"][delivered], peaks[:, :, : max(n_trials)][delivered])

    usable = delivered & (data["sorted_isvalid"] != 0)                       # (1, 0, 4) is flagged 0, (2, 0, 0) is -1 (kept)
    expected_mean = np.nanmean(np.where(usable, peaks[:, :, : max(n_trials)], np.nan), axis=-1)
    assert np.allclose(np.ma.filled(data["sorted_respMean"], np.nan), expected_mean)
    assert usable[1, 0].sum() == 4 and usable[2, 0].sum() == 5                # electrode 1 loses only its flagged trial


def test_preprocessing_never_returns_an_unused_slot(tmp_path: Path) -> None:
    """The preprocessed trial bank has NaN exactly at unused or flagged slots."""
    _write_session(tmp_path, [3, 5, 5, 2], isvalid_override={(1, 0, 4): 0})
    data = load_data("spinal", 0, data_root=str(tmp_path))
    pre = preprocess_channel(data, 0, "pfn")
    assert pre.site_mask.all()
    finite_per_site = np.isfinite(pre.Y_trials).sum(axis=1)
    assert finite_per_site.tolist() == [3, 4, 5, 2]                           # delivered minus flagged, per electrode


def test_only_sessions_with_unequal_counts_are_stamped(tmp_path: Path) -> None:
    """The cache-identity stamp appears exactly when the per-electrode masking changed the data."""
    _write_session(tmp_path, [3, 5, 5, 2])
    stamped = load_data("spinal", 0, data_root=str(tmp_path))
    assert stamped["data_cohort"] == SPINAL_PER_ELECTRODE_TRIALS_COHORT and stamped["subject_key"] == SUBJECT_FILE
    _write_session(tmp_path, [4, 4, 4, 4])
    equal = load_data("spinal", 0, data_root=str(tmp_path))
    assert "data_cohort" not in equal and equal["sorted_resp"].shape == (4, N_EMG, 4)


def test_inconsistent_padding_fails_fast(tmp_path: Path) -> None:
    """If the file's NaN slots are not the slots after each electrode's last trial, the loader raises."""
    _write_session(tmp_path, [3, 5, 5, 2])
    path = tmp_path / "spinal" / SUBJECT_FILE
    with open(path, "rb") as handle:
        data = pickle.load(handle)
    data["sorted_isvalid"][0, 0, 4] = 1.0       # electrode 0 received 3 trials, yet slot 4 claims a flag
    with open(path, "wb") as handle:
        pickle.dump(data, handle)
    with pytest.raises(RuntimeError, match="unused repetition slots"):
        load_data("spinal", 0, data_root=str(tmp_path))
