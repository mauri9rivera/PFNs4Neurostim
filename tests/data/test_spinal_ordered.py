"""Delivery-ordered spinal loader (drift track, Hyp E).

Synthetic tests check the sweep segmentation, the response rules and the baseline diagnostics on small files written to
a temporary directory. Recorded-data tests check the loader against the two references named in the task plan:

* ``response='evoked'`` equals ``legacy_io``'s ``sorted_resp`` (electrode-sorted) once reordered by delivery;
* ``response='filtered'`` and the package's sweep labels reproduce the drift package's ``spinal_long.csv``.

They read ``data/spinal`` and ``.research_assistant/docs/neural_drift/`` and are skipped where those are absent, as on CI.
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.data.loaders.spinal_ordered import (
    DRIFT_IMPLANTS,
    load_ordered_session,
    package_sweep_index,
    segment_sweeps,
)

REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = str(REPO / "data")
PACKAGE_CSV = REPO / ".research_assistant" / "docs" / "neural_drift" / "data" / "inputs" / "spinal" / "spinal_long.csv"
#: legacy_io subject index of each rat3 implant (its ``subject_map``).
LEGACY_SUBJECT = {"rat3_C4_300uA": 7, "rat3_C5_200uA": 8, "rat3_C5_350uA": 9, "rat3_C6_300uA": 10}

N_ELEC = 16
N_EMG = 2
N_SAMPLES = 40
ONSET = 10
RESP_REGION = [20.6, 30.2]   # fractional, as in the recorded files; int() -> [20, 30)
FS = 1000.0


def _sequence(rng: np.random.Generator, blocks: list[int]) -> np.ndarray:
    """Delivery sequence made of consecutive sweeps; each entry is that sweep's size (a random electrode subset)."""
    return np.concatenate([rng.permutation(N_ELEC)[:size] for size in blocks])


def _write_session(root: Path, stim_channel: np.ndarray, name: str = "synthetic") -> np.ndarray:
    """Write a synthetic spinal ``.pkl`` in delivery order and return the true per-trial peaks ``[E, J]``.

    Each trace has a constant offset plus a linear ramp in the baseline window (so mean and slope are known), and one
    spike inside the response window.
    """
    n_stim = stim_channel.size
    peaks = 1.0 + np.arange(N_EMG)[:, None] * 10 + np.arange(n_stim)[None, :] * 0.01   # [E, J]
    t_ms = np.arange(N_SAMPLES) / FS * 1e3
    evoked = np.zeros((N_EMG, n_stim, N_SAMPLES))
    for e in range(N_EMG):
        for j in range(n_stim):
            wave = 0.5 + 0.02 * j + 0.003 * t_ms           # offset grows with j; slope 0.003 per ms
            wave[25] += peaks[e, j]
            evoked[e, j] = wave
    stim_profile = np.zeros(N_SAMPLES * 4)
    stim_profile[ONSET] = 1.0
    data = {
        "evoked_emg": evoked,
        "stim_channel": (stim_channel + 1).astype(float),
        "ch2xy": np.stack([np.arange(N_ELEC) // 2, np.arange(N_ELEC) % 2], axis=1).astype(float),
        "isvalid": np.ones((N_EMG, n_stim)),
        "emgs": pd.DataFrame({"emgs": [f"muscle{e}" for e in range(N_EMG)]}),
        "sampFreqEMG": np.array(FS),
        "stimProfile": stim_profile,
        "resp_region": np.array(RESP_REGION),
        "response": peaks * 0.5,                           # stands in for the file's filtered peak
    }
    (root / "spinal").mkdir(parents=True, exist_ok=True)
    with open(root / "spinal" / f"{name}.pkl", "wb") as f:
        pickle.dump(data, f)
    return peaks


class TestSegmentSweeps:
    def test_clean_blocks(self) -> None:
        sc = _sequence(np.random.default_rng(0), [N_ELEC] * 5)
        np.testing.assert_array_equal(segment_sweeps(sc, N_ELEC), np.repeat(np.arange(5), N_ELEC))

    def test_partial_sweep_in_the_middle(self) -> None:
        """Full, partial, then full sweeps (the rat3 C4 structure) are recovered exactly."""
        rng = np.random.default_rng(1)
        for _ in range(20):
            sc = _sequence(rng, [N_ELEC, N_ELEC // 2, N_ELEC, N_ELEC, N_ELEC])
            expected = np.repeat(np.arange(5), [N_ELEC, N_ELEC // 2, N_ELEC, N_ELEC, N_ELEC])
            np.testing.assert_array_equal(segment_sweeps(sc, N_ELEC), expected)

    def test_no_repeat_within_a_sweep(self) -> None:
        sc = np.random.default_rng(2).integers(0, N_ELEC, 200)
        try:
            sweep = segment_sweeps(sc, N_ELEC)
        except ValueError as err:                     # a random sequence may be ambiguous; that is the other path
            assert "ambiguous" in str(err)
            return
        for k in np.unique(sweep):
            members = sc[sweep == k]
            assert members.size == np.unique(members).size

    def test_ambiguous_segmentation_raises(self) -> None:
        """a b c d a b | c d a b: the partial sweep can sit second or last; both have 3 sweeps, 2 complete."""
        with pytest.raises(ValueError, match="ambiguous"):
            segment_sweeps(np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1]), 4)

    def test_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="outside"):
            segment_sweeps(np.array([0, 1, N_ELEC]), N_ELEC)

    def test_package_rule_mislabels_a_middle_partial_sweep(self) -> None:
        """The ported package rule puts the partial sweep's neighbours into one block with repeats."""
        n_elec = 8
        rng = np.random.default_rng(3)
        sc = np.concatenate([rng.permutation(n_elec)] + [rng.permutation(n_elec)[:4]]
                            + [rng.permutation(n_elec) for _ in range(10)])
        rep = package_sweep_index(sc, n_elec)
        has_repeat = any(np.unique(sc[rep == k]).size < (rep == k).sum() for k in np.unique(rep))
        assert has_repeat
        sweep = segment_sweeps(sc, n_elec)
        assert np.bincount(sweep).tolist() == [8, 4] + [8] * 10


class TestLoaderSynthetic:
    def test_evoked_peak_and_baseline_columns(self, tmp_path: Path) -> None:
        sc = _sequence(np.random.default_rng(4), [N_ELEC, N_ELEC // 2, N_ELEC])
        peaks = _write_session(tmp_path, sc)
        s = load_ordered_session("synthetic", data_root=str(tmp_path), min_complete_fraction=0.5)
        T = s.trials.sort_values(["emg", "j"])
        # The trace is offset + ramp; subtracting the baseline-window mean leaves the ramp's rise at sample 25 above its
        # window mean (0.003 per ms * (25 - 4.5) samples / FS * 1e3).
        ramp_excess = 0.003 * (25 - (ONSET - 1) / 2) / FS * 1e3
        np.testing.assert_allclose(T["y"].to_numpy(), peaks.ravel() + ramp_excess, rtol=0, atol=1e-12)
        np.testing.assert_allclose(T["baseline_slope"].to_numpy(), 0.003, atol=1e-12)
        np.testing.assert_allclose(T["baseline_mean"].to_numpy(),
                                   np.tile(0.5 + 0.02 * np.arange(sc.size), N_EMG) + 0.003 * (ONSET - 1) / 2,
                                   atol=1e-12)
        assert s.onset == ONSET and s.resp_region == (20, 30)

    def test_sweep_columns(self, tmp_path: Path) -> None:
        sc = _sequence(np.random.default_rng(5), [N_ELEC, N_ELEC // 2, N_ELEC])
        _write_session(tmp_path, sc)
        s = load_ordered_session("synthetic", data_root=str(tmp_path), min_complete_fraction=0.5)
        T = s.trials[s.trials["emg"] == 0].sort_values("j")
        assert s.n_sweeps == 3
        assert T.groupby("sweep")["sweep_start"].first().tolist() == [0.0, 1.0, 1.5]
        assert T.groupby("sweep")["sweep_complete"].first().tolist() == [True, False, True]
        np.testing.assert_array_equal(T["electrode"].to_numpy(), sc)

    def test_filtered_reads_the_response_field(self, tmp_path: Path) -> None:
        sc = _sequence(np.random.default_rng(6), [N_ELEC] * 3)
        peaks = _write_session(tmp_path, sc)
        s = load_ordered_session("synthetic", data_root=str(tmp_path), response="filtered")
        T = s.trials.sort_values(["emg", "j"])
        np.testing.assert_array_equal(T["y"].to_numpy(), (peaks * 0.5).ravel())

    def test_nan_trace_raises(self, tmp_path: Path) -> None:
        sc = _sequence(np.random.default_rng(7), [N_ELEC] * 3)
        _write_session(tmp_path, sc)
        path = tmp_path / "spinal" / "synthetic.pkl"
        with open(path, "rb") as f:
            data = pickle.load(f)
        data["evoked_emg"][0, 0, 0] = np.nan
        with open(path, "wb") as f:
            pickle.dump(data, f)
        with pytest.raises(ValueError, match="non-finite"):
            load_ordered_session("synthetic", data_root=str(tmp_path))

    def test_no_sweep_structure_raises(self, tmp_path: Path) -> None:
        sc = np.tile(np.arange(N_ELEC - 1), 20)        # one electrode never stimulated: no complete sweep
        _write_session(tmp_path, sc)
        with pytest.raises(ValueError, match="no sweep structure"):
            load_ordered_session("synthetic", data_root=str(tmp_path))

    def test_blocks_group_consecutive_stimulations_without_sweep_structure(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(9)
        sc = rng.permutation(np.repeat(np.arange(N_ELEC), 3))[: 3 * N_ELEC - 2]   # one shuffle of 3 copies, truncated
        _write_session(tmp_path, sc)
        with pytest.raises(ValueError):
            load_ordered_session("synthetic", data_root=str(tmp_path))            # no sweeps under the default axis
        s = load_ordered_session("synthetic", data_root=str(tmp_path), time_axis="blocks")
        T = s.trials[s.trials["emg"] == 0].sort_values("j")
        np.testing.assert_array_equal(T["sweep"].to_numpy(), np.arange(sc.size) // N_ELEC)
        assert T.groupby("sweep")["sweep_complete"].first().tolist() == [True, True, False]
        assert T.groupby("sweep")["sweep_start"].first().tolist() == [0.0, 1.0, 2.0]
        np.testing.assert_array_equal(T["electrode"].to_numpy(), sc)
        with pytest.raises(ValueError, match="time_axis"):
            load_ordered_session("synthetic", data_root=str(tmp_path), time_axis="reps")  # type: ignore[arg-type]

    def test_unknown_response_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="response must be"):
            load_ordered_session("synthetic", data_root=str(tmp_path), response="area")  # type: ignore[arg-type]


def _require_recorded(implant: str) -> None:
    if not os.path.isfile(os.path.join(DATA_ROOT, "spinal", f"{implant}.pkl")):
        pytest.skip(f"data/spinal/{implant}.pkl not available")


@pytest.fixture(scope="module")
def package_long() -> pd.DataFrame:
    if not PACKAGE_CSV.is_file():
        pytest.skip("drift package spinal_long.csv not available")
    return pd.read_csv(PACKAGE_CSV)


@pytest.mark.parametrize("implant", DRIFT_IMPLANTS)
class TestLoaderRecorded:
    def test_evoked_equals_reordered_legacy_sorted_resp(self, implant: str) -> None:
        _require_recorded(implant)
        from pfns4neurostim.data.legacy_io import load_data

        legacy = load_data("spinal", LEGACY_SUBJECT[implant], data_root=DATA_ROOT)
        sorted_resp = legacy["sorted_resp"]                              # [N, E, R]
        T = load_ordered_session(implant, data_root=DATA_ROOT).trials
        # The r-th delivery of an electrode sits in repetition slot r.
        slot = T.groupby(["emg", "electrode"])["j"].rank(method="first").astype(int).to_numpy() - 1
        expected = sorted_resp[T["electrode"].to_numpy(), T["emg"].to_numpy(), slot]
        np.testing.assert_allclose(T["y"].to_numpy(), expected, rtol=1e-12, atol=0)

    def test_filtered_and_package_sweeps_reproduce_spinal_long(self, implant: str, package_long: pd.DataFrame) -> None:
        _require_recorded(implant)
        s = load_ordered_session(implant, data_root=DATA_ROOT, response="filtered")
        ref = package_long[package_long["implant"] == implant]
        got = s.trials.assign(map=lambda d: implant + "|" + d["muscle"])
        merged = got.merge(ref, on=["map", "j"], suffixes=("", "_pkg"), validate="one_to_one")
        assert len(merged) == len(ref) == len(got)
        np.testing.assert_array_equal(merged["rep_package"], merged["rep"])
        np.testing.assert_array_equal(merged["electrode"], merged["channel"])
        np.testing.assert_array_equal(merged["p0"], merged["p0_pkg"])
        np.testing.assert_array_equal(merged["p1"], merged["p1_pkg"])
        np.testing.assert_allclose(merged["y"], merged["y_pkg"], rtol=1e-12, atol=0)

    def test_sweep_structure(self, implant: str) -> None:
        """C5 / C6: every sweep complete and equal to the package's rep. C4: full, partial (32), then full sweeps."""
        _require_recorded(implant)
        T = load_ordered_session(implant, data_root=DATA_ROOT).trials
        T0 = T[T["emg"] == 0].sort_values("j")
        sizes = np.bincount(T0["sweep"].to_numpy())
        if implant == "rat3_C4_300uA":
            assert sizes.tolist() == [64, 32] + [64] * 10
        else:
            assert (sizes == 64).all()
            np.testing.assert_array_equal(T0["sweep"].to_numpy(), T0["rep_package"].to_numpy())
