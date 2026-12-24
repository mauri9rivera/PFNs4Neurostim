"""Tests for the animal-level aggregation of the Hyp A TOST (evaluation/animal_level.py, task plan Step 19b)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pfns4neurostim.evaluation import animal_level as al

LEGACY_IO = Path(al.__file__).resolve().parents[1] / "data" / "legacy_io.py"


def test_spinal_mapping_matches_the_loader_file_names() -> None:
    """The constant must equal the rat index in the loader's own ``subject_map`` file names (primary source)."""
    source = LEGACY_IO.read_text(encoding="utf-8")
    pairs = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r"(\d+): 'rat(\d+)_", source)}
    assert pairs == al.SPINAL_SETUP_TO_RAT
    assert len(pairs) == 11 and sorted(set(pairs.values())) == [0, 1, 2, 3]
    assert [sum(r == k for r in pairs.values()) for k in range(4)] == [1, 3, 3, 4]


def test_animal_of() -> None:
    assert al.animal_of("nhp", 2) == "nhp/2"
    assert al.animal_of("5d_rat", 4) == "5d_rat/4"
    assert al.animal_of("spinal", 3) == "spinal/1"
    assert al.animal_of("spinal", 10) == "spinal/3"
    with pytest.raises(KeyError):
        al.animal_of("spinal", 11)
    with pytest.raises(KeyError):
        al.animal_of("rat", 0)


def _rows(dataset: str, subject: int, emgs: list[float], model: str, rep_values: list[float] | None = None
          ) -> list[dict]:
    """One channel per entry of ``emgs`` (value = its metric), every repetition equal unless ``rep_values`` is given."""
    rows = []
    for emg, value in enumerate(emgs):
        reps = rep_values if rep_values is not None else [0.0, 0.0]
        for rep, delta in enumerate(reps):
            rows.append({"dataset": dataset, "subject": subject, "emg": emg, "rep": rep, "model": model,
                         "m": value + delta, "x": 2.0 * (value + delta)})
    return rows


def test_animal_mean_averages_reps_then_channels_with_equal_channel_weight() -> None:
    # Spinal rat 1 = setups 1 and 2: 2 channels (1, 3) and 4 channels (5, 5, 5, 5); repetitions [-1, +1] cancel.
    rows = []
    for model, offset in (("a", 0.0), ("b", 10.0)):
        rows += _rows("spinal", 1, [1.0 + offset, 3.0 + offset], model, [-1.0, 1.0])
        rows += _rows("spinal", 2, [5.0 + offset] * 4, model, [-1.0, 1.0])
    out = al.animal_level_frame(pd.DataFrame(rows), ["m", "x"])
    one = out[(out["dataset"] == "spinal") & (out["animal"] == "spinal/1")].set_index("model")
    assert one.loc["a", "n_channels"] == 6
    assert one.loc["a", "m"] == pytest.approx((1 + 3 + 4 * 5) / 6)          # channel-weighted, not session-first (4.0 vs 3.5 ...)
    assert one.loc["b", "m"] == pytest.approx((1 + 3 + 4 * 5) / 6 + 10.0)
    assert one.loc["a", "x"] == pytest.approx(2 * (1 + 3 + 4 * 5) / 6)


def _benchmark_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows: list[dict] = []
    layout = {"nhp": range(4), "5d_rat": range(5), "spinal": range(11)}
    for dataset, subjects in layout.items():
        for subject in subjects:
            base = rng.uniform(0.1, 0.5, size=3)
            rows += _rows(dataset, subject, list(base), "a", [0.0, 0.02])
            rows += _rows(dataset, subject, list(base + 0.1 + rng.normal(0, 0.03)), "b", [0.0, 0.02])
    return pd.DataFrame(rows)


def test_animals_counts_pooled_and_sensitivity_variants() -> None:
    out = al.animal_level_frame(_benchmark_frame(), ["m"])
    count = out[out["model"] == "a"].groupby("dataset")["animal"].nunique().to_dict()
    assert count == {"nhp": 4, "5d_rat": 5, "spinal": 4, al.POOLED_LABEL: 13,
                     al.SPINAL_EXCL_LABEL: 3, al.POOLED_EXCL_LABEL: 12}
    excl = out[out["dataset"] == al.SPINAL_EXCL_LABEL]
    assert set(excl["animal"]) == {"spinal/1", "spinal/2", "spinal/3"}        # rat 0 only had pre-fix session 0
    # rat 1 keeps setups 1 and 3 (2 is pre-fix): 2 sessions x 3 channels
    assert excl[(excl["animal"] == "spinal/1") & (excl["model"] == "a")]["n_channels"].item() == 6
    full = out[(out["dataset"] == "spinal") & (out["animal"] == "spinal/1") & (out["model"] == "a")]
    assert full["n_channels"].item() == 9


def test_no_sensitivity_variants_without_pre_fix_sessions() -> None:
    frame = _benchmark_frame()
    frame = frame[frame["dataset"] != "spinal"]
    out = al.animal_level_frame(frame, ["m"])
    assert set(out["dataset"]) == {"nhp", "5d_rat", al.POOLED_LABEL}


def test_rejects_non_finite_and_mismatched_channel_sets() -> None:
    frame = _benchmark_frame()
    bad = frame.copy()
    bad.loc[0, "m"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        al.animal_level_frame(bad, ["m"])
    unpaired = frame[~((frame["model"] == "b") & (frame["dataset"] == "nhp") & (frame["subject"] == 0)
                       & (frame["emg"] == 0))]
    with pytest.raises(ValueError, match="channel set"):
        al.animal_level_frame(unpaired, ["m"])


def test_tost_tables_pair_on_animals_and_keep_families_apart() -> None:
    frame = _benchmark_frame()
    animals = al.animal_level_frame(frame, ["m", "x"])
    both = al.animal_tost_tables(animals, ["a"], ["b"], 0.05, ["m"], ["x"])
    only_regret = al.animal_tost_tables(animals.drop(columns="x"), ["a"], ["b"], 0.05, ["m"], [])
    assert set(both["family"]) == {al.FAMILY_REGRET, al.FAMILY_EXPLORATORY}
    # the pre-registered family's adjusted p-values do not move when the exploratory outcomes are added or dropped
    regret = both[both["family"] == al.FAMILY_REGRET].reset_index(drop=True)
    pd.testing.assert_frame_equal(regret, only_regret.reset_index(drop=True))
    nhp = regret[regret["dataset"] == "nhp"].iloc[0]
    assert nhp["n"] == 4 and nhp["unit"] == "animal"
    per_animal = animals[(animals["dataset"] == "nhp")].pivot(index="animal", columns="model", values="m")
    assert nhp["mean_diff"] == pytest.approx((per_animal["a"] - per_animal["b"]).mean())
    # the exploratory family is Holm-corrected over its own tests only (1 metric x 1 baseline: adjusted == raw)
    expl = both[(both["family"] == al.FAMILY_EXPLORATORY) & (both["dataset"] == "nhp")].iloc[0]
    assert expl["tost_p_holm"] == pytest.approx(expl["tost_p"])
