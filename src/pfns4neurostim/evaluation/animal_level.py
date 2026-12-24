"""Animal-level aggregation of the Hyp A benchmark (task plan Step 19b, workshop review comment 2).

A reviewer asked for results per dataset with the **animal** as the statistical unit. The tidy table's ``subject``
column is the animal for ``nhp`` and ``5d_rat`` but a recording *setup* for ``spinal`` (11 setups, 4 rats), so this
module maps every ``(dataset, subject)`` to an animal and reduces in two stages: repetitions are averaged within a
channel ``(subject, emg)``, then channels are averaged within an animal (every channel weighs the same, so an animal
with more channels or setups is not down-weighted). The result holds one row per ``(dataset, animal, model)``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .stats import tost_table

__all__ = [
    "SPINAL_SETUP_TO_RAT",
    "PRE_FIX_SPINAL_SESSIONS",
    "POOLED_LABEL",
    "SPINAL_EXCL_LABEL",
    "POOLED_EXCL_LABEL",
    "animal_of",
    "animal_level_frame",
    "animal_tost_tables",
]

#: Spinal ``subject`` (setup / session index 0-10) -> rat index (0-3). Source: the file names of
#: ``data/legacy_io.py`` (spinal branch, ``subject_map``): ``rat0_C5_500uA`` (0), ``rat1_C5_500uA`` / ``rat1_C5_700uA`` /
#: ``rat1_midC4_500uA`` (1-3), ``rat2_C4_300uA`` / ``rat2_C5_300uA`` / ``rat2_C6_300uA`` (4-6), ``rat3_C4_300uA`` /
#: ``rat3_C5_200uA`` / ``rat3_C5_350uA`` / ``rat3_C6_300uA`` (7-10); the files in ``data/spinal/`` carry the same names and
#: the dataset README states "N = 9 biological replicates ... distinct physical implants performed across 4 rats".
SPINAL_SETUP_TO_RAT: dict[int, int] = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3, 10: 3}

#: Spinal sessions of the baseline run that predate the 2026-11-18 per-electrode-trials loader fix (task plan Step 19b;
#: ``data_note`` of ``output/benchmark/spinal/baseline/config.yaml``).
PRE_FIX_SPINAL_SESSIONS: tuple[int, ...] = (0, 2, 5, 7)

POOLED_LABEL: str = "pooled"
SPINAL_EXCL_LABEL: str = "spinal_excl_pre_fix"
POOLED_EXCL_LABEL: str = "pooled_excl_pre_fix"

#: Datasets whose ``subject`` is already the animal.
_SUBJECT_IS_ANIMAL: frozenset[str] = frozenset({"nhp", "5d_rat"})

#: Statistical families (own Holm correction each): the pre-registered regret outcomes and the exploratory ones.
FAMILY_REGRET: str = "pre_registered_regret"
FAMILY_EXPLORATORY: str = "exploratory_exploration_r2"


def animal_of(dataset: str, subject: int) -> str:
    """Return the animal label of a ``(dataset, subject)`` pair.

    Args:
        dataset: ``'nhp'``, ``'5d_rat'`` or ``'spinal'``.
        subject: The tidy ``subject`` value.

    Returns:
        ``'<dataset>/<animal index>'``.

    Raises:
        KeyError: If the dataset is unknown or a spinal setup is not in :data:`SPINAL_SETUP_TO_RAT`.
    """
    subject = int(subject)
    if dataset in _SUBJECT_IS_ANIMAL:
        return f"{dataset}/{subject}"
    if dataset == "spinal":
        if subject not in SPINAL_SETUP_TO_RAT:
            raise KeyError(f"spinal setup {subject} has no rat in SPINAL_SETUP_TO_RAT.")
        return f"spinal/{SPINAL_SETUP_TO_RAT[subject]}"
    raise KeyError(f"No animal mapping for dataset {dataset!r}.")


def animal_level_frame(frame: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """Reduce tidy rows to one row per ``(dataset, animal, model)``: repetitions, then channels, then animal.

    Also builds the sensitivity datasets (:data:`SPINAL_EXCL_LABEL`, :data:`POOLED_EXCL_LABEL`: spinal without
    :data:`PRE_FIX_SPINAL_SESSIONS`; an animal left without a session drops out) and the pooled copies
    (:data:`POOLED_LABEL`: every animal of every dataset).

    Args:
        frame: Tidy rows of one acquisition per model (columns ``dataset``, ``subject``, ``emg``, ``model``, ``rep``,
            ``metrics``), without any pooled copy.
        metrics: Outcome columns to reduce.

    Returns:
        Columns ``dataset``, ``animal``, ``model``, ``n_channels`` and ``metrics``.

    Raises:
        ValueError: If a metric is non-finite, or the models of a dataset do not share one channel set (animal means
            would then average different channels).
    """
    values = frame[list(metrics)].to_numpy(dtype=float)                           # [N, M]
    if not np.all(np.isfinite(values)):
        raise ValueError(f"animal_level_frame: non-finite value in {list(metrics)}.")
    per_channel = (frame.groupby(["dataset", "subject", "emg", "model"], sort=True)[list(metrics)].mean()
                   .reset_index())                                                # one row per channel x model
    channel_sets = per_channel.groupby(["dataset", "model"])[["subject", "emg"]].apply(
        lambda g: frozenset(zip(g["subject"], g["emg"])))
    for ds, sets in channel_sets.groupby(level="dataset"):
        if len(set(sets)) != 1:
            raise ValueError(f"animal_level_frame: the models of {ds!r} do not share one channel set.")
    per_channel["animal"] = [animal_of(d, s) for d, s in zip(per_channel["dataset"], per_channel["subject"])]
    per_channel["pre_fix"] = (per_channel["dataset"] == "spinal") & per_channel["subject"].isin(PRE_FIX_SPINAL_SESSIONS)

    def _reduce(rows: pd.DataFrame, dataset: str) -> pd.DataFrame:
        grouped = rows.groupby(["animal", "model"], sort=True)
        out = grouped[list(metrics)].mean()
        out["n_channels"] = grouped.size()
        return out.reset_index().assign(dataset=dataset)

    parts = [_reduce(per_channel[per_channel["dataset"] == ds], ds) for ds in sorted(per_channel["dataset"].unique())]
    parts.append(_reduce(per_channel, POOLED_LABEL))
    kept = per_channel[~per_channel["pre_fix"]]
    if per_channel["pre_fix"].any():
        parts.append(_reduce(kept[kept["dataset"] == "spinal"], SPINAL_EXCL_LABEL))
        parts.append(_reduce(kept, POOLED_EXCL_LABEL))
    cols = ["dataset", "animal", "model", "n_channels", *metrics]
    return pd.concat(parts, ignore_index=True)[cols]


def animal_tost_tables(
    animals: pd.DataFrame,
    pfns: Sequence[str],
    baselines: Sequence[str],
    margin: float,
    regret_metrics: Sequence[str],
    exploratory_metrics: Sequence[str],
) -> pd.DataFrame:
    """Paired TOST with the animal as the unit, one Holm family per ``(family, dataset, PFN)``.

    The pre-registered regret outcomes keep the family of the channel- and subject-level tables (metrics x baselines of
    one dataset and PFN), so their adjusted p-values are those of the pre-registered analysis at animal level. The
    exploration score and R2 were not pre-registered: their own family, labelled :data:`FAMILY_EXPLORATORY`, never
    enters the regret correction.

    Args:
        animals: Output of :func:`animal_level_frame`.
        pfns: Models tested (``model_a``).
        baselines: Models they are compared against (``model_b``).
        margin: Equivalence margin of the runs (range-normalised regret units; for the exploratory outcomes it is
            applied unchanged and carries no pre-registration).
        regret_metrics: Pre-registered outcomes.
        exploratory_metrics: Outcomes in the exploratory family.

    Returns:
        One row per family x dataset x comparison x metric (:func:`tost_table` columns plus ``family``).
    """
    tables = []
    for family, metrics in ((FAMILY_REGRET, regret_metrics), (FAMILY_EXPLORATORY, exploratory_metrics)):
        if not metrics:
            continue
        for pfn in pfns:
            table = tost_table(animals, [(pfn, b) for b in baselines], list(metrics), margin, by=["dataset"],
                               unit=("animal",))
            tables.append(table.assign(family=family))
    return pd.concat(tables, ignore_index=True)
