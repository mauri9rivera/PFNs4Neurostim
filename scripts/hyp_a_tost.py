"""Hyp A equivalence: paired TOST of TabPFN-2.5 against each baseline, per dataset and pooled (task plan A6 / A8).

Pools the Hyp A baseline runs (``benchmark/<ds>/baseline``, since 2026-11-19; ``evaluation/pooling.py``) itself, keeps
each model under its headline acquisition, and tests the co-primary regret outcomes
of research_design.md (Hyp A): recommended-site regret, best-queried simple regret, and cumulative regret as the **mean
per-query regret** (``cumulative_regret / budget``, so all three share the range-normalized units of the pre-registered
margin, read from the runs' ``equivalence_margin``). The unit is a channel (repetitions averaged within it); a
subject-level table (channels averaged within a subject) is the sensitivity check for channel non-independence. Holm
correction over metrics x comparisons within each dataset. Equivalence is the Hyp A claim only against GP-MLL; against
GP-fixed and Random the CI of the difference is the readout (superiority when it lies below 0).

TabPFN-2.5 is the pre-registered PFN. TabICL (added 2026-10-22, user) is tested the same way in its **own** Holm family,
so TabPFN-2.5's family -- and its adjusted p-values -- are exactly the pre-registered ones.

    python scripts/hyp_a_tost.py
    python scripts/hyp_a_tost.py --out output/benchmark/hyp_a_tost.csv
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from pfns4neurostim.evaluation.pooling import pool_runs
from pfns4neurostim.evaluation.results import read_config
from pfns4neurostim.evaluation.stats import tost_table

DEFAULT_OUT: str = "output/benchmark/hyp_a_tost.csv"
OUTPUT_ROOT: str = "output"
DATASETS: tuple[str, ...] = ("nhp", "5d_rat", "spinal")
POOLED_LABEL: str = "pooled"
#: Each model under its headline acquisition (random search serves the `random` acquisition only).
#: GPs on ts_joint since 2026-11-19 (user): the baseline run holds no ts_marginal GP rows. The workshop TOST of 2026-11-06
#: (GPs on ts_marginal) is archived under output/archive/cleanup_2026-11-19/aggregated/.
ARMS: tuple[tuple[str, str], ...] = (("tabpfn_v2_5", "ts_marginal"), ("tabicl", "ts_marginal"), ("gp_mll", "ts_joint"),
                                     ("gp_naive", "ts_joint"), ("random", "random"))
#: The PFNs tested, each against every baseline in a Holm family of its own (TabPFN-2.5 first: pre-registered).
PFNS: tuple[str, ...] = ("tabpfn_v2_5", "tabicl")
BASELINES: tuple[str, ...] = ("gp_mll", "gp_naive", "random")
METRICS: list[str] = ["recommended_regret", "best_queried_regret", "mean_query_regret"]
UNITS: dict[str, tuple[str, ...]] = {"channel": ("dataset", "subject", "emg"), "subject": ("dataset", "subject")}


def hyp_a_frame(pooled: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Select the Hyp A rows of the canonical runs and derive the mean per-query regret.

    Args:
        pooled: Pooled tidy table of the baseline runs (:func:`pool_runs`).

    Returns:
        ``(frame, margin)``; ``frame`` holds every dataset's rows plus a copy labelled :data:`POOLED_LABEL`.

    Raises:
        ValueError: If a dataset's run is missing or the runs disagree on the margin.
    """
    run_dirs = {ds: f"benchmark/{ds}/baseline" for ds in DATASETS}
    missing = [d for d in run_dirs.values() if d not in set(pooled["run_dir"])]
    if missing:
        raise ValueError(f"Hyp A runs missing from the pooled table: {missing}")
    margins = {float(read_config(os.path.join(OUTPUT_ROOT, d))["equivalence_margin"]) for d in run_dirs.values()}
    if len(margins) != 1:
        raise ValueError(f"Hyp A runs disagree on equivalence_margin: {sorted(margins)}")
    keep = pooled["run_dir"].isin(run_dirs.values())
    arm = pd.Series(False, index=pooled.index)
    for model, acq in ARMS:
        arm |= (pooled["model"] == model) & (pooled["acq_label"] == acq)
    frame = pooled[keep & arm].copy()
    frame["mean_query_regret"] = frame["cumulative_regret"] / frame["budget"]
    both = pd.concat([frame, frame.assign(dataset=POOLED_LABEL, subject=frame["dataset"] + "/" + frame["subject"].astype(str))])
    return both, margins.pop()


def main() -> None:
    """Run the channel- and subject-level TOST tables and write them."""
    parser = argparse.ArgumentParser(description="Hyp A paired TOST per dataset and pooled.")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    pooled = pool_runs([os.path.join(OUTPUT_ROOT, "benchmark", ds, "baseline") for ds in DATASETS], OUTPUT_ROOT)
    frame, margin = hyp_a_frame(pooled)
    tables = [tost_table(frame, [(pfn, b) for b in BASELINES], METRICS, margin, by=["dataset"], unit=unit)
              .assign(level=level) for pfn in PFNS for level, unit in UNITS.items()]
    out = pd.concat(tables, ignore_index=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    cols = ["level", "dataset", "model_a", "model_b", "metric", "n", "mean_diff", "ci_lo", "ci_hi", "tost_p_holm",
            "equivalent_holm"]
    with pd.option_context("display.width", 200, "display.max_rows", 300):
        print(f"margin = {margin}  (differences are model_a minus model_b; 90% CI; one Holm family per model_a)")
        print(out[cols].round(4).to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
