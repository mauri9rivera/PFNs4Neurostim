"""Re-key cached synthetic drift_forecast cells to the per-scenario data cohort (one-off migration, 2026-12-08).

Until 2026-12-08 a synthetic cell's ``data_cohort`` digested the *whole* ``synthetic:`` block, so recalibrating the
migration and swap scenarios changed the key of every cell, the no-drift and uneven-gain ones included. Since then the
cell stamp digests only what the cell's own scenario depends on (``synthetic_drift.scenario_block``). This script copies
the cells of the scenarios whose inputs did not change to their new key, so they are reused rather than recomputed.

Safety: an implant is re-keyed only if its ``scenario_block`` is identical under the old run's block and the new
config's block (otherwise the script refuses it). Each cell is read through ``load_cell`` (identity verified) and written
through ``save_cell`` under the new identity; the old files are left in place (no deletion) and an existing target is
never overwritten.

Usage (one line)::

    python scripts/rekey_synthetic_drift_cells.py --old-run output/archive/cleanup_2026-12-26/neural-drift/drift-synthetic/forecast/baseline --config configs/experiment/drift_forecast_synthetic.yaml --implants synth_null_shuffle synth_gain_shuffle --dry-run
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any

import yaml

from pfns4neurostim.data import synthetic_drift as sd
from pfns4neurostim.evaluation.cache import cell_key, load_cell, save_cell
from pfns4neurostim.experiments.drift_forecast import data_cohort, load_drift_forecast_config

_DATASET = "synthetic"
_EXPERIMENT = "drift_forecast"


def rekey(old_run: str, config: str, implants: list[str], dry_run: bool) -> dict[str, dict[str, int]]:
    """Copy every cell of ``implants`` stamped with the old run's cohort to its per-scenario key.

    Args:
        old_run: Run directory of the old run (its ``config.yaml`` holds the old block and resolved cohort).
        config: The new experiment config.
        implants: Synthetic implants to re-key.
        dry_run: Count only; write nothing.

    Returns:
        Per implant: ``{"found", "written", "existing"}`` counts.

    Raises:
        ValueError: If an implant's scenario inputs differ between the old and new blocks, or the old run records no
            cohort.
    """
    with open(os.path.join(old_run, "config.yaml"), encoding="utf-8") as handle:
        old_cfg: dict[str, Any] = yaml.safe_load(handle)
    old_block, old_cohort = old_cfg["synthetic"], old_cfg.get("resolved", {}).get("data_cohort")
    if not old_cohort:
        raise ValueError(f"{old_run}/config.yaml records no resolved data_cohort")
    cfg = load_drift_forecast_config(config)
    new_block = cfg.raw["synthetic"]
    root = str(cfg.raw["cells_root"])
    stamps: dict[str, str] = {}
    for implant in implants:
        scenario = sd.scenario_of(implant, new_block)
        if sd.scenario_block(old_block, scenario) != sd.scenario_block(new_block, scenario):
            raise ValueError(f"{implant}: scenario {scenario!r} inputs changed between the blocks; its cells must rerun")
        stamps[implant] = data_cohort(_DATASET, new_block, implant)
    counts = {implant: {"found": 0, "written": 0, "existing": 0} for implant in implants}
    for path in sorted(glob.glob(os.path.join(root, _DATASET, _EXPERIMENT, "*.json"))):
        with open(path, encoding="utf-8") as handle:
            identity = json.load(handle)["identity"]
        implant = identity.get("implant")
        if identity.get("data_cohort") != old_cohort or implant not in stamps:
            continue
        counts[implant]["found"] += 1
        new_identity = {**identity, "data_cohort": stamps[implant]}
        new_key = cell_key(new_identity)
        if load_cell(root, _DATASET, _EXPERIMENT, new_key, new_identity) is not None:
            counts[implant]["existing"] += 1
            continue
        if dry_run:
            continue
        cell = load_cell(root, _DATASET, _EXPERIMENT, os.path.basename(path)[:-len(".json")], identity)
        if cell is None:
            raise ValueError(f"{path}: unreadable or its key does not match its identity")
        save_cell(root, _DATASET, _EXPERIMENT, new_key, new_identity, cell[0], cell[1])
        counts[implant]["written"] += 1
    return counts


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--old-run", required=True, help="old run directory (holds config.yaml)")
    parser.add_argument("--config", required=True, help="new drift_forecast experiment config")
    parser.add_argument("--implants", nargs="+", required=True, help="synthetic implants to re-key")
    parser.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    args = parser.parse_args()
    for implant, c in rekey(args.old_run, args.config, args.implants, args.dry_run).items():
        print(f"{implant}: {c['found']} old cells, {c['written']} written, {c['existing']} already at the new key"
              + (" (dry run)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
