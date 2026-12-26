"""BED two-tree layout (user, 2026-12-26): the finetuned model's rows live in their own run; figures read both runs."""
from __future__ import annotations

import glob
import os
from typing import Any

import pandas as pd
import pytest
import yaml

from pfns4neurostim.experiments.bed_reconstruction import load_bed_reconstruction_config
from pfns4neurostim.experiments.bed_reconstruction_figures import read_run_config, read_run_table, run_list

RC = "tabpfn_v2_5_rcft"
OVERLAYS = sorted(glob.glob("configs/experiment/finetuning/bed_reconstruction_*.yaml"))


def _write_run(root: Any, name: str, model: str) -> str:
    """A minimal run directory with one model on the shared random design."""
    run = str(root / name)
    os.makedirs(os.path.join(run, "tables"))
    key = {"task_id": ["t"], "rep": [0], "design_label": ["random"]}
    pd.DataFrame({**key, "reconstructor": [model], "auc": [0.1]}).to_csv(os.path.join(run, "tables", "cells.csv"),
                                                                         index=False)
    pd.DataFrame({**key, "query": [0], "site": [3]}).to_csv(os.path.join(run, "tables", "sequences.csv"), index=False)
    config = {"reconstructors": [model], "designs": [{"name": "random"}], "model_params": {model: {"device": "cpu"}},
              "resolved": {"model_versions": {model: f"v-{model}"}}}
    with open(os.path.join(run, "config.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh)
    return run


def test_two_runs_are_read_as_one(tmp_path: Any) -> None:
    """Cells stack, the shared random sequence is kept once, and the merged config names both models."""
    runs = [_write_run(tmp_path, "ft", RC), _write_run(tmp_path, "plain", "gp_mll")]
    assert set(read_run_table(runs, "cells")["reconstructor"]) == {RC, "gp_mll"}
    assert len(read_run_table(runs, "sequences")) == 1
    merged = read_run_config(runs)
    assert merged["reconstructors"] == [RC, "gp_mll"]
    assert len(merged["designs"]) == 1
    assert set(merged["resolved"]["model_versions"]) == set(merged["model_params"]) == {RC, "gp_mll"}


def test_overlapping_runs_are_refused(tmp_path: Any) -> None:
    """The same cell in two runs would be counted twice: the reader raises."""
    runs = [_write_run(tmp_path, "a", "gp_mll"), _write_run(tmp_path, "b", "gp_mll")]
    with pytest.raises(ValueError, match="more than one run"):
        read_run_table(runs, "cells")
    with pytest.raises(ValueError, match="no run"):
        run_list([])


@pytest.mark.parametrize("path", OVERLAYS)
def test_finetuning_configs_hold_only_the_finetuned_model(path: str) -> None:
    """No overlay reintroduces another model's rows, and no plain config holds the finetuned model."""
    raw = load_bed_reconstruction_config(path, []).raw
    assert raw["reconstructors"] == [RC]
    assert {m for d in raw["designs"] for m in (d["models"] or [])} == {RC}
    assert set(raw["model_params"]) == {RC} and raw["cross"] is False
    plain = load_bed_reconstruction_config(os.path.join("configs/experiment", os.path.basename(path)), []).raw
    assert RC not in plain["reconstructors"] and plain["cross"] is False
