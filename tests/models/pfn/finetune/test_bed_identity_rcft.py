"""BED cell identities of the ``tabpfn_v2_5_rcft`` row carry the checkpoint's weights hash (never its path)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.evaluation import reconstruction as rc
from pfns4neurostim.evaluation.cache import cell_key
from pfns4neurostim.experiments import bed_reconstruction as br
from pfns4neurostim.models.pfn.finetune.checkpoint import save_checkpoint
from pfns4neurostim.models.registry import model_version

KEY = "tabpfn_v2_5_rcft"
SEED = 7


def toy_tasks(data_root: str) -> list[ReconTask]:
    """``TASK_BUILDERS`` entry of this test: one 7 x 4 task (only identities are built, no model is fitted)."""
    a, b = np.meshgrid(np.linspace(0.0, 1.2, 7), np.array([0.1, 0.2, 0.4, 0.8]), indexing="ij")
    X = np.column_stack([a.ravel(), b.ravel()])                                   # [S, 2]
    f = np.tanh(3.0 * X[:, 0] * X[:, 1] / 0.4)                                    # [S]
    trials = tuple(np.array([v]) for v in f)
    return [ReconTask(task_id="toy/t0", dataset="toy", axes=("current", "pulse_width"), X_sites=X, trials=trials,
                      meta={"subject": "s0", "channel": "c0", "cohort": "toy-v1"})]


def _save_variant(tiny_regressor: Any, path: Path, shift: float) -> str:
    """Save the tiny model with every weight moved by ``shift`` (a stand-in for two finetuning runs)."""
    with torch.no_grad():
        for p in tiny_regressor.models_[0].parameters():
            p.add_(shift)
    save_checkpoint(tiny_regressor, str(path), {"shift": shift})
    return str(path)


def _config(tmp_path: Path, checkpoint: str, **rcft_params: Any) -> br.BedReconstructionConfig:
    raw = {
        "experiment": "bed_reconstruction",
        "tasks": {"builder": "toy", "args": {}, "select": {"subject": None}, "max_tasks": None},
        "data_root": str(tmp_path), "output_root": str(tmp_path / "out"), "cells_root": str(tmp_path / "cells"),
        "condition": None, "tag": "t", "seed": SEED, "device": "cpu", "n_reps": 1, "held_out": {"fraction": 0.25}, "requery": False,
        "online_y_scaler": "minmax", "budget": 6, "n_init": 2,
        "model_params": {KEY: {"checkpoint": checkpoint, **rcft_params}},
        "reconstructors": [KEY, "observed_mean"],
        "designs": [{"name": "max_variance", "kind": "active", "acquisition": "max_variance", "params": {},
                     "models": [KEY]}],
        "run_designs": None, "cross": True,
        "readouts": {"names": ["rmse_norm", "r2", "sigma_spearman"], "min_sites": 5},
        "figures": {"formats": ["svg"], "readout": "rmse_norm_heldout", "curves_exclude": ["observed_mean"],
                    "fit_summary": {"design_view": "deployment", "target_error": 0.3, "paired_model": KEY,
                                    "paired_against": ["observed_mean"], "calibration_readout": "sigma_spearman_heldout"},
                    "illustration": {"designs": [], "reps": [0], "max_tasks": 1, "snapshots": ["n_init", "budget"],
                                     "reconstructors": None, "interval": 0.8, "bands_2d": False, "layout_2d": "curves",
                                     "dense_points": 20, "check_atol": 1e-9, "device": "cpu", "workers": 1},
                    "elpd": None, "waveform_curves": None, "queries_to_tau": None},
    }
    path = os.path.join(str(tmp_path), "cfg.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    return br.load_bed_reconstruction_config(path)


def _identities(cfg: br.BedReconstructionConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    task = toy_tasks("")[0]
    split = rc.split_task(task, 0.25, SEED, np.array([], dtype=int))
    cell, _ = br.enumerate_cells(cfg)[0]
    design = br._design_identity(cfg, task, split, cell)
    return design, br._recon_identity(cfg, design, KEY)


@pytest.fixture(autouse=True)
def _toy_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(br.TASK_BUILDERS, "toy", f"{__name__}:toy_tasks")


def test_identity_carries_the_hash_and_differs_between_checkpoints(tiny_regressor: Any, tmp_path: Path) -> None:
    first = _save_variant(tiny_regressor, tmp_path / "a.ckpt", 0.01)
    second = _save_variant(tiny_regressor, tmp_path / "b.ckpt", 0.02)
    version_a, version_b = model_version(KEY, {"checkpoint": first}), model_version(KEY, {"checkpoint": second})
    assert version_a != version_b
    design_a, recon_a = _identities(_config(tmp_path, first))
    design_b, recon_b = _identities(_config(tmp_path, second))
    assert design_a["design_model_version"] == recon_a["reconstructor_version"] == version_a
    assert cell_key(design_a) != cell_key(design_b) and cell_key(recon_a) != cell_key(recon_b)


def test_identity_ignores_the_checkpoint_path_but_not_the_weights(tiny_regressor: Any, tmp_path: Path) -> None:
    original = _save_variant(tiny_regressor, tmp_path / "a.ckpt", 0.01)
    moved = str(tmp_path / "elsewhere.ckpt")
    shutil.copy(original, moved)
    design_a, recon_a = _identities(_config(tmp_path, original))
    design_b, recon_b = _identities(_config(tmp_path, moved))
    assert cell_key(design_a) == cell_key(design_b) and cell_key(recon_a) == cell_key(recon_b)
    assert "checkpoint" not in design_a["design_model_params"] and "checkpoint" not in recon_a["reconstructor_params"]


def test_forgetting_probe_stays_in_the_identity_but_not_in_the_version(tiny_regressor: Any, tmp_path: Path) -> None:
    path = _save_variant(tiny_regressor, tmp_path / "a.ckpt", 0.01)
    design_off, _ = _identities(_config(tmp_path, path))
    design_on, _ = _identities(_config(tmp_path, path, forgetting_probe=True))
    assert design_off["design_model_version"] == design_on["design_model_version"]
    assert cell_key(design_off) != cell_key(design_on)
