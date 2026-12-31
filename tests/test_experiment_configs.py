"""Every experiment YAML in configs/experiment/ must load and validate (no data, no GPU).

Guards against a config naming a group file that does not exist (2026-09-25: a model was added to the
PFN-benchmark configs without its `configs/model/<name>.yaml`, so the configs failed only when a job started).
"""
from __future__ import annotations

import glob
import os

import pytest
import yaml

from pfns4neurostim.config import load_experiment_config
from pfns4neurostim.experiments.bed_reconstruction import load_bed_reconstruction_config
from pfns4neurostim.experiments.bed_screening import load_bed_screening_config
from pfns4neurostim.experiments.drift_diagnostics import load_drift_diagnostics_config
from pfns4neurostim.experiments.drift_forecast import load_drift_forecast_config
from pfns4neurostim.experiments.drift_forecast_sessions import load_sessions_config
from pfns4neurostim.experiments.drift_sessions_illustration import load_illustration_config
from pfns4neurostim.experiments.drift_tracking_speed import load_tracking_config
from pfns4neurostim.experiments.finetune_recruitment import load_finetune_recruitment_config
from pfns4neurostim.analysis.drift_noise import load_drift_noise_config
from pfns4neurostim.experiments.mechanism import load_mechanism_config

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CONFIGS = sorted(glob.glob(os.path.join(_ROOT, "configs", "experiment", "*.yaml")))


@pytest.mark.parametrize("path", _CONFIGS, ids=lambda p: os.path.basename(p))
def test_experiment_config_loads(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(_ROOT)   # group files resolve relative to the repository root
    if os.path.basename(path).startswith("mechanism_"):
        load_mechanism_config(path)
    elif os.path.basename(path).startswith("bed_screening_"):
        load_bed_screening_config(path)
    elif os.path.basename(path).startswith("bed_reconstruction_"):
        load_bed_reconstruction_config(path)
    elif os.path.basename(path).startswith("drift_diagnostics_"):
        load_drift_diagnostics_config(path)
    elif os.path.basename(path).startswith("drift_forecast_sessions_"):
        load_sessions_config(path)
    elif os.path.basename(path) == "drift_sessions_illustration.yaml":
        load_illustration_config(path)
    elif os.path.basename(path) == "drift_tracking_speed.yaml":
        load_tracking_config(path)
    elif os.path.basename(path).startswith("drift_forecast_"):
        load_drift_forecast_config(path)
    elif os.path.basename(path).startswith("finetune_recruitment_"):
        load_finetune_recruitment_config(path)
    elif os.path.basename(path).startswith("drift_synthetic_noise_"):
        load_drift_noise_config(path)
    elif os.path.basename(path) == "bed_loo_elpd.yaml":   # read as plain YAML by scripts/bed_loo_elpd.py, no experiment runner
        with open(path, encoding="utf-8") as f:
            cfg_loo = yaml.safe_load(f)
        roles = set(cfg_loo["models"].values())
        assert cfg_loo["datasets"] and all(roles <= set(d) for d in cfg_loo["datasets"].values())
    elif os.path.basename(path) == "bed_hierarchical_r2.yaml":   # read as plain YAML by scripts/bed_hierarchical_r2.py
        with open(path, encoding="utf-8") as f:
            cfg_r2 = yaml.safe_load(f)
        assert os.path.isfile(cfg_r2["model"])
        assert cfg_r2["datasets"] and all(min(d["first"]) >= cfg_r2["min_count"] for d in cfg_r2["datasets"].values())
    else:
        cfg = load_experiment_config(path)
        assert cfg.models, f"{path}: no models"


def test_spinal_budgets_fit_the_grid() -> None:
    """Spinal runs on an 8x8 grid: a budget above 64 sites would be undefined."""
    for path in _CONFIGS:
        if path.endswith("_spinal.yaml") and not os.path.basename(path).startswith(("mechanism_", "drift_diagnostics_", "drift_forecast_", "finetune_recruitment_")):
            assert load_experiment_config(path).budget <= 64, path
