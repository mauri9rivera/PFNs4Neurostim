"""``finetune_recruitment figures`` and the ``figures:`` config block, on a fake run directory (no model, no GPU)."""
from __future__ import annotations

import copy
import os
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from pfns4neurostim import config as config_module
from pfns4neurostim.experiments import finetune_recruitment as ft
from pfns4neurostim.experiments.finetune_recruitment import load_finetune_recruitment_config, main, run_figures

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_MVP = os.path.join(_ROOT, "configs", "experiment", "finetune_recruitment_mvp.yaml")
_GENERATOR = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")
_TEST_GENERATOR = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp_test.yaml")
SIZES = [5, 8, 10, 12, 20, 30]
FINETUNED, UNTOUCHED = "tabpfn_v2_5_rcft", "tabpfn_v2_5"
RUNS = {"lr_3.0e-7": "3.0e-7", "lr_1.0e-5": "1.0e-5"}


def _raw(tmp_path: Any) -> dict[str, Any]:
    with open(_MVP, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["generator_config"], raw["test_generator_config"] = _GENERATOR, _TEST_GENERATOR
    raw["shard_root"], raw["output_root"] = str(tmp_path / "shards"), str(tmp_path / "runs")
    return raw


def _write(tmp_path: Any, raw: dict[str, Any], name: str = "experiment.yaml") -> str:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return str(path)


@pytest.fixture(autouse=True)
def _config_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config_module, "CONFIG_ROOT", os.path.join(_ROOT, "configs"))


def _summary(model: str, offset: float) -> pd.DataFrame:
    rows = []
    for size in [*SIZES, "all"]:
        for metric in ft.rt.METRICS:
            base = offset + (0.0 if size == "all" else float(size) / 100.0)
            rows.append({"model": model, "model_version": f"{model}-{offset}", "context_size": size, "metric": metric,
                         "n_tasks": 1667, "n_valid": 1667, "n_excluded": 0, "mean": base, "ci_lo": base - 0.1,
                         "ci_hi": base + 0.1, "median": base, "median_ci_lo": base - 0.1, "median_ci_hi": base + 0.1})
    return pd.DataFrame(rows)


def _fake_run(root: str, folder: str, offset: float) -> None:
    """One finished run: logs, ``evaluate/summary.csv`` and the evaluation's resolved config."""
    run = os.path.join(root, folder)
    os.makedirs(os.path.join(run, "evaluate"))
    k = np.arange(1, 9, dtype=float)
    pd.DataFrame({"step": k.astype(int), "tasks_seen": (16 * k).astype(int), "loss": 1.0 / k, "penalty": (k - 1) / 1e3,
                  "grad_norm": 2.0 + 0 * k, "step_skipped": [0, 0, 1, 0, 0, 0, 0, 0]}).to_csv(
        os.path.join(run, "train_log.csv"), index=False)
    pd.DataFrame({"step": [0, 4, 8], "tasks_seen": [0, 64, 128], "validation_loss": [0.7, 0.5 - offset / 10, 0.45],
                  "n_tasks": 978, "is_best": [1, 1, 0]}).to_csv(os.path.join(run, "validation_log.csv"), index=False)
    pd.concat([_summary(UNTOUCHED, 0.0), _summary(FINETUNED, offset)]).to_csv(
        os.path.join(run, "evaluate", "summary.csv"), index=False)
    with open(os.path.join(run, "evaluate", "config.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump({"evaluate": {"ci_level": 0.95}}, fh)


# --- the subcommand -------------------------------------------------------------------------------------------------
def test_figures_subcommand_writes_both_svgs_under_the_generator_folder(tmp_path: Any, capsys: pytest.CaptureFixture
                                                                        ) -> None:
    path = _write(tmp_path, {**_raw(tmp_path), "figures": {**_raw(tmp_path)["figures"], "runs": RUNS}})
    cfg = load_finetune_recruitment_config(path)
    for i, folder in enumerate(RUNS):
        _fake_run(cfg.runs_root, folder, 0.5 + 0.2 * i)
    assert main(["figures", "--config", path]) == 0
    out = os.path.join(cfg.runs_root, "figures")
    assert sorted(os.listdir(out)) == ["finetune_training_curves.svg", "synthetic_test_metrics.svg"]
    printed = capsys.readouterr().out
    assert "1 skipped step(s) left out" in printed and "finetune_training_curves.svg" in printed


def test_figures_reads_a_set_override_of_the_run_list(tmp_path: Any) -> None:
    raw = _raw(tmp_path)
    raw["figures"]["runs"] = RUNS
    path = _write(tmp_path, raw)
    cfg = load_finetune_recruitment_config(path, ["figures.output_dir=review"])
    for i, folder in enumerate(RUNS):
        _fake_run(cfg.runs_root, folder, 0.5 + 0.2 * i)
    written = run_figures(cfg)
    assert all(os.path.dirname(p).endswith("review") for p in written)


def test_figures_fail_clearly_on_a_missing_run(tmp_path: Any) -> None:
    raw = _raw(tmp_path)
    raw["figures"]["runs"] = RUNS
    cfg = load_finetune_recruitment_config(_write(tmp_path, raw))
    with pytest.raises(FileNotFoundError, match="train_log.csv"):
        run_figures(cfg)


def test_figures_refuse_evaluations_with_different_ci_levels(tmp_path: Any) -> None:
    raw = _raw(tmp_path)
    raw["figures"]["runs"] = RUNS
    cfg = load_finetune_recruitment_config(_write(tmp_path, raw))
    for i, folder in enumerate(RUNS):
        _fake_run(cfg.runs_root, folder, 0.5 + 0.2 * i)
    with open(os.path.join(cfg.runs_root, "lr_1.0e-5", "evaluate", "config.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump({"evaluate": {"ci_level": 0.9}}, fh)
    with pytest.raises(ValueError, match="CI levels"):
        run_figures(cfg)


# --- the config block -----------------------------------------------------------------------------------------------
def test_the_shipped_config_declares_the_step_7_sweep_as_quoted_run_folders() -> None:
    with open(_MVP, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    assert raw["figures"]["runs"] == {"lr_3.0e-7": "3.0e-7", "lr_1.0e-6": "1.0e-6", "lr_1.0e-5": "1.0e-5"}
    fig = load_finetune_recruitment_config(_MVP).figures_config()
    assert list(fig.runs) == ["lr_3.0e-7", "lr_1.0e-6", "lr_1.0e-5"] and fig.test_metrics["r2"] == "median"


def _load_with(tmp_path: Any, **figures: Any) -> Any:
    raw = _raw(tmp_path)
    raw["figures"] = {**copy.deepcopy(raw["figures"]), **figures}
    return load_finetune_recruitment_config(_write(tmp_path, raw))


@pytest.mark.parametrize("figures, message", [
    ({"runs": {}}, "at least one run"),
    ({"finetuned_model": UNTOUCHED}, "must differ"),
    ({"smoothing_window": 0}, "smoothing_window"),
    ({"smoothing_min_periods": 500}, "smoothing_min_periods"),
    ({"test_metrics": {"r2": "median"}}, "test_metrics"),
    ({"test_metrics": {"r2": "mode", "elpd": "mean", "threshold_err": "mean", "half_max_err": "mean",
                       "r2_true": "median"}}, "test_metrics"),
    ({"context_sizes": [5, 7]}, "context_sizes"),
    ({"context_sizes": []}, "context_sizes"),
    ({"output_dir": "a/b"}, "output_dir"),
])
def test_invalid_figures_values_raise(tmp_path: Any, figures: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _load_with(tmp_path, **figures)


def test_a_missing_or_unknown_figures_key_raises(tmp_path: Any) -> None:
    raw = _raw(tmp_path)
    del raw["figures"]["output_dir"]
    with pytest.raises(ValueError, match="missing key"):
        load_finetune_recruitment_config(_write(tmp_path, raw))
    raw = _raw(tmp_path)
    raw["figures"]["colour"] = "red"
    with pytest.raises(ValueError, match="unknown key"):
        load_finetune_recruitment_config(_write(tmp_path, raw, "other.yaml"))
    raw = _raw(tmp_path)
    del raw["figures"]
    with pytest.raises(ValueError, match="figures"):
        load_finetune_recruitment_config(_write(tmp_path, raw, "third.yaml"))
