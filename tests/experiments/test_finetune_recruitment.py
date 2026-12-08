"""Finetuning CLI of the recruitment-curve prior (plan Step 6, ``experiments/finetune_recruitment.py``).

``finetune`` runs on the tiny random TabPFN stand-in of ``tests/models/pfn/finetune/conftest.py`` (CPU), injected through
the ``regressor_factory`` seam; nothing here loads TabPFN-2.5.
"""
from __future__ import annotations

import copy
import importlib.util
import os
from typing import Any

import pytest
import yaml

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

from pfns4neurostim.data.recruitment_prior.shards import COMPLETE_NAME, CONFIG_NAME  # noqa: E402
from pfns4neurostim.experiments import finetune_recruitment as ft  # noqa: E402
from pfns4neurostim.experiments.finetune_recruitment import (  # noqa: E402
    load_finetune_recruitment_config, main, run_finetune, run_generate,
)
from pfns4neurostim.models.pfn.finetune.loop import BEST_CHECKPOINT_NAME, FINAL_CHECKPOINT_NAME  # noqa: E402
from pfns4neurostim.models.registry import model_version  # noqa: E402

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_MVP = os.path.join(_ROOT, "configs", "experiment", "finetune_recruitment_mvp.yaml")
_GENERATOR = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")
_CONFTEST = os.path.join(_ROOT, "tests", "models", "pfn", "finetune", "conftest.py")
N_TRAIN, N_VALIDATION = 12, 3


def _tiny_regressor_factory() -> Any:
    """``regressor_factory`` that builds the tiny stand-in with the loop's settings (conftest loaded by path)."""
    spec = importlib.util.spec_from_file_location("finetune_conftest", _CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def factory(config: Any) -> Any:
        return module.build_tiny_regressor(
            device=config.device, n_estimators=config.n_estimators_train, random_state=config.seed, fit_mode="batched",
            differentiable_input=False, ignore_pretraining_limits=True,
            inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": ft.Y_TRANSFORMS_OFF})

    return factory


@pytest.fixture
def config_path(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """The MVP config with tiny counts, CPU, and every path under ``tmp_path``."""
    with open(_MVP, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["generator_config"] = _GENERATOR
    raw["shard_root"] = str(tmp_path / "shards")
    raw["output_root"] = str(tmp_path / "runs")
    raw["shards"] = {"n_train": N_TRAIN, "n_validation": N_VALIDATION, "shard_size": 6}
    raw["finetune"].update(learning_rate=1.0e-4, tasks_per_step=4, validation_interval_steps=1,
                           n_validation_tasks=N_VALIDATION, device="cpu")
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return str(path)


def test_declared_config_loads_and_names_the_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(_ROOT)  # generator_config is a repo-relative path
    cfg = load_finetune_recruitment_config(_MVP)
    assert len(cfg.generator_id) == 12
    assert cfg.shard_dir.endswith(cfg.generator_id) and cfg.run_dir.endswith(os.path.join(cfg.generator_id, "baseline"))
    assert cfg.finetune_config().learning_rate == 1.0e-6


def test_generate_writes_shards_and_resolved_config(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path)
    directory = run_generate(cfg)
    assert directory == cfg.shard_dir
    for split in ("train", "validation"):
        assert os.path.exists(os.path.join(directory, split, COMPLETE_NAME))
    with open(os.path.join(directory, CONFIG_NAME), encoding="utf-8") as fh:
        assert yaml.safe_load(fh)["generator_id"] == cfg.generator_id
    with open(os.path.join(cfg.run_dir, ft.RESOLVED_CONFIG_NAME), encoding="utf-8") as fh:
        resolved = yaml.safe_load(fh)
    assert resolved["command"] == "generate"
    assert resolved["resolved"]["generator_id"] == cfg.generator_id
    assert resolved["resolved"]["base_model_version"] == model_version("tabpfn_v2_5")


def test_generate_refuses_overwrite_unless_asked(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path)
    run_generate(cfg)
    with pytest.raises(FileExistsError):
        run_generate(cfg)
    run_generate(cfg, overwrite=True)


def test_set_typo_raises(config_path: str) -> None:
    with pytest.raises(KeyError):
        load_finetune_recruitment_config(config_path, ["finetune.learnig_rate=1e-5"])


def test_set_coerces_scientific_notation(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path, ["finetune.learning_rate=3e-7", "finetune.tasks_per_step=2"])
    assert cfg.finetune_config().learning_rate == 3.0e-7 and cfg.finetune_config().tasks_per_step == 2


def test_validation_larger_than_split_raises(config_path: str) -> None:
    with pytest.raises(ValueError, match="n_validation_tasks"):
        load_finetune_recruitment_config(config_path, [f"finetune.n_validation_tasks={N_VALIDATION + 1}"])


def test_unknown_base_model_raises(config_path: str) -> None:
    with pytest.raises(ValueError, match="base_model"):
        load_finetune_recruitment_config(config_path, ["base_model=gp_mll"])


def test_finetune_without_shards_raises(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path)
    with pytest.raises(FileNotFoundError, match="generate"):
        run_finetune(cfg, regressor_factory=_tiny_regressor_factory())


def test_generator_id_mismatch_raises(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path)
    run_generate(cfg)
    record_path = os.path.join(cfg.shard_dir, CONFIG_NAME)
    with open(record_path, encoding="utf-8") as fh:
        record = yaml.safe_load(fh)
    record["generator_config"] = copy.deepcopy(record["generator_config"])
    record["generator_config"]["seed"] = 7  # shards written by a different generator, same folder name
    with open(record_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(record, fh)
    with pytest.raises(ValueError, match="stale or foreign"):
        run_finetune(cfg, regressor_factory=_tiny_regressor_factory())


def test_shard_count_mismatch_raises(config_path: str) -> None:
    run_generate(load_finetune_recruitment_config(config_path))
    cfg = load_finetune_recruitment_config(config_path, [f"shards.n_train={N_TRAIN + 6}"])
    with pytest.raises(ValueError, match="declares"):
        run_finetune(cfg, regressor_factory=_tiny_regressor_factory())


def test_finetune_end_to_end_writes_run_directory(config_path: str) -> None:
    factory = _tiny_regressor_factory()
    assert main(["generate", "--config", config_path]) == 0
    assert main(["finetune", "--config", config_path], regressor_factory=factory) == 0
    cfg = load_finetune_recruitment_config(config_path)
    for name in (BEST_CHECKPOINT_NAME, FINAL_CHECKPOINT_NAME):
        assert os.path.exists(os.path.join(cfg.run_dir, name))
    with open(os.path.join(cfg.run_dir, ft.RESOLVED_CONFIG_NAME), encoding="utf-8") as fh:
        resolved = yaml.safe_load(fh)
    assert resolved["command"] == "finetune"
    assert resolved["resolved"]["status"] == "finished"
    assert resolved["resolved"]["base_model_version"] == model_version("tabpfn_v2_5")
    result = resolved["resolved"]["result"]
    assert result["n_steps"] >= 1 and os.path.exists(result["train_log"]) and os.path.exists(result["validation_log"])
    assert len(result["best_model_version"]) == len(result["final_model_version"]) == 12  # the weights hash
    # a second run into the same directory is refused, and replaced under --overwrite
    with pytest.raises(FileExistsError):
        main(["finetune", "--config", config_path], regressor_factory=factory)
    assert main(["finetune", "--config", config_path, "--overwrite"], regressor_factory=factory) == 0
