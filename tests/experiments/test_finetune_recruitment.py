"""Finetuning CLI of the recruitment-curve prior (plan Steps 6 and 7, ``experiments/finetune_recruitment.py``).

``finetune`` runs on the tiny random TabPFN stand-in of ``tests/models/pfn/finetune/conftest.py`` (CPU), injected through
the ``regressor_factory`` seam; ``evaluate`` runs on model-agnostic fakes (the ``surrogate_factory`` seam) and, once, on
the registered ``tabpfn_v2_5_rcft`` row loading a tiny checkpoint. Nothing here loads TabPFN-2.5.
"""
from __future__ import annotations

import copy
import importlib.util
import os
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

from pfns4neurostim import config as config_module  # noqa: E402
from pfns4neurostim.data.recruitment_prior.shards import COMPLETE_NAME, CONFIG_NAME  # noqa: E402
from pfns4neurostim.experiments import finetune_recruitment as ft  # noqa: E402
from pfns4neurostim.experiments.finetune_recruitment import (  # noqa: E402
    load_finetune_recruitment_config, main, run_evaluate, run_finetune, run_generate, summarise,
)
from pfns4neurostim.evaluation import recruitment_test as rt  # noqa: E402
from pfns4neurostim.models.pfn.finetune.checkpoint import save_checkpoint  # noqa: E402
from pfns4neurostim.models.pfn.finetune.loop import BEST_CHECKPOINT_NAME, FINAL_CHECKPOINT_NAME  # noqa: E402
from pfns4neurostim.models.registry import model_version  # noqa: E402

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_MVP = os.path.join(_ROOT, "configs", "experiment", "finetune_recruitment_mvp.yaml")
_GENERATOR = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")
_TEST_GENERATOR = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp_test.yaml")
_CONFTEST = os.path.join(_ROOT, "tests", "models", "pfn", "finetune", "conftest.py")
N_TRAIN, N_VALIDATION, N_TEST = 12, 3, 12   # N_TEST = 2 tasks at each of the 6 fixed context sizes


def _conftest() -> Any:
    """The finetune tests' conftest, loaded by path (its fixtures are not visible from this directory)."""
    spec = importlib.util.spec_from_file_location("finetune_conftest", _CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_regressor_factory() -> Any:
    """``regressor_factory`` that builds the tiny stand-in with the loop's settings."""
    module = _conftest()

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
    raw["test_generator_config"] = _TEST_GENERATOR
    raw["shard_root"] = str(tmp_path / "shards")
    raw["output_root"] = str(tmp_path / "runs")
    raw["shards"] = {"n_train": N_TRAIN, "n_validation": N_VALIDATION, "n_test": N_TEST, "shard_size": 6}
    raw["finetune"].update(learning_rate=1.0e-4, tasks_per_step=4, validation_interval_steps=1,
                           n_validation_tasks=N_VALIDATION, device="cpu")
    raw["evaluate"].update(models=["tabpfn_v2_5_rcft"], device="cpu", n_boot=50, log_every_tasks=5)
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_module, "CONFIG_ROOT", os.path.join(_ROOT, "configs"))   # model groups, from any cwd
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


def test_a_second_training_generator_shares_the_complete_test_split(config_path: str) -> None:
    """The test shards of an earlier version are checked and kept, not refused or rewritten."""
    cfg = load_finetune_recruitment_config(config_path)
    run_generate(cfg)
    shard = os.path.join(cfg.test_shard_dir, "test", COMPLETE_NAME)
    os.utime(shard, (1, 1))
    other = load_finetune_recruitment_config(config_path)
    other.generator["name"] = "another_version"
    assert other.shard_dir != cfg.shard_dir
    run_generate(other)
    assert os.path.getmtime(shard) == 1 and os.path.exists(os.path.join(other.shard_dir, "train", COMPLETE_NAME))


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


def test_loss_scale_measures_c_and_a_crps_run_trains_with_it(config_path: str) -> None:
    """Plan Step 9: `loss-scale` writes c; a run declared with crps_alpha > 0 and that c trains and logs both terms."""
    factory = _tiny_regressor_factory()
    assert main(["generate", "--config", config_path]) == 0
    assert main(["loss-scale", "--config", config_path, "--set", "finetune.loss_scale_steps=2"],
                regressor_factory=factory) == 0
    cfg = load_finetune_recruitment_config(config_path)
    out = os.path.join(cfg.runs_root, ft.LOSS_SCALE_DIR)
    table = pd.read_csv(os.path.join(out, ft.LOSS_SCALE_TABLE))
    with open(os.path.join(out, ft.LOSS_SCALE_RECORD), encoding="utf-8") as fh:
        record = yaml.safe_load(fh)
    assert len(table) == 2 and (table["crps_grad_norm"] > 0).all()
    assert record["crps_scale"] == pytest.approx(float(np.median(table["ce_grad_norm"] / table["crps_grad_norm"])))
    with pytest.raises(FileExistsError):
        main(["loss-scale", "--config", config_path, "--set", "finetune.loss_scale_steps=2"], regressor_factory=factory)
    c = record["crps_scale"]
    assert main(["finetune", "--config", config_path, "--set", "finetune.crps_alpha=0.5", f"finetune.crps_scale={c}",
                 "tag=crps_0.5"], regressor_factory=factory) == 0
    run_dir = os.path.join(cfg.runs_root, "crps_0.5")
    train = pd.read_csv(os.path.join(run_dir, ft.TRAIN_LOG_NAME))
    assert np.allclose(train["loss"], 0.5 * train["ce"] + 0.5 * c * train["crps"], rtol=1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# test split and evaluate (plan Step 7)
# ---------------------------------------------------------------------------------------------------------------------
class _Flat:
    """A stand-in that predicts a constant, so it never has a threshold or a half-maximal intensity."""

    raw_y = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.level = float(np.mean(y))

    def predict_marginals(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.full(X.shape[0], self.level), np.ones(X.shape[0])


def _fake_factory(name: str, params: dict[str, Any], device: str) -> Any:
    """Any registry name maps to the weight-free stand-in: a model-agnostic run is a config change only."""
    assert name in ("gp_mll", "tabpfn_v2_5")
    return _Flat()


def test_generate_also_writes_the_test_split_under_its_own_generator_id(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path)
    run_generate(cfg)
    assert cfg.test_generator_id != cfg.generator_id and cfg.test_shard_dir != cfg.shard_dir
    assert os.path.exists(os.path.join(cfg.test_shard_dir, "test", COMPLETE_NAME))
    assert not os.path.exists(os.path.join(cfg.shard_dir, "test"))
    with open(os.path.join(cfg.run_dir, ft.RESOLVED_CONFIG_NAME), encoding="utf-8") as fh:
        resolved = yaml.safe_load(fh)["resolved"]
    assert resolved["test_generator_id"] == cfg.test_generator_id
    with pytest.raises(FileExistsError):
        run_generate(cfg)


def test_test_set_and_evaluate_validation(config_path: str) -> None:
    with pytest.raises(ValueError, match="multiple of the 6 context sizes"):
        load_finetune_recruitment_config(config_path, ["shards.n_test=13"])
    with pytest.raises(ValueError, match="generator id of generator_config"):
        load_finetune_recruitment_config(config_path, [f"test_generator_config={_GENERATOR}"])
    with pytest.raises(KeyError):
        load_finetune_recruitment_config(config_path, ["evaluate.flor_nats=-20"])
    with pytest.raises(ValueError, match="online_y_scaler"):
        load_finetune_recruitment_config(config_path, ["evaluate.online_y_scaler=log"])
    with pytest.raises(ValueError, match="max_tasks"):
        load_finetune_recruitment_config(config_path, [f"evaluate.max_tasks={N_TEST + 1}"])
    with pytest.raises(ValueError, match="flat_signal_tolerance"):
        load_finetune_recruitment_config(config_path, ["evaluate.flat_signal_tolerance=1.5"])
    cfg = load_finetune_recruitment_config(config_path, ["evaluate.floor_nats=-20", "evaluate.n_boot=7"])
    assert cfg.evaluate_config().floor_nats == -20.0 and cfg.evaluate_config().n_boot == 7


def test_evaluate_refuses_missing_or_foreign_test_shards(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path, ["evaluate.models=[gp_mll]"])
    with pytest.raises(FileNotFoundError, match="generate"):
        run_evaluate(cfg, surrogate_factory=_fake_factory)
    run_generate(cfg)
    record_path = os.path.join(cfg.test_shard_dir, CONFIG_NAME)
    with open(record_path, encoding="utf-8") as fh:
        record = yaml.safe_load(fh)
    record["generator_config"]["test_seed"] = 99
    with open(record_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(record, fh)
    with pytest.raises(ValueError, match="stale or foreign"):
        run_evaluate(cfg, surrogate_factory=_fake_factory)


def test_evaluate_writes_tidy_and_summary_for_any_model_list(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path, ["evaluate.models=[gp_mll, tabpfn_v2_5]"])
    run_generate(cfg)
    summary = run_evaluate(cfg, surrogate_factory=_fake_factory)
    tidy = pd.read_csv(os.path.join(cfg.evaluate_dir, ft.TIDY_NAME))
    assert len(tidy) == 2 * N_TEST and set(tidy["model"]) == {"gp_mll", "tabpfn_v2_5"}
    assert set(tidy["context_size"]) == {5, 8, 10, 12, 20, 30} and set(tidy["family"]) == {"rectified_logistic"}
    assert set(tidy["moment_case"]) <= {"in_range", "late", "early"}
    assert set(rt.METRICS) <= set(tidy.columns) and {"task_index", "model_version", "n_query", "true_signal_share"} <= set(tidy.columns)
    assert (tidy["n_query"] == 128).all()
    on_disk = pd.read_csv(os.path.join(cfg.evaluate_dir, ft.SUMMARY_NAME))
    assert len(on_disk) == len(summary)
    # one row per model x (6 sizes + the pooled one) x metric; the flat models have no crossing anywhere
    assert len(summary) == 2 * 7 * (len(rt.METRICS) + 2) and {"cover_50", "cover_90", "crps_norm"} <= set(summary["metric"])
    pooled = summary[(summary["context_size"] == ft.ALL_SIZES) & (summary["model"] == "gp_mll")].set_index("metric")
    assert pooled.loc["threshold_err", "n_excluded"] == N_TEST and pooled.loc["half_max_err", "n_excluded"] == N_TEST
    assert pooled.loc["r2", "n_excluded"] == 0 and pooled.loc["r2", "n_tasks"] == N_TEST
    assert np.isnan(pooled.loc["threshold_err", "mean"])
    with open(os.path.join(cfg.evaluate_dir, ft.RESOLVED_CONFIG_NAME), encoding="utf-8") as fh:
        resolved = yaml.safe_load(fh)["resolved"]
    assert resolved["status"] == "finished" and resolved["excluded"]["gp_mll/threshold_err"] == N_TEST
    with pytest.raises(FileExistsError):
        run_evaluate(cfg, surrogate_factory=_fake_factory)
    run_evaluate(cfg, overwrite=True, surrogate_factory=_fake_factory)


def test_evaluate_max_tasks_scores_a_prefix(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path, ["evaluate.models=[gp_mll]", "evaluate.max_tasks=6"])
    run_generate(cfg)
    run_evaluate(cfg, surrogate_factory=_fake_factory)
    tidy = pd.read_csv(os.path.join(cfg.evaluate_dir, ft.TIDY_NAME))
    assert list(tidy["task_index"]) == list(range(6)) and sorted(tidy["context_size"]) == [5, 8, 10, 12, 20, 30]


def test_evaluate_with_the_registered_finetuned_row_end_to_end(config_path: str, tmp_path: Any) -> None:
    """The real path: build_surrogate(tabpfn_v2_5_rcft, checkpoint=...) on a tiny checkpoint, bar density and all."""
    checkpoint = str(tmp_path / "tiny.ckpt")
    save_checkpoint(_conftest().build_tiny_regressor(), checkpoint, {"step": 1})
    cfg = load_finetune_recruitment_config(config_path, [f"evaluate.checkpoint={checkpoint}", "evaluate.max_tasks=6"])
    assert main(["generate", "--config", config_path]) == 0
    assert main(["evaluate", "--config", config_path, "--set", f"evaluate.checkpoint={checkpoint}",
                 "evaluate.max_tasks=6"]) == 0
    tidy = pd.read_csv(os.path.join(cfg.evaluate_dir, ft.TIDY_NAME))
    assert len(tidy) == 6 and set(tidy["model"]) == {"tabpfn_v2_5_rcft"}
    assert (tidy["model_version"].str.len() > 12).all()                      # the version string carries the weights hash
    numeric = tidy[[m for m in rt.METRICS if m not in rt.EXCLUDABLE_METRICS]]
    assert np.isfinite(numeric.to_numpy()).all() and (tidy["sd_context"] > 0).all()
    with open(os.path.join(cfg.evaluate_dir, ft.RESOLVED_CONFIG_NAME), encoding="utf-8") as fh:
        resolved = yaml.safe_load(fh)["resolved"]
    assert resolved["checkpoint"] == checkpoint and len(resolved["checkpoint_hash"]) == 12
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        run_evaluate(load_finetune_recruitment_config(config_path), overwrite=True)   # run_dir/best.ckpt does not exist


def test_summarise_hand_values_and_exclusion_counts() -> None:
    rows = []
    for size, values in ((5, [1.0, 3.0]), (8, [2.0, 4.0])):
        for i, v in enumerate(values):
            row = {"model": "m", "model_version": "v1", "context_size": size}
            row.update({metric: 0.5 for metric in rt.METRICS})
            row["r2"] = v
            row["threshold_err"] = np.nan if (size == 5 and i == 0) else 0.1
            rows.append(row)
    summary = summarise(pd.DataFrame(rows), n_boot=200, ci_level=0.9, seed=1).set_index(["context_size", "metric"])
    assert summary.loc[(5, "r2"), "mean"] == pytest.approx(2.0) and summary.loc[(8, "r2"), "mean"] == pytest.approx(3.0)
    assert summary.loc[("all", "r2"), "mean"] == pytest.approx(2.5) and summary.loc[("all", "r2"), "n_tasks"] == 4
    assert summary.loc[(5, "r2"), "median"] == pytest.approx(2.0)
    med_lo, med_hi = summary.loc[(5, "r2"), ["median_ci_lo", "median_ci_hi"]]
    assert 1.0 <= med_lo <= med_hi <= 3.0
    low, high = summary.loc[(5, "r2"), ["ci_lo", "ci_hi"]]
    assert 1.0 <= low <= 2.0 <= high <= 3.0                                # a bootstrap of {1, 3}
    cell = summary.loc[(5, "threshold_err")]
    assert (cell["n_tasks"], cell["n_valid"], cell["n_excluded"]) == (2, 1, 1) and cell["mean"] == pytest.approx(0.1)
    assert summary.loc[("all", "threshold_err"), "n_excluded"] == 1
    bad = pd.DataFrame(rows)
    bad.loc[0, "r2"] = np.nan
    with pytest.raises(ValueError, match="non-finite r2"):
        summarise(bad, n_boot=10, ci_level=0.9, seed=1)
    flat = pd.DataFrame(rows)
    flat.loc[0, "r2_true"] = np.nan                                       # a flat true curve: excluded and counted
    cell = summarise(flat, n_boot=10, ci_level=0.9, seed=1).set_index(["context_size", "metric"]).loc[(5, "r2_true")]
    assert (cell["n_valid"], cell["n_excluded"]) == (1, 1)


def test_evaluate_keeps_the_scored_tasks_when_the_summary_fails(config_path: str, monkeypatch: Any) -> None:
    cfg = load_finetune_recruitment_config(config_path, ["evaluate.models=[gp_mll]", "evaluate.max_tasks=6"])
    run_generate(cfg)

    def _boom(*args: Any, **kwargs: Any) -> pd.DataFrame:
        raise ValueError("summary failed")

    monkeypatch.setattr(ft, "summarise", _boom)
    with pytest.raises(ValueError, match="summary failed"):
        run_evaluate(cfg, surrogate_factory=_fake_factory)
    assert len(pd.read_csv(os.path.join(cfg.evaluate_dir, ft.TIDY_NAME))) == 6
