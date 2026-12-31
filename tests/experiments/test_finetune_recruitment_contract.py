"""Adversarial contract tests of the finetuning CLI (plan Step 6, ``experiments/finetune_recruitment.py``).

Written independently of ``test_finetune_recruitment.py`` (which covers the happy path, typos, id mismatch and count
mismatch). Each test pins one behaviour of the Step 6 contract or the fail-fast rules. The five bugs this file first
found (learning rate checked only after the model was built, int truncation, stale checkpoints after a crashed
``--overwrite`` run, a resolved config that did not reload) are fixed; their tests now pass.
"""
from __future__ import annotations

import copy
import dataclasses
import filecmp
import importlib.util
import os
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import yaml

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

from pfns4neurostim import __main__ as cli  # noqa: E402
from pfns4neurostim.data.recruitment_prior.shards import read_shards  # noqa: E402
from pfns4neurostim.experiments import finetune_recruitment as ft  # noqa: E402
from pfns4neurostim.experiments.finetune_recruitment import (  # noqa: E402
    build_base_regressor, load_finetune_recruitment_config, main, run_finetune, run_generate,
)
from pfns4neurostim.models.pfn.finetune.loop import (  # noqa: E402
    FINAL_CHECKPOINT_NAME, FinetuneConfig, FinetuneResult,
)

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_MVP = os.path.join(_ROOT, "configs", "experiment", "finetune_recruitment_mvp.yaml")
_GENERATOR = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")
_TEST_GENERATOR = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp_test.yaml")
_CONFTEST = os.path.join(_ROOT, "tests", "models", "pfn", "finetune", "conftest.py")
N_TRAIN, N_VALIDATION, SHARD_SIZE = 12, 3, 6
N_TEST = 6   # one task per fixed context size
TASKS_PER_STEP = 4
FIELDS = [f.name for f in dataclasses.fields(FinetuneConfig)]


# ----------------------------------------------------------------------------------------------------------------------
# fixtures and helpers
# ----------------------------------------------------------------------------------------------------------------------
def _tiny_regressor_factory() -> Any:
    """``regressor_factory`` building the tiny CPU stand-in of the finetune conftest, loaded by path."""
    spec = importlib.util.spec_from_file_location("finetune_conftest_contract", _CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def factory(config: Any) -> Any:
        return module.build_tiny_regressor(
            device=config.device, n_estimators=config.n_estimators_train, random_state=config.seed, fit_mode="batched",
            differentiable_input=False, ignore_pretraining_limits=True,
            inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": ft.Y_TRANSFORMS_OFF})

    return factory


def _crashing_factory(after_forward_calls: int) -> Any:
    """Tiny regressor whose ``forward`` raises on call number ``after_forward_calls + 1`` (a crash inside training)."""
    base = _tiny_regressor_factory()

    def factory(config: Any) -> Any:
        regressor = base(config)
        real_forward = regressor.forward
        calls = {"n": 0}

        def forward(*args: Any, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] > after_forward_calls:
                raise RuntimeError("injected crash")
            return real_forward(*args, **kwargs)

        regressor.forward = forward
        return regressor

    return factory


@pytest.fixture
def raw_config(tmp_path: Any) -> dict[str, Any]:
    with open(_MVP, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["generator_config"] = _GENERATOR
    raw["test_generator_config"] = _TEST_GENERATOR
    raw["shard_root"] = str(tmp_path / "shards")
    raw["output_root"] = str(tmp_path / "runs")
    raw["shards"] = {"n_train": N_TRAIN, "n_validation": N_VALIDATION, "n_test": N_TEST, "shard_size": SHARD_SIZE}
    raw["finetune"].update(learning_rate=1.0e-4, tasks_per_step=TASKS_PER_STEP, validation_interval_steps=1,
                           n_validation_tasks=N_VALIDATION, device="cpu")
    return raw


def _write_config(tmp_path: Any, raw: dict[str, Any], name: str = "experiment.yaml") -> str:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return str(path)


@pytest.fixture
def config_path(tmp_path: Any, raw_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.chdir(tmp_path)
    return _write_config(tmp_path, raw_config)


def _tree(directory: str) -> dict[str, bytes]:
    """Every file under ``directory`` (relative, ``/``-separated) with its bytes."""
    out = {}
    for dirpath, _, names in os.walk(directory):
        for name in names:
            full = os.path.join(dirpath, name)
            with open(full, "rb") as fh:
                out[os.path.relpath(full, directory).replace(os.sep, "/")] = fh.read()
    return out


def _resolved(cfg: Any) -> dict[str, Any]:
    with open(os.path.join(cfg.run_dir, ft.RESOLVED_CONFIG_NAME), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ----------------------------------------------------------------------------------------------------------------------
# the generator file is unreachable by --set
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("token", [
    "generator.seed=5",                       # no such key at the top level
    "generator_config.seed=5",                # generator_config is a path string, not a mapping
    "generator_config.family.weights=1",      # nested key into the generator YAML
    "generator_config.noise.snr_db=[0,1]",
    "seed=5",                                 # the generator's own key, at the experiment top level
    "validation_seed=5",
    "family.weights.gp_warp=1.0",
])
def test_set_cannot_reach_generator_yaml_keys(config_path: str, token: str) -> None:
    baseline = load_finetune_recruitment_config(config_path)
    with pytest.raises(KeyError):
        load_finetune_recruitment_config(config_path, [token])
    assert load_finetune_recruitment_config(config_path).generator_id == baseline.generator_id


def test_generator_id_depends_only_on_the_generator_file(config_path: str) -> None:
    baseline = load_finetune_recruitment_config(config_path)
    overrides = ["tag=other", "finetune.learning_rate=3.0e-7", "finetune.tasks_per_step=2", "shards.n_train=6",
                 "shards.shard_size=3", "shard_root=elsewhere", "output_root=also_elsewhere", "finetune.seed=1"]
    cfg = load_finetune_recruitment_config(config_path, overrides)
    assert cfg.generator_id == baseline.generator_id and cfg.generator == baseline.generator
    assert os.path.basename(cfg.shard_dir) == os.path.basename(baseline.shard_dir)
    assert cfg.run_dir != baseline.run_dir  # tag and output_root do move the run directory, never the shard id


def test_generator_config_is_read_as_plain_yaml_not_composed(config_path: str, raw_config: dict[str, Any], tmp_path: Any) -> None:
    """A ``defaults:`` block in the generator file is data, not a composition directive."""
    with open(_GENERATOR, encoding="utf-8") as fh:
        gen = yaml.safe_load(fh)
    gen["defaults"] = {"dataset": "nhp"}
    gen_path = tmp_path / "gen_with_defaults.yaml"
    gen_path.write_text(yaml.safe_dump(gen), encoding="utf-8")
    raw_config["generator_config"] = str(gen_path)
    cfg = load_finetune_recruitment_config(_write_config(tmp_path, raw_config, "exp2.yaml"))
    assert cfg.generator == gen


# ----------------------------------------------------------------------------------------------------------------------
# FinetuneConfig <-> YAML
# ----------------------------------------------------------------------------------------------------------------------
def test_declared_finetune_block_has_exactly_the_config_fields() -> None:
    with open(_MVP, encoding="utf-8") as fh:
        block = yaml.safe_load(fh)["finetune"]
    assert set(block) == set(FIELDS)


def test_every_field_survives_the_yaml_to_settings_hand_off(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path)
    block = cfg.raw["finetune"]
    settings = cfg.finetune_config()
    assert settings == FinetuneConfig(**block)  # same values, nothing dropped, nothing defaulted
    for name in FIELDS:
        assert getattr(settings, name) == block[name], name


_NEW_VALUES: dict[str, Any] = {
    "learning_rate": 2.5e-5, "l2sp_weight": 0.5, "weight_decay": 0.25, "grad_clip_norm": 3.0, "tasks_per_step": 7,
    "n_passes": 3, "n_estimators_train": 3, "n_estimators_validation": 4, "validation_interval_steps": 9,
    "n_validation_tasks": 2, "seed": 11, "device": "cpu", "crps_alpha": 0.5, "crps_scale": 7.5, "loss_scale_steps": 3,
    "param_alpha": 0.25, "param_scale_threshold": 3.0, "param_scale_s50": 4.0, "param_scale_saturation": 5.0, "param_tau": 0.05,
}
#: Fields that need another one declared alongside: a CRPS weight needs a measured scale (the loader refuses a null one).
_COMPANIONS: dict[str, dict[str, Any]] = {"crps_alpha": {"crps_scale": 7.5}}


def test_new_values_cover_every_field() -> None:
    assert set(_NEW_VALUES) == set(FIELDS)


@pytest.mark.parametrize("name", FIELDS)
def test_each_field_is_reachable_by_set_and_only_it_changes(config_path: str, name: str) -> None:
    before = load_finetune_recruitment_config(config_path).finetune_config()
    value = _NEW_VALUES[name]
    companions = _COMPANIONS.get(name, {})
    sets = [f"finetune.{name}={value}", *(f"finetune.{k}={v}" for k, v in companions.items())]
    after = load_finetune_recruitment_config(config_path, sets).finetune_config()
    assert getattr(after, name) == value
    assert type(getattr(after, name)) is type(getattr(before, name))
    for other in FIELDS:
        if other != name and other not in companions:
            assert getattr(after, other) == getattr(before, other), other


def test_crps_weight_without_a_measured_scale_is_refused(config_path: str) -> None:
    with pytest.raises(ValueError, match="crps_scale is null"):
        load_finetune_recruitment_config(config_path, ["finetune.crps_alpha=0.5", "finetune.crps_scale=null"])
    unmeasured = load_finetune_recruitment_config(config_path, ["finetune.crps_scale=null"]).finetune_config()
    assert unmeasured.crps_alpha == 0.0 and unmeasured.crps_scale == 1.0   # a CE-only run may leave it unmeasured
    ok = load_finetune_recruitment_config(config_path, ["finetune.crps_alpha=1.0", "finetune.crps_scale=2.5"])
    assert ok.finetune_config().crps_alpha == 1.0 and ok.finetune_config().crps_scale == 2.5


def test_yaml_with_unknown_missing_or_extra_keys_is_refused(tmp_path: Any, raw_config: dict[str, Any]) -> None:
    def broken(mutate: Any, name: str) -> str:
        raw = copy.deepcopy(raw_config)
        mutate(raw)
        return _write_config(tmp_path, raw, name)

    with pytest.raises(ValueError, match="unknown"):
        load_finetune_recruitment_config(broken(lambda r: r["finetune"].update(learnig_rate=1e-5), "a.yaml"))
    with pytest.raises(ValueError, match="missing"):
        load_finetune_recruitment_config(broken(lambda r: r["finetune"].pop("learning_rate"), "b.yaml"))
    with pytest.raises(ValueError, match="unknown"):
        load_finetune_recruitment_config(broken(lambda r: r.update(extra=1), "c.yaml"))
    with pytest.raises(ValueError, match="missing"):
        load_finetune_recruitment_config(broken(lambda r: r["shards"].pop("shard_size"), "d.yaml"))
    with pytest.raises(ValueError, match="experiment"):
        load_finetune_recruitment_config(broken(lambda r: r.update(experiment="hyp_a"), "e.yaml"))


def test_run_finetune_hands_the_full_settings_to_the_loop(config_path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_finetune_recruitment_config(config_path, ["finetune.n_passes=2", "finetune.weight_decay=0.25"])
    run_generate(cfg)
    seen: dict[str, Any] = {}

    def spy(regressor: Any, shard_dir: str, out_dir: str, config: FinetuneConfig) -> FinetuneResult:
        seen.update(regressor=regressor, shard_dir=shard_dir, out_dir=out_dir, config=config)
        return FinetuneResult(**{f.name: ("x" if f.type == "str" else 1) for f in dataclasses.fields(FinetuneResult)})

    monkeypatch.setattr(ft, "finetune", spy)
    factory_args: list[Any] = []

    def factory(config: FinetuneConfig) -> str:
        factory_args.append(config)
        return "regressor-sentinel"

    run_finetune(cfg, regressor_factory=factory)
    assert seen["config"] == cfg.finetune_config() == factory_args[0]
    assert seen["config"].n_passes == 2 and seen["config"].weight_decay == 0.25
    assert seen["regressor"] == "regressor-sentinel"
    assert (seen["shard_dir"], seen["out_dir"]) == (cfg.shard_dir, cfg.run_dir)
    assert _resolved(cfg)["resolved"]["status"] == "finished"


def test_base_regressor_follows_the_run_settings() -> None:
    settings = FinetuneConfig(learning_rate=1e-5, n_estimators_train=3, seed=5, device="cpu")
    regressor = build_base_regressor(settings)
    assert (regressor.device, regressor.n_estimators, regressor.random_state) == ("cpu", 3, 5)
    assert regressor.fit_mode == "batched" and regressor.differentiable_input is False
    assert regressor.ignore_pretraining_limits is True
    assert tuple(regressor.inference_config["REGRESSION_Y_PREPROCESS_TRANSFORMS"]) == (None,)
    assert not hasattr(regressor, "models_")  # nothing loaded: the loop initialises the models exactly once


# ----------------------------------------------------------------------------------------------------------------------
# --set coercion
# ----------------------------------------------------------------------------------------------------------------------
def test_set_coercion_types(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path, [
        "finetune.tasks_per_step=8", "finetune.device=cpu", "finetune.learning_rate=3e-7", "finetune.l2sp_weight=0",
        "finetune.seed=7", "finetune.grad_clip_norm=2"])
    s = cfg.finetune_config()
    assert s.tasks_per_step == 8 and type(s.tasks_per_step) is int
    assert s.device == "cpu" and type(s.device) is str
    assert s.learning_rate == 3.0e-7 and type(s.learning_rate) is float
    assert s.l2sp_weight == 0.0 and type(s.l2sp_weight) is float          # YAML int 0 becomes the declared float
    assert s.grad_clip_norm == 2.0 and type(s.grad_clip_norm) is float
    assert s.seed == 7 and type(s.seed) is int


@pytest.mark.parametrize("token", ["finetune.learning_rate=abc", "finetune.learning_rate=[1, 2]",
                                   "finetune.learning_rate=null", "finetune.tasks_per_step=many"])
def test_non_numeric_values_raise(config_path: str, token: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        load_finetune_recruitment_config(config_path, [token])


@pytest.mark.parametrize("token", ["shards.n_train=0", "shards.n_validation=-1", "shards.shard_size=0"])
def test_non_positive_counts_raise_at_load(config_path: str, token: str) -> None:
    with pytest.raises(ValueError, match="must be >= 1"):
        load_finetune_recruitment_config(config_path, [token])


@pytest.mark.parametrize("token", ["finetune.tasks_per_step=0", "finetune.n_passes=-1",
                                   "finetune.learning_rate=-1e-5", "finetune.learning_rate=.nan",
                                   "finetune.learning_rate=.inf"])
def test_invalid_settings_are_refused_by_run_finetune(config_path: str, token: str) -> None:
    """A bad value is refused at load; a config built in code with that value is refused by the run itself."""
    with pytest.raises(ValueError):
        load_finetune_recruitment_config(config_path, [token])
    cfg = load_finetune_recruitment_config(config_path)
    run_generate(cfg)
    key, value = token.split("=")
    bad = copy.deepcopy(cfg.raw)
    bad["finetune"][key.split(".")[1]] = yaml.safe_load(value)  # as the YAML would hold it
    with pytest.raises(ValueError):
        run_finetune(ft.FinetuneRecruitmentConfig(raw=bad, generator=cfg.generator, test_generator=cfg.test_generator),
                     regressor_factory=_tiny_regressor_factory())


@pytest.mark.parametrize("value", ["-1e-5", "0", ".nan", ".inf"])
def test_bad_learning_rate_is_rejected_at_load_time(config_path: str, value: str) -> None:
    with pytest.raises(ValueError):
        load_finetune_recruitment_config(config_path, [f"finetune.learning_rate={value}"])


def test_bad_learning_rate_builds_nothing_and_writes_nothing(config_path: str) -> None:
    """A config built in code (skipping the loader) with a NaN learning rate builds no model and writes no run."""
    good = load_finetune_recruitment_config(config_path)
    run_generate(good)
    bad = copy.deepcopy(good.raw)
    bad["finetune"]["learning_rate"] = float("nan")
    cfg = ft.FinetuneRecruitmentConfig(raw=bad, generator=good.generator, test_generator=good.test_generator)
    built: list[Any] = []

    def factory(config: Any) -> Any:
        built.append(config)
        return _tiny_regressor_factory()(config)

    before = _resolved(cfg)["command"]
    with pytest.raises(ValueError):
        run_finetune(cfg, regressor_factory=factory)
    assert before == "generate" and not built and _resolved(cfg)["command"] == "generate"


@pytest.mark.parametrize("token", ["finetune.tasks_per_step=8.5", "finetune.tasks_per_step=true", "finetune.seed=7.9",
                                   "shards.n_train=2.5"])
def test_integer_fields_refuse_floats_and_bools(config_path: str, token: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        load_finetune_recruitment_config(config_path, [token])


# ----------------------------------------------------------------------------------------------------------------------
# generate: overwrite, determinism, split independence
# ----------------------------------------------------------------------------------------------------------------------
def test_generate_overwrite_leaves_no_stale_shards(config_path: str, tmp_path: Any) -> None:
    big = load_finetune_recruitment_config(config_path, [f"shards.n_train={3 * SHARD_SIZE}"])
    directory = run_generate(big)
    assert sorted(f for f in os.listdir(os.path.join(directory, "train")) if f.startswith("shard_")) == [
        "shard_00000.npz", "shard_00001.npz", "shard_00002.npz"]
    small = load_finetune_recruitment_config(config_path, [f"shards.n_train={SHARD_SIZE}"])
    assert small.shard_dir == big.shard_dir
    with pytest.raises(FileExistsError):  # refusing leaves the large run untouched
        run_generate(small)
    assert len([f for f in os.listdir(os.path.join(directory, "train")) if f.startswith("shard_")]) == 3
    assert main(["generate", "--config", config_path, "--set", f"shards.n_train={SHARD_SIZE}", "--overwrite"]) == 0
    assert sorted(os.listdir(os.path.join(directory, "train"))) == ["_COMPLETE", "manifest.csv", "shard_00000.npz"]
    assert len(list(read_shards(directory, "train"))) == SHARD_SIZE
    assert not [p for p in os.listdir(directory) if p.endswith(".partial")]


def test_generate_twice_is_byte_identical(config_path: str, tmp_path: Any) -> None:
    a = run_generate(load_finetune_recruitment_config(config_path, [f"shard_root={tmp_path / 'a'}"]))
    b = run_generate(load_finetune_recruitment_config(config_path, [f"shard_root={tmp_path / 'b'}"]))
    ta, tb = _tree(a), _tree(b)
    assert set(ta) == set(tb) and len(ta) == 8  # config + train (2 shards, manifest, marker) + validation (1 shard, manifest, marker)
    for rel in ta:
        assert ta[rel] == tb[rel], rel


def test_validation_split_is_a_disjoint_stream_and_independent_of_n_train(config_path: str, tmp_path: Any) -> None:
    cfg = load_finetune_recruitment_config(config_path, [f"shard_root={tmp_path / 'a'}"])
    directory = run_generate(cfg)
    train = list(read_shards(directory, "train"))
    validation = list(read_shards(directory, "validation"))
    keys = lambda t: (t.x_query.tobytes(), t.y_query.tobytes(), t.y_context.tobytes())  # noqa: E731
    train_keys = {keys(t) for t in train}
    assert len(train_keys) == len(train) and len({keys(t) for t in validation}) == len(validation)
    assert not train_keys & {keys(t) for t in validation}, "a task appears in both splits"
    for v, t in zip(validation, train):  # same index, different draw
        assert v.index == t.index and not np.array_equal(v.y_query, t.y_query)
    assert {t.split for t in validation} == {"validation"}
    # the validation set is fixed: growing the training split must not change a byte of it
    bigger = run_generate(load_finetune_recruitment_config(
        config_path, [f"shard_root={tmp_path / 'b'}", f"shards.n_train={3 * SHARD_SIZE}"]))
    for name in os.listdir(os.path.join(directory, "validation")):
        assert filecmp.cmp(os.path.join(directory, "validation", name), os.path.join(bigger, "validation", name),
                           shallow=False), name


def test_generate_writes_no_finetune_artifacts(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path)
    run_generate(cfg)
    assert sorted(os.listdir(cfg.run_dir)) == [ft.RESOLVED_CONFIG_NAME]
    assert _resolved(cfg)["command"] == "generate" and "status" not in _resolved(cfg)["resolved"]


# ----------------------------------------------------------------------------------------------------------------------
# crash and resolved config
# ----------------------------------------------------------------------------------------------------------------------
def test_crash_mid_finetune_leaves_started_status_and_no_final_checkpoint(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path)
    run_generate(cfg)
    # step-0 validation (N_VALIDATION calls at most) + the 4 tasks of step 1 + validation after it: crash inside step 2
    with pytest.raises(RuntimeError, match="injected crash"):
        run_finetune(cfg, regressor_factory=_crashing_factory(N_VALIDATION + TASKS_PER_STEP))
    resolved = _resolved(cfg)
    assert resolved["command"] == "finetune" and resolved["resolved"]["status"] == "started"
    assert "result" not in resolved["resolved"]
    assert not os.path.exists(os.path.join(cfg.run_dir, FINAL_CHECKPOINT_NAME))
    with open(os.path.join(cfg.run_dir, "train_log.csv"), encoding="utf-8") as fh:
        assert len(fh.read().splitlines()) >= 2, "the crash must come after the first optimizer step"
    # the crashed run is not mistaken for a finished one: a retry is allowed without --overwrite
    # (only best.ckpt of the step-0 validation may exist, and the guard refuses on it; see the next test)


def test_crashed_overwrite_run_does_not_leave_the_previous_final_checkpoint(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path)
    run_generate(cfg)
    run_finetune(cfg, regressor_factory=_tiny_regressor_factory())
    assert os.path.exists(os.path.join(cfg.run_dir, FINAL_CHECKPOINT_NAME))
    with pytest.raises(RuntimeError, match="injected crash"):
        run_finetune(cfg, overwrite=True, regressor_factory=_crashing_factory(N_VALIDATION + TASKS_PER_STEP))
    assert _resolved(cfg)["resolved"]["status"] == "started"
    assert not os.path.exists(os.path.join(cfg.run_dir, FINAL_CHECKPOINT_NAME))


def test_resolved_config_records_everything_needed_to_reproduce(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path, ["finetune.learning_rate=3e-7"])
    run_generate(cfg)
    run_finetune(cfg, regressor_factory=_tiny_regressor_factory())
    resolved = _resolved(cfg)
    assert set(resolved["finetune"]) == set(FIELDS)
    assert resolved["resolved"]["generator_id"] == cfg.generator_id
    assert resolved["resolved"]["generator_config"] == cfg.generator
    assert resolved["resolved"]["shard_dir"] == cfg.shard_dir and resolved["resolved"]["run_dir"] == cfg.run_dir
    result = resolved["resolved"]["result"]
    assert result["n_tasks_seen"] >= 1 and os.path.exists(result["best_checkpoint"])
    assert FinetuneResult(**result) is not None
    with open(os.path.join(cfg.shard_dir, "config.yaml"), encoding="utf-8") as fh:
        assert yaml.safe_load(fh)["generator_id"] == resolved["resolved"]["generator_id"]


def test_resolved_config_round_trips_through_the_loader_after_stripping_run_metadata(
        config_path: str, tmp_path: Any) -> None:
    cfg = load_finetune_recruitment_config(config_path, ["finetune.learning_rate=3e-7", "finetune.device=cpu", "tag=rt"])
    run_generate(cfg)
    resolved = _resolved(cfg)
    stripped = {k: v for k, v in resolved.items() if k not in ("command", "resolved")}
    back = load_finetune_recruitment_config(_write_config(tmp_path, stripped, "roundtrip.yaml"))
    assert back.raw == cfg.raw
    assert back.finetune_config() == cfg.finetune_config()
    assert (back.generator_id, back.shard_dir, back.run_dir) == (cfg.generator_id, cfg.shard_dir, cfg.run_dir)


def test_resolved_config_is_directly_reloadable(config_path: str) -> None:
    cfg = load_finetune_recruitment_config(config_path)
    run_generate(cfg)
    back = load_finetune_recruitment_config(os.path.join(cfg.run_dir, ft.RESOLVED_CONFIG_NAME))
    assert back.finetune_config() == cfg.finetune_config()


# ----------------------------------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("argv", [["--help"], ["generate", "--help"], ["finetune", "--help"]])
def test_help_exits_zero(argv: list[str], capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as info:
        main(argv)
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert "usage" in out.lower() and ("--config" in out or "generate" in out)


@pytest.mark.parametrize("argv", [["bogus"], [], ["generate"], ["bogus", "--config", "x.yaml"]])
def test_bad_subcommand_or_missing_config_exits_nonzero(argv: list[str], capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as info:
        main(argv)
    assert info.value.code not in (0, None)
    assert capsys.readouterr().err  # an explanation, not silence


def test_dispatch_through_the_package_cli(capsys: pytest.CaptureFixture) -> None:
    assert "finetune_recruitment" in cli.EXPERIMENTS
    with pytest.raises(SystemExit) as helped:
        cli.main(["finetune_recruitment", "--help"])
    assert helped.value.code == 0
    with pytest.raises(SystemExit) as bad:
        cli.main(["finetune_recruitment", "bogus"])
    assert bad.value.code == 2
    assert cli.main(["not_an_experiment"]) == 2


def _run_module(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=os.path.join(_ROOT, "src"), TABPFN_DISABLE_TELEMETRY="1")
    return subprocess.run([sys.executable, "-m", "pfns4neurostim", "finetune_recruitment", *args], cwd=_ROOT, env=env,
                          capture_output=True, text=True, timeout=120, check=False)


def test_unknown_subcommand_exits_nonzero_as_a_process() -> None:
    proc = _run_module("bogus")
    assert proc.returncode == 2 and "invalid choice" in proc.stderr and "Traceback" not in proc.stderr


def test_help_exits_zero_as_a_process() -> None:
    proc = _run_module("--help")
    assert proc.returncode == 0 and "generate" in proc.stdout and "finetune" in proc.stdout
