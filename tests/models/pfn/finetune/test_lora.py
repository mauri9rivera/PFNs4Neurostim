"""Low-rank adaptation of TabPFN-2.5 (plan Step 11, ``models/pfn/finetune/lora.py``) and the loop's resume path.

Regressor: the tiny random TabPFN-2.5-architecture stand-in of ``conftest.py`` (2 layers, CPU). One slow test checks the
targeting on the real TabPFN-2.5 checkpoint. Each legacy defect named in the plan has a test here:

* empty checkpoint saved after fit -> ``test_lora_checkpoint_holds_adapters_and_merged_weights``,
  ``test_save_refuses_a_model_without_or_with_merged_adapters``;
* resume failing -> ``test_resume_equals_an_uninterrupted_run``;
* ``.mlp.`` matching ``encoder.5.mlp`` -> ``test_targets_are_exactly_the_expected_set``;
* adapter initialisation 5-7x PEFT's -> ``test_a_init_is_peft_kaiming_uniform_on_rank_by_in``.
"""
from __future__ import annotations

import copy
import csv
import math
import os
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pytest
import torch
import yaml

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

from pfns4neurostim.config import load_extended_yaml  # noqa: E402
from pfns4neurostim.data.recruitment_prior.shards import read_shards, write_shards  # noqa: E402
from pfns4neurostim.experiments import finetune_recruitment as ft  # noqa: E402
from pfns4neurostim.models.pfn.finetune import loop  # noqa: E402
from pfns4neurostim.models.pfn.finetune import lora as L  # noqa: E402
from pfns4neurostim.models.pfn.finetune.checkpoint import (  # noqa: E402
    LORA_FIELD, _hash_state_dict, checkpoint_hash, checkpoint_record, load_lora_regressor, save_checkpoint,
    save_lora_checkpoint, weights_hash,
)
from pfns4neurostim.models.pfn.finetune.loop import FinetuneConfig, finetune  # noqa: E402
from pfns4neurostim.models.registry import build_surrogate, model_version  # noqa: E402

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_GENERATOR = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp.yaml")
_TEST_GENERATOR = os.path.join(_ROOT, "configs", "generator", "recruitment_prior_mvp_test.yaml")
_OVERLAY = os.path.join(_ROOT, "configs", "experiment", "finetuning", "finetune_recruitment_lora.yaml")
_MVP = os.path.join(_ROOT, "configs", "experiment", "finetune_recruitment_mvp.yaml")
N_TRAIN, N_VALIDATION = 20, 3
TINY_DEPTH = 2   # conftest.TINY_ARCHITECTURE["nlayers"]
ALL_TARGETS = tuple(L.TARGET_KINDS)
#: Adapter settings of the tiny tests: the last layer of two, every target kind.
TINY_LORA = L.LoRAConfig(rank=4, alpha=8.0, n_layers=1, targets=ALL_TARGETS)


def _config(**kw: Any) -> FinetuneConfig:
    values: dict[str, Any] = dict(learning_rate=1.0e-3, tasks_per_step=5, validation_interval_steps=2,
                                  n_validation_tasks=N_VALIDATION, device="cpu")
    values.update(kw)
    return FinetuneConfig(**values)


def _fresh_regressor(checkpoint: str) -> Any:
    """A new tiny regressor on the conftest checkpoint, exactly as the ``tiny_regressor`` fixture builds it."""
    from tabpfn import TabPFNRegressor  # noqa: PLC0415

    regressor = TabPFNRegressor(
        model_path=checkpoint, device="cpu", n_estimators=2, random_state=42, fit_mode="batched",
        differentiable_input=False, ignore_pretraining_limits=True,
        inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": (None,)})
    regressor._initialize_model_variables()
    return regressor


@pytest.fixture(scope="module")
def shard_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Tiny shards from the declared generator config."""
    with open(_GENERATOR, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    root = str(tmp_path_factory.mktemp("lora_shards"))
    directory = write_shards(cfg, root, "train", N_TRAIN, 10)
    write_shards(cfg, root, "validation", N_VALIDATION, N_VALIDATION)
    return directory


@pytest.fixture
def batch(tiny_regressor: Any, shard_dir: str) -> Any:
    """The batch of the first trainable training task (2 estimators, the loop's preprocessing seed)."""
    task = next(t for t in read_shards(shard_dir, "train") if not t.flat_context_flag)
    config = _config()
    batch, _ = loop.prepare_batch(tiny_regressor, task, n_estimators=2, seed=loop.task_seed(config, "train", task.index))
    return batch


def _logits(regressor: Any, batch: Any) -> torch.Tensor:
    """Per-estimator bar logits of one batch, shape [E, Q, 1, L] (eval mode, no gradient)."""
    model = regressor.models_[0]
    model.eval()
    with torch.no_grad():
        regressor.fit_from_preprocessed(batch.X_context, batch.y_context, batch.cat_indices, batch.configs)
        _, per_estimator, _ = regressor.forward(batch.X_query)
    model.train()
    return torch.stack([t.detach().clone() for t in per_estimator])


def _randomise_adapters(model: torch.nn.Module, seed: int = 0) -> None:
    """Give every B (and A) random values, so the adapters change the model."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("lora_B") or name.endswith("lora_A"):
                parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))


def _read_csv(path: str) -> list[list[str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))


# ----------------------------------------------------------------------------------------------------------------------
# targeting
# ----------------------------------------------------------------------------------------------------------------------
def test_targets_are_exactly_the_expected_set(tiny_regressor: Any) -> None:
    model = tiny_regressor.models_[0]
    module_names = {name for name, _ in model.named_modules()}
    assert any(name.startswith("encoder.") and ".mlp" in name for name in module_names)  # the legacy trap exists here
    targets = L.attach_lora(model, TINY_LORA)
    last = TINY_DEPTH - 1
    assert [t.name for t in targets] == sorted([
        "decoder_dict.standard.0.weight", "decoder_dict.standard.2.weight",
        f"transformer_encoder.layers.{last}.mlp.linear1.weight", f"transformer_encoder.layers.{last}.mlp.linear2.weight",
        f"transformer_encoder.layers.{last}.self_attn_between_items._w_out",
        f"transformer_encoder.layers.{last}.self_attn_between_items._w_qkv"])
    assert L.attached_targets(model) == [t.name for t in targets]
    assert not any(n.startswith("encoder.") or "between_features" in n or ".layers.0." in n for n in L.attached_targets(model))


def test_subset_of_kinds_and_depth_checks(tiny_regressor: Any) -> None:
    model = tiny_regressor.models_[0]
    with pytest.raises(ValueError, match="n_layers is 3"):
        L.attach_lora(model, L.LoRAConfig(rank=2, alpha=2.0, n_layers=3, targets=("mlp_linear1",)))
    targets = L.attach_lora(model, L.LoRAConfig(rank=2, alpha=2.0, n_layers=TINY_DEPTH, targets=("mlp_linear1",)))
    assert [t.name for t in targets] == [f"transformer_encoder.layers.{i}.mlp.linear1.weight" for i in range(TINY_DEPTH)]
    with pytest.raises(ValueError, match="already carries adapters"):
        L.attach_lora(model, TINY_LORA)


@pytest.mark.parametrize("kw, match", [
    (dict(rank=0), "rank"), (dict(n_layers=0), "n_layers"), (dict(alpha=0.0), "alpha"), (dict(alpha=math.inf), "alpha"),
    (dict(targets=()), "targets"), (dict(targets=("mlp_linear1", "mlp_linear1")), "targets"),
    (dict(targets=("mlp",)), "unknown"),
])
def test_bad_lora_settings_raise(kw: dict[str, Any], match: str) -> None:
    values = dict(rank=4, alpha=4.0, n_layers=1, targets=ALL_TARGETS)
    values.update(kw)
    with pytest.raises(ValueError, match=match):
        L.validate_lora_config(L.LoRAConfig(**values))


# ----------------------------------------------------------------------------------------------------------------------
# initialisation, layouts, step 0
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("in_features, rank", [(192, 8), (384, 8), (4096, 4)])
def test_a_init_is_peft_kaiming_uniform_on_rank_by_in(in_features: int, rank: int) -> None:
    torch.manual_seed(7)
    adapter = L.LoRAParametrization((16, in_features), L.OUT_IN, rank, float(rank), device=torch.device("cpu"),
                                    dtype=torch.float32)
    torch.manual_seed(7)
    peft_a = torch.nn.init.kaiming_uniform_(torch.empty(rank, in_features), a=math.sqrt(5.0))  # PEFT: lora_A.weight [r, in]
    assert torch.equal(adapter.lora_A.detach(), peft_a)
    assert not adapter.lora_B.any()
    bound = 1.0 / math.sqrt(in_features)  # kaiming-uniform with a = sqrt(5): sqrt(6 / ((1 + 5) * fan_in))
    assert float(adapter.lora_A.abs().max()) <= bound
    legacy_bound = 1.0 / math.sqrt(rank)   # legacy A [in, r]: torch reads fan_in = r
    assert legacy_bound / bound == pytest.approx(math.sqrt(in_features / rank))
    if in_features * rank >= 16384:        # enough draws for the std of U(-b, b) = b / sqrt(3)
        assert float(adapter.lora_A.std()) == pytest.approx(bound / math.sqrt(3.0), rel=0.03)


def test_deltas_act_like_a_linear_layer_in_both_layouts() -> None:
    torch.manual_seed(0)
    h, d, s, rank = 3, 4, 12, 2
    x = torch.randn(5, s)           # [N, in] for _w_qkv
    heads = torch.randn(5, h, d)    # [N, h, d] for _w_out
    qkv = L.LoRAParametrization((3, h, d, s), L.OUT_IN, rank, 4.0, device=torch.device("cpu"), dtype=torch.float32)
    out = L.LoRAParametrization((h, d, s), L.IN_OUT, rank, 4.0, device=torch.device("cpu"), dtype=torch.float32)
    for adapter in (qkv, out):
        torch.nn.init.normal_(adapter.lora_B)
    # _w_qkv: TabPFN computes x @ W.reshape(-1, s).T; the adapter adds x @ (s B A).T
    got = x @ qkv.delta().reshape(-1, s).T                                                 # [N, 3 h d]
    want = qkv.scaling * x @ (qkv.lora_B @ qkv.lora_A).T
    torch.testing.assert_close(got, want)
    # _w_out: TabPFN computes einsum('n h d, h d s -> n s'); the adapter adds heads_flat @ (s B A).T
    got = torch.einsum("nhd,hds->ns", heads, out.delta())                                  # [N, s]
    want = out.scaling * heads.reshape(5, h * d) @ (out.lora_B @ out.lora_A).T
    torch.testing.assert_close(got, want)
    assert (out.in_features, out.out_features) == (h * d, s) and (qkv.in_features, qkv.out_features) == (s, 3 * h * d)


def test_step_zero_outputs_equal_the_pretrained_model(tiny_regressor: Any, batch: Any) -> None:
    before = _logits(tiny_regressor, batch)
    base = weights_hash(tiny_regressor.models_[0])
    L.attach_lora(tiny_regressor.models_[0], TINY_LORA)
    assert torch.equal(_logits(tiny_regressor, batch), before)                     # B = 0: bit-identical outputs
    assert _hash_state_dict(L.merged_state_dict(tiny_regressor.models_[0])) == base


# ----------------------------------------------------------------------------------------------------------------------
# gradients, merge, penalty
# ----------------------------------------------------------------------------------------------------------------------
def test_only_adapters_train_and_base_weights_never_move(tiny_regressor: Any, batch: Any) -> None:
    model = tiny_regressor.models_[0]
    L.attach_lora(model, TINY_LORA)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(name.endswith(("lora_A", "lora_B")) for name in trainable)
    assert len(trainable) == 2 * len(L.attached_targets(model))
    base = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    adapters0 = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1.0e-2, weight_decay=0.0)
    for _ in range(2):  # step 1 moves B only (dL/dA = 0 while B = 0); step 2 moves A too
        optimizer.zero_grad(set_to_none=True)
        ce, _ = loop.batch_loss_terms(tiny_regressor, batch)
        ce.backward()
        assert all(p.grad is None for n, p in model.named_parameters() if not p.requires_grad)
        assert all(p.grad is not None for p in params)
        optimizer.step()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert not torch.equal(parameter.detach(), adapters0[name]), name
        else:
            assert torch.equal(parameter.detach(), base[name]), name


def test_merge_is_exact_and_unmerge_restores(tiny_regressor: Any, batch: Any) -> None:
    model = tiny_regressor.models_[0]
    plain = _logits(tiny_regressor, batch)
    base = {k: v.clone() for k, v in model.state_dict().items()}
    L.attach_lora(model, TINY_LORA)
    _randomise_adapters(model)
    adapted = _logits(tiny_regressor, batch)
    assert not torch.allclose(adapted, plain)                                      # the adapters do change the model
    merged_view = L.merged_state_dict(model)
    assert L.merge_lora(model) == len(L.attached_targets(model))
    torch.testing.assert_close(_logits(tiny_regressor, batch), adapted, rtol=0.0, atol=1e-6)
    with pytest.raises(RuntimeError, match="already merged"):
        L.merge_lora(model)
    L.unmerge_lora(model)
    torch.testing.assert_close(_logits(tiny_regressor, batch), adapted, rtol=0.0, atol=1e-6)
    L.remove_lora(model)                                                            # plain model, effective weights
    assert set(model.state_dict()) == set(base) and L.attached_targets(model) == []
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, merged_view[key], rtol=0.0, atol=1e-6)


def test_unmerge_restores_the_base_weights(tiny_regressor: Any) -> None:
    model = tiny_regressor.models_[0]
    base = {k: v.clone() for k, v in model.state_dict().items()}
    L.attach_lora(model, TINY_LORA)
    _randomise_adapters(model)
    L.merge_lora(model)
    L.unmerge_lora(model)
    for name, module, tensor, _ in L._adapters(model):
        torch.testing.assert_close(module.parametrizations[tensor].original.detach(), base[name], rtol=0.0, atol=1e-6)


def test_delta_penalty_is_l2sp_on_the_effective_weights(tiny_regressor: Any) -> None:
    model = tiny_regressor.models_[0]
    base = {k: v.clone() for k, v in model.state_dict().items()}
    L.attach_lora(model, TINY_LORA)
    penalty = L.LoRADeltaPenalty(model, 0.003)
    assert float(penalty(model)) == 0.0                                             # zero at initialisation
    _randomise_adapters(model)
    merged = L.merged_state_dict(model)
    expected = 0.003 * sum(float((merged[k].double() - base[k].double()).pow(2).sum()) for k in base)
    assert float(penalty(model)) == pytest.approx(expected, rel=1e-5)
    assert penalty(model).requires_grad
    with pytest.raises(ValueError):
        L.LoRADeltaPenalty(model, -1.0)


# ----------------------------------------------------------------------------------------------------------------------
# checkpoints and serving
# ----------------------------------------------------------------------------------------------------------------------
def test_save_refuses_a_model_without_or_with_merged_adapters(tiny_regressor: Any, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no adapter"):
        save_lora_checkpoint(tiny_regressor, str(tmp_path / "a.ckpt"), {}, TINY_LORA, "base")
    L.attach_lora(tiny_regressor.models_[0], TINY_LORA)
    L.merge_lora(tiny_regressor.models_[0])
    with pytest.raises(RuntimeError, match="merged"):
        save_lora_checkpoint(tiny_regressor, str(tmp_path / "b.ckpt"), {}, TINY_LORA, "base")
    assert not os.listdir(tmp_path)


@pytest.fixture
def lora_run(tiny_tabpfn_checkpoint: str, shard_dir: str, tmp_path: Path) -> loop.FinetuneResult:
    """A finished tiny LoRA run (two passes, validation every 2 steps)."""
    return finetune(_fresh_regressor(tiny_tabpfn_checkpoint), shard_dir, str(tmp_path / "run"), _config(n_passes=2),
                    lora=TINY_LORA)


def test_lora_checkpoint_holds_adapters_and_merged_weights(lora_run: loop.FinetuneResult,
                                                           tiny_tabpfn_checkpoint: str) -> None:
    assert not os.path.exists(os.path.join(os.path.dirname(lora_run.final_checkpoint), loop.RESUME_STATE_NAME))
    file = torch.load(lora_run.final_checkpoint, map_location="cpu", weights_only=False)
    record = file[LORA_FIELD]
    assert file["finetune_method"] == "lora" and file["model_version"] == lora_run.final_model_version
    assert len(record["targets"]) == 6 and set(record["adapters"]) == {
        f"{t}.lora_{m}" for t in record["targets"] for m in ("A", "B")}
    assert all(record["adapters"][f"{t}.lora_B"].abs().sum() > 0 for t in record["targets"])  # trained, not empty
    assert record["base_model_version"] == weights_hash(_fresh_regressor(tiny_tabpfn_checkpoint).models_[0])
    assert record["config"] == L.config_record(TINY_LORA)
    assert not any("parametrizations" in k or "lora_" in k for k in file["state_dict"])       # plain TabPFN keys
    assert checkpoint_hash(lora_run.final_checkpoint) == lora_run.final_model_version          # verify=True passes
    assert checkpoint_record(lora_run.final_checkpoint)["finetune_method"] == "lora"
    assert lora_run.final_model_version != record["base_model_version"]


def test_lora_checkpoint_rebuilds_from_base_and_adapters(lora_run: loop.FinetuneResult, tiny_tabpfn_checkpoint: str
                                                         ) -> None:
    rebuilt = load_lora_regressor(lora_run.final_checkpoint, model_path=tiny_tabpfn_checkpoint, device="cpu")
    assert weights_hash(rebuilt.models_[0]) == lora_run.final_model_version   # same device: merge is bit-identical
    attached = load_lora_regressor(lora_run.final_checkpoint, merge=False, model_path=tiny_tabpfn_checkpoint, device="cpu")
    assert len(L.attached_targets(attached.models_[0])) == 6
    with pytest.raises(ValueError, match="base weights"):
        other = Path(lora_run.final_checkpoint).with_name("other-base.ckpt")
        save_checkpoint(rebuilt, str(other), {})                                 # a different "base" model
        load_lora_regressor(lora_run.final_checkpoint, model_path=str(other), device="cpu")


def test_registry_row_serves_the_merged_weights_across_refits(lora_run: loop.FinetuneResult,
                                                              tiny_tabpfn_checkpoint: str) -> None:
    from tabpfn import TabPFNRegressor  # noqa: PLC0415
    from tabpfn.base import RegressorModelSpecs  # noqa: PLC0415

    rebuilt = load_lora_regressor(lora_run.final_checkpoint, model_path=tiny_tabpfn_checkpoint, device="cpu")
    spec = RegressorModelSpecs(model=rebuilt.models_[0], architecture_config=rebuilt.configs_[0],
                               norm_criterion=rebuilt.znorm_space_bardist_, inference_config=rebuilt.inference_config_)
    reference = TabPFNRegressor(model_path=spec, device="cpu", n_estimators=1, ignore_pretraining_limits=True,
                                inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": (None,)})
    surrogate = build_surrogate("tabpfn_v2_5_rcft", device="cpu", n_estimators=1, checkpoint=lora_run.final_checkpoint)
    rng = np.random.default_rng(0)
    X_new = np.linspace(0.0, 1.0, 7)[:, None]
    for _ in range(2):  # fit re-reads model_path every time: the second fit must still serve the merged weights
        X = rng.random((9, 1))
        y = np.tanh(4.0 * (X[:, 0] - 0.5)) + 0.05 * rng.standard_normal(9)
        surrogate.fit(X, y)
        reference.fit(X, y)
        mean, _ = surrogate.predict_marginals(X_new)
        np.testing.assert_allclose(mean, reference.predict(X_new), rtol=1e-5, atol=1e-6)
        assert weights_hash(surrogate._model._model.models_[0]) == lora_run.final_model_version
    version = model_version("tabpfn_v2_5_rcft", {"checkpoint": lora_run.final_checkpoint})
    assert lora_run.final_model_version in version and "low-rank adaptation" in version and "rank 4" in version


def test_full_checkpoint_version_string_is_unchanged(tiny_regressor: Any, tmp_path: Path) -> None:
    path = str(tmp_path / "full.ckpt")
    digest = save_checkpoint(tiny_regressor, path, {"step": 1})
    assert model_version("tabpfn_v2_5_rcft", {"checkpoint": path}) == (
        "TabPFN v2.5 finetuned on the recruitment-curve prior (finetuning plan Step 5), weights "
        f"{digest}, target transform off")
    file = torch.load(path, map_location="cpu", weights_only=False)
    assert LORA_FIELD not in file and "finetune_method" not in file
    assert checkpoint_record(path) == {"finetune_method": "full", "lora_config": None, "base_model_version": None}


# ----------------------------------------------------------------------------------------------------------------------
# resume
# ----------------------------------------------------------------------------------------------------------------------
def _crash_after_train_row(monkeypatch: pytest.MonkeyPatch, crash_step: int) -> None:
    """Make the run raise in the step after the train row of ``crash_step`` is written (the resume state is older)."""
    armed = {"on": False}
    real_write_row, real_terms = loop._write_row, loop.batch_loss_terms

    def write_row(fh: Any, writer: Any, values: tuple[Any, ...]) -> None:
        real_write_row(fh, writer, values)
        if len(values) == len(loop.TRAIN_LOG_COLUMNS) and values[0] == crash_step:
            armed["on"] = True

    def terms(regressor: Any, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if armed["on"]:
            raise RuntimeError("injected crash")
        return real_terms(regressor, batch)

    monkeypatch.setattr(loop, "_write_row", write_row)
    monkeypatch.setattr(loop, "batch_loss_terms", terms)


@pytest.mark.parametrize("lora", [TINY_LORA, None], ids=["lora", "full"])
def test_resume_equals_an_uninterrupted_run(lora: Optional[L.LoRAConfig], tiny_tabpfn_checkpoint: str, shard_dir: str,
                                            tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(n_passes=2)
    whole = finetune(_fresh_regressor(tiny_tabpfn_checkpoint), shard_dir, str(tmp_path / "whole"), config, lora=lora)
    assert whole.n_steps >= 6
    out = str(tmp_path / "interrupted")
    with monkeypatch.context() as patch:
        _crash_after_train_row(patch, crash_step=5)  # resume state at step 4 (validation every 2 steps); row 5 is stale
        with pytest.raises(RuntimeError, match="injected crash"):
            finetune(_fresh_regressor(tiny_tabpfn_checkpoint), shard_dir, out, config, lora=lora)
    assert torch.load(os.path.join(out, loop.RESUME_STATE_NAME), weights_only=False)["step"] == 4
    assert int(_read_csv(os.path.join(out, loop.TRAIN_LOG_NAME))[-1][0]) == 5
    resumed = finetune(_fresh_regressor(tiny_tabpfn_checkpoint), shard_dir, out, config, lora=lora, resume=True)
    assert (resumed.final_model_version, resumed.best_model_version) == (whole.final_model_version, whole.best_model_version)
    assert (resumed.n_steps, resumed.n_tasks_seen, resumed.n_skipped_flat, resumed.n_clipped_targets) == (
        whole.n_steps, whole.n_tasks_seen, whole.n_skipped_flat, whole.n_clipped_targets)
    for name in (loop.TRAIN_LOG_NAME, loop.VALIDATION_LOG_NAME):
        assert _read_csv(os.path.join(out, name)) == _read_csv(os.path.join(str(tmp_path / "whole"), name)), name
    assert not os.path.exists(os.path.join(out, loop.RESUME_STATE_NAME))


def test_resume_refuses_a_missing_or_foreign_state(tiny_tabpfn_checkpoint: str, shard_dir: str, tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    out = str(tmp_path / "run")
    with pytest.raises(FileNotFoundError, match="nothing to resume"):
        finetune(_fresh_regressor(tiny_tabpfn_checkpoint), shard_dir, out, _config(), lora=TINY_LORA, resume=True)
    with monkeypatch.context() as patch:
        _crash_after_train_row(patch, crash_step=3)
        with pytest.raises(RuntimeError, match="injected crash"):
            finetune(_fresh_regressor(tiny_tabpfn_checkpoint), shard_dir, out, _config(n_passes=2), lora=TINY_LORA)
    with pytest.raises(ValueError, match=r"\['config'\] differ"):
        finetune(_fresh_regressor(tiny_tabpfn_checkpoint), shard_dir, out, _config(n_passes=2, learning_rate=1e-4),
                 lora=TINY_LORA, resume=True)
    with pytest.raises(ValueError, match=r"\['lora'\] differ"):
        finetune(_fresh_regressor(tiny_tabpfn_checkpoint), shard_dir, out, _config(n_passes=2), resume=True)


def test_full_path_is_unchanged_by_the_lora_option(tiny_tabpfn_checkpoint: str, shard_dir: str, tmp_path: Path) -> None:
    config = _config()
    default = finetune(_fresh_regressor(tiny_tabpfn_checkpoint), shard_dir, str(tmp_path / "a"), config)
    explicit = finetune(_fresh_regressor(tiny_tabpfn_checkpoint), shard_dir, str(tmp_path / "b"), config, lora=None)
    assert default.final_model_version == explicit.final_model_version
    file = torch.load(default.final_checkpoint, map_location="cpu", weights_only=False)
    assert LORA_FIELD not in file and "lora" not in file["metadata"]
    assert sorted(os.listdir(tmp_path / "a")) == ["best.ckpt", "final.ckpt", "train_log.csv", "validation_log.csv"]


# ----------------------------------------------------------------------------------------------------------------------
# experiment config and CLI
# ----------------------------------------------------------------------------------------------------------------------
def test_overlay_extends_the_mvp_and_differs_only_where_declared() -> None:
    overlay, base = load_extended_yaml(_OVERLAY), load_extended_yaml(_MVP)
    assert base["lora"] is None and overlay["lora"] == {"rank": 8, "alpha": 8.0, "n_layers": 6, "targets": list(ALL_TARGETS)}
    assert overlay["finetune"]["learning_rate"] is None                           # a user decision: required on the CLI
    assert {k: v for k, v in overlay["finetune"].items() if k != "learning_rate"} == {
        k: v for k, v in base["finetune"].items() if k != "learning_rate"}
    differing = sorted(k for k in base if overlay.get(k) != base[k])
    assert differing == ["figures", "finetune", "lora", "tag"]
    with pytest.raises(ValueError, match="learning_rate"):
        ft.load_finetune_recruitment_config(_OVERLAY)
    cfg = ft.load_finetune_recruitment_config(_OVERLAY, ["finetune.learning_rate=3e-4", "lora.rank=4"])
    assert cfg.lora_config() == L.LoRAConfig(rank=4, alpha=8.0, n_layers=6, targets=ALL_TARGETS)
    assert ft.load_finetune_recruitment_config(_MVP).lora_config() is None
    with pytest.raises(ValueError, match="missing"):
        ft.load_finetune_recruitment_config(_OVERLAY, ["finetune.learning_rate=3e-4", "lora={rank: 8}"])
    with pytest.raises(ValueError, match="unknown"):
        ft.load_finetune_recruitment_config(_OVERLAY, [
            "finetune.learning_rate=3e-4", "lora={rank: 8, alpha: 8, n_layers: 6, targets: [decoder], dropout: 0.1}"])


def _tiny_factory(config: FinetuneConfig) -> Any:
    from importlib import util  # noqa: PLC0415

    spec = util.spec_from_file_location("finetune_conftest_lora", os.path.join(os.path.dirname(__file__), "conftest.py"))
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_tiny_regressor(
        device=config.device, n_estimators=config.n_estimators_train, random_state=config.seed, fit_mode="batched",
        differentiable_input=False, ignore_pretraining_limits=True,
        inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": loop.Y_TRANSFORMS_OFF})


def test_cli_trains_lora_and_guards_resume(tmp_path: Path) -> None:
    overlay = {"extends": _OVERLAY, "generator_config": _GENERATOR, "test_generator_config": _TEST_GENERATOR,
               "shard_root": str(tmp_path / "shards"), "output_root": str(tmp_path / "runs"),
               "shards": {"n_train": 12, "n_validation": 3, "n_test": 12, "shard_size": 6},
               "lora": {"n_layers": 1},
               "finetune": {"learning_rate": 1.0e-3, "tasks_per_step": 4, "validation_interval_steps": 1,
                            "n_validation_tasks": 3, "device": "cpu"},
               "evaluate": {"models": ["tabpfn_v2_5_rcft"], "device": "cpu", "n_boot": 50, "log_every_tasks": 5,
                            "max_tasks": 6}}
    path = tmp_path / "lora.yaml"
    path.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")
    assert ft.main(["generate", "--config", str(path)]) == 0
    assert ft.main(["finetune", "--config", str(path)], regressor_factory=_tiny_factory) == 0
    cfg = ft.load_finetune_recruitment_config(str(path))
    with open(os.path.join(cfg.run_dir, ft.RESOLVED_CONFIG_NAME), encoding="utf-8") as fh:
        resolved = yaml.safe_load(fh)
    assert resolved["lora"]["rank"] == 8 and resolved["lora"]["n_layers"] == 1
    assert resolved["resolved"]["status"] == "finished"
    best = os.path.join(cfg.run_dir, "best.ckpt")
    assert checkpoint_record(best)["finetune_method"] == "lora"
    # evaluate serves the LoRA checkpoint through the tabpfn_v2_5_rcft registry row, as for a full checkpoint
    assert ft.main(["evaluate", "--config", str(path)]) == 0
    with open(os.path.join(cfg.evaluate_dir, ft.RESOLVED_CONFIG_NAME), encoding="utf-8") as fh:
        evaluated = yaml.safe_load(fh)["resolved"]
    assert evaluated["status"] == "finished" and evaluated["checkpoint_hash"] == checkpoint_hash(best)
    tidy = ft.pd.read_csv(os.path.join(cfg.evaluate_dir, ft.TIDY_NAME))
    assert len(tidy) == 6 and set(tidy["model"]) == {"tabpfn_v2_5_rcft"}
    with pytest.raises(FileExistsError, match="finished"):
        ft.main(["finetune", "--config", str(path), "--resume"], regressor_factory=_tiny_factory)
    with pytest.raises(ValueError, match="exclude each other"):
        ft.main(["finetune", "--config", str(path), "--resume", "--overwrite"], regressor_factory=_tiny_factory)
    os.remove(os.path.join(cfg.run_dir, "final.ckpt"))
    with pytest.raises(FileNotFoundError, match="nothing to resume"):
        ft.main(["finetune", "--config", str(path), "--resume"], regressor_factory=_tiny_factory)


# ----------------------------------------------------------------------------------------------------------------------
# the real TabPFN-2.5 checkpoint
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.slow
def test_real_tabpfn_targets_and_parameter_count() -> None:
    from tabpfn import TabPFNRegressor  # noqa: PLC0415

    regressor = TabPFNRegressor(device="cpu", n_estimators=1, ignore_pretraining_limits=True)
    regressor._initialize_model_variables()
    model = regressor.models_[0]
    n_base = sum(p.numel() for p in model.parameters())
    config = L.LoRAConfig(rank=8, alpha=8.0, n_layers=6, targets=ALL_TARGETS)
    targets = L.attach_lora(model, config)
    assert len(model.transformer_encoder.layers) == 18 and len(targets) == 26
    assert {int(t.name.split(".")[2]) for t in targets if t.name.startswith("transformer_encoder")} == set(range(12, 18))
    trainable, total = L.count_parameters(model)
    # per layer 8 * ((192 + 576) + (192 + 192) + (192 + 384) + (384 + 192)); decoder 8 * ((192 + 384) + (384 + 5000))
    assert trainable == 6 * 8 * (768 + 384 + 576 + 576) + 8 * (576 + 5384) == 158_272
    assert total == n_base + trainable
