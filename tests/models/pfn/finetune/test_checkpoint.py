"""Finetuned checkpoints: stable weights hash, TabPFN-loadable file, identical predictions after reload, hash checks."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from pfns4neurostim.models.pfn.finetune.checkpoint import (
    checkpoint_hash, load_finetuned_regressor, save_checkpoint, weights_hash,
)

METADATA = {"learning_rate": 1.0e-6, "step": 7, "generator_id": "abc123"}
REGRESSOR_KWARGS = {"device": "cpu", "n_estimators": 2, "random_state": 42, "ignore_pretraining_limits": True,
                    "inference_config": {"REGRESSION_Y_PREPROCESS_TRANSFORMS": (None,)}}


def _perturb(regressor: Any, scale: float = 0.05) -> None:
    """Stand-in for a finetuning update: move every weight of the first model."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in regressor.models_[0].parameters():
            p.add_(torch.randn(p.shape, generator=generator) * scale)


def _predict(regressor: Any, X: np.ndarray, y: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    regressor.fit(X, y)
    return regressor.predict(X_new)


@pytest.fixture
def toy() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.random((9, 1))
    return X, np.sin(3.0 * X[:, 0]) + 0.05 * rng.standard_normal(9), np.linspace(0.0, 1.0, 5)[:, None]


def test_weights_hash_is_stable_and_sensitive_to_any_weight(tiny_regressor: Any) -> None:
    model = tiny_regressor.models_[0]
    first = weights_hash(model)
    assert first == weights_hash(model) and len(first) == 12 and int(first, 16) >= 0
    for name, p in model.named_parameters():
        with torch.no_grad():
            original = p.detach().clone()
            p.view(-1)[0] += 1.0e-3
        assert weights_hash(model) != first, name
        with torch.no_grad():
            p.copy_(original)
        assert weights_hash(model) == first


def test_weights_hash_depends_on_dtype_and_shape() -> None:
    a = torch.nn.Linear(2, 2, bias=False)
    b = torch.nn.Linear(2, 2, bias=False)
    b.load_state_dict(a.state_dict())
    assert weights_hash(a) == weights_hash(b)
    assert weights_hash(b.double()) != weights_hash(a)


def test_save_returns_the_hash_and_the_file_is_tabpfn_loadable(tiny_regressor: Any, tmp_path: Path) -> None:
    from tabpfn import TabPFNRegressor

    _perturb(tiny_regressor)
    path = str(tmp_path / "ft.ckpt")
    digest = save_checkpoint(tiny_regressor, path, METADATA)
    assert digest == weights_hash(tiny_regressor.models_[0]) == checkpoint_hash(path)
    assert not Path(path + ".partial").exists()
    stored = torch.load(path, map_location="cpu", weights_only=False)
    assert stored["metadata"] == METADATA and stored["model_version"] == digest and stored["architecture_name"] == "base"
    plain = TabPFNRegressor(model_path=path, device="cpu")  # TabPFN's own loader, no helper of ours
    plain._initialize_model_variables()
    assert weights_hash(plain.models_[0]) == digest


def test_save_then_load_predicts_identically(tiny_regressor: Any, tmp_path: Path,
                                             toy: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    from tabpfn import TabPFNRegressor
    from tabpfn.finetuning.train_util import clone_model_for_evaluation

    X, y, X_new = toy
    untouched_hash = weights_hash(tiny_regressor.models_[0])
    _perturb(tiny_regressor)
    path = str(tmp_path / "ft.ckpt")
    digest = save_checkpoint(tiny_regressor, path, METADATA)
    assert digest != untouched_hash
    # TabPFN's own way of turning the in-memory finetuned model into an inference regressor (as the loop's final model)
    in_memory = clone_model_for_evaluation(tiny_regressor, REGRESSOR_KWARGS, TabPFNRegressor)
    reloaded = load_finetuned_regressor(path, expected_hash=digest, **REGRESSOR_KWARGS)
    assert weights_hash(reloaded.models_[0]) == digest
    np.testing.assert_array_equal(_predict(reloaded, X, y, X_new), _predict(in_memory, X, y, X_new))


def test_expected_hash_mismatch_raises(tiny_regressor: Any, tmp_path: Path) -> None:
    path = str(tmp_path / "ft.ckpt")
    save_checkpoint(tiny_regressor, path, METADATA)
    with pytest.raises(ValueError, match="expected_hash"):
        load_finetuned_regressor(path, expected_hash="0" * 12, **REGRESSOR_KWARGS)


def test_tampered_weights_fail_against_the_stored_hash(tiny_regressor: Any, tmp_path: Path) -> None:
    path = str(tmp_path / "ft.ckpt")
    save_checkpoint(tiny_regressor, path, METADATA)
    stored = torch.load(path, map_location="cpu", weights_only=False)
    key = next(k for k in stored["state_dict"] if not k.startswith("criterion."))
    stored["state_dict"][key] = stored["state_dict"][key] + 1.0e-3
    torch.save(stored, path)
    with pytest.raises(ValueError, match="stored"):
        load_finetuned_regressor(path, **REGRESSOR_KWARGS)
    with pytest.raises(ValueError, match="corrupt"):
        checkpoint_hash(path)


def test_checkpoint_without_stored_hash_is_rejected_by_checkpoint_hash(tiny_tabpfn_checkpoint: str) -> None:
    with pytest.raises(ValueError, match="no model_version"):
        checkpoint_hash(tiny_tabpfn_checkpoint)
    reloaded = load_finetuned_regressor(tiny_tabpfn_checkpoint, **REGRESSOR_KWARGS)  # a foreign file still loads
    assert len(weights_hash(reloaded.models_[0])) == 12


def test_save_requires_an_initialised_regressor(tmp_path: Path) -> None:
    from tabpfn import TabPFNRegressor

    with pytest.raises(RuntimeError, match="no model"):
        save_checkpoint(TabPFNRegressor(device="cpu"), str(tmp_path / "x.ckpt"), {})
