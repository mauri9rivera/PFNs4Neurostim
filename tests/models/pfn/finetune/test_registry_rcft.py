"""The ``tabpfn_v2_5_rcft`` registry row: built from a saved checkpoint, versioned by its weights hash."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pfns4neurostim.models.pfn.finetune.checkpoint import save_checkpoint, weights_hash
from pfns4neurostim.models.registry import MODEL_REGISTRY, build_surrogate, model_version

KEY = "tabpfn_v2_5_rcft"


@pytest.fixture
def saved(tiny_regressor: Any, tmp_path: Path) -> tuple[str, str]:
    path = str(tmp_path / "ft.ckpt")
    return path, save_checkpoint(tiny_regressor, path, {"step": 1})


def test_row_is_registered_like_the_vanilla_pfn_row() -> None:
    spec, vanilla = MODEL_REGISTRY[KEY], MODEL_REGISTRY["tabpfn_v2_5"]
    assert (spec.family, spec.supports, spec.bar_acquisition) == (vanilla.family, vanilla.supports, vanilla.bar_acquisition)
    assert spec.version != vanilla.version


def test_version_carries_the_weights_hash(saved: tuple[str, str]) -> None:
    path, digest = saved
    version = model_version(KEY, {"checkpoint": path})
    assert digest in version and "recruitment-curve" in version
    assert model_version("tabpfn_v2_5", {"checkpoint": path}) == "TabPFN v2.5"  # other rows ignore params


def test_version_without_checkpoint_fails_fast() -> None:
    with pytest.raises(ValueError, match="model params"):
        model_version(KEY)
    with pytest.raises(ValueError, match="checkpoint"):
        model_version(KEY, {"checkpoint": None})


def test_build_without_checkpoint_fails_fast() -> None:
    with pytest.raises(ValueError, match="checkpoint"):
        build_surrogate(KEY, device="cpu", n_estimators=1, checkpoint=None)


def test_build_surrogate_loads_the_finetuned_weights_and_predicts(saved: tuple[str, str]) -> None:
    path, digest = saved
    surrogate = build_surrogate(KEY, device="cpu", n_estimators=1, checkpoint=path)
    X = np.linspace(0.0, 1.0, 9)[:, None]
    surrogate.fit(X, np.sin(3.0 * X[:, 0]))
    regressor = surrogate._model._model  # SurrogateAdapter -> TabPFNSurrogate -> TabPFNRegressor
    assert regressor.model_path == path and regressor.n_estimators == 1
    assert regressor.inference_config_.REGRESSION_Y_PREPROCESS_TRANSFORMS == (None,)  # target transform off
    assert weights_hash(regressor.models_[0]) == digest
    mean, std = surrogate.predict_marginals(np.linspace(0.0, 1.0, 5)[:, None])
    assert mean.shape == std.shape == (5,) and np.isfinite(mean).all() and (std > 0).all()
