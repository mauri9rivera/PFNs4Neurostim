"""Save / reload round trip on the real cached TabPFN-2.5 regressor checkpoint (slow: loads the 40 MB model on CPU)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pfns4neurostim.models.pfn.finetune.checkpoint import (
    checkpoint_hash, load_finetuned_regressor, save_checkpoint, weights_hash,
)

pytestmark = pytest.mark.slow

REGRESSOR_KWARGS = {"device": "cpu", "n_estimators": 1, "random_state": 42, "ignore_pretraining_limits": True}


def test_real_checkpoint_round_trip_keeps_weights_config_and_predictions(tmp_path: Path) -> None:
    from tabpfn import TabPFNRegressor

    rng = np.random.default_rng(0)
    X = rng.random((12, 1))
    y = np.sin(3.0 * X[:, 0]) + 0.05 * rng.standard_normal(12)
    X_new = np.linspace(0.0, 1.0, 7)[:, None]

    original = TabPFNRegressor(**REGRESSOR_KWARGS)
    original.fit(X, y)
    expected = original.predict(X_new)
    path = str(tmp_path / "real-roundtrip.ckpt")
    digest = save_checkpoint(original, path, {"source": "pretrained tabpfn-v2.5 default"})
    assert digest == weights_hash(original.models_[0]) == checkpoint_hash(path)

    reloaded = load_finetuned_regressor(path, expected_hash=digest, **REGRESSOR_KWARGS)
    assert reloaded.inference_config_ == original.inference_config_  # the saved file is read as v2.5, not as v2
    reloaded.fit(X, y)
    np.testing.assert_array_equal(reloaded.predict(X_new), expected)
