"""The BED fantasy engine of the ``tabpfn_v2_5_rcft`` row refits with the finetuned weights, not plain TabPFN-2.5.

EIG / IMSE on the finetuned row (``eig_rcft`` / ``imse_rcft`` designs) are only the finetuned model's criteria if every
fantasy refit loads the row's checkpoint; ``models.fantasy.build_engine`` clones the row's own regressor for that.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from pfns4neurostim.models.fantasy import BatchedRefitEngine
from pfns4neurostim.models.pfn.finetune.checkpoint import save_checkpoint
from pfns4neurostim.models.predictive import BarSitePredictive
from pfns4neurostim.models.registry import build_surrogate

#: Every weight of the stand-in is moved by this much before saving, so it differs from the fixture's file.
WEIGHT_SHIFT = 0.01
SEED = 0
N_CONTEXT = 9
N_QUERY = 15


def _rcft(tiny_regressor: Any, tmp_path: Path) -> tuple[Any, str]:
    """The registry's finetuned row on a saved tiny checkpoint (CPU), and the checkpoint's path."""
    with torch.no_grad():
        for p in tiny_regressor.models_[0].parameters():
            p.add_(WEIGHT_SHIFT)
    path = str(tmp_path / "rcft.ckpt")
    save_checkpoint(tiny_regressor, path, {"shift": WEIGHT_SHIFT})
    return build_surrogate("tabpfn_v2_5_rcft", device="cpu", checkpoint=path, random_state=SEED), path


def test_rcft_fantasy_engine_uses_the_checkpoint(tiny_regressor: Any, tmp_path: Path) -> None:
    """The engine's refits carry the checkpoint and its predictive equals the loop surrogate's own."""
    model, path = _rcft(tiny_regressor, tmp_path)
    rng = np.random.default_rng(SEED)
    X = rng.random((N_CONTEXT, 1))                                               # [t, 1]
    y = np.tanh(4.0 * (X[:, 0] - 0.5)) + 0.1 * rng.normal(size=N_CONTEXT)       # [t]
    Q = np.linspace(0.0, 1.0, N_QUERY)[:, None]                                  # [M, 1]
    model.fit(X, y)
    engine = model.fantasy_engine()
    assert isinstance(engine, BatchedRefitEngine)
    assert engine.make_regressor().model_path == path
    engine.fit(X, y)
    crit, logits = model.predict_bars(Q)                                         # logits [M, bars]
    want, _ = BarSitePredictive(crit, logits).moments("central")
    got, _ = engine.predictive(Q).moments("central")
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=0, atol=1e-6)
    fantasies = engine.fantasize(X[0], np.array([float(y.min()), float(y.max())]), Q)
    assert all(np.all(np.isfinite(np.asarray(f.moments("central")[0]))) for f in fantasies)
