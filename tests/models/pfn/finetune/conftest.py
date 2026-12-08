"""Fixtures of the finetuning tests: a tiny randomly initialised TabPFN-2.5-architecture stand-in (CPU, fast).

The stand-in is built from TabPFN's own machinery (``architectures.base`` config, parser and factory) and written with
TabPFN's own writer (``save_tabpfn_model``), so ``TabPFNRegressor(model_path=...)`` loads it like any checkpoint. Only
the size differs from the real model; the weights are random (seed 42), so no test depends on pretrained behaviour.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from pfns4neurostim.models.pfn.finetune.checkpoint import _ARCHITECTURE_NAME

#: Seed of the stand-in's weights and of the regressor.
SEED = 42
#: Std of the Gaussian that replaces TabPFN's all-zero initial weights, so the stand-in's output depends on the context.
ZERO_INIT_REPLACEMENT_STD = 0.05
#: Stand-in size: the real model is emsize 192, 18 layers, 5000 buckets.
TINY_ARCHITECTURE: dict[str, Any] = {
    "max_num_classes": 0, "num_buckets": 64, "emsize": 16, "nhead": 2, "nlayers": 2, "nhid_factor": 2,
    "features_per_group": 3, "encoder_type": "mlp", "encoder_mlp_hidden_dim": 32, "encoder_mlp_num_layers": 2,
    "recompute_layer": False, "num_thinking_rows": 0, "seed": SEED,
}


def _standard_normal_borders(n_buckets: int) -> torch.Tensor:
    """Bar borders at equal-mass quantiles of N(0, 1), shape [n_buckets + 1] (targets are z-scored per task)."""
    p = torch.linspace(0.0, 1.0, n_buckets + 3, dtype=torch.float64)[1:-1]          # [n_buckets + 1], inside (0, 1)
    return (math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)).float()                   # [n_buckets + 1]


def build_tiny_regressor(**kwargs: Any) -> Any:
    """An initialised ``TabPFNRegressor`` around a random tiny transformer (no file involved).

    Args:
        **kwargs: Forwarded to ``TabPFNRegressor`` (``device='cpu'`` is the default here).

    Returns:
        The regressor with ``models_`` loaded from a ``RegressorModelSpecs``.
    """
    from tabpfn import TabPFNRegressor  # noqa: PLC0415
    from tabpfn.architectures import ARCHITECTURES  # noqa: PLC0415
    from tabpfn.architectures.base.bar_distribution import FullSupportBarDistribution  # noqa: PLC0415
    from tabpfn.base import RegressorModelSpecs  # noqa: PLC0415
    from tabpfn.constants import ModelVersion  # noqa: PLC0415
    from tabpfn.inference_config import InferenceConfig  # noqa: PLC0415

    architecture = ARCHITECTURES[_ARCHITECTURE_NAME]
    config, _ = architecture.parse_config(dict(TINY_ARCHITECTURE))
    criterion = FullSupportBarDistribution(_standard_normal_borders(config.num_buckets), ignore_nan_targets=True)
    torch.manual_seed(SEED)
    model = architecture.get_architecture(config, n_out=config.num_buckets, cache_trainset_representation=False)
    with torch.no_grad():  # TabPFN zero-initialises the residual output projections, which makes a fresh model ignore its context
        for parameter in model.parameters():
            if not parameter.any():
                parameter.normal_(std=ZERO_INIT_REPLACEMENT_STD)
    spec = RegressorModelSpecs(model=model, architecture_config=config, norm_criterion=criterion,
                               inference_config=InferenceConfig.get_default("regression", ModelVersion.V2_5))
    kwargs.setdefault("device", "cpu")
    regressor = TabPFNRegressor(model_path=spec, **kwargs)
    regressor._initialize_model_variables()
    return regressor


@pytest.fixture(scope="session")
def tiny_tabpfn_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Path of a tiny random TabPFN-2.5-architecture checkpoint in TabPFN's own format (seed 42)."""
    from tabpfn.model_loading import save_tabpfn_model  # noqa: PLC0415

    path = Path(tmp_path_factory.mktemp("tiny_tabpfn")) / "tiny-v2.5-regressor.ckpt"
    save_tabpfn_model(build_tiny_regressor(), path, additional_fields={"architecture_name": _ARCHITECTURE_NAME})
    return str(path)


@pytest.fixture
def tiny_regressor(tiny_tabpfn_checkpoint: str) -> Any:
    """``TabPFNRegressor`` on the tiny checkpoint: CPU, 2 estimators, seed 42, ``fit_mode='batched'`` (finetuning).

    Initialised (``models_`` exists), target transform off as in finetuning, ``differentiable_input=False`` as in
    ``tabpfn.finetuning.FinetunedTabPFNRegressor``.
    """
    from tabpfn import TabPFNRegressor  # noqa: PLC0415

    regressor = TabPFNRegressor(
        model_path=tiny_tabpfn_checkpoint, device="cpu", n_estimators=2, random_state=SEED, fit_mode="batched",
        differentiable_input=False, ignore_pretraining_limits=True,
        inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": (None,)})
    regressor._initialize_model_variables()
    return regressor
