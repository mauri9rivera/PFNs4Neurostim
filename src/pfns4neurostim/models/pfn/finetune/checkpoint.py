"""Save, load and hash finetuned TabPFN-2.5 weights (finetuning plan Step 5).

Public contract (``loop.py`` and the ``tabpfn_v2_5_rcft`` registry row code against it): :func:`weights_hash`,
:func:`save_checkpoint`, :func:`load_finetuned_regressor`, plus :func:`checkpoint_hash` (the hash stored in a file).

**Format.** A checkpoint is TabPFN's own file (``tabpfn.model_loading.save_tabpfn_model``: ``state_dict`` with the
bar-distribution ``criterion.*`` buffers, and the architecture ``config``), so ``TabPFNRegressor(model_path=path)`` loads
it directly. Three extra keys are added, which TabPFN's loader ignores: ``architecture_name`` (without it TabPFN 6.3.2
mistakes the file for a v2 checkpoint and picks the v2 inference config), ``model_version`` (the weights hash) and
``metadata`` (the caller's record of the run). The inference config is left out on purpose: TabPFN then rebuilds the
v2.5 default, as for the official checkpoint; per-run overrides (target transform off) are regressor arguments.

**Hash.** SHA-1 over the model's ``state_dict`` in sorted key order, each entry as key, dtype, shape and raw bytes.
It covers the transformer weights only; the bar-distribution borders are fixed by the pretrained model.
"""
from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

__all__ = ["weights_hash", "save_checkpoint", "load_finetuned_regressor", "checkpoint_hash"]

#: Length of the hash in hex characters (same convention as ``config._environment_hash``).
_HASH_HEX_CHARS = 12
#: Prefix TabPFN gives the bar-distribution buffers inside the checkpoint's ``state_dict``.
_CRITERION_PREFIX = "criterion."
#: Architecture registry key of the TabPFN-2.5 transformer (``tabpfn.architectures.ARCHITECTURES``).
_ARCHITECTURE_NAME = "base"


def _hash_state_dict(state_dict: Mapping[str, torch.Tensor]) -> str:
    """SHA-1 over a state dict in sorted key order (key, dtype, shape, bytes), first 12 hex characters."""
    digest = hashlib.sha1()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()                         # [...]
        digest.update(f"{key}|{tensor.dtype}|{tuple(tensor.shape)}|".encode("utf-8"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())                  # [n_bytes] raw bytes, any dtype
    return digest.hexdigest()[:_HASH_HEX_CHARS]


def weights_hash(model: torch.nn.Module) -> str:
    """Short stable hash of a model's weights (the finetuned row's ``model_version``).

    Args:
        model: The transformer (``regressor.models_[0]``).

    Returns:
        12 hex characters; any change to any weight, key, dtype or shape changes it.
    """
    return _hash_state_dict(model.state_dict())


def _read_checkpoint(path: str) -> dict[str, Any]:
    """Load a TabPFN checkpoint file on the CPU (trusted file: the pickle holds config dicts, not only tensors)."""
    return torch.load(path, map_location="cpu", weights_only=False)


@functools.lru_cache(maxsize=16)
def _stored_hash(path: str, mtime_ns: int, size: int, verify: bool) -> Optional[str]:
    """The ``model_version`` stored in a checkpoint file, optionally re-verified against its own weights.

    ``mtime_ns`` and ``size`` are cache keys only, so a rewritten file is read again.
    """
    del mtime_ns, size
    checkpoint = _read_checkpoint(path)
    stored = checkpoint.get("model_version")
    if verify and stored is not None:
        weights = {k: v for k, v in checkpoint["state_dict"].items() if not k.startswith(_CRITERION_PREFIX)}
        actual = _hash_state_dict(weights)
        if actual != stored:
            raise ValueError(f"checkpoint {path} is corrupt: stored model_version {stored}, its weights hash to {actual}.")
    return stored


def checkpoint_hash(path: str, *, verify: bool = True) -> str:
    """The weights hash stored in a finetuned checkpoint (cached per file version).

    Args:
        path: Checkpoint written by :func:`save_checkpoint`.
        verify: Also recompute the hash from the file's weights and raise if it differs from the stored one.

    Returns:
        The stored ``model_version``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file carries no ``model_version`` (not written by :func:`save_checkpoint`), or ``verify``
            finds the weights changed.
    """
    stat = os.stat(path)
    stored = _stored_hash(str(path), stat.st_mtime_ns, stat.st_size, verify)
    if stored is None:
        raise ValueError(f"checkpoint {path} has no model_version: it was not written by save_checkpoint.")
    return stored


def save_checkpoint(regressor: Any, path: str, metadata: Mapping[str, Any]) -> str:
    """Save the regressor's finetuned weights to ``path`` with ``metadata``; return :func:`weights_hash`.

    Uses TabPFN's own writer, so ``TabPFNRegressor(model_path=path)`` loads the file. The file is written under a
    temporary name and renamed, so an interrupted write never leaves a truncated checkpoint.

    Args:
        regressor: An initialised ``TabPFNRegressor`` (``models_`` exists), e.g. after finetuning.
        path: Destination file; parent directories are created.
        metadata: Plain, picklable record of the run (config, step, validation loss, generator id, ...).

    Returns:
        The weights hash, also stored in the file as ``model_version``.

    Raises:
        RuntimeError: If the regressor has no model yet, or its bar distribution is not the pretrained one (a
            constant-target ``fit`` replaces it with two borders).
    """
    from tabpfn.model_loading import save_tabpfn_model  # noqa: PLC0415 - heavy import, load on demand

    if not hasattr(regressor, "models_"):
        raise RuntimeError("save_checkpoint: the regressor has no model yet; initialise or fit it first.")
    n_borders = regressor.znorm_space_bardist_.borders.numel()
    n_expected = regressor.configs_[0].num_buckets + 1
    if n_borders != n_expected:
        raise RuntimeError(f"save_checkpoint: the bar distribution has {n_borders} borders, expected {n_expected}; "
                           "was the regressor fitted on a constant target?")
    digest = weights_hash(regressor.models_[0])
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    save_tabpfn_model(regressor, partial, additional_fields={
        "architecture_name": _ARCHITECTURE_NAME, "model_version": digest, "metadata": dict(metadata)})
    os.replace(partial, target)
    return digest


def load_finetuned_regressor(path: str, *, expected_hash: Optional[str] = None, **regressor_kwargs: Any) -> Any:
    """A ``TabPFNRegressor`` carrying the weights saved at ``path``; raises if ``expected_hash`` does not match.

    The model is initialised now (not at the first ``fit``) and its weights are hashed, so a mismatch fails here.

    Args:
        path: Checkpoint written by :func:`save_checkpoint` (or any TabPFN checkpoint, which has no stored hash).
        expected_hash: Hash the caller recorded (e.g. a registry ``model_version``); ``None`` skips that comparison.
        **regressor_kwargs: Forwarded to ``TabPFNRegressor`` (``device``, ``n_estimators``, ``fit_mode``, ...).

    Returns:
        The initialised regressor.

    Raises:
        ValueError: If the loaded weights hash differs from ``expected_hash`` or from the hash stored in the file.
    """
    from tabpfn import TabPFNRegressor  # noqa: PLC0415 - heavy import, load on demand

    regressor = TabPFNRegressor(model_path=str(path), **regressor_kwargs)
    regressor._initialize_model_variables()  # TabPFN's own loader, as fit / fit_from_preprocessed call it
    actual = weights_hash(regressor.models_[0])
    stat = os.stat(path)
    stored = _stored_hash(str(path), stat.st_mtime_ns, stat.st_size, False)
    for label, reference in (("expected_hash", expected_hash), ("hash stored in the file", stored)):
        if reference is not None and reference != actual:
            raise ValueError(f"checkpoint {path}: loaded weights hash to {actual}, but the {label} is {reference}.")
    return regressor
