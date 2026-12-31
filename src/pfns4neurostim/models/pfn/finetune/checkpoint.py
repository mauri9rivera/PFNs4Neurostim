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

**Low-rank adaptation checkpoints (plan Step 11).** :func:`save_lora_checkpoint` writes the same TabPFN file, whose
``state_dict`` holds the **merged** weights (base + every adapter), so the registry row loads and serves it exactly like a
full-finetuning checkpoint and its ``model_version`` is the hash of the function actually served. Two keys are added:
``finetune_method: lora`` and ``lora`` (the adapter config, the adapted tensor names, the adapter tensors A and B, and
the weights hash of the base model they were trained on). An in-memory merge cannot be served instead: TabPFN's ``fit``
re-reads ``model_path`` on every call. :func:`load_lora_regressor` rebuilds the base model, re-attaches the saved
adapters and (by default) merges them, checking the base hash and the merged result against the stored weights. A
full-finetuning file carries neither key and is written and read exactly as before.
"""
from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

__all__ = ["weights_hash", "save_checkpoint", "load_finetuned_regressor", "checkpoint_hash", "save_lora_checkpoint",
           "load_lora_regressor", "checkpoint_record", "FINETUNE_METHOD_FIELD", "LORA_FIELD", "MERGE_ATOL"]

#: Length of the hash in hex characters (same convention as ``config._environment_hash``).
_HASH_HEX_CHARS = 12
#: Prefix TabPFN gives the bar-distribution buffers inside the checkpoint's ``state_dict``.
_CRITERION_PREFIX = "criterion."
#: Architecture registry key of the TabPFN-2.5 transformer (``tabpfn.architectures.ARCHITECTURES``).
_ARCHITECTURE_NAME = "base"
#: Top-level key naming the finetuning method of a low-rank adaptation file (absent in a full-finetuning file).
FINETUNE_METHOD_FIELD = "finetune_method"
#: Top-level key of the low-rank adaptation record.
LORA_FIELD = "lora"
#: Largest absolute difference allowed between the stored merged weights and base + adapters merged again at load:
#: float32 rounding of one addition and one rank-r matmul on another device (about 1e-7 of the weights' O(1) scale).
MERGE_ATOL = 1.0e-5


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


def save_checkpoint(regressor: Any, path: str, metadata: Mapping[str, Any], *,
                    extra_fields: Optional[Mapping[str, Any]] = None) -> str:
    """Save the regressor's finetuned weights to ``path`` with ``metadata``; return :func:`weights_hash`.

    Uses TabPFN's own writer, so ``TabPFNRegressor(model_path=path)`` loads the file. The file is written under a
    temporary name and renamed, so an interrupted write never leaves a truncated checkpoint.

    Args:
        regressor: An initialised ``TabPFNRegressor`` (``models_`` exists), e.g. after finetuning.
        path: Destination file; parent directories are created.
        metadata: Plain, picklable record of the run (config, step, validation loss, generator id, ...).
        extra_fields: Further top-level keys of the file (the low-rank adaptation record of
            :func:`save_lora_checkpoint`); ``None`` for a full-finetuning checkpoint, whose file is then unchanged.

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
    fields = {"architecture_name": _ARCHITECTURE_NAME, "model_version": digest, "metadata": dict(metadata)}
    if extra_fields is not None:
        clash = sorted(set(fields) & set(extra_fields))
        if clash:
            raise ValueError(f"save_checkpoint: extra_fields may not replace {clash}.")
        fields.update(extra_fields)
    save_tabpfn_model(regressor, partial, additional_fields=fields)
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


# ----------------------------------------------------------------------------------------------------------------------
# low-rank adaptation (plan Step 11)
# ----------------------------------------------------------------------------------------------------------------------
class _StateDictView:
    """Duck-typed model whose ``state_dict()`` is a fixed mapping (the merged weights), for TabPFN's writer."""

    def __init__(self, state_dict: dict[str, torch.Tensor]) -> None:
        self._state_dict = state_dict

    def state_dict(self) -> dict[str, torch.Tensor]:
        """The fixed mapping."""
        return self._state_dict


class _RegressorView:
    """The three attributes :func:`save_checkpoint` reads from a regressor, with the model replaced by a view."""

    def __init__(self, regressor: Any, model: _StateDictView) -> None:
        self.models_ = [model]
        self.configs_ = regressor.configs_
        self.znorm_space_bardist_ = regressor.znorm_space_bardist_


def save_lora_checkpoint(regressor: Any, path: str, metadata: Mapping[str, Any], lora_config: Any,
                         base_model_version: str) -> str:
    """Save an adapted regressor as a TabPFN file of merged weights plus its adapters; return the merged weights hash.

    The training model is not changed: the merged weights are computed on the side (:func:`lora.merged_state_dict`).

    Args:
        regressor: Initialised ``TabPFNRegressor`` whose model carries the attached (unmerged) adapters.
        path: Destination file.
        metadata: Plain record of the run.
        lora_config: The :class:`~pfns4neurostim.models.pfn.finetune.lora.LoRAConfig` the adapters were built with.
        base_model_version: :func:`weights_hash` of the base model before the adapters were attached.

    Returns:
        The hash of the merged weights, stored as ``model_version``.

    Raises:
        RuntimeError: The model carries no adapter, an adapter is merged, or the adapter tensors do not match the
            attached set (never an empty adapter record, the legacy defect).
    """
    from .lora import (  # noqa: PLC0415 - lora imports nothing from here; kept local like the other heavy imports
        adapter_state_dict, adapters_merged, attached_targets, config_record, merged_state_dict)

    model = regressor.models_[0]
    targets = attached_targets(model)
    adapters = adapter_state_dict(model)  # raises when nothing is attached
    if not targets or set(adapters) != {f"{t}.lora_{m}" for t in targets for m in ("A", "B")}:
        raise RuntimeError(f"save_lora_checkpoint: adapter tensors {sorted(adapters)} do not match the attached "
                           f"targets {targets}.")
    if adapters_merged(model):
        raise RuntimeError("save_lora_checkpoint: an adapter is merged; save the unmerged model.")
    record = {"config": config_record(lora_config), "targets": targets, "adapters": adapters,
              "base_model_version": str(base_model_version)}
    view = _RegressorView(regressor, _StateDictView(merged_state_dict(model)))
    return save_checkpoint(view, path, metadata, extra_fields={FINETUNE_METHOD_FIELD: "lora", LORA_FIELD: record})


@functools.lru_cache(maxsize=16)
def _stored_record(path: str, mtime_ns: int, size: int) -> dict[str, Any]:
    """Method and low-rank adaptation config of a checkpoint file (tensors left out); cache keys as :func:`_stored_hash`."""
    del mtime_ns, size
    checkpoint = _read_checkpoint(path)
    lora = checkpoint.get(LORA_FIELD)
    return {"finetune_method": checkpoint.get(FINETUNE_METHOD_FIELD, "full"),
            "lora_config": None if lora is None else dict(lora["config"]),
            "base_model_version": None if lora is None else lora["base_model_version"]}


def checkpoint_record(path: str) -> dict[str, Any]:
    """``{'finetune_method': 'full' | 'lora', 'lora_config': dict | None, 'base_model_version': str | None}`` of a file.

    Args:
        path: Checkpoint written by :func:`save_checkpoint` or :func:`save_lora_checkpoint`.

    Returns:
        A copy of the cached record.
    """
    stat = os.stat(path)
    return dict(_stored_record(str(path), stat.st_mtime_ns, stat.st_size))


def load_lora_regressor(path: str, *, merge: bool = True, atol: float = MERGE_ATOL, **regressor_kwargs: Any) -> Any:
    """Rebuild a low-rank adaptation checkpoint from its base model and adapters.

    Builds ``TabPFNRegressor(**regressor_kwargs)`` (the default TabPFN-2.5 checkpoint unless ``model_path`` is given),
    checks that its weights hash to the base hash the file records, attaches adapters with the saved config and loads
    the saved tensors. With ``merge`` the adapters are folded in and removed, and the result is compared with the
    file's stored merged weights.

    Serving goes through the file itself (``TabPFNRegressor(model_path=path)``, the registry row), because ``fit``
    re-reads ``model_path``; this loader is for verification and for continuing training from the adapters
    (``merge=False``).

    Args:
        path: File written by :func:`save_lora_checkpoint`.
        merge: Fold and remove the adapters (plain model) instead of leaving them attached and trainable.
        atol: Largest absolute difference allowed against the stored merged weights (``merge`` only).
        **regressor_kwargs: Forwarded to ``TabPFNRegressor``.

    Returns:
        The initialised regressor.

    Raises:
        ValueError: Not a low-rank adaptation file, a base model whose hash differs from the recorded one, a target set
            that differs, or merged weights further than ``atol`` from the stored ones.
    """
    from tabpfn import TabPFNRegressor  # noqa: PLC0415 - heavy import, load on demand

    from .lora import LoRAConfig, attach_lora, load_adapter_state_dict, merge_lora, remove_lora  # noqa: PLC0415

    checkpoint = _read_checkpoint(path)
    record = checkpoint.get(LORA_FIELD)
    if record is None or checkpoint.get(FINETUNE_METHOD_FIELD) != "lora":
        raise ValueError(f"{path} is not a low-rank adaptation checkpoint (no {LORA_FIELD!r} record).")
    regressor = TabPFNRegressor(**regressor_kwargs)
    regressor._initialize_model_variables()
    model = regressor.models_[0]
    base = weights_hash(model)
    if base != record["base_model_version"]:
        raise ValueError(f"{path}: the adapters were trained on base weights {record['base_model_version']}, the "
                         f"base model loaded hashes to {base}.")
    config_values = dict(record["config"])
    config = LoRAConfig(**{**config_values, "targets": tuple(config_values["targets"])})
    targets = [t.name for t in attach_lora(model, config)]
    if targets != list(record["targets"]):
        raise ValueError(f"{path}: re-attached targets differ from the saved ones.")
    load_adapter_state_dict(model, record["adapters"])
    if merge:
        merge_lora(model)
        remove_lora(model)
        stored = {k: v for k, v in checkpoint["state_dict"].items() if not k.startswith(_CRITERION_PREFIX)}
        current = model.state_dict()
        if set(current) != set(stored):
            raise ValueError(f"{path}: merged model keys differ from the stored weights.")
        worst = max(float((current[k].detach().cpu().float() - stored[k].float()).abs().max()) for k in stored)
        if worst > atol:
            raise ValueError(f"{path}: base + adapters differ from the stored merged weights by {worst:.3g} > {atol:g}.")
    return regressor
