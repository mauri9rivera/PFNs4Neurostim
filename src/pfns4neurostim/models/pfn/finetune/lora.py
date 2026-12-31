"""Low-rank adaptation (LoRA) of TabPFN-2.5 for the recruitment-curve finetuning (finetuning plan Step 11).

Public contract (``loop.py``, ``checkpoint.py`` and the tests code against it): :class:`LoRAConfig`,
:func:`validate_lora_config`, :func:`attach_lora`, :func:`merge_lora`, :func:`unmerge_lora`, :func:`remove_lora`,
:func:`merged_state_dict`, :func:`adapter_state_dict`, :func:`load_adapter_state_dict`, :class:`LoRADeltaPenalty`,
:func:`count_parameters`, :func:`describe_targets`.

**Adapter.** Each targeted weight W (viewed as a matrix ``[out, in]``) becomes ``W + s * B @ A`` with
``A: [rank, in]``, ``B: [out, rank]`` and ``s = alpha / rank`` (Hu et al. 2021, Eq. 3), through
``torch.nn.utils.parametrize`` so TabPFN's own forward code, which reads its raw attention tensors directly, is
untouched. Initialisation as Hugging Face PEFT (``LoraLayer.reset_lora_parameters``): A is kaiming-uniform with
``a = sqrt(5)`` on its ``[rank, in]`` layout, so its bound is ``1 / sqrt(in)``; B is zeros, so the adapted model equals
the pretrained one at step 0. (The legacy code stored A as ``[in, rank]``, which made torch read ``rank`` as the fan-in
and gave a bound ``sqrt(in / rank)`` times too large: 4.9x for in = 192 and 6.9x for in = 384 at rank 8.)

**Targets (TabPFN 6.3.2 ``architectures.base``).** In each of the last ``n_layers`` layers of
``transformer_encoder.layers``:

* ``self_attn_between_items._w_qkv`` ``[3, nhead, d_k, emsize]``: used as ``x @ W.reshape(-1, emsize).T``, so it is a
  ``[3 * nhead * d_k, emsize]`` (``[out, in]``) matrix;
* ``self_attn_between_items._w_out`` ``[nhead, d_k, emsize]``: used as ``einsum('... h d, h d s -> ... s')``, so
  ``W.reshape(-1, emsize)`` is ``[in, out]`` (transposed with respect to ``nn.Linear``); its delta is built in that
  layout;
* ``mlp.linear1.weight`` and ``mlp.linear2.weight`` (``nn.Linear``, ``[out, in]``);

plus every ``nn.Linear`` of ``decoder_dict`` (``decoder_dict.standard.0`` and ``.2``). Feature attention
(``self_attn_between_features``), the input encoders (``encoder.*``, whose ``encoder.5.mlp`` the legacy ``'.mlp.'``
substring pattern also matched), ``y_encoder``, the thinking tokens and the feature embeddings are never adapted.
Module paths are matched with anchored full-match regexes and the matched set is checked against the set expected
from the model's own depth; any difference raises.

**No adapter dropout.** A weight parametrisation has no access to the layer input that PEFT's dropout acts on, and the
run is a single pass over about 100,000 fresh tasks (no task is seen twice), which leaves nothing to overfit by
repetition.

**Penalty.** :class:`LoRADeltaPenalty` is the L2 penalty toward the pretrained weights (L2-SP) of the full arm evaluated
on the effective weights: every untargeted parameter is frozen at its pretrained value, so
``sum ||theta - theta0||^2 = sum_targets ||s B A||_F^2``. The same ``l2sp_weight`` therefore means the same thing in
both arms. AdamW's own weight decay stays 0: on A and B it would penalise ``||A||^2 + ||B||^2`` (a nuclear-norm-like
term, not a distance from the pretrained weights) and would shrink A even while B is 0.
"""
from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass
from typing import Any, Iterator, Mapping

import torch
from torch import nn
from torch.nn.utils import parametrize

__all__ = ["LoRAConfig", "LoRATarget", "TARGET_KINDS", "validate_lora_config", "attach_lora", "attached_targets",
           "adapters_merged", "merge_lora", "unmerge_lora", "remove_lora", "merged_state_dict", "adapter_state_dict",
           "load_adapter_state_dict", "LoRADeltaPenalty", "LoRAParametrization", "count_parameters",
           "describe_targets", "expected_target_names", "config_record"]

#: Weight layouts: ``W.reshape(-1, W.shape[-1])`` is ``[out, in]`` (``nn.Linear``, ``_w_qkv``) or ``[in, out]``
#: (``_w_out``).
OUT_IN, IN_OUT = "out_in", "in_out"
#: Gain parameter of PEFT's kaiming-uniform initialisation of A (``LoraLayer.reset_lora_parameters``).
PEFT_KAIMING_A = math.sqrt(5.0)
#: Prefix of the transformer layer stack and of the decoder heads.
_LAYERS = r"transformer_encoder\.layers\.(\d+)"
_DECODER = r"decoder_dict\.[^.]+\.\d+"


@dataclass(frozen=True)
class _TargetKind:
    """One kind of adapted tensor: module path regex (full match), tensor name, layout, and whether it is per layer."""

    pattern: str
    tensor: str
    layout: str
    per_layer: bool


#: The target kinds a config may name (``LoRAConfig.targets``).
TARGET_KINDS: dict[str, _TargetKind] = {
    "item_attention_qkv": _TargetKind(rf"{_LAYERS}\.self_attn_between_items", "_w_qkv", OUT_IN, True),
    "item_attention_out": _TargetKind(rf"{_LAYERS}\.self_attn_between_items", "_w_out", IN_OUT, True),
    "mlp_linear1": _TargetKind(rf"{_LAYERS}\.mlp\.linear1", "weight", OUT_IN, True),
    "mlp_linear2": _TargetKind(rf"{_LAYERS}\.mlp\.linear2", "weight", OUT_IN, True),
    "decoder": _TargetKind(_DECODER, "weight", OUT_IN, False),
}


@dataclass(frozen=True)
class LoRAConfig:
    """Every value of the low-rank adaptation (the experiment YAML's top-level ``lora:`` block; no defaults).

    Attributes:
        rank: Rank r of every adapter.
        alpha: Scaling numerator; the adapter is multiplied by ``alpha / rank``.
        n_layers: Number of transformer layers adapted, counted from the last one.
        targets: Target kinds, a subset of :data:`TARGET_KINDS`.
    """

    rank: int
    alpha: float
    n_layers: int
    targets: tuple[str, ...]

    @property
    def scaling(self) -> float:
        """``alpha / rank``."""
        return self.alpha / self.rank


@dataclass(frozen=True)
class LoRATarget:
    """One adapted tensor.

    Attributes:
        name: ``<module path>.<tensor name>`` (the clean ``state_dict`` key of the tensor).
        module_path: Path of the owning module in ``model.named_modules()``.
        tensor: Attribute name of the tensor on that module.
        kind: Key of :data:`TARGET_KINDS`.
        shape: Shape of the tensor.
        in_features: Input dimension of the adapter (columns of A).
        out_features: Output dimension of the adapter (rows of B).
    """

    name: str
    module_path: str
    tensor: str
    kind: str
    shape: tuple[int, ...]
    in_features: int
    out_features: int


def validate_lora_config(config: LoRAConfig) -> None:
    """Fail fast on values that cannot run (also called by the experiment loader before any model is built).

    Args:
        config: LoRA settings.

    Raises:
        ValueError: A rank or layer count below 1, an alpha that is not finite and positive, or targets that are empty,
            repeated or unknown.
    """
    if isinstance(config.rank, bool) or config.rank < 1:
        raise ValueError(f"LoRAConfig.rank must be >= 1, got {config.rank!r}")
    if isinstance(config.n_layers, bool) or config.n_layers < 1:
        raise ValueError(f"LoRAConfig.n_layers must be >= 1, got {config.n_layers!r}")
    if not (math.isfinite(config.alpha) and config.alpha > 0.0):
        raise ValueError(f"LoRAConfig.alpha must be finite and > 0, got {config.alpha!r}")
    targets = tuple(config.targets)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError(f"LoRAConfig.targets must be a non-empty list without repeats, got {list(targets)}")
    unknown = sorted(set(targets) - set(TARGET_KINDS))
    if unknown:
        raise ValueError(f"LoRAConfig.targets has unknown kind(s) {unknown}; known: {sorted(TARGET_KINDS)}")


# ----------------------------------------------------------------------------------------------------------------------
# the parametrisation
# ----------------------------------------------------------------------------------------------------------------------
class LoRAParametrization(nn.Module):
    """``W -> W + (alpha / rank) * B @ A`` for one weight tensor, in the tensor's own layout.

    Args:
        shape: Shape of the adapted tensor.
        layout: :data:`OUT_IN` or :data:`IN_OUT` (how ``W.reshape(-1, shape[-1])`` maps inputs to outputs).
        rank: Adapter rank.
        alpha: Scaling numerator.
        device: Device of the adapter tensors (that of W).
        dtype: Dtype of the adapter tensors (that of W).
    """

    def __init__(self, shape: tuple[int, ...], layout: str, rank: int, alpha: float, *,
                 device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        if layout not in (OUT_IN, IN_OUT):
            raise ValueError(f"unknown layout {layout!r}")
        rows, cols = math.prod(shape[:-1]), shape[-1]
        in_features, out_features = (cols, rows) if layout == OUT_IN else (rows, cols)
        self.shape = tuple(shape)
        self.layout = layout
        self.scaling = alpha / rank
        self.merged = False
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=dtype))   # [r, in]
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))  # [out, r]
        nn.init.kaiming_uniform_(self.lora_A, a=PEFT_KAIMING_A)  # fan_in = in: bound 1 / sqrt(in), as PEFT

    @property
    def in_features(self) -> int:
        """Columns of A."""
        return self.lora_A.shape[1]

    @property
    def out_features(self) -> int:
        """Rows of B."""
        return self.lora_B.shape[0]

    def delta(self) -> torch.Tensor:
        """The adapter's weight change ``s * B @ A`` reshaped to the tensor's layout, shape ``self.shape``."""
        product = (self.lora_B @ self.lora_A) * self.scaling  # [out, in]
        if self.layout == IN_OUT:
            product = product.T                                # [in, out]
        return product.reshape(self.shape)                     # e.g. [h, d, s] for _w_out

    def forward(self, original: torch.Tensor) -> torch.Tensor:
        """The effective weight: ``original`` once merged (the delta is already folded in), else ``original + delta``."""
        return original if self.merged else original + self.delta()


# ----------------------------------------------------------------------------------------------------------------------
# targeting
# ----------------------------------------------------------------------------------------------------------------------
def _layer_stack(model: nn.Module) -> nn.ModuleList:
    """The transformer layer stack; refuses a model with a separate decoder stack (not the TabPFN-2.5 layout)."""
    if getattr(model, "transformer_decoder", None) is not None:
        raise ValueError("LoRA targeting expects TabPFN-2.5's layout without a separate transformer_decoder stack.")
    return model.transformer_encoder.layers


def expected_target_names(model: nn.Module, config: LoRAConfig) -> list[str]:
    """The adapted tensor names implied by the model's depth and the config, built from the structure (not by regex).

    Args:
        model: The (unadapted) transformer.
        config: LoRA settings.

    Returns:
        Sorted ``<module path>.<tensor>`` names.

    Raises:
        ValueError: ``n_layers`` exceeds the model's depth.
    """
    depth = len(_layer_stack(model))
    if config.n_layers > depth:
        raise ValueError(f"LoRAConfig.n_layers is {config.n_layers} but the model has {depth} layers.")
    first = depth - config.n_layers
    per_layer = {"item_attention_qkv": "self_attn_between_items._w_qkv",
                 "item_attention_out": "self_attn_between_items._w_out",
                 "mlp_linear1": "mlp.linear1.weight", "mlp_linear2": "mlp.linear2.weight"}
    names = [f"transformer_encoder.layers.{i}.{per_layer[kind]}"
             for kind in config.targets if kind in per_layer for i in range(first, depth)]
    if "decoder" in config.targets:
        names += [f"decoder_dict.{head}.{j}.weight" for head, sequential in model.decoder_dict.items()
                  for j, module in enumerate(sequential) if isinstance(module, nn.Linear)]
    return sorted(names)


def _match_targets(model: nn.Module, config: LoRAConfig) -> list[tuple[str, str, str, nn.Module]]:
    """``(module_path, tensor, kind, module)`` of every module whose path fully matches a configured target regex."""
    depth = len(_layer_stack(model))
    first = depth - config.n_layers
    matched = []
    for path, module in model.named_modules():
        for kind in config.targets:
            spec = TARGET_KINDS[kind]
            hit = re.fullmatch(spec.pattern, path)
            if hit is None:
                continue
            if spec.per_layer and int(hit.group(1)) < first:
                continue
            if kind == "decoder" and not isinstance(module, nn.Linear):
                continue
            matched.append((path, spec.tensor, kind, module))
    return matched


def attach_lora(model: nn.Module, config: LoRAConfig) -> list[LoRATarget]:
    """Freeze every parameter of ``model`` and attach one trainable adapter per target (B = 0: outputs unchanged).

    Args:
        model: The transformer (``regressor.models_[0]``), on its final device.
        config: LoRA settings.

    Returns:
        The adapted tensors, sorted by name.

    Raises:
        ValueError: Invalid config, adapters already attached, a target tensor missing or not a parameter (e.g. an
            attention layer without a stacked ``_w_qkv``), or a matched set that differs from the expected one.
    """
    validate_lora_config(config)
    if attached_targets(model):
        raise ValueError("attach_lora: the model already carries adapters.")
    matched = _match_targets(model, config)
    names = sorted(f"{path}.{tensor}" for path, tensor, _, _ in matched)
    expected = expected_target_names(model, config)
    if names != expected:
        raise ValueError(f"LoRA targeting mismatch: matched {sorted(set(names) - set(expected))} not expected, "
                         f"expected {sorted(set(expected) - set(names))} not matched.")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    targets: list[LoRATarget] = []
    for path, tensor, kind, module in matched:
        weight = module._parameters.get(tensor)
        if not isinstance(weight, nn.Parameter):
            raise ValueError(f"LoRA target {path}.{tensor} is not a parameter of {type(module).__name__} "
                             f"(got {type(weight).__name__}).")
        adapter = LoRAParametrization(tuple(weight.shape), TARGET_KINDS[kind].layout, config.rank, config.alpha,
                                      device=weight.device, dtype=weight.dtype)
        parametrize.register_parametrization(module, tensor, adapter)
        targets.append(LoRATarget(name=f"{path}.{tensor}", module_path=path, tensor=tensor, kind=kind,
                                  shape=tuple(weight.shape), in_features=adapter.in_features,
                                  out_features=adapter.out_features))
    return sorted(targets, key=lambda t: t.name)


def _adapters(model: nn.Module) -> Iterator[tuple[str, nn.Module, str, LoRAParametrization]]:
    """``(name, module, tensor, adapter)`` of every attached adapter, in ``named_modules`` order."""
    for path, module in model.named_modules():
        if not parametrize.is_parametrized(module):
            continue
        for tensor, plist in module.parametrizations.items():
            adapters = [p for p in plist if isinstance(p, LoRAParametrization)]
            if len(adapters) != len(plist) or len(adapters) != 1:
                raise ValueError(f"{path}.{tensor} carries parametrisations other than exactly one LoRA adapter.")
            yield (f"{path}.{tensor}" if path else tensor), module, tensor, adapters[0]


def attached_targets(model: nn.Module) -> list[str]:
    """Sorted names of the tensors that currently carry an adapter (empty for a plain model)."""
    return sorted(name for name, _, _, _ in _adapters(model))


def adapters_merged(model: nn.Module) -> bool:
    """Whether any attached adapter is currently merged into its base weight."""
    return any(adapter.merged for _, _, _, adapter in _adapters(model))


def merge_lora(model: nn.Module) -> int:
    """Fold every adapter into its base weight (``W <- W + s B A``); the adapters stay attached but inactive.

    The forward then reads the merged weight directly, so its outputs are those of the unmerged model up to the
    rounding of one addition.

    Returns:
        The number of adapters merged.

    Raises:
        RuntimeError: An adapter is already merged.
    """
    n = 0
    with torch.no_grad():
        for name, module, tensor, adapter in _adapters(model):
            if adapter.merged:
                raise RuntimeError(f"merge_lora: {name} is already merged.")
            module.parametrizations[tensor].original.add_(adapter.delta())
            adapter.merged = True
            n += 1
    return n


def unmerge_lora(model: nn.Module) -> int:
    """Undo :func:`merge_lora` (``W <- W - s B A``; equal to the base weight up to float rounding).

    Returns:
        The number of adapters unmerged.

    Raises:
        RuntimeError: An adapter is not merged.
    """
    n = 0
    with torch.no_grad():
        for name, module, tensor, adapter in _adapters(model):
            if not adapter.merged:
                raise RuntimeError(f"unmerge_lora: {name} is not merged.")
            module.parametrizations[tensor].original.sub_(adapter.delta())
            adapter.merged = False
            n += 1
    return n


def remove_lora(model: nn.Module) -> int:
    """Remove every adapter, leaving each tensor as a plain parameter holding its effective weight.

    Returns:
        The number of adapters removed.
    """
    entries = [(module, tensor) for _, module, tensor, _ in _adapters(model)]
    for module, tensor in entries:
        parametrize.remove_parametrizations(module, tensor, leave_parametrized=True)
    return len(entries)


# ----------------------------------------------------------------------------------------------------------------------
# state
# ----------------------------------------------------------------------------------------------------------------------
_PARAM_KEY = re.compile(r"^(?:(?P<prefix>.+)\.)?parametrizations\.(?P<tensor>[^.]+)\.(?P<rest>.+)$")


def merged_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """The ``state_dict`` of the effective (merged) model under the plain model's keys; ``model`` is not changed.

    Returns:
        Detached tensors keyed as in the unadapted model, so TabPFN's strict loader and :func:`weights_hash` accept it.

    Raises:
        ValueError: An unexpected ``parametrizations`` key (a parametrisation that is not a LoRA adapter).
    """
    effective = {name: getattr(module, tensor).detach().clone() for name, module, tensor, _ in _adapters(model)}
    out: dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        hit = _PARAM_KEY.match(key)
        if hit is None:
            out[key] = value.detach().clone()
            continue
        name = f"{hit['prefix']}.{hit['tensor']}" if hit["prefix"] else hit["tensor"]
        if hit["rest"] == "original":
            out[name] = effective[name]
        elif hit["rest"] not in ("0.lora_A", "0.lora_B"):
            raise ValueError(f"merged_state_dict: unexpected parametrisation key {key!r}")
    return out


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """The adapter tensors as ``{<target>.lora_A: [r, in], <target>.lora_B: [out, r]}`` (CPU copies).

    Raises:
        RuntimeError: No adapter is attached (the legacy code saved an empty dict after merging).
    """
    state: dict[str, torch.Tensor] = {}
    for name, _, _, adapter in _adapters(model):
        state[f"{name}.lora_A"] = adapter.lora_A.detach().cpu().clone()
        state[f"{name}.lora_B"] = adapter.lora_B.detach().cpu().clone()
    if not state:
        raise RuntimeError("adapter_state_dict: the model carries no adapter.")
    return state


def load_adapter_state_dict(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    """Copy saved adapter tensors into the attached adapters (strict: same keys, same shapes, none merged).

    Raises:
        ValueError: Missing or extra keys, a shape mismatch, or a merged adapter.
    """
    adapters = {name: adapter for name, _, _, adapter in _adapters(model)}
    expected = {f"{n}.lora_{m}" for n in adapters for m in ("A", "B")}
    if set(state) != expected:
        raise ValueError(f"adapter state keys differ: missing {sorted(expected - set(state))}, "
                         f"extra {sorted(set(state) - expected)}")
    with torch.no_grad():
        for name, adapter in adapters.items():
            if adapter.merged:
                raise ValueError(f"load_adapter_state_dict: {name} is merged; unmerge first.")
            for matrix in ("A", "B"):
                target = getattr(adapter, f"lora_{matrix}")
                source = state[f"{name}.lora_{matrix}"]
                if tuple(source.shape) != tuple(target.shape):
                    raise ValueError(f"{name}.lora_{matrix}: saved shape {tuple(source.shape)}, "
                                     f"attached {tuple(target.shape)}")
                target.copy_(source.to(device=target.device, dtype=target.dtype))


class LoRADeltaPenalty:
    """``weight * sum_targets ||s B A||_F^2``: L2-SP of the full arm on the effective weights (module docstring).

    Computed as ``s^2 * sum((B^T B) * (A A^T))`` per target, which equals ``||s B A||_F^2`` and costs ``O(r^2)``
    memory instead of a full weight-sized delta. Zero at initialisation (B = 0).

    Args:
        model: The adapted model (adapters attached).
        weight: Penalty weight, finite and >= 0 (the run's ``l2sp_weight``).

    Raises:
        ValueError: A negative or non-finite weight, or no adapter attached.
    """

    def __init__(self, model: nn.Module, weight: float) -> None:
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"LoRADeltaPenalty weight must be finite and >= 0, got {weight!r}.")
        self.weight = float(weight)
        if not attached_targets(model):
            raise ValueError("LoRADeltaPenalty: the model carries no adapter.")

    def __call__(self, model: nn.Module) -> torch.Tensor:
        """The penalty as a differentiable scalar on the adapters' device, shape []."""
        terms = []
        for _, _, _, adapter in _adapters(model):
            gram_b = adapter.lora_B.T @ adapter.lora_B   # [r, r]
            gram_a = adapter.lora_A @ adapter.lora_A.T   # [r, r]
            terms.append(adapter.scaling ** 2 * (gram_b * gram_a).sum())
        return self.weight * torch.stack([t.to(terms[0].device) for t in terms]).sum()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """``(trainable, total)`` parameter counts (total includes the adapters)."""
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)


def describe_targets(targets: list[LoRATarget], config: LoRAConfig) -> str:
    """A printable summary: the config, the number of adapters per kind, and every adapted tensor with its shapes."""
    counts: dict[str, int] = {}
    for target in targets:
        counts[target.kind] = counts.get(target.kind, 0) + 1
    lines = [f"[lora] rank {config.rank}, alpha {config.alpha} (scaling {config.scaling:g}), last {config.n_layers} "
             f"layer(s); {len(targets)} adapters: " + ", ".join(f"{k} x{n}" for k, n in counts.items())]
    lines += [f"[lora]   {t.name} {list(t.shape)}: A [{config.rank}, {t.in_features}], B [{t.out_features}, "
              f"{config.rank}]" for t in targets]
    return "\n".join(lines)


def config_record(config: LoRAConfig) -> dict[str, Any]:
    """The config as plain YAML / pickle-safe types (``targets`` as a list)."""
    record = dataclasses.asdict(config)
    record["targets"] = list(config.targets)
    return record
