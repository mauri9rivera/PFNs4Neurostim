"""Count the parameters of every model in the workshop benchmark table and write them to a CSV the table reads.

    python scripts/count_model_params.py --config configs/workshop/aaai27_neuroai.yaml

Two kinds of count, never mixed (the table caption says which is which):

* **PFNs: pretrained weights**, frozen at inference. The number of tensor elements in the released checkpoint the
  benchmark ran (``benchmark.param_counts.sources`` in the workshop config names each file). A local checkpoint is read
  in full; a checkpoint that is not on this machine is counted from its safetensors *header* alone (shapes only, read
  by an HTTP range request of a few kB), so no weights are downloaded.
* **GPs: kernel hyperparameters** fitted (GP-MLL) or set (GP-fixed) per task: ``named_parameters()`` of the gpytorch
  model built on a dummy context with each dataset's input dimension D. They depend on D, so one count per dataset.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import struct
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from pfns4neurostim.models.pfn.external import EXTERNAL_SPECS

#: Size of the safetensors length prefix: one little-endian unsigned 64-bit integer.
_SAFETENSORS_PREFIX_BYTES = 8


def _numel_state(obj: Any) -> int:
    """Total tensor elements of a checkpoint object: a module, a state dict, or a dict holding ``state_dict``."""
    if isinstance(obj, torch.nn.Module):
        return int(sum(p.numel() for p in obj.state_dict().values()))
    if isinstance(obj, dict) and "state_dict" in obj:
        return _numel_state(obj["state_dict"])
    if isinstance(obj, dict):
        tensors = [v for v in obj.values() if isinstance(v, torch.Tensor)]
        if not tensors:
            raise ValueError(f"Checkpoint dict holds no tensors (keys {list(obj)[:8]}).")
        return int(sum(t.numel() for t in tensors))
    raise TypeError(f"Cannot count parameters of a {type(obj).__name__}.")


def _torch_file(path: str) -> int:
    """Count a torch checkpoint (``.ckpt`` / ``.pt`` / ``.pt.gz``) read in full."""
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as fh:
            obj = torch.load(fh, map_location="cpu", weights_only=False)
    else:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    return _numel_state(obj)


def _safetensors_header_numel(header: dict[str, Any]) -> int:
    """Total elements over the tensors of a safetensors header (``__metadata__`` is not a tensor)."""
    return int(sum(int(np.prod(v["shape"])) for k, v in header.items() if k != "__metadata__"))


def _safetensors_local(path: str) -> int:
    """Count a local safetensors file from its header."""
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(_SAFETENSORS_PREFIX_BYTES))
        return _safetensors_header_numel(json.loads(fh.read(n)))


def _safetensors_remote(repo: str, file: str) -> int:
    """Count a Hugging Face safetensors file from its header, fetched by two range requests (no weights).

    Uses huggingface_hub's own HTTP session (certifi trust store), not urllib: the Windows certificate store of the
    main environment fails to load in ``ssl`` (ASN1 NOT_ENOUGH_DATA, 2026-11-11).
    """
    from huggingface_hub import hf_hub_url  # noqa: PLC0415
    from huggingface_hub.utils import get_session  # noqa: PLC0415

    session, url = get_session(), hf_hub_url(repo, file)

    def read(start: int, stop: int) -> bytes:
        resp = session.get(url, headers={"Range": f"bytes={start}-{stop - 1}"}, follow_redirects=True)
        resp.raise_for_status()
        if len(resp.content) != stop - start:
            raise RuntimeError(f"{repo}/{file}: asked for {stop - start} header bytes, got {len(resp.content)}.")
        return resp.content

    (n,) = struct.unpack("<Q", read(0, _SAFETENSORS_PREFIX_BYTES))
    return _safetensors_header_numel(json.loads(read(_SAFETENSORS_PREFIX_BYTES, _SAFETENSORS_PREFIX_BYTES + n)))


def _hf_file(repo: str, file: str) -> tuple[int, str]:
    """Count a Hugging Face file: from the local cache when present, else (safetensors only) from its remote header."""
    from huggingface_hub import try_to_load_from_cache  # noqa: PLC0415

    local = try_to_load_from_cache(repo, file)
    if isinstance(local, str) and os.path.exists(local):
        count = _safetensors_local(local) if file.endswith(".safetensors") else _torch_file(local)
        return count, "local cache"
    if not file.endswith(".safetensors"):
        raise FileNotFoundError(f"{repo}/{file} is not cached and is not safetensors: its header cannot be read remotely.")
    return _safetensors_remote(repo, file), "remote safetensors header"


def _gp_hyperparameters(model: str, n_dims: int) -> int:
    """Hyperparameters of the gpytorch model behind a GP surrogate, built on a dummy context of dimension D."""
    from pfns4neurostim.models.registry import build_surrogate  # noqa: PLC0415

    surrogate = build_surrogate(model, device="cpu")
    rng = np.random.default_rng(0)
    x, y = rng.random((8, n_dims)), rng.standard_normal(8)                                       # [8, D], [8]
    surrogate.fit(x, y)
    gp: Any = surrogate
    while not isinstance(gp, torch.nn.Module):                     # adapter -> GPSurrogate -> gpytorch ExactGP
        gp = gp._model
    names = [n for n, _ in gp.named_parameters()]
    if not any("lengthscale" in n for n in names):
        raise RuntimeError(f"{model}: no lengthscale among the GP's parameters {names}.")
    return int(sum(p.numel() for _, p in gp.named_parameters()))


def _dataset_dims(dataset: str) -> int:
    """Input dimension D of a dataset, read off its first channel (every channel of a dataset shares D)."""
    from pfns4neurostim.data.channels import load_channel  # noqa: PLC0415
    from pfns4neurostim.data.splits import ALL_SUBJECTS  # noqa: PLC0415

    return int(load_channel(dataset, ALL_SUBJECTS[dataset][0], 0).n_dims)


def count_params(cfg: dict[str, Any]) -> pd.DataFrame:
    """One row per (model, dataset) with the parameter count and where it came from.

    Args:
        cfg: The ``benchmark`` block of the workshop config.

    Returns:
        Columns ``model``, ``dataset`` (``all`` for a PFN), ``n_params``, ``n_dims`` (GPs), ``kind`` (``pretrained`` / ``hyperparameters``),
        ``source``.
    """
    sources = cfg["param_counts"]["sources"]
    dims = {d: _dataset_dims(d) for d in cfg["datasets"]}
    rows: list[dict[str, Any]] = []
    for model in cfg["models"]:
        src = sources[model]
        kind = str(src["kind"])
        if kind == "gp":
            for dataset, d in dims.items():
                rows.append({"model": model, "dataset": dataset, "n_params": _gp_hyperparameters(model, d),
                             "n_dims": d, "kind": "hyperparameters", "source": f"gpytorch named_parameters, D = {d}"})
            continue
        if kind == "tabpfn_cache":
            from tabpfn.model_loading import get_cache_dir  # noqa: PLC0415

            path = os.path.join(str(get_cache_dir()), str(src["file"]))
            count, where = _torch_file(path), f"local {src['file']}"
        elif kind == "external_weights":
            path = EXTERNAL_SPECS[model].weights_path
            count, where = _torch_file(path), f"libs/{EXTERNAL_SPECS[model].weights}"
        elif kind == "hf":
            count, how = _hf_file(str(src["repo"]), str(src["file"]))
            where = f"{src['repo']}/{src['file']} ({how})"
        else:
            raise ValueError(f"Unknown parameter source kind {kind!r} for {model}.")
        rows.append({"model": model, "dataset": "all", "n_params": count, "n_dims": None, "kind": "pretrained",
                     "source": where})
    out = pd.DataFrame.from_records(rows)
    out["host"] = platform.node()
    return out


def main() -> None:
    """Parse the CLI, count, write the CSV."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="Workshop YAML (configs/workshop/*.yaml).")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)["benchmark"]
    table = count_params(cfg)
    path = str(cfg["param_counts"]["file"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table.to_csv(path, index=False)
    print(table.to_string(index=False))
    print(path)


if __name__ == "__main__":
    main()
