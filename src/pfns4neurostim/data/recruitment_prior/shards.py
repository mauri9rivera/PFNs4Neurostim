"""Write and read synthetic recruitment-curve task shards (plan Step 3).

Layout, one folder per generator config (``generator_id`` is a hash of the resolved config, so two configs never share
a folder)::

    <root>/<generator_id>/
        config.yaml                  # generator_config, generator_id, code_version (written once)
        <split>/                     # 'train' | 'validation' | 'test'
            shard_00000.npz ...      # tasks k*shard_size .. (k+1)*shard_size - 1, in index order
            manifest.csv             # one row per task
            _COMPLETE                # written last; a split without it is an interrupted write

Design choices (reproducibility is the priority, see ``generator_spec.md`` "Tests the generator must pass"):

* **Byte-identical output.** ``np.savez`` stamps each archive member with the wall-clock time, so two identical runs a
  second apart differ. The shards are therefore written with :mod:`zipfile` directly: fixed member timestamp, fixed
  creator system and permissions, members in a fixed order, uncompressed (a deflate stream depends on the zlib build,
  which would break byte identity across machines). The files are ordinary ``.npz`` archives, readable by ``np.load``.
* **Completion.** A split is written into ``<split>.partial`` and renamed to ``<split>`` only after the manifest and the
  ``_COMPLETE`` marker are on disk, so a folder named ``<split>`` is complete by construction, and a leftover
  ``.partial`` folder (or a split folder without ``_COMPLETE``) marks an interrupted run. The reader refuses both.
* **Padding.** Context length varies per task; ``x_context`` / ``y_context`` are padded with 0.0 to the shard's longest
  context (never NaN, so finiteness checks stay meaningful) and ``n_context`` restores the exact length.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import zipfile
from typing import Any, Iterator, Mapping, Optional

import numpy as np
import pandas as pd
import yaml

from pfns4neurostim.data.recruitment_prior.generator import (
    SPLITS,
    CurveTask,
    KnobValue,
    generator_id,
    sample_curve_task,
    task_rng,
)

__all__ = ["write_shards", "read_shards", "load_manifest", "MANIFEST_NAME", "COMPLETE_NAME", "CONFIG_NAME"]

CONFIG_NAME = "config.yaml"
MANIFEST_NAME = "manifest.csv"
COMPLETE_NAME = "_COMPLETE"
PARTIAL_SUFFIX = ".partial"
#: Scratch file of manifest rows, streamed per shard and removed before the split is marked complete.
_ROWS_NAME = "_manifest_rows.jsonl"
SHARD_PATTERN = "shard_{:05d}.npz"
#: Manifest columns that precede the knob columns; a knob may not use these names.
RESERVED_COLUMNS: tuple[str, ...] = ("task_index", "shard")
#: Fixed ZIP member timestamp (the earliest a ZIP can store) so that shard bytes do not depend on the clock.
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
_ZIP_CREATE_SYSTEM = 3  # Unix; the zipfile default differs between Windows (0) and POSIX (3)
_ZIP_FILE_MODE = 0o600
_NPY_VERSION = (1, 0)
_FLOAT = np.dtype("<f8")
_INT = np.dtype("<i8")
_INT_RE = re.compile(r"^[+-]?\d+$")
_GIT_TIMEOUT_S = 10.0


# ----------------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------------
def _plain(obj: Any) -> Any:
    """Convert a config to plain YAML/JSON types (dict, list, str, int, float, bool, None).

    Args:
        obj: Mapping, sequence, NumPy scalar/array or builtin scalar.

    Returns:
        The same structure built from builtins only; tuples and arrays become lists.

    Raises:
        TypeError: For a value that has no plain representation.
    """
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_plain(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    if obj is None or isinstance(obj, str):
        return obj
    raise TypeError(f"generator config contains a value of type {type(obj).__name__} that cannot be stored: {obj!r}")


def _code_version() -> Optional[str]:
    """Git short hash of HEAD for the checkout this module lives in, or None when git or the repo is unavailable."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=here, capture_output=True, text=True, timeout=_GIT_TIMEOUT_S, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    version = out.stdout.strip()
    return version if out.returncode == 0 and version else None


def _parse_cell(cell: str) -> KnobValue:
    """Restore a manifest cell: ``True``/``False`` to bool, an integer literal to int, a float literal to float, else str."""
    if cell == "True":
        return True
    if cell == "False":
        return False
    if _INT_RE.match(cell):
        return int(cell)
    try:
        return float(cell)
    except ValueError:
        return cell


def _format_cell(key: str, value: Any, task_index: int) -> str:
    """Render one knob value as a manifest cell; the cell must parse back to the same value and type.

    Args:
        key: Knob name (for the error message).
        value: bool, int, float or str (NumPy scalars are accepted).
        task_index: Task index (for the error message).

    Returns:
        The cell text. Floats use ``repr`` (shortest round-trip form), so the text is deterministic.

    Raises:
        ValueError: Non-finite float, empty string, or a string that would read back as another type.
        TypeError: A value that is not bool, int, float or str.
    """
    where = f"task {task_index}, knob {key!r}"
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError(f"non-finite knob value {value!r} ({where})")
        return repr(float(value))
    if isinstance(value, str):
        if value == "" or not isinstance(_parse_cell(value), str):
            raise ValueError(f"string knob {value!r} is empty or would read back as a number or flag ({where})")
        return value
    raise TypeError(f"unsupported knob type {type(value).__name__} ({where})")


def _check_task(task: CurveTask, expected_index: int, split: str) -> None:
    """Fail fast on a malformed or non-finite task, naming its index.

    Raises:
        ValueError: Index or split mismatch, shape inconsistency or any NaN/Inf.
    """
    i = expected_index
    if task.index != i or task.split != split:
        raise ValueError(f"task {i} of split {split!r} came back as index {task.index}, split {task.split!r}")
    x_ctx, y_ctx = np.asarray(task.x_context), np.asarray(task.y_context)
    if x_ctx.ndim != 1 or x_ctx.shape != y_ctx.shape:
        raise ValueError(f"task {i}: x_context {x_ctx.shape} and y_context {y_ctx.shape} must be equal-length 1-D arrays")
    for name in ("x_context", "y_context", "x_query", "y_query", "mean_grid"):
        arr = np.asarray(getattr(task, name))
        if arr.ndim != 1:
            raise ValueError(f"task {i}: {name} must be 1-D, got shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"task {i} of split {split!r}: non-finite value in {name}; knobs={dict(task.knobs)}")
    for name in ("threshold", "s50"):
        if not np.isfinite(getattr(task, name)):
            raise ValueError(f"task {i} of split {split!r}: non-finite {name}={getattr(task, name)!r}; knobs={dict(task.knobs)}")
    if np.asarray(task.x_query).shape != np.asarray(task.y_query).shape:
        raise ValueError(f"task {i}: x_query and y_query shapes differ")
    clash = set(task.knobs) & set(RESERVED_COLUMNS)
    if clash:
        raise ValueError(f"task {i}: knob name(s) {sorted(clash)} collide with the reserved manifest columns {RESERVED_COLUMNS}")


def _stack_shard(tasks: list[CurveTask], shard: int) -> dict[str, np.ndarray]:
    """Stack a block of tasks into the shard arrays, padding the contexts with 0.0.

    Args:
        tasks: Tasks of one shard in index order.
        shard: Shard index (for the error message).

    Returns:
        Arrays keyed as stored: ``x_context`` / ``y_context`` [t, max_n], ``n_context`` [t], ``x_query`` / ``y_query``
        [t, n_query], ``mean_grid`` [t, n_grid], ``threshold`` / ``s50`` [t], ``flat_context_flag`` [t],
        ``task_index`` [t].

    Raises:
        ValueError: Query or grid lengths differ within the shard.
    """
    t = len(tasks)
    n_ctx = np.array([len(task.x_context) for task in tasks], dtype=_INT)  # [t]
    max_n = int(n_ctx.max())
    x_ctx = np.zeros((t, max_n), dtype=_FLOAT)  # [t, max_n]
    y_ctx = np.zeros((t, max_n), dtype=_FLOAT)  # [t, max_n]
    for j, task in enumerate(tasks):
        x_ctx[j, : n_ctx[j]] = task.x_context
        y_ctx[j, : n_ctx[j]] = task.y_context
    for name in ("x_query", "mean_grid"):
        lengths = {len(getattr(task, name)) for task in tasks}
        if len(lengths) != 1:
            raise ValueError(f"shard {shard}: {name} lengths differ within the shard: {sorted(lengths)}")
    return {
        "x_context": x_ctx,
        "y_context": y_ctx,
        "n_context": n_ctx,
        "x_query": np.stack([np.asarray(task.x_query, dtype=_FLOAT) for task in tasks]),   # [t, n_query]
        "y_query": np.stack([np.asarray(task.y_query, dtype=_FLOAT) for task in tasks]),   # [t, n_query]
        "mean_grid": np.stack([np.asarray(task.mean_grid, dtype=_FLOAT) for task in tasks]),  # [t, n_grid]
        "threshold": np.array([task.threshold for task in tasks], dtype=_FLOAT),             # [t]
        "s50": np.array([task.s50 for task in tasks], dtype=_FLOAT),                         # [t]
        "flat_context_flag": np.array([task.flat_context_flag for task in tasks], dtype=np.bool_),  # [t]
        "task_index": np.array([task.index for task in tasks], dtype=_INT),                  # [t]
    }


def _write_npz(path: str, arrays: Mapping[str, np.ndarray]) -> None:
    """Write an uncompressed ``.npz`` whose bytes depend only on the arrays (see the module docstring)."""
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for name, arr in arrays.items():
            info = zipfile.ZipInfo(filename=f"{name}.npy", date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = _ZIP_CREATE_SYSTEM
            info.external_attr = _ZIP_FILE_MODE << 16
            with zf.open(info, mode="w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.ascontiguousarray(arr), version=_NPY_VERSION, allow_pickle=False)


def _write_text(path: str, text: str) -> None:
    """Write text with UTF-8 and ``\\n`` line endings on every OS."""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _write_manifest(path: str, rows_path: str, knob_columns: list[str]) -> None:
    """Write ``manifest.csv`` with ``\\n`` line endings from the streamed row file; absent knobs are empty cells.

    Rows are read back one at a time from ``rows_path`` (JSON lines written shard by shard), so memory stays flat in
    the number of tasks; only the column set has to be known before the header is written.
    """
    with open(path, "w", encoding="utf-8", newline="") as fh, open(rows_path, encoding="utf-8") as rows:
        writer = csv.DictWriter(fh, fieldnames=list(RESERVED_COLUMNS) + knob_columns, restval="", lineterminator="\n")
        writer.writeheader()
        for line in rows:
            writer.writerow(json.loads(line))


def _ensure_config(directory: str, cfg: Mapping[str, Any], gid: str) -> None:
    """Write ``config.yaml`` if absent, else check that it describes the same generator config.

    Raises:
        ValueError: An existing ``config.yaml`` names a different generator id or config.
    """
    path = os.path.join(directory, CONFIG_NAME)
    plain = _plain(cfg)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            existing = yaml.safe_load(fh)
        if existing.get("generator_id") != gid or existing.get("generator_config") != plain:
            raise ValueError(f"{path} describes a different generator config than the one being written (id {gid})")
        return
    record = {"generator_id": gid, "code_version": _code_version(), "generator_config": plain}
    _write_text(path, yaml.safe_dump(record, sort_keys=True, default_flow_style=False))


# ----------------------------------------------------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------------------------------------------------
def write_shards(
    cfg: Mapping[str, Any],
    root: str,
    split: str,
    n_tasks: int,
    shard_size: int,
    *,
    overwrite: bool = False,
) -> str:
    """Draw ``n_tasks`` tasks of ``split`` and write them as shards plus a manifest.

    Task ``i`` is ``sample_curve_task(cfg, task_rng(cfg, split, i), index=i, split=split)``, so a task depends only on
    the config, the split and its index, never on the shard size or on what else was written.

    Args:
        cfg: Resolved generator config.
        root: Directory that holds one folder per generator id (a caller argument; the CLI default is Step 6's job).
        split: A key of ``SPLITS``: ``'train'``, ``'validation'`` or ``'test'``. The seed of the split is the config key
            ``SPLITS[split]`` (``seed`` / ``validation_seed`` / ``test_seed``); a config without it is refused. The test
            split usually comes from its own generator config, so it lands under its own ``<generator_id>`` folder.
        n_tasks: Number of tasks in the split.
        shard_size: Tasks per shard; the last shard may hold fewer.
        overwrite: Replace an existing, complete or interrupted, ``<split>`` folder instead of refusing.

    Returns:
        Path of ``<root>/<generator_id>/``.

    Raises:
        ValueError: Unknown split, a config without the split's seed key, non-positive sizes, a non-finite task value
            (naming the task index and its knobs), or an existing ``config.yaml`` of a different config.
        FileExistsError: The split folder exists and ``overwrite`` is False.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLITS)}")
    if SPLITS[split] not in cfg:
        raise ValueError(f"the generator config has no {SPLITS[split]!r} key, which seeds the {split!r} split; add it "
                         f"to the generator YAML (a different value from the other splits' seeds)")
    if n_tasks < 1 or shard_size < 1:
        raise ValueError(f"n_tasks ({n_tasks}) and shard_size ({shard_size}) must be positive")
    gid = generator_id(cfg)
    directory = os.path.join(root, gid)
    final = os.path.join(directory, split)
    partial = final + PARTIAL_SUFFIX
    if os.path.exists(final) and not overwrite:
        raise FileExistsError(f"{final} already exists; pass overwrite=True to replace it")
    os.makedirs(directory, exist_ok=True)
    _ensure_config(directory, cfg, gid)
    if os.path.exists(partial):  # leftover of an interrupted run
        shutil.rmtree(partial)
    os.makedirs(partial)
    try:
        n_shards = -(-n_tasks // shard_size)
        rows_path = os.path.join(partial, _ROWS_NAME)
        knob_keys: set[str] = set()
        for k in range(n_shards):
            lo, hi = k * shard_size, min((k + 1) * shard_size, n_tasks)
            tasks = []
            for i in range(lo, hi):
                task = sample_curve_task(cfg, task_rng(cfg, split, i), index=i, split=split)
                _check_task(task, i, split)
                tasks.append(task)
            _write_npz(os.path.join(partial, SHARD_PATTERN.format(k)), _stack_shard(tasks, k))
            with open(rows_path, "a", encoding="utf-8", newline="\n") as rows:
                for task in tasks:
                    row = {"task_index": str(task.index), "shard": str(k)}
                    for key, value in task.knobs.items():
                        row[key] = _format_cell(key, value, task.index)
                    knob_keys.update(task.knobs)
                    rows.write(json.dumps(row) + "\n")
        _write_manifest(os.path.join(partial, MANIFEST_NAME), rows_path, sorted(knob_keys))
        os.remove(rows_path)
        marker = {"n_tasks": n_tasks, "n_shards": n_shards, "shard_size": shard_size, "split": split,
                  "generator_id": gid, "code_version": _code_version()}
        _write_text(os.path.join(partial, COMPLETE_NAME), json.dumps(marker, sort_keys=True, indent=2) + "\n")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    if os.path.exists(final):
        shutil.rmtree(final)
    os.replace(partial, final)
    return directory


def _check_complete(directory: str, split: str) -> dict[str, Any]:
    """Return the ``_COMPLETE`` marker of a split, refusing an interrupted or missing one.

    Raises:
        FileNotFoundError: The split folder is absent.
        ValueError: The split is incomplete (leftover ``.partial`` folder or missing marker or files).
    """
    folder = os.path.join(directory, split)
    if not os.path.isdir(folder):
        hint = " (an interrupted write left a .partial folder)" if os.path.isdir(folder + PARTIAL_SUFFIX) else ""
        raise FileNotFoundError(f"no split {split!r} under {directory}{hint}")
    marker_path = os.path.join(folder, COMPLETE_NAME)
    if not os.path.exists(marker_path):
        raise ValueError(f"split {split!r} under {directory} is incomplete: {COMPLETE_NAME} marker is missing")
    with open(marker_path, encoding="utf-8") as fh:
        marker = json.load(fh)
    missing = [SHARD_PATTERN.format(k) for k in range(marker["n_shards"])
               if not os.path.exists(os.path.join(folder, SHARD_PATTERN.format(k)))]
    if missing or not os.path.exists(os.path.join(folder, MANIFEST_NAME)):
        raise ValueError(f"split {split!r} under {directory} is incomplete: missing {missing or [MANIFEST_NAME]}")
    return marker


def load_manifest(directory: str, split: str) -> pd.DataFrame:
    """Load a split's manifest (one row per task; absent knobs are NaN).

    Args:
        directory: ``<root>/<generator_id>/`` as returned by :func:`write_shards`.
        split: Split name.

    Returns:
        DataFrame with ``task_index``, ``shard`` and one column per knob.

    Raises:
        FileNotFoundError, ValueError: The split is missing or incomplete.
    """
    _check_complete(directory, split)
    return pd.read_csv(os.path.join(directory, split, MANIFEST_NAME))


def read_shards(directory: str, split: str) -> Iterator[CurveTask]:
    """Yield a split's tasks in index order, unpadded, with knobs restored from the manifest.

    The split is validated when this function is called, not at the first ``next``.

    Args:
        directory: ``<root>/<generator_id>/`` as returned by :func:`write_shards`.
        split: Split name.

    Returns:
        Iterator of :class:`CurveTask`. Manifest cells are restored as bool / int / float / str; empty cells are dropped.

    Raises:
        FileNotFoundError, ValueError: The split is missing or incomplete, or a shard disagrees with its manifest.
    """
    marker = _check_complete(directory, split)
    return _iter_tasks(os.path.join(directory, split), split, marker)


def _iter_tasks(folder: str, split: str, marker: Mapping[str, Any]) -> Iterator[CurveTask]:
    """Generator behind :func:`read_shards`."""
    with open(os.path.join(folder, MANIFEST_NAME), encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != marker["n_tasks"]:
        raise ValueError(f"{folder}: manifest has {len(rows)} rows but the marker says {marker['n_tasks']} tasks")
    by_shard: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        by_shard.setdefault(int(row["shard"]), []).append(row)
    for k in range(marker["n_shards"]):
        shard_rows = by_shard.get(k, [])
        with np.load(os.path.join(folder, SHARD_PATTERN.format(k)), allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        if arrays["task_index"].tolist() != [int(r["task_index"]) for r in shard_rows]:
            raise ValueError(f"{folder}: shard {k} task indices disagree with the manifest")
        for j, row in enumerate(shard_rows):
            n = int(arrays["n_context"][j])
            knobs = {key: _parse_cell(cell) for key, cell in row.items()
                     if key not in RESERVED_COLUMNS and cell != ""}
            yield CurveTask(
                index=int(arrays["task_index"][j]),
                split=split,
                x_context=arrays["x_context"][j, :n].copy(),    # [n_context]
                y_context=arrays["y_context"][j, :n].copy(),    # [n_context]
                x_query=arrays["x_query"][j].copy(),            # [n_query]
                y_query=arrays["y_query"][j].copy(),            # [n_query]
                mean_grid=arrays["mean_grid"][j].copy(),        # [n_grid]
                threshold=float(arrays["threshold"][j]),
                s50=float(arrays["s50"][j]),
                flat_context_flag=bool(arrays["flat_context_flag"][j]),
                knobs=knobs,
            )
