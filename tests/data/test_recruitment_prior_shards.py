"""Shards writer/reader for the recruitment-curve prior (plan Step 3).

Two groups of tests. The ``fake`` group monkeypatches ``sample_curve_task`` in the shards namespace with hand-built tasks,
so the file format, determinism, completion and fail-fast behaviour are pinned independently of the generator. The
``real`` group uses the declared generator config end to end.
"""
from __future__ import annotations

import filecmp
import hashlib
import json
import os
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
import yaml

from pfns4neurostim.data.recruitment_prior import shards
from pfns4neurostim.data.recruitment_prior.generator import CurveTask, generator_id, sample_curve_task, task_rng
from pfns4neurostim.data.recruitment_prior.shards import load_manifest, read_shards, write_shards

_CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "generator", "recruitment_prior_mvp.yaml")
N_QUERY = 6
N_GRID = 5
SHARD_SIZE = 3
N_TASKS = 7  # 3 shards: 3 + 3 + 1


# ----------------------------------------------------------------------------------------------------------------------
# fake generator
# ----------------------------------------------------------------------------------------------------------------------
def _fake_task(cfg: Mapping[str, Any], rng: np.random.Generator, index: int = 0, split: str = "train") -> CurveTask:
    """Hand-built task: variable context length, an optional knob on odd indices, one knob of each type."""
    n = int(rng.integers(2, 9))
    knobs: dict[str, Any] = {"family": "late" if index % 2 else "early", "n_context": n, "snr": float(rng.uniform(-3, 20)),
                             "flag": bool(index % 3 == 0), "scale": cfg["scale"]}
    if index % 2:
        knobs["only_odd"] = float(index)
    return CurveTask(
        index=index, split=split,
        x_context=rng.uniform(size=n), y_context=rng.uniform(1.0, 2.0, size=n),
        x_query=rng.uniform(size=N_QUERY), y_query=rng.uniform(1.0, 2.0, size=N_QUERY),
        mean_grid=rng.uniform(1.0, 2.0, size=N_GRID),
        threshold=float(rng.uniform()), s50=float(rng.uniform()),
        flat_context_flag=bool(index % 4 == 0), knobs=knobs,
    )


def _fake_id(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(dict(cfg), sort_keys=True).encode()).hexdigest()[:12]


def _fake_rng(cfg: Mapping[str, Any], split: str, index: int) -> np.random.Generator:
    return np.random.default_rng([int(cfg["seed"]), 0 if split == "train" else 1, index])


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Patch the generator functions in the shards namespace and return a small config."""
    monkeypatch.setattr(shards, "sample_curve_task", _fake_task)
    monkeypatch.setattr(shards, "generator_id", _fake_id)
    monkeypatch.setattr(shards, "task_rng", _fake_rng)
    monkeypatch.setattr(shards, "_code_version", lambda: "abc1234")
    return {"seed": 7, "validation_seed": 8, "scale": 2, "nested": {"a": (1, 2)}}


def _files(directory: str) -> list[str]:
    out = []
    for dirpath, _, names in os.walk(directory):
        out += [os.path.relpath(os.path.join(dirpath, n), directory).replace(os.sep, "/") for n in names]
    return sorted(out)


def _assert_task_equal(a: CurveTask, b: CurveTask) -> None:
    assert (a.index, a.split) == (b.index, b.split)
    for name in ("x_context", "y_context", "x_query", "y_query", "mean_grid"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    assert a.threshold == b.threshold and a.s50 == b.s50
    assert a.flat_context_flag == b.flat_context_flag
    assert a.knobs == b.knobs
    for key, value in a.knobs.items():
        assert type(b.knobs[key]) is type(value), key


# ----------------------------------------------------------------------------------------------------------------------
# fake-generator tests
# ----------------------------------------------------------------------------------------------------------------------
def test_round_trip_fake(fake: dict[str, Any], tmp_path: Any) -> None:
    directory = write_shards(fake, str(tmp_path), "train", N_TASKS, SHARD_SIZE)
    assert os.path.basename(directory) == _fake_id(fake)
    got = list(read_shards(directory, "train"))
    assert [t.index for t in got] == list(range(N_TASKS))
    for i, task in enumerate(got):
        _assert_task_equal(task, _fake_task(fake, _fake_rng(fake, "train", i), index=i, split="train"))


def test_layout_and_config_yaml(fake: dict[str, Any], tmp_path: Any) -> None:
    directory = write_shards(fake, str(tmp_path), "train", N_TASKS, SHARD_SIZE)
    assert _files(directory) == sorted([
        "config.yaml", "train/_COMPLETE", "train/manifest.csv",
        "train/shard_00000.npz", "train/shard_00001.npz", "train/shard_00002.npz"])
    with open(os.path.join(directory, "config.yaml"), encoding="utf-8") as fh:
        record = yaml.safe_load(fh)
    assert record["generator_id"] == _fake_id(fake)
    assert record["code_version"] == "abc1234"
    assert record["generator_config"] == {"seed": 7, "validation_seed": 8, "scale": 2, "nested": {"a": [1, 2]}}
    with np.load(os.path.join(directory, "train", "shard_00002.npz"), allow_pickle=False) as data:
        assert data["task_index"].tolist() == [6]
        assert data["x_context"].shape[0] == 1


def test_code_version_absent_is_none(fake: dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shards, "_code_version", lambda: None)
    directory = write_shards(fake, str(tmp_path), "train", 2, 2)
    with open(os.path.join(directory, "config.yaml"), encoding="utf-8") as fh:
        assert yaml.safe_load(fh)["code_version"] is None


def test_git_failure_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> None:
        raise FileNotFoundError("git")
    monkeypatch.setattr(shards.subprocess, "run", boom)
    assert shards._code_version() is None


def test_byte_identical_across_roots(fake: dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    a = write_shards(fake, str(tmp_path / "a"), "train", N_TASKS, SHARD_SIZE)
    write_shards(fake, str(tmp_path / "a"), "validation", N_TASKS, SHARD_SIZE)
    time.sleep(2.1)  # np.savez would stamp a different ZIP time now
    b = write_shards(fake, str(tmp_path / "b"), "train", N_TASKS, SHARD_SIZE)
    write_shards(fake, str(tmp_path / "b"), "validation", N_TASKS, SHARD_SIZE)
    files = _files(a)
    assert files == _files(b) and len(files) == 1 + 2 * 5
    for rel in files:
        assert filecmp.cmp(os.path.join(a, rel), os.path.join(b, rel), shallow=False), rel


def test_shard_content_independent_of_other_splits(fake: dict[str, Any], tmp_path: Any) -> None:
    only = write_shards(fake, str(tmp_path / "a"), "train", N_TASKS, SHARD_SIZE)
    write_shards(fake, str(tmp_path / "b"), "validation", N_TASKS, SHARD_SIZE)
    both = write_shards(fake, str(tmp_path / "b"), "train", N_TASKS, SHARD_SIZE)
    for rel in _files(os.path.join(only, "train")):
        assert filecmp.cmp(os.path.join(only, "train", rel), os.path.join(both, "train", rel), shallow=False)


def test_different_cfg_value_different_folder(fake: dict[str, Any], tmp_path: Any) -> None:
    a = write_shards(fake, str(tmp_path), "train", 2, 2)
    b = write_shards(dict(fake, scale=3), str(tmp_path), "train", 2, 2)
    assert a != b and os.path.isdir(a) and os.path.isdir(b)


def test_overwrite_refusal_and_replacement(fake: dict[str, Any], tmp_path: Any) -> None:
    directory = write_shards(fake, str(tmp_path), "train", N_TASKS, SHARD_SIZE)
    with pytest.raises(FileExistsError):
        write_shards(fake, str(tmp_path), "train", N_TASKS, SHARD_SIZE)
    assert len(list(read_shards(directory, "train"))) == N_TASKS  # untouched by the refusal
    write_shards(fake, str(tmp_path), "train", 2, 2, overwrite=True)
    assert [t.index for t in read_shards(directory, "train")] == [0, 1]
    assert not [f for f in _files(directory) if "shard_00001" in f or "shard_00002" in f]
    # Splits are independent: a validation write next to an existing train split is not an overwrite.
    write_shards(fake, str(tmp_path), "validation", 2, 2)


def test_changed_existing_config_is_refused(fake: dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = write_shards(fake, str(tmp_path), "train", 2, 2)
    path = os.path.join(directory, "config.yaml")
    with open(path, encoding="utf-8") as fh:
        record = yaml.safe_load(fh)
    record["generator_config"]["scale"] = 99
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(record, fh)
    with pytest.raises(ValueError, match="different generator config"):
        write_shards(fake, str(tmp_path), "validation", 2, 2)


def test_incomplete_split_refused_by_reader(fake: dict[str, Any], tmp_path: Any) -> None:
    directory = write_shards(fake, str(tmp_path), "train", N_TASKS, SHARD_SIZE)
    folder = os.path.join(directory, "train")
    os.remove(os.path.join(folder, "_COMPLETE"))
    with pytest.raises(ValueError, match="incomplete"):
        read_shards(directory, "train")  # refused at the call, not at the first next()
    with pytest.raises(ValueError, match="incomplete"):
        load_manifest(directory, "train")

    directory = write_shards(fake, str(tmp_path), "train", N_TASKS, SHARD_SIZE, overwrite=True)
    os.remove(os.path.join(directory, "train", "shard_00001.npz"))
    with pytest.raises(ValueError, match="shard_00001"):
        read_shards(directory, "train")

    os.rename(os.path.join(directory, "train"), os.path.join(directory, "train.partial"))
    with pytest.raises(FileNotFoundError, match="interrupted"):
        read_shards(directory, "train")
    with pytest.raises(FileNotFoundError):
        read_shards(directory, "validation")


def test_padding(fake: dict[str, Any], tmp_path: Any) -> None:
    directory = write_shards(fake, str(tmp_path), "train", N_TASKS, N_TASKS)  # one shard
    with np.load(os.path.join(directory, "train", "shard_00000.npz"), allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    n = arrays["n_context"]
    assert n.dtype == np.int64 and len(set(n.tolist())) > 1  # lengths really vary
    assert arrays["x_context"].shape == (N_TASKS, n.max()) == arrays["y_context"].shape
    for j in range(N_TASKS):
        assert (arrays["x_context"][j, n[j]:] == 0.0).all() and (arrays["y_context"][j, n[j]:] == 0.0).all()
        assert (arrays["y_context"][j, : n[j]] > 0).all()
    assert arrays["x_query"].shape == (N_TASKS, N_QUERY) == arrays["y_query"].shape
    assert arrays["mean_grid"].shape == (N_TASKS, N_GRID)
    assert arrays["threshold"].shape == arrays["s50"].shape == arrays["task_index"].shape == (N_TASKS,)
    assert arrays["flat_context_flag"].dtype == np.bool_ and arrays["task_index"].dtype == np.int64
    for arr in arrays.values():
        assert not np.issubdtype(arr.dtype, np.floating) or np.isfinite(arr).all()
    for task in read_shards(directory, "train"):
        assert len(task.x_context) == len(task.y_context) == task.knobs["n_context"]


def test_manifest(fake: dict[str, Any], tmp_path: Any) -> None:
    directory = write_shards(fake, str(tmp_path), "train", N_TASKS, SHARD_SIZE)
    write_shards(fake, str(tmp_path), "validation", 4, 2)
    df = load_manifest(directory, "train")
    assert len(df) == N_TASKS and df["task_index"].tolist() == list(range(N_TASKS))
    assert df["shard"].tolist() == [0, 0, 0, 1, 1, 1, 2]
    assert list(df.columns) == ["task_index", "shard"] + sorted(["family", "n_context", "snr", "flag", "scale", "only_odd"])
    assert df["only_odd"].isna().tolist() == [i % 2 == 0 for i in range(N_TASKS)]
    with open(os.path.join(directory, "train", "manifest.csv"), "rb") as fh:
        raw = fh.read()
    assert b"\r" not in raw and raw.endswith(b"\n")
    row0 = raw.decode().split("\n")[1].split(",")
    assert row0[df.columns.get_loc("only_odd")] == ""  # empty cell for an absent knob
    assert len(load_manifest(directory, "validation")) == 4
    assert [t.split for t in read_shards(directory, "validation")] == ["validation"] * 4
    # train and validation draw different tasks
    tr = [t.y_query for t in read_shards(directory, "train")][:4]
    va = [t.y_query for t in read_shards(directory, "validation")]
    assert not any(np.array_equal(a, b) for a, b in zip(tr, va))


def test_absent_knobs_dropped_on_read(fake: dict[str, Any], tmp_path: Any) -> None:
    directory = write_shards(fake, str(tmp_path), "train", N_TASKS, SHARD_SIZE)
    by_index = {t.index: t for t in read_shards(directory, "train")}
    assert "only_odd" not in by_index[0].knobs and by_index[1].knobs["only_odd"] == 1.0
    assert isinstance(by_index[1].knobs["flag"], bool) and isinstance(by_index[1].knobs["n_context"], int)


def test_nan_fails_fast_and_nothing_complete(fake: dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def poisoned(cfg: Mapping[str, Any], rng: np.random.Generator, index: int = 0, split: str = "train") -> CurveTask:
        task = _fake_task(cfg, rng, index=index, split=split)
        if index == 4:
            task.y_query[2] = np.nan
        return task
    monkeypatch.setattr(shards, "sample_curve_task", poisoned)
    with pytest.raises(ValueError, match=r"task 4.*y_query"):
        write_shards(fake, str(tmp_path), "train", N_TASKS, SHARD_SIZE)
    directory = os.path.join(str(tmp_path), _fake_id(fake))
    assert not os.path.exists(os.path.join(directory, "train"))
    assert not os.path.exists(os.path.join(directory, "train.partial"))
    with pytest.raises(FileNotFoundError):
        read_shards(directory, "train")


@pytest.mark.parametrize("field,value", [("threshold", np.inf), ("s50", np.nan), ("x_context", np.inf)])
def test_nonfinite_fields_rejected(fake: dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch, field: str, value: float) -> None:
    def poisoned(cfg: Mapping[str, Any], rng: np.random.Generator, index: int = 0, split: str = "train") -> CurveTask:
        task = _fake_task(cfg, rng, index=index, split=split)
        if field == "x_context":
            task.x_context[0] = value
            return task
        return CurveTask(**{**task.__dict__, field: value})
    monkeypatch.setattr(shards, "sample_curve_task", poisoned)
    with pytest.raises(ValueError, match=field):
        write_shards(fake, str(tmp_path), "train", 2, 2)


def test_bad_knobs_and_arguments(fake: dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="unknown split"):
        write_shards(fake, str(tmp_path), "test", 2, 2)
    with pytest.raises(ValueError, match="positive"):
        write_shards(fake, str(tmp_path), "train", 0, 2)
    for bad in ({"x": float("nan")}, {"x": "12"}, {"x": ""}, {"shard": 1}):
        def task_with(cfg: Mapping[str, Any], rng: np.random.Generator, index: int = 0, split: str = "train",
                      bad: dict = bad) -> CurveTask:
            task = _fake_task(cfg, rng, index=index, split=split)
            task.knobs.update(bad)
            return task
        monkeypatch.setattr(shards, "sample_curve_task", task_with)
        with pytest.raises(ValueError):
            write_shards(fake, str(tmp_path), "train", 2, 2, overwrite=True)


def test_numpy_scalar_knobs_round_trip(fake: dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def task_with(cfg: Mapping[str, Any], rng: np.random.Generator, index: int = 0, split: str = "train") -> CurveTask:
        task = _fake_task(cfg, rng, index=index, split=split)
        task.knobs.update({"a": np.float64(0.1), "b": np.int64(3), "c": np.bool_(True)})
        return task
    monkeypatch.setattr(shards, "sample_curve_task", task_with)
    directory = write_shards(fake, str(tmp_path), "train", 2, 2)
    knobs = next(read_shards(directory, "train")).knobs
    assert knobs["a"] == 0.1 and type(knobs["a"]) is float
    assert knobs["b"] == 3 and type(knobs["b"]) is int
    assert knobs["c"] is True


# ----------------------------------------------------------------------------------------------------------------------
# real generator
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_cfg() -> dict[str, Any]:
    with open(_CFG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_round_trip_real_generator(real_cfg: dict[str, Any], tmp_path: Any) -> None:
    n_tasks, shard_size = 12, 5
    directory = write_shards(real_cfg, str(tmp_path), "train", n_tasks, shard_size)
    assert os.path.basename(directory) == generator_id(real_cfg)
    got = list(read_shards(directory, "train"))
    assert len(got) == n_tasks
    for i, task in enumerate(got):
        _assert_task_equal(task, sample_curve_task(real_cfg, task_rng(real_cfg, "train", i), index=i, split="train"))
    df = load_manifest(directory, "train")
    assert len(df) == n_tasks and "n_context" in df.columns and "family" in df.columns


def test_reproducible_real_generator(real_cfg: dict[str, Any], tmp_path: Any) -> None:
    a = write_shards(real_cfg, str(tmp_path / "a"), "validation", 8, 3)
    b = write_shards(real_cfg, str(tmp_path / "b"), "validation", 8, 3)
    files = _files(a)
    assert files == _files(b) and "config.yaml" in files
    for rel in files:
        assert filecmp.cmp(os.path.join(a, rel), os.path.join(b, rel), shallow=False), rel


def test_real_generator_cfg_value_changes_id(real_cfg: dict[str, Any], tmp_path: Any) -> None:
    other = dict(real_cfg, seed=real_cfg["seed"] + 1)
    a = write_shards(real_cfg, str(tmp_path), "train", 2, 2)
    b = write_shards(other, str(tmp_path), "train", 2, 2)
    assert a != b
    with open(os.path.join(b, "config.yaml"), encoding="utf-8") as fh:
        assert yaml.safe_load(fh)["generator_config"]["seed"] == real_cfg["seed"] + 1


def test_real_generator_shards_finite_and_padded(real_cfg: dict[str, Any], tmp_path: Any) -> None:
    directory = write_shards(real_cfg, str(tmp_path), "train", 10, 10)
    with np.load(os.path.join(directory, "train", "shard_00000.npz"), allow_pickle=False) as data:
        for name in data.files:
            arr = data[name]
            if np.issubdtype(arr.dtype, np.floating):
                assert np.isfinite(arr).all(), name
        n = data["n_context"]
        for j in range(len(n)):
            assert (data["x_context"][j, n[j]:] == 0.0).all()
    df = load_manifest(directory, "train")
    assert isinstance(df, pd.DataFrame) and df["task_index"].is_monotonic_increasing
