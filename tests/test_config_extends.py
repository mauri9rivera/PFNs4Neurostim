"""Tests for ``config.load_extended_yaml``: thin config overlays (``extends`` / ``append``)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from pfns4neurostim.config import load_extended_yaml


def _write(path: Path, data: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return str(path)


def test_plain_file_is_returned_as_read(tmp_path: Path) -> None:
    data = {"a": 1, "b": {"c": [1, 2]}}
    assert load_extended_yaml(_write(tmp_path / "x.yaml", data)) == data


def test_overlay_deep_merges_and_appends_relative_to_its_folder(tmp_path: Path) -> None:
    _write(tmp_path / "base.yaml", {"root": "out/plain", "models": {"m1": {"device": "cuda"}}, "recons": ["m1"],
                                    "figures": {"fit": {"against": ["gp"]}, "formats": ["svg"]}})
    overlay = _write(tmp_path / "sub" / "over.yaml", {
        "extends": "../base.yaml", "root": "out/finetuning", "models": {"m2": {"device": "cuda", "ckpt": "c.pt"}},
        "append": {"recons": ["m2"], "figures.fit.against": ["m2"]}})
    got = load_extended_yaml(overlay)
    assert got == {"root": "out/finetuning", "models": {"m1": {"device": "cuda"}, "m2": {"device": "cuda", "ckpt": "c.pt"}},
                   "recons": ["m1", "m2"], "figures": {"fit": {"against": ["gp", "m2"]}, "formats": ["svg"]}}
    assert "extends" not in got and "append" not in got


def test_overlay_chain_resolves_in_order(tmp_path: Path) -> None:
    _write(tmp_path / "a.yaml", {"x": [1], "y": 1})
    _write(tmp_path / "b.yaml", {"extends": "a.yaml", "append": {"x": [2]}, "y": 2})
    c = _write(tmp_path / "c.yaml", {"extends": "b.yaml", "append": {"x": [3]}})
    assert load_extended_yaml(c) == {"x": [1, 2, 3], "y": 2}


@pytest.mark.parametrize("overlay,match", [
    ({"append": {"x": [1]}}, "needs 'extends'"),
    ({"extends": "base.yaml", "append": {"missing": [1]}}, "must name a list"),
    ({"extends": "base.yaml", "append": {"y": [1]}}, "must name a list"),
    ({"extends": "base.yaml", "append": {"x": 1}}, "must name a list"),
])
def test_bad_overlays_raise(tmp_path: Path, overlay: dict[str, Any], match: str) -> None:
    _write(tmp_path / "base.yaml", {"x": [0], "y": 1})
    with pytest.raises(ValueError, match=match):
        load_extended_yaml(_write(tmp_path / "over.yaml", overlay))


def test_extends_cycle_raises(tmp_path: Path) -> None:
    _write(tmp_path / "a.yaml", {"extends": "b.yaml"})
    b = _write(tmp_path / "b.yaml", {"extends": "a.yaml"})
    with pytest.raises(ValueError, match="cycle"):
        load_extended_yaml(b)
