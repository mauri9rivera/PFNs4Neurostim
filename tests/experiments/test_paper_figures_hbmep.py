"""``hbmep_style_comparison`` and ``reconstructions_across_models`` paper kinds: their real configs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402

from pfns4neurostim.experiments import paper_figures as pf  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def test_the_hbmep_style_config_loads_with_the_declared_keys() -> None:
    cfg: dict[str, Any] = pf.load_paper_config(
        str(REPO / "configs" / "paper" / "hbmep_style_comparison_on_the_hbmep_rat_data.yaml"))
    assert cfg["formats"] == ["svg"] and cfg["illustration"]["style"] == "hbmep"
    assert cfg["elpd"]["snapshots"] == [10, 20] and cfg["illustration"]["snapshots"] == [8, 20]


def test_reconstructions_across_models_config_loads_and_rejects_unknown_overrides(tmp_path: Any) -> None:
    cfg = pf.load_paper_config(str(REPO / "configs" / "paper" / "reconstructions_across_models.yaml"))
    assert cfg["kind"] == "reconstructions_across_models"
    assert cfg["illustration"]["style"] == "models"
    assert cfg["illustration"]["reconstructors"] == ["gp_mll", "tabpfn_v2_5_rcft", "tabpfn_v2_5",
                                                     "hbmep_rectified_logistic"]
    bad = {**cfg, "datasets": [{"run": str(tmp_path), "title": "x", "illustration": {"not_a_key": 1}}]}
    with pytest.raises(ValueError, match="not_a_key"):
        pf.render_reconstructions_across_models(bad, str(tmp_path))
