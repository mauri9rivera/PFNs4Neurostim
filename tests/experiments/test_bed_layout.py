"""The hierarchical BED output layout and the plain / finetuning config split (user, 2026-12-09)."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import pytest

from pfns4neurostim.experiments import bed_reconstruction as br

REPO = Path(__file__).resolve().parents[2]
SPLIT = ["ninds_apb", "ninds_adm", "hbmep_monopolar", "hbmep_bipolar"]
RC = "tabpfn_v2_5_rcft"
#: Designs the finetuning overlays append, all driven by the RC row (user, 2026-12-10: no IMSE or EPIG for the RC row).
RC_DESIGNS = ("max_variance_rcft", "max_entropy_rcft", "eig_mixture_rcft")


def test_run_path_skips_a_null_condition() -> None:
    assert br.run_path("out", "ninds_tms", "apb", "baseline") == os.path.join("out", "ninds_tms", "apb", "baseline")
    assert br.run_path("out", "inhouse_7x7x7x10", None, "e4") == os.path.join("out", "inhouse_7x7x7x10", "e4")


@pytest.mark.parametrize("ds", SPLIT)
def test_the_two_trees_share_every_setting_and_no_model(ds: str) -> None:
    plain = br.load_bed_reconstruction_config(str(REPO / "configs" / "experiment" / f"bed_reconstruction_{ds}.yaml"))
    tuned = br.load_bed_reconstruction_config(
        str(REPO / "configs" / "experiment" / "finetuning" / f"bed_reconstruction_{ds}.yaml"))
    assert RC not in str(plain.raw)
    assert plain.raw["output_root"] == "output/bed/bed-reconstruction"
    assert tuned.raw["output_root"] == "output/bed/finetuning/bed-reconstruction"
    assert tuned.raw["reconstructors"] == [RC] and set(tuned.raw["model_params"]) == {RC}
    assert [x["name"] for x in tuned.raw["designs"]] == ["random", *RC_DESIGNS]
    assert all(x["models"] == [RC] for x in tuned.raw["designs"][1:])
    assert tuned.raw["designs"][0] in plain.raw["designs"]                # the same shared random design
    model_keys = {"output_root", "reconstructors", "designs", "model_params", "figures", "tag"}   # tag: which finetuned version
    assert {k: v for k, v in tuned.raw.items() if k not in model_keys} == {
        k: v for k, v in plain.raw.items() if k not in model_keys}         # tasks, budget, seeds, scaling: identical
    assert not plain.raw["cross"]
    assert plain.run_dir.replace(os.sep, "/").endswith(f"{plain.dataset}/{plain.raw['condition']}/baseline")


def test_condition_must_be_one_folder_name(tmp_path: Path) -> None:
    src = REPO / "configs" / "experiment" / "bed_reconstruction_ninds_apb.yaml"
    with pytest.raises(ValueError, match="condition"):
        br.load_bed_reconstruction_config(str(src), ["condition=a/b"])
