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
RC_DESIGNS = ("max_variance_rcft", "max_entropy_rcft", "eig_rcft")


def _strip_rc(raw: dict[str, Any]) -> dict[str, Any]:
    """The overlay's resolved config with its RC additions and output root removed."""
    out = copy.deepcopy(raw)
    out.pop("output_root")
    out["model_params"].pop(RC)
    out["reconstructors"] = [r for r in out["reconstructors"] if r != RC]
    out["designs"] = [d for d in out["designs"] if d["name"] not in RC_DESIGNS]
    fit = out["figures"]["fit_summary"]
    fit["paired_against"] = [r for r in fit["paired_against"] if r != RC]
    return out


def test_run_path_skips_a_null_condition() -> None:
    assert br.run_path("out", "ninds_tms", "apb", "baseline") == os.path.join("out", "ninds_tms", "apb", "baseline")
    assert br.run_path("out", "inhouse_7x7x7x10", None, "e4") == os.path.join("out", "inhouse_7x7x7x10", "e4")


@pytest.mark.parametrize("ds", SPLIT)
def test_plain_runs_never_show_the_finetuned_model_and_the_overlay_only_adds_it(ds: str) -> None:
    plain = br.load_bed_reconstruction_config(str(REPO / "configs" / "experiment" / f"bed_reconstruction_{ds}.yaml"))
    tuned = br.load_bed_reconstruction_config(
        str(REPO / "configs" / "experiment" / "finetuning" / f"bed_reconstruction_{ds}.yaml"))
    assert RC not in str(plain.raw)
    assert plain.raw["output_root"] == "output/bed/bed-reconstruction"
    assert tuned.raw["output_root"] == "output/bed/finetuning/bed-reconstruction"
    assert RC in tuned.raw["reconstructors"]
    assert [x["name"] for x in tuned.raw["designs"][-len(RC_DESIGNS):]] == list(RC_DESIGNS)   # appended, in order
    assert all(x["models"] == [RC] for x in tuned.raw["designs"][-len(RC_DESIGNS):])
    expected = copy.deepcopy(plain.raw)
    expected.pop("output_root")
    assert _strip_rc(tuned.raw) == expected                               # every other key is the plain run's
    assert plain.run_dir.replace(os.sep, "/").endswith(f"{plain.dataset}/{plain.raw['condition']}/baseline")


def test_condition_must_be_one_folder_name(tmp_path: Path) -> None:
    src = REPO / "configs" / "experiment" / "bed_reconstruction_ninds_apb.yaml"
    with pytest.raises(ValueError, match="condition"):
        br.load_bed_reconstruction_config(str(src), ["condition=a/b"])


WARP_ROWS = ("tabpfn_v2_5_rcft_warp025", "tabpfn_v2_5_rcft_warp050")


@pytest.mark.parametrize("ds", SPLIT)
def test_warp_replay_overlay_adds_only_the_step10_rows_on_the_random_design(ds: str) -> None:
    tuned = br.load_bed_reconstruction_config(
        str(REPO / "configs" / "experiment" / "finetuning" / f"bed_reconstruction_{ds}.yaml"))
    warp = br.load_bed_reconstruction_config(
        str(REPO / "configs" / "experiment" / "finetuning" / f"bed_reconstruction_{ds}_warp.yaml"))
    assert warp.raw["output_root"] == "output/bed/finetuning/bed-reconstruction"
    assert warp.run_dir.replace(os.sep, "/").endswith("/warp-replay")          # never the finetuning run's folder
    assert warp.raw["cross"] is False
    assert not any(set(d["models"] or ()) & set(WARP_ROWS) for d in warp.raw["designs"])   # no warp row drives a design
    expected = [r for r in tuned.raw["reconstructors"] if not r.startswith("hbmep_bayes")] + list(WARP_ROWS)
    assert warp.raw["reconstructors"] == expected
    for row, gen in zip(WARP_ROWS, ("62d5a3ce5b07/warp025", "a47c349514c4/warp050")):
        assert warp.raw["model_params"][row]["checkpoint"] == f"output/bed/finetuning/recruitment-prior/{gen}/best.ckpt"
    assert warp.raw["designs"] == tuned.raw["designs"]                          # same sequences: RC cells are cache hits
