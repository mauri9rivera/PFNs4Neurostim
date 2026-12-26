"""``finetuned_replay`` and ``hbmep_style_comparison`` paper kinds: rendering on toy BED tables, present and absent RC rows."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402

from pfns4neurostim.experiments import paper_figures as pf  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RC, BASE, GP = "tabpfn_v2_5_rcft", "tabpfn_v2_5", "gp_mll"
#: (reconstructor, design, design_label, offset of the R^2 curve): RC is better than the base by 0.05.
SYSTEMS = [(BASE, "random", "random", 0.0), (RC, "random", "random", 0.05), (GP, "random", "random", -0.1),
           (BASE, "max_variance", "max_variance:tabpfn_v2_5", 0.02), (RC, "max_variance_rcft", "max_variance_rcft:rcft", 0.07),
           (GP, "max_variance_gp", "max_variance_gp:gp_mll", -0.05),
           (BASE, "eig_mixture", "eig_mixture:tabpfn_v2_5", 0.03), (RC, "eig_mixture_rcft", "eig_mixture_rcft:rcft", 0.08), (GP, "eig_gp", "eig_gp:gp_mll", -0.04),
           (BASE, "max_entropy", "max_entropy:tabpfn_v2_5", 0.01), (RC, "max_entropy_rcft", "max_entropy_rcft:rcft", 0.06)]


def _run(root: Path, name: str, *, with_rc: bool, seed: int) -> str:
    """A toy BED run: 6 tasks x 2 reps x scored steps 5..12, plus an elpd.csv at four fractions."""
    rng = np.random.default_rng(seed)
    rows, elpd = [], []
    for model, design, label, offset in SYSTEMS:
        if not with_rc and model == RC:
            continue
        for t in range(6):
            for rep in range(2):
                base = rng.normal(0.0, 0.03)
                for n in range(5, 13):
                    r2 = 0.5 + 0.04 * (n - 5) + offset + base + rng.normal(0.0, 0.01)
                    rows.append({"task_id": f"t{t}", "rep": rep, "design": design, "design_label": label,
                                 "reconstructor": model, "n_queries": n, "r2_all": r2, "rmse_norm_all": 1.0 - r2})
                for frac, tt in zip((0.25, 0.5, 0.75, 1.0), (5, 8, 10, 12)):
                    elpd.append({"group": "same" if design == "random" else "own", "frac": frac, "t": tt,
                                 "task_id": f"t{t}", "rep": rep, "design_label": label, "reconstructor": model,
                                 "lpd_mean": 0.3 * offset * 10 + base + 0.1 * frac + rng.normal(0.0, 0.02)})
    run = root / name
    (run / "tables").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(run / "tables" / "steps.csv", index=False)
    pd.DataFrame(elpd).to_csv(run / "tables" / "elpd.csv", index=False)
    return str(run)


def _config(tmp_path: Path, *, with_rc: bool) -> str:
    with open(REPO / "configs" / "paper" / "finetuned_tabpfn_real_replay.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["datasets"] = [{"run": _run(tmp_path, f"d{i}", with_rc=with_rc, seed=i), "title": f"D{i}",
                        "tau_config": str(REPO / "configs" / "experiment" / "bed_reconstruction_ninds_apb.yaml")}
                       for i in range(2)]
    cfg["out_dir"] = str(tmp_path / "out")
    cfg["random_design"]["bootstrap"]["n_boot"] = 50
    cfg["random_design"]["query_counts"] = [5, 8, 10, 12]
    path = tmp_path / "replay.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


def test_the_real_replay_config_loads_and_writes_svg_only() -> None:
    cfg = pf.load_paper_config(str(REPO / "configs" / "paper" / "finetuned_tabpfn_real_replay.yaml"))
    assert cfg["formats"] == ["svg"] and len(cfg["datasets"]) == 4
    figures = {f["name"]: [s["design"] for s in f["systems"]] for f in cfg["active_designs"]["figures"]}
    assert figures == {"active_designs_with_finetuned_tabpfn_eig": ["eig_mixture_rcft", "eig_mixture", "eig_gp"]}    # EIG only
    assert cfg["active_designs"]["elpd"]["fractions"] == [0.25, 0.5, 0.75, 1.0]


def test_replay_renders_both_figures_when_the_finetuned_rows_exist(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    written = pf.render(_config(tmp_path, with_rc=True))
    assert sorted(os.path.basename(p) for p in written) == [
        "active_designs_with_finetuned_tabpfn_eig.svg", "finetuned_tabpfn_vs_untouched_random_design.svg"]
    assert all(os.path.getsize(p) > 0 for p in written)
    assert "no tabpfn_v2_5_rcft rows" not in capsys.readouterr().out


def test_active_figure_draws_elpd_of_every_system_on_its_own_and_the_reference_design(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[tuple[pd.DataFrame, list[tuple[str, str, bool]]]] = []
    real = pf.P.draw_elpd_by_system

    def spy(ax: Any, table: pd.DataFrame, series: Any) -> None:
        drawn.append((table, [(s["reconstructor"], s["design_label"], bool(s.get("reference"))) for s in series]))
        real(ax, table, series)

    monkeypatch.setattr(pf.P, "draw_elpd_by_system", spy)
    pf.render(_config(tmp_path, with_rc=True))
    assert len(drawn) == 2                                                        # one panel per dataset
    table, series = drawn[0]
    assert series == [(RC, "eig_mixture_rcft:rcft", False), (BASE, "eig_mixture:tabpfn_v2_5", False), (GP, "eig_gp:gp_mll", False),
                      (RC, "random", True), (BASE, "random", True), (GP, "random", True)]
    assert len(table) == len(series) * 4 and (table["n"] == 12).all()             # 4 snapshots, 6 tasks x 2 reps


def test_replay_runs_without_the_finetuned_rows_and_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    written = pf.render(_config(tmp_path, with_rc=False))
    assert len(written) == 2
    out = capsys.readouterr().out
    assert out.count("no tabpfn_v2_5_rcft rows on design 'random'") == 2          # once per run
    assert out.count("no tabpfn_v2_5_rcft rows on design 'eig_mixture_rcft'") == 2


def test_replay_fails_when_a_required_model_is_missing_in_the_tables(tmp_path: Path) -> None:
    path = _config(tmp_path, with_rc=True)
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["untouched"] = "gp_naive"                              # not in the toy tables: nothing to compare against
    Path(path).write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        pf.render(path)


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
