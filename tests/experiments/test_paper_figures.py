"""Paper-figure draft orchestration (``experiments/paper_figures.py``): config loading, validation and dispatch."""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402

from pfns4neurostim.experiments import paper_figures as pf  # noqa: E402
from pfns4neurostim.visualization import style  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
#: Paper configs rendered by their own scripts, not by ``paper_figures``.
_OTHER_SCRIPTS = {"within_session_drift_tracking.yaml", "workshop_items.yaml"}
_PAPER_CONFIGS = sorted(p for p in glob.glob(str(REPO / "configs" / "paper" / "*.yaml"))
                        if os.path.basename(p) not in _OTHER_SCRIPTS)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _write(path: Path, cfg: Any) -> str:
    """Dump ``cfg`` as YAML at ``path`` and return the path as a string."""
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


def _valid(kind: str) -> dict[str, Any]:
    """A config with exactly the keys of ``kind`` (values are placeholders; loading checks keys only)."""
    keys = pf._COMMON_KEYS | pf.KINDS[kind][1]
    return {k: "x" for k in keys} | {"kind": kind}


# ── KINDS ─────────────────────────────────────────────────────────────────────

def test_kinds_registry_lists_the_six_figure_kinds() -> None:
    assert set(pf.KINDS) == {"bo_overview", "bo_grid", "stress_regimes", "active_reconstruction",
                             "drift_context_sensitivity", "drift_context_latency"}


@pytest.mark.parametrize("kind", sorted(pf.KINDS))
def test_kinds_entry_is_a_renderer_and_a_key_set(kind: str) -> None:
    renderer, keys = pf.KINDS[kind]
    assert callable(renderer)
    assert isinstance(keys, frozenset) and keys
    assert not (keys & pf._COMMON_KEYS)   # the common keys are never repeated per kind


def test_active_reconstruction_keys_carry_the_best_design_rule_and_the_reach_block() -> None:
    keys = pf.KINDS["active_reconstruction"][1]
    assert {"best_design", "reach", "convergence", "datasets", "recruitment"} <= keys


# ── load_paper_config ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", sorted(pf.KINDS))
def test_load_paper_config_accepts_exactly_the_kinds_keys(tmp_path: Path, kind: str) -> None:
    cfg = pf.load_paper_config(_write(tmp_path / "c.yaml", _valid(kind)))
    assert cfg["kind"] == kind
    assert set(cfg) == pf._COMMON_KEYS | pf.KINDS[kind][1]


def test_load_paper_config_returns_values_unchanged(tmp_path: Path) -> None:
    raw = _valid("drift_context_sensitivity") | {"run": "output/neural-drift/spinal-drift/x", "formats": ["svg"], "data_root": None}
    cfg = pf.load_paper_config(_write(tmp_path / "c.yaml", raw))
    assert cfg == raw


def test_load_paper_config_unknown_kind_raises(tmp_path: Path) -> None:
    raw = _valid("bo_grid") | {"kind": "bo_gridd"}
    with pytest.raises(ValueError, match="kind 'bo_gridd'"):
        pf.load_paper_config(_write(tmp_path / "c.yaml", raw))


def test_load_paper_config_missing_kind_raises(tmp_path: Path) -> None:
    raw = _valid("bo_grid")
    del raw["kind"]
    with pytest.raises(ValueError, match="kind None"):
        pf.load_paper_config(_write(tmp_path / "c.yaml", raw))


def test_load_paper_config_empty_file_raises(tmp_path: Path) -> None:
    (tmp_path / "c.yaml").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="kind"):
        pf.load_paper_config(str(tmp_path / "c.yaml"))


def test_load_paper_config_unknown_key_raises(tmp_path: Path) -> None:
    raw = _valid("bo_grid") | {"typo_key": 1}
    with pytest.raises(ValueError, match="unknown keys \\['typo_key'\\]"):
        pf.load_paper_config(_write(tmp_path / "c.yaml", raw))


@pytest.mark.parametrize("dropped", ["runs", "name", "formats", "out_dir", "legend_ncol"])
def test_load_paper_config_missing_key_raises(tmp_path: Path, dropped: str) -> None:
    raw = _valid("bo_grid")
    del raw[dropped]
    with pytest.raises(ValueError, match=f"missing keys \\['{dropped}'\\]"):
        pf.load_paper_config(_write(tmp_path / "c.yaml", raw))


def test_load_paper_config_keys_of_another_kind_are_rejected(tmp_path: Path) -> None:
    raw = _valid("bo_grid") | {"kind": "drift_context_sensitivity"}   # bo_grid keys under the drift kind
    with pytest.raises(ValueError, match="unknown keys"):
        pf.load_paper_config(_write(tmp_path / "c.yaml", raw))


def test_load_paper_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        pf.load_paper_config(str(tmp_path / "absent.yaml"))


def test_real_paper_configs_cover_every_kind() -> None:
    kinds = {pf.load_paper_config(p)["kind"] for p in _PAPER_CONFIGS}
    assert kinds == set(pf.KINDS)   # also guards the parametrisation below against an empty glob


@pytest.mark.parametrize("path", _PAPER_CONFIGS, ids=[os.path.basename(p) for p in _PAPER_CONFIGS])
def test_real_paper_config_loads(path: str) -> None:
    cfg = pf.load_paper_config(path)
    assert cfg["kind"] in pf.KINDS
    assert cfg["name"] == os.path.splitext(os.path.basename(path))[0] or cfg["name"]   # name is non-empty
    assert list(cfg["formats"])   # at least one format


@pytest.mark.parametrize("path", _PAPER_CONFIGS, ids=[os.path.basename(p) for p in _PAPER_CONFIGS])
def test_real_paper_config_writes_svg_only(path: str) -> None:
    # project rule (CLAUDE.md section 7): figures are SVG only unless the user asks otherwise
    assert list(pf.load_paper_config(path)["formats"]) == ["svg"]


@pytest.mark.parametrize("path", [p for p in _PAPER_CONFIGS
                                  if "series" in yaml.safe_load(open(p, encoding="utf-8"))],
                         ids=lambda p: os.path.basename(p))
def test_real_paper_config_series_models_have_a_style(path: str) -> None:
    for model in pf.load_paper_config(path)["series"]:
        style.model_style(model)   # raises KeyError on a model the style module does not know


# ── helpers ───────────────────────────────────────────────────────────────────

def test_series_returns_model_acquisition_pairs_in_order() -> None:
    cfg = {"series": {"tabpfn_v2_5": "ts_marginal", "gp_mll": "ts_joint"}}
    assert pf._series(cfg) == [("tabpfn_v2_5", "ts_marginal"), ("gp_mll", "ts_joint")]


def test_knob_from_run_reads_type_and_params(tmp_path: Path) -> None:
    _write(tmp_path / "config.yaml", {"knob": {"type": "k5_outliers", "params": {"magnitude": 3}}})
    assert pf._knob_from_run(str(tmp_path)) == ("k5_outliers", {"magnitude": 3})


def test_knob_from_run_without_params_gives_empty_dict(tmp_path: Path) -> None:
    _write(tmp_path / "config.yaml", {"knob": {"type": "k6_failure", "params": None}})
    assert pf._knob_from_run(str(tmp_path)) == ("k6_failure", {})


def test_knob_from_run_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        pf._knob_from_run(str(tmp_path))


# ── Active reconstruction (BED): best own design, series, E2 ───

PFN, GP, HB = "tabpfn_v2_5", "gp_mll", "hbmep_logistic5"
SELECTION = {"metric": "auc_rmse_norm_all", "lower_is_better": True, "references": ["random"]}


def _cells(auc: dict[tuple[str, str], float]) -> pd.DataFrame:
    """``cells.csv``-like rows from (reconstructor, design_label) -> AUC; the design model is parsed from the label."""
    rows = []
    for (recon, label), value in auc.items():
        design, _, model = label.partition(":")
        for rep in (0, 1):
            rows.append({"reconstructor": recon, "design": design, "design_label": label, "design_kind": "active",
                         "design_model": model, "acq_type": design.removesuffix("_gp"),
                         "auc_rmse_norm_all": value + 0.001 * rep})
    return pd.DataFrame(rows)


@pytest.fixture
def cells() -> pd.DataFrame:
    """Two surrogates with two own designs each, a cross-design cell, random for everyone, and a comparator."""
    return _cells({
        (PFN, "eig:tabpfn_v2_5"): 0.12, (PFN, "max_variance:tabpfn_v2_5"): 0.15, (PFN, "random"): 0.20,
        (GP, "eig_gp:gp_mll"): 0.14, (GP, "imse_gp:gp_mll"): 0.11, (GP, "random"): 0.21,
        (PFN, "imse_gp:gp_mll"): 0.01,        # a cross cell (GP's design read by the PFN): never the PFN's own design
        (HB, "random"): 0.001,                # a comparator: must neither win nor appear
        ("observed_mean", "random"): 0.3})


def test_resolve_systems_picks_each_surrogates_best_own_design(cells: pd.DataFrame) -> None:
    out = pf.resolve_systems(cells, [PFN, GP], SELECTION)
    assert list(out.columns) == ["reconstructor", "design_label", "design", "role", "acq_type"]
    got = list(zip(out["reconstructor"], out["design_label"], out["role"]))
    assert got == [(PFN, "eig:tabpfn_v2_5", "best"), (GP, "imse_gp:gp_mll", "best"),
                   (PFN, "random", "reference"), (GP, "random", "reference")]
    assert out["acq_type"].tolist() == ["eig", "imse", "random", "random"]
    assert out["design"].tolist() == ["eig", "imse_gp", "random", "random"]


def test_resolve_systems_follows_the_drawing_order_and_the_metric_direction(cells: pd.DataFrame) -> None:
    out = pf.resolve_systems(cells, [GP, PFN], SELECTION)
    assert out["reconstructor"].tolist() == [GP, PFN, GP, PFN]
    flipped = pf.resolve_systems(cells, [GP, PFN], {**SELECTION, "lower_is_better": False})   # highest AUC wins
    assert flipped["design_label"].tolist() == ["random", "random"]   # random is each one's best, so no reference rows
    assert flipped["role"].tolist() == ["best", "best"]


def test_resolve_systems_omits_a_reference_that_is_the_best_design() -> None:
    only_random = _cells({(PFN, "random"): 0.2, (GP, "random"): 0.2})
    out = pf.resolve_systems(only_random, [PFN, GP], SELECTION)
    assert out["role"].tolist() == ["best", "best"] and set(out["design_label"]) == {"random"}


def test_resolve_systems_raises_for_a_surrogate_without_an_own_design(cells: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="no own active design for \\['ghost'\\]"):
        pf.resolve_systems(cells, [PFN, "ghost"], SELECTION)


def test_resolve_systems_raises_for_a_reference_design_not_in_the_run(cells: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="not in the run"):
        pf.resolve_systems(cells, [PFN, GP], {**SELECTION, "references": ["halton"]})


def test_declared_tau_reads_the_experiment_configs_block(tmp_path: Path) -> None:
    path = _write(tmp_path / "e.yaml", {"figures": {"queries_to_tau": {"readout": "r2_all", "tau": 0.8}}})
    assert pf.declared_tau(path, "r2_all") == 0.8


@pytest.mark.parametrize("raw", [{"figures": {"queries_to_tau": None}}, {"figures": None}, {}])
def test_declared_tau_is_none_when_the_config_declares_none(tmp_path: Path, raw: dict[str, Any]) -> None:
    assert pf.declared_tau(_write(tmp_path / "e.yaml", raw), "r2_all") is None


def test_declared_tau_is_none_without_a_config_path() -> None:
    assert pf.declared_tau(None, "r2_all") is None


def test_declared_tau_raises_on_another_readout(tmp_path: Path) -> None:
    path = _write(tmp_path / "e.yaml", {"figures": {"queries_to_tau": {"readout": "r2_heldout", "tau": 0.8}}})
    with pytest.raises(ValueError, match="readout 'r2_heldout'"):
        pf.declared_tau(path, "r2_all")


def test_real_bed_experiment_configs_declare_the_datasets_taus() -> None:
    cfg = pf.load_paper_config(str(REPO / "configs" / "paper" / "active_reconstruction_bed.yaml"))
    taus = {os.path.basename(str(d["run"])): pf.declared_tau(str(REPO / d["tau_config"]), cfg["reach"]["readout"])
            for d in cfg["datasets"]}
    assert taus["apb"] == taus["adm"] == 0.9 and taus["cervical"] == 0.6
    assert taus["monopolar"] == taus["bipolar"] == 0.8 and taus["baseline"] is None   # the in-house run: undeclared


def test_system_series_formats_the_legend_by_role(cells: pd.DataFrame) -> None:
    spec = {"best": {"linestyle": "-", "legend": "{model}, own best design"},
            "reference": {"linestyle": ":", "legend": "{model}, {design} design"}}
    series = pf.system_series(pf.resolve_systems(cells, [PFN, GP], SELECTION), spec)
    assert [s["legend"] for s in series] == ["TabPFN-2.5, own best design", "GP-MLL, own best design",
                                            "TabPFN-2.5, random design", "GP-MLL, random design"]
    assert [s["reference"] for s in series] == [False, False, True, True]
    assert [s["linestyle"] for s in series] == ["-", "-", ":", ":"]
    assert series[1]["design"] == "imse_gp" and series[1]["design_label"] == "imse_gp:gp_mll"


def _steps(rows: list[tuple[str, str, int, int, float]]) -> pd.DataFrame:
    """``steps.csv``-like rows from (reconstructor, design_label, task, query count, R^2); one rep."""
    return pd.DataFrame([{"task_id": f"t{t}", "rep": 0, "design": lab.partition(":")[0], "design_label": lab,
                          "reconstructor": r, "n_queries": n, "r2_all": v} for r, lab, t, n, v in rows])


def test_reach_by_system_counts_censored_cells_in_the_denominator() -> None:
    # PFN on its best design: task 0 crosses 0.9 at 10, task 1 at 15, task 2 never (censored); GP: all cross at 5
    rows = []
    for t, curve in enumerate(({5: 0.5, 10: 0.95, 15: 0.96}, {5: 0.5, 10: 0.6, 15: 0.92}, {5: 0.5, 10: 0.6, 15: 0.7})):
        rows += [(PFN, "eig:tabpfn_v2_5", t, n, v) for n, v in curve.items()]
        rows += [(GP, "imse_gp:gp_mll", t, n, 0.99) for n in curve]
        rows += [(PFN, "other:tabpfn_v2_5", t, n, 0.99) for n in curve]          # not a drawn system: ignored
    systems = pd.DataFrame([{"reconstructor": PFN, "design_label": "eig:tabpfn_v2_5", "design": "eig", "role": "best",
                             "acq_type": "eig"},
                            {"reconstructor": GP, "design_label": "imse_gp:gp_mll", "design": "imse_gp", "role": "best",
                             "acq_type": "imse"}])
    out = pf.reach_by_system(_steps(rows), systems, "r2_all", 0.9, "first")
    pfn = out[out["reconstructor"] == PFN].sort_values("n_queries")
    np.testing.assert_allclose(pfn["share"], [0.0, 1 / 3, 2 / 3])
    gp = out[out["reconstructor"] == GP].sort_values("n_queries")
    np.testing.assert_allclose(gp["share"], [1.0, 1.0, 1.0])
    assert set(out["design_label"]) == {"eig:tabpfn_v2_5", "imse_gp:gp_mll"} and set(out["n_cells"]) == {3}


def test_reach_by_system_raises_on_an_unknown_crossing() -> None:
    systems = pd.DataFrame([{"reconstructor": PFN, "design_label": "random", "design": "random", "role": "best",
                             "acq_type": "random"}])
    with pytest.raises(ValueError, match="crossing 'sometime'"):
        pf.reach_by_system(_steps([(PFN, "random", 0, 5, 0.5)]), systems, "r2_all", 0.9, "sometime")


def test_legend_deduplicates_labels_across_axes_and_skips_private_ones() -> None:
    fig, axes = plt.subplots(1, 2, layout=style.LAYOUT_ENGINE)
    try:
        for a in axes:
            a.plot([0, 1], [0, 1], label="PFN")
            a.plot([0, 1], [1, 0], label="_hidden")
        axes[1].plot([0, 1], [0.5, 0.5], label="GP")
        pf._legend(fig, list(axes), ncol=2)
        assert [t.get_text() for t in fig.legends[0].get_texts()] == ["PFN", "GP"]
    finally:
        plt.close(fig)


def test_legend_without_labelled_handles_adds_nothing() -> None:
    fig, ax = plt.subplots(layout=style.LAYOUT_ENGINE)
    try:
        ax.plot([0, 1], [0, 1])
        pf._legend(fig, [ax], ncol=1)
        assert fig.legends == []
    finally:
        plt.close(fig)


# ── render ────────────────────────────────────────────────────────────────────

def test_render_unknown_kind_raises_before_drawing(tmp_path: Path) -> None:
    raw = _valid("bo_grid") | {"kind": "nope"}
    with pytest.raises(ValueError, match="not one of"):
        pf.render(_write(tmp_path / "c.yaml", raw))


def test_render_rejects_config_with_unknown_key(tmp_path: Path) -> None:
    raw = _valid("drift_context_sensitivity") | {"extra": 1}
    with pytest.raises(ValueError, match="unknown keys"):
        pf.render(_write(tmp_path / "c.yaml", raw))


def test_render_dispatches_to_the_kinds_renderer_with_config_out_dir(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(cfg: dict[str, Any], out_dir: str) -> list[str]:
        seen["cfg"], seen["out_dir"] = cfg, out_dir
        return ["written.svg"]

    renderer, keys = pf.KINDS["drift_context_sensitivity"]
    monkeypatch.setitem(pf.KINDS, "drift_context_sensitivity", (fake, keys))
    raw = _valid("drift_context_sensitivity") | {"out_dir": "somewhere"}
    assert pf.render(_write(tmp_path / "c.yaml", raw)) == ["written.svg"]
    assert seen["out_dir"] == "somewhere" and seen["cfg"]["kind"] == "drift_context_sensitivity"


def test_render_out_dir_argument_overrides_the_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    _, keys = pf.KINDS["bo_grid"]
    monkeypatch.setitem(pf.KINDS, "bo_grid", (lambda cfg, out_dir: seen.setdefault("out_dir", out_dir) and [], keys))
    pf.render(_write(tmp_path / "c.yaml", _valid("bo_grid")), out_dir=str(tmp_path / "elsewhere"))
    assert seen["out_dir"] == str(tmp_path / "elsewhere")


def test_render_drift_context_sensitivity_forwards_run_and_formats(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from pfns4neurostim.experiments import drift_forecast_figures as dff  # noqa: PLC0415

    calls: list[tuple[Any, ...]] = []

    def fake(run_dir: str, out_dir: str, name: str, formats: Any, *, data_root: Any, models: Any) -> list[str]:
        calls.append((run_dir, out_dir, name, tuple(formats), data_root, models))
        return ["a.svg", "b.svg"]

    monkeypatch.setattr(dff, "build_context_sensitivity", fake)
    cfg = {"kind": "drift_context_sensitivity", "name": "fig", "out_dir": "o", "formats": ["svg"], "run": "r",
           "data_root": None, "models": None}
    assert pf.render_drift_context_sensitivity(cfg, str(tmp_path)) == ["a.svg", "b.svg"]
    cfg["models"] = ["tabpfn_v2_5_t", "gp_drift"]
    pf.render_drift_context_sensitivity(cfg, str(tmp_path))
    assert calls == [("r", str(tmp_path), "fig", ("svg",), None, None),
                     ("r", str(tmp_path), "fig", ("svg",), None, ["tabpfn_v2_5_t", "gp_drift"])]


def test_render_drift_context_latency_forwards_bin_width_and_models(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from pfns4neurostim.experiments import drift_forecast_figures as dff  # noqa: PLC0415

    calls: list[dict[str, Any]] = []

    def fake(run_dir: str, out_dir: str, name: str, formats: Any, **kw: Any) -> list[str]:
        calls.append(dict(kw, run_dir=run_dir, formats=tuple(formats)))
        return ["a.svg"]

    monkeypatch.setattr(dff, "build_context_latency", fake)
    cfg = {"kind": "drift_context_latency", "name": "fig", "out_dir": "o", "formats": ["svg"], "run": "r",
           "data_root": None, "cells_root": "c", "latency_bin_points": 64, "models": ["tabpfn_v2_5_t"]}
    assert pf.render_drift_context_latency(cfg, str(tmp_path)) == ["a.svg"]
    assert calls == [{"run_dir": "r", "formats": ("svg",), "data_root": None, "cells_root": "c", "bin_points": 64,
                      "models": ["tabpfn_v2_5_t"]}]


def test_render_bo_grid_raises_when_the_run_has_no_trajectories(tmp_path: Path) -> None:
    cfg = {"runs": {"spinal": str(tmp_path / "empty_run")}, "row_titles": {"spinal": "Rat spinal"},
           "series": {"tabpfn_v2_5": "ts_marginal"}, "fields": ["r2_per_step"], "width": "single",
           "panel_aspect": 0.62, "letter_xy": [-0.1, 1.05], "legend_ncol": 1, "name": "x", "formats": ["svg"]}
    (tmp_path / "empty_run").mkdir()
    with pytest.raises(FileNotFoundError, match="trajectories.pkl"):
        pf.render_bo_grid(cfg, str(tmp_path / "out"))
    plt.close("all")


@pytest.mark.slow
def test_render_bo_grid_on_the_real_runs_writes_an_svg(tmp_path: Path) -> None:
    config = REPO / "configs" / "paper" / "spinal_and_rat_cortical_exploration_and_reconstruction.yaml"
    cfg = pf.load_paper_config(str(config))
    runs = [REPO / r for r in cfg["runs"].values()]
    if not all((r / "trajectories.pkl").exists() for r in runs):
        pytest.skip("benchmark runs under output/ are not available")
    cwd = os.getcwd()
    os.chdir(REPO)   # the config's run paths are relative to the repository root
    try:
        written = pf.render(str(config), out_dir=str(tmp_path))
    finally:
        os.chdir(cwd)
        plt.close("all")
    assert written and all(p.endswith(".svg") and os.path.exists(p) for p in written)
