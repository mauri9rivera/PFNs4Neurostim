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
_OTHER_SCRIPTS = {"spinal_drift.yaml", "synthetic_drift.yaml", "workshop_items.yaml"}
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

def test_kinds_registry_lists_the_figure_kinds() -> None:
    assert set(pf.KINDS) == {"bo_overview", "bo_grid", "stress_regimes", "recruitment_surrogates",
                             "drift_context_sensitivity", "hbmep_style_comparison",
                             "reconstructions_across_models"}


@pytest.mark.parametrize("kind", sorted(pf.KINDS))
def test_kinds_entry_is_a_renderer_and_a_key_set(kind: str) -> None:
    renderer, keys = pf.KINDS[kind]
    assert callable(renderer)
    assert isinstance(keys, frozenset) and keys
    assert not (keys & pf._COMMON_KEYS)   # the common keys are never repeated per kind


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

    def fake(run_dir: str, out_dir: str, name: str, formats: Any, *, data_root: Any) -> list[str]:
        calls.append((run_dir, out_dir, name, tuple(formats), data_root))
        return ["a.svg", "b.svg"]

    monkeypatch.setattr(dff, "build_context_sensitivity", fake)
    cfg = {"kind": "drift_context_sensitivity", "name": "fig", "out_dir": "o", "formats": ["svg"], "run": "r",
           "data_root": None}
    assert pf.render_drift_context_sensitivity(cfg, str(tmp_path)) == ["a.svg", "b.svg"]
    assert calls == [("r", str(tmp_path), "fig", ("svg",), None)]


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


# ── Surrogates for BED in recruitment curves ──────────────────────────────────

def test_largest_gap_count_takes_the_largest_median_gap_over_curves() -> None:
    gaps = {5: (9.0, 9.0, 9.0), 8: (0.1, 0.3, 0.8), 9: (0.0, 0.2, 5.0)}     # n = 5 is below min_queries; the mean peaks at 9
    rows = [{"task_id": t, "rep": rep, "design": "random", "reconstructor": m, "n_queries": n, "r2_all": r2 + 0.01 * rep}
            for n, g in gaps.items() for t, d in zip("abc", g) for rep in (0, 1) for m, r2 in (("rc", d), ("hb", 0.0))]
    rows.append({**rows[0], "design": "eig", "n_queries": 12, "r2_all": 99.0})        # another design: ignored
    gap = {"model": "rc", "other": "hb", "min_queries": 8}
    t, medians = pf.largest_gap_count(pd.DataFrame(rows), "random", "r2_all", gap)
    assert t == 8 and medians.index.tolist() == [8, 9]
    with pytest.raises(ValueError, match="no query count"):
        pf.largest_gap_count(pd.DataFrame(rows), "random", "r2_all", {**gap, "min_queries": 50})


def test_loo_models_limits_a_model_to_its_datasets() -> None:
    block = {"only": {"rl": ["a"]}}
    assert pf.loo_models(block, "a", ["rl", "gp"], ["a", "b"]) == ["rl", "gp"]
    assert pf.loo_models(block, "b", ["rl", "gp"], ["a", "b"]) == ["gp"]
    assert pf.loo_models({}, "b", ["rl", "gp"], ["a", "b"]) == ["rl", "gp"]
    for bad in ({"rl": ["c"]}, {"xx": ["a"]}):
        with pytest.raises(ValueError, match="unknown"):
            pf.loo_models({"only": bad}, "a", ["rl", "gp"], ["a", "b"])


def test_read_loo_stacks_shards_maps_names_and_fails_when_absent(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    for name in ("gp.0of2", "gp.1of2", "hier"):
        pd.DataFrame({"task_id": [name], "lpd": [1.0]}).to_csv(tmp_path / "d" / f"{name}.csv", index=False)
    out = pf.read_loo({"dir": str(tmp_path), "files": {"rl": "hier"}}, "d", ["gp", "rl"])
    assert out["gp"]["task_id"].tolist() == ["gp.0of2", "gp.1of2"] and out["rl"]["task_id"].tolist() == ["hier"]
    (tmp_path / "other" / "d").mkdir(parents=True)
    pd.DataFrame({"task_id": ["own"], "lpd": [2.0]}).to_csv(tmp_path / "other" / "d" / "gp.csv", index=False)
    block = {"dir": str(tmp_path), "model_dirs": {"gp": str(tmp_path / "other")}, "files": {"rl": "hier"}}
    out = pf.read_loo(block, "d", ["gp", "rl"])
    assert out["gp"]["task_id"].tolist() == ["own"] and out["rl"]["task_id"].tolist() == ["hier"]
    with pytest.raises(FileNotFoundError):
        pf.read_loo({"dir": str(tmp_path), "files": {}}, "d", ["absent"])
