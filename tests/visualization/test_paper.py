"""Drawing blocks of the archival-paper figure drafts (``visualization/paper.py``): summaries and axes content."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from pfns4neurostim.analysis.bed_waveform_curves import map_pair_surfaces  # noqa: E402
from pfns4neurostim.visualization import paper as P  # noqa: E402
from pfns4neurostim.visualization import style  # noqa: E402

PFN, GP = "tabpfn_v2_5", "gp_mll"


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def ax():
    """A fresh axes, closed after the test."""
    fig, axes = plt.subplots()
    yield axes
    plt.close(fig)


def _steps_frame(rows: list[tuple[str, int, str, str, int, float]]) -> pd.DataFrame:
    """``steps.csv``-like frame from (task_id, rep, design, reconstructor, n_queries, r2_all) tuples."""
    return pd.DataFrame(rows, columns=["task_id", "rep", "design", "reconstructor", "n_queries", "r2_all"])


@pytest.fixture
def convergence_steps() -> pd.DataFrame:
    """Three tasks (t0 has two reps) at two query counts, plus a distractor design and a distractor reconstructor."""
    rows = []
    # task t0: reps average to 0.1 / 0.5; t1: 0.3 / 0.7; t2: 0.5 / 0.9 at q = 5 / 10
    for task, rep, q5, q10 in (("t0", 0, 0.0, 0.4), ("t0", 1, 0.2, 0.6), ("t1", 0, 0.3, 0.7), ("t2", 0, 0.5, 0.9)):
        rows += [(task, rep, "eig", PFN, 5, q5), (task, rep, "eig", PFN, 10, q10)]
        rows += [(task, rep, "random", PFN, 5, -9.0), (task, rep, "eig", GP, 5, -9.0)]
    return _steps_frame(rows)


def _trace_frame() -> pd.DataFrame:
    """Two (model, acquisition) series x two channels x reps, curves of length 4, ``n_init`` 5."""
    rows = []

    def add(model: str, acq: str, emg: int, expl: list[float], r2: list[float]) -> None:
        for e, r in zip(expl, r2):
            rows.append(dict(model=model, acq_label=acq, subject=0, emg=emg, rep=len(rows), n_init=5,
                             exploration_per_step=np.full(4, e), r2_per_step=np.full(4, r)))

    # PFN: exploration channel means 0.2 (reps 0.1, 0.3) and 0.3 -> centre 0.25; r2 medians 0.2 (outlier rep) and 0.6
    add(PFN, "ts_marginal", 0, [0.1, 0.3], [0.2, 0.2])
    add(PFN, "ts_marginal", 1, [0.3, 0.3], [0.6, 0.6])
    add(GP, "ts_joint", 0, [0.5, 0.5], [0.0, 0.0])
    add(GP, "ts_joint", 1, [0.7, 0.7], [0.2, 0.2])
    frame = pd.DataFrame(rows)
    return frame


# ── r2_convergence ────────────────────────────────────────────────────────────

def test_r2_convergence_median_iqr_over_tasks_hand_values(convergence_steps: pd.DataFrame) -> None:
    out = P.r2_convergence(convergence_steps, "eig", PFN)
    assert list(out.columns) == ["n_queries", "centre", "lower", "upper", "n"]
    assert out["n_queries"].tolist() == [5, 10]
    # per-task means at q5: 0.1, 0.3, 0.5 -> median 0.3, quartiles 0.2 / 0.4
    np.testing.assert_allclose(out["centre"], [0.3, 0.7])
    np.testing.assert_allclose(out["lower"], [0.2, 0.6])
    np.testing.assert_allclose(out["upper"], [0.4, 0.8])
    assert out["n"].tolist() == [3, 3]


def test_r2_convergence_averages_reps_within_task_before_median(convergence_steps: pd.DataFrame) -> None:
    # pooling all four rows at q5 (0.0, 0.2, 0.3, 0.5) would give median 0.25, not 0.3: reps must be reduced first
    out = P.r2_convergence(convergence_steps, "eig", PFN)
    assert out["centre"].iloc[0] == pytest.approx(0.3)
    assert out["n"].iloc[0] == 3   # tasks, not rows


def test_r2_convergence_ignores_other_designs_and_reconstructors(convergence_steps: pd.DataFrame) -> None:
    out = P.r2_convergence(convergence_steps, "eig", PFN)
    assert (out["centre"] > 0).all()   # the -9 distractors would drag the median negative


def test_r2_convergence_single_task_collapses_band() -> None:
    steps = _steps_frame([("t0", 0, "eig", PFN, 5, 0.4), ("t0", 0, "eig", PFN, 6, 0.5)])
    out = P.r2_convergence(steps, "eig", PFN)
    np.testing.assert_allclose(out["centre"], [0.4, 0.5])
    np.testing.assert_allclose(out["lower"], out["centre"])
    np.testing.assert_allclose(out["upper"], out["centre"])
    assert out["n"].tolist() == [1, 1]


def test_r2_convergence_custom_value_column(convergence_steps: pd.DataFrame) -> None:
    steps = convergence_steps.assign(other=lambda d: d["r2_all"] + 1.0)
    out = P.r2_convergence(steps, "eig", PFN, value="other")
    np.testing.assert_allclose(out["centre"], [1.3, 1.7])


@pytest.mark.parametrize("design,recon", [("missing", PFN), ("eig", "missing")])
def test_r2_convergence_raises_on_missing_rows(convergence_steps: pd.DataFrame, design: str, recon: str) -> None:
    with pytest.raises(ValueError, match="r2_convergence"):
        P.r2_convergence(convergence_steps, design, recon)


def test_r2_convergence_does_not_modify_input(convergence_steps: pd.DataFrame) -> None:
    before = convergence_steps.copy(deep=True)
    P.r2_convergence(convergence_steps, "eig", PFN)
    pd.testing.assert_frame_equal(convergence_steps, before)


# ── draw_r2_convergence ───────────────────────────────────────────────────────

def test_draw_r2_convergence_one_line_per_series(ax, convergence_steps: pd.DataFrame) -> None:
    extra = convergence_steps[convergence_steps["design"] == "random"].assign(design="eig2", r2_all=0.1)
    steps = pd.concat([convergence_steps, extra], ignore_index=True)
    series = [dict(reconstructor=PFN, design="eig", linestyle="-", legend="PFN on eig"),
              dict(reconstructor=PFN, design="eig2", linestyle="--", legend="PFN on eig2")]
    P.draw_r2_convergence(ax, steps, series)
    assert len(ax.lines) == 2
    assert [ln.get_label() for ln in ax.lines] == ["PFN on eig", "PFN on eig2"]
    assert [ln.get_linestyle() for ln in ax.lines] == ["-", "--"]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.3, 0.7])
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [5.0, 10.0])
    assert ax.lines[0].get_color() == style.model_style(PFN).color
    assert len(ax.collections) == 2   # one IQR band each


def test_draw_r2_convergence_axis_limits_and_labels(ax, convergence_steps: pd.DataFrame) -> None:
    series = [dict(reconstructor=PFN, design="eig", linestyle="-", legend="x")]
    P.draw_r2_convergence(ax, convergence_steps, series)
    assert ax.get_ylim() == (style.R2_AXIS_FLOOR, 1.0)
    assert ax.get_xlabel() == style.axis_label("n_queries_wrapped")
    assert ax.get_ylabel() == style.axis_label("r2_all_median")


def test_draw_r2_convergence_custom_floor(ax, convergence_steps: pd.DataFrame) -> None:
    series = [dict(reconstructor=PFN, design="eig", linestyle="-", legend="x")]
    P.draw_r2_convergence(ax, convergence_steps, series, floor=-0.25)
    assert ax.get_ylim() == (-0.25, 1.0)


def test_draw_r2_convergence_raises_on_unknown_series(ax, convergence_steps: pd.DataFrame) -> None:
    series = [dict(reconstructor=PFN, design="nope", linestyle="-", legend="x")]
    with pytest.raises(ValueError):
        P.draw_r2_convergence(ax, convergence_steps, series)


def test_draw_r2_convergence_reference_series_is_lighter_thinner_and_has_no_band(
        ax, convergence_steps: pd.DataFrame) -> None:
    series = [dict(reconstructor=PFN, design="eig", linestyle="-", legend="best"),
              dict(reconstructor=PFN, design="random", linestyle="-", legend="ref", reference=True)]
    P.draw_r2_convergence(ax, convergence_steps, series)
    best, ref = ax.lines
    assert best.get_alpha() in (None, 1.0) and ref.get_alpha() == style.BED_E2_REFERENCE_ALPHA
    assert ref.get_linewidth() == style.BED_E2_REFERENCE_WIDTH < best.get_linewidth()
    assert len(ax.collections) == 1   # the band of the best series only


def test_draw_design_note_one_coloured_line_per_reconstructor_bottom_up(ax) -> None:
    P.draw_design_note(ax, [(PFN, "epig"), (GP, "eig")])
    assert [t.get_text() for t in ax.texts] == ["epig", "eig"]
    assert ax.texts[0].get_color() == style.model_style(PFN).color
    assert ax.texts[1].get_color() == style.model_style(GP).color
    assert ax.texts[1].get_position()[1] - ax.texts[0].get_position()[1] == pytest.approx(
        style.PAPER_DESIGN_NOTE_LINE_STEP)


def _reach_frame() -> pd.DataFrame:
    """``reach_share`` rows of two systems over three query counts (share is a fraction)."""
    rows = []
    for recon, label, shares in ((PFN, "eig:tabpfn_v2_5", (0.0, 0.5, 1.0)), (PFN, "random", (0.0, 0.25, 0.5)),
                                 (GP, "eig_gp:gp_mll", (0.25, 0.5, 0.75))):
        for n, share in zip((5, 10, 15), shares):
            rows.append({"reconstructor": recon, "design_label": label, "crossing": "first", "n_queries": n,
                         "share": share, "n_cells": 4})
    return pd.DataFrame(rows)


def test_draw_queries_reach_one_step_line_per_series_in_percent(ax) -> None:
    series = [dict(reconstructor=PFN, design_label="eig:tabpfn_v2_5", linestyle="-", legend="best"),
              dict(reconstructor=PFN, design_label="random", linestyle="-", legend="ref", reference=True)]
    P.draw_queries_reach(ax, _reach_frame(), series, tau=0.9, ylim=(0, 100))
    assert [ln.get_label() for ln in ax.lines] == ["best", "ref"]
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [5, 10, 15])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.0, 50.0, 100.0])
    assert ax.lines[0].get_drawstyle() == "steps-post"
    assert ax.lines[1].get_alpha() == style.BED_E2_REFERENCE_ALPHA
    assert ax.lines[0].get_color() == style.model_style(PFN).color


def test_draw_queries_reach_axes_note_and_labels(ax) -> None:
    series = [dict(reconstructor=GP, design_label="eig_gp:gp_mll", linestyle="-", legend="gp")]
    P.draw_queries_reach(ax, _reach_frame(), series, tau=0.6, ylim=(0, 100))
    assert ax.get_ylim() == (0.0, 100.0)
    assert [t.get_text() for t in ax.texts] == [style.PAPER_REACH_TAU_NOTE.format(tau=0.6)]
    assert ax.get_xlabel() == style.axis_label("n_queries_wrapped")
    assert ax.get_ylabel() == style.axis_label("r2_reach_share")


def test_draw_queries_reach_raises_on_a_system_without_rows(ax) -> None:
    series = [dict(reconstructor=GP, design_label="random", linestyle="-", legend="x")]
    with pytest.raises(ValueError, match="no reach rows"):
        P.draw_queries_reach(ax, _reach_frame(), series, tau=0.9, ylim=(0, 100))


# ── draw_interaction_curves ───────────────────────────────────────────────────

def _grid_pairs(axes: tuple[str, str] = ("current", "pw")) -> pd.DataFrame:
    """Pair table of a 3 x 2 grid whose value is 10 * first + second axis level."""
    a_levels, b_levels = (1.0, 2.0, 3.0), (10.0, 20.0)
    sites = np.array([(a, b) for a in a_levels for b in b_levels])                     # [6, 2]
    values = 10.0 * sites[:, 0] + sites[:, 1]                                          # [6]
    return map_pair_surfaces(values, sites, list(axes), "s0", "c0", "ch0")


def test_interaction_curves_one_line_per_series_level(ax) -> None:
    P.draw_interaction_curves(ax, _grid_pairs(), "current", "pw")
    assert len(ax.lines) == 2   # pw has two levels
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [20.0, 30.0, 40.0])   # pw = 10
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [30.0, 40.0, 50.0])   # pw = 20


def test_interaction_curves_swapped_axis_orientation_gives_the_same_lines(ax) -> None:
    # the pair table stores (axis_a, axis_b) = (pw, current) when the grid columns are listed that way
    sites = np.array([(b, a) for a in (1.0, 2.0, 3.0) for b in (10.0, 20.0)])           # [6, 2], columns (pw, current)
    values = 10.0 * sites[:, 1] + sites[:, 0]
    pairs = map_pair_surfaces(values, sites, ["pw", "current"], "s0", "c0", "ch0")
    assert pairs["axis_a"].iloc[0] == "pw"   # request below is the reverse of the stored order
    P.draw_interaction_curves(ax, pairs, "current", "pw")
    assert len(ax.lines) == 2
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [20.0, 30.0, 40.0])
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [30.0, 40.0, 50.0])


def test_interaction_curves_roles_exchange(ax) -> None:
    P.draw_interaction_curves(ax, _grid_pairs(), "pw", "current")
    assert len(ax.lines) == 3   # current has three levels
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [10.0, 20.0])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [20.0, 30.0])   # current = 1


def test_interaction_curves_series_are_coloured_low_to_high(ax) -> None:
    P.draw_interaction_curves(ax, _grid_pairs(), "pw", "current")
    colours = [ln.get_color() for ln in ax.lines]
    cmap = matplotlib.colormaps[style.LEVEL_CMAP]
    np.testing.assert_allclose(colours[0], cmap(0.0))
    np.testing.assert_allclose(colours[-1], cmap(1.0))
    assert len({tuple(c) for c in colours}) == 3


def test_interaction_curves_single_level_uses_lowest_colour(ax) -> None:
    sites = np.array([(1.0, 10.0), (2.0, 10.0)])
    pairs = map_pair_surfaces(np.array([1.0, 2.0]), sites, ["current", "pw"], "s", "c", "ch")
    P.draw_interaction_curves(ax, pairs, "current", "pw")
    assert len(ax.lines) == 1
    np.testing.assert_allclose(ax.lines[0].get_color(), matplotlib.colormaps[style.LEVEL_CMAP](0.0))


def test_interaction_curves_labels_levels_only_when_asked(ax) -> None:
    P.draw_interaction_curves(ax, _grid_pairs(), "current", "pw", label_levels=True, level_format="{:g} us")
    assert [ln.get_label() for ln in ax.lines] == ["10 us", "20 us"]
    fig, ax2 = plt.subplots()
    try:
        P.draw_interaction_curves(ax2, _grid_pairs(), "current", "pw")
        assert all(ln.get_label().startswith("_") for ln in ax2.lines)
    finally:
        plt.close(fig)


def test_interaction_curves_average_over_the_remaining_axes(ax) -> None:
    levels = (0.0, 1.0)
    sites = np.array([(a, b, c) for a in (1.0, 2.0) for b in (5.0, 6.0) for c in levels])   # [8, 3]
    values = sites[:, 0] + 100.0 * sites[:, 2]                                               # c averages to +50
    pairs = map_pair_surfaces(values, sites, ["a", "b", "c"], "s", "c", "ch")
    P.draw_interaction_curves(ax, pairs, "a", "b")
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [51.0, 52.0])


def test_interaction_curves_raises_without_a_surface(ax) -> None:
    with pytest.raises(ValueError, match="no surface"):
        P.draw_interaction_curves(ax, _grid_pairs(), "current", "frequency")


def test_interaction_curves_raises_on_empty_table(ax) -> None:
    with pytest.raises(ValueError, match="no surface"):
        P.draw_interaction_curves(ax, _grid_pairs().iloc[0:0], "current", "pw")


# ── draw_trace_curves ─────────────────────────────────────────────────────────

def test_trace_curves_one_line_per_series(ax) -> None:
    P.draw_trace_curves(ax, _trace_frame(), "exploration_per_step", [(PFN, "ts_marginal"), (GP, "ts_joint")])
    assert len(ax.lines) == 2
    assert [ln.get_label() for ln in ax.lines] == [style.model_style(PFN).label, style.model_style(GP).label]
    assert len(ax.collections) == 2   # one band per series


def test_trace_curves_bounded_field_is_mean_over_channels_from_n_init(ax) -> None:
    P.draw_trace_curves(ax, _trace_frame(), "exploration_per_step", [(PFN, "ts_marginal")])
    line = ax.lines[0]
    np.testing.assert_allclose(line.get_xdata(), [5, 6, 7, 8])   # n_init + arange(L)
    np.testing.assert_allclose(line.get_ydata(), np.full(4, 0.25))   # channel means 0.2 and 0.3
    assert line.get_color() == style.model_style(PFN).color


def test_trace_curves_r2_is_robust_median_with_floor(ax) -> None:
    P.draw_trace_curves(ax, _trace_frame(), "r2_per_step", [(PFN, "ts_marginal"), (GP, "ts_joint")])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), np.full(4, 0.4))   # median of channel medians 0.2, 0.6
    np.testing.assert_allclose(ax.lines[1].get_ydata(), np.full(4, 0.1))
    assert ax.get_ylim() == (style.R2_AXIS_FLOOR, 1.0)
    assert ax.get_ylabel() == style.axis_label("r2_median")
    assert ax.get_xlabel() == style.axis_label("budget")


def test_trace_curves_exploration_axis_is_unit_interval(ax) -> None:
    P.draw_trace_curves(ax, _trace_frame(), "exploration_per_step", [(PFN, "ts_marginal")])
    assert ax.get_ylim() == (0.0, 1.0)
    assert ax.get_ylabel() == style.axis_label("exploration_score")


def test_trace_curves_reduces_reps_within_channel_with_the_median_for_r2(ax) -> None:
    frame = _trace_frame()
    outlier = frame[(frame["model"] == PFN) & (frame["emg"] == 0)].iloc[[0]].copy()
    outlier["r2_per_step"] = [np.full(4, -50.0)]
    frame = pd.concat([frame, outlier, outlier], ignore_index=True)   # channel 0: reps 0.2, 0.2, -50, -50 -> median -24.9
    P.draw_trace_curves(ax, frame, "r2_per_step", [(PFN, "ts_marginal")])
    # a plain mean would give (0.2 + 0.2 - 100) / 4 for channel 0; the median of four values is the midpoint -24.9
    np.testing.assert_allclose(ax.lines[0].get_ydata(), np.full(4, (-24.9 + 0.6) / 2.0))


@pytest.mark.parametrize("series", [("tabicl", "ts_marginal"), (PFN, "ei")])
def test_trace_curves_raises_for_absent_series(ax, series: tuple[str, str]) -> None:
    with pytest.raises(ValueError, match="no .* rows in the run"):
        P.draw_trace_curves(ax, _trace_frame(), "exploration_per_step", [(PFN, "ts_marginal"), series])


def test_trace_curves_raises_when_field_is_missing_in_every_row(ax) -> None:
    frame = _trace_frame()
    frame["exploration_per_step"] = [None] * len(frame)
    with pytest.raises(ValueError, match="no 'exploration_per_step' trace"):
        P.draw_trace_curves(ax, frame, "exploration_per_step", [(PFN, "ts_marginal")])


def test_trace_curves_raises_on_curves_of_different_lengths(ax) -> None:
    frame = _trace_frame()
    frame.at[0, "exploration_per_step"] = np.zeros(3)
    with pytest.raises(ValueError, match="different lengths"):
        P.draw_trace_curves(ax, frame, "exploration_per_step", [(PFN, "ts_marginal")])


# ── draw_trial_strip ──────────────────────────────────────────────────────────

@pytest.fixture
def trials() -> dict[str, np.ndarray]:
    """Four sites x three trials; the stressed copy changes two trials of site 1 and blanks one of site 2."""
    np.random.seed(42)
    nominal = np.array([[0.0, 0.1, 0.2], [1.0, 1.1, 1.2], [2.0, 2.1, np.nan], [3.0, 3.1, 3.2]])   # [4, 3]
    stressed = nominal.copy()
    stressed[1, 0] = 9.0
    stressed[1, 2] = -9.0
    stressed[2, 1] = np.nan
    return dict(y_gt=np.array([0.1, 1.1, 2.05, 3.1]), nominal=nominal, stressed=stressed)


def _strip(ax, d: dict[str, np.ndarray], sites: list[int], changed_only: bool) -> None:
    P.draw_trial_strip(ax, d["y_gt"], d["nominal"], d["stressed"], np.asarray(sites), nominal_label="Nominal",
                       stressed_label="Stressed", stressed_color="#ff0000", changed_only=changed_only)


def test_trial_strip_changed_only_draws_only_replaced_trials(ax, trials) -> None:
    _strip(ax, trials, [0, 1], changed_only=True)
    # three lines per site: nominal, stressed, ground-truth tick
    assert len(ax.lines) == 6
    assert ax.lines[1].get_ydata().size == 0                              # site 0 unchanged
    np.testing.assert_allclose(sorted(ax.lines[4].get_ydata()), [-9.0, 9.0])   # site 1: the two changed trials


def test_trial_strip_unfiltered_draws_all_finite_stressed_trials(ax, trials) -> None:
    _strip(ax, trials, [0, 1, 2], changed_only=False)
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [0.0, 0.1, 0.2])
    assert ax.lines[7].get_ydata().size == 1   # site 2: only the one finite stressed trial (2.0)


def test_trial_strip_nominal_column_skips_nan(ax, trials) -> None:
    _strip(ax, trials, [2], changed_only=False)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [2.0, 2.1])


def test_trial_strip_marks_ground_truth_tick_per_site_in_display_order(ax, trials) -> None:
    _strip(ax, trials, [3, 0], changed_only=False)
    ticks = [ax.lines[2], ax.lines[5]]
    np.testing.assert_allclose(ticks[0].get_ydata(), [3.1, 3.1])   # first column is site 3
    np.testing.assert_allclose(ticks[1].get_ydata(), [0.1, 0.1])
    assert ticks[0].get_color() == style.OUTLINE_COLOR


def test_trial_strip_columns_nominal_left_stressed_right(ax, trials) -> None:
    _strip(ax, trials, [0, 1], changed_only=False)
    assert ax.lines[0].get_xdata()[0] < 0 < ax.lines[1].get_xdata()[0]   # k = 0: left of 0 is nominal, right stressed
    assert ax.lines[3].get_xdata()[0] < 1 < ax.lines[4].get_xdata()[0]
    assert ax.lines[1].get_color() == "#ff0000"


def test_trial_strip_labels_only_the_first_site(ax, trials) -> None:
    _strip(ax, trials, [0, 1, 2], changed_only=False)
    _, labels = ax.get_legend_handles_labels()
    assert labels == ["Nominal", "Stressed", style.axis_label("ground_truth_tick")]


def test_trial_strip_axis_labels(ax, trials) -> None:
    _strip(ax, trials, [0], changed_only=False)
    assert ax.get_xlabel() == style.axis_label("sites_by_ground_truth")
    assert ax.get_ylabel() == style.axis_label("y_gt_z")
    assert len(ax.get_xticks()) == 0


# ── draw_failure_map ──────────────────────────────────────────────────────────

def test_failure_map_marks_only_finite_failure_times(ax) -> None:
    ch2xy = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    failure = np.array([np.inf, 0.5, np.inf, 0.2])
    P.draw_failure_map(ax, np.arange(4.0), ch2xy, failure, failed_label="Failed")
    offsets = ax.collections[0].get_offsets()
    np.testing.assert_allclose(np.asarray(offsets), [[1, 0], [1, 1]])
    assert ax.collections[0].get_label() == "Failed"


def test_failure_map_places_ground_truth_on_the_grid(ax) -> None:
    ch2xy = np.array([[0, 0], [2, 0], [0, 1]])        # electrode at x = 2, y = 0 ; array 3 (x) by 2 (y), one empty cell
    y_gt = np.array([10.0, 20.0, 30.0])
    im = P.draw_failure_map(ax, y_gt, ch2xy, np.full(3, np.inf), failed_label="Failed")
    arr = np.ma.filled(im.get_array().astype(float), np.nan)                              # [Y, X] = [2, 3]
    assert arr.shape == (2, 3)
    assert arr[0, 0] == 10.0 and arr[0, 2] == 20.0 and arr[1, 0] == 30.0
    assert np.isnan(arr[1, 1]) and np.isnan(arr[0, 1])


def test_failure_map_with_no_failures_draws_no_crosses(ax) -> None:
    ch2xy = np.array([[0, 0], [1, 0]])
    P.draw_failure_map(ax, np.array([1.0, 2.0]), ch2xy, np.full(2, np.inf), failed_label="Failed")
    assert len(np.asarray(ax.collections[0].get_offsets())) == 0


def test_failure_map_returns_image_and_hides_axes(ax) -> None:
    ch2xy = np.array([[0, 0], [1, 0]])
    im = P.draw_failure_map(ax, np.array([1.0, 2.0]), ch2xy, np.array([np.inf, 0.3]), failed_label="Failed")
    assert im in ax.images
    assert len(ax.get_xticks()) == 0 and len(ax.get_yticks()) == 0
    assert not ax.get_frame_on()
    assert im.get_cmap().name == style.SEQUENTIAL_CMAP


# ── placeholder ───────────────────────────────────────────────────────────────

def test_placeholder_writes_text_and_clears_ticks(ax) -> None:
    P.placeholder(ax, "setup graphic")
    assert [t.get_text() for t in ax.texts] == ["setup graphic"]
    assert len(ax.get_xticks()) == 0 and len(ax.get_yticks()) == 0
    assert ax.texts[0].get_color() == style.DRAFT_STAMP_COLOR
    assert all(s.get_visible() for s in ax.spines.values())
