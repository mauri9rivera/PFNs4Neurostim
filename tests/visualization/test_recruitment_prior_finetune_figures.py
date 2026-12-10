"""*Finetuning on the synthetic recruitment prior*: log cleaning and the two figures (``visualization/recruitment_prior.py``)."""
from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from pfns4neurostim.visualization import recruitment_prior as rp  # noqa: E402
from pfns4neurostim.visualization import style  # noqa: E402

SIZES = [5, 8, 10]
STATISTICS = {"r2": "median", "elpd": "mean", "threshold_err": "mean", "half_max_err": "mean", "r2_true": "median"}
FINETUNED, UNTOUCHED = "tabpfn_v2_5_rcft", "tabpfn_v2_5"


def _train_log(n: int = 6, *, skip: tuple[int, ...] = (), inf_norm: tuple[int, ...] = ()) -> pd.DataFrame:
    """``n`` steps; loss k, penalty k / 100 (0 at the first step), grad norm 2k."""
    k = np.arange(1, n + 1, dtype=float)
    frame = pd.DataFrame({"step": np.arange(1, n + 1), "tasks_seen": 16 * np.arange(1, n + 1), "loss": k,
                          "penalty": (k - 1) / 100.0, "grad_norm": 2.0 * k, "step_skipped": 0})
    frame.loc[list(skip), "step_skipped"] = 1
    frame.loc[list(inf_norm), "grad_norm"] = np.inf
    return frame


def _validation_log(losses: tuple[float, ...] = (0.66, 0.50, 0.42, 0.43), n_tasks: int = 978) -> pd.DataFrame:
    best = int(np.argmin(losses))
    return pd.DataFrame({"step": np.arange(len(losses)) * 500, "tasks_seen": np.arange(len(losses)) * 8000,
                         "validation_loss": losses, "n_tasks": n_tasks,
                         "is_best": [int(i <= best and l == min(losses[: i + 1])) for i, l in enumerate(losses)]})


def _summary(model: str, offset: float, *, version: str = "v") -> pd.DataFrame:
    rows = []
    for size in [*SIZES, "all"]:
        for metric in ("r2", "elpd", "threshold_err", "half_max_err", "r2_true", "fit_time_s"):
            base = offset + (0.0 if size == "all" else float(size) / 100.0)
            rows.append({"model": model, "model_version": version, "context_size": size, "metric": metric,
                         "n_tasks": 7, "n_valid": 7, "n_excluded": 0, "mean": base, "ci_lo": base - 0.1,
                         "ci_hi": base + 0.1, "median": base + 1000.0, "median_ci_lo": base + 999.0,
                         "median_ci_hi": base + 1001.0})
    return pd.DataFrame(rows)


def _both(offset: float, untouched_fit_time: float = 1.0) -> pd.DataFrame:
    base = _summary(UNTOUCHED, 0.0)
    base.loc[base["metric"] == "fit_time_s", "mean"] = untouched_fit_time
    return pd.concat([base, _summary(FINETUNED, offset, version=f"w{offset}")], ignore_index=True)


# --- training_curve -------------------------------------------------------------------------------------------------
def test_training_curve_drops_skipped_and_nonfinite_steps_and_smooths_the_kept_ones() -> None:
    curve = rp.training_curve("run", _train_log(6, skip=(1,), inf_norm=(4,)), _validation_log(), smoothing_window=2,
                              smoothing_min_periods=1)
    assert curve.n_dropped == 2                                       # steps 2 and 5 (indices 1 and 4)
    assert curve.train["tasks_seen"].tolist() == [16, 48, 64, 96]
    # kept losses 1, 3, 4, 6: a 2-step rolling mean with one observation allowed at the start
    assert curve.train["loss"].tolist() == pytest.approx([1.0, 2.0, 3.5, 5.0])
    assert curve.train["grad_norm"].tolist() == pytest.approx([2.0, 4.0, 7.0, 10.0])
    assert curve.train["penalty"].tolist() == pytest.approx([0.0, 0.02, 0.03, 0.05])   # not smoothed


def test_training_curve_finds_the_best_checkpoint_and_the_untouched_loss() -> None:
    curve = rp.training_curve("run", _train_log(), _validation_log(), smoothing_window=3, smoothing_min_periods=1)
    assert curve.step0_loss == 0.66 and curve.best_loss == 0.42 and curve.best_tasks_seen == 16000
    assert curve.n_validation_tasks == 978
    assert curve.validation["validation_loss"].tolist() == [0.66, 0.50, 0.42, 0.43]


def test_training_curve_raises_on_a_nonfinite_loss_in_a_kept_step() -> None:
    log = _train_log()
    log.loc[2, "loss"] = np.nan
    with pytest.raises(RuntimeError, match="non-finite loss"):
        rp.training_curve("run", log, _validation_log(), smoothing_window=3, smoothing_min_periods=1)


def test_training_curve_raises_when_the_lowest_validation_loss_is_not_flagged_best() -> None:
    val = _validation_log()
    val["is_best"] = 0
    with pytest.raises(ValueError, match="is_best"):
        rp.training_curve("run", _train_log(), val, smoothing_window=3, smoothing_min_periods=1)


def test_training_curve_rejects_a_validation_log_without_the_untouched_pass() -> None:
    val = _validation_log().iloc[1:]
    with pytest.raises(ValueError, match="tasks_seen == 0"):
        rp.training_curve("run", _train_log(), val, smoothing_window=3, smoothing_min_periods=1)


def test_training_curve_rejects_a_minimum_period_above_the_window() -> None:
    with pytest.raises(ValueError, match="smoothing_min_periods"):
        rp.training_curve("run", _train_log(), _validation_log(), smoothing_window=3, smoothing_min_periods=4)


# --- finetune_training_curves ---------------------------------------------------------------------------------------
def _curves(second_step0: float = 0.66) -> list[rp.TrainingCurve]:
    first = rp.training_curve("1e-6", _train_log(), _validation_log(), smoothing_window=3, smoothing_min_periods=1)
    other_val = _validation_log((second_step0, 0.40, 0.41, 0.45))
    second = rp.training_curve("1e-5", _train_log(), other_val, smoothing_window=3, smoothing_min_periods=1)
    return [first, second]


def test_training_curves_figure_is_written_as_svg_only(tmp_path: Any) -> None:
    written = rp.finetune_training_curves(_curves(), str(tmp_path), anchor_model=FINETUNED, untouched_model=UNTOUCHED,
                                          smoothing_window=3)
    assert [p.rsplit(".", 1)[-1] for p in written] == ["svg"]
    assert (tmp_path / "finetune_training_curves.svg").stat().st_size > 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["finetune_training_curves.svg"]


def test_training_curves_refuse_runs_that_disagree_on_the_untouched_loss(tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="disagree"):
        rp.finetune_training_curves(_curves(second_step0=0.70), str(tmp_path), anchor_model=FINETUNED,
                                    untouched_model=UNTOUCHED, smoothing_window=3)


def test_training_curves_refuse_an_empty_run_list(tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="no run"):
        rp.finetune_training_curves([], str(tmp_path), anchor_model=FINETUNED, untouched_model=UNTOUCHED,
                                    smoothing_window=3)


# --- synthetic_test_metrics -----------------------------------------------------------------------------------------
def _draw(summaries: dict[str, pd.DataFrame], tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
          statistics: dict[str, str] = STATISTICS) -> Any:
    """Run the figure with ``save_figure`` replaced, so the drawn figure can be inspected."""
    captured: dict[str, Any] = {}

    def fake_save(fig: Any, out_dir: str, name: str, *, formats: Any = ("svg",), close: bool = True) -> list[str]:
        captured["fig"] = fig
        return []

    monkeypatch.setattr(style, "save_figure", fake_save)
    rp.synthetic_test_metrics(summaries, str(tmp_path), untouched_model=UNTOUCHED, finetuned_model=FINETUNED,
                              statistics=statistics, context_sizes=SIZES, ci_level=0.95)
    return captured["fig"]


def test_each_panel_reads_its_declared_statistic_and_ci(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    fig = _draw({"a": _both(0.5), "b": _both(0.7)}, tmp_path, monkeypatch)
    r2_ax, elpd_ax = fig.axes[0], fig.axes[1]
    untouched_r2 = [line for line in r2_ax.lines if line.get_label() == style.model_label(UNTOUCHED)][0]
    untouched_elpd = [line for line in elpd_ax.lines if line.get_label() == style.model_label(UNTOUCHED)][0]
    assert untouched_r2.get_ydata().tolist() == pytest.approx([1000.05, 1000.08, 1000.10])   # median + size / 100
    assert untouched_elpd.get_ydata().tolist() == pytest.approx([0.05, 0.08, 0.10])            # mean
    rc_r2 = [line for line in r2_ax.lines if "a" == line.get_label().rsplit(" ", 1)[-1]][0]
    assert rc_r2.get_ydata().tolist() == pytest.approx([1000.55, 1000.58, 1000.60])
    band = r2_ax.collections[1].get_paths()[0].vertices                                       # the finetuned band
    assert band[:, 1].min() == pytest.approx(999.0 + 0.55) and band[:, 1].max() == pytest.approx(1001.0 + 0.60)
    assert [t.get_text() for t in r2_ax.get_xticklabels()] == ["5", "8", "10"]


def test_pooled_all_rows_are_not_drawn(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    fig = _draw({"a": _both(0.5)}, tmp_path, monkeypatch)
    assert all(len(line.get_ydata()) == len(SIZES) for line in fig.axes[0].lines)


def test_untouched_rows_may_differ_in_wall_clock_time_only(tmp_path: Any) -> None:
    summaries = {"a": _both(0.5, untouched_fit_time=1.0), "b": _both(0.7, untouched_fit_time=9.0)}
    written = rp.synthetic_test_metrics(summaries, str(tmp_path), untouched_model=UNTOUCHED, finetuned_model=FINETUNED,
                                        statistics=STATISTICS, context_sizes=SIZES, ci_level=0.95)
    assert [p.rsplit(".", 1)[-1] for p in written] == ["svg"]


def test_untouched_rows_that_differ_raise(tmp_path: Any) -> None:
    other = _both(0.7)
    other.loc[(other["model"] == UNTOUCHED) & (other["metric"] == "r2") & (other["context_size"] == 5), "median"] = 3.0
    with pytest.raises(ValueError, match="differ from the first run"):
        rp.synthetic_test_metrics({"a": _both(0.5), "b": other}, str(tmp_path), untouched_model=UNTOUCHED,
                                  finetuned_model=FINETUNED, statistics=STATISTICS, context_sizes=SIZES, ci_level=0.95)


@pytest.mark.parametrize("bad", [{**STATISTICS, "r2": "mode"}, {k: v for k, v in STATISTICS.items() if k != "elpd"},
                                 {**STATISTICS, "extra": "mean"}])
def test_statistics_must_name_every_panel_with_a_known_statistic(bad: dict[str, str], tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="statistics must map"):
        rp.synthetic_test_metrics({"a": _both(0.5)}, str(tmp_path), untouched_model=UNTOUCHED,
                                  finetuned_model=FINETUNED, statistics=bad, context_sizes=SIZES, ci_level=0.95)


def test_a_context_size_missing_from_the_summary_raises(tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="context size"):
        rp.synthetic_test_metrics({"a": _both(0.5)}, str(tmp_path), untouched_model=UNTOUCHED,
                                  finetuned_model=FINETUNED, statistics=STATISTICS, context_sizes=[5, 8, 99],
                                  ci_level=0.95)
