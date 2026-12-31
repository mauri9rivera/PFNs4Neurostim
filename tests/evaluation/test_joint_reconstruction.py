"""Joint-unit scoring (finetuning plan Step 13, 2026-12-13): one fit over every task, each task scored like a per-task row."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pytest
from scipy import stats

from pfns4neurostim.data.bed_tasks import ReconTask
from pfns4neurostim.evaluation import reconstruction as rc
from pfns4neurostim.evaluation.joint_reconstruction import fit_and_score_joint
from pfns4neurostim.evaluation.predictive_density import heldout_trials


class FakeJoint:
    """A joint engine stand-in: curve k predicts the mean / SD of its own observed y; Gaussian log density."""

    raw_y = True

    def __init__(self, **kwargs: Any) -> None:
        self.X: list[np.ndarray] = []
        self.y: list[np.ndarray] = []
        self.seed: int | None = None

    def fit(self, X_list: Sequence[np.ndarray], y_list: Sequence[np.ndarray], seed: int) -> None:
        self.X = [np.asarray(x, dtype=float).copy() for x in X_list]
        self.y = [np.asarray(y, dtype=float).copy() for y in y_list]
        self.seed = int(seed)

    def predict(self, k: int, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = np.asarray(X).shape[0]
        return np.full(n, self.y[k].mean()), np.full(n, self.y[k].std() + 0.1)

    def log_density(self, k: int, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        mean, std = self.predict(k, X)
        return stats.norm.logpdf(np.asarray(y, dtype=float), mean, std)

    def fit_diagnostics(self) -> dict[str, float]:
        return {"hb_max_rhat": 1.0, "hb_converged": 1.0}


def _tasks(n_tasks: int = 3, n_sites: int = 12) -> list[ReconTask]:
    out = []
    for k in range(n_tasks):
        x = np.linspace(10.0, 100.0, n_sites)                              # [S]
        trials = tuple(np.array([1.0 + k + 5.0 / (1.0 + np.exp(-(v - 55.0) / 8.0))]) for v in x)
        out.append(ReconTask(task_id=f"toy/t{k}", dataset="toy", axes=("intensity",), X_sites=x[:, None],
                             trials=trials))
    return out


def _seq(task: ReconTask, sites: Sequence[int]) -> rc.QuerySequence:
    return rc.QuerySequence(kind="active", n_init=2, site_indices=list(sites), trial_indices=[0] * len(sites),
                            values=[float(task.trials[s][0]) for s in sites], pool_indices=list(sites))


def test_joint_fit_sees_each_tasks_prefix_and_scores_like_a_per_task_row() -> None:
    tasks = _tasks()
    splits = [rc.split_task(t, 0.0, 7) for t in tasks]
    orders = ([0, 5, 11, 3, 7], [2, 9, 4, 1, 10], [6, 0, 8, 11, 2])
    seqs = [_seq(t, o) for t, o in zip(tasks, orders)]
    eng = FakeJoint()
    rows, trials, diag = fit_and_score_joint(eng, tasks, splits, seqs, 4, 11, ["rmse_norm", "r2", "sigma_spearman"], 3)
    assert eng.seed == 11 and len(rows) == len(trials) == 3 and diag["hb_converged"] == 1.0
    for k, (task, split, seq) in enumerate(zip(tasks, splits, seqs)):
        np.testing.assert_allclose(eng.y[k], seq.values[:4])               # curve k = task k, its first t queries
        np.testing.assert_allclose(eng.X[k], rc.unit_sites(task)[seq.site_indices[:4]])
        eval_sites, parts = rc.eval_batch(split, np.asarray(seq.site_indices[:4]))
        mean, std = eng.predict(k, rc.unit_sites(task)[eval_sites])
        ref = rc.score_prefix(task.targets(), eval_sites, parts, mean, std, 4, ["rmse_norm", "r2", "sigma_spearman"], 3)
        assert {key: rows[k][key] for key in ref} == pytest.approx(ref, nan_ok=True)
        assert rows[k]["task_id"] == task.task_id and rows[k]["diag_hb_max_rhat"] == 1.0
        assert rows[k]["target_range"] == pytest.approx(float(np.ptp(task.targets())))
        h_sites, h_values = heldout_trials(task, seq, 4)
        np.testing.assert_array_equal(trials[k]["site"], h_sites)
        np.testing.assert_allclose(trials[k]["value"], h_values)
        assert trials[k]["trial"].shape == h_sites.shape and (trials[k]["trial"] == 0).all()
        np.testing.assert_allclose(trials[k]["lpd"], eng.log_density(k, rc.unit_sites(task)[h_sites], h_values))
        assert not set(seq.site_indices[:4]) & set(h_sites.tolist())        # out of sample only


def test_joint_scoring_rejects_inconsistent_inputs() -> None:
    tasks = _tasks(2)
    splits = [rc.split_task(t, 0.0, 7) for t in tasks]
    seqs = [_seq(t, [0, 1, 2]) for t in tasks]
    with pytest.raises(ValueError, match="prefix"):
        fit_and_score_joint(FakeJoint(), tasks, splits, seqs, 4, 0, ["rmse_norm"], 3)
    with pytest.raises(ValueError):
        fit_and_score_joint(FakeJoint(), tasks, splits[:1], seqs, 2, 0, ["rmse_norm"], 3)
    with pytest.raises(KeyError):
        fit_and_score_joint(FakeJoint(), tasks, splits, seqs, 2, 0, ["nll"], 3)


def test_score_prefix_is_the_scoring_step_of_reconstruct() -> None:
    """The extracted scoring step leaves the per-task readouts unchanged."""
    task = _tasks(1)[0]
    split = rc.split_task(task, 0.0, 7)
    seq = _seq(task, [0, 5, 11, 3, 7, 9])

    class Mean:
        def fit(self, X: np.ndarray, y: np.ndarray) -> None:
            self.m, self.s = float(np.mean(y)), float(np.std(y)) + 0.1

        def predict_marginals(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            x = np.asarray(X)[:, 0]
            return self.m + 0.01 * x, np.full(x.shape, self.s) + x

    rows = rc.reconstruct(task, split, seq, Mean(), online_y="none", readouts=["rmse_norm", "r2", "sigma_spearman"],
                          min_sites=3)
    targets, X = task.targets(), rc.unit_sites(task)
    for row in rows:
        t = row["n_queries"]
        y = np.asarray(seq.values[:t])
        eval_sites, parts = rc.eval_batch(split, np.asarray(seq.site_indices[:t]))
        x = X[eval_sites][:, 0]
        mean, std = y.mean() + 0.01 * x, np.full(x.shape, y.std() + 0.1) + x
        for set_name, sl in parts.items():
            yt = targets[eval_sites[sl]]
            if yt.size:
                assert row[f"rmse_norm_{set_name}"] == pytest.approx(np.sqrt(np.mean((mean[sl] - yt) ** 2))
                                                                     / np.ptp(targets))


class FakeJointWithRhat(FakeJoint):
    """FakeJoint with scored R-hats: task 0 converged, task 1 one held-out trial above the limit."""

    params = {"rhat_max": 1.01}

    def scored_rhat(self, k: int, X: np.ndarray, y: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        n = np.asarray(X).shape[0]
        r = np.full(n, 1.001)
        if k == 1 and y is not None:
            r[0] = 1.05
        return r, r


def test_scored_convergence_flag_is_per_task_on_the_scored_rhat() -> None:
    tasks = _tasks()
    splits = [rc.split_task(t, 0.0, 7) for t in tasks]
    seqs = [_seq(t, o) for t, o in zip(tasks, ([0, 5, 11, 3, 7], [2, 9, 4, 1, 10], [6, 0, 8, 11, 2]))]
    rows, _, _ = fit_and_score_joint(FakeJointWithRhat(), tasks, splits, seqs, 4, 11, ["rmse_norm", "r2"], 3)
    flags = [r[f"{rc.DIAGNOSTIC_PREFIX}hb_scored_converged"] for r in rows]
    assert flags == [1.0, 0.0, 1.0]
