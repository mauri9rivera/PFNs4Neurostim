"""Three-ground-truth audit of the synthetic drift benchmark (Hyp E, task-plan Step 16; intent ``docs/intent/synthetic-drift-benchmark.md``).

Pure diagnosis: every function returns computed estimates with bootstrap intervals; there is no margin, tie rule or
verdict (log 2026-11-25, "pure diagnosis"). The input is the ``origins`` and ``obs`` tables of a synthetic
``drift_forecast`` run; nothing is refit.

The question: the in-vivo pick regret is scored against each electrode's mean over a +-128-stimulation window around
T + 1 (``symmetric``), half of which lies inside the training context. On the synthetic data the same picks are also
scored against the window of only the future stimulations (``future``) and against the exact expected response at T + 1
(``true``). Per implant (``synth_<scenario>_<protocol>``) and model:

* :func:`regret_table` -- the mean regret under each ground truth, with a percentile bootstrap over draws (a draw is one
  channel), once on all origins where the ground truth is defined and once restricted to the origins where all three are
  defined (a missing future-window hit is not random with respect to the model), with each ground truth's share of
  defined picks;
* :func:`rank_agreement_table` -- Kendall tau between the model ranking under ``symmetric`` / ``future`` and under
  ``true``;
* :func:`contrast_table` -- the headline contrasts, TabPFN-2.5 + t against GP drift and GP forget, on the regret under
  each ground truth, the absolute error of the predicted mean against the truth and the expected CRPS (the last two as a
  fraction of each channel's truth range);
* :func:`error_by_steps_table` -- that error against the number of stimulations ahead of the origin.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from ..experiments.drift_forecast import bootstrap_mean_ci
from ..seeding import rng_for

__all__ = [
    "GROUND_TRUTHS",
    "HEADLINE_A",
    "HEADLINE_B",
    "split_implant",
    "regret_table",
    "rank_agreement_table",
    "contrast_table",
    "error_by_steps_table",
    "audit_tables",
]

#: Ground truth -> (regret column, "pick has a ground truth" column) of the ``origins`` table. ``symmetric`` is the in-vivo
#: window (``gt_window_stimulations`` either side of T + 1), ``future`` the stimulations T + 1 .. T +
#: ``gt_future_window_stimulations``, ``true`` the exact expected response at T + 1.
GROUND_TRUTHS: dict[str, tuple[str, str]] = {
    "symmetric": ("regret_rel", "pick_has_gt"),
    "future": ("regret_future", "future_has_gt"),
    "true": ("regret_true", "true_has_gt"),
}
#: The ground truth the rankings of the others are compared with.
REFERENCE_TRUTH: str = "true"
#: Headline contrast: ``HEADLINE_A`` against each of ``HEADLINE_B`` (not against ``gp_static``, which any time-aware row
#: beats under drift).
HEADLINE_A: str = "tabpfn_v2_5_t"
HEADLINE_B: tuple[str, ...] = ("gp_drift", "gp_forget")
#: Implant ids of the benchmark: ``synth_<scenario>_<protocol>``.
_IMPLANT_PREFIX: str = "synth_"
_SEED_NAME: str = "drift_synthetic_audit"


def split_implant(implant: str) -> tuple[str, str]:
    """Scenario and delivery protocol of a synthetic implant id ``synth_<scenario>_<protocol>``.

    Args:
        implant: E.g. ``'synth_swap_fast_sweeps'``.

    Returns:
        ``(scenario, protocol)``, e.g. ``('swap_fast', 'sweeps')``.

    Raises:
        ValueError: If the id does not have the form ``synth_<scenario>_<protocol>``.
    """
    body = implant[len(_IMPLANT_PREFIX):] if implant.startswith(_IMPLANT_PREFIX) else ""
    scenario, _, protocol = body.rpartition("_")
    if not scenario or not protocol:
        raise ValueError(f"{implant!r} is not a synthetic implant id of the form 'synth_<scenario>_<protocol>'")
    return scenario, protocol


def _check_columns(origins: pd.DataFrame) -> None:
    """Raise if ``origins`` lacks a ground-truth column (a run of the spinal dataset has none of them).

    Raises:
        ValueError: On a missing column.
    """
    missing = sorted({c for pair in GROUND_TRUTHS.values() for c in pair} - set(origins.columns))
    if missing:
        raise ValueError(f"origins lacks {missing}: not a synthetic drift-forecast run")


def _channel_means(df: pd.DataFrame, value: str) -> pd.Series:
    """Mean of ``value`` over each channel's rows (NaN skipped); channels with no defined value are dropped.

    Args:
        df: Rows with columns ``muscle`` and ``value``.
        value: Column to average.

    Returns:
        One value per muscle (index ``muscle``).
    """
    return df.groupby("muscle")[value].mean().dropna()


def regret_table(origins: pd.DataFrame, *, n_boot: int, ci_level: float, seed: int) -> pd.DataFrame:
    """Mean regret per implant, model and ground truth, with a bootstrap interval over draws.

    The estimate is the mean over draws (channels, equal weight) of each draw's mean regret over its origins, with the
    origins whose pick has no ground truth left out of that draw's mean. ``restricted`` rows use only the origins at which
    the model's pick has all three ground truths.

    Args:
        origins: ``origins`` table of a synthetic run.
        n_boot: Bootstrap resamples.
        ci_level: Interval coverage in (0, 1).
        seed: Base seed of the bootstrap generators.

    Returns:
        One row per (implant, model, ground truth, restricted) with ``scenario``, ``protocol``, ``n_draws`` (channels with a
        defined value), ``mean_regret``, ``ci_low``, ``ci_high``, ``ci_level``, ``n_boot`` and ``has_gt_rate`` (share of the
        implant's origin rows of that model whose pick has the ground truth; for ``restricted`` rows, the share with all
        three).

    Raises:
        ValueError: If a ground-truth column is missing.
    """
    _check_columns(origins)
    common = np.logical_and.reduce([origins[has].to_numpy(bool) for _, has in GROUND_TRUTHS.values()])   # [R]
    rows = []
    for (implant, model), grp in origins.assign(_common=common).groupby(["implant", "model"], sort=False):
        scenario, protocol = split_implant(implant)
        for truth, (regret, has) in GROUND_TRUTHS.items():
            for restricted in (False, True):
                used = grp[grp["_common"]] if restricted else grp[grp[has].astype(bool)]
                per_draw = _channel_means(used, regret)
                if per_draw.empty:
                    continue
                low, high = bootstrap_mean_ci(per_draw.to_numpy(float), n_boot, ci_level,
                                              rng_for(_SEED_NAME, "regret", implant, model, truth, restricted,
                                                      base_seed=seed))
                rows.append({"implant": implant, "scenario": scenario, "protocol": protocol, "model": model,
                             "ground_truth": truth, "restricted": restricted, "n_draws": int(per_draw.size),
                             "mean_regret": float(per_draw.mean()), "ci_low": low, "ci_high": high,
                             "ci_level": ci_level, "n_boot": n_boot, "has_gt_rate": float(len(used) / len(grp))})
    return pd.DataFrame(rows)


def rank_agreement_table(regret: pd.DataFrame, *, reference: str = REFERENCE_TRUTH) -> pd.DataFrame:
    """Kendall tau between the model ranking under each other ground truth and under ``reference``.

    The ranking is by the mean regret of :func:`regret_table` (lower is better), over the models of the implant.

    Args:
        regret: Output of :func:`regret_table`.
        reference: Ground truth the others are compared with.

    Returns:
        One row per (implant, restricted, other ground truth) with ``n_models`` and ``kendall_tau`` (NaN if either ranking
        is constant, or only one model is present).
    """
    rows = []
    for (implant, restricted), grp in regret.groupby(["implant", "restricted"], sort=False):
        piv = grp.pivot(index="model", columns="ground_truth", values="mean_regret")      # [M, 3]
        if reference not in piv:
            continue
        for truth in (t for t in GROUND_TRUTHS if t != reference and t in piv):
            both = piv[[truth, reference]].dropna()
            tau = float(kendalltau(both[truth], both[reference])[0]) if len(both) > 1 else float("nan")
            scenario, protocol = split_implant(implant)
            rows.append({"implant": implant, "scenario": scenario, "protocol": protocol, "restricted": restricted,
                         "ground_truth": truth, "reference": reference, "n_models": int(len(both)),
                         "kendall_tau": tau})
    return pd.DataFrame(rows)


def range_normalised_errors(obs: pd.DataFrame) -> pd.DataFrame:
    """``obs`` with ``err_per_range`` (signed), ``abs_err_per_range`` and ``exp_crps_per_range`` added.

    The errors are ``mean - mu`` and its absolute value, the expected CRPS as stored, each divided by the channel's truth
    range (max - min of ``mu`` over its targets), so draws of very different amplitude weigh alike.

    Args:
        obs: ``obs`` table of a synthetic run (columns ``implant``, ``muscle``, ``mu``, ``mean_err``, ``exp_crps``).

    Returns:
        A copy of ``obs`` with the three columns.

    Raises:
        RuntimeError: If a channel's truth has no range over its targets.
    """
    g = obs.groupby(["implant", "muscle"], sort=False)["mu"]
    span = g.transform("max") - g.transform("min")                                         # [R]
    if (span <= 0).any():
        raise RuntimeError("a channel's truth is constant over its targets: errors cannot be taken per truth range")
    return obs.assign(err_per_range=obs["mean_err"] / span, abs_err_per_range=obs["mean_err"].abs() / span,
                      exp_crps_per_range=obs["exp_crps"] / span)


def _paired_channel_diffs(frame: pd.DataFrame, value: str, keys: Sequence[str], a: str, b: str) -> pd.Series:
    """Per channel, the mean over the paired rows of ``value`` of model ``a`` minus that of model ``b``.

    Args:
        frame: Rows with ``model``, ``muscle``, ``value`` and the pairing ``keys`` (e.g. ``origin``).
        value: Column compared.
        keys: Columns identifying one row of one channel, shared by the two models (rows without a partner or with a
            missing value in either model are left out).
        a: First model.
        b: Second model.

    Returns:
        ``a - b`` per muscle (channels with no pair are dropped).
    """
    wide = frame[frame["model"].isin([a, b])].pivot_table(index=["muscle", *keys], columns="model", values=value,
                                                          aggfunc="first").dropna()
    return (wide[a] - wide[b]).groupby("muscle").mean()


def contrast_table(
    origins: pd.DataFrame,
    obs: pd.DataFrame,
    *,
    n_boot: int,
    ci_level: float,
    seed: int,
    a: str = HEADLINE_A,
    bs: Sequence[str] = HEADLINE_B,
) -> pd.DataFrame:
    """Headline contrasts ``a - b`` per implant: regret under each ground truth, absolute error and expected CRPS.

    Each contrast is paired: per draw, the mean over origins (regret) or targets (the other two) of the model-``a`` value
    minus the model-``b`` value, then the mean over draws with a percentile bootstrap over draws. Negative = ``a`` is
    better. A contrast whose models were not run is left out.

    Args:
        origins: ``origins`` table of a synthetic run.
        obs: ``obs`` table of a synthetic run.
        n_boot: Bootstrap resamples.
        ci_level: Interval coverage in (0, 1).
        seed: Base seed of the bootstrap generators.
        a: First model of every contrast.
        bs: Second models.

    Returns:
        One row per (implant, ``b``, metric) with ``a``, ``scenario``, ``protocol``, ``n_draws``, ``mean_diff``, ``ci_low``,
        ``ci_high``, ``ci_level`` and ``n_boot``. Metrics: ``regret_symmetric``, ``regret_future``, ``regret_true``,
        ``abs_err_per_range`` and ``exp_crps_per_range``.

    Raises:
        ValueError: If a ground-truth column is missing.
    """
    _check_columns(origins)
    errors = range_normalised_errors(obs)
    metrics = [(f"regret_{truth}", origins, regret, ["origin"]) for truth, (regret, _) in GROUND_TRUTHS.items()]
    metrics += [(m, errors, m, ["origin", "j"]) for m in ("abs_err_per_range", "exp_crps_per_range")]
    models = set(origins["model"])
    rows = []
    for implant in dict.fromkeys(origins["implant"]):
        scenario, protocol = split_implant(implant)
        for b in (b for b in bs if {a, b} <= models):
            for name, frame, value, keys in metrics:
                diffs = _paired_channel_diffs(frame[frame["implant"] == implant], value, keys, a, b)
                if diffs.empty:
                    continue
                low, high = bootstrap_mean_ci(diffs.to_numpy(float), n_boot, ci_level,
                                              rng_for(_SEED_NAME, "contrast", implant, a, b, name, base_seed=seed))
                rows.append({"implant": implant, "scenario": scenario, "protocol": protocol, "a": a, "b": b,
                             "metric": name, "n_draws": int(diffs.size), "mean_diff": float(diffs.mean()),
                             "ci_low": low, "ci_high": high, "ci_level": ci_level, "n_boot": n_boot})
    return pd.DataFrame(rows)


def error_by_steps_table(obs: pd.DataFrame) -> pd.DataFrame:
    """Error of the predicted mean against the truth, by number of stimulations ahead of the origin.

    Per channel, the mean over origins of the signed and absolute error per truth range at each ``steps_ahead``; then the
    mean and the standard error over channels (draws).

    Args:
        obs: ``obs`` table of a synthetic run.

    Returns:
        One row per (implant, model, ``steps_ahead``) with ``scenario``, ``protocol``, ``n_draws``, and ``mean`` / ``se`` of
        ``err_per_range`` and ``abs_err_per_range`` (columns ``err_mean``, ``err_se``, ``abs_err_mean``, ``abs_err_se``).
    """
    errors = range_normalised_errors(obs)
    per_channel = errors.groupby(["implant", "muscle", "model", "steps_ahead"], sort=False)[
        ["err_per_range", "abs_err_per_range"]].mean()
    agg = per_channel.groupby(["implant", "model", "steps_ahead"], sort=False).agg(
        n_draws=("err_per_range", "size"), err_mean=("err_per_range", "mean"), err_se=("err_per_range", "sem"),
        abs_err_mean=("abs_err_per_range", "mean"), abs_err_se=("abs_err_per_range", "sem")).reset_index()
    split = agg["implant"].map(split_implant)
    return agg.assign(scenario=[s for s, _ in split], protocol=[p for _, p in split])


def audit_tables(
    origins: pd.DataFrame, obs: pd.DataFrame, *, n_boot: int, ci_level: float, seed: int
) -> Mapping[str, pd.DataFrame]:
    """Every audit table of a synthetic run.

    Args:
        origins: ``origins`` table.
        obs: ``obs`` table.
        n_boot: Bootstrap resamples.
        ci_level: Interval coverage in (0, 1).
        seed: Base seed of the bootstrap generators.

    Returns:
        ``audit_regret``, ``audit_rank_agreement``, ``audit_contrasts`` and ``audit_error_by_steps``.
    """
    regret = regret_table(origins, n_boot=n_boot, ci_level=ci_level, seed=seed)
    return {
        "audit_regret": regret,
        "audit_rank_agreement": rank_agreement_table(regret),
        "audit_contrasts": contrast_table(origins, obs, n_boot=n_boot, ci_level=ci_level, seed=seed),
        "audit_error_by_steps": error_by_steps_table(obs),
    }
