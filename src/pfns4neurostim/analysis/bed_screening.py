"""Descriptive screening of a BED dataset (views D1, D3-D9 of the screening plan), on a :class:`BedTrials` table.

Every function is pure (table in, tidy ``DataFrame`` out) so the figures in
``visualization/bed_screening.py`` can be rebuilt from the saved tables alone (``--replot``). Nothing here
fits a surrogate: the screening runs before any model reads the data.

Views (plan: ``.research_assistant/docs/ideas/bed-dataset-screening-views.md``):

* D1 :func:`coverage` - declared vs filled grid cells and repetitions per cell, per subject and condition.
* D3 :func:`marginal_curves` - response along each metric axis, averaged over the other axes; and
  :func:`population_curves` - the subject-averaged curve along the first axis, per condition and per channel.
* D4 / D5 :func:`pair_surfaces` - mean response over each pair of metric axes (heatmap / interaction lines);
  :func:`d5_row_subjects` - the subject drawn in each row of D5 when it has one row per level of an axis.
* D6 :func:`site_stats`, :func:`mean_sd_slopes` - per-site mean and SD; slope of log SD on log mean
  (about 1 for multiplicative noise, which decides the outcome transform).
* D7 :func:`order_residuals`, :func:`order_trend` - within-site residual vs delivery order.
* D8 :func:`reliability` - split-half reliability (``data.ground_truth``) and bias-corrected SNR
  (``data.snr.bias_corrected_snr``) per subject; :func:`reliability_population` - their distribution over
  subjects per (condition, channel), the level the figure reports (user, 2026-11-25). Stated, never gated.
* D9 :func:`channel_agreement` - Spearman correlation between the site-mean maps of two channels.

D2 (raw trace gallery) needs waveforms, which no loader carries yet; it waits on the first NINDS TMS file read
(its reader keeps the sweeps, so the hook belongs there once the window and time origin are validated).

Statuses are explicit: a quantity that cannot be computed is NaN **with** a ``status`` column saying why.
"""
from __future__ import annotations

import itertools
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..data.external.schema import KEY_COLUMNS, BedTrials
from ..data.ground_truth import split_half_reliability
from ..data.snr import bias_corrected_snr
from ..seeding import rng_for

__all__ = [
    "channel_agreement", "coverage", "d5_row_subjects", "marginal_curves", "mean_sd_slopes", "order_residuals",
    "order_trend",
    "pair_surfaces", "population_curves", "reliability", "reliability_population", "screening_summary", "site_stats",
    "split_columns", "task_curves",
]

_GROUP: list[str] = list(KEY_COLUMNS)


def site_stats(bt: BedTrials) -> pd.DataFrame:
    """Per-site trial count, mean and SD.

    Args:
        bt: Trial table.

    Returns:
        One row per site: site columns, ``n``, ``mean``, ``sd`` (ddof 1; NaN when ``n == 1``, flagged by ``n``).
    """
    g = bt.trials.groupby(bt.site_columns, sort=True)["response"]
    out = g.agg(n="size", mean="mean", sd=lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else np.nan)
    return out.reset_index()


def coverage(bt: BedTrials) -> pd.DataFrame:
    """D1: declared vs filled grid cells, and repetitions per cell, per subject and condition.

    The declared grid is the product of each metric axis's declared levels; an axis that declares none counts
    the levels observed **within that (subject, condition)** (rats may have different amplitude grids). A cell is
    filled when any channel has at least one trial there. The product assumes a factorial design: for a
    non-factorial one (e.g. contact positions that are not a full segment x laterality grid) the filled fraction
    reads low by design, not by missing data.

    Args:
        bt: Trial table.

    Returns:
        One row per (subject, condition): ``n_declared``, ``n_filled``, ``filled_fraction``, ``n_channels``,
        ``reps_min``, ``reps_median``, ``reps_max`` (trials per site, over sites and channels).
    """
    st = site_stats(bt)
    rows: list[dict[str, Any]] = []
    for (subj, cond), sub in st.groupby(["subject", "condition"], sort=True):
        n_declared = int(np.prod([len(bt.axis(a).levels) if bt.axis(a).levels is not None else sub[a].nunique()
                                  for a in bt.axis_names]))
        filled = len(sub.drop_duplicates(subset=bt.axis_names))
        rows.append({"subject": subj, "condition": cond, "n_declared": n_declared, "n_filled": filled,
                     "filled_fraction": filled / n_declared, "n_channels": int(sub["channel"].nunique()),
                     "reps_min": int(sub["n"].min()), "reps_median": float(sub["n"].median()),
                     "reps_max": int(sub["n"].max())})
    return pd.DataFrame(rows)


def marginal_curves(bt: BedTrials) -> pd.DataFrame:
    """D3: mean response at each level of each metric axis, over all trials at that level.

    Args:
        bt: Trial table.

    Returns:
        Long table: ``subject, condition, channel, axis, level, mean, sd, n``.
    """
    parts: list[pd.DataFrame] = []
    for a in bt.axis_names:
        g = bt.trials.groupby([*_GROUP, a], sort=True)["response"]
        df = g.agg(mean="mean", sd=lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else np.nan, n="size")
        df = df.reset_index().rename(columns={a: "level"})
        df.insert(3, "axis", a)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def population_curves(bt: BedTrials, max_grid_points: int, min_subject_fraction: float) -> pd.DataFrame:
    """D3 category columns: the subject-averaged response curve along the first metric axis.

    Each subject's curve (its mean response per level of the first axis, averaged over the other axes) is
    interpolated linearly onto one common grid and averaged over subjects, every subject weighted equally; a subject
    contributes only inside its own level range (no extrapolation). The grid is the pooled levels when there are at
    most ``max_grid_points`` of them (then interpolation is the identity), else that many evenly spaced points
    (hbMEP: every rat has its own amplitude steps). A grid point is kept only where at least ``min_subject_fraction``
    of the curve's subjects contribute, so the tail is not one animal's curve. Two groupings are returned, per channel:

    * ``by = "condition"``: one curve per (channel, condition);
    * ``by = "channel"``: one curve per channel over every condition, each scaled by its own largest value, so
      channels with different units can share an axis (``relative`` column).

    Args:
        bt: Trial table.
        max_grid_points: Largest common grid.
        min_subject_fraction: Smallest fraction of a curve's subjects a kept grid point needs.

    Returns:
        Long table: ``by, channel, category, level, mean, relative, n_subjects``.
    """
    axis = bt.axis_names[0]
    df = bt.trials
    pooled = np.sort(df[axis].unique())
    grid = pooled if len(pooled) <= max_grid_points else np.linspace(pooled[0], pooled[-1], int(max_grid_points))
    per_subject = df.groupby(["subject", "condition", "channel", axis], sort=True)["response"].mean().reset_index()

    def average(part: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        curves = []
        for _, g in part.groupby(["subject", "condition"], sort=True):
            g = g.groupby(axis)["response"].mean()
            x, y = g.index.to_numpy(dtype=np.float64), g.to_numpy(dtype=np.float64)
            c = np.interp(grid, x, y)                                                  # [G]
            c[(grid < x.min()) | (grid > x.max())] = np.nan
            curves.append(c)
        stack = np.vstack(curves)                                                      # [S, G]
        n = np.isfinite(stack).sum(axis=0)                                             # [G]
        n = np.where(n >= min_subject_fraction * len(curves), n, 0)                    # [G] thin tail dropped
        with np.errstate(invalid="ignore"):
            mean = np.where(n > 0, np.nansum(stack, axis=0) / np.maximum(np.isfinite(stack).sum(axis=0), 1), np.nan)
        return mean, n

    rows: list[dict[str, Any]] = []
    for ch, part in per_subject.groupby("channel", sort=True):
        for cond, sub in part.groupby("condition", sort=True):
            mean, n = average(sub)
            rows += [{"by": "condition", "channel": ch, "category": cond, "level": float(x), "mean": float(m),
                      "relative": np.nan, "n_subjects": int(k)} for x, m, k in zip(grid, mean, n) if k > 0]
        mean, n = average(part)
        top = np.nanmax(np.abs(mean)) if np.isfinite(mean).any() else np.nan
        rows += [{"by": "channel", "channel": ch, "category": ch, "level": float(x), "mean": float(m),
                  "relative": float(m / top) if top and np.isfinite(top) else np.nan, "n_subjects": int(k)}
                 for x, m, k in zip(grid, mean, n) if k > 0]
    return pd.DataFrame(rows, columns=["by", "channel", "category", "level", "mean", "relative", "n_subjects"])


def split_columns(split_by: Sequence[str | Mapping[str, Any]]) -> list[str]:
    """Column names of a ``d3_split_by`` declaration (each entry a column name or a mapping with ``column``)."""
    return [str(e) if isinstance(e, str) else str(e["column"]) for e in split_by]


def _slug(text: str) -> str:
    """File-name-safe form of ``text``: runs of anything but letters and digits become one underscore (case kept)."""
    return re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_")


def _part_name(entry: str | Mapping[str, Any], value: Any) -> str:
    """Name of one split value: ``names`` lookup, else ``format``, else ``{:g}`` for a number, else its slug."""
    spec: Mapping[str, Any] = {} if isinstance(entry, str) else entry
    names = spec.get("names") or {}
    if not isinstance(value, str):
        for key, name in names.items():
            if float(key) == float(value):
                return str(name)
        return str(spec.get("format", "{:g}")).format(float(value))
    if value in names:
        return str(names[value])
    return str(spec.get("format", "{}")).format(value.lower())


def task_curves(bt: BedTrials, split_by: Sequence[str | Mapping[str, Any]]) -> pd.DataFrame:
    """D3 by task: the mean response along the first metric axis within each task of a split.

    A task is one combination of the ``split_by`` columns that occurs in the data (each a metric axis or
    ``condition``). Its curve is the mean response at each level of the first axis, per (subject, condition, channel),
    over every trial of the task, so an axis that is neither split nor first is averaged over (the loader's one
    pulse per cell then makes a fully split table the raw trials).

    Args:
        bt: Trial table.
        split_by: Entries, each a column name or ``{column, names, format}``: ``names`` maps a column value to a
            word (``{0: med, 1: lat}``), ``format`` is a ``str.format`` template of a numeric value (``"C{:g}"``);
            without either, a number reads ``{:g}`` and a string is lower-cased (the task name is then slugged for the file name).

    Returns:
        Long table: ``task`` (file-name slug, parts joined by ``_``), ``task_label`` (parts joined by a space),
        ``subject, condition, channel, level, mean, sd, n``; ``level`` is the first axis.

    Raises:
        ValueError: If ``split_by`` is empty, names an unknown column or the first axis, or two tasks share a name.
    """
    cols = split_columns(split_by)
    first = bt.axis_names[0]
    unknown = [c for c in cols if c not in ("condition", *bt.axis_names)]
    if not cols or unknown or first in cols:
        raise ValueError(f"d3_split_by {cols}: need at least one column of {['condition', *bt.axis_names[1:]]} "
                         f"(not the first axis {first!r}); unknown {unknown}.")
    parts: list[pd.DataFrame] = []
    seen: dict[str, tuple[Any, ...]] = {}
    for values, sub in bt.trials.groupby(cols, sort=True):
        values = values if isinstance(values, tuple) else (values,)
        names = [_part_name(e, v) for e, v in zip(split_by, values)]
        task = "_".join(_slug(n) for n in names)
        if seen.setdefault(task, values) != values:
            raise ValueError(f"d3_split_by: tasks {seen[task]} and {values} both name themselves {task!r}.")
        g = sub.groupby(_GROUP + [first], sort=True)["response"]
        df = g.agg(mean="mean", sd=lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else np.nan, n="size")
        df = df.reset_index().rename(columns={first: "level"})
        df.insert(0, "task_label", " ".join(names))
        df.insert(0, "task", task)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def pair_surfaces(bt: BedTrials) -> pd.DataFrame:
    """D4 / D5: mean response over each pair of metric axes, averaged over the remaining axes.

    Args:
        bt: Trial table.

    Returns:
        Long table: ``subject, condition, channel, axis_a, axis_b, level_a, level_b, mean, n``; empty (with
        those columns) when the table has fewer than two metric axes.
    """
    cols = [*_GROUP, "axis_a", "axis_b", "level_a", "level_b", "mean", "n"]
    parts: list[pd.DataFrame] = []
    for a, b in itertools.combinations(bt.axis_names, 2):
        g = bt.trials.groupby([*_GROUP, a, b], sort=True)["response"].agg(mean="mean", n="size").reset_index()
        g = g.rename(columns={a: "level_a", b: "level_b"})
        g["axis_a"], g["axis_b"] = a, b
        parts.append(g[cols])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def d5_row_subjects(site: pd.DataFrame, row_axis: str, condition: str, channel: str,
                    focus_subject: str) -> list[tuple[float, str]]:
    """The subject drawn in each row of D5 when the figure has one row per level of ``row_axis``.

    An axis that varies between subjects only (SPARC 9's stimulation frequency: one frequency per session) cannot be
    shown for the focus subject alone, so every row gets its own subject by the declared rule of the focus: the focus
    subject if it has the level, else the first subject in sorted order that has it (never chosen from responses).

    Args:
        site: Output of :func:`site_stats`.
        row_axis: Metric axis whose levels become the rows.
        condition: Focus condition (rows use only subjects with data there).
        channel: Focus channel.
        focus_subject: The focus subject.

    Returns:
        ``[(level, subject), ...]`` sorted by level.

    Raises:
        KeyError: If ``row_axis`` is not a column of ``site``.
        ValueError: If no site has data for the condition and channel.
    """
    if row_axis not in site.columns:
        raise KeyError(f"d5_row_axis {row_axis!r} is not a metric axis; site_stats columns are {list(site.columns)}.")
    d = site[(site["condition"] == condition) & (site["channel"] == channel)]
    if d.empty:
        raise ValueError(f"No site for condition {condition!r}, channel {channel!r}.")
    rows: list[tuple[float, str]] = []
    for level in sorted(d[row_axis].unique()):
        subjects = sorted(d.loc[d[row_axis] == level, "subject"].unique())
        rows.append((float(level), focus_subject if focus_subject in subjects else subjects[0]))
    return rows


def mean_sd_slopes(site: pd.DataFrame, min_sites: int) -> pd.DataFrame:
    """D6: slope of log SD on log mean across sites, per channel.

    Args:
        site: Output of :func:`site_stats`.
        min_sites: Fewest usable sites (``n >= 2``, positive mean and SD) for a slope.

    Returns:
        One row per (subject, condition, channel): ``slope``, ``n_sites``, ``status``.
    """
    rows: list[dict[str, Any]] = []
    for key, sub in site.groupby(_GROUP, sort=True):
        ok = sub[(sub["n"] >= 2) & (sub["mean"] > 0) & (sub["sd"] > 0)]
        row = dict(zip(_GROUP, key), slope=np.nan, n_sites=int(len(ok)), status="ok")
        if len(ok) < min_sites:
            row["status"] = "too_few_sites"
        else:
            row["slope"] = float(np.polyfit(np.log(ok["mean"]), np.log(ok["sd"]), 1)[0])
        rows.append(row)
    return pd.DataFrame(rows)


def order_residuals(bt: BedTrials) -> pd.DataFrame:
    """D7 points: each trial's residual from its site mean, against delivery order.

    Sites with one trial are left out: their residual is 0 by construction and would pull a trend toward 0.

    Args:
        bt: Trial table.

    Returns:
        ``subject, condition, channel, order, residual`` for trials with a known order at sites with >= 2 trials
        (may be empty).
    """
    df = bt.trials.copy()
    g = df.groupby(bt.site_columns)["response"]
    df["residual"] = df["response"] - g.transform("mean")
    df = df[np.isfinite(df["order"].to_numpy(dtype=np.float64)) & (g.transform("size") >= 2).to_numpy()]
    return df[[*_GROUP, "order", "residual"]].reset_index(drop=True)


def order_trend(bt: BedTrials, min_trials: int) -> pd.DataFrame:
    """D7 summary: Spearman correlation of residual with delivery order, and the share of residual variance a
    linear trend in order explains.

    Args:
        bt: Trial table.
        min_trials: Fewest trials with a known order for a trend.

    Returns:
        One row per (subject, condition, channel): ``spearman``, ``trend_r2``, ``n``, ``status``
        (``'no_order'`` when the dataset records no delivery order, ``'single_trial_sites'`` when it does but no
        site is repeated, ``'too_few_trials'`` below ``min_trials``).
    """
    pts = order_residuals(bt)
    rows: list[dict[str, Any]] = []
    for key, grp in bt.trials.groupby(_GROUP, sort=True):
        sub = pts[(pts["subject"] == key[0]) & (pts["condition"] == key[1]) & (pts["channel"] == key[2])]
        row = dict(zip(_GROUP, key), spearman=np.nan, trend_r2=np.nan, n=int(len(sub)), status="ok")
        if not np.isfinite(grp["order"].to_numpy(dtype=np.float64)).any():
            row["status"] = "no_order"
        elif sub.empty:
            row["status"] = "single_trial_sites"
        elif len(sub) < min_trials or sub["order"].nunique() < 2 or sub["residual"].std() == 0:
            row["status"] = "too_few_trials"
        else:
            row["spearman"] = float(stats.spearmanr(sub["order"], sub["residual"])[0])
            row["trend_r2"] = float(np.corrcoef(sub["order"], sub["residual"])[0, 1] ** 2)
        rows.append(row)
    return pd.DataFrame(rows)


def reliability(bt: BedTrials, n_splits: int, min_repeated_fraction: float, base_seed: int) -> pd.DataFrame:
    """D8: split-half reliability and bias-corrected SNR per channel (stated, not gated).

    Args:
        bt: Trial table.
        n_splits: Split draws for the split-half estimate.
        min_repeated_fraction: Fraction of sites with >= 2 trials below which SNR is "not applicable".
        base_seed: Seed; each channel draws from ``rng_for(source, subject, condition, channel)``.

    Returns:
        One row per (subject, condition, channel): ``r_half``, ``spearman_brown``, ``reliability_status``,
        ``snr_db``, ``snr_signal``, ``snr_noise``, ``repeated_fraction``, ``snr_status``.
    """
    rows: list[dict[str, Any]] = []
    for key, _ in bt.trials.groupby(_GROUP, sort=True):
        _, Y = bt.trial_bank(*key)                                       # [N, R]
        row = dict(zip(_GROUP, key), r_half=np.nan, spearman_brown=np.nan, reliability_status="ok")
        rng = rng_for("bed_screening", bt.source_id, *key, base_seed=base_seed)
        try:
            rel = split_half_reliability(Y, rng, n_splits=n_splits)
            row["r_half"], row["spearman_brown"] = rel["r_half"], rel["spearman_brown"]
        except RuntimeError as exc:                                      # status recorded, never silent
            row["reliability_status"] = f"not_applicable: {exc}"
        snr = bias_corrected_snr(Y, min_repeated_fraction)
        row.update(snr_db=snr["snr_db"], snr_signal=snr["signal"], snr_noise=snr["noise"],
                   repeated_fraction=snr["repeated_fraction"], snr_status=snr["status"])
        rows.append(row)
    return pd.DataFrame(rows)


def reliability_population(rel: pd.DataFrame) -> pd.DataFrame:
    """D8 at the population level: the distribution of per-subject reliability and SNR per (condition, channel).

    Args:
        rel: Output of :func:`reliability` (one row per subject).

    Returns:
        One row per (condition, channel) and quantity (``spearman_brown`` / ``snr_db``): ``n_subjects``, ``n_ok``
        (subjects with an ok status), ``median``, ``q25``, ``q75``, ``status`` (``ok`` or the reasons none was ok).
    """
    rows: list[dict[str, Any]] = []
    for (cond, ch), g in rel.groupby(["condition", "channel"], sort=True):
        for col, status_col in (("spearman_brown", "reliability_status"), ("snr_db", "snr_status")):
            ok = (g[status_col] == "ok") & np.isfinite(g[col].to_numpy(dtype=np.float64))
            v = g.loc[ok, col].to_numpy(dtype=np.float64)
            reasons = "; ".join(sorted({str(x).replace("not_applicable: ", "") for x in g.loc[~ok, status_col]}))
            rows.append({"condition": cond, "channel": ch, "quantity": col, "n_subjects": int(len(g)),
                         "n_ok": int(ok.sum()), "median": float(np.median(v)) if v.size else np.nan,
                         "q25": float(np.quantile(v, 0.25)) if v.size else np.nan,
                         "q75": float(np.quantile(v, 0.75)) if v.size else np.nan,
                         "status": "ok" if v.size else reasons})
    return pd.DataFrame(rows, columns=["condition", "channel", "quantity", "n_subjects", "n_ok", "median", "q25",
                                       "q75", "status"])


def channel_agreement(bt: BedTrials, min_sites: int) -> pd.DataFrame:
    """D9: Spearman correlation between the site-mean maps of every pair of channels.

    Args:
        bt: Trial table.
        min_sites: Fewest shared sites for a correlation.

    Returns:
        Long table: ``subject, condition, channel_a, channel_b, spearman, n_sites, status``; empty for
        single-channel datasets.
    """
    st = site_stats(bt)
    rows: list[dict[str, Any]] = []
    for (subj, cond), sub in st.groupby(["subject", "condition"], sort=True):
        wide = sub.pivot_table(index=bt.axis_names, columns="channel", values="mean")
        for a, b in itertools.combinations(list(wide.columns), 2):
            pair = wide[[a, b]].dropna()
            row = {"subject": subj, "condition": cond, "channel_a": a, "channel_b": b, "spearman": np.nan,
                   "n_sites": int(len(pair)), "status": "ok"}
            if len(pair) < min_sites or pair[a].nunique() < 2 or pair[b].nunique() < 2:
                row["status"] = "too_few_sites"
            else:
                row["spearman"] = float(stats.spearmanr(pair[a], pair[b])[0])
            rows.append(row)
    cols = ["subject", "condition", "channel_a", "channel_b", "spearman", "n_sites", "status"]
    return pd.DataFrame(rows, columns=cols)


def screening_summary(bt: BedTrials, cov: pd.DataFrame, rel: pd.DataFrame) -> pd.DataFrame:
    """The dataset's rows of the screening table (stated fields only; the gate fields come from metadata).

    Args:
        bt: Trial table.
        cov: Output of :func:`coverage`.
        rel: Output of :func:`reliability`.

    Returns:
        One row per (subject, condition, channel) with coverage, repetitions, reliability and SNR.
    """
    out = rel.merge(cov, on=["subject", "condition"], how="left")
    out.insert(0, "source_id", bt.source_id)
    out.insert(1, "cohort", bt.cohort)
    out["n_axes"] = len(bt.axis_names)
    out["axes"] = " x ".join(f"{a} ({len(bt.levels(a))})" for a in bt.axis_names)
    return out
