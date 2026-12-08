"""The four items of the AAAI-27 NeuroAI workshop short paper, at AAAI geometry (research_design §0 figure plan).

Figures are named by title, never by number (user, 2026-11-04):

* ``multi_pfn_benchmark_table``   -- *Multi-PFN benchmark table* (SVG / PDF rendering + AAAI-27 LaTeX ``.txt`` + ``.csv``)
* ``nhp_stress_regimes``          -- *NHP stress regimes (in vivo)*
* ``is_the_update_gp_like``       -- *Is the update GP-like?*
* ``is_the_update_coherent``      -- *Is the update coherent?*
* ``how_tabpfn_updates``          -- *How TabPFN updates*: the two update items as one double-column figure
* ``bo_on_one_nhp_channel``       -- *BO on one NHP channel*: ground truth vs each model's mean map after t queries

Everything is read from run directories named in a YAML config (``configs/workshop/*.yaml``), so the figures rebuild
unchanged when OMEGA Phase 1, the BETA re-run and the GP-MLL recomputes land. Two rules keep stale numbers out:

* **G2 (version gate):** a model whose recorded ``model_version`` differs from the registry's current one is never
  shown as a number or curve; its table cells read :data:`style.PENDING_RECOMPUTE_LABEL`. Today every GP-MLL row on
  disk predates the restart-rule fix, so every GP-MLL cell is pending.
* **Stand-in data is stamped:** a mechanism panel drawn from fewer channels than the analysis set, or at a context size
  other than the requested one, carries a DRAFT stamp naming what it shows.

Widths are the AAAI column (``single``, 3.27 in <= 3.3 in) and text width (``double``, 6.93 in <= 7.0 in), unconfirmed
against ``AuthorKit27`` (not in the repository).
"""
from __future__ import annotations

import json
import os
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..models.registry import MODEL_REGISTRY
from . import mechanism as M
from . import stress as ST
from . import style as S

__all__ = [
    "current_models",
    "benchmark_table",
    "param_cells",
    "render_benchmark_table",
    "render_stress_regimes",
    "render_gp_like",
    "render_coherence",
    "render_update",
    "render_task",
    "compute_task_maps",
    "load_task_maps",
    "draw_task_maps",
    "task_map_legend_handles",
    "render_beta_supplement",
    "render_all",
]

#: Output basenames, one per workshop item (the title in snake case).
FIGURE_NAMES: dict[str, str] = {
    "benchmark": "multi_pfn_benchmark_table",
    "stress": "nhp_stress_regimes",
    "gp_like": "is_the_update_gp_like",
    "coherence": "is_the_update_coherent",
    "update": "how_tabpfn_updates",
    "task": "bo_on_one_nhp_channel",
    "beta_supplement": "what_the_representation_encodes_supplement",
}
#: Columns that identify one mechanism row across run directories (host and wall time are provenance, not identity).
_PROVENANCE_COLUMNS: tuple[str, ...] = ("host", "seconds")
#: Layout of the rendered table, in inches: first-column width, row height, header block height.
_TABLE_LABEL_WIDTH: float = 1.25
_TABLE_ROW_HEIGHT: float = 0.19
_TABLE_HEADER_HEIGHT: float = 0.42
#: Width of the parameter column of the rendered table, in inches.
_TABLE_PARAMS_WIDTH: float = 0.55


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def current_models(tidy: pd.DataFrame) -> dict[str, bool]:
    """Whether every row of each model carries the registry's current ``model_version`` (guardrail G2).

    Args:
        tidy: Tidy rows with ``model`` and ``model_version``.

    Returns:
        Model -> True when its rows are current (a model absent from the registry counts as current).
    """
    out: dict[str, bool] = {}
    for model, rows in tidy.groupby("model"):
        spec = MODEL_REGISTRY.get(str(model))
        out[str(model)] = spec is None or set(rows["model_version"].astype(str)) == {spec.version}
    return out


def _stamp(ax: Any, text: str) -> None:
    """Write a DRAFT stamp across the top of a panel."""
    ax.text(0.5, 0.98, f"DRAFT: {text}", transform=ax.transAxes, ha="center", va="top", color=S.DRAFT_STAMP_COLOR,
            fontsize=S.FONT_SIZES["annotation"], fontweight="bold", zorder=10,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1.0})


def _placeholder(ax: Any, text: str) -> None:
    """An empty panel that says what it is waiting for."""
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=S.DRAFT_STAMP_COLOR,
            fontsize=S.FONT_SIZES["annotation"], wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])


def _read_runs(run_dirs: Sequence[str], name: str) -> pd.DataFrame:
    """Concatenate one CSV over several run directories, dropping rows computed twice (same identity columns).

    Args:
        run_dirs: Run directories (e.g. OMEGA Phase 1's grid, refinement and exemplar runs).
        name: CSV basename.

    Returns:
        The pooled rows (empty when no run has the file).
    """
    frames = [pd.read_csv(os.path.join(d, name)) for d in run_dirs if os.path.exists(os.path.join(d, name))]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=[c for c in df.columns if c not in _PROVENANCE_COLUMNS])


def _n_channels(df: pd.DataFrame) -> int:
    """Distinct (subject, emg) channels of a frame."""
    return int(df[["subject", "emg"]].drop_duplicates().shape[0]) if not df.empty else 0


def _shared_legend(fig: Any, axes: Sequence[Any], extra: Sequence[Line2D] = (), ncol: int | None = None) -> None:
    """One legend below the figure, deduplicated over ``axes``, plus ``extra`` proxy handles."""
    handles: dict[str, Any] = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    for h in extra:
        handles.setdefault(h.get_label(), h)
    if handles:
        fig.legend(list(handles.values()), list(handles), loc="outside lower center",
                   ncol=ncol or min(len(handles), 4), frameon=False, fontsize=S.FONT_SIZES["legend"])


def _pending_proxy(model: str) -> Line2D:
    """Legend proxy of a model whose curve is withheld under G2."""
    st = S.model_style(model)
    return Line2D([], [], color=st.color, ls=st.linestyle, alpha=S.FAINT_ALPHA * 2,
                  label=f"{st.label}: {S.PENDING_RECOMPUTE_LABEL}")


# ---------------------------------------------------------------------------
# Multi-PFN benchmark table
# ---------------------------------------------------------------------------
def benchmark_table(
    tidy_by_dataset: dict[str, pd.DataFrame],
    models: Sequence[str],
    metrics: Sequence[str],
    summaries: dict[str, str],
    floors: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Final R^2 and exploration score per model and dataset, summarised over channels.

    Repetitions are reduced within a channel first (median for heavy-tailed R^2, mean otherwise), the per-channel
    value is floored where ``floors`` says so, and the channels are then summarised as ``summaries`` says:
    ``mean_se`` (mean +- standard error), ``mean_ci95`` (mean +- 1.96 SE) or ``median_iqr`` (median and quartiles).

    Args:
        tidy_by_dataset: Dataset -> tidy rows of every model (several runs already pooled).
        models: Rows of the table, in order.
        metrics: Metric columns, in order.
        summaries: Metric -> summary over channels (a key of :data:`style.TABLE_SUMMARY_TEXT`).
        floors: Metric -> lower bound applied to each channel's value before the summary (user, 2026-11-11: R^2
            at -1, because flat spinal channels reach -1000 for every model).

    Returns:
        One row per (dataset, model, metric): ``centre``, ``lower``, ``upper``, ``summary``, ``floor``,
        ``n_floored`` (channels raised to the floor), ``n_channels``, ``n_reps``, ``current`` (G2 gate), ``acq_type``.

    Raises:
        ValueError: If a model appears with several acquisitions, a metric is non-finite, or a summary is unknown.
    """
    floors = dict(floors or {})
    unknown = {m: s for m, s in summaries.items() if s not in S.TABLE_SUMMARY_TEXT}
    if unknown:
        raise ValueError(f"benchmark_table: unknown summaries {unknown}; expected {list(S.TABLE_SUMMARY_TEXT)}.")
    records: list[dict[str, Any]] = []
    for dataset, tidy in tidy_by_dataset.items():
        gate = current_models(tidy)
        for model in models:
            rows = tidy[tidy["model"] == model]
            if rows.empty:
                continue
            acqs = sorted(set(rows["acq_type"].astype(str)))
            if len(acqs) != 1:
                raise ValueError(f"benchmark_table: {model} on {dataset} has several acquisitions {acqs}.")
            for metric in metrics:
                heavy = metric in ST.HEAVY_TAILED_METRICS
                per_channel = rows.groupby(["subject", "emg"])[metric].agg("median" if heavy else "mean")  # [C]
                vals = per_channel.to_numpy(dtype=float)                                                   # [C]
                if not np.isfinite(vals).all():
                    raise ValueError(f"benchmark_table: non-finite {metric} for {model} on {dataset}.")
                floor = floors.get(metric)
                n_floored = int((vals < floor).sum()) if floor is not None else 0
                if floor is not None:
                    vals = np.maximum(vals, float(floor))                                                  # [C]
                summary = str(summaries[metric])
                se = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
                if summary == "median_iqr":
                    centre, lower, upper = np.median(vals), np.percentile(vals, 25), np.percentile(vals, 75)
                else:
                    half = se if summary == "mean_se" else 1.96 * se
                    centre, lower, upper = vals.mean(), vals.mean() - half, vals.mean() + half
                records.append({"dataset": dataset, "model": model, "metric": metric, "centre": float(centre),
                                "lower": float(lower), "upper": float(upper), "summary": summary,
                                "floor": np.nan if floor is None else float(floor), "n_floored": n_floored,
                                "n_channels": int(len(vals)), "n_reps": int(rows["rep"].nunique()),
                                "current": gate[model], "acq_type": acqs[0]})
    return pd.DataFrame.from_records(records)


def _read_tidy_runs(spec: str | Sequence[str | dict[str, Any]]) -> pd.DataFrame:
    """Pool the tidy rows of one or several run directories, each optionally restricted to some models.

    Lets a figure take each model from the run that holds the acquisition it is reported with, e.g. the PFNs from a
    ``ts_marginal`` run and the GPs from a ``ts_joint`` run, where the first run also holds ``ts_marginal`` GP rows.

    Args:
        spec: A run directory, or a list whose entries are either a run directory (every model it holds) or a mapping
            ``{run: <dir>, models: [<model>, ...]}`` (only those models).

    Returns:
        The concatenated tidy rows.

    Raises:
        ValueError: If a restricted entry names a model its run does not hold, or a model restricted to one entry also
            comes from another entry.
    """
    entries = [spec] if isinstance(spec, str) else list(spec)
    frames: list[pd.DataFrame] = []
    restricted: set[str] = set()
    for entry in entries:
        run_dir, models = (entry, None) if isinstance(entry, str) else (str(entry["run"]), entry.get("models"))
        tidy = pd.read_csv(os.path.join(run_dir, "tidy.csv"), low_memory=False)
        if models is not None:
            absent = sorted(set(models) - set(tidy["model"].unique()))
            if absent:
                raise ValueError(f"{run_dir} holds no rows of {absent}.")
            tidy = tidy[tidy["model"].isin(list(models))]
            restricted |= set(models)
        frames.append(tidy)
    if len(frames) > 1 and restricted:
        for model in restricted:
            n_sources = sum(int(model in set(f["model"].unique())) for f in frames)
            if n_sources > 1:
                raise ValueError(f"{model} is restricted to one run but comes from {n_sources} runs: {entries}.")
    return pd.concat(frames, ignore_index=True)


def _load_benchmark(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Pool the tidy rows of every benchmark run per dataset; a model taken from two runs must agree row for row."""
    out: dict[str, pd.DataFrame] = {}
    for dataset in cfg["datasets"]:
        tidy = _read_tidy_runs(cfg["runs"][dataset])
        keys = ["model", "subject", "emg", "rep", "acq_type"]
        dup = tidy[tidy.duplicated(subset=keys, keep=False)]
        for key, grp in dup.groupby(keys):
            if grp[list(cfg["metrics"])].nunique().max() > 1:
                raise ValueError(f"Benchmark runs of {dataset} disagree on the same cell {key}.")
        out[dataset] = tidy.drop_duplicates(subset=keys)
    return out


def _num(v: float, latex: bool) -> str:
    """A table number at two decimals, with a typographic minus."""
    return f"{v:.2f}".replace("-", "$-$" if latex else "−")


def _best_centres(table: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Highest *printed* centre per (dataset, metric) among current rows, so rows that tie as printed are all bold."""
    cur = table[table["current"].astype(bool)]
    return {(str(d), str(m)): float(g["centre"].round(2).max()) for (d, m), g in cur.groupby(["dataset", "metric"])}


def _cell_parts(row: pd.Series | None, latex: bool) -> tuple[str, str]:
    """One table cell as (centre, spread): ``('0.81', ' ± 0.02')`` or ``('0.81', ' [0.70, 0.84]')``, or pending."""
    if row is None:
        return ("--" if latex else "–"), ""
    if not row["current"]:
        return (r"\textit{pending}" if latex else S.PENDING_RECOMPUTE_LABEL), ""
    centre = _num(row["centre"], latex)
    if row["summary"] == "median_iqr":
        return centre, f" [{_num(row['lower'], latex)}, {_num(row['upper'], latex)}]"
    pm = r"$\pm$" if latex else "±"
    return centre, f" {pm} {row['upper'] - row['centre']:.2f}"


def _is_best(row: pd.Series | None, best: dict[tuple[str, str], float]) -> bool:
    """Whether a cell's printed centre is the best of its (dataset, metric) column."""
    if row is None or not row["current"]:
        return False
    return round(float(row["centre"]), 2) == best.get((str(row["dataset"]), str(row["metric"])))


def _format_count(n: int) -> str:
    """A parameter count to three significant digits with a K / M / B suffix (``10196761`` -> ``10.2M``)."""
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= div:
            return f"{float(f'{n / div:.3g}'):g}{suffix}"
    return str(int(n))


def param_cells(path: str, models: Sequence[str], latex: bool) -> dict[str, str]:
    """Parameter-column text per model, read from ``scripts/count_model_params.py``'s CSV.

    A pretrained model prints its checkpoint size (``10.2M``). A GP prints its hyperparameter count as a function of
    the input dimension D (``D + 3``) when that offset is the same on every dataset, else the per-dataset counts.

    Args:
        path: The counts CSV (``benchmark.param_counts.file``).
        models: Table rows.
        latex: LaTeX (math) or plain text.

    Returns:
        Model -> cell text; ``--`` / ``–`` for a model the CSV lacks (or when the CSV is missing).
    """
    missing = "--" if latex else "–"
    if not os.path.exists(path):
        return {m: missing for m in models}
    counts = pd.read_csv(path)
    out: dict[str, str] = {}
    for model in models:
        rows = counts[counts["model"] == model]
        if rows.empty:
            out[model] = missing
        elif (rows["kind"] == "pretrained").all():
            out[model] = _format_count(int(rows["n_params"].iloc[0]))
        else:
            offsets = set((rows["n_params"] - rows["n_dims"]).astype(int))
            if len(offsets) == 1:
                k = offsets.pop()
                out[model] = rf"$D{{+}}{k}$" if latex else f"D + {k}"
            else:
                out[model] = " / ".join(str(int(v)) for v in rows["n_params"])
    return out


def _family_breaks(models: Sequence[str]) -> set[int]:
    """Row indices that start a new model family (``MODEL_REGISTRY[m].family``): a rule is drawn above each."""
    fam = [MODEL_REGISTRY[m].family if m in MODEL_REGISTRY else "" for m in models]
    return {i for i in range(1, len(models)) if fam[i] != fam[i - 1]}


def _caption(table: pd.DataFrame, models: Sequence[str], metrics: Sequence[str], titles: dict[str, str],
             dims: dict[str, int] | None) -> str:
    """Caption text of the benchmark table (LaTeX), naming summaries, floors, bold, parameters and adaptations (G3).

    Args:
        table: Output of :func:`benchmark_table`.
        models: Table rows.
        metrics: Metric columns.
        titles: Dataset -> column-group title.
        dims: Dataset -> input dimension D (from the parameter counts), or ``None`` without a parameter column.

    Returns:
        The caption body (after the title).
    """
    parts = []
    for m in metrics:
        sub = table[table["metric"] == m]
        text = f"{S.TABLE_METRIC_LABELS[m]}: {S.TABLE_SUMMARY_TEXT[str(sub['summary'].iloc[0])]}"
        inner = "median" if m in ST.HEAVY_TAILED_METRICS else "mean"
        text += f" of the per-channel {inner} over repetitions"
        floor = sub["floor"].dropna()
        if not floor.empty:
            raised = sub.groupby("dataset").agg(n=("n_floored", "max"), c=("n_channels", "max"))
            raised = raised[raised["n"] > 0]
            text += f", each channel floored at {_num(float(floor.iloc[0]), True).replace('.00', '')} first"
            if not raised.empty:
                text += " (at most " + ", ".join(f"{int(r.n)} of {int(r.c)} {titles[str(d)]}"
                                                 for d, r in raised.iterrows()) + " channels per model)"
        parts.append(text)
    caption = "; ".join(parts) + ". Bold: best per column."
    acq = table.drop_duplicates("model").set_index("model")["acq_type"]
    by_acq: dict[str, list[str]] = {}
    for m in models:
        if m in acq.index and str(acq[m]) in S.TABLE_ACQUISITION_TEXT:
            by_acq.setdefault(str(acq[m]), []).append(S.model_label(m))
    if len(by_acq) > 1 or (by_acq and S.TABLE_HEADLINE_ACQUISITION not in by_acq):
        caption += " Acquisition: " + "; ".join(f"{S.TABLE_ACQUISITION_TEXT[a]} for {', '.join(ms)}"
                                               for a, ms in by_acq.items()) + "."
    if dims is not None:
        by_d: dict[int, list[str]] = {}
        for d, n in dims.items():
            by_d.setdefault(int(n), []).append(titles[d])
        d_text = "; ".join(f"{n} for {' and '.join(ts)}" for n, ts in sorted(by_d.items()))
        caption += (f" {S.TABLE_PARAMS_HEADER}: " + "; ".join(S.TABLE_PARAMS_TEXT.values())
                    + f"; $D$ is the input dimension ({d_text}).")
    notes = "; ".join(f"{S.model_label(m)}: {S.ADAPTATION_NOTES[m]}" for m in models if m in S.ADAPTATION_NOTES)
    if notes:
        caption += f" Adaptations: {notes}."
    return caption


def _dims(path: str) -> dict[str, int]:
    """Dataset -> input dimension D, as recorded with the GP rows of the parameter counts."""
    counts = pd.read_csv(path)
    gp = counts.dropna(subset=["n_dims"])
    return {str(d): int(n) for d, n in zip(gp["dataset"], gp["n_dims"])}


def _latex_text(text: str) -> str:
    """Escape the LaTeX specials of plain caption text (``%`` and ``_``; math stays in ``$...$``)."""
    return text.replace("%", r"\%").replace("_", r"\_")


def _write_latex(table: pd.DataFrame, models: Sequence[str], metrics: Sequence[str], datasets: Sequence[str],
                 titles: dict[str, str], params: dict[str, str] | None, bold: bool, path: str,
                 counts_path: str | None = None, standalone_preamble: Sequence[str] | None = None) -> None:
    """Write the table as LaTeX source for the AAAI-27 kit, ready to paste into the paper.

    Follows the kit's table rules (``AnonymousSubmission2027.tex``, *Tables* and *Table Captions*): 9 pt type
    (``\\small`` in the 10 pt class; 10 pt is the default and 9 pt the permitted minimum), no ``\\resizebox`` or other
    whole-table scaling, ``table*`` across both columns when the table is wider than one, the caption *under* the table
    in the kit's own caption style, and booktabs rules (recommended by the kit). A ``\\midrule`` separates the model
    families (PFNs, then GPs). The caption names every model adaptation in the table (guardrail G3,
    :data:`style.ADAPTATION_NOTES`).

    Args:
        table: Output of :func:`benchmark_table`.
        models: Rows, in order.
        metrics: Metric columns, in order.
        datasets: Dataset column groups, in order.
        titles: Dataset -> column-group title.
        params: Model -> parameter-column text, or ``None`` for no parameter column.
        bold: Bold the best printed centre of each column.
        counts_path: The parameter-counts CSV, whose GP rows give D for the caption.
        path: Destination file (``.txt``: LaTeX source, the paper needs ``\\usepackage{booktabs}``).
        standalone_preamble: Preamble lines of a self-contained document. When given, the same table is also written
            as ``<path stem>.tex``, wrapped in that preamble and a ``document``, which compiles as is (e.g. on Overleaf).
    """
    lead = 2 if params is not None else 1                                              # label (+ params) columns
    ncol = len(datasets) * len(metrics)
    head = " & ".join(rf"\multicolumn{{{len(metrics)}}}{{c}}{{{titles[d]}}}" for d in datasets)
    rules = " ".join(rf"\cmidrule(lr){{{lead + 1 + i * len(metrics)}-{lead + (i + 1) * len(metrics)}}}"
                     for i in range(len(datasets)))
    sub = " & ".join(S.TABLE_METRIC_LABELS[m] for _ in datasets for m in metrics)
    lead_head = "Model & " + (f"{S.TABLE_PARAMS_HEADER} & " if params is not None else "")
    lead_sub = " & " * (lead - 1)
    lines = [r"% AAAI-27 kit table: 9 pt (\small), no resizing, caption under the table; needs \usepackage{booktabs}.",
             r"\begin{table*}[t]", r"\centering", r"\small",
             rf"\begin{{tabular}}{{l{'r' if params is not None else ''}{'c' * ncol}}}", r"\toprule",
             f"{lead_head}{head} \\\\", rules, f"{lead_sub} & {sub} \\\\", r"\midrule"]
    best = _best_centres(table) if bold else {}
    breaks = _family_breaks(models)
    for i, model in enumerate(models):
        if i in breaks:
            lines.append(r"\midrule")
        cells = []
        for d in datasets:
            for m in metrics:
                hit = table[(table["dataset"] == d) & (table["model"] == model) & (table["metric"] == m)]
                row = hit.iloc[0] if len(hit) else None
                centre, spread = _cell_parts(row, latex=True)
                cells.append((rf"\textbf{{{centre}}}" if _is_best(row, best) else centre) + spread)
        label = S.model_label(model) + (f" & {params[model]}" if params is not None else "")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    dims = _dims(counts_path) if params is not None and counts_path and os.path.exists(counts_path) else None
    caption = _latex_text(_caption(table, models, metrics, titles, dims))
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{Multi-PFN benchmark table. {caption}}}",
              r"\label{tab:multi-pfn-benchmark}", r"\end{table*}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    if standalone_preamble:
        doc = [r"% Self-contained: compiles as is with pdfLaTeX (e.g. Overleaf). For the paper, copy the table* block",
               r"% into it and add \usepackage{booktabs} to its preamble. Generated by visualization/workshop.py:",
               r"% change the workshop config and re-render rather than editing this file.",
               *[str(line) for line in standalone_preamble], r"\begin{document}", *lines, r"\end{document}"]
        with open(os.path.splitext(path)[0] + ".tex", "w", encoding="utf-8") as fh:
            fh.write("\n".join(doc) + "\n")


def render_benchmark_table(cfg: dict[str, Any], out_dir: str, formats: Sequence[str]) -> list[str]:
    """*Multi-PFN benchmark table*: rendered at double-column width, plus ``.txt`` (AAAI-27 LaTeX source), ``.tex``
    (the same table as a self-contained document, when the block sets ``standalone_preamble``) and ``.csv``.

    Args:
        cfg: The ``benchmark`` block of the workshop config (``dataset_titles`` names the column groups, ``summaries``
            and ``floors`` the over-channel summary, ``param_counts.file`` the parameter column, ``bold_best`` the
            boldin,
            ``name_suffix`` appended to every output basename, e.g. ``_ei``).
        out_dir: Destination directory.
        formats: Figure formats.

    Returns:
        Written paths.
    """
    models, metrics, datasets = list(cfg["models"]), list(cfg["metrics"]), list(cfg["datasets"])
    titles = {d: str(cfg["dataset_titles"][d]) for d in datasets}
    table = benchmark_table(_load_benchmark(cfg), models, metrics, dict(cfg["summaries"]), cfg.get("floors"))
    counts_path = (cfg.get("param_counts") or {}).get("file")
    bold = bool(cfg.get("bold_best", False))
    name = FIGURE_NAMES["benchmark"] + str(cfg.get("name_suffix", ""))   # e.g. "_ei" for the EI variant
    os.makedirs(out_dir, exist_ok=True)
    csv_path, txt_path = os.path.join(out_dir, f"{name}.csv"), os.path.join(out_dir, f"{name}.txt")
    table.to_csv(csv_path, index=False)
    _write_latex(table, models, metrics, datasets, titles,
                 param_cells(str(counts_path), models, latex=True) if counts_path else None, bold, txt_path,
                 str(counts_path) if counts_path else None, cfg.get("standalone_preamble"))

    params = param_cells(str(counts_path), models, latex=False) if counts_path else None
    best = _best_centres(table) if bold else {}
    breaks = _family_breaks(models)
    ncol = len(datasets) * len(metrics)
    width = S.FIG_WIDTHS["double"]
    label_w = _TABLE_LABEL_WIDTH + (_TABLE_PARAMS_WIDTH if params is not None else 0.0)
    height = _TABLE_HEADER_HEIGHT + _TABLE_ROW_HEIGHT * (len(models) + 1.6 + 0.4 * len(breaks))
    S.apply_style()
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    ax.set_xlim(0.0, width)
    ax.set_ylim(height, 0.0)                                                       # inches, top-down
    col_w = (width - label_w) / ncol
    fs = S.FONT_SIZES["annotation"]
    rule = {"color": "black", "lw": S.LINE_WIDTH}
    thin = {"color": "black", "lw": 0.5}
    y = _TABLE_ROW_HEIGHT * 0.5
    ax.plot([0, width], [y, y], **rule)
    y += _TABLE_ROW_HEIGHT * 0.75
    for i, d in enumerate(datasets):
        x0 = label_w + i * len(metrics) * col_w
        ax.text(x0 + len(metrics) * col_w / 2, y, titles[d], ha="center", va="center", fontsize=fs, fontweight="bold")
        ax.plot([x0 + 0.05, x0 + len(metrics) * col_w - 0.05], [y + 0.11, y + 0.11], **thin)
    ax.text(0.02, y + _TABLE_ROW_HEIGHT * 0.5, "Model", ha="left", va="center", fontsize=fs, fontweight="bold")
    if params is not None:
        ax.text(label_w - 0.08, y + _TABLE_ROW_HEIGHT * 0.5, S.TABLE_PARAMS_HEADER, ha="right", va="center",
                fontsize=fs, fontweight="bold")
    y += _TABLE_ROW_HEIGHT * 1.0
    for j in range(ncol):
        ax.text(label_w + (j + 0.5) * col_w, y, S.TABLE_METRIC_LABELS[metrics[j % len(metrics)]], ha="center",
                va="center", fontsize=fs)
    y += _TABLE_ROW_HEIGHT * 0.6
    ax.plot([0, width], [y, y], **thin)
    for r, model in enumerate(models):
        if r in breaks:                                                            # the family rule (PFNs | GPs)
            y += _TABLE_ROW_HEIGHT * 0.4
            ax.plot([0, width], [y + _TABLE_ROW_HEIGHT * 0.1, y + _TABLE_ROW_HEIGHT * 0.1], **thin)
        y += _TABLE_ROW_HEIGHT
        ax.text(0.02, y, S.model_label(model), ha="left", va="center", fontsize=fs)
        if params is not None:
            ax.text(label_w - 0.08, y, params[model], ha="right", va="center", fontsize=fs)
        for i, d in enumerate(datasets):
            for k, m in enumerate(metrics):
                hit = table[(table["dataset"] == d) & (table["model"] == model) & (table["metric"] == m)]
                row = hit.iloc[0] if len(hit) else None
                centre, spread = _cell_parts(row, latex=False)
                weight = "bold" if _is_best(row, best) else "normal"
                ax.text(label_w + (i * len(metrics) + k + 0.5) * col_w, y, centre + spread, ha="center",
                        va="center", fontsize=fs, fontweight=weight,
                        style="italic" if row is not None and not row["current"] else "normal")
    y += _TABLE_ROW_HEIGHT * 0.6
    ax.plot([0, width], [y, y], **rule)
    return [csv_path, txt_path, *S.save_figure(fig, out_dir, name, formats=formats)]


# ---------------------------------------------------------------------------
# BO on one NHP channel (the task)
# ---------------------------------------------------------------------------
def _panel_letters(cfg: dict[str, Any], axes: Sequence[Any], **kwargs: Any) -> None:
    """:func:`style.panel_letters`, unless the config's ``panel_letters`` switch is off (user, 2026-11-11: the letters
    are added by hand in Inkscape). A block's ``letter_template`` / ``letter_uppercase`` set the letter style."""
    if cfg.get("panel_letters", True):
        S.panel_letters(axes, template=str(cfg.get("letter_template", "({})")),
                        uppercase=bool(cfg.get("letter_uppercase", False)), **kwargs)


def _benchmark_settings(run_dir: str) -> dict[str, Any]:
    """The BO settings a benchmark run recorded in its resolved ``config.yaml`` (never retyped in the workshop config)."""
    with open(os.path.join(run_dir, "config.yaml"), encoding="utf-8") as fh:
        rc = yaml.safe_load(fh)
    return {"acq": rc["acquisition"], "acq_overrides": rc.get("acquisition_overrides") or {},
            "n_init": int(rc["n_init"]), "seed": int(rc["seed"]),
            "device": rc["device"], "model_params": rc.get("model_params") or {},
            "online_y_scaler": str(rc["online_y_scaler"]), "dataset": rc["dataset"]}


def compute_task_maps(cfg: dict[str, Any]) -> str:
    """Run the BO of one benchmark repetition up to ``t`` queries per model and cache its maps as an ``.npz``.

    Each model runs its own repetition exactly as the benchmark did (same acquisition, initial-design size, causal y
    scaler, model parameters and per-cell seed ``seed_for(channel, acquisition, model, rep)``), but stops at ``t``
    total queries, so the first ``t`` queries are the benchmark's own (no schedule or K6 knob depends on the budget).
    A model named in the run's ``acquisition_overrides`` (e.g. GP-MLL on ``ts_joint``) runs, and is seeded, with its
    override, as in the benchmark.

    Args:
        cfg: The ``task`` block of the workshop config (``benchmark_run``, ``subject``, ``emg``, ``rep``, ``t``,
            ``models``, ``cache``).

    Returns:
        The cache path. Holds the ground truth ``y_gt`` [N], grid ``ch2xy`` [N, 2], and per model ``mean_<m>`` [N],
        ``queried_<m>`` [t], ``r2_<m>``, ``version_<m>``, ``acq_<m>``; plus ``host``.
    """
    import platform  # noqa: PLC0415

    from ..data.channels import load_channel  # noqa: PLC0415
    from ..evaluation.bo_runner import run_channel_bo  # noqa: PLC0415
    from ..models.registry import model_version  # noqa: PLC0415
    from ..seeding import seed_for  # noqa: PLC0415

    bench = _benchmark_settings(str(cfg["benchmark_run"]))
    ds = bench["dataset"]
    channel = load_channel(str(ds["name"]), int(cfg["subject"]), int(cfg["emg"]), data_root=str(ds["data_root"]),
                           normalization=str(ds["normalization"]))
    out: dict[str, Any] = {"y_gt": channel.y_gt, "ch2xy": channel.ch2xy, "channel": channel.label,
                           "t": int(cfg["t"]), "host": platform.node()}
    for model in cfg["models"]:
        acq = bench["acq_overrides"].get(model, bench["acq"])
        seed = seed_for(channel.label, acq["type"], model, int(cfg["rep"]), base_seed=bench["seed"])
        res = run_channel_bo(model, channel, acq_fn=acq["type"], acq_params=acq.get("params"),
                             acq_schedules=acq.get("schedules"), budget=int(cfg["t"]), n_init=bench["n_init"],
                             seed=seed, device=bench["device"], model_params=bench["model_params"].get(model, {}),
                             online_y_scaler=bench["online_y_scaler"], with_calibration=False)
        traj = res.trajectory
        out[f"mean_{model}"] = np.asarray(traj["y_pred"], dtype=float)                                # [N]
        out[f"queried_{model}"] = np.asarray(traj["observed_indices"], dtype=int)                     # [t]
        out[f"r2_{model}"] = float(res.row["r2"])
        out[f"version_{model}"] = model_version(model, bench["model_params"].get(model, {}))
        out[f"acq_{model}"] = str(acq["type"])
    path = str(cfg["cache"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **out)
    return path


def _grid(values: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Values on the electrode grid (NaN where there is no electrode), transposed for ``imshow(origin='lower')``."""
    grid = np.full(tuple(xy.max(axis=0) + 1), np.nan)                                              # [X, Y]
    grid[xy[:, 0], xy[:, 1]] = values
    return grid.T


def load_task_maps(cfg: dict[str, Any]) -> Any:
    """The cached maps of :func:`compute_task_maps` (computed first when the cache is missing), version-checked.

    Args:
        cfg: The ``task`` block (``cache``, ``models`` and the keys :func:`compute_task_maps` reads).

    Returns:
        The loaded ``.npz``.

    Raises:
        ValueError: If a cached map predates the registry's ``model_version`` of its model (G2).
    """
    if not os.path.exists(str(cfg["cache"])):
        compute_task_maps(cfg)
    ex = np.load(str(cfg["cache"]))
    stale = [m for m in cfg["models"] if str(ex[f"version_{m}"]) != MODEL_REGISTRY[m].version]
    if stale:
        raise ValueError(f"load_task_maps: cached maps of {stale} predate the registry's model_version (G2); "
                         f"delete {cfg['cache']} to recompute.")
    return ex


def draw_task_maps(container: Any, axes: Sequence[Any], ex: Any, cfg: dict[str, Any]) -> None:
    """Draw the ground-truth map and each model's posterior-mean map into ``axes``, with one shared colour bar.

    One shared sequential colour scale (the maps compare in z-units); each model's map marks its recommendation (the
    argmax of its mean, a cross); the ground-truth map marks the best electrode (a ring).

    Args:
        container: Figure or subfigure that owns ``axes`` (it draws the colour bar).
        axes: One axes per map: the ground truth, then ``cfg['models']`` in order.
        ex: Maps from :func:`load_task_maps`.
        cfg: The ``task`` block (``models``, ``gt_title``, ``model_title``, ``colorbar_shrink``).
    """
    xy, gt = ex["ch2xy"].astype(int), ex["y_gt"]
    panels = [(str(cfg["gt_title"]), gt, True)] + [
        (str(cfg["model_title"]).format(label=S.model_label(m), r2=float(ex[f"r2_{m}"])), ex[f"mean_{m}"], False)
        for m in cfg["models"]]
    vmin = min(float(np.nanmin(v)) for _, v, _ in panels)
    vmax = max(float(np.nanmax(v)) for _, v, _ in panels)
    im = None
    # white markers with a dark outline: an edge electrode's marker reaches past the array onto the white page
    outline = [patheffects.withStroke(linewidth=S.LINE_WIDTH * 3.0, foreground=S.OUTLINE_COLOR)]
    for ax, (title, values, is_gt) in zip(axes, panels):
        im = ax.imshow(_grid(values, xy), origin="lower", cmap=S.SEQUENTIAL_CMAP, vmin=vmin, vmax=vmax)
        best = int(np.argmax(values))                     # ground truth: best electrode; model: its recommendation
        if is_gt:
            ax.scatter([xy[best, 0]], [xy[best, 1]], s=S.MARKER_SIZE * 12, facecolors="none", edgecolors="white",
                       lw=S.LINE_WIDTH * 1.4, clip_on=False, path_effects=outline)
        else:
            ax.scatter([xy[best, 0]], [xy[best, 1]], s=S.MARKER_SIZE * 12, color="white", marker="x",
                       lw=S.LINE_WIDTH * 1.4, clip_on=False, path_effects=outline)
        ax.set_title(title, fontsize=S.FONT_SIZES["legend"])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
    container.colorbar(im, ax=list(axes), shrink=float(cfg["colorbar_shrink"]), label=S.axis_label("y_gt_z"))


def task_map_legend_handles(cfg: dict[str, Any]) -> list[Line2D]:
    """Legend proxies of the two map markers (best electrode, recommendation), labelled by ``cfg['legend']``."""
    marks = dict(cfg["legend"])
    return [Line2D([], [], ls="", marker="o", markerfacecolor="none", markeredgecolor=S.NEUTRAL_GREY,
                   markersize=np.sqrt(S.MARKER_SIZE * 12), label=marks["best"]),
            Line2D([], [], ls="", marker="x", color=S.NEUTRAL_GREY, markersize=np.sqrt(S.MARKER_SIZE * 12),
                   label=marks["recommended"])]


def render_task(cfg: dict[str, Any], out_dir: str, formats: Sequence[str]) -> list[str]:
    """*BO on one NHP channel*: the ground-truth response map and each model's posterior mean after ``t`` BO queries.

    The maps are drawn by :func:`draw_task_maps` (the queries are not drawn, user 2026-11-11, but stay in the cache).
    The BO is run once by :func:`compute_task_maps` and cached; delete the cache to re-run it.

    Args:
        cfg: The ``task`` block of the workshop config.
        out_dir: Destination directory.
        formats: Figure formats.

    Returns:
        Written paths.
    """
    ex = load_task_maps(cfg)
    fig, axes = S.figure(cfg["width"], nrows=1, ncols=1 + len(cfg["models"]), squeeze=False,
                         panel_aspect=float(cfg["panel_aspect"]), layout=S.LAYOUT_ENGINE)
    draw_task_maps(fig, axes[0], ex, cfg)
    _panel_letters(cfg, axes[0], x=float(cfg["letter_x"]), y=float(cfg["letter_y"]))
    handles = task_map_legend_handles(cfg)
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
               fontsize=S.FONT_SIZES["legend"], **{k: float(v) for k, v in cfg["legend_spacing"].items()})
    return S.save_figure(fig, out_dir, FIGURE_NAMES["task"], formats=formats)


# ---------------------------------------------------------------------------
# NHP stress regimes (in vivo)
# ---------------------------------------------------------------------------
def render_stress_regimes(cfg: dict[str, Any], out_dir: str, formats: Sequence[str]) -> list[str]:
    """*NHP stress regimes (in vivo)*: degradation vs each knob's x-axis, one panel per (knob, metric).

    ``layout: metrics_as_rows`` (one row per metric, one column per knob; the knob title on the top row) suits the
    double-column width. ``layout: knobs_as_rows`` (one row per knob, titled above the row, one column per metric) is
    the one-column layout (user, 2026-11-11): three different x-units with two-line labels do not fit side by side in
    3.27 in. A metric's panels share their y-axis either way. No breakdown point is marked unless
    ``cfg['breakdown']`` names one (user, 2026-11-09: none).

    Args:
        cfg: The ``stress`` block of the workshop config (``knob_titles`` names the knobs, ``default_marker_knobs``
            the knobs whose panels mark the default regime, ``annotate_clip`` the "axis clipped" note, ``name_suffix``
            appended to the output basename, e.g. ``_ei``).
        out_dir: Destination directory.
        formats: Figure formats.

    Returns:
        Written paths.
    """
    knobs, metrics = dict(cfg["knobs"]), list(cfg["metrics"])
    by_knob = str(cfg.get("layout", "metrics_as_rows")) == "knobs_as_rows"
    S.apply_style()
    width = S.FIG_WIDTHS[cfg["width"]]
    nrows, ncols = (len(knobs), len(metrics)) if by_knob else (len(metrics), len(knobs))
    height = nrows * (width / ncols * float(cfg["panel_aspect"]) + float(cfg["row_extra_height"])) \
        + S.DECORATION_HEIGHT
    fig = plt.figure(figsize=(width, height), layout=S.LAYOUT_ENGINE)
    if by_knob:
        rows = np.atleast_1d(fig.subfigures(nrows, 1))
        grid = np.array([np.atleast_1d(r.subplots(1, ncols)) for r in rows])                      # [knob, metric]
    else:
        grid = np.atleast_2d(fig.subplots(nrows, ncols, sharex="col", sharey="row")).T            # [knob, metric]
    if by_knob:                                                                                  # one y-axis per metric
        for k in range(1, len(knobs)):
            for m in range(len(metrics)):
                grid[k][m].sharey(grid[0][m])
    pending: list[str] = []
    for k, (knob, runs) in enumerate(knobs.items()):
        raw = _read_tidy_runs(runs)
        gate = current_models(raw)
        shown = [m for m in cfg["models"] if gate.get(m, False)]
        pending += [m for m in cfg["models"] if m in gate and not gate[m] and m not in pending]
        df, _ = ST.prepare_sweep_frame(raw[raw["model"].isin(shown)], cfg.get("min_snr_db", ST.DEFAULT_MIN_SNR_DB))
        breakdowns = None
        if cfg.get("breakdown"):
            table, _ = ST.build_robustness_table(df, out_dir, knob=knob, margin=float(cfg["breakdown"]["margin"]),
                                                 metric=str(cfg["breakdown"]["metric"]),
                                                 reference=str(cfg["breakdown"]["reference"]))
            breakdowns = {str(m): float(x) for m, x in zip(table["model"], table["breakdown_x"]) if np.isfinite(x)}
        marked = knob in cfg["default_marker_knobs"]
        for m, metric in enumerate(metrics):
            ax = grid[k][m]
            ST.degradation_panel(ax, df, knob=knob, metric=metric, models=shown, breakdowns=breakdowns,
                                 show_channels=bool(cfg["show_channels"]), label_nominal=marked and m == 0,
                                 mark_default=marked, annotate_clip=bool(cfg["annotate_clip"]))
            # one-line labels; the summary (median / IQR, mean / 95% CI) goes in the caption
            ylabel = S.axis_label(metric + str(cfg.get("label_suffix", "")))
            ax.set_ylabel(ylabel if (by_knob or k == 0) else "")
            if not by_knob and m < len(metrics) - 1:
                ax.set_xlabel("")                                                     # the column's x label sits below
        title = str(cfg["knob_titles"][knob])
        if by_knob:
            rows[k].suptitle(title, fontsize=S.FONT_SIZES["title"])
        else:
            grid[k][0].set_title(title, fontsize=S.FONT_SIZES["legend"])
    reading = [grid[k][m] for k in range(len(knobs)) for m in range(len(metrics))] if by_knob else \
        [grid[k][m] for m in range(len(metrics)) for k in range(len(knobs))]
    letter_x = [float(v) for v in cfg["letter_x"]]                                    # first column, other columns
    for idx, ax in enumerate(reading):
        first = idx % ncols == 0
        _panel_letters(cfg, [ax], start=idx, x=letter_x[0] if first else letter_x[1], y=float(cfg["letter_y"]))
    _shared_legend(fig, reading, extra=[_pending_proxy(m) for m in pending], ncol=int(cfg["legend_ncol"]))
    return S.save_figure(fig, out_dir, FIGURE_NAMES["stress"] + str(cfg.get("name_suffix", "")), formats=formats)


# ---------------------------------------------------------------------------
# Is the update GP-like?
# ---------------------------------------------------------------------------
def _nearest(available: Sequence[int], wanted: int) -> int:
    """The available context size closest to ``wanted``."""
    return int(min(available, key=lambda t: abs(int(t) - wanted)))


def _exemplar(run_dirs: Sequence[str], t: int) -> tuple[Any, int] | None:
    """The C1 exemplar holding context size ``t`` (else the closest one), and the size it holds."""
    found = []
    for d in run_dirs:
        path = os.path.join(d, "c1_exemplar.npz")
        if os.path.exists(path):
            ex = np.load(path)
            found.append((ex, _nearest(list(ex["context_ts"]), t)))
    if not found:
        return None
    return min(found, key=lambda e: abs(e[1] - t))


def _map_legend_handles(labels: dict[str, str]) -> list[Line2D]:
    """Legend proxies of the exemplar-map markers drawn by :func:`mechanism.exemplar_map`.

    Args:
        labels: ``observed`` (context-site dots) and ``anchor`` (the ringed anchor) legend texts, and optionally
            ``negative`` (the sign hatch of :func:`mechanism.exemplar_map`, when the maps draw it).

    Returns:
        The handles in that order, sized like the scatter markers.
    """
    handles: list[Any] = [
        Line2D([], [], ls="", marker=".", color=S.NEUTRAL_GREY, markersize=np.sqrt(S.MARKER_SIZE),
               label=labels["observed"]),
        Line2D([], [], ls="", marker="o", markerfacecolor="none", markeredgecolor=S.NEUTRAL_GREY,
               markeredgewidth=S.LINE_WIDTH, markersize=np.sqrt(S.MARKER_SIZE * 4), label=labels["anchor"])]
    if "negative" in labels:
        handles.append(Patch(fill=False, hatch=S.SIGN_HATCH, edgecolor=S.SIGN_HATCH_COLOR, lw=0,
                             label=labels["negative"]))
    return handles


def _draw_gp_like_maps(container: Any, cfg: dict[str, Any]) -> list[Any]:
    """Panel (a) of *Is the update GP-like?*: the exemplar change-of-mean maps, colour bar in a column between them.

    Args:
        container: Figure or sub-figure that holds the maps row.
        cfg: The ``gp_like`` block (``map_engines``, ``t``, ``middle_width_ratio``, ``colorbar_box``, ``label_suffix``).

    Returns:
        The map axes, in order.
    """
    runs, t, map_engines = list(cfg["runs"]), int(cfg["t"]), list(cfg["map_engines"])
    ratios = [1.0, float(cfg["middle_width_ratio"]), *([1.0] * (len(map_engines) - 1))]
    row_axes = np.atleast_1d(container.subplots(1, len(map_engines) + 1, width_ratios=ratios))
    middle_ax, map_axes = row_axes[1], [row_axes[0], *row_axes[2:]]
    middle_ax.set_axis_off()
    hit = _exemplar(runs, t)
    if hit is None:
        for ax in map_axes:
            _placeholder(ax, f"awaiting the C1 exemplar at t = {t}")
        return map_axes
    ex, t_ex = hit
    names = [str(e) for e in ex["engines"]]
    ti = list(ex["context_ts"]).index(t_ex)
    xy, a = ex["ch2xy"].astype(int), int(ex["anchor"])
    dmu = {e: ex["dmu"][ti, names.index(e)] for e in map_engines if e in names}                      # [M] each
    vmax = max(float(np.abs(v).max()) for v in dmu.values()) or 1.0              # one scale: magnitudes compare
    im = None
    for ax, engine in zip(map_axes, map_engines):
        if engine not in dmu:
            _placeholder(ax, f"{M.arm_style(engine).label} not in the exemplar")
            continue
        hatch = cfg.get("negative_hatch_min_frac")                                 # None: no sign hatch
        im = M.exemplar_map(ax, dmu[engine], xy, ex["observed"][ti], a, vmax,
                            negative_hatch_min_frac=None if hatch is None else float(hatch))
        ax.set_title(f"{M.arm_style(engine).label}, $t$ = {t_ex}", fontsize=S.FONT_SIZES["legend"])
    if im is not None:
        container.colorbar(im, cax=middle_ax.inset_axes(tuple(float(v) for v in cfg["colorbar_box"])),
                           label=S.axis_label("dmu_exemplar" + str(cfg["label_suffix"])))
    if t_ex != t:
        _stamp(map_axes[0], f"t = {t_ex} stand-in for t = {t}")
    return map_axes


def _draw_gp_like_readouts(ax_b: Any, ax_c: Any, cfg: dict[str, Any]) -> None:
    """Panels (b) surprise response and (c) update vs distance of *Is the update GP-like?*, at the exemplar's t."""
    runs, engines, t = list(cfg["runs"]), list(cfg["engines"]), int(cfg["t"])
    sur, prof = (_read_runs(runs, f) for f in ("surprise.csv", "transfer_profile.csv"))
    # (x, y) axis-label keys of each panel; label_suffix picks a style variant (e.g. "_compact" at one column), and
    # axis_labels (base key -> style.AXIS_LABELS key) replaces single labels outright
    names = dict(cfg.get("axis_labels") or {})
    panels = ((ax_b, sur, M.surprise_panel, ("ladder_c", "update_anchor_sd")),
              (ax_c, prof, M.distance_panel, ("distance_pitch", "abs_transfer")))
    for ax, frame, draw, (xkey, ykey) in panels:
        if frame.empty:
            _placeholder(ax, "awaiting OMEGA Phase 1")
            continue
        t_avail = _nearest(sorted(frame["context_t"].unique()), t)
        draw(ax, frame, t_avail, engines)
        ax.set_xlabel(S.axis_label(names.get(xkey, xkey + str(cfg["label_suffix"]))))
        ax.set_ylabel(S.axis_label(names.get(ykey, ykey + str(cfg["label_suffix"]))))
        if not cfg.get("readout_titles", True):
            ax.set_title("")
        n = _n_channels(frame[frame["context_t"] == t_avail])
        if t_avail != t or n < int(cfg["expected_channels"]):
            _stamp(ax, f"{n} channel(s), t = {t_avail}")


def render_gp_like(cfg: dict[str, Any], out_dir: str, formats: Sequence[str]) -> list[str]:
    """*Is the update GP-like?*: (a) exemplar change maps at one anchor across the top row; (b) surprise response and
    (c) update vs distance at the exemplar's context size below. A 2 x 2 layout: the footprint-correlation panel was
    dropped (user, 2026-11-07; backlogged in the roadmap), since it adds no view the other panels do not give.

    Args:
        cfg: The ``gp_like`` block of the workshop config. The shared change-of-mean colour bar sits in a column
            ``middle_width_ratio`` wide between the first two maps (user, 2026-11-07), at ``colorbar_box``
            (``[x0, y0, width, height]`` in that column's axes fraction); the map-marker entries (``map_legend``
            words them) join the figure's shared legend, ``legend_ncol`` entries per row. ``map_engines`` are the maps
            of (a); ``engines`` the lines of (b) and (c) (user, 2026-11-07: GP-MLL refit joins (b) and (c), not the
            maps).
        out_dir: Destination directory.
        formats: Figure formats.

    Returns:
        Written paths.
    """
    S.apply_style()
    width = S.FIG_WIDTHS[cfg["width"]]
    fig = plt.figure(figsize=(width, width * float(cfg["height_ratio"])), layout=S.LAYOUT_ENGINE)
    top, bottom = fig.subfigures(2, 1, height_ratios=list(cfg["row_heights"]))
    map_axes = _draw_gp_like_maps(top, cfg)
    _panel_letters(cfg, map_axes[:1], x=float(cfg["map_letter_x"]))
    ax_b, ax_c = bottom.subplots(1, 2)
    _draw_gp_like_readouts(ax_b, ax_c, cfg)
    _panel_letters(cfg, [ax_b, ax_c], start=1, x=float(cfg["readout_letter_xy"][0]),
                   y=float(cfg["readout_letter_xy"][1]))
    _shared_legend(fig, [ax_b, ax_c], extra=_map_legend_handles(dict(cfg["map_legend"])), ncol=int(cfg["legend_ncol"]))
    return S.save_figure(fig, out_dir, FIGURE_NAMES["gp_like"], formats=formats)


# ---------------------------------------------------------------------------
# Is the update coherent?
# ---------------------------------------------------------------------------
def _coherence_cells(cfg: dict[str, Any]) -> pd.DataFrame:
    """Pooled-anchor Part A rows at the nominal level, from every run of the ``coherence`` block."""
    cell = _read_runs(list(cfg["runs"]), "coherence_cell.csv")
    if not cell.empty:
        cell = cell[(cell["pool"] == M.POOLED_ANCHORS) & np.isclose(cell["level"], cell["level"].min())]
    return cell


def _draw_coherence(axes: Sequence[Any], cell: pd.DataFrame, variant: dict[str, Any], cfg: dict[str, Any]) -> None:
    """One coherence panel per metric of ``variant``: median band per engine vs t, against the Bayes value.

    The variant's optional ``xlabel`` (a style.AXIS_LABELS key) replaces the x label and ``ylabels`` (metric ->
    AXIS_LABELS key) the y labels.
    """
    engines = [str(e) for e in cfg["engines"]]
    ylabels = dict(variant.get("ylabels") or {})
    for ax, metric in zip(axes, list(variant["metrics"])):
        ylabel = S.axis_label(str(ylabels.get(metric, metric)))
        if cell.empty or metric not in cell or cell[metric].isna().all():
            _placeholder(ax, "awaiting OMEGA Phase 1")
            ax.set_ylabel(ylabel)
            continue
        M.coherence_panel(ax, cell, metric, engines=engines, yscale=str(variant["yscale"]))
        ax.set_ylabel(ylabel)
        if variant.get("xlabel"):
            ax.set_xlabel(S.axis_label(str(variant["xlabel"])))
        if metric in (variant.get("ylim") or {}):
            ax.set_ylim(*map(float, variant["ylim"][metric]))
        if cfg.get("xticks") is not None:
            ax.set_xticks([float(t) for t in cfg["xticks"]], [str(t) for t in cfg["xticks"]])
        n = _n_channels(cell)
        if n < int(cfg["expected_channels"]) or cell["context_t"].nunique() < 2:
            _stamp(ax, f"{n} channel(s), t = {sorted(cell['context_t'].unique())}")


def render_coherence(cfg: dict[str, Any], out_dir: str, formats: Sequence[str]) -> list[str]:
    """*Is the update coherent?*: Part A coherence readouts vs context size, one figure per variant.

    Each variant of ``cfg["variants"]`` is one figure, written as the item's name plus the variant's ``suffix``:
    the moment readouts (mean drift, total-variance ratio, implied-covariance asymmetry; second moments under the run's
    tail measure, central, G8 convention C) and the CDF readouts that G8 makes the headline (Kolmogorov distance and
    grid total variation of the martingale gap, identical under every tail convention). Each panel is the median over
    channels with its channel-bootstrap interval per engine, against the value every coherent Bayesian model scores
    (drawn by :func:`mechanism.coherence_panel`, as in the legacy ``coherence.svg``). Pooled anchors at the nominal
    level. A variant's optional ``ylim`` (metric -> ``[low, high]``) fixes that panel's y range; the block's optional
    ``xticks`` replaces the one-tick-per-context-size default, whose labels collide once t spans 30-160. A variant's
    ``nrows`` / ``ncols`` lay its panels out (default one row), ``xlabel`` overrides the x label key (a compact
    variant at one column) and ``legend_in_empty`` puts the legend in an unused grid slot.

    Args:
        cfg: The ``coherence`` block of the workshop config.
        out_dir: Destination directory.
        formats: Figure formats.

    Returns:
        Written paths.
    """
    cell = _coherence_cells(cfg)
    written: list[str] = []
    for variant in cfg["variants"]:
        n = len(variant["metrics"])
        nrows = int(variant.get("nrows", 1))
        ncols = int(variant.get("ncols", int(np.ceil(n / nrows))))
        fig, axes = S.figure(variant["width"], nrows=nrows, ncols=ncols, squeeze=False,
                             panel_aspect=float(variant["panel_aspect"]), layout=S.LAYOUT_ENGINE)
        flat = list(axes.ravel())
        for extra in flat[n:]:
            extra.set_axis_off()
        _draw_coherence(flat[:n], cell, variant, cfg)
        _panel_letters(cfg, flat[:n], x=float(variant["letter_x"]), y=float(variant.get("letter_y", 1.04)))
        if variant.get("legend_in_empty") and len(flat) > n:            # a 2 x 2 of three panels: the legend fills slot 4
            handles: dict[str, Any] = {}
            for ax in flat[:n]:
                for h, lab in zip(*ax.get_legend_handles_labels()):
                    handles.setdefault(lab, h)
            flat[n].legend(list(handles.values()), list(handles), loc="center", frameon=False,
                           fontsize=S.FONT_SIZES["legend"])
        else:
            _shared_legend(fig, flat[:n], ncol=int(variant.get("legend_ncol", len(cfg["engines"]))))
        written += S.save_figure(fig, out_dir, FIGURE_NAMES["coherence"] + str(variant["suffix"]), formats=formats)
    return written


# ---------------------------------------------------------------------------
# How TabPFN updates (GP-like + coherent, one double-column figure)
# ---------------------------------------------------------------------------
def render_update(cfg: dict[str, Any], out_dir: str, formats: Sequence[str]) -> list[str]:
    """*How TabPFN updates*: *Is the update GP-like?* and *Is the update coherent?* as one double-column figure.

    Row 1: the change-of-mean maps (a) in the left ``map_fraction`` of the width, the surprise response (b) and update
    vs distance (c) in the rest. Row 2: one coherence variant's panels (d)-(f). Both rows draw the same engines, so
    one legend below serves the figure (user, 2026-11-11: merged to save page area; the single-item figures are still
    rendered). Data, panel drawers and their settings come from the ``gp_like`` and ``coherence`` blocks.

    Args:
        cfg: The ``update`` block (``width``, ``height_ratio``, ``row_heights``, ``map_fraction``,
            ``coherence_variant`` (a ``suffix`` of ``coherence.variants``), letter positions (``map_letter_xy``,
            ``letter_xy`` for (b)-(c), ``coherence_letter_xy`` for the second row), ``legend_ncol``,
            ``gp_like_overrides`` / ``coherence_overrides`` (keys replacing the gp_like block's / the variant's),
            ``coherence_block_overrides`` (keys replacing the coherence block's, e.g. ``runs`` / ``engines``, so row 2
            can draw an engine the single-item coherence figure does not)) with
            the ``gp_like`` and ``coherence`` blocks attached by :func:`render_all`.
        out_dir: Destination directory.
        formats: Figure formats.

    Returns:
        Written paths.
    """
    g, c = dict(cfg["gp_like"]), dict(cfg["coherence"])
    g.update(cfg.get("gp_like_overrides") or {})
    c.update(cfg.get("coherence_block_overrides") or {})        # e.g. runs / engines of row 2 only
    variant = next(v for v in c["variants"] if str(v["suffix"]) == str(cfg["coherence_variant"]))
    variant = {**variant, **(cfg.get("coherence_overrides") or {})}
    S.apply_style()
    width = S.FIG_WIDTHS[cfg["width"]]
    fig = plt.figure(figsize=(width, width * float(cfg["height_ratio"])), layout=S.LAYOUT_ENGINE)
    top, bottom = fig.subfigures(2, 1, height_ratios=list(cfg["row_heights"]))
    frac = float(cfg["map_fraction"])
    left, right = top.subfigures(1, 2, width_ratios=[frac, 1.0 - frac])
    map_axes = _draw_gp_like_maps(left, g)
    ax_b, ax_c = right.subplots(1, 2)
    _draw_gp_like_readouts(ax_b, ax_c, g)
    coh_axes = list(np.atleast_1d(bottom.subplots(1, len(variant["metrics"]))))
    _draw_coherence(coh_axes, _coherence_cells(c), variant, c)
    _panel_letters(cfg, map_axes[:1], x=float(cfg["map_letter_xy"][0]), y=float(cfg["map_letter_xy"][1]))
    _panel_letters(cfg, [ax_b, ax_c], start=1, x=float(cfg["letter_xy"][0]), y=float(cfg["letter_xy"][1]))
    _panel_letters(cfg, coh_axes, start=3, x=float(cfg["coherence_letter_xy"][0]),
                   y=float(cfg["coherence_letter_xy"][1]))
    _shared_legend(fig, [ax_b, ax_c, *coh_axes], extra=_map_legend_handles(dict(g["map_legend"])),
                   ncol=int(cfg["legend_ncol"]))
    return S.save_figure(fig, out_dir, FIGURE_NAMES["update"], formats=formats)


# ---------------------------------------------------------------------------
# Supplement: what the representation encodes (BETA)
# ---------------------------------------------------------------------------
def _read_nominal(path: str) -> pd.DataFrame:
    """A BETA summary CSV at its nominal (lowest) stress level; empty when the file is missing or empty."""
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty or "level" not in df:
        return df
    return df[np.isclose(df["level"], df["level"].min())]


def _beta2_panel(ax: Any, run: str, cfg: dict[str, Any]) -> None:
    """β2: label-token alignment with one belief target vs block, one trace per t, surrogate floor as a grey band."""
    summary = _read_nominal(os.path.join(run, "representation_summary.csv"))
    if summary.empty:
        _placeholder(ax, "awaiting BETA β2")
        return
    sub = summary[(summary["site_set"] == cfg["site_set"]) & (summary["target"] == cfg["target"])]
    ts = sorted(sub["context_t"].unique())
    M._alignment_panel(ax, sub, [str(cfg["readout"])], ts, value=str(cfg["value"]), floor=str(cfg["floor"]),
                       legend=True)
    with open(os.path.join(run, "headline.json"), encoding="utf-8") as fh:
        statistic = json.load(fh)["statistic"]
    ax.set_title(S.BELIEF_TARGET_LABELS.get(cfg["target"], cfg["target"]), fontsize=S.FONT_SIZES["base"])
    ax.set_xlabel(S.axis_label("layer"))
    ax.set_ylabel(S.axis_label(f"headline_{statistic}"))
    ax.set_ylim(*map(float, cfg["ylim"]))
    ax.legend(loc=str(cfg["legend_loc"]), fontsize=S.FONT_SIZES["legend"], ncol=int(cfg["legend_ncol"]))


def _beta1a_panel(ax: Any, run: str, cfg: dict[str, Any]) -> None:
    """β1a: per-site W2 between TabPFN-2.5 and each GP vs t, the GP-fixed vs GP-MLL refit yardstick in grey."""
    sm = _read_nominal(os.path.join(run, "site_match_summary.csv"))
    if sm.empty:
        _placeholder(ax, "awaiting BETA β1a")
        return
    sm = sm[(sm["site_pool"] == cfg["site_pool"]) & (sm["value"] == cfg["value"])]
    own, yard = sm[sm["model"] == M.BELIEF_CODES["own"]], sm[sm["model"] != M.BELIEF_CODES["own"]]
    M.reference_summary_panel(ax, own, str(cfg["value"]), list(dict.fromkeys(own["reference"])),
                              label_fmt=f"{M.arm_style(M.BELIEF_CODES['own']).label} vs {{label}}")
    for (model, ref), part in yard.groupby(["model", "reference"], sort=False):
        part = part.sort_values("context_t")
        ax.plot(part["context_t"], part["median"], color=S.NEUTRAL_GREY, ls=":", marker="o",
                label=f"{M.arm_style(model).label} vs {M.arm_style(ref).label}")
        ax.fill_between(part["context_t"], part["ci_low"], part["ci_high"], color=S.NEUTRAL_GREY,
                        alpha=S.BAND_ALPHA, lw=0)
    ax.set_xscale(str(cfg["xscale"]))
    ax.set_yscale(str(cfg["yscale"]))
    ts = sorted(sm["context_t"].unique())
    ax.set_xticks([float(t) for t in ts], [str(int(t)) for t in ts])
    # W2 spans less than a decade, so a log axis would show no labelled tick: label the configured ones instead
    ax.set_yticks([float(v) for v in cfg["yticks"]], [f"{float(v):g}" for v in cfg["yticks"]])
    ax.minorticks_off()
    ax.set_xlabel(S.axis_label("context_t"))
    ax.set_ylabel(S.axis_label(M.SITE_MATCH_STATS[str(cfg["value"])]))
    ax.legend(loc="best", fontsize=S.FONT_SIZES["legend"])


def _beta1b_panel(ax: Any, run: str, cfg: dict[str, Any]) -> None:
    """β1b: alignment of TabPFN-2.5's implied covariance with each reference covariance vs t."""
    pc = _read_nominal(os.path.join(run, "posterior_cov_summary.csv"))
    if pc.empty:
        _placeholder(ax, "awaiting BETA β1b")
        return
    pc = pc[pc["engine"] == cfg["engine"]]
    M.reference_summary_panel(ax, pc, str(cfg["value"]), [str(r) for r in cfg["references"]],
                              label_fmt="vs {label}")
    ts = sorted(pc["context_t"].unique())
    ax.set_xticks([float(t) for t in ts], [str(int(t)) for t in ts])
    ax.axhline(0.0, color=S.NEUTRAL_GREY, lw=S.REFERENCE_LINE_WIDTH, zorder=0)
    ax.set_xlabel(S.axis_label("context_t"))
    ax.set_ylabel(S.axis_label(str(cfg["ylabel"])))
    ax.legend(loc="best", fontsize=S.FONT_SIZES["legend"])


def _lens_panel(ax: Any, cfg: dict[str, Any]) -> None:
    """Zero-parameter vs tuned lens: one fidelity metric vs block at one t, excluded blocks shaded."""
    summary = _read_nominal(os.path.join(str(cfg["dir"]), "summary.csv"))
    if summary.empty:
        _placeholder(ax, "awaiting the tuned lens")
        return
    part = summary[(summary["context_t"] == int(cfg["t"])) & (summary["value"] == cfg["metric"])]
    blocks = list(M.LENS_EXCLUDED_BLOCKS)
    ax.axvspan(min(blocks) - 0.5, max(blocks) + 0.5, color=S.NEUTRAL_GREY, alpha=S.FAINT_ALPHA, lw=0)
    for variant, label in cfg["variants"].items():
        s = part[part["variant"] == variant].sort_values("layer")
        if cfg["yscale"] == "log":
            # the zero-parameter lens IS the final readout at the last block (KL exactly 0): no point on a log axis
            s = s[s["median"] > 0.0]
        control = variant in cfg["controls"]
        color = S.NEUTRAL_GREY if control else S.model_color("tabpfn_v2_5")
        ls = "--" if control else S.model_style("tabpfn_v2_5").linestyle
        ax.fill_between(s["layer"], s["ci_low"], s["ci_high"], color=color, alpha=S.BAND_ALPHA, lw=0)
        ax.plot(s["layer"], s["median"], color=color, ls=ls, marker=S.model_style("tabpfn_v2_5").marker,
                markersize=S.MARKER_SIZE, markerfacecolor="none" if control else color, label=str(label))
    ax.set_yscale(str(cfg["yscale"]))
    ax.set_title(f"$t$ = {int(cfg['t'])}", fontsize=S.FONT_SIZES["base"])
    ax.set_xlabel(S.axis_label("layer"))
    ax.set_ylabel(S.axis_label(str(cfg["metric"])))
    S.set_integer_xaxis(ax)
    ax.legend(loc="best", fontsize=S.FONT_SIZES["legend"])


def render_beta_supplement(cfg: dict[str, Any], out_dir: str, formats: Sequence[str]) -> list[str]:
    """Supplement *What the representation encodes* (BETA): a 2 x 2 template from the amended BETA run.

    (a) β2: label-token alignment with a belief target vs block (headline statistic of ``headline.json``,
    geometry removed, read against the smooth-field surrogate; G6: decodability, never "GP-like" from a gap).
    (b) β1a: per-site W2 between TabPFN-2.5 and each GP vs t (log-log, so a power-law decrease is a line), with the
    GP-fixed vs GP-MLL refit yardstick. (c) β1b: CKA of TabPFN's implied covariance with each reference covariance
    vs t. (d) zero-parameter vs tuned lens fidelity vs block at one t. Every panel reads an existing summary CSV;
    nothing is recomputed. A missing input leaves a placeholder.

    Args:
        cfg: The ``beta_supplement`` block of the workshop config.
        out_dir: Destination directory.
        formats: Figure formats.

    Returns:
        Written paths.
    """
    run = str(cfg["run"])
    fig, axes = S.figure(cfg["width"], nrows=2, ncols=2, squeeze=False, panel_aspect=float(cfg["panel_aspect"]),
                         layout=S.LAYOUT_ENGINE)
    _beta2_panel(axes[0][0], run, cfg["beta2"])
    _beta1a_panel(axes[0][1], run, cfg["beta1a"])
    _beta1b_panel(axes[1][0], run, cfg["beta1b"])
    _lens_panel(axes[1][1], cfg["lens"])
    _panel_letters(cfg, [ax for row in axes for ax in row], x=float(cfg["letter_x"]))
    return S.save_figure(fig, out_dir, FIGURE_NAMES["beta_supplement"], formats=formats)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _font_scaled(render: Any) -> Any:
    """Wrap a renderer so that its block's optional ``font_scale`` scales every font size and its optional
    ``font_sizes`` (``style.FONT_SIZES`` key -> pt) then sets single sizes (:func:`style.scaled_fonts`)."""
    def wrapped(cfg: dict[str, Any], out_dir: str, formats: Sequence[str]) -> list[str]:
        with S.scaled_fonts(float(cfg.get("font_scale", 1.0)), overrides=cfg.get("font_sizes")):
            return render(cfg, out_dir, formats)
    wrapped.__doc__ = render.__doc__
    return wrapped


RENDERERS = {k: _font_scaled(f) for k, f in {
    "task": render_task, "benchmark": render_benchmark_table, "stress": render_stress_regimes,
    "gp_like": render_gp_like, "coherence": render_coherence, "update": render_update,
    "beta_supplement": render_beta_supplement}.items()}
#: Items whose renderer also reads other blocks of the config (attached under their own keys by :func:`render_all`).
_ATTACHED_BLOCKS: dict[str, tuple[str, ...]] = {"update": ("gp_like", "coherence")}


def _block(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    """One item's config block, with any other block it reads attached (:data:`_ATTACHED_BLOCKS`) and the top-level
    ``panel_letters`` switch (default ``True``) copied in; a block's own ``panel_letters`` key takes precedence."""
    return {**cfg[key], **{k: cfg[k] for k in _ATTACHED_BLOCKS.get(key, ())},
            "panel_letters": bool(cfg[key].get("panel_letters", cfg.get("panel_letters", True)))}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """``override`` laid over ``base``: nested dicts merge key by key, every other value (lists included) replaces."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_workshop_config(config_path: str) -> dict[str, Any]:
    """Read a workshop YAML, resolving an optional ``extends:`` chain.

    A config with ``extends: <path>`` (relative to its own directory) holds only the keys it changes; they are deep-merged
    over the base config (:func:`_deep_merge`), so a variant (e.g. new copies of some figures in another ``out_dir``)
    never duplicates the base's run directories.

    Args:
        config_path: Workshop YAML (``configs/workshop/*.yaml``).

    Returns:
        The resolved config, without the ``extends`` key.

    Raises:
        ValueError: If the ``extends`` chain loops.
    """
    seen: set[str] = set()
    layers: list[dict[str, Any]] = []
    path = os.path.abspath(config_path)
    while path is not None:
        if path in seen:
            raise ValueError(f"Workshop config 'extends' loops back to {path}")
        seen.add(path)
        with open(path, encoding="utf-8") as fh:
            layer = yaml.safe_load(fh) or {}
        layers.append(layer)
        parent = layer.pop("extends", None)
        path = None if parent is None else os.path.abspath(os.path.join(os.path.dirname(path), str(parent)))
    cfg: dict[str, Any] = {}
    for layer in reversed(layers):                                                  # base first, variant last
        cfg = _deep_merge(cfg, layer)
    return cfg


def render_all(config_path: str, only: Sequence[str] | None = None, out_dir: str | None = None) -> list[str]:
    """Render every workshop item named in the config (or ``only`` those).

    Args:
        config_path: Workshop YAML (``configs/workshop/*.yaml``).
        only: Item keys of :data:`FIGURE_NAMES` to render (``None`` = every item the config has).
        out_dir: Directory to write into instead of the config's ``out_dir`` (e.g. a cross-dataset table rendered
            next to the benchmark runs rather than into the paper folder).

    Returns:
        Written paths.

    Raises:
        KeyError: If ``only`` names an unknown item.
    """
    cfg = load_workshop_config(config_path)
    items = list(only) if only else [k for k in RENDERERS if k in cfg]
    unknown = [k for k in items if k not in RENDERERS]
    if unknown:
        raise KeyError(f"Unknown workshop item(s) {unknown}; expected {list(RENDERERS)}.")
    written: list[str] = []
    for key in items:
        written += RENDERERS[key](_block(cfg, key), out_dir or cfg["out_dir"], tuple(cfg["formats"]))
    return written
