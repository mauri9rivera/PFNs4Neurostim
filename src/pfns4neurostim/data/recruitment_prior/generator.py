"""One synthetic recruitment-curve training task from the declared generator config (plan Step 3).

Composes the Step 2 axes in the declared sampling order (``.research_assistant/docs/technical-notes/generator_spec.md``,
"Sampling order for one task") into a :class:`CurveTask`. :mod:`.shards` writes many of them to disk.

Public contract (what :mod:`.shards` codes against): :class:`CurveTask`, :data:`KnobValue`, :data:`SPLITS`,
:func:`generator_id`, :func:`task_rng`, :func:`sample_curve_task`.

**Knob record.** ``CurveTask.knobs`` is one flat dict, the manifest row of the task. It is the union of

* the shape-side record ``CurveParams.knobs()`` (``family``, ``moment_case``, ``s50``, ``threshold``, ``rise_width``,
  ``offset``, ``rise``, ``magnitude_mode``, ``outlier_*`` and the family extras ``inflection`` / ``asymmetry``);
* the solved noise record ``NoiseParams.record()`` (``sigma_floor``, ``floor_mean``, ``floor_cv``, ``snr_db_target``,
  ``floor_share`` or ``floor_sd_over_rise``, ``c1_over_c2``, ``c1``, ``c2``; or ``beyond_floor_sd`` for beyond-range curves);
* the placement record (``placement``, ``n_levels``, ``n_repeats``) and the query record (``query_mode``, and
  ``query_centres`` in ``around_rise`` mode). The spec's
  manifest column ``query_mode_share`` is represented by the recorded ``query_mode``: a single task draws one mode,
  and the share over a split is the mean of ``query_mode == <mode>`` across its manifest rows;
* ``context_regime``, ``n_context``, ``n_resampled`` (redraws of a flat visible-curve draw), ``snr_db_achieved``
  (closed-form SNR of the solved noise on the store grid; absent for beyond-range curves, where it is undefined),
  ``flat_context_flag`` and the family's native parameters prefixed ``native_`` (``native_a``, ``native_b``, ...).

A value that does not exist for a task (``None``) is absent from the dict, never NaN. A key written by two records
raises instead of overwriting.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Union

import numpy as np

from pfns4neurostim.data.recruitment_prior import axes, noise, placement
from pfns4neurostim.seeding import rng_for

__all__ = ["CurveTask", "KnobValue", "SPLITS", "generator_id", "task_rng", "sample_curve_task"]

#: A manifest cell: every knob is a number, a string or a flag; a knob that does not exist for a task is absent.
KnobValue = Union[float, int, str, bool]
#: Task splits and the config key of their base seed (disjoint seed streams).
SPLITS: dict[str, str] = {"train": "seed", "validation": "validation_seed", "test": "test_seed"}

#: Length of :func:`generator_id` in hex characters (same convention as ``config._environment_hash``).
_ID_HEX_CHARS = 12
#: Prefix of the family's native parameters in the knob record.
_NATIVE_PREFIX = "native_"


@dataclass(frozen=True)
class CurveTask:
    """One training task: a noisy context, noisy query trials and the truth behind them.

    Attributes:
        index: Task index within its split.
        split: ``'train'``, ``'validation'`` or ``'test'`` (a key of :data:`SPLITS`).
        x_context: Context intensities in [0, 1], shape [n_context].
        y_context: Context responses (positive, finite), shape [n_context].
        x_query: Query intensities in [0, 1], shape [n_query].
        y_query: Noisy query responses (the training targets), shape [n_query].
        mean_grid: Expected response ``noise.expected_response`` on ``linspace(0, 1, store.mean_grid_points)``,
            shape [mean_grid_points].
        threshold: True threshold (family convention, ``CurveParams.threshold``).
        s50: True half-maximal intensity.
        flat_context_flag: ``std(y_context) / rise < store.flat_context_sd``; the task is kept, never resampled.
        knobs: Flat record of every sampled or solved value (one manifest row). Keys that do not exist for this task
            are absent, never NaN.
    """

    index: int
    split: str
    x_context: np.ndarray
    y_context: np.ndarray
    x_query: np.ndarray
    y_query: np.ndarray
    mean_grid: np.ndarray
    threshold: float
    s50: float
    flat_context_flag: bool
    knobs: dict[str, KnobValue]


def generator_id(cfg: Mapping[str, Any]) -> str:
    """Short, stable hash of the resolved generator config (two configs never share an id).

    SHA-1 over the canonical JSON of the config (sorted keys, fixed separators, floats as ``repr`` writes them), first
    12 hex characters. Key order does not change the id; any value change does (``1`` and ``1.0`` differ, as written).

    Args:
        cfg: The resolved generator config (plain nested dicts, lists, numbers, strings).

    Returns:
        12 lowercase hex characters.
    """
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:_ID_HEX_CHARS]


def task_rng(cfg: Mapping[str, Any], split: str, index: int) -> np.random.Generator:
    """The random stream of task ``index`` of ``split``.

    ``seeding.rng_for(generator_id(cfg), split, index, base_seed=int(cfg[SPLITS[split]]))``: one stream per task, so
    a task reproduces whatever the order or the worker count of the shard writer.

    Args:
        cfg: The resolved generator config.
        split: ``'train'``, ``'validation'`` or ``'test'``.
        index: Task index within the split.

    Returns:
        A seeded generator.

    Raises:
        ValueError: If ``split`` is not a key of :data:`SPLITS`.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLITS)}.")
    return rng_for(generator_id(cfg), split, index, base_seed=int(cfg[SPLITS[split]]))


def _plain(value: Any) -> Any:
    """Convert a NumPy scalar to the matching Python scalar (manifest cells are plain Python values)."""
    return value.item() if isinstance(value, np.generic) else value


def _merge_records(index: int, split: str, **records: Mapping[str, Any]) -> dict[str, KnobValue]:
    """Union of knob records; ``None`` values are dropped and a key written twice raises.

    Args:
        index: Task index (for the error message).
        split: Task split (for the error message).
        **records: Named records to merge.

    Returns:
        The flat knob dict.

    Raises:
        ValueError: If two records share a key.
    """
    merged: dict[str, KnobValue] = {}
    owner: dict[str, str] = {}
    for name, record in records.items():
        for key, value in record.items():
            if value is None:
                continue
            if key in merged:
                raise ValueError(f"task {index} ({split}): knob {key!r} is written by both record {owner[key]!r} "
                                 f"and record {name!r}.")
            merged[key] = _plain(value)
            owner[key] = name
    return merged


def _check_finite(index: int, split: str, knobs: Mapping[str, KnobValue], **arrays: Union[np.ndarray, float]) -> None:
    """Fail fast on any non-finite array or numeric knob (generator_spec "Fail fast").

    Args:
        index: Task index.
        split: Task split.
        knobs: The assembled knob record.
        **arrays: Named arrays or scalars that must be finite.

    Raises:
        ValueError: Naming the task index, the split, the offending entries and the knob values.
    """
    bad = [name for name, value in arrays.items() if not np.all(np.isfinite(np.asarray(value, dtype=np.float64)))]
    bad += [f"knob {key}" for key, value in knobs.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and not np.isfinite(value)]
    if bad:
        raise ValueError(f"task {index} ({split}): non-finite value(s) in {bad}; knobs = {dict(knobs)!r}")


def sample_curve_task(cfg: Mapping[str, Any], rng: np.random.Generator, index: int = 0,
                      split: str = "train") -> CurveTask:
    """Draw one :class:`CurveTask` in the declared sampling order.

    Order (generator_spec "Sampling order for one task"): visible curve (family, recruitment moment, steepness,
    magnitude, outliers; flat draws are redrawn within family and case), noise knobs and their solve on the store
    grid, context size (random by regime, or fixed by task index in the test config), context placement, query intensities, then the responses (context first, then query).

    Args:
        cfg: The resolved generator config (``configs/generator/recruitment_prior_mvp.yaml``).
        rng: Random generator, normally :func:`task_rng` of ``(cfg, split, index)``.
        index: Task index within the split (recorded, and named in errors).
        split: ``'train'``, ``'validation'`` or ``'test'``.

    Returns:
        The task; arrays are float64.

    Raises:
        ValueError: If ``split`` is unknown, knob records collide, or any array or knob is non-finite.
        NotImplementedError: If the outlier axis draws ``some`` (weight 0 in the minimal first version; plan Stage 3).
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLITS)}.")
    params, curve, n_resampled = axes.sample_visible_curve(cfg, rng)
    if params.outlier_mode != "none":
        raise NotImplementedError(
            f"outlier mode {params.outlier_mode!r} drawn for task {index} ({split}): outliers have weight 0 in the "
            "minimal first version and are implemented in plan Stage 3 (generator_spec Axis 6).")

    store = cfg["store"]
    x_grid = np.linspace(0.0, 1.0, int(store["mean_grid_points"]))                  # [n_grid]
    mu_grid = curve(x_grid)                                                          # [n_grid]
    knobs_noise = noise.sample_noise_knobs(cfg["noise"], params.moment_case, rng)
    solved = noise.solve_noise(mu_grid, params.offset, knobs_noise, cfg["noise"], rise=params.rise)

    regime, n_context = placement.sample_context_size(cfg["context_size"], rng, index)
    x_context, placement_record = placement.place_context(cfg["placement"], n_context, rng)   # [n_context]
    window = placement.RiseWindow(onset=curve.level_intensity(curve.shape.rise_fractions[0]), s50=params.s50,
                                  width=params.rise_width)
    x_query, query_record = placement.sample_query(cfg["query"], rng, window)                  # [n_query]

    y_context = noise.draw_responses(curve(x_context), params.offset, solved, rng)   # [n_context]
    y_query = noise.draw_responses(curve(x_query), params.offset, solved, rng)       # [n_query]
    mean_grid = noise.expected_response(mu_grid, solved)                             # [n_grid]

    flat_context_flag = bool(np.std(y_context) / params.rise < float(store["flat_context_sd"]))

    snr_achieved = None if solved.snr_db is None else noise.analytic_snr_db(mu_grid, params.offset, solved)
    knobs = _merge_records(
        index, split,
        shape=params.knobs(),
        noise=solved.record(),
        placement=placement_record,
        query=query_record,
        derived={"context_regime": regime, "n_context": n_context, "n_resampled": n_resampled,
                 "snr_db_achieved": snr_achieved, "flat_context_flag": flat_context_flag},
        native={f"{_NATIVE_PREFIX}{key}": value for key, value in curve.native_params().items()})

    _check_finite(index, split, knobs, x_context=x_context, y_context=y_context, x_query=x_query, y_query=y_query,
                  mean_grid=mean_grid, threshold=params.threshold, s50=params.s50)
    return CurveTask(
        index=index, split=split,
        x_context=np.asarray(x_context, dtype=np.float64), y_context=np.asarray(y_context, dtype=np.float64),
        x_query=np.asarray(x_query, dtype=np.float64), y_query=np.asarray(y_query, dtype=np.float64),
        mean_grid=np.asarray(mean_grid, dtype=np.float64), threshold=float(params.threshold),
        s50=float(params.s50), flat_context_flag=flat_context_flag, knobs=knobs)
