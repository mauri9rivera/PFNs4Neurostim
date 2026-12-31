"""Canonical figure style for every PFNs4Neurostim deliverable.

Single source of truth for figure geometry, typography, model colours/labels
and axis wording. **Every** figure-producing function (and every agent writing
one) must import from this module instead of hardcoding colours, labels,
figure sizes or axis strings.

Decisions settled with the user on 2026-09-18 (JNE / IOP submission target):

* Geometry: single-column default (8.3 cm), with named width tokens
  (``single`` / ``onehalf`` / ``double``) selectable per figure.
* Typography: Arial/Helvetica, base 9 pt (JNE floor is ~7 pt at final size;
  9 pt keeps single-column panels legible after scaling).
* Output: SVG only by default (vector, fonts kept as text). PNG/PDF are
  opt-in via ``save_figure(..., formats=("svg", "png"))`` at 600 dpi.
* Palette: Okabe-Ito, colour *family* carries model family - PFNs cool,
  GPs warm, non-learning baselines grey - so the PFN-vs-GP contrast survives
  grayscale printing and the common colour-vision deficiencies.
* Model labels: compact code-like (``TabPFN-2.5``, ``GP-MLL``, ``GP-fixed``,
  ``GP-oracle``, ``Random``).
* Stress vocabulary: roadmap jargon is canonical in code, figures and text
  (``knob``, ``level``, ``K2``, ``synthetic``/``draws``, ``breakdown point``).
"""
from __future__ import annotations

import colorsys
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence, Union

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "derive_family",
    "perceptual_distance",
    "knob_x_label",
    "KNOB_X_LABELS",
    "R2_AXIS_FLOOR",
    "PANEL_ASPECT",
    "DECORATION_HEIGHT",
    "SEQUENTIAL_CMAP",
    "DIVERGING_CMAP",
    "OUTLINE_COLOR",
    "REFERENCE_LINE_WIDTH",
    "SIGN_HATCH",
    "SIGN_HATCH_COLOR",
    "FIG_WIDTHS",
    "FONT_SIZES",
    "scaled_fonts",
    "ANCHOR_PFN",
    "ANCHOR_GP",
    "NEUTRAL_GREY",
    "REFERENCE_FLOOR_COLOR",
    "REFERENCE_CEILING_COLOR",
    "REFERENCE_BAND_ALPHA",
    "RANK_PLACEMENT_TICKS",
    "RANK_PLACEMENT_MIDLINE_LABEL",
    "RATIO_PLACEMENT_TICKS",
    "LEVEL_CMAP",
    "ACQUISITION_ORDER",
    "ACQUISITION_LINESTYLES",
    "READOUT_LINESTYLES",
    "READOUT_LABELS",
    "BELIEF_TARGET_LABELS",
    "SITE_POOL_LINESTYLES",
    "SURROGATE_BAND_LABEL",
    "SUBJECT_COLOR_RANGE",
    "SUBJECT_MARKERS",
    "SUBJECT_LABEL",
    "LINK_REFERENCE_TITLES",
    "LINK_SLOPE_NOTE",
    "LINK_TITLE",
    "SURPRISE_REFERENCE_TITLE",
    "ENGINE_LABELS",
    "ADAPTATION_NOTES",
    "PENDING_RECOMPUTE_LABEL",
    "TABLE_METRIC_LABELS",
    "TABLE_SUMMARY_TEXT",
    "TABLE_PARAMS_HEADER",
    "TABLE_PARAMS_TEXT",
    "TABLE_ACQUISITION_TEXT",
    "TABLE_HEADLINE_ACQUISITION",
    "DRAFT_STAMP_COLOR",
    "HYPC_LINE_ONLY_ENGINES",
    "HYPC_BAND_N_BOOT",
    "HYPC_BAND_CI",
    "HYPC_BAND_SEED",
    "subject_style",
    "set_integer_xaxis",
    "derive_shade",
    "acquisition_style",
    "ModelStyle",
    "MODEL_STYLES",
    "MODEL_ORDER",
    "AXIS_LABELS",
    "KNOB_LABELS",
    "KNOB_X_AXIS",
    "KNOB_SYMBOLS",
    "KNOB_SHORT_LABELS",
    "KNOB_PARAM_LABELS",
    "NOMINAL_MARKER_COLOR",
    "NOMINAL_MARKER_LABEL",
    "CALIBRATION_TARGET_COLOR",
    "CALIBRATION_TARGET_LABEL",
    "NO_BREAKDOWN_LABEL",
    "BREAKDOWN_RULE_NOTE",
    "ONLINE_Y_SCALER_LABELS",
    "CALIBRATION_TARGET_LABELS",
    "mark_nominal",
    "snr_series_label",
    "DEMO_LABELS",
    "PRIOR_CHECK_COLORS",
    "PRIOR_CHECK_SOURCE_LABELS",
    "PRIOR_CHECK_GROUP_TITLES",
    "PRIOR_CHECK_HIST_BINS",
    "PRIOR_CHECK_CURVE_ALPHA",
    "PRIOR_CHECK_HIST_ALPHA",
    "DATASET_LABELS",
    "GT_MODE_LABELS",
    "apply_style",
    "figure",
    "axis_label",
    "METRIC_GOALS",
    "metric_label",
    "model_style",
    "model_label",
    "model_color",
    "model_palette",
    "plot_kwargs",
    "panel_letters",
    "save_figure",
]

# ---------------------------------------------------------------------------
# Geometry (inches). JNE column widths: 8.3 cm single, 17.6 cm double.
# ---------------------------------------------------------------------------
FIG_WIDTHS: dict[str, float] = {
    "single": 3.27,    # 8.3 cm  - default
    "onehalf": 4.90,   # 12.4 cm
    "double": 6.93,    # 17.6 cm
    # Beyond the JNE print grid, for multi-panel *analysis* figures only (Hyp C mechanism panels, the
    # placement strip, the regime heatmaps). Added 2026-09-27: an 8-panel row at 'double' leaves 1.7 in
    # per panel, which tangles tick labels and panel titles. These are diagnostic figures that are
    # cropped or split before submission, so they are allowed to exceed the column width.
    "wide": 10.00,     # 25.4 cm
    "full": 13.50,     # 34.3 cm
}

DEFAULT_WIDTH: str = "single"
#: Height / width of EVERY panel, whatever the panel count (settled 2026-09-25): a row of many panels no
#: longer flattens into a strip, so trajectories stay separable and panel titles have room.
PANEL_ASPECT: float = 1.5
#: Extra figure height (inches) for the suptitle and a legend placed outside the axes, so the constrained
#: layout takes that room from here rather than from the panels.
DECORATION_HEIGHT: float = 0.6
#: Lower display limit of every R^2 axis. The data are never clipped, only the view: a poorly fitted
#: surrogate reaches R^2 far below it (GP-fixed reaches -55), which would flatten every other curve.
R2_AXIS_FLOOR: float = -1.0
#: Layout engine that keeps axis labels, titles and shared legends apart.
LAYOUT_ENGINE: str = "constrained"
#: Colormaps of the regime surfaces (S5): sequential for a metric, diverging (centred on 0) for a
#: model difference. Both are perceptually uniform and colour-blind safe.
SEQUENTIAL_CMAP: str = "viridis"
DIVERGING_CMAP: str = "RdBu_r"
#: Colour of the outline marking non-inferior cells on a difference surface.
OUTLINE_COLOR: str = "#000000"

FONT_SIZES: dict[str, float] = {
    "base": 9.0,
    "axis_label": 9.0,
    "tick": 8.0,
    "legend": 8.0,
    "title": 9.0,
    "panel_letter": 10.0,
    "annotation": 7.5,
}

LINE_WIDTH: float = 0.9
#: Width of reference and guide lines (zero lines, Bayes values, identity diagonals). Was LINE_WIDTH / 2 = 0.45 pt
#: until 2026-11-17; the AAAI-27 kit forbids strokes thinner than 0.5 pt ("Drawings").
REFERENCE_LINE_WIDTH: float = 0.5
#: Hatch drawn over the cells of a diverging map that carry a negative value, so the sign survives a grayscale print
#: (AAAI-27 kit, "Using Color"; added 2026-11-17 for the exemplar change maps). Matplotlib hatch pattern and colour.
SIGN_HATCH: str = "////"
SIGN_HATCH_COLOR: str = "#4D4D4D"
MARKER_SIZE: float = 3.0
BAND_ALPHA: float = 0.18   # shaded CI bands
FAINT_ALPHA: float = 0.20  # per-channel spaghetti lines
SAVE_DPI: int = 600
FONT_FAMILY: tuple[str, ...] = ("Arial", "Helvetica", "DejaVu Sans")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
#: A Matplotlib linestyle: a named style (``'-'``, ``'--'``, ...) or an ``(offset, (on, off, ...))`` dash
#: pattern, which the GP family needs once it has more members than named dashed styles.
Linestyle = Union[str, tuple[float, tuple[float, ...]]]


@dataclass(frozen=True)
class ModelStyle:
    """Canonical plotting identity of one surrogate model.

    Attributes:
        label: Display string used in legends, tables and captions.
        color: Hex colour (Okabe-Ito family).
        linestyle: Matplotlib linestyle: a named style or an ``(offset, dashes)`` pattern.
        marker: Matplotlib marker.
        family: ``'pfn'``, ``'gp'`` or ``'baseline'``.
        zorder: Draw order; headline models sit on top.
    """

    label: str
    color: str
    linestyle: Linestyle = "-"
    marker: str = "o"
    family: str = "pfn"
    zorder: int = 2


# ---------------------------------------------------------------------------
# Palette: two anchors, everything else derived
# ---------------------------------------------------------------------------
#: The only two literal model colours in the package (Okabe-Ito blue / vermillion).
#: Every other model and acquisition colour is derived from them by
#: :func:`derive_shade`, so the palette is a rule rather than a list.
ANCHOR_PFN: str = "#0072B2"   # TabPFN-2.5 (cool = PFN family)
ANCHOR_GP: str = "#D55E00"    # GP-MLL (warm = GP family)
NEUTRAL_GREY: str = "#999999"  # non-learning baselines

#: Colours of the *reference* bands in the Hyp C placement figures (prior floor, noise ceiling).
#: A **crimson/pink family**, chosen 2026-09-30, and deliberately NOT the model anchors: until 2026-09-27 the
#: floor was ANCHOR_PFN and the ceiling ANCHOR_GP, which mean TabPFN-2.5 and GP-MLL in every other figure, so
#: a reader trained on the rest of the paper read the noise ceiling as the GP. Greys fixed that but competed
#: with NEUTRAL_GREY (the non-learning baselines) and with every unlabelled line in a busy panel, so the
#: references are now chromatic in the one hue region no other token occupies: ANCHOR_PFN is blue, ANCHOR_GP
#: vermillion, and LEVEL_CMAP (viridis) runs blue-purple -> green -> yellow, leaving crimson/pink free. The
#: two are told apart by lightness, an edge linestyle and a legend entry. (They were also the two ends of the
#: placement-surface colormap until 2026-10-07; that heatmap now uses SEQUENTIAL_CMAP, whose lightness range the
#: crimson -> pink ramp lacked.)
REFERENCE_FLOOR_COLOR: str = "#C2185B"
REFERENCE_CEILING_COLOR: str = "#F48FB1"
#: Fill alpha and edge style of those bands (a dark band at BAND_ALPHA is indistinguishable from a light one).
REFERENCE_BAND_ALPHA: float = 0.25
REFERENCE_FLOOR_LINESTYLE: str = "-"
REFERENCE_CEILING_LINESTYLE: str = "--"
#: Named tick positions of a **rank**-placement colourbar or axis, as ``(value, label)`` pairs. The rank's
#: endpoints are not the ratio's: 0 means the channel sits below *every* reference map and 1 above every one,
#: while 0.5 means it falls between the two reference clouds -- so the ratio's "prior floor" / "noise ceiling"
#: wording cannot be reused here. Lives in style.py because it is an axis string (G4).
RANK_PLACEMENT_TICKS: tuple[tuple[float, str], ...] = (
    (0.0, "0 (below all refs.)"),
    (0.5, "0.5 (between)"),
    (1.0, "1 (above all refs.)"),
)
#: Legend label of the between-clouds guide line at 0.5 on a rank-placement axis.
RANK_PLACEMENT_MIDLINE_LABEL: str = "Between references (rank = 0.5)"
#: Named tick positions of the frozen **ratio** placement's colourbar, kept distinct from the rank's above.
RATIO_PLACEMENT_TICKS: tuple[tuple[float, str], ...] = (
    (0.0, "0 (prior floor)"),
    (0.5, "0.5"),
    (1.0, "1 (noise ceiling)"),
)
#: Sequential colormap for an ordered *stress level* series (the K2 ladder in the placement trajectory).
#: Replaces grey shades, which collided with the achromatic reference bands above.
LEVEL_CMAP: str = "viridis"

#: Colour of the **default-regime marker**: the vertical slice naming the unstressed level of the dataset in
#: every stress figure (user, 2026-10-12). A deep violet, the last hue region no other token occupies --
#: ANCHOR_PFN is blue, ANCHOR_GP vermillion, REFERENCE_* crimson/pink, LEVEL_CMAP viridis. It is chromatically
#: closest to viridis's dark end, so a level series drawn with LEVEL_CMAP must start above its floor (the
#: mechanism figures sample ``0.1 + 0.8 * i / (n - 1)``, which is still blue-violet: the marker is told apart
#: from it by being a dashed *vertical* line with an arrow and a label, never a data series).
NOMINAL_MARKER_COLOR: str = "#6A1B9A"
#: Linestyle and width of that marker, so every figure draws the same line.
NOMINAL_MARKER_LINESTYLE: str = (0, (4, 2))
NOMINAL_MARKER_LINEWIDTH: float = 1.0

#: Horizontal guide at the value a perfectly calibrated predictive scores (coverage 0.5 / 0.9, ECE 0) in the
#: E12 calibration-under-stress figure (2026-10-21). A dark grey, thin and solid, drawn under the data: darker
#: than NEUTRAL_GREY so it is never read as the Random baseline, and horizontal and labelled so it is never
#: read as a PFN (solid) model line.
CALIBRATION_TARGET_COLOR: str = "#4D4D4D"
CALIBRATION_TARGET_LINESTYLE: str = "-"
CALIBRATION_TARGET_LINEWIDTH: float = 0.6
CALIBRATION_TARGET_LABEL: str = "Perfect calibration"
#: Legend entry of the open marker that the E10 breakdown panel draws at the harshest level of the ladder when a
#: model never breaks down at that budget (a gap would read as "missing", not as "robust").
NO_BREAKDOWN_LABEL: str = "Open marker: no breakdown on the ladder"
#: Panel title of the E10 breakdown panel. The breakdown rule is *relative to the reference model* (the reason
#: ``breakdown_vs_budget.svg`` was dropped), so the panel states it where it is read.
BREAKDOWN_RULE_NOTE: str = "Rule: non-inferior to {reference} (margin {margin:g})"
#: Wording of each ``experiment.online_y_scaler`` setting, for figure titles: calibration is only comparable
#: within one setting, so every calibration figure states the one it was computed under.
#: What the E12 calibration metrics are scored against, for figure titles. ``bo_runner`` scores the predictive of
#: the *noisy observations* against the *noise-free* ground-truth mean map, so every figure names that target
#: (user, 2026-10-21) instead of letting "coverage" read as coverage of new trials.
CALIBRATION_TARGET_LABELS: dict[str, str] = {
    "ground_truth_mean": "coverage of the ground-truth mean map",
}
ONLINE_Y_SCALER_LABELS: dict[str, str] = {
    "none": "offline y-scaling",
    "minmax": "online y min-max",
    "zscore": "online y z-score",
}

#: Lightness band (HLS) that derived shades walk; bounded so shades stay mutually
#: distinguishable, lighter than either anchor, and never wash out on white.
SHADE_LIGHTNESS_BAND: tuple[float, float] = (0.48, 0.78)


def derive_shade(
    anchor_hex: str,
    rank: int,
    n: int,
    band: tuple[float, float] = SHADE_LIGHTNESS_BAND,
) -> str:
    """Derive the ``rank``-th of ``n`` shades of an anchor colour.

    The hue and saturation of the anchor are held; lightness walks monotonically
    over ``band``. Deterministic and order-stable (stdlib ``colorsys`` only).

    Args:
        anchor_hex: Anchor colour, ``'#RRGGBB'``.
        rank: Zero-based position among the ``n`` shades.
        n: Number of shades in the family (>= 1).
        band: ``(low, high)`` HLS lightness range to walk.

    Returns:
        Hex colour ``'#RRGGBB'``.

    Raises:
        ValueError: If ``rank`` is outside ``[0, n)`` or the band is invalid.
    """
    if not 0 <= rank < n:
        raise ValueError(f"derive_shade: rank {rank} outside [0, {n}).")
    lo, hi = band
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"derive_shade: invalid lightness band {band}.")
    r, g, b = (int(anchor_hex[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    h, _, sat = colorsys.rgb_to_hls(r, g, b)
    frac = 0.0 if n == 1 else rank / (n - 1)
    r2, g2, b2 = colorsys.hls_to_rgb(h, lo + frac * (hi - lo), sat)
    return "#{:02X}{:02X}{:02X}".format(*(round(c * 255) for c in (r2, g2, b2)))


def _srgb_to_lab(hex_color: str) -> np.ndarray:
    """Convert ``'#RRGGBB'`` to CIE L*a*b* (D65).

    Args:
        hex_color: Colour, ``'#RRGGBB'``.

    Returns:
        Array ``[3]`` holding ``L*, a*, b*``.
    """
    rgb = np.array([int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])          # [3]
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)       # [3]
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) @ lin
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])                                     # [3] relative to D65 white
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)      # [3]
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def perceptual_distance(hex_a: str, hex_b: str) -> float:
    """CIE76 colour difference (Delta E) between two colours; above ~20 they read as clearly different.

    Args:
        hex_a: First colour, ``'#RRGGBB'``.
        hex_b: Second colour, ``'#RRGGBB'``.

    Returns:
        The Euclidean distance in L*a*b*.
    """
    return float(np.linalg.norm(_srgb_to_lab(hex_a) - _srgb_to_lab(hex_b)))


#: Hue band (HLS hue, 0-1) each family's derived colours may occupy. The families never overlap, so the
#: PFN-vs-GP reading always survives, and each family's *anchor* keeps the canonical cool/warm identity.
#:
#: Widened 2026-09-27. The previous PFN band (0.47, 0.68) was only 0.21 wide, so six non-anchor PFNs were
#: all some shade of blue-violet: TabICL and TabFM sat 44 dE apart and read as the same colour in a line
#: plot. Widening the bands (PFN green -> cyan -> blue -> violet -> magenta, GP red -> orange -> gold)
#: lifts the worst within-family separation from 26.6 to 40.9 dE, with TabICL-vs-TabFM at 190 dE. The
#: allocation is still over every *registered* model, not the models in one figure, because a model must
#: keep one colour across every figure in the paper.
FAMILY_HUE_BAND: dict[str, tuple[float, float]] = {"pfn": (0.33, 0.92), "gp": (0.0, 0.20)}
#: Candidate lightness / saturation / hue-step grids searched by :func:`derive_family`. The lightness cap
#: keeps every derived colour visible on white.
DERIVED_LIGHTNESS: tuple[float, ...] = (0.25, 0.32, 0.4, 0.48, 0.56, 0.64)
DERIVED_SATURATION: tuple[float, ...] = (0.45, 0.65, 0.85)
DERIVED_HUE_STEPS: int = 15
#: CIE L* window a derived colour must fall in: dark enough to read on white, light enough to stay off black.
DERIVED_LSTAR_RANGE: tuple[float, float] = (32.0, 68.0)


def derive_family(
    anchor_hex: str,
    n: int,
    hue_band: tuple[float, float],
    *,
    avoid: Sequence[str] = (),
) -> tuple[str, ...]:
    """Derive ``n`` mutually distinguishable colours of one family from its anchor.

    Greedy farthest-point selection in CIE L*a*b*: each pick is the candidate (hue inside ``hue_band``,
    lightness and saturation from fixed grids) whose *smallest* distance to everything already chosen is
    largest. The first picks are therefore maximally different from the anchor and from each other, and
    later ones fill the gaps. Deterministic: it depends only on the arguments.

    Args:
        anchor_hex: The family anchor, ``'#RRGGBB'``; never returned, always kept at a distance.
        n: Number of colours to derive (>= 0).
        hue_band: ``(low, high)`` HLS hue range the picks must stay inside.
        avoid: Further colours to stay away from (the other family's anchor, the baseline grey).

    Returns:
        ``n`` hex colours, in pick order (pick 0 is the most distinct from the anchor).

    Raises:
        ValueError: If ``n`` is negative or the band is invalid.
    """
    if n < 0:
        raise ValueError(f"derive_family: n={n} must be >= 0.")
    lo, hi = hue_band
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError(f"derive_family: invalid hue band {hue_band}.")
    candidates: list[str] = []
    for step in range(DERIVED_HUE_STEPS):
        hue = lo + (hi - lo) * step / (DERIVED_HUE_STEPS - 1)
        for light in DERIVED_LIGHTNESS:
            for sat in DERIVED_SATURATION:
                r, g, b = colorsys.hls_to_rgb(hue, light, sat)
                hex_color = "#{:02X}{:02X}{:02X}".format(*(round(c * 255) for c in (r, g, b)))
                if DERIVED_LSTAR_RANGE[0] <= _srgb_to_lab(hex_color)[0] <= DERIVED_LSTAR_RANGE[1]:
                    candidates.append(hex_color)
    chosen: list[str] = []
    fixed = [anchor_hex, *avoid]
    for _ in range(n):
        taken = fixed + chosen
        best = max(
            (c for c in dict.fromkeys(candidates) if c not in taken),
            key=lambda c: (min(perceptual_distance(c, t) for t in taken), c),
        )
        chosen.append(best)
    return tuple(chosen)


#: Legend / table ordering: headline pair first, then the GP ladder, then baselines.
#: It also fixes each derived model's pick rank within its family (:func:`derive_family`), so the models that
#: are plotted together most often (TabICL next to TabPFN, GP-fixed next to GP-MLL) come first and get the
#: most distinct colours.
MODEL_ORDER: tuple[str, ...] = (
    "tabpfn_v2_5",
    "gp_mll",
    "gp_naive",
    "gp_oracle",
    "gp_deep_kernel",
    "gp_mll_lbfgs",
    "gp_bayes",  # added 2026-10-15 without moving any existing GP colour
    "gp_mll_frozen",  # added 2026-10-19 (Hypothesis C1 reference) without moving any GP colour
    "gp_static",  # drift forecasters (Hyp E, 2026-11-25): appended after the GP members so no colour moves
    "gp_drift",
    "gp_forget",
    "gp_periodic_fixed",  # synthetic drift v2 (2026-12-25): appended after the GP members so no colour moves
    "gp_periodic_learned",
    "tabicl",
    "tabpfn_v3_5",
    "causilo",
    "tabfm",
    "pfns4bo",
    "tabflex",
    "mitra",
    "tabpfn_v2_5_t",  # drift forecasters (Hyp E, 2026-11-25): appended after the PFN members so no colour moves
    "tabpfn_recency",
    "tabpfn_v2_5_rcft",  # TabPFN-2.5 finetuned on the recruitment-curve prior (2026-12-07): after the PFN members, so no colour moves
    "random",
    "persistence",
    "boltzmann",  # parametric comparator of the NINDS TMS reconstruction (Hyp D, 2026-11-26); grey, moves no colour
    "observed_mean",  # BED reconstruction no-model baseline (Hyp D, 2026-11-26); grey, moves no colour
    "hbmep_rectified_logistic",  # hbMEP comparators (Hyp D, 2026-12-02); baseline family, grey, move no colour
    "hbmep_logistic5",
    "separable_product",  # BED separable product baseline (Hyp D E4, 2026-12-04); grey, moves no colour
)

#: ``key -> (label, linestyle, marker, family, zorder)``; colours come from the anchors.
_MODEL_SPECS: dict[str, tuple[str, Linestyle, str, str, int]] = {
    "tabpfn_v2_5": ("TabPFN-2.5", "-", "o", "pfn", 5),
    "pfns4bo": ("PFNs4BO", "-", "^", "pfn", 3),
    "tabflex": ("TabFlex", "-", "<", "pfn", 3),
    "tabfm": ("TabFM", "-", ">", "pfn", 3),
    "mitra": ("Mitra", "-", "P", "pfn", 3),
    "tabicl": ("TabICL", "-", "d", "pfn", 3),
    "tabpfn_v3_5": ("TabPFN-3.5", "-", "h", "pfn", 4),
    "causilo": ("Causilo", "-", "H", "pfn", 3),
    "gp_mll": ("GP-MLL", "--", "s", "gp", 4),
    "gp_mll_lbfgs": ("GP-MLL (L-BFGS)", "--", "p", "gp", 4),
    "gp_naive": ("GP-fixed", "-.", "D", "gp", 3),
    # Hyperparameters marginalised on a grid (OMEGA, 2026-10-15): the exact-Bayes reference with learning.
    "gp_bayes": ("GP-Bayes", (0, (5, 1.5, 1, 1.5, 1, 1.5)), "v", "gp", 4),
    # Type-II ML hyperparameters fitted on D, frozen through the update: the GP-like reference of Hypothesis C1 only.
    "gp_mll_frozen": ("GP-MLL frozen", (0, (1, 1)), "<", "gp", 4),
    "gp_oracle": ("GP-oracle", ":", "*", "gp", 3),
    "gp_deep_kernel": ("GP-deep", "--", "X", "gp", 2),
    "random": ("Random", ":", "x", "baseline", 1),
    # Drift forecasters (Hyp E, ``models/drift.py``): TabPFN-2.5 given the stimulation index / on the last stimulations; the GP
    # without time / with an additive time term / with a forgetting kernel; the per-electrode recent mean (grey).
    "tabpfn_v2_5_t": ("TabPFN-2.5 + t", "-", "o", "pfn", 5),
    "tabpfn_recency": ("TabPFN-recency", "-", "v", "pfn", 3),
    # TabPFN-2.5 finetuned on the synthetic recruitment-curve prior (Hyp D exploratory arm, ``models/pfn/finetune``).
    "tabpfn_v2_5_rcft": ("TabPFN-2.5-RC", "-", "8", "pfn", 4),
    "gp_static": ("GP static", "--", "s", "gp", 4),
    "gp_drift": ("GP drift", (0, (5, 1.5, 1, 1.5)), "D", "gp", 4),
    "gp_forget": ("GP forget", (0, (1, 1)), "^", "gp", 4),
    "gp_periodic_fixed": ("GP periodic (960)", (0, (6, 1.5)), "v", "gp", 4),
    "gp_periodic_learned": ("GP periodic (learned)", (0, (3, 1, 1, 1)), "P", "gp", 4),
    "persistence": ("Persistence", (0, (3, 1, 1, 1, 1, 1)), "x", "baseline", 1),
    # BED reconstruction (Hyp D): the no-model reconstructor, the mean of the observed values (grey).
    "observed_mean": ("Observed mean", (0, (1, 2)), ".", "baseline", 1),
    # Parametric I/O sigmoid fitted on the queried pulses (Sarkar et al. 2022), a reconstruction comparator (Hyp D).
    "boltzmann": ("Boltzmann", (0, (6, 2)), "+", "baseline", 2),
    # hbMEP recruitment curves (Tyagi et al. 2025) fitted by Gamma ML on the queried pulses, reconstruction comparators.
    "hbmep_rectified_logistic": ("Rect.-logistic (hbMEP)", (0, (4, 1, 1, 1)), "1", "baseline", 2),
    "hbmep_logistic5": ("Logistic-5 (hbMEP)", (0, (2, 2)), "2", "baseline", 2),
    "separable_product": ("Separable product", (0, (5, 1, 1, 1, 1, 1)), "P", "baseline", 2),
}

_FAMILY_ANCHOR: dict[str, str] = {"pfn": ANCHOR_PFN, "gp": ANCHOR_GP}
_ANCHOR_KEYS: frozenset[str] = frozenset({"tabpfn_v2_5", "gp_mll"})


def _build_model_styles() -> dict[str, ModelStyle]:
    """Build :data:`MODEL_STYLES`: anchors verbatim, every other model derived."""
    derived: dict[str, list[str]] = {
        fam: [k for k in MODEL_ORDER if _MODEL_SPECS[k][3] == fam and k not in _ANCHOR_KEYS]
        for fam in _FAMILY_ANCHOR
    }
    palette: dict[str, tuple[str, ...]] = {
        fam: derive_family(
            anchor,
            len(derived[fam]),
            FAMILY_HUE_BAND[fam],
            avoid=(NEUTRAL_GREY, *(a for f, a in _FAMILY_ANCHOR.items() if f != fam)),
        )
        for fam, anchor in _FAMILY_ANCHOR.items()
    }
    styles: dict[str, ModelStyle] = {}
    for key, (label, ls, marker, fam, z) in _MODEL_SPECS.items():
        if fam == "baseline":
            color = NEUTRAL_GREY
        elif key in _ANCHOR_KEYS:
            color = _FAMILY_ANCHOR[fam]
        else:
            color = palette[fam][derived[fam].index(key)]
        styles[key] = ModelStyle(label, color, ls, marker, fam, zorder=z)
    return styles


MODEL_STYLES: dict[str, ModelStyle] = _build_model_styles()

#: Aliases from legacy result-dict ``model_type`` strings to canonical keys.
MODEL_ALIASES: dict[str, str] = {
    "gp": "gp_mll",
    "exact_gp": "gp_mll",
    "mll_gp": "gp_mll",
    "naive_gp": "gp_naive",
    "oracle_gp": "gp_oracle",
    "deep_kernel_gp": "gp_deep_kernel",
    "vanilla_tabpfn": "tabpfn_v2_5",
    "tabpfn": "tabpfn_v2_5",
    "tabpfn_v2": "tabpfn_v2_5",
    "pfn": "tabpfn_v2_5",
    "random_search": "random",
}

def _canonical_key(model: str) -> str:
    """Resolve a raw model identifier to a key of :data:`MODEL_STYLES`.

    Args:
        model: Raw identifier (canonical key, legacy ``model_type`` or label).

    Returns:
        A key of :data:`MODEL_STYLES`.

    Raises:
        KeyError: If the identifier is unknown (fail fast rather than plot a
            silently miscoloured series).
    """
    key = str(model).strip().lower().replace("-", "_").replace(" ", "_").replace(".", "_")
    key = MODEL_ALIASES.get(key, key)
    if key not in MODEL_STYLES:
        label_map = {
            st.label.lower().replace("-", "_").replace(" ", "_").replace(".", "_"): k
            for k, st in MODEL_STYLES.items()
        }
        if key in label_map:
            return label_map[key]
        raise KeyError(
            f"Unknown model identifier {model!r} (resolved to {key!r}). "
            f"Add it to MODEL_STYLES in visualization/style.py; "
            f"known keys: {sorted(MODEL_STYLES)}"
        )
    return key


def model_style(model: str) -> ModelStyle:
    """Return the canonical :class:`ModelStyle` for ``model`` (alias-tolerant)."""
    return MODEL_STYLES[_canonical_key(model)]


def model_label(model: str) -> str:
    """Return the canonical display label for ``model``."""
    return model_style(model).label


def model_color(model: str) -> str:
    """Return the canonical hex colour for ``model``."""
    return model_style(model).color


#: Acquisition order fixes its shade rank; the first is drawn in the model's own colour.
ACQUISITION_ORDER: tuple[str, ...] = (
    "ei", "ucb", "ts_marginal", "ts_joint", "pi", "greedy", "random",
)

#: Linestyle carries acquisition identity, so a model's rows read as one colour family.
ACQUISITION_LINESTYLES: dict[str, str] = {
    "ei": "-",
    "ucb": "--",
    "ts_marginal": "-.",
    "ts_joint": ":",
    "pi": (0, (5, 1, 1, 1, 1, 1)),
    "greedy": (0, (1, 1)),
    "random": (0, (3, 1, 1, 1)),
}


def acquisition_style(model: str, acq_type: str) -> ModelStyle:
    """Return the style of one (model, acquisition) series.

    Colour: the model's colour, shaded by acquisition rank (the first acquisition,
    ``ei``, keeps the model colour exactly). Linestyle carries the acquisition.

    Args:
        model: Model identifier (alias-tolerant).
        acq_type: Acquisition type; must be in :data:`ACQUISITION_ORDER`.

    Returns:
        A :class:`ModelStyle` whose label reads ``'<model> (<acq>)'``.

    Raises:
        KeyError: If ``acq_type`` is unknown (fail fast, never a silent default).
    """
    if acq_type not in ACQUISITION_ORDER:
        raise KeyError(
            f"Unknown acquisition {acq_type!r}; add it to ACQUISITION_ORDER in "
            f"visualization/style.py (known: {list(ACQUISITION_ORDER)})."
        )
    base = model_style(model)
    rank = ACQUISITION_ORDER.index(acq_type)
    color = (
        base.color
        if rank == 0
        else derive_shade(base.color, rank - 1, len(ACQUISITION_ORDER) - 1)
    )
    return ModelStyle(
        f"{base.label} ({acq_type})",
        color,
        ACQUISITION_LINESTYLES[acq_type],
        base.marker,
        base.family,
        base.zorder,
    )


#: Linestyles cycled when one model carries several acquisition configs that are not registered
#: acquisition types (e.g. the fixed-kappa UCB grid).
SERIES_LINESTYLES: tuple[object, ...] = ("-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)))


def series_style(model: str, label: str, labels: Sequence[str]) -> ModelStyle:
    """Style of one (model, acquisition-config) series in a multi-series figure.

    A model with a single series keeps its own style; a model with several is shaded
    and dashed by acquisition (registered types via :func:`acquisition_style`, other
    config names such as ``ucb_k2`` by their rank within the model).

    Args:
        model: Model identifier.
        label: This series' acquisition config name.
        labels: Every acquisition config name that this model carries in the figure.

    Returns:
        The :class:`ModelStyle` for the series.
    """
    if len(labels) <= 1:
        return model_style(model)
    if label in ACQUISITION_ORDER:
        return acquisition_style(model, label)
    ordered = sorted(labels)
    idx = ordered.index(label)
    base = model_style(model)
    color = base.color if idx == 0 else derive_shade(base.color, idx - 1, len(ordered) - 1)
    return ModelStyle(
        f"{base.label} ({label})", color, SERIES_LINESTYLES[idx % len(SERIES_LINESTYLES)],
        base.marker, base.family, base.zorder,
    )


def model_palette(
    models: Iterable[str] | None = None,
    *,
    by_label: bool = True,
) -> dict[str, str]:
    """Build a seaborn-compatible ``{hue_value: colour}`` palette.

    Args:
        models: Model identifiers to include; defaults to :data:`MODEL_ORDER`.
        by_label: If True the keys are display labels (matching a ``hue`` column
            that already holds labels); otherwise canonical keys.

    Returns:
        Mapping usable as ``palette=`` in seaborn calls.
    """
    keys = [_canonical_key(m) for m in (models if models is not None else MODEL_ORDER)]
    return {
        (MODEL_STYLES[k].label if by_label else k): MODEL_STYLES[k].color for k in keys
    }


def plot_kwargs(model: str, **overrides: object) -> dict[str, object]:
    """Return ``ax.plot`` kwargs for ``model`` (colour, linestyle, marker, label, zorder).

    Args:
        model: Model identifier.
        **overrides: Keyword arguments overriding the canonical defaults.

    Returns:
        Keyword-argument dict for ``ax.plot`` / ``ax.errorbar``.
    """
    st = model_style(model)
    kw: dict[str, object] = {
        "color": st.color,
        "linestyle": st.linestyle,
        "marker": st.marker,
        "markersize": MARKER_SIZE,
        "linewidth": LINE_WIDTH,
        "label": st.label,
        "zorder": st.zorder,
    }
    kw.update(overrides)
    return kw


# ---------------------------------------------------------------------------
# Wording (axes, knobs, demos, datasets) - keep identical across all figures.
# ---------------------------------------------------------------------------
AXIS_LABELS: dict[str, str] = {
    # synthetic drift v2 (visualization/drift_sessions.py)
    "exp_crps_rel": "Expected CRPS\n(fraction of response range)",
    "map_rmse_rel": "Map error, all electrodes\n(RMSE / response range)",
    "coverage80": "Coverage of the\n80 % interval",
    "regret_true": "Regret of the picked\nelectrode",
    "history_sessions": "Past sessions in the context",
    "exp_crps_vs_h0": "Expected CRPS relative\nto no past session",
    "n_context_points": "Context size (stimulations)",
    "forecast_seconds": "Fit + predict time (s)",
    "since_onset": "Stimulations since the change began",
    "change_followed": "Share of the change followed",
    "tracking_delay": "Delay behind the truth at 50 %\nof the change (stimulations)",
    "session_stimulation": "Stimulation in the session",
    "response_au": "Response (a.u.)",
    "series_stimulation": "Stimulation # (time t)",
    "pit_histogram": "PIT",
    # Prior-predictive check of the recruitment-curve prior (finetuning plan Step 4).
    "ppc_x": "Intensity (MinMax)",
    "ppc_u": "Isotonic fit (own range)",
    "s50_hat": "Half-maximal intensity (MinMax)",
    "width_hat": "Rise width, 10-90 % (MinMax)",
    "snr_db_hat": "SNR (dB)",
    "ppc_share": "Share of tasks",
    # Drift diagnostics (Hyp E): every relative quantity is log2 of a ratio to the channel's session value.
    "sweep": "Sweep (64 stimulations)",
    "sweep_short": "Sweep",
    "gain_rel": "Gain, log$_2$ vs session\n(strongest electrodes)",
    "floor_rel": "Floor, log$_2$ vs session\n(weakest electrodes)",
    "baseline_sd_rel": "Pre-onset SD,\nlog$_2$ vs session",
    "baseline_slope_rel": "Pre-onset slope\n(session SDs per window)",
    "map_similarity": r"Map similarity (Spearman $\rho$)",
    "sweep_lag": "Lag (sweeps)",
    # Sessions without sweeps (rat1 / rat2 spinal): consecutive blocks of 64 stimulations (user, 2026-11-27).
    "block": "Block (64 consecutive stimulations)",
    "block_lag": "Lag (blocks)",
    "sweep_mean_rel": "log$_2$(sweep mean / session mean)",
    "sweep_mean_rel_short": "Sweep mean\n(log$_2$ vs session)",
    "emg_response_unit_short": "EMG response\n(0-1 per channel)",
    "emg_channel": "EMG channel",
    # Drift diagnostics on the stimulation index (user, 2026-12-01; the time_sweep views).
    "hit_ratio": "log$_2$(response / the electrode's\nsession mean)",
    "electrode_rank": "Electrode\n(1 = strongest session mean)",
    "hit_lag": "Lag between two hits of one electrode\n(stimulations, log scale)",
    "variogram": "Semivariance /\nelectrode variance",
    "forecast_stimulation": "First forecast stimulation, T + 1\n(delivery order)",
    "forecast_stimulation_pooled": "First forecast stimulation, T + 1\n(while >= {pct:.0f} % of channels reach it)",
    # Drift forecasts (Hyp E): raw evoked peak, the data file states no unit.
    "emg_response": "EMG response (file units)",
    "emg_response_unit": "EMG response (0-1, channel min-max)",
    "crps_per_range": "Mean CRPS per forecast\n(fraction of the channel's range)",
    "mean_log_score": "Causal-bin log score\n(mean over targets)",
    "mean_regret_rel": "Relative regret of the picked electrode\n(mean over origins; 0 = best)",
    "pit_coverage": "Central {coverage:.0%} PIT coverage\n(fraction of targets inside)",
    "pit_bin": "PIT value",
    "pit_density": "Density (uniform = 1)",
    "forecast_window": "Forecast window (64 stimulations)",
    "window": "Stimulation window (64 stimulations)",
    "steps_ahead": "Stimulations ahead of the origin",
    "stimulation": "Stimulation (delivery order)",
    "mean_rank": "Mean rank (1 = best)",
    "forecast_number": "Forecast number\n(while >= {pct:.0f} % of channels reach it)",
    "kept_per_window": "Stimulations kept per 64-stimulation window\n(mean over channels; 64 = every stimulation)",
    "cum_regret_rel": "Cumulative relative regret",
    "cum_regret_true": "Cumulative relative regret\n(against the true expected response)",
    # Synthetic drift benchmark (Hyp E, task-plan Step 16).
    "truth_response": "Expected response (a.u.)",
    "abs_err_per_range": "|Mean - truth| / truth range",
    "r2": r"$R^2$ of surrogate",
    # Heavy-tailed metrics are summarized by the median with an interquartile band over channels
    # (a single badly fitted channel would otherwise dominate the mean); the aggregation is in the label.
    "r2_median": "$R^2$ of surrogate\n(median, IQR over channels)",
    "mean_query_latency_s_median": "Per-query latency (s)\n(median, IQR over channels)",
    "spearman": r"Spearman $\rho$",
    "simple_regret": "Simple regret (0-1)",
    "exploration_score": "Exploration score",
    "final_regret": "Final regret (norm. GT range)",
    "recommended_regret": "Recommended-site regret (norm. GT range)",
    "best_queried_regret": "Best-queried regret (norm. GT range)",
    "cumulative_regret": "Cumulative regret (norm. GT range)",
    "budget": r"BO iterations (incl. $n_\mathrm{init}$)",
    # A8 / A9 (2026-09-30).
    "reached_fraction": "Runs reaching the target",
    "elapsed_s": "Cumulative wall clock (s)",
    "queries_to_target": "Queries to target",
    "iteration": "BO iteration",
    "achieved_snr_db": "Achieved SNR (dB)",
    "target_delta_snr_db": "SNR degradation vs channel floor (dB)",
    "achieved_contamination": r"Achieved contamination (fraction of trials)",
    "achieved_failure": "Failed electrodes (fraction of array)",
    "n_survivors": "Surviving electrodes",
    # BED reconstruction (Hyp D, Step 10): readouts on the held-out / unqueried pool sites.
    "n_queries": r"Queries (incl. $n_\mathrm{init}$)",
    "rmse_norm_all": "RMSE, all sites\n(norm. task target range)",
    "auc_rmse_norm_all": "AUC of all-site nRMSE\n(norm. task target range)",
    "r2_all": "$R^2$, all sites",
    # Archival-paper drafts (2026-12-03): *Active reconstruction (BED)* and the stress-regime schematics.
    "r2_all_median": "$R^2$, all sites\n(median over curves)",
    "rmse_norm_all_median": "nRMSE, all sites\n(median, IQR over tasks)",
    "n_queries_wrapped": "Queries\n(incl. $n_\\mathrm{init}$)",   # two lines: six dataset columns at double width
    "r2_reach_share": "Tasks at $R^2 \\geq \\tau$ (%)\n(tasks x reps, first crossing)",
    "sites_by_ground_truth": "Electrodes (sorted by ground truth)",
    "ground_truth_tick": "Ground truth",
    "sigma_spearman_all": r"Spearman $\rho$ (SD vs |error|), all sites",
    "rmse_norm_heldout": "Held-out RMSE\n(norm. task target range)",
    "rmse_norm_unqueried": "Unqueried-pool RMSE\n(norm. task target range)",
    "r2_heldout": "Held-out $R^2$",
    "r2_unqueried": "Unqueried-pool $R^2$",
    "bed_response": "Response (file units)",
    "sigma_spearman_heldout": r"Held-out Spearman $\rho$ (SD vs |error|)",
    "alpha": r"Residual amplification $\alpha$",
    "coverage_50": "50% interval coverage",
    "coverage_90": "90% interval coverage",
    "ece": "Expected calibration error",
    "nll": "Negative log-likelihood (nats)",
    "crps": "CRPS (norm. GT range)",
    "cvar10_regret": r"CVaR$_{10\%}$ of final regret",
    "mean_query_latency_s": "Per-query latency (s)",
    "top1_hit": "Top-1 hit rate",
    "top3_hit": "Top-3 hit rate",
    "opt_distance": "Recommendation-to-optimum distance (electrode pitch)",
    "regret_difference": "Regret difference vs GP-MLL (norm. GT range)",
    "morans_i": "Moran's I",
    "skewness": "Skewness",
    "cv": "Coefficient of variation",
    "mean_sd_corr": "Mean-SD correlation",
    "degradation_auc": "Degradation AUC (norm.)",
    "reliability": "Split-half reliability (Spearman-Brown)",
    # BED screening views (Hyp D, 2026-11-25). Axis and response labels come from each dataset's BedTrials metadata.
    "filled_fraction": "Filled grid cells (fraction of declared)",
    "trials_per_site": "Trials per site",
    "site_count": "Sites",
    "site_mean": "Site mean response",
    "site_sd": "Site SD of response",
    "delivery_order": "Delivery order",
    "within_site_residual": "Residual from site mean",
    "spearman_brown": "Split-half reliability (Spearman-Brown)",
    "bias_corrected_snr_db": "Bias-corrected SNR (dB)",
    "channel_spearman": r"Spearman $\rho$ between channel maps",
    # Hyp C mechanism figures (tasks #5, #6, #9).
    "context_t": "Context size $t$ (observations)",
    "psd_neg_mass": "Implied-covariance negative-eigenvalue mass",
    "placement": "Placement $p$ (0 = floor, 1 = ceiling)",
    # Rank placement (2026-10-14). A DIFFERENT reading from ``placement`` above, and the two must never share a
    # label: the ratio is 0 at the prior floor and 1 at the noise ceiling, whereas the rank is the fraction of the
    # reference maps the channel exceeds -- 0 below every reference, 1 above every one, and 0.5 when the channel
    # falls BETWEEN the two reference clouds. Bounded in [0, 1] by construction, so no clipping and no dropped
    # layers; the ratio's denominator (median gap 0.049 on NHP) is what put 51 % of its values outside [0, 1].
    "p_rank": "Rank placement (fraction of references exceeded)",
    # M3 smooth-field audit (user, 2026-10-24): a channel's p_rank minus the smooth-field median at the same (t, layer).
    "p_rank_excess": "Rank placement minus\nsmooth-field median",
    "rank_vs_floor": "Rank vs prior floor (fraction exceeded)",
    "rank_vs_ceiling": "Rank vs noise ceiling (fraction exceeded)",
    # BETA representation analysis (2026-10-21). CKA and Procrustes share their invariance group (translation,
    # isotropic scale, orthogonal maps) and differ in how they weight the cross-covariance spectrum: CKA by a
    # Frobenius norm (leading directions dominate), NBS by a nuclear norm (every direction counts;
    # analysis/procrustes.py). Every statistic here is read against the smooth-field surrogate (BETA D3d); the
    # deconfounded CKA removes 4-bandwidth geometry (and GP-fixed's covariance for covariance targets).
    "cka_plain": "CKA",   # plain linear CKA since 2026-11-25 (was debiased)
    "cka_deconfounded": "Deconfounded CKA\n(geometry removed)",
    "headline_deconfounded_vs_surrogate": "Deconfounded CKA\n(geometry removed)",
    "headline_floor_subtracted_raw": "CKA minus\nsurrogate median",
    "nbs": "Normalised Bures similarity (NBS)",
    "shape_distance": r"Procrustes shape distance $\arccos$(NBS) (rad)",
    "bures": "Bures distance (z-units)",
    "bures_rel": r"Bures distance / $\sqrt{\mathrm{tr}\,\Sigma_\mathrm{ref}}$",
    "trace_ratio": r"Trace ratio $\mathrm{tr}\,C_\mathrm{PFN}$ / $\mathrm{tr}\,\Sigma_\mathrm{ref}$",
    "w2_site": "Per-site W2 (z-units)",
    "w2_over_sd": "Per-site W2 / reference SD",
    "w2_location": "Location term (z-units$^2$)",
    "w2_spread": "Spread term (z-units$^2$)",
    "w2_shape": "Shape term (z-units$^2$)",
    "lens_w2_over_sd": "Lens W2 / reference SD\n(median over sites)",
    # Lens fidelity per block (user, 2026-10-24): 1 for a lens that reproduces the final map.
    "lens_site_sd_ratio": "Lens site SD / final\n(amplitude, 1 = faithful)",
    "lens_r_final": "Lens map vs final map\n(Pearson $r$, 1 = faithful)",
    # Tuned-lens fidelity (2026-11-07): mean bucket KL(p_final || p_lens), analysis/tuned_lens.native_kl.
    "lens_kl": "KL(final $\\|$ lens)\n(nats, 0 = faithful)",
    "layer": "Transformer layer",
    # OMEGA bayes_update (2026-10-15). Part A: every coherent Bayesian model scores 0 drift, a shrink / move
    # ratio of 1 and 0 asymmetry, whatever its prior. Part B: TabPFN's update against a GP reference, matched per
    # site before any aggregate. ``cov_asymmetry`` is the tower-property covariance -- never the retired
    # ``sym_err``, which divided by (1 - gain) and so assumed homoscedastic noise.
    # Hyp C labels sit in grids of four narrow panels, so the long ones break over two lines (user, 2026-10-22).
    # G8 headline (2026-10-28, wired into Part A 2026-11-05): readouts of the predictive CDF, medians over every site.
    "ks": "Kolmogorov distance\n(0 = Bayes)",
    "tv_grid": "Grid total variation\n(0 = Bayes)",
    "drift_abs": "Mean drift $|\\delta|$\n(predictive SD)",
    "drift_w1": "Distributional drift W1 (predictive SD)",
    "shrink_move_ratio": "Expected shrink / mean movement (1 = Bayes)",
    "total_var_ratio": "Total-variance ratio\n(1 = Bayes)",
    "cov_asymmetry": "Implied-covariance\nasymmetry (0 = Bayes)",
    "latent_frac": "Latent share of predictive\nvariance at $x'$",
    # M15 (user, 2026-10-23): drift_abs / total_var_ratio are medians over the influenced sites I, undefined at an
    # anchor whose update moves no site by eps s^2; these two say how many anchors they rest on, and the drift at x'
    # itself, which is defined at every anchor.
    "update_share": "Anchors with a measurable\nupdate (share)",
    # Bounded / symmetric companions of the two variance ratios (user, 2026-10-23); Bayes 0 for both.
    "shrink_move_index": "Shrink / move index $\\kappa$\n(0 = Bayes, bounded)",
    "log_total_var_ratio": "log total-variance ratio\n(0 = Bayes)",
    "drift_abs_anchor": "Drift at $x'$ $|\\delta(x')|$\n(predictive SD)",
    "sigma_recovery_rho": r"Spearman $\rho$, implied noise vs trial variance",
    "gain": r"Gain $T(x')$",
    "transfer_slope": "Transfer slope\nvs reference",
    "footprint_r": "Footprint correlation\n(Pearson $r$)",
    "gap_change": "Change of W1 gap to\nreference (ref. SD)",
    "delta_crps": "$\\Delta$CRPS, model $-$\nreference (z-units)",
    "saturation": "Saturation\n(1 = linear response)",
    # The ladder unit is the predictive SD of the run's ladder reference (bayes_update.shared.reference, user
    # 2026-10-21); the surprise figures name that engine in their title (SURPRISE_REFERENCE_TITLE).
    "ladder_c": "Injected surprise $c$\n(ladder-reference SD at $x'$)",
    "update_anchor_sd": "Update at $x'$\n(ladder-reference SD at $x'$)",
    "surprise_slope": "Slope of the update at $x'$\nvs surprise (1 = full update)",
    "implied_cov": r"Implied covariance $C(x', x)$",
    "far_field_share": "Far-field share\nof update energy",
    "abs_transfer": "Mean $|T(x)|$\n(update per unit surprise)",
    "distance_pitch": r"Distance from $x'$ (electrode pitches)",
    "dmu_exemplar": r"Change of mean $\Delta\mu(x)$ (z-units)",
    # Compact variants for a one-column (3.27 in) figure, where 9 pt text is the AAAI minimum (workshop GP-like figure,
    # user 2026-11-07); the words they drop ("ladder-reference SD at x'") go to the caption.
    "ladder_c_compact": "Surprise $c$ (SD)",
    "update_anchor_sd_compact": "Update at $x'$ (SD)",
    "abs_transfer_compact": "Mean $|T(x)|$",
    "distance_pitch_compact": "Distance (pitches)",
    "dmu_exemplar_compact": r"$\Delta\mu(x)$ (z-units)",
    "y_gt_z": "Response (z-units)",
    # one-column stress panels (workshop, 2026-11-11): the full labels outgrow a 1 in tall panel
    "exploration_score_compact": "Exploration",
    # italic R + the font's own superscript-two glyph: mathtext's "$R^2$" sets the 2 at 70 % (6.3 pt at 9 pt), below
    # the AAAI-27 kit's 9 pt minimum for text in figures (2026-11-18)
    "r2_compact": "$R$²",
    "context_t_compact": "Context size $t$",
    # short labels of *How TabPFN updates* (workshop, user 2026-11-11); units and Bayes values go to the caption.
    # The asymmetry label breaks in two: on one line it outgrows its panel at the figure's x 1.25 font scale.
    "surprise_short": "Surprise (SD)",
    "dmu_anchor_short": r"$\Delta\mu(x')$",
    "distance_short": "Distance",
    "drift_abs_short": "Mean drift $|\\delta|$",
    "total_var_ratio_short": "Total-variance ratio",
    "total_var_ratio_two_line": "Total-variance\nratio",   # clears the panel letter above it (AAAI kit copy, 2026-11-17)
    "cov_asymmetry_short": "Implied-\ncovariance\nasymmetry",   # 3 lines: 2 overran the shortened row (2026-11-14)
    # M8 predictive link (2026-10-21): the per-channel breakdown outcome is a count on the stress ladder (levels
    # passed before the first non-inferiority failure; the ladder length = never breaks down).
    "breakdown": "Breakdown point\n(stress levels passed)",
    # E12 calibration under stress (2026-10-21): the predictive is scored against the noise-free ground-truth mean
    # map, not against held-out noisy trials (bo_runner), and the label says so; repetitions reduced within a
    # channel, then the median and the interquartile range over channels.
    "coverage_50_gt_median": "50% interval coverage of GT mean\n(median, IQR over channels)",
    "coverage_90_gt_median": "90% interval coverage of GT mean\n(median, IQR over channels)",
    "ece_gt_median": "Expected calibration error vs GT mean\n(median, IQR over channels)",
    "nll_gt_median": "NLL of GT mean (nats)\n(median, IQR over channels)",
    # E10 robustness vs BO budget (2026-10-21). The breakdown point is in knob-axis units, so its label is this
    # prefix plus the knob's own x-axis wording; the two regret summaries average the per-level values over the
    # ladder (each level weighted equally).
    "breakdown_point": "Pooled breakdown point (95% channel-bootstrap CI)",
    "recommended_regret_median_level_mean": "Recommended-site regret (norm. GT range)\n(median over channels, mean over levels)",
    "cvar10_level_mean": "CVaR$_{10\\%}$ of recommended regret\n(mean over levels)",
    # Finetuning on the synthetic recruitment prior (2026-12-09).
    "ft_tasks_seen_k": "Training tasks seen (thousands)",
    "ft_validation_loss": "Validation loss\n(nats per observation)",
    "ft_train_loss": "Training loss\n(nats per observation)",
    "ft_l2sp_penalty": "L2-SP penalty\n(pull to the pretrained weights)",
    "ft_grad_norm": "Gradient norm\n(before clipping)",
    "ft_context_size": "Observations in the context",
    "ft_r2": "$R^2$ on the observations",
    "ft_elpd": "ELPD\n(nats per observation)",
    "ft_threshold_err": "Threshold error\n(norm. intensity range)",
    "ft_half_max_err": "Half-maximal error\n(norm. intensity range)",
    "ft_r2_true": "$R^2$ against the true curve",
}

#: Linestyle of each embedding readout (B1 Step 3; BETA 2026-10-21). Readouts are told apart by linestyle so that
#: colour stays free for the context size or stress level of the series; never a new hex colour. The label token is
#: the reported readout (solid); the feature-token mean is a diagnostic line (G6).
READOUT_LINESTYLES: dict[str, str] = {
    "label": "-",
    "feature_mean": ":",
    "lens": "--",
    "feature_tokens": "-.",
}

#: Legend text of each readout.
READOUT_LABELS: dict[str, str] = {
    "label": "Label token",
    "feature_mean": "Feature-token mean (diagnostic)",
    "lens": "Lens predictive (quantile embedding)",
    "feature_tokens": "Per feature token",
}

#: Panel titles of the BETA belief targets (D3c / D3e). Location and spread are separate targets, never averaged.
BELIEF_TARGET_LABELS: dict[str, str] = {
    "mean_own": "TabPFN-2.5 mean map",
    "sd_own": "TabPFN-2.5 SD map",
    "quant_own": "TabPFN-2.5 quantile embedding",
    "mean_mll": "GP-MLL refit mean map",
    "sd_mll": "GP-MLL refit SD map",
    "quant_mll": "GP-MLL refit quantile embedding",
    "cov_mll": r"GP-MLL refit covariance $\Sigma_\mathrm{MLL}$",
    "mean_fixed": "GP-fixed mean map",
    "sd_fixed": "GP-fixed SD map",
    "quant_fixed": "GP-fixed quantile embedding",
    "cov_fixed": r"GP-fixed covariance $\Sigma_\mathrm{fixed}$",
    "mean_bayes": "GP-Bayes mean map",
    "sd_bayes": "GP-Bayes SD map",
    "quant_bayes": "GP-Bayes quantile embedding",
    "cov_bayes": r"GP-Bayes covariance $\Sigma_\mathrm{B}$",
    "K_X": r"Electrode geometry $K_X$",
    "K_GT": r"Ground-truth map $K_\mathrm{GT}$",
}

#: Linestyle of the two site pools of a site-matched readout (β1a; never pooled).
SITE_POOL_LINESTYLES: dict[str, str] = {"unobserved": "-", "observed": "--"}

#: Legend text of the smooth-field surrogate chance level (BETA D3d), drawn in :data:`NEUTRAL_GREY`: a chance level
#: is a non-learning baseline, never a model anchor nor the prior / noise reference colours of the placement figures.
SURROGATE_BAND_LABEL: str = "Smooth-field surrogate (95th pct.)"

#: Subject identity in per-channel scatters (the M8 predictive link, 2026-10-21). Subjects are an ordered handful
#: (NHP 0-3), so their colours are evenly spaced samples of :data:`SEQUENTIAL_CMAP` over this range (the top of
#: viridis is too light on white), and the marker repeats the identity for greyscale print. No model is drawn in
#: those figures, so no subject colour can be read as a model anchor.
SUBJECT_COLOR_RANGE: tuple[float, float] = (0.0, 0.85)
SUBJECT_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "h")
SUBJECT_LABEL: str = "Subject {subject}"

#: Panel titles of the predictive link: which reference a predictor is read against. ``none`` = the engine's own
#: readout; ``contrast`` = a site-matched contrast with the reference (Part B); ``difference`` = the matched
#: difference engine - reference of an engine readout.
LINK_REFERENCE_TITLES: dict[str, str] = {
    "none": "{model}",
    "contrast": "vs {reference}",
    "difference": "{model} $-$ {reference}",
}
#: Slope annotation of a predictive-link panel (random-intercept slope, channel-bootstrap CI).
LINK_SLOPE_NOTE: str = "slope {slope:.3g} [{lo:.3g}, {hi:.3g}]"
#: Figure title of a predictive-link figure; the link is exploratory and the title says so where it is read.
LINK_TITLE: str = ("Exploratory link to {outcome}: {model}, {pool} anchors, level {level:g}; "
                   "random-intercept slope, 95% channel-bootstrap CI")
#: Figure title of the surprise-response figures (Omega-4, C1): the engine whose predictive SD is the ladder unit.
SURPRISE_REFERENCE_TITLE: str = "Surprise in {reference} predictive SD at $x'$"
#: Hypothesis C engine labels that differ from the model's palette label: GP-MLL refit and GP-MLL frozen share the
#: GP-MLL identity, so the refit one is named in full wherever both can appear (user, 2026-10-22).
#: tabpfn_v2_5_e8 is TabPFN-2.5 with its 8-member preprocessing ensemble (n_estimators = 8, the package default; the
#: deployed engine runs 1), research log 2026-11-13.
ENGINE_LABELS: dict[str, str] = {"gp_mll_refit": "GP-MLL refit", "tabpfn_v2_5_e8": "TabPFN-2.5 (8 est.)"}
#: Legend entry of the implied-noise scatter (Omega-2): median sigma-recovery rho and the share of anchors whose
#: implied noise is <= 0 (off a log axis).
#: Line bands of the Hypothesis C figures: median over channels with a within-subject channel bootstrap interval
#: (BETA D4), replicates and central mass. Replaces the inter-quartile range over cells (user, 2026-10-22).
#: Engines drawn as the median line alone: GP-MLL's channel-to-channel spread is wide even as an interval of the
#: median (its refits often collapse the noise to the floor), and the band hid the other engines (user, 2026-10-22).
HYPC_LINE_ONLY_ENGINES: tuple[str, ...] = ("gp_mll_refit", "gp_mll_frozen")
HYPC_BAND_N_BOOT: int = 2000
HYPC_BAND_CI: float = 0.95
HYPC_BAND_SEED: int = 42


def subject_style(subject: object, subjects: Sequence[object]) -> ModelStyle:
    """Colour, marker and label of one subject among the subjects of a figure.

    Args:
        subject: The subject.
        subjects: Every subject of the figure, in display order.

    Returns:
        A :class:`ModelStyle` (family ``'subject'``, solid line).

    Raises:
        ValueError: If ``subject`` is not in ``subjects``.
    """
    order = list(subjects)
    if subject not in order:
        raise ValueError(f"subject_style: {subject!r} not in {order}.")
    i = order.index(subject)
    lo, hi = SUBJECT_COLOR_RANGE
    frac = 0.0 if len(order) == 1 else i / (len(order) - 1)
    color = mpl.colors.to_hex(mpl.colormaps[SEQUENTIAL_CMAP](lo + frac * (hi - lo)))
    return ModelStyle(SUBJECT_LABEL.format(subject=subject), color, "-", SUBJECT_MARKERS[i % len(SUBJECT_MARKERS)],
                      "subject", 3)

#: Canonical **stress parameter** of each knob, in mathtext (settled with the user 2026-10-12; the catalogue
#: lives in ``research_design.md`` §2 Hyp B). One letter per knob, so a symbol never means two things across
#: the manuscript: the two K2 settings were both called ``alpha`` and the two fractions both ``epsilon``,
#: while ``alpha``/``sigma``/``kappa``/``lambda``/``rho``/``delta`` are already spoken for by the GP, the
#: acquisition functions and the Hyp C update-rule statistics. Mirrors ``StressKnob.symbol``, which is the
#: definition; this map exists so a figure never has to import the knob registry.
KNOB_SYMBOLS: dict[str, str] = {
    "k2_channel": r"$\gamma$",
    "k2_global": r"$\eta$",
    "k5_outliers": r"$\varepsilon$",
    "k6_failure": r"$\varphi$",
}

#: Short knob names for a row or panel title at column width, where :data:`KNOB_LABELS` does not fit (workshop, 2026-11-05).
KNOB_SHORT_LABELS: dict[str, str] = {
    "k2_channel": "K2 (channel noise)",
    "k2_global": "K2 (global noise)",
    "k5_outliers": "K5 (outliers)",
    "k6_failure": "K6 (electrode failure)",
}

#: One-line meaning of each stress parameter, for a caption or a legend title.
KNOB_PARAM_LABELS: dict[str, str] = {
    "k2_channel": r"residual gain $\gamma$",
    "k2_global": r"added noise SD $\eta$ (z-units)",
    "k5_outliers": r"contaminated trial slots $\varepsilon$",
    "k6_failure": r"failed electrodes $\varphi$",
}

#: Canonical stress-knob names (roadmap jargon) and their axis strings.
KNOB_LABELS: dict[str, str] = {
    "k2_channel": r"K2 SNR (channel-relative noise, $\gamma$)",
    "k2_global": r"K2 SNR (global noise, $\eta$)",
    "k5_outliers": r"K5 outlier contamination ($\varepsilon$)",
    "k6_failure": r"K6 electrode failure ($\varphi$)",
    "nominal": "Nominal anchor",
}

#: The knob level itself is never the primary x-axis for K2 - achieved SNR is.
KNOB_X_AXIS: dict[str, str] = {
    "k2_channel": "achieved_snr_db",
    "k2_global": "achieved_snr_db",
    "k5_outliers": "level",
    "k6_failure": "level",
}

#: X-axis wording per knob, where the knob's vocabulary beats the column's (two lines, unit in parentheses,
#: so it fits a panel of a three-panel row). K5 and K6 read as levels of the perturbation, not as SNR.
KNOB_X_LABELS: dict[str, str] = {
    "k5_outliers": "Contamination $\\varepsilon$\n(fraction of trial slots)",
    # varphi, not varepsilon: K5's contamination fraction owns epsilon (2026-10-12 notation settlement).
    "k6_failure": "Failed electrodes $\\varphi$\n(fraction of array)",
}


def knob_x_label(knob: str, x_col: str) -> str:
    """X-axis string of a stress figure.

    Args:
        knob: Knob name.
        x_col: Plotted x column (used when the knob has no dedicated wording).

    Returns:
        The knob's own label when :data:`KNOB_X_LABELS` has one, else :func:`axis_label` of the column.
    """
    return KNOB_X_LABELS.get(knob) or axis_label(x_col)


#: Legend/annotation wording of the default regime. Every figure that marks it uses this exact string, so a
#: reader meets one name for it across Hyp B and Hyp C.
NOMINAL_MARKER_LABEL: str = "Default (no stress)"


def mark_nominal(
    ax: plt.Axes,
    x: float,
    *,
    label: str | None = NOMINAL_MARKER_LABEL,
    annotate: bool = True,
    y_frac: float = 0.0,
    axis: str = "x",
) -> None:
    """Mark the dataset's default (unstressed) regime as a violet slice with an arrow.

    The default regime is the one level of a ladder at which nothing has been applied; it is the same
    channel, and therefore the same achieved SNR, for every knob of a dataset (NHP 3.98 dB, spinal 6.30 dB,
    ``5d_rat`` 2.06 dB measured 2026-10-12), so marking it is what lets a reader read two stress figures
    against each other.

    Args:
        ax: Axes to mark.
        x: Position of the default regime, in the marked axis's own units.
        label: Legend entry; ``None`` draws the line without one (for the 2nd..nth panel of a row, so the
            legend holds a single entry).
        annotate: Draw the arrow pointing at the slice from outside the axes.
        y_frac: Offset of the arrow's tail along the *other* axis, in axes fraction.
        axis: ``'x'`` for a vertical slice (the degradation curves), ``'y'`` for a horizontal one (the
            regime heatmap, whose stress ladder runs up the y-axis).

    Raises:
        ValueError: If ``x`` is not finite — a silently skipped marker would read as "no default exists" —
            or if ``axis`` is neither ``'x'`` nor ``'y'``.
    """
    if not np.isfinite(x):
        raise ValueError(f"mark_nominal: x must be finite, got {x!r}.")
    if axis not in ("x", "y"):
        raise ValueError(f"mark_nominal: axis must be 'x' or 'y', got {axis!r}.")
    line = ax.axvline if axis == "x" else ax.axhline
    line(
        x,
        color=NOMINAL_MARKER_COLOR,
        linestyle=NOMINAL_MARKER_LINESTYLE,
        linewidth=NOMINAL_MARKER_LINEWIDTH,
        zorder=2,
        label=label,
    )
    if annotate:
        transform = ax.get_xaxis_transform() if axis == "x" else ax.get_yaxis_transform()
        tail = (x, y_frac) if axis == "x" else (y_frac, x)
        head = (x, y_frac + 0.08) if axis == "x" else (y_frac + 0.08, x)
        ax.annotate(
            "",
            xy=head,
            xytext=tail,
            xycoords=transform,
            textcoords=transform,
            arrowprops={
                "arrowstyle": "-|>",
                "color": NOMINAL_MARKER_COLOR,
                "linewidth": NOMINAL_MARKER_LINEWIDTH,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            annotation_clip=False,
        )


def snr_series_label(snr_db: float, *, is_default: bool = False) -> str:
    """Legend entry of one stress level, stated as achieved SNR rather than a raw knob level.

    The Hyp C mechanism figures used to label their stress series by the raw K2 level (``level 1 / 2 / 4``),
    which no reader could place against the Hyp B x-axis. Both are now absolute achieved SNR in dB (user,
    2026-10-12), and the default regime is named as such.

    Args:
        snr_db: Mean achieved SNR of the level, in dB.
        is_default: Whether this level is the dataset's unstressed regime.

    Returns:
        E.g. ``'4.0 dB (default)'`` or ``'-8.1 dB'``.
    """
    return f"{snr_db:.1f} dB" + (" (default)" if is_default else "")


DEMO_LABELS: dict[str, str] = {
    "synthetic": "Synthetic",
    "draws": "Draws (in vivo)",
}

#: Prior-predictive check of the recruitment-curve prior (finetuning plan Step 4): one colour and label per source.
#: Recorded curves are drawn in the outline colour, synthetic ones in the neutral grey (no model identity is involved).
PRIOR_CHECK_COLORS: dict[str, str] = {"real": OUTLINE_COLOR, "synthetic": NEUTRAL_GREY}
PRIOR_CHECK_SOURCE_LABELS: dict[str, str] = {"real": "Recorded", "synthetic": DEMO_LABELS["synthetic"]}
#: Row titles, one per real-task config of ``configs/generator/prior_predictive_check_mvp.yaml``.
PRIOR_CHECK_GROUP_TITLES: dict[str, str] = {
    "hbmep_monopolar": "hbMEP rat, monopolar",
    "hbmep_bipolar": "hbMEP rat, bipolar",
    "ninds_apb": "NINDS TMS, APB",
    "ninds_adm": "NINDS TMS, ADM",
}
#: Histogram bins of the prior-predictive statistics, and the opacity of overlaid curves and histograms.
PRIOR_CHECK_HIST_BINS: int = 20
PRIOR_CHECK_CURVE_ALPHA: float = FAINT_ALPHA
PRIOR_CHECK_HIST_ALPHA: float = 0.5

# --- *Finetuning on the synthetic recruitment prior* (``visualization/recruitment_prior.py``; user, 2026-12-09) -------
#: Axis strings of the training-curve and test-metric panels (``axis_label`` keys).
#: Panel titles of the training-curve figure; ``{window}`` = rolling-mean window (steps), ``{n}`` = validation tasks.
FINETUNE_CURVE_TITLES: dict[str, str] = {
    "validation": "Synthetic validation loss ({n} tasks)",
    "train": "Training loss ({window}-step rolling mean)",
    "penalty": "L2-SP penalty",
    "grad_norm": "Gradient norm ({window}-step rolling mean)",
}
#: Legend text of a learning-rate run, of the untouched reference line and of the best-checkpoint star.
FINETUNE_RUN_LABEL: str = "Learning rate {tag}"
FINETUNE_UNTOUCHED_LABEL: str = "{model} (untouched)"
FINETUNE_BEST_LABEL: str = "Best checkpoint"
#: Training-task counts are drawn in thousands; the star of the best checkpoint is this times the marker size.
FINETUNE_TASKS_UNIT: float = 1000.0
FINETUNE_BEST_MARKER: str = "*"
FINETUNE_BEST_SIZE: float = 3.0
FINETUNE_BEST_EDGE_WIDTH: float = 0.4
#: Panel title of the synthetic-test figure by the statistic the panel is read with (``figures.test_metrics`` of the
#: experiment config; a CI is the percentile-bootstrap CI of that statistic over tasks).
FINETUNE_TEST_STATISTIC_TITLES: dict[str, str] = {"mean": "Mean over tasks", "median": "Median over tasks"}
#: Footnote of the synthetic-test figure: what the bands are and what was excluded.
FINETUNE_TEST_NOTE: str = ("Held-out synthetic test set, {n} tasks per context size; bands: {level:.0%} percentile "
                           "bootstrap CI over tasks; tasks without a defined error are excluded from that panel")
FINETUNE_CONTEXT_MARKER: str = "o"
#: Panel height / width of the two finetuning figures (a 2 x 2 and a 2 x 3 grid at double width).
FINETUNE_CURVE_PANEL_ASPECT: float = 0.62
FINETUNE_TEST_PANEL_ASPECT: float = 0.7
#: Where the footnote sits in the legend panel (axes fraction, centred, bottom-aligned).
FINETUNE_NOTE_XY: tuple[float, float] = (0.5, 0.0)

#: Titles of the BED screening views (plan: docs/ideas/bed-dataset-screening-views.md), one per figure file.
BED_VIEW_TITLES: dict[str, str] = {
    "D1": "Coverage",
    "D3": "Response along each axis",
    "D4": "Response surfaces",
    "D5": "Interaction curves (after Watson 2016)",
    "D6": "Site mean vs SD",
    "D7": "Residual vs delivery order",
    "D8": "Reliability and SNR",
    "D9": "Channel agreement",
    "D10": "Interaction curves by level of the third axis (after Watson 2016)",
    "D11": "Response vs pulses per train",
    "D12": "Cross-session check",
}
#: D12 (``analysis.cross_session``, user 2026-11-30): axis titles of the correlation matrix and the scatter, the
#: subtitle (``{ref}`` = reference source, ``{n}`` = shared sites), and the outline width of each row's best cell.
BED_CROSS_ROWS: str = "This recording"
BED_CROSS_COLUMNS: str = "Reference recording"
BED_CROSS_SCATTER_X: str = "Reference site mean ({unit})"
BED_CROSS_SCATTER_Y: str = "Site mean ({unit})"
BED_CROSS_SCATTER_TITLE: str = "Same-named channels (log-log)"
BED_CROSS_SUBTITLE: str = "Spearman of site means over the {n} shared sites; reference: {ref}; outlined = best per row"
BED_CROSS_BEST_WIDTH: float = 1.5
BED_CROSS_LEGEND_MARKER_SCALE: float = 2.0
#: D10 (``figures.per_channel``, in-house 7 x 7 x 7 sweep, user 2026-11-30): first-panel subtitle (``{cond}`` = conditioning
#: axis name without unit, ``{value}`` = level and unit) of a row's first panel (the others show the value only),
#: panel height / width, and the error-bar note of the title.
BED_SLICE_FIRST_TITLE: str = "{cond}: {value}"
BED_SLICE_PANEL_ASPECT: float = 0.9
BED_SLICE_ERROR_NOTE: str = "mean ± SEM over valid repetitions"
#: D11 activation curve: x label, marker alpha of the site means, and the subtitle (``{series}`` = colour axis label).
BED_PULSE_COUNT_LABEL: str = "Pulses per train (count)"
BED_PULSE_COUNT_ALPHA: float = 0.8
#: D11 grid: most panel columns (channels wrap onto rows) and panel height / width.
BED_PULSE_COUNT_MAX_COLUMNS: int = 2
BED_PULSE_COUNT_PANEL_ASPECT: float = 0.75
BED_PULSE_COUNT_SUBTITLE: str = "one point per site (mean over repetitions); colour: {series}"
#: Text drawn in a panel whose quantity has a non-ok status (never an empty panel that reads as zero).
BED_NOT_APPLICABLE_TEXT: str = "not applicable:\n{status}"
#: Largest number of channels a BED screening figure draws as rows (the rest stay in the tables).
BED_MAX_CHANNEL_ROWS: int = 6
#: Most tick labels on a BED heatmap axis, and most series a BED interaction panel names in a legend (above it,
#: every k-th tick is labelled and the series get a colorbar instead).
BED_MAX_TICK_LABELS: int = 8
#: Line width (characters) a not-applicable note wraps at.
BED_NOTE_WRAP_CHARS: int = 40
#: Span of LEVEL_CMAP a BED level series samples: starts above viridis's dark floor (see NOMINAL_MARKER_COLOR).
BED_LEVEL_COLOR_RANGE: tuple[float, float] = (0.1, 0.9)
#: Linestyle per condition in the BED marginal-curve view (colour and marker carry the subject).
BED_CONDITION_LINESTYLES: tuple[Union[str, tuple], ...] = ("-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 3)))
#: D1 coverage: each (subject, condition) row is this many tick-label heights tall (user, 2026-11-25: labels overlapped).
BED_COVERAGE_ROW_SPACING: float = 1.25
#: Titles of D3's two population columns (subject-averaged curves along the first axis).
BED_POPULATION_TITLES: dict[str, str] = {
    "condition": "By condition (subject mean)",
    "channel": "By channel (subject mean / max)",
}
#: Subtitle of a D3 per-subject column (the axis is on its x label), and the suffix added when several conditions are
#: drawn in it (linestyle = condition).
BED_AXIS_COLUMN_TITLE: str = "Per subject"
BED_ALL_CONDITIONS_SUFFIX: str = ", all conditions"
#: Most columns of the D3 legend, which sits under the main title (user, 2026-11-26).
BED_LEGEND_COLUMNS: int = 6
#: Y label of D3's by-channel column.
BED_RELATIVE_LABEL: str = "Mean response / channel max"
#: Width factor of the highlighted (this row's) channel in D3's by-channel column.
BED_HIGHLIGHT_WIDTH_FACTOR: float = 2.0
#: D3 split into tasks (``analysis.d3_split_by``, user 2026-11-26): one figure per task, one row per channel and a single
#: per-subject column; width token, panel height / width and legend columns of that figure.
BED_TASK_FIGURE_WIDTH: str = "onehalf"
BED_TASK_PANEL_ASPECT: float = 0.4
BED_TASK_LEGEND_COLUMNS: int = 4
#: D5 interaction curves: panel height / width, and, when the figure has one row per level of an axis
#: (``analysis.d5_row_axis``, user 2026-11-26), the extra height of each row's subtitle in tick-label heights and the
#: subtitle template (``{axis}`` = axis label with unit, ``{level}``, ``{subject}``).
BED_INTERACTION_PANEL_ASPECT: float = 0.6
BED_INTERACTION_ROW_SPACING: float = 1.5
BED_INTERACTION_ROW_TITLE: str = "{axis} = {level:g}: {subject}"
#: Subtitle suffix of a task figure's column when axes are averaged over (``{axes}`` = their names, comma separated).
BED_TASK_MEAN_OVER_SUFFIX: str = ", mean over {axes}"

# --- BED reconstruction illustrations (Hyp D, ``visualization/bed_reconstruction.py``, 2026-11-26) ------------------
#: Width token by the number of snapshot columns (the widest token beyond the table).
BED_ILLUSTRATION_WIDTHS: dict[int, str] = {1: "onehalf", 2: "double", 3: "double", 4: "wide"}
#: Panel height / width of the 1-D (one row) and 2-D (one row per reconstructor + the measured row) layouts.
BED_ILLUSTRATION_PANEL_ASPECT_1D: float = 1.0
BED_ILLUSTRATION_PANEL_ASPECT_2D: float = 0.85   # taller (user, 2026-11-27): 0.55 flattened the curves
#: Display scale of every response in an illustration: % of the task's largest recorded response (user, 2026-11-27),
#: so tasks in different units (EMG mV, CNAP uV s, MEP mV) read on one 0-100 axis. View only: scores stay nRMSE.
BED_ILLUSTRATION_PERCENT: float = 100.0
BED_ILLUSTRATION_RESPONSE_LABEL: str = "Response (% of max recorded)"
#: Legend entry of one (reconstructor, design) line of the single-panel error-curve figure.
BED_CURVE_LEGEND: str = "{model} | {design}"
#: Width factor of the central (median) line of every BED fit-summary figure -- error curves, target reach,
#: calibration, paired-difference box medians -- over LINE_WIDTH (user, 2026-12-01: 25 % thicker).
BED_SUMMARY_LINE_SCALE: float = 1.25
#: Reconstructors drawn without a predictive band in the illustrations (user, 2026-12-01: the observed mean's band
#: spans the whole curve and hides the others); their mean line stays.
BED_ILLUSTRATION_NO_BAND: tuple[str, ...] = ("observed_mean",)
#: Reconstructors never drawn in the illustrations (user, 2026-12-02: the observed mean and its score are dropped).
BED_ILLUSTRATION_EXCLUDE: tuple[str, ...] = ("observed_mean",)
#: Folder-name of a design type inside ``figures/reconstruction_illustration/`` (one sub-folder per design type, e.g.
#: ``eig`` holds TabPFN-2.5 on its ``eig`` design and GP-MLL on its ``eig_gp`` design; user, 2026-12-02).
BED_ILLUSTRATION_DESIGN_DIR: str = "{design}"
#: ELPD figure (user, 2026-12-01; after Tyagi et al. 2025, Brain Stimulation, their model-comparison figure): per
#: snapshot, each reconstructor's expected log pointwise predictive density of the recorded trials NOT used in the fit
#: (out of sample, raw response scale), as the difference from the best reconstructor with a paired SE across tasks.
BED_ELPD_XLABEL: str = "ELPD difference from the best (nats per held-out trial)"
BED_ELPD_PANEL_TITLE: str = "{frac:.0f} % of queries (t = {t})"
BED_ELPD_GROUP: dict[str, str] = {"same": "random design (same queries)", "own": "each on its own design"}
BED_ELPD_TITLE: str = ("Out-of-sample predictive density (ELPD), mean over tasks; error bars: +/- 1 paired SE "
                       "across tasks; 0 = best")
BED_ELPD_ROW_LABEL: str = "{model} | {design}"
#: The declared zero-density rule (user, 2026-12-05), printed under the title when every row shares one floor.
BED_ELPD_FLOOR_NOTE: str = "per-trial log density floored at {floor:g} nats (range-normalised scale), every model"
#: Panel height / width per drawn row of the ELPD figure.
BED_ELPD_ROW_ASPECT: float = 0.13
#: Fit-summary figures of a BED run (2026-11-29): reach of a target error, paired per-task differences, calibration.
BED_REACH_YLABEL: str = "Cells at or below target (%)"
BED_REACH_TITLE: str = "All-site nRMSE <= {target:g}: share of cells reached by each query count"
BED_PAIRED_YLABEL: str = "{model} - {other}\nAUC of all-site nRMSE (per task)"
BED_PAIRED_TITLE: str = "Per-task difference, mean over reps (< 0: {model} lower)"
BED_PAIRED_POINT_ALPHA: float = 0.35
BED_PAIRED_POINT_SIZE: float = 6.0
#: Horizontal spread of a design's per-task points around its x position (data units; deterministic, no RNG).
BED_PAIRED_SPREAD: float = 0.28
BED_PAIRED_SAME: str = "{design} (same queries)"
BED_PAIRED_OWN: str = "{design} (each on its own design)"
BED_CALIBRATION_TITLE: str = "Calibration: does the predictive SD rank the errors? (1 = perfectly, 0 = not at all)"
#: Pad of the shared y range (fraction of the recorded values' span); predictions and bands beyond it are clipped (view
#: only: an extrapolating GP or sigmoid would otherwise flatten the recorded curve).
BED_ILLUSTRATION_YPAD: float = 0.12
#: Recorded trials: colour (1-D; a 2-D figure colours them by level), alpha and marker-size factor.
#: 1-D trials are solid black since 2026-12-02 (user: the queried points are no longer drawn, so the recorded trials
#: carry the data); a 2-D figure keeps the level colours at BED_ILLUSTRATION_TRIAL_ALPHA.
BED_ILLUSTRATION_TRIAL_COLOR: str = OUTLINE_COLOR
BED_ILLUSTRATION_TRIAL_ALPHA_1D: float = 1.0
BED_ILLUSTRATION_TRIAL_ALPHA: float = 0.55
BED_ILLUSTRATION_TRIAL_SIZE: float = 0.7
#: Per-site target (mean of the recorded trials): colour and linestyle (1-D; a 2-D figure colours it by level).
BED_ILLUSTRATION_TARGET_COLOR: str = CALIBRATION_TARGET_COLOR
BED_ILLUSTRATION_TARGET_LINESTYLE: str = "--"
#: Queried trials (filled, 1-D) / queried sites (ring, 2-D), and held-out sites (open diamond): markers and size factors.
BED_ILLUSTRATION_QUERY_COLOR: str = OUTLINE_COLOR
BED_ILLUSTRATION_QUERY_MARKER: str = "o"
BED_ILLUSTRATION_QUERY_SIZE: float = 1.1
BED_ILLUSTRATION_RING_SIZE: float = 2.3
BED_ILLUSTRATION_HELD_MARKER: str = "D"
BED_ILLUSTRATION_HELD_SIZE: float = 1.6
#: Inset (axes fraction) of the score text from a panel's upper-left corner, and the edge-width factor (times
#: REFERENCE_LINE_WIDTH) of the open diamond and ring markers.
BED_ILLUSTRATION_TEXT_INSET: float = 0.03
BED_ILLUSTRATION_EDGE_WIDTH: float = 1.6
#: Line spacing (axes fraction) of the per-reconstructor score lines in a 1-D panel's upper-left corner.
BED_ILLUSTRATION_SCORE_LINE_STEP: float = 0.075
#: The legend above the panels sits in its own grid row, sized from its line count: inches per legend row, legend
#: columns, and the height (in) left for the suptitle. No caption below the panels (user, 2026-12-01).
BED_ILLUSTRATION_LEGEND_ROW_HEIGHT: float = 0.17
BED_ILLUSTRATION_LEGEND_COLUMNS: int = 3
#: Inches per legend column: a narrower figure gets fewer columns (at least one).
BED_ILLUSTRATION_LEGEND_COLUMN_WIDTH: float = 2.2
BED_ILLUSTRATION_TITLE_HEIGHT: float = 0.5
#: Background box of a panel's score text (white, this alpha), so it stays legible over bands and points.
BED_ILLUSTRATION_TEXT_BOX_ALPHA: float = 0.75
#: Task meta key of the subject tag in the title (the task id when absent).
BED_ILLUSTRATION_SUBJECT_KEY: str = "subject"
#: Layouts of a 2-D illustration (``figures.illustration.layout_2d``; user, 2026-12-04): ``curves`` = response vs
#: ``axes[0]``, one line per level of ``axes[1]``; ``surfaces`` = the map as a heatmap over the (``axes[0]``,
#: ``axes[1]``) grid, predicted at the sites (a multi-dimensional reconstruction, drawn as one).
BED_ILLUSTRATION_LAYOUTS: tuple[str, ...] = ("curves", "surfaces")
#: Panel height / width of a surface panel, and the colormap (shared range = the measured targets, % of max).
BED_ILLUSTRATION_PANEL_ASPECT_SURFACE: float = 0.75
BED_ILLUSTRATION_SURFACE_CMAP: str = SEQUENTIAL_CMAP
#: Title: the subject tag and the design type, nothing else (user, 2026-12-02).
BED_ILLUSTRATION_TITLE: str = "{subject} | {design}"
#: Panel, legend and caption texts.
BED_ILLUSTRATION_TEXT: dict[str, str] = {
    "snapshot": "{t} of {total} queries",
    "score": "{model}: {rmse:.2f}",
    "score_header": "nRMSE, all sites",
    "row_score": "{model}: nRMSE (all sites) {rmse:.2f}",
    "fallback": " (fallback)",
    "measured_row": "Measured",
    "trials": "recorded trials",
    "target": "target (site mean of the recorded trials)",
    "queried": "queried so far",
    "held_out": "held-out site (scored)",
    "prediction": "{model}: predictive mean",
    "band": "band: central {c:.0f} % (mean +/- {z:.2f} SD)",
    "level": "{label} = {value:g}",
    "measured_surface": "Measured (site target)",
    "surface_score": "nRMSE (all sites) {rmse:.2f}",
}

# --- hbMEP-paper style comparison (Tyagi et al. 2025, their model-comparison and example-fit panels; user, 2026-12-09) -----
#: ELPD panels: a black circle = mean ELPD +/- SEM of each model, a grey triangle = mean paired difference from the best model
#: +/- the SE of that difference; a triangle is filled when the difference is at least ``n_sem`` standard errors.
BED_HBMEP_MEAN_COLOR: str = OUTLINE_COLOR
BED_HBMEP_DELTA_COLOR: str = NEUTRAL_GREY
BED_HBMEP_MEAN_MARKER: str = "o"
BED_HBMEP_DELTA_MARKER: str = "^"
BED_HBMEP_ELPD_PANEL_TITLES: dict[str, str] = {
    "mean": "ELPD, mean $\\pm$ SEM",
    "delta": "Difference from the best,\nmean $\\pm$ SE of the difference",
}
#: Title of a snapshot's pair of panels (``{t}`` = queries made, ``{total}`` = the budget).
BED_HBMEP_ELPD_SNAPSHOT_TITLE: str = "{t} of {total} queries (n = {n} cells)"
BED_HBMEP_ELPD_XLABELS: dict[str, str] = {
    "mean": "ELPD\n(nats per held-out trial)",
    "delta": "Best minus model\n(nats per held-out trial)",
}
BED_HBMEP_CLEAR_LABEL: str = "$\\Delta\\mu \\geq {n_sem:g}\\,\\Delta\\mathrm{{sem}}$"
BED_HBMEP_NOT_CLEAR_LABEL: str = "$\\Delta\\mu < {n_sem:g}\\,\\Delta\\mathrm{{sem}}$"
BED_HBMEP_ELPD_NOTE: str = ("Held-out-trial predictive density at a prefix of the random design (not PSIS-LOO); "
                            "the unit of replication is a task x repetition cell")
#: Panel height / width per drawn row of the hbMEP-style ELPD figure, and its width token by number of snapshots.
BED_HBMEP_ELPD_ROW_ASPECT: float = 0.22
BED_HBMEP_ELPD_WIDTHS: dict[int, str] = {1: "onehalf", 2: "wide"}
BED_HBMEP_ELPD_WIDTH_DEFAULT: str = "full"
#: Example fits (illustration style ``hbmep``): queried pulses in a dark grey, the other recorded pulses pale, a black
#: predictive mean and a grey band; one panel per model (columns) and snapshot (rows).
BED_HBMEP_QUERIED_COLOR: str = CALIBRATION_TARGET_COLOR
BED_HBMEP_UNQUERIED_COLOR: str = "#D9D9D9"
BED_HBMEP_MEAN_LINE_COLOR: str = OUTLINE_COLOR
BED_HBMEP_BAND_COLOR: str = NEUTRAL_GREY
BED_HBMEP_BAND_ALPHA: float = 0.35
BED_HBMEP_QUERIED_SIZE: float = 1.3
BED_HBMEP_UNQUERIED_SIZE: float = 0.9
BED_HBMEP_PANEL_ASPECT: float = 0.8
BED_HBMEP_LEGEND_ROW_HEIGHT: float = 0.17
BED_HBMEP_TITLE_HEIGHT: float = 0.45
BED_HBMEP_TEXT: dict[str, str] = {
    "queried": "Queried pulses",
    "unqueried": "Other recorded pulses",
    "mean": "Predictive mean",
    "band": "{c:.0f} % predictive interval",
    "score": "nRMSE {rmse:.2f}",
    "row": "{t} of {total} queries",
}
#: Legend texts of the ``models`` illustration style (the hbMEP grid with each model in its own colour; user,
#: 2026-12-09): the mean and band entries name the colour rule, since each column carries its model's colour.
BED_MODEL_GRID_TEXT: dict[str, str] = {
    "mean": "Predictive mean (the column's model colour)",
    "band": "{c:.0f} % predictive interval",
}
#: Inches per legend column of the per-model grid illustrations (``hbmep`` and ``models`` styles): wider than the
#: overlay's, since the target entry is long; a narrower figure wraps the legend onto more rows.
BED_MODEL_GRID_LEGEND_COLUMN_WIDTH: float = 2.8
#: ``figures.illustration.style`` values: the existing multi-model overlay, the hbMEP-paper style, and the same
#: per-model grid in model colours with the target line (``models``).
BED_ILLUSTRATION_STYLES: tuple[str, ...] = ("default", "hbmep", "models")
#: Example-task rule of ``figures.illustration.examples`` (tasks at percentiles of a reconstructor's final readout on a
#: design): the keys it needs, all required.
BED_EXAMPLE_KEYS: tuple[str, ...] = ("design_label", "reconstructor", "rep", "readout", "percentiles")

# --- *Surrogates for BED in recruitment curves* (``visualization/paper.py``; user, 2026-12-26; after Tyagi et al. 2025, Fig. 3)
#: The rectified-logistic model is fitted per curve in the example and R^2 rows and hierarchically in the ELPD row: the
#: figure says which, where it is drawn. Other models keep :func:`model_label`.
PAPER_RECRUITMENT_LEGEND: dict[str, str] = {"hbmep_rectified_logistic": "Rectified-logistic, per curve"}
#: The reference model of this figure is black: the baseline grey is too pale for a main comparator.
PAPER_RECRUITMENT_COLORS: dict[str, str] = {"hbmep_rectified_logistic": BED_HBMEP_MEAN_COLOR}
PAPER_RECRUITMENT_TITLES: dict[str, str] = {"hbmep_rectified_logistic": "Rectified-logistic"}
PAPER_LOO_LABELS: dict[str, str] = {"hbmep_rectified_logistic": "Rect.-logistic\n(hierarchical)"}
PAPER_LOO_XLABEL: str = "Leave-one-out ELPD, summed over MEPs (nats, higher is better)"
PAPER_LOO_TITLE: str = "{title}\n{pulses:,} MEPs, {curves:,} curves"
PAPER_LOO_LEGEND: dict[str, str] = {"elpd": "ELPD $\\pm$ SE", "delta": "Difference from the best model $\\pm$ SE"}
#: Vertical offset of the difference triangle above its model's circle (rows are 1 apart), and the row margins.
PAPER_LOO_DELTA_OFFSET: float = 0.26
PAPER_LOO_YLIM_PAD: tuple[float, float] = (0.45, 0.6)
PAPER_LOO_X_TICKS: int = 3
#: Opacity at the centre of the shaded predictive of the example fits (all nested intervals stacked).
PAPER_DENSITY_MAX_ALPHA: float = 0.6
PAPER_RECRUITMENT_SCORE: str = "$R^2$ {r2:.2f}"
PAPER_RECRUITMENT_NOTE: str = "{title}, one curve after {t} of {total} random pulses ({percent:.0f} % of the budget)"

# --- BED E2: queries to a reconstruction threshold (``visualization/bed_threshold.py``; user, 2026-12-04) ------------
#: Sub-folder of ``figures/`` of the E2 figures.
BED_E2_DIR: str = "queries_to_tau"
#: Panel titles of the two crossing definitions (first crossing = the endpoint; sustained = secondary).
BED_E2_CROSSING_TITLES: dict[str, str] = {"first": "First crossing", "sustained": "Sustained crossing (stays >= tau)"}
#: Titles, labels and legend entries.
BED_E2_REACH_TITLE: str = "{readout} >= {tau:g}: share of cells reached by each query count"
BED_E2_REACH_YLABEL: str = "Cells reached (%)"
BED_E2_SWEEP_TITLE: str = "Sensitivity to the threshold: queries to {readout} >= tau (declared tau = {tau:g})"
BED_E2_MEDIAN_YLABEL: str = "Median queries to tau\n(IQR band; open = not reached)"
BED_E2_CENSORED_YLABEL: str = "Cells not reached\nwithin the budget (%)"
BED_E2_TAU_XLABEL: str = "Threshold tau ({readout})"
BED_E2_LEGEND: str = "{model} | {design}"
#: Relative thresholds (``figures.queries_to_tau.tau_relative_to``): the threshold is ``tau`` x a per-task ceiling.
BED_E2_REACH_TITLE_RELATIVE: str = "{readout} >= {tau:g} x {ceiling}: share of cells reached by each query count"
BED_E2_SWEEP_TITLE_RELATIVE: str = ("Sensitivity to the threshold: queries to {readout} >= tau x {ceiling} "
                                    "(declared tau = {tau:g})")
BED_E2_TAU_XLABEL_RELATIVE: str = "Threshold tau (fraction of {ceiling}; {readout})"
BED_E2_CEILING_NAMES: dict[str, str] = {"split_half_r2": "split-half ceiling"}
#: A reference system (each surrogate on a reference design, e.g. random) is drawn lighter and thinner.
BED_E2_REFERENCE_ALPHA: float = 0.45
BED_E2_REFERENCE_WIDTH: float = 0.7
#: Band of the median curve (inter-quartile range), the declared-tau marker and the "median not reached" marker.
BED_E2_BAND_ALPHA: float = 0.15
BED_E2_TAU_LINESTYLE: str = ":"
BED_E2_CENSORED_MARKER: str = "o"
BED_E2_PERCENT: float = 100.0

# --- BED E1: map vs optimum, the (regret, R^2) plane (``visualization/bed_budget_readouts.py``) ----------------------
#: Sub-folder of ``figures/`` of the E1 figure.
BED_E1_DIR: str = "budget_readouts"
#: Design -> (marker, legend name). Key: the acquisition type of an active design, the design name of any other. Colour is
#: the reconstructor's; an open marker = the design was driven by the other model (cross reconstruction).
BED_E1_DESIGNS: dict[str, tuple[str, str]] = {
    "random": ("o", "random"),
    "halton": ("h", "Halton"),
    "one_factor": ("P", "one factor at a time"),
    "watson_pairwise": ("X", "Watson pairwise"),
    "max_variance": ("s", "max variance"),
    "max_entropy": ("p", "max entropy"),
    "eig": ("D", "EIG"),
    "eig_mixture": ("D", "EIG"),
    "ei": ("^", "EI"),
    "ts_marginal": ("v", "TS (ts_marginal)"),
    "ts_joint": ("<", "TS (ts_joint)"),
}
BED_E1_PANELS_PER_ROW: int = 3
BED_E1_PANEL_ASPECT: float = 1.0
BED_E1_MARKER_SIZE: float = 6.0
BED_E1_PANEL_TITLE: str = "{n} queries"
BED_E1_YLABEL: str = "$R^2$, all sites\n(median over channels)"
#: The split-half reference: the half-A site means used as the reconstruction (what every trial a design may query knows).
BED_E1_REFERENCE_MARKER: str = "*"
BED_E1_REFERENCE_SIZE: float = 9.0
BED_E1_REFERENCE_LABEL: str = "all half-A trials"
BED_E1_CROSS_LABEL: str = "open: the other model's design"
BED_E1_LEGEND_COLUMNS: int = 4

# --- BED waveform curves (Hyp D, in-house sweep; ``visualization/bed_waveform_curves.py``, user 2026-12-02) ---------
#: Sub-folder of ``figures/`` holding the surrogate-reconstructed screening views (one sub-folder per surrogate).
BED_WAVEFORM_DIR: str = "waveform_curves"
#: Title of a surrogate's reconstructed view: subject, surrogate, its best design, the drawn prefix.
BED_WAVEFORM_TITLE: str = "{view}: {subject} | {channel} | {model} on {design}, {t} of {total} queries"
#: The D3 figure's title (all channels in one figure).
BED_WAVEFORM_D3_TITLE: str = "{view}: {subject} | {model} on {design}, {t} of {total} queries (rep {rep})"
BED_WAVEFORM_D3_LEGEND: dict[str, str] = {"truth": "target (held-back half, site mean)",
                                          "truth_recorded": "target (site mean of the recorded trials)",
                                          "prediction": "{model}: predicted mean"}
#: Error and reach figures of the marginal curves (both surrogates, each on its best design).
BED_WAVEFORM_ERROR_YLABEL: str = "Marginal-curve nRMSE\n(fraction of the map's range)"
BED_WAVEFORM_ERROR_TITLE: str = "D3 marginal curves: median error over tasks x reps, each on its best design"
BED_WAVEFORM_REACH_TITLE: str = "D3 marginal curves: share at or below nRMSE {target:g} by each query count"
BED_WAVEFORM_PANEL_TITLE: str = "{axis}"
BED_WAVEFORM_LEGEND: str = "{model} | {design}"
#: Panel height / width of the D3 reconstruction figure (rows = channels, columns = axes).
BED_WAVEFORM_D3_PANEL_ASPECT: float = 0.75
#: y range (%) of the reach figure, and the pad (fraction of the truth's span) of the reconstructed D5's shared y range.
BED_WAVEFORM_REACH_YLIM: tuple[float, float] = (0.0, 100.0)
BED_WAVEFORM_D5_YPAD: float = 0.1

#: Titles of the drift-diagnostic figures (Hyp E, ``analysis/drift_diagnostics.py``), one per figure file.
DRIFT_VIEW_TITLES: dict[str, str] = {
    "response": "Response drift: gain and map shape",
    "recording": "Recording track: floor and pre-onset baseline",
    "sweep_means": "Sweep-mean response per EMG channel",
    "channel": "{implant} - {muscle}: gain and map shape",
}
#: Per-channel drift figure (user, 2026-11-27): width token, row heights relative to the panel width (gain line, then
#: the map-similarity matrix) and the legend label of the drawn channel.
DRIFT_CHANNEL_FIG_WIDTH: str = "onehalf"
DRIFT_CHANNEL_ROW_ASPECTS: tuple[float, float] = (0.45, 0.85)
DRIFT_THIS_CHANNEL_LABEL: str = "This channel"
DRIFT_THIS_CHANNEL_COLOR: str = OUTLINE_COLOR
#: Display names of the drift implants (rat3 sessions); unknown implants fall back to the file stem with spaces.
DRIFT_IMPLANT_LABELS: dict[str, str] = {
    "rat3_C4_300uA": "rat3 C4 300 µA",
    "rat3_C5_200uA": "rat3 C5 200 µA",
    "rat3_C5_350uA": "rat3 C5 350 µA",
    "rat3_C6_300uA": "rat3 C6 300 µA",
    # Sessions without sweeps, read in 64-stimulation blocks (user, 2026-11-27).
    "rat1_C5_500uA": "rat1 C5 500 µA",
    "rat1_C5_700uA": "rat1 C5 700 µA",
    "rat1_midC4_500uA": "rat1 mid-C4 500 µA",
    "rat2_C4_300uA": "rat2 C4 300 µA",
    "rat2_C5_300uA": "rat2 C5 300 µA",
    "rat2_C6_300uA": "rat2 C6 300 µA",
}
DRIFT_CHANNEL_LABEL: str = "Each EMG channel"
DRIFT_MEAN_LABEL: str = "Mean over channels"
DRIFT_GAIN_REFERENCE_LABEL: str = "Gain, mean over channels"
DRIFT_PARTIAL_SWEEP_LABEL: str = "Partial sweep"
DRIFT_OFFSCALE_LABEL: str = "Mean outside the axis range (value in the table)"
DRIFT_UNDEFINED_NOTE: str = "{n} undefined"
DRIFT_CLIPPED_NOTE: str = "{n} clipped"
#: Display range of the log2 gain and floor axes (user, 2026-11-25; the package's range). Only the view is cut: rat3 C4's
#: onset sweeps reach about -10; clipped values are drawn at the edge, counted on the panel and kept in the tables.
DRIFT_LOG2_YLIM: tuple[float, float] = (-0.5, 1.0)
#: Colour of the channel-mean line of every drift-diagnostic panel (user, 2026-11-25). These figures carry no model
#: rows, so a blue mean cannot be read as TabPFN; it is still not ``ANCHOR_PFN`` itself.
DRIFT_MEAN_COLOR: str = "#2B7BD6"
#: Symmetric colour limit (log2) of the sweep-mean heatmap; the package used +-1.5.
DRIFT_HEATMAP_CLIP: float = 1.5
#: Markers of a channel mean below / above the axis range.
DRIFT_OFFSCALE_MARKERS: tuple[str, str] = ("v", "^")
#: Panel height / width of each heatmap row of the sweep-mean figure (taller than a line panel, user 2026-11-25).
DRIFT_HEATMAP_ROW_ASPECT: float = 1.0
#: Drift diagnostics on the stimulation index (user, 2026-12-01): the ``time_sweep`` views, one title per figure file.
#: ``{w}`` is the running window (config ``analysis.track_width``).
DRIFT_TIME_VIEW_TITLES: dict[str, str] = {
    "response": ("Response drift on the stimulation index: gain (running mean over {w} stimulations) and each "
                 "electrode's temporal variogram"),
    "recording": "Recording track on the stimulation index (running mean / median over {w} stimulations)",
    "raster": "Every stimulation's response relative to its electrode's session mean, per EMG channel",
    "channel": "{implant} - {muscle}: gain (running mean over {w} stimulations), every hit, temporal variogram",
}
DRIFT_VARIOGRAM_REFERENCE_LABEL: str = "No temporal structure (= 1)"
DRIFT_VARIOGRAM_REFERENCE: float = 1.0
DRIFT_VARIOGRAM_HIDDEN_NOTE: str = "{n} bins with < {m} electrodes not drawn"
#: Most major ticks on a stimulation-index axis (rat3 C6 runs to 2,560).
DRIFT_TIME_X_NBINS: int = 5
#: Major ticks of the variogram's log lag axis within each decade (1, 3, 10, 30, ...), printed as plain numbers.
DRIFT_LAG_TICK_SUBS: tuple[float, ...] = (1.0, 3.0)
#: Panel height / width of the line rows of the time_sweep figures (sessions are 700-2,600 stimulations long).
DRIFT_TIME_LINE_ASPECT: float = 0.5
#: Per-channel time_sweep figure: width token, row heights relative to the width (gain line, then the electrode raster
#: beside the variogram) and the width split of row 2 (raster with its colorbar, variogram).
DRIFT_TIME_CHANNEL_FIG_WIDTH: str = "double"
DRIFT_TIME_CHANNEL_ROW_ASPECTS: tuple[float, float] = (0.22, 0.42)
DRIFT_TIME_CHANNEL_SPLIT: tuple[float, float] = (2.4, 1.2)
DRIFT_RASTER_COLORBAR_PAD: float = 0.01
DRIFT_RASTER_COLORBAR_FRACTION: float = 0.05
#: Marker area (pt^2) of one hit in the per-channel electrode raster.
DRIFT_RASTER_MARKER_AREA: float = 3.0
#: Background of the raster panels, so that a hit at its electrode's mean (white) differs from no hit.
DRIFT_RASTER_BACKGROUND: str = "#DADADA"
#: Title of the pooled cumulative-regret panel when the x axis is the stimulation index (origins share one grid).
DRIFT_POOLED_TITLE_STIMULATION: str = "All {n} channels (aligned on the stimulation index)"

# --- Drift-forecast figures (Hyp E, ``visualization/drift_forecast.py``) -------------------------------------------
#: Row order of every per-model drift figure: TabPFN family, GP family, then the non-learning reference.
DRIFT_MODEL_ORDER: tuple[str, ...] = (
    "tabpfn_v2_5_t", "tabpfn_v2_5", "tabpfn_recency", "gp_static", "gp_drift", "gp_forget",
    "gp_periodic_fixed", "gp_periodic_learned", "persistence",
)
#: The three forecasters of the per-channel illustration (the drift package's illustrated trio: TabPFN-2.5 + t, the GP
#: without time, the GP with an additive drift term).
DRIFT_ILLUSTRATION_MODELS: tuple[str, ...] = ("tabpfn_v2_5_t", "gp_static", "gp_drift")
#: The named contrast of the drift forecast (``a`` vs ``b``, the config's role ``named``) when a run has none.
DRIFT_NAMED_CONTRAST: tuple[str, str] = ("tabpfn_v2_5_t", "gp_static")
#: Half-width of the cumulative-regret and sensitivity bands in standard errors over channels.
DRIFT_SE_BAND_MULTIPLE: float = 1.96
#: Illustration geometry: electrodes shown in the top row (best, 2nd best, ... of the session), where the early map row
#: sits among the origins (fraction of the way through), the percentile of the ground-truth maps that tops the colour
#: scale, the pad of the top row's y range (fraction of its span) and the colorbar column's width.
DRIFT_ILLUSTRATION_TOP_ELECTRODES: int = 3
DRIFT_ILLUSTRATION_EARLY_FRACTION: float = 0.25
DRIFT_ILLUSTRATION_VMAX_PERCENTILE: float = 99.5
DRIFT_ILLUSTRATION_YPAD: float = 0.08
DRIFT_ILLUSTRATION_COLORBAR_WIDTH: float = 0.02
#: Heights of the illustration rows relative to one map-panel width (top row, then each map row).
DRIFT_ILLUSTRATION_ROW_ASPECTS: tuple[float, float, float] = (0.85, 1.0, 1.0)
#: Characters per line of the figure caption (the SVG keeps text as text, so it cannot wrap itself).
DRIFT_CAPTION_WRAP_CHARS: int = 200
#: Marker areas (points^2) of the ground-truth star and a model's pick ring on the maps.
DRIFT_MAP_STAR_SIZE: float = 50.0
DRIFT_MAP_RING_SIZE: float = 40.0
#: Width token of the per-channel illustration (a 6-column map row needs the room for a two-line title per map) and the
#: height (inches) of its footer (legend and caption).
DRIFT_ILLUSTRATION_WIDTH: str = "full"
DRIFT_ILLUSTRATION_FOOTER_HEIGHT: float = 1.3
#: Footer height (in) of an illustration without caption (the stimulation-index view, user 2026-12-02): legend only.
DRIFT_ILLUSTRATION_LEGEND_FOOTER_HEIGHT: float = 0.6
#: Extra footer height (in) on synthetic channels: one more legend row (truth line, diamond) and one caption line.
DRIFT_ILLUSTRATION_TRUTH_FOOTER_EXTRA: float = 0.35
# --- Synthetic drift benchmark (Hyp E, task-plan Step 16; ``visualization/drift_synthetic.py``) -----------------------
#: Display names of the scenarios (the implant id is ``synth_<scenario>_<protocol>``) and of the delivery protocols;
#: an unknown one falls back to its id with spaces.
DRIFT_SYNTHETIC_SCENARIO_LABELS: dict[str, str] = {
    "null": "No drift", "gain": "Uneven gain", "migration": "Migration",
    "swap_fast": "Peak swap (fast)", "swap_slow": "Peak swap (slow)",
}
DRIFT_SYNTHETIC_PROTOCOL_LABELS: dict[str, str] = {"sweeps": "Sweeps", "shuffle": "Shuffled blocks"}
DRIFT_SYNTHETIC_PANEL_TITLE: str = "{scenario}, {protocol}"
#: The three ground truths of the pick-regret audit: legend text and marker. No window width here (a config value).
DRIFT_SYNTHETIC_GT_LABELS: dict[str, str] = {
    "symmetric": "Symmetric window (in-vivo rule)", "future": "Future-only window", "true": "True expected response",
}
DRIFT_SYNTHETIC_GT_MARKERS: dict[str, str] = {"symmetric": "o", "future": "s", "true": "^"}
#: Truth maps: fractions of the session shown (first stimulation, middle, last), the title of each column, the width
#: token and the panel aspect of the map grid, and the width of the colorbar column (fraction of the axes).
DRIFT_SYNTHETIC_TRUTH_FRACTIONS: tuple[float, ...] = (0.0, 0.5, 1.0)
DRIFT_SYNTHETIC_TRUTH_TITLE: str = "j = {j}"
DRIFT_SYNTHETIC_TRUTH_WIDTH: str = "double"
DRIFT_SYNTHETIC_PANEL_ASPECT: float = 0.9
DRIFT_SYNTHETIC_COLORBAR_FRACTION: float = 0.05
#: Regret and error grids (rows = protocol, columns = scenario): width token, panel aspect, vertical spacing of the three
#: ground-truth markers of one model (fraction of a model row) and the title of the regret figure.
DRIFT_SYNTHETIC_GRID_WIDTH: str = "full"
DRIFT_SYNTHETIC_GRID_ASPECT: float = 0.75
DRIFT_SYNTHETIC_MARKER_SPREAD: float = 0.22
DRIFT_SYNTHETIC_TITLES: dict[str, str] = {
    "truth": "Truth maps of one synthetic draw per scenario",
    "regret": "Pick regret of each model under three ground truths (mean over draws, {ci:.0%} bootstrap interval)",
    "error": "Error of the forecast mean against the truth (mean over draws, +-{k:g} SE)",
}
#: Fraction of a model row spanned by a model's mean bar in the score strip, and the alpha of its channel dots.
DRIFT_STRIP_BAR_HALF_HEIGHT: float = 0.38
DRIFT_STRIP_DOT_ALPHA: float = 0.8
#: Inches per model row of a score strip, and the vertical spread of one model's implant dots (fraction of a row).
DRIFT_STRIP_ROW_HEIGHT: float = 0.42
DRIFT_STRIP_DOT_SPREAD: float = 0.55
#: Width token of a one-row panel grid by its panel count (the widest token beyond the table).
DRIFT_GRID_WIDTHS: dict[int, str] = {1: "onehalf", 2: "double", 3: "wide"}
#: Width of the cumulative-regret row (implants + the pooled panel; five panels on rat3).
DRIFT_REGRET_WIDTH: str = "full"
#: Most legend columns of a drift summary figure (a longer legend wraps onto more rows).
DRIFT_LEGEND_MAX_COLUMNS: int = 4
#: Panel aspect of the PIT histogram and cumulative-regret grids.
DRIFT_PIT_PANEL_ASPECT: float = 0.8
DRIFT_REGRET_PANEL_ASPECT: float = 0.75
#: Cumulative-regret models drawn without their SE band (user, 2026-11-26: GP static's band crowded the panels).
DRIFT_REGRET_NO_BAND_MODELS: tuple[str, ...] = ("gp_static",)
#: The pooled ("all channels") regret panel shows a forecast number while at least this fraction of the channels has
#: it (the package's ``min_frac``).
DRIFT_POOLED_MIN_FRACTION: float = 0.5
DRIFT_POOLED_TITLE: str = "All {n} channels (aligned on forecast number)"
#: CRPS across the session (user, 2026-11-27: replaces the contrast figure and the score strip's CRPS-ratio panel):
#: one panel per implant, the mean over its channels of each forecast's CRPS divided by the channel's response range
#: (the span of its measured sweep x electrode means over the session, the illustrations' 0-1 scale). Models drawn,
#: width, panel aspect, log y axis and the panel title.
DRIFT_SESSION_MODELS: tuple[str, ...] = ("tabpfn_v2_5_t", "tabpfn_v2_5", "gp_static", "gp_drift", "gp_forget")
DRIFT_SESSION_WIDTH: str = "full"
DRIFT_SESSION_PANEL_ASPECT: float = 0.8
DRIFT_SESSION_LOG_Y: bool = True
DRIFT_SESSION_PANEL_TITLE: str = "{implant} ({n} channels)"
#: Titles of the drift-forecast figures, one per file (the per-channel illustration title is built from the channel).
DRIFT_FORECAST_VIEW_TITLES: dict[str, str] = {
    "sensitivity": ("{implants}: forecast scores vs stimulations kept per window (electrodes chosen by Sobol points; "
                    "{n_channels} channels, {n_draws} draws; mean over channels)"),
    "illustration": "{implant} - {muscle}: how each model forecasts the next {w} stimulations",
    "scores": "Next-window forecast scores per EMG channel",
    "session_crps": "CRPS of every next-window forecast across the session (fraction of each channel's response range)",
    "ranks": ("Forecast scores as ranks: each model's rank within every EMG channel, averaged over channels "
              "(1 = best of {m})"),
    "pit": "PIT histograms of the next-window forecasts",
    "regret": "Cumulative relative regret of the picked electrode",
    "regret_true": "Cumulative relative regret of the picked electrode against the true expected response at T + 1",
}
#: Pooled panel of the cumulative-regret figures when it pools a named subset of implants (synthetic runs: the drift
#: scenarios only, 2026-12-08); ``{name}`` is the group, ``{n}`` its channels.
DRIFT_POOLED_GROUP_TITLE: str = "{name}: {n} channels (aligned on forecast number)"
DRIFT_POOLED_GROUP_TITLE_STIMULATION: str = "{name}: {n} channels (aligned on the stimulation index)"
DRIFT_ILLUSTRATION_TOP_TITLES: tuple[str, ...] = ("best electrode (#{electrode})", "2nd best (#{electrode})",
                                                  "3rd best (#{electrode})")
DRIFT_ILLUSTRATION_MEAN_TITLE: str = "mean of the {n} best"
#: x axis of the illustration's top row -> its subfolder of ``forecast_illustration/`` (user, 2026-11-30): the
#: stimulation index (every hit at its own stimulation) or one point per window of ``window`` stimulations.
DRIFT_ILLUSTRATION_X_AXES: dict[str, str] = {"stimulation": "time_sweep", "window": "stimulation_sweep"}
#: The x axes drawn per dataset (keys of :data:`DRIFT_ILLUSTRATION_X_AXES`); a dataset not listed gets every axis. The
#: synthetic benchmark is read on the stimulation index only (user, 2026-12-09: its runs write no ``stimulation_sweep/``).
DRIFT_X_AXES_BY_DATASET: dict[str, tuple[str, ...]] = {"synthetic": ("stimulation",)}
#: Legend and panel texts of the per-channel illustration.
DRIFT_ILLUSTRATION_TEXT: dict[str, str] = {
    "forecast": "{model}: forecast mean (band: central {c:.0f} % predictive interval)",
    "forecast_t1": "{model}: forecast at T + 1 of each refit (band: central {c:.0f} % interval where delivered)",
    "gt": "ground truth: mean of hits within +/-{h} stimulations (not causal)",
    "measured": "measured (one stimulation)",
    "measured_window": "measured (that window)",
    "above": "measured, above the axis",
    "below": "measured, below the axis",
    "origin": "forecast origin: refit on every stimulation before it",
    "star": "star: best electrode of the window ground truth",
    "ring": "ring: the model's pick",
    "map_measured": "measured, window {window}\n({n} electrodes)",
    "map_gt": "hit-mean ground truth\nstimulations {lo}-{hi}",
    "map_seen": "mean of the data seen\nwindows 0-{k}",
    "map_seen_stimulation": "mean of the data seen\nstimulations 0-{t}",
    "row_label_stimulation": "forecast at stimulation {t1}\nfrom stimulations 0-{t}",
    "map_model": "{model}\nregret {regret:.2f}, log score {log_score:.2f}",
    "map_model_true": "{model}\nregret {regret:.2f} (true {regret_true:.2f}), log {log_score:.2f}",
    "map_truth_stimulation": "true expected response\nstimulation {t1}",
    "map_truth_window": "true expected response\nmean over window {window}",
    "truth": "true expected response E[y | electrode, t] (synthetic only)",
    "diamond": "diamond: true best electrode",
    "row_label": "forecast from windows 0-{k}\nfor window {window}",
    "no_forecast": "no forecast",
}
#: First caption sentence, keyed by the top row's x axis (:data:`DRIFT_ILLUSTRATION_X_AXES`).
DRIFT_ILLUSTRATION_TOP_NOTE: dict[str, str] = {
    "stimulation": ("Top row: each electrode on the stimulation index; dots are its measured responses, each model's "
                    "line its forecast for those stimulations, issued at the last origin before them (thin vertical "
                    "lines: the models refit every {w} stimulations, on everything before), the dashed steps the "
                    "window ground truth."),
    "window": ("Top row: one point per window of {w} stimulations; dots are the electrode's mean measured response in "
               "that window (none where it was not stimulated), each model's line its mean forecast over the window's "
               "stimulations of that electrode, the dashed line the window ground truth; for the mean of several "
               "electrodes, the band is the average of their bounds."),
}
DRIFT_ILLUSTRATION_CAPTION: str = (
    "{top} Maps share one colour scale; grey "
    "cells are electrodes not stimulated in that window. A window is {w} consecutive stimulations (a sweep on rat3). "
    "The ground truth is each electrode's mean evoked peak over its hits within "
    "+/-{h} stimulations of the window's first stimulation (it uses stimulations after the origin, so it is not causal) "
    "and gates nothing. Regret is relative to the ground-truth range; log score is the causal-bin log score averaged "
    "over the window's stimulations. Windows are 0-based, as in the tables. The band is the central "
    "{c:.0f} % interval of each model's own predictive (TabPFN: quantiles of its bar distribution; GPs: Gaussian). {scale}"
)
#: Synthetic channels only (2026-12-08): the exact truth drawn next to the window ground truth. Same grey as the dashed
#: window ground truth, solid, so the pair reads as "the target" and "its in-vivo estimate".
DRIFT_TRUTH_COLOR: str = CALIBRATION_TARGET_COLOR
DRIFT_TRUTH_LINESTYLE: str = "-"
DRIFT_TRUTH_LINE_WIDTH_FACTOR: float = 1.3
#: Marker of the true best electrode on the synthetic truth map (the star stays the window ground truth's best).
DRIFT_MAP_TRUE_BEST_MARKER: str = "D"
DRIFT_MAP_TRUE_BEST_SIZE: float = 30.0
#: Caption sentence appended on synthetic channels.
DRIFT_ILLUSTRATION_TRUTH_NOTE: str = (
    "Synthetic channel: the solid grey line and the 'true expected response' map are the exact E[y | electrode, t] "
    "(diamond: its best electrode); 'true' regret is the pick's regret against it at T + 1.")
#: Draw the illustrations on each channel's 0-1 scale (user, 2026-11-26); the models still predict raw EMG.
DRIFT_ILLUSTRATION_UNIT_SCALE: bool = True
#: Last caption sentence, keyed by ``unit_scale``.
DRIFT_RESPONSE_SCALE_NOTE: dict[bool, str] = {
    False: "Responses are on the file's raw EMG scale.",
    True: ("Responses are min-max scaled per channel for display (0 and 1 = the lowest and highest measured "
           "sweep x electrode mean of the session); every model is fitted and scored on raw EMG."),
}
#: *Spinal drift* (archival-paper figure, ``visualization/drift_tracking.py``; *Within-session drift tracking* until
#: 2026-12-09).
DRIFT_TRACKING_TITLE: str = "Spinal drift"
DRIFT_TRACKING_WIDTH: str = "double"
#: Row heights (in): (a) sweep means + (b) rank matrix, (c) example forecast; width ratio of (a) to (b).
DRIFT_TRACKING_ROW_HEIGHTS: tuple[float, float] = (3.0, 1.9)
DRIFT_TRACKING_TOP_RATIOS: tuple[float, float] = (1.0, 1.0)
#: Height / width of the row-1 panels (user, 2026-11-26: square).
DRIFT_TRACKING_TOP_BOX_ASPECT: float = 1.0
DRIFT_TRACKING_SWEEP_MEAN_YLIM: tuple[float, float] = (-0.75, 0.75)
DRIFT_TRACKING_EXAMPLE_MODELS: tuple[str, ...] = ("tabpfn_v2_5_t", "gp_static", "gp_drift")
DRIFT_TRACKING_EXAMPLE_N_TOP: int = 3
DRIFT_TRACKING_EXAMPLE_TITLE: str = "Example: {implant}, {muscle}"
#: Models of the rank matrix (user, 2026-11-26: TabPFN-recency and persistence left out).
DRIFT_TRACKING_SCORE_MODELS: tuple[str, ...] = ("tabpfn_v2_5_t", "tabpfn_v2_5", "gp_static", "gp_drift", "gp_forget")
DRIFT_TRACKING_SWEEP_MEAN_TITLE: str = "{implant} ({n} EMG channels)"
DRIFT_TRACKING_MEASURED_LABEL: str = "Measured (one stimulation)"
DRIFT_TRACKING_ORIGIN_LABEL: str = "Forecast origin (refit every {w} stimulations)"
DRIFT_TRACKING_GT_LABEL: str = "Ground truth (hits within +/-{h} stimulations)"
DRIFT_TRACKING_BAND_LABEL: str = "Central {c:.0f} % predictive interval"
DRIFT_TRACKING_LEGEND_COLUMNS: int = 4
DRIFT_TRACKING_LETTER_OFFSET: tuple[float, float] = (0.0, 6.0)
#: Gap (pt) between a panel letter and the left edge of a panel without y-axis labels (the synthetic figure's maps).
DRIFT_TRACKING_MAP_LETTER_GAP: float = 4.0
#: *Synthetic drift* (archival-paper figure, 2026-12-09; ``drift_tracking.plot_synthetic_drift``): same layout and sizes
#: as the spinal figure. Panel (a) is a grid of truth maps (rows, columns): the no-drift base, then each drift scenario.
SYNTHETIC_DRIFT_TITLE: str = "Synthetic drift (exact truth, shuffled delivery)"
SYNTHETIC_DRIFT_MAP_GRID: tuple[int, int] = (2, 2)
SYNTHETIC_DRIFT_MAP_TITLE: str = "{scenario}\nstimulation {j}"
SYNTHETIC_DRIFT_RANK_TITLE: str = "Mean rank, {n} drift channels\n(1 = best of {m})"
SYNTHETIC_DRIFT_EXAMPLE_TITLE: str = "Example: {scenario}, {draw}"
SYNTHETIC_DRIFT_EXAMPLE_TITLES: tuple[str, ...] = ("best at the start (#{electrode})", "best at the end (#{electrode})",
                                                   "next best (#{electrode})")
SYNTHETIC_DRIFT_STAR_LABEL: str = "Best electrode of the map"
SYNTHETIC_DRIFT_RING_LABEL: str = "Best electrode at stimulation 0"
SYNTHETIC_DRIFT_TRUTH_LABEL: str = "True expected response"
SYNTHETIC_DRIFT_BAND_LABEL: str = "Central {c:.0f} % interval (delivered stimulations)"
SYNTHETIC_DRIFT_FORECAST_LABEL: str = "{model}: forecast at T + 1"
#: Panel (c) of *Synthetic drift* draws neither the forecast-origin lines nor the hit-based window ground truth (user,
#: 2026-12-09): the exact truth is the reference there. *Spinal drift* keeps both.
SYNTHETIC_DRIFT_SHOW_ORIGINS: bool = False
SYNTHETIC_DRIFT_SHOW_WINDOW_GT: bool = False
DRIFT_PROVISIONAL_MARK: str = "†"
DRIFT_PROVISIONAL_NOTE: str = ("† provisional: the implant's first 96 stimulations await the experimenter's "
                               "confirmation that stimulation was delivered.")
#: Rank matrix: ``(key, channel_scores column, higher is better)``, their column labels, colormap (dark = best, as in
#: the package), the rank below which the cell text turns light, and the two text colours (dark, light).
DRIFT_RANK_METRICS: tuple[tuple[str, str, bool], ...] = (
    ("crps", "crps_sum", False),
    ("log_score", "mean_log_score", True),
    ("pit", "pit_coverage_error", False),
    ("regret", "mean_regret_rel", False),
)
DRIFT_RANK_METRIC_LABELS: tuple[tuple[str, str], ...] = (
    ("crps", "Summed CRPS"),
    ("log_score", "Log score"),
    ("pit", "|PIT cov. - nominal|"),
    ("regret", "Pick regret"),
)
DRIFT_RANK_CMAP: str = "Blues_r"
DRIFT_RANK_TEXT_SWITCH: float = 0.45
DRIFT_RANK_TEXT_COLORS: dict[bool, str] = {False: "#1A1A1A", True: "#FFFFFF"}
DRIFT_RANK_TITLE: str = "Mean rank, {n} channels\n(1 = best of {m})"
#: Rank figure of a forecast run (user, 2026-11-30: the package's ``rank_summary``): every implant pooled, then one
#: panel per implant; panel title, the pooled panel's name, width token and height (in).
DRIFT_RANK_PANEL_TITLE: str = "{name}\n{n} channels"
DRIFT_RANK_POOLED_NAME: str = "All implants"
DRIFT_RANK_FIG_WIDTH: str = "wide"
DRIFT_RANK_FIG_HEIGHT: float = 3.2
#: Height (in) of each row of the rank-matrix figure when its cells are square (2026-12-08: the cells were tall
#: rectangles); the figure is ``DRIFT_RANK_FIG_WIDTH`` wide and the matrices keep ``DRIFT_RANK_CELL_ASPECT``.
DRIFT_RANK_ROW_HEIGHT: float = 3.6
DRIFT_RANK_CELL_ASPECT: str = "equal"
#: A2 drift magnitude (2026-12-08, ``plot_drift_magnitude``): one panel per measure of
#: ``analysis/drift_diagnostics.drift_magnitude_table``, one row per recorded implant and per synthetic scenario x value.
DRIFT_MAGNITUDE_PANELS: tuple[tuple[str, str], ...] = (
    ("rho_first_last", "Map Spearman correlation,\nfirst vs last block"),
    ("best_displacement", "Best electrode, first to last block\n(electrode spacings)"),
    ("best_max_excursion", "Best electrode, largest distance\nfrom its first block (electrode spacings)"),
    ("n_best_changes", "Best-electrode changes\nbetween consecutive blocks"),
)
DRIFT_MAGNITUDE_TITLE: str = ("How much each channel's map changes: blocks of {block} stimulations over the first "
                              "{horizon} (dots: channels; bar: median)")
DRIFT_MAGNITUDE_INVIVO_ROW: str = "{implant} ({span} stim.)"
DRIFT_MAGNITUDE_SYNTHETIC_ROW: dict[str, str] = {"y": "{scenario}: delivered", "mu": "{scenario}: truth"}
#: Marker per measured value: recorded and delivered responses as dots, the synthetic truth as triangles.
DRIFT_MAGNITUDE_MARKERS: dict[str, str] = {"y": "o", "mu": "^"}
DRIFT_MAGNITUDE_LEGEND: dict[str, str] = {"y": "recorded / delivered response (noise included)",
                                          "mu": "synthetic truth, same blocks (no noise)"}
DRIFT_MAGNITUDE_DOT_ALPHA: float = 0.7
DRIFT_MAGNITUDE_DOT_JITTER: float = 0.15
DRIFT_MAGNITUDE_ROW_HEIGHT: float = 0.22
#: Synthetic drift runs (2026-12-08): the no-drift scenario is reported apart from the drift scenarios.
DRIFT_SYNTHETIC_NULL_GROUP: str = "No drift"
DRIFT_SYNTHETIC_DRIFT_GROUP: str = "All drift scenarios"
DRIFT_RANK_COLORBAR_SHRINK: float = 0.85
#: Context-size sensitivity: figure width and panels ``(column, axis key, reference line or None)``. Absolute scores
#: only (user, 2026-11-27): the CRPS panel is the mean CRPS per forecast as a fraction of the channel's response range,
#: on a linear axis; the two log-ratio panels were removed. The x axis is the stimulations kept per window (user,
#: 2026-11-30), not the electrodes queried: a block window repeats electrodes, so n electrodes keep more than n.
DRIFT_SENSITIVITY_WIDTH: str = "wide"
#: Row title of the sensitivity figure (one row per channel group: every implant, then one per animal; 2026-12-09).
DRIFT_SENSITIVITY_ROW_TITLE: str = "{name} ({n} channels)"
DRIFT_SENSITIVITY_PANELS: tuple[tuple[str, str, float | None], ...] = (
    ("crps_per_range", "crps_per_range", None),
    ("mean_regret_rel", "mean_regret_rel", None),
    ("pit_coverage", "pit_coverage", None),
)
#: Panels of the score strip: ``(column, axis key, reference line value or None)``; the PIT panel's reference is the
#: nominal coverage of the run. The CRPS-ratio panel was removed 2026-11-27 (user); CRPS is in the session view.
DRIFT_SCORE_PANELS: tuple[tuple[str, str, float | None], ...] = (
    ("mean_log_score", "mean_log_score", None),
    ("mean_regret_rel", "mean_regret_rel", None),
    ("pit_coverage", "pit_coverage", None),
)
DRIFT_REGRET_UNDEFINED_NOTE: str = "{n} picks without a ground truth counted as worst"
#: Regret a pick without a ground truth adds to a running sum: the worst value (the package counted an unmeasured pick
#: as the lowest response). The tables keep NaN; only the cumulative curves need a number.
DRIFT_REGRET_UNDEFINED_VALUE: float = 1.0
DRIFT_PIT_REFERENCE_LABEL: str = "Uniform (calibrated)"
DRIFT_MEAN_BAR_LABEL: str = "Mean over channels"
DRIFT_SE_BAND_LABEL: str = "Mean +/- 1.96 SE over channels"


# --- Synthetic drift v2 (Hyp E, task-plan Step 18; ``visualization/drift_sessions.py``, 2026-12-25) --------------------
#: Conditions in display order with their labels; the local ones are the only ones whose regret is read (config header).
DRIFT_SESSIONS_CONDITION_LABELS: dict[str, str] = {
    "null": "No drift", "fatigue": "Fatigue", "trend": "Trend", "baseline": "Session baseline",
    "swap": "Peak swap", "migration": "Migration",
}
DRIFT_SESSIONS_LOCAL: tuple[str, ...] = ("swap", "migration")
DRIFT_SESSIONS_CI_LABEL: str = "Mean over patients, 95 % bootstrap interval"
DRIFT_SESSIONS_NULL_LABEL: str = "{model}, no drift (different patients)"
DRIFT_SESSIONS_CAP_LABEL: str = "GP context capped at 2,500 points"
#: Colour of the event span (onset to completion) on time axes, and its alpha.
DRIFT_SESSIONS_EVENT_COLOR: str = NEUTRAL_GREY
DRIFT_SESSIONS_EVENT_ALPHA: float = 0.25
DRIFT_SESSIONS_SPEED_LABELS: dict[str, str] = {"fast": "Fast", "slow": "Slow"}
#: Forecast illustration (user, 2026-12-28): row heights (inches) of the map rows and of the trace rows, and its wording.
DRIFT_SESSIONS_MAP_ROW_HEIGHT: float = 1.95
DRIFT_SESSIONS_TRACE_ROW_HEIGHT: float = 1.75
DRIFT_SESSIONS_TRACE_TITLE_PAD: float = 9.0
DRIFT_SESSIONS_MAP_TITLE: str = "Stimulation {t:,} (session {session} of {n})"
DRIFT_SESSIONS_TRUTH_ROW: str = "Truth"
DRIFT_SESSIONS_FORECAST_LABEL: str = "{model}, forecast at each refit"
DRIFT_SESSIONS_ILLUSTRATION_TITLE: str = ("{condition}, patient {patient}: electrode maps predicted from every earlier "
                                          "stimulation")
#: Last-change illustration (user, 2026-12-31): column titles before / from the onset, and its wording.
DRIFT_SESSIONS_CHANGE_MAP_TITLES: tuple[str, str] = ("{n} stimulations before the change", "{n} after the change began")
DRIFT_SESSIONS_CHANGE_TITLE: str = ("{condition}, patient {patient}: following the last change ({duration} stimulations "
                                    "long; refit every {step})")
DRIFT_SESSIONS_SHARE_TITLE: str = "Share of the change followed, whole map"
DRIFT_SESSIONS_SHARE_LABEL: str = "0 = old, 1 = new map"
#: Trace titles: the best electrodes of the true map averaged over the drawn time, and the random ones.
DRIFT_SESSIONS_TOP_TITLES: tuple[str, ...] = ("Best electrode over time (#{electrode})", "2nd best (#{electrode})",
                                              "3rd best (#{electrode})")
DRIFT_SESSIONS_RANDOM_TITLE: str = "Random electrode (#{electrode})"
DRIFT_SESSIONS_HIT_ALPHA: float = 0.45
#: Session boundaries (dashed lines) and the times of the maps (triangles on the top edge) must not be confused.
DRIFT_SESSIONS_BOUNDARY_COLOR: str = NEUTRAL_GREY
DRIFT_SESSIONS_BOUNDARY_LINESTYLE: str = "--"
DRIFT_SESSIONS_BOUNDARY_WIDTH: float = 0.9
#: Free share of the time axis after the last refit.
DRIFT_SESSIONS_TRACE_MARGIN: float = 0.02
DRIFT_SESSIONS_MAP_TIME_MARKER: dict[str, object] = {
    "marker": "v", "markersize": MARKER_SIZE * 1.8, "color": REFERENCE_FLOOR_COLOR, "markeredgecolor": OUTLINE_COLOR,
    "markeredgewidth": 0.5,
}


def implant_colors(implants: Sequence[str]) -> dict[str, str]:
    """Colour of each implant of a drift figure, sampled along :data:`SEQUENTIAL_CMAP` (an ordered series, not models).

    Args:
        implants: Implants in display order.

    Returns:
        ``{implant: '#RRGGBB'}``.
    """
    lo, hi = SUBJECT_COLOR_RANGE
    n = len(implants)
    return {imp: mpl.colors.to_hex(mpl.colormaps[SEQUENTIAL_CMAP](lo + (0.0 if n == 1 else i / (n - 1)) * (hi - lo)))
            for i, imp in enumerate(implants)}

DATASET_LABELS: dict[str, str] = {
    "nhp": "NHP cortex",
    "rat": "Rat cortex",
    "spinal": "Spinal cord",
    "5d_rat": "Rat 5D motor cortex",
    "synthetic_neurostim": "Synthetic neurostim",
    "synthetic_nhp": "Synthetic (NHP-fitted)",
    "synthetic_5d_rat": "Synthetic (5D-rat-fitted)",
    "synthetic_spinal": "Synthetic (spinal-fitted)",
}

GT_MODE_LABELS: dict[str, str] = {
    "full_mean": "Full-mean GT",
    "split_half": "Split-half GT",
}

#: Guardrail G3: how each adapted model differs from the others, stated wherever it appears in a table or caption.
ADAPTATION_NOTES: dict[str, str] = {
    "tabfm": r"$\sigma$ constructed (ensemble spread $\oplus$ out-of-fold residual RMSE); TabFM is a point regressor",
    "causilo": r"$\sigma$ from integrating its quantile function",
    "pfns4bo": "its own native EI policy, not the acquisition of the other rows",
}
#: Wording of a model whose recorded ``model_version`` differs from the registry's current one. Guardrail G2: its
#: numbers are never shown, so the cell or curve says this instead.
PENDING_RECOMPUTE_LABEL: str = "pending recompute"
#: Column headers of the workshop benchmark table, and the summary each one reports (user, 2026-11-05).
TABLE_METRIC_LABELS: dict[str, str] = {"r2": "$R^2$", "exploration_score": "Exploration"}
#: Caption wording of each over-channel summary of the workshop benchmark table (``benchmark.summaries``).
TABLE_SUMMARY_TEXT: dict[str, str] = {"mean_se": "mean $\\pm$ SE over channels",
                                      "mean_ci95": "mean $\\pm$ 95% CI over channels",
                                      "median_iqr": "median [IQR] over channels"}
#: Header of the benchmark table's parameter column.
TABLE_PARAMS_HEADER: str = "Params"
#: Caption wording of each acquisition, stated when a table's models do not all share one (user, 2026-11-18:
#: TS-marginal for the tabular foundation models, TS-joint for the GPs) or when the one they share is not the headline
#: ``TABLE_HEADLINE_ACQUISITION`` (the paper text states that one). A model's native policy is an adaptation note.
TABLE_ACQUISITION_TEXT: dict[str, str] = {
    "ts_marginal": "Thompson sampling with independent per-site draws from the predictive marginals (ts_marginal)",
    "ts_joint": "Thompson sampling with one draw from the joint GP posterior over the candidate sites (ts_joint)",
    "ei": "expected improvement (ei)",
}
#: The headline acquisition (CLAUDE.md, settled 2026-10-08): a table run entirely on it carries no acquisition note.
TABLE_HEADLINE_ACQUISITION: str = "ts_marginal"
#: Caption wording of the two kinds of parameter count (``scripts/count_model_params.py``).
TABLE_PARAMS_TEXT: dict[str, str] = {
    "pretrained": "PFNs: tensors of the released checkpoint, frozen at inference",
    "hyperparameters": "GPs: kernel hyperparameters per task ($D$ ARD lengthscales, outputscale, noise, constant mean; "
                       "fitted by GP-MLL, set by GP-fixed)",
}
#: Colour of the DRAFT stamp on a panel drawn from stand-in data (smoke run, pre-amendment run): the dark neutral
#: of the calibration target, never a model or reference colour.
DRAFT_STAMP_COLOR: str = CALIBRATION_TARGET_COLOR


def axis_label(key: str) -> str:
    """Return the canonical axis string for a metric/column name.

    Falls back to a de-underscored version of ``key`` so a missing entry is
    visible in the figure rather than silently wrong.

    Args:
        key: Metric or column name (e.g. ``'final_regret'``).

    Returns:
        Axis label string (may contain mathtext).
    """
    if key in AXIS_LABELS:
        return AXIS_LABELS[key]
    if key in KNOB_LABELS:
        return KNOB_LABELS[key]
    return key.replace("_", " ").capitalize()


#: What a good value of each metric is, for :func:`metric_label`: an arrow (minimise / maximise) or, for a metric without a
#: direction, its target. The one place where the direction of a metric is written.
_MINIMISE: str = "\u2193"
_MAXIMISE: str = "\u2191"
METRIC_GOALS: dict[str, str] = {
    "exp_crps_rel": _MINIMISE,
    "exp_crps_vs_h0": _MINIMISE,
    "crps_sum": _MINIMISE,
    "mean_log_score": _MAXIMISE,
    "pit_coverage_error": _MINIMISE,
    "mean_regret_rel": _MINIMISE,
    "regret_true": _MINIMISE,
    "map_rmse_rel": _MINIMISE,
    "mean_rank": _MINIMISE,
    "forecast_seconds": _MINIMISE,
    "tracking_delay": _MINIMISE,
    "coverage80": "(target {nominal:.2f})",
    "change_followed": "(target 1)",
    "pit_histogram": "(flat = calibrated)",
}


def metric_label(key: str, name: str | None = None, **values: float) -> str:
    """Name of a metric with its goal: ``Log score \u2191``, ``Delay \u2193 (stimulations)``, ``Coverage (target 0.80)``.

    The goal follows the name and precedes a closing unit in parentheses. :func:`axis_label` itself never carries one.

    Args:
        key: Metric of :data:`METRIC_GOALS`.
        name: Text naming the metric; default ``axis_label(key)``.
        **values: Values the goal needs (``nominal`` for the coverage target; unused ones are ignored).

    Returns:
        The label.

    Raises:
        KeyError: If the metric has no goal in the table, or a value its goal needs is missing.
    """
    text = axis_label(key) if name is None else name
    head, unit = re.fullmatch(r"(.*?)(\s*\([^()]*\))?", text, flags=re.DOTALL).groups()
    return f"{head} {METRIC_GOALS[key].format(**values)}{unit or ''}"


def set_integer_xaxis(ax: plt.Axes) -> None:
    """Force integer-only major ticks on the x-axis (discrete layer / block index).

    Args:
        ax: Axes whose x-axis indexes discrete blocks.
    """
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))


# ---------------------------------------------------------------------------
# rcParams + helpers
# ---------------------------------------------------------------------------
def apply_style() -> None:
    """Install the canonical rcParams.

    Call once at the top of any plotting entry point (``figure`` does it for you).
    """
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": list(FONT_FAMILY),
            "font.size": FONT_SIZES["base"],
            "axes.labelsize": FONT_SIZES["axis_label"],
            "axes.titlesize": FONT_SIZES["title"],
            "xtick.labelsize": FONT_SIZES["tick"],
            "ytick.labelsize": FONT_SIZES["tick"],
            "legend.fontsize": FONT_SIZES["legend"],
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "lines.linewidth": LINE_WIDTH,
            "lines.markersize": MARKER_SIZE,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "figure.dpi": 150,
            "savefig.dpi": SAVE_DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "savefig.transparent": False,
            # TrueType (Type 42) fonts - required by IOP for vector submissions.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "text.usetex": False,
        }
    )


@contextmanager
def scaled_fonts(scale: float, overrides: dict[str, float] | None = None) -> Iterator[None]:
    """Scale every :data:`FONT_SIZES` entry (and the rcParams built from them) inside the block, then restore both.

    For a figure whose text must print larger than the house 9 pt at its final size (the workshop's lead figures,
    user 2026-11-11). Code that reads :data:`FONT_SIZES` at draw time, or calls :func:`apply_style` (as
    :func:`figure` does), sees the scaled sizes.

    Args:
        scale: Multiplier on every font size (1.0 = unchanged).
        overrides: Absolute sizes (pt) for single :data:`FONT_SIZES` keys, applied after scaling (e.g. ``{"tick": 9}``
            to meet the AAAI-27 9 pt minimum without growing the axis labels; 2026-11-17).

    Raises:
        ValueError: If ``scale`` is not positive, or ``overrides`` names an unknown key or a non-positive size.
    """
    if not scale > 0:
        raise ValueError(f"scaled_fonts: scale must be positive, got {scale}")
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(FONT_SIZES))
    if unknown:
        raise ValueError(f"scaled_fonts: unknown FONT_SIZES key(s) {unknown}; expected {sorted(FONT_SIZES)}")
    if any(not float(v) > 0 for v in overrides.values()):
        raise ValueError(f"scaled_fonts: every override must be a positive size, got {overrides}")
    saved = dict(FONT_SIZES)
    try:
        with mpl.rc_context():
            FONT_SIZES.update({k: v * scale for k, v in saved.items()})
            FONT_SIZES.update({k: float(v) for k, v in overrides.items()})
            apply_style()
            yield
    finally:
        FONT_SIZES.update(saved)


def figure(
    width: str | float = DEFAULT_WIDTH,
    *,
    nrows: int = 1,
    ncols: int = 1,
    panel_aspect: float | None = None,
    **subplots_kwargs: object,
):
    """Create a correctly sized figure for the JNE column grid.

    Every panel is ``panel_aspect`` (default :data:`PANEL_ASPECT`) times taller than it is wide, whatever ``nrows`` and ``ncols``:
    the width is fixed by the journal column, so the height follows the panel width
    (``width / ncols * PANEL_ASPECT`` per row) plus :data:`DECORATION_HEIGHT` for titles and legends.

    Args:
        width: Width token (``'single'``/``'onehalf'``/``'double'``) or inches.
        nrows: Subplot rows.
        ncols: Subplot columns.
        panel_aspect: Panel height / width. Square image grids (heatmaps) pass 1.0, otherwise the default
            tall panel leaves a wide empty band between rows.
        **subplots_kwargs: Forwarded to :func:`matplotlib.pyplot.subplots`.

    Returns:
        ``(fig, axes)`` as returned by ``plt.subplots``.
    """
    apply_style()
    w = FIG_WIDTHS[width] if isinstance(width, str) else float(width)
    aspect = PANEL_ASPECT if panel_aspect is None else float(panel_aspect)
    height = w / max(ncols, 1) * aspect * nrows + DECORATION_HEIGHT
    return plt.subplots(nrows, ncols, figsize=(w, height), **subplots_kwargs)


def panel_letters(
    axes: Sequence,
    *,
    start: int = 0,
    x: float = -0.18,
    y: float = 1.04,
    template: str = "({})",
    uppercase: bool = False,
) -> None:
    """Annotate axes with bold panel letters ``(a)``, ``(b)``, ... in reading order.

    Args:
        axes: Axes in reading order.
        start: Index offset into the alphabet (0 -> ``(a)``).
        x: X position in axes coordinates.
        y: Y position in axes coordinates.
        template: Format string the letter is placed into (``"({})"`` -> ``(a)``, ``"{}"`` -> ``a``).
        uppercase: Capital letters (``A``, ``B``, ...) instead of lower case.
    """
    first = "A" if uppercase else "a"
    for i, ax in enumerate(list(axes)):
        ax.text(
            x,
            y,
            template.format(chr(ord(first) + start + i)),
            transform=ax.transAxes,
            fontsize=FONT_SIZES["panel_letter"],
            fontweight="bold",
            va="bottom",
            ha="left",
        )


def save_figure(
    fig,
    out_dir: str,
    name: str,
    *,
    formats: Sequence[str] = ("svg",),
    close: bool = True,
) -> list[str]:
    """Save ``fig`` as ``out_dir/name.<ext>`` for each requested format.

    SVG is the project default (user decision 2026-09-18); PDF/PNG are opt-in
    (PNG is written at :data:`SAVE_DPI`).

    Args:
        fig: Figure to save.
        out_dir: Destination directory (created if absent).
        name: Basename without extension.
        formats: Extensions to write, e.g. ``("svg", "pdf")``.
        close: Close the figure afterwards.

    Returns:
        The list of written paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []
    for ext in formats:
        path = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(path, format=ext, dpi=SAVE_DPI if ext == "png" else None)
        written.append(path)
    if close:
        plt.close(fig)
    return written
