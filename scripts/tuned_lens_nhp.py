"""Exploratory tuned lens (roadmap M2, lens rule (d), user 2026-10-24): can intermediate-block predictions be reported?

Fits one affine translator per block to TabPFN-2.5's label token (``analysis/tuned_lens.py``, Belrose et al. 2023) and
evaluates it **leave-one-subject-out**: the translator of fold s is trained on the contexts of the other three NHP
subjects and read on subject s, so every channel's fidelity is out of sample. Beside it, under the same metrics:

``zero``       the zero-parameter lens (the checkpoint's head on the raw block state, ``lens.csv``);
``fitted``     the full-rank translator;
``shuffled``   the same translator trained on targets permuted across sites within each context (a Hewitt & Liang 2019
               control: it can learn the context's average predictive, not which site is which);
``rank<r>``    a rank-limited translator per ``--ranks`` (capacity control).

Contexts are BETA β2's, rebuilt exactly as the ``representation`` runner builds them (``context_for`` on the channel
after ``knob.apply`` at the level, ``FrozenTabPFN`` with seed ``inference_seed + draw``), so the zero-lens rows can be
checked against ``lens.csv`` (written to ``zero_lens_crosscheck.csv``). Nothing reads or writes ``output/cells/``.

Outputs under ``--out``: ``fidelity_rows.csv`` (per variant, fold, split, channel, t, draw, block),
``summary_by_fold.csv`` (median over the held-out fold's contexts), ``summary.csv`` (median over the 22 held-out
channels with a within-subject channel bootstrap), ``paired.csv`` (fitted minus zero / control, per channel, bootstrapped),
``verdict.csv`` (the pre-declared faithfulness rule per block and t), ``training.csv`` and ``tuned_lens_fidelity.svg``.

    python scripts/tuned_lens_nhp.py --config configs/experiment/mechanism_representation_nhp.yaml
    python scripts/tuned_lens_nhp.py --config configs/experiment/mechanism_representation_nhp.yaml --figures-only
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from pfns4neurostim.analysis import tuned_lens as TL
from pfns4neurostim.analysis.bayes_update import belief_levels
from pfns4neurostim.analysis.context import context_for
from pfns4neurostim.analysis.embeddings import capture_states_and_predictive
from pfns4neurostim.analysis.representation import channel_summary
from pfns4neurostim.data.stress import build_knob
from pfns4neurostim.experiments.mechanism import _channels, _validate_representation, load_mechanism_config
from pfns4neurostim.models.pfn.tabpfn import FrozenTabPFN
from pfns4neurostim.seeding import rng_for, seed_for, set_seed
from pfns4neurostim.visualization import style

#: Fidelity columns written per (context, block) by :func:`analysis.tuned_lens.fidelity`.
METRICS: tuple[str, ...] = ("lens_kl", "lens_r_final", "lens_site_sd_ratio", "lens_w2_over_sd", "lens_pred_sd_ratio")
#: Variant labels in figure order (the tuned lens first, so it takes the TabPFN anchor colour).
VARIANT_LABELS: dict[str, str] = {"fitted": "fitted lens", "shuffled": "shuffled-site control",
                                  "zero": "zero-parameter lens"}
#: The two non-fitted comparators, drawn in the neutral grey and told apart by linestyle.
CONTROL_LINESTYLES: dict[str, str] = {"zero": "--", "shuffled": ":"}


@dataclass
class Ctx:
    """One context's captured pass.

    Attributes:
        subject: NHP subject.
        emg: Channel index.
        t: Context size.
        draw: Context draw.
        labels: Label tokens per block, float32 ``[L, M, d]`` (CPU).
        final_lp: Final raw-space log-probabilities, ``[M, bars]`` (CPU).
        final_mean: Final predictive mean map at capture time, ``[M]`` (checks the engine snapshot).
        engine: Shallow snapshot of the fitted engine (decode, moments, quantiles of this context).
    """

    subject: int
    emg: int
    t: int
    draw: int
    labels: torch.Tensor
    final_lp: torch.Tensor
    final_mean: np.ndarray
    engine: Any


def _collect(cfg: Any, p: dict[str, Any], level: float, draws: list[int], device: str) -> tuple[list[Ctx], Any, list[int]]:
    """Capture every (channel, t, draw) context at ``level`` exactly as the representation runner does.

    Args:
        cfg: Resolved mechanism config.
        p: Resolved ``representation`` block.
        level: Stress level.
        draws: Context draws.
        device: Torch device of the engines.

    Returns:
        ``(contexts, head, layers)`` with the checkpoint's prediction head and the captured block indices.
    """
    knob = build_knob(p["stress"]["knob"], p["stress"]["levels"])
    tp = p["tabpfn"]
    engines = {d: FrozenTabPFN(device=device, random_state=int(tp["inference_seed"]) + d, precision=str(tp["precision"]),
                               max_batch_tokens=int(tp["max_batch_tokens"]),
                               softmax_temperature=float(tp["softmax_temperature"])) for d in draws}
    out: list[Ctx] = []
    layers: list[int] = []
    t0 = time.time()
    for ch in _channels(cfg):
        st = knob.apply(ch, level, rng_for(ch.label, "representation", level, base_seed=cfg.seed))
        for t in [t for t in cfg.context_sizes if t < st.n_sites]:
            for d in draws:
                eng = engines[d]
                ctx = context_for(st, int(t), int(d), base_seed=cfg.seed, level=float(level))
                eng.fit(ctx.X, ctx.y)
                TL.check_native_decoding(eng)
                states, lp = capture_states_and_predictive(eng, st.X_pool, layers=p["layers"])   # lp [1, M, bars]
                layers = list(states.layers)
                mean, _ = eng.moments(lp)                                                        # [1, M]
                labels = torch.as_tensor(np.stack(states.label_token), dtype=torch.float32)       # [L, M, d]
                out.append(Ctx(ch.subject, ch.emg, int(t), int(d), labels, lp[0].cpu(), mean[0], copy.copy(eng)))
        print(f"[tuned-lens] captured {ch.label} ({time.time() - t0:.0f}s)", flush=True)
    head = engines[draws[0]]._model.decoder_dict["standard"]  # noqa: SLF001 - pinned internal (tabpfn 6.3.2)
    return out, head, layers


def _rows(ctxs: list[Ctx], translators: list[Any], levels: np.ndarray, base: dict[str, Any], split: str,
          layers: list[int], head: Any, temperature: float) -> list[dict[str, Any]]:
    """Fidelity rows of one variant on a set of contexts."""
    rows = []
    for c in ctxs:
        eng = c.engine
        final_lp = c.final_lp.to(eng.device)                                                     # [M, bars]
        lens_lp = TL.lens_log_probs_translated(eng, list(c.labels.numpy()), translators)         # [L, M, bars]
        kl = TL.native_kl(head, c.labels.to(eng.device), translators, temperature)              # [L, M]
        fid = TL.fidelity(eng, final_lp, lens_lp, levels, kl)
        mean, _ = eng.moments(final_lp)
        if not np.allclose(mean, c.final_mean, rtol=0.0, atol=1e-6 * max(1.0, float(np.abs(c.final_mean).max()))):
            raise RuntimeError(f"tuned-lens: engine snapshot of s{c.subject}-e{c.emg} t={c.t} d={c.draw} no longer "
                               "reproduces its own final mean (shallow copy shared mutated state).")
        for layer, f in zip(layers, fid):
            rows.append({**base, "split": split, "subject": c.subject, "emg": c.emg, "context_t": c.t, "draw": c.draw,
                         "layer": int(layer), **f})
    return rows


def _fit_fold(ctxs: list[Ctx], head: Any, layers: list[int], variant: str, rank: int | None, args: argparse.Namespace,
              temperature: float, held_out: int, base_seed: int, device: str) -> tuple[list[Any], list[dict[str, Any]]]:
    """Fit one translator per block on the training contexts of a fold (the last block stays the identity)."""
    labels = torch.cat([c.labels for c in ctxs], dim=1).to(device)                               # [L, N, d]
    groups = np.concatenate([np.full(c.labels.shape[1], i) for i, c in enumerate(ctxs)])         # [N]
    with torch.no_grad():
        target = TL.head_log_probs(head, labels[-1], temperature)                                # [N, bars]
    if variant == "shuffled":
        perm = TL.shuffle_within_groups(groups, rng_for("tuned_lens_shuffle", held_out, base_seed=base_seed))
        target = target[torch.as_tensor(perm, device=device)]                                    # [N, bars]
    translators: list[Any] = []
    log = []
    for i, layer in enumerate(layers):
        if i == len(layers) - 1:
            translators.append(None)
            continue
        cfg = TL.TranslatorConfig(lr=args.lr, weight_decay=args.weight_decay, n_steps=args.n_steps,
                                  batch_size=args.batch_size, rank=rank, init_scale=args.init_scale,
                                  seed=seed_for("tuned_lens", variant, held_out, layer, base_seed=base_seed))
        tr, losses = TL.fit_translator(head, labels[i], target, cfg, temperature)
        translators.append(tr)
        tail = max(1, args.n_steps // 20)
        log.append({"variant": variant, "held_out": held_out, "layer": int(layer), "n_rows": int(labels.shape[1]),
                    "loss_first": losses[0], "loss_last": float(np.mean(losses[-tail:])),
                    "w_fro": float(tr.weight().norm()), "b_norm": float(tr.b.norm())})
    return translators, log


def _verdict(summary: pd.DataFrame, paired: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Apply the pre-declared faithfulness rule per (variant, t, block) and the "beats" comparisons of the fitted lens."""
    med = summary.pivot_table(index=["variant", "context_t", "layer"], columns="value", values="median").reset_index()
    med["faithful"] = ((med["lens_r_final"] >= args.r_min)
                       & med["lens_site_sd_ratio"].between(args.sd_ratio_band[0], args.sd_ratio_band[1])
                       & (med["lens_w2_over_sd"] <= args.w2_over_sd_max))
    med["excluded_block"] = med["layer"].isin(args.excluded_blocks)
    beats = paired[paired["value"] == "lens_kl"].assign(beats=lambda d: d["ci_high"] < 0.0)
    beats = beats.pivot_table(index=["context_t", "layer"], columns="comparison", values="beats").add_prefix("beats_")
    return med.merge(beats.reset_index(), on=["context_t", "layer"], how="left")


def _figure(summary: pd.DataFrame, out: str, excluded: list[int]) -> list[str]:
    """Rows = fidelity metric, columns = context size; one line (with channel-bootstrap band) per variant."""
    ts = sorted(summary["context_t"].unique())
    metrics = ["lens_kl", "lens_r_final", "lens_site_sd_ratio", "lens_w2_over_sd"]
    refs = {"lens_r_final": 1.0, "lens_site_sd_ratio": 1.0}
    variants = [v for v in sorted(summary["variant"].unique(), key=lambda v: _label(v))]
    fitted_labels = [_label(v) for v in variants if v not in CONTROL_LINESTYLES]
    fig, axes = style.figure("wide", nrows=len(metrics), ncols=len(ts), squeeze=False, sharex=True, sharey="row",
                             panel_aspect=0.6, layout=style.LAYOUT_ENGINE)
    for r, metric in enumerate(metrics):
        for c, t in enumerate(ts):
            ax = axes[r][c]
            if excluded:
                ax.axvspan(min(excluded) - 0.5, max(excluded) + 0.5, color=style.NEUTRAL_GREY, alpha=style.FAINT_ALPHA,
                           lw=0)
            if metric in refs:
                ax.axhline(refs[metric], color=style.NEUTRAL_GREY, lw=style.LINE_WIDTH / 2, ls=":")
            for v in variants:
                s = summary[(summary["variant"] == v) & (summary["context_t"] == t) & (summary["value"] == metric)]
                s = s.sort_values("layer")
                if v in CONTROL_LINESTYLES:
                    color, ls, marker = style.NEUTRAL_GREY, CONTROL_LINESTYLES[v], style.model_style("tabpfn_v2_5").marker
                    label = f"{style.model_label('tabpfn_v2_5')} ({_label(v)})"
                else:
                    st = style.series_style("tabpfn_v2_5", _label(v), fitted_labels)
                    color, ls, marker, label = st.color, st.linestyle, st.marker, st.label
                ax.fill_between(s["layer"], s["ci_low"], s["ci_high"], color=color, alpha=style.BAND_ALPHA, lw=0)
                ax.plot(s["layer"], s["median"], color=color, ls=ls, lw=style.LINE_WIDTH, marker=marker,
                        markersize=style.MARKER_SIZE, label=label,
                        markerfacecolor="none" if v in CONTROL_LINESTYLES else color)
            if metric == "lens_kl":
                ax.set_yscale("log")
            if r == 0:
                ax.set_title(f"t = {int(t)}", fontsize=style.FONT_SIZES["legend"])
            if r == len(metrics) - 1:
                ax.set_xlabel(style.axis_label("layer"))
                style.set_integer_xaxis(ax)
        axes[r][0].set_ylabel(style.axis_label(metric))
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=len(names), fontsize=style.FONT_SIZES["legend"],
               frameon=False)
    style.panel_letters([ax for row in axes for ax in row])
    return style.save_figure(fig, out, "tuned_lens_fidelity")


def _label(variant: str) -> str:
    """Display name of a variant (``rank<r>`` -> ``rank-<r> lens``)."""
    return VARIANT_LABELS.get(variant, variant.replace("rank", "rank-") + " lens")


def _summaries(rows: pd.DataFrame, args: argparse.Namespace, out: str) -> pd.DataFrame:
    """Write the fold, channel-bootstrap, paired and verdict tables; return the channel summary."""
    test = rows[rows["split"] == "test"]
    by_fold = rows.groupby(["variant", "split", "held_out", "context_t", "layer"])[list(METRICS)].median().reset_index()
    by_fold.to_csv(os.path.join(out, "summary_by_fold.csv"), index=False)
    summary = pd.concat([channel_summary(g, list(METRICS), ["context_t", "layer"], n_boot=args.n_boot, ci=args.ci,
                                         seed=args.boot_seed).assign(variant=v)
                         for v, g in test.groupby("variant")], ignore_index=True)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    keys = ["subject", "emg", "context_t", "draw", "layer"]
    wide = test.pivot_table(index=keys, columns="variant", values="lens_kl").reset_index()
    paired = []
    for other in [v for v in ("zero", "shuffled") if v in wide.columns]:
        diff = wide[keys].assign(lens_kl=wide["fitted"] - wide[other])
        paired.append(channel_summary(diff, ["lens_kl"], ["context_t", "layer"], n_boot=args.n_boot, ci=args.ci,
                                      seed=args.boot_seed).assign(comparison=f"fitted_minus_{other}"))
    paired_df = pd.concat(paired, ignore_index=True)
    paired_df.to_csv(os.path.join(out, "paired.csv"), index=False)
    verdict = _verdict(summary, paired_df, args)
    verdict.to_csv(os.path.join(out, "verdict.csv"), index=False)
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="The BETA representation config (contexts and engine settings).")
    ap.add_argument("--set", nargs="*", default=[], help="Dotted overrides of the config (never invents keys).")
    ap.add_argument("--device", default="cuda", help="Torch device of the TabPFN engines and the translators.")
    ap.add_argument("--level", type=float, default=1.0, help="Stress level of the contexts.")
    ap.add_argument("--draws", type=int, nargs="+", default=[0, 1], help="Context draws.")
    ap.add_argument("--lr", type=float, default=1.0e-3, help="AdamW learning rate.")
    ap.add_argument("--weight-decay", type=float, default=1.0e-2, help="Decoupled weight decay (towards identity).")
    ap.add_argument("--n-steps", type=int, default=4000, help="Optimiser steps per (fold, block, variant).")
    ap.add_argument("--batch-size", type=int, default=512, help="Context x site rows per step.")
    ap.add_argument("--init-scale", type=float, default=0.01, help="Init std of V in the rank-limited translator.")
    ap.add_argument("--ranks", type=int, nargs="*", default=[8], help="Rank-limited variants (capacity control).")
    ap.add_argument("--n-quantiles", type=int, default=None, help="Belief-embedding levels (default: the config's).")
    ap.add_argument("--excluded-blocks", type=int, nargs="*", default=[0, 1], help="Blocks excluded by the user.")
    ap.add_argument("--r-min", type=float, default=0.9, help="Faithful: median mean-map r at least this.")
    ap.add_argument("--sd-ratio-band", type=float, nargs=2, default=[0.8, 1.25],
                    help="Faithful: median site-SD ratio inside this band.")
    ap.add_argument("--w2-over-sd-max", type=float, default=0.5, help="Faithful: median W2 / final SD at most this.")
    ap.add_argument("--zero-lens-csv", default="output/archive/cleanup_2026-11-22/mechanism/representation/nhp/pre-amendment/lens.csv",
                    help="The runner's lens rows, for the zero-lens cross-check.")
    ap.add_argument("--n-boot", type=int, default=2000, help="Channel-bootstrap replicates.")
    ap.add_argument("--ci", type=float, default=0.95, help="Central mass of the channel interval.")
    ap.add_argument("--boot-seed", type=int, default=0, help="Seed of the channel bootstrap.")
    ap.add_argument("--out", default="output/mechanism/tuned_lens/nhp/baseline", help="Output directory.")
    ap.add_argument("--figures-only", action="store_true", help="Rebuild the tables and figure from fidelity_rows.csv.")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    if args.figures_only:
        rows = pd.read_csv(os.path.join(args.out, "fidelity_rows.csv"))
        for path in _figure(_summaries(rows, args, args.out), args.out, args.excluded_blocks):
            print(f"[tuned-lens] wrote {path}", flush=True)
        return 0

    cfg = load_mechanism_config(args.config, args.set)
    p = _validate_representation(cfg.params, cfg.context_sizes)
    set_seed(cfg.seed)
    levels = belief_levels(int(args.n_quantiles if args.n_quantiles is not None else p["n_quantiles"]))
    temperature = float(p["tabpfn"]["softmax_temperature"])
    ctxs, head, layers = _collect(cfg, p, float(args.level), list(args.draws), args.device)
    subjects = sorted({c.subject for c in ctxs})
    variants: list[tuple[str, int | None]] = [("fitted", None), ("shuffled", None)] + [(f"rank{r}", r) for r in args.ranks]

    rows: list[dict[str, Any]] = []
    log: list[dict[str, Any]] = []
    t0 = time.time()
    rows += _rows(ctxs, [None] * len(layers), levels, {"variant": "zero", "held_out": -1}, "test", layers, head,
                  temperature)
    for held_out in subjects:
        train = [c for c in ctxs if c.subject != held_out]
        test = [c for c in ctxs if c.subject == held_out]
        for variant, rank in variants:
            trs, lg = _fit_fold(train, head, layers, variant, rank, args, temperature, held_out, cfg.seed, args.device)
            log += lg
            base = {"variant": variant, "held_out": held_out}
            rows += _rows(test, trs, levels, base, "test", layers, head, temperature)
            rows += _rows(train, trs, levels, base, "train", layers, head, temperature)
            print(f"[tuned-lens] fold s{held_out} {variant} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "fidelity_rows.csv"), index=False)
    pd.DataFrame(log).to_csv(os.path.join(args.out, "training.csv"), index=False)

    if os.path.exists(args.zero_lens_csv):
        ref = pd.read_csv(args.zero_lens_csv)
        ref = ref[np.isclose(ref["level"], args.level)].drop_duplicates(["subject", "emg", "context_t", "draw", "layer"])
        z = df[df["variant"] == "zero"].merge(ref, on=["subject", "emg", "context_t", "draw", "layer"],
                                              suffixes=("", "_runner"))
        check = pd.DataFrame([{"n_matched": len(z), "n_zero_rows": int((df["variant"] == "zero").sum()),
                               **{f"max_abs_diff_{m}": float((z[m] - z[f"{m}_runner"]).abs().max())
                                  for m in ("lens_site_sd_ratio", "lens_r_final")}}])
        check.to_csv(os.path.join(args.out, "zero_lens_crosscheck.csv"), index=False)
        print(f"[tuned-lens] zero-lens cross-check vs runner:\n{check.to_string(index=False)}", flush=True)
    for path in _figure(_summaries(df, args, args.out), args.out, args.excluded_blocks):
        print(f"[tuned-lens] wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
