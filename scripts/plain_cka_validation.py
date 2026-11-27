"""Validate plain (biased-HSIC) CKA against the debiased CKA of the representation analysis (research_design 2026-11-25).

The C3 supplement switches its statistic from the debiased CKA (unbiased HSIC; Song et al. 2012) to the plain linear CKA
(Kornblith et al. 2019), both deconfounded on the electrode geometry. The representation cells store only their rows,
not the block states, so this script recomputes a subset of cells exactly as ``experiments.mechanism`` does (same
contexts, seeds, beliefs and surrogate fields) and scores every (block, target) pair with five statistics:

- ``debiased`` / ``debiased_deconf``: the current statistics (must reproduce the stored cell rows);
- ``plain``: <HKH, HLH>_F / (||HKH|| ||HLH||);
- ``plain_deconf_offdiag``: the cosine of the two off-diagonal residuals of :class:`analysis.cka.Deconfounder`
  (the existing residual, diagonal excluded);
- ``plain_deconf_full``: the same regression on every entry of HKH, diagonal included (the literal plain analogue).

Each statistic gets its own smooth-field floor (max over lengthscales of the upper quantile over replicates).

Usage (one line):
    python scripts/plain_cka_validation.py --config configs/experiment/mechanism_representation_nhp.yaml --context-ts 30 50 80 --draws 0 1
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pfns4neurostim.analysis import bayes_update as B
from pfns4neurostim.analysis import cka as C
from pfns4neurostim.analysis import representation as R
from pfns4neurostim.analysis.context import context_for, grid_id
from pfns4neurostim.data.stress import build_knob
from pfns4neurostim.experiments.mechanism import (
    _channels,
    _representation_beliefs,
    _validate_representation,
    load_mechanism_config,
)
from pfns4neurostim.models.pfn.tabpfn import FrozenTabPFN
from pfns4neurostim.seeding import rng_for, set_seed

STATISTICS: tuple[str, ...] = ("debiased", "debiased_deconf", "plain", "plain_deconf_offdiag", "plain_deconf_full")


def plain_cka(K: np.ndarray, L: np.ndarray) -> float | None:
    """Plain linear CKA of two Grams: the Frobenius cosine of the double-centred Grams.

    Args:
        K: Gram matrix, shape [N, N].
        L: Gram matrix, shape [N, N].

    Returns:
        The CKA, or ``None`` when either centred Gram is zero (a constant representation, e.g. block 0).
    """
    Kc, Lc = C.double_center(K), C.double_center(L)                        # [N, N] each
    nk, nl = float(np.linalg.norm(Kc)), float(np.linalg.norm(Lc))
    if nk <= 0.0 or nl <= 0.0:
        return None
    value = float(np.sum(Kc * Lc) / (nk * nl))
    if not np.isfinite(value):
        raise RuntimeError(f"plain_cka: non-finite value from norms ({nk:.3g}, {nl:.3g}).")
    return value


class FullDeconfounder:
    """Least-squares removal of confound Grams from *every* entry of a double-centred Gram, diagonal included.

    Args:
        confounds: Confound Grams, each [N, N].
    """

    def __init__(self, confounds: Sequence[np.ndarray]) -> None:
        mats = [C.double_center(np.asarray(c, dtype=np.float64)).ravel() for c in confounds]   # each [N*N]
        n2 = mats[0].size
        design = np.column_stack([np.ones(n2)] + mats)                                         # [N*N, 1+c]
        self._Q, _ = np.linalg.qr(design)                                                       # [N*N, r]
        self._n = int(round(np.sqrt(n2)))

    def residual(self, K: np.ndarray) -> np.ndarray:
        """Residual of ``vec(HKH)`` after the projection, reshaped to [N, N]."""
        v = C.double_center(np.asarray(K, dtype=np.float64)).ravel()                           # [N*N]
        r = v - self._Q @ (self._Q.T @ v)
        return r.reshape(self._n, self._n)


def _cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    """Frobenius cosine of two matrices; ``None`` for a zero side."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return None
    return float(np.sum(a * b) / (na * nb))


def pair_statistics(
    K: np.ndarray,
    L: np.ndarray,
    dec: C.Deconfounder,
    full: FullDeconfounder,
    min_residual_frac: float,
) -> dict[str, float | None]:
    """The five statistics of one (representation, target) pair.

    Args:
        K: Representation Gram, shape [N, N].
        L: Target Gram, shape [N, N].
        dec: The project's off-diagonal deconfounder.
        full: The diagonal-inclusive deconfounder.
        min_residual_frac: Below this surviving energy share a deconfounded side counts as entirely confound (value 0).

    Returns:
        ``{statistic: value or None}``.
    """
    out: dict[str, float | None] = {s: None for s in STATISTICS}
    if C.hsic_unbiased(K, K) > 0 and C.hsic_unbiased(L, L) > 0:
        out["debiased"] = C.cka_or_none(K, L)
        out["debiased_deconf"] = C.cka_deconfounded(K, L, dec, min_residual_frac=min_residual_frac)["value"]
    out["plain"] = plain_cka(K, L)
    if out["plain"] is not None:
        rk, rl = dec.residual_fraction(K), dec.residual_fraction(L)
        if rk < min_residual_frac or rl < min_residual_frac:
            out["plain_deconf_offdiag"] = 0.0
            out["plain_deconf_full"] = 0.0
        else:
            out["plain_deconf_offdiag"] = _cosine(dec.residual(K), dec.residual(L))
            out["plain_deconf_full"] = _cosine(full.residual(K), full.residual(L))
    return out


def run_cell(
    st: Any,
    level: float,
    t: int,
    draw: int,
    p: dict[str, Any],
    seed: int,
    tabpfn: Any,
    targets: Sequence[str],
    surrogate_grams: Callable[[float], list[np.ndarray]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Recompute one representation cell (label token, site set ``all``) and score it with every statistic.

    Args:
        st: The channel at this stress level.
        level: Stress level.
        t: Context size.
        draw: Context draw.
        p: Resolved ``representation`` block.
        seed: Base seed of the config.
        tabpfn: The draw's ``FrozenTabPFN``.
        targets: Target names.
        surrogate_grams: ``lengthscale -> [surrogate Gram]``.

    Returns:
        ``(rows, surrogate_rows)``: one row per (block, target) with every statistic; one surrogate row per
        (target, lengthscale, replicate) with every statistic.
    """
    Q = st.X_pool
    u = B.belief_levels(int(p["n_quantiles"]))
    ctx = context_for(st, int(t), int(draw), base_seed=seed, level=float(level))
    beliefs, states, _ = _representation_beliefs(ctx, Q, p, tabpfn, u)
    tg = R.target_grams(list(targets), beliefs, Q, st.y_gt)
    geometry = C.geometry_confounds(Q, p["deconfound"]["bandwidth_multipliers"])
    dec, full = C.Deconfounder(geometry), FullDeconfounder(geometry)
    min_res = float(p["deconfound"]["min_residual_frac"])
    rows: list[dict[str, Any]] = []
    for i, layer in enumerate(states.layers):
        K = C.linear_gram(states.label_token[i])                                                # [M, M]
        for name, L in tg.items():
            rows.append({"layer": int(layer), "target": name, **pair_statistics(K, L, dec, full, min_res)})
    sur: list[dict[str, Any]] = []
    for ell in p["surrogate"]["lengthscales"]:
        for rep, G in enumerate(surrogate_grams(float(ell))):
            for name, L in tg.items():
                sur.append({"target": name, "lengthscale": float(ell), "replicate": rep,
                            **pair_statistics(G, L, dec, full, min_res)})
    return rows, sur


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="Representation mechanism YAML.")
    ap.add_argument("--set", dest="overrides", nargs="*", default=None, metavar="KEY=VALUE")
    ap.add_argument("--context-ts", type=int, nargs="+", required=True, help="Context sizes to recompute.")
    ap.add_argument("--draws", type=int, nargs="+", required=True, help="Context draws to recompute.")
    ap.add_argument("--targets", nargs="+", default=["mean_own", "sd_own", "mean_mll"])
    ap.add_argument("--stored", default=None, help="Stored representation.csv to check the reproduction against "
                                                   "(default: <run_dir>/representation.csv).")
    ap.add_argument("--out", default=os.path.join("output", "diagnostics", "plain_cka_validation"))
    args = ap.parse_args(argv)

    cfg = load_mechanism_config(args.config, args.overrides)
    p = _validate_representation(cfg.params, cfg.context_sizes)
    set_seed(cfg.seed)
    knob = build_knob(p["stress"]["knob"], p["stress"]["levels"])
    tp = p["tabpfn"]
    engines: dict[int, Any] = {}

    def tabpfn(draw: int) -> Any:
        s = int(tp["inference_seed"]) + int(draw)
        if s not in engines:
            engines[s] = FrozenTabPFN(device=cfg.device, random_state=s, precision=str(tp["precision"]),
                                      max_batch_tokens=int(tp["max_batch_tokens"]),
                                      softmax_temperature=float(tp["softmax_temperature"]))
        return engines[s]

    sur_cache: dict[tuple[str, float], list[np.ndarray]] = {}

    def surrogate_grams_for(X: np.ndarray) -> Callable[[float], list[np.ndarray]]:
        gid, sp = grid_id(X), p["surrogate"]

        def grams(ell: float) -> list[np.ndarray]:
            if (gid, ell) not in sur_cache:
                sur_cache[(gid, ell)] = [C.linear_gram(C.smooth_field_surrogate(
                    X, ell, int(sp["n_fields"]), rng_for(gid, "representation-surrogate", ell, rep, base_seed=cfg.seed),
                    jitter=float(sp["jitter"]))) for rep in range(int(sp["n_replicates"]))]
            return sur_cache[(gid, ell)]
        return grams

    os.makedirs(args.out, exist_ok=True)
    rows: list[dict[str, Any]] = []
    sur: list[dict[str, Any]] = []
    t0 = time.time()
    for ch in _channels(cfg):
        for level in knob.levels:
            st = knob.apply(ch, level, rng_for(ch.label, "representation", level, base_seed=cfg.seed))
            for t in args.context_ts:
                for draw in args.draws:
                    keys = {"subject": ch.subject, "emg": ch.emg, "level": float(level), "context_t": int(t),
                            "draw": int(draw)}
                    r, s = run_cell(st, float(level), int(t), int(draw), p, cfg.seed, tabpfn(draw), args.targets,
                                    surrogate_grams_for(st.X_pool))
                    rows += [{**keys, **x} for x in r]
                    sur += [{**keys, **x} for x in s]
                    print(f"[plain-cka] {ch.label} t={t} d={draw} ({time.time() - t0:.0f} s)", flush=True)
    cells = pd.DataFrame(rows)
    surs = pd.DataFrame(sur)
    cells.to_csv(os.path.join(args.out, "cells.csv"), index=False)
    surs.to_csv(os.path.join(args.out, "surrogate.csv"), index=False)

    # Reproduction check against the stored debiased rows.
    stored_path = args.stored or os.path.join(cfg.run_dir, "representation.csv")
    stored = pd.read_csv(stored_path)
    stored = stored[(stored.readout == "label") & (stored.site_set == "all")]
    m = cells.merge(stored[["subject", "emg", "context_t", "draw", "layer", "target", "cka", "cka_deconf"]],
                    on=["subject", "emg", "context_t", "draw", "layer", "target"], how="inner")
    repro = {"n_matched": len(m),
             "max_abs_debiased": float(np.nanmax(np.abs(m.debiased.astype(float) - m.cka.astype(float)))),
             "max_abs_debiased_deconf": float(np.nanmax(np.abs(m.debiased_deconf.astype(float)
                                                               - m.cka_deconf.astype(float))))}

    # Floors: per (cell, target, statistic), max over lengthscales of the upper quantile over replicates.
    q = float(p["surrogate"]["quantile"])
    keys = ["subject", "emg", "context_t", "draw", "target"]
    fl = (surs.melt(id_vars=keys + ["lengthscale", "replicate"], value_vars=list(STATISTICS), var_name="statistic")
              .groupby(keys + ["statistic", "lengthscale"]).value.quantile(q).groupby(keys + ["statistic"]).max()
              .rename("floor").reset_index())
    long = cells.melt(id_vars=keys + ["layer"], value_vars=list(STATISTICS), var_name="statistic").merge(
        fl, on=keys + ["statistic"])
    long["margin"] = long.value - long.floor
    summary = (long.groupby(["context_t", "target", "layer", "statistic"])
                   .agg(value=("value", "median"), floor=("floor", "median"), margin=("margin", "median"),
                        above=("margin", lambda v: float(np.mean(v > 0))))
                   .reset_index())
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    # Agreement with the current statistic, over every (cell, block > 0, target).
    real = cells[cells.layer > 0]
    agree = []
    for s in STATISTICS[2:]:
        for ref in ("debiased", "debiased_deconf"):
            ok = real[[s, ref]].dropna()
            agree.append({"statistic": s, "reference": ref, "n": len(ok),
                          "spearman": float(spearmanr(ok[s], ok[ref]).correlation),
                          "median_diff": float(np.median(ok[s] - ok[ref]))})
    pd.DataFrame(agree).to_csv(os.path.join(args.out, "agreement.csv"), index=False)
    pd.Series(repro).to_json(os.path.join(args.out, "reproduction.json"), indent=2)
    print(pd.Series(repro).to_string())
    print(pd.DataFrame(agree).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
