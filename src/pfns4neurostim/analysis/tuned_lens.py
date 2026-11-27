"""Fitted per-block lens ("tuned lens") for TabPFN-2.5's label token (BETA β2 / roadmap M2, lens rule (d); exploratory).

The zero-parameter lens (:func:`~pfns4neurostim.analysis.embeddings.lens_log_probs`) decodes block l's label token with
the checkpoint's own head ``Linear(192, 384) -> GELU -> Linear(384, 5000)``. It is faithful only where block l already
speaks the head's basis; at blocks 2-11 its site-SD ratio overshoots and at blocks 13-16 it collapses
(``lens_summary.csv``, 2026-10-24). Following Belrose et al. (2023, arXiv:2303.08112, "Eliciting latent predictions from
transformers with the tuned lens"), each block gets one affine *translator* applied before the frozen head::

    h  ->  T_l(h) = h + W_l h + b_l          W_l = 0, b_l = 0 at initialisation (= the zero-parameter lens)

trained to minimise ``KL(p_final || p_lens)`` over the head's buckets, where ``p_final = softmax(head(h_L) / T)`` is the
network's own predictive (``h_L`` = last block's label token, which the head reads) and ``p_lens = softmax(head(T_l(h_l))
/ T)``. Weight decay on ``W_l, b_l`` shrinks the translator towards the identity, i.e. towards the zero-parameter lens.
A rank-limited ``W_l = U_l V_l`` is available as a capacity control.

Training runs in the head's native bucket space. Deployed decoding adds a fixed re-binning
(:meth:`~pfns4neurostim.models.pfn.tabpfn.FrozenTabPFN.decode_logits`); :func:`check_native_decoding` fails fast
unless that re-binning is the identity (no target transform, no logit mask: measured for the NHP configs at inference
seeds 0 and 1, 2026-10-24), so the training objective is the KL the evaluation reports.

**Fidelity** (:func:`fidelity`) compares a lens predictive with the final one per context, site-matched first (BETA D3):
the mean bucket KL (native buckets, :func:`native_kl`), the Pearson r of the two mean maps, the site-SD ratio of the mean maps (the zero-parameter lens's two
diagnostics in ``lens.csv``), the median per-site W2 / final SD, and the median per-site ratio of predictive SDs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from .bayes_update import site_w2_split

__all__ = [
    "TranslatorConfig", "AffineTranslator", "head_log_probs", "kl_rows", "fit_translator", "shuffle_within_groups",
    "check_native_decoding", "lens_log_probs_translated", "native_kl", "fidelity",
]


@dataclass(frozen=True)
class TranslatorConfig:
    """Optimisation settings of one translator fit (every value comes from the caller's CLI or config).

    Attributes:
        lr: AdamW learning rate.
        weight_decay: Decoupled weight decay on ``W`` and ``b`` (pulls the translator towards the identity).
        n_steps: Optimiser steps.
        batch_size: Rows (context x site pairs) per step.
        rank: ``None`` = full-rank ``W``; an integer ``r`` = ``W = U V`` with ``U [d, r]``, ``V [r, d]``.
        init_scale: Std of the random init of ``V`` in the rank-limited form (``U`` starts at 0, so ``W = 0``).
        seed: Seed of the batch order and of ``V``'s init.
    """

    lr: float
    weight_decay: float
    n_steps: int
    batch_size: int
    rank: int | None
    init_scale: float
    seed: int


class AffineTranslator(nn.Module):
    """``T(h) = h + W h + b``, identity at initialisation.

    Args:
        d: Width of the label token (192 for TabPFN-2.5).
        rank: ``None`` for a full ``W``; else the rank of ``W = U V``.
        init_scale: Std of ``V``'s random init (rank-limited form only; ``U = 0`` keeps ``W = 0``).
        generator: Torch generator for ``V``'s init.
    """

    def __init__(self, d: int, rank: int | None = None, init_scale: float = 0.0,
                 generator: torch.Generator | None = None) -> None:
        super().__init__()
        self.d = int(d)
        self.rank = None if rank is None else int(rank)
        self.b = nn.Parameter(torch.zeros(self.d))                                   # [d]
        if self.rank is None:
            self.W = nn.Parameter(torch.zeros(self.d, self.d))                       # [d, d]
        else:
            if not 1 <= self.rank <= self.d:
                raise ValueError(f"AffineTranslator: rank must be in [1, {self.d}], got {self.rank}.")
            self.U = nn.Parameter(torch.zeros(self.d, self.rank))                    # [d, r]
            self.V = nn.Parameter(init_scale * torch.randn(self.rank, self.d, generator=generator))  # [r, d]

    def weight(self) -> torch.Tensor:
        """The linear part ``W``, shape [d, d]."""
        return self.W if self.rank is None else self.U @ self.V                     # [d, d]

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Translate label tokens.

        Args:
            h: Block-l label tokens, shape [..., d].

        Returns:
            ``h + h W^T + b``, shape [..., d].
        """
        return h + h @ self.weight().T + self.b                                      # [..., d]


def head_log_probs(head: nn.Module, h: torch.Tensor, temperature: float) -> torch.Tensor:
    """Native-bucket log-probabilities the head assigns to label tokens.

    Args:
        head: The checkpoint's ``decoder_dict['standard']`` (frozen).
        h: Label tokens, shape [N, d].
        temperature: Softmax temperature (the engine's, 0.9 deployed).

    Returns:
        ``log_softmax(head(h) / T)``, shape [N, bars].
    """
    return torch.log_softmax(head(h) / float(temperature), dim=-1)                  # [N, bars]


def kl_rows(logp_ref: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """Row-wise ``KL(p_ref || p)`` in nats, buckets with ``p_ref = 0`` contributing 0.

    Args:
        logp_ref: Reference log-probabilities, shape [N, K].
        logp: Approximating log-probabilities, shape [N, K].

    Returns:
        KL per row, shape [N].

    Raises:
        RuntimeError: If a KL is NaN (``p > 0`` where ``p_ref`` has mass is required for finiteness).
    """
    p_ref = logp_ref.exp()                                                          # [N, K]
    term = torch.where(p_ref > 0, p_ref * (logp_ref - logp), torch.zeros_like(p_ref))
    kl = term.sum(-1)                                                               # [N]
    if torch.isnan(kl).any():
        raise RuntimeError("kl_rows: NaN KL (a bucket with reference mass has -inf lens log-probability?).")
    return kl


def shuffle_within_groups(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permutation that shuffles rows only within their group (the shuffled-site control).

    Args:
        groups: Group id of every row (one id per context), shape [N].
        rng: Generator.

    Returns:
        Index array ``perm`` of shape [N]: row ``i``'s target is taken from row ``perm[i]`` of the same group.
    """
    groups = np.asarray(groups)
    perm = np.arange(groups.size)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        perm[idx] = rng.permutation(idx)
    return perm


def fit_translator(
    head: nn.Module,
    h_block: torch.Tensor,
    logp_target: torch.Tensor,
    cfg: TranslatorConfig,
    temperature: float,
) -> tuple[AffineTranslator, list[float]]:
    """Fit one block's translator by minimising the mean ``KL(p_target || p_lens)`` (Belrose et al. 2023).

    Args:
        head: The frozen prediction head (its parameters are never updated).
        h_block: Block-l label tokens of the training rows, shape [N, d], on the training device.
        logp_target: Target native log-probabilities of the same rows, shape [N, bars], same device.
        cfg: Optimisation settings.
        temperature: Softmax temperature of the head.

    Returns:
        ``(translator, losses)`` with the per-step mean KL of the minibatch (nats).

    Raises:
        ValueError: If the two inputs disagree on the row count.
        RuntimeError: On a non-finite loss.
    """
    if h_block.shape[0] != logp_target.shape[0]:
        raise ValueError(f"fit_translator: {h_block.shape[0]} states but {logp_target.shape[0]} targets.")
    device = h_block.device
    gen = torch.Generator().manual_seed(int(cfg.seed))
    tr = AffineTranslator(h_block.shape[1], cfg.rank, cfg.init_scale, gen).to(device)
    head_params = [p.requires_grad for p in head.parameters()]
    for p in head.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(tr.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    n = h_block.shape[0]
    bs = min(int(cfg.batch_size), n)
    order_gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 1)
    losses: list[float] = []
    perm = torch.randperm(n, generator=order_gen)
    cursor = 0
    try:
        for step in range(int(cfg.n_steps)):
            if cursor + bs > n:
                perm, cursor = torch.randperm(n, generator=order_gen), 0
            idx = perm[cursor:cursor + bs].to(device)
            cursor += bs
            logp = head_log_probs(head, tr(h_block[idx]), temperature)              # [bs, bars]
            loss = kl_rows(logp_target[idx], logp).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"fit_translator: non-finite loss {loss.item()} at step {step}.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
    finally:
        for p, flag in zip(head.parameters(), head_params):
            p.requires_grad_(flag)
    tr.eval()
    return tr, losses


def check_native_decoding(engine: Any) -> None:
    """Fail unless the engine's post-head re-binning is the identity, so native KL = decoded KL.

    Args:
        engine: A fitted :class:`~pfns4neurostim.models.pfn.tabpfn.FrozenTabPFN`.

    Raises:
        RuntimeError: If the fitted config has a target transform, a logit mask, or re-binning borders that differ.
    """
    mask = engine._logit_cancel_mask  # noqa: SLF001 - pinned internal (tabpfn 6.3.2)
    same = torch.equal(engine._borders_t, engine._znorm_borders)  # noqa: SLF001
    if mask is not None or not same or engine._member.config.target_transform is not None:  # noqa: SLF001
        raise RuntimeError(
            "tuned lens: this preprocessing config re-bins the head's buckets (target transform / logit mask), so the "
            "native-bucket KL the translator is trained on is not the decoded KL; train through decode_logits instead."
        )


def lens_log_probs_translated(
    engine: Any,
    label_states: Sequence[np.ndarray],
    translators: Sequence[AffineTranslator | None],
) -> torch.Tensor:
    """Decode every block's label token through its translator and the frozen head (``None`` = zero-parameter lens).

    Args:
        engine: Fitted :class:`~pfns4neurostim.models.pfn.tabpfn.FrozenTabPFN` of the context.
        label_states: Per block, the label token of the query rows, each ``[q, d]``.
        translators: One per block, or ``None`` for the identity.

    Returns:
        Raw-space bar log-probabilities, shape [L, q, bars] (as
        :func:`~pfns4neurostim.analysis.embeddings.lens_log_probs`).

    Raises:
        ValueError: If the two sequences differ in length.
    """
    if len(label_states) != len(translators):
        raise ValueError(f"lens_log_probs_translated: {len(label_states)} blocks but {len(translators)} translators.")
    head = engine._model.decoder_dict["standard"]  # noqa: SLF001 - pinned internal (tabpfn 6.3.2)
    hs = []
    with torch.no_grad():
        for z, tr in zip(label_states, translators):
            h = torch.as_tensor(np.asarray(z, dtype=np.float32), device=engine.device)  # [q, d]
            hs.append(h if tr is None else tr.to(engine.device)(h))                  # [q, d]
        stacked = torch.stack(hs)                                                    # [L, q, d]
        L, q, d = stacked.shape
        # One head call over every block, exactly as lens_log_probs batches it: the decoded tail buckets are CDF
        # differences near 1, so a different GEMM batching alone moves their log-probabilities by ~1e-3.
        out = engine.decode_logits(head(stacked.reshape(L * q, d)))                  # [L*q, bars]
    return out.reshape(L, q, -1)                                                     # [L, q, bars]


def native_kl(
    head: nn.Module,
    label_states: torch.Tensor,
    translators: Sequence[AffineTranslator | None],
    temperature: float,
) -> np.ndarray:
    """Per-site ``KL(p_final || p_lens)`` of every block in the head's native buckets.

    The reference is the head applied to the last block's label token, which is the network's own predictive. KL is
    computed here and not on the decoded log-probabilities: decoding re-bins by differencing a float32 CDF, which
    leaves exact-zero tail buckets on one side and tiny positive ones on the other, so the decoded KL is ``inf`` even
    for the last block against itself. When :func:`check_native_decoding` passes the re-binning is the identity, so
    the two KLs agree up to that float noise.

    Args:
        head: The frozen prediction head.
        label_states: Label tokens per block, shape [L, q, d], on the head's device.
        translators: One per block (``None`` = identity).
        temperature: Softmax temperature.

    Returns:
        KL per block and site (nats), shape [L, q].

    Raises:
        ValueError: If the block counts differ.
    """
    if label_states.shape[0] != len(translators):
        raise ValueError(f"native_kl: {label_states.shape[0]} blocks but {len(translators)} translators.")
    with torch.no_grad():
        ref = head_log_probs(head, label_states[-1], temperature)                    # [q, bars]
        out = []
        for h, tr in zip(label_states, translators):
            hz = h if tr is None else tr.to(h.device)(h)                             # [q, d]
            out.append(kl_rows(ref, head_log_probs(head, hz, temperature)))         # [q]
    return torch.stack(out).cpu().numpy().astype(np.float64)                         # [L, q]


def fidelity(
    engine: Any,
    final_lp: torch.Tensor,
    lens_lp: torch.Tensor,
    levels: np.ndarray,
    kl: np.ndarray,
) -> list[dict[str, float]]:
    """Per-block fidelity of a lens predictive to the final one on one context, site-matched first.

    Args:
        engine: Fitted :class:`~pfns4neurostim.models.pfn.tabpfn.FrozenTabPFN` of the context (its criterion maps
            buckets to raw units).
        final_lp: Final raw-space log-probabilities, shape [q, bars].
        lens_lp: Lens log-probabilities per block, shape [L, q, bars].
        levels: Quantile levels of the belief embedding, shape [J].
        kl: Per-block, per-site KL from :func:`native_kl`, shape [L, q].

    Returns:
        One dict per block: ``lens_kl`` (mean over sites, nats), ``lens_r_final`` (Pearson r of the mean maps),
        ``lens_site_sd_ratio`` (SD over sites of the lens mean map / the final one), ``lens_w2_over_sd`` (median over
        sites of W2 / final predictive SD) and ``lens_pred_sd_ratio`` (median over sites of lens SD / final SD).

    Raises:
        RuntimeError: On non-finite moments, quantiles or KL.
        ValueError: If ``kl`` does not match the lens shape.
    """
    L, q, _ = lens_lp.shape
    if kl.shape != (L, q):
        raise ValueError(f"fidelity: kl has shape {kl.shape}, expected {(L, q)}.")
    if not np.isfinite(kl).all():
        raise RuntimeError("fidelity: non-finite KL.")
    f_mean, f_sd = engine.moments(final_lp)                                          # [q] x2
    f_q = np.asarray(engine.ppf(final_lp, levels), dtype=np.float64)                 # [q, J]
    l_mean, l_sd = engine.moments(lens_lp)                                           # [L, q] x2
    l_q = np.asarray(engine.ppf(lens_lp, levels), dtype=np.float64)                  # [L, q, J]
    for name, arr in (("final mean", f_mean), ("final sd", f_sd), ("lens mean", l_mean), ("lens sd", l_sd),
                      ("final quantiles", f_q), ("lens quantiles", l_q)):
        if not np.isfinite(arr).all():
            raise RuntimeError(f"fidelity: non-finite {name}.")
    sd_final = float(np.std(f_mean))
    rows = []
    for i in range(L):
        m = l_mean[i]
        w2 = site_w2_split(l_q[i], f_q)["w2"]                                        # [q]
        rows.append({
            "lens_kl": float(kl[i].mean()),
            "lens_r_final": float("nan") if np.std(m) == 0 or sd_final == 0 else float(np.corrcoef(m, f_mean)[0, 1]),
            "lens_site_sd_ratio": float("nan") if sd_final == 0 else float(np.std(m) / sd_final),
            "lens_w2_over_sd": float(np.median(w2 / f_sd)),
            "lens_pred_sd_ratio": float(np.median(l_sd[i] / f_sd)),
        })
    return rows
