"""Fitted per-block lens of :mod:`pfns4neurostim.analysis.tuned_lens` (exploratory, 2026-10-24).

The translator tests use a small random head of TabPFN's shape (``Linear -> GELU -> Linear``) and run fast. The
real-checkpoint check (identity translators reproduce the zero-parameter lens bit for bit) loads ``tabpfn==6.3.2`` on
CPU and is marked ``slow``.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from pfns4neurostim.analysis import tuned_lens as T

D, HIDDEN, BARS, TEMP = 8, 16, 40, 0.9


def _head(seed: int = 0) -> nn.Sequential:
    """A random head of TabPFN's shape, ``[N, D] -> [N, BARS]``."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(D, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, BARS))


def _cfg(**over: object) -> T.TranslatorConfig:
    base = dict(lr=1e-2, weight_decay=0.0, n_steps=3000, batch_size=256, rank=None, init_scale=0.1, seed=0)
    base.update(over)
    return T.TranslatorConfig(**base)  # type: ignore[arg-type]


class TestIdentityInitialisation:
    @pytest.mark.parametrize("rank", [None, 3])
    def test_fresh_translator_is_exactly_the_identity(self, rank: int | None) -> None:
        tr = T.AffineTranslator(D, rank, init_scale=0.5, generator=torch.Generator().manual_seed(1))
        h = torch.randn(17, D)
        assert torch.equal(tr(h), h)

    def test_identity_translator_reproduces_the_zero_parameter_head_exactly(self) -> None:
        head = _head()
        h = torch.randn(32, D)
        with torch.no_grad():
            a = T.head_log_probs(head, h, TEMP)
            b = T.head_log_probs(head, T.AffineTranslator(D)(h), TEMP)
        assert torch.equal(a, b)
        assert torch.allclose(T.kl_rows(a, b), torch.zeros(32))

    def test_rank_outside_bounds_raises(self) -> None:
        with pytest.raises(ValueError, match="rank must be in"):
            T.AffineTranslator(D, rank=D + 1)


class TestPlantedDistortion:
    def _planted(self, W_true: torch.Tensor, b_true: torch.Tensor, n: int = 2048) -> tuple[torch.Tensor, ...]:
        """Block states ``h`` and targets from ``h_final = h + W h + b`` through the head."""
        head = _head()
        g = torch.Generator().manual_seed(2)
        h = 2.0 * torch.randn(n, D, generator=g)                                      # [n, D]
        h_final = h + h @ W_true.T + b_true                                           # [n, D]
        with torch.no_grad():
            logp_target = T.head_log_probs(head, h_final, TEMP)                       # [n, BARS]
        return head, h, h_final, logp_target

    def test_full_rank_distortion_is_recovered(self) -> None:
        g = torch.Generator().manual_seed(3)
        W_true = 0.4 * torch.randn(D, D, generator=g)
        b_true = 0.5 * torch.randn(D, generator=g)
        head, h, h_final, logp_target = self._planted(W_true, b_true)
        with torch.no_grad():
            kl_zero = T.kl_rows(logp_target, T.head_log_probs(head, h, TEMP)).mean().item()
        tr, losses = T.fit_translator(head, h, logp_target, _cfg(), TEMP)
        with torch.no_grad():
            kl_fit = T.kl_rows(logp_target, T.head_log_probs(head, tr(h), TEMP)).mean().item()
            rel = ((tr(h) - h_final).norm() / h_final.norm()).item()
        assert kl_fit < 1e-3 * kl_zero
        assert rel < 0.05
        assert losses[-1] < losses[0]

    def test_rank_limited_translator_recovers_a_low_rank_distortion(self) -> None:
        g = torch.Generator().manual_seed(4)
        W_true = 0.5 * torch.randn(D, 2, generator=g) @ torch.randn(2, D, generator=g) / np.sqrt(D)
        b_true = 0.3 * torch.randn(D, generator=g)
        head, h, h_final, logp_target = self._planted(W_true, b_true)
        tr, _ = T.fit_translator(head, h, logp_target, _cfg(rank=2), TEMP)
        with torch.no_grad():
            rel = ((tr(h) - h_final).norm() / h_final.norm()).item()
        assert rel < 0.05

    def test_weight_decay_keeps_the_translator_closer_to_the_identity(self) -> None:
        g = torch.Generator().manual_seed(5)
        head, h, _, logp_target = self._planted(0.4 * torch.randn(D, D, generator=g), torch.zeros(D))
        free, _ = T.fit_translator(head, h, logp_target, _cfg(n_steps=500), TEMP)
        decayed, _ = T.fit_translator(head, h, logp_target, _cfg(n_steps=500, weight_decay=50.0), TEMP)
        assert decayed.weight().norm() < free.weight().norm()

    def test_head_parameters_are_untouched(self) -> None:
        head, h, _, logp_target = self._planted(0.3 * torch.eye(D), torch.zeros(D), n=128)
        before = [p.detach().clone() for p in head.parameters()]
        T.fit_translator(head, h, logp_target, _cfg(n_steps=20), TEMP)
        assert all(torch.equal(a, b) for a, b in zip(before, head.parameters()))
        assert all(p.requires_grad for p in head.parameters())

    def test_row_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="states but"):
            T.fit_translator(_head(), torch.zeros(4, D), torch.zeros(5, BARS), _cfg(n_steps=1), TEMP)


class TestShuffledControl:
    def test_permutation_stays_within_groups_and_is_a_bijection(self) -> None:
        groups = np.repeat([0, 1, 2], [5, 7, 4])
        perm = T.shuffle_within_groups(groups, np.random.default_rng(0))
        assert sorted(perm.tolist()) == list(range(groups.size))
        assert (groups[perm] == groups).all()
        assert (perm != np.arange(groups.size)).any()


class TestKL:
    def test_zero_reference_mass_contributes_nothing(self) -> None:
        ref = torch.log(torch.tensor([[0.5, 0.5, 0.0]]))
        lp = torch.log(torch.tensor([[0.25, 0.25, 0.5]]))
        assert torch.allclose(T.kl_rows(ref, lp), torch.tensor([np.log(2.0)], dtype=torch.float32))

    def test_self_kl_is_zero(self) -> None:
        lp = torch.log_softmax(torch.randn(6, BARS), -1)
        assert torch.allclose(T.kl_rows(lp, lp), torch.zeros(6))


# ===========================================================================
# Real checkpoint (CPU, slow)
# ===========================================================================
@pytest.mark.slow
def test_identity_translators_reproduce_the_zero_parameter_lens_on_the_checkpoint() -> None:
    from pfns4neurostim.analysis.embeddings import capture_states_and_predictive, lens_log_probs
    from pfns4neurostim.models.pfn.tabpfn import FrozenTabPFN

    rng = np.random.default_rng(0)
    X, y, Q = rng.random((8, 2)), rng.random(8), rng.random((6, 2))
    eng = FrozenTabPFN(device="cpu", random_state=0, precision="fp32")
    eng.fit(X, y)
    T.check_native_decoding(eng)
    states, lp = capture_states_and_predictive(eng, Q)
    zero = lens_log_probs(eng, states.label_token)                                   # [L, q, bars]
    ident = T.lens_log_probs_translated(eng, states.label_token,
                                        [T.AffineTranslator(states.label_token[0].shape[1])] * len(states.layers))
    assert torch.equal(zero, ident)
    head = eng._model.decoder_dict["standard"]
    labels = torch.as_tensor(np.stack(states.label_token), dtype=torch.float32)       # [L, q, d]
    kl = T.native_kl(head, labels, [None] * len(states.layers), eng.softmax_temperature)
    assert kl[-1].max() == 0.0 and np.isfinite(kl).all()
    rows = T.fidelity(eng, lp[0], ident, (np.arange(8) + 0.5) / 8, kl)
    assert rows[-1]["lens_r_final"] == pytest.approx(1.0, abs=1e-4)
    assert rows[-1]["lens_site_sd_ratio"] == pytest.approx(1.0, abs=1e-4)
