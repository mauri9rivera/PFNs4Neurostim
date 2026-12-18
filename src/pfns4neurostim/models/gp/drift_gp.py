"""Space-time GP of the drift track (Hyp E, task-plan Step 3): a port of the neural_drift package's GP.

Reverted on 2026-11-25 (user) from the converged multi-start L-BFGS engine to the configuration of the neural_drift
package (``docs/neural_drift/code/drpfn_neurostim/gp.py::SpatioTemporalGP`` with the settings of
``stage_models.py``: ``max_n = 1500``, ``iters = 100``, ``lr = 0.08``). Three kernels, all with a constant mean:

- ``static``   ``Scale(M52_ARD(x))``                              time ignored (GP no t)
- ``additive`` ``Scale(M52_ARD(x)) + Scale(M52_ARD'(x) * M52(t))``    GP static + drift
- ``forget``   ``Scale(M52_ARD(x) * M12(t))``                      TV-GP forgetting kernel (Bogunovic et al. 2016)

and two periodic kinds added for the multi-session synthetic benchmark (2026-12-17; not in the package):

- ``periodic_fixed``   ``Scale(M52_ARD(x) * M12(t) * Periodic(t))``, period fixed to ``period`` (units of raw t, e.g.
  960 stimulations = one session); because t is scaled to [0, 1] over the context, the period is converted to scaled units on every fit
  (``period / tscale``) and frozen (no gradient);
- ``periodic_learned`` the same kernel, period learned by type-II ML from gpytorch's default initialisation (no hint).

``M52_ARD`` is Matern-5/2 with one lengthscale per space dimension. Every hyperparameter (lengthscales, output scales,
constant mean, noise) is learned by type-II maximum likelihood with **Adam from gpytorch's default initialisation**, a
fixed number of steps, one start, no priors, no floors beyond gpytorch's own noise constraint. As in the package:

- the context is subsampled to at most ``max_context`` points (``np.random.default_rng(seed).choice``, without
  replacement) before anything else;
- time is scaled to ``[0, 1]`` over the (subsampled) context window, ``(t - t_min) / max(t_max - t_min, 1)``: causal;
- y is standardised on the same points, ``(y - mean) / (std + 1e-9)``;
- the predictive of a new observation has variance ``latent variance + noise variance``, mapped back to raw y.

Two numerical deviations from the package, both toward the exact GP (declared in the drift model version):

1. the fit and the prediction run under ``gpytorch.settings.max_cholesky_size(max_context)``, so the marginal
   likelihood and the solves are exact Cholesky; the package ran with gpytorch's default bound of 800, i.e. CG with
   stochastic Lanczos log-determinants for contexts between 800 and 1,500 points;
2. the predictive variance is the exact one; the package used ``fast_pred_var`` (LOVE).

Below 800 points both runs are exact, and the port reproduces the package (``tests/models/test_drift_models.py``).
"""
from __future__ import annotations

from typing import Literal

import gpytorch
import numpy as np
import torch

__all__ = ["PackageSpaceTimeGP", "PackageSpaceTimeExactGP", "PACKAGE_KINDS", "PERIODIC_KINDS", "Y_SD_EPS",
           "CONVERGENCE_WINDOW"]

PackageKind = Literal["static", "additive", "forget", "periodic_fixed", "periodic_learned"]

#: Kernels of the package (``SpatioTemporalGP(kind=...)``), then the two periodic kinds of 2026-12-17.
PACKAGE_KINDS: tuple[str, ...] = ("static", "additive", "forget", "periodic_fixed", "periodic_learned")
#: The kinds with a periodic time factor.
PERIODIC_KINDS: tuple[str, ...] = ("periodic_fixed", "periodic_learned")

#: Added to the context SD before standardising y, as in the package (``y.std() + 1e-9``).
Y_SD_EPS: float = 1e-9

#: Number of final Adam steps over which the loss change is reported (``gp_loss_change_last``): a fixed-budget fit is not
#: checked for convergence, so the diagnostic records how far from stationary it stopped (open item of the package's
#: 2026-11-19/20 decision; P0.10 found the Adam-100 ``gp_mll`` fit unconverged).
CONVERGENCE_WINDOW: int = 10


class PackageSpaceTimeExactGP(gpytorch.models.ExactGP):
    """The package's ``_STGP``: exact GP over ``[x, t_scaled]`` with a constant mean.

    Args:
        train_x: Inputs, shape [N, D + 1]; the last column is the scaled time.
        train_y: Standardised targets, shape [N].
        likelihood: Gaussian likelihood.
        kind: One of :data:`PACKAGE_KINDS`.

    Attributes:
        parts: ``{'space': [Matern-5/2 ARD kernels], 'time': Matern kernel or None, 'scales': [ScaleKernels],
            'period': PeriodicKernel or None}`` (plain dict, so the modules are not registered twice).
    """

    def __init__(
        self,
        train_x: "torch.Tensor",
        train_y: "torch.Tensor",
        likelihood: "gpytorch.likelihoods.GaussianLikelihood",
        kind: str,
    ) -> None:
        if kind not in PACKAGE_KINDS:
            raise ValueError(f"kind must be one of {PACKAGE_KINDS}, got {kind!r}.")
        super().__init__(train_x, train_y, likelihood)
        d = int(train_x.shape[-1]) - 1                                   # last column = time
        if d < 1:
            raise ValueError(f"PackageSpaceTimeExactGP needs at least one space column plus time, got {d + 1}.")
        kernels = gpytorch.kernels
        space_dims = list(range(d))

        def space() -> "gpytorch.kernels.MaternKernel":
            return kernels.MaternKernel(nu=2.5, ard_num_dims=d, active_dims=space_dims)

        self.mean_module = gpytorch.means.ConstantMean()
        if kind == "static":
            k_x = space()
            scale = kernels.ScaleKernel(k_x)
            self.covar_module = scale
            self.parts = {"space": [k_x], "time": None, "scales": [scale], "period": None}
        elif kind == "additive":
            k_x, k_x2 = space(), space()
            k_t = kernels.MaternKernel(nu=2.5, active_dims=[d])
            static, drift = kernels.ScaleKernel(k_x), kernels.ScaleKernel(k_x2 * k_t)
            self.covar_module = static + drift
            self.parts = {"space": [k_x, k_x2], "time": k_t, "scales": [static, drift], "period": None}
        elif kind == "forget":
            k_x = space()
            k_t = kernels.MaternKernel(nu=0.5, active_dims=[d])
            scale = kernels.ScaleKernel(k_x * k_t)
            self.covar_module = scale
            self.parts = {"space": [k_x], "time": k_t, "scales": [scale], "period": None}
        else:                                                            # the periodic kinds
            k_x = space()
            k_t = kernels.MaternKernel(nu=0.5, active_dims=[d])
            k_p = kernels.PeriodicKernel(active_dims=[d])
            scale = kernels.ScaleKernel(k_x * k_t * k_p)
            self.covar_module = scale
            self.parts = {"space": [k_x], "time": k_t, "scales": [scale], "period": k_p}

    def forward(self, x: "torch.Tensor") -> "gpytorch.distributions.MultivariateNormal":
        """Prior at ``x``, shape [N, D + 1]."""
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


class PackageSpaceTimeGP:
    """Fit / predict wrapper of :class:`PackageSpaceTimeExactGP` with the package's preprocessing and optimiser.

    Args:
        kind: One of :data:`PACKAGE_KINDS`.
        adam_steps: Number of Adam steps (package: 100).
        lr: Adam learning rate (package: 0.08).
        max_context: Largest context; larger contexts are subsampled to it (package: 1,500). Also the exact-Cholesky
            bound of the fit and the prediction.
        seed: Seed of the subsample.
        device: Torch device; float64 on it.
        period: ``periodic_fixed`` only (required there, forbidden elsewhere): the fixed period in units of the raw t.

    Raises:
        ValueError: On an unknown kind, a non-positive setting, or a period given to (or missing from) the wrong kind.
    """

    def __init__(
        self, kind: str, *, adam_steps: int, lr: float, max_context: int, seed: int, device: str = "cpu",
        period: float | None = None,
    ) -> None:
        if kind not in PACKAGE_KINDS:
            raise ValueError(f"kind must be one of {PACKAGE_KINDS}, got {kind!r}.")
        if adam_steps < 1 or lr <= 0.0 or max_context < 2:
            raise ValueError(f"need adam_steps >= 1, lr > 0, max_context >= 2; got {adam_steps}, {lr}, {max_context}.")
        if (kind == "periodic_fixed") != (period is not None):
            raise ValueError(f"a fixed period is required by kind 'periodic_fixed' and only by it; got kind {kind!r}, "
                             f"period {period!r}.")
        if period is not None and not (np.isfinite(period) and period > 0.0):
            raise ValueError(f"period must be finite and > 0, got {period!r}.")
        self._period = None if period is None else float(period)
        self.kind = kind
        self._steps, self._lr, self._max_n = int(adam_steps), float(lr), int(max_context)
        self._seed, self._device = int(seed), device
        self._model: PackageSpaceTimeExactGP | None = None
        self._likelihood: gpytorch.likelihoods.GaussianLikelihood | None = None
        self._t0, self._tscale, self._ym, self._ys = 0.0, 1.0, 0.0, 1.0
        self._diag: dict[str, float] = {}

    def _features(self, X: np.ndarray, t: np.ndarray) -> "torch.Tensor":
        """``[X, (t - t0) / tscale]`` as float64 on the device, shape [M, D + 1]."""
        tt = (np.asarray(t, dtype=np.float64) - self._t0) / self._tscale                 # [M]
        Z = np.column_stack([np.asarray(X, dtype=np.float64), tt])                       # [M, D + 1]
        return torch.as_tensor(Z, dtype=torch.float64, device=self._device)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        """Subsample, scale, standardise and fit by Adam on the exact marginal likelihood.

        Args:
            X: Space inputs in [0, 1], shape [N, D].
            t: Raw time index (the stimulation index), shape [N].
            y: Raw responses, shape [N].

        Raises:
            ValueError: On non-finite inputs or a constant y.
            RuntimeError: On a non-finite loss during the fit.
        """
        X, t, y = np.asarray(X, dtype=np.float64), np.asarray(t, dtype=np.float64), np.asarray(y, dtype=np.float64)
        n_context = int(y.shape[0])
        if not (np.isfinite(X).all() and np.isfinite(t).all() and np.isfinite(y).all()):
            raise ValueError("PackageSpaceTimeGP.fit received non-finite inputs.")
        rng = np.random.default_rng(self._seed)
        if n_context > self._max_n:
            keep = rng.choice(n_context, self._max_n, replace=False)                     # [max_n]
            X, t, y = X[keep], t[keep], y[keep]
        self._t0 = float(t.min())
        self._tscale = max(float(t.max() - t.min()), 1.0)
        sd = float(y.std())
        if not sd > 0.0:
            raise ValueError("PackageSpaceTimeGP.fit: constant y in the context, cannot standardise.")
        self._ym, self._ys = float(y.mean()), sd + Y_SD_EPS
        train_x = self._features(X, t)                                                   # [N, D + 1]
        train_y = torch.as_tensor((y - self._ym) / self._ys, dtype=torch.float64, device=self._device)  # [N]

        likelihood = gpytorch.likelihoods.GaussianLikelihood().double().to(self._device)
        model = PackageSpaceTimeExactGP(train_x, train_y, likelihood, self.kind).double().to(self._device)
        if self._period is not None:                       # fixed period: raw-t units -> scaled-t units, then frozen
            k_p = model.parts["period"]
            k_p.period_length = torch.full_like(k_p.period_length, self._period / self._tscale)
            k_p.raw_period_length.requires_grad_(False)
        model.train()
        likelihood.train()
        opt = torch.optim.Adam(model.parameters(), lr=self._lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
        losses: list[float] = []
        with gpytorch.settings.max_cholesky_size(self._max_n):
            for step in range(self._steps):
                opt.zero_grad()
                loss = -mll(model(train_x), train_y)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"PackageSpaceTimeGP[{self.kind}]: non-finite loss {float(loss)} at step {step}.")
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            opt.zero_grad()
            final = -mll(model(train_x), train_y)                                         # loss at the returned point
            final.backward()
        if not torch.isfinite(final):
            raise RuntimeError(f"PackageSpaceTimeGP[{self.kind}]: non-finite final loss {float(final)}.")
        grad_max = max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None)
        model.eval()
        likelihood.eval()
        self._model, self._likelihood = model, likelihood
        window = losses[-CONVERGENCE_WINDOW:]
        self._diag = self._read(float(final.detach()), n_context, int(y.shape[0]), grad_max,
                                abs(window[-1] - window[0]) if len(window) > 1 else float("nan"))

    def _read(self, final_loss: float, n_context: int, n_train: int, grad_max: float, loss_change: float) -> dict[str, float]:
        """Fitted hyperparameters and the convergence record (lengthscales: space in [0, 1] units, time in units of t)."""
        assert self._model is not None and self._likelihood is not None
        parts = self._model.parts
        space = np.concatenate([k.lengthscale.detach().cpu().numpy().reshape(-1) for k in parts["space"]])  # [S]
        scales = [float(s.outputscale.detach()) for s in parts["scales"]]
        out: dict[str, float] = {
            "gp_n_context": float(n_context),
            "gp_fit_n_train": float(n_train),
            "gp_subsampled": float(n_train < n_context),
            "gp_adam_steps": float(self._steps),
            "gp_mll_final": final_loss,
            "gp_nlml_total": final_loss * n_train,
            "gp_loss_change_last": loss_change,
            "gp_grad_max": grad_max,
            "gp_lengthscale_min": float(space.min()),
            "gp_lengthscale_max": float(space.max()),
            "gp_outputscale": float(sum(scales)),
            "gp_outputscale_static": scales[0] if len(scales) > 1 else float("nan"),
            "gp_outputscale_drift": scales[1] if len(scales) > 1 else float("nan"),
            "gp_noise": float(self._likelihood.noise.detach().reshape(-1)[0]),
            "gp_constant_mean": float(self._model.mean_module.constant.detach().reshape(-1)[0]),
            "gp_time_span": self._tscale,
            "gp_time_lengthscale": float("nan"),
        }
        if parts["time"] is not None:
            out["gp_time_lengthscale"] = float(parts["time"].lengthscale.detach().reshape(-1)[0]) * self._tscale
        if parts["period"] is not None:                    # periodic kinds only: no new key for the package kinds
            out["gp_period"] = self.period
            out["gp_period_lengthscale"] = float(parts["period"].lengthscale.detach().reshape(-1)[0])
        return out

    @property
    def period(self) -> float:
        """Period of the fitted periodic factor in units of the raw t (NaN for a kind without one, or before ``fit``)."""
        if self._model is None or self._model.parts["period"] is None:
            return float("nan")
        return float(self._model.parts["period"].period_length.detach().reshape(-1)[0]) * self._tscale

    @torch.no_grad()
    def predict(self, X: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictive of a new observation on the raw y scale.

        Args:
            X: Space inputs, shape [M, D].
            t: Raw time index of each query, shape [M].

        Returns:
            ``(mean [M], sd [M])``, sd including the observation noise.

        Raises:
            RuntimeError: Before ``fit``, or on a non-finite predictive.
        """
        if self._model is None or self._likelihood is None:
            raise RuntimeError("PackageSpaceTimeGP.predict called before fit.")
        feats = self._features(X, np.broadcast_to(np.asarray(t, dtype=np.float64), (len(X),)))   # [M, D + 1]
        with gpytorch.settings.max_cholesky_size(self._max_n):
            f = self._model(feats)
            mu = f.mean.cpu().numpy()                                                    # [M] z units
            var = f.variance.clamp_min(0.0).cpu().numpy()                                # [M] latent
        noise = float(self._likelihood.noise.detach().reshape(-1)[0])
        mean = mu * self._ys + self._ym
        sd = np.sqrt(var + noise) * self._ys
        if not (np.isfinite(mean).all() and np.isfinite(sd).all()):
            raise RuntimeError(f"PackageSpaceTimeGP[{self.kind}]: non-finite predictive.")
        return mean, sd

    def fit_diagnostics(self) -> dict[str, float]:
        """Diagnostics of the last fit."""
        return dict(self._diag)

    @property
    def standardisation(self) -> tuple[float, float]:
        """``(mean, sd + eps)`` of the y standardisation of the last fit."""
        return self._ym, self._ys

    @property
    def time_scaling(self) -> tuple[float, float]:
        """``(t0, tscale)`` of the time scaling of the last fit."""
        return self._t0, self._tscale
