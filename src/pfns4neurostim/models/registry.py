"""Surrogate-model registry.

Maps a canonical model key to a constructor and the version string that must
appear in every result row (**P0.1**: the model is reported as "TabPFN v2.5", and
the version is logged rather than assumed). Keys match
``visualization.style.MODEL_STYLES`` exactly, so a model name is enough to get
its colour, label and provenance.

Constructors import from ``models/gp/`` and ``models/pfn/`` lazily, so building a
GP does not pay for the TabPFN import and vice versa. As of task #1 Step 3 these
are package-native modules; nothing here reaches into the old flat ``src/`` tree.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

__all__ = [
    "ModelSpec",
    "MODEL_REGISTRY",
    "build_surrogate",
    "model_version",
    "identity_params",
    "available_models",
    "STRESS_COMPARATORS",
]


@dataclass(frozen=True)
class ModelSpec:
    """Registry entry for one surrogate.

    Attributes:
        key: Canonical key, matching ``visualization.style.MODEL_STYLES``.
        version: Version string written to every result row (P0.1).
        family: ``'pfn'``, ``'gp'`` or ``'baseline'``.
        factory: ``factory(device, **params) -> surrogate`` conforming to the
            ``SurrogateModel`` protocol (``fit``, ``predict``, ``predict_ucb``,
            ``predict_ts``).
        supports: Acquisition names this surrogate can serve.
        has_predictive_distribution: Whether the surrogate exposes a genuine
            predictive distribution. False for random search, whose "std" is a
            placeholder: calibration metrics are then reported as not computed
            rather than as a meaningless zero-variance posterior.
        native_policy: True for an end-to-end BO model that owns its query decision
            (it exposes ``policy_scores``): it serves only the ``native`` acquisition
            and that acquisition serves only such models. The runners read this flag,
            never a model name.
        bar_acquisition: True for a surrogate whose EI / PI / UCB are the closed forms over its bar distribution
            (``models.pfn.bar_acquisition``); its ``acquisition_form`` model param selects ``bars`` (default) or ``moments``.
        version_fn: For a surrogate whose identity lives in a file named by its model params (a finetuned checkpoint):
            ``version_fn(params) -> version string`` that includes the file's weights hash. ``model_version(name,
            params)`` calls it; ``None`` for every other row, whose ``version`` is a fixed string.
        notes: Short provenance note for tables and captions.
        joint_unit: True for a reconstructor fitted jointly over every task of a BED run at one (design, rep, query
            count) instead of per task (the hbMEP hierarchical Bayesian row); ``experiments/bed_reconstruction`` runs it
            as joint units, never through the per-task reconstruction cells. Its factory returns the raw engine (no
            ``SurrogateAdapter``).
    """

    key: str
    version: str
    family: str
    factory: Callable[..., Any]
    supports: tuple[str, ...] = ("ei", "ucb", "ts_marginal")
    has_predictive_distribution: bool = True
    native_policy: bool = False
    bar_acquisition: bool = False
    version_fn: Optional[Callable[[Mapping[str, Any]], str]] = None
    notes: str = ""
    joint_unit: bool = False


def _build_tabpfn_v2_5(device: str = "cpu", n_estimators: int = 1, acquisition_form: str = "bars", **kwargs: Any) -> Any:
    """Construct the vanilla TabPFN v2.5 surrogate.

    Args:
        device: ``'cpu'`` or ``'cuda'``.
        n_estimators: Ensemble members. 1 for BO loops (one transformer call
            per step, as every kept benchmark used).
        acquisition_form: ``'bars'`` (EI / PI / UCB over the bar distribution) or ``'moments'`` (Gaussian forms).
        **kwargs: Forwarded to ``TabPFNRegressor``.

    Returns:
        A ``TabPFNSurrogate`` wrapping a fresh ``TabPFNRegressor``.
    """
    from tabpfn import TabPFNRegressor  # noqa: PLC0415 - heavy import, load on demand
    from .pfn.tabpfn import TabPFNSurrogate  # noqa: PLC0415 - heavy import, load on demand

    regressor = TabPFNRegressor(
        device=device,
        n_estimators=n_estimators,
        ignore_pretraining_limits=True,
        **kwargs,
    )
    return TabPFNSurrogate(regressor, acquisition_form=acquisition_form)


#: Inference config of the finetuned row: no target transform, as in finetuning (plan Step 5, decided 2026-12-05).
FINETUNED_INFERENCE_CONFIG: dict[str, Any] = {"REGRESSION_Y_PREPROCESS_TRANSFORMS": (None,)}


def _rcft_checkpoint(params: Mapping[str, Any]) -> str:
    """The required ``checkpoint`` model param of the finetuned row (fail fast when unset)."""
    checkpoint = params.get("checkpoint")
    if not checkpoint:
        raise ValueError(
            "a finetuned row (tabpfn_v2_5_rcft*) needs its checkpoint: set model_params.<row>.checkpoint to the path of a "
            "checkpoint written by finetune.checkpoint.save_checkpoint (configs/model/tabpfn_v2_5_rcft*.yaml).")
    return str(checkpoint)


def _rcft_version(params: Mapping[str, Any]) -> str:
    """Version string of the finetuned row: names the prior and carries the checkpoint's weights hash (P0.1).

    A low-rank adaptation checkpoint (plan Step 11) stores merged weights, so it loads exactly like a full-finetuning one;
    its version adds the adapter settings. The string of a full-finetuning checkpoint is unchanged.
    """
    from .pfn.finetune.checkpoint import checkpoint_hash, checkpoint_record  # noqa: PLC0415 - heavy import, load on demand

    path = _rcft_checkpoint(params)
    version = ("TabPFN v2.5 finetuned on the recruitment-curve prior (finetuning plan Step 5), weights "
               f"{checkpoint_hash(path)}, target transform off")
    record = checkpoint_record(path)
    if record["finetune_method"] == "lora":
        lora = record["lora_config"]
        version += (f", low-rank adaptation (plan Step 11): rank {lora['rank']}, alpha {lora['alpha']:g}, last "
                    f"{lora['n_layers']} layers, targets {'+'.join(lora['targets'])}, base weights {record['base_model_version']}")
    return version


def _build_tabpfn_v2_5_rcft(device: str = "cpu", n_estimators: int = 1, acquisition_form: str = "bars",
                            checkpoint: Optional[str] = None, forgetting_probe: bool = False, **kwargs: Any) -> Any:
    """Construct the TabPFN v2.5 surrogate carrying the recruitment-curve finetuned weights.

    Built by :func:`_build_tabpfn_v2_5` on the checkpoint (``n_estimators`` 1 at prediction, same acquisition form),
    with the target transform off as in finetuning. The checkpoint's weights are verified against the hash it stores.

    Args:
        device: ``'cpu'`` or ``'cuda'``.
        n_estimators: Ensemble members; 1 as for the off-the-shelf row.
        acquisition_form: ``'bars'`` or ``'moments'``.
        checkpoint: Path of a checkpoint written by ``save_checkpoint`` (required; ``None`` raises).
        forgetting_probe: Lift the one-feature guard (finetuning plan, Risk 3). Only the forgetting check (Step 9) sets it;
            it changes nothing numerically for one-dimensional inputs, and is required to run at all on more.
        **kwargs: Forwarded to ``TabPFNRegressor``.

    Returns:
        A ``OneDimensionalTabPFNSurrogate`` (a ``TabPFNSurrogate`` that refuses multi-feature inputs unless
        ``forgetting_probe``) wrapping a ``TabPFNRegressor`` that loads the checkpoint.
    """
    from .pfn.finetune.checkpoint import checkpoint_hash  # noqa: PLC0415 - heavy import, load on demand
    from .pfn.finetune.surrogate import OneDimensionalTabPFNSurrogate  # noqa: PLC0415 - heavy import, load on demand

    path = _rcft_checkpoint({"checkpoint": checkpoint})
    checkpoint_hash(path, verify=True)  # raises if the file's weights no longer match the hash it stores
    kwargs.setdefault("inference_config", dict(FINETUNED_INFERENCE_CONFIG))
    built = _build_tabpfn_v2_5(device=device, n_estimators=n_estimators, acquisition_form=acquisition_form,
                               model_path=path, **kwargs)
    return OneDimensionalTabPFNSurrogate(built._model, acquisition_form=built.acquisition_form,
                                         forgetting_probe=forgetting_probe)


def _build_gp_mll(
    device: str = "cpu",
    n_opt_steps: int = 50,
    lr: float = 1.0,
    noise_floor: float = 1.0e-3,
    n_restarts: int = 5,
    **kwargs: Any,
) -> Any:
    """Construct the MLL-tuned exact GP surrogate: a **converged** type-II maximum-likelihood fit.

    Settled 2026-09-30 (P0.10). Until then this was 100 Adam steps at lr 0.1 in float32, which was
    measured to be unconverged in **0 of 90** NHP cells (final gradient 1.6e-2) and to change the Hyp A
    conclusion: against the Adam fit TabPFN wins cumulative regret (median -9.5, p = 7e-4), against the
    converged fit all three regrets tie and only R^2 survives (+0.09). The comparator therefore has to be
    the converged one. Fitted by L-BFGS with a strong-Wolfe line search in float64, multi-start with a
    feasibility filter, and a noise-variance floor; no priors, so it remains type-II ML rather than MAP
    (a prior-regularised "expert" GP is a separate, later arm).

    Args:
        device: Torch device string.
        n_opt_steps: L-BFGS ``max_iter`` per start -- an upper bound, not a step count (the fit typically
            stops on its own tolerance after 15-25 iterations).
        lr: Initial step size; 1.0 is the natural scale for a line-searched quasi-Newton step.
        noise_floor: Noise-variance lower bound. 1e-3 rather than gpytorch's 1e-4, which a converged fit
            sits on and where ``K + noise I`` stops factorising; dimensionless because the canonical online
            scaler puts y in [0, 1], so it transfers across datasets unchanged.
        n_restarts: Multi-start count; the best marginal likelihood among the *usable* starts is kept.
        **kwargs: Forwarded to ``GPSurrogate`` (``dtype``, tolerances, ``restart_seed``).

    Returns:
        A ``GPSurrogate`` fitted by converged L-BFGS.
    """
    from .gp.surrogates import GPSurrogate  # noqa: PLC0415 - gpytorch import, load on demand

    kwargs.setdefault("dtype", "float64")
    return GPSurrogate(
        device=device, n_opt_steps=n_opt_steps, lr=lr, optimizer="lbfgs",
        noise_floor=noise_floor, n_restarts=n_restarts, **kwargs,
    )


def _build_gp_naive(device: str = "cpu", **kwargs: Any) -> Any:
    """Construct the fixed-hyperparameter (naive) GP surrogate.

    Args:
        device: Torch device string.
        **kwargs: ``lengthscale``, ``outputscale``, ``noise``.

    Returns:
        A ``NaiveGPSurrogate``.
    """
    from .gp.surrogates import NaiveGPSurrogate  # noqa: PLC0415 - gpytorch import, load on demand

    return NaiveGPSurrogate(device=device, **kwargs)


def _build_random(device: str = "cpu", **kwargs: Any) -> Any:
    """Construct the random-acquisition lower bound.

    Args:
        device: Ignored; kept for a uniform factory signature.
        **kwargs: Ignored.

    Returns:
        A ``RandomSearchSurrogate``.
    """
    from .baselines.random_search import RandomSearchSurrogate  # noqa: PLC0415 - load on demand

    return RandomSearchSurrogate()


def _build_hbmep_rectified_logistic(device: str = "cpu", **kwargs: Any) -> Any:
    """Construct the hbMEP rectified-logistic comparator (Tyagi et al. 2025; Gamma ML; hbmep environment only).

    Args:
        device: Ignored (a CPU jax fit); kept for a uniform factory signature.
        **kwargs: Fitting rules forwarded to ``HbmepCurveSurrogate`` (``configs/model/hbmep_rectified_logistic.yaml``).

    Returns:
        An ``HbmepCurveSurrogate``.
    """
    from .baselines.hbmep_curves import HbmepCurveSurrogate  # noqa: PLC0415 - load on demand (needs libs/hbmep)

    return HbmepCurveSurrogate(curve="rectified_logistic", **kwargs)


def _build_hbmep_logistic5(device: str = "cpu", **kwargs: Any) -> Any:
    """Construct the hbMEP logistic-5 comparator (Tyagi et al. 2025's best sigmoid; Gamma ML; hbmep environment only).

    Args:
        device: Ignored (a CPU jax fit); kept for a uniform factory signature.
        **kwargs: Fitting rules forwarded to ``HbmepCurveSurrogate`` (``configs/model/hbmep_logistic5.yaml``).

    Returns:
        An ``HbmepCurveSurrogate``.
    """
    from .baselines.hbmep_curves import HbmepCurveSurrogate  # noqa: PLC0415 - load on demand (needs libs/hbmep)

    return HbmepCurveSurrogate(curve="logistic5", **kwargs)


def _build_hbmep_bayes_rectified_logistic(device: str = "cpu", **kwargs: Any) -> Any:
    """Construct the hbMEP hierarchical Bayesian joint fit (StandardHB by NUTS; hbmep environment only).

    Args:
        device: Ignored (CPU NUTS); kept for a uniform factory signature.
        **kwargs: NUTS settings and unit rules forwarded to ``HbmepBayesJointFit``
            (``configs/model/hbmep_bayes_rectified_logistic.yaml``).

    Returns:
        An ``HbmepBayesJointFit`` (a joint-unit engine, not wrapped in a ``SurrogateAdapter``).
    """
    from .baselines.hbmep_bayes import HbmepBayesJointFit  # noqa: PLC0415 - load on demand (needs libs/hbmep)

    return HbmepBayesJointFit(curve="rectified_logistic", **kwargs)


def _build_boltzmann(device: str = "cpu", **kwargs: Any) -> Any:
    """Construct the 4-parameter Boltzmann comparator (NINDS TMS reconstruction, Hyp D).

    Args:
        device: Ignored (a scipy least-squares fit); kept for a uniform factory signature.
        **kwargs: Fitting rules forwarded to ``BoltzmannSurrogate`` (``configs/model/boltzmann.yaml``).

    Returns:
        A ``BoltzmannSurrogate``.
    """
    from .baselines.boltzmann import BoltzmannSurrogate  # noqa: PLC0415 - load on demand

    return BoltzmannSurrogate(**kwargs)


def _build_separable_product(device: str = "cpu", **kwargs: Any) -> Any:
    """Construct the separable product baseline (additive in log y, one penalised curve per axis; Hyp D, E4 / E2 bar).

    Args:
        device: Ignored (a small linear solve); kept for a uniform factory signature.
        **kwargs: Fitting rules forwarded to ``SeparableProductSurrogate`` (``configs/model/separable_product.yaml``).

    Returns:
        A ``SeparableProductSurrogate``.
    """
    from .baselines.separable_product import SeparableProductSurrogate  # noqa: PLC0415 - load on demand

    return SeparableProductSurrogate(**kwargs)


def _build_external(key: str) -> Callable[..., Any]:
    """Build a factory for one external Hyp 0 surrogate (task #8).

    Args:
        key: External model key (``pfns4bo``, ``tabfm``,
            ``mitra``, ``tabflex``).

    Returns:
        A factory with the standard ``(device, **params)`` signature. Calling it
        raises ``ImportError`` naming the extra to install when the backend is
        absent, and ``NotImplementedError`` while the wrapper body is pending.
    """

    def factory(device: str = "cpu", **params: Any) -> Any:
        from .pfn import wrappers  # noqa: PLC0415 - optional backends, load lazily

        classes = {
            "pfns4bo": wrappers.PFNs4BOSurrogate,
            "tabfm": wrappers.TabFMSurrogate,
            "mitra": wrappers.MitraSurrogate,
            "tabflex": wrappers.TabFlexSurrogate,
            "tabicl": wrappers.TabICLSurrogate,
            "causilo": wrappers.CausiloSurrogate,
            "tabpfn_v3_5": wrappers.TabPFN35Surrogate,
        }
        return classes[key](device=device, **params)

    return factory


def _build_gp_oracle(device: str = "cpu", **kwargs: Any) -> Any:
    """Oracle GP (hyperparameters from the dense noiseless map). **Not implemented.**

    Args:
        device: Torch device string.
        **kwargs: Unused.

    Raises:
        NotImplementedError: Roadmap S8; scheduled after the K2 sweep.
    """
    raise NotImplementedError(
        "gp_oracle (roadmap S8: MLL on the GT map plus true noise variance) is not "
        "implemented yet. The K2 sweep runs tabpfn_v2_5, gp_mll and gp_naive."
    )


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "tabpfn_v2_5": ModelSpec(
        key="tabpfn_v2_5",
        version="TabPFN v2.5",
        family="pfn",
        factory=_build_tabpfn_v2_5,
        supports=("ei", "ucb", "ts_marginal"),
        bar_acquisition=True,
        notes="Pretrained, no finetuning; n_estimators=1; native bar distribution.",
    ),
    "tabpfn_v2_5_rcft": ModelSpec(
        key="tabpfn_v2_5_rcft",
        version="TabPFN v2.5 finetuned on the recruitment-curve prior (finetuning plan Step 5)",
        family="pfn",
        factory=_build_tabpfn_v2_5_rcft,
        supports=("ei", "ucb", "ts_marginal"),
        bar_acquisition=True,
        version_fn=_rcft_version,
        notes=(
            "TabPFN-2.5 finetuned on the synthetic recruitment-curve prior (Hyp D exploratory arm); n_estimators=1, "
            "target transform off, native bar distribution. Needs model_params.checkpoint; the version string carries "
            "the weights hash, so read it with model_version(key, params). One-dimensional curves only."
        ),
    ),
    # Plan Step 10 arms (2026-12-13): the same finetuned surrogate on a checkpoint trained on generator version 2 (Gaussian-
    # process warp family at weight 0.25 / 0.5). Separate rows so one BED run can hold them next to tabpfn_v2_5_rcft.
    **{f"tabpfn_v2_5_rcft_warp{tag}": ModelSpec(
        key=f"tabpfn_v2_5_rcft_warp{tag}",
        version=f"TabPFN v2.5 finetuned on the recruitment-curve prior with the GP warp at weight {weight} (plan Step 10)",
        family="pfn",
        factory=_build_tabpfn_v2_5_rcft,
        supports=("ei", "ucb", "ts_marginal"),
        bar_acquisition=True,
        version_fn=_rcft_version,
        notes=(f"As tabpfn_v2_5_rcft, on a checkpoint finetuned on generator version 2 (gp_warp weight {weight}). Needs "
               "model_params.checkpoint; the version string carries the weights hash."),
    ) for tag, weight in (("025", "0.25"), ("050", "0.5"))},
    "gp_mll": ModelSpec(
        key="gp_mll",
        version="gpytorch ExactGP (RBF), converged L-BFGS MLL, float64, 5 starts ranked by train-mode NLML, noise floor 1e-3",
        family="gp",
        factory=_build_gp_mll,
        supports=("ei", "ucb", "ts_marginal", "ts_joint"),
        notes=(
            "Hyperparameters refit by marginal likelihood at every BO step, to convergence: strong-Wolfe "
            "L-BFGS in float64, 5 starts, best marginal likelihood among the usable ones. No priors "
            "(type-II ML, not MAP). Report `gp_fit_converged` and `gp_fit_degenerate` next to any claim "
            "that rests on the GP being tuned (P0.10 / guardrail G1)."
        ),
    ),
    "gp_naive": ModelSpec(
        key="gp_naive",
        version="gpytorch ExactGP (RBF), fixed hyperparameters (ln 2, 1.0, 0.05)",
        family="gp",
        factory=_build_gp_naive,
        supports=("ei", "ucb", "ts_marginal", "ts_joint"),
        notes="No tuning at all: gpytorch-default lengthscale ln 2, outputscale 1.0, noise 0.05 (2026-10-04; 10-03: noise ln 2; until 10-03: 0.2 / 1.0 / 0.01).",
    ),
    "gp_oracle": ModelSpec(
        key="gp_oracle",
        version="gpytorch ExactGP (RBF), oracle hyperparameters",
        family="gp",
        factory=_build_gp_oracle,
        supports=("ei", "ucb", "ts_marginal", "ts_joint"),
        notes="Declared (roadmap S8); not implemented.",
    ),
    # --- Hyp 0 external amortized surrogates (task #8) -----------------------
    # Registered so configs, tables and contract tests can name them; each raises
    # with the specific remaining work when constructed. "classification-head
    # adaptation" must appear in every table row for the two bucketized models.
    "pfns4bo": ModelSpec(
        key="pfns4bo",
        version="PFNs4BO (HEBO+ prior, vendored checkpoint, native EI policy)",
        family="pfn",
        factory=_build_external("pfns4bo"),
        supports=("native",),
        native_policy=True,
        notes=(
            "End-to-end BO model: the transformer scores the pool with its own criterion "
            "(acquisition 'native'). Predictive summary from its bar distribution."
        ),
    ),
    "tabfm": ModelSpec(
        key="tabfm",
        version="Google TabFM v1.0.0 (raw-scale point prediction; sd = ensemble spread + out-of-fold residual)",
        family="pfn",
        factory=_build_external("tabfm"),
        supports=("ei", "ucb", "ts_marginal"),
        notes=(
            "Native point prediction; the std is constructed (ensemble spread + out-of-fold "
            "residual RMSE), not a model predictive distribution (G3). Needs Python >= 3.11 (bench env)."
        ),
    ),
    "mitra": ModelSpec(
        key="mitra",
        version="Mitra (AutoGluon >= 1.4)",
        family="pfn",
        factory=_build_external("mitra"),
        supports=("ei", "ucb", "ts_marginal"),
        notes="Native regressor; predictive-distribution access to be confirmed.",
    ),
    "tabpfn_v3_5": ModelSpec(
        key="tabpfn_v3_5",
        version="TabPFN-3.5 (tabpfn 9.x, default checkpoint, n_estimators=1)",
        family="pfn",
        factory=_build_external("tabpfn_v3_5"),
        supports=("ei", "ucb", "ts_marginal"),
        notes=(
            "Native bar-distribution predictive, read like TabPFN-2.5. Needs tabpfn >= 9, which cannot "
            "coexist with the 6.3.2 pin: runs in pfns4neurostim-latest (environment.latest.yml)."
        ),
    ),
    "causilo": ModelSpec(
        key="causilo",
        version="Causilo 1.0 (default checkpoint, n_estimators=1, quantile predictive)",
        family="pfn",
        factory=_build_external("causilo"),
        supports=("ei", "ucb", "ts_marginal"),
        notes=(
            "Native quantile predictive distribution (999 levels) integrated into mean/std and sampled by "
            "inverse CDF. Needs torch >= 2.13 and Python >= 3.10: runs in pfns4neurostim-latest."
        ),
    ),
    "tabflex": ModelSpec(
        key="tabflex",
        version="TabFlex (classification-head adaptation)",
        family="pfn",
        factory=_build_external("tabflex"),
        supports=("ei", "ucb", "ts_marginal"),
        notes=(
            "Classifier binned into a bar distribution; vendored at libs/ticl and "
            "runnable on the pinned Python 3.9. Weights download on first use."
        ),
    ),
    "tabicl": ModelSpec(
        key="tabicl",
        version="TabICL v2.2.0 (Thompson draws from its own quantile predictive)",
        family="pfn",
        factory=_build_external("tabicl"),
        supports=("ei", "ucb", "ts_marginal"),
        notes=(
            "Native regressor with a quantile predictive distribution (vendored at "
            "libs/tabicl @ v2.2.0). Needs Python >= 3.10, so it runs in the py311 env."
        ),
    ),
    "random": ModelSpec(
        key="random",
        version="uniform random acquisition",
        family="baseline",
        factory=_build_random,
        supports=("random",),
        has_predictive_distribution=False,
        notes="Lower bound: queries uniformly at random.",
    ),
    "boltzmann": ModelSpec(
        key="boltzmann",
        version="Boltzmann 4-parameter sigmoid (scipy least_squares trf, linear loss, data-relative starts and bounds, "
                "delta-method std, constant-mean fallback) v1 2026-11-26",
        family="baseline",
        factory=_build_boltzmann,
        supports=("max_variance", "max_entropy", "eig", "imse", "epig", "random"),
        notes=(
            "Parametric comparator of the NINDS TMS reconstruction (Sarkar et al. 2022's I/O sigmoid), fitted on the "
            "queried pulses only; not the ground truth. One stimulation axis. Report `boltzmann_fallback` next to any "
            "claim about it (rules in models/baselines/boltzmann.py)."
        ),
    ),
    "separable_product": ModelSpec(
        key="separable_product",
        version="separable product baseline (log y additive in one penalised piecewise-linear curve per axis on "
                "unit-space nodes, curvature + slope + ridge penalties, closed-form solve, raw y with a relative "
                "floor, online y scaler ignored, log-normal mean and residual-only SD) v1 2026-12-04",
        family="baseline",
        factory=_build_separable_product,
        supports=("random",),
        notes=(
            "The bar of the BED reconstruction (memo §2.1: a product of 1-D curves explains 68-88 % of the in-house "
            "log variance). Reconstructor only: it fits raw responses and never drives a design. Rules in "
            "models/baselines/separable_product.py."
        ),
    ),
    "hbmep_rectified_logistic": ModelSpec(
        key="hbmep_rectified_logistic",
        version="hbMEP rectified-logistic (libs/hbmep v0.9.0 functional + Gamma likelihood, eps = StandardHB EPS), "
                "per-curve Gamma ML (L-BFGS-B, data-relative log bounds, seeded restarts), raw y (online y scaler "
                "ignored), Gamma-noise std, constant-mean fallback v1 2026-12-02",
        family="baseline",
        factory=_build_hbmep_rectified_logistic,
        supports=("random",),
        notes=(
            "Reconstruction comparator of the hbMEP rat SCS tasks: the curve and noise model of Tyagi et al. 2025 taken "
            "from the paper's library, fitted by maximum likelihood (the paper fits by NUTS). Runs only in the "
            "pfns4neurostim-hbmep environment; never drives a design. Report `hbmep_fallback` next to any claim."
        ),
    ),
    "hbmep_logistic5": ModelSpec(
        key="hbmep_logistic5",
        version="hbMEP logistic-5 (libs/hbmep v0.9.0 functional + Gamma likelihood), per-curve Gamma ML (L-BFGS-B, "
                "data-relative log bounds, seeded restarts), raw y (online y scaler ignored), Gamma-noise std, "
                "constant-mean fallback v1 2026-12-02",
        family="baseline",
        factory=_build_hbmep_logistic5,
        supports=("random",),
        notes=(
            "The paper's best sigmoid (logistic-5; v = 1 is the Boltzmann form), same Gamma ML fit and rules as "
            "hbmep_rectified_logistic. pfns4neurostim-hbmep environment only; never drives a design."
        ),
    ),
    "hbmep_bayes_rectified_logistic": ModelSpec(
        key="hbmep_bayes_rectified_logistic",
        version="hbMEP StandardHB rectified-logistic + Gamma (libs/hbmep v0.9.0), hierarchical Bayesian transductive "
                "joint fit over every task at one (design, rep, query count), NumPyro NUTS via hbmep.infer.run "
                "(4 chains x 4000 warmup / 4000 samples, thinning 4, target accept 0.8, tree depth 10: the paper's "
                "real-data settings), one feature level per task, x = 100 x MinMax, y / C (C = median over tasks of "
                "the largest observed response), posterior-predictive mean / total-variance SD / log-mean-exp Gamma "
                "density, divergences over every transition, raw y v2 2026-12-13",
        family="baseline",
        factory=_build_hbmep_bayes_rectified_logistic,
        supports=("random",),
        joint_unit=True,
        notes=(
            "The paper's own estimator (Tyagi et al. 2025): StandardHB fitted by NUTS, pooling every task of the run "
            "through shared hyperpriors (transductive: each task's first t queries, all tasks at the same t). Joint "
            "units (rep x ELPD snapshot), random design only; scored at the ELPD snapshots only (no AUC, no E2). "
            "pfns4neurostim-hbmep environment only; never drives a design. Report `hb_converged` next to any claim."
        ),
    ),
}

#: Comparator set for the Hyp B stress sweeps (user decision 2026-09-18).
STRESS_COMPARATORS: tuple[str, ...] = ("tabpfn_v2_5", "gp_mll", "gp_naive")


def require_models(names: Sequence[str]) -> None:
    """Fail now, with an actionable message, if any requested model cannot run in this environment.

    Rule 3 of the task-plan #8 environment plan, landed 2026-09-30. Before this, a job submitted with the
    wrong conda environment queued, started, loaded its data and only then failed at the first cell -- after
    minutes to hours of wall clock, and on the cluster with a log nobody reads until the morning. The check
    costs milliseconds: an unknown key, a backend whose interpreter or import or weights are wrong, each
    reported together rather than one per attempt, and each naming the environment to activate.

    Built-in models (the GP family, TabPFN-2.5, random search) are available wherever the package installs,
    so they pass trivially; only the external specs have anything to check.

    Args:
        names: Model keys the run intends to compute.

    Raises:
        ValueError: If any key is unknown or unavailable, listing every problem found.
    """
    from .pfn.external import EXTERNAL_SPECS, availability_reasons  # noqa: PLC0415 - avoids a cycle

    problems: list[str] = []
    reasons = availability_reasons()
    for name in names:
        if name not in MODEL_REGISTRY:
            problems.append(f"{name!r}: unknown model. Known: {sorted(MODEL_REGISTRY)}.")
        elif name in EXTERNAL_SPECS and reasons.get(name):
            problems.append(f"{name!r}: {reasons[name]}")
    if problems:
        raise ValueError(
            "These models cannot run in this environment:\n  - " + "\n  - ".join(problems)
        )


def build_surrogate(name: str, device: str = "cpu", **params: Any) -> Any:
    """Construct a registered surrogate, wrapped in the package's surrogate interface.

    Args:
        name: Canonical model key.
        device: Torch device string.
        **params: Model-specific constructor parameters from the config.

    Returns:
        A :class:`~pfns4neurostim.models.protocol.SurrogateAdapter` exposing
        ``fit``, ``predict_marginals``, ``sample_marginal``, ``sample_joint``
        and ``supports_joint``.

    Raises:
        KeyError: If the model key is unknown.
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Registered: {sorted(MODEL_REGISTRY)}.")
    from .protocol import SurrogateAdapter  # noqa: PLC0415 - avoid an import cycle

    spec = MODEL_REGISTRY[name]
    return SurrogateAdapter(spec.factory(device=device, **params), key=name, family=spec.family)


def model_version(name: str, params: Optional[Mapping[str, Any]] = None) -> str:
    """Return the version string logged for a model (P0.1).

    Args:
        name: Canonical model key.
        params: The model's config parameters. Only a row whose version depends on them (``ModelSpec.version_fn``,
            e.g. the finetuned checkpoint's weights hash) reads them; every other row ignores them.

    Returns:
        Version string.

    Raises:
        KeyError: If the model key is unknown.
        ValueError: If the row's version depends on its params and none were given, or they lack what it needs.
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Registered: {sorted(MODEL_REGISTRY)}.")
    spec = MODEL_REGISTRY[name]
    if spec.version_fn is None:
        return spec.version
    if params is None:
        raise ValueError(f"The version of {name!r} depends on its model params (its checkpoint): "
                         f"call model_version({name!r}, params).")
    return spec.version_fn(params)


def identity_params(name: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """The model params that belong in a cache identity: the ones that can change a result.

    A row whose version depends on its params (``ModelSpec.version_fn``) already carries the checkpoint's weights hash
    in ``model_version``, so the checkpoint *path* is dropped: the same weights on another machine keep their cached
    cells, and different weights never share one.

    Args:
        name: Canonical model key.
        params: The model's config parameters.

    Returns:
        A copy of ``params`` without the ``checkpoint`` path of a versioned-by-file row.
    """
    drop = ("checkpoint",) if name in MODEL_REGISTRY and MODEL_REGISTRY[name].version_fn is not None else ()
    return {k: v for k, v in params.items() if k not in drop}


def available_models() -> list[str]:
    """Return every registered model key, in registry order."""
    return list(MODEL_REGISTRY)
