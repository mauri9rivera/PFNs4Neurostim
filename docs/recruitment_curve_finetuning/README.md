# Finetuning TabPFN-2.5 on a Synthetic Recruitment-Curve Prior

Branch: `exp/tfm-recruitment-curve-finetuning` (created 2026-12-07 from `main` @ `85188b0`).
Status: **Planning complete, no code yet.** Exploratory arm of *Hypothesis D: active reconstruction by Bayesian
experimental design*. Finetuning was cut from the research design on 2026-09-16. It was reinstated for this arm by the
research log of 2026-12-07 ([plan](plan.md), *Step 0*, done):
`.research_assistant/research_logs/2026-12-07_finetuning-reinstated-as-exploratory-hyp-d-arm.md`.

This folder is the map for everything this branch adds. Start here, then read the file that matches your question.

## Where to look

| You want to know… | Read |
|---|---|
| What is being tested, and why | [The hypothesis in one paragraph](#the-hypothesis-in-one-paragraph), below |
| What to build, in what order, and when to stop | [plan.md](plan.md): steps, the minimal first version, gates |
| How the synthetic recruitment curves are drawn | [generator_spec.md](generator_spec.md): every generator axis, its proposed range and its switch |
| How design choices will be ranked by epiplexity | [generator_spec.md § Epiplexity hooks](generator_spec.md#epiplexity-hooks) and [plan.md, Stage 3](plan.md#stage-3--epiplexity-ablations-of-the-generator) |
| Why a setting is what it is (who decided what, when) | [decisions_2026-12-07.md](decisions_2026-12-07.md): the three question sessions, verbatim answers; [decisions_2026-12-08.md](decisions_2026-12-08.md): the Step 7 test set, metrics and the no-margin decision |
| Where each new file will live | [Module map](#module-map-planned), below |
| The original idea, evidence tables and literature | `.research_assistant/docs/ideas/tfm-finetuning-recruitment-curves.md` (main checkout; gitignored) |

## The hypothesis in one paragraph

Off-the-shelf TabPFN-2.5 trails the parametric recruitment-curve fits (the hbMEP rectified-logistic fitted by maximum
likelihood, and the Gaussian process with marginal-likelihood hyperparameters) on curve reconstruction at small budgets,
5 to 12 queries:
- hbMEP rat spinal cord stimulation, 8 queries: R² 0.683 against 0.742;
- NINDS transcranial magnetic stimulation, abductor pollicis brevis, 5 queries: normalised root mean squared error 0.242
  against 0.185.

The hierarchical Bayesian hbMEP fit also beats it on expected log predictive density (+0.31 nats per held-out trial, one
repetition). **Claim under test:** finetuning TabPFN-2.5 on many synthetic one-dimensional recruitment curves closes
that small-budget gap on real datasets whose curves were never used to set the generator, without hurting its other
tasks. The finetuned model is always a **separate, named row**. The off-the-shelf TabPFN-2.5 stays the headline row.

## The minimal first version, in one line

Hand-set, unit-free generator in plain numpy (main environment) → **full finetuning with an L2 penalty toward the
pretrained weights** → replay on the existing hbMEP rat and NINDS reconstruction tasks plus forgetting checks →
go / no-go. Then low-rank adaptation, the epiplexity ablations, and the fitted-posterior generator. Details:
[plan.md § Minimal first version](plan.md#minimal-first-version).

## Module map (planned)

Built so far: the declared config `configs/generator/recruitment_prior_mvp.yaml` (Step 1), and
`data/recruitment_prior/{sampling,families,axes,noise,placement}.py` with `tests/data/test_recruitment_prior_*.py`, the
hbMEP parity fixture `tests/data/fixtures/hbmep_functional_parity.npz` and its script
`scripts/make_hbmep_parity_fixture.py` (Step 2), and `generator.py` / `shards.py` (Step 3). Everything else is planned. Paths follow the package layout of `CLAUDE.md` §5. Each step of [plan.md](plan.md) names the
files it creates.

```
src/pfns4neurostim/
├── data/recruitment_prior/              ← the synthetic generator (main environment, numpy only)
│   ├── __init__.py                      ← public interface: RecruitmentPriorConfig, sample_curve_task, write_shards
│   ├── families.py                      ← curve shapes: rectified-logistic, logistic with 5 parameters (Gaussian-process warp: version 2)
│   ├── sampling.py                      ← shared primitives: draw an option by weight, uniform / log-uniform draws, fail-fast checks
│   ├── axes.py                          ← one sampler per named generator axis (recruitment moment, steepness, noise, context size, placement, …)
│   ├── noise.py                         ← Gamma noise with additive floor; solve noise scale for a target signal-to-noise ratio (decibels)
│   ├── placement.py                     ← intensity placement modes: nested equispaced grid with repeats, uniform random (clustered: later)
│   ├── generator.py                     ← composes the axes into one CurveTask; records every sampled knob value
│   └── shards.py                        ← writes data/synthetic-recruitment/<generator_id>/ shards + manifest.csv
├── models/pfn/finetune/                 ← the finetuning engine
│   ├── loop.py                          ← custom meta-training loop over many small curve tasks (TabPFN's own fit() cannot)
│   ├── regularisers.py                  ← L2 penalty toward the pretrained weights ("L2-SP")
│   ├── checkpoint.py                    ← save / load / hash → model_version for the cell cache
│   └── lora.py                          ← low-rank adapters (Stage 2 only)
├── analysis/epiplexity.py               ← prequential epiplexity estimate from a logged training-loss curve (Stage 3)
├── experiments/finetune_recruitment.py  ← command-line entry: generate | finetune | epiplexity
└── visualization/recruitment_prior.py   ← prior-predictive check figure, training curves, epiplexity-vs-gain figure

configs/
├── generator/recruitment_prior_mvp.yaml          ← DECLARED 2026-12-07 (Step 1): every generator axis, weights, ranges,
│                                                    blind-rule header; one sibling file per Stage 3 ablation arm
└── experiment/finetune_recruitment_mvp.yaml      ← `generator_config:` path + `finetune:` block + the evaluation hand-off

tests/data/recruitment_prior/  tests/models/pfn/finetune/   ← mirror the package
```

The finetuned checkpoint enters the existing pipeline through `models/registry.py` (a new name, e.g.
`tabpfn_v2_5_rcft`, whose `model_version` is the hash of the weights). It is evaluated by the existing runner
`python -m pfns4neurostim bed_reconstruction`. No new evaluation code is needed for the reconstruction metrics.

## Glossary (names used in this folder)

| Term | Meaning |
|---|---|
| TabPFN-2.5 / tabular foundation model (TFM) | Tabular Prior-data Fitted Network, version 2.5: a tabular foundation model that predicts by in-context learning, pretrained on synthetic tables |
| hbMEP | Hierarchical Bayesian estimation of motor-evoked potential recruitment curves: the paper (Tyagi et al. 2025, Brain Stimulation) and its library (`libs/hbmep` @ v0.9.0); also names its rat spinal cord stimulation dataset |
| NINDS | National Institute of Neurological Disorders and Stroke; here, its human transcranial magnetic stimulation dataset |
| Recruitment curve | Mean evoked response (e.g. motor-evoked potential amplitude) as a function of stimulus intensity on one channel |
| Recruitment moment | Where on the normalised intensity axis the curve rises: its threshold and its half-maximal intensity |
| Half-maximal intensity | Intensity at which the mean response is offset + half the rise (hbMEP Eq. 4.1.6; "S50" in the paper) |
| Rectified-logistic | hbMEP's best curve: flat at the offset below threshold, then a logistic rise (paper Eq. 4.1.5) |
| Logistic with 5 parameters | Asymmetric sigmoid; with its asymmetry fixed at 1 it is the logistic with 4 parameters (Boltzmann form) |
| Context / query | The observed (intensity, response) trials the model conditions on / the intensities it predicts at |
| Context-size regime | Scarce (3–12 trials), task budget (13–30), dense (31–120) |
| Placement mode | How the context intensities are laid out: nested equispaced grid with repeats, or uniform random |
| L2-SP | L2 penalty pulling finetuned weights toward the pretrained starting point (Real-TabPFN recipe) |
| Low-rank adaptation (LoRA) | Trainable low-rank updates added to frozen weight matrices |
| Epiplexity | Structural information a computationally bounded learner can extract from data (Finzi et al. 2026, arXiv 2601.03220); estimated from training-loss curves |
| Prequential estimate | Epiplexity read off one training run: the area between the training-loss curve and its final value (exact estimator to be confirmed against the paper's Section 4) |
| Expected log predictive density | Mean log density of held-out trials under the model's predictive distribution, floored at −20 nats (declared 2026-12-05) |
| Forgetting | Loss of performance on tasks outside the finetuning prior: the non-human-primate and spinal Bayesian-optimisation benchmarks |
| hbMEP rat / NINDS | The two one-dimensional reconstruction datasets: hbMEP rat spinal cord stimulation (96 + 96 tasks, budget 20) and NINDS human transcranial magnetic stimulation (abductor pollicis brevis and abductor digiti minimi runs, budget 30); configs `configs/experiment/bed_reconstruction_{hbmep_monopolar,hbmep_bipolar,ninds_apb,ninds_adm}.yaml` |
