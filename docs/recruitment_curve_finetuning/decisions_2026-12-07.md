# Decisions of 2026-12-07: Three Question Sessions on the Recruitment-Curve Generator

Three sessions of five questions each, asked on 2026-12-07 to define the synthetic generator and the minimal first
version. User answers are quoted verbatim where they were typed rather than picked. Navigation: [README.md](README.md).
These decisions are applied in [generator_spec.md](generator_spec.md) and [plan.md](plan.md). They become binding when a
research log records them (plan Step 0).

## Session 1 — Curve shape and recruitment moment

| # | Question | Answer |
|---|---|---|
| 1 | Which curve shape families? | Rectified-logistic, logistic with 5 parameters, and "monotone gaussian-process draws so that the TFM learns to decrease its predicted uncertainty at queried points (if possible)". Not chosen: logistic with 4 parameters on its own, rectified-linear, two-step curves, non-monotone curves. *Applied as* a Gaussian-process warp of the intensity axis under a logistic backbone, so the recruitment-moment and steepness axes still control this family (design review, same day; [generator_spec.md, Axis 1](generator_spec.md#axis-1-shape-family)) |
| 2 | Where does the recruitment moment fall on [0, 1]? | "inside the range mostly (~80%), but some outside/before so that they depict recruitment curves that either never saturate or aren't targeted" |
| 3 | Steepness and saturation? | Log-uniform rise width (step-like to nearly linear); saturation optional |
| 4 | Where do the parameter ranges come from in the minimal first version? | Hand-set, unit-free ranges in plain numpy (main environment). The fitted hierarchical posterior becomes a later stage |
| 5 | One- or two-dimensional inputs? | One-dimensional only (intensity). The finetuned model is barred from two- and three-dimensional tasks |

## Session 2 — Data regime: magnitudes, noise, budgets, placement

| # | Question | Answer |
|---|---|---|
| 1 | How do response magnitudes vary? | "MVP should be generated already normalised, but we'll keep both as named mixture as future target for epiplexity ablation" |
| 2 | Noise family and signal-to-noise range? | hbMEP Gamma noise plus an additive floor; signal-to-noise ratio log-uniform over about −3 to 20 decibels |
| 3 | Outliers? | None in the first version (the axis exists with weight 0) |
| 4 | Context sizes? | Weighted to scarce: scarce 3–12 (about 50 %), task budget 13–30 (about 30 %), dense 31–120 (about 20 %) |
| 5 | Placement of the context intensities? | First answer: "unsure about this one... how does the hbMEP generator implement this?". The hbMEP library and paper code were checked (equispaced grid over the full range, nested subsets for fewer pulses, 1–8 repeats; details in [generator_spec.md, Axis 8](generator_spec.md#axis-8-placement-of-the-context-intensities)). Asked again, the answer was **two named, weighted modes: hbMEP-style nested equispaced grid with repeats, and uniform random**. The clustered-around-the-rise mode is added later for the epiplexity ablation |

## Session 3 — Epiplexity, minimal first version, evaluation

| # | Question | Answer |
|---|---|---|
| 1 | Arm order for the minimal first version? | Full finetuning with an L2 penalty toward the pretrained weights first, then low-rank adaptation |
| 2 | Which datasets may be looked at while setting the ranges? | First answer: "Since data is preprocessed (normalized), aren't we already 'blind to both datasets'?" Reply given: normalisation removes units, not the normalised shape statistics (threshold position, steepness, saturation share, signal-to-noise), which differ between datasets. Asked again, the answer was **neither dataset: declare the ranges, then check**. Ranges are fixed from first principles and these answers, and committed before any real curve is compared. A prior-predictive coverage check against hbMEP rat and NINDS is then reported. Any range change after it is a logged revision that turns that dataset in-sample |
| 3 | Which epiplexity estimate? | Prequential: the area between a fixed-compute training-loss curve and its final value (estimator to be confirmed against arXiv 2601.03220, Section 4) |
| 4 | Which axis to ablate first? | "I like those 4 experiments, but do recruitment moment first." Order: recruitment moment, then context-size mix, shape-family mix, noise level and placement |
| 5 | Go / no-go for the minimal first version? | The small-budget mean improves with no forgetting. On both hbMEP rat and NINDS the finetuned row beats off-the-shelf TabPFN-2.5 on all-site R² and normalised root mean squared error at 5–12 queries; it does not lose expected log predictive density; and it stays within the pre-registered margin on the non-human-primate and spinal Bayesian-optimisation tasks |

## Step 1 confirmations (same day)

Four open proposals were confirmed before the ranges were declared in `configs/generator/recruitment_prior_mvp.yaml`:

| # | Question | Answer |
|---|---|---|
| 1 | Split of the 20 % off-range curves (late / beyond / early)? | 0.10 / 0.05 / 0.05 |
| 2 | Where do the query trials (training targets) sit? | Uniform random only; the dense-around-the-rise mode stays at weight 0 for Stage 3 |
| 3 | How is the noise variance shared between the Gamma part and the floor? | The floor's share is drawn per curve, uniform in [0.1, 0.9] |
| 4 | Family weights and warp lengthscale? | Kept: 0.4 / 0.3 / 0.3, lengthscale log-uniform in [0.05, 0.5] |

The remaining values were declared from first principles and are marked so in the config header: the rectified-logistic
inflection range, the logistic-5 asymmetry range, the c1 / c2 ratio, the floor coefficient of variation, the floor scale
of beyond-range curves, the grid level set and repeat cap, the query count, the grid resolution, the flat-context
threshold and the seeds.

**Location.** The generator is declared in its own file, not as a block of the experiment YAML. Every file in
`configs/experiment/` must load through a registered loader, which only exists from Step 6. A separate file also makes
each ablation arm a committed sibling file.

## After Step 1: logistic families only in the minimal first version (same day)

Before any generator code or real-data comparison, the user removed the monotone Gaussian-process warp from the minimal
first version: "the MVP generator starts with only the logistic curves family; we'll add the GP as family in a
subsequent version, to evaluate whether adding GP to this finetuned TFM adds value for recruitment curve
modelization". Asked how to reweight, the answer was **rectified-logistic / logistic with 5 parameters = 0.5 / 0.5**,
with the Gaussian-process warp kept in the YAML at weight 0. It returns as generator version 2 (plan Stage 3, Step 16,
experiment 3). This supersedes Step 1 confirmation 4 (0.4 / 0.3 / 0.3); the warp lengthscale range stays declared.

## Step 2 review: flat-in-range curves (same day)

Composing the Step 2 modules on the declared config, 3.7 % of 20,000 draws had a mean flat on [0, 1] (mostly
rectified-logistic `late` curves whose threshold lands above 1, and `early` curves on their plateau), which the noise
solve cannot handle. Offered floor-only noise, resampling, or a signal-to-noise ratio referenced to the full rise, the
user chose **resample the curve**. It is redrawn within its family and recruitment-moment case, so the declared weights
hold; `late` and `early` draws shift toward a visible rise ([generator_spec.md § Conventions fixed in Step 2](generator_spec.md#conventions-fixed-in-step-2)).

## Step 5: finetuning-loop settings (same day)

Asked before the loop was built, the user settled: skip generator-flagged flat contexts **and** clip standardised
query targets to the bar-distribution support, logging both counts; **one pass** over about 100,000 tasks, no epochs;
the learning rate is one config value per run, its 3e-7 / 1e-6 / 1e-5 sweep is Step 7 and is chosen on held-out
synthetic validation only; keep the **best checkpoint on synthetic validation** (seed 43) at a declared interval, plus
the final one; **2 estimators** to train and validate, while the registered finetuned row predicts with **1**, matching
the off-the-shelf `tabpfn_v2_5` row (the TabPFN finetuner's defaults of 2 / 2 / 8 were asked about and kept only for
training and validation); L2 penalty toward the pretrained weights **0.003**, AdamW weight decay **0**; **16 tasks per
step**, padded to the longest context, gradient clipping at norm **1.0**; unit tests on a tiny randomly initialised
TabPFN stand-in, plus one slow test on the real checkpoint.

## Changes to earlier decisions

These override parts of the idea document's "Decided so far" (2026-12-05) and must be recorded by the research log of
plan Step 0:

1. **Generation environment.** It was "generation runs in the hbMEP environment". Now the minimal first version
   generates in the main environment with numpy. The hbMEP-environment generator returns in Stage 4.
2. **Primary setting.** It was the "in-sample generator" (fitted to the dataset it is evaluated on). Now the minimal
   first version is **declared blind** to both evaluation datasets. The in-sample rule still governs the Stage 4
   fitted-posterior generator.
3. **Arm order.** The idea document listed low-rank adaptation as arm 1 and full finetuning as the upper bound. Now full
   finetuning with the L2 penalty comes first and is the minimal first version, and low-rank adaptation is arm 2.

Unchanged: target transform off for training and prediction; our own curated training set through a custom loop; the
finetuned model is a separate named row; −20-nat floor on expected log predictive density.
