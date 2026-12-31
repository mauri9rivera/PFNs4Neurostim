# Plan: Finetuning TabPFN-2.5 on a Synthetic Recruitment-Curve Prior

Written 2026-12-07 from the idea document (`.research_assistant/docs/ideas/tfm-finetuning-recruitment-curves.md`) and
three question sessions with the user ([decisions_2026-12-07.md](decisions_2026-12-07.md)). Navigation:
[README.md](README.md). Generator details: [generator_spec.md](generator_spec.md).

Every numeric setting below is a **proposal** until it is written into a config header (the generator was declared in Step 1). Stage 1 must be done before
Stage 2 starts. Within a stage, steps run in order unless marked *parallel*.

---

## Minimal first version

The smallest end-to-end experiment that can say yes or no to the hypothesis:

| Piece | Minimal first version | Deferred to |
|---|---|---|
| Generator | Hand-set, unit-free ranges, plain numpy, main environment; already-normalised magnitudes | Raw-magnitude mixture: Stage 3. Fitted-posterior generator: Stage 4 |
| Curve shapes | Rectified-logistic and logistic with 5 parameters, 0.5 / 0.5 (user, 2026-12-07, after Step 1) | Monotone Gaussian-process warp: generator version 2, Stage 3 Step 16 experiment 3. Two-step and non-monotone shapes: not planned |
| Recruitment moment | About 80 % inside the tested range, about 20 % outside (never saturating, or never recruited) | Widened or narrowed in Stage 3 |
| Steepness | Rise width log-uniform, saturation optional | – |
| Noise | Gamma (heteroscedastic) plus additive floor; signal-to-noise ratio drawn per curve | Noise-family mixture: Stage 3 |
| Outliers | **Off** (the axis exists with weight 0) | Stage 3 |
| Context sizes | Weighted to scarce: scarce 3–12 (50 %), task budget 13–30 (30 %), dense 31–120 (20 %) | Ablated in Stage 3 |
| Placement | Nested equispaced grid with repeats (hbMEP simulation style) + uniform random, named and weighted | Clustered around the rise: Stage 3 |
| Finetuning | **Full finetuning with L2 penalty toward the pretrained weights** | Low-rank adaptation: Stage 2 |
| Evaluation | Replay on hbMEP rat (monopolar, bipolar) and NINDS (abductor pollicis brevis, abductor digiti minimi), random design | Active designs, hierarchical Bayesian comparator: Stage 2 |

**Go / no-go rule for the minimal first version** (user, 2026-12-07). All four must hold:
1. On both hbMEP rat and NINDS, the finetuned row beats off-the-shelf TabPFN-2.5 on all-site R² **and** normalised root
   mean squared error at 5 to 12 queries. Paired over (task, repetition); median paired difference, with a bootstrap
   interval.
2. It does not lose expected log predictive density at the same snapshots (−20-nat floor, as declared 2026-12-05).
3. It stays within the pre-registered equivalence margin on the non-human-primate and spinal Bayesian-optimisation
   tasks (forgetting).
4. The prior-predictive coverage check (Step 4) was declared before any real-data result was read.

No-go → stop and write up the negative result before touching Stage 2. Partial (one dataset only) → user decision.

**Decided 2026-12-10 (user): go.** Conditions 1 and 4 hold (Step 8). Condition 3 was dropped: forgetting on the
multi-dimensional Bayesian-optimisation benchmarks is a different scientific question from recruitment-curve
reconstruction. On condition 2, the finetuned model wins or ties on ELPD on hbMEP at every snapshot; on NINDS it wins
at 25 % and 50 % of the budget and loses about 0.13 nats per trial at 75–100 %. That loss was accepted.

---

## Stage 0 — Scope and declarations (no code)

- [x] **Step 0: Research log reinstating finetuning as an exploratory arm of Hypothesis D (active reconstruction by
  Bayesian experimental design).** *Done 2026-12-07:*
  `.research_assistant/research_logs/2026-12-07_finetuning-reinstated-as-exploratory-hyp-d-arm.md`, indexed in
  `research_design.md` §4 as *[Open]*.
  - Run `[take-notes]`. The log records:
    - the reversal of the 2026-09-16 cut;
    - the "separate named row" rule;
    - the three overrides of 2026-12-05 decisions listed in [decisions_2026-12-07.md § Changes to earlier decisions](decisions_2026-12-07.md#changes-to-earlier-decisions).
  - *User action.*
- [x] **Step 1: Declare the generator ranges.** *Done 2026-12-07.*
  - Declared in `configs/generator/recruitment_prior_mvp.yaml`: every axis of [generator_spec.md](generator_spec.md),
    with weights, ranges and seeds. Its header states the blind rule: the ranges were fixed from first principles and
    the 2026-12-07 answers, and were not set or tuned from the curve statistics of hbMEP rat or NINDS. The authors had
    seen both datasets in earlier screening (Sprint #6, Step 12).
  - **Location changed from the earlier plan:** the generator is its own file, not a block inside an experiment YAML.
    - Every file in `configs/experiment/` must load through a registered loader (`tests/test_experiment_configs.py`),
      and that loader is Step 6 work.
    - A separate file also makes each Stage 3 ablation arm a committed sibling file whose diff names the arm.
    - The Step 6 experiment config refers to it by path (`generator_config:`). It is read as plain YAML, outside
      `config.py`'s group composition, so `--set` never edits a declared prior.
  - The header records who chose each value:
    - the question sessions;
    - the four Step 1 confirmations (off-range split 0.10 / 0.05 / 0.05; query trials uniform only; floor share drawn
      per curve in [0.1, 0.9]; family weights 0.4 / 0.3 / 0.3, later changed to 0.5 / 0.5 / 0 with the Gaussian-process
      warp moved to generator version 2);
    - values marked "first principles".
  - Guarded by `tests/data/test_recruitment_prior_config.py`. It checks that:
    - every mixture sums to 1;
    - every range is ordered, and log-uniform ranges are positive;
    - the session answers are pinned;
    - the context regimes tile 3–120;
    - a grid level count exists for every context size.
  - Committed **before** Step 4 runs, so the git history proves the order.

## Stage 1 — Minimal first version

- [x] **Step 2: Curve families and axes** (`data/recruitment_prior/{sampling,families,axes,noise,placement}.py`). *Done
  2026-12-07; 93 tests in `tests/data/test_recruitment_prior_{families,axes,noise,placement,compose}.py`. Conventions fixed while building it are listed in
  [generator_spec.md § Conventions fixed in Step 2](generator_spec.md#conventions-fixed-in-step-2).*
  - Rectified-logistic and logistic with 5 parameters, re-implemented in numpy from the paper's equations (Eq. 4.1.5,
    and Eq. 4.1.6 for the half-maximal intensity). Never import `hbmep` in the main environment.
  - **Not in the minimal first version** (user, 2026-12-07): the monotone Gaussian-process warp. Its family weight is 0
    in the YAML, and drawing it raises `NotImplementedError`. The family registry is built so that it is one entry in
    generator version 2 (Stage 3, Step 16, experiment 3).
  - Gamma noise on the rise above the offset, plus an additive floor that carries the baseline (no division by zero at
    offset 0). The noise scale is solved per curve for a target signal-to-noise ratio in decibels,
    the same convention as stress knob 2 (signal-to-noise degradation, channel level): `data/snr.py` for the definition,
    `data/stress.py` for the solve.
  - Placement modes: nested equispaced grid with repeats; uniform random.
  - Tests:
    - the numpy curves equal `hbmep.functional` to 1e-10 (run once in `pfns4neurostim-hbmep`, stored as a fixture);
    - the half-maximal intensity is recovered from the sampled parameters;
    - the achieved signal-to-noise ratio is within 0.5 dB of its target (median over 1,000 draws);
    - recruitment-moment shares hold for every family;
    - every axis can be switched off.
- [x] **Step 3: Generator and shards** (`data/recruitment_prior/{generator,shards}.py`). *Done 2026-12-07; 51 tests
  in `tests/data/test_recruitment_prior_{generator,shards}.py`. Single process: about 770 tasks/s written, 5.1 KiB per
  task; the manifest is streamed, so memory does not grow with the number of tasks.*
  - `sample_curve_task(config, rng)` → one `CurveTask`:
    - context x and y;
    - query x and y (noisy trials);
    - the noise-free mean on a 100-point grid;
    - the true threshold and half-maximal intensity;
    - a dict of every sampled knob value.
  - `write_shards` writes `data/synthetic-recruitment/<generator_id>/shard_*.npz` and `manifest.csv`, with one row per
    task and one column per knob. `generator_id` is the hash of the resolved generator config, so two configs can never
    share a folder.
  - Fail fast on NaN or Inf. A flat context (standard deviation, in rise units, below `store.flat_context_sd`) is
    **kept and flagged** (`flat_context_flag`), as the YAML declares; it is never silently z-scored at 1e-8 (see Step 5).
  - Curves come from `axes.sample_visible_curve`, which redraws a flat-in-range `late` or `early` mean within its
    family and case (user, 2026-12-07); `n_resampled` is a manifest column.
  - Test: same seed gives the same shards, byte for byte.
- [x] **Step 4: Prior-predictive check, declared then compared.** *Done 2026-12-07. Method declared in
  `configs/generator/prior_predictive_check_mvp.yaml` and committed (`45be815`) before any real response was read;
  run `output/bed/finetuning/prior-predictive-check/759e57389c38/` (was `output/recruitment_prior/prior_predictive_check/`, moved 2026-12-09). Reported, no range changed:*
  - *half-maximal intensity and rise width: every non-flat real task inside the central 98 % of its design-matched
    synthetic draws (hbMEP rat 180 / 180, NINDS 43 / 43);*
  - *SNR: 14 of 180 hbMEP rat tasks lie above the synthetic 99th percentile (residual SNR up to about 42 dB against a
    synthetic maximum near 26 dB); NINDS all inside;*
  - *saturated share lower than the prior's (hbMEP 25-27 % against 44 %, NINDS ADM 29 % against 53 %, APB 58 % against
    57 %); flat share higher in the prior (10-19 %) than in the recordings (0-8 %).*
  - Command: `python -m pfns4neurostim.analysis.recruitment_prior_check --config configs/generator/prior_predictive_check_mvp.yaml --data-root <data>`
  - Figure `visualization/recruitment_prior.py::prior_predictive_check`: synthetic curves against the normalised
    hbMEP rat and NINDS curves, plus histograms of the knob-level statistics (recruitment moment, rise width,
    signal-to-noise ratio, saturation share) on both.
  - **Rule (user, 2026-12-07):** the check is reported, but any range change made after it is a logged revision, and it
    turns the dataset it was compared to into an in-sample dataset for every later claim.
- [x] **Step 5: Finetuning loop** (`models/pfn/finetune/{loop,regularisers,checkpoint}.py`). *Done 2026-12-07.
  TabPFN's collator takes one task per batch, so a 16-task step is gradient accumulation (mean of per-task losses,
  one AdamW step), never padded context rows. TabPFN's own pipeline z-scores y with the context mean and standard
  deviation; the loop only clips standardised query targets to the bar support. Checkpoints are TabPFN's own file
  format plus `model_version` (12-hex weights hash) and run metadata; registry row `tabpfn_v2_5_rcft` takes
  `checkpoint:` and its `model_version(name, params)` carries the hash. Real-checkpoint GPU smoke: about 0.3 s per
  training task. On GPU a step the gradient scaler skips (inf gradient) is logged with `step_skipped = 1`.
  Wired before Step 8 (2026-12-08): `bed_reconstruction.py`, its figures and `workshop.py` pass the model params to
  `model_version`; cache identities drop the checkpoint path and keep the weights hash; `style.py` entry
  `TabPFN-2.5-RC` (solid, PFN-family derived colour, kept by the user); the plan risk 3 guard
  (`OneDimensionalTabPFNSurrogate`) refuses more than one input feature unless `forgetting_probe: true`, which is
  in the cell identity but not in `model_version`.*
  - A custom meta-training loop over many small tasks. `FinetunedTabPFNRegressor.fit` takes one (X, y) and chunks it at
    random, so it cannot be used.
  - Reuses from TabPFN 6.3.2:
    - `tabpfn.finetuning.data_util.get_preprocessed_dataset_chunks`, with `max_data_size=None` (otherwise datasets under
      2,000 rows are silently dropped);
    - `meta_dataset_collator`;
    - `TabPFNRegressor.fit_from_preprocessed` / `forward`;
    - `_compute_regression_loss` (bar-distribution cross-entropy as the base objective).
  - **Target transform off** for training and prediction: `REGRESSION_Y_PREPROCESS_TRANSFORMS = (None,)` (decided
    2026-12-05).
  - Targets are z-scored per task with the context's mean and standard deviation. **Flat-context guard:** a declared
    standard-deviation floor or target clipping, with a test, so a sub-threshold 5-point context cannot produce extreme
    z-targets.
  - Full finetuning + L2 penalty toward the pretrained weights. Proposed: learning rate in [3e-7, 1e-5], penalty weight
    0.003, AdamW, gradient clipping. All values come from the experiment config.
  - Validation on held-out synthetic tasks only. **No real task is ever used for early stopping.**
  - Each batch's loss is logged **before** its gradient step, to `train_log.csv`. Stage 3's epiplexity estimate needs
    the pre-update loss.
  - Checkpoint: `model_version` = hash of the weights, registered in `models/registry.py` as a new name.
  - Tests:
    - the transform is off;
    - the loss decreases on a 20-task synthetic set in 2 epochs (the integration baseline of `CLAUDE.md` §9);
    - the logged loss of a batch equals the loss computed before that batch's step;
    - the penalty is zero at initialisation;
    - a saved and reloaded checkpoint predicts identically.
  - **Settled before the build (user, 2026-12-07):**
    1. Flat guard: tasks with `flat_context_flag` are skipped, and the standardised query targets are clipped to the
       bar-distribution support; both counts are logged.
    2. One pass over about 100,000 tasks, no epochs (`n_passes` is a config key, 1 in production; the 20-task test
       uses more passes).
    3. Learning rate: one value per run from the config; the 3e-7 / 1e-6 / 1e-5 sweep is Step 7, chosen on held-out
       synthetic validation only.
    4. Checkpoint: the best on synthetic validation (seed 43), evaluated at a declared interval, plus the final one.
    5. Estimators: 2 for training and 2 for validation; the registered finetuned row predicts with 1, as the
       off-the-shelf `tabpfn_v2_5` row does.
    6. L2 penalty toward the pretrained weights 0.003; AdamW weight decay 0.
    7. 16 tasks per step, padded to the longest context; gradient clipping at norm 1.0.
    8. Unit tests use a tiny randomly initialised TabPFN stand-in; one slow test uses the real checkpoint.
- [x] **Step 6: Command-line entry point and config** (`experiments/finetune_recruitment.py`,
  `configs/experiment/finetune_recruitment_mvp.yaml`, which names the generator file by path). *Done 2026-12-08.
  Every key is required, with no defaults in code; `learning_rate` is 1e-6 in the YAML as a placeholder for the Step 7
  sweep. Bad values (non-finite or non-positive learning rate, non-integral counts) are refused at load, before a
  model is built. Run dir `output/bed/finetuning/recruitment-prior/<generator_id>/<tag>` (was `output/recruitment_prior/finetune/`, moved 2026-12-09); its `config.yaml` is written
  with `status: started` before training and reloads as a config. `finetune` refuses shards of another generator id,
  and `--overwrite` removes the old run's checkpoints and logs first. 79 tests in
  `tests/experiments/test_finetune_recruitment{,_contract}.py`; CLI smoke with TabPFN-2.5 on GPU passed.*
  - Subcommands `generate | finetune`, wired into `__main__.py` as `python -m pfns4neurostim finetune_recruitment`.
  - The experiment's own keys (`generator_config:` and the `finetune:` block) are registered with the config validator,
    so `--set` accepts them and still refuses typos. A loader is added to `tests/test_experiment_configs.py`'s dispatch.
  - The resolved config is dumped to the run directory with the generator id and the base `model_version`.
  - One-line commands only.
- [x] **Step 7: Synthetic sanity run.** *Done 2026-12-09; checkpoint `lr_1.0e-5/best.ckpt`.*
  - Off-the-shelf against finetuned on held-out synthetic tasks, per context-size regime: R², threshold error,
    half-maximal-intensity error.
  - Predictive standard deviation at queried against unqueried intensities. This is the user's reason for including
    Gaussian-process draws: the model should learn to shrink its uncertainty where it has observed. The minimal first
    version has no Gaussian-process family, so this measurement is its logistic-only baseline for generator version 2.
  - Training on GPU (Mila or Narval; the user submits every job).
  - *Built 2026-12-08, not yet run; settings in [decisions_2026-12-08.md](decisions_2026-12-08.md).* A held-out test
    set of 10,002 rectified-logistic tasks (1,667 at each context size 5, 8, 10, 12, 20, 30; no beyond-range curves;
    own generator file, seed 44). Headline metrics on the noisy query observations, as Step 8 scores real data: R²,
    normalised RMSE (Step 8's normaliser: range of the true mean curve) and expected log predictive density. Secondary:
    error against the true curve, and threshold and half-max errors read at the true curve's offset + 10 % / 50 % of
    its rise. **No pre-declared margin:** the output is a table with bootstrap CIs; the decisive comparison is TOST
    against a population-based hierarchical prior on the BED datasets. Code: `evaluation/recruitment_test.py`, the
    `evaluate` subcommand, the `test` shard split; jobs: `bash scripts/submit_recruitment_step7.sh` (generate, then
    one finetune per learning rate, then evaluate; about 9 h and 95 min per learning rate).
  - *First Narval run 2026-12-09:* all three finetune runs finished (about 6 h each; best synthetic validation loss
    0.422 at 1.0e-5, against 0.658 untouched); the three evaluations failed in the summary on a test curve that is
    flat over its query points. `r2_true` now excludes such tasks (`evaluate.flat_signal_tolerance`), and the per-task
    table is written first. Details: the 2026-12-09 addendum of [decisions_2026-12-08.md](decisions_2026-12-08.md).
- [x] **Step 8: Real-data replay.** *Done 2026-12-09 (random and max-variance designs).* At 5–12 queries, median
  paired gain over TabPFN-2.5: R² +0.047 to +0.073 and nRMSE 0.014 to 0.050 lower on all four datasets, bootstrap
  intervals clear of zero. Runs: `output/bed/finetuning/bed-reconstruction/`.
  - Run `bed_reconstruction` with the new model name added to the four configs `bed_reconstruction_{hbmep_monopolar,
    hbmep_bipolar,ninds_apb,ninds_adm}.yaml`, random design.
  - The existing rows come from the cell cache, so only the new row runs.
  - Metrics: all-site R² and normalised root mean squared error at 5, 8, 10, 12, 20 and 30 queries; queries to τ
    (Experiment E2: queries until R² ≥ τ); expected log predictive density at 25 / 50 / 75 / 100 % of the budget.
- ~~Former Step 9: Forgetting check~~ and ~~former Step 10: Go / no-go~~: **removed 2026-12-10 (user); the numbers are reused below.** The forgetting check
  asks a different question (behaviour on multi-dimensional BO tasks), and the go was decided directly (see the rule
  above).

*Steps 9 and 10 added 2026-12-10 (user). They run in this order: Step 9 changes only the loss and is one config key;
Step 10 needs a new generator family, built while Step 9 trains, and trains with Step 9's chosen loss. Both compare
against the Step 7 checkpoint at the same compute (100,000 tasks), and both select on synthetic data only.*

- [x] **Step 9: Add a CRPS term to the finetuning loss.** *Closed 2026-12-13: α = 0 chosen; the α = 1 arm is retired (user).*
  - Loss = (1 − α) · CE + α · c · CRPS, both from TabPFN's `_compute_regression_loss` (`crps_loss_weight`; CRPS is
    computed on the bar CDF, weighted by bar width). Both terms are proper scoring rules, so the loss stays proper.
  - No per-point weights, and none derived from the true curve parameters (user, 2026-12-10): they would make the
    loss improper and complicate finetuning.
  - c puts the two terms on one scale: the ratio of the CE to the CRPS gradient norm at the pretrained weights,
    measured on a fixed set of training tasks and written into the config header before training. With it, α trades
    the terms without changing the overall step size, so `learning_rate: 1.0e-5` carries over.
  - Arms: α = 0 (the Step 7 checkpoint, no new run), 0.5 and 1. Each arm keeps its best checkpoint by its own
    validation loss.
  - Evaluation: add interval coverage (50 % and 90 %) and CRPS to `evaluation/recruitment_test.py`, then the Step 7
    test set. Choose α on ELPD, with 90 % coverage within a band declared before the runs. Replay the chosen arm on
    the Step 8 datasets.
  - **Selection rule, declared 2026-12-10 (user) before any arm's coverage was seen** (no arm, α = 0 included, had
    been scored for coverage; the Step 7 evaluation predates the metric):
    1. An arm is eligible when its `cover_90` on the synthetic test set, pooled over all context sizes
       (`context_size = all` in `evaluate/summary.csv`, mean over tasks), lies in **[0.85, 0.95]**.
    2. Among eligible arms, the one with the highest mean ELPD (same pooled row) is chosen.
    3. If no arm is eligible, the arm whose `cover_90` is closest to 0.90 is kept, and the rule is reported as failed.
    4. `cover_50`, CRPS and the per-context-size coverages are reported next to the choice but do not decide it.
  - *Result 2026-12-11 (α = 0 and 0.5; α = 1 held back by the user pending these).* Narval jobs 11985897 (finetune
    `crps_0.5`, 6 h 09), 11985924 and 12047994 (evaluations; the α = 0 re-score replaced its Step 7 `evaluate/`, kept in
    `output/.pull_backup/2026-12-11_step7_evaluate/`). Pooled over the 10,002 test tasks:
    | α | cover_90 | cover_50 | ELPD (95 % CI) | CRPS / range | median R² |
    |---|---|---|---|---|---|
    | 0 (`lr_1.0e-5`) | 0.890 | 0.489 | 0.582 (0.566–0.599) | 0.1178 | 0.747 |
    | 0.5 (`crps_0.5`) | 0.888 | 0.485 | 0.579 (0.563–0.595) | 0.1178 | 0.746 |
    Both arms are eligible (cover_90 0.884–0.895 at every context size). Paired per task, α = 0.5 − α = 0 is
    −0.0034 nats ELPD (bootstrap 95 % CI −0.0040 to −0.0028) and 0.0000 CRPS. **Under the rule, α = 0 is chosen** among the
    two arms run; the CRPS term at α = 0.5 changed neither calibration nor CRPS.
  - *Closed 2026-12-13 (user):* the α = 1 arm is retired, not run. α = 0 is the Step 7 `lr_1.0e-5` checkpoint, already
    replayed in Step 8, so the replay of the chosen arm needs no new run. Step 10's warp weight 0 is this checkpoint.
  - *Built 2026-12-10, not yet run on the cluster.* Loop: `objective`, `batch_loss_terms` and `measure_loss_scale` in
    `models/pfn/finetune/loop.py`; both terms in the train and validation logs (`ce`, `crps`). Config keys
    `finetune.crps_alpha`, `crps_scale`, `loss_scale_steps`; a CRPS run with `crps_scale: null` is refused. Evaluation:
    `crps_norm` and `cover_50` / `cover_90` (`evaluate.coverage_levels`, `crps_levels`) in `evaluation/recruitment_test.py`.
    CLI: `finetune_recruitment loss-scale`.
  - *c measured 2026-12-10:* 2.317 (median over 16 steps of 16 tasks; ratio 1.71–2.67; local RTX 3060, the first 256
    training tasks, which do not depend on `n_train`). Gradient norms are 12–31 for CE and 7–12 for CRPS, so clipping
    at 1.0 acts on every step: the step length is set by the clip, and c sets the mix of the two directions.
  - Jobs: `bash scripts/submit_recruitment_step9.sh` (`RECRUITMENT_SWEEP=crps`): two finetunes (about 6 h each) and three
    evaluations, including a re-score of `lr_1.0e-5` with the new metrics (about 17 GPU-hours).
- [ ] **Step 10: Monotone GP-warp generator (generator version 2).** Brought forward from Stage 3 Step 16
  experiment 3.
  - Implement the monotone Gaussian-process warp family in `families.py` ([generator_spec.md, Axis 1](generator_spec.md#axis-1-shape-family)),
    with its tests: curves non-decreasing, half-maximal intensity kept exactly.
  - A warp of the logistic, not free GP draws: the curves keep a monotone rise and a plateau, so the two shape
    families do not pull the model toward incompatible shapes. With scarce context, a mixture prior widens and
    flattens the predictive in proportion to the warp's weight; that dilution is the cost being measured.
  - Arms: warp weight 0 (Step 9's winner), small (0.2–0.3) and large (about 0.5), same compute, same loss.
  - Success: the 5–12-query gain of Step 8 survives; the late-budget ELPD loss on NINDS (about −0.13 nats per trial
    at 75–100 %) closes; the predictive standard deviation shrinks more at queried than at unqueried intensities
    than in Step 7's logistic-only baseline.
  - *Built 2026-12-13.* `gp_warp` in `families.py`: a logistic-4 on the warped axis `u(x) = s + (C(x) − C(s)) / C'(s)`,
    with `C` the cumulative integral of `softplus(f)`, `f` one squared-exponential GP draw (lengthscale log-uniform
    [0.05, 0.5]) on 256 knots over the tested range, extended linearly beyond it. Monotone by construction; s50 exact;
    the 10–90 % rise width is solved exactly (not only the slope at s rescaled); the GP seed `warp_seed` is a manifest
    knob; the draw runs BLAS single-threaded so its bytes do not depend on the thread count. The mvp and test generators,
    their ids and draws are unchanged (pinned in tests). 38 new tests (`tests/data/test_recruitment_prior_gp_warp.py`).
  - *GP amplitude 2.0 (user, 2026-12-13), chosen from synthetic shapes only.* Share of in-range warp curves whose largest
    gap from the matched logistic-4 (same s50 and width) exceeds 0.10 h: 1 % at amplitude 0.5, 12 % at 1.0, 31 % at 2.0
    (median gap 0.045 h). At 1.0 a null result would say little about the family.
  - Arms: `configs/generator/recruitment_prior_warp025.yaml` (`62d5a3ce5b07`, weights 0.375 / 0.375 / 0.25) and
    `_warp050.yaml` (`a47c349514c4`, 0.25 / 0.25 / 0.5); overlays `configs/experiment/finetuning/
    finetune_recruitment_warp0{25,50}.yaml` (lr 1.0e-5, crps_alpha 0, test set unchanged). Trained locally.
  - Known gap: `generate` stops with `FileExistsError` on the shared test split once it exists (train and validation are
    complete by then); it should skip a complete split whose recorded config matches. The Step 8 replay of a warp
    checkpoint needs the BED overlays to name it (they point at `lr_1.0e-5/best.ckpt`).

## Stage 2 — Second arm and stronger comparators (after a "go")

- [ ] **Step 11: Low-rank adaptation** (`models/pfn/finetune/lora.py`).
  - Adapters on the item-attention query, key and value and the output projection (raw tensors `_w_qkv`, `_w_out`,
    via `torch.nn.utils.parametrize`), and on `mlp.linear1/2` of about the last 6 layers, plus the decoder.
  - Rank 4–8.
  - Legacy defects not to carry over: an empty checkpoint saved after fit; checkpoint resume failing; the `.mlp.` pattern
    also matching `encoder.5.mlp`; an adapter initialisation 5–7× that of the parameter-efficient finetuning library (Hugging Face PEFT).
  - Tests: only the adapter weights receive gradients; merging is exact.
  - *Built 2026-12-13, not yet run.* `models/pfn/finetune/lora.py`: 26 adapters (item-attention `_w_qkv` / `_w_out` and
    `mlp.linear1/2` in layers 12–17 of 18, plus `decoder_dict.standard.0/.2`), matched by anchored paths and checked
    against the expected set (`encoder.5.mlp` is never adapted); rank 8, α 8 (scaling 1), no dropout; PEFT
    initialisation (A kaiming-uniform a = √5 on [r, in], B = 0; the legacy defect stored A as [in, r], 4.9–6.9× too
    wide). 158,272 trainable parameters (1.55 %). L2-SP 0.003 on the effective weights (Σ‖sBA‖², the full arm's
    Σ‖θ − θ₀‖² exactly), AdamW weight decay 0. Checkpoints hold the merged weights plus the adapters, so
    `tabpfn_v2_5_rcft` serves them unchanged (its version string for full checkpoints is byte-identical). Config:
    top-level `lora:` key (`null` = full; the contract test fixes the `finetune:` block's fields), overlay
    `configs/experiment/finetuning/finetune_recruitment_lora.yaml`.
  - Resume (`--resume`, `resume.state` after every interval validation) for both arms; the full arm had none. Resumed and
    uninterrupted runs give identical weights and logs on CPU (not proven on GPU, where AMP may break bit-equality). The
    full path is unchanged: same best and final weights hashes and log digests before and after the edits.
  - Local smoke (29 steps): 0.76× the full arm's step time, 197 vs 513 MiB GPU memory; about 4.7 h projected on Narval.
  - *Learning rate open (user).* Proposed sweep 1.0e-4 / 3.0e-4 / 1.0e-3, chosen on synthetic validation only, as in
    Step 7 (1.0e-4 moves the effective weights about as fast as the full arm's 1.0e-5).
- [ ] **Step 12: Same evaluation as Steps 7–8**, now with three rows: off-the-shelf, full + L2 penalty, low-rank
  adaptation.
- [ ] **Step 13: Active designs and the hierarchical Bayesian comparator.**
  - Replay the finetuned rows on each model's declared best own design.
  - *Done 2026-12-13 (active designs).* TabPFN-2.5-RC (`lr_1.0e-5`) now drives three designs on all four datasets:
    `max_variance_rcft` (2026-12-09), `max_entropy_rcft` and `eig_rcft` (EIG, K = 32 strata, fantasy refit with the
    finetuned weights). IMSE and EPIG are not run for the RC row (user, 2026-12-10). Computed locally on the RTX 3060
    (2026-12-10 to 12-13), 0 failed cells; the finetuning BED runs under `output/bed/finetuning/bed-reconstruction/`
    were assembled from the cache (hbMEP: 17,760 cells each). Figures: *Active designs with TabPFN-2.5-RC*, one per
    criterion (max-variance, EIG, max-entropy; `configs/paper/finetuned_tabpfn_real_replay.yaml`). Paired statistics
    on these designs are not run yet.
  - *Hierarchical Bayesian row built 2026-12-13* (`hbmep_bayes_rectified_logistic`, `models/baselines/hbmep_bayes.py`):
    hbMEP StandardHB rectified-logistic + Gamma, NUTS at the paper's real-data settings (4 chains × 4000 warmup / 4000
    samples, thinning 4, target accept 0.8). A joint transductive row: one fit per (random design, rep, ELPD snapshot t)
    over all 96 tasks of a condition, scored into `tables/elpd.csv` (group `same`) and `tables/joint_*.csv`, never into
    the per-task tables (no AUC, no E2). Response scale C = median over tasks of each task's largest observed response
    (causal; replaces the 2026-12-06 constant 1.494). Divergences are counted over every transition (NumPyro records them
    only at kept draws). Existing cells stay cache hits (12,960 hits, identical tables).
  - *Convergence and t = 5 (user, 2026-12-13), decided after the declared-settings smoke, before any comparison with
    another model was read.* At t = 5 the posterior did not converge (max split R-hat 3.22, min bulk ESS 2.2; 29 of 96
    tasks with scored R-hat(µ) > 1.01); from t = 10 the scored quantities were nearly converged (worst task 1.03). The row
    is fitted from 10 queries (`min_queries: 10`): t = 10, 15, 20, 15 fits per condition. Convergence is judged per task
    on the scored quantities (`hb_scored_converged`: split R-hat of the predictive mean at every scored site and of the
    log density at every held-out trial ≤ 1.01). The all-parameter flag (R-hat ≤ 1.01, ESS ≥ 400, 0 divergences) is
    still recorded and reported but does not decide; no fit or task is dropped.
  - Local CPU portfolio: 4 lanes × 4 chains, about 1.1 GB each; starts after the Step 10 trainings finish.
  - Add the hbMEP hierarchical Bayesian transductive fit (idea document, "Bayesian hbMEP baseline") to the expected log
    predictive density comparison.

## Stage 3 — Epiplexity ablations of the generator

Goal: rank generator design choices by the structural information they give the model, so that the prior is built from
the choices that measurably help. User's example hypothesis: *curves with diverse recruitment moments carry more
learnable structure than curves that differ only in their budget.*

- [ ] **Step 14: Epiplexity estimator** (`analysis/epiplexity.py`).
  - Prequential estimate from one fixed-compute finetuning run: the area between the logged training-loss curve and its
    final value (user choice, 2026-12-07).
  - **Before implementing, confirm the exact estimator** against Finzi, Qiu, Jiang, Izmailov, Kolter and Wilson 2026
    (arXiv 2601.03220, Section 4). Record the equation number in the docstring.
  - Test: on a generator with all axes switched off (one fixed curve), the estimate is about 0.
- [ ] **Step 15: Fixed-compute ablation protocol.**
  - Every arm uses the same number of optimiser steps, tasks per step and seed set, and changes **one** generator axis
    from its minimal-first-version setting.
  - **Single pass:** every task is seen once (no epochs); shards are generated large enough for the whole run, and the
    logged loss is the pre-update loss (Step 5). Since every arm starts from the pretrained weights, the estimate
    measures structure new relative to TabPFN-2.5.
  - Per arm, record:
    - the epiplexity estimate;
    - the final synthetic validation loss;
    - the real-data gain at 5–12 queries (Step 8 metrics).
  - Pre-register the reading: whether higher epiplexity predicts higher real-data gain (rank correlation across arms).
- [ ] **Step 16: The four ablations, in this order** (user, 2026-12-07):
  1. **Recruitment moment:** narrow (all inside the range, centred) / minimal-first-version (80 / 20) / wide (uniform
     over an extended range).
  2. **Context-size mix:** scarce-only / minimal-first-version weights / uniform 3–120. This is the control for the
     user's hypothesis.
  3. **Shape-family mix, generator version 2: does the Gaussian-process warp add value?** (user, 2026-12-07) *Moved to Step 10 on 2026-12-10.*
     - Implement the monotone Gaussian-process warp family in `families.py` (spec: [generator_spec.md, Axis 1](generator_spec.md#axis-1-shape-family)),
       with its tests: curves non-decreasing, and the sampled half-maximal intensity kept exactly.
     - Arms: the minimal first version (logistic only) / logistic + Gaussian-process warp / each logistic family alone.
     - Read-outs: real-data gain at 5–12 queries, and the shrinkage of the predictive standard deviation at queried
       intensities (Step 7).
  4. **Noise level and placement:** signal-to-noise range narrow and wide; grid-only, random-only and with the clustered
     mode added.
  - Later axes on the same protocol: the raw-magnitude mixture and outliers.
- [ ] **Step 17: Prior revision.** Rebuild the generator from the axes that won (a logged revision), retrain with the
  winning arm (full or low-rank adaptation), and repeat Steps 8–9.

## Stage 4 — Fitted-posterior generator (the idea document's original generator)

- [ ] **Step 18: Posterior-predictive generator in the hbMEP environment.**
  - Draw new curves from the hierarchical posterior's population parameters, as the paper does. Written to
    `data/synthetic-hbMEP/` in the same shard and manifest format as Step 3, so the finetuning loop is unchanged.
  - The 2026-12-05 in-sample rule applies here: generator fitted to a dataset, evaluated on it, disclosed.
  - Then the subject-fold version (50 % of subjects fit the generator, the other half are evaluated, swapped).
- [ ] **Step 19: Mixture of the hand-set and fitted generators** as one more Stage 3 axis.

---

## Risks (from the idea document, updated)

1. **Little headroom at the final budget.** The case rests on 5–12 queries; at 20–30 queries TabPFN-2.5 already ties or
   leads.
2. **Synthetic-to-real gap.** Gamma noise and parametric shapes may fit rat spinal cord stimulation better than human
   transcranial magnetic stimulation. The prior-predictive check (Step 4) measures this, and the blind rule keeps it
   honest.
3. **Forgetting.** A one-dimensional curve model must never be a reconstruction or deployment row on two- or
   three-dimensional tasks. Enforced in the registry: the model refuses inputs with more than one feature, unless the
   run sets `forgetting_probe: true`; no planned run does since the forgetting check was removed (2026-12-10).
4. **Epiplexity is a measure of information, not a guarantee of transfer** (the paper's own caveat). Step 15
   pre-registers the test of whether it predicts real gain.
5. **Cost.** About 3–5 days to a trustworthy engine (Steps 2–6), plus GPU time on the cluster.
