# Generator Specification: Synthetic Recruitment-Curve Prior

Status: **declared 2026-12-07** in `configs/generator/recruitment_prior_mvp.yaml` (Step 1 of the [plan](plan.md)).
That file is the binding record; where this page and the file differ, the file wins and this page is the bug. Navigation: [README.md](README.md).
Source of each choice: [decisions_2026-12-07.md](decisions_2026-12-07.md).

## Design principles

1. **One curve = one training task.** A task holds:
   - a context of (intensity, response) trials;
   - query trials;
   - the noise-free mean on a dense grid;
   - the true recruitment parameters.
2. **Unit-free.** Intensity x lives on [0, 1], the tested range after MinMax, as in the preprocessing contract of
   `CLAUDE.md` §4. In the minimal first version the response is generated already normalised: offset and rise are
   fractions of a unit scale. Per-task z-scoring happens in the finetuning loop, as at inference.
3. **Every design choice is a named axis.** Each axis:
   - has its own sampler;
   - can be switched off (set to a fixed value);
   - takes its mixture weights from the config, never from code;
   - writes the values it sampled into the task's manifest row.

   This is what makes the epiplexity ablations ([plan.md, Stage 3](plan.md#stage-3--epiplexity-ablations-of-the-generator))
   a config change, not a code change.
4. **Declared blind.** Ranges come from first principles and the user's session answers, **not from the curve
   statistics of hbMEP rat or NINDS**. The authors have seen both datasets during earlier screening; the claim is only
   that no range was set or tuned from them. Comparisons after the config is committed are reported, and any change they
   cause is a logged revision.
5. **Numpy only, main environment.** The hbMEP equations are re-implemented, and the library is only used once, in its
   own environment, to produce a test fixture.

## Sampling order for one task

```
rng (seeded per task: seeding.rng_for(generator_id, task_index))
 1. shape family        ─┐
 2. recruitment moment   │  → noise-free mean curve μ(x) on [0, 1]
 3. steepness            │
 4. magnitude (offset, rise)
 5. noise (signal-to-noise target → Gamma + floor scales)
 6. outliers            (off in the minimal first version)
 7. context-size regime → context size n
 8. placement mode      → context intensities x_ctx (n values)
 9. query intensities   → x_qry (noisy trials, for the training loss)
10. draw y_ctx, y_qry from μ(x) and the noise model; store μ on a 100-point grid
```

## The axes

The proposed values below are for the minimal first version. "Ablation" says which Stage 3 experiment varies the axis.

### Axis 1: Shape family

| Family | Weight | Parameters (normalised units) |
|---|---|---|
| Rectified-logistic (hbMEP Eq. 4.1.5) | 0.5 | threshold a, growth b, offset g, rise h, inflection v. hbMEP's rectifier smoothing is fixed at 1e-3, as in the library |
| Logistic with 5 parameters | 0.5 | half-maximal intensity a, growth b, offset g, rise h, asymmetry v ∈ log-uniform [0.2, 5] (v = 1 is the logistic with 4 parameters) |
| Monotone Gaussian-process warp | 0.0 (generator version 2) | a logistic backbone with the sampled *s*, rise width, g and h, evaluated on a **warped intensity axis** u(x). Here u is the cumulative integral of softplus(Gaussian-process sample) (squared-exponential kernel, lengthscale log-uniform [0.05, 0.5]), with u(s) = s held fixed and the warp's slope at s rescaled to keep the sampled rise width. So the shape is free, but the recruitment moment and steepness are still set by Axes 2 and 3 |

**Which axes each family uses.** All three families take *s* (Axis 2), the rise width (Axis 3), and g and h (Axis 4).
Family-specific extras:
- the rectified-logistic adds its inflection v;
- the logistic with 5 parameters adds its asymmetry v;
- the Gaussian-process warp adds its lengthscale.

**The minimal first version uses the two logistic families only** (user, 2026-12-07, after Step 1 and before any
generator code). The Gaussian-process warp stays declared here and in the YAML at weight 0. It is added in generator
version 2 (plan Stage 3, Step 16, experiment 3) to test whether it adds value for recruitment-curve modelling.

Why the Gaussian-process family (user, 2026-12-07): it frees the model from the parametric forms, and it teaches the
model to shrink its predicted uncertainty at queried intensities. Plan Step 7 checks the second effect directly.
*Ablation:* Stage 3, experiment 3.

### Axis 2: Recruitment moment

Where the curve rises on [0, 1]. Each curve is parameterised by its half-maximal intensity *s* (hbMEP Eq. 4.1.6 for the
rectified-logistic; the parameter *a* for the logistic with 5 parameters; the backbone's *s*, a fixed point of the warp, for
the Gaussian-process family),
and its threshold follows from *s* and the steepness.

| Case | Weight | Draw | What it depicts |
|---|---|---|---|
| In range | 0.80 | s ~ Uniform[0.1, 0.9] | full rise visible |
| Late: rise starts in range, never saturates | 0.10 | s ~ Uniform[0.9, 1.3] | saturation never reached in the tested range |
| Beyond: never recruited | 0.05 | threshold ~ Uniform[1.0, 1.5] | flat, noise-only curve (the channel is not targeted) |
| Early: already recruited at the lowest intensity | 0.05 | s ~ Uniform[−0.3, 0.1] | starts on the rise or the plateau |

User's answer: about 80 % inside, some outside, "that either never saturate or aren't targeted". The split of the 20 %
into late / beyond / early was confirmed in Step 1 (user, 2026-12-07). *Ablation:* Stage 3, experiment 1 (first).

### Axis 3: Steepness

Rise width w = intensity distance between 10 % and 90 % of the rise, w ~ log-uniform [0.02, 1.0] of the tested range,
from step-like to nearly linear. The family's growth parameter is solved from w. Saturation is optional: with a wide
rise and a late half-maximal intensity, the curve does not plateau.

### Axis 4: Magnitude

| Mode | Weight (minimal first version) | Draw |
|---|---|---|
| Normalised | 1.0 | offset g ~ Uniform[0, 0.2], rise h = 1 (so the scale is set by z-scoring) |
| Raw scale | 0.0 (axis present) | peak amplitude log-uniform over 4 decades (microvolt-like to millivolt-like), offset a fraction of it; tests the y-scaling path |

User (2026-12-07): normalised for the minimal first version; the two modes are kept as a named mixture for a later
epiplexity ablation.

### Axis 5: Noise

The hbMEP Gamma likelihood plus an additive floor:
- **Gamma part, on the rise only:** the response is y = g + r + e. Here r ~ Gamma with mean μ(x) − g, the rise above
  the offset, with rate β = 1/c1 + 1/(c2 (μ − g)) and shape α = β (μ − g). Its variance (μ − g) / β grows with the rise.
  Where μ − g is below a declared ε (default 1e-6, hbMEP's own `EPS` is 1e-3), r is set to 0 rather than sampled,
  because β diverges as the rise goes to 0 (declared in Step 1; it avoids the divergence that a Gamma on μ itself hits when the
  offset is 0).
- **Additive floor e:** an independent positive baseline term with standard deviation σ₀. It carries the baseline, so
  sub-threshold trials are not noise-free. The proposed form is a Gamma with mean σ₀ and a fixed coefficient of
  variation, which keeps responses positive. Declared in Step 1 with coefficient of variation 1 (first principles).
- **Signal-to-noise target:** a target ratio in decibels is drawn log-uniformly over [−3, 20] dB: 10 log₁₀ of the
  variance of μ over the grid divided by the mean noise variance. Then (c1, c2, σ₀) are solved for it, with their split
  drawn per curve. The floor's share of the noise variance is uniform in [0.1, 0.9] (user, Step 1), and the c1 / c2
  ratio is log-uniform in [0.1, 10] (first principles). The decibel definition is the one in `data/snr.py`, and solving for a target follows stress knob 2 (signal-to-noise
  degradation, channel level) in `data/stress.py`.
- **Beyond-range curves:** μ is flat, so the signal-to-noise ratio is undefined. Their noise scale is drawn directly
  from the floor range.

### Axis 6: Outliers

Off in the minimal first version (weight 0). When switched on in Stage 3: the per-curve outlier share is drawn in
[0, 0.05], the outlier scale is tied to the curve's range (as in hbMEP's mixture), and a declared share of curves has
none.

### Axis 7: Context size

| Regime | Weight | Context size n |
|---|---|---|
| Scarce | 0.5 | Uniform integer [3, 12] |
| Task budget | 0.3 | Uniform integer [13, 30] |
| Dense | 0.2 | Uniform integer [31, 120] |

Weighted to scarce because the gap to close is at 5–12 queries (user, 2026-12-07). *Ablation:* Stage 3, experiment 2.
That experiment is the control for the user's hypothesis that recruitment-moment diversity matters more than budget
diversity.

### Axis 8: Placement of the context intensities

| Mode | Weight | Rule |
|---|---|---|
| Equispaced grid with repeats | 0.5 | K drawn uniformly from {4, 6, 8, 12, 16, 24, 32, 48, 64} among the values with ceil(n / K) ≤ 8 repeats; the K levels are `round(linspace(0, 63, K))` of a 64-level master grid, as hbMEP's simulations subsample theirs (below). If K > n, n of those K levels are taken the same way (one trial each); otherwise the K levels are cycled in random order until n trials |
| Uniform random | 0.5 | n intensities drawn independently from Uniform[0, 1] |
| Clustered around the rise | 0.0 (Stage 3) | mixture of a uniform and a narrow distribution around s, mimicking what active designs query |

**What hbMEP's own simulations do.** The library and the paper code were checked on 2026-12-07:
- *Library (read directly):* `hbmep.dataset.make_prediction_dataset` uses `np.linspace(min, max, num_points)`,
  equispaced.
- *Paper code (`hbmep/hbmep-paper`, `notebooks/simulations`; read by a fetch agent, not re-read):*
  - a 64-intensity master grid over 0–100 % of the maximum stimulator output;
  - 8 repetitions;
  - pulse counts {16, 24, …, 64} taken as nested subsets (`generate_nested_pulses`);
  - 1 repetition in the pulse-count experiment.
- *Paper text (Fig. 2 caption):* 48 equispaced intensities in the main accuracy simulation.

Our real tasks are queried in random order (random design) or clustered (active designs), so the grid alone would leave
the model unfamiliar with our contexts. The user chose both modes, named and weighted (2026-12-07).

### Axis 9: Query intensities (training targets)

The query trials are drawn from the same noise model. Where they sit is a design choice, so it is a named axis like the
others. **Declared in Step 1 (user, 2026-12-07): uniform only in the minimal first version**, the second mode kept at
weight 0 for Stage 3:

| Mode | Weight | Rule |
|---|---|---|
| Uniform random | 1.0 | Uniform[0, 1]; 128 query trials per task |
| Dense around the rise | 0.0 | Normal around the threshold and the half-maximal intensity, width a declared fraction of the rise width. This is the idea document's cheaper alternative to the half-maximal-intensity auxiliary loss |

Off switch: uniform random only. Manifest column `query_mode_share`. The number of query trials is fixed per batch, so
tasks of different context sizes stack. Queries never repeat a context trial.

## What is stored

`data/synthetic-recruitment/<generator_id>/` (gitignored, like all of `data/`):
- `config.yaml`: `generator_config` (the resolved config, with its seeds), `generator_id` and `code_version` (git
  short hash).
- One folder per split (`train/`, `validation/`), written as `<split>.partial` and renamed only once complete:
  - `shard_<k:05d>.npz`: x_context and y_context (zero-padded to the shard's longest context) with `n_context`,
    x_query, y_query, the expected response on the 100-point grid, threshold, s50, `flat_context_flag`,
    `task_index`. Written uncompressed with fixed zip timestamps, so the same config and seed give byte-identical files;
  - `_COMPLETE`: written last (task and shard counts, generator id, code version); readers refuse a split without it.
- `manifest.csv`: one row per task. Columns:
  - `task_index`, `shard`;
  - one column per sampled knob: `family`, `moment_case`, `s50`, `threshold`, `rise_width`, `offset`, `rise`,
    `snr_db_target`, `snr_db_achieved`, `c1`, `c2`, `sigma_floor`, `outlier_share`, `context_regime`, `n_context`,
    `placement`, `n_levels`, `n_repeats`, `gp_lengthscale`, `floor_share`, `c1_over_c2`, `query_mode_share`;
  - `flat_context_flag`.

`generator_id` = short hash of the resolved generator config. A finetuning run records it, so every checkpoint traces
back to exactly one prior.

## Epiplexity hooks

What the generator guarantees so that Stage 3 can rank its own design choices:
1. **One axis per ablation arm.** Every axis above has an "off" value and config-driven weights. An ablation arm is the
   minimal-first-version config with exactly one axis changed. The config diff names the arm.
2. **Fixed compute per arm, single pass.** Ablation runs see every task **once**: no epochs, and shards are generated
   large enough for the whole run. The loop logs each batch's loss **before** the gradient step on that batch
   (`train_log.csv`). That pre-update loss is what a prequential code needs. The prequential epiplexity estimate is read
   from that log: the area between the loss curve and its final value. Because training starts from the pretrained
   weights, the area measures structure that is **new relative to TabPFN-2.5**, not the prior's total information. The
   exact estimator, and whether the paper's reading carries over to a pretrained start, are to be confirmed in Finzi et
   al. 2026, arXiv 2601.03220, Section 4, before `analysis/epiplexity.py` is written.
3. **Per-task knob records.** The manifest lets an arm be re-sliced after the fact. For example: loss on late-moment
   curves only, or on scarce contexts only. So the analysis can see which part of the prior the information came from.
4. **Pre-registered reading.** Rank correlation, across arms, between epiplexity and the real-data gain at 5–12
   queries. Epiplexity is reported as a measure of information, not as proof of transfer.

## Conventions fixed in Step 2

Implementation choices made while building plan Step 2 (2026-12-07). None changes a declared range.

- **Threshold.** Rectified-logistic: the library's threshold, its native `a` (exactly flat below it, up to the
  rectifier smoothing). Logistic with 5 parameters, which has no threshold: the intensity where the rise reaches
  `rise_fractions[0]` (10 %). A "beyond" curve of that family can therefore rise up to 10 % at x = 1.
- **Growth from rise width.** Solved in closed form for both families (no numerical solve).
- **Rectifier smoothing in rise units.** The YAML `eps` (1e-3) is a fraction of the rise h; the library receives
  `eps · h`. Identical to hbMEP at h = 1 (the normalised mode); it keeps raw-magnitude curves from being flattened.
- **Expected response.** The floor has mean m0 > 0, so E[y] = μ + m0. Step 3 stores `noise.expected_response`, so the
  stored mean is unbiased against the trials; the signal-to-noise ratio is unchanged by the constant shift.
- **Beyond-range noise.** Gamma part off; the floor alone, SD log-uniform in `beyond_floor_sd`.
- **Noise solve.** c1 = k · ρ, c2 = k with ρ = c1 / c2; the Gamma variance is linear in k, so k is solved in closed
  form and the target signal-to-noise ratio is met exactly in expectation.
- **Flat means are resampled** (user, 2026-12-07). A `late` curve whose threshold lands above 1, or an `early`
  curve already on its plateau, can be flat on [0, 1] (peak-to-peak ≤ `noise.rise_eps` on the store grid), and no
  signal-to-noise target exists for it. Composing the Step 2 modules on the declared config showed this for 3.7 % of
  20,000 draws (46 % of rectified-logistic `late` curves). Such a curve is redrawn **within its family and
  recruitment-moment case** (`axes.sample_visible_curve`), so the declared family and case weights hold exactly and
  noise-only curves stay at the declared 5 % (`beyond`). The cost: within `late` and `early`, the draws shift toward a
  visible rise. The number of redraws is recorded per task (`n_resampled`).
- **Grid rounding.** `round(linspace(…))` is computed as round-half-up in integer arithmetic, equal to Python's `round`
  for every declared K and free of floating-point error.

## Tests the generator must pass (plan Steps 2–3)

| Test | Check |
|---|---|
| Equations | numpy rectified-logistic and logistic with 5 parameters equal `hbmep.functional` to 1e-10 (fixture made once in `pfns4neurostim-hbmep`) |
| Half-maximal intensity | recovered from sampled parameters (Eq. 4.1.6) to 1e-8 |
| Monotonicity (generator version 2) | Gaussian-process-warp curves are non-decreasing on the grid; the warp keeps u(s) = s |
| Signal-to-noise | achieved within 0.5 dB of target, median over 1,000 draws |
| Recruitment-moment shares | empirical shares within 2 % of the weights over 10,000 draws, for every family |
| Gamma at zero rise | a curve with offset 0 and a never-recruited curve sample without NaN, Inf or division by zero |
| Switches | every axis can be fixed; the manifest column then has one value |
| Reproducibility | same config and seed give byte-identical shards |
| Fail fast | NaN or Inf anywhere raises with the task index and the knob values |
