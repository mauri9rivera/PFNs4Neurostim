# Decisions — 2026-12-08 (plan Step 7: synthetic sanity run)

Settled with the user while Step 7's code was built. Step 7 has not run yet; these fix how its result will be read.

## Test set

A separate held-out synthetic test set, not the validation split: the 1,000 validation tasks choose the best checkpoint,
so scoring on them would be optimistic.

- **Size and strata:** 10,002 tasks, 1,667 at each fixed context size 5, 8, 10, 12, 20 and 30 (the Step 8 query
  counts), assigned by task index (stratified, not sampled). 10,002 rather than 10,000 so the six sizes are equal.
- **Families:** rectified-logistic only.
- **Recruitment moments:** in-range, late and early, with the training weights renormalised; beyond-range flat curves
  excluded.
- **Noise:** the full training SNR range, -3 to 20 dB. Outliers off.
- **Everything else** as the training prior.
- **Own generator file and seed:** `configs/generator/recruitment_prior_mvp_test.yaml`, `test_seed: 44`, generator id
  `80d0b1c3869d`. The training generator id stays `759e57389c38`.

## Metrics

- **Headline, model-agnostic, scored like real data:** on the 128 held-out noisy query observations per task, R²,
  normalised RMSE and expected log predictive density (-20-nat floor, as in Step 8).
- **Normaliser:** Step 8's own. Step 8 divides by the range of the per-site mean responses; the synthetic counterpart
  is the range of the true mean curve over the tested intensities. The range of the noisy observations was considered
  and rejected: it grows with noise, so it would quietly down-weight low-SNR tasks, and it is not what Step 8 does.
  hbMEP (Tyagi et al. 2025) never normalises a curve error: its simulations score the threshold's absolute error in
  intensity units, and it ranks curve families by leave-one-out ELPD.
- **Not added (user):** per-task paired differences (finetuned minus off-the-shelf) and plain RMSE in units of the
  rise.
- **Secondary, synthetic only:** RMSE and R² against the exact true curve at the query intensities; absolute errors of
  the threshold and the half-maximal intensity.
- **Threshold and half-max rule (user):** both curves, true and predicted, are read at the same ABSOLUTE level, the
  true curve's offset plus 10 % (threshold) or 50 % (half-max) of its full rise, as a threshold means in hbMEP. Not a
  fraction of each curve's own range on [0, 1], which for a late or early curve would measure a landmark of the
  visible piece. A curve that does not cross the level inside [0, 1] is excluded from that metric and the excluded
  count is reported.
- **Uncertainty:** mean predictive SD at the query intensities over the mean at the context intensities, per task.

## No pre-declared margin before Step 8 (user)

Step 7 does not gate Step 8 with a margin. Its output is a table per model and context size with bootstrap confidence
intervals, and no pass/fail. The user's reasons: the margins between the off-the-shelf TabPFN, the GP and the hbMEP
models on the BED datasets are themselves small, and the comparison that matters is between this finetuned model and a
parametrised, population-based hierarchical prior on the BED datasets. If the two are equivalent there (two one-sided
tests), the finetuning stands; if not, the finetuning or the synthetic prior is revisited. This does not touch the
pre-registered margin of the Step 9 forgetting check.

## Addendum 2026-12-09 — first Narval run; r2_true on flat true curves (user)

**Run.** Shards generated in 6 min. The three finetune jobs (learning rates 3.0e-7, 1.0e-6, 1.0e-5; one `a100_2g.10gb`
slice each) completed in 5 h 55 min to 6 h 10 min (3.3–3.4 s per 16-task step; 0.115 s per validation task).
Synthetic validation loss, 978 tasks (0.658 at step 0 for all three): 3.0e-7 → 0.483 at the last step, still falling;
1.0e-6 → 0.447, still falling; 1.0e-5 → best 0.422 at step 5,000, then flat to slightly higher (0.427 at the end).

**Failure.** All three evaluate jobs scored every task (about 88 min each) and then raised in the summary:
`tabpfn_v2_5: 1 non-finite r2_true value(s) at context size 10`. Test task 6956 is a late curve (threshold 0.988)
whose query intensities all lie below the threshold (highest 0.970), so the true mean is exactly constant at the
queries and R² against it divides by zero. Regenerating the test set locally found 27 more tasks flat to rounding
(true-mean variance about 1e-13), whose R² would be finite but of order -1e12 and would dominate the mean. The
per-task table was written after the summary and was lost (about 4.4 slice-hours).

**Decision (user).** `r2_true` is excluded on a task, and the exclusion counted in `n_excluded`, as for the crossing
errors, when the variance of the true mean at the query intensities is at most `evaluate.flat_signal_tolerance` times
the variance of the query observations; declared **1.0e-3**, which excludes 37 of the 10,002 test tasks, and
**`r2_true` is read by its median** (user). Evidence (a full local run of evaluate and summary over all 10,002 tasks
with two weight-free stand-in surrogates): at 1.0e-6 (32 excluded) five nearly flat tasks still pulled the mean to
-2,472 and -1,074 (medians 0.61 and -0.03); at 1.0e-3 the means are 0.105 and -0.277, and 1.0e-2 or 5.0e-2 change them
little. The summary now reports the median with its own bootstrap CI next to the mean for every metric, and `tidy.csv`
stores each task's `true_signal_share`, so another tolerance can be applied later without scoring again. Considered and
not chosen: dropping `r2_true` (`rmse_true_norm` stays defined on these tasks, because it divides by the true curve's
range over the whole grid) and reporting its median. **Fix independent of the decision:** `tidy.csv` is now written
before the summary, so a summary error can no longer lose the scored tasks.
