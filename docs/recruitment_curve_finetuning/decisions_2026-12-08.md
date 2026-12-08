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
