# Why the fantasy EIG is biased for a PFN, and what can be bounded

Written 2026-12-15. Code: `src/pfns4neurostim/models/fantasy.py` (`eig_components`, `fantasy_eig_mixture`,
`fantasy_imse_mixture`). Reference: Elmoznino et al. 2026, *Can In-Context Learning Support Intrinsic Curiosity?*,
arXiv 2606.19476 (theorem numbers from its HTML version).

Status 2026-12-16: IMSE and EPIG are dropped from the BED comparison for every model. The IMSE parts below are kept for
the record; only `eig_mixture` is rerun.

## Setup

Fix the data D and a site x. Let y be the next measurement at x and y' a replicate at x.

- Exact Bayesian model: p0(y) = p(y | D), p_y(y') = p(y' | D, (x, y)), joint P(y, y') = p0(y) p_y(y'). Replicates are
  i.i.d. given the curve and noise parameters theta, so y' has the same marginal as y: **p0 = ∫ p0(y) p_y dy** (coherence).
- TabPFN: q0(y) = q(y | D), q_y(y') = q(y' | D + (x, y)), a fresh forward pass. Nothing forces coherence.
  Its mixture is m = ∫ q0(y) q_y dy and its joint is Π(y, y') = q0(y) q_y(y'), a genuine distribution.
- Fantasies: K equal-mass strata of q0 with conditional means y_k, weights w_k = 1/K, q_k = q_{y_k}, m_K = Σ w_k q_k.

## Step 1. Target

    I_P(y; y') = H[p0] - E_{p0} H[p_y]                    (uses coherence: the marginal of y' is p0)

By the chain rule and y ⟂ y' | theta, I(y; theta | D) = I_P(y; y') + I(y; theta | D, y'), so the replicate information
is a **lower** bound on the parameter information even for a perfect model. This is Corollary 3.1 of the paper with one
future observation.

## Step 2. What the stored `eig` computes

    EIG_old = H[q0] - Σ_k w_k H[q_k]

Add and subtract H[m_K] and I_Π = H[m] - E_{q0} H[q_y], the mutual information of Π:

    EIG_old - I_P =   ( H[q0] - H[m_K] )                                        A  incoherence
                    + ( H[m_K] - Σ_k w_k H[q_k] - I_Π )                         B  K fantasies instead of all y
                    + ( I_Π - I_P )                                             C  TabPFN is not the Bayesian model

This is an identity. A is caused by **our formula**, B by **our fantasy design**, C by **TabPFN**.

- A has no fixed sign. It is zero when the model is coherent and K → ∞, as for a GP with fixed hyperparameters.
- A can make EIG_old negative; no mutual information is. One negative value therefore proves that EIG_old is not the
  information of any joint distribution.

## Step 3. The corrected form removes A

    EIG_new = H[m_K] - Σ_k w_k H[q_k] = Σ_k w_k KL(q_k || m_K) >= 0,    EIG_new - I_P = B + C

`imse` has the same defect. By the law of total variance, Σ w_k Var[q_k] = Var[m_K] - Var_k(E[q_k]), so ranking by the
remaining variance equals ranking by explained variance only if Var[m_K] is the same for every x. `imse_mixture` uses
mean_q Var_k(E[q_k]) directly.

## Step 4. What can be bounded

Put y and y' on a common partition of M cells. Let ε = TV(P, Π) and h(ε) = -ε log ε - (1-ε) log(1-ε), ε <= 1 - 1/M.

**Upper bound on C.** I = H(Y') - H(Y'|Y). Fano-type continuity bounds each term by ε log(M-1) + h(ε) (the conditional
case: Alhejji and Smith 2020), hence

    |C| <= 2 [ ε log(M-1) + h(ε) ]

By Pinsker, ε <= sqrt(KL(P || Π) / 2), and the chain rule gives

    KL(P || Π) = KL(p0 || q0) + E_{p0} KL(p_y || q_y)

that is, TabPFN's excess log loss over Bayes at D plus at D + (x, y): the quantity pretraining minimises.

Limits of this bound:

1. It is loose. ε = 0.05 gives 0.79 nats at M = 50 and 1.25 at M = 5000, against a typical EIG of 0.1-0.25.
2. It diverges as M → ∞. Without tail and density assumptions there is no bound for continuous y.
3. The excess loss is controlled only on average over the pretraining prior. For one real dataset P is unknown.

**Lower bound on TabPFN's error, computable without P.** By coherence of P and the two marginals of (P, Π),
TV(q0, m) <= TV(q0, p0) + TV(p0, m) <= 2ε. So

    ε >= TV(q0, m) / 2   for EVERY coherent Bayesian model P.

**A needs no bound**: it is computed exactly. **B** is measured by increasing K.

**Effect on the chosen site.** If b(x) is the bias and x̂ the maximiser of the biased score, the information lost is at
most b(x̂) - b(x*) <= range_x b(x). A constant bias is harmless; only its spread over sites matters.

## Step 5. Measured

`eig_components`, K = 32. GP rows: 8 functions x 3 context sizes (6, 12, 20) from a GP with known hyperparameters, so I_P
is exact. Real rows: 4 tasks x 3 context sizes (6, 12, 18), 20 sites each; I_P unknown.

| | GP, TabPFN-2.5 | GP, RC | hbMEP, 2.5 | hbMEP, RC | NINDS, 2.5 | NINDS, RC |
|---|---|---|---|---|---|---|
| contexts with a negative EIG_old | 16/24 | 10/24 | 8/12 | 5/12 | 11/12 | 7/12 |
| mean abs A (nats) | 0.026 | 0.033 | 0.080 | 0.045 | 0.114 | 0.047 |
| mean EIG_new (nats) | 0.075 | 0.123 | 0.226 | 0.184 | 0.242 | 0.161 |
| median range of A over sites | 0.136 | 0.158 | 0.300 | 0.173 | 0.383 | 0.169 |
| mean abs (B + C) | 0.067 | 0.055 | - | - | - | - |
| median TV(q0, m_K) | 0.023 | 0.026 | 0.064 | 0.044 | 0.097 | 0.048 |

B: at most 0.003-0.007 nats between K = 32 and 128 for TabPFN (2 contexts, 8 sites); for Gaussians about 1 % at K = 32.

Agreement with the exact information on the GP rows (mean over contexts; differences: 95 % bootstrap over 8 functions):

| | TabPFN-2.5 rank corr. | share of best | RC rank corr. | share of best |
|---|---|---|---|---|
| EIG_old | 0.40 | 0.56 | 0.64 | 0.76 |
| EIG_new | 0.61 | 0.75 | 0.74 | 0.87 |
| new - old | +0.21 [0.14, 0.28] | +0.20 [0.12, 0.28] | +0.10 [0.04, 0.16] | +0.12 [0.03, 0.20] |
| max-variance | 0.46 | 0.78 | 0.56 | 0.88 |

Max-variance picks sites as good as EIG_new's. That comparison favours it: the noise is constant here, so variance and
information rank sites identically under the true model.

Caveats: small sample; GP functions are outside RC's training prior; TabPFN's error relative to the GP includes prior
mismatch.

## Step 6. Relation to the curiosity paper

The setting holds here: given theta, measurements are independent and depend only on x. Assumption (ii), an exact Bayesian
predictor, does not hold for TabPFN; C is its price. For an exact predictor,

    EIG_new (K → ∞)  <=  I(y; theta | D)  <=  E[r_dl],   E[r_dl] = E_{q0(y)} log( q_y(y) / q0(y) )

from Corollary 3.1 (r_sum) and Theorem 4 (r_dl). Their rewards train a policy after the outcome is seen; averaging over
fantasies turns them into acquisition scores. EIG_new is r_sum with one future replicate; more future observations
tighten it, and future observations at other sites give EPIG. `eig_dl` is r_dl. It is unusable as a score on NINDS:
TabPFN-2.5 puts exactly zero density at some fantasy points, so it was non-finite at 13 of 240 sites.
