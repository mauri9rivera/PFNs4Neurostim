# CLAUDE.md — PFNs4Neurostim

## Session Start Protocol

@.research_assistant/task_plan.md

The following files are loaded on demand:

- `.research_assistant/roadmap.md` — load when ultrathink is specified
- `.research_assistant/research_design.md` — load when the user explicitly requests it

---

## 1. Project Overview

**PFNs4Neurostim** evaluates whether Tabular Prior-data Fitted Networks (TabPFNs) can replace
Gaussian Process Bayesian Optimization (GPBO) in neurostimulation applications, where GP's
O(n³) complexity hinders real-time and large-scale use.

**Evaluation axis:**
- **Bayesian optimization** — cumulative regret vs query budget (optimization
  task). R² of the surrogate's final prediction (after the BO loop) is reported
  as a secondary metric inside the same run; there is no standalone "fit task"
  (random-subset R² evaluation was removed on 2026-04-27).
- **Headline acquisition is Thompson sampling, per family** (TS settled 2026-10-08; per-family form **decided
  2026-11-24**): PFNs use **`ts_marginal`** (independent per-site draws from the predictive marginals — a TFM exposes no
  cross-site covariance); GP-MLL and GP-fixed use **`ts_joint`** (one draw from the joint GP posterior, the standard GP
  TS), via `acquisition_overrides: {gp_mll: ts_joint, gp_naive: ts_joint}` (since 2026-11-19, `499d8bd`; the workshop
  submission used it). Because the rule differs by family, a PFN-vs-GP gap mixes surrogate and acquisition: **captions name
  each row's acquisition.** TS itself rests on the NHP acquisition core (`hyp0_acq_core_nhp`: TS vs EI vs UCB) and the
  TabPFN fixed-kappa grid (`hyp0_ucb_kappa_nhp`); the formal 11-acquisition table (`hyp0_acq_table_*`, `greedy`) is
  retired. The legacy name `acq_fn: ts` no longer exists; `kappa_*` keys apply to `ucb` only.

**ID/OOD reference policy:** the in-distribution reference is the TabPFN prior *bag*
(`prior_source: prior_bag`/`tabpfn_prior` — the GP+MLP mixture the network is pretrained
on), NOT the GP-only `gp_bag`. Noise is always retained as the OOD anchor.

**Animal modalities:** rat, non-human primate (NHP), spinal cord

**ID/OOD analysis:** determine whether neurostimulation datasets fall within TabPFN's
pretraining distribution using entropy, MMD, Mahalanobis, CKA, and Wasserstein divergence
metrics.

**Conference target (reset 2026-11-24):** the AAAI-27 NeuroAI workshop short paper (non-archival) was **submitted
2026-11-20** (notification 2026-12-02 / 05); its reviews feed the **archival paper** (venue open: JNE, a Nature-family
journal or an ML conference). Outline: *NHP exploration and reconstruction*, *Multi-PFN benchmark table*, *Spinal and
rat-cortical exploration and reconstruction*, *NHP stress regimes (in vivo)*, *How TabPFN updates*, and two exploratory
figures, *Active reconstruction (BED)* (Hyp D) and *Within-session drift tracking* (Hyp E, rat3). **Figures are named by
title, never by number.** Scope and figure plan in `.research_assistant/research_design.md` §0; the sprint is task-plan
Sprint #6.
Design decisions are logged one file each in `.research_assistant/research_logs/`; `research_design.md` §4 is their index.

---

## 2. Role & Context

- **Role:** Senior Research Engineer preparing code for a top-tier conference submission
  (NeurIPS/ICLR/CVPR)
- **Goal:** Clean, reproducible, readable code that other researchers can clone, run, and extend
- **Priority order:** Reproducibility > Readability > Performance

---

## 3. Tech Stack & Environment

| Component | Version |
|-----------|---------|
| Python | 3.9.25 |
| PyTorch | 2.5.1 (CUDA 11.8) |
| TabPFN | 6.3.2 |
| pfns4bo | 0.1.5 |
| NumPy | 1.26.4 |
| SciPy | 1.13.1 |
| pandas | 2.3.3 |
| scikit-learn | 1.6.1 |
| Matplotlib | 3.9.2 |
| Seaborn | 0.13.2 |

**Environment:** `conda activate pfns4neurostim` (see `environment.yml`). Two more exist for
benchmark models whose pins cannot coexist with the main ones: `pfns4neurostim-bench`
(`environment.bench.yml`, Python 3.11 — TabICL, TabFM) and `pfns4neurostim-latest`
(`environment.latest.yml`, Python 3.11, torch >= 2.13 — TabPFN-3.5 with `tabpfn >= 9`, Causilo; built and
verified 2026-10-04, see `docs/mila_runbook.md` §3a). `ExternalSpec.env` in
`models/pfn/external.py` is the single record of which model runs where.

**Experiment tracking:** Local CSV + pickle run directories, `output/benchmark/<ds>/<tag>` and `output/stress/<knob>/<ds>/<tag>`
(tag = `baseline` | `ei` | `ucb_sweep` | ...; the folder never repeats its parent's name, 2026-11-19) and `output/mechanism/<analysis>/<ds>/baseline` (one run per analysis, 2026-11-22) and `output/neural-drift/<dataset>/<tag>` (drift runs by dataset, 2026-12-08) and `output/bed/{bed-screening,bed-reconstruction}/<dataset>[/<condition>]/<tag>` plus `output/bed/finetuning/{recruitment-prior,prior-predictive-check,bed-reconstruction}` (BED runs without / with the finetuned TabPFN-2.5-RC; finetuning configs are `extends` overlays in `configs/experiment/finetuning/`, 2026-12-09) and the comparators `output/bed/{onmep-benchmark,hbmep-reproduction}/` plus cross-dataset reports in `output/bed/cross-dataset/<analysis>/` (2026-12-17), assembled from the cell
cache `output/cells/`. `output/README.md` is the map; `output/archive/` is the single archive. No W&B or MLflow.

---

## 4. Coding Conventions

### Type Hints
- **All new code must have strict type hints** on both parameters and return values.
- Existing code does not need to be retrofitted unless you are substantially modifying a function.

```python
# Correct — new function
def evaluate_r2(
    predictions: np.ndarray,
    targets: np.ndarray,
    n_reps: int = 30,
) -> dict[str, float]:
    ...

# Incorrect — missing parameter types
def evaluate_r2(predictions, targets, n_reps=30):
    ...
```

### Docstrings
- Use **Google-style** docstrings for all new and modified functions.
- If a function implements a specific equation from the paper, reference it:
  `"Implements Eq. 4 from Section 3.2"`.

```python
def run_bo_loop(
    model: TabPFNRegressor,
    dataset: np.ndarray,
    budget: int = 100,
) -> dict[str, list[float]]:
    """Run a Bayesian optimization loop using UCB acquisition.

    Args:
        model: Fitted TabPFN regressor used as surrogate.
        dataset: Full search space, shape [N, D+1] (D features + 1 target).
        budget: Number of sequential queries.

    Returns:
        Dict with keys 'regret', 'timing', 'best_found'.
    """
```

### Tensor Shape Annotations
- Annotate tensor shapes in comments on all tensor operations.

```python
x = torch.tensor(data, dtype=torch.float32)  # [N, D]
x = x.unsqueeze(1)                            # [N, 1, D]
```

### Random Seeds
- Always set **all three** random seeds at script/function entry when reproducibility matters.
- Default seed: `42`.

```python
import random
import numpy as np
import torch

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across torch, numpy, and random."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
```

### Preprocessing Contract
- **X:** MinMax to `[0, 1]^D` for every model (GP lengthscale priors assume O(1) inputs; `5d_rat` axes have different physical units).
- **y:** z-scored, scaler fitted on valid trials only (GP priors assume standardized targets; TabPFN standardizes internally).
- Regret is divided by the ground-truth range, so it is **independent of the y scaler**.
- Implemented natively in `data/preprocessing.py` (`NORMALIZATIONS`, default `pfn`); selected by `dataset.normalization`, recorded in `config.yaml` and the tidy `normalization` column. `data/legacy_io.py` is frozen and only used as a numerical reference in tests, with one exception (2026-11-18): its spinal branch no longer cuts a session to the smallest per-electrode trial count; every electrode keeps all of its own trials and only its unused (NaN) repetition slots are masked. The four affected sessions (0, 2, 5, 7) carry `data_cohort = SPINAL_PER_ELECTRODE_TRIALS_COHORT`, so their cached cells are not reused; the other seven sessions are numerically identical to before.
- **Online (causal) y scaling**, added 2026-09-27: the scalers above are fitted on *all* trials of a channel, which no live experiment can do. `OnlineYScaler` (`experiment.online_y_scaler: none | minmax | zscore`, default `none`) instead refits the y transform inside the BO loop from the observations collected so far, and predictions are mapped back before any metric. Measured: **TabPFN's decisions are invariant, its uncertainty is not** (corrected 2026-09-30, `tests/models/test_y_affine_invariance.py`): a pure *rescaling* of y washes out exactly, and the posterior *mean* also survives a *shift* (≤ 5e-6 of the target range in the operating regime, ≤ 3e-4 at a 50× offset), so acquisition ranking, recommendation, regret and R² are unmoved; the predictive **σ depends on where the targets sit**, not only on their spread — ~1 % at the tail for an O(range) offset, and far worse when the observed spread is tiny (an early-run flat initial design). Both modes shift as well as scale, so σ is always in that regime. GP-MLL is hurt (~75% worse regret under `minmax`), GP-fixed is *helped* (90% coverage 0.60 → 0.95). Regret and R² stay comparable across modes; **calibration does not** — never compare NLL (units change) *or* coverage/ECE/CRPS across `online_y_scaler` settings, for any model. The legacy `'gp'` arm's y-MinMax was **offline** and paired with **raw X** (= `raw_x_minmax_y`), which guardrail G2 forbids reusing.

### Fail Fast on NaN/Inf
- Never silently swallow NaN or Inf values. Raise immediately with a descriptive message.

```python
if torch.isnan(loss):
    raise RuntimeError(
        f"NaN loss at epoch {epoch}. Last grad norm: {grad_norm:.4f}"
    )
```

---

## 5. Architecture & File Structure

Everything is one installable package: `pip install -e .` then
`python -m pfns4neurostim <experiment> --config <yaml>`. The flat `src/` tree is gone
(task #1, migrated 2026-09-18).

```
PFNs4Neurostim/
├── CLAUDE.md  README.md  LICENSE
├── pyproject.toml               ← package metadata + optional extras for the Hyp 0 models
├── environment.yml              ← cross-platform conda env (Windows dev + Mila cluster)
├── configs/
│   ├── dataset/                 ← nhp · 5d_rat · spinal
│   ├── model/                   ← tabpfn_v2_5 · gp_mll · gp_naive · random
│   ├── acquisition/             ← ei · ucb · pi · ts_marginal · ts_joint · greedy · random · max_variance · max_entropy · eig · eig_mixture (BED; imse · epig dropped 2026-12-16)
│   ├── experiment/              ← hyp_a_* · hyp0_* · stress_* · mechanism_{bayes_update,representation,placement}_nhp (one per analysis)
│   └── legacy/                  ← the 24 pre-restructure YAMLs
├── data/  output/  logs/        ← gitignored; symlinks into $SCRATCH on the cluster
├── libs/                        ← git submodules, READ-ONLY (PFNs, PFNs4BO, tabpfn-v1-prior)
├── scripts/                     ← mila_setup.sh · run_stress_sweep.sh · run_*_experiments.sh
├── tests/                       ← mirrors the package (+ integration/, shadow/)
└── src/pfns4neurostim/
    ├── __main__.py              ← CLI dispatch: bo_benchmark | stress_sweep | mechanism
    ├── config.py                ← YAML group composition, validation, --set, resolved dump
    ├── seeding.py               ← set_seed, rng_for/seed_for (per-cell reproducibility)
    ├── data/
    │   ├── channels.py          ← ChannelData (the one object every experiment consumes)
    │   ├── splits.py            ← HELD_OUT / TRAIN / ALL subjects
    │   ├── stress.py            ← StressKnob ABC + registry: K2-channel, K2-global, K5, K6-failure live
    │   ├── snr.py               ← achieved SNR (dB) — the canonical K2 x-axis
    │   ├── synthetic_neurostim.py ← synthetic generator: fitted, SNR-matched synthetic twins (S0)
    │   ├── ground_truth.py      ← full_mean | split_half GT instances + reliability (P0.7)
    │   ├── bed_tasks.py         ← ReconTask: one BED reconstruction grid (sites, trials in delivery order; GT = raw values)
    │   ├── bed_tasks_sparc9.py  ← SPARC 9 ReconTasks: subject x measure x site x frequency, (current, pulse width), 28 sites
    │   ├── references/          ← prior bag + noise banks, on-grid interpolation (grid.py) for placement
    │   └── legacy_io.py         ← frozen pre-restructure loader (nhp · rat · spinal; spinal per-electrode trials 2026-11-18); 5d_rat carved out 2026-09-25
    ├── models/
    │   ├── protocol.py          ← SurrogateModel + SurrogateAdapter (+ LegacySurrogateModel)
    │   ├── predictive.py        ← per-site predictives (Gaussian, bars): variance, raw-y entropy, equal-mass strata
    │   ├── fantasy.py           ← BED fantasy engines (GP frozen, PFN refit) + EIG estimators (`eig_mixture` for PFNs; IMSE / EPIG dropped 2026-12-16)
    │   ├── registry.py          ← name → constructor + version string (P0.1)
    │   ├── gp/                  ← exact_gp.py · surrogates.py (MLL, naive, deep-kernel)
    │   ├── pfn/                 ← tabpfn.py · bar_distribution.py · external.py · wrappers.py
    │   └── baselines/           ← random_search.py
    ├── acquisition/             ← base · registry · schedules · thompson (P0.2 schema)
    ├── evaluation/
    │   ├── bo_loop.py           ← model- and acquisition-agnostic loop
    │   ├── bo_runner.py         ← one instrumented repetition → tidy metrics
    │   ├── reconstruction.py    ← BED (Hyp D): held-out split, P2 active / P1 fixed designs, requery, prefix replay, AUC
    │   ├── metrics.py           ← range-normalized regrets, R², top-k, calibration
    │   ├── robustness.py        ← breakdown point, degradation AUC, CVaR, relative robustness
    │   ├── stats.py             ← TOST, equivalence margins, bootstrap
    │   └── results.py           ← tidy schema + run-dir I/O
    ├── experiments/             ← bo_benchmark.py (Hyp 0/A) · stress_sweep.py (Hyp B) · mechanism.py (Hyp C: bayes_update,
    │                               representation, placement, cka)
    │                               · bed_reconstruction.py (Hyp D: (design, reconstructor) cells; TASK_BUILDERS)
    ├── analysis/                ← bayes_update.py (OMEGA: C1 / C2 output) · representation.py · cka.py · procrustes.py (BETA)
    │                               · embeddings.py · context.py · placement.py · predictive_link.py (M8) (Hyp C)
    ├── visualization/           ← style.py (single source of style) · bo · stress · mechanism · bed_reconstruction
    └── legacy_code/             ← superseded CLIs, finetuning/LoRA, old loop and plotting
```

### Dependency Graph (no cycles)

```
data/{channels,splits,stress,snr}
  └─▶ models/{protocol,registry,gp,pfn,baselines}
        └─▶ acquisition/{base,registry,schedules,thompson}
              └─▶ evaluation/{bo_loop,bo_runner,metrics,robustness,stats,results}
                    └─▶ experiments/{bo_benchmark,stress_sweep}   (CLI via __main__)
                          └─▶ visualization/{style,bo,stress}
analysis/*  ──▶ visualization/mechanism.py
legacy_code/*  — imports the package, never the reverse
```

`visualization/style.py` is imported by every figure module and imports nothing from the
package, so it can never introduce a cycle.

### Split Constants (`data/splits.py`)

```python
HELD_OUT_SUBJECTS = {'rat': (0, 5), 'nhp': (1,), 'spinal': (0, 2, 5, 9), '5d_rat': (0, 3, 4)}
TRAIN_SUBJECTS    = {'rat': (1, 2, 3, 4), 'nhp': (0, 3), ..., '5d_rat': (1, 2)}
ALL_SUBJECTS      = {'rat': (0, 1, 2, 3, 4, 5), 'nhp': (0, 1, 2, 3), ..., '5d_rat': (0, 1, 2, 3, 4)}
# NHP subject 2 (Macaque1) restored to ALL_SUBJECTS 2026-10-09 (roadmap DS1): it was excluded as a
# "pure-noise signal" without a pre-declared threshold. HELD_OUT_SUBJECTS/TRAIN_SUBJECTS still
# mirror the legacy train/held-out partition, which predates subject 2 and is unused by the
# current no-split policy, so for NHP alone TRAIN | HELD_OUT no longer covers ALL_SUBJECTS.
# Per-channel split-half reliability / SNR for subject 2, and the exclusion rule to check it
# against, are still open and must be pre-declared before any BO result is read (DS1, 2nd item).
# 5d_rat indices are positions in data/loaders/rat_5d.py::SUBJECTS (cohort noOutliers-2026-09-25):
# 0 rCer1.5, 1 BCI00, 2 rCer1.12, 3 rCer1.14, 4 rCer1.15 — 17 channels. rData03 left the cohort
# on 2026-09-25, so every index below it shifted down by one.
```

**Policy change (2026-09-20): there is no train/held-out split any more.** Every valid subject
(`ALL_SUBJECTS`: all four NHP subjects since 2026-10-09, and the five `5d_rat` animals of the
current cohort) is evaluated and the dataset configs list them all. Because choices made by
looking at results (primary acquisition, knob ranges, equivalence margins) are then made on the
data that is reported, pre-register the decision rule in the config header and always report the
full comparison table next to the chosen setting. The constants above are kept only as a
regression reference.

---

## 6. Config Pattern

Experiment YAMLs **compose config groups** through a `defaults:` block and may override any
resolved key inline. Groups live in `configs/{dataset,model,acquisition}/`.

```yaml
defaults:
  dataset: nhp
  model: [tabpfn_v2_5, gp_mll, gp_naive]
  acquisition: ei          # or a list, to sweep types (bo_benchmark)
  acquisition_overrides: {gp_mll: ts_joint}   # optional: per-model acquisition (the baselines' GPs run ts_joint)

knob:                      # stress sweeps only
  type: k2_channel         # k2_channel | k2_global | k5_outliers | k6_failure
  targets_db: [6, 0, -6, -12]   # or levels: [...]; k2_channel solves dB targets per channel

budget: 50                 # TOTAL queries including n_init (P0.3)
n_init: 5
n_reps: 5
equivalence_margin: 0.05   # pre-registered, in range-normalized regret units
```

**Acquisition schema (P0.2).** `acquisition: {type, params, schedules}`. `params` holds only
the parameters that type declares — an unknown key raises at load time, it is never ignored —
and `schedules` anneals a named parameter over the BO steps
(`kind ∈ constant | linear | cosine | auto_dim`). The registry in
`acquisition/registry.py` is the single definition; `config.py` delegates to it.

**Every run writes its resolved config** to `<run_dir>/config.yaml`, including `model_version`
(P0.1) and the verbatim acquisition block (P0.2), so a result is always traceable to the exact
settings that produced it.

```bash
pip install -e .
python -m pfns4neurostim stress_sweep --config configs/experiment/stress_k2_channel_draws_nhp.yaml
python -m pfns4neurostim bo_benchmark --config configs/experiment/hyp_a_nhp.yaml --set n_reps=2
python -m pfns4neurostim stress_sweep --config configs/experiment/stress_k2_channel_draws_nhp.yaml --replot
pytest tests -m "not slow and not gpu and not legacy" -q
```

`--set` takes dotted keys (`--set dataset.emgs=[0] budget=30`) and **refuses to invent keys**,
so a typo fails instead of silently running something else. `--replot` rebuilds every figure
and table from the run's `tidy.csv` alone — no experiment re-run.

**Do not hardcode hyperparameter values in function bodies.** All values must be reachable via
function arguments, CLI flags, or YAML config keys.

---

## 7. Plotting & Figures

**All figure style decisions live in one module: `src/pfns4neurostim/visualization/style.py`.**
Every figure-producing function — and every agent writing one — must import geometry, colours,
model labels and axis strings from it (`figure`, `save_figure`, `model_palette`, `plot_kwargs`,
`axis_label`, `KNOB_LABELS`) and must never hardcode a colour, figsize, font size, model name
or axis string. Settled with the user on 2026-09-18 for the JNE/IOP target:

- **Format:** **SVG only, always, unless the user asks for another format** (user, 2026-11-25):
  `save_figure(..., formats=("svg",))`. Never write a PNG or PDF anywhere in the repository or `output/` on your own
  initiative, review previews included (inspect an SVG by opening it in the browser pane). PNG (600 dpi) and PDF only
  on an explicit request
- **Geometry:** single-column default (3.27 in / 8.3 cm); width tokens `single` / `onehalf` / `double`
- **Typography:** Arial → Helvetica → DejaVu Sans; base 9 pt, ticks 8 pt, panel letters 10 pt bold;
  TrueType/Type-42 (`pdf.fonttype=42`, `svg.fonttype="none"`)
- **Palette:** two hardcoded anchors, everything else derived (`style.ANCHOR_PFN` `#0072B2` = TabPFN-2.5,
  `style.ANCHOR_GP` `#D55E00` = GP-MLL; `NEUTRAL_GREY` for non-learning baselines). Other PFNs/GPs are derived by
  `derive_family`, a greedy farthest-point search in CIE L\*a\*b\* constrained to their family's `FAMILY_HUE_BAND`
  (PFN `0.33–0.92`, GP `0.0–0.20`; widened 2026-09-27 — the old 0.21-wide PFN band left TabICL and TabFM
  44 ΔE apart and reading as one colour). Family non-overlap is kept, but hue no longer separates the families
  on its own: **linestyle does** (PFN solid, GP dashed/dash-dot/dotted). `derive_shade` (hue held, lightness
  walks a band) is for ordered *series* — acquisitions, stress levels — not for model identity, and
  `acquisition_style(model, acq)` shades a model's colour by acquisition while linestyle carries the
  acquisition. Never add a hex literal for a model. The prior/noise reference bands of the Hyp C placement
  figures use `REFERENCE_FLOOR_COLOR` / `REFERENCE_CEILING_COLOR` and must **never** reuse the
  model anchors — they did until 2026-09-27, which made readers see the noise ceiling as GP-MLL. Those two
  tokens are a **crimson/pink pair** since 2026-09-30: the greys that replaced the anchors competed with
  `NEUTRAL_GREY` and with every unlabelled line, and crimson/pink is the one hue region no other token
  occupies (PFN blue, GP vermillion, `LEVEL_CMAP` viridis). The placement-surface heatmap
  (`cka_placement_surface`) uses `SEQUENTIAL_CMAP` (viridis) since 2026-10-07 -- the crimson->pink ramp between
  the two reference tokens had too little lightness range -- with p = 0 / 1 named on its colorbar
- **Figure widths:** `single` / `onehalf` / `double` are the JNE print grid; `wide` (10 in) and `full` (13.5 in)
  are for multi-panel **analysis** figures only (Hyp C mechanism panels, the placement trajectory, regime heatmaps),
  which are cropped or split before submission
- **Model names:** compact code-like — `TabPFN-2.5`, `GP-MLL`, `GP-fixed`, `GP-oracle`, `Random`
- **Stress vocabulary:** roadmap jargon is canonical in code, figures *and* text — `knob`, `level`,
  `K2`/`K5`/`K6`, `Synthetic` / `Draws (in vivo)`, `breakdown point`; K2's x-axis is
  always **achieved SNR (dB)**, never the raw α
- **Axes:** always label with units, via `style.axis_label(<column name>)`
- **LaTeX rendering:** only when explicitly requested by the user (`plt.rc('text', usetex=True)`);
  mathtext is used by default

---

## 8. Negative Constraints ("Do Not" Rules)

| Rule | Rationale |
|------|-----------|
| No hardcoded absolute paths | Breaks reproducibility on other machines |
| No magic numbers in function bodies | Must be traceable to a config or CLI flag |
| No Jupyter-style global state | Scripts must be self-contained executables |
| No silent NaN/Inf | Fail immediately with a diagnostic message |
| Never modify `libs/` submodules | External dependencies pinned by git |
| Never commit `data/` or `output/` | See `.gitignore` |
| No backwards-compatibility shims | Remove or replace cleanly; don't wrap |
| No multi-line CLI commands | All flags on one line; never use `\` continuations — breaks copy-paste on Windows |
| No AI attribution in commits or PRs | Never add `Co-Authored-By: Claude …`, "Generated with Claude Code" or any other Claude line to a commit message or PR description (user, 2026-10-21) |

---

## 9. Testing Strategy

**Framework:** `pytest`

**`[unit-test]` flag** — delegate to the **test-generator** subagent. Pass the file(s) under test; the agent investigates and generates tests independently.

**Shadow testing:** For non-trivial implementations, run a quick smoke test in the background
(`run_in_background=True`) before reporting success.

**Integration test baseline:** A full pipeline run using a small synthetic dataset
(`n=20`, `epochs=2`) to confirm end-to-end execution without errors.

**Test file location:** `tests/` at project root (to be created).

---

## 10. Knowledge Transfer & Context Engineering

@.claude/skills/note-taker/SKILL.md

**`[take-notes]` flag** — invokes the note-taker skill inline (no subagent spawned).
Claude reads the current conversation and updates the relevant documentation files directly.

@.claude/skills/grill-me/SKILL.md

**`/grill-me`** — user-invoked only (`disable-model-invocation: true`; never self-triggered). Reasoning
partner for a raw ask or idea, run as three gated processes — `[interview-me]` → `[refine-idea]` →
`[doubt-me]` — with no tag running all three in order. Deliverables land under
`.research_assistant/docs/intent/<topic>.md` and `.research_assistant/docs/ideas/<idea-name>.md`
(created on first use), separate from the `task_plan.md` / `research_design.md` / `roadmap.md` trio above.
Use it for framing a new experiment, hypothesis or sprint idea *before* it becomes a task-plan entry —
not for implementation planning once scope is already settled.


