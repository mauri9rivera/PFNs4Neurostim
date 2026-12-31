# BED datasets — presentation outline (2026-12-09)

Slide-per-dataset outline for the team deck on the Hypothesis D (active reconstruction, BED) datasets.
Sources: dataset pages / APIs and papers read 2026-12-09, the source records in `configs/bed_sources/`, and the project's
BED logs (screening closed 2026-12-05; E1/E2/E4 narrowed 2026-12-04/05).

---

## Slide 1 — What BED means here (shared by every dataset slide)

- **Question (Hyp D):** given a few stimulation queries, can a sequential design plus a surrogate reconstruct the
  *whole* response map (recruitment curve / parameter surface)? Contrast: **TabPFN-2.5 vs GP-MLL as whole systems**
  (best-vs-best): each surrogate drives its own design and reconstructs from its own queries.
- **Designs:** random; uncertainty (max variance, max entropy); fantasy-based BED criteria (EIG, IMSE, EPIG; K = 32
  strata; GP in closed form); fixed structured designs.
- **Replay, not simulation:** queries are drawn from the recorded trials, so there is no fitted simulator that would favour
  one surrogate.
- **One metric:** R² of the reconstructed map over all sites, plotted against queries.
  - **E1:** R² at fixed budgets.
  - **E2:** queries until R² ≥ τ, reported as first crossing with censored cells kept, plus a τ sweep from 0.5 to 0.98.
  - **E4 (in-house only):** completing a sparsely sampled axis.
- **Exploratory arm:** a TabPFN-2.5 finetuned on synthetic recruitment curves. It is replayed on the 1-D datasets (hbMEP
  rat, NINDS) as a separate row.
- **Rating rubric (/10):** how closely the dataset's *main paper* (or, with no paper, its closest precedent) pursues our
  objective, i.e. estimating a whole curve or map from few, well-chosen stimuli.
  - **10:** the same objective.
  - **5:** a useful dataset whose paper asks something else.
  - **1:** unrelated.
  - **Lower:** a paper about finding an optimum (BO) or about physiology.
  - **Higher:** a paper about curve/map estimation or sample efficiency.
  - **+1:** the paper searches the same parameter space as our task.

---

## Slide 2 — In-house rat motor-cortex waveform grid (7 × 7 × 7 × 10)

- **Description:** a single rat (rCer1.5) with intracortical microstimulation (ICMS) through one electrode (24) at a fixed
  current.
  - 343 waveform combinations × 10 repetitions, with 4 forelimb EMGs (ECR, FCU, triceps, biceps).
  - The file is `5D_7x7x7_OutliersRemoved.mat`, received 2026-11-30.
  - It carries the lab's validity flags. Note that the layout follows the 5d_rat pipeline, not the folder README.
- **Parameters:**

  | Parameter | Levels |
  |---|---|
  | pulse width | 50–500 µs (7) |
  | frequency | 25–500 Hz (7) |
  | train duration | 20–250 ms (7) |
  | current, site | fixed |

  The response is peak EMG per muscle.
- **Problem:** how the stimulation waveform shapes cortically evoked motor output (neuroprosthetic parameter tuning).
- **Paper:** none. This is unpublished lab data.
  - Closest precedent, from the same lab and on the same waveform levels: Bonizzato et al. 2023, *Cell Rep Med* 4:101008,
    https://doi.org/10.1016/j.xcrm.2023.101008.
  - Companion paper for parameter effects: Watson, Dancause & Sawan 2016, *Brain Stimul* 9:276,
    https://doi.org/10.1016/j.brs.2015.10.008.
- **Paper objective and results:**
  - The paper tunes stimulation in real time with GP-BO (UCB) in rats and monkeys, at cortex and spinal cord, against
    extensive random search.
  - The "Fig 8" search covers our exact waveform levels, plus a 2-D electrode position (10,976 combinations, n = 6
    sedated rats).
    - After 100 queries (0.9 % of the space) BO beat random search by 19.4 exploration points and greedy search by 14.5.
    - The best frequency profile was shared across rats (r = 83 %); the best pulse-width profile was rat-specific
      (r = 38 %).
  - Elsewhere, BO matched extensive search with about 25 % of the queries.
  - Watson 2016: MEP amplitude rises steadily with amplitude and pulse duration, but plateaus with frequency and train
    duration.
- **How we use BED:**
  - Reconstruct each muscle's full 343-site map (4 tasks) within a 120-query budget, with ground truth taken as the
    site mean over the 10 repetitions (split-half ceiling).
  - **E4:** frequency sampled at only k middle levels, with the rest predicted. TabPFN-2.5 leads at small k: median
    unqueried-site R² for k = 1 / 2 / 3 was TabPFN 0.43 / 0.66 / 0.74, GP-MLL 0.27 / 0.61 / 0.70, separable product
    0.42 / 0.52 / 0.67.
  - Baseline: on every design the two surrogates end within about 0.02 of each other in final R².
  - **Open:** E2 needs τ set as a fraction of each channel's split-half ceiling. E1 needs the BO design rows (TS / EI),
    i.e. Bonizzato's own contrast. The train-duration E4 arm waits on the lab's response window.
- **Alignment: 7/10** (rated against the Bonizzato precedent).
  - Base score 6: a GP surrogate under a small query budget, but the paper seeks the **optimum** (BO), not the whole map.
    Our E1 makes exactly that BED-vs-BO contrast.
  - +1 for searching the identical waveform space.
  - It is the natural home dataset because the file has 10 repetitions, which give a split-half ceiling.

---

## Slide 3 — NINDS TMS input–output curves (Sarkar et al.)

- **Description:** 84 healthy adults pooled from 3 NIH studies, with single-pulse monophasic PA TMS over the hand-M1
  hotspot at rest.
  - One muscle per person: APB (34 people) or ADM (50).
  - Raw EMG sweeps at 2 kHz in CED Signal files.
- **Parameters:** a single axis, TMS intensity 5–100 % MSO in 5 % steps (20 levels), randomised, 60 pulses with at least
  3 per intensity. The response is MEP amplitude.
- **Problem:** TMS recruitment / input–output (IO) curves of the corticospinal tract.
- **Paper:** Sarkar et al. 2022, *Brain Sci* 12(10):1401, https://doi.org/10.3390/brainsci12101401.
  - The data page is https://data.ninds.nih.gov/Hallett/NThirugnanasambandam/Sarkar_et_al/.
  - The paper does not cite the page. The link is inferred from the matching n = 84 and the APB/ADM protocol.
- **Paper objective and results:**
  - The paper asks which IO-curve parameters explain the variability of MEP amplitude between people. It fits a
    Boltzmann sigmoid per subject (75 analysed).
  - MEP amplitude at 120 % RMT is predicted by peak slope, motor threshold (MT) and MEPmax together (R² = 0.947; peak
    slope's β = 0.77 is the largest).
  - The variability between people is driven by recruitment gain and MEPmax, not MT (CV model R² = 0.64; MT p = 0.19).
  - The design is fixed: no adaptive or sequential sampling.
- **How we use BED:**
  - Each person's 20-level curve is one task. Subset: APB 19 people (whole) and ADM 24 (seed 42). τ = 0.9, 30 queries.
  - **E2:** GP-MLL reaches τ first on its best design. APB: GP (EPIG) 7 queries vs TabPFN (EPIG) 10. ADM: 10.5 vs 13.
    At τ = 0.96 on APB the order flips (TabPFN 18 vs GP 28).
  - NINDS is also a replay target for the finetuned recruitment-curve TabPFN, and the example panel of the BED figure.
- **Alignment: 5/10.**
  - It is a clean, dense, repeated IO-curve dataset, and the paper is about curve parameters, which is the readout our
    reconstruction should recover.
  - However, the paper asks a physiology question on fixed designs, with nothing on sample efficiency.
  - Licence is not stated: clear it with NINDS before publication.

---

## Slide 4 — hbMEP rat cervical SCS (Tyagi et al.)

- **Description:** 8 rats, cervical epidural SCS through a 4 × 3 array at C5–C8.
  - Each rat gets an ascending sweep of about 50 amplitude steps at 13–21 contact configurations (monopolar and bipolar).
  - There is one trial per (rat, contact, amplitude), with the order randomised within each step.
  - EMG AUC is recorded from 6 forelimb muscles. The file is `rat_scs.csv` (2.2 MB, 7,676 rows).
- **Parameters:**
  - Pulse amplitude: 50 levels per rat, a rat-specific step of 4–9 µA, reaching about 200–450 µA.
  - Contact position: segment C5–C8 and laterality, as a centroid.
  - Response: AUC per muscle.
- **Problem:** spinal-cord-stimulation motor recruitment curves (threshold, slope, saturation per muscle).
- **Paper:** Tyagi et al. 2025, *Brain Stimul*, https://doi.org/10.1016/j.brs.2025.09.008.
  - Preprint: https://arxiv.org/abs/2407.08709. Code: https://github.com/hbmep/hbmep.
  - Data: https://zenodo.org/records/15875078.
- **Paper objective and results:**
  - The paper estimates MEP recruitment curves accurately from few samples with a **hierarchical Bayesian**
    rectified-logistic model, optionally with an outlier mixture. Data are rat SCS, human TMS and human intra-operative
    SCS.
  - arXiv v1 simulations (the journal abstract was not read, and it may quote different figures):
    - Threshold error is 54–59 % lower than with non-hierarchical Bayes.
    - 80 % power to detect a threshold shift needs 10 participants instead of 17.
  - The rectified-logistic curve beats logistic-4 by cross-validated ELPD.
  - Among fixed allocations, **one sample per intensity, with no repeats, is the most efficient**.
  - Physiology results: lateral SCS has lower thresholds than midline SCS, and TMS thresholds are higher after SCI.
- **How we use BED:**
  - Each (rat, contact, muscle) curve is a task. The plan is 2 contacts per rat × muscle, giving 96 monopolar and 96
    bipolar tasks. τ = 0.8, 20 queries.
  - The rectified-logistic and logistic-5 fits are run as comparators on the random design.
  - **E2:** monopolar GP (EIG) 8 vs TabPFN (EIG) 10; bipolar 10 vs 13 (30–41 % of cells never reach τ).
  - Small-budget gap: on random at 8 queries, *off-the-shelf* TabPFN-2.5 reaches R² 0.683 vs 0.742 for the
    rectified-logistic fit.
  - That gap is why hbMEP rat is the primary replay target of the finetuned TabPFN arm. That arm has no results yet.
- **Alignment: 7/10.**
  - The paper's goal is accurate whole-curve estimation from few samples, and it studies sample allocation, so it is close
    to ours.
  - It falls short because the design is fixed (not sequential), and it pools across subjects, which we do not do.
  - The adaptive version, **onMEP** (Tyagi et al. 2026, https://arxiv.org/abs/2610.15000; EIG over the curve parameters),
    is the closest BED precedent. Cite it as related work; it does not raise this rating.

---

## Slide 5 — SPARC 9: rat cervical VNS pulse-parameter sweep (Ward et al.)

- **Description:** Purdue (Ward, Powley lab). Rats with left cervical VNS and 7 currents × 4 pulse widths, each of the
  28 combinations delivered once in random order.
  - Responses are the vagal compound action potential (CNAP), split into AUCs per fibre class (Aα/β, Aγ, Aδ, B, C), plus
    antral EMG.
  - The dataset has 4 groups: cervical 10 Hz (12 rats), cervical 5 Hz (5), ventral gastric branch (5) and gastric-
    stimulation hotspots (13 × 2 sessions).
  - MATLAB v7.3; 47.6 MB.
- **Parameters:**
  - Current: 0–1.2 mA in 0.2 mA steps (7).
  - Pulse width: 0.1 / 0.2 / 0.4 / 0.8 ms (4).
  - Frequency is fixed per animal (5 or 10 Hz), so it is confounded with animal and batch.
  - Site is categorical.
- **Problem:** vagus nerve stimulation, i.e. fibre-selective recruitment and its effect on gastric activity.
- **Paper:**
  - Dataset: https://sparc.science/datasets/9, DOI 10.26275/qh3q-elj6.
  - The record's "described by" paper is Ward et al. 2015, *IEEE TNSRE* 23:475, https://doi.org/10.1109/TNSRE.2014.2351271.
  - No results paper exists for this sweep itself. The only other write-up is a BMES 2017 abstract that ships with the
    dataset.
  - Wernisch et al. 2024, *J Neural Eng* 21:026019, https://doi.org/10.1088/1741-2552/ad33ae, uses SPARC 9 v4 as a BO
    benchmark.
- **Paper objective and results:**
  - **Ward 2015:** a closed-loop "autonomous neural control" platform adjusts VNS from measured nerve activation, and
    learns to recruit a target proportion of A/B/C fibres efficiently in rats. It is the rig and method paper.
  - **Wernisch 2024:** online GP-BO of nerve stimulation. On SPARC 9 (12 rats, maximum eCAP over the 28 cells, one GP
    simulator per rat), BO matches or beats grid search after 13 evaluations. It was then validated in pigs.
- **How we use BED:**
  - A 2-D current × width map per rat and CNAP class (cervical only). Subset: 7 rats × 5 classes = 35 tasks.
  - τ = 0.6 (0.5 also shown in the sweep).
  - **E2:** GP-MLL 8 vs TabPFN-2.5 10 queries (24 % of TabPFN cells censored).
  - Caveats:
    - There is one trial per cell, so the ground truth is noisy and has no reliability ceiling.
    - The antral EMG is not monotone, so it is effectively noise.
    - GP-MLL failed on the raw Aα/β and C scales. Since 2026-11-30 every BED run uses online min-max y, so the E2 numbers
      are free of that failure.
  - Answers only "fewer queries", not extrapolation.
- **Alignment: 5/10.**
  - Against Ward 2015: 4. That paper is closed-loop control toward a fibre-selectivity target, i.e. optimisation and not
    mapping.
  - Against Wernisch 2024: 6. Base score 5: a GP surrogate under few queries, but it seeks the optimum. +1 for the same
    grid.
  - SPARC 9 is a useful 2-D benchmark, and its prior BO use (Wernisch) gives us the direct BED-vs-BO contrast to cite.

---

## Slide 6 — Data completeness check (do we hold the whole release?)

| Dataset | Full release | On disk | Gap |
|---|---|---|---|
| hbMEP (Zenodo 15875078, v07132025, CC BY 4.0) | **3 CSVs:** `rat_scs.csv` 2.2 MB, `human_tms.csv` 0.6 MB, `human_scs.csv` 1.8 MB | all 3 (human CSVs fetched 2026-12-09, md5 verified) | None. The paper uses all three arms; the BED runs use the rat file only. |
| NINDS (data.ninds.nih.gov) | 3 files: README.txt 1.4 kB, APB zip 22 MB, ADM zip 334 MB | both zips, extracted | `README.txt` is not on disk (1.4 kB). Content gaps: 8 APB people have only `.txt` amplitude tables; ADM `NT4_HV_02` is off-grid and `11PA` has no cursors. APB: 34 people = 26 `.cfs` + 8 `.txt`-only. Runs use the 19 NT05-family recordings; the 7 TW1A recordings are excluded because their intensity is inferred. ADM: 48 usable, runs use 24 (seed 42). |
| SPARC 9 v4 | 133 files, 47.6 MB | all 96 session `.mat` files (48 sessions × derived + ephys), plus plot script, README.docx, plog, subjects and description sheets (~40 MB) | Docs only: `files/README`, `submission.xlsx`, 2 manifests, 3 sample JPGs, the BMES 2017 abstract PDF (~2 MB). 24 more listed files are not browseable (likely platform metadata). The gastric-branch and hotspot groups are downloaded but unused. |
| In-house 7×7×7×10 | 1 `.mat` + README | yes | Complete. The README does not describe the file's layout. |

---

## Slide 7 — Deferred / excluded datasets (screening closed 2026-12-05)

The four active sets already span a 1-D curve (NINDS, hbMEP), a 2-D grid (SPARC 9) and a 3-D waveform grid with 10 repeats
(in-house). Each extra set would cost a licence/ethics review, a loader and a full GPU run.

- **hbMEP human TMS + intra-op SCS** (same Zenodo record and paper as Slide 4).
  - TMS: 27 people (SCI vs uninjured), %MSO, 6 muscles, about 61 pulses each (either ~8 intensities × 7–8 repeats, or
    ~60 distinct intensities).
  - SCS: 13 surgical patients (26 curve sets: midline vs lateral), 0–8 mA, 4 muscles.
  - Checked on the fetched files:
    - TMS has 1,843 rows: 27 people (13 SCI, 14 uninjured). A curve has a median of 78 pulses at 12 distinct intensities
      (0–97 % MSO). Both sides are recorded as AUC and peak-to-peak, including FDI.
    - SCS has 1,150 rows: 13 patients × lateral / midline. A curve has a median of 40 pulses at 14 currents (0–10 mA).
      There are 6 muscle columns (trapezius, deltoid, biceps, triceps, APB, ADM), not 4.
  - *Deferred:* a permission note is recorded and the files are on disk (2026-12-09). Reopening them as Hyp D
    datasets would undo the 2026-12-05 decision to close screening.
- **SPARC 130** (Hoey… Hubscher 2021, *Sci Rep* 11:3268): rat lumbosacral epidural stimulation for bladder and bowel
  after SCI.
  - 35 rats; frequency (5) × intensity (6) × electrode configuration; pressure and EMG responses.
  - *Deferred:* 55 GB of continuous Spike2 recordings, so responses would have to be defined by us.
- **SPARC 163** (Nicolai et al. 2020, *J Neural Eng* 17:046017): off-target effects of clinical-lead VNS in 12 pigs.
  - Amplitude only (1-D), with vagal CAP and neck EMG responses. Laryngeal activation starts at about 0.3 mA.
  - *Deferred:* 68 GB of TDT recordings, and only one train per amplitude.
- **SPARC 229** (Ludwig lab; no paper listed): VNS mapping in 7 pigs, amplitude × location along the vagus.
  - *Deferred:* 89 GB, TDT format, electrode positions must be recovered.
- **SPARC 349** (BIOS; described by the Wernisch 2023 preprint): VNS → heart rate in 2 pigs, current × frequency.
  - *Deferred:* only 2 animals; ΔHR must be computed from ECG. It is the pig arm of the Wernisch BO paper.
- **Zenodo 16746532** (Güemes; likely Kasavetov et al. 2026, *J Mater Chem C*, unverified): coated vs uncoated rat
  sciatic cuffs.
  - Amplitude 5–30 µA (9 levels) × cuff, tibialis anterior EMG, 4 rats.
  - *Deferred:* an electrode-materials study. The data are Python pickles, which can execute code when loaded.
- **Mendeley rmj2kngzbp** (McLaughlin; likely Berwal et al. 2024, *Neurosurgery*, unverified): human high-resolution
  SCS paddle mapping, 21 patients.
  - *Excluded:* the amplitude ramp is adaptive and censored, so it is not replayable.
- **5d_rat 4×4×4 slices** (in-house): used only to test the engine, not as a candidate.
