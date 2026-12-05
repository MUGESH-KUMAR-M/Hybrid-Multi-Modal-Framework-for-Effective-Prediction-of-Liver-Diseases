# Track E – Prognosis of HCC after TACE from paired CT + clinical data

*Main plan of the project since 2026-12-04 (multimodal only: single-modal NAFLD work removed). Everything marked
**verified** was checked from the repository API, the data descriptor or the data; everything marked **to verify** is
not yet confirmed and must not be claimed.*

## 0. Intended use (fixed 2026-12-03)

- **Population:** adults with hepatocellular carcinoma (HCC) who have just had their **first TACE**.
- **Output:** a **risk score** for each patient (higher = shorter expected survival) and the **probability of being
  alive at 1, 2 and 3 years** after that first TACE (overall survival).
- **Not covered:** it does not predict whether a patient has liver disease, and it does not apply to other liver
  conditions or other HCC treatments.

## 1. Why this track

- The project is multimodal AI only: image and clinical data must come from the same patients. No public NAFLD dataset
  has same-patient images + labs (the Phase 1 Mendeley set was shown to be falsely paired), so the project uses HCC.
- Hepatocellular carcinoma (HCC) treated with transarterial chemo-embolisation (TACE) has **two open, paired
  datasets**: pre-treatment CT + labs + survival for the same patients. One is used to develop the model and the
  other, from another country, to test it.
- The question is **prognosis, not diagnosis**: after the first TACE, how long will this patient live, and when will
  the tumour progress? Clinicians currently use simple scores (HAP, mHAP-II, ALBI, six-and-twelve, BCLC). A model has
  to beat these to be useful.

## 2. Data (verified 2026-12-03)

| | WAW-TACE (development) | HCC-TACE-Seg (external test) |
|---|---|---|
| Source | Zenodo 12741586, Poland, CC BY 4.0 | TCIA doi:10.7937/TCIA.5FNA-0924, MD Anderson (USA) 2002–2012, CC BY 4.0 |
| Patients | 233, treatment-naive, TACE monotherapy | 105 (uninodular 52, multinodular 53 – **verified** 2026-12-04; the earlier "single-tumour only" was wrong) |
| Imaging | multiphase CT; 377 tumour masks; organ masks; radiomics | 572 CT series + 105 DICOM-SEG (liver, viable/necrotic tumour, vessels); **2 studies per patient: pre and post** |
| Clinical | age, sex, etiology, lesion number/diameter/LI-RADS, albumin, bilirubin, INR, creatinine, AFP, ALT, Child-Pugh, BCLC (A/B); **no missing labs** | age, sex, Child-Pugh, BCLC, AFP, tumour size, CLIP, Okuda, TNM, TACE type, hepatitis, cirrhosis, PVT (**verified** from the IDC v25 clinical table, 105 × 59). **No albumin, bilirubin, INR**; tumour size only 53/105; BCLC A 12 / B 24 / C 66 / D 3 (WAW: A/B only) |
| Outcomes | OS in days from first TACE (170/233 deaths, median 871 d); progression (56 events) | OS and time-to-progression (TTP in weeks) |
| Comparator scores | HAP, mHAP-II, ALBI-TAE, six-and-twelve, BCLC, Child-Pugh (supplied) | CLIP, Okuda, BCLC, Child-Pugh (supplied); HAP/mHAP-II/ALBI **not computable** (no albumin/bilirubin) |
| Etiology | viral 114, alcohol 86, other 33, NASH 0 | **to verify** |

Downloads: `scripts/download_hcc_tace.py` (Zenodo MD5 per file; TCIA zip test + DICOM count per series) into
`/mnt/e/datasets/`, linked as `data/raw/waw_tace` and `data/raw/hcc_tace_seg`. Registry: `src/hcc/registry.py`.

## 3. Leakage rules (non-negotiable)

1. **Inputs are pre-treatment only.** In WAW-TACE these are never inputs: `tace_number` (sessions over follow-up:
   longer survivors receive more), `initial_tace_answer`, `initial_LR_TR`, `if_nonV`, `nonv`, `time_to_nonv`
   (response measured after TACE), and the outcomes. This is enforced by `tests/test_hcc_registry.py`.
2. **HCC-TACE-Seg: only the pre-procedural CT study** (the earlier study date, the one with segmentation). Post-TACE
   CT shows the treatment result.
3. HCC-TACE-Seg is opened for evaluation **once**, after the model bundle is frozen and its hash is committed.
4. Patient-level splits; all scaling, imputation and feature selection are fitted inside training folds.
5. Radiomics are recomputed with **one** pipeline (same settings, same masks type) for both cohorts. The supplied
   WAW-TACE radiomics table is used only to check our extraction against theirs.

## 4. Questions and pre-registered hypotheses

| ID | Hypothesis | Test | Supported if |
|---|---|---|---|
| E1 | Clinical + CT beats clinical alone for overall survival | ΔC-index (Uno) on HCC-TACE-Seg, paired bootstrap | lower 95 % CI > 0 |
| E2 | The best model beats the best existing score (mHAP-II / ALBI-TAE / six-and-twelve) | same; plus time-dependent AUC at 1 and 2 years | lower 95 % CI > 0 |
| E3 | Fusion with sensitivity/uncertainty gating (CSG idea) beats simple late fusion | internal repeated CV + external | ΔC-index CI > 0 (otherwise report the simpler model) |
| E4 | Predicted 1- and 2-year survival is calibrated after transport | calibration slope / observed vs predicted (KM) at 1 and 2 y | slope 0.8–1.2 after recalibration-in-the-large |

A negative result for E1–E3 is reported as such. The comparison with existing scores is the headline either way.

## 5. Methods

- **Outcome models:** Cox PH (reference) → penalised Cox → random survival forest → DeepSurv / discrete-time neural
  survival. A complex model replaces Cox only if it wins on development CV and stays calibrated.
- **Clinical features:** the shared set across both cohorts, fixed once the TCIA spreadsheet is read (expected: age,
  sex, Child-Pugh, BCLC, AFP, tumour size, tumour number).
- **CT features:** (a) radiomics from the tumour mask and liver, portal/arterial phase; (b) a frozen pretrained CT
  encoder on tumour-centred crops (backbone chosen after checking its licence and weights). No training from scratch
  on 233 patients.
- **Fusion:** early (concatenate) vs late (stack the two risk scores) vs gated cross-attention (CSG-Fusion re-used
  from Phase 1, with a survival head).
- **Uncertainty and explanation:** bootstrap/ensemble spread → abstain flag; SHAP for clinical features; tumour-mask
  occlusion maps for CT; counterfactuals limited to *modifiable* labs are **not** meaningful for prognosis and are not
  used here.
- **Metrics:** Harrell's and Uno's C-index, time-dependent AUC (1 y, 2 y), integrated Brier score, calibration at
  1 and 2 y, decision curves; 1,000 × bootstrap CIs. Reporting: TRIPOD+AI.

## 6. Known differences between the cohorts (sensitivity analyses)

- Era and technique: 2002–2012 conventional and DEB-TACE (USA) vs the WAW-TACE period (Poland).
- HCC-TACE-Seg is about half multinodular (not single-tumour only); tumour size must come from the DICOM-SEG masks
  (clinical `tr_size` is missing for 52/105). Stage mix differs strongly (BCLC C 66/105 vs none in WAW-TACE): report
  results by BCLC stage and expect recalibration.
- Time units: days vs weeks (convert to days).
- CT protocols differ → resample to common spacing, intensity window per phase, phase matching (arterial/portal).
- Etiology mix may differ (**to verify**).

## 7. Steps and timing (Phase 2 weeks 2–9)

| Week | Step | Exit check |
|---|---|---|
| 1 | Downloads verified; read the TCIA clinical spreadsheet; build `data/processed/hcc_tace/` tables; fix the shared feature set | tables + data card; leakage tests pass |
| 2 | Pre-register E1–E4 (`configs/phase2/hypotheses_track_e.yaml`); clinical Cox + score baselines (internal CV) | baseline C-indices with CIs |
| 3–4 | CT pipeline: DICOM → NIfTI, phase selection, resampling, masks; radiomics + frozen-encoder features | feature tables; extraction check vs supplied radiomics |
| 5–6 | Survival models + fusion variants, repeated patient-level CV | one model per variant |
| 7 | Freeze bundle → **one external run** on HCC-TACE-Seg | E1–E4 evaluated |
| 8–9 | Sensitivity analyses, explanation figures, thesis chapter | chapter draft |

## 8. Honest limits

- 233 + 105 patients: confidence intervals will be wide; claims stay at the level the CIs allow.
- Both cohorts are TACE-treated HCC with mostly viral/alcohol cirrhosis; results do not transfer to NAFLD-related HCC
  or to other treatments without new data.

## 9. Clinical model – development and internal validation (2026-12-03)

Code: `src/hcc/clinical_model.py`, `scripts/run_hcc_clinical_model.py`, `scripts/predict_hcc_survival.py`;
results: `results/hcc_tace/clinical_model.{md,json}`, figures in `results/hcc_tace/figures/`; 42 tests pass.

**Cohort facts that shape the evaluation.** WAW-TACE: 233 patients, 170 deaths; observed survival 73.4 % / 53.2 % /
40.2 % at 1 / 2 / 3 years; median follow-up 1,790 days (reverse Kaplan–Meier). Every patient still alive was followed
for ≥ 1,027 days, so **1- and 2-year outcomes are fully observed** (no censoring) and only 5 patients are censored
before 3 years. Albumin is recorded in g/dL (the codebook says g/L); AFP is extremely skewed (median 14.5, max 289,246
ng/mL) and enters as log10.

**Models** (10 × 5-fold CV, identical folds, out-of-fold predictions; penalty chosen by inner-CV partial
log-likelihood):

| model | Harrell C [95 % CI] | AUC 1 y / 2 y / 3 y | calibration slope 1 y / 2 y / 3 y |
|---|---|---|---|
| clinical Cox, 11 pre-TACE inputs | 0.676 [0.633, 0.723] | 0.740 / 0.736 / 0.711 | 1.39 / 1.27 / 0.98 |
| **compact Cox** (ALBI, log AFP, largest diameter, multifocal) | **0.671 [0.623, 0.714]** | 0.736 / 0.723 / 0.714 | 1.36 / 1.13 / 0.92 |
| random survival forest | 0.664 [0.627, 0.710] | 0.736 / 0.733 / 0.693 | 1.50 / 1.53 / 1.29 |
| mHAP-II (best existing score) | 0.637 [0.579, 0.673] | 0.724 / 0.698 / 0.657 | 1.47 / 1.13 / 0.74 |
| ALBI-TAE / HAP / six-and-twelve | 0.628 / 0.627 / 0.608 | – | – |

- Paired bootstrap ΔC vs mHAP-II: clinical Cox [+0.008, +0.094]; compact Cox [+0.004, +0.082]; RSF [+0.003, +0.074].
  The gain is real but small; the lower bounds are close to zero.
- Calibration-in-the-large is within ±0.015 at every horizon for the Cox models. A slope > 1 at 1 year means the
  1-year probabilities are slightly too cautious (bunched towards the average).
- Decision curve for "death within 1 year": the clinical model and mHAP-II give similar net benefit. The better
  ranking does **not** translate into a clear decision advantage at 1 year.
- Single-lesion subgroup (as in HCC-TACE-Seg): Cox models 0.703 vs mHAP-II 0.626.
- Strongest effects (unpenalised, per SD): ALBI HR 1.56, log AFP 1.33, tumour size 1.31, multifocal 1.19; female
  sex 0.76. Age, etiology, INR, creatinine and ALT add nothing. No proportional-hazards violation (all p > 0.1).
- **Primary model = compact Cox.** It is almost as discriminative as the 11-input model, better calibrated, needs
  5 raw inputs (albumin, bilirubin, AFP, largest diameter, number of lesions), and is the most transportable to
  HCC-TACE-Seg. Its inputs are the continuous versions of the existing scores' components, fixed in advance.
- Baseline survival of the compact model at the cohort-mean profile: 0.754 / 0.540 / 0.400 (1 / 2 / 3 y).

**Next:** (1) read the HCC-TACE-Seg spreadsheet and check that albumin, bilirubin, AFP and tumour size exist; if
albumin/bilirubin are missing, pre-specify a Child-Pugh variant before opening outcomes. (2) Freeze the compact
bundle (hash), then run the external test once. (3) CT branch: does the image add to the compact model (E1)?

## 10. CT add-on, internal (2026-12-04)

**Scope (decided 2026-12-04, final).** Multimodal AI only. The single-modal NAFLD tracks (A–D: NHANES, NHANES III,
Olmsted, Wuhan, Byra) and their code, results and documents were removed (recoverable from commit 0ec54fd6).

**E1, internal** (`scripts/run_hcc_ct_addon.py` → `results/hcc_tace/ct_addon.{md,json}`). The CT features were fixed
before the outcomes were looked at: largest-tumour volume and sphericity, liver volume and spleen volume (log2). They
are shape/volume only, so they hold across CT phases and can be computed on HCC-TACE-Seg. Each is the per-patient median
over phases, taken from the supplied radiomics. A planned tumour/liver ratio was dropped because in a log-linear Cox
model it equals log tumour − log liver.

| model (10 × 5-fold CV, same folds) | Harrell C [95 % CI] | AUC 1 / 2 / 3 y |
|---|---|---|
| compact Cox | 0.671 [0.625, 0.714] | 0.736 / 0.723 / 0.714 |
| CT-only Cox | 0.553 [0.509, 0.606] | 0.564 / 0.559 / 0.567 |
| compact + CT Cox | 0.661 [0.620, 0.707] | 0.726 / 0.707 / 0.699 |
| mHAP-II | 0.637 [0.579, 0.673] | 0.724 / 0.698 / 0.657 |

- ΔC (compact + CT − compact): [−0.024, +0.007]. Adding CT lowered the C-index in all 10 repeats (mean −0.010).
  **E1 is not supported internally.**
- Reading: the compact model already holds the CT information that predicts survival, through the radiologist's
  largest diameter and lesion count. Volumes from the masks add noise, not signal, at n = 233.
- Consequence: the **compact clinical Cox stays the primary model** for the frozen external run. The planned CT steps
  still answer E1/E3 properly: our own radiomics extraction (texture, arterial/portal phase matched), then frozen CT
  encoder features. They are reported whatever the result. A negative E1 is a valid thesis result.

**Still blocked:** the HCC-TACE-Seg clinical spreadsheet. On 2026-12-04 the TCIA website timed out while the NBIA
image API worked. Image download: 483/677 series. WAW-TACE CT zip: resumed (about 3.8 of 10.4 GB).

## 11. Full fusion: CT texture + early vs late fusion, internal (2026-12-04)

`scripts/run_hcc_fusion.py` → `results/hcc_tace/fusion.{md,json}`. Pre-specified in the script docstring before running.

- **CT block:** the 4 shape/volume features (§10) + 5 PCA components of 93 tumour intensity/texture radiomics from the
  **arterial phase** (phase 1 = the phase with hand-drawn tumour masks; phase codes inferred from mean tumour HU:
  0 native 39, 1 arterial 69, 2 portal 82, 3 delayed 69). Arterial 219, portal fallback 12, missing 2. Yeo-Johnson,
  scaling and PCA are fitted inside each training fold (89 % of texture variance kept).
- **Early fusion** = one penalised Cox on compact + CT. **Late fusion** = stacking of the two branch risks, with branch
  risks computed out-of-fold inside the training fold.

| model (10 × 5-fold CV) | Harrell C [95 % CI] | AUC 1 / 2 / 3 y |
|---|---|---|
| compact Cox (clinical) | 0.671 [0.625, 0.714] | 0.736 / 0.723 / 0.714 |
| CT-only Cox | 0.550 [0.500, 0.600] | 0.562 / 0.564 / 0.568 |
| early fusion | 0.650 [0.610, 0.697] | 0.713 / 0.693 / 0.685 |
| late fusion | 0.665 [0.624, 0.709] | 0.730 / 0.715 / 0.705 |
| mHAP-II | 0.637 [0.581, 0.672] | 0.724 / 0.698 / 0.657 |

- ΔC late fusion − compact: [−0.011, +0.004]; early fusion − compact: [−0.037, +0.004]; late − early: [−0.002, +0.028].
- **E1 and E3 are not supported internally.** CT alone carries weak prognostic signal (C 0.55). Late fusion protects
  the clinical model from CT noise better than early fusion (it is always lower than compact Cox by only 0.006 on
  average), but it adds nothing.
- Reading for the thesis: the fusion is built and validated correctly on truly paired data. With n = 233 the
  CT-derived information that predicts survival is already in the radiologist's tumour size and lesion count.
  **The compact clinical Cox stays the primary model.** Late fusion is the multimodal model carried to the external
  test, so E1 gets one confirmatory answer on HCC-TACE-Seg (after re-extracting radiomics with the same settings).
- Still open: frozen CT encoder features (needs the CT zips; WAW-TACE CT download is still running) and the
  HCC-TACE-Seg clinical spreadsheet.

## 11. Transport to HCC-TACE-Seg: facts that fix the external model (2026-12-04, inputs only)

Checked on the clinical table's **input columns only**; outcomes stay unopened until the bundle is frozen (one earlier
`head()` displayed the outcomes of 3 patients – HCC_024/045/050 – nothing was analysed).

- No albumin, bilirubin or INR → the compact model (ALBI) cannot be applied. **Pre-specified transport model:**
  Child-Pugh class (B/C vs A) + log10 AFP + log2 largest tumour diameter + multifocal, fitted on WAW-TACE. The diameter is
  measured from the tumour masks with **one implementation for both cohorts** (`src/hcc/ct_measure.py`: WAW-TACE NRRD
  masks, HCC-TACE-Seg DICOM-SEG tumour segment), never the radiologist's `lesion1_diameter` on one side and a mask on
  the other. Other inputs: WAW `cps`, `lab_afp`, `lesions_number`; HCC-TACE-Seg `cps`, `afp`, `tumor_nodul`.
- Forbidden as inputs (post-TACE or outcome): `ttp`, `censored_0_progressed_1`, `os`, `death_1_*`, `interval_fu`, all
  `c_*_easl/recist/mrecist*`.
- Pairing check before use: SEG tumour diameter vs `tr_size` where present (53 patients).

## 12. Shared CT measurement, transport model frozen (2026-12-04)

**CT measurement** (`src/hcc/ct_measure.py`, `scripts/build_hcc_ct_measurements.py` → `results/hcc_tace/ct_measurements.md`).
One implementation for both cohorts: largest in-plane Feret diameter of the largest tumour, tumour volume, component
count. WAW-TACE masks are one NRRD per tumour and some have their own grid (cropped/resampled, non-axial direction), so
each is reoriented to LPS and measured in its own grid. HCC-TACE-Seg: segment "Mass" of the DICOM-SEG, frames placed on
the slice grid by z position (gaps kept), axial orientation checked.

| check (inputs only) | result |
|---|---|
| patients measured | WAW 233/233, HCC-TACE-Seg 105/105 (every SEG on the earlier, pre-TACE study) |
| WAW mask diameter vs radiologist `lesion1_diameter` | Spearman 0.87, median ratio 1.10 |
| WAW mask diameter vs supplied pyradiomics Maximum2DDiameterSlice | Spearman 0.69 (their "largest tumour" mask/phase differs from the hand-drawn file used here) |
| HCC-TACE-Seg SEG diameter vs sheet `tr_size` (n = 53) | Spearman 0.65, median ratio 1.25 |
| median diameter | WAW 51 mm, HCC-TACE-Seg 71 mm (more advanced cohort: BCLC C 63 %) |

**Transport model** (`scripts/run_hcc_transport_model.py` → `results/hcc_tace/transport_model.md`), pre-specified in §11.

| model (WAW-TACE, 10 × 5-fold CV) | Harrell C [95 % CI] | AUC 1 / 2 / 3 y |
|---|---|---|
| transport Cox (Child-Pugh B/C, log AFP, CT-mask diameter, multifocal) | 0.648 [0.604, 0.694] | 0.730 / 0.709 / 0.665 |
| same with radiologist diameter | 0.643 [0.597, 0.690] | 0.693 / 0.699 / 0.681 |
| compact Cox (ALBI; not transportable) | 0.671 [0.628, 0.714] | 0.736 / 0.723 / 0.714 |
| mHAP-II | 0.637 [0.579, 0.673] | 0.724 / 0.698 / 0.657 |

- Mask diameter works as well as the radiologist's (ΔC [−0.016, +0.022]), so CT supplies a transportable input.
- Losing ALBI costs about 0.02 C (ΔC vs compact [−0.051, +0.009]); this is the price of transport.
- **Frozen bundle:** `results/hcc_tace/transport_cox_bundle.json`, SHA-256
  `279d56bcd26d98e6ca114f91cb6e6a8096568f1bcf9473552d8d37a34b576a38` (also in `config/frozen_bundles.json`, checked by
  `tests/test_hcc_tcia.py`). HR per SD: Child-Pugh B/C 1.18, log AFP 1.28, diameter 1.33, multifocal 1.14.
- HCC-TACE-Seg outcomes are split into a read-only sealed file and **not opened**. The single external run waits until
  the CT-fusion model (radiomics re-extracted with one pipeline, or frozen Merlin CT-encoder features) is frozen too,
  so both are evaluated in the same, only, opening.

**Next:** (1) WAW-TACE CT zips → frozen CT encoder (Merlin, public abdominal-CT weights, `stanfordmimi/Merlin`) +
re-extracted radiomics on both cohorts; (2) freeze the fusion model; (3) one external run: transport Cox, fusion,
Child-Pugh, BCLC, CLIP, Okuda on HCC-TACE-Seg (OS weeks × 7 → days).

## 13. Frozen CT encoder (Merlin) and the single external test (2026-12-05)

**CT encoder** (`scripts/extract_merlin_embeddings.py`, separate `merlin` conda env, `pip install merlin-vlm`). Merlin
image encoder (I3D ResNet-152, CLIP-trained on abdominal CT + reports + EHR codes; MIT licence), frozen; all 1,208
tensors checked equal to the published checkpoint. Merlin preprocessing (RAS, 1.5 × 1.5 × 3 mm, HU −1000…1000,
224 × 224 × 160). Series rule, same for both cohorts: **the CT series on which the tumour was segmented** (WAW: phase
of the hand-drawn mask; HCC-TACE-Seg: series referenced by the DICOM-SEG – 104 via ReferencedSeriesSequence, HCC_048
by exact slice-position match because its SEG carries no image reference). All 105 HCC-TACE-Seg series lie in the
pre-TACE study.

**Multimodal model** (`src/hcc/fusion.py`, `scripts/run_hcc_merlin_fusion.py`): transport Cox + Cox on 5 PCs of the
embedding, stacked on inner out-of-fold risks. WAW internal: fusion 0.656 [0.617, 0.708] vs transport 0.648
(ΔC [−0.013, +0.037]; +0.008 in 10/10 repeats) – E1 internal not supported. Frozen, SHA-256 `ac439941…14fc0f`,
committed in `a8f3fb19` before the outcomes were opened.

**External test** (`scripts/run_hcc_external_test.py` → `results/hcc_tace/external_test.md`; first opening recorded in
`results/hcc_tace/EXTERNAL_OPENED`). HCC-TACE-Seg n = 105, 93 deaths, median follow-up 2,764 d.

| model / score | Harrell C [95 % CI] | AUC 1 y / 2 y |
|---|---|---|
| late fusion (transport + Merlin) | 0.618 [0.552, 0.676] | 0.720 / 0.666 |
| transport Cox | 0.608 [0.537, 0.669] | 0.714 / 0.644 |
| Merlin branch alone | 0.586 [0.522, 0.649] | – |
| CLIP score | 0.609 [0.545, 0.666] | 0.756 / 0.643 |
| BCLC / Okuda / Child-Pugh class | 0.549 / 0.546 / 0.531 | – |

- **E1 external: not supported** (fusion − transport ΔC [−0.009, +0.030]); the direction matches the internal result.
- **E2 external: not supported** (transport − CLIP [−0.049, +0.048]; fusion − CLIP [−0.034, +0.055]). Both models beat
  BCLC, Okuda and Child-Pugh by point estimate; CLIP already combines tumour morphology, AFP, Child-Pugh and portal
  vein thrombosis.
- **E4: not met.** Cox calibration slope 0.44 (transport) / 0.51 (fusion); predicted 1-year survival 0.64 / 0.65 vs
  Kaplan–Meier 0.78, 2-year 0.41 / 0.43 vs 0.51. The models rank patients but their absolute risks are too extreme and
  too pessimistic for this cohort; a local recalibration would be needed before clinical use.
- Shift: 10/105 tumour diameters and 2/105 AFP values lie outside the WAW-TACE 1–99th percentile range.

**Thesis conclusion (Track E).** A paired CT + clinical model was built leakage-free, frozen, and tested once on an
external cohort from another country and era. It discriminates (C ≈ 0.61–0.62), slightly better than BCLC, Okuda and
Child-Pugh and level with CLIP. CT contributes a transportable tumour size measurement and a frozen foundation-model
embedding whose gain is small and consistent (+0.008 internal, +0.010 external) but not statistically significant at
n = 233 / 105.

## 14. Phase-2 branch notebook, reproduced locally (2026-12-05)

The `Phase-2` branch (R. T. J., 2026-12-04) holds `WAW_TACE (Multimodal_Framework).ipynb`, its inputs
(`clinical_features.csv`, 26 baseline clinical variables; `ctfm_3d_embeddings.parquet`, 512-d whole-cube + 512-d
tumour-masked CT-FM embeddings of the tumour-centred CT; `feats_bundle.zip`) and had never been executed. Copied to
`notebooks/` with only the configuration patched (local paths to `notebooks/phase2_inputs/` and the verified
`data/raw/waw_tace/`; install only missing packages; device report: CUDA for PyTorch, all CPU cores for
scikit-survival). Executed end-to-end without errors (≈6 min; the neural arm `USE_RESDEEPSURV` stays off as the
notebook pre-specifies). Checks: no post-TACE columns in the inputs; units inferred correctly (albumin g/dL,
bilirubin mg/dL); all transforms/PCA/tuning/stacking inside the outer folds.

Results (nested 5 × 5 CV): anchor 0.676; Opt_Clin_Calib 0.690 (PRIMARY 1 ΔC +0.014 [+0.001, +0.028], improved);
Opt_MM_Calib_Stack 0.700 (PRIMARY 2 ΔC +0.010 [−0.003, +0.024], not significant; vs anchor +0.025 [+0.008, +0.042]).
The imaging increment agrees with Track E (+0.008 internal / +0.010 external for Merlin). Not transportable to
HCC-TACE-Seg as built (needs albumin, bilirubin, INR, scores; CT-FM extraction code not provided).
