# Semester 8 – Phase 2 Plan (v3, NAFLD-only, verified data)
## Explainable, externally validated NAFLD detection and fibrosis triage from routine markers and ultrasound

*Project title unchanged: "A Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease (NAFLD)".*

> **Superseded on 2026-12-04:** the project now uses paired data only (Track E, HCC after TACE; see
> `docs/Track_E_HCC_TACE_Prognosis_Plan.md`). New title: "A Hybrid Multi-Modal Framework for Effective Prediction of
> Liver Disease: Survival prognosis of hepatocellular carcinoma after TACE from paired CT and clinical data". Tracks A–D
> below are archived together with their data (`data/archive_unpaired/`).

| Item | Value |
|---|---|
| Version | v3 – 2026-12-02. **Supersedes v2** (`docs/archive/Semester8_Phase2_Plan.md`, 2026-12-01) |
| Evidence base | `docs/Phase2_Dataset_Research.md` (dataset verification, quality, baselines); `results/external/*.json`; `src/external_data/registry.py` |
| Why v3 | v2 was built on the Mendeley 87-patient set and planned AUL as its external test. Both are now known to be focal-liver-mass images, not NAFLD (87/87 Mendeley images are byte-identical AUL copies). v3 rebuilds the plan on NAFLD datasets that were verified from their original sources. |
| Ground rule | Every number is read from a result file. Every dataset is in the registry with its URL, SHA-256, licence and decision. Nothing is claimed for a dataset that was not opened. |


> **Update 2026-12-03 – Track E added.** N16 (paired NAFLD fusion) is replaced by **Track E: prognosis of HCC after
> TACE from paired pre-treatment CT + clinical data** (WAW-TACE, 233 patients, development; TCIA HCC-TACE-Seg,
> 105 patients, external test; both CC BY 4.0). Plan: `docs/Track_E_HCC_TACE_Prognosis_Plan.md`.

---

## 1. Objective (kept, made precise)

The objective stays the same: explainable, reliable prediction of NAFLD that combines several data sources. It is now stated so that real data can test it.

> Build and externally validate an explainable decision-support system that, from routine clinical markers and (optionally) a B-mode ultrasound image, (1) detects NAFLD, (2) triages people with NAFLD for significant/advanced fibrosis, (3) abstains when it is unsure, and (4) reports future-risk context only where longitudinal data support it.

The disease is **NAFLD/MASLD only**. Focal liver lesions, PBC, viral and alcohol-related liver disease are out of scope.

---

## 2. What changes from v2

### 2.1 Removed

| v2 item | Why removed |
|---|---|
| Target "NAFLD liver grade 0/1/2" on the Mendeley 87 as primary evidence | Images are AUL focal-mass copies; no patient-level image ↔ clinical link |
| E10 / P4 / O5 / Gate G3 – external validation on AUL | AUL is focal masses *and* the source of our images: neither relevant nor independent |
| E11 cross-dataset duplicate check | Done: 87/87 duplicates (`--audit` reproduces it) |
| E1 shortcut-free inpainting of the 87 images, E9 label sensitivity on id40/id60, E12 concept annotation of the 87 | All on invalid data. Concepts move to NHANES III graded features (N9). |
| ILPD / Mayo-PBC tabular pretraining (A3), CirrMRI SimCLR | Not NAFLD data (deleted 2026-12-02; recoverable from git history); A3 showed no benefit anyway |
| Gen-1 4-stage head and the UI strings "Fibrosis (F2)", "Cirrhosis (F3/F4)", "Cirrhosis Stage 3", "98.4 % Cirrhosis Activation" | No model or label supports them. See §8 for the file list. |

### 2.2 Changed

| v2 | v3 |
|---|---|
| Headline: multimodal fusion on 87 patients | Headline: **fibrosis triage within NAFLD from routine markers, temporally externally validated, calibrated, with abstention** (Track B), plus NAFLD detection (A), an image branch (C) and risk context (D) |
| 5×3 CV QWK on 87 rows | Development CV on NHANES 2017–18 (n = 4,443); **one frozen test** on NHANES 2021–23 (n = 5,089); second external test on Wuhan (if downloaded) |
| Ordinal 3-class (CORAL) | Binary, clinically defined targets: NAFLD (CAP ≥ 302); F≥2 (LSM ≥ 8.2) and F≥3 (LSM ≥ 9.7) within NAFLD. CORAL is kept only for the optional S0–S3 grade (N4). |
| Image branch on AUL-derived images | Image branch on Byra (biopsy, patient-grouped CV); Saudi set if access is granted |
| "Future risk" = model probability | Future risk only from time-to-event models (Olmsted, NHANES III), with stated horizon and calibration |
| Comparators: B1 logistic on 87 | Guideline comparators: FLI, HSI (steatosis); FIB-4 with 1.3 / 2.67 cut-offs and NFS (fibrosis); "refer all" in decision curves |

### 2.3 Improved (kept from v2, re-targeted)

| Component | Kept as | Change |
|---|---|---|
| `src/models/hepatofusion.py` (FT-Transformer / ResMLP encoders, evidential head, cross-attention, CSG gate) | Marker model family for Tracks A/B; image encoder for C | Binary heads; inputs = NHANES marker set |
| Calibration + abstention (v2 E7/E8, O4) | Core of the headline | Evaluated on the temporal external set; coverage targets per subgroup (sex, age band, BMI band, diabetes) |
| `src/explainability/` (SHAP, permutation, counterfactual, Grad-CAM) | XAI for A/B/C | Counterfactuals restricted to modifiable markers within plausible ranges; Grad-CAM on Byra only |
| `src/models/backbone_extractor.py` (DINOv2 etc.) | Image features for C | Already used for the Byra probe |
| API / dashboard | Serves the frozen A/B model with abstention | Mendeley demo labelled "provenance case study"; unsupported stage strings removed |

### 2.4 Added

| Added | Where |
|---|---|
| Verified data layer: registry, SHA-256 downloads, NHANES / NHANES III / Olmsted / Byra builders, provenance audit | `src/external_data/`, `scripts/prepare_external_datasets.py` |
| NAFLD baselines (A, B, D, C) with bootstrap CIs, calibration, development-fixed thresholds, net benefit | `scripts/run_external_baselines.py`, `results/external/baselines.md` |
| Exclusions that make labels mean NAFLD: excess alcohol, HBsAg, HCV (all cohorts) | `src/external_data/nhanes.py` |
| Fibrosis-within-NAFLD task and the guideline FIB-4 rule as comparator | X1 in the baselines script |
| Time-to-event risk module (Cox, C-index, KM calibration at horizon) | X2/X3; to be packaged as `src/risk/` |
| Tests for SAS fixed-width parsing, reserve codes, alcohol grams (both NHANES generations), fit-free scores, label cut-offs, registry scope, checksum refusal, provenance audit | `tests/test_external_data.py` (10 tests) |

---

## 3. Data (verified; details in the research doc §5–§6)

| Role | Dataset | n (eligible) | Labels |
|---|---|---|---|
| Development (A, B) | NHANES 2017–18 | 4,443 (NAFLD 1,234) | CAP/LSM (Eddowes cut-offs) |
| Temporal external test (A, B) | NHANES 2021–23 | 5,089 (NAFLD 1,315) | same |
| Second external test (A) | Wuhan NAFLD (Dryad, CC0) – downloaded and verified 2026-12-02; tabular only, no images | 1,592 (age ≥ 40); strict non-drinkers 1,072 | Ultrasound NAFLD (`FIB-4` column leaks the label → dropped) |
| Image branch (C) | Byra (Zenodo, CC BY 4.0) | 55 patients / 550 frames | Biopsy steatosis |
| Image external (C, optional) | Saudi NAFLD – **user agreement**; images only, no patient IDs → held-out test only | 384 patients | Biopsy steatosis + fibrosis |
| **Paired fusion (E), candidate** | ~~BEHSOF~~ **withdrawn**: on 2026-12-02 Figshare returned 410 "removed – did not adhere to figshare's terms and conditions" → excluded. Remaining routes: PGIMER RXL-FLFib (request form; blood tests not described), author requests, local hospital data with IEC approval | – | FibroScan CAP/LSM or US grade |
| Risk (D) | Olmsted NAFLD cohort | 17,549 | Dated incident events |
| Risk (D), concepts (N9) | NHANES III + 2019 LMF | 12,587; median follow-up 26.7 y | Ultrasound grade + 5 graded features; death |
| Legacy demo only | Mendeley 87 | – | Not evidence |

**Decisions:**
- No pooling across reference standards.
- External sets are touched once, after freezing.
- The NHANES unweighted results describe model performance. Population prevalence statements must use the survey weights.

---

## 4. Research questions and pre-registered hypotheses

Commit `configs/phase2/hypotheses.yaml` **before** any N2+ run, with the Holm correction across H1–H4.

| ID | Hypothesis | Test (on NHANES 2021–23 unless stated) | Supported if |
|---|---|---|---|
| **H1** (headline) | A marker model triages F≥3 within NAFLD better than FIB-4 | Paired bootstrap ΔAUROC (model − FIB-4); sensitivity at FIB-4's specificity; net benefit at 0.1–0.3 | ΔAUROC lower 95 % CI > 0, and net benefit ≥ FIB-4 and ≥ refer-all over thresholds 0.1–0.3 |
| **H2** | Calibrated abstention improves answered-case accuracy without abandoning subgroups | Risk–coverage curve; ECE; per-subgroup coverage | At 80 % coverage, answered-case AUROC gain CI > 0; ECE ≤ 0.05 after recalibration; every subgroup coverage ≥ 60 % |
| **H3** | NAFLD detection is at least as good as FLI and transfers to another country | ΔAUROC vs FLI on NHANES; AUROC + calibration on Wuhan | Non-inferior to FLI (margin −0.02); Wuhan AUROC lower CI > 0.75 |
| **H4** | Ultrasound images detect biopsy steatosis | Byra patient-grouped CV, 5 × 5 repeats | Patient-level AUROC lower bound > 0.80 (internal only; no generalisation claim) |
| Q5 (descriptive) | How strongly do NAFLD and FIB-4 relate to future events? | Cox HRs (Olmsted, NHANES III) | Report; no hypothesis |

The baselines already show the direction for H1. Model vs FIB-4 for F≥3: AUROC 0.776 vs 0.591. With the FIB-4 ≥ 1.3 rule, sensitivity is 0.40. H1 still has to be confirmed with the final, frozen model and the paired test.

---

## 5. Architecture

```
                      ┌──────────── routine markers (age, sex, BMI, waist, ALT, AST, GGT, ALP,
                      │             albumin, platelets, glucose/HbA1c, lipids)
                      ▼
          ┌─────────────────────────┐   p(NAFLD)        ┌──────────────────────────┐
          │ Track A marker model    │──────────────────▶│                          │
          └─────────────────────────┘                   │  Calibration (Platt /    │
          ┌─────────────────────────┐   p(F≥2), p(F≥3)  │  isotonic, dev-fitted)   │──▶ decision + abstain
          │ Track B fibrosis model  │──────────────────▶│  + abstention (τ fixed   │     + explanation
          │ (NAFLD-positive branch) │                   │  on dev)                 │
          └─────────────────────────┘                   └──────────────────────────┘
 optional ┌─────────────────────────┐   p(steatosis | image)        │
 image ──▶│ Track C image model     │───────────────────────────────┘ (shown separately; late fusion
          └─────────────────────────┘                                  only as a labelled demo)
          ┌─────────────────────────┐
          │ Track D risk context    │──▶ "people with a similar profile: observed 5-y rate …" (Olmsted)
          └─────────────────────────┘
```

- **Why late fusion is only a demo.** No verified dataset pairs NAFLD images with the same patients' labs. A fused probability therefore cannot be calibrated or validated, and the UI must show the image result next to the marker result rather than merged into it.
- **Model choice.** Logistic regression is the reference model. FT-Transformer/ResMLP (HepatoFusion encoders), CatBoost and TabPFN are candidates. A complex model replaces logistic regression only if it wins on the development CV *and* passes calibration on the development data.

---

## 6. Experiment registry (replaces v2 §9)

| ID | Experiment | Data | Compared with | Output / gate |
|---|---|---|---|---|
| N0 | Reproduce baselines from a clean clone (`prepare` + `run_external_baselines`) | all | stored `baselines.json` | identical to 3 decimals → G0 |
| N1 | Survey-weighted descriptive prevalence (NAFLD, F≥2, F≥3) | NHANES both cycles | published NHANES estimates | sanity check of the label pipeline |
| N2 | Tabular learners for A and B: LR, LR + splines, CatBoost, TabPFN, FT-Transformer, ResMLP; nested 5×5 CV | NHANES 2017–18 | LR | pick one per track |
| N3 | Feature sets: 11 original markers / 16 extended / + HbA1c, waist, platelets interactions; missing-indicator vs imputation | dev | N2 best | choose the smallest set within 0.01 AUROC |
| N4 | Optional S0–S3 steatosis grade with CORAL | dev | binary chain | report QWK; keep only if it adds information |
| N5 | Calibration: Platt vs isotonic, fit on dev OOF | dev → ext | uncalibrated | ECE, slope, intercept |
| N6 | Abstention: max-prob, margin, evidential u, ensemble disagreement; τ fixed on dev | dev → ext | no abstention | H2 |
| N7 | **Frozen external test** (one run, script + hash committed beforehand) | NHANES 2021–23 | FLI, HSI, FIB-4 (1.3/2.67), NFS, refer-all | H1, H3 |
| N8 | Sensitivity: exclude unknown alcohol; MASLD definition instead of NAFLD; complete-case; survey weights; subgroups (sex, age, BMI, diabetes, race/ethnicity) | ext | N7 | conclusions must hold |
| N9 | Concept explanations: predict NHANES III graded ultrasound features (liver–kidney contrast, brightness, deep attenuation, vessel blurring, gallbladder wall) from markers; concept bottleneck for NAFLD | NHANES III | N2 LR | concept AUROCs; faithfulness |
| N10 | SHAP + permutation + counterfactuals (modifiable markers only, plausible ranges, immutables fixed) | dev / ext | – | stability across folds; CF validity ≥ 0.9 |
| N11 | Image branch: frozen DINOv2 / ultrasound-FM probes vs fine-tuned CNN; patient-grouped 5×5 | Byra | DINOv2 probe (0.934) | H4; Grad-CAM sanity (randomisation test) |
| N12 | Second external test | Wuhan (verified) | HSI (FLI/NFS not computable: no waist/GGT/albumin); Wuhan-internal CV ceiling | H3 transfer; recalibration-in-the-large. Baseline: AUROC 0.764 [0.735, 0.792] vs HSI 0.768, calibration-in-the-large +0.32 |
| N13 | Risk module: Cox / penalised Cox for incident diagnosed NAFLD and diabetes; horizon calibration; decision curve at 5 y | Olmsted | age-sex model | report with caveats |
| N14 | Long-term mortality by NAFLD × FIB-4 category | NHANES III | – | HR table; KM curves |
| N15 | Footprint: CPU latency of the API (markers ± image) | – | – | p95 < 1 s markers, < 3 s with image |
| N16 (only if G-data passes) | Paired fusion: markers-only vs image-only vs late fusion vs HepatoFusion cross-attention; patient-grouped CV | a paired set obtained with written permission (PGIMER / authors / local hospital) | markers-only LR | fusion beats the better single modality with a CI excluding 0 |

---

## 7. Evaluation protocol

- **Splits.**
  - NHANES: development = 2017–18; test = 2021–23, used once.
  - Byra: by patient.
  - Olmsted: by matched set.
  - NHANES III: random 70/30, plus a sensitivity check by exam phase.
- **Metrics.**
  - Discrimination: AUROC with a 1,000× bootstrap CI.
  - Paired comparisons: paired bootstrap ΔAUROC; DeLong as a cross-check.
  - Accuracy at the cut-off: sensitivity/specificity/PPV/NPV at a threshold fixed on development data.
  - Calibration: Brier score, calibration slope and intercept, ECE, calibration plot.
  - Decision value: decision-curve net benefit over thresholds 0.05–0.4.
  - Risk models: C-index and Kaplan–Meier calibration at the horizon.
- **Leakage rules.**
  - All preprocessing (imputation, scaling, calibration, τ) is fit inside training folds.
  - No feature derived from the label: CAP or LSM never enters as an input.
  - Fit-free scores are comparators only, unless they are added explicitly as features in a separate, named variant.
- **Reporting.** Use TRIPOD+AI for the prediction models and STARD-style tables for the diagnostic comparisons, and list every excluded participant count.

---

## 8. Integration changes (code and UI)

| Change | Files |
|---|---|
| Package the A/B pipeline: `src/nafld/` (features, train, calibrate, abstain, explain) with a CLI and a saved bundle (model + calibrator + τ + feature schema + training data hash) | new |
| API v3: `POST /api/v3/assess` takes markers (+ optional image) and returns p(NAFLD), p(F≥2), p(F≥3), abstain flag + reason, top contributions, comparator scores (FIB-4, NFS, FLI) and the risk context text | `api/server.py` (keep the old routes for the legacy demo) |
| Remove unsupported disease/stage strings or replace them with Track B outputs | `frontend/src/app/batch/page.tsx:151-154`, `frontend/src/components/dashboard-shell.tsx:180,210`, `frontend/src/components/unified-clinical-dashboard.tsx:33-34`, `frontend/src/app/liver3d/page.tsx:186`, `frontend/src/components/interactive-liver-3d.tsx:43` |
| Label the 87-patient demo "Provenance case study – images are public focal-lesion images (AUL), not NAFLD" | dashboard + README |
| Move the Gen-1 code (`run_pipeline.py`, `src/train.py`, CMCHT checkpoints) to `legacy/` with a README | repo |
| Model card + data card (registry export) | `docs/` |

---

## 9. Roadmap (16 weeks, Dec 2026 – Mar/Apr 2027)

| Wk | Work package | Pri | Exit check |
|---|---|---|---|
| 1 | WP0 Hygiene: branch `phase2-nafld`; commit the data layer + docs; tag `phase1-final`; archive Gen-1 to `legacy/`; **Wuhan downloaded and verified (done 2026-12-02); BEHSOF found withdrawn (410) → excluded; submit the PGIMER request form; apply for the Saudi DUA** | P0 | data layer + docs committed; access requests sent; ready for G0 |
| 1–2 | WP1 Pre-registration: `hypotheses.yaml`, frozen test script, analysis plan | P0 | Committed before N2 |
| 2–4 | WP2 Learners and features (N2, N3, N4) | P0 | One model per track, with CIs |
| 4–5 | WP3 Calibration and abstention on dev (N5, N6) | P0 | τ and calibrator frozen |
| **5** | **M1 + G1: freeze A/B bundles; run N7 once** | | H1/H3 evaluated |
| 6–7 | WP4 Sensitivity and subgroups (N8), survey weights (N1) | P0 | Conclusions stable |
| 6–8 | WP5 Image branch (N11); Saudi set if access was granted | P1 | H4 evaluated |
| 7–9 | WP6 XAI: SHAP/permutation, counterfactuals, concepts (N9, N10) | P0 | XAI tables + figures |
| 8–9 | WP7 Risk module (N13, N14); Wuhan external (N12) | P1 | Risk tables; H3 transfer |
| **10** | **M2 + G2: system frozen; model card v1** | | – |
| 10–12 | WP8 Integration: API v3, UI changes from §8, Docker Compose | P0 | End-to-end demo; UI reads numbers from result files |
| 12–13 | WP9 Tests and CI (unit, golden, API contract, e2e) | P0 | CI green |
| 13–15 | WP10 Thesis, paper (TRIPOD+AI checklist), README / REPRODUCE | P0 | Draft to guide |
| **15** | **M3: review package** | | Thesis + paper + demo |
| 16 | Buffer / viva rehearsal | – | – |

### Decision gates

| Gate | When | Condition | If yes | If no |
|---|---|---|---|---|
| G0 | end wk 1 | N0 reproduces | continue | fix the pipeline first |
| G1 | wk 5 | H1 supported on the frozen test | headline = fibrosis triage beats FIB-4 | headline = calibrated NAFLD detection + abstention; H1 reported as a negative result |
| G1b | wk 5 | Calibration slope in [0.8, 1.2] after recalibration | deploy as is | deploy with recalibration-in-the-large and a warning; report |
| G2 | wk 10 | H2: subgroup coverage ≥ 60 % | ship abstaining model | per-subgroup τ or deferral rule; document |
| G-data | wk 3 | a same-patient ultrasound-image + blood dataset is in hand **with written permission**, and passes the audit (no default-filled rows, IDs match images) | yes → add N16; no → drop N16 and state in the thesis that fusion is demonstrated but not validated |

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Reviewers object that LSM is not biopsy | Use the Eddowes cut-offs, state PPV/NPV limits, add the Byra biopsy branch, and phrase outputs as "FibroScan would show …" |
| Unknown alcohol in about 26 % of participants | Sensitivity analysis (N8); MASLD/MetALD framing |
| External test reused by accident | One scripted run, hash of the model bundle committed beforehand, log kept |
| Model does not beat FIB-4 | Still publishable (calibration, abstention, temporal validation); report honestly |
| No paired multimodal data | State it as a limitation; keep fusion as a demo; collect data prospectively only with ethics approval |
| Guide expects the original 87-patient fusion study | Present the provenance audit (`--audit`) with the evidence; offer the 87-set as a negative case study chapter |

---

## 11. Deliverables and decisions needed

- **Thesis chapters.**
  1. Background (NAFLD, pathway).
  2. Data provenance audit, including the Mendeley/AUL finding.
  3. Verified data and labels.
  4. Methods.
  5. Results for A–D.
  6. Explainability.
  7. System.
  8. Limitations.
- **Paper.** "Temporal external validation of a calibrated, abstaining marker model for fibrosis triage in NAFLD (NHANES 2017–2023)".
- **Code.** `src/external_data/`, `src/nafld/`, `src/risk/`, API v3, tests, model card, data card.
- **Decisions for the guide.**
  1. Accept the NAFLD-only restructured scope (recommended).
  2. Whether to include the Mendeley audit as a thesis chapter.
  3. Whether to report the dataset issue to the Mendeley contributors.
