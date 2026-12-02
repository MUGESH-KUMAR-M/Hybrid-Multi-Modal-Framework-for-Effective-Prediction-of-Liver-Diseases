> **Superseded 2026-12-02 by `docs/Semester8_Phase2_Plan_v3.md`.** This v2 plan rests on the Mendeley 87-patient set and on AUL as external test; both are focal-liver-mass images, not NAFLD (87/87 Mendeley images are byte-identical AUL copies). Kept for history.

# Semester 8 – Phase 2 Plan (v2, deep revision)
## HepatoFusion: Explainable Multimodal Prediction of NAFLD Liver Grade from Ultrasound and Clinical Markers
*Project title: "A Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease (NAFLD)" – singular since 2026-12-01, because the project uses one disease. Formerly CMCHT-XAI.*

| Item | Value |
|---|---|
| Author | Mugesh Kumar M (B.Tech AI & DS, SKCT, 2023–2027) |
| Version | v2 – 2026-12-01 (supersedes v1 of the same day) |
| State analysed | `main` working tree (uncommitted) + branch `backup-2026-11-30`; notebook re-run of 2026-11-30 (CPU, env `cmcht`) |
| Primary evidence | `notebooks/hepatofusion_main_executed_2026-11-30.ipynb`, `notebooks/outputs_img-inner_clean_mk-all_ex-0/` |
| New in v2 | Fit-free re-analysis of the stored out-of-fold predictions (§3), label-semantics finding, a matching external dataset (AUL, same 3 classes), compute budget, licence table, experiment registry, decision gates, week-by-week task list, viva question bank. Hugging Face Space removed from scope |

> **Ground rule.** Every number in this document is copied from a repository file or produced by the read-only script in Appendix C from those files. No model was retrained for this plan. Literature facts are cited; where a source could not be opened, that is said.

---

## Contents
1. [Executive summary](#1-executive-summary)
2. [Phase 1 audit](#2-phase-1-audit)
3. [New evidence from re-analysing Phase 1 outputs](#3-new-evidence-from-re-analysing-phase-1-outputs)
4. [Literature and real-world positioning](#4-literature-and-real-world-positioning)
5. [Research gaps](#5-research-gaps)
6. [Phase 2 objectives and research questions](#6-phase-2-objectives-and-research-questions)
7. [System architecture](#7-system-architecture)
8. [Modules](#8-modules)
9. [Experiment registry](#9-experiment-registry)
10. [Evaluation protocol and metrics](#10-evaluation-protocol-and-metrics)
11. [Testing strategy](#11-testing-strategy)
12. [Technologies, compute budget and licences](#12-technologies-compute-budget-and-licences)
13. [Roadmap: weeks, tasks, milestones, decision gates](#13-roadmap)
14. [Expected outcomes](#14-expected-outcomes)
15. [Risks](#15-risks)
16. [Thesis, paper and viva preparation](#16-thesis-paper-and-viva-preparation)
17. [References](#17-references)
- [Appendix A – repository map](#appendix-a--repository-map)
- [Appendix B – claims in older documents to correct](#appendix-b--claims-in-older-documents-to-correct)
- [Appendix C – read-only analysis script](#appendix-c--read-only-analysis-script)

---

## 1. Executive summary

**Phase 1 in one paragraph.** The repository holds two generations. *Generation 1* (original CMCHT-XAI: Swin-CNN + FT-Transformer + CSG fusion + CUSP cascade + CGCT, 28.5M params) was evaluated as binary detection on 86 patients and is beaten by a frozen ResNet-18 + MLP baseline (AUC 0.779 vs 0.848, `results/experiments/*.json`); its staging head is suppressed. *Generation 2* (HepatoFusion notebook, `src/models/hepatofusion.py`) does the correct 3-class task (Normal 11 / Benign 48 / Malignant 28, N = 87) with a statistically careful protocol. Its best model **A4 (DINOv2 features) reaches QWK 0.512 [0.34, 0.65]** vs **tabular logistic regression 0.423 [0.24, 0.59]**; the paired difference **+0.089 [−0.08, +0.25] is not significant**, **0/12 pre-registered hypotheses are supported**, and the CSG gate is **contradicted**. The serving stack (FastAPI + Next.js) still loads the Gen-1 checkpoint.

**What the deeper analysis adds (§3).**
1. **Abstention already works, for free.** Answering only when tabular LR and A4 agree covers **63–66 %** of patients and raises QWK on answered cases to **0.63–0.65** (vs 0.47–0.60 at full coverage; repeat-0 Δ = +0.17, 95 % CI [+0.02, +0.34]). This makes *reliability* the most promising Phase 2 headline.
2. **The label's clinical meaning is not defined anywhere in the data files.** The provider titles the dataset "NAFLD Severity Classification", but the classes are named Normal / Benign / Malignant – words other liver-ultrasound datasets use for focal masses. Marker medians rise monotonically Normal → Benign → Malignant (ALT 26 → 56.5 → 87, TG 132 → 179 → 234), which fits a NAFLD severity ordering. The thesis must use the provider's wording and confirm the definition with the dataset authors (see §3.2; corrected after a second check).
3. **A matching external dataset exists.** The *Annotated Ultrasound Liver (AUL)* dataset (Zenodo, CC BY 4.0 per mirror metadata) has 735 images labelled normal / benign / malignant with liver and mass masks – the same classes as ours – so the image branch can be externally validated on the *same task*, not only on a proxy.
4. **Six patients are wrong under every model and every repeat** (5 Malignant, 1 Normal) – a concrete label-audit list.
5. The Phase 1 OOF file stores **only hard predictions**, so calibration and selective prediction cannot be recomputed from it. Saving probabilities and uncertainties is a Phase 2 must-fix.

**Phase 2 thesis statement.** *On a small linked ultrasound + marker cohort, a shortcut-audited, calibrated, abstaining multimodal system can give clinicians more reliable answers on the cases it accepts than any single-modality model – and this can be shown with pre-registered tests and external image validation.*

**Objectives (detail in §6).** O1 single source of truth · O2 stronger small-data learners · O3 shortcut-free imaging · O4 calibrated abstention (headline) · O5 external validation on AUL · O6 clinically grounded explanations · O7 deployable FastAPI + Next.js decision support.

---

## 2. Phase 1 audit

### 2.1 Data (verified)

| Dataset | Path | Size | Role | Verified notes |
|---|---|---|---|---|
| NAFLD ultrasound + clinical (Mendeley [R1]) | `data/raw/nafld_ultrasound/…` | 87 linked patients, 1 image each, 11 markers | Only linked cohort; train + evaluate | Label column `Liver Grade (Normal=0, Benign=1, Malignant=2)`; missing `waist_cm` 4, `glucose` 1; 7 image sizes; 0 exact duplicates (`eda_summary.json`) |
| ILPD | `data/raw/ILPD/ilpd.csv` | 583 rows | Tabular pretraining (A3) only | Shares age, sex, ALT, AST; ALT KS 0.325 |
| Mayo Cirrhosis | `data/raw/Cirrhosis/cirrhosis.csv` | 412 rows | Tabular pretraining (A3) only | Shares age, sex, AST, cholesterol, TG; AST KS 0.808 |
| CirrMRI600+ | `data/raw/CirrMRI600+/` (5.5 GB) | MRI | Gen-1 SimCLR only | Wrong modality for ultrasound; not used in Gen-2 |

**Data facts that constrain everything** (`eda_summary.json`, `eda_marker_tests.csv`, `eda_outline_residue.csv`):
- Majority-class accuracy 0.552. Normal = 11 patients ≈ 2.2 per test fold.
- Only ALT (q = 5e-5, ε² = 0.27) and AST (q = 1.4e-4, ε² = 0.23) differ between classes after BH correction; ALT–AST ρ = 0.85.
- id40, id60: image folder disagrees with clinical grade.
- Shortcuts: fan-frame geometry → balanced acc 0.629 (chance 0.333); on-screen marks on 52/87 images, class-associated (perm p = 0.014); black-pixel layout raw 0.655 → `inner` 0.45.

### 2.2 Implemented and verified components

| Component | File(s) | Status |
|---|---|---|
| Pairing with ID-collision guard + folder/grade check | notebook §1, `src/data/harmonization.py` | Working |
| Preprocessing `raw / crop / inner / inner+clean` | `src/data/image_preprocessing.py` | Working, unit-tested |
| Frozen backbone token cache (Swin-T, DINOv2 ViT-S/14, ConvNeXt-T, ResNet-50, MobileNetV3, EfficientNet-B0) | `src/models/backbone_extractor.py`; caches in `notebooks/cache/img_feats/` (`dinov2*.npy`, `imagenet_swin*.npy` for raw/crop/inner/inner_clean) | Working; RadImageNet not run (no weights) |
| FT-Transformer with NaN masking; CSG / x-attn / concat / Sinkhorn fusion; focal / CORAL / evidential heads; CUSP + CGCT; modality dropout | `src/models/hepatofusion.py` | Working |
| Tabular pretraining (ILPD + Cirrhosis) | `src/pretrain/tabular_pretrain.py` | Working, no measurable benefit |
| Concept bottleneck A7 | `hepatofusion.py` | Skipped – no concept annotations |
| Grouped repeated CV, paired bootstrap, 12 hypotheses, permutation nulls | notebook §5, §9–11; `src/experiments/run_hepatofusion_benchmark.py` | Working |
| Permutation importance (fold-safe), SHAP (descriptive) | notebook §12 | Working |
| Deployment footprint + CPU latency | notebook §13 | Measured |
| FastAPI (auth, biomarker bounds, staging suppression) | `api/server.py` | Working on **Gen-1** checkpoint |
| Next.js dashboard | `frontend/src/app/{dashboard,batch,performance,liver3d}` | Working on Gen-1 API |
| Tests | `tests/test_hepatofusion.py`, `test_models.py`, `test_pipeline_integrity.py` | **23 passed** (2026-12-01, 236 s; 947 deprecation warnings, incl. NumPy scalar conversion at `api/server.py:267`) |
| Hugging Face Space | (`hf_space/` moved to Trash 2026-12-01) | **Retired**; live Space still online until the owner removes it |
| CatBoost / TabPFN baselines | referenced in notebook | **Never ran** – packages not installed in `cmcht` (`dice_ml` 0.12, `lightgbm`, `xgboost`, `opencv` are installed) |

### 2.3 Headline results (`table_main_results.csv`, 5-fold × 3 repeats, 95 % patient bootstrap)

| Model | QWK [95 % CI] | Acc | Macro-F1 | AUROC | MAE | ECE |
|---|---|---|---|---|---|---|
| B0 Majority | 0.000 | 0.552 | 0.237 | 0.343 | 0.448 | 0.045 |
| B1 Tabular LR | 0.423 [0.24, 0.59] | 0.636 | 0.539 | 0.727 | 0.375 | 0.137 |
| B2 Tabular RF | 0.366 [0.13, 0.58] | 0.694 | 0.558 | 0.765 | 0.349 | 0.113 |
| B3 HistGB | 0.368 [0.18, 0.53] | 0.605 | 0.533 | 0.712 | 0.429 | 0.186 |
| B6 Image-only LR (Swin) | 0.246 [0.10, 0.37] | 0.510 | 0.392 | 0.593 | 0.490 | 0.198 |
| B7 Early-fusion LR | 0.390 [0.25, 0.51] | 0.575 | 0.468 | 0.701 | 0.425 | 0.144 |
| A0 Original (CSG + CUSP + CGCT) | 0.405 [0.22, 0.57] | 0.602 | 0.545 | 0.776 | 0.425 | 0.260 |
| A0-1 no CSG gate | 0.491 [0.33, 0.63] | 0.651 | 0.605 | 0.785 | 0.360 | 0.217 |
| A1 + CORAL | 0.465 [0.30, 0.61] | 0.586 | 0.577 | 0.772 | 0.437 | 0.280 |
| A2 + modality dropout | 0.391 [0.24, 0.52] | 0.521 | 0.511 | 0.696 | 0.502 | 0.256 |
| A3 + tabular pretraining | 0.418 [0.27, 0.54] | 0.533 | 0.517 | 0.713 | 0.487 | 0.309 |
| **A4 + DINOv2** | **0.512 [0.34, 0.65]** | **0.655** | **0.633** | **0.801** | **0.368** | 0.236 |
| A5 + evidential | 0.481 [0.32, 0.62] | 0.632 | 0.605 | 0.773 | 0.399 | 0.262 |
| A6 + Sinkhorn | 0.471 [0.30, 0.61] | 0.613 | 0.582 | 0.777 | 0.414 | 0.275 |

Per-class recall: A4 0.576 / 0.667 / 0.667 vs B1 0.273 / 0.806 / 0.488 (Normal / Benign / Malignant).

### 2.4 Weaknesses (each becomes a work item)

| # | Weakness | Evidence |
|---|---|---|
| W1 | No model significantly beats B1 | A4 − B1 +0.089 [−0.08, +0.25] |
| W2 | Novel components unsupported | N1 CSG gate CONTRADICTED −0.086 [−0.16, −0.01]; N2, N3 inconclusive (`table_hypotheses.csv`) |
| W3 | Image signal partly shortcut | Swin image-only raw 0.42 → inner+clean 0.26; DINOv2 concat-token 0.544 → 0.275 |
| W4 | Deep vs linear gap on image tokens unexplained | A4 markers-removed 0.437 vs best linear image-only 0.275 on the same features |
| W5 | Uncertainty useless for A1–A6 | MC-dropout error-AUROC 0.43–0.46 (below 0.5); evidential 0.65–0.67 (`table_uncertainty.csv`) |
| W6 | Deep models mis-calibrated | ECE 0.22–0.31 vs 0.11–0.14 for B1/B2 |
| W7 | External tabular pretraining transfers nothing | A3 − A2 +0.027 [−0.02, +0.08] |
| W8 | Modality dropout costs full-data QWK | A2 − A1 −0.073 [−0.14, +0.00] |
| W9 | No image explanations in Gen-2 | A7 skipped; Grad-CAM invalid on frozen backbones |
| W10 | Counterfactuals unevaluated | no metrics in any result file |
| W11 | No external validation | single cohort, internal OOF only |
| W12 | Serving stack uses Gen-1 | `api/server.py:127` loads `checkpoints/cmcht_xai_best.pth` |
| W13 | Two code generations, Gen-1 result files still present | e.g. `results/ablation_table.md` Stage Kappa 0.000 everywhere |
| W14 | Strong small-data baselines never ran | CatBoost/TabPFN not installed |
| W15 | Repository hygiene | 28 SimCLR `.pth` (~110–125 MB each) in repo root; 77 uncommitted changes; `origin/Phase-2` = 2 initial commits |
| W16 | Label noise handled only for cheap models | id40/id60 sensitivity only in the robustness panel |
| **W17** | **OOF file stores only hard predictions** | `oof_predictions.npz` keys are `…|pred` only – no probabilities/uncertainty |
| **W18** | **Variance between repeats is large** | QWK SD over repeats up to 0.118 (A2); A4 full-coverage QWK per repeat 0.476 / 0.465 / 0.595 (Appendix C) |

---

### 2.5 Disease background, dataset provenance and cohort risk profile

**The disease.** NAFLD – non-alcoholic fatty liver disease, renamed **MASLD** (metabolic dysfunction-associated steatotic liver disease) by the 2023 multisociety Delphi consensus [R38]. MASLD = liver fat (steatosis) **plus at least one cardiometabolic risk factor**, without another cause such as significant alcohol use [R38, R27].

**Who gets it – risk factors (literature).**

| Risk factor | MASLD criterion (adults, Rinella 2023 [R38]) | In our data? |
|---|---|---|
| Overweight / obesity | BMI ≥ 25 kg/m² (≥ 23 Asian) **or** waist > 94 cm men / > 80 cm women | Yes – `BMI`, `Waist_cm` |
| Prediabetes / type 2 diabetes | fasting glucose ≥ 100 mg/dL (or 2-h ≥ 140, HbA1c ≥ 5.7 %, T2D, treatment) | Partly – `Glucose` (fasting status not stated); no HbA1c / diagnosis |
| High blood pressure | ≥ 130/85 mmHg or treatment | **No** |
| High triglycerides | ≥ 150 mg/dL or treatment | Yes – `Triglycerides` |
| Low HDL cholesterol | ≤ 40 mg/dL men / ≤ 50 mg/dL women or treatment | Yes – `HDL` |
| Raised liver enzymes (supportive, not a criterion) | ALT/AST above normal | Yes – `ALT`, `AST` |

**How common.** Pooled global prevalence ≈ 30–32 % of adults, rising over time (≈ 25.5 % before 2005 → ≈ 37.8 % from 2016); ≈ 70–75 % in people who are overweight/obese and ≈ 65 % in people with type 2 diabetes; highest in the Middle East / North Africa [R40]. More cardiometabolic risk factors mean higher risk of cirrhosis and liver cancer, with type 2 diabetes carrying the highest risk [R41]; steatosis alone is less predictive of outcomes than fibrosis stage [R27].

**Our cohort's risk profile** (fit-free count from `clinical_data.csv`; no blood pressure in the data):

| Criterion | Normal (11) | Benign (48) | Malignant (28) | All (87) |
|---|---|---|---|---|
| BMI ≥ 25 | 100 % | 94 % | 93 % | 94 % |
| BMI ≥ 30 (obese) | 55 % | 69 % | 68 % | 67 % |
| Waist > 94 M / > 80 F cm | 82 % | 94 % | 89 % | 91 % |
| Glucose ≥ 100 mg/dL | 55 % | 60 % | 39 % | 53 % |
| Glucose ≥ 126 mg/dL | 9 % | 25 % | 21 % | 22 % |
| TG ≥ 150 mg/dL | 45 % | 69 % | 68 % | 66 % |
| HDL ≤ 40 M / ≤ 50 F | 73 % | 60 % | 57 % | 61 % |
| ALT > 40 U/L | 18 % | 73 % | 79 % | 68 % |
| **≥ 1 MASLD cardiometabolic criterion** | **100 %** | **100 %** | **100 %** | **100 %** |
| Median number of criteria (of 5 measurable) | 3 | 4 | 4 | 4 |

Sex: 40 female / 47 male; age 18–64.

**What this means.** Every patient – including "Normal" – is a metabolically high-risk adult, so this is a **screening/referral population**, not a general population. "Normal" therefore means "normal liver grade despite risk factors". The clearest separators between grades are ALT (> 40 U/L in 18 % of Normal vs 73–79 % of others) and triglycerides; obesity and glucose barely separate the grades. For a decision-support tool this is realistic (these are the people who get liver ultrasound), but results **must not be generalised to the general population**.

**Is it real patient data, and where is it from? (verified as far as possible)**

| Question | What could be verified | Source |
|---|---|---|
| Dataset | "Dataset on NAFLD Severity Classification with Ultrasound Liver Image & Clinical Data", Mendeley Data, ID `6rg4hk6728` (DOI form `10.17632/6rg4hk6728.<version>`) | [R1] listing |
| Real patients? | Provider describes B-mode images "acquired with standard diagnostic ultrasound equipment" with clinical and demographic data per sample. Our files contain 87 rows with plausible, heterogeneous lab values and 87 real scanner images (7 different frame sizes, on-screen calipers/text on 52 images). **Consistent with real retrospective clinical data**, but no ethics statement, hospital or country could be confirmed | [R1] listing; `eda_image_stats.csv`, `eda_overlay_marks.csv` |
| Contributors | Listing names Mazedul Hoque, Grantha Saha, Fahad Abdullah Al, Nafiz Labib, Tanvir Ahmed Joy, MD. Joy (citation block on the page reportedly differs) | [R1] listing |
| Labels | Provider: "labelled according to NAFLD status, and disease severity grades (Normal, Benign, Malignant)"; "enable both binary and multi-classification tasks". Reference standard (biopsy? radiologist?) **not stated** | [R1] listing |
| Licence | CC BY 4.0 (listing) | [R1] |
| Versions | Listing shows v1 (2 Jan 2026), v3 (16 Feb 2026), v4 (5 Oct 2026); dates are inconsistent between index pages. Which version our local copy is from is **not recorded** in the repo | [R1] listing |
| How we got it | Notebook config points to a Kaggle mirror `kaggle.com/datasets/rohittj/nafld-dataset` (`NFLD_UltraSound_Image_and_Clinical_Dataset`); local copy in `data/raw/nafld_ultrasound/` | notebook cell 2 |
| Direct check | `data.mendeley.com` and DataCite API could not be reached from this machine (connection reset, 2026-12-01) | – |

> **Error found in the repository:** `Docs/CMCHT_XAI_Dataset_Reference.docx` §1.4 says this Mendeley dataset has "10,352 ultrasound images from 384 patients" with NAFLD Activity Score, fibrosis stage and biopsy labels. Those are the figures of the **separate Saudi dataset** [R5]. Our local copy has **87 patients, 87 images, no NAS/fibrosis/biopsy columns**. That document must be corrected and must not be cited.

**Actions (added to WP0, week 1):** open the Mendeley page in a browser, record the exact version, DOI, contributors, collection site and any ethics statement in `data/raw/nafld_ultrasound/PROVENANCE.md`; e-mail the contributors to ask (a) what Benign / Malignant mean, (b) the reference standard, (c) collection site and ethics approval, (d) whether glucose is fasting.

### 2.6 Notebook completion status – what is done and what Phase 2 continues

Audit of every code cell output in `notebooks/hepatofusion_main_executed_2026-11-30.ipynb` (63 cells, no Python errors raised):

| Notebook section | Status | Evidence | Phase 2 continuation |
|---|---|---|---|
| §0–2 Setup, pairing, loading | ✅ Done | 87 patients, 11 markers, ILPD 583 / Cirrhosis 412 loaded | WP1: move to `src/hepatofusion/`, add `PROVENANCE.md` |
| §3 EDA + shortcut audit | ✅ Done | all `eda_*` files written | WP4 (E1): add inpainting, repeat audit on AUL |
| §4 Frozen image features | ✅ Done (Swin, DINOv2) | `cache/img_feats/*.npy` | WP5 (E3): ultrasound foundation-model features; RadImageNet never run (no weights) |
| §6 Baselines B0–B3, B6, B7 | ✅ Done | `table_main_results.csv` | — |
| §6 **B4 CatBoost, B5 TabPFN** | ❌ **Skipped** | cell 27: "catboost not installed", "tabpfn not installed" | WP0 install; WP5 (E2) run |
| §6.1 Robustness panel | ✅ Done | `table_robustness_panel.csv` | — |
| §7–8 Model family A0–A6 + ablations | ✅ Done | ladder 173–236 s per variant | WP6 (E5): simplified fusion, 5 × 5 CV |
| §8 **A7 concept bottleneck** | ❌ **Skipped** | "no concept annotations -> CBM rung skipped" | WP9 (E12): annotate concepts, then run |
| §9 Results, missing-modality, uncertainty, calibration, per-class | ✅ Done | tables + fig1–fig3 | WP7 (E7, E8): calibration + abstention |
| §10 Hypotheses (12 + descriptive H8) | ✅ Done | `table_hypotheses.csv` (0 supported) | WP2: new pre-registered P1–P4 |
| §11 Controls (permutation null, concat-token, id40/id60) | ✅ Done (19 deep shuffles, repeat 1 only) | `controls.json` | WP6: nulls for every headline model |
| §12 Permutation importance | ✅ Done | `table_perm_importance.csv` | WP10a: constrained counterfactuals |
| §12 **SHAP** | ❌ **Failed** | cell 55: "SHAP skipped: TypeError" (shap 0.46.0 is installed, so this is a version/API bug, not a missing package) | WP1: fix the call or pin shap; descriptive only |
| §12 Grad-CAM++ | ⏸ Intentionally not run | notebook §12 (frozen backbones) | replaced by concepts (E12) |
| §13 Deployment footprint | ✅ Done (params + CPU latency) | `table_deployment_footprint.csv`, `latency.json` | WP11 (E14): int8 accuracy, end-to-end latency |
| §14–15 Headline + export | ✅ Done, but **OOF file stores only hard predictions** | `oof_predictions.npz` keys `…\|pred` | WP1: save probabilities + uncertainty |
| **Sensitivity run** `EXCLUDE_IDS=['id40','id60']` for the deep models | ❌ **Not run** (only cheap models in §6.1) | `run_info.json` EXCLUDE_IDS = [] | WP6 (E9) |
| **"Companion experiments notebook"** (ensembles, augmentation, synthetic data, encoder swaps, TabPFN) | ❌ **Does not exist in the repo** – referenced in cell 0 only | `notebooks/` holds only the main notebook + executed copy | Folded into E2, E3, E6; remove the reference |
| Script mirror `run_hepatofusion_benchmark.py` | ⚠ Runs, A4 0.5137 vs notebook 0.5119 | `results/hepatofusion/` | WP1 (E0): single source of truth |

**Summary (estimate).** The Phase 1 notebook is roughly 85 % complete: the core study (EDA, shortcut audit, baselines, A0–A6 ladder, statistics, controls, footprint) is done; **5 items are not**: CatBoost, TabPFN, A7 concepts, SHAP, and the deep-model id40/id60 sensitivity run, plus the missing companion notebook and probability-level OOF export. Phase 2 continues exactly from these (WP0 → WP1 → WP5/WP6/WP9), then adds the new work: shortcut removal, calibrated abstention, AUL external validation and the serving stack.

## 3. New evidence from re-analysing Phase 1 outputs

All numbers below come from the read-only script in Appendix C, run on `oof_predictions.npz` and `clinical_data.csv`. Nothing was trained.

### 3.1 Agreement-based abstention (no extra model)

| Repeat | Coverage (B1 = A4) | QWK on answered | Acc on answered | QWK all | Acc all | Abstained (N / B / M) |
|---|---|---|---|---|---|---|
| 0 | 0.66 | 0.647 | 0.737 | 0.476 | 0.621 | 4 / 18 / 8 |
| 1 | 0.63 | 0.642 | 0.764 | 0.465 | 0.655 | 6 / 20 / 6 |
| 2 | 0.64 | 0.634 | 0.768 | 0.595 | 0.690 | 6 / 17 / 8 |

Repeat-0 paired bootstrap of (answered − all) QWK: **+0.17 [+0.02, +0.34]**. Three-way agreement (B1 = B2 = A4): coverage 0.53–0.56, QWK 0.61–0.64, acc 0.78.

**Interpretation.** Tabular and image-informed models make *different* errors; their disagreement is a strong, cheap "ask a human" signal – stronger than MC-dropout (error-AUROC < 0.5). **Caveat:** 4–6 of 11 Normal patients (36–55 %) are abstained on, so abstention is uneven across classes; Phase 2 must report per-class coverage and may need class-aware thresholds.

### 3.2 Clinical scores and label semantics

| Score (fit-free) | Spearman ρ with grade | Normal-vs-abnormal AUROC | Malignant-vs-rest AUROC |
|---|---|---|---|
| ALT | 0.530 (p = 1.3e-7) | 0.831 | 0.783 |
| AST | 0.472 (p = 4.0e-6) | 0.861 | 0.726 |
| ALT/AST ratio | 0.348 | 0.697 | 0.694 |
| HSI = 8·ALT/AST + BMI + 2·female + 2·(glucose ≥ 126, proxy) | 0.354 | 0.817 | 0.652 |

- **What the files say.** `Clinical_data.xlsx` has one sheet, 87 rows, label column `Liver Grade( Normal=0, Benign=1, Malignant=2)`; image folders `normal` 11, `benign` 48, `malignant` 28. No README or label definition is included. The provider's dataset title is "NAFLD Severity Classification" [R1].
- **HSI > 36 in 100 % of Normal, 98 % of Benign, 100 % of Malignant.** This mostly reflects obesity (median BMI 30.8 / 32.0 / 31.4) – HSI was built to detect steatosis *presence*, so it says the whole cohort is metabolically at risk, **not** what the grade means. (v2 first draft over-read this as evidence against a severity label; corrected.)
- **Marker medians rise with grade** – ALT 26 → 56.5 → 87, AST 24 → 37 → 46.5, TG 132 → 179 → 234 (Normal → Benign → Malignant) – consistent with an ordinal NAFLD severity scale.
- **But** other liver-ultrasound datasets use the same three words for **focal masses**: AUL (normal / benign mass / malignant mass, biopsy-proven) [R31] and AD-MAGNet (benign = haemangioma, cyst, FNH; malignant = HCC, cholangiocarcinoma, metastasis) [R32].
- **Consequence.** Call the target "the dataset's 3-level liver grade (Normal / Benign / Malignant), described by the provider as NAFLD severity", and ask the dataset authors (week 1) what Benign and Malignant mean and what reference standard was used. Do not claim fibrosis staging, biopsy-graded steatosis or tumour diagnosis. If the authors confirm "NAFLD severity", AUL (a focal-mass dataset) becomes a *related-task* external test, not a same-task one – reword E10/P4 accordingly. FLI cannot be computed (no GGT); FIB-4 cannot be computed (no platelets).

### 3.3 Hard cases and error structure

- Wrong in **all 3 repeats of B1, B2, A0 and A4**: `id4, id45, id52, id56, id58` (Malignant) and `id53` (Normal). id40/id60 are **not** in this list. → Label/image audit list for WP9 (look for overlay marks, image quality, out-of-range markers).
- A4 errors by class (mean per repeat): Normal 4.7, Benign 16.0, Malignant 9.3. Two-step errors (Normal ↔ Malignant): A4 2.0, B1 1.0 per repeat – rare, consistent with within-1 accuracy ≈ 0.97–0.99.

### 3.4 What changes in the plan because of §3

| Finding | Change |
|---|---|
| Agreement abstention works | O4 becomes the primary headline; agreement-based deferral is the baseline every abstention method must beat |
| Label meaning undefined in the files | Clinical-score baselines reported as *descriptive* comparators only; thesis uses the provider's wording; confirm with dataset authors; AUL is the primary external set, same-task only if the labels turn out to be lesion classes |
| OOF stores no probabilities | WP1 must save probabilities, uncertainty and fold ids for every model |
| Repeat variance large | 5 × 5 CV in Phase 2 (was 5 × 3) |
| Uneven per-class abstention | Per-class coverage is a mandatory metric; class-conditional thresholds tested |

---

## 4. Literature and real-world positioning

### 4.1 Datasets

| Dataset | What it is | Use in Phase 2 |
|---|---|---|
| Mendeley NAFLD ultrasound + clinical [R1] | Our cohort; B-mode + age, sex, BMI, ALT, AST, waist, glucose, lipids; Normal / Benign / Malignant. Listing says CC BY 4.0, v3 dated 16 Feb 2026 (page could not be opened directly – verify) | Development |
| **AUL – Annotated Ultrasound Liver** [R31] | 735 images: 435 malignant, 200 benign, 100 normal; liver + mass masks; benign/malignant biopsy-proven; CC BY 4.0 per mirror metadata | **Primary external image test set, same 3 classes**; masks enable lesion-aware cropping and checking where the model looks |
| AD-MAGNet liver ultrasound [R32] | Normal / Benign / Malignant liver ultrasound, Mendeley, v1 Sep 2026; licence not confirmed | Optional second external set |
| Byra et al. [R3, R4] | 55 patients, 550 images, biopsy steatosis | Optional: tests whether features carry steatosis information (different task) |
| Saudi NAFLD [R5] | 10,352 images, 384 patients, biopsy steatosis + NAS fibrosis; signed agreement | Optional / future (different task) |

### 4.2 Multimodal ultrasound + clinical fusion

| Work | Setting | Relevance |
|---|---|---|
| CLIP-based fusion, 649 patients [R7] | US + clinical, steatosis grading | Fusion helps at n ≈ 650 |
| USC-ENet [R8] | B-mode liver tumour + clinical, small network for small data | Supports small heads on frozen features |
| CEUS + clinical radiomics, multicentre [R9] | Benign vs malignant FLL | Lesion task; CEUS stronger than B-mode |
| LiAIDS [R10] | Multiphase CT + clinical, F1 0.94 benign / 0.69 malignant | Malignant class is hardest even at scale |
| Multicentre B-mode FLL CNN [R11] | US only | Main benefit for junior readers → our target user |
| Attention DenseNet121 + clinical [R2] | Same Mendeley 3-class data | Single-split accuracy; no CIs or shortcut audit |
| Learning with abstention for liver ultrasound [R33] | ~100 patients, normal/abnormal, abstaining classifier | **Direct precedent** for abstention in liver ultrasound; image-only, no fusion, no calibration study |

### 4.3 Reliability and deferral
- Conformal prediction: distribution-free coverage [R19]; conformal triage cut false positives from 45 % to 5 % in neuroradiology [R20]; for few-class medical tasks, prediction sets add little and selective classification is recommended [R21].
- **CoDoC** (Nature Medicine 2023) learns when to trust AI vs defer to clinicians; in breast screening it reduced false positives by 25 % at the same false-negative rate and workload by 66 % (retrospective) [R34]. Our agreement-deferral result (§3.1) is a small-data analogue; Phase 2 compares agreement, confidence and learned deferral.

### 4.4 Small-data learners and ultrasound foundation models
- TabPFN (Nature 2025) [R12]; independent clinical validation is mixed [R13]. Licences differ by version (§12.3).
- Ultrasound foundation models with public weights: USFM [R14], EchoCare (4.5M images, 138 datasets) [R16], USF-MAE and OpenUS [R35], TinyUSFM [R36]. UltraBench reports that ultrasound-specific pretraining still leads on classification and includes AUL classification [R37].

### 4.5 Shortcuts, explanation, reporting
- Calipers/text act as shortcuts; inpainting before training is the documented mitigation [R17, R18].
- Concept bottleneck models need concept labels [R22, R23]; DiCE defines validity, proximity, diversity and feasibility for counterfactuals [R24].
- Nomenclature: NAFLD → MASLD (2023 Delphi consensus) [R38]; EASL-EASD-EASO 2024 guideline [R27]. Use "MASLD" when discussing the disease, but keep the dataset's own name when citing it.
- TRIPOD+AI (BMJ 2024, 27 items) [R28].

**Positioning.** No work we found combines n < 100 linked US + markers with (a) grouped repeated CV and paired CIs, (b) an acquisition-shortcut audit with removal, (c) calibrated abstention compared to deferral baselines, and (d) external validation on a same-label public dataset. That combination is Phase 2's contribution.

---

## 5. Research gaps

| Gap | Justification | Weakness / ref | Feasible at n = 87 |
|---|---|---|---|
| G1 Reliability layer (calibration + abstention + deferral) | §3.1 shows a large gain on accepted cases; current MC-dropout fails | W5, W6, R19–R21, R33, R34 | Yes, post-hoc |
| G2 External validation on same labels | AUL has identical classes and masks | W11, R31 | Yes (image branch) |
| G3 Shortcut removal | 52/87 images marked; frame geometry predictive | W3, R17, R18 | Yes (OpenCV) |
| G4 In-domain image features | Ultrasound FMs lead on classification [R37]; may close W4 honestly | W3, W4, R14, R16, R35–R37 | Yes (frozen) |
| G5 Small-data tabular learners | CatBoost/TabPFN never ran | W14, R12 | Yes |
| G6 Concept explanations + scored counterfactuals | A7 skipped; CFs unscored | W9, W10, R22–R24 | Yes (≈ 87 × 6 labels) |
| G7 Simpler, evidence-backed architecture | CSG contradicted; dropout and pretraining don't help | W2, W7, W8 | Yes |
| G8 Product–evidence consistency | API runs Gen-1 | W12, W13 | Yes |
| G9 Label audit | 6 always-wrong patients + id40/id60; label meaning unclear | §3.2–3.3, W16 | Yes |

**Out of scope (reasons):** end-to-end fine-tuning on 87 images (overfits); MRI SimCLR (wrong modality); fibrosis/MELD/HCC-risk claims (no labels); federated learning (one site); synthetic image training (new shortcut risk); Hugging Face Space (retired).

---

## 6. Phase 2 objectives and research questions

### 6.1 Research questions
- **RQ1 (reliability, primary).** Does an abstaining multimodal system give significantly higher QWK on accepted cases than at full coverage, and does it beat the agreement-deferral baseline at matched coverage?
- **RQ2 (fusion).** With shortcut-free, in-domain image features and strong tabular learners, does any fusion model beat tabular-only?
- **RQ3 (external).** Does the image branch, trained on our 87 patients, transfer to AUL above chance?
- **RQ4 (explanation).** Can concept-level and constrained counterfactual explanations be produced with measurable quality?

### 6.2 Objectives and success criteria

| ID | Objective | Deliverable | Success criterion |
|---|---|---|---|
| O1 | Single source of truth | `src/hepatofusion/` package + CLI; OOF files with probabilities | CLI reproduces B1/A0/A4 within ±0.01 QWK (same seeds); Gen-1 archived in `legacy/` |
| O2 | Stronger learners | CatBoost, TabPFN, ultrasound-FM features, stacker | Every model reported with QWK CI and paired Δ vs B1 |
| O3 | Shortcut-free imaging | `inner+inpaint` mode | Frame/overlay/residue shortcut balanced acc ≤ 0.38 |
| O4 | Calibrated abstention (headline) | `reliability/` module | ECE ≤ 0.10; answered-case QWK gain ≥ +0.10 at 70 % coverage (CI > 0); beats or matches agreement-deferral; per-class coverage ≥ 50 % for every class |
| O5 | External validation | AUL evaluation | Image-branch macro-AUROC lower CI > 0.60 on AUL; drop vs internal reported |
| O6 | Explanations | concept CSV, A7 run, counterfactual metrics | A7 runs; concept κ reported; CF validity ≥ 0.9, 100 % within plausible ranges, immutables unchanged |
| O7 | Deployable decision support | FastAPI + Next.js + Docker Compose; model card; TRIPOD+AI | API serves the frozen Phase 2 bundle; UI numbers read from result files; e2e tests pass; CPU p95 < 2 s per patient |

---

## 7. System architecture

```
OFFLINE (research)
  US image ─► pairing + QC ─► fan mask ─► overlay detect ─► inpaint ─► frozen backbone ─► token cache
                                                                         (US-FM / DINOv2 / Swin; keyed by hash)
  markers  ─► unit + range checks ─► fold-internal impute/scale
  models   : M-tab (LR | CatBoost | TabPFN)   M-img (linear / small MLP on tokens)
             M-fuse (concat or x-attn, CORAL, ≤150k params)   M-cbm (A7)   stacker (LR on OOF probs)
  reliability: temperature scaling (inner folds) ─► score s(x) ∈ {max-prob, margin, agreement, evidential u}
             ─► threshold τ for target coverage (inner folds) ─► per-class check
  evaluation : 5×5 grouped CV · paired bootstrap · permutation null · id40/id60 sensitivity · AUL external
  export     : bundle = weights + scaler + temperature + τ + backbone id + data hash + metrics ─► model_card.json

ONLINE (decision support, FastAPI + Next.js, Docker Compose)
  Tier 1  marker model (LR, 36 params) ─► answer when no image; works offline / on edge
  Tier 2  image QC (overlay %, fan found, size) ─► backbone ─► fusion ─► calibrated probs
          ─► ABSTAIN if s(x) < τ, models disagree, QC fails or markers out of range
          ─► explanation: marker importance, concept scores, constrained counterfactuals
          ─► PDF report + audit log (input hash, bundle version, decision, abstain reason)
```

| Decision | Evidence |
|---|---|
| Frozen backbones, head ≤ 150k params | A4 head 141k params is best; Gen-1 28.5M model collapsed |
| CSG gate off by default (ablation only) | N1 contradicted |
| Keep CORAL | A0→A1 +0.059 [−0.02, +0.13]; label ordinal |
| No modality dropout; missing image → Tier 1 | A2 −0.073; B1 alone 0.423 |
| No external tabular pretraining | A3 +0.027 [−0.02, +0.08] |
| Abstention + deferral first-class outputs | §3.1; R20, R33, R34 |
| One serving path (FastAPI + Next.js) | HF Space retired; avoids duplicated code (W13) |

---

## 8. Modules

| Module | Proposed path | Responsibility | Reuses |
|---|---|---|---|
| Config/registry | `src/hepatofusion/config.py`, `configs/phase2/*.yaml` | One YAML per experiment ID (§9) | notebook `CONFIG` |
| Data | `src/hepatofusion/data/` | pairing, unit/range table, derived scores, label-audit flags | `harmonization.py` |
| Imaging | `src/hepatofusion/imaging/` | fan mask, overlay detector (notebook §3.3b), inpainting (OpenCV Telea/NS), QC | `image_preprocessing.py` |
| Features | `src/hepatofusion/imaging/features.py` | backbone registry incl. US-FMs; cache key (backbone, preproc, file-hash) | `backbone_extractor.py` |
| Models | `src/hepatofusion/models/` | tabular wrappers, image head, fusion head, CBM, stacker | `hepatofusion.py` |
| Reliability | `src/hepatofusion/reliability/` | temperature scaling, scores, τ fitting, risk–coverage, deferral baselines | new |
| Evaluation | `src/hepatofusion/eval/` | CV, bootstrap, hypotheses, controls, external, OOF writer (**probabilities, uncertainty, fold ids, repeat**) | benchmark script |
| XAI | `src/hepatofusion/xai/` | fold-safe importance, concepts, counterfactuals + metrics | `src/explainability/*`, `dice_ml` (installed) |
| Export | `src/hepatofusion/export.py` | bundle + model card | new |
| Serving | `api/`, `frontend/` | v3 routes, abstention UI, audit log | existing |

**Concept annotation protocol (O6).** Candidate concepts – confirm with a radiologist/sonographer: increased parenchymal echogenicity; posterior attenuation; focal lesion present; lesion margin ill-defined; lesion echotexture heterogeneous; reduced vessel/diaphragm visibility. Two annotators blind to the label; κ per concept; sheet `data/annotations/concepts_v1.csv`. If no clinician: label as student annotation, not validated. AUL masks provide a check for "focal lesion present".

**Counterfactual protocol (O6).** Immutable: age, sex. Slow-modifiable: BMI, waist, lipids, glucose. Lab: ALT, AST. Constraints: within cohort 1st–99th percentile, bounded relative change, immutables fixed. Metrics: validity, proximity (L1 in z-units), sparsity, plausibility (kNN-distance percentile), diversity (k = 3). UI text: "the model's output would change if…", never treatment advice.

---

## 9. Experiment registry

Each experiment has a YAML in `configs/phase2/`, writes to `results/phase2/<ID>/`, and is pre-registered (hypothesis + decision rule committed before running).

| ID | Question | Setup | Compare with | Decision rule |
|---|---|---|---|---|
| E0 | Reproduction | B1, A0, A4 via CLI, 5×3, seed 42 | notebook tables | ±0.01 QWK, else fix before anything else |
| E1 | Shortcut removal | inpaint mode; repeat frame/overlay/residue tests | `eda_outline_residue.csv` | O3 thresholds |
| E2 | Tabular learners | LR, CatBoost, TabPFN, ALT+AST LR; 5×5 nested | B1 | Report; pick best tabular for stacker |
| E3 | Image features | linear + small-MLP probe on DINOv2, Swin, EchoCare, USFM/TinyUSFM × {inner+clean, inpaint} | B6 | Report; pick best non-shortcut feature |
| E4 | Explain W4 | A4 markers-removed vs MLP probe vs permutation null on identical folds | controls.json | If MLP probe ≈ deep, gap is real non-linearity; if not, investigate leakage |
| E5 | Fusion | concat vs x-attn (no CSG), CORAL, best features; 5×5 | B1, E2 best | **P1** |
| E6 | Stacking | LR stacker over OOF probs of E2/E3/E5 (nested) | E5 | Report |
| E7 | Calibration | temperature scaling (inner folds) for E2/E5/E6 | uncalibrated | **P3** |
| E8 | Abstention | scores: max-prob, margin, evidential u, agreement, stacker entropy; τ for 50/70/90 % coverage | agreement baseline (§3.1) | **P2** |
| E9 | Label sensitivity | E5/E8 with `EXCLUDE_IDS=[id40,id60]` and without the 6 hard cases (exploratory) | E5/E8 | Conclusions must hold |
| E10 | External | E3 best image head trained on 87 → AUL; plus AUL-internal CV with same features (ceiling) | chance, AUL-internal | **P4** |
| E11 | Cross-dataset duplicate check | perceptual hash (pHash) of our 87 vs AUL / AD-MAGNet images | – | Any near-duplicate → exclude from external test |
| E12 | Concepts / A7 | CBM on annotated concepts | E5 | Report concept acc, κ, QWK |
| E13 | Counterfactuals | DiCE / constrained gradient on deployed model | – | O6 thresholds |
| E14 | Footprint | int8 quantisation; accuracy delta; CPU p95 latency incl. backbone | `table_deployment_footprint.csv` | Report |

**Primary family (Holm-corrected):** P1 (E5 best vs B1, QWK), P2 (E8 at 70 % coverage, answered QWK − full QWK > 0.05), P3 (E7 ECE upper CI ≤ 0.12), P4 (E10 AUL macro-AUROC lower CI > 0.60). All others exploratory.

---

## 10. Evaluation protocol and metrics

**Protocol.** Patient-grouped `StratifiedGroupKFold`, **5 folds × 5 repeats**; all fitting (impute, scale, PCA, class weights, temperature, τ, hyper-parameters) inside the training fold with inner 4-fold CV; patient bootstrap 1,000 resamples with shared indices; permutation null (100 linear / ≥ 19 deep) for every headline model; OOF files store probabilities, uncertainty scores, fold and repeat ids.

| Category | Metrics |
|---|---|
| Discrimination | QWK (primary), macro-AUROC, balanced acc, macro-F1, per-class recall, confusion matrix |
| Ordinal | MAE, within-1 accuracy, two-step error count |
| Calibration | ECE (fixed + adaptive bins), Brier, reliability diagram, one-vs-rest calibration slope/intercept |
| Selective prediction | risk–coverage curve, AURC, answered-case QWK/acc at 50/70/90 %, **per-class coverage**, error-detection AUROC |
| Deferral comparison | answered QWK at matched coverage vs agreement baseline |
| Robustness | missing image / markers; JPEG quality, brightness/gain, resize perturbations; shortcut residue |
| External (AUL) | macro-AUROC, balanced acc, per-class recall, calibration-in-the-large, drop vs internal |
| Explanation | concept accuracy, κ; CF validity/proximity/sparsity/plausibility/diversity; importance deletion test |
| Deployment | params, fp32/int8 size, CPU p50/p95, int8 accuracy delta |
| Subgroups | by sex and age tertile, CIs, labelled underpowered |

---

## 11. Testing strategy

| Level | Tests |
|---|---|
| Unit | QWK/ECE/AURC on hand-computed cases; CORAL probs sum to 1; inpainting changes only masked pixels; τ yields requested coverage on synthetic scores |
| Leakage | no patient in both train and test; scaler/temperature/τ fitted on train indices only; feature-cache order equals CSV order (hash) |
| Statistical sanity | permutation null mean ≈ 0 on synthetic data; bootstrap CI coverage on a simulated known effect (slow marker) |
| Reproducibility | golden-file test: CLI on fixed subset reproduces stored metrics |
| Model contract | strict bundle loading; output schema {probs, grade, abstain, reason, explanations, bundle_version} |
| API | bounds, auth, abstention path, invalid image, missing image → Tier 1 |
| Property-based | `hypothesis`: random markers never crash; out-of-range → rejected/abstained |
| UI e2e (optional) | Playwright: upload → result → PDF; abstention banner |
| CI | GitHub Actions on push: lint + unit + API tests, CPU, demo data only |

Baseline today: 23 tests pass (§2.2). Fix the `api/server.py:267` NumPy scalar warning in WP10.

---

## 12. Technologies, compute budget and licences

### 12.1 Stack
Python 3.12 · torch 2.4.1 · timm 1.0.31 · scikit-learn · scipy · `dice_ml` 0.12 (installed) · OpenCV 4.10 (installed) · **add:** `catboost`, `tabpfn`, `imagehash` (pHash), `hypothesis` · FastAPI 0.111 · Next.js + TypeScript · Docker Compose · pytest · optional MLflow (local file store).

### 12.2 Compute budget (CPU, measured from the 2026-11-30 run)

| Item | Measured | Phase 2 estimate |
|---|---|---|
| Deep variant, 5 folds × 3 repeats | 173–236 s (notebook cell 38 output) | 5 × 5 ≈ 5–7 min per variant; with inner 4-fold tuning ≈ 25–30 min |
| Deep permutation null (19 shuffles, 1 repeat) | 624–734 s per variant | ≈ 12 min per headline model |
| Linear baselines | 0.1–4.5 s | negligible |
| Full notebook | ≈ 62 min | Phase 2 full registry ≈ 4–6 h, run overnight |
| Feature extraction | cached | new backbones: one-time, minutes on CPU for 87 + 735 images |

### 12.3 Licences to verify before use

| Asset | Licence (as found) | Action |
|---|---|---|
| Mendeley cohort [R1] | CC BY 4.0 per listing (old HF README said CC BY-NC-SA 4.0) | Confirm on page; state in README/model card |
| AUL [R31] | CC BY 4.0 per mirror; "subject to copyright", cite DOI 10.5281/zenodo.7272660 | Cite; check Zenodo page |
| TabPFN [R39] | Code Apache-2.0; v2 weights "Prior Labs License" (PyPI) but HF card says non-commercial; v2.5+ non-commercial | Research use only; pin version |
| EchoCare [R16] | Weights public on GitHub; licence not confirmed | Check LICENSE |
| USFM / TinyUSFM [R14, R36] | TinyUSFM code Apache-2.0; USFM weights licence not confirmed | Check; fall back to DINOv2 |
| DINOv2 (timm) | Apache-2.0 (Meta release) | OK |

---

## 13. Roadmap

Window: Semester 8, **16 weeks (Dec 2026 – Mar/Apr 2027)**. Priority: **P0** must-have for the defence, **P1** strongly recommended, **P2** stretch.

### 13.1 Week-by-week

| Wk | Work package | Pri | Tasks | Exit check |
|---|---|---|---|---|
| 1 | WP0 Hygiene | P0 | Create branch `phase2` from current `main` state; move SimCLR `.pth` out of root (LFS / release); archive Gen-1 to `legacy/` with README; tag `phase1-final`; install catboost, tabpfn, imagehash, hypothesis in `cmcht`; email dataset authors about label meaning, reference standard, site and ethics (§2.5, §3.2); write `PROVENANCE.md`; fix the SHAP TypeError; remove the "companion notebook" reference; take the live HF Space down (owner) | Clean tree; tag; env lock file |
| 1–2 | WP1 Single source of truth (E0) | P0 | Package `src/hepatofusion/`; CLI; OOF writer with probabilities; golden test | E0 passes |
| 2 | WP2 Pre-registration | P0 | `configs/phase2/hypotheses.yaml` (P1–P4, rules, Holm); commit with date | Committed before E1 |
| 2–3 | WP3 External data (E11) | P0 | Download AUL; build manifest; pHash duplicate check vs our 87; map classes | Manifest + duplicate report |
| 3–4 | WP4 Shortcut-free imaging (E1) | P0 | Overlay detector → inpainting; fan mask; repeat shortcut tests on ours **and AUL**; galleries | O3 met or documented |
| 3–5 | WP5 Learners & features (E2, E3, E4) | P0 | CatBoost/TabPFN; US-FM features; probes; resolve W4 | Tables with CIs |
| 5–6 | WP6 Fusion & stacking (E5, E6, E9) | P0 | 5×5 nested; nulls; sensitivity | P1 evaluated |
| **6** | **M1 + Gate G1** | | Results v2 frozen | see §13.2 |
| 7–8 | WP7 Reliability (E7, E8) | P0 | temperature, scores, τ, risk–coverage, per-class coverage, deferral comparison | P2, P3 evaluated |
| 7–9 | WP8 External validation (E10) | P0 | train on 87 → test on AUL; AUL-internal ceiling; calibration-in-the-large | P4 evaluated |
| 7–10 | WP9 Label audit + concepts (E12) | P1 | review 6 hard cases + id40/id60; annotate concepts (start wk 3 in parallel); κ; A7 | A7 row |
| 9–10 | WP10a Counterfactuals (E13) | P1 | constrained CFs; metrics; 20-case rating sheet | CF table |
| **10** | **M2 + Gate G2** | | Model frozen; bundle + model card v1 | see §13.2 |
| 11–12 | WP10 Serving | P0 | API v3: bundle, QC, Tier-1 fallback, abstention, audit log; dashboard shows abstention + reason; remove Gen-1 numbers; fix server.py:267 warning | e2e demo |
| 12 | WP11 Footprint (E14) | P2 | int8 + latency | table |
| 13 | WP12 Tests & CI | P0 | §11 complete; GitHub Actions; Docker Compose | CI green |
| 13–14 | WP13 Docs | P0 | README rewrite, REPRODUCE.md, model card, TRIPOD+AI checklist | reviewed |
| 14–15 | WP14 Thesis & paper | P0 | chapters; paper draft; figures from result files | draft to guide |
| **15** | **M3** | | Final review package | thesis + paper + demo + deck |
| 16 | Buffer / viva | – | rehearse §16.3 | – |

### 13.2 Decision gates

| Gate | When | Condition | If yes | If no |
|---|---|---|---|---|
| G0 | end wk 2 | E0 reproduces within ±0.01 | continue | stop and fix code; no new experiments |
| G1b | end wk 4 | O3 shortcut thresholds met? | use inpaint mode as primary | keep inner+clean, report residue honestly |
| G1 | end wk 6 | P1 supported? | headline = fusion + reliability | headline = reliability + external validation; fusion reported as a negative result (still publishable) |
| G3 | end wk 9 | AUL external AUROC lower CI > 0.60? | claim transfer | report failure, analyse shift (scanner, overlays, class mix) |
| G2 | end wk 10 | P2 supported and per-class coverage ≥ 50 %? | deploy abstaining model | deploy with class-aware τ or agreement deferral; document |

### 13.3 Critical path

```
WP0 → WP1 → WP2 → WP4 → WP5 → WP6 →(M1)→ WP7 →(M2)→ WP10 → WP12 → WP13 → WP14 →(M3)
             └→ WP3 ───────────────────→ WP8 ──┘
                 WP9 annotation starts wk 3 in parallel; WP10a needs the frozen model
```

---

## 14. Expected outcomes

| Area | Realistic expectation |
|---|---|
| Full-coverage accuracy | QWK ≈ 0.45–0.60, CI width ≈ 0.3; significant win over B1 possible but not likely |
| Reliability (headline) | Answered-case QWK ≈ 0.60–0.65 at 60–70 % coverage (Phase 1 agreement analysis already reaches 0.63–0.65); ECE ≤ 0.10 after calibration |
| Shortcut-free imaging | Quantified anatomy vs acquisition signal, with inpainting and a gallery |
| External | First same-label external result for this dataset family (positive or negative) |
| Explanation | Concept-level outputs and scored counterfactuals |
| Product | FastAPI + Next.js demo that abstains with a reason, logs decisions, and shows only numbers from result files |
| Academic | Thesis + paper: "Reliability-first multimodal decision support on a small liver-ultrasound + marker cohort" |

---

## 15. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| No fusion gain (P1 fails) | High | Medium | Gate G1; reliability/external headline |
| Abstention hides the Normal class | Medium | High | Per-class coverage metric; class-aware τ |
| AUL images overlap with our cohort | Low–Med | High | E11 pHash check before E10 |
| AUL scanner/population shift too large | Medium | Medium | Report AUL-internal ceiling and shift analysis |
| US-FM weights unavailable / restricted | Medium | Low | DINOv2 fallback |
| No clinician for concepts | Medium | Medium | Student annotation, κ between two annotators, clearly labelled |
| Label meaning unresolved | Medium | Medium | Neutral wording; email authors week 1 |
| TabPFN licence | Low | Low | Research use only; pin version |
| CPU time | Low | Low | Cached features; overnight runs |
| UI scope creep | High | Medium | UI work only in WP10 |

---

## 16. Thesis, paper and viva preparation

### 16.1 Deliverables
`results/phase2/` (all tables + `run_info.json`) · model card · `docs/TRIPOD_AI_checklist.md` · README + REPRODUCE.md · Docker Compose demo · thesis · paper draft · defence deck.

### 16.2 Thesis chapter map
1 Introduction & clinical context (MASLD nomenclature, lesion vs steatosis) → 2 Related work (§4) → 3 Data, label semantics, shortcut audit (§2.1, §3.2, E1) → 4 Methods: features, fusion, reliability, explanations → 5 Evaluation protocol (§10) → 6 Results: internal, controls, reliability, external → 7 Decision-support system → 8 Limitations & ethics → 9 Conclusion & future work.

### 16.3 Viva question bank (prepare answers from result files)
1. Why should anyone trust results from 87 patients? → protocol, CIs, nulls, external set.
2. Your fusion model doesn't beat logistic regression – what is the contribution? → reliability, shortcut audit, external validation.
3. What do Normal/Benign/Malignant mean clinically? → §3.2, provider definition, HSI finding.
4. How do you know the image model isn't reading calipers? → E1, inpainting, residue tests.
5. Why did you drop CSG/CUSP/CGCT? → N1 contradicted, N2/N3 inconclusive.
6. How is abstention decided and could it hide hard classes? → τ in inner folds, per-class coverage.
7. Why frozen backbones? → n = 87, Gen-1 collapse, footprint.
8. Is the external dataset really independent? → E11 duplicate check.
9. Are counterfactuals medical advice? → no; constraints and wording.
10. What would you need for clinical use? → multicentre prospective data, TRIPOD+AI, regulatory path.

---

## 17. References

- [R1] Hoque M., Saha G., Al F.A., Labib N., Joy T.A., Joy MD. (contributors as listed), "Dataset on NAFLD Severity Classification with Ultrasound Liver Image & Clinical Data", Mendeley Data, CC BY 4.0. https://data.mendeley.com/datasets/6rg4hk6728 · v1: https://data.mendeley.com/datasets/6rg4hk6728/1 · Kaggle mirror used by the notebook: kaggle.com/datasets/rohittj/nafld-dataset *(Mendeley page could not be opened from this machine; details from search-index listings – verify in a browser)*
- [R2] Attention-guided DenseNet121 fusion of liver ultrasound and clinical data, IIETA. https://iieta.org/node/24488
- [R3] Byra M. et al., Int J CARS 13 (2018). https://link.springer.com/article/10.1007/s11548-018-1843-2 · https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6223753/
- [R4] Byra dataset, Zenodo. https://zenodo.org/records/1009146
- [R5] Large annotated ultrasound dataset of NAFLD from Saudi hospitals, Data in Brief 58 (2025) 111266. https://elmi.hbku.edu.qa/en/publications/large-annotated-ultrasound-dataset-of-non-alcoholic-fatty-liver-f/
- [R6] Multi-view, multi-scanner fatty-liver DL. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8663458/
- [R7] Clinical + ultrasound fusion for fatty-liver grading (Sun Yat-sen Univ.). https://xuebaoyx.sysu.edu.cn/rc-pub/front/front-article/download/156986727/lowqualitypdf/融合临床与超声图像多模态数据的深度学习模型评估脂肪肝分级.pdf
- [R8] USC-ENet, Health Inf Sci Syst (2023). https://link.springer.com/10.1007/s13755-023-00217-y
- [R9] CEUS + clinical DL radiomics for FLLs, QIMS (2022). https://qims.amegroups.org/article/view/93165/html
- [R10] LiAIDS, Nature Communications (2024). https://pmc.ncbi.nlm.nih.gov/articles/PMC9131334
- [R11] Multicentre B-mode FLL deep learning, eBioMedicine (2020). https://pmc.ncbi.nlm.nih.gov/articles/PMC7262550
- [R12] Hollmann N. et al., Nature 637 (2025) 319–326. https://pubmed.ncbi.nlm.nih.gov/39780007/
- [R13] TabPFN clinical validation thesis (Tampere, 2025). https://trepo.tuni.fi/handle/10024/232106
- [R14] USFM. https://arxiv.org/html/2401.00153v2
- [R15] UltraFedFM. https://arxiv.org/abs/2411.16380v2
- [R16] EchoCare. https://arxiv.org/html/2509.11752v1 · https://github.com/CAIR-HKISI/EchoCare
- [R17] Shortcut learning in medical image segmentation. https://arxiv.org/pdf/2403.06748
- [R18] Removing confounding text/calipers via inpainting. https://arxiv.org/abs/2303.13918
- [R19] Angelopoulos & Bates, conformal prediction tutorial. https://arxiv.org/pdf/2107.07511
- [R20] Conformal triage for medical imaging (medRxiv 2024). https://medrxiv.org/content/10.1101/2024.02.09.24302543v1.full-text
- [R21] Pitfalls of conformal predictions for medical image classification. https://arxiv.org/pdf/2506.18162
- [R22] Integrating clinical knowledge into CBMs. https://arxiv.org/pdf/2407.06600
- [R23] Human-centric XAI for lung cancer detection. https://arxiv.org/html/2505.09755v2
- [R24] Mothilal et al., DiCE (FAT* 2020). https://arxiv.org/pdf/1905.07697 · https://github.com/interpretml/DiCE
- [R25] Bedogni G. et al., Fatty Liver Index, BMC Gastroenterol 6:33 (2006). https://bmcgastroenterol.biomedcentral.com/track/pdf/10.1186/1471-230X-6-33
- [R26] Hepatic Steatosis Index and ALT/AST evidence. https://pmc.ncbi.nlm.nih.gov/articles/PMC4955680
- [R27] EASL-EASD-EASO MASLD guideline (2024). https://link.springer.com/doi/10.1007/s00125-024-06196-3
- [R28] TRIPOD+AI, BMJ 2024;385:e078378. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11025451/
- [R29] Missing-modality survey. https://arxiv.org/html/2409.07825v4
- [R30] Vision–tabular transformer on available modalities. https://arxiv.org/html/2605.12031
- [R31] Annotated Ultrasound Liver images (AUL), Zenodo, DOI 10.5281/zenodo.7272660. https://zenodo.org/records/7272660 · mirror: https://academictorrents.com/details/cf97c52651867d2e78d234aebb1fa45432ddbe9a
- [R32] AD-MAGNet Liver Ultrasound Dataset, Mendeley. https://data.mendeley.com/datasets/74pp4d9jfg/1
- [R33] Hamid K. et al., "Machine Learning with Abstention for Automated Liver Disease Diagnosis," FIT 2017. https://arxiv.org/pdf/1811.04463
- [R34] Dvijotham K. et al., CoDoC, Nature Medicine 29 (2023) 1814–1820. https://doi.org/10.1038/s41591-023-02437-x
- [R35] USF-MAE. https://arxiv.org/pdf/2510.22990 · OpenUS: https://raw.githubusercontent.com/XZheng0427/OpenUS/main/README.md
- [R36] TinyUSFM. https://raw.githubusercontent.com/MacDunno/TinyUSFM/main/readme.md
- [R37] UltraBench 2. https://arxiv.org/pdf/2609.28610
- [R38] Rinella M.E. et al., multisociety Delphi consensus on MASLD nomenclature, J Hepatol 79(6) (2023). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10824973/
- [R39] TabPFN package and licence. https://pypi.org/project/tabpfn · https://huggingface.co/Prior-Labs/TabPFN-v2-clf
- [R40] Up-to-date global epidemiology of nonalcoholic fatty liver disease (review summarising Riazi 2022, Younossi 2023, Quek 2023). https://hbsn.amegroups.org/article/view/118927/html
- [R41] MASLD cardiometabolic criteria and risk associations (EASL-EASD-EASO 2024 guideline tables). https://pmc.ncbi.nlm.nih.gov/articles/PMC11299976

---

## Appendix A – repository map

| Area | Paths |
|---|---|
| Main notebook | `notebooks/hepatofusion_main.ipynb` (63 cells); executed copy `…_executed_2026-11-30.ipynb` |
| Authoritative Phase 1 tables | `notebooks/outputs_img-inner_clean_mk-all_ex-0/` |
| Feature caches | `notebooks/cache/img_feats/`, `cache/img_feats/` |
| Script mirror | `src/models/hepatofusion.py`, `src/experiments/run_hepatofusion_benchmark.py` → `results/hepatofusion/` (A4 0.5137 vs notebook 0.5119) |
| Gen-1 | `src/train.py`, `src/evaluate.py`, `src/models/{cmcht_model,csg_fusion,cascade_heads,…}.py`, `src/training/`, `src/pretrain/simclr.py`, `run_pipeline.py`, `results/{evaluation_metrics.json,experiments/,ablation_table.md,final/}` |
| Serving | `api/server.py`, `frontend/` |
| Tests | `tests/*.py` (23 pass) |
| Docs | `README.md`, `PIPELINE_DOCUMENTATION.md`, `FINAL_PROJECT_REPORT.md`, `Docs/` |
| Branches | local `main`, `Phase1`, `backup-2026-11-30`; remotes `origin/{main,Phase-1,Phase1,Phase-2}`, `backup/*` |

## Appendix B – claims in older documents to correct

| Document | Claim | Evidence against | Action |
|---|---|---|---|
| `README.md` §1, §3 | CSG / CUSP / CGCT effective novel contributions | N1 contradicted; N2, N3 inconclusive | Reframe as evaluated components |
| `README.md` §2.3, §11.2–11.3 | Fibrosis staging, MELD targets | No such labels | Remove / future work |
| `README.md` §2.3 | NAFLD steatosis grade Normal/Mild/Severe | Labels in the files are Normal/Benign/Malignant, undefined | Use dataset wording (§3.2) |
| `README.md` §1, §2.3 | Cirrhosis and HCC are target diseases, CT/MRI fused | Only the NAFLD ultrasound cohort is linked; ILPD/Cirrhosis are unlinked tabular pretraining; CirrMRI is Gen-1 SimCLR only | State one linked cohort |
| `README.md` §8.1 | N = 86 | 87 linked in Gen-2 | Update |
| `README.md` §15 | All phases complete | A7 skipped; demo on Gen-1 | Replace with this roadmap |
| `Docs/methodology_and_audit_defense.md` §5.5 | Multimodal significantly beats single modality | Binary Gen-1 task; Gen-2 shows no significant fusion gain | Keep as history; cite Gen-2 |
| any mention of the HF Space | Public demo | Retired 2026-12-01 | Remove links |
| `Docs/CMCHT_XAI_Dataset_Reference.docx` §1.4 | Mendeley NAFLD set = 10,352 images, 384 patients, NAS/fibrosis/biopsy labels | Those are the Saudi dataset [R5]; local copy = 87 patients, 87 images, no such labels | Correct the document; never cite it |
| Project title (all docs) | "…Prediction of Liver Diseases" | One disease (NAFLD) | Changed to "…Prediction of Liver Disease (NAFLD)" on 2026-12-01; folder and GitHub repo names still say "Diseases" |

## Appendix C – read-only analysis script

Run with `~/miniconda3/envs/cmcht/bin/python -I oof_analysis.py`. It only reads `oof_predictions.npz` and `clinical_data.csv`.

```python
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, cohen_kappa_score
R = '/mnt/d/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases/'
d = np.load(R + 'notebooks/outputs_img-inner_clean_mk-all_ex-0/oof_predictions.npz', allow_pickle=True)
y, ids = d['y'], d['ids']
q = lambda yy, pp: cohen_kappa_score(yy, pp, weights='quadratic')
P = lambda n: d[f'{n}|full|pred']            # shape (repeats=3, patients=87)
B1, B2 = P('B1 Tabular LR'), P('B2 Tabular RandomForest')
A0, A4 = P('A0 Original (CSG+CUSP+CGCT, focal)'), P('A4 +better image features')
# 1) agreement-based abstention
for r in range(3):
    ok = B1[r] == A4[r]
    print(r, ok.mean(), q(y[ok], A4[r][ok]), q(y, A4[r]), np.bincount(y[~ok], minlength=3))
BI = np.random.default_rng(0).integers(0, len(y), (1000, len(y))); ok = B1[0] == A4[0]
dq = [q(y[b][ok[b]], A4[0][b][ok[b]]) - q(y[b], A4[0][b]) for b in BI]
print('delta CI', np.nanpercentile(dq, [2.5, 97.5]))
# 2) always-wrong patients
W = np.stack([(m != y) for m in [B1, B2, A0, A4]]).all(axis=(0, 1)); print(ids[W], y[W])
# 3) fit-free clinical scores
c = pd.read_csv(R + 'data/raw/nafld_ultrasound/clinical_data.csv')
c.columns = ['id','age','sex','bmi','waist','alt','ast','glu','chol','ldl','hdl','tg','grade']
c = c.set_index('id').loc[ids]
c['HSI'] = 8*c.alt/c.ast + c.bmi + 2*(c.sex == 1) + 2*(c.glu >= 126)   # sex: file codes Female = 1
for s in ['HSI', 'alt', 'ast']:
    print(s, spearmanr(c[s], y)[0], roc_auc_score(y > 0, c[s]), roc_auc_score(y == 2, c[s]))
print('HSI>36 by class', [(c.HSI[y == k] > 36).mean() for k in range(3)])
```
