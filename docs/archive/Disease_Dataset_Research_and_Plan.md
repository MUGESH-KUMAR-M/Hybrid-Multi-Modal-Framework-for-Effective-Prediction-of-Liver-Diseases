> **Superseded 2026-12-02 — do not follow.** This draft treats AUL as an external image-validation set. AUL is a focal-liver-mass dataset (not NAFLD) and all 87 Mendeley 'NAFLD' images are byte-identical copies of AUL images, so it is neither relevant nor independent. Current, verified version: `docs/Phase2_Dataset_Research.md` and `docs/Semester8_Phase2_Plan_v3.md`.

# Disease Identification, Dataset Validation & Implementation Plan

**Project:** Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease (CMCHT-XAI / HepatoFusion)  
**Date:** 2026-12-02  
**Status:** Verified against codebase, raw/processed datasets, and newly downloaded external datasets (`data/external/`).

---

## 1. Exact Disease Identification (Codebase & Dataset Audit)

A full audit of `src/`, `config/config.yaml`, `api/server.py`, `data/raw/`, and `docs/Semester8_Phase2_Plan.md` confirms the exact diseases and tasks currently implemented:

| Disease / Condition | Supported? | Task Type | Dataset Used | Implementation Status |
|---|---|---|---|---|
| **NAFLD / MASLD** (*Non-Alcoholic Fatty Liver Disease / Metabolic Dysfunction-Associated Steatotic Liver Disease*) | **Yes (Primary)** | • **Detection** (binary: Normal vs Abnormal)<br>• **3-Class Grading** (`Normal=0`, `Benign=1`, `Malignant=2`)<br>• **Severity Regression** (`0.0 / 0.5 / 1.0`, Gen-1 only) | `data/raw/nafld_ultrasound/` (87 linked patients, 11 clinical markers + B-mode US image) | • **Gen-1 (`CMCHT-XAI`):** Binary detection deployed in `api/server.py` (staging head suppressed).<br>• **Gen-2 (`HepatoFusion`):** 3-class grading (`QWK 0.512` for A4 DINOv2). |
| **Focal Liver Lesions (Benign vs Malignant Masses)** | **Implicitly (Image Modality Provenance)** | 3-class ultrasound classification (`Normal` / `Benign mass` / `Malignant mass`) | **Discovery (2026-12-02):** All 87 images in `data/raw/nafld_ultrasound` are **exact MD5 matches** to **AUL** (`zenodo.org/records/7272660`) | Images come from AUL (focal masses), paired with NAFLD metabolic/enzyme tabular markers. |
| **Primary Biliary Cirrhosis (PBC) / Cirrhosis** | **Yes (Secondary, Tabular-Only in Gen-1; Pretraining in Gen-2)** | • **Gen-1:** 4-class histological staging (`Stage 1–4`) + binary `Status`<br>• **Gen-2:** Tabular pretraining (`A3`) only | `data/raw/Cirrhosis/cirrhosis.csv` (Mayo Clinic PBC, 418 rows, 20 cols) | Supported in `src/data/preprocessing.py` and `src/pretrain/tabular_pretrain.py`. |
| **General Hepatobiliary Disease Screening** | **Yes (Secondary, Tabular-Only)** | Binary (`Liver Patient=1` vs `Non-Liver=2`) | `data/raw/ILPD/ilpd.csv` (UCI ILPD, 583 rows, 11 cols) | Used in Gen-1 tabular experiments & Gen-2 tabular pretraining (`A3`). |
| **Cirrhosis MRI (`CirrMRI600+`)** | **Unlabeled Pretraining Only** | Self-supervised SimCLR pretraining (not completed in Gen-1; unused in Gen-2) | `data/raw/CirrMRI600+/` (5.5 GB MRI) | Wrong modality for ultrasound; excluded from Phase 2. |
| **Future Disease-Risk Prediction** | **No** | Prospective incidence / time-to-event risk | None (cross-sectional data only, except `N_Days`/`Status` in Mayo PBC) | **Not implemented.** See Section 4 for scientific feasibility. |

> **Critical Audit Finding (2026-12-02):**  
> Running an MD5 hash comparison between `data/raw/nafld_ultrasound/NFLD_UltraSound_Image_&_Clinical_Dataset/images/` and the newly downloaded **AUL** dataset (`zenodo.org/records/7272660`, published Nov 2022) revealed that **87/87 images in both Project (Zip 2) and Downloads (Zip 1) are byte-for-byte identical copies of AUL images** (with 0 class mismatches). This explains why Zip 1 and Zip 2 differed on 39 files: they sampled different subsets of AUL images for those IDs while keeping the identical `Clinical_data.xlsx`. Consequently, the imaging branch has actually been learning **AUL focal-mass / normal ultrasound features** paired with **NAFLD metabolic tabular features**, and **87 images must be excluded from AUL** when using AUL for external validation to prevent 100% image leakage on those 87 samples.

---

## 2. Disease-Specific Dataset Collection (Verified & Downloaded)

Only datasets directly relevant to **NAFLD/MASLD**, **Liver Ultrasound (Normal/Benign/Malignant)**, **Cirrhosis (PBC)**, and **General Liver Disease** were evaluated and verified:

| Dataset | Disease / Scope | Source & Verified URL | License & Access | Size | Verification Status |
|---|---|---|---|---|---|
| **Mendeley NAFLD Ultrasound + Clinical** *(Existing Primary)* | NAFLD / MASLD + AUL-sourced US | Mendeley `10.17632/6rg4hk6728` (local copy in `data/raw/nafld_ultrasound/`) | CC BY 4.0 (listing) | 87 patients, 87 images, 11 markers | Verified locally (`86/87` paired in `nafld_paired.csv` due to missing `id86.jpg`). |
| **AUL — Annotated Ultrasound Liver Images** *(Newly Downloaded)* | Focal Liver Masses & Normal Liver (`Normal / Benign / Malignant`) | [Zenodo 7272660](https://zenodo.org/records/7272660) (`10.5281/zenodo.7272660`) | **CC BY 4.0** (Open) | **735** `.jpg` images (`100` Normal, `200` Benign, `435` Malignant) + liver/mass JSON masks | **Downloaded & Extracted** to `data/external/aul/`. **648 unseen images** remain after removing the 87 overlapping images (`89` N / `152` B / `407` M). |
| **Byra et al. — B-Mode Fatty Liver Ultrasound** *(Newly Downloaded)* | NAFLD / Hepatic Steatosis (Biopsy-proven) | [Zenodo 1009146](https://zenodo.org/records/1009146) (`10.5281/zenodo.1009146`) | **CC BY 4.0** (Open) | **55 patients**, **550 images** (10/patient, `434×636`), binary steatosis (`≥5%`: 38 vs 17) + continuous fat % (`0–85%`) | **Downloaded & Verified** in `data/external/byra_steatosis/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat`. |
| **UCI ILPD — Indian Liver Patient Dataset** *(Existing)* | General Hepatobiliary Disease | [UCI 225](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) | CC BY 4.0 | 583 rows, 10 features, binary (`416` disease / `167` non-liver) | Verified locally (`4` missing values, `13` duplicate rows). |
| **Mayo Clinic PBC / Cirrhosis** *(Existing)* | Primary Biliary Cirrhosis | UCI 878 / Kaggle (`data/raw/Cirrhosis/cirrhosis.csv`) | Public / Open | 418 rows, 20 cols (`Stage 1–4`, `Status`, `N_Days`) | Verified locally (`1,033` missing cells, `0` duplicates). |

*Excluded / Not Downloaded:* `CirrMRI600+` (MRI, wrong modality for ultrasound), `Saudi NAFLD` (384 patients, requires signed data use agreement), `NIDDK NASH CRN` (controlled access).

---

## 3. Deep Disease & Medical Research

### A. NAFLD / MASLD (*Metabolic Dysfunction-Associated Steatotic Liver Disease*)
- **Definition:** Hepatic steatosis (≥5% hepatocyte fat accumulation) plus ≥1 cardiometabolic risk factor (obesity/central adiposity, dysglycemia/T2D, hypertension, hypertriglyceridemia, or low HDL), without significant alcohol consumption or competing liver etiologies (2023 Delphi consensus).
- **Major Causes & Risk Factors:** Insulin resistance, visceral obesity (elevated BMI & waist circumference), Type 2 diabetes, hypertriglyceridemia, low HDL, sedentary lifestyle, and genetic susceptibility (e.g., *PNPLA3*).
- **Early Symptoms:** Largely **asymptomatic** in early steatosis; non-specific fatigue or right-upper-quadrant discomfort may occur. Often detected incidentally on ultrasound or via elevated transaminases.
- **Clinical Biomarkers & Imaging:**
  - *Labs:* `ALT`, `AST`, `ALT/AST` ratio, `GGT`, `Triglycerides`, `HDL`, `LDL`, `Total Cholesterol`, `Fasting Glucose` / `HbA1c`, `Platelets`, `Albumin`.
  - *Imaging:* B-mode ultrasound (increased parenchymal echogenicity, posterior beam attenuation, blurred vessel/diaphragm borders); FibroScan/VCTE (CAP & LSM); MRI-PDFF (gold standard non-invasive fat quantification); Liver Biopsy (NAS score & fibrosis F0–F4).
- **Progression & Stages:** Simple Steatosis (MASL) → Steatohepatitis (MASH: inflammation + ballooning) → Fibrosis (F1–F3) → Cirrhosis (F4) → Hepatocellular Carcinoma (HCC) / Liver Failure.
- **Coexistence:** Frequently coexists with Type 2 diabetes, metabolic syndrome, cardiovascular disease, CKD, and can coexist with viral hepatitis or focal liver lesions.
- **Key ML Predictors in Our Cohort (`N=87`):** Only `ALT` (`q = 5e-5`) and `AST` (`q = 1.4e-4`) significantly separate grades after Benjamini-Hochberg correction (`ALT` medians: `26 → 56.5 → 87 U/L`), alongside `Triglycerides` (`132 → 179 → 234 mg/dL`). Because 100% of our 87 patients (including all 11 "Normal") meet ≥1 MASLD metabolic criterion, BMI and glucose alone do not separate grades in this referral cohort.

### B. Primary Biliary Cirrhosis (PBC) / Cirrhosis
- **Definition:** Chronic cholestatic autoimmune/fibrotic liver disease characterized by progressive destruction of intrahepatic bile ducts, portal inflammation, and progression to cirrhosis.
- **Biomarkers & Stages:** `Bilirubin`, `Albumin`, `Prothrombin time`, `Platelets`, `Alk_Phos`, `Copper`, `SGOT (AST)`, `Cholesterol`, plus clinical signs (`Ascites`, `Hepatomegaly`, `Spiders`, `Edema`). Histological stages `1 → 4` (portal inflammation → periportal fibrosis → bridging fibrosis → cirrhosis).

### C. General Hepatobiliary Disease (ILPD)
- **Biomarkers:** `Total_Bilirubin`, `Direct_Bilirubin`, `Alkaline_Phosphotase`, `ALT`, `AST`, `Total_Proteins`, `Albumin`, `A/G Ratio`, `Age`, `Gender`.

---

## 4. Future Disease-Risk Prediction Feasibility

| Aspect | Scientific Reality & Project Assessment |
|---|---|
| **Can our current models predict *future* disease development?** | **No.** A classifier trained on cross-sectional data (`NAFLD`, `ILPD`, `AUL`, `Byra`) outputs `P(current label | features)` — **diagnostic probability**, NOT prospective risk `P(disease develops in T years | baseline)`. |
| **Scientifically Validated Risk Scores** | • **Steatosis Risk:** *Fatty Liver Index (FLI)* (needs GGT — **missing** in our NAFLD CSV), *Hepatic Steatosis Index (HSI)* (computable, `AUROC 0.817` for Normal-vs-Abnormal in our cohort).<br>• **Fibrosis Progression Risk:** *FIB-4* & *NAFLD Fibrosis Score (NFS)* (need **Platelets** & **Albumin** — **missing** in our NAFLD CSV).<br>• **Cirrhosis Survival / Prognostic Risk:** *Mayo PBC Risk Score* / *MELD* — supported in `Cirrhosis` dataset via `N_Days` + `Status` (time-to-event survival analysis). |
| **What Longitudinal Data Is Required?** | Multi-timepoint prospective cohorts with baseline disease-free individuals followed over 3–10+ years (e.g., **NHANES III linked mortality**, **UK Biobank**, **NIDDK NASH CRN**). |
| **What We Can & Should Implement Safely** | 1. **Diagnostic Risk Stratification + Calibrated Abstention** (HepatoFusion): output calibrated class probabilities (`ECE ≤ 0.10`) and abstain when uncertain (`O4`).<br>2. **Descriptive Clinical Score Reporting:** Report HSI alongside model predictions (never claiming future incidence).<br>3. **Optional Survival/Prognostic Module (Separate):** Only on `Cirrhosis` (`N_Days`, `Status`) using Cox / Random Survival Forest, clearly separated from NAFLD diagnosis. |

---

## 5. Dataset Quality & Compatibility Comparison

| Dataset | N | Features | Missing | Duplicates | Class Balance | Combine with NAFLD (`N=87`)? |
|---|---|---|---|---|---|---|
| **NAFLD (`data/raw/nafld_ultrasound`)** | 87 | 11 clinical + 1 US | `Waist_cm`: 4, `Glucose`: 1 | 0 exact (`id84` image in both Normal & Malignant; `id86` missing; `id40/id60` label mismatch) | `11` N / `48` B / `28` M | **Primary Development Cohort** |
| **AUL (`data/external/aul`)** | 735 (**648 clean**) | US images + liver/mass masks | 0 corrupt | **87/735 exact MD5 overlap with NAFLD** (must exclude!) | Clean: `89` N / `152` B / `407` M | **Do NOT pool into training.** Use **648 clean images** strictly for **external image-branch validation (`E10`)**. |
| **Byra et al. (`data/external/byra_steatosis`)** | 55 (550 imgs) | US images + biopsy fat % | 0 | 0 | `17` Normal / `38` Steatosis | **Do NOT pool.** Different task (biopsy steatosis vs AUL focal-mass labels); use as a **steatosis-transfer probe**. |
| **ILPD (`data/raw/ILPD`)** | 583 | 10 clinical | 4 (`A/G Ratio`) | **13 duplicate rows** (must deduplicate!) | `416` Liver / `167` Non-liver | **Separate** (only 4 overlapping features: Age, Sex, ALT, AST; no images). |
| **Cirrhosis (`data/raw/Cirrhosis`)** | 418 | 19 clinical + `N_Days` | 1,033 cells (`Stage` missing: 6) | 0 | Stage `21/92/155/144` | **Separate** (PBC survival/staging; different disease & population). |

---

## 6. 13-Point Final Implementation Plan

1. **Existing Disease Identification & Project Assessment:** Lock scope to 3-class NAFLD/MASLD grading + focal-mass ultrasound validation (with `ILPD` and `Cirrhosis` kept strictly as separate tabular/pretraining baselines). Archive Gen-1 CMCHT-XAI to `legacy/`.
2. **Disease-Wise Dataset Mapping:**
   - Primary Multimodal: `NAFLD` (`N=87`, internal `5×5` grouped CV).
   - External Image Validation (Same Image Task): `AUL` (`N=648` deduplicated unseen images).
   - External Steatosis Probe: `Byra et al.` (`N=55` patients, `550` images, patient-grouped).
   - Separate Tabular Benchmarks: `ILPD` (`N=570` after deduplication) and `Cirrhosis` (`N=412` with valid `Stage`).
3. **Verified Public Dataset URLs:** Record DOIs, Zenodo/UCI links, and `CC BY 4.0` licenses in `PROVENANCE.md` (`zenodo.org/records/7272660`, `zenodo.org/records/1009146`, `archive.ics.uci.edu/dataset/225`).
4. **Dataset Downloading & Extraction:** Completed for **AUL** (`data/external/aul/`) and **Byra et al.** (`data/external/byra_steatosis/`).
5. **Dataset Inspection & Quality Validation:** Completed MD5 deduplication (`87/735` overlap removed from AUL → `648` clean images), missingness, and duplicate checks (`13` duplicates flagged in ILPD).
6. **Data Preprocessing & Feature Alignment:**
   - Fix `id86` pairing and run sensitivity analysis excluding `id40`/`id60`.
   - Implement `inner+inpaint` ultrasound preprocessing (fan-mask + OpenCV Telea/NS overlay removal) to eliminate caliper/frame shortcuts.
   - Keep fold-internal median imputation + `StandardScaler` inside every CV fold.
7. **Disease-Wise Model Development:**
   - **NAFLD Multimodal (`HepatoFusion`):** Frozen `DINOv2` / `Swin-T` / Ultrasound-FM features + tabular `LR` / `CatBoost` / `TabPFN` + lightweight `CORAL` fusion head (`≤150k` params, CSG off by default) + OOF stacker.
   - **Reliability Layer:** Inner-fold temperature scaling + abstention threshold `τ` (max-prob, margin, agreement-deferral) with per-class coverage `≥ 50%`.
8. **Training, Validation & Independent Testing:** `5-fold × 5-repeat` `StratifiedGroupKFold` (1,000-resample patient bootstrap, Holm-corrected primary hypotheses `P1–P4`), plus external testing on `AUL (648)` and `Byra (55)`.
9. **Medical Classification Metrics:** Primary: `QWK` (with 95% CI). Secondary: `Macro-AUROC`, `Macro-F1`, `Balanced Accuracy`, `Per-Class Recall`, `MAE`, `Within-1 Accuracy`, `ECE`, and `Risk-Coverage` curves.
10. **Explainable AI & Feature Importance:** Fold-safe permutation importance, fixed SHAP (`shap 0.46.0` bug fix), Concept Bottleneck (`A7`), and constrained `DiCE` counterfactuals (immutable Age/Sex fixed, plausible physiological bounds).
11. **Disease-Risk Prediction Feasibility & Limitations:** Explicitly separate **diagnostic probability** (calibrated current-state prediction) from **prospective future risk**; report `HSI` descriptively; do not claim `FIB-4`/`FLI` or 5-year risk without longitudinal follow-up data.
12. **Integration with Existing Project:** Upgrade `api/server.py` and `frontend/` from Gen-1 (`cmcht_xai_best.pth`) to serve the frozen Phase 2 bundle with **Tier-1 tabular fallback** (when no image is uploaded) and **Abstention UI + audit log**.
13. **Final Testing, Documentation & Deployment:** Complete `pytest` suite (including `E0` CLI reproduction golden test), `REPRODUCE.md`, `model_card.json`, `TRIPOD+AI` checklist, and Docker Compose verification.
