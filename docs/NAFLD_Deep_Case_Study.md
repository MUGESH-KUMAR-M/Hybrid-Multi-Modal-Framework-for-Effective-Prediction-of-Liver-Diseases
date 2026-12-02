# Deep Case Study: Fatty Liver Disease (NAFLD / MASLD)

**Project:** Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease (NAFLD)  
**Scope:** Strictly **NAFLD / MASLD** (all numbers verified from `results/external/baselines.md`, `docs/Phase2_Dataset_Research.md`, and `data/raw/`).

---

## 1. Disease Definition & Modern Nomenclature (NAFLD → MASLD)

- **Legacy Term — NAFLD (Non-Alcoholic Fatty Liver Disease):** Excess fat accumulation (steatosis) in `≥ 5%` of hepatocytes, in the absence of significant alcohol intake (`> 30 g/day` men, `> 20 g/day` women) or other competing chronic liver diseases (viral hepatitis B/C, drug-induced, autoimmune).
- **2023 Consensus Term — MASLD (Metabolic Dysfunction-Associated Steatotic Liver Disease):** Defined by hepatic steatosis **plus at least 1 of 5 cardiometabolic risk factors**:
  1. Overweight / central obesity (`BMI ≥ 25 kg/m²` or `≥ 23` Asian; or waist `> 94 cm` men / `> 80 cm` women)
  2. Prediabetes / Type 2 Diabetes (`fasting glucose ≥ 100 mg/dL`, `HbA1c ≥ 5.7%`, or T2D diagnosis)
  3. High blood pressure (`≥ 130/85 mmHg` or antihypertensive therapy)
  4. High triglycerides (`≥ 150 mg/dL` or lipid therapy)
  5. Low HDL cholesterol (`≤ 40 mg/dL` men / `≤ 50 mg/dL` women)

---

## 2. Natural History: Progression & Future Risks

### A. Inside the Liver (Hepatic Progression)
1. **Simple Steatosis (MASL):** Fat accumulation without significant inflammation. Typically asymptomatic and reversible through lifestyle/weight loss (`7–10%` body weight reduction).
2. **Steatohepatitis (MASH / NASH):** Fat triggers hepatocyte ballooning, oxidative stress, and lobular inflammation (reflected by elevated `ALT`/`AST`).
3. **Liver Fibrosis (`F1 → F3`):** Chronic injury activates hepatic stellate cells, depositing scar tissue. **Fibrosis stage is the single strongest predictor of liver-related and overall mortality.**
4. **Cirrhosis (`F4`):** Extensive bridging fibrosis distorts liver architecture, risking portal hypertension, ascites, variceal bleeding, and hepatic encephalopathy.
5. **Hepatocellular Carcinoma (HCC):** Primary liver cancer risk rises sharply in `F3–F4` (and occasionally in non-cirrhotic MASH).

### B. Outside the Liver (Extra-Hepatic Risks)
Because NAFLD is a systemic metabolic disorder, patients face elevated risks of:
- **Type 2 Diabetes Mellitus** (bidirectional insulin resistance)
- **Cardiovascular Disease (CVD)** (myocardial infarction, stroke, heart failure — driven especially by advanced fibrosis and metabolic syndrome)
- **Chronic Kidney Disease (CKD)**

---

## 3. Clinical Biomarkers, Cut-Offs & Non-Invasive Scores

| Modality / Tool | Key Parameters | Clinical Thresholds Used in This Project |
|---|---|---|
| **Routine Blood & Body Markers** | `Age`, `Sex`, `BMI`, `Waist_cm`, `ALT`, `AST`, `GGT`, `ALP`, `Albumin`, `Platelets`, `Glucose`, `HbA1c`, `Triglycerides`, `HDL`, `LDL`, `Total Cholesterol` | `ALT` / `AST` elevation signals hepatocyte injury; `Platelets` drop and `AST/ALT` rises as fibrosis advances. |
| **FibroScan (VCTE) Reference** | `CAP` (steatosis, dB/m) & `LSM` (stiffness, kPa) | **Steatosis:** `CAP ≥ 302` (`S≥1`), `≥ 331` (`S≥2`), `≥ 337` (`S3`).<br>**Fibrosis:** `LSM ≥ 8.2` (`F≥2`), `≥ 9.7` (`F≥3`), `≥ 13.6` (`F4`) *(Eddowes et al., 2019)*. |
| **B-Mode Ultrasound** | Parenchymal brightness, liver–kidney contrast, deep beam attenuation, vessel/diaphragm blurring | Used in **NHANES III** (4-level grade), **Wuhan** (binary NAFLD), and **Byra** (biopsy-confirmed steatosis %). |
| **Fit-Free Steatosis Scores** | **FLI** (`BMI`, `Waist`, `TG`, `GGT`) & **HSI** (`ALT/AST`, `BMI`, `Sex`, `Diabetes`) | Screening tools for current steatosis presence. |
| **Fit-Free Fibrosis Scores** | **FIB-4** (`Age`, `AST`, `ALT`, `Platelets`) & **NFS** (`Age`, `BMI`, `Diabetes`, `AST/ALT`, `Platelets`, `Albumin`) | Guideline rule: `FIB-4 < 1.3` rules out advanced fibrosis; `≥ 2.67` flags high risk. |

---

## 4. Empirical Findings from Our Verified NAFLD Cohorts

All results below are from `results/external/baselines.md` (unweighted analyses, heavy alcohol and viral hepatitis B/C excluded):

### Track A — Current NAFLD Detection (`CAP ≥ 302 dB/m`)
- **Cohorts:** NHANES 2017–18 dev (`n = 4,443`, prevalence `27.8%`) → NHANES 2021–23 temporal external test (`n = 5,089`, prevalence `25.8%`).
- **Results:**
  - `16-marker HistGB`: **AUROC `0.851`** (`95% CI [0.840, 0.863]`)
  - `11-marker Logistic`: **AUROC `0.850`** (`[0.837, 0.861]`, `Brier 0.1315`, `cal. slope 1.053`, `sens/spec 0.792 / 0.749`)
  - `Fit-free FLI`: **AUROC `0.849`** (`[0.837, 0.861]`) · `HSI`: **AUROC `0.815`** (`[0.801, 0.827]`)
- **Takeaway:** ML markers match `FLI` (`~0.85`) but do not beat it on raw AUROC; value must come from **fibrosis triage (Track B)** and **calibrated abstention**.
- **Second external test — Wuhan, China** (`n = 1,072` non-drinkers, ultrasound NAFLD, 11 shared markers): NHANES-trained model **AUROC `0.764` [`0.735`, `0.792`]** vs `HSI 0.768`, Wuhan-internal ceiling `0.781`. Ranking transfers; absolute probabilities do not (calibration-in-the-large `+0.32`), so local recalibration is required. The plan's H3 target (lower CI > 0.75) is not met.

### Track B — Fibrosis Triage Within NAFLD (Project Headline)
- **Cohorts:** NHANES 2017–18 NAFLD-positive (`n = 1,234`) → NHANES 2021–23 NAFLD-positive (`n = 1,315`).
- **Significant Fibrosis (`F≥2`, `LSM ≥ 8.2`, ext prev `25.6%`):**
  - `16-marker Logistic`: **AUROC `0.740`** (`[0.709, 0.770]`, `sens/spec 0.649 / 0.704`)
  - `FIB-4`: **AUROC `0.576`** (`[0.539, 0.613]`) · `NFS`: **`0.657`** (`[0.620, 0.693]`)
- **Advanced Fibrosis (`F≥3`, `LSM ≥ 9.7`, ext prev `17.2%`):**
  - `16-marker Logistic`: **AUROC `0.776`** (`[0.743, 0.809]`, `Brier 0.1194`, `cal. slope 0.771`, `sens/spec 0.668 / 0.747`)
  - `FIB-4`: **AUROC `0.591`** (`[0.547, 0.635]`) · `NFS`: **`0.699`** (`[0.663, 0.739]`)
  - **Guideline `FIB-4 ≥ 1.3` rule:** Catches only **`39.8%`** of `F≥3` cases (`spec 73.1%`); `FIB-4 ≥ 2.67` catches only **`7.0%`** (`spec 97.5%`).
- **Takeaway:** The routine-marker model substantially outperforms `FIB-4` (`0.776` vs `0.591`) and shows higher net benefit than refer-all across thresholds `0.1–0.3`, though `cal. slope 0.771` shows **recalibration is needed** before clinical use.

### Track C — Ultrasound Steatosis Imaging (`Byra` Cohort)
- **Cohort:** `55` bariatric-surgery patients (`550` B-mode frames, biopsy-confirmed steatosis `≥ 5%`).
- **Result:** Frozen `DINOv2 ViT-S/14` (`inner+clean`, patient-grouped linear probe) achieves **patient-level AUROC `0.934`** (range over 5 repeated CV runs `0.906–0.958`; not a confidence interval — 55 patients from one centre, so no generalisation claim).

### Track D — Longitudinal Future Risk (`Olmsted` & `NHANES III`)
- **Olmsted NAFLD Cohort (`n = 17,549`, Cox models):**
  - Incident NAFLD in baseline controls (`n_test = 4,197`, `99` events): **C-index `0.731`**; 5-year KM calibration tracks observed risk (`0.43%` in lowest quintile → `4.86%` in highest quintile).
  - NAFLD as predictor of future events: **New Type 2 Diabetes `HR 2.054 [1.755, 2.404]`** (`C = 0.736`), **Heart Failure `HR 1.252 [1.026, 1.527]`** (`C = 0.836`), **All-cause Death `HR 1.437 [1.242, 1.661]`** (`C = 0.830`).
- **NHANES III (`n = 12,587`, median `26.7` yr follow-up, `n_test = 3,823`):**
  - After excluding excess alcohol & viral hepatitis: ultrasound NAFLD shows **`HR 1.134 [1.050, 1.226]`** for all-cause death and **`HR 1.047 [0.919, 1.194]`** (non-significant) for CVD death — whereas **`FIB-4 ≥ 2.67`** independently predicts **CVD death (`HR 1.515 [1.119, 2.051]`)** and **all-cause death (`HR 1.371 [1.130, 1.662]`)**.

---

## 5. Provenance Case Study: Why the Original Mendeley 87 Set Is Excluded

- All `87/87` images in `data/raw/nafld_ultrasound/` (and v4) are **exact MD5 copies of AUL** (`zenodo.org/records/7272660`), a Chinese focal liver mass dataset (`Normal / Benign mass / Malignant mass`).
- Between v3 and v4, 39 images were reassigned to different IDs while `Clinical_data.xlsx` stayed identical — proving there is **no patient-level link** between images and clinical rows.
- **Role in Thesis:** Retained only as a documented **data-provenance audit case study** and legacy API/UI demo, never as clinical evidence.
