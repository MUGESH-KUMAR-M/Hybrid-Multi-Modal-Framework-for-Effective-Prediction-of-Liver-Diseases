# Phase 2 – NAFLD datasets: relevance, verification and evidence (v2, NAFLD-only)

*"A Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease (NAFLD)"*
*Re-verified 2026-12-02. Supersedes the same-day v1 of this file, which still carried non-NAFLD datasets (AUL focal-lesion track, ILPD, Mayo PBC). Every number comes from a file produced by the commands below. "Verified" means the file was downloaded from the original host, its SHA-256 was recorded in the registry and re-checked against the file on disk, and its contents were opened and range-checked.*

| Reproduce | Command |
|---|---|
| Download (SHA-256 verified), build, validate | `python scripts/prepare_external_datasets.py` |
| + reproduce the Mendeley provenance audit | `python scripts/prepare_external_datasets.py --audit` |
| Baselines (NAFLD detection, fibrosis-in-NAFLD triage, risk, image probe) | `python scripts/run_external_baselines.py --images` |
| Tests | `pytest tests` (33 passing; 10 in `tests/test_external_data.py`) |
| Registry: URL, SHA-256, licence, decision, reason for every dataset | `src/external_data/registry.py` |
| Data layout | `data/raw/<dataset>/` (verified original files; Olmsted `nafld.rda` and Byra `frames/` extracted there) → `data/processed/nafld_cohorts/*.csv` (analysis tables) and `data/processed/features/` (image features). All git-ignored. |
| Outputs | `results/external/dataset_validation.json`, `results/external/baselines.{json,md}`, `results/external/provenance_audit_mendeley_vs_aul.csv` |

---

## 1. Answer in brief

1. **Datasets that are genuinely NAFLD data, verified and in use:**
   - NHANES 2017–2018 and NHANES 2021–2023 (FibroScan CAP/LSM + routine labs);
   - NHANES III with its 2019 mortality linkage (ultrasound-graded steatosis + about 27 years of outcomes);
   - the Olmsted County NAFLD cohort (dated incident events);
   - the Byra ultrasound set (biopsy-graded steatosis in severe obesity).
2. **Verified, downloaded by hand.** The Wuhan NAFLD health-check set (Dryad, CC0) was downloaded through a browser on 2026-12-02 (Dryad requires a login). Both files match the SHA-256 published by Dryad. It contains blood tests + ultrasound diagnosis, **no images**, so it is a second external test for NAFLD detection, not paired image data (§5.2, §8.5).
3. **Removed from the project: not NAFLD data, not genuine, retracted, or unavailable.** The rejected sets are listed in §5. Their files were **deleted** from the working tree on 2026-12-02 (repo-tracked ones remain recoverable from git history; public ones can be re-downloaded from the registry URLs):
   - **ILPD** – a mix of liver diseases;
   - the **Mayo "cirrhosis"** dataset – primary biliary cholangitis;
   - **CirrMRI600+** – cirrhosis MRI;
   - **AUL** – focal liver masses;
   - **the Mendeley "NAFLD Severity" dataset** – all 87 images are copies of AUL focal-mass images.
4. **The original Mendeley dataset is not valid NAFLD evidence.** The repo copy stays in place only because the existing notebook, API and UI read it. It may appear in the thesis only as a provenance case study.
5. **No public dataset pairs NAFLD ultrasound images with the same patients' blood tests.** BEHSOF was the only candidate, but it has been **withdrawn**: on 2026-12-02 Figshare returned 410 "removed – did not adhere to figshare's terms and conditions" (§5.3) and is excluded. Fusion can be demonstrated, not validated, unless paired data is obtained with permission.

---

## 2. Which disease the project actually targets

| Layer | What it predicts today | Valid for NAFLD? |
|---|---|---|
| HepatoFusion notebook, `config/config.yaml` | Mendeley "Liver Grade" 0/1/2 (folder names Normal/Benign/Malignant) on 87 rows | **No.** The images are AUL focal-mass images (§3); the clinical rows have no documented origin. |
| Gen-1 CMCHT-XAI + `api/server.py` | Binary "disease" + suppressed 4-stage head (stage κ = 0.000) | **No.** There are no staging labels. |
| Frontend | Strings "Normal (F0) / Steatosis (F1) / Fibrosis (F2) / Cirrhosis (F3/F4)" | **No.** No model produces fibrosis stages; the strings also mix steatosis with fibrosis stages (F0–F4 is a *fibrosis* scale). |

**The target disease from now on is NAFLD/MASLD only.** Each task type it supports, and the data behind it:

| Task type | Meaning here | Data |
|---|---|---|
| Detection | Is steatosis (NAFLD) present now? | NHANES (CAP ≥ 302 dB/m), Byra (biopsy > 5 % fat) |
| Grading / staging | Steatosis S1–S3; fibrosis F≥2 / F≥3 / F4 | NHANES CAP/LSM cut-offs (Eddowes 2019); NHANES III ultrasound grade |
| Risk triage (current) | Among people with NAFLD, who probably has significant / advanced fibrosis and needs referral? | NHANES, restricted to NAFLD |
| Future risk | Probability of a *new event* within a horizon | Olmsted (incident NAFLD, diabetes, CVD, death); NHANES III (death) |

---

## 3. The original dataset (Mendeley 6rg4hk6728): not NAFLD data

| Check | Result |
|---|---|
| Repo copy | Mendeley v1–v3 (byte-identical tree; v3 zip SHA-256 `a1e9289c…`) |
| Downloads copy | v4 (2026-10-05, zip SHA-256 `fa0cec2d…`, registered for the audit) |
| v3 → v4 | Clinical xlsx identical; **39/87 images replaced** under the same IDs |
| **Image origin** (re-run 2026-12-02 from the archive) | **v1–v3: 87/87, and v4: 87/87, byte-identical to images in AUL (Zenodo 7272660), all in the same class as in AUL** |
| What AUL's classes mean | Normal liver / benign liver **mass** / malignant liver **mass** (mass masks exist for every Benign and Malignant image) |
| Image ↔ patient link | None (images were re-assigned between versions; AUL has no patient data) |
| Clinical table | No documented origin, site or ethics statement |

**Verdict.** Not usable as NAFLD data. It is not usable as multimodal data either: the image and the clinical row of a "patient" do not come from the same person. Earlier fusion results on it (e.g. QWK 0.512) are not clinical evidence.

---

## 4. Disease background (what the labels and features must reflect)

| Topic | Summary | Source |
|---|---|---|
| Definition | NAFLD = hepatic steatosis (≥ 5 % of hepatocytes) without significant alcohol use or another cause. Renamed **MASLD** in 2023: steatosis plus ≥ 1 cardiometabolic criterion. **MetALD** is MASLD with 140–350 g/week (women) or 210–420 g/week (men) of alcohol. | Rinella et al., J Hepatol 2023; EASL-EASD-EASO CPG 2024 (doi:10.1016/j.jhep.2024.04.031) |
| Cardiometabolic criteria | Any one of:<br>• BMI ≥ 25 (≥ 23 Asian) or waist > 94 cm (men) / > 80 cm (women)<br>• fasting glucose ≥ 100 mg/dL, HbA1c ≥ 5.7 %, or type 2 diabetes<br>• BP ≥ 130/85<br>• TG ≥ 150 mg/dL<br>• HDL ≤ 40 mg/dL (men) / ≤ 50 mg/dL (women) | Rinella 2023 |
| Exclusions used here | Excess alcohol (> 30 g/day men, > 20 g/day women, i.e. above the MASLD limit); HBsAg-positive; HCV RNA (NHANES 2017+) or HCV antibody (NHANES III) positive | EASL 2024; NHANES documentation |
| Risk factors | Obesity (visceral), insulin resistance / type 2 diabetes, dyslipidaemia, hypertension, age, PNPLA3 genotype | EASL 2024 |
| Symptoms | Usually none; found through raised ALT/AST or imaging | EASL 2024 |
| Progression | Steatosis → steatohepatitis → fibrosis F1–F4 → cirrhosis → decompensation / HCC. **Fibrosis stage is the strongest predictor of mortality.** | Dulai et al., Hepatology 2017;65:1557 |
| Clinical pathway | Find steatosis/risk, then FIB-4 (< 1.3 rules out advanced fibrosis), then elastography (LSM) if indeterminate or high | EASL-EASD-EASO 2024 |
| Label cut-offs used | CAP 302 / 331 / 337 dB/m → S≥1 / S≥2 / S3. LSM 8.2 / 9.7 / 13.6 kPa → F≥2 / F≥3 / F4. Derived against biopsy in 450 NAFLD adults; in a general population PPV falls and NPV rises. | Eddowes et al., Gastroenterology 2019 |
| Fit-free comparators | FLI (Bedogni 2006), HSI (Lee 2010) for steatosis; FIB-4 (Sterling 2006; NAFLD cut-offs 1.3 / 2.67, Shah 2009) and NFS (Angulo 2007) for fibrosis | as cited |
| Co-existence | Alcohol (MetALD) and viral hepatitis can co-exist; they are excluded so the label means NAFLD. NAFLD raises the risk of type 2 diabetes, CVD and HCC. | EASL 2024; Allen 2018 |

---

## 5. Every dataset reviewed, and the decision

Hosts were checked through their own APIs or pages on 2026-12-02. Kaggle mirrors were never used: every candidate's original host was reachable, and mirrors add version uncertainty (as the Mendeley case shows).

### 5.1 Included (downloaded, checksum-verified, opened)

| Dataset | NAFLD labels | Eligible size | Original URL | Licence | Role |
|---|---|---|---|---|---|
| **NHANES 2017–2018**: DEMO, BMX, BIOPRO, HDL, TRIGLY, GLU, TCHOL, LUX, ALQ, HEPC, HEPBD, GHB, CBC (13 XPT files) | CAP steatosis; LSM fibrosis; MASLD criteria; alcohol and viral exclusions | 4,443 adults | https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017 | Public use (NCHS data-use restrictions) | Development |
| **NHANES Aug 2021–Aug 2023** (same 13 components) | same | 5,089 adults; **0 shared SEQN** with 2017–18 | https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023 | Public use | Temporal external test (used once) |
| **NHANES III HGUHS** + lab/exam (1988–94; images re-read 2009–10) | Ultrasound steatosis grade 0–3 plus 5 graded features. NAFLD = moderate/severe without excess alcohol (MAPE1–4) or HBsAg/anti-HCV. | 12,587 adults | https://wwwn.cdc.gov/Nchs/data/nhanes3/34a/HGUHS.htm | Public use | Long-term outcomes; concept labels |
| **NCHS 2019 Linked Mortality File (NHANES III)** | Death, cause group, months of follow-up | linked by SEQN | https://www.cdc.gov/nchs/linked-data/mortality-files/index.html | Public use (perturbed) | Outcomes for NHANES III |
| **Olmsted County NAFLD cohort** (`survival::nafld1/2/3`, v3.8-13) | NAFLD diagnosis 1997–2014 + age/sex-matched controls; dated incident NAFLD, diabetes, MI, stroke, HF, death | 17,549 people (3,545 NAFLD) | https://cran.r-project.org/package=survival | LGPL ≥ 2 | Future risk |
| **Byra et al. B-mode fatty liver** | Wedge-biopsy steatosis (> 5 % = positive) in 55 bariatric patients (BMI 45.9 ± 5.6), 10 frames each | 55 patients / 550 frames | https://zenodo.org/records/1009146 | CC BY 4.0 | Image branch (steatosis) |

On 2026-12-02 every registered file was re-hashed against the registry: 34 included files plus 4 audit-only files (AUL ×3, Mendeley v4). **38/38 match.**

### 5.2 Included – manual download (verified from host metadata)

| Dataset | Why relevant | Verification | Access |
|---|---|---|---|
| **Wuhan fat-to-muscle ratio & NAFLD** (Dryad doi:10.5061/dryad.7d7wm3809; BMJ Open 2023, doi:10.1136/bmjopen-2023-072489) | 1,592 health-check adults aged ≥ 40 (China), fatty liver by ultrasound, routine labs: a second external test from another country | **Downloaded 2026-12-02**; xlsx and README match the Dryad SHA-256 (`ee29e3d0…d50c`, `85549c8c…b848`); opened and profiled (§6) | Login needed on Dryad. Files are kept unchanged in `data/raw/wuhan_nafld/`. |
| **Saudi NAFLD ultrasound** (Data in Brief 2025, doi:10.1016/j.dib.2024.111266, PMC11774810) | 384 patients, 10,352 images, biopsy steatosis grade 0–3 + NAS fibrosis 0–4 | Full article read 2026-12-02: images in class folders only; **no clinical/lab table and no patient IDs** ("no specific metadata file containing patient information, such as patient ID … is provided") | Signed user agreement via OSF (doi:10.17605/OSF.IO/C2YG8). Use only as a held-out image test: without patient IDs, any split inside it can leak. |
| **PGIMER FibroScan-labelled MASLD ultrasound** (Bose et al., Abdominal Radiology 2025, doi:10.1007/s00261-025-05309-9; code github.com/RadioX-Labs/RXL-FLFib) | Indian MASLD patients: 111 patients / 1,131 images (+ 23 / 155 temporal set), FibroScan-labelled steatosis and fibrosis | Paper (PubMed 41284028) and repo checked 2026-12-02. The often-quoted "224 patients / 2,644 images" includes 113 BEHSOF patients; only 134 patients are new. Blood tests are not described. | By request only (Google Form in the README); no licence stated. Ask whether labs and CAP/LSM values are included. |

### 5.3 Unverified (not used until verified)

| Dataset | Status |
|---|---|
| **BEHSOF** (Figshare doi:10.6084/m9.figshare.26389069; Zamanian, Shalbaf et al. 2024) | Was genuinely paired (113 patients, ~1,669 images + 62-column clinical/FibroScan table), but the record is now **withdrawn**: on 2026-12-02 Figshare returned 410 "removed – did not adhere to figshare's terms and conditions". The Kaggle mirror (mahendarbyra/behsof-dataset) has only NAFLD/Non-NAFLD jpg folders – no table, no IDs. | **Excluded** – withdrawn by the repository; consent/licence cannot be established |

### 5.4 Excluded

| Dataset | Reason | Action |
|---|---|---|
| Mendeley "NAFLD Severity" 6rg4hk6728 (v1–v4) | Images are AUL focal-mass copies; no real patient link (§3) | Repo copy kept for the legacy demo; v4 fetched to a temp folder only by `--audit` |
| AUL (Zenodo 7272660) | Focal liver masses, not NAFLD | Not stored; fetched to a temp folder only by `--audit` |
| UCI ILPD | "Liver patient vs not", mixed causes | Deleted (git history) |
| Mayo "cirrhosis" (repo `data/raw/Cirrhosis`) | Primary biliary cholangitis trial | Deleted (git history) |
| CirrMRI600+ | Cirrhosis MRI (wrong disease focus and modality) | Deleted (git history) |
| NCHS mortality for NHANES 2017–18 | NAFLD-relevant, but follow-up ≤ 2.5 years is too short | Deleted (re-downloadable) |
| **NAGALA** (Dryad doi:10.5061/dryad.8q0p192) | **Retracted** by the authors: consent limits use to the original study. Many papers and mirrors still circulate it. | Never download any copy |
| Wenzhou non-obese NAFLD (Dryad doi:10.5061/dryad.1n6c4) | DOI registered (CC0), but the Dryad page returns 404 and the API says it cannot be viewed | Unavailable |
| Dryad doi:10.5061/dryad.cfxpnvx5s (sleep & NAFLD) | Built on UK Biobank (needs a UKB application); NAFLD by FLI only | Not patient-level public data |
| Dryad doi:10.5061/dryad.b7fs1j3 | Meta-analysis 2×2 tables | Not patient-level |
| AD-MAGNet (Mendeley 74pp4d9jfg) | Not genuine: contains only the 735 AUL images; 0 of 18,000 catalogued files exist; relabelled public tables | Rejected |
| SMC-LUD, TCIA B-mode-and-CEUS-Liver | Focal liver lesions | Rejected |
| WAW-TACE (Zenodo 12741586, CC BY 4.0) | Liver cancer (HCC) multiphase CT + labs, 233 TACE patients; checked 2026-12-03: **0 NAFLD/NASH** etiology (virus 114, alcohol 86, other 33) | Rejected |
| Zenodo 19407255 ("Influence of BMI on liver ultrasound accuracy") and Zenodo 22686712 ("Ultrasound signs of steatosis in NAFLD") | Labelled "Dataset" but each holds only a short journal-article PDF (191-194.pdf, 88-90.pdf); no images or patient data | Not datasets |

---

## 6. Quality of the included datasets

From `results/external/dataset_validation.json`. All counts are eligible analysis rows.

| Dataset | Rows | Dup. IDs | Labels | Missingness | Exclusions / notes |
|---|---|---|---|---|---|
| NHANES 2017–18 | 4,443 | 0 | NAFLD (S≥1) 1,234 (27.8 %), S≥2 704, MASLD 1,227. Fibrosis, all eligible: F≥2 410, F≥3 263, F4 105. **Within NAFLD: F≥2 256 (20.7 %), F≥3 167 (13.5 %).** | LDL 54 % and fasting glucose 53 % (fasting subsample, by design); labs ≤ 6 % | From 4,746 adults with a complete exam: viral 70, excess alcohol 238. A complete exam (LUAXSTAT = 1) already implies a valid LSM, so 0 more were removed. **Alcohol unknown: 1,140** (kept, flagged → sensitivity analysis). |
| NHANES 2021–23 | 5,089 | 0 | NAFLD 1,315 (25.8 %). **Within NAFLD: F≥2 336 (25.6 %), F≥3 226 (17.2 %).** | LDL 50 %, fasting glucose 47 %, labs ~10 % | From 5,526 adults: viral 49, excess alcohol 393. Alcohol unknown 1,390. One implausible LDL. |
| NHANES III | 12,587 | 0 | Grades 8,108 / 1,666 / 1,906 / 907. NAFLD (moderate/severe) 2,813 (22.3 %). Deaths 4,373 (CVD 1,476). Median follow-up 26.7 y. | GGT 27 %, fasting glucose 41 % | Excess alcohol 958 and viral 428 excluded (counted before the other criteria); alcohol unknown 508 |
| Olmsted | 17,549 | 0 | 3,545 NAFLD; incident diagnosed NAFLD in controls 291; diabetes 1,058; MI 442; stroke 841; deaths 1,364 | BMI 28 %, HDL 35 %, SBP 83 % | **Source defect:** in `nafld2`, `chol` = `hdl` and `dbp` = `sbp` in every row, so cholesterol and DBP are dropped; FIB-4 is recorded only when ≥ 2.67 (used as a flag). Duplicated feature rows (3,530) are expected with 5 coarse covariates, not duplicate people. |
| Byra | 55 / 550 | 0 | 38 steatosis / 17 normal; fat 0–85 % | – | Rule fat ≥ 5 % ⇔ label holds for all 55; one scanner, one centre |
| Wuhan | 1,592 | 0 | Ultrasound NAFLD 973 (61.1 %); **strict (non-drinkers) 1,072, NAFLD 616 (57.5 %)** | 0 missing cells as published; after resetting author-imputed cells: glucose 0.9 %, TG 0.8 %, HDL 0.6 %, TC/LDL 0.5 % | **(1) `FIB-4 score` = 0 for all 619 non-NAFLD rows** (computed only for cases): label leak, dropped. **(2)** Age only in 10-year bands; exact age is recoverable from FIB-4 only for cases (leak), so band midpoints are used for everyone. **(3)** 59 author mean-imputed cells in 28 rows (detected by > 2 decimals) reset to missing. **(4)** Alcohol use is yes/no; 357 NAFLD-labelled people drink, so the label is "fatty liver on ultrasound" and strict NAFLD = non-drinkers. **(5)** One implausible TC (0.93 mmol/L). No waist, GGT, HbA1c, albumin, so FLI/NFS cannot be computed; HSI can. |

**Leakage checks:**
- NHANES 2017–18 vs 2021–23 share 0 SEQN.
- Every Byra frame belongs to exactly one patient; cross-validation groups by patient.
- Byra vs AUL: 0 near-duplicates.

---

## 7. How the datasets fit together (and what must not be combined)

| Track | Question | Data | Notes |
|---|---|---|---|
| **A – NAFLD detection** (primary) | Steatosis now, from routine markers | NHANES 2017–18 → 2021–23; Wuhan (China) as second external test | Same 11 markers as the original project; Wuhan uses the 11 markers both datasets share |
| **B – Fibrosis triage within NAFLD** (primary) | Which NAFLD patients have F≥2 / F≥3 by LSM? | NHANES, restricted to NAFLD | The clinically decisive step (EASL 2024) |
| **C – Image branch** | Steatosis from B-mode ultrasound | Byra (+ Saudi if access is granted) | Image-only; biopsy reference |
| **D – Future risk** | New events over time | Olmsted (incident NAFLD, diabetes, CVD, death); NHANES III (death) | Time-to-event models only |
| E – Paired fusion | Image + labs of the *same* patient | **None available** (BEHSOF withdrawn) | Late fusion can be demonstrated architecturally, but **not validated** |

**Do not combine:**
- Byra images with NHANES rows (different people);
- CAP/LSM labels with biopsy labels (different reference standards: compare them, never pool);
- NHANES III ultrasound grades with NHANES CAP labels (different reference and era);
- the Mendeley table with anything;
- Olmsted diagnoses with NHANES measured steatosis.

---

## 8. Baselines (re-run 2026-12-02)

`results/external/baselines.md`. The NHANES analyses are unweighted. Outputs are model scores, not clinical risk. Thresholds are fixed on development out-of-fold predictions; the external set is used once.

### 8.1 Track A – NAFLD detection (CAP ≥ 302), dev n = 4,443 → external n = 5,089

| Model | AUROC dev CV | AUROC external [95 % CI] | Calibration slope | Sens / spec (ext) |
|---|---|---|---|---|
| Logistic, 11 markers | 0.841 | **0.850 [0.837, 0.861]** | 1.05 | 0.79 / 0.75 |
| HistGB, 16 markers | 0.837 | 0.851 [0.840, 0.863] | 0.86 | 0.81 / 0.73 |
| FLI (fit-free) | – | 0.849 [0.837, 0.861] | – | – |
| HSI (fit-free) | – | 0.815 [0.801, 0.827] | – | – |

Net benefit at a 0.2 threshold: model 0.158 vs refer-all 0.073.

**Reading:** learned models match FLI but do not beat it. Any contribution must come from calibration, abstention, explanation and fibrosis triage, not from steatosis AUROC.

### 8.2 Track B – fibrosis triage within NAFLD (dev n = 1,234 → ext n = 1,315)

| Target | Model | AUROC external [95 % CI] | Calibration slope | Sens / spec (ext) |
|---|---|---|---|---|
| F≥2 (LSM ≥ 8.2; prevalence 0.207 → 0.256) | Logistic, 16 markers | **0.740 [0.709, 0.770]** | 0.72 | 0.65 / 0.70 |
| | Logistic, 11 markers | 0.733 [0.702, 0.765] | 0.73 | 0.67 / 0.65 |
| | NFS | 0.657 [0.620, 0.693] | – | – |
| | FIB-4 | 0.576 [0.539, 0.613] | – | – |
| | FIB-4 ≥ 1.3 rule | – | – | **0.38 / 0.74** |
| F≥3 (LSM ≥ 9.7; prevalence 0.135 → 0.172) | Logistic, 16 markers | **0.776 [0.743, 0.809]** | 0.77 | 0.67 / 0.75 |
| | NFS | 0.699 [0.663, 0.739] | – | – |
| | FIB-4 | 0.591 [0.547, 0.635] | – | – |
| | FIB-4 ≥ 1.3 rule | – | – | **0.40 / 0.73** |

Net benefit: for F≥3 the model beats refer-all at thresholds 0.1, 0.2 and 0.3. For F≥2 it is slightly below refer-all at 0.1 (0.169 vs 0.173) and better at 0.2 and 0.3. Gradient boosting underperforms logistic regression and is badly miscalibrated (slope 0.39), so it is not used for Track B.

**Reading:**
- In this population, the guideline FIB-4 < 1.3 rule-out misses about 60 % of NAFLD adults with LSM-defined F≥3.
- A marker model trained for this task does clearly better, but its calibration slope is below 1, so it must be recalibrated before use.
- **This is the project's strongest, clinically meaningful result.**
- Caveat: the reference standard is LSM, not biopsy, and LSM ≥ 9.7 in a community sample includes false positives (Eddowes 2019).

### 8.3 Track D – future risk

**Olmsted cohort** (Cox; 70/30 split by matched set; covariates age, sex, BMI, HDL, SBP):

| Outcome | Test events | C-index | HR of baseline NAFLD [95 % CI] |
|---|---|---|---|
| Incident diagnosed NAFLD (controls) | 99 | 0.731 | – (BMI HR 1.08 per kg/m²; HDL 0.98 per mg/dL) |
| Incident diabetes | 323 | 0.736 | **2.05 [1.76, 2.40]** |
| Incident heart failure | 174 | 0.836 | 1.25 [1.03, 1.53] |
| Incident MI | 86 | 0.756 | 1.25 [0.98, 1.60] |
| Incident stroke | 205 | 0.757 | 1.18 [0.96, 1.44] |
| Death | 397 | 0.830 | 1.44 [1.24, 1.66] |

5-year calibration of incident diagnosed NAFLD, by test quintile:

| Quintile | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Predicted | 0.7 % | 0.9 % | 1.2 % | 1.7 % | 4.0 % |
| Observed (Kaplan–Meier) | 0.4 % | 0.6 % | 1.6 % | 2.1 % | 4.9 % |

**NHANES III** (NAFLD = moderate/severe ultrasound steatosis, alcohol and viral hepatitis excluded; Cox adjusted for age and sex; n = 12,587, 30 % test):

| Outcome | HR of NAFLD [95 % CI] | HR of FIB-4 ≥ 2.67 [95 % CI] |
|---|---|---|
| All-cause death | 1.13 [1.05, 1.23] | 1.37 [1.13, 1.66] |
| CVD death | 1.05 [0.92, 1.20] (not significant) | 1.52 [1.12, 2.05] |

**Reading:** NAFLD itself adds little mortality risk once alcohol and viral hepatitis are excluded. The fibrosis marker carries the risk, which is consistent with Dulai 2017 and reinforces Track B. In the earlier run without the exclusions, the CVD hazard ratio for steatosis was 1.18 and significant; that association depended partly on alcohol and viral disease.

### 8.5 Track A – second external test: Wuhan, China (X5)

The model is trained on NHANES 2017–18 adults aged 40–79 (CAP label), using only the 11 markers both datasets share: age (in the same 10-year bands), sex, BMI, ALT, AST, platelets, glucose, TC, HDL, LDL and TG. It is then tested on Wuhan, whose label is ultrasound NAFLD.

| Wuhan cohort | n | Prevalence | NHANES model AUROC [95 % CI] | Calibration slope | Calibration-in-the-large | HSI AUROC | Wuhan-internal CV (ceiling) |
|---|---|---|---|---|---|---|---|
| Strict NAFLD (non-drinkers) | 1,072 | 0.575 | **0.764 [0.735, 0.792]** | 0.91 | +0.32 | 0.768 [0.738, 0.796] | 0.781 [0.753, 0.809] |
| All participants | 1,592 | 0.611 | 0.766 [0.740, 0.787] | 0.87 | +0.33 | 0.767 [0.744, 0.790] | 0.785 [0.761, 0.806] |

**Reading:**
- Discrimination transfers across country and reference standard. The NHANES model loses only 0.02 AUROC against a model trained on Wuhan itself, and it equals HSI.
- **Absolute probabilities do not transfer.** The model under-predicts by about 32 percentage points, because the population, the prevalence and the reference standard all differ. Any use in another population needs local recalibration-in-the-large.
- The plan's H3 transfer criterion (lower CI > 0.75) is not met (0.735).

### 8.4 Track C – image probe (Byra; frozen DINOv2, linear probe, grouped by patient)

Patient-level AUROC **0.934** (range 0.906–0.958 over 5 repeats of 5-fold CV). The data come from one centre, one scanner and a severely obese population. This shows that steatosis is visible to a generic backbone; it is not evidence of generalisation.

---

## 9. Future-risk prediction: what can be claimed

| Question | Supported? | Required wording |
|---|---|---|
| Does this person probably have NAFLD / F≥3 by FibroScan **now**? | Yes (Tracks A, B) | "Estimated probability that FibroScan would show …" |
| 5-year probability of a new NAFLD **diagnosis** | Partly (Olmsted; internal validation only) | "In a Minnesota community cohort, people with a similar profile had an observed 5-year diagnosis rate of …" |
| Effect of NAFLD on later diabetes / CVD / death | Yes, as adjusted associations | Association, not individual prediction |
| Progression to cirrhosis / HCC | **No** public dataset | Out of scope |

A classifier's probability is not a future risk. Individual risk needs a time-to-event model, a stated horizon, calibration on held-out data and, ideally, external validation (TRIPOD+AI).

---

## 10. Limitations

- **No usable paired image + lab NAFLD dataset.** BEHSOF, the one real candidate, was withdrawn by Figshare (410, terms violation). Routes left: PGIMER request, author requests, local hospital data with IEC approval.
- **FibroScan labels are surrogates.** NHANES is unweighted here; prevalence figures are sample figures, not US estimates. Blood pressure is not yet loaded, so the MASLD criteria count is a lower bound.
- **Alcohol intake is unknown for 26–27 % of eligible NHANES adults.** A sensitivity analysis that excludes them is required.
- **NHANES III:** the public mortality file is perturbed, cause groups do not isolate liver deaths, and the ultrasound reference misses mild steatosis.
- **Olmsted:** it is a 90 % public sample with code-based diagnoses, the cholesterol/DBP defect, and mostly one US county.
- **Byra:** 55 patients, one site, bariatric population, alcohol exclusion undocumented.

## 11. References

- Rinella ME et al. A multisociety Delphi consensus statement on new fatty liver disease nomenclature. J Hepatol 2023;79:1542–1556.
- EASL-EASD-EASO Clinical Practice Guidelines on MASLD. J Hepatol 2024, doi:10.1016/j.jhep.2024.04.031.
- Eddowes PJ et al. Accuracy of FibroScan CAP and LSM in NAFLD. Gastroenterology 2019;156:1717–1730. https://ora.ox.ac.uk/objects/uuid:b7fccb02-4fb3-4371-997e-edc09d6adb61
- Dulai PS et al. Increased risk of mortality by fibrosis stage in NAFLD. Hepatology 2017;65:1557–1565. https://pmc.ncbi.nlm.nih.gov/articles/PMC5397356
- Allen AM et al. NAFLD incidence and impact on metabolic burden and death: a 20 year-community study. Hepatology 2018;67:1726–1736.
- Byra M et al. Int J CARS 2018;13:1895–1903, doi:10.1007/s11548-018-1843-2; data https://zenodo.org/records/1009146
- Bedogni G et al. The Fatty Liver Index. BMC Gastroenterol 2006;6:33. Lee JH et al. Hepatic steatosis index. Dig Liver Dis 2010;42:503. Sterling RK et al. FIB-4. Hepatology 2006;43:1317. Shah AG et al. FIB-4 in NAFLD. Clin Gastroenterol Hepatol 2009;7:1104. Angulo P et al. NAFLD fibrosis score. Hepatology 2007;45:846.
- Vickers AJ, Elkin EB. Decision curve analysis. Med Decis Making 2006;26:565.
- NHANES: https://wwwn.cdc.gov/nchs/nhanes/ ; NHANES III HGUHS: https://wwwn.cdc.gov/Nchs/data/nhanes3/34a/HGUHS.htm ; NCHS Linked Mortality Files: https://www.cdc.gov/nchs/linked-data/mortality-files/index.html
- Wuhan NAFLD data: https://doi.org/10.5061/dryad.7d7wm3809 ; BMJ Open 2023, doi:10.1136/bmjopen-2023-072489
- AUL (audit reference only): https://zenodo.org/records/7272660
