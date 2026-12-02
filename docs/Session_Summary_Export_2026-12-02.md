# Detailed Session Export & Technical Summary (2026-12-01 – 2026-12-02)

**Project:** Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease (NAFLD)  
**Workspace:** `/mnt/d/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases`

---

## 1. Project Memory & Phase 1 Audit
- **Project Evolution:**
  - **Gen-1 (`CMCHT-XAI`):** Swin-Tiny + FT-Transformer + CSG-Fusion + CUSP-Cascade + CGCT (`28.5M` params) on 86 paired NAFLD patients, plus ILPD (`583`) and Mayo PBC/Cirrhosis (`418`), and `CirrMRI600+` (`5.5 GB`). Currently loaded by `api/server.py` (`checkpoints/cmcht_xai_best.pth`) with staging suppressed (`Stage Kappa = 0.000`).
  - **Gen-2 (`HepatoFusion`):** 3-class grading (`Normal=0 / Benign=1 / Malignant=2`, `N=87`) in `notebooks/hepatofusion_main_executed_2026-11-30.ipynb` (~85% complete). Best model `A4 (DINOv2)` reached `QWK 0.512 [0.34, 0.65]`, vs tabular LR `0.423`. Agreement-based abstention raised answered-case QWK to `0.634–0.647` at `63–66%` coverage.

---

## 2. Dataset Audit & Provenance Discovery
### A. Project Dataset (Zip 2) vs. Downloads Dataset (Zip 1)
- `Clinical_data.xlsx` (`55,346` bytes, MD5 `fb33b6dadd90629dba46698030f88640`, `87 × 13`) is **byte-identical** in both.
- **39/87 images differed** between Zip 1 (`images/malignent/`) and Zip 2 (`images/malignant/`):
  - `38` matching filenames had different pixel contents/resolutions (`6` benign, `9` normal, `23` malignant).
  - `1` filename differed: Zip 1 had `malignent/id86.jpg` (matching Excel `id86 = Malignant=2`), while Zip 2 had `malignant/id84.jpg` (duplicating `normal/id84.jpg`, where Excel `id84 = Normal=0`).

### B. Root-Cause Discovery: 87/87 Overlap with AUL
- Comparing against **AUL (`Annotated Ultrasound Liver images`, Zenodo `7272660`, `735` images)** proved that **87/87 images in BOTH Zip 1 and Zip 2 are byte-for-byte MD5 matches to AUL** (`0` class mismatches).
- **Conclusion:** AUL is a **focal liver mass** dataset (`Normal / Benign mass / Malignant mass`), not NAFLD steatosis, and the 87 images have **no real patient link** to `Clinical_data.xlsx`. Therefore, Mendeley 87 is excluded from clinical evidence and kept only as a legacy demo / provenance case study.

---

## 3. NAFLD-Only Pivot (`Plan v3`) & Verified Datasets on Disk
All non-NAFLD datasets (`ILPD`, `Mayo PBC/Cirrhosis`, `CirrMRI600+`, `AUL`, `Mendeley v4`, `NHANES 2017–18 mortality`) were removed from active use, leaving **strictly NAFLD/MASLD cohorts** in `data/raw/`:

| Dataset | Path | Eligible N | Role & Ground Truth |
|---|---|---|---|
| **NHANES 2017–18** | `data/raw/nhanes_2017_2018/` | `4,443` (`1,234` NAFLD) | **Development (Tracks A & B):** Blood/body markers ↔ FibroScan (`CAP ≥ 302`, `LSM ≥ 8.2 / 9.7 kPa`), excess alcohol & HBV/HCV excluded. |
| **NHANES 2021–23** | `data/raw/nhanes_2021_2023/` | `5,089` (`1,315` NAFLD) | **Temporal External Test (Tracks A & B):** Same schema, zero participant overlap. |
| **Wuhan NAFLD** *(manually downloaded & extracted)* | `data/raw/wuhan_nafld/` (original Dryad file names; duplicate `wuhan_nafld.xlsx` removed) | `1,592` (`973` NAFLD / `619` non-NAFLD) | **Geographic External Test (Track A):** Dryad `10.5061/dryad.7d7wm3809` (CC0), SHA-256 `ee29e3d0618a1fe7cdf8526084bbe697feee0d4e67aa08ccaf997cb7a006d50c` verified. `0` missing, `0` duplicates. *(Requires SI→mg/dL conversion, binned age mapping, shared marker subset, and dropping `FIB-4 score` to avoid leakage.)* |
| **NHANES III + 2019 Mortality** | `data/raw/nhanes3/`, `data/raw/nhanes_mortality/` | `12,587` (`26.7` yr median follow-up) | **Long-Term Mortality Risk (Track D):** Ultrasound steatosis grade + death outcomes. |
| **Olmsted NAFLD** | `data/raw/olmsted_nafld/` | `17,549` (up to ~`20` yr follow-up) | **Prospective Future Risk (Track D):** Incident NAFLD, T2D, CVD, death. |
| **Byra** | `data/raw/byra/` | `55` patients (`550` frames) | **Ultrasound Image Branch (Track C):** Zenodo `1009146` (CC BY 4.0), biopsy-confirmed steatosis (`0–85%`). |

- **Tests Verified:** `python -m pytest tests -q` → **33 passed** (19.30s).

---

## 4. Key Baseline Results (`results/external/baselines.md`)
- **Track A — NAFLD Detection (`NHANES 2017–18 → 2021–23`):** `16-marker HistGB` `AUROC 0.851` (`[0.840, 0.863]`), `11-marker Logistic` `0.850`, matching fit-free `FLI 0.849`.
- **Track B — Fibrosis Triage Within NAFLD (Headline):**
  - `F≥2 (LSM ≥ 8.2)`: `16-marker Logistic` `AUROC 0.740` vs `FIB-4 0.576` / `NFS 0.657`.
  - `F≥3 (LSM ≥ 9.7)`: `16-marker Logistic` **`AUROC 0.776 [0.743, 0.809]`** vs **`FIB-4 0.591 [0.547, 0.635]`** / `NFS 0.699` (guideline `FIB-4 ≥ 1.3` catches only `39.8%` of `F≥3` cases).
- **Track A, second external test — Wuhan:** NHANES-trained model `AUROC 0.764 [0.735, 0.792]` vs `HSI 0.768`; needs local recalibration (`+0.32`).
- **Track C — Ultrasound Steatosis (`Byra`):** Frozen `DINOv2` patient-grouped linear probe `AUROC 0.934` (range over repeated CV runs `0.906–0.958`, not a CI).
- **Track D — Longitudinal Risk:**
  - **Olmsted:** Incident NAFLD `C-index 0.731`; NAFLD predicts incident T2D (`HR 2.054`), heart failure (`HR 1.252`), and all-cause death (`HR 1.437`).
  - **NHANES III:** After excluding heavy drinkers & HBV/HCV, ultrasound NAFLD has `HR 1.047` (not significant) for CVD death, while **`FIB-4 ≥ 2.67` carries `HR 1.515 [1.119, 2.051]`**.

---

## 5. Deep Medical & Dataset Decisions Resolved
1. **Disease Scope:** **Strictly NAFLD/MASLD only** — matches project title *"A Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease (NAFLD)"* and [Semester8_Phase2_Plan_v3.md](file:///mnt/d/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases/docs/Semester8_Phase2_Plan_v3.md).
2. **Imaging Modalities:**
   - **X-rays:** Invalid for NAFLD (cannot detect liver fat).
   - **MRI-PDFF:** Gold standard medically, but **no open-access paired `NAFLD MRI-PDFF + Blood` dataset** exists (public liver MRI like `CirrMRI600+`/TCIA are cirrhosis/oncology).
   - **Ultrasound:** Measures parenchymal brightness, liver–kidney contrast, deep beam attenuation, and vessel/diaphragm blurring.
3. **Same-Patient Paired `Ultrasound + Blood` Reality Check:**
   - **Update (2026-12-02, browser check):** **BEHSOF has been withdrawn** – Figshare returns 410 "removed – did not adhere to figshare's terms and conditions". It was the only paired candidate; it is now excluded. The Kaggle mirror is images only (no clinical table). `AD-MAGNet` = fake AUL copies. `Saudi NAFLD` = **ultrasound + biopsy only, no blood tests and no patient IDs**, user agreement required.
   - **Honest paths:** validate each modality independently on real same-patient cohorts (**Plan v3**); request PGIMER RXL-FLFib via its form; or collect **local hospital retrospective same-visit data** (`Ultrasound + Blood + FibroScan/US grade`) with IEC approval and strict de-identification.

---

## 6. Key Documents Created / Active
- [Semester8_Phase2_Plan_v3.md](file:///mnt/d/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases/docs/Semester8_Phase2_Plan_v3.md) — Active Phase 2 plan
- [Phase2_Dataset_Research.md](file:///mnt/d/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases/docs/Phase2_Dataset_Research.md) — Verified NAFLD-only dataset registry & audit
- [NAFLD_Deep_Case_Study.md](file:///mnt/d/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases/docs/NAFLD_Deep_Case_Study.md) — Medical & empirical NAFLD case study
- [baselines.md](file:///mnt/d/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases/results/external/baselines.md) — Verified baseline metrics
