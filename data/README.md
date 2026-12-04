# data/: paired multimodal data only

Every dataset here links CT images and clinical data **for the same patients**. Single-modal datasets were removed on
2026-12-04 (recoverable from git commit 0ec54fd6 and the original sources).

```
data/
├── raw/
│   ├── waw_tace      -> /mnt/e/datasets/waw_tace       WAW-TACE (Zenodo 12741586, Poland), 233 HCC patients, development
│   ├── hcc_tace_seg  -> /mnt/e/datasets/hcc_tace_seg   HCC-TACE-Seg (TCIA, MD Anderson, USA), 105 HCC patients, external test
│   └── nafld_ultrasound/  Phase 1 Mendeley set – LEGACY demo only, NOT evidence (images are AUL copies, not paired)
└── processed/
    ├── hcc_tace/     Track E tables (git-ignored)
    └── nafld_*, hepatofusion_*, preprocessing_report.json   Phase 1 Mendeley processing (legacy demo / API)
```

Download and verify (resumable; MD5 per Zenodo file; zip test + DICOM count per TCIA series; SHA-256 for the IDC clinical table):

```bash
python scripts/download_hcc_tace.py --root /mnt/e/datasets            # or --only waw / --only tcia
```

URLs, licences (both CC BY 4.0), leakage rules: `src/hcc/registry.py` and
[`docs/Track_E_HCC_TACE_Prognosis_Plan.md`](../docs/Track_E_HCC_TACE_Prognosis_Plan.md).

## What is paired, per patient

| Dataset | Linked by | Paired per patient | Pairing verified |
|---|---|---|---|
| WAW-TACE | `PATPRI` | multiphase CT (4 zips, 47.1 GB) + 377 tumour masks + organ masks + radiomics + age, sex, etiology, albumin, bilirubin, AFP, INR, creatinine, ALT, lesion number/size, Child-Pugh (`cps`), BCLC + overall survival, progression | ✅ 2026-12-04: all 233 clinical patients have CT; tumour size from CT masks vs clinical sheet ρ = 0.74 (shuffled IDs ≤ 0.19); tumour count matches in 89 % |
| HCC-TACE-Seg | TCIA `PatientID` | pre- and post-TACE CT (677 series) + DICOM-SEG (liver, tumour, vessels) + clinical table (age, Child-Pugh, BCLC, AFP, tumour size for 53/105, nodularity, CLIP, Okuda, TNM, TACE type) + OS, TTP | images ✅ 677/677 series; clinical table from NCI IDC v25 (105 × 59, SHA-256 checked), split into `hcc_tace_seg_inputs.csv` and a read-only `hcc_tace_seg_outcomes_SEALED.csv`; ✅ SEG tumour diameter vs sheet size ρ = 0.65 (n = 53); every SEG is on the earlier (pre-TACE) study |

Rules: only pre-treatment inputs (post-TACE response columns and the post-TACE CT study are never inputs); the two
cohorts are never pooled; HCC-TACE-Seg is evaluated once, after the model is frozen.

## Download status (checked 2026-12-04 16:05)

| Item | Status |
|---|---|
| WAW-TACE clinical, metadata, radiomics, tumour masks, organ masks, definitions | ✅ complete, MD5 verified |
| WAW-TACE CT `ct_scans_1_4` … `4_4` (10.4 + 10.5 + 12.8 + 13.5 GB) | ⏳ downloading, one worker per zip (`--files`, file locks), ~3.9 MB/s total on 2026-12-04 20:00; `MANIFEST_md5.json` is written by the main run when all four are MD5-verified |
| HCC-TACE-Seg images | ✅ 677/677 series, 51,968 DICOM files = NBIA ImageCount; 105 patients, 1 SEG each |
| HCC-TACE-Seg clinical table | ✅ IDC v25, SHA-256 checked (`src/hcc/tcia.py`) |
