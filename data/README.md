# data/: paired data only

Since 2026-12-04 the project uses **only paired data**: CT images, blood tests and survival recorded for the **same
patients**. All unpaired datasets (NHANES, NHANES III, Olmsted, Wuhan, Byra, the Mendeley set) were moved, unchanged, to
[`archive_unpaired/`](archive_unpaired/README.md).

```
data/
├── raw/
│   ├── waw_tace      -> /mnt/e/datasets/waw_tace       WAW-TACE (Zenodo 12741586, Poland), 233 patients, development set
│   └── hcc_tace_seg  -> /mnt/e/datasets/hcc_tace_seg   HCC-TACE-Seg (TCIA, MD Anderson, USA), 105 patients, external test
├── processed/
│   └── hcc_tace/     tables built from raw/ (git-ignored)
└── archive_unpaired/ unpaired datasets (not used by the active pipeline)
```

The CT data is large (WAW-TACE about 15 GB, HCC-TACE-Seg 28.6 GB in 677 series), so it lives on `/mnt/e/datasets` and is
symlinked here. Download and verify (resumable, MD5 per Zenodo file, zip test + DICOM count per TCIA series):

```bash
python scripts/download_hcc_tace.py --root /mnt/e/datasets            # or --only waw / --only tcia
```

URLs, licences (both CC BY 4.0), leakage rules and decisions: `src/hcc/registry.py` and
[`docs/Track_E_HCC_TACE_Prognosis_Plan.md`](../docs/Track_E_HCC_TACE_Prognosis_Plan.md).

## What is paired, per patient

| Dataset | Linked by | Paired per patient |
|---|---|---|
| WAW-TACE | `PATPRI` | multiphase CT + tumour and organ masks + supplied radiomics + age, sex, etiology, albumin, bilirubin, INR, creatinine, AFP, ALT, lesion number/size, Child-Pugh, BCLC + overall survival and progression |
| HCC-TACE-Seg | TCIA `PatientID` | pre- and post-TACE CT + DICOM-SEG (liver, tumour, vessels) + clinical spreadsheet (Child-Pugh, BCLC, AFP, tumour size, CLIP, Okuda) + survival and time to progression |

Only pre-treatment inputs are used (post-TACE response columns and the post-TACE CT study are excluded; see the plan §3).
The two cohorts are never pooled: WAW-TACE develops the model, and HCC-TACE-Seg tests it once, after the model is frozen.
