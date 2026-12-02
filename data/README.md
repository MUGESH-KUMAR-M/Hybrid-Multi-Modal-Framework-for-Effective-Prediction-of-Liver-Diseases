# data/ – NAFLD datasets (layout and what is paired with what)

Only NAFLD data is kept here. The source of truth for URLs, SHA-256 checksums, licences and decisions is
`src/external_data/registry.py`. Full verification: `docs/Phase2_Dataset_Research.md`.

```
data/
├── raw/                                  original files, exactly as downloaded (checksum-verified)
│   ├── nhanes_2017_2018/   13 .xpt       development set
│   ├── nhanes_2021_2023/   13 .xpt       temporal external test set
│   ├── nhanes3/            HGUHS.xpt, lab.dat/.sas, exam.dat/.sas
│   ├── nhanes_mortality/   NHANES_III_MORT_2019_PUBLIC.dat
│   ├── olmsted_nafld/      survival_3.8-13.tar.gz + nafld.rda (the only file extracted from it)
│   ├── byra/               .mat + frames/ (550 PNGs extracted from the .mat)
│   ├── wuhan_nafld/        Dryad xlsx + README (manual download, SHA-256 checked)
│   └── nafld_ultrasound/   LEGACY Mendeley set – demo only, NOT evidence (images are AUL copies)
└── processed/
    ├── nafld_cohorts/      analysis tables built from raw/ (nhanes_*.csv, nhanes3.csv, olmsted_nafld.csv, wuhan_nafld.csv, byra_frames.csv)
    ├── features/           cached image features (Byra, DINOv2)
    └── nafld_*, hepatofusion_*  LEGACY Mendeley processing (used by the old notebook / API)
```

Rebuild everything: `python scripts/prepare_external_datasets.py` (downloads anything missing, verifies hashes, rebuilds
`processed/nafld_cohorts`). Everything except the legacy set is git-ignored.

## What is paired (same person) – and what is not

| Dataset | Linked at person level by | What is paired for each person |
|---|---|---|
| NHANES 2017–18 / 2021–23 | `SEQN` across the 13 files | Demographics + body measures + blood tests + alcohol + hepatitis tests **+ FibroScan CAP/LSM (labels)**. Markers ↔ labels are truly paired. No images. |
| NHANES III | `SEQN` across HGUHS, lab, exam, mortality | Blood tests + body measures + alcohol **+ graded liver-ultrasound reading (label)** + death/follow-up. Ultrasound *readings*, not images. |
| Olmsted NAFLD | `id` across `nafld1` (person), `nafld2` (labs over time), `nafld3` (dated events) | Age/sex/BMI + repeated labs + NAFLD status + dated outcomes. No images. |
| Wuhan (China) | `I.D. number` | Blood tests + body measures + BP + yes/no alcohol/smoking **+ ultrasound NAFLD diagnosis (label)**. No images. Its `FIB-4 score` column is 0 for every non-NAFLD person (label leak) → dropped. |
| Byra | `patient_id` | 10 ultrasound frames **+ biopsy fat %** (label). No blood tests. |
| Mendeley (legacy) | `id` (claimed) | **Not truly paired.** Images are public AUL focal-mass images; the clinical row and image are not from the same person. |

**Not paired across datasets:** different datasets contain different people. Nothing is pooled or joined across
datasets. No public dataset verified so far has ultrasound *images* and blood tests from the same NAFLD patients,
so image + marker fusion can be demonstrated but not validated.
