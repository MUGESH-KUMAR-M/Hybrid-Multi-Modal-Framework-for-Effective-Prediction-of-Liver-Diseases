# data/archive_unpaired/: datasets NOT used by the active pipeline

Archived 2026-12-04. The project now uses **only paired data**: pre-treatment CT, blood tests and survival from the
same patients (Track E: WAW-TACE + HCC-TACE-Seg, in `data/raw/`). Nothing in this folder links images and blood tests
for the same person, so none of it can train or validate a multimodal model.

The files are kept unchanged and checksum-verified, not deleted. The NAFLD scripts (`scripts/prepare_external_datasets.py`,
`run_external_baselines.py`, `run_trackb_reliability.py`, `make_phase2_figures.py`), the Phase 1 code (`config/config.yaml`,
`src/experiments/`, `run_pipeline.py`) and the legacy dashboard API (`api/server.py`) read from here, so they still run.

| Folder | What it is | Why it is unpaired |
|---|---|---|
| `raw/nhanes_2017_2018`, `raw/nhanes_2021_2023` | NHANES blood tests + FibroScan labels | no images |
| `raw/nhanes3`, `raw/nhanes_mortality` | NHANES III ultrasound *readings* + mortality | no images (graded readings only) |
| `raw/olmsted_nafld` | Olmsted NAFLD cohort (labs + outcomes) | no images |
| `raw/wuhan_nafld` | Wuhan NAFLD (labs + ultrasound diagnosis) | no images |
| `raw/byra` | Byra ultrasound frames + biopsy fat % | no blood tests |
| `raw/nafld_ultrasound` | Mendeley "NAFLD" set (Phase 1) | **falsely paired**: images are byte-identical AUL focal-mass images, not from the clinical rows' patients |
| `processed/nafld_cohorts`, `processed/features` | tables / DINOv2 features built from the above | derived from unpaired data |
| `processed/nafld_*`, `hepatofusion_*`, `preprocessing_report.json` | Phase 1 Mendeley processing (used by the legacy dashboard) | derived from the Mendeley set |

To restore a dataset to active use, move it back to `data/raw/` or `data/processed/` and revert the path change in
the scripts listed above (commit of 2026-12-04, "archive unpaired data").
