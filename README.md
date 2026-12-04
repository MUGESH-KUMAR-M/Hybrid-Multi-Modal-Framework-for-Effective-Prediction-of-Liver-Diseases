# A Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease
### Survival prognosis of hepatocellular carcinoma after TACE from paired CT and clinical data

Predicts, for an adult with hepatocellular carcinoma (HCC) after a first TACE, a risk score and the probability of
being alive at 1, 2 and 3 years. The model is built from CT images, blood tests and survival recorded for the same
patients, and is compared with the existing scores (mHAP-II, ALBI-TAE, HAP, six-and-twelve).

*Title changed on 2026-12-04, from "…Prediction of Liver Disease (NAFLD)", when the project moved to paired data only.
Folder and GitHub repository names are unchanged.*

B.Tech AI & Data Science final-year project, Sri Krishna College of Technology. Phase 2 runs from Dec 2026 to Apr 2027.

> **Status (4 Dec 2026): paired data only.** The active pipeline uses only datasets where CT images, blood tests and
> survival come from the **same patients**: HCC after TACE (Track E): WAW-TACE (233 patients, development) and
> TCIA HCC-TACE-Seg (105 patients, external test). All unpaired NAFLD data was moved to
> [data/archive_unpaired/](data/archive_unpaired/README.md). Plan and results:
> [docs/Track_E_HCC_TACE_Prognosis_Plan.md](docs/Track_E_HCC_TACE_Prognosis_Plan.md).
>
> | Track E (WAW-TACE, internal 10 × 5-fold CV) | Harrell C [95 % CI] |
> |---|---|
> | **compact clinical Cox** (ALBI, log AFP, largest diameter, multifocal) | **0.671 [0.625, 0.714]** |
> | compact + CT shape/volume | 0.661 (CT adds nothing: ΔC [−0.024, +0.007]) |
> | mHAP-II (best existing score) | 0.637 [0.579, 0.673] |
>
> The NAFLD sections below describe the archived Phase 2 work (kept for the record).

## Why Phase 2 differs from Phase 1

Phase 1 (CMCHT-XAI / HepatoFusion) was trained on the Mendeley "NAFLD" set (87 patients). A provenance audit found
that **all 87 images are byte-identical copies of AUL**, a public dataset of focal liver masses. They are therefore
not NAFLD images, and they are not linked to the clinical rows. Phase 2 rebuilds the project on NAFLD datasets
verified from their original sources. The Phase 1 material is kept in [docs/phase1/](docs/phase1/) and is used by the
legacy dashboard demo.

## Baseline results (`results/external/baselines.md`)

| Task | Test set | Result | Comparator |
|---|---|---|---|
| NAFLD detection | NHANES 2021–23, n = 5,089 (temporal external) | AUROC 0.850 [0.837, 0.861] | FLI 0.849 |
| **Advanced fibrosis F≥3 within NAFLD** | NHANES 2021–23, n = 1,315 | **AUROC 0.776 [0.743, 0.809]** | **FIB-4 0.591** |
| NAFLD detection, another country | Wuhan (China), n = 1,072 | AUROC 0.764 [0.735, 0.792] | HSI 0.768 |
| Ultrasound → biopsy steatosis | Byra, 55 patients (patient-grouped CV) | AUROC 0.934 | – |
| NAFLD → incident type 2 diabetes | Olmsted cohort, 20 years | HR 2.05 [1.76, 2.40] | – |

No public dataset has ultrasound images *and* blood tests from the same NAFLD patients. Each modality is therefore
validated on its own real cohort, and image + marker fusion is shown as a demonstration only.

## Data

All raw data lives in `data/raw/<dataset>/` and is checksum-verified. See [data/README.md](data/README.md) and
`src/external_data/registry.py` (URLs, SHA-256, licences, decisions).

| Dataset | Role |
|---|---|
| NHANES 2017–18 / 2021–23 | development / temporal external test (FibroScan CAP + LSM labels) |
| Wuhan NAFLD (Dryad, CC0) | second external test |
| Byra (Zenodo, CC BY 4.0) | ultrasound image branch (biopsy labels) |
| NHANES III + 2019 mortality, Olmsted NAFLD cohort | long-term risk (Cox models) |

## Reproduce

```bash
conda activate cmcht                                   # Python 3.12
pip install -r requirements.txt
python scripts/prepare_external_datasets.py            # download, verify SHA-256, build analysis tables
python scripts/prepare_external_datasets.py --audit    # optional: reproduce the Mendeley = AUL finding
python scripts/run_external_baselines.py               # -> results/external/baselines.{md,json}
python -m pytest tests -q                              # 34 tests
python scripts/make_phase2_figures.py docs/figures/phase2   # figures for the Phase 2 document
```

The Wuhan file is a manual download (Dryad needs a browser). The registry gives the exact file names and hashes.

## Dashboard (Phase 1 demo, labelled as such)

```bash
uvicorn api.server:app --port 8000        # FastAPI, loads checkpoints/cmcht_xai_best.pth
cd frontend && cp .env.local.example .env.local && npm install && npm run dev
```

The pages are `/` and `/dashboard` (clinical dashboard) and `/liver3d` (3-D liver). A banner explains that the bundled
images are AUL focal-lesion images, not NAFLD evidence. API v3 (NAFLD + fibrosis + abstention) is planned for weeks 10–12.

## Repository layout

```
api/                 FastAPI backend (legacy CMCHT-XAI model)
checkpoints/         cmcht_xai_best.pth, baseline, simclr_encoder.pth (needed by the API)
config/              config.yaml (Phase 1 model configuration)
data/                raw/ (verified datasets), processed/ (analysis tables) – see data/README.md
docs/                Phase 2 document, plan v3, dataset research; phase1/ = Phase 1 reports; archive/ = superseded plans
frontend/            Next.js dashboard
notebooks/           HepatoFusion notebook (Phase 1 / Gen-2)
results/             results/external/ = Phase 2 baselines and dataset validation
scripts/             data preparation, baselines, document and figure builders
src/                 external_data/ (Phase 2 data layer), models/, explainability/, experiments/, …
tests/               pytest suite
```

Archived Phase 1 checkpoints (SimCLR epochs, CV folds; 5.2 GB) are stored outside the repository in
`/mnt/e/archive/cmcht_phase1/`.

## Licence

MIT – see [LICENSE](LICENSE). The datasets keep their own licences (listed in the registry).
