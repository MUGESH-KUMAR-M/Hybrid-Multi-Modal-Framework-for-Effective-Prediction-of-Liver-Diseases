# A Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease
### Survival prognosis of hepatocellular carcinoma after TACE from paired CT and clinical data

Multimodal AI only: every model combines **CT images** and **clinical / blood-test data recorded for the same
patients**. For an adult with hepatocellular carcinoma (HCC) after a first TACE, the output is a risk score and the
probability of being alive at 1, 2 and 3 years, compared with the existing scores (mHAP-II, ALBI-TAE, HAP, six-and-twelve).

B.Tech AI & Data Science final-year project, Sri Krishna College of Technology. Phase 2 runs from Dec 2026 to Apr 2027.

*Scope since 2026-12-04: multimodal only. The single-modal NAFLD work (NHANES, NHANES III, Olmsted, Wuhan, Byra) was
removed; it stays recoverable from git history (commit 0ec54fd6) and the dataset sources.*

## Data: paired, same patient ([data/README.md](data/README.md))

| Dataset | Role | Per patient | Pairing check |
|---|---|---|---|
| WAW-TACE (Zenodo 12741586, Poland, CC BY 4.0), 233 patients | development | multiphase CT (4 zips, 47 GB) + tumour/organ masks + radiomics + albumin, bilirubin, AFP, INR, creatinine, ALT, Child-Pugh, BCLC + overall survival | ✅ tumour size on CT masks vs clinical sheet ρ = 0.74 (shuffled IDs ≤ 0.19); tumour count matches in 89 % |
| HCC-TACE-Seg (TCIA, MD Anderson USA, CC BY 4.0), 105 patients | external test (opened once, after the model is frozen) | pre/post-TACE CT + DICOM-SEG + clinical table (AFP, Child-Pugh, BCLC, CLIP, Okuda; **no albumin/bilirubin**) + OS, TTP | images 677/677 series verified; clinical pairing check pending |

## Results so far (WAW-TACE, internal 10 × 5-fold CV, out-of-fold)

| Model | Inputs | Harrell C [95 % CI] |
|---|---|---|
| **compact clinical Cox** | ALBI, log AFP, largest diameter, multifocal (radiologist's CT reading + labs) | **0.671 [0.625, 0.714]** |
| late fusion (clinical risk + CT risk, stacked) | + CT shape/volume + texture radiomics | 0.665 [0.624, 0.709] |
| early fusion | same, one Cox model | 0.650 [0.610, 0.697] |
| CT-only | CT shape/volume + texture radiomics | 0.550 [0.500, 0.600] |
| mHAP-II (best existing score) | score | 0.637 [0.581, 0.672] |

Quantitative CT features have not yet added to the radiologist-read CT + labs model (E1 and E3 not supported
internally). Next: frozen CT-encoder features, the Child-Pugh variant model needed for transport (no albumin/bilirubin
in HCC-TACE-Seg), then the single external run. Plan and pre-registered hypotheses:
[docs/Track_E_HCC_TACE_Prognosis_Plan.md](docs/Track_E_HCC_TACE_Prognosis_Plan.md).

## Reproduce

```bash
conda activate cmcht                                          # Python 3.12
pip install -r requirements.txt
python scripts/download_hcc_tace.py --root /mnt/e/datasets    # resumable; MD5 / zip + DICOM-count checks
python scripts/run_hcc_baselines.py                           # existing scores
python scripts/run_hcc_clinical_model.py                      # clinical Cox (+ frozen bundles)
python scripts/run_hcc_ct_addon.py                            # CT shape/volume add-on (E1)
python scripts/run_hcc_fusion.py                              # early vs late fusion (E1 + E3)
python scripts/predict_hcc_survival.py --help                 # risk score + S(1/2/3 y) for one patient
python -m pytest tests -q
```

## Phase 1 (legacy multimodal, invalid pairing)

Phase 1 (CMCHT-XAI / HepatoFusion) fused ultrasound images with clinical rows of the Mendeley "NAFLD" set (87
patients). A provenance audit showed that **all 87 images are byte-identical copies of AUL**, a public focal-liver-mass
dataset, so image and clinical row are not from the same person (`results/provenance/`). Its code, checkpoints and
dashboard are kept as a multimodal architecture reference and demo only; they are not evidence. Reports: [docs/phase1/](docs/phase1/).

## Dashboard (Phase 1 demo, labelled as such)

```bash
uvicorn api.server:app --port 8000        # FastAPI, loads checkpoints/cmcht_xai_best.pth
cd frontend && cp .env.local.example .env.local && npm install && npm run dev
```

The pages are `/` and `/dashboard` (clinical dashboard) and `/liver3d` (3-D liver). A banner explains that the bundled
images are AUL focal-lesion images, not evidence. A Track E prediction endpoint is planned.

## Repository layout

```
api/                 FastAPI backend (Phase 1 demo model)
checkpoints/         Phase 1 checkpoints (needed by the demo API)
config/              config.yaml (Phase 1 model configuration)
data/                raw/waw_tace, raw/hcc_tace_seg (symlinks to /mnt/e/datasets); Phase 1 Mendeley set – see data/README.md
docs/                Track_E plan; phase1/ = Phase 1 reports; figures/phase1/
frontend/            Next.js dashboard (Phase 1 demo)
notebooks/           HepatoFusion notebook (Phase 1)
results/             hcc_tace/ = Track E results; provenance/ = Mendeley = AUL audit; others = Phase 1
scripts/             Track E: download, baselines, clinical model, CT add-on, fusion, prediction
src/                 hcc/ (Track E), models/, explainability/, experiments/ … (Phase 1 multimodal code)
tests/               pytest suite
```

Archived Phase 1 checkpoints (SimCLR epochs, CV folds; 5.2 GB) are stored outside the repository in
`/mnt/e/archive/cmcht_phase1/`.

## Licence

MIT – see [LICENSE](LICENSE). The datasets keep their own licences (listed in `src/hcc/registry.py`).
