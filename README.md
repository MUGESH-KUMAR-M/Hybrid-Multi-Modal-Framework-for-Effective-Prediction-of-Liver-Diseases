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
| HCC-TACE-Seg (TCIA, MD Anderson USA, CC BY 4.0), 105 patients | external test (opened once, after the model is frozen) | pre/post-TACE CT + DICOM-SEG + clinical table (AFP, Child-Pugh, BCLC, CLIP, Okuda; **no albumin/bilirubin**) + OS, TTP | ✅ images 677/677 series (51,968 DICOM); clinical table via NCI IDC; SEG tumour diameter vs sheet size ρ = 0.65 (n = 53) |

## Results

### External test – HCC-TACE-Seg (USA), single run, models frozen on WAW-TACE (2026-12-05)

n = 105, 93 deaths. Neither model was tuned on these patients; both bundle hashes were committed before the outcomes
were opened ([results](results/hcc_tace/external_test.md)).

| Model / score | Inputs | Harrell C [95 % CI] |
|---|---|---|
| **late fusion (multimodal)** | transport clinical risk + frozen Merlin CT-encoder risk, stacked | **0.618 [0.552, 0.676]** |
| transport Cox | Child-Pugh B/C, log AFP, CT-mask tumour diameter, multifocal | 0.608 [0.537, 0.669] |
| Merlin CT branch alone | 5 PCs of the 2,048-d Merlin embedding | 0.586 [0.522, 0.649] |
| CLIP score (best existing) | score | 0.609 [0.545, 0.666] |
| BCLC / Okuda / Child-Pugh | score | 0.549 / 0.546 / 0.531 |

- Fusion vs transport ΔC [−0.009, +0.030]; vs CLIP [−0.034, +0.055]: **no significant gain (E1, E2 not supported)**.
- Both models transport worse calibrated: Cox slope 0.44 (transport) / 0.51 (fusion); predicted 1-year survival
  0.64–0.65 vs observed 0.78 (more advanced, different-era cohort: BCLC C 63 %, median tumour 71 vs 51 mm).

### Phase-2 notebook – optimised WAW-TACE framework (internal only)

[`notebooks/WAW_TACE_Multimodal_Framework.ipynb`](notebooks/WAW_TACE_Multimodal_Framework.ipynb) (from the `Phase-2`
branch, R. T. J.), run locally on the verified data → executed copy
[`notebooks/WAW_TACE_Multimodal_Framework_executed.ipynb`](notebooks/WAW_TACE_Multimodal_Framework_executed.ipynb).
Device policy: PyTorch parts use the GPU when CUDA is available, scikit-survival models run on all CPU cores.
Nested 5 × 5 CV, 233 patients:

| Model | Harrell C [95 % CI] | IBS | slope |
|---|---|---|---|
| E_clin_Base26 (anchor clinical ensemble) | 0.676 [0.631, 0.718] | 0.193 | 1.25 |
| Opt_Clin_Calib (engineered clinical, stacked, recalibrated) | 0.690 [0.645, 0.730] | 0.187 | 0.99 |
| **Opt_MM_Calib_Stack** (+ CT-FM 3D embeddings + CT numbers) | **0.700 [0.657, 0.738]** | 0.182 | 1.01 |
| CT-FM embeddings alone (phase-centred) | 0.604 [0.559, 0.647] | 0.216 | 0.93 |

PRIMARY 1 (clinical optimisation) ΔC +0.014 [+0.001, +0.028]: improved. PRIMARY 2 (imaging on top of the optimised
clinical model) ΔC +0.010 [−0.003, +0.024]: not significant – the same size of imaging gain as Track E (+0.008 to
+0.010). This framework uses 31 clinical inputs (albumin, bilirubin, MELD, scores) that HCC-TACE-Seg lacks, and the
CT-FM extraction code is not in the branch, so it cannot be validated externally as it stands.

### Development – WAW-TACE (Poland), internal 10 × 5-fold CV, out-of-fold

| Model | Inputs | Harrell C [95 % CI] |
|---|---|---|
| compact clinical Cox (not transportable) | ALBI, log AFP, radiologist diameter, multifocal | 0.671 [0.625, 0.714] |
| late fusion transport + Merlin (frozen) | as above | 0.656 [0.617, 0.708] |
| transport Cox (frozen) | Child-Pugh B/C, log AFP, CT-mask diameter, multifocal | 0.648 [0.604, 0.694] |
| late fusion compact + radiomics | + CT shape/volume + texture radiomics | 0.665 [0.624, 0.709] |
| Merlin-only / radiomics-only | CT only | 0.573 / 0.550 |
| mHAP-II (best existing score) | score | 0.637 [0.581, 0.672] |

Reading: CT is used three ways (radiologist reading, mask-based tumour size that makes the model transportable, and a
frozen CT foundation-model embedding). The image embedding adds a small, consistent but not significant gain
(+0.008 internal in 10/10 repeats, +0.010 external). Plan, hypotheses and full results:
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
python scripts/build_hcc_ct_measurements.py                   # CT-mask tumour size, both cohorts
python scripts/run_hcc_transport_model.py                     # transport Cox (frozen)
~/miniconda3/envs/merlin/bin/python scripts/extract_merlin_embeddings.py   # pip install merlin-vlm SimpleITK pydicom
python scripts/run_hcc_merlin_fusion.py                       # transport + Merlin late fusion (frozen)
python scripts/run_hcc_external_test.py                       # the single external test (hash-guarded)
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
