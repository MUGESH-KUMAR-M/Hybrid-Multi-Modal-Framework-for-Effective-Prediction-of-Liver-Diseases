# Survival prediction after TACE in hepatocellular carcinoma (WAW-TACE)

Code and inputs for the manuscript *A Hybrid Multimodal Framework for Survival Prediction in Hepatocellular Carcinoma
after Transarterial Chemoembolization*.

| File | What it is |
|---|---|
| `WAW_TACE_Multimodal_Framework.ipynb` | Full analysis: feature blocks, nested 5 × 5 cross-validation, baselines, multimodal framework, results, frozen model |
| `WAW_TACE_Multimodal_Framework_executed.ipynb` | The same notebook with all outputs (one complete run) |
| `inputs/clinical_features.csv` | 26 baseline (pre-TACE) clinical variables, 233 patients |
| `inputs/ctfm_3d_embeddings.parquet` | Frozen CT-FM 3D embeddings (512-d tumour-centred + 512-d tumour-masked) and CT phase |
| `inputs/feats_bundle.zip` | Per-patient CT feature bundle used during embedding extraction |

Data: the WAW-TACE dataset is public on Zenodo (https://doi.org/10.5281/zenodo.12741586, CC BY 4.0). The notebook reads
the clinical and radiomics tables from it (downloaded automatically if not present).

Run: open the notebook (local Python with scikit-survival, or Kaggle) and run all cells. PyTorch parts use a CUDA GPU when
available; scikit-survival models use all CPU cores. A full run takes about 6–9 minutes.
