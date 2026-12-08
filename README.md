<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=200&color=0:6366F1,100:22D3EE&text=CMCHT-XAI&fontColor=ffffff&fontSize=52&fontAlignY=38&desc=Explainable%20multi-modal%20liver-disease%20prediction&descSize=18&descAlignY=60" width="100%" alt="CMCHT-XAI">

**Imaging and clinical data in one model, with detection, staging and severity in one pass, and an explanation for every prediction.**

<img src="https://img.shields.io/badge/Python-3.10%2B-6366F1?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
<img src="https://img.shields.io/badge/PyTorch-2.4-6366F1?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.4">
<img src="https://img.shields.io/badge/FastAPI-API-22D3EE?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
<img src="https://img.shields.io/badge/Next.js-Dashboard-22D3EE?style=for-the-badge&logo=nextdotjs&logoColor=white" alt="Next.js">
<img src="https://img.shields.io/badge/License-MIT-161B22?style=for-the-badge" alt="MIT License">

</div>

## Survival prediction after TACE (manuscript code)

Code and inputs for *A Hybrid Multimodal Framework for Survival Prediction in Hepatocellular Carcinoma after
Transarterial Chemoembolization* (public WAW-TACE dataset, 233 patients): see
[`hcc_tace_survival/`](hcc_tace_survival/README.md).

## Problem and solution

Liver-disease models usually see **either** clinical blood markers **or** imaging, never both, and rarely explain themselves.
CMCHT-XAI is a Cross-Modal Contrastive Hybrid Transformer. It fuses ultrasound/MRI with tabular biomarkers, predicts detection, fibrosis stage and MELD severity in one cascade, and explains each output with SHAP, Grad-CAM++, counterfactuals and uncertainty.

## Key features

- **CSG-Fusion:** cross-modal attention gated by counterfactual biomarker sensitivity and epistemic uncertainty.
- **CUSP-Cascade:** detection, then staging, then severity heads that pass uncertainty downstream, so later stages hedge when detection is unsure.
- **CGCT:** confidence-gated training that stops early cascade errors from compounding.
- **Explainability:** SHAP for tabular inputs, Grad-CAM++ for images, DiCE counterfactuals ("if bilirubin were X...") and MC-Dropout uncertainty.
- **Honest evaluation:** 5-fold CV, bootstrapped confidence intervals and ablations. TODO: headline AUC once one canonical result is chosen.

## Architecture

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#161B22','primaryTextColor':'#E6EDF3','primaryBorderColor':'#6366F1','lineColor':'#22D3EE','secondaryColor':'#0D1117','tertiaryColor':'#0D1117','fontFamily':'Segoe UI, Helvetica, Arial'}}}%%
flowchart LR
    I[Ultrasound / MRI] --> E1[Swin-CNN hybrid encoder<br/>SimCLR pre-trained]
    T[Clinical biomarkers] --> E2[FT-Transformer<br/>tabular encoder]
    E1 --> F[CSG-Fusion<br/>gated cross-attention]
    E2 --> F
    F --> D[Detection]
    D --> S[Staging I-IV]
    S --> V[Severity / MELD]
    D & S & V --> X[XAI layer<br/>SHAP, Grad-CAM++, DiCE, MC-Dropout]
    X --> A[FastAPI + Next.js<br/>clinical dashboard]
```

## Tech stack

| | Technology | Role |
|:---:|---|---|
| <img src="https://skillicons.dev/icons?i=pytorch" width="32" alt="PyTorch"> | PyTorch, timm, SimCLR | Encoders, fusion, self-supervised pre-training |
| <img src="https://skillicons.dev/icons?i=python" width="32" alt="Python"> | SHAP, Captum, DiCE | Tabular attribution, Grad-CAM++, counterfactuals |
| <img src="https://skillicons.dev/icons?i=sklearn" width="32" alt="scikit-learn"> | scikit-learn, pandas | Preprocessing, CV and metrics |
| <img src="https://skillicons.dev/icons?i=fastapi" width="32" alt="FastAPI"> | FastAPI | Inference API |
| <img src="https://skillicons.dev/icons?i=nextjs" width="32" alt="Next.js"> | Next.js, React Three Fiber | 3D clinical dashboard |

**Data:** ILPD (583 patients), Cirrhosis cohort (418), NAFLD ultrasound (55 paired patients / 87 images), and CirrMRI600+ (used for pre-training only).

## Quick start

```bash
git clone https://github.com/MUGESH-KUMAR-M/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases.git cmcht-xai
cd cmcht-xai
pip install -r requirements.txt

python tests/test_models.py                                   # architecture check, no data needed
python -m src.data.preprocessing                              # 1. preprocess
python src/pretrain/simclr.py --config config/config.yaml     # 2. SimCLR pre-training
python src/train.py --config config/config.yaml               # 3. hybrid training
python src/explainability/run_explain.py --config config/config.yaml
python src/evaluate.py --config config/config.yaml --ablation

uvicorn api.server:app --reload --port 8000                   # API: /api/health, /api/analyze/{id}, /api/upload_scan
cd frontend && npm install && npm run dev                     # dashboard on http://localhost:3000
```

## Screenshots

<p align="center"><img src="Docs/images/clinical_dashboard_ui.png" width="100%" alt="Clinical dashboard"></p>
<p align="center">
  <img src="Docs/images/gradcam_sample.png" width="49%" alt="Grad-CAM++ localisation">
  <img src="Docs/images/shap_summary.png" width="49%" alt="SHAP summary">
</p>

<!-- TODO: add a short dashboard GIF at Docs/images/dashboard.gif -->

## Roadmap

- [x] Three contributions: CSG-Fusion, CUSP-Cascade, CGCT
- [x] XAI layer and the FastAPI + Next.js dashboard
- [ ] TODO: report one canonical result set (AUC, staging F1, MAE with CIs)
- [ ] Cross-dataset validation (the NAFLD paired cohort is small: 55 patients)

The full research write-up, covering the layer-by-layer architecture, losses, training, ablations and limitations, is in [TECHNICAL_README.md](TECHNICAL_README.md).

## License

MIT, see [LICENSE](LICENSE). Research software, not a medical device.

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&section=footer&height=100&color=0:6366F1,100:22D3EE" width="100%" alt="">
</div>
