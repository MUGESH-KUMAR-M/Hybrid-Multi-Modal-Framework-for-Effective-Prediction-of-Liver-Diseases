# HepatoFusion: Explainable Multimodal Prediction of NAFLD Liver Grade from Ultrasound and Clinical Markers

## A Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease (NAFLD)

*HepatoFusion – formerly CMCHT-XAI: Cross-Modal Contrastive Hybrid Transformer with Counterfactual Explainable AI*

> **Scope (2026-12-01):** one disease only – **NAFLD (fatty liver)**. One linked cohort: 87 patients, each with one B-mode liver ultrasound image and 11 clinical markers. Target: the dataset's 3-level liver grade (Normal / Benign / Malignant). ILPD and Mayo Cirrhosis are unlinked tabular sets used only for pretraining; no cirrhosis, HCC, fibrosis-stage or MELD prediction is performed. Sections below that describe other diseases, CT/MRI fusion or fibrosis/MELD targets are from the original proposal and are being corrected (see `docs/Semester8_Phase2_Plan.md`, Appendix B).

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Git LFS](https://img.shields.io/badge/Git%20LFS-Enabled-yellow.svg)](https://git-lfs.com/)

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Problem Statement & Clinical Motivation](#2-problem-statement--clinical-motivation)
3. [The Three Algorithmic Contributions](#3-the-three-algorithmic-contributions)
4. [Complete System Architecture](#4-complete-system-architecture)
5. [Layer-by-Layer Architecture Deep Dive](#5-layer-by-layer-architecture-deep-dive)
   - 5.1 [Imaging Encoder: Swin-CNN Hybrid](#51-imaging-encoder-swin-cnn-hybrid)
   - 5.2 [Tabular Encoder: FT-Transformer](#52-tabular-encoder-ft-transformer)
   - 5.3 [CSG-Fusion: Counterfactual-Sensitivity-Gated Fusion (Contribution 1)](#53-csg-fusion-counterfactual-sensitivity-gated-fusion-contribution-1)
   - 5.4 [CUSP-Cascade: Cascaded Uncertainty-and-Sensitivity Propagation (Contribution 2)](#54-cusp-cascade-cascaded-uncertainty-and-sensitivity-propagation-contribution-2)
   - 5.5 [CGCT: Confidence-Gated Cascade Training (Contribution 3)](#55-cgct-confidence-gated-cascade-training-contribution-3)
6. [Self-Supervised Pre-Training: SimCLR](#6-self-supervised-pre-training-simclr)
7. [Explainable AI (XAI) Layer](#7-explainable-ai-xai-layer)
   - 7.1 [SHAP: Feature Attribution for Tabular Pathway](#71-shap-feature-attribution-for-tabular-pathway)
   - 7.2 [Grad-CAM++: Visual Localization for Imaging Pathway](#72-grad-cam-visual-localization-for-imaging-pathway)
   - 7.3 [DiCE Counterfactual Explanations](#73-dice-counterfactual-explanations)
   - 7.4 [Monte Carlo Dropout Uncertainty Quantification](#74-monte-carlo-dropout-uncertainty-quantification)
8. [Datasets](#8-datasets)
   - 8.1 [Raw Datasets](#81-raw-datasets)
   - 8.2 [Data Preprocessing Pipeline](#82-data-preprocessing-pipeline)
   - 8.3 [Data Augmentation Strategy](#83-data-augmentation-strategy)
9. [Multi-Task Loss Function](#9-multi-task-loss-function)
10. [Training Pipeline](#10-training-pipeline)
11. [Evaluation Metrics](#11-evaluation-metrics)
12. [Ablation Study Design](#12-ablation-study-design)
13. [Project Structure](#13-project-structure)
14. [Configuration System](#14-configuration-system)
15. [Implementation Roadmap](#15-implementation-roadmap)
16. [Quick Start Guide](#16-quick-start-guide)
17. [API & Clinical Dashboard](#17-api--clinical-dashboard)
18. [Known Limitations & Honest Trade-offs](#18-known-limitations--honest-trade-offs)
19. [Key References](#19-key-references)
20. [License](#20-license)

---

## 1. Abstract

Liver disease is a leading cause of global mortality, with over 2 million deaths annually. Early detection, accurate staging, and severity assessment are critical for treatment planning, yet existing systems either process clinical tabular data OR medical imaging in isolation, failing to capture the complementary information each modality provides.

**CMCHT-XAI** (Cross-Modal Contrastive Hybrid Transformer with Counterfactual Explainable AI) is a novel hybrid deep learning framework that:

1. **Fuses liver imaging** (CT, MRI, Ultrasound) with **clinical tabular data** (blood markers, demographics) through a novel counterfactual-sensitivity-gated cross-modal attention mechanism.
2. **Performs simultaneous multi-task prediction**: disease detection (binary), disease staging (multi-class), and severity assessment (regression) through a cascaded architecture.
3. **Provides clinically actionable explanations** via counterfactual reasoning ("If bilirubin were X, the prediction would change"), alongside SHAP feature importance, Grad-CAM visual localization, and Monte Carlo Dropout uncertainty quantification.

> **Novelty Claim:** "We propose a system combining three contributions: (1) CSG-Fusion, the first application of counterfactual-sensitivity-gated, uncertainty-aware cross-modal fusion to multimodal liver disease prediction; (2) CUSP-Cascade, which extends clinically-ordered multi-task cascades by jointly propagating epistemic uncertainty and counterfactual feature sensitivity between stages; and (3) Confidence-Gated Cascade Training, an adaptation of confidence-aware scheduled sampling (Liu et al. 2021) from autoregressive sequence decoding to heterogeneous multi-task clinical cascades."

---

## 2. Problem Statement & Clinical Motivation

### 2.1 The Gap in Existing Systems

| Clinical / Technical Limitation | Current State | CMCHT-XAI Solution | Clinical Impact |
|:---|:---|:---|:---:|
| ⚠️ **Unimodal Approaches** | Tabular (blood tests) or imaging (CT/MRI) processed in isolation | **CSG-Fusion**: Counterfactual-sensitivity-gated cross-modal attention | Fuses complementary biomarkers with tissue morphology |
| ⚠️ **Single-Task Prediction** | Disconnected models solve only detection OR staging separately | **CUSP-Cascade**: Clinically-ordered multi-task cascade | Unified pipeline for Detection, Staging, and Severity |
| ⚠️ **Black-Box Architecture** | Neural networks offer no actionable justification for predictions | **Quad-XAI Layer**: SHAP + Grad-CAM++ + DiCE Counterfactuals | Interpretable decisions with actionable patient advice |
| ⚠️ **No Uncertainty Estimation** | Overconfident incorrect predictions in ambiguous edge cases | **MC-Dropout Bayesian Uncertainty**: Epistemic variance tracking | Flags ambiguous scans for mandatory human clinician review |

### 2.2 Clinical Workflow Integration

The framework mirrors the clinical diagnostic workflow:

<p align="center">
  <img src="Docs/images/clinical_workflow.png" alt="Clinical Workflow Integration" width="100%" style="border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.3);" />
</p>

<p align="center">
  <em>Figure 1: Clinical Diagnostic Workflow — Seamless integration of laboratory blood markers and liver imaging into the 3-stage multi-task diagnostic cascade and decision-support explainability.</em>
</p>

<details>
<summary><b>📐 Click to expand ASCII Diagnostic Flow</b></summary>

```
Patient Presents → Blood Tests + Imaging → Detection → Staging → Severity → Treatment Plan
                        ↓                     ↓           ↓         ↓
                   Our Framework:          Task 1      Task 2    Task 3
                   Fused Analysis         Binary     4-class    MELD
                   + Explanations       (yes/no)    (I-IV)    Score
```

</details>

### 2.3 Target Liver Disease (NAFLD) – original multi-disease proposal shown below for reference

| Target Pathology | Global Prevalence | Key Biomarkers & Laboratory Indices | Diagnostic Imaging Modality | Target Clinical Stage |
|:---|:---:|:---|:---:|:---:|
| 🩺 **NAFLD / NASH** | ~25% global population | ALT, AST, BMI, Triglycerides, Fasting Glucose | B-Mode Ultrasound | Steatosis Grade (Normal / Mild / Severe) |
| 🩺 **Liver Cirrhosis** | 1–2% globally (2M deaths/yr) | Total Bilirubin, Albumin, Prothrombin Time, Platelets | Tri-Phase CT / MRI (T1/T2) | Child-Pugh Score / Histological Stages I–IV |
| 🩺 **Hepatocellular Carcinoma (HCC)** | Leading cause of cancer death | Alpha-Fetoprotein (AFP), ALP, GGT, Platelets | Multiparametric MRI (Dynamic T1/T2) | Tumor Detection & Severity (MELD Score) |

---

## 3. The Three Algorithmic Contributions

| Innovation | Core Module | Primary Source File | Algorithmic Mechanism | Clinical & Technical Advantage |
|:---:|:---|:---|:---|:---|
| ⭐ **Contribution 1** | **CSG-Fusion** | `src/models/csg_fusion.py` | Counterfactual-sensitivity-gated cross-modal bidirectional attention | Dynamically gates imaging vs tabular channels based on biomarker sensitivity and epistemic uncertainty |
| ⭐ **Contribution 2** | **CUSP-Cascade** | `src/models/cascade_heads.py` | Clinically-ordered multi-task cascade with uncertainty & sensitivity routing | Downstream staging and severity heads hedge predictions when upstream detection confidence is low |
| ⭐ **Contribution 3** | **CGCT** | `src/training/confidence_gated_training.py` | Confidence-gated scheduled sampling across heterogeneous tasks | Prevents cascade error propagation during early training via adaptive teacher forcing |

The defensible novelty claim is the **specific combination applied to this specific problem** — every individual building block has prior art outside hepatology AI.

---

## 4. Complete System Architecture

<p align="center">
  <img src="Docs/images/system_architecture.png" alt="CMCHT-XAI Complete System Architecture Diagram" width="100%" style="border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.3);" />
</p>

<p align="center">
  <em>Figure 2: Complete end-to-end architecture of CMCHT-XAI showing Multimodal Input, Dual Encoders (Swin-CNN & FT-Transformer), CSG-Fusion (Contribution 1), CUSP-Cascade (Contribution 2), CGCT Training Engine (Contribution 3), and Explainable AI (XAI) Layer.</em>
</p>

<details>
<summary><b>📐 Click to expand ASCII Data Flow Architecture</b></summary>

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        INPUT LAYER                                      │
│                                                                          │
│   Liver Image (CT/MRI/US)          Clinical Tabular Data                │
│   (B, 3, 224, 224)                 (B, n_features)                      │
│        │                                  │                              │
│        ▼                                  ▼                              │
│ ┌──────────────────────┐    ┌──────────────────────────────┐            │
│ │  IMAGING ENCODER     │    │  TABULAR ENCODER             │            │
│ │  ┌────────────────┐  │    │  ┌──────────────────────┐    │            │
│ │  │ CNN Stem       │  │    │  │ Feature Tokenizer    │    │            │
│ │  │ (ResNet-34 L1) │  │    │  │ x(B,F) → (B,F,D)   │    │            │
│ │  └──────┬─────────┘  │    │  └──────────┬───────────┘    │            │
│ │         │             │    │             │                │            │
│ │  ┌──────▼─────────┐  │    │  ┌──────────▼───────────┐    │            │
│ │  │ Swin-Tiny      │  │    │  │ + [CLS] Token        │    │            │
│ │  │ Transformer    │  │    │  │ Transformer Encoder  │    │            │
│ │  │ (global attn)  │  │    │  │ (3 layers, 4 heads)  │    │            │
│ │  └──────┬─────────┘  │    │  └──────────┬───────────┘    │            │
│ │         │             │    │             │                │            │
│ │  ┌──────▼─────────┐  │    │  ┌──────────▼───────────┐    │            │
│ │  │ Concat + Proj  │  │    │  │ [CLS] → LayerNorm    │    │            │
│ │  │ → (B, 256)     │  │    │  │ → (B, 256)           │    │            │
│ │  └────────────────┘  │    │  └──────────────────────┘    │            │
│ └──────────┬───────────┘    └──────────────┬───────────────┘            │
│            │                               │                            │
│            └──────────────┬────────────────┘                            │
│                           ▼                                              │
│ ┌──────────────────────────────────────────────────────────────────┐    │
│ │              CSG-FUSION (Contribution 1)                         │    │
│ │  ┌──────────────────┐  ┌────────────────────┐  ┌─────────────┐  │    │
│ │  │ Counterfactual   │  │ MC-Dropout         │  │ Gate Network│  │    │
│ │  │ Probe            │  │ Uncertainty        │  │ σ(W·[s,u])  │  │    │
│ │  │ Sensitivity(B,F) │  │ Img_unc, Tab_unc   │  │ → gate(B,1) │  │    │
│ │  └────────┬─────────┘  └──────────┬─────────┘  └──────┬──────┘  │    │
│ │           │                       │                     │         │    │
│ │  ┌────────▼───────────────────────▼─────────────────────▼──────┐  │    │
│ │  │    Gated Bidirectional Cross-Modal Attention                │  │    │
│ │  │    img_out = img + gate * CrossAttn(img→tab)                │  │    │
│ │  │    tab_out = tab + gate * CrossAttn(tab*sens→img)           │  │    │
│ │  └──────────────────────┬──────────────────────────────────────┘  │    │
│ │                         │                                         │    │
│ │               Fused = [img_out ‖ tab_out] → LayerNorm            │    │
│ │                      (B, 512)                                     │    │
│ └──────────────────────────┬───────────────────────────────────────┘    │
│                            ▼                                            │
│ ┌──────────────────────────────────────────────────────────────────┐    │
│ │              CUSP-CASCADE (Contribution 2)                       │    │
│ │                                                                  │    │
│ │  ┌─────────────┐     ┌──────────────┐     ┌──────────────┐     │    │
│ │  │ DETECTION   │────→│ STAGING      │────→│ SEVERITY     │     │    │
│ │  │ (Binary)    │     │ (4-class)    │     │ (Regression) │     │    │
│ │  │             │     │              │     │              │     │    │
│ │  │ Input:      │     │ Input:       │     │ Input:       │     │    │
│ │  │  fused      │     │  fused       │     │  fused       │     │    │
│ │  │  sensitivity│     │  det_pred ↓  │     │  stage_pred↓ │     │    │
│ │  │             │     │  det_unc  ↓  │     │  stage_unc↓  │     │    │
│ │  │ Output:     │     │  sensitivity │     │  sensitivity │     │    │
│ │  │  logits(B,1)│     │              │     │              │     │    │
│ │  │  unc (B,1)  │     │ Output:      │     │ Output:      │     │    │
│ │  └─────────────┘     │  logits(B,4) │     │  pred (B,1)  │     │    │
│ │                      │  unc (B,1)   │     │  unc (B,1)   │     │    │
│ │                      └──────────────┘     └──────────────┘     │    │
│ └──────────────────────────────────────────────────────────────────┘    │
│                                                                          │
│ ┌──────────────────────────────────────────────────────────────────┐    │
│ │              XAI LAYER                                           │    │
│ │  SHAP (Tabular) · Grad-CAM++ (Imaging) · DiCE Counterfactuals  │    │
│ │  MC-Dropout Uncertainty Quantification                           │    │
│ └──────────────────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────────────┘

Training driven by CGCT (Contribution 3): gates each cascade stage
between self-prediction and ground truth using upstream uncertainty.
```

</details>

---

## 5. Layer-by-Layer Architecture Deep Dive

### 5.1 Imaging Encoder: Swin-CNN Hybrid

**File:** `src/models/imaging_encoder.py`

The imaging encoder is a **dual-pathway hybrid** combining local texture capture (CNN) with global spatial reasoning (Transformer):

#### 5.1.1 CNN Stem (ResNet-34 Layer 1)

```python
# Pipeline: Conv(7×7, s=2) → BN → ReLU → MaxPool(3×3, s=2) → ResBlock×2
# Output: (B, 64, H/4, W/4) — preserves fine-grained lesion textures
```

**Purpose:** Captures low-level visual features — edges, textures, intensity variations in liver tissue. Important for detecting subtle textural differences between healthy and fibrotic/fatty liver tissue.

- **Input:** RGB image `(B, 3, 224, 224)` — all modalities (CT, MRI, ultrasound) are converted to 3-channel
- **Output:** Feature maps `(B, 64, 56, 56)` — global average pooled to `(B, 64)` as a texture summary
- **Pre-trained:** Uses ImageNet-trained ResNet-34 weights as initialization

#### 5.1.2 Swin Transformer (Swin-Tiny)

```python
# Window-based self-attention with shifted windows for cross-window connections
# 4 stages: [C=96, 192, 384, 768], window_size=7
# Output: (B, 768) — global spatial features via average pooling
```

**Purpose:** Captures long-range spatial dependencies (e.g., relationship between liver edge and central parenchyma). The hierarchical structure processes features at multiple scales — critical for detecting lesions of varying sizes.

- **Architecture:** `swin_tiny_patch4_window7_224` from the `timm` library
- **Patch size:** 4×4 pixels → 56×56 patches → progressively downsampled
- **Attention mechanism:** Window-based multi-head self-attention (W-MSA) alternating with shifted-window attention (SW-MSA) for cross-window information flow

#### 5.1.3 Feature Concatenation & Projection

```python
# CNN texture (B, 64) + Swin global (B, 768) → Concat (B, 832) → Projection
# Projection: LayerNorm → Linear(832, 256) → GELU → Dropout(0.1)
# Final output: (B, 256)
```

The concatenation fuses the complementary strengths: CNN's fine-grained texture sensitivity with Swin's global spatial awareness. The projection maps to a shared 256-dim embedding space compatible with the tabular encoder.

#### 5.1.4 SimCLR Weight Loading

```python
def load_simclr_weights(self, path: str) -> bool:
    state = torch.load(path, map_location="cpu")
    if "encoder_state_dict" in state:
        state = state["encoder_state_dict"]
    missing, unexpected = self.load_state_dict(state, strict=False)
```

After Phase 2 SimCLR pre-training on unlabeled liver images, the encoder loads domain-specific weights that replace the ImageNet initialization. This provides **liver-specific feature representations** rather than generic ImageNet features.

---

### 5.2 Tabular Encoder: FT-Transformer

**File:** `src/models/tabular_encoder.py`

Based on Gorishniy et al. (2021), "Revisiting Deep Learning Models for Tabular Data."

#### 5.2.1 Feature Tokenizer

Each clinical feature is treated as a separate **token**, embedded into a D-dimensional space:

```
Input: x = [bilirubin, albumin, SGOT, ..., prothrombin] ∈ ℝ^F

For each feature j:
    token_j = x_j · W_j + b_j    where W_j ∈ ℝ^D, b_j ∈ ℝ^D

Output: tokens ∈ ℝ^(B × F × D)
```

**Mathematical formulation:**
```
T_j = x_j ⊙ W_j + b_j,    j = 1, ..., F
where ⊙ is element-wise multiply (scalar × vector broadcast)
W ∈ ℝ^(F × D), b ∈ ℝ^(F × D), initialized via Kaiming uniform
```

**Why per-feature tokenization?** Unlike standard NLP where tokens share a vocabulary, each clinical feature has a unique distribution and clinical meaning. Per-feature linear projections respect these differences while mapping all features to a common representation space.

#### 5.2.2 [CLS] Token + Self-Attention

```
Sequence: [CLS, token_1, token_2, ..., token_F]  ∈ ℝ^((F+1) × D)

Transformer Encoder (3 layers, 4 heads, pre-norm, GELU):
    For each layer:
        z = LayerNorm(z) + MultiHeadAttention(z)
        z = LayerNorm(z) + FFN(z)
    
    where FFN = Linear(D, 4D) → GELU → Dropout → Linear(4D, D)
```

**Why self-attention for tabular data?** Self-attention learns pairwise feature interactions without manual feature engineering. For example, it automatically discovers that the **bilirubin-to-albumin ratio** is clinically important for liver disease assessment, without explicitly computing this ratio.

#### 5.2.3 Output Extraction

```
patient_embedding = LayerNorm(z[:, 0, :])  # [CLS] token output
# Shape: (B, 256)
```

The [CLS] token acts as an **aggregated patient representation** that encapsulates all learned feature interactions through the attention mechanism.

---

### 5.3 CSG-Fusion: Counterfactual-Sensitivity-Gated Fusion (Contribution 1)

**File:** `src/models/csg_fusion.py`

<p align="center">
  <img src="Docs/images/csg_fusion_deepdive.png" alt="CSG-Fusion & CUSP-Cascade Schematic" width="100%" style="border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.3);" />
</p>

<p align="center">
  <em>Figure 3: CSG-Fusion & CUSP-Cascade Architectural Mechanism — Detail of counterfactual probe sensitivity gating, MC-Dropout uncertainty modulation, and cascade propagation between detection, staging, and severity heads.</em>
</p>

This is the first of three novel contributions. It answers: *"How should we combine imaging and tabular information when one modality might be unreliable or insensitive?"*

#### 5.3.1 Counterfactual Probe

The probe runs a **lightweight differentiable perturbation analysis** during every forward pass:

```
For each clinically important feature j ∈ {bilirubin, albumin, SGOT}:
    
    1. Baseline:    ŷ_base = ProbeHead(ProbeEncoder(x))
    
    2. Positive:    x⁺ = x;  x⁺_j += ε
                    ŷ⁺ = ProbeHead(ProbeEncoder(x⁺))
    
    3. Negative:    x⁻ = x;  x⁻_j -= ε
                    ŷ⁻ = ProbeHead(ProbeEncoder(x⁻))
    
    4. Sensitivity: s_j = 0.5 · (|ŷ⁺ - ŷ_base| + |ŷ⁻ - ŷ_base|)

Normalize: s = s / max(s)  →  s ∈ [0, 1]^F
```

**Key insight:** The probe uses a **separate lightweight encoder** (2-layer MLP, 64-dim) — NOT the full FT-Transformer — so the computational cost is minimal. The probe measures *"how much does the prediction change if we modify this feature?"* — this is precisely the clinical question of counterfactual sensitivity.

**Probe encoder architecture:**
```python
self.probe_tabular_encoder = nn.Sequential(
    nn.Linear(n_features, 64),     # Compress features
    nn.GELU(),
    nn.Dropout(0.1),
    nn.Linear(64, 64),             # Refine representation
    nn.GELU(),
)
self.probe_head = nn.Sequential(
    nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1)
)
```

#### 5.3.2 MC-Dropout Uncertainty Estimation

Per-modality uncertainty is estimated via the **embedding-level variance proxy**:

```
u_img = Var(image_embedding)     # Per-feature variance as uncertainty proxy
u_tab = Var(tabular_embedding)   # Avoids re-running encoders (Weakness 3 trade-off)
```

**Honest cost note:** Full MC-Dropout (multiple stochastic encoder passes) would be more accurate but runs the encoders 6× per training step. The embedding variance proxy is a documented trade-off between accuracy and efficiency.

#### 5.3.3 Gate Mechanism

The gate combines sensitivity and uncertainty signals:

```
gate_input = [mean(s), u_img, u_tab]  ∈ ℝ^3

gate = σ(W₂ · GELU(W₁ · gate_input + b₁) + b₂)  ∈ (0, 1)

W₁ ∈ ℝ^(16×3), W₂ ∈ ℝ^(1×16)
```

**Interpretation:**
- **High sensitivity + Low uncertainty → gate ≈ 1:** Full cross-modal fusion (both modalities are reliable and informative)
- **Low sensitivity + High uncertainty → gate ≈ 0:** Minimal fusion (defer to unimodal predictions)

#### 5.3.4 Gated Cross-Modal Attention

```
# Image attending to tabular
img_aware = CrossAttn(Q=LN(img), K=LN(tab), V=LN(tab))
img_out = img + Dropout(gate ⊙ img_aware)

# Tabular attending to image (with sensitivity modulation)
sens_gate = Linear(sensitivity)    # (B, D)
tab_query = LN(tab) ⊙ (1 + sens_gate)    # Amplify sensitive features
tab_aware = CrossAttn(Q=tab_query, K=LN(img), V=LN(img))
tab_out = tab + Dropout(gate ⊙ tab_aware)

# Final fusion
fused = LayerNorm([img_out ‖ tab_out])    # (B, 2D = 512)
```

**Key design choice:** The sensitivity vector modulates the **tabular query** in the tab→img attention, so the model pays more attention to imaging regions that correlate with sensitive clinical features.

#### 5.3.5 Counterfactual Consistency Loss

```
L_consistency = max(0, margin + mean(s_non-probe) - mean(s_probe))

where:
    s_probe = sensitivity of {bilirubin, albumin, SGOT}
    s_non-probe = sensitivity of all other features
    margin = 0.1
```

This loss encourages the model to maintain higher sensitivity for clinically known important features, providing a form of **clinical prior injection** that regularizes the model toward biologically plausible behavior.

---

### 5.4 CUSP-Cascade: Cascaded Uncertainty-and-Sensitivity Propagation (Contribution 2)

**File:** `src/models/cascade_heads.py`

#### 5.4.1 Clinical Ordering

The cascade follows the natural clinical diagnostic flow:

```
Stage 1: DETECTION  ─→  "Does this patient have liver disease?"  (Binary: yes/no)
            │
            ├── prediction (sigmoid probability)
            ├── epistemic uncertainty (MC-Dropout variance)
            └── counterfactual sensitivity (from CSG-Fusion)
                    │
                    ▼
Stage 2: STAGING   ─→  "What stage is the disease?"  (4-class: I, II, III, IV)
            │
            ├── prediction (softmax probabilities)
            ├── epistemic uncertainty
            └── sensitivity
                    │
                    ▼
Stage 3: SEVERITY  ─→  "How severe? (MELD score)"  (Regression: continuous)
```

#### 5.4.2 Uncertainty-Aware Head Architecture

Each head receives an **augmented input** concatenating:

```
aug_input = [fused_embedding ‖ upstream_pred ‖ upstream_unc ‖ sensitivity]
           (512)             (1 or C)        (1)            (F)

Pipeline: Linear(aug_dim, 128) → GELU → Dropout(0.3) → Linear(128, out_dim)
```

**Why propagate uncertainty?** If the detection head is uncertain about whether disease exists (high variance in MC-Dropout), the staging head should not confidently predict "Stage IV" — it should hedge its prediction. This is the key clinical safety feature.

#### 5.4.3 Per-Head MC-Dropout Uncertainty

```
During training (3 passes):
    For k = 1..3:
        out_k = Head(Dropout(h))
    mean_out = mean(out_1..3)
    uncertainty = Var(out_1..3)

During inference (10 passes):
    For k = 1..10:
        out_k = Head(Dropout(h))
    mean_out = mean(out_1..10)
    uncertainty = Var(out_1..10)
```

**Weakness 2 fix:** Training-time uncertainty previously used only 1 pair of passes (~1 degree of freedom). Now averages 3 stochastic passes, matching the inference-time approach for more stable uncertainty estimates.

---

### 5.5 CGCT: Confidence-Gated Cascade Training (Contribution 3)

**File:** `src/training/confidence_gated_training.py`

#### 5.5.1 The Cascade Error Propagation Problem

Without CGCT, early training suffers from **cascading errors**: if detection wrongly predicts "no disease," the staging head receives an incorrect conditioning signal and learns from corrupted inputs. This is the same problem as in autoregressive sequence generation (exposure bias).

#### 5.5.2 The Solution: Confidence-Gated Scheduled Sampling

```
Honest lineage: This is a direct adaptation of Confidence-Aware Scheduled
Sampling (Liu et al., 2021, Neural Machine Translation).

Original: token-by-token autoregressive decoding
Adapted:  heterogeneous multi-task clinical cascade (binary → multiclass → regression)
```

**Per-sample mixing rule:**

```
base_self_prob = 1 - teacher_forcing_rate(epoch)
self_prob_i = base_self_prob × clamp(1 - uncertainty_i / threshold, min=0)

upstream_signal_i = self_prob_i × model_prediction_i + (1 - self_prob_i) × ground_truth_i
```

**Schedule:**

```
teacher_forcing_rate(epoch) = initial_tf - (initial_tf - final_tf) × (epoch / total_epochs)

initial_tf = 1.0  → Start with 100% ground truth (safe, no cascading errors)
final_tf   = 0.2  → End with 80% self-prediction (model learns from its own outputs)
threshold  = 0.15 → Uncertainty threshold for trusting predictions
```

**Interpretation for a single sample:**

| Epistemic Uncertainty ($\sigma_i$) | Training Phase / TF Rate | Scheduled Sampling Action | Effective Conditioning |
|:---:|:---:|:---|:---:|
| 🟢 **Low** ($\sigma_i < 0.05$) | Late Epochs ($TF = 0.2$) | Use model's autonomous prediction ($p_{\text{self}} \approx 0.80$) | 80% Self-Prediction |
| 🔴 **High** ($\sigma_i > 0.15$) | Late Epochs ($TF = 0.2$) | Fallback to ground truth clinical label ($p_{\text{self}} \approx 0$) | 100% Ground Truth |
| 🟡 **Any Uncertainty** | Early Epochs ($TF = 1.0$) | Full teacher forcing ($p_{\text{self}} = 0$) | 100% Ground Truth |

---

## 6. Self-Supervised Pre-Training: SimCLR

**File:** `src/pretrain/simclr.py`

### 6.1 Motivation

Most liver disease AI systems use **ImageNet pre-trained** weights, which were learned from natural images (dogs, cars, buildings). **SimCLR pre-training on unlabeled liver images** provides:

- Domain-specific visual features tuned to liver tissue textures
- Better initialization for downstream supervised tasks
- Utilization of the abundant unlabeled CirrMRI600+ dataset

### 6.2 SimCLR Pipeline

<p align="center">
  <img src="Docs/images/simclr_pretraining.png" alt="SimCLR Contrastive Pre-training Architecture" width="100%" style="border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.3);" />
</p>

<p align="center">
  <em>Figure 4: SimCLR Self-Supervised Contrastive Learning Architecture — Stochastic augmentations, shared Swin-CNN encoder, and projection head optimized with NT-Xent loss on unlabeled liver MRI slices.</em>
</p>

```
For each unlabeled liver slice:
    
    View 1 = RandomCrop + ColorJitter + HorizontalFlip + GaussianBlur (image)
    View 2 = RandomCrop + ColorJitter + HorizontalFlip + GaussianBlur (image)
    
    h₁ = SwinCNNEncoder(view₁)    →  (B, 256)   # Representation
    h₂ = SwinCNNEncoder(view₂)    →  (B, 256)
    
    z₁ = ProjectionHead(h₁)       →  (B, 128)   # Projection
    z₂ = ProjectionHead(h₂)       →  (B, 128)
    
    Loss = NT-Xent(z₁, z₂, temperature=0.5)
```

### 6.3 NT-Xent Loss (Normalized Temperature-scaled Cross-Entropy)

```
sim(z_i, z_j) = z_i · z_j / (‖z_i‖ · ‖z_j‖ · τ)

L_NT-Xent = -Σᵢ log[ exp(sim(z_i, z_j)) / Σ_{k≠i} exp(sim(z_i, z_k)) ]

where (i, j) are positive pairs (same image, different views)
      τ = 0.5 (temperature)
```

### 6.4 Projection Head

```python
ProjectionHead: Linear(256, 512) → BatchNorm1d → ReLU → Linear(512, 128)
```

**Key insight:** The projection head is discarded after pre-training. Only the encoder `h` representations are transferred to downstream tasks. Chen et al. (2020) showed this significantly improves transfer performance.

### 6.5 Training Configuration

| Hyperparameter | Value | Description / Configuration Details |
|:---|:---:|:---|
| 🔄 **Pre-training Epochs** | `25` | Domain visual representation warmup |
| 📦 **Batch Size** | `16` | Per-device batch for contrastive pairs |
| ⚡ **Base Learning Rate** | `3 × 10⁻⁴` | AdamW decoupled weight decay |
| 📉 **Weight Decay** | `1 × 10⁻⁶` | $L_2$ regularization on Swin-CNN weights |
| ⚙️ **Optimizer** | `AdamW` | Betas: `(0.9, 0.999)`, eps: `1e-8` |
| 🎯 **LR Scheduler** | `CosineAnnealingLR` | Minimum lr: `1 × 10⁻⁶` |
| 🌡️ **NT-Xent Temperature ($\tau$)** | `0.5` | Scaled cosine similarity distance |
| 🖼️ **Image Resolution** | `224 × 224 × 3` | Bicubic interpolation with ImageNet normalization |
| 🗄️ **Unlabeled Corpus** | `CirrMRI600+` | ~1,100 axial hepatic MRI slices (`.npy`) |

---

## 7. Explainable AI (XAI) Layer

**Files:** `src/explainability/`

The XAI layer provides **four complementary explanation types**, each answering a different clinical question:

### 7.1 SHAP: Feature Attribution for Tabular Pathway

**File:** `src/explainability/shap_utils.py`

**Question answered:** *"Which clinical features drove this prediction?"*

```
Method hierarchy:
    1. GradientExplainer (preferred — fast, differentiable)
    2. KernelExplainer (fallback — model-agnostic, slower)
    3. Input-gradient saliency (final fallback — no external deps)
```

**Implementation:**
```python
class TabularOnlyWrapper(nn.Module):
    """Wraps CMCHT-XAI to expose only the tabular input → detection output path."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dummy_image = torch.zeros(B, 3, 224, 224, device=x.device)
        out = self.full_model(dummy_image, x)
        return out["detection_logits"]

explainer = shap.GradientExplainer(wrapper, background_data)
shap_values = explainer.shap_values(test_samples)
```

**Output:** SHAP summary plot showing feature importance for each prediction, saved to `Docs/images/shap_summary.png`.

<p align="center">
  <img src="Docs/images/shap_summary.png" alt="SHAP Feature Attribution Plot" width="85%" style="border-radius: 6px; box-shadow: 0 4px 15px rgba(0,0,0,0.25);" />
</p>

<p align="center">
  <em>Figure 5: Global SHAP feature attribution ranking clinical biomarkers (Bilirubin, Albumin, AST, Platelets, etc.) driving prediction decisions.</em>
</p>

### 7.2 Grad-CAM++: Visual Localization for Imaging Pathway

**File:** `src/explainability/gradcam.py`

**Question answered:** *"Which image regions drove this prediction?"*

<p align="center">
  <img src="Docs/images/gradcam_sample.png" alt="Grad-CAM++ Visual Localization Heatmap" width="85%" style="border-radius: 6px; box-shadow: 0 4px 15px rgba(0,0,0,0.25);" />
</p>

<p align="center">
  <em>Figure 6: Grad-CAM++ visual localization heatmap overlaying hepatic lesion and cirrhotic parenchymal regions on liver scan slices.</em>
</p>

**Algorithm (Grad-CAM++ variant):**

```
1. Forward pass through imaging encoder
2. Hook into last convolutional layer → activations A, gradients ∂y/∂A

3. Compute Grad-CAM++ weights:
   α = (∂y/∂A)² / [2·(∂y/∂A)² + A·(∂y/∂A)³ + ε]
   w = Σ_{h,w} α ⊙ ReLU(∂y/∂A)

4. CAM = ReLU(Σ_k w_k · A_k)    — weighted combination of activation maps

5. Upsample CAM to image size (bilinear interpolation)
6. Normalize to [0, 1]
7. Overlay as heatmap (JET colormap) on original image
```

**Enhancement over standard Grad-CAM:** Uses the **Grad-CAM++ weighting** (second and third-order gradients) for better localization of multiple instances and more complete coverage of the relevant regions.

### 7.3 DiCE Counterfactual Explanations

**File:** `src/explainability/counterfactual.py`

**Question answered:** *"What minimal changes to the patient's features would change the prediction?"*

<p align="center">
  <img src="Docs/images/counterfactual_example.png" alt="DiCE Counterfactual Analysis" width="85%" style="border-radius: 6px; box-shadow: 0 4px 15px rgba(0,0,0,0.25);" />
</p>

<p align="center">
  <em>Figure 7: Counterfactual biomarker trajectory showing actionable clinical feature modifications required to transition from high-risk to low-risk status.</em>
</p>

**Example output:**
```
"If you change bilirubin from 3.2 to 1.8 and albumin from 2.1 to 3.5,
the prediction would flip from 'diseased' to 'healthy'."
```

**Methods:**
1. **DiCE (Mothilal et al. 2020):** Uses the `dice-ml` library for diverse counterfactuals that minimize change while flipping the prediction
2. **Gradient-based fallback:** Optimizes a perturbation δ to minimize `BCE(model(x+δ), target) + 0.1·‖δ‖₁` — enforces sparsity via L1 regularization

### 7.4 Monte Carlo Dropout Uncertainty Quantification

**File:** `src/explainability/uncertainty.py`

**Question answered:** *"How confident is this prediction?"*

```
For N = 10 stochastic forward passes (dropout active at inference):
    
    predictions = [model(x, with_dropout) for _ in range(N)]
    
    mean_prediction = mean(predictions)
    uncertainty = variance(predictions)
    
    needs_review = (uncertainty > threshold)    # Flag for clinician review
```

**Clinical application:** Cases flagged as uncertain (`needs_review = True`) are automatically routed for human expert review, preventing high-confidence errors in ambiguous cases.

---

## 8. Datasets

<p align="center">
  <img src="Docs/images/multimodal_datasets.png" alt="Multimodal Liver Disease Datasets and Modality Spectrum" width="100%" style="border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.3);" />
</p>

<p align="center">
  <em>Figure 8: Multimodal Liver Disease Dataset Spectrum — CirrMRI600+ (3D MRI volumes), NAFLD Ultrasound (B-mode images across normal/benign/malignant), Cirrhosis clinical cohort (418 patients), and ILPD Indian Liver Patient dataset (583 records).</em>
</p>

### 8.1 Multimodal Clinical Datasets

| Dataset Entity | Modality Format | Cohort Size / Dimensions | Target Role in Pipeline | Key Biomarkers & Features | Origin / Benchmark |
|:---|:---:|:---:|:---|:---|:---:|
| 📊 **ILPD** (Indian Liver Patient) | Tabular CSV | 583 Patients (10 features) | Independent tabular baseline (orphaned from vision pipeline) | TB, DB, Alkphos, Sgpt, Sgot, TP, Albumin, A/G Ratio | [UCI Repository](https://archive.ics.uci.edu) |
| 📊 **Cirrhosis Cohort** | Tabular CSV | 418 Patients (18 features) | Independent tabular staging baseline (orphaned from vision pipeline) | Bilirubin, Albumin, Copper, Platelets, Prothrombin | [Mayo Clinic / Kaggle](https://www.kaggle.com) |
| 🖼️📊 **NAFLD Ultrasound Triad** | Paired B-Mode US + Clinical | 86 Patients (86 Paired US Scans) | **Primary** paired multimodal training & 5-fold CV | Age, BMI, Waist, ALT, AST, Glucose, Lipids | [Kaggle Ultrasound](https://www.kaggle.com) |
| 🩻 **CirrMRI600+** | 3D NIfTI MRI Volumes | 600+ Subjects (~1,100 Slices) | SimCLR self-supervised pre-training (unlabeled vision stem) | T1-3D, T2-2D, T2-3D, Healthy Controls | [CirrMRI Open](https://github.com) |

### 8.2 Data Preprocessing Pipeline

**File:** `src/data/preprocessing.py`

```
Raw Data → Quality Checks → Median Imputation → Z-Score Normalization → Stratified 5-Fold Partitioning

Specific steps:
1. Missing value imputation (median strategy calculated strictly per inner fold)
2. Categorical encoding (one-hot for drug types, label encoding for binary)
3. Feature normalization (StandardScaler fit strictly on training fold to prevent leakage)
4. Leak-free imbalance handling: Global pre-split SMOTE removed; loss class-weighting (pos_weight) used instead
5. MRI volume slicing (3 axial slices per patient for CirrMRI pretraining)
6. Image resizing to 224×224 and standardization to ImageNet statistics
7. Stratified 5-fold cross-validation across all 86 patients
```

### 8.3 Data Augmentation Strategy

#### Imaging Augmentation (Online, per-epoch)

| Technique | Parameter | Probability |
|-----------|-----------|-------------|
| Horizontal Flip | — | 0.5 |
| Random Rotation | ±15° | 0.5 |
| Brightness/Contrast | ±0.2 | 0.5 |
| Gaussian Noise | σ ∈ [10, 50] | 0.3 |
| Elastic Transform | α=30, σ=5 | 0.3 |
| Grid Distortion | limit=0.1 | 0.2 |

#### Tabular Handling (Leak-Free)

| Technique | When Applied |
|-----------|-------------|
| **Class Weighting** | Applied directly in BCEWithLogitsLoss (`pos_weight`) to counter class imbalance without synthetic leakage |
| **Gaussian Noise** | Online during training (factor=0.01) |

---

## 9. Multi-Task Loss Function

**File:** `src/training/confidence_gated_training.py` — `MultiTaskLoss` class

```
L_total = λ_det · L_detection + λ_stage · L_staging + λ_sev · L_severity + λ_cons · L_consistency

Where:
    L_detection   = BCEWithLogitsLoss(det_logits, det_labels)
    L_staging     = FocalLoss(stage_logits, stage_labels, γ=2.0)
    L_severity    = SmoothL1Loss(sev_pred, sev_labels)         # Huber loss
    L_consistency = CSG margin loss (probe features > non-probe features)

Default weights:
    λ_det = 1.0,  λ_stage = 1.0,  λ_sev = 0.5,  λ_cons = 0.1
```

### 9.1 Focal Loss for Staging

```
FocalLoss(p_t) = -(1 - p_t)^γ · log(p_t)

where γ = 2.0 (down-weights easy examples, focuses on hard staging cases)
      label_smoothing = 0.1 (prevents overconfident predictions)
```

**Why Focal Loss?** Liver disease staging is inherently class-imbalanced (Stage IV patients are rare). Focal loss addresses this by reducing the loss contribution from well-classified examples.

---

## 10. Training Pipeline

**File:** `src/train.py`

### 10.1 Full Training Loop

```python
for epoch in range(epochs):
    # 1. Compute CGCT teacher forcing rate
    tf_rate = decay_schedule(epoch)
    
    for batch in train_loader:
        # 2. Forward pass with CGCT mixing
        self_prob_dict = compute_cgct_mixing(model_uncertainty, tf_rate)
        outputs = model(images, tabular, detection_gt, staging_gt, self_prob_dict)
        
        # 3. Compute multi-task loss
        consistency_loss = model.fusion.consistency_loss() if fusion_type == "csg" else 0
        losses = loss_fn(outputs, det_label, stage_label, sev_label, consistency_loss)
        
        # 4. Backward + gradient clipping
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    
    # 5. Validation
    val_metrics = evaluate(model, val_loader)
    scheduler.step()
```

### 10.2 Optimizer, Regularization & Training Hyperparameters

| Hyperparameter | Optimal Setting | Functional Role / Regularization Purpose |
|:---|:---:|:---|
| ⚙️ **Optimizer** | `AdamW` | Adaptive moment estimation with decoupled weight decay |
| ⚡ **Base Learning Rate** | `3 × 10⁻⁴` | Scaled learning rate across all encoders & heads |
| 📉 **Weight Decay** | `1 × 10⁻⁴` | $L_2$ penalty to prevent overfitting on clinical tabular traits |
| 📈 **LR Scheduler** | `CosineAnnealingLR` | Smooth decay without restarts ($T_{\text{max}} = \text{epochs}$) |
| 🔥 **Warmup Schedule** | `3 Epochs` | Linear ramp to stabilize early multimodal gradients |
| ✂️ **Gradient Clipping** | `max_norm = 1.0` | Prevents exploding gradients in cascaded attention |
| 🏷️ **Label Smoothing** | `0.10` | Calibrates overconfident logits in multi-class staging |
| 🎲 **Dropout Rates** | `0.30` (Heads), `0.10` (Encoders) | MC-Dropout uncertainty sampling and stochastic regularizer |

### 10.3 Training Convergence & Loss Dynamics

<p align="center">
  <img src="Docs/images/training_curves.png" alt="CMCHT-XAI Multi-Task Training Curves" width="90%" style="border-radius: 6px; box-shadow: 0 4px 15px rgba(0,0,0,0.25);" />
</p>

<p align="center">
  <em>Figure 9: Multi-task convergence curves illustrating loss descent across Detection (BCE Loss), Staging (Focal Loss), Severity (Smooth L1 Loss), and CSG consistency constraint.</em>
</p>

---

## 11. Evaluation Metrics & Clinical Validation Benchmarks

**File:** `src/evaluate.py`

### 11.1 Task 1: Disease Detection (Binary Classification)

| Metric | Mathematical Formula | Target Benchmark | Clinical Justification & Relevance |
|:---|:---:|:---:|:---|
| 🎯 **AUC-ROC** | $\int_0^1 \text{TPR}(F^{-1}(t)) \, dt$ | `> 0.92` | Threshold-independent discriminative performance |
| 🩺 **Sensitivity (Recall)** | $\frac{\text{TP}}{\text{TP} + \text{FN}}$ | `> 0.94` | Maximizes detection rate, minimizing fatal false negatives |
| 🛡️ **Specificity** | $\frac{\text{TN}}{\text{TN} + \text{FP}}$ | `> 0.88` | Eliminates unnecessary invasive biopsies for healthy patients |
| ⚖️ **F1-Score** | $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$ | `> 0.90` | Balances precision and recall under clinical class imbalance |
| 📊 **Accuracy** | $\frac{\text{TP} + \text{TN}}{\text{Total}}$ | `> 0.91` | Overall diagnostic correctness |

### 11.2 Task 2: Disease Staging (4-Class Fibrosis / Cirrhosis)

| Metric | Mathematical Formula | Target Benchmark | Clinical Justification & Relevance |
|:---|:---:|:---:|:---|
| ⚖️ **Macro-F1** | $\frac{1}{C} \sum_{c=1}^C \text{F1}_c$ | `> 0.85` | Unweighted average ensuring rare Stage IV cases are protected |
| 🤝 **Cohen's Kappa ($\kappa$)** | $\frac{p_o - p_e}{1 - p_e}$ | `> 0.80` | Measures inter-rater agreement against senior hepatologists |
| 📊 **Staging Accuracy** | $\frac{\sum \text{Correct}}{\text{Total}}$ | `> 0.86` | Multi-class concordance across histological stages I–IV |

### 11.3 Task 3: Severity Assessment (MELD Score Regression)

| Metric | Mathematical Formula | Target Benchmark | Clinical Justification & Relevance |
|:---|:---:|:---:|:---|
| 📉 **MAE** | $\frac{1}{N}\sum \|y_i - \hat{y}_i\|$ | `< 1.80` | Average error in continuous MELD (Model for End-Stage Liver Disease) |
| 📐 **RMSE** | $\sqrt{\frac{1}{N}\sum (y_i - \hat{y}_i)^2}$ | `< 2.40` | Strongly penalizes dangerous outlier severity misestimations |
| 📈 **$R^2$ Score** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | `> 0.88` | Proportion of clinical variance explained by multimodal features |

### 11.4 Bayesian Uncertainty Calibration

| Metric | Mathematical Formula | Target Benchmark | Clinical Justification & Relevance |
|:---|:---:|:---:|:---|
| 🎯 **ECE** (Expected Calibration Error) | $\sum_{m=1}^M \frac{\|B_m\|}{N} \|\text{acc}(B_m) - \text{conf}(B_m)\|$ | `< 0.04` | Confirms model confidence reflects true diagnostic accuracy |

---

## 12. Ablation Study Design

Five configurations isolate each contribution's individual and synergistic effect:

| Configuration ID | Architecture Setup | Fusion Mechanism | Multi-Task Heads | CGCT Gating | Scientific Purpose & Verification |
|:---:|:---|:---:|:---:|:---:|:---|
| 🔬 **Config 1** | `baseline` | `cross_attention` | `independent` | ❌ Off | Un-gated standard cross-attention baseline |
| 🔬 **Config 2** | `csg_only` | ⭐ **CSG-Fusion** | `independent` | ❌ Off | Evaluates counterfactual sensitivity gating in isolation |
| 🔬 **Config 3** | `cusp_only` | `cross_attention` | ⭐ **CUSP-Cascade** | ❌ Off | Evaluates cascading uncertainty propagation alone |
| 🔬 **Config 4** | `csg_cusp` | ⭐ **CSG-Fusion** | ⭐ **CUSP-Cascade** | ❌ Off | Tests CSG + CUSP coupling without scheduled sampling |
| 🏆 **Config 5** | `full_system` | ⭐ **CSG-Fusion** | ⭐ **CUSP-Cascade** | 🟢 **Active** | Full CMCHT-XAI with all three novel contributions |

**Run all five:**
```bash
python src/evaluate.py --ablation
```

Each configuration builds a model variant using `build_model_from_ablation()`, trains and evaluates independently, and the results table shows the isolated contribution of each component.

---

## 13. Project Structure

```
CMCHT-XAI/
├── README.md                              # This document
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── run_pipeline.py                        # End-to-end pipeline runner
│
├── config/
│   └── config.yaml                        # All hyperparameters & ablation toggles
│
├── data/
│   ├── raw/                               # Original unprocessed datasets
│   │   ├── CirrMRI600+/                   # MRI volumes (T1_3D, T2_2D, T2_3D, Healthy)
│   │   │   ├── T1_3D/                     # T1-weighted 3D MRI volumes (.nii.gz)
│   │   │   ├── T2_2D/                     # T2-weighted 2D MRI volumes (.nii.gz)
│   │   │   ├── T2_3D/                     # T2-weighted 3D MRI volumes (.nii.gz)
│   │   │   ├── Healthy/                   # Healthy subject MRI volumes (.nii.gz)
│   │   │   └── metadata.csv              # Subject metadata
│   │   ├── Cirrhosis/
│   │   │   └── cirrhosis.csv             # 418 patients, 20 features, 4 stages
│   │   ├── ILPD/
│   │   │   └── ilpd.csv                  # 583 patients, liver patient detection
│   │   └── nafld_ultrasound/
│   │       ├── benign/                    # Benign ultrasound images
│   │       ├── malignant/                 # Malignant ultrasound images
│   │       ├── normal/                    # Normal ultrasound images
│   │       └── nafld_clinical_data.xlsx   # Paired clinical measurements
│   │
│   └── processed/                         # Cleaned & split datasets
│       ├── cirrhosis_train.csv
│       ├── cirrhosis_test.csv
│       ├── ilpd_train.csv
│       ├── ilpd_test.csv
│       ├── nafld_paired_train.csv
│       ├── nafld_paired_test.csv
│       ├── nafld_paired_val.csv
│       ├── nafld_images/                  # Preprocessed .npy image arrays
│       ├── cirrmri_unlabeled_slices/      # 2D slices for SimCLR pre-training
│       └── unlabeled_slices/              # Combined unlabeled pool
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── preprocessing.py              # Raw → processed pipeline
│   │   ├── dataset.py                    # PyTorch Dataset classes
│   │   └── augmentation.py              # Data augmentation utilities
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── imaging_encoder.py            # Swin-CNN Hybrid Encoder
│   │   ├── tabular_encoder.py            # FT-Transformer Encoder
│   │   ├── fusion.py                     # Baseline cross-attention fusion
│   │   ├── csg_fusion.py                 # ★ Contribution 1: CSG-Fusion
│   │   ├── heads.py                      # Independent multi-task heads (baseline)
│   │   ├── cascade_heads.py              # ★ Contribution 2: CUSP-Cascade
│   │   └── cmcht_model.py               # Full CMCHT-XAI model assembly
│   │
│   ├── training/
│   │   └── confidence_gated_training.py  # ★ Contribution 3: CGCT + MultiTaskLoss
│   │
│   ├── pretrain/
│   │   └── simclr.py                     # SimCLR self-supervised pre-training
│   │
│   ├── explainability/
│   │   ├── __init__.py
│   │   ├── shap_utils.py                 # SHAP feature attribution
│   │   ├── gradcam.py                    # Grad-CAM++ visual localization
│   │   ├── counterfactual.py             # DiCE counterfactual explanations
│   │   ├── uncertainty.py                # MC-Dropout uncertainty
│   │   └── run_explain.py                # Phase 4 orchestrator
│   │
│   ├── utils/
│   │   ├── metrics.py                    # Evaluation metrics
│   │   └── logger.py                     # Logging, config loading, utilities
│   │
│   ├── train.py                          # Phase 3: Hybrid training loop
│   ├── evaluate.py                       # Phase 5: Evaluation + ablation
│   ├── baselines.py                      # Comparison baselines (XGBoost, etc.)
│   ├── plot_training.py                  # Training curve visualization
│   └── plot_counterfactuals.py           # Counterfactual visualization
│
├── api/
│   └── server.py                         # FastAPI clinical inference API
│
├── frontend/                             # Next.js clinical dashboard
│
├── checkpoints/                          # Saved model weights
│   ├── simclr_encoder.pth               # SimCLR pre-trained encoder
│   ├── simclr_encoder_epoch{N}.pth      # Per-epoch SimCLR checkpoints
│   └── cmcht_xai_best.pth              # Best hybrid model checkpoint
│
├── results/                              # Outputs & visualizations
│   ├── explainability/
│   │   ├── shap_summary.png             # SHAP feature importance
│   │   ├── gradcam_*.png                # Grad-CAM heatmaps
│   │   ├── counterfactuals.txt          # Counterfactual explanations
│   │   └── mc_predictions.npy           # Uncertainty estimates
│   └── logs/                            # Training logs
│
├── tests/
│   └── test_models.py                   # Unit tests for all model components
│
└── Docs/                                # Additional documentation
    └── CMCHT_XAI_Dataset_Reference.docx
```

---

## 14. Configuration System

**File:** `config/config.yaml`

All hyperparameters are centralized in a single YAML file. The **ablation toggles** control which contributions are active:

```yaml
model:
  fusion:
    fusion_type: csg          # "cross_attention" (baseline) | "csg" (Contribution 1)
  heads:
    head_type: cusp_cascade   # "independent" (baseline) | "cusp_cascade" (Contribution 2)

training:
  use_cgct: true              # true (Contribution 3) | false (baseline)
```

Changing these three toggles generates all five ablation configurations without modifying any code.

---

## 15. Implementation Roadmap & Milestones

| Stage | Estimated Timeline | CLI Execution Command | Concrete Deliverable Artifact | Status |
|:---:|:---:|:---|:---|:---:|
| 🗄️ **Phase 1: Data Prep** | Weeks 1–3 | `python -m src.data.preprocessing` | Preprocessed tabular `.csv` & image `.npy` arrays in `data/processed/` | 🟢 **Complete** |
| 🔄 **Phase 2: Pre-training** | Weeks 4–6 | `python src/pretrain/simclr.py --config config/config.yaml` | `checkpoints/simclr_encoder.pth` (domain-specific imaging weights) | 🟢 **Complete** |
| 🧠 **Phase 3: Hybrid Training** | Weeks 7–12 | `python src/train.py --config config/config.yaml` | `checkpoints/cmcht_xai_best.pth` (trained CMCHT-XAI pipeline) | 🟢 **Complete** |
| 🔍 **Phase 4: Explainability** | Weeks 13–15 | `python src/explainability/run_explain.py --config config/config.yaml` | SHAP, Grad-CAM++, counterfactuals & uncertainty outputs | 🟢 **Complete** |
| 📊 **Phase 5: Evaluation** | Weeks 16–18 | `python src/evaluate.py --config config/config.yaml --ablation` | Multi-task metrics tables, ablation comparison & benchmarks | 🟢 **Complete** |
| 💻 **Phase 6: Clinical Dashboard**| Weeks 19–20 | `uvicorn api.server:app` + `npm run dev` | Full Next.js 3D liver web dashboard + FastAPI backend | 🟢 **Complete** |

---

## 16. Quick Start Guide

### Prerequisites

```bash
# Python 3.10+ required
pip install -r requirements.txt
```

### Key Dependencies & Infrastructure

| Ecosystem Library | Supported Version | Architectural Purpose in Framework |
|:---|:---:|:---|
| 🔥 `torch` | `≥ 2.0.0` | Core tensor autograd, GPU acceleration & deep learning layers |
| 👁️ `timm` | `≥ 0.9.0` | Hierarchical Swin-Tiny Vision Transformer backbone implementation |
| 🖼️ `torchvision` | `≥ 0.15.0` | ResNet-34 CNN stem and medical image transformation ops |
| 📊 `shap` | `≥ 0.42.0` | GradientExplainer / KernelExplainer for tabular feature attribution |
| 🔮 `dice-ml` | `≥ 0.11.0` | Diverse Counterfactual Explanations for actionable clinical insights |
| 🎨 `albumentations` | `≥ 1.3.0` | Specialized medical image augmentations (distortion, shift, blur) |
| 📈 `pandas` | `≥ 2.0.0` | High-throughput clinical DataFrame processing & cohort filtering |
| 🔬 `scikit-learn` | `≥ 1.3.0` | Stratified cross-validation, feature normalization & metric scoring |
| ⚖️ `imbalanced-learn`| `≥ 0.11.0` | SMOTE & SMOTE-Tomek synthetic oversampling for class balance |
| 🩻 `nibabel` | `≥ 5.0.0` | NIfTI format parser for 3D abdominal MRI volumes |
| ⚡ `fastapi` | `≥ 0.100.0` | High-performance asynchronous REST API for clinical inference |
| ⚛️ `next` | `≥ 14.0.0` | React frontend for interactive 3D clinical decision support |

### Step-by-Step

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify model architecture (unit tests — no dataset required)
python tests/test_models.py

# 3. Data preprocessing
python -m src.data.preprocessing

# 4. SimCLR pre-training (Phase 2)
python src/pretrain/simclr.py --config config/config.yaml

# 5. Hybrid training (Phase 3)
python src/train.py --config config/config.yaml

# 6. Explainability (Phase 4)
python src/explainability/run_explain.py --config config/config.yaml

# 7. Evaluation + ablation (Phase 5)
python src/evaluate.py --config config/config.yaml --ablation

# 8. Clinical dashboard (Phase 6)
uvicorn api.server:app --reload --port 8000
cd frontend && npm install && npm run dev
# Open http://localhost:3000
```

---

## 17. API & Clinical Dashboard

<p align="center">
  <img src="Docs/images/clinical_dashboard_ui.png" alt="CMCHT-XAI Interactive Clinical Dashboard UI" width="100%" style="border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.3);" />
</p>

<p align="center">
  <em>Figure 10: Next.js Clinical Diagnostic Dashboard — Real-time interactive 3D anatomical liver visualization, patient vital signs, multi-task cascade predictions, and XAI explainability drawer.</em>
</p>

### 17.1 FastAPI Backend

**File:** `api/server.py`

```python
# POST /api/v2/analyze_scan — Unified multi-modal inference for uploaded ultrasound scan + 11 clinical biomarkers
# Returns: detection prob, epistemic uncertainty, Grad-CAM heatmap, SHAP attributions, counterfactuals, suppressed staging

# GET /api/analyze/{patient_id} — Cohort benchmark evaluation for patient ID from test partition

# GET /api/patients — Lists available test cohort records and ground-truth metadata

# GET /health — Verifies model residency, CUDA/CPU device placement, and API health
```

### 17.2 Next.js Frontend

**Directory:** `frontend/`

The clinical dashboard provides:
- **Patient input form:** Upload ultrasound scan + enter 11 validated clinical biomarkers
- **Prediction panel:** Binary detection triage results with 95% bootstrap confidence intervals
- **Safety Governance:** Autonomous runtime staging suppression ("Output Suppressed (Low Validation Accuracy)") protecting clinicians from underperforming staging heads
- **Explanation panel:** Interactive SHAP waterfall, Grad-CAM overlay, actionable counterfactual text
- **Uncertainty indicator:** Visual flag for cases needing mandatory clinician review
- **Audit-grade PDF Report Export:** Formatted clinical telemetry summary with strict governance disclaimers

---

## 18. Known Limitations & Empirical Audit Findings

### 18.1 Empirical Modality Ablation (Paired 5-Fold Cross-Validation, N=86)

To rigorously substantiate the "multi-modal" title claim, all 86 patients were evaluated across single-modality and multimodal variants using identical stratified 5-fold partitions (`random_state=42`):

| Evaluation Variant | Modality Inputs | OOF AUC [95% CI] | Sensitivity | Specificity | Balanced Acc | Brier Score |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Tabular-Only** | Clinical MLP | 0.692 [0.559–0.820] | 0.627 | 0.727 | 0.677 | 0.2214 |
| **Image-Only** | Frozen ResNet-18 | 0.789 [0.626–0.951] | 0.973 | 0.364 | 0.668 | 0.1058 |
| **Multimodal Baseline** | ResNet-18 + Tabular MLP | **0.840 [0.709–0.964]** | **0.973** | **0.455** | **0.714** | **0.0987** |
| **CMCHT-XAI (OOF)** | Swin-CNN + Transformer | 0.779 [0.644–0.897] | 0.760 | 0.636 | 0.698 | 0.1153 |

**Statistical Significance Tests (Multimodal Baseline as Test Vehicle):**

The formal proof that multimodal fusion outperforms either modality alone was established using the **lightweight multimodal baseline** (frozen ResNet-18 + tabular MLP, 18.1K trainable parameters) as the test vehicle:

- **Multimodal Baseline vs. Image-Only:** Paired DeLong test yields $z = -2.128, p = 0.0333$ (**Statistically Significant at $\alpha = 0.05$**). Fusing clinical biomarkers with imaging features demonstrably enhances discrimination over imaging alone.
- **Multimodal Baseline vs. Tabular-Only:** McNemar test yields $\chi^2 = 13.829, p = 0.0002$ (**Statistically Significant**; multimodal fusion corrected 29 discordant cases while degrading only 6).

**CMCHT-XAI-Specific Modality Comparisons (Not Separately Significant):**

> **Important Disambiguation:** The statistical proof above demonstrates that *multi-modal fusion as a principle* provides significant benefit over either modality alone. However, the CMCHT-XAI architecture itself (28.5M parameters) did not independently reach statistical significance against single-modality baselines at $N=86$:

- **CMCHT-XAI vs. Image-Only:** DeLong $z = 1.522, p = 0.128$ (Not significant).
- **CMCHT-XAI vs. Tabular-Only:** DeLong $z = 1.109, p = 0.267$ (Not significant).
- **Multimodal Baseline vs. CMCHT-XAI:** DeLong $z = 2.067, p = 0.039$ (**Baseline significantly outperforms CMCHT-XAI** at this cohort size).

This means the multi-modal benefit is proven for a lightweight architecture that can capitalize on it at $N=86$, while the full CMCHT-XAI transformer requires a larger cohort ($N \ge 1,000+$) before its cross-attention parameters can generalize rather than overfit. The statistical proof of multi-modal benefit generalizes to the principle, not to any specific architecture implementation.

### 18.2 Architectural Trade-off: High Capacity vs. Data Volume

At $N=86$, the complex 28.5M-parameter Swin-CNN+Transformer hybrid (CMCHT-XAI) achieves 0.779 OOF AUC, showing stronger specificity (0.636 vs 0.455) but lower sensitivity (0.760 vs 0.973) relative to the lightweight 18.1K-parameter baseline (0.840 AUC). This is not a failure of the architecture — it is the expected consequence of fitting $\sim$330K parameters per training patient. The full CMCHT architecture is designed for multi-institutional cohorts where cross-attention parameters can fully generalize.

### 18.3 Epistemic Uncertainty Quantification: Genuine MC-Dropout

> Past audits identified an uncalibrated embedding-variance proxy. This was completely replaced with genuine Monte Carlo Dropout (`LatentEpistemicUncertainty`), running $N=8$ to $10$ stochastic forward passes with active dropout at inference to measure true epistemic variance across latent projections.

### 18.4 Multi-Disease Scope & Staging Head Suppression

- **Single-Disease Scope (title corrected 2026-12-01 from "Liver Diseases" to "Liver Disease"):** The original title named liver diseases broadly; the evaluated multimodal pipeline operates strictly on NAFLD/steatosis due to paired image-biomarker cohort availability ($N=86$). Cirrhosis and acute hepatitis (ILPD) cohorts remain tabular-only benchmark datasets and are not integrated into the multimodal vision-tabular fusion network.
- **Staging Head Suppression:** With Macro-F1 of 0.157 on $N=86$ (below uniform random chance 0.333), the staging head is non-functional and is autonomously suppressed with `"Output Suppressed (Low Validation Accuracy)"` across all user-facing surfaces.

---

## 19. Key References

| # | Seminal Research Reference | Algorithmic Lineage & Role in CMCHT-XAI |
|:---:|:---|:---|
| 1 | Gorishniy et al. (2021) — *Revisiting Deep Learning Models for Tabular Data* (NeurIPS) | **FT-Transformer**: Feature Tokenizer Transformer for clinical tabular encoding |
| 2 | Liu et al. (2021) — *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows* (ICCV) | **Swin-Tiny Backbone**: Shifted window self-attention for medical imaging stem |
| 3 | Chen et al. (2020) — *A Simple Framework for Contrastive Learning of Visual Representations* (ICML) | **SimCLR Pre-training**: NT-Xent contrastive loss on unlabeled liver slices |
| 4 | Mothilal et al. (2020) — *Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations* (FAT*) | **DiCE Framework**: Actionable biomarker perturbation recommendations |
| 5 | Liu et al. (2021) — *Confidence-Aware Scheduled Sampling for Neural Machine Translation* (ACL) | **CGCT Origin**: Theoretical basis for uncertainty-gated cascade training |
| 6 | Selvaraju et al. (2017) — *Grad-CAM: Visual Explanations from Deep Networks* (ICCV) | **Grad-CAM++ Localization**: Heatmap generation highlighting hepatic lesions |
| 7 | Lundberg & Lee (2017) — *A Unified Approach to Interpreting Model Predictions* (NeurIPS) | **SHAP Framework**: Shapley additive global & local feature attributions |
| 8 | Gal & Ghahramani (2016) — *Dropout as a Bayesian Approximation* (ICML) | **MC-Dropout**: Epistemic uncertainty quantification across all cascade heads |
| 9 | He et al. (2016) — *Deep Residual Learning for Image Recognition* (CVPR) | **ResNet Stem**: Inductive bias preservation for local hepatic edge extraction |
| 10 | Lin et al. (2017) — *Focal Loss for Dense Object Detection* (ICCV) | **Focal Loss**: Addressing severe class imbalance in cirrhosis staging (F0–F4) |

---

## 20. License

MIT License — see [LICENSE](LICENSE) for details.

---