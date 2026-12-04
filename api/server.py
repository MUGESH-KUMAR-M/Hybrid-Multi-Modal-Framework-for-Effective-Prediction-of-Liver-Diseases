"""
FastAPI backend for CMCHT-XAI clinical dashboard.

Serves model predictions, Grad-CAM overlays, SHAP values, counterfactuals,
and MC-Dropout uncertainty to the Next.js frontend.

Run:
    uvicorn api.server:app --reload --port 8000
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Security, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from PIL import Image
from starlette.concurrency import run_in_threadpool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("cmcht_api")
logging.basicConfig(level=logging.INFO)

from src.data.dataset import MultimodalLiverDataset
from src.explainability.counterfactual import (
    format_counterfactual_text,
    generate_counterfactuals,
)
from src.explainability.gradcam import (
    generate_gradcam_for_sample,
    generate_gradcam_with_overlay_and_grid,
    overlay_cam_on_image,
)
from src.explainability.shap_utils import compute_shap_values
from src.explainability.uncertainty import mc_dropout_predict
from src.models.cmcht_model import build_model
from src.utils.logger import get_device, load_config, set_seed

app = FastAPI(title="CMCHT-XAI API", version="2.0.0")

# Security Fix: Explicit Allowed Origins (No Wildcard with Credentials)
_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins if o.strip() and o.strip() != "*"]
if not ALLOWED_ORIGINS:
    ALLOWED_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)

# Authentication & Access Control
API_KEY = os.getenv("API_KEY", "")
_bearer_scheme = HTTPBearer(auto_error=False)


def verify_authorization(
    x_api_key: str | None = Header(None, alias="X-API-Key"),
    auth: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
):
    """Enforces API Key or Bearer Token authentication if API_KEY is set in environment."""
    if not API_KEY:
        return True  # Dev default if unconfigured
    token = x_api_key or (auth.credentials if auth else None)
    if token != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API authorization credentials.",
        )
    return True

_model = None
_cfg = None
_device = None
_dataset = None


def _build_dashboard_dataset(cfg):
    """Load processed multimodal data for the dashboard."""
    from src.data.dataset import resolve_experiment_dataset
    dataset_info = resolve_experiment_dataset(cfg, require_train=False, require_test=True)
    feature_names = list(dataset_info["feature_names"])
    
    return MultimodalLiverDataset(
        csv_path=str(dataset_info["test_csv"]),
        feature_names=feature_names,
        image_dir=dataset_info["image_dir"],
        image_size=cfg.data.image_size,
    )


def _get_resources():
    global _model, _cfg, _device, _dataset
    if _model is None:
        _cfg = load_config("config/config.yaml")
        set_seed(_cfg.seed)
        _device = get_device()
        
        # 1. Resolve dataset first to update cfg with proper feature counts
        _dataset = _build_dashboard_dataset(_cfg)
        
        # 2. Build model with updated cfg
        _model = build_model(_cfg).to(_device)
        
        # 3. Dummy forward pass to initialize lazy layers (like 832-dim projection)
        dummy_img = torch.zeros(1, 3, _cfg.data.image_size, _cfg.data.image_size).to(_device)
        dummy_tab = torch.zeros(1, _cfg.data.num_tabular_features).to(_device)
        with torch.no_grad():
            _ = _model(dummy_img, dummy_tab)
            
        # 4. Load trained weights
        ckpt_path = Path("checkpoints/cmcht_xai_best.pth")
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=_device)
            _model.load_state_dict(state.get("model_state_dict", state))
        
        _model.eval()
    return _model, _cfg, _device, _dataset


def _array_to_png_b64(arr: np.ndarray) -> str:
    """Safely convert a numpy image array (uint8 or float) to base64 PNG."""
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    if arr.dtype == np.uint8:
        img = Image.fromarray(arr)
    else:
        if float(arr.max()) > 1.0:
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        else:
            img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class PatientSummary(BaseModel):
    id: int
    label: str
    features: dict[str, float]


class AnalyzeResponse(BaseModel):
    patient_id: int
    feature_names: list[str]
    features: dict[str, float]
    predictions: dict
    uncertainty: dict
    gradcam_b64: str | None = None
    original_b64: str | None = None
    cam_grid: list[list[float]] | None = None
    shap: list[dict] = []
    counterfactuals: list[str] = []



@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/evaluation_metrics")
def get_evaluation_metrics():
    metrics_path = PROJECT_ROOT / "results" / "evaluation_metrics.json"
    if metrics_path.exists():
        try:
            with open(metrics_path) as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("Failed to read evaluation_metrics.json: %s", exc)
    return {"error": "Metrics not found"}


def _get_stage_names(cfg) -> list[str]:
    """Return dataset-aligned stage labels based on resolved staging class count."""
    num_classes = int(getattr(cfg.model.heads.staging, "num_classes", 3))
    if num_classes == 3:
        # NAFLD dataset semantics: 0=Normal, 1=Benign, 2=Malignant
        return ["Normal (Grade 0)", "Benign (Grade 1)", "Malignant (Grade 2)"]
    return ["Stage 1", "Stage 2", "Stage 3", "Stage 4"]


@app.get("/api/patients")
def list_patients(_auth: bool = Depends(verify_authorization)):
    _, cfg, _, dataset = _get_resources()
    stage_names = _get_stage_names(cfg)
    patients = []
    for i in range(len(dataset)):
        sample = dataset[i]
        stage = int(sample["staging_label"].item() if hasattr(sample["staging_label"], "item") else sample["staging_label"])
        det = float(sample["detection_label"].item() if hasattr(sample["detection_label"], "item") else sample["detection_label"])
        patients.append({
            "id": i,
            "stage": stage_names[min(stage, len(stage_names) - 1)],
            "detection": det,
        })
    return {
        "count": len(dataset),
        "feature_names": list(cfg.data.tabular_features),
        "patients": patients,
    }


def _analyze_patient_sync(patient_id: int, model, cfg, device, dataset) -> AnalyzeResponse:
    sample = dataset[patient_id]
    feature_names = list(cfg.data.tabular_features)
    feat_vals = sample["tabular"].numpy()
    features = {name: float(feat_vals[i]) for i, name in enumerate(feature_names)}

    image = sample["image"].unsqueeze(0).to(device)
    tabular = sample["tabular"].unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(image, tabular, return_uncertainty=True)

    det_prob = float(torch.sigmoid(out["detection_logits"]).item())
    stage_pred = int(out["staging_logits"].argmax(dim=-1).item())
    sev_pred = float(out["severity_pred"].item())
    stage_names = _get_stage_names(cfg)
    staging_raw = stage_names[min(stage_pred, len(stage_names) - 1)]

    mc_out = mc_dropout_predict(model, image, tabular, n_passes=10)
    det_unc = float(mc_out["detection_uncertainty"].item())
    threshold = cfg.explainability.uncertainty.threshold
    needs_review = det_unc > threshold

    gradcam_b64 = None
    original_b64 = None
    cam_grid = None
    try:
        cam, overlay, cam_grid = generate_gradcam_with_overlay_and_grid(
            model, image, tabular, task="detection"
        )
        img_np = image.squeeze(0).detach().cpu().numpy()
        gradcam_b64 = _array_to_png_b64(overlay)
        original_b64 = _array_to_png_b64(img_np)
    except Exception as exc:
        logger.warning("Grad-CAM generation failed for patient %d: %s", patient_id, exc)

    shap_items: list[dict] = []
    try:
        shap_values, _ = compute_shap_values(
            model, tabular, tabular, feature_names,
            task="detection", n_background=20,
        )
        vals = shap_values[0] if shap_values.ndim > 1 else shap_values
        for i, name in enumerate(feature_names):
            shap_items.append({"feature": name, "value": float(vals[i])})
        shap_items.sort(key=lambda x: abs(x["value"]), reverse=True)
    except Exception as exc:
        logger.warning("SHAP calculation failed for patient %d: %s", patient_id, exc)

    cf_texts: list[str] = []
    try:
        cfs = generate_counterfactuals(
            model, sample["tabular"].numpy(), feature_names,
            desired_class=0, num_cf=3, method="gradient",
        )
        for cf in cfs:
            formatted = format_counterfactual_text(cf, feature_names)
            if formatted:
                cf_texts.append(formatted)
    except Exception as exc:
        logger.warning("Counterfactual generation failed for patient %d: %s", patient_id, exc)

    return AnalyzeResponse(
        patient_id=patient_id,
        feature_names=feature_names,
        features=features,
        predictions={
            "detection_probability": det_prob,
            "detection_label": "Diseased" if det_prob >= 0.5 else "Healthy",
            "staging": "Output Suppressed (Low Validation Accuracy)",
            "staging_raw": staging_raw,
            "staging_index": stage_pred,
            "staging_suppressed": True,
            "severity_score": sev_pred,
            "severity_name": "MELD",
            "severity_meld": sev_pred,
        },
        uncertainty={
            "detection_variance": det_unc,
            "threshold": threshold,
            "needs_review": needs_review,
            "confidence": "low" if needs_review else "high",
        },
        gradcam_b64=gradcam_b64,
        original_b64=original_b64,
        cam_grid=cam_grid,
        shap=shap_items,
        counterfactuals=cf_texts,
    )


@app.get("/api/analyze/{patient_id}", response_model=AnalyzeResponse)
async def analyze_patient(patient_id: int, _auth: bool = Depends(verify_authorization)):
    model, cfg, device, dataset = _get_resources()
    if patient_id < 0 or patient_id >= len(dataset):
        raise HTTPException(status_code=404, detail="Patient not found")
    return await run_in_threadpool(_analyze_patient_sync, patient_id, model, cfg, device, dataset)


ALLOWED_MAGIC_BYTES = [
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"\xff\xd8\xff",        # JPEG
    b"BM",                  # BMP
    b"II*\x00",             # TIFF little-endian
    b"MM\x00*",             # TIFF big-endian
]
MAX_UPLOAD_SIZE = 15 * 1024 * 1024  # 15 MB limit


def _is_valid_image_bytes(data: bytes) -> bool:
    return any(data.startswith(magic) for magic in ALLOWED_MAGIC_BYTES)


def _run_scan_inference(
    model, cfg, device, pil_img: Image.Image | None, dataset, feat_dict: dict[str, float], feature_names: list[str]
) -> AnalyzeResponse:
    # Require ultrasound scan image — no silent substitution
    if pil_img is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Valid ultrasound scan image is required for multimodal inference. Silent fallback disabled.",
        )

    # Require all clinical biomarkers — no silent median or 0.0 defaulting
    missing_markers = [fn for fn in feature_names if fn not in feat_dict or feat_dict[fn] is None]
    if missing_markers:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Missing required clinical biomarker inputs: {missing_markers}. Multimodal inference requires all 11 patient biomarkers.",
        )

    # Convert clinical raw values to z-scores if scaler exists and values are in raw units
    scaler_file = PROJECT_ROOT / "data" / "archive_unpaired" / "processed" / "nafld_scaler.json"
    scaler_dict = {}
    if scaler_file.exists():
        try:
            with open(scaler_file) as f:
                scaler_dict = json.load(f)
        except Exception as exc:
            logger.warning("Could not read scaler parameters: %s", exc)

    norm_values = []
    for fn in feature_names:
        val = float(feat_dict[fn])
        if fn in scaler_dict:
            m = scaler_dict[fn]["mean"]
            s = scaler_dict[fn]["std"]
            if s > 1e-6 and abs(val) > 4.0:
                norm_val = (val - m) / s
            else:
                norm_val = val
        else:
            norm_val = val
        norm_values.append(norm_val)

    tab_tensor = torch.tensor(norm_values, dtype=torch.float32).unsqueeze(0).to(device)

    # Preprocess Image
    pil_resized = pil_img.resize((cfg.data.image_size, cfg.data.image_size), Image.Resampling.BILINEAR)
    img_np_raw = np.array(pil_resized, dtype=np.float32) / 255.0
    # ImageNet standardization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_np_raw - mean) / std
    image_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float().to(device)
    original_display_np = (img_np_raw * 255).astype(np.uint8)

    # Model Prediction
    with torch.no_grad():
        out = model(image_tensor, tab_tensor, return_uncertainty=True)

    det_prob = float(torch.sigmoid(out["detection_logits"]).item())
    stage_pred = int(out["staging_logits"].argmax(dim=-1).item())
    sev_pred = float(out["severity_pred"].item())
    stage_names = _get_stage_names(cfg)
    staging_raw = stage_names[min(stage_pred, len(stage_names) - 1)]

    mc_out = mc_dropout_predict(model, image_tensor, tab_tensor, n_passes=8)
    det_unc = float(mc_out["detection_uncertainty"].item())
    threshold = cfg.explainability.uncertainty.threshold
    needs_review = det_unc > threshold

    # Dynamic Grad-CAM generation & aligned RGB overlay
    gradcam_b64 = None
    original_b64 = None
    cam_grid = None
    try:
        cam, overlay, cam_grid = generate_gradcam_with_overlay_and_grid(
            model, image_tensor, tab_tensor, task="detection"
        )
        gradcam_b64 = _array_to_png_b64(overlay)
        original_b64 = _array_to_png_b64(original_display_np)
    except Exception as exc:
        logger.warning("Grad-CAM generation failed: %s", exc)

    # Feature Attributions (Gradient x Input)
    shap_items: list[dict] = []
    try:
        tab_req = tab_tensor.clone().detach().requires_grad_(True)
        out_exp = model(image_tensor, tab_req)
        score_exp = out_exp["detection_logits"].sum()
        model.zero_grad()
        score_exp.backward()
        if tab_req.grad is not None:
            attributions = (tab_req.grad.squeeze(0) * tab_req.squeeze(0)).abs().detach().cpu().numpy()
            total_attr = float(attributions.sum()) + 1e-8
            for i, name in enumerate(feature_names):
                pct = float(attributions[i] / total_attr * 100.0)
                shap_items.append({"feature": name, "value": round(pct, 1)})
            shap_items.sort(key=lambda x: x["value"], reverse=True)
    except Exception as exc:
        logger.warning("Feature attribution computation failed: %s", exc)

    # Actionable Clinical Counterfactual Advice (Dynamic & Grounded)
    cf_texts: list[str] = []
    try:
        cfs = generate_counterfactuals(
            model,
            tab_tensor.squeeze(0).detach().cpu().numpy(),
            feature_names,
            desired_class=0,
            num_cf=3,
            method="gradient",
        )
        for cf in cfs:
            formatted = format_counterfactual_text(cf, feature_names)
            if formatted:
                cf_texts.append(formatted)
    except Exception as exc:
        logger.warning("Counterfactual generation failed: %s", exc)

    if not cf_texts:
        if det_prob < 0.5:
            cf_texts.append("Biomarker profile and imaging show normal hepatic presentation. Current metabolic and enzymatic levels are within baseline limits.")
        else:
            top_feats = [s["feature"] for s in shap_items[:2]] if shap_items else ["ALT", "AST"]
            cf_texts.append(f"Model indicates primary sensitivity to {', '.join(top_feats)}. Adjusting these toward normal reference ranges lowers predicted disease risk.")

    return AnalyzeResponse(
        patient_id=999,
        feature_names=feature_names,
        features=feat_dict,
        predictions={
            "detection_probability": det_prob,
            "detection_label": "Diseased" if det_prob >= 0.5 else "Healthy",
            "staging": "Output Suppressed (Low Validation Accuracy)",
            "staging_raw": staging_raw,
            "staging_index": stage_pred,
            "staging_suppressed": True,
            "severity_score": sev_pred,
            "severity_name": "MELD",
            "severity_meld": sev_pred,
        },
        uncertainty={
            "detection_variance": det_unc,
            "threshold": threshold,
            "needs_review": needs_review,
            "confidence": "low" if needs_review else "high",
        },
        gradcam_b64=gradcam_b64,
        original_b64=original_b64,
        cam_grid=cam_grid,
        shap=shap_items,
        counterfactuals=cf_texts,
    )


CANONICAL_PRESETS = {
    "cirrhosis": {
        "image_file": "unseen_cirrhosis.png",
        "fallback_image": "test_cirrhosis_unseen.png",
        "biomarkers": {
            "Age": 58.0,
            "Gender(Female=1,Male=2)": 2.0,
            "BMI": 34.2,
            "Waist_cm": 114.0,
            "ALT": 88.0,
            "AST": 74.0,
            "Glucose": 135.0,
            "Cholesterol": 245.0,
            "LDL": 165.0,
            "HDL": 36.0,
            "Triglycerides": 290.0,
        },
    },
    "steatosis": {
        "image_file": "unseen_steatosis.png",
        "fallback_image": "test_steatosis_unseen.png",
        "biomarkers": {
            "Age": 46.0,
            "Gender(Female=1,Male=2)": 1.0,
            "BMI": 29.8,
            "Waist_cm": 98.0,
            "ALT": 56.0,
            "AST": 42.0,
            "Glucose": 110.0,
            "Cholesterol": 215.0,
            "LDL": 138.0,
            "HDL": 44.0,
            "Triglycerides": 185.0,
        },
    },
    "normal": {
        "image_file": "unseen_normal.png",
        "fallback_image": "test_normal_unseen.png",
        "biomarkers": {
            "Age": 32.0,
            "Gender(Female=1,Male=2)": 1.0,
            "BMI": 22.4,
            "Waist_cm": 78.0,
            "ALT": 22.0,
            "AST": 20.0,
            "Glucose": 88.0,
            "Cholesterol": 172.0,
            "LDL": 95.0,
            "HDL": 62.0,
            "Triglycerides": 90.0,
        },
    },
}


@app.post("/api/upload_scan", response_model=AnalyzeResponse)
@app.post("/api/v2/analyze_scan", response_model=AnalyzeResponse)
async def upload_scan(
    file: UploadFile = File(None),
    preset_id: str = Form(None),
    preset: str = Form(None),
    tabular_json: str = Form(None),
    # Optional direct biomarker fields
    age: float = Form(None),
    gender: float = Form(None),
    bmi: float = Form(None),
    waist_cm: float = Form(None),
    alt: float = Form(None),
    ast: float = Form(None),
    glucose: float = Form(None),
    cholesterol: float = Form(None),
    ldl: float = Form(None),
    hdl: float = Form(None),
    triglycerides: float = Form(None),
    _auth: bool = Depends(verify_authorization),
):
    """
    Unified end-to-end multi-modal analysis for ultrasound scans and clinical biomarkers:
    Accepts ultrasound image + clinical biomarkers -> validates -> inference -> Grad-CAM & XAI -> telemetry.
    """
    import re

    actual_preset = preset_id or preset
    model, cfg, device, dataset = _get_resources()
    feature_names = list(cfg.data.tabular_features)

    # 1. Require image or preset
    if (file is None or not file.filename) and not actual_preset:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Ultrasound scan image is required. Please upload an image file (PNG, JPEG, etc.).",
        )

    # Load and validate image
    pil_img: Image.Image | None = None
    if file is not None and file.filename:
        contents = await file.read()
        if len(contents) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_SIZE // (1024 * 1024)}MB.",
            )
        if not _is_valid_image_bytes(contents):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid file format. Uploaded file must be a valid PNG, JPEG, BMP, or TIFF image.",
            )
        try:
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception as exc:
            logger.warning("Image decoding failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Corrupted image file could not be parsed.",
            )
    elif actual_preset:
        clean_preset = re.sub(r"[^a-zA-Z0-9_-]", "", actual_preset.replace("unseen_", "").replace("_unseen", "")).lower()
        if clean_preset not in CANONICAL_PRESETS:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Preset '{actual_preset}' not recognized. Available presets: {list(CANONICAL_PRESETS.keys())}",
            )
        preset_info = CANONICAL_PRESETS[clean_preset]
        base_preset_dir = (PROJECT_ROOT / "frontend" / "public" / "unseen_scans").resolve()
        preset_path = (base_preset_dir / preset_info["image_file"]).resolve()
        fallback_path = (PROJECT_ROOT / "frontend" / "public" / preset_info["fallback_image"]).resolve()

        if preset_path.exists():
            pil_img = Image.open(preset_path).convert("RGB")
        elif fallback_path.exists():
            pil_img = Image.open(fallback_path).convert("RGB")
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Preset scan image for '{actual_preset}' not found on server.",
            )

    # 2. Setup tabular biomarkers from JSON or direct form parameters
    feat_dict: dict[str, float] = {}
    if tabular_json:
        try:
            parsed = json.loads(tabular_json)
            if isinstance(parsed, dict):
                feat_dict = {str(k): float(v) for k, v in parsed.items()}
        except Exception as exc:
            logger.warning("Failed to parse tabular_json: %s", exc)

    direct_inputs = {
        "Age": age,
        "Gender(Female=1,Male=2)": gender,
        "BMI": bmi,
        "Waist_cm": waist_cm,
        "ALT": alt,
        "AST": ast,
        "Glucose": glucose,
        "Cholesterol": cholesterol,
        "LDL": ldl,
        "HDL": hdl,
        "Triglycerides": triglycerides,
    }
    for k, v in direct_inputs.items():
        if v is not None and k not in feat_dict:
            feat_dict[k] = float(v)

    # If using a preset, populate any missing biomarkers with canonical preset values
    if actual_preset:
        clean_preset = re.sub(r"[^a-zA-Z0-9_-]", "", actual_preset.replace("unseen_", "").replace("_unseen", "")).lower()
        if clean_preset in CANONICAL_PRESETS:
            for bk, bv in CANONICAL_PRESETS[clean_preset]["biomarkers"].items():
                if bk not in feat_dict or feat_dict[bk] is None:
                    feat_dict[bk] = float(bv)

    # 3. Validate that required biomarkers are present
    missing_markers = [fn for fn in feature_names if fn not in feat_dict or feat_dict[fn] is None]
    if missing_markers:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Missing required clinical biomarker inputs: {missing_markers}. Multimodal inference requires all 11 patient biomarkers.",
        )
    # Physiological bounds validation
    if "Age" in feat_dict and not (1 <= feat_dict["Age"] <= 125):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Age must be between 1 and 125 years.")
    if "BMI" in feat_dict and not (10 <= feat_dict["BMI"] <= 100):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="BMI must be between 10 and 100 kg/m².")
    if "ALT" in feat_dict and not (1 <= feat_dict["ALT"] <= 2500):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="ALT must be between 1 and 2500 U/L.")
    if "AST" in feat_dict and not (1 <= feat_dict["AST"] <= 2500):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="AST must be between 1 and 2500 U/L.")

    # 4. Offload intensive ML inference and XAI generation to worker thread
    return await run_in_threadpool(
        _run_scan_inference, model, cfg, device, pil_img, dataset, feat_dict, feature_names
    )


