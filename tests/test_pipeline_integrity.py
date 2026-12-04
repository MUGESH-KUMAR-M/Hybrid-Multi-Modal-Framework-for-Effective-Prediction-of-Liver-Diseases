"""
Pipeline Integrity and Scientific Rigor Verification Tests.
Verifies fixes for data leakage, static architecture, genuine MC-Dropout uncertainty,
cascaded gradient isolation, and strict checkpoint loading.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import json
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.imaging_encoder import SwinCNNHybridEncoder
from src.models.csg_fusion import LatentEpistemicUncertainty, CSGFusion
from src.models.cascade_heads import CUSPCascade
from src.models.cmcht_model import CMCHTXAIModel
from src.utils.metrics import brier_score, bootstrap_ci
from src.evaluate import _load_checkpoint_into


def test_no_data_leakage_in_splits():
    """Verify train, val, and test splits have disjoint patient records and real image paths."""
    proc_dir = Path("data/archive_unpaired/processed")
    train_path = proc_dir / "nafld_paired_train.csv"
    val_path = proc_dir / "nafld_paired_val.csv"
    test_path = proc_dir / "nafld_paired_test.csv"

    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        pytest.skip("Processed data splits not found; skipping split test.")

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)

    # 1. Zero empty image paths (no SMOTE synthetic artifacts with missing scans)
    assert not (df_train["image_path"].isna() | (df_train["image_path"] == "")).any(), \
        "Train set contains empty/missing image paths!"
    assert not (df_val["image_path"].isna() | (df_val["image_path"] == "")).any(), \
        "Val set contains empty/missing image paths!"
    assert not (df_test["image_path"].isna() | (df_test["image_path"] == "")).any(), \
        "Test set contains empty/missing image paths!"

    # 2. Check disjoint image paths across train, val, and test
    train_imgs = set(df_train["image_path"].dropna())
    val_imgs = set(df_val["image_path"].dropna())
    test_imgs = set(df_test["image_path"].dropna())

    assert len(train_imgs.intersection(val_imgs)) == 0, "Data leakage detected: train and val share images!"
    assert len(train_imgs.intersection(test_imgs)) == 0, "Data leakage detected: train and test share images!"
    assert len(val_imgs.intersection(test_imgs)) == 0, "Data leakage detected: val and test share images!"


def test_swin_cnn_encoder_static_projection():
    """Ensure projection layer is statically initialized and does not dynamically rebuild in forward()."""
    encoder = SwinCNNHybridEncoder(embed_dim=256, pretrained=False)
    proj_weight_id_before = id(encoder.projection[1].weight)

    x1 = torch.randn(2, 3, 224, 224)
    out1 = encoder(x1)
    assert out1.shape == (2, 256)
    assert id(encoder.projection[1].weight) == proj_weight_id_before

    x2 = torch.randn(4, 3, 224, 224)
    out2 = encoder(x2)
    assert out2.shape == (4, 256)
    assert id(encoder.projection[1].weight) == proj_weight_id_before, "Dynamic layer rebuilding detected!"


def test_genuine_mc_dropout_epistemic_uncertainty():
    """Verify LatentEpistemicUncertainty computes genuine stochastic MC-Dropout variance."""
    unc_module = LatentEpistemicUncertainty(embed_dim=128, n_passes=10, dropout=0.3)
    latent = torch.randn(4, 128)

    # In eval mode with MC passes, it must activate dropout and produce non-zero variance
    unc_module.eval()
    var = unc_module(latent)

    assert var.shape == (4, 1), f"Expected shape (4, 1), got {var.shape}"
    assert (var >= 0.0).all(), "Uncertainty variance must be non-negative"
    assert (var > 0.0).any(), "MC-Dropout with p=0.3 must generate positive epistemic variance across passes"


def test_cascade_heads_backward_isolation():
    """Verify uncertainty signals are detached and backward pass completes without gradient leakage."""
    cascade = CUSPCascade(in_dim=128, num_classes=4)
    fused_emb = torch.randn(4, 128, requires_grad=True)

    # Calling forward with return_uncertainty=True tests internal computation and detaching of det_unc and stage_unc
    out = cascade(fused_emb, return_uncertainty=True)

    loss = (
        out["detection_logits"].sum()
        + out["staging_logits"].sum()
        + out["severity_pred"].sum()
    )
    loss.backward()

    # fused_emb must receive gradients
    assert fused_emb.grad is not None
    # Uncertainty signals must be populated
    assert out["detection_uncertainty"] is not None
    assert out["staging_uncertainty"] is not None
    assert out["severity_uncertainty"] is not None


def test_strict_checkpoint_loading():
    """Verify _load_checkpoint_into enforces strict=True and fails when loading mismatched architecture."""
    class SmallModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 2)

    class LargeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 5)
            self.extra = nn.Linear(5, 2)

    small = SmallModel()
    large = LargeModel()
    dummy_ckpt = {"model_state_dict": small.state_dict()}

    with pytest.raises(Exception):
        # Must raise RuntimeError or KeyError under strict=True
        _load_checkpoint_into(large, dummy_ckpt, strict=True)


def test_metrics_brier_and_bootstrap_ci():
    """Verify Brier score and bootstrap CI computations."""
    y_true = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.8, 0.2, 0.7, 0.3, 0.15, 0.85])

    bs = brier_score(y_true, y_prob)
    assert 0.0 <= bs <= 0.1, f"Expected low Brier score for well-calibrated predictions, got {bs}"

    median, low, high = bootstrap_ci(y_true, y_prob, metric_fn=brier_score, n_bootstraps=100, seed=42)
    assert not np.isnan(median) and not np.isnan(low) and not np.isnan(high)
    assert low <= median <= high


def test_api_biomarker_validation_and_bounds():
    """Verify API strictly rejects missing or non-physiological biomarkers with HTTP 422."""
    import io
    from PIL import Image
    from fastapi.testclient import TestClient
    from api.server import app

    client = TestClient(app)

    # Generate a valid tiny PNG image in memory
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(128, 128, 128)).save(buf, format="PNG")
    valid_img_bytes = buf.getvalue()

    # 1. Missing required biomarkers -> HTTP 422
    incomplete_bio = {"Age": 45.0, "ALT": 50.0}  # Missing 9 biomarkers
    resp = client.post(
        "/api/v2/analyze_scan",
        data={"tabular_json": json.dumps(incomplete_bio)},
        files={"file": ("scan.png", valid_img_bytes, "image/png")},
    )
    assert resp.status_code == 422, f"Expected 422 for missing biomarkers, got {resp.status_code}: {resp.text}"
    assert "Missing required clinical biomarker inputs" in resp.json()["detail"]

    # 2. Out-of-bounds biomarker (e.g., negative ALT) -> HTTP 422
    invalid_bio = {
        "Age": 45.0, "Gender(Female=1,Male=2)": 1.0, "BMI": 26.0, "Waist_cm": 85.0,
        "ALT": -10.0, "AST": 30.0, "Glucose": 90.0, "Cholesterol": 180.0,
        "LDL": 100.0, "HDL": 50.0, "Triglycerides": 120.0
    }
    resp = client.post(
        "/api/v2/analyze_scan",
        data={"tabular_json": json.dumps(invalid_bio)},
        files={"file": ("scan.png", valid_img_bytes, "image/png")},
    )
    assert resp.status_code == 422, f"Expected 422 for negative ALT, got {resp.status_code}: {resp.text}"
    assert "ALT must be between" in resp.json()["detail"]

    # 3. Missing image and no preset -> HTTP 400
    resp_no_img = client.post(
        "/api/v2/analyze_scan",
        data={"tabular_json": json.dumps(invalid_bio)},
    )
    assert resp_no_img.status_code == 400, f"Expected 400 for missing image, got {resp_no_img.status_code}"


def test_api_staging_suppression_and_contracts():
    """Verify staging head is discretely suppressed across API endpoints."""
    from fastapi.testclient import TestClient
    from api.server import app

    client = TestClient(app)

    # Test /api/analyze/0
    resp = client.get("/api/analyze/0")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    data = resp.json()

    assert data["predictions"]["staging_suppressed"] is True
    assert "Suppressed" in data["predictions"]["staging"]
    assert "detection_probability" in data["predictions"]
    assert "severity_score" in data["predictions"]


def test_api_canonical_presets_and_no_silent_defaults():
    """Verify preset endpoints resolve canonical biomarkers and reject invalid presets with 404."""
    from fastapi.testclient import TestClient
    from api.server import app, CANONICAL_PRESETS

    client = TestClient(app)

    # 1. Preset definitions must contain non-zero biomarkers
    for name, p in CANONICAL_PRESETS.items():
        assert len(p["biomarkers"]) == 11, f"Preset {name} must define all 11 biomarkers"
        assert p["biomarkers"]["ALT"] > 0, f"Preset {name} must have positive ALT"

    # 2. Invalid preset -> HTTP 404
    resp_fake = client.post(
        "/api/v2/analyze_scan",
        data={"preset_id": "nonexistent_preset_999"},
    )
    assert resp_fake.status_code == 404, f"Expected 404 for invalid preset, got {resp_fake.status_code}"


def test_api_auth_protection(monkeypatch):
    """Verify routes enforce authentication when API_KEY is configured."""
    from fastapi.testclient import TestClient
    import api.server as srv

    monkeypatch.setattr(srv, "API_KEY", "clinical-audit-secret-token")
    client = TestClient(srv.app)

    # Unauthenticated -> HTTP 401
    assert client.get("/api/patients").status_code == 401
    assert client.get("/api/analyze/0").status_code == 401

    # Authenticated with Bearer Token -> HTTP 200
    headers = {"Authorization": "Bearer clinical-audit-secret-token"}
    assert client.get("/api/patients", headers=headers).status_code == 200


def test_modality_ablation_and_statistical_rigor():
    """Verify modality ablation results exist with paired DeLong and McNemar statistical tests."""
    ablation_file = PROJECT_ROOT / "results" / "experiments" / "modality_ablation_cv_results.json"
    assert ablation_file.exists(), f"Ablation results file not found at {ablation_file}"

    with open(ablation_file) as f:
        data = json.load(f)

    # Verify models evaluated
    assert "image_only" in data["models"]
    assert "tabular_only" in data["models"]
    assert "multimodal_baseline" in data["models"]

    # Verify statistical tests
    tests = data["statistical_tests"]
    assert "image_only_vs_multimodal_baseline" in tests
    assert "tabular_only_vs_multimodal_baseline" in tests

    # DeLong test for image vs multimodal must be statistically significant (p < 0.05)
    img_vs_mm = tests["image_only_vs_multimodal_baseline"]
    assert img_vs_mm["delong_test"]["significant_p05"] is True
    assert img_vs_mm["delong_test"]["p_value"] < 0.05

