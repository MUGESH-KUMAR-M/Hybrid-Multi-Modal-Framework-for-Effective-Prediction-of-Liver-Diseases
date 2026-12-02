"""
Unit tests for HepatoFusion integrated modules.

Covers:
    - Image acquisition-shortcut preprocessing (`fan_bbox`, `crop_fan`, `inner_window`,
      `clean_overlays`, `preprocess_image`).
    - Tabular harmonization & NaN-preserving vocabulary (`build_harmonized_data`).
    - HepatoFusion model family (A0-A7 variants, NaN masking, CORAL, evidential,
      Sinkhorn attention, modality dropout, concept bottleneck).
    - Ordinal & calibration metrics (`qwk_np`, `ece_score`, `all_hepatofusion_metrics`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.harmonization import build_harmonized_data
from src.data.image_preprocessing import (
    clean_overlays,
    crop_fan,
    fan_bbox,
    inner_window,
    overlay_stats,
    preprocess_image,
)
from src.models.hepatofusion import (
    HepatoFusionModel,
    coral_loss,
    decode_predictions,
    evidential_loss,
    focal_loss,
    get_variant_configs,
)
from src.utils.metrics import all_hepatofusion_metrics, ece_score, fix_probs, qwk_np


def test_image_preprocessing_modes():
    """Verify raw, crop, inner, and +clean preprocessing outputs."""
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[20:110, 20:110] = 120
    arr[30, 30] = [255, 255, 255]
    im = Image.fromarray(arr)

    bbox = fan_bbox(im, thr=12, shrink=2)
    assert bbox[2] > bbox[0] and bbox[3] > bbox[1]

    stats = overlay_stats(im)
    assert "overlay_in_fan" in stats and "marked_frac" in stats

    for mode in ("raw", "crop", "inner", "raw+clean", "crop+clean", "inner+clean"):
        out = preprocess_image(im, preproc=mode, size=224)
        assert out.mode == "RGB"
        if mode.startswith(("crop", "inner")):
            assert out.size == (224, 224)

    assert clean_overlays(im).size == im.size
    assert crop_fan(im, size=64).size == (64, 64)
    assert inner_window(im, size=64).size == (64, 64)


def test_harmonized_demo_data():
    """Verify synthetic harmonized data preserves vocabulary and concepts."""
    data = build_harmonized_data(demo_mode=True, seed=42, num_classes=3)
    assert len(data["y"]) == 87
    assert data["num_classes"] == 3
    assert data["X_vocab"].shape[0] == 87
    assert "ilpd" in data["ext"] and "cirrhosis" in data["ext"]
    assert data["concepts"] is not None and data["concepts"].shape == (87, 4)


def test_hepatofusion_variants_forward_and_loss():
    """Verify all A0-A7 variants + ablations run forward/backward with NaN masking."""
    variants = get_variant_configs()
    B, F_dim, T, img_dim, K = 4, 14, 4, 48, 3

    x_tab = torch.randn(B, F_dim)
    x_tab[0, 3] = float("nan")  # missing feature masked out in FTEncoder
    x_img = torch.randn(B, T, img_dim)
    y = torch.tensor([0, 1, 2, 1], dtype=torch.long)
    sev = torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float32)

    for name, vc in variants.items():
        n_concepts = 4 if vc["cbm"] else 0
        model = HepatoFusionModel(
            n_feats=F_dim,
            img_dim=img_dim,
            T=T,
            K=K,
            d=32,
            layers=1,
            fusion=vc["fusion"],
            stage_head=vc["stage_head"],
            cascade=vc["cascade"],
            evid=vc["evid"],
            sinkhorn=vc["sinkhorn"],
            n_concepts=n_concepts,
            p_md=vc["p_md"],
        )
        model.train()
        out = model(x_tab, x_img, y_sev=sev, tf_prob=0.5)
        loss = (
            focal_loss(out["logits"], y)
            if vc["stage_head"] == "ce"
            else coral_loss(out["logits"], y, K)
        )
        if "evidence" in out:
            loss = loss + 0.5 * evidential_loss(out["evidence"], y, K, epoch=1, anneal=10)
        assert not torch.isnan(loss), f"NaN loss in variant {name}"
        loss.backward()

        model.eval()
        with torch.no_grad():
            probs, pred = decode_predictions(model, model(x_tab, x_img))
        assert probs.shape == (B, K)
        assert torch.allclose(probs.sum(1), torch.ones(B), atol=1e-4)
        assert pred.shape == (B,)


def test_hepatofusion_metrics():
    """Verify QWK, ECE, fix_probs, and all_hepatofusion_metrics."""
    y = np.array([0, 1, 2, 1, 0, 2])
    pred = np.array([0, 1, 2, 1, 0, 1])
    probs = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
            [0.2, 0.7, 0.1],
            [0.9, 0.05, 0.05],
            [0.1, 0.5, 0.4],
        ]
    )
    assert 0.5 < qwk_np(y, pred, 3) <= 1.0
    assert 0.0 <= ece_score(probs, y) <= 1.0

    fixed = fix_probs(np.array([[0.7, 0.3], [0.4, 0.6]]), np.array([0, 2]), 3)
    assert fixed.shape == (2, 3)
    assert np.allclose(fixed.sum(1), 1.0)

    metrics = all_hepatofusion_metrics(y, probs, pred, 3)
    for k in ("acc", "macro_f1", "qwk", "mae", "within1", "ece", "brier", "auroc"):
        assert k in metrics
