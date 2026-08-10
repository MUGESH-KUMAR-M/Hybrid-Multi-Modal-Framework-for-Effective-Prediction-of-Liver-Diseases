"""
Data augmentation pipelines for CMCHT-XAI.

    - Imaging: Albumentations pipeline (medically-safe transforms for liver ultrasound)
    - Tabular: Online Gaussian noise injection for regularisation

All augmentation happens in the data layer — no model architecture changes.
Ref: arxiv.org/pdf/2501.13193 (ultrasound augmentation best practices)
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    _HAS_ALBUMENTATIONS = True
except ImportError:
    _HAS_ALBUMENTATIONS = False


# ==============================================================================
# Imaging augmentation — Albumentations pipeline
# ==============================================================================

def build_train_transform(
    image_size: int = 224,
    horizontal_flip_p: float = 0.5,
    rotation_limit: int = 15,
    rotation_p: float = 0.5,
    brightness_limit: float = 0.2,
    contrast_limit: float = 0.2,
    brightness_contrast_p: float = 0.5,
    gauss_noise_var_limit: Tuple[float, float] = (10.0, 50.0),
    gauss_noise_p: float = 0.3,
    elastic_alpha: float = 30.0,
    elastic_sigma: float = 5.0,
    elastic_p: float = 0.3,
    grid_distortion_limit: float = 0.1,
    grid_distortion_p: float = 0.2,
) -> Optional["A.Compose"]:
    """Build the training-time imaging augmentation pipeline.

    Tier 1 (always safe for liver ultrasound):
        - Horizontal flip — liver appears on both sides across patients
        - Rotation ±15° — probe angle variation in clinical practice
        - Brightness/contrast jitter — gain settings differ across US machines
        - Gaussian noise — speckle noise simulation
        - Random resized crop — different probe depths and field-of-view

    Tier 2 (selective, require care):
        - Elastic deformation — liver deforms with breathing (small alpha)
        - Grid distortion — transducer pressure variation (low distortion)

    NOT applied (clinically unsafe):
        - Vertical flip — anatomically wrong
        - Heavy rotations > 20° — impossible probe orientations
        - Colour jitter (saturation/hue) — US is greyscale
        - Cutout/CutMix — removes diagnostically critical regions
    """
    if not _HAS_ALBUMENTATIONS:
        return None

    return A.Compose([
        # --- Tier 1: Always safe ---
        A.HorizontalFlip(p=horizontal_flip_p),
        A.Rotate(limit=rotation_limit, p=rotation_p, border_mode=0),
        A.RandomBrightnessContrast(
            brightness_limit=brightness_limit,
            contrast_limit=contrast_limit,
            p=brightness_contrast_p,
        ),
        A.GaussNoise(
            var_limit=gauss_noise_var_limit,
            p=gauss_noise_p,
        ),
        A.RandomResizedCrop(
            height=image_size, width=image_size,
            scale=(0.8, 1.0), ratio=(0.9, 1.1),
            p=0.5,
        ),
        # --- Tier 2: Selective ---
        A.ElasticTransform(
            alpha=elastic_alpha, sigma=elastic_sigma,
            p=elastic_p,
        ),
        A.GridDistortion(
            num_steps=5, distort_limit=grid_distortion_limit,
            p=grid_distortion_p,
        ),
        # --- Final resize + normalisation ---
        A.Resize(height=image_size, width=image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def build_val_transform(image_size: int = 224) -> Optional["A.Compose"]:
    """Build the validation/test-time transform (resize + normalise only)."""
    if not _HAS_ALBUMENTATIONS:
        return None

    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def build_train_transform_from_cfg(cfg) -> Optional["A.Compose"]:
    """Build the training transform from a config object's augmentation section."""
    aug_cfg = getattr(getattr(cfg, "data", None), "augmentation", None)
    img_cfg = getattr(aug_cfg, "imaging", None) if aug_cfg else None
    image_size = int(getattr(cfg.data, "image_size", 224))

    if img_cfg is None or not getattr(img_cfg, "enabled", True):
        return build_val_transform(image_size)

    return build_train_transform(
        image_size=image_size,
        horizontal_flip_p=float(getattr(img_cfg, "horizontal_flip_p", 0.5)),
        rotation_limit=int(getattr(img_cfg, "rotation_limit", 15)),
        rotation_p=float(getattr(img_cfg, "rotation_p", 0.5)),
        brightness_limit=float(getattr(img_cfg, "brightness_limit", 0.2)),
        contrast_limit=float(getattr(img_cfg, "contrast_limit", 0.2)),
        brightness_contrast_p=float(getattr(img_cfg, "brightness_contrast_p", 0.5)),
        gauss_noise_var_limit=tuple(getattr(img_cfg, "gauss_noise_var_limit", [10, 50])),
        gauss_noise_p=float(getattr(img_cfg, "gauss_noise_p", 0.3)),
        elastic_alpha=float(getattr(img_cfg, "elastic_alpha", 30)),
        elastic_sigma=float(getattr(img_cfg, "elastic_sigma", 5)),
        elastic_p=float(getattr(img_cfg, "elastic_p", 0.3)),
        grid_distortion_limit=float(getattr(img_cfg, "grid_distortion_limit", 0.1)),
        grid_distortion_p=float(getattr(img_cfg, "grid_distortion_p", 0.2)),
    )


# ==============================================================================
# Tabular augmentation — online Gaussian noise injection
# ==============================================================================

def add_tabular_gaussian_noise(
    x: np.ndarray,
    noise_factor: float = 0.01,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Add Gaussian noise to numerical tabular features during training.

    Prevents the FT-Transformer from memorising exact blood test values
    and improves generalisation to slightly different lab ranges across
    hospitals.

    Args:
        x: Feature array of shape (n_features,) or (batch, n_features).
        noise_factor: Scale of noise relative to per-feature std.
        rng: Optional numpy random generator for reproducibility.

    Returns:
        Noisy feature array with the same shape.
    """
    if noise_factor <= 0:
        return x
    gen = rng or np.random.default_rng()
    noise = gen.normal(0, noise_factor, x.shape).astype(x.dtype)
    return x + noise
