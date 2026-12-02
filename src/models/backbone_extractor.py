"""
Frozen multi-backbone spatial token extractor and disk cache for HepatoFusion.

Integrated from `notebooks/hepatofusion_main.ipynb`:
    - Extracts 4 spatial tokens (N, 4, D) from frozen vision backbones
      (Swin-T, DINOv2, ConvNeXt, ResNet50, MobileNetV3, EfficientNet-B0, RadImageNet, Rad-DINO).
    - Applies `preprocess_image` ('raw', 'crop', 'inner', '+clean') before extraction.
    - Caches features on disk so repeated CV runs are fast and deterministic.
"""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.image_preprocessing import preprocess_image

BACKBONES: Dict[str, Tuple[str, Optional[str]]] = {
    "imagenet_swin": ("swin_tiny_patch4_window7_224", None),
    "imagenet_convnext": ("convnext_tiny", None),
    "dinov2": ("vit_small_patch14_dinov2.lvd142m", None),
    "radimagenet": ("resnet50", None),
    "imagenet_resnet50": ("resnet50", None),
    "mobilenetv3": ("mobilenetv3_large_100", None),
    "efficientnet_b0": ("efficientnet_b0", None),
    "dinov2_base": ("vit_base_patch14_dinov2.lvd142m", None),
    "rad_dino": ("hf:microsoft/rad-dino", None),
}


def synth_img_feats(
    key: str, severity: np.ndarray, T: int = 4, D: int = 48
) -> np.ndarray:
    """Generate deterministic synthetic image tokens for demo/smoke-test runs."""
    N = len(severity)
    rng = np.random.default_rng(zlib.crc32(key.encode()) % (2**32))
    direction = rng.normal(size=(T, D))
    return (
        np.outer(severity - severity.mean(), np.ones(1))[:, :, None]
        * direction[None]
        * 0.8
        + rng.normal(size=(N, T, D))
    ).astype(np.float32)


def _extract_hf_tokens(
    repo: str,
    image_paths: Sequence[Path],
    preproc: str,
    t_out: int = 4,
    batch: int = 16,
    device: str = "cpu",
    inner_window_frac: Tuple[float, float] = (0.5, 0.40),
) -> np.ndarray:
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).eval().to(device)
    outs = []
    with torch.no_grad():
        for i in range(0, len(image_paths), batch):
            ims = [
                preprocess_image(
                    Image.open(p), preproc=preproc, inner_window_frac=inner_window_frac
                )
                for p in image_paths[i : i + batch]
            ]
            h = model(**proc(images=ims, return_tensors="pt").to(device)).last_hidden_state[
                :, 1:
            ]
            outs.append(
                F.adaptive_avg_pool1d(h.transpose(1, 2), t_out).transpose(1, 2).cpu()
            )
    return torch.cat(outs).numpy().astype(np.float32)


def extract_tokens(
    key: str,
    image_paths: Sequence[Path],
    preproc: str = "inner+clean",
    t_out: int = 4,
    batch: int = 16,
    device: str = "cpu",
    radimagenet_weights: Optional[str] = None,
    inner_window_frac: Tuple[float, float] = (0.5, 0.40),
) -> np.ndarray:
    """Extract (N, t_out, D) frozen spatial tokens from a vision backbone."""
    import timm

    name, wpath = BACKBONES[key]
    if key == "radimagenet":
        wpath = radimagenet_weights or wpath
        if not wpath:
            raise FileNotFoundError(
                "radimagenet_weights must be set to a local checkpoint for radimagenet"
            )
    if name.startswith("hf:"):
        return _extract_hf_tokens(
            name[3:],
            image_paths,
            preproc,
            t_out=t_out,
            batch=batch,
            device=device,
            inner_window_frac=inner_window_frac,
        )

    if wpath:
        model = timm.create_model(name, pretrained=False, num_classes=0, global_pool="")
        model.load_state_dict(torch.load(wpath, map_location="cpu"), strict=False)
    else:
        model = timm.create_model(name, pretrained=True, num_classes=0, global_pool="")

    model.eval().to(device)
    tfm = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))

    outs = []
    with torch.no_grad():
        for i in range(0, len(image_paths), batch):
            xb = torch.stack(
                [
                    tfm(
                        preprocess_image(
                            Image.open(p),
                            preproc=preproc,
                            inner_window_frac=inner_window_frac,
                        )
                    )
                    for p in image_paths[i : i + batch]
                ]
            ).to(device)
            f = model.forward_features(xb)
            if f.ndim == 4:
                tok = (
                    f.flatten(1, 2)
                    if f.shape[-1] == model.num_features
                    else f.flatten(2).transpose(1, 2)
                )
            else:
                tok = f[:, getattr(model, "num_prefix_tokens", 0) :]
            outs.append(
                F.adaptive_avg_pool1d(tok.transpose(1, 2), t_out).transpose(1, 2).cpu()
            )
    return torch.cat(outs).numpy().astype(np.float32)


class BackboneTokenCache:
    """In-memory and disk cache for frozen backbone spatial tokens."""

    def __init__(
        self,
        cache_dir: str | Path = "cache/img_feats",
        image_dir: Optional[str | Path] = None,
        image_paths_all: Optional[Sequence[str]] = None,
        keep_idx: Optional[np.ndarray] = None,
        default_preproc: str = "inner+clean",
        inner_window_frac: Tuple[float, float] = (0.5, 0.40),
        radimagenet_weights: Optional[str] = None,
        device: str = "cpu",
        demo_mode: bool = False,
        severity: Optional[np.ndarray] = None,
    ):
        self.cache_dir = Path(cache_dir)
        self.image_dir = Path(image_dir) if image_dir else None
        self.image_paths_all = list(image_paths_all) if image_paths_all is not None else []
        self.keep_idx = keep_idx
        self.default_preproc = default_preproc
        self.inner_window_frac = inner_window_frac
        self.radimagenet_weights = radimagenet_weights
        self.device = device
        self.demo_mode = demo_mode
        self.severity = severity
        self._mem: Dict[Tuple[str, str], np.ndarray] = {}

    def get(self, key: str, preproc: Optional[str] = None) -> np.ndarray:
        preproc = preproc or self.default_preproc
        ck = (key, preproc)
        if ck in self._mem:
            return self._mem[ck]

        if self.demo_mode:
            if self.severity is None:
                raise ValueError("severity array required in demo_mode")
            arr = synth_img_feats(f"{key}_{preproc}", self.severity)
        else:
            fname = (
                f"{key}.npy"
                if preproc == "raw"
                else f"{key}_{preproc.replace('+', '_')}.npy"
            )
            f = self.cache_dir / fname
            if f.exists():
                arr = np.load(f)
            else:
                if self.image_dir is None or not self.image_paths_all:
                    raise ValueError("image_dir and image_paths_all required to extract tokens")
                paths = [self.image_dir / p for p in self.image_paths_all]
                arr = extract_tokens(
                    key,
                    paths,
                    preproc=preproc,
                    device=self.device,
                    radimagenet_weights=self.radimagenet_weights,
                    inner_window_frac=self.inner_window_frac,
                )
                f.parent.mkdir(parents=True, exist_ok=True)
                np.save(f, arr)
            if self.keep_idx is not None:
                arr = arr[self.keep_idx]

        self._mem[ck] = arr
        return arr
