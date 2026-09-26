"""
Grad-CAM explainability for the imaging pathway of CMCHT-XAI.

Generates localization heatmaps over liver images showing which regions drove
the prediction. Uses Captum's LayerGradCam if available, with a manual
gradient-based fallback so the pipeline always runs.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.utils.logger import get_logger

logger = get_logger(__name__)


class GradCAM:
    """Grad-CAM for the imaging encoder of CMCHT-XAI."""

    def __init__(self, model: torch.nn.Module, target_layer: Optional[torch.nn.Module] = None):
        self.model = model
        self.model.eval()

        # Find a suitable target layer in the imaging encoder
        if target_layer is None:
            target_layer = self._find_target_layer()
        self.target_layer = target_layer

        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self._hooks = []

        if self.target_layer is not None:
            self._register_hooks()

    def _find_target_layer(self) -> Optional[torch.nn.Module]:
        """Find the primary final layer of the imaging encoder with rich spatial representations."""
        encoder = getattr(self.model, "imaging_encoder", None)
        if encoder is None:
            return None

        # 1. Primary: CNN stem's last conv layer (provides high-resolution 56x56 spatial feature maps)
        if hasattr(encoder, "cnn_stem") and encoder.cnn_stem is not None:
            for module in reversed(list(encoder.cnn_stem.modules())):
                if isinstance(module, torch.nn.Conv2d):
                    return module

        # 2. Swin Transformer final stage / block norm
        if hasattr(encoder, "swin") and encoder.swin is not None:
            if hasattr(encoder.swin, "norm") and encoder.swin.norm is not None:
                return encoder.swin.norm
            if hasattr(encoder.swin, "layers") and len(encoder.swin.layers) > 0:
                last_stage = encoder.swin.layers[-1]
                if hasattr(last_stage, "blocks") and len(last_stage.blocks) > 0:
                    return last_stage.blocks[-1].norm2
                return last_stage

        # 3. Global fallback: Any Conv2d layer
        for module in reversed(list(self.model.modules())):
            if isinstance(module, torch.nn.Conv2d):
                return module
        return None

    def _register_hooks(self) -> None:
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def generate(
        self,
        image: torch.Tensor,
        tabular: torch.Tensor,
        task: str = "detection",
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate a dynamic Grad-CAM heatmap for an image driven by prediction gradients.

        Args:
            image: (1, 3, H, W)
            tabular: (1, n_features)
            task: "detection" | "staging" | "severity"
            target_class: for staging, which class to explain.

        Returns:
            cam: (H, W) numpy array in [0, 1].
        """
        if self.target_layer is None:
            logger.warning("No target layer found for Grad-CAM; returning zeros.")
            return np.zeros((image.size(-2), image.size(-1)), dtype=np.float32)

        self.model.eval()
        image = image.clone().requires_grad_(True)

        # Forward pass
        out = self.model(image, tabular)

        # Select the target score based on the model's actual prediction
        if task == "detection":
            det_logits = out["detection_logits"].sum()
            det_prob = float(torch.sigmoid(out["detection_logits"]).item())
            # For healthy / low-risk (det_prob < 0.5 or target_class 0), explain healthy parenchymal architecture (-logits)
            if target_class == 0 or (target_class is None and det_prob < 0.5):
                score = -det_logits
            else:
                score = det_logits
        elif task == "staging":
            if target_class is None:
                target_class = out["staging_logits"].argmax(dim=-1).item()
            score = out["staging_logits"][0, target_class]
        else:
            score = out["severity_pred"].sum()

        # Backward pass
        self.model.zero_grad()
        score.backward(retain_graph=False)

        if self.gradients is None or self.activations is None:
            logger.warning("Grad-CAM gradients/activations not captured; returning zeros.")
            return np.zeros((image.size(-2), image.size(-1)), dtype=np.float32)

        A = self.activations
        G = self.gradients

        # Handle Swin Transformer tokens: (B, N, C) -> (B, C, H', W')
        if A.ndim == 3:
            import math
            B, N, C = A.shape
            H_feat = int(math.isqrt(N))
            W_feat = N // H_feat
            A = A.view(B, H_feat, W_feat, C).permute(0, 3, 1, 2)
            G = G.view(B, H_feat, W_feat, C).permute(0, 3, 1, 2)
        elif A.ndim == 4 and A.shape[-1] > A.shape[1]:
            # Channel-last: (B, H, W, C) -> (B, C, H, W)
            A = A.permute(0, 3, 1, 2)
            G = G.permute(0, 3, 1, 2)

        # Compute Grad-CAM++ weights with positive gradients
        grad2 = G ** 2
        grad3 = G ** 3
        denom = 2 * grad2 + (A * grad3).sum(dim=(2, 3), keepdim=True) + 1e-7
        alpha = grad2 / denom
        weights = (alpha * F.relu(G)).sum(dim=(2, 3), keepdim=True)

        # Spatial attention map
        cam_raw = (weights * A).sum(dim=1, keepdim=True)
        cam_raw = F.relu(cam_raw)
        
        # Store low-res spatial token grid (e.g. 7x7) for 3D projection
        raw_grid = cam_raw.squeeze().detach().cpu().numpy()
        raw_min, raw_max = float(raw_grid.min()), float(raw_grid.max())
        if raw_max - raw_min > 1e-8:
            self.last_cam_grid = ((raw_grid - raw_min) / (raw_max - raw_min)).tolist()
        else:
            self.last_cam_grid = raw_grid.tolist()

        cam = F.interpolate(
            cam_raw,
            size=(image.size(-2), image.size(-1)),
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize to [0, 1]
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        return cam.astype(np.float32)

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks = []


def overlay_cam_on_image(image: np.ndarray, cam: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Overlay a Grad-CAM heatmap on an image. Returns RGB uint8 array."""
    try:
        import cv2

        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[0] in (1, 3):
            image = np.transpose(image, (1, 2, 0))
        image = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)

        heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        # cv2.applyColorMap returns BGR; convert to RGB for proper image alignment and overlay
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        return overlay
    except Exception:
        # Fallback without cv2
        if image.ndim == 3 and image.shape[0] in (1, 3):
            image = np.transpose(image, (1, 2, 0))
        return ((image * 0.5 + cam[..., None] * 0.5) * 255).astype(np.uint8)


def generate_gradcam_for_sample(
    model: torch.nn.Module,
    image: torch.Tensor,
    tabular: torch.Tensor,
    task: str = "detection",
    save_path: Optional[str] = None,
) -> np.ndarray:
    """Convenience: generate + optionally save a Grad-CAM overlay for one sample."""
    gradcam = GradCAM(model)
    try:
        cam = gradcam.generate(image, tabular, task=task)
        img_np = image.squeeze(0).detach().cpu().numpy()
        overlay = overlay_cam_on_image(img_np, cam)
        if save_path:
            try:
                import matplotlib.pyplot as plt
                plt.imsave(save_path, overlay)
                logger.info("Grad-CAM overlay saved to %s", save_path)
            except Exception as exc:
                logger.warning("Could not save Grad-CAM image: %s", exc)
        return cam
    finally:
        gradcam.remove_hooks()


def generate_gradcam_with_overlay_and_grid(
    model: torch.nn.Module,
    image: torch.Tensor,
    tabular: torch.Tensor,
    task: str = "detection",
    target_class: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, list[list[float]]]:
    """
    Generate dynamic Grad-CAM heatmap, RGB overlay, and spatial token grid for one sample.

    Returns:
        cam: (H, W) float32 in [0, 1]
        overlay: (H, W, 3) uint8 RGB image
        cam_grid: 2D list of spatial activation tokens (e.g. 7x7) for 3D projection
    """
    gradcam = GradCAM(model)
    try:
        cam = gradcam.generate(image, tabular, task=task, target_class=target_class)
        img_np = image.squeeze(0).detach().cpu().numpy()
        overlay = overlay_cam_on_image(img_np, cam)
        cam_grid = getattr(gradcam, "last_cam_grid", None)
        if cam_grid is None:
            # Fallback to downsampling cam to 7x7
            import cv2
            cam_small = cv2.resize(cam, (7, 7), interpolation=cv2.INTER_AREA)
            cam_grid = cam_small.tolist()
        return cam, overlay, cam_grid
    finally:
        gradcam.remove_hooks()