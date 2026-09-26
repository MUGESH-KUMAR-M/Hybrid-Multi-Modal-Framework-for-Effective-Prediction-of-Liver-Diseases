"""
Lightweight Detection-Only Baseline Experiment for Small-Cohort (N=60) Regime.
=============================================================================
Compares the full 28.5M-parameter CMCHT-XAI multimodal architecture against a 
principled, low-capacity detection-only baseline:
  - Vision: Pretrained ResNet-18 entirely FROZEN (ImageNet weights, no fine-tuning)
            producing 512-dim pooled embeddings.
  - Tabular: Lightweight 2-layer MLP (11 -> 32 -> 32) with BatchNorm and Dropout(0.3).
  - Fusion: Direct concatenation (32 + 32 = 64).
  - Head: Single-task binary classification head (Linear(64, 1)).
  - Trainable parameters: ~18,000 (~1,500x reduction vs. full model).

Evaluated on the exact same leak-free 60-train / 13-val / 13-test NAFLD cohort.
Logs the complete epoch-by-epoch loss trajectory to empirically isolate overfitting vs. cohort limits.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import MultimodalLiverDataset, resolve_experiment_dataset
from src.data.augmentation import build_val_transform
from src.utils.logger import load_config, set_seed, get_device
from src.utils.metrics import brier_score, bootstrap_ci, find_optimal_threshold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("lightweight_baseline")


class LightweightDetectionModel(nn.Module):
    """
    Lightweight multimodal model with fully-frozen ResNet-18 vision stem and compact MLP.
    Total trainable parameters: ~18,145 (vs. 28,500,000 in CMCHT-XAI).
    """
    def __init__(self, num_tabular_features: int = 11, proj_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        # 1. Vision: Pretrained ResNet-18, 100% frozen
        weights = ResNet18_Weights.DEFAULT
        self.backbone = resnet18(weights=weights)
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.fc = nn.Identity()  # Outputs 512-dim pooled vector

        # Lightweight vision projection
        self.img_proj = nn.Sequential(
            nn.Linear(512, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # 2. Tabular: 2-layer MLP
        self.tab_mlp = nn.Sequential(
            nn.Linear(num_tabular_features, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # 3. Fusion & Head: Concat (64-d) -> Binary Logits (1-d)
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim * 2, 1)
        )

    def forward(self, image: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            img_feat = self.backbone(image)  # (B, 512)
        img_emb = self.img_proj(img_feat)   # (B, 32)
        tab_emb = self.tab_mlp(tabular)     # (B, 32)
        fused = torch.cat([img_emb, tab_emb], dim=-1)  # (B, 64)
        logits = self.classifier(fused)     # (B, 1)
        return logits


def train_and_evaluate_baseline(epochs: int = 30, lr: float = 1e-3, weight_decay: float = 1e-4) -> Dict:
    cfg = load_config("config/config.yaml")
    set_seed(cfg.seed)
    device = get_device()

    dataset_info = resolve_experiment_dataset(cfg, require_train=True, require_test=True)
    feature_names = list(dataset_info["feature_names"])
    val_transform = build_val_transform(cfg.data.image_size)

    # 1. Build Datasets (Identical splits)
    train_ds = MultimodalLiverDataset(
        csv_path=str(dataset_info["train_csv"]),
        feature_names=feature_names,
        image_dir=dataset_info["image_dir"],
        image_size=cfg.data.image_size,
        transform=val_transform,
    )
    val_csv = dataset_info.get("val_csv") or Path(cfg.data.processed_dir) / "nafld_paired_val.csv"
    val_ds = MultimodalLiverDataset(
        csv_path=str(val_csv),
        feature_names=feature_names,
        image_dir=dataset_info["image_dir"],
        image_size=cfg.data.image_size,
        transform=val_transform,
    )
    test_ds = MultimodalLiverDataset(
        csv_path=str(dataset_info["test_csv"]),
        feature_names=feature_names,
        image_dir=dataset_info["image_dir"],
        image_size=cfg.data.image_size,
        transform=val_transform,
    )

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    logger.info("Dataset verified: train=%d, val=%d, test=%d", len(train_ds), len(val_ds), len(test_ds))

    # 2. Build Model & Count Parameters
    model = LightweightDetectionModel(num_tabular_features=len(feature_names)).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    logger.info("=== Model Parameter Breakdown ===")
    logger.info("  Total parameters:     %s", f"{total_params:,}")
    logger.info("  Frozen (ResNet-18):   %s", f"{frozen_params:,}")
    logger.info("  Trainable parameters: %s (vs. 28,500,000 in CMCHT-XAI)", f"{trainable_params:,}")
    logger.info("  Capacity reduction:   %.1fx reduction in trainable weights", 28_500_000 / max(trainable_params, 1))

    # 3. Class-weighted loss
    train_labels = [train_ds[i]["detection_label"].item() for i in range(len(train_ds))]
    n_pos = sum(train_labels)
    n_neg = len(train_labels) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 4. Training Loop & Epoch Trajectory Logging
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "overfitting_gap": [],
        "val_auc": [],
    }

    best_val_loss = float("inf")
    best_model_weights = None
    best_epoch = -1

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        n_train_batches = 0
        for batch in train_loader:
            images = batch["image"].to(device)
            tabular = batch["tabular"].to(device)
            labels = batch["detection_label"].to(device).unsqueeze(-1)

            optimizer.zero_grad()
            logits = model(images, tabular)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()
            n_train_batches += 1

        scheduler.step()
        train_loss = train_loss_total / max(n_train_batches, 1)

        # Validation
        model.eval()
        val_loss_total = 0.0
        n_val_batches = 0
        val_probs, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                tabular = batch["tabular"].to(device)
                labels = batch["detection_label"].to(device).unsqueeze(-1)

                logits = model(images, tabular)
                loss = criterion(logits, labels)
                val_loss_total += loss.item()
                n_val_batches += 1

                probs = torch.sigmoid(logits).cpu().numpy().ravel()
                val_probs.extend(probs)
                val_targets.extend(labels.cpu().numpy().ravel())

        val_loss = val_loss_total / max(n_val_batches, 1)
        gap = val_loss - train_loss

        try:
            val_auc = float(roc_auc_score(val_targets, val_probs)) if len(np.unique(val_targets)) > 1 else 0.5
        except Exception:
            val_auc = 0.5

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["overfitting_gap"].append(round(gap, 4))
        history["val_auc"].append(round(val_auc, 4))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_model_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                "Epoch %2d/%2d | Train Loss: %.4f | Val Loss: %.4f | Gap: %+.4f | Val AUC: %.3f",
                epoch, epochs, train_loss, val_loss, gap, val_auc
            )

    logger.info("Best validation checkpoint found at Epoch %d (Val Loss: %.4f)", best_epoch, best_val_loss)

    # 5. Evaluate Best Checkpoint on Validation Set to Derive Decision Threshold (ZERO Test Leakage)
    model.load_state_dict(best_model_weights)
    Path("checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save(best_model_weights, Path("checkpoints/baseline_lightweight_best.pth"))
    model.eval()

    val_best_probs, val_best_targets = [], []
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            tabular = batch["tabular"].to(device)
            labels = batch["detection_label"].to(device).unsqueeze(-1)
            logits = model(images, tabular)
            val_best_probs.extend(torch.sigmoid(logits).cpu().numpy().ravel())
            val_best_targets.extend(labels.cpu().numpy().ravel())

    val_best_y_true = np.array(val_best_targets, dtype=int)
    val_best_y_prob = np.array(val_best_probs, dtype=float)
    opt_threshold, thresh_info = find_optimal_threshold(val_best_y_true, val_best_y_prob, method="youden")
    logger.info("Optimal threshold derived strictly from VALIDATION set: %.4f (method=%s)", opt_threshold, thresh_info["method"])

    # 6. Evaluate Best Checkpoint on Held-Out Test Set (N=13)
    test_probs, test_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            tabular = batch["tabular"].to(device)
            labels = batch["detection_label"].to(device).unsqueeze(-1)

            logits = model(images, tabular)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            test_probs.extend(probs)
            test_targets.extend(labels.cpu().numpy().ravel())

    y_true = np.array(test_targets, dtype=int)
    y_prob = np.array(test_probs, dtype=float)

    # Calculate Test Metrics
    if len(np.unique(y_true)) > 1:
        test_auc = float(roc_auc_score(y_true, y_prob))
        auc_median, auc_ci_low, auc_ci_high = bootstrap_ci(
            y_true, y_prob, metric_fn=roc_auc_score, n_bootstraps=200, seed=42
        )
    else:
        test_auc = 0.5
        auc_median, auc_ci_low, auc_ci_high = 0.5, 0.5, 0.5

    # Apply validation-derived threshold to test predictions (NO TEST-SET TUNING)
    y_pred_opt = (y_prob >= opt_threshold).astype(int)

    test_acc = float(accuracy_score(y_true, y_pred_opt))
    test_f1 = float(f1_score(y_true, y_pred_opt, zero_division=0))
    test_brier = float(brier_score(y_true, y_prob))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_opt, labels=[0, 1]).ravel()
    sensitivity = float(tp / max(tp + fn, 1))
    specificity = float(tn / max(tn + fp, 1))

    f1_median, f1_ci_low, f1_ci_high = bootstrap_ci(
        y_true, y_pred_opt, metric_fn=f1_score, n_bootstraps=200, seed=42
    )

    logger.info("=== Final Held-Out Test Evaluation (N=13) ===")
    logger.info("  Test AUC:        %.3f [95%% CI: %.3f - %.3f]", test_auc, auc_ci_low, auc_ci_high)
    logger.info("  Test Accuracy:   %.3f (at threshold=%.3f)", test_acc, opt_threshold)
    logger.info("  Sensitivity:     %.3f | Specificity: %.3f", sensitivity, specificity)
    logger.info("  Test F1:         %.3f [95%% CI: %.3f - %.3f]", test_f1, f1_ci_low, f1_ci_high)
    logger.info("  Brier Score:     %.4f", test_brier)

    # 6. Save Artifacts & Update Ablation Results
    results_dir = Path("results/experiments")
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "lightweight_baseline_history.json", "w") as f:
        json.dump(history, f, indent=2)

    ablation_entry = {
        "architecture": "Frozen Pretrained ResNet-18 (512-d) + Tabular MLP (32-d) + Linear Concat Head",
        "total_parameters": total_params,
        "frozen_parameters": frozen_params,
        "trainable_parameters": trainable_params,
        "trainable_param_reduction": f"{28_500_000 / max(trainable_params, 1):.1f}x",
        "epochs": epochs,
        "best_epoch": best_epoch,
        "overfitting_trajectory": {
            "epoch_1": {
                "train_loss": history["train_loss"][0],
                "val_loss": history["val_loss"][0],
                "gap": history["overfitting_gap"][0],
            },
            "best_val_epoch": {
                "epoch": best_epoch,
                "train_loss": history["train_loss"][best_epoch - 1],
                "val_loss": history["val_loss"][best_epoch - 1],
                "gap": history["overfitting_gap"][best_epoch - 1],
            },
            "final_epoch": {
                "train_loss": history["train_loss"][-1],
                "val_loss": history["val_loss"][-1],
                "gap": history["overfitting_gap"][-1],
            },
        },
        "detection": {
            "accuracy": test_acc,
            "auc_roc": test_auc,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "f1": test_f1,
            "brier_score": test_brier,
            "optimal_threshold": opt_threshold,
        },
        "confidence_intervals_95": {
            "detection_auc": {
                "median": auc_median,
                "ci_95": [auc_ci_low, auc_ci_high],
            },
            "detection_f1": {
                "median": f1_median,
                "ci_95": [f1_ci_low, f1_ci_high],
            },
        },
    }

    ablation_path = Path("results/ablation_results.json")
    ablation_data = {}
    if ablation_path.exists():
        try:
            with open(ablation_path) as f:
                ablation_data = json.load(f)
        except Exception:
            ablation_data = {}

    ablation_data["lightweight_frozen_resnet18_baseline"] = ablation_entry
    with open(ablation_path, "w") as f:
        json.dump(ablation_data, f, indent=2)

    logger.info("Updated results/ablation_results.json with lightweight baseline row.")
    return ablation_entry


if __name__ == "__main__":
    train_and_evaluate_baseline(epochs=30)
