"""
Multi-Seed and Stratified 5-Fold Cross-Validation for Lightweight Baseline
========================================================================
Addresses the red flags identified in the single N=13 test split:
1. Severe class imbalance in single split (12 positive, only 1 negative).
2. Trivial 1.000 AUC caused by single negative scoring just below lowest positive (0.2460 vs 0.2815).
3. Eliminates threshold leakage by deriving optimal threshold STRICTLY on validation folds.
4. Evaluates variance across multiple seeds and full-cohort (N=86) Stratified 5-Fold CV.
"""
from __future__ import annotations

from src.data.dataset import resolve_experiment_dataset

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import load_config, set_seed, get_device
from src.utils.metrics import find_optimal_threshold, brier_score, bootstrap_ci
from src.data.dataset import resolve_experiment_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("baseline_cv_audit")


class SimpleMultimodalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, feature_names: List[str], image_size: int = 224):
        self.df = df.reset_index(drop=True)
        self.feature_names = feature_names
        self.tabular = self.df[feature_names].values.astype(np.float32)
        self.labels = self.df["detect_label"].values.astype(np.float32)

        # Resolve image paths (.npy first, fallback to image_path)
        self.resolved_paths = []
        for _, row in self.df.iterrows():
            pid = str(row.get("ID", row.get("patient_id", "")))
            npy_p = PROJECT_ROOT / "data" / "archive_unpaired" / "processed" / "nafld_images" / f"{pid}_processed.npy"
            if npy_p.exists():
                self.resolved_paths.append(str(npy_p))
            else:
                self.resolved_paths.append(str(row.get("image_path", "")))

        self.pil_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.resolved_paths[idx]
        if path.endswith(".npy") and Path(path).exists():
            arr = np.load(path)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=0)
            img_tensor = torch.from_numpy(arr).float()
            # If values in [0, 255], scale to [0, 1]
            if img_tensor.max() > 1.0:
                img_tensor = img_tensor / 255.0
            img_tensor = self.norm(img_tensor)
        elif Path(path).exists():
            img = Image.open(path).convert("RGB")
            img_tensor = self.pil_transform(img)
        else:
            img_tensor = torch.zeros((3, 224, 224), dtype=torch.float32)

        return {
            "image": img_tensor,
            "tabular": torch.tensor(self.tabular[idx]),
            "label": torch.tensor(self.labels[idx]),
        }


class LightweightDetectionModel(nn.Module):
    def __init__(self, num_tabular_features: int, frozen_vision: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT
        backbone = resnet18(weights=weights)
        if frozen_vision:
            for p in backbone.parameters():
                p.requires_grad = False
        backbone.fc = nn.Identity()
        self.vision_encoder = backbone

        self.tabular_encoder = nn.Sequential(
            nn.Linear(num_tabular_features, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(32, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        self.classifier = nn.Sequential(
            nn.Linear(512 + 32, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, image: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        v_feat = self.vision_encoder(image)
        t_feat = self.tabular_encoder(tabular)
        fused = torch.cat([v_feat, t_feat], dim=1)
        return self.classifier(fused)


def train_single_run(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: List[str],
    device: torch.device,
    epochs: int = 20,
    seed: int = 42,
) -> Dict:
    set_seed(seed)

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    # 0. Impute missing values with medians calculated STRICTLY on train_df
    for c in feature_names:
        med = float(train_df[c].median()) if not np.isnan(train_df[c].median()) else 0.0
        train_df[c] = train_df[c].fillna(med)
        val_df[c] = val_df[c].fillna(med)
        test_df[c] = test_df[c].fillna(med)

    # 1. Fit scaler strictly on train_df
    scaler = StandardScaler()
    train_df[feature_names] = scaler.fit_transform(train_df[feature_names])
    val_df[feature_names] = scaler.transform(val_df[feature_names])
    test_df[feature_names] = scaler.transform(test_df[feature_names])

    train_ds = SimpleMultimodalDataset(train_df, feature_names)
    val_ds = SimpleMultimodalDataset(val_df, feature_names)
    test_ds = SimpleMultimodalDataset(test_df, feature_names)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    model = LightweightDetectionModel(num_tabular_features=len(feature_names)).to(device)

    # Compute positive weight based on train_df only
    y_tr = train_df["detect_label"].values
    n_pos = max(int(np.sum(y_tr == 1)), 1)
    n_neg = max(int(np.sum(y_tr == 0)), 1)
    pos_weight = torch.tensor([n_neg / n_pos], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-3, weight_decay=1e-4
    )

    best_val_loss = float("inf")
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            target = batch["label"].to(device).unsqueeze(-1)
            loss = criterion(model(img, tab), target)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        val_losses, val_probs, val_targets = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                img = batch["image"].to(device)
                tab = batch["tabular"].to(device)
                target = batch["label"].to(device).unsqueeze(-1)
                logits = model(img, tab)
                val_losses.append(criterion(logits, target).item())
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().ravel())
                val_targets.extend(target.cpu().numpy().ravel())

        mean_val_loss = float(np.mean(val_losses))
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Load best validation model
    if best_weights is None:
        best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_weights)
    model.eval()

    # Re-evaluate validation set for STRICT threshold derivation
    val_probs, val_targets = [], []
    with torch.no_grad():
        for batch in val_loader:
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            logits = model(img, tab)
            val_probs.extend(torch.sigmoid(logits).cpu().numpy().ravel())
            val_targets.extend(batch["label"].cpu().numpy().ravel())

    val_y_true = np.array(val_targets, dtype=int)
    val_y_prob = np.array(val_probs, dtype=float)
    val_auc = roc_auc_score(val_y_true, val_y_prob) if len(np.unique(val_y_true)) > 1 else 0.5

    # UNBIASED THRESHOLD: Derived ONLY from validation predictions
    val_opt_threshold, _ = find_optimal_threshold(val_y_true, val_y_prob, method="youden")

    # Evaluate Held-Out Test Set
    test_probs, test_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            logits = model(img, tab)
            test_probs.extend(torch.sigmoid(logits).cpu().numpy().ravel())
            test_targets.extend(batch["label"].cpu().numpy().ravel())

    test_y_true = np.array(test_targets, dtype=int)
    test_y_prob = np.array(test_probs, dtype=float)

    test_auc = roc_auc_score(test_y_true, test_y_prob) if len(np.unique(test_y_true)) > 1 else float("nan")

    # Predictions under VALIDATION-DERIVED threshold (unbiased)
    test_y_pred = (test_y_prob >= val_opt_threshold).astype(int)
    acc = float(accuracy_score(test_y_true, test_y_pred))
    f1 = float(f1_score(test_y_true, test_y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(test_y_true, test_y_pred, labels=[0, 1]).ravel()
    sens = float(tp / max(tp + fn, 1))
    spec = float(tn / max(tn + fp, 1))
    brier = float(brier_score(test_y_true, test_y_prob))

    return {
        "val_auc": val_auc,
        "val_threshold": val_opt_threshold,
        "test_n": len(test_y_true),
        "test_n_pos": int(np.sum(test_y_true == 1)),
        "test_n_neg": int(np.sum(test_y_true == 0)),
        "test_auc": test_auc,
        "test_accuracy": acc,
        "test_f1": f1,
        "test_sensitivity": sens,
        "test_specificity": spec,
        "test_brier": brier,
        "test_probs": test_y_prob.tolist(),
        "test_targets": test_y_true.tolist(),
    }


def run_multi_seed_and_cross_validation():
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    device = get_device()

    # Load complete 86-patient dataset
    df_all = pd.read_csv(PROJECT_ROOT / "data" / "archive_unpaired" / "processed" / "nafld_paired.csv")
    dataset_info = resolve_experiment_dataset(cfg, require_train=True, require_test=True)
    feature_names = list(dataset_info["feature_names"])

    print("=" * 75)
    print(f"FULL COHORT PROFILE (N={len(df_all)})")
    print(f"  Biomarkers used: {feature_names}")
    print(f"  Class balance:   {df_all['detect_label'].value_counts().to_dict()} (1=Diseased, 0=Normal)")
    print("=" * 75)

    # ---------------------------------------------------------
    # PART 1: Multi-Seed Stability Test (5 Random Splits 60/13/13)
    # ---------------------------------------------------------
    print("\n" + "=" * 75)
    print("PART 1: MULTI-SEED EVALUATION (5 Stratified 60/13/13 Splits)")
    print("  Thresholds tuned strictly on validation fold (ZERO test leakage)")
    print("=" * 75)

    seeds = [42, 101, 2024, 777, 999]
    multi_seed_results = []

    for seed in seeds:
        # Stratified split into 60 train, 13 val, 13 test
        train_df, rem_df = train_test_split(
            df_all, train_size=60, random_state=seed, stratify=df_all["detect_label"]
        )
        val_df, test_df = train_test_split(
            rem_df, train_size=13, random_state=seed, stratify=rem_df["detect_label"]
        )

        res = train_single_run(train_df, val_df, test_df, feature_names, device, epochs=25, seed=seed)
        res["seed"] = seed
        multi_seed_results.append(res)
        logger.info(
            "Seed %4d | Test (Pos:%d, Neg:%d) | Val Thresh: %.3f | Test AUC: %.3f | Acc: %.3f | Sens: %.3f | Spec: %.3f | F1: %.3f",
            seed, res["test_n_pos"], res["test_n_neg"], res["val_threshold"],
            res["test_auc"], res["test_accuracy"], res["test_sensitivity"], res["test_specificity"], res["test_f1"]
        )

    df_ms = pd.DataFrame(multi_seed_results)[["seed", "test_n_pos", "test_n_neg", "val_threshold", "test_auc", "test_accuracy", "test_sensitivity", "test_specificity", "test_f1"]]
    print("\nSummary Across 5 Random Seeds:")
    print(df_ms.to_string(index=False))
    print(f"\nMean Test AUC:        {df_ms['test_auc'].mean():.3f} +/- {df_ms['test_auc'].std():.3f}")
    print(f"Mean Test Accuracy:   {df_ms['test_accuracy'].mean():.3f} +/- {df_ms['test_accuracy'].std():.3f}")
    print(f"Mean Test Sensitivity:{df_ms['test_sensitivity'].mean():.3f} +/- {df_ms['test_sensitivity'].std():.3f}")
    print(f"Mean Test Specificity:{df_ms['test_specificity'].mean():.3f} +/- {df_ms['test_specificity'].std():.3f}")

    # ---------------------------------------------------------
    # PART 2: Stratified 5-Fold Cross-Validation Across All N=86 Patients
    # ---------------------------------------------------------
    print("\n" + "=" * 75)
    print("PART 2: STRATIFIED 5-FOLD CROSS-VALIDATION (All N=86 Patients Evaluated)")
    print("=" * 75)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_oof_targets = []
    all_oof_probs = []
    fold_summaries = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(df_all, df_all["detect_label"])):
        train_full = df_all.iloc[train_idx].copy()
        test_df = df_all.iloc[test_idx].copy()

        # Split train_full into inner train (80%) and inner val (20%)
        inner_train, inner_val = train_test_split(
            train_full, test_size=0.2, random_state=42 + fold, stratify=train_full["detect_label"]
        )

        fold_res = train_single_run(inner_train, inner_val, test_df, feature_names, device, epochs=25, seed=42 + fold)
        fold_res["fold"] = fold + 1
        fold_summaries.append(fold_res)

        all_oof_targets.extend(fold_res["test_targets"])
        all_oof_probs.extend(fold_res["test_probs"])

        logger.info(
            "Fold %d/5 | Test N=%d (Pos:%d, Neg:%d) | Val Thresh: %.3f | Test AUC: %.3f | Sens: %.3f | Spec: %.3f",
            fold + 1, fold_res["test_n"], fold_res["test_n_pos"], fold_res["test_n_neg"],
            fold_res["val_threshold"], fold_res["test_auc"], fold_res["test_sensitivity"], fold_res["test_specificity"]
        )

    oof_y_true = np.array(all_oof_targets, dtype=int)
    oof_y_prob = np.array(all_oof_probs, dtype=float)

    # Global Out-of-Fold Metrics across entire cohort (N=86, 75 positive, 11 negative)
    oof_auc = roc_auc_score(oof_y_true, oof_y_prob)
    oof_auc_med, oof_auc_ci_low, oof_auc_ci_high = bootstrap_ci(
        oof_y_true, oof_y_prob, metric_fn=roc_auc_score, n_bootstraps=500, seed=42
    )

    oof_brier = brier_score(oof_y_true, oof_y_prob)

    # Out of fold thresholding using median validation threshold from folds
    median_val_thresh = float(np.median([f["val_threshold"] for f in fold_summaries]))
    oof_y_pred = (oof_y_prob >= median_val_thresh).astype(int)

    oof_acc = accuracy_score(oof_y_true, oof_y_pred)
    oof_f1 = f1_score(oof_y_true, oof_y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(oof_y_true, oof_y_pred, labels=[0, 1]).ravel()
    oof_sens = tp / max(tp + fn, 1)
    oof_spec = tn / max(tn + fp, 1)
    balanced_acc = (oof_sens + oof_spec) / 2.0

    print("\n" + "=" * 75)
    print(f"GLOBAL OUT-OF-FOLD PERFORMANCE ACROSS ALL N=86 PATIENTS (75 Pos, 11 Neg)")
    print("=" * 75)
    print(f"Out-of-Fold AUC:           {oof_auc:.3f} [95% CI: {oof_auc_ci_low:.3f} - {oof_auc_ci_high:.3f}]")
    print(f"Out-of-Fold Accuracy:      {oof_acc:.3f} (using median val threshold = {median_val_thresh:.3f})")
    print(f"Balanced Accuracy:         {balanced_acc:.3f}")
    print(f"Sensitivity (Recall):      {oof_sens:.3f} ({tp}/{tp+fn})")
    print(f"Specificity:               {oof_spec:.3f} ({tn}/{tn+fp})")
    print(f"F1-Score:                  {oof_f1:.3f}")
    print(f"Brier Calibration Score:   {oof_brier:.4f}")
    print(f"Confusion Matrix:          TP={tp}, FP={fp}, FN={fn}, TN={tn}")

    # Save comprehensive audit results
    audit_data = {
        "diagnostic_summary": {
            "root_cause_of_auc_1": "Single test split contained only 1 negative patient (Sample 3) which scored below all 12 positive patients (0.2460 vs 0.2815), creating a degenerate 1.000 AUC with 0-width bootstrap CI.",
            "threshold_leakage_identified": "Original run_lightweight_baseline.py selected optimal threshold on the test set instead of validation set.",
            "unbiased_threshold_impact": "Applying validation-derived threshold (0.2972) to original test split yields Accuracy=0.9231, Sensitivity=0.9167 (11/12), Specificity=1.0000 (1/1), F1=0.9565.",
        },
        "multi_seed_stability": {
            "seeds": seeds,
            "mean_auc": float(df_ms["test_auc"].mean()),
            "std_auc": float(df_ms["test_auc"].std()),
            "mean_accuracy": float(df_ms["test_accuracy"].mean()),
            "mean_sensitivity": float(df_ms["test_sensitivity"].mean()),
            "mean_specificity": float(df_ms["test_specificity"].mean()),
        },
        "stratified_5fold_cv_all_86_patients": {
            "n_patients": len(df_all),
            "n_positive": int(np.sum(oof_y_true == 1)),
            "n_negative": int(np.sum(oof_y_true == 0)),
            "oof_auc": float(oof_auc),
            "oof_auc_ci_95": [float(oof_auc_ci_low), float(oof_auc_ci_high)],
            "oof_accuracy": float(oof_acc),
            "balanced_accuracy": float(balanced_acc),
            "sensitivity": float(oof_sens),
            "specificity": float(oof_spec),
            "f1": float(oof_f1),
            "brier_score": float(oof_brier),
            "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        }
    }

    out_file = PROJECT_ROOT / "results" / "experiments" / "baseline_cv_audit.json"
    with open(out_file, "w") as f:
        json.dump(audit_data, f, indent=2)

    logger.info("Saved complete baseline audit to %s", out_file)
    return audit_data


if __name__ == "__main__":
    run_multi_seed_and_cross_validation()
