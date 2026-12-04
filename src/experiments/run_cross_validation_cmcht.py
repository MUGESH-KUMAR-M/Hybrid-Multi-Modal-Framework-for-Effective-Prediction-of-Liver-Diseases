"""
Full CMCHT-XAI Stratified 5-Fold Cross-Validation Across All N=86 Patients
==========================================================================
Applies the IDENTICAL evaluation protocol used for the lightweight baseline:
1. Exact same Stratified 5-Fold split (StratifiedKFold(n_splits=5, shuffle=True, random_state=42)).
2. Complete 86-patient cohort (75 Diseased, 11 Normal Controls).
3. Preprocessing (median imputation + scaling) strictly fit on inner training folds.
4. Decision threshold derived STRICTLY on inner validation folds via Youden's J.
5. All 86 patients evaluated out-of-fold to produce unbiased, apples-to-apples comparison.
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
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
from src.data.dataset import resolve_experiment_dataset
from src.models.cmcht_model import build_model
from src.training.confidence_gated_training import MultiTaskLoss
from src.utils.metrics import find_optimal_threshold, brier_score, bootstrap_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("cmcht_5fold_cv")


class FullMultimodalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, feature_names: List[str], image_size: int = 224):
        self.df = df.reset_index(drop=True)
        self.feature_names = feature_names
        self.tabular = self.df[feature_names].values.astype(np.float32)
        self.det_labels = self.df["detect_label"].values.astype(np.float32)
        self.stage_labels = self.df["staging_label"].values.astype(np.int64)
        self.sev_labels = self.df["severity_label"].values.astype(np.float32)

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
            "detection_label": torch.tensor(self.det_labels[idx]),
            "staging_label": torch.tensor(self.stage_labels[idx]),
            "severity_label": torch.tensor(self.sev_labels[idx]),
        }


def train_cmcht_single_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: List[str],
    cfg,
    device: torch.device,
    epochs: int = 8,
    seed: int = 42,
) -> Dict:
    set_seed(seed)

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    # 0. Impute missing values strictly from train_df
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

    train_ds = FullMultimodalDataset(train_df, feature_names)
    val_ds = FullMultimodalDataset(val_df, feature_names)
    test_ds = FullMultimodalDataset(test_df, feature_names)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

    # Instantiate full CMCHTModel
    cfg_copy = copy.deepcopy(cfg)
    cfg_copy.data.num_tabular_features = len(feature_names)
    cfg_copy.data.tabular_features = list(feature_names)
    cfg_copy.model.heads.staging.num_classes = 3
    model = build_model(cfg_copy).to(device)

    loss_fn = MultiTaskLoss(lambda_consistency=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            det_tgt = batch["detection_label"].to(device)
            stg_tgt = batch["staging_label"].to(device)
            sev_tgt = batch["severity_label"].to(device)

            out = model(img, tab, return_uncertainty=True)
            cons_loss = model.fusion.consistency_loss() if hasattr(model.fusion, "consistency_loss") else None
            losses = loss_fn(out, det_tgt, stg_tgt, sev_tgt, consistency_loss=cons_loss)
            losses["total"].backward()
            optimizer.step()

        # Validation
        model.eval()
        val_losses, val_probs, val_targets = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                img = batch["image"].to(device)
                tab = batch["tabular"].to(device)
                det_tgt = batch["detection_label"].to(device)
                stg_tgt = batch["staging_label"].to(device)
                sev_tgt = batch["severity_label"].to(device)

                out = model(img, tab, return_uncertainty=True)
                cons_loss = model.fusion.consistency_loss() if hasattr(model.fusion, "consistency_loss") else None
                losses = loss_fn(out, det_tgt, stg_tgt, sev_tgt, consistency_loss=cons_loss)
                val_losses.append(losses["total"].item())

                logits = out["detection_logits"]
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().ravel())
                val_targets.extend(det_tgt.cpu().numpy().ravel())

        mean_val_loss = float(np.mean(val_losses))
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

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
            out = model(img, tab, return_uncertainty=True)
            val_probs.extend(torch.sigmoid(out["detection_logits"]).cpu().numpy().ravel())
            val_targets.extend(batch["detection_label"].cpu().numpy().ravel())

    val_y_true = np.array(val_targets, dtype=int)
    val_y_prob = np.array(val_probs, dtype=float)
    val_auc = roc_auc_score(val_y_true, val_y_prob) if len(np.unique(val_y_true)) > 1 else 0.5
    val_opt_thresh, _ = find_optimal_threshold(val_y_true, val_y_prob, method="youden")

    # Evaluate Held-Out Test Set
    test_probs, test_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            out = model(img, tab, return_uncertainty=True)
            test_probs.extend(torch.sigmoid(out["detection_logits"]).cpu().numpy().ravel())
            test_targets.extend(batch["detection_label"].cpu().numpy().ravel())

    test_y_true = np.array(test_targets, dtype=int)
    test_y_prob = np.array(test_probs, dtype=float)
    test_auc = roc_auc_score(test_y_true, test_y_prob) if len(np.unique(test_y_true)) > 1 else float("nan")

    test_y_pred = (test_y_prob >= val_opt_thresh).astype(int)
    acc = float(accuracy_score(test_y_true, test_y_pred))
    f1 = float(f1_score(test_y_true, test_y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(test_y_true, test_y_pred, labels=[0, 1]).ravel()
    sens = float(tp / max(tp + fn, 1))
    spec = float(tn / max(tn + fp, 1))
    brier = float(brier_score(test_y_true, test_y_prob))

    return {
        "val_auc": val_auc,
        "val_threshold": val_opt_thresh,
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


def run_cmcht_cross_validation():
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    device = get_device()

    dataset_info = resolve_experiment_dataset(cfg, require_train=True, require_test=True)
    df_all = pd.read_csv(PROJECT_ROOT / "data" / "archive_unpaired" / "processed" / "nafld_paired.csv")
    feature_names = list(dataset_info["feature_names"])

    print("=" * 75)
    print("RUNNING STRATIFIED 5-FOLD CV FOR FULL CMCHT-XAI (28.5M Parameters)")
    print(f"  Cohort size: N={len(df_all)} (75 Diseased, 11 Normal Controls)")
    print(f"  Biomarkers ({len(feature_names)}): {feature_names}")
    print("=" * 75)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_oof_targets = []
    all_oof_probs = []
    fold_summaries = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(df_all, df_all["detect_label"])):
        train_full = df_all.iloc[train_idx].copy()
        test_df = df_all.iloc[test_idx].copy()

        inner_train, inner_val = train_test_split(
            train_full, test_size=0.2, random_state=42 + fold, stratify=train_full["detect_label"]
        )

        fold_res = train_cmcht_single_fold(
            inner_train, inner_val, test_df, feature_names, cfg, device, epochs=8, seed=42 + fold
        )
        fold_res["fold"] = fold + 1
        fold_summaries.append(fold_res)

        all_oof_targets.extend(fold_res["test_targets"])
        all_oof_probs.extend(fold_res["test_probs"])

        logger.info(
            "CMCHT Fold %d/5 | Test N=%d (Pos:%d, Neg:%d) | Val Thresh: %.3f | Test AUC: %.3f | Sens: %.3f | Spec: %.3f",
            fold + 1, fold_res["test_n"], fold_res["test_n_pos"], fold_res["test_n_neg"],
            fold_res["val_threshold"], fold_res["test_auc"], fold_res["test_sensitivity"], fold_res["test_specificity"]
        )

    oof_y_true = np.array(all_oof_targets, dtype=int)
    oof_y_prob = np.array(all_oof_probs, dtype=float)

    oof_auc = roc_auc_score(oof_y_true, oof_y_prob)
    oof_auc_med, oof_auc_ci_low, oof_auc_ci_high = bootstrap_ci(
        oof_y_true, oof_y_prob, metric_fn=roc_auc_score, n_bootstraps=500, seed=42
    )

    oof_brier = brier_score(oof_y_true, oof_y_prob)
    median_val_thresh = float(np.median([f["val_threshold"] for f in fold_summaries]))
    oof_y_pred = (oof_y_prob >= median_val_thresh).astype(int)

    oof_acc = accuracy_score(oof_y_true, oof_y_pred)
    oof_f1 = f1_score(oof_y_true, oof_y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(oof_y_true, oof_y_pred, labels=[0, 1]).ravel()
    oof_sens = tp / max(tp + fn, 1)
    oof_spec = tn / max(tn + fp, 1)
    balanced_acc = (oof_sens + oof_spec) / 2.0

    print("\n" + "=" * 75)
    print("FULL CMCHT-XAI OUT-OF-FOLD PERFORMANCE ACROSS ALL N=86 PATIENTS")
    print("=" * 75)
    print(f"CMCHT OOF AUC:             {oof_auc:.3f} [95% CI: {oof_auc_ci_low:.3f} - {oof_auc_ci_high:.3f}]")
    print(f"CMCHT OOF Accuracy:        {oof_acc:.3f} (using median val threshold = {median_val_thresh:.3f})")
    print(f"CMCHT Balanced Accuracy:   {balanced_acc:.3f}")
    print(f"CMCHT Sensitivity (Recall):{oof_sens:.3f} ({tp}/{tp+fn})")
    print(f"CMCHT Specificity:         {oof_spec:.3f} ({tn}/{tn+fp})")
    print(f"CMCHT F1-Score:            {oof_f1:.3f}")
    print(f"CMCHT Brier Score:         {oof_brier:.4f}")
    print(f"CMCHT Confusion Matrix:    TP={tp}, FP={fp}, FN={fn}, TN={tn}")

    out_file = PROJECT_ROOT / "results" / "experiments" / "cmcht_cv_results.json"
    cv_data = {
        "architecture": "Full CMCHT-XAI (ResNet-50 + Cross-Attention + Transformer + Multi-Task Heads)",
        "trainable_parameters": 28_500_000,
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
        "median_val_threshold": median_val_thresh,
        "fold_thresholds": [f["val_threshold"] for f in fold_summaries],
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
    }
    with open(out_file, "w") as f:
        json.dump(cv_data, f, indent=2)

    logger.info("Saved CMCHT 5-fold CV results to %s", out_file)
    return cv_data


if __name__ == "__main__":
    run_cmcht_cross_validation()
