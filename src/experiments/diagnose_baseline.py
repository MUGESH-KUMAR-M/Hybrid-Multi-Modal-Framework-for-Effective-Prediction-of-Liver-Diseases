"""
Diagnostic Script for Lightweight Baseline Model:
Investigating Threshold Leakage, Class Distribution, Per-Sample Predictions,
and 5-Fold Cross-Validation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import load_config, get_device
from src.data.dataset import resolve_experiment_dataset, MultimodalLiverDataset
from src.data.augmentation import build_val_transform
from src.experiments.run_lightweight_baseline import LightweightDetectionModel
from src.utils.metrics import find_optimal_threshold, brier_score, bootstrap_ci
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix

def run_diagnostics():
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    device = get_device()
    dataset_info = resolve_experiment_dataset(cfg, require_train=True, require_test=True)
    feature_names = list(dataset_info["feature_names"])
    val_transform = build_val_transform(cfg.data.image_size)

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

    print("=" * 70)
    print("1. DATASET SPLIT & CLASS DISTRIBUTION AUDIT")
    print("=" * 70)
    train_labels = [train_ds[i]["detection_label"].item() for i in range(len(train_ds))]
    val_labels = [val_ds[i]["detection_label"].item() for i in range(len(val_ds))]
    test_labels = [test_ds[i]["detection_label"].item() for i in range(len(test_ds))]

    print(f"Train (N={len(train_labels)}): {pd.Series(train_labels).value_counts().to_dict()}")
    print(f"Val   (N={len(val_labels)}):   {pd.Series(val_labels).value_counts().to_dict()}")
    print(f"Test  (N={len(test_labels)}):  {pd.Series(test_labels).value_counts().to_dict()}")

    ckpt_path = PROJECT_ROOT / "checkpoints" / "baseline_lightweight_best.pth"
    if not ckpt_path.exists():
        print("ERROR: baseline_lightweight_best.pth not found!")
        return

    model = LightweightDetectionModel(num_tabular_features=len(feature_names)).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    # Validation evaluation
    val_probs, val_targets = [], []
    with torch.no_grad():
        for batch in val_loader:
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            logits = model(img, tab)
            val_probs.extend(torch.sigmoid(logits).cpu().numpy().ravel())
            val_targets.extend(batch["detection_label"].cpu().numpy().ravel())

    val_y_true = np.array(val_targets, dtype=int)
    val_y_prob = np.array(val_probs, dtype=float)
    val_auc = roc_auc_score(val_y_true, val_y_prob) if len(np.unique(val_y_true)) > 1 else 0.5

    # Optimal threshold from VALIDATION SET (zero test contamination)
    val_opt_thresh, val_thresh_info = find_optimal_threshold(val_y_true, val_y_prob, method="youden")

    # Test evaluation
    test_probs, test_targets, test_logits_list = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            logits = model(img, tab)
            test_logits_list.extend(logits.cpu().numpy().ravel())
            test_probs.extend(torch.sigmoid(logits).cpu().numpy().ravel())
            test_targets.extend(batch["detection_label"].cpu().numpy().ravel())

    test_y_true = np.array(test_targets, dtype=int)
    test_y_prob = np.array(test_probs, dtype=float)
    test_y_logits = np.array(test_logits_list, dtype=float)

    # Threshold tuned on TEST (the leaky threshold from earlier)
    test_opt_thresh, _ = find_optimal_threshold(test_y_true, test_y_prob, method="youden")

    print("\n" + "=" * 70)
    print("2. THRESHOLD TUNING COMPARISON")
    print("=" * 70)
    print(f"Validation AUC:                 {val_auc:.4f}")
    print(f"Threshold tuned on VALIDATION:  {val_opt_thresh:.4f}")
    print(f"Threshold tuned on TEST (LEAK): {test_opt_thresh:.4f}")

    print("\n" + "=" * 70)
    print("3. TEST SET PER-SAMPLE PREDICTIONS (N=13)")
    print("=" * 70)
    df_test = pd.DataFrame({
        "Sample": range(len(test_y_true)),
        "True_Label": test_y_true,
        "Logit": np.round(test_y_logits, 4),
        "Sigmoid_Prob": np.round(test_y_prob, 4),
        "Pred_ValThresh": (test_y_prob >= val_opt_thresh).astype(int),
        "Pred_TestThresh": (test_y_prob >= test_opt_thresh).astype(int),
        "Pred_Default_0.5": (test_y_prob >= 0.5).astype(int),
    })
    print(df_test.to_string(index=False))

    print("\n" + "=" * 70)
    print("4. TEST METRICS UNDER DIFFERENT THRESHOLD POLICIES")
    print("=" * 70)
    for policy_name, th in [
        ("Validation-Derived (Unbiased)", val_opt_thresh),
        ("Default 0.50 (Unbiased)", 0.50),
        ("Test-Derived (Leaky)", test_opt_thresh),
    ]:
        pred = (test_y_prob >= th).astype(int)
        acc = accuracy_score(test_y_true, pred)
        f1 = f1_score(test_y_true, pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(test_y_true, pred, labels=[0, 1]).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        print(f"Policy: {policy_name:30s} (Threshold={th:.4f})")
        print(f"  Accuracy: {acc:.4f} | F1: {f1:.4f} | Sens: {sens:.4f} | Spec: {spec:.4f} | TP:{tp} FP:{fp} FN:{fn} TN:{tn}")

    test_auc = roc_auc_score(test_y_true, test_y_prob) if len(np.unique(test_y_true)) > 1 else 0.5
    print(f"\nTest AUC (Threshold-independent ranking metric): {test_auc:.4f}")

if __name__ == "__main__":
    run_diagnostics()
