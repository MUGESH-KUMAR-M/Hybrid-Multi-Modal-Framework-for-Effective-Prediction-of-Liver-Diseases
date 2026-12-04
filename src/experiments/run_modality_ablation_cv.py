"""
Modality Ablation & Statistical Comparison Across Paired 5-Fold Cross-Validation
================================================================================
Evaluates:
1. Image-Only Baseline (Frozen Pretrained ResNet-18)
2. Tabular-Only Baseline (Clinical Biomarker MLP)
3. Multimodal Baseline (Frozen ResNet-18 + Tabular MLP)
4. Full CMCHT-XAI Architecture (Multimodal Swin-CNN + Transformer)

Protocol:
- Identical 5-Fold Stratified Split: StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
- Evaluated on all N=86 patients (75 Diseased, 11 Normal Controls)
- Inner-validation threshold tuning via Youden's J (Zero test leakage)
- Paired DeLong test for ROC-AUC difference significance
- McNemar's test for paired classification discordance significance
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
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
from src.models.cmcht_model import build_model
from src.experiments.run_cross_validation_cmcht import FullMultimodalDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("modality_ablation_cv")


# ─── 1. ARCHITECTURES ─────────────────────────────────────────────────────────

class ImageOnlyModel(nn.Module):
    """Frozen ImageNet ResNet-18 + Linear projection head."""
    def __init__(self):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT
        backbone = resnet18(weights=weights)
        for p in backbone.parameters():
            p.requires_grad = False
        backbone.fc = nn.Identity()
        self.vision_encoder = backbone
        self.head = nn.Sequential(
            nn.Linear(512, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, image: torch.Tensor, tabular: torch.Tensor = None) -> torch.Tensor:
        v_feat = self.vision_encoder(image)
        return self.head(v_feat)


class TabularOnlyModel(nn.Module):
    """Tabular MLP on 11 standardized clinical serum biomarkers."""
    def __init__(self, num_tabular_features: int = 11):
        super().__init__()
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
        self.head = nn.Linear(32, 1)

    def forward(self, image: torch.Tensor = None, tabular: torch.Tensor = None) -> torch.Tensor:
        t_feat = self.tabular_encoder(tabular)
        return self.head(t_feat)


class MultimodalBaselineModel(nn.Module):
    """Frozen ResNet-18 + Tabular MLP + Concatenation classification head."""
    def __init__(self, num_tabular_features: int = 11):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT
        backbone = resnet18(weights=weights)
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


# ─── 2. STATISTICAL TESTS ──────────────────────────────────────────────────────

def delong_paired_test(y_true: np.ndarray, y_prob_a: np.ndarray, y_prob_b: np.ndarray) -> Tuple[float, float]:
    """
    Computes DeLong's test for comparing two correlated (paired) ROC-AUC scores.
    Returns (z_statistic, p_value).
    """
    y_true = np.asarray(y_true).astype(int)
    pos_mask = (y_true == 1)
    neg_mask = (y_true == 0)

    m = np.sum(pos_mask)  # positive count
    n = np.sum(neg_mask)  # negative count

    if m == 0 or n == 0:
        return float("nan"), float("nan")

    pos_a = y_prob_a[pos_mask]
    neg_a = y_prob_a[neg_mask]
    pos_b = y_prob_b[pos_mask]
    neg_b = y_prob_b[neg_mask]

    auc_a = roc_auc_score(y_true, y_prob_a)
    auc_b = roc_auc_score(y_true, y_prob_b)

    # Structural placement components V10 and V01
    # V10: for each positive i, average comparison with all negatives j
    v10_a = np.mean((pos_a[:, None] > neg_a[None, :]) + 0.5 * (pos_a[:, None] == neg_a[None, :]), axis=1)
    v10_b = np.mean((pos_b[:, None] > neg_b[None, :]) + 0.5 * (pos_b[:, None] == neg_b[None, :]), axis=1)

    # V01: for each negative j, average comparison with all positives i
    v01_a = np.mean((pos_a[:, None] > neg_a[None, :]) + 0.5 * (pos_a[:, None] == neg_a[None, :]), axis=0)
    v01_b = np.mean((pos_b[:, None] > neg_b[None, :]) + 0.5 * (pos_b[:, None] == neg_b[None, :]), axis=0)

    # Covariance matrices
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))

    var_cov = s10 / m + s01 / n
    var_diff = var_cov[0, 0] + var_cov[1, 1] - 2 * var_cov[0, 1]

    if var_diff <= 0:
        return 0.0, 1.0

    z = (auc_a - auc_b) / np.sqrt(var_diff)
    p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(z), float(p_val)


def mcnemar_paired_test(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray) -> Tuple[float, float, Dict]:
    """
    Computes McNemar's test with continuity correction on paired binary classification decisions.
    Returns (chi2_statistic, p_value, contingency_table).
    """
    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)

    # Contingency matrix
    # b: A correct, B incorrect
    # c: A incorrect, B correct
    b = int(np.sum(correct_a & (~correct_b)))
    c = int(np.sum((~correct_a) & correct_b))
    a = int(np.sum(correct_a & correct_b))
    d = int(np.sum((~correct_a) & (~correct_b)))

    contingency = {"both_correct": a, "only_a_correct": b, "only_b_correct": c, "both_incorrect": d}

    if b + c == 0:
        return 0.0, 1.0, contingency

    # McNemar with continuity correction
    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    p_val = 1.0 - stats.chi2.cdf(chi2, df=1)
    return float(chi2), float(p_val), contingency


# ─── 3. FOLD TRAINING ENGINE ──────────────────────────────────────────────────

def train_eval_fold(
    model_cls,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: List[str],
    device: torch.device,
    epochs: int = 20,
    seed: int = 42,
) -> Dict:
    set_seed(seed)

    # 1. Median imputation strictly from train_df
    for c in feature_names:
        med = float(train_df[c].median()) if not np.isnan(train_df[c].median()) else 0.0
        train_df[c] = train_df[c].fillna(med)
        val_df[c] = val_df[c].fillna(med)
        test_df[c] = test_df[c].fillna(med)

    # 2. Standardize strictly from train_df
    scaler = StandardScaler()
    train_df[feature_names] = scaler.fit_transform(train_df[feature_names])
    val_df[feature_names] = scaler.transform(val_df[feature_names])
    test_df[feature_names] = scaler.transform(test_df[feature_names])

    train_ds = FullMultimodalDataset(train_df, feature_names)
    val_ds = FullMultimodalDataset(val_df, feature_names)
    test_ds = FullMultimodalDataset(test_df, feature_names)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    model = model_cls().to(device)

    # Class-weighted BCE loss to handle positive/negative imbalance (75:11)
    n_pos = sum(train_df["detect_label"] == 1)
    n_neg = sum(train_df["detect_label"] == 0)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )

    best_val_loss = float("inf")
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            lbl = batch["detection_label"].float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            logits = model(img, tab)
            loss = criterion(logits, lbl)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                img = batch["image"].to(device)
                tab = batch["tabular"].to(device)
                lbl = batch["detection_label"].float().unsqueeze(1).to(device)
                logits = model(img, tab)
                val_loss += criterion(logits, lbl).item()
                val_batches += 1
        val_loss /= max(val_batches, 1)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())

    # Load best validation checkpoint
    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()

    # Derived validation optimal threshold
    val_probs, val_targets = [], []
    with torch.no_grad():
        for batch in val_loader:
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            probs = torch.sigmoid(model(img, tab)).cpu().numpy().ravel()
            val_probs.extend(probs)
            val_targets.extend(batch["detection_label"].numpy().ravel())

    val_y_true = np.array(val_targets, dtype=int)
    val_y_prob = np.array(val_probs, dtype=float)
    opt_thresh, _ = find_optimal_threshold(val_y_true, val_y_prob, method="youden")

    # Evaluate held-out fold test set
    test_probs, test_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            probs = torch.sigmoid(model(img, tab)).cpu().numpy().ravel()
            test_probs.extend(probs)
            test_targets.extend(batch["detection_label"].numpy().ravel())

    return {
        "val_threshold": float(opt_thresh),
        "test_probs": test_probs,
        "test_targets": test_targets,
    }


def evaluate_cmcht_fold(
    fold_idx: int,
    test_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_names: List[str],
    cfg,
    device: torch.device,
) -> Dict:
    """Load pre-trained CMCHT fold checkpoint and evaluate out-of-fold predictions."""
    ckpt_path = PROJECT_ROOT / "checkpoints" / f"fold_{fold_idx}_best_loss.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"CMCHT checkpoint {ckpt_path} not found.")

    cfg_copy = copy.deepcopy(cfg)
    cfg_copy.data.num_tabular_features = len(feature_names)
    cfg_copy.data.tabular_features = list(feature_names)
    cfg_copy.model.heads.staging.num_classes = 3
    model = build_model(cfg_copy).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()

    val_ds = FullMultimodalDataset(val_df, feature_names)
    test_ds = FullMultimodalDataset(test_df, feature_names)

    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

    val_probs, val_targets = [], []
    with torch.no_grad():
        for batch in val_loader:
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            out = model(img, tab, return_uncertainty=True)
            val_probs.extend(torch.sigmoid(out["detection_logits"]).cpu().numpy().ravel())
            val_targets.extend(batch["detection_label"].numpy().ravel())

    val_y_true = np.array(val_targets, dtype=int)
    val_y_prob = np.array(val_probs, dtype=float)
    opt_thresh, _ = find_optimal_threshold(val_y_true, val_y_prob, method="youden")

    test_probs, test_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            img = batch["image"].to(device)
            tab = batch["tabular"].to(device)
            out = model(img, tab, return_uncertainty=True)
            test_probs.extend(torch.sigmoid(out["detection_logits"]).cpu().numpy().ravel())
            test_targets.extend(batch["detection_label"].numpy().ravel())

    return {
        "val_threshold": float(opt_thresh),
        "test_probs": test_probs,
        "test_targets": test_targets,
    }


# ─── 4. MAIN WORKFLOW ─────────────────────────────────────────────────────────

def run_modality_ablation():
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    device = get_device()

    df_all = pd.read_csv(PROJECT_ROOT / "data" / "archive_unpaired" / "processed" / "nafld_paired.csv")
    feature_names = [
        "Age", "Gender(Female=1,Male=2)", "BMI", "Waist_cm",
        "ALT", "AST", "Glucose", "Cholesterol", "LDL", "HDL", "Triglycerides"
    ]

    print("=" * 80)
    print("MODALITY ABLATION & PAIRED STATISTICAL TESTING ACROSS ALL N=86 PATIENTS")
    print(f"Cohort: N={len(df_all)} (75 Diseased, 11 Normal Controls)")
    print(f"Features ({len(feature_names)}): {feature_names}")
    print("=" * 80)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_configs = {
        "image_only": {"name": "Image-Only (Frozen ResNet-18)", "cls": ImageOnlyModel},
        "tabular_only": {"name": "Tabular-Only (Clinical MLP)", "cls": TabularOnlyModel},
        "multimodal_baseline": {"name": "Multimodal Baseline (ResNet-18 + Tabular MLP)", "cls": MultimodalBaselineModel},
        "cmcht_multimodal": {"name": "CMCHT-XAI (Full Multimodal Transformer)", "cls": None},
    }

    oof_predictions: Dict[str, List[float]] = {k: [] for k in model_configs}
    val_thresholds: Dict[str, List[float]] = {k: [] for k in model_configs}
    oof_ground_truth: List[int] = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(df_all, df_all["detect_label"])):
        logger.info(f"--- Processing Fold {fold + 1}/5 (N_train={len(train_idx)}, N_test={len(test_idx)}) ---")
        
        train_sub_df = df_all.iloc[train_idx].copy().reset_index(drop=True)
        test_df = df_all.iloc[test_idx].copy().reset_index(drop=True)

        # 85/15 inner validation split for threshold tuning
        sub_strat = train_sub_df["detect_label"]
        in_tr_idx, in_val_idx = train_test_split(
            range(len(train_sub_df)), test_size=0.15, random_state=42 + fold, stratify=sub_strat
        )
        in_train_df = train_sub_df.iloc[in_tr_idx].copy().reset_index(drop=True)
        in_val_df = train_sub_df.iloc[in_val_idx].copy().reset_index(drop=True)

        # Run Image-Only
        res_img = train_eval_fold(ImageOnlyModel, in_train_df, in_val_df, test_df, feature_names, device, epochs=20, seed=42 + fold)
        oof_predictions["image_only"].extend(res_img["test_probs"])
        val_thresholds["image_only"].append(res_img["val_threshold"])

        # Run Tabular-Only
        res_tab = train_eval_fold(TabularOnlyModel, in_train_df, in_val_df, test_df, feature_names, device, epochs=20, seed=42 + fold)
        oof_predictions["tabular_only"].extend(res_tab["test_probs"])
        val_thresholds["tabular_only"].append(res_tab["val_threshold"])

        # Run Multimodal Baseline
        res_mm = train_eval_fold(MultimodalBaselineModel, in_train_df, in_val_df, test_df, feature_names, device, epochs=20, seed=42 + fold)
        oof_predictions["multimodal_baseline"].extend(res_mm["test_probs"])
        val_thresholds["multimodal_baseline"].append(res_mm["val_threshold"])

        # Run CMCHT-XAI (Load fold weights)
        res_cmcht = evaluate_cmcht_fold(fold, test_df, in_val_df, feature_names, cfg, device)
        oof_predictions["cmcht_multimodal"].extend(res_cmcht["test_probs"])
        val_thresholds["cmcht_multimodal"].append(res_cmcht["val_threshold"])

        if fold == 0:
            oof_ground_truth.extend(res_img["test_targets"])
        else:
            oof_ground_truth.extend(res_img["test_targets"])

    y_true = np.array(oof_ground_truth, dtype=int)

    # ─── 5. COMPUTE GLOBAL METRICS ─────────────────────────────────────────────
    summary_metrics = {}
    oof_binary_preds = {}

    for k, mcfg in model_configs.items():
        y_prob = np.array(oof_predictions[k], dtype=float)
        med_thresh = float(np.median(val_thresholds[k]))
        y_pred = (y_prob >= med_thresh).astype(int)
        oof_binary_preds[k] = y_pred

        auc = float(roc_auc_score(y_true, y_prob))
        median_ci, ci_low, ci_high = bootstrap_ci(y_true, y_prob, metric_fn=roc_auc_score, n_bootstraps=1000, seed=42)
        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sens = float(tp / max(tp + fn, 1))
        spec = float(tn / max(tn + fp, 1))
        bal_acc = float((sens + spec) / 2.0)
        brier = float(brier_score(y_true, y_prob))

        summary_metrics[k] = {
            "name": mcfg["name"],
            "oof_auc": auc,
            "ci_95": [float(ci_low), float(ci_high)],
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "sensitivity": sens,
            "specificity": spec,
            "f1": f1,
            "brier_score": brier,
            "median_threshold": med_thresh,
            "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        }

    # ─── 6. STATISTICAL HYPOTHESIS TESTING ─────────────────────────────────────
    statistical_tests = {}
    model_keys = list(model_configs.keys())

    for i in range(len(model_keys)):
        for j in range(i + 1, len(model_keys)):
            m_a = model_keys[i]
            m_b = model_keys[j]
            pair_name = f"{m_a}_vs_{m_b}"

            prob_a = np.array(oof_predictions[m_a])
            prob_b = np.array(oof_predictions[m_b])
            pred_a = oof_binary_preds[m_a]
            pred_b = oof_binary_preds[m_b]

            z_delong, p_delong = delong_paired_test(y_true, prob_a, prob_b)
            chi2_mcnemar, p_mcnemar, cont_table = mcnemar_paired_test(y_true, pred_a, pred_b)

            statistical_tests[pair_name] = {
                "model_a": model_configs[m_a]["name"],
                "model_b": model_configs[m_b]["name"],
                "auc_delta": float(summary_metrics[m_a]["oof_auc"] - summary_metrics[m_b]["oof_auc"]),
                "delong_test": {
                    "z_statistic": float(z_delong) if not np.isnan(z_delong) else None,
                    "p_value": float(p_delong) if not np.isnan(p_delong) else None,
                    "significant_p05": bool(p_delong < 0.05) if not np.isnan(p_delong) else False,
                },
                "mcnemar_test": {
                    "chi2_statistic": float(chi2_mcnemar),
                    "p_value": float(p_mcnemar),
                    "significant_p05": bool(p_mcnemar < 0.05),
                    "contingency_table": cont_table,
                },
            }

    # ─── 7. PRINT CONCISE SCIENTIFIC TABLE ─────────────────────────────────────
    print("\n" + "=" * 80)
    print("FINAL PAIRED 5-FOLD CROSS-VALIDATION RESULTS (N=86 PATIENTS)")
    print("=" * 80)
    print(f"{'Model / Modality':<38} | {'AUC [95% CI]':<18} | {'Sens':<6} | {'Spec':<6} | {'Bal Acc':<7} | {'Brier':<6}")
    print("-" * 80)
    for k, m in summary_metrics.items():
        ci_str = f"{m['oof_auc']:.3f} [{m['ci_95'][0]:.3f}-{m['ci_95'][1]:.3f}]"
        print(f"{m['name']:<38} | {ci_str:<18} | {m['sensitivity']:<6.3f} | {m['specificity']:<6.3f} | {m['balanced_accuracy']:<7.3f} | {m['brier_score']:<6.4f}")

    print("\n" + "=" * 80)
    print("STATISTICAL SIGNIFICANCE TESTS (PAIRED DELONG & MCNEMAR)")
    print("=" * 80)
    for pair, t in statistical_tests.items():
        print(f"\nComparison: {t['model_a']} vs {t['model_b']}")
        print(f"  AUC Delta: {t['auc_delta']:+.3f}")
        delong = t["delong_test"]
        print(f"  Paired DeLong Test:  z = {delong['z_statistic']:.3f}, p = {delong['p_value']:.4f} (Significant: {delong['significant_p05']})")
        mcnemar = t["mcnemar_test"]
        print(f"  McNemar Test:        chi2 = {mcnemar['chi2_statistic']:.3f}, p = {mcnemar['p_value']:.4f} (Significant: {mcnemar['significant_p05']})")
        print(f"  Discordant Samples:  Only A Correct: {mcnemar['contingency_table']['only_a_correct']}, Only B Correct: {mcnemar['contingency_table']['only_b_correct']}")

    # ─── 8. SAVE AUDIT JSON ───────────────────────────────────────────────────
    final_output = {
        "n_patients": len(df_all),
        "n_positive": int(np.sum(y_true == 1)),
        "n_negative": int(np.sum(y_true == 0)),
        "models": summary_metrics,
        "statistical_tests": statistical_tests,
        "oof_probabilities": {k: [float(p) for p in oof_predictions[k]] for k in oof_predictions},
        "ground_truth": [int(y) for y in y_true],
    }

    out_file = PROJECT_ROOT / "results" / "experiments" / "modality_ablation_cv_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(final_output, f, indent=2)

    logger.info("Saved modality ablation and statistical tests to %s", out_file)
    return final_output


if __name__ == "__main__":
    run_modality_ablation()
