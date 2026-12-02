"""
Evaluation metrics for CMCHT-XAI multi-task liver disease prediction.

Covers:
    - Detection (binary): accuracy, AUC-ROC, sensitivity, specificity, F1
    - Staging (multi-class): macro-F1, Cohen's Kappa, accuracy
    - Severity (regression): MAE, RMSE
    - Uncertainty: Expected Calibration Error (ECE)
    - Threshold optimisation: Youden's J, F1-optimal operating point
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


# ------------------------------------------------------------------------------
# Detection (binary classification)
# ------------------------------------------------------------------------------
def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return float(np.mean(y_true == y_pred))


def auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUC-ROC via the trapezoidal rule on the ROC curve."""
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    if len(np.unique(y_true)) < 2:
        return float("nan")

    desc_idx = np.argsort(-y_score)
    y_sorted = y_true[desc_idx]
    s_sorted = y_score[desc_idx]

    P = float(np.sum(y_sorted == 1))
    N = float(np.sum(y_sorted == 0))
    if P == 0 or N == 0:
        return float("nan")

    tpr_points = [0.0]
    fpr_points = [0.0]
    tp = 0.0
    fp = 0.0
    for i in range(len(y_sorted)):
        if y_sorted[i] == 1:
            tp += 1
        else:
            fp += 1
        tpr_points.append(tp / P)
        fpr_points.append(fp / N)
    tpr_points.append(1.0)
    fpr_points.append(1.0)
    _trapezoid = getattr(np, "trapezoid", np.trapz)
    return float(_trapezoid(tpr_points, fpr_points))


def sensitivity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Recall for the positive class."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    tn = float(np.sum((y_pred == 0) & (y_true == 0)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


# ------------------------------------------------------------------------------
# Staging (multi-class)
# ------------------------------------------------------------------------------
def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    classes = np.unique(np.concatenate([y_true, y_pred]))
    f1s = []
    for c in classes:
        tp = float(np.sum((y_pred == c) & (y_true == c)))
        fp = float(np.sum((y_pred == c) & (y_true != c)))
        fn = float(np.sum((y_pred != c) & (y_true == c)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n = len(y_true)
    po = float(np.mean(y_true == y_pred))

    pe = 0.0
    for c in classes:
        p_true = float(np.sum(y_true == c) / n)
        p_pred = float(np.sum(y_pred == c) / n)
        pe += p_true * p_pred
    return (po - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 0.0


# ------------------------------------------------------------------------------
# Severity (regression)
# ------------------------------------------------------------------------------
def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ------------------------------------------------------------------------------
# Uncertainty / calibration
# ------------------------------------------------------------------------------
def expected_calibration_error(
    y_true: np.ndarray, confidences: np.ndarray, n_bins: int = 10
) -> float:
    """Expected Calibration Error for binary detection confidence."""
    y_true = np.asarray(y_true).ravel()
    confidences = np.asarray(confidences, dtype=float).ravel()
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(y_true[mask] == 1))
        bin_conf = float(np.mean(confidences[mask]))
        ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


# ------------------------------------------------------------------------------
# Threshold optimisation
# ------------------------------------------------------------------------------
def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    method: str = "youden",
) -> Tuple[float, Dict[str, float]]:
    """Find the operating point that maximises Youden's J or F1.

    Args:
        y_true:  Ground-truth binary labels.
        y_prob:  Predicted probabilities.
        method:  ``'youden'`` (tpr − fpr) or ``'f1'``.

    Returns:
        (optimal_threshold, info_dict) where *info_dict* contains
        ``method``, ``threshold``, and the metric value at that point.
    """
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()

    if len(np.unique(y_true)) < 2:
        return 0.5, {"method": method, "threshold": 0.5, "value": float("nan")}

    try:
        from sklearn.metrics import roc_curve as sklearn_roc_curve
        fpr, tpr, thresholds = sklearn_roc_curve(y_true, y_prob)
    except ImportError:
        # Fallback: manual ROC computation
        fpr, tpr, thresholds = _manual_roc_curve(y_true, y_prob)

    if method == "youden":
        j_scores = tpr - fpr
        optimal_idx = int(np.argmax(j_scores))
        value = float(j_scores[optimal_idx])
    elif method == "f1":
        # Compute F1 at each threshold
        f1_scores = []
        for t in thresholds:
            y_pred_t = (y_prob >= t).astype(int)
            f1_scores.append(f1_score(y_true, y_pred_t))
        f1_scores = np.array(f1_scores)
        optimal_idx = int(np.argmax(f1_scores))
        value = float(f1_scores[optimal_idx])
    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'youden' or 'f1'.")

    optimal_threshold = float(thresholds[optimal_idx])
    return optimal_threshold, {
        "method": method,
        "threshold": optimal_threshold,
        "value": value,
    }


def _manual_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lightweight ROC curve when sklearn is unavailable."""
    desc_idx = np.argsort(-y_prob)
    y_sorted = y_true[desc_idx]
    scores_sorted = y_prob[desc_idx]

    P = float(np.sum(y_true == 1))
    N = float(np.sum(y_true == 0))

    thresholds = [scores_sorted[0] + 1.0]  # above max → all negative
    fpr_pts = [0.0]
    tpr_pts = [0.0]
    tp, fp = 0.0, 0.0

    for i in range(len(y_sorted)):
        if y_sorted[i] == 1:
            tp += 1
        else:
            fp += 1
        thresholds.append(scores_sorted[i])
        tpr_pts.append(tp / P if P > 0 else 0.0)
        fpr_pts.append(fp / N if N > 0 else 0.0)

    return np.array(fpr_pts), np.array(tpr_pts), np.array(thresholds)


# ------------------------------------------------------------------------------
# Aggregators
# ------------------------------------------------------------------------------
def detection_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute the full detection metric set from probabilities.

    Args:
        threshold: Decision boundary (default 0.5). Use output from
                   ``find_optimal_threshold`` for optimised operation.
    """
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "auc_roc": auc_roc(y_true, y_prob),
        "sensitivity": sensitivity(y_true, y_pred),
        "specificity": specificity(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "threshold": threshold,
    }


def staging_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "f1_macro": macro_f1(y_true, y_pred),
        "cohen_kappa": cohen_kappa(y_true, y_pred),
        "accuracy": accuracy(y_true, y_pred),
    }


def severity_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
    }


def aggregate_metrics(
    det_true=None, det_prob=None,
    stage_true=None, stage_pred=None,
    sev_true=None, sev_pred=None,
    det_confidence=None,
    det_threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Compute metrics for all three tasks at once.

    Args:
        det_threshold: Decision boundary for detection. Pass the output of
                       ``find_optimal_threshold`` to use the optimised point.
    """
    out: Dict[str, Dict[str, float]] = {}
    if det_true is not None and det_prob is not None:
        out["detection"] = detection_metrics(det_true, det_prob, threshold=det_threshold)
        if det_confidence is not None:
            out["uncertainty"] = {
                "ece": expected_calibration_error(det_true, det_confidence)
            }
    if stage_true is not None and stage_pred is not None:
        out["staging"] = staging_metrics(stage_true, stage_pred)
    if sev_true is not None and sev_pred is not None:
        out["severity"] = severity_metrics(sev_true, sev_pred)
    return out


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared difference between predicted probabilities and actual outcomes."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    return float(np.mean((y_prob - y_true) ** 2))


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute empirical bootstrap confidence interval (median, low_ci, high_ci)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            val = metric_fn(y_true[idx], y_pred[idx])
            if not np.isnan(val):
                scores.append(val)
        except Exception:
            continue
    if len(scores) == 0:
        return float("nan"), float("nan"), float("nan")
    alpha = (1.0 - confidence_level) / 2.0
    low = float(np.percentile(scores, alpha * 100))
    high = float(np.percentile(scores, (1.0 - alpha) * 100))
    median = float(np.median(scores))
    return median, low, high


# ------------------------------------------------------------------------------
# HepatoFusion Ordinal & Calibration Metrics
# ------------------------------------------------------------------------------
def qwk_np(y: np.ndarray, p: np.ndarray, K: int) -> float:
    """Quadratic Weighted Kappa for K ordinal classes."""
    y = np.asarray(y, dtype=int).ravel()
    p = np.asarray(p, dtype=int).ravel()
    O = np.zeros((K, K), dtype=float)
    np.add.at(O, (y, p), 1.0)
    w = (np.arange(K)[:, None] - np.arange(K)[None, :]) ** 2 / max(1, (K - 1) ** 2)
    E = np.outer(np.bincount(y, minlength=K), np.bincount(p, minlength=K)) / max(1, len(y))
    den = float((w * E).sum())
    return float("nan") if den == 0 else float(1.0 - (w * O).sum() / den)


def ece_score(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected Calibration Error across multi-class probability predictions."""
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int).ravel()
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += float(m.mean() * abs(acc[m].mean() - conf[m].mean()))
    return float(e)


def fix_probs(p: np.ndarray, classes: np.ndarray, K: int) -> np.ndarray:
    """Place predict_proba columns into K columns when a class is absent from a fold."""
    out = np.full((len(p), K), 1e-6, dtype=float)
    out[:, list(classes)] = p
    return out / out.sum(1, keepdims=True)


def all_hepatofusion_metrics(
    y: np.ndarray, probs: np.ndarray, pred: np.ndarray, K: int
) -> Dict[str, float]:
    """Compute full HepatoFusion metric suite (QWK, MAE, within-1, acc, macro-F1, AUROC, ECE, Brier)."""
    from sklearn.metrics import f1_score as sk_f1, roc_auc_score as sk_auroc

    y = np.asarray(y, dtype=int).ravel()
    pred = np.asarray(pred, dtype=int).ravel()
    probs = np.asarray(probs, dtype=float)
    out: Dict[str, float] = {
        "acc": float((pred == y).mean()),
        "macro_f1": float(
            sk_f1(y, pred, average="macro", labels=list(range(K)), zero_division=0)
        ),
        "qwk": qwk_np(y, pred, K),
        "mae": float(np.abs(pred - y).mean()),
        "within1": float((np.abs(pred - y) <= 1).mean()),
        "ece": ece_score(probs, y),
        "brier": float(((probs - np.eye(K)[y]) ** 2).sum(1).mean()),
    }
    try:
        out["auroc"] = float(
            sk_auroc(y, probs, multi_class="ovr", labels=list(range(K)))
        )
    except Exception:
        out["auroc"] = float("nan")
    return out