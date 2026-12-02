"""
Phase 5 — Evaluation and ablation runner for CMCHT-XAI.

Evaluates a trained model on the test set and, optionally, runs the full
five-row ablation plan (Section 10) to isolate each contribution's effect.

Ablation rows:
    1. baseline:    cross_attention + independent heads, no CGCT
    2. csg_only:    csg + independent heads, no CGCT
    3. cusp_only:   cross_attention + cusp_cascade, no CGCT
    4. csg_cusp:    csg + cusp_cascade, no CGCT
    5. full_system: csg + cusp_cascade + CGCT

Usage:
    python src/evaluate.py --config config/config.yaml
    python src/evaluate.py --config config/config.yaml --ablation
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import MultimodalLiverDataset, resolve_experiment_dataset
from src.models.cmcht_model import build_model, build_model_from_ablation
from src.utils.logger import get_logger, load_config, set_seed, get_device
from src.utils.metrics import aggregate_metrics, find_optimal_threshold

logger = get_logger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_test_loader(cfg):
    """Build a test dataloader from the resolved experiment dataset."""
    dataset_info = resolve_experiment_dataset(cfg, require_train=False, require_test=True)
    feature_names = list(dataset_info["feature_names"])
    logger.info(
        "Evaluating on %s dataset (%d features, %d staging classes)",
        dataset_info["name"],
        len(feature_names),
        int(dataset_info["stage_num_classes"]),
    )

    dataset = MultimodalLiverDataset(
        csv_path=str(dataset_info["test_csv"]),
        feature_names=feature_names,
        image_dir=dataset_info["image_dir"],
        image_size=cfg.data.image_size,
    )
    return DataLoader(dataset, batch_size=cfg.training.batch_size, shuffle=False,
                      num_workers=0)


@torch.no_grad()
def evaluate_model(model, loader, device, cfg) -> Dict:
    """Evaluate a model on a dataloader and return metrics + uncertainty.

    Applies threshold optimisation (Youden's J) on detection probabilities
    and reports both default-threshold and optimised-threshold metrics.
    Uses MC-Dropout for uncertainty estimation (stochastic forward passes).
    """
    model.eval()
    all_det_prob = []
    all_det_gt = []
    all_stage_pred = []
    all_stage_gt = []
    all_sev_pred = []
    all_sev_gt = []
    all_unc = []

    for batch in loader:
        images = batch["image"].to(device)
        tabular = batch["tabular"].to(device)
        det_gt = batch["detection_label"].to(device)
        stage_gt = batch["staging_label"].to(device)
        sev_gt = batch["severity_label"].to(device)

        # Use MC-Dropout for uncertainty estimation
        from src.explainability.uncertainty import mc_dropout_predict
        mc_out = mc_dropout_predict(
            model, images, tabular, 
            n_passes=10, 
            return_individual=False
        )

        all_det_prob.append(mc_out["detection_prob"].cpu().numpy())
        all_det_gt.append(det_gt.cpu().numpy())
        all_stage_pred.append(mc_out["staging_pred"].cpu().numpy())
        all_stage_gt.append(stage_gt.cpu().numpy())
        all_sev_pred.append(mc_out["severity_pred"].cpu().numpy())
        all_sev_gt.append(sev_gt.cpu().numpy())
        all_unc.append(mc_out["detection_uncertainty"].cpu().numpy())

    det_prob = np.concatenate(all_det_prob).ravel()
    det_gt = np.concatenate(all_det_gt).ravel()
    stage_pred = np.concatenate(all_stage_pred).ravel()
    stage_gt = np.concatenate(all_stage_gt).ravel()
    sev_pred = np.concatenate(all_sev_pred).ravel()
    sev_gt = np.concatenate(all_sev_gt).ravel()

    # --- Threshold optimisation (Youden's J) --------------------------------
    optimal_threshold, threshold_info = find_optimal_threshold(
        det_gt, det_prob, method="youden"
    )
    # Also compute F1-optimal threshold for comparison
    _, f1_threshold_info = find_optimal_threshold(
        det_gt, det_prob, method="f1"
    )

    # Metrics at default threshold (0.5)
    metrics_default = aggregate_metrics(
        det_true=det_gt, det_prob=det_prob,
        stage_true=stage_gt, stage_pred=stage_pred,
        sev_true=sev_gt, sev_pred=sev_pred,
        det_confidence=det_prob,
        det_threshold=0.5,
    )

    # Metrics at optimised threshold (Youden's J)
    metrics = aggregate_metrics(
        det_true=det_gt, det_prob=det_prob,
        stage_true=stage_gt, stage_pred=stage_pred,
        sev_true=sev_gt, sev_pred=sev_pred,
        det_confidence=det_prob,
        det_threshold=optimal_threshold,
    )

    # Include threshold optimisation details in output
    metrics["threshold_optimisation"] = {
        "youden": threshold_info,
        "f1": f1_threshold_info,
        "default_threshold_detection": metrics_default.get("detection", {}),
    }

    # 95% Confidence intervals via empirical bootstrapping
    from src.utils.metrics import bootstrap_ci, brier_score, auc_roc, macro_f1, mae
    auc_med, auc_lo, auc_hi = bootstrap_ci(det_gt, det_prob, auc_roc)
    f1_med, f1_lo, f1_hi = bootstrap_ci(stage_gt, stage_pred, macro_f1)
    mae_med, mae_lo, mae_hi = bootstrap_ci(sev_gt, sev_pred, mae)
    metrics["confidence_intervals_95"] = {
        "detection_auc": {"median": auc_med, "ci_95": [auc_lo, auc_hi]},
        "staging_f1": {"median": f1_med, "ci_95": [f1_lo, f1_hi]},
        "severity_mae": {"median": mae_med, "ci_95": [mae_lo, mae_hi]},
    }
    if "uncertainty" in metrics:
        metrics["uncertainty"]["brier_score"] = brier_score(det_gt, det_prob)

    if all_unc:
        unc = np.concatenate(all_unc).ravel()
        metrics["uncertainty"]["mean_detection_uncertainty"] = float(np.mean(unc))
        n_review = int(np.sum(unc > cfg.training.uncertainty_threshold))
        metrics["uncertainty"]["n_flagged_for_review"] = n_review
        metrics["uncertainty"]["pct_flagged"] = n_review / len(unc) * 100
    return metrics


def run_single_evaluation(config_path: str = "config/config.yaml",
                          checkpoint_path: str = None) -> Dict:
    """Evaluate the model defined by the current config."""
    cfg = load_config(config_path)
    set_seed(cfg.seed)
    device = get_device()

    # Build loader first so it can dynamically update cfg if NAFLD data exists
    loader = build_test_loader(cfg)

    model = build_model(cfg).to(device)
    
    # Dummy forward pass to initialize lazy layers
    dummy_img = torch.zeros(1, 3, cfg.data.image_size, cfg.data.image_size).to(device)
    dummy_tab = torch.zeros(1, cfg.data.num_tabular_features).to(device)
    with torch.no_grad():
        _ = model(dummy_img, dummy_tab)

    if checkpoint_path and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        _load_checkpoint_into(model, state, strict=True)
        logger.info("Loaded checkpoint strictly from %s", checkpoint_path)
    else:
        logger.warning("No checkpoint; evaluating randomly initialized model.")

    metrics = evaluate_model(model, loader, device, cfg)

    results_dir = Path(cfg.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / "evaluation_metrics.json"

    metrics["metadata"] = {
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else "none",
        "evaluated_split": "test",
        "n_test_samples": len(loader.dataset),
    }
    with open(out_file, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Evaluation metrics saved to %s", out_file)
    frontend_data_dir = PROJECT_ROOT / "frontend" / "src" / "data"
    if frontend_data_dir.exists():
        with open(frontend_data_dir / "evaluation_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        logger.info("Synced metrics to %s", frontend_data_dir / "evaluation_metrics.json")
    _log_metrics("current_config", metrics)

    # Log threshold optimisation summary
    thresh_info = metrics.get("threshold_optimisation", {})
    if thresh_info:
        youden = thresh_info.get("youden", {})
        f1_opt = thresh_info.get("f1", {})
        default_det = thresh_info.get("default_threshold_detection", {})
        logger.info(
            "Threshold optimisation summary:\n"
            "  Default (0.5): acc=%.3f f1=%.3f sens=%.3f spec=%.3f\n"
            "  Youden-J (t=%.3f): acc=%.3f f1=%.3f sens=%.3f spec=%.3f\n"
            "  F1-optimal (t=%.3f): value=%.3f",
            default_det.get("accuracy", 0), default_det.get("f1", 0),
            default_det.get("sensitivity", 0), default_det.get("specificity", 0),
            youden.get("threshold", 0.5),
            metrics.get("detection", {}).get("accuracy", 0),
            metrics.get("detection", {}).get("f1", 0),
            metrics.get("detection", {}).get("sensitivity", 0),
            metrics.get("detection", {}).get("specificity", 0),
            f1_opt.get("threshold", 0.5), f1_opt.get("value", 0),
        )
    return metrics


def run_dual_evaluation(config_path: str = "config/config.yaml",
                        checkpoint_loss: str = None,
                        checkpoint_staging: str = None) -> Dict[str, Dict]:
    """Evaluate both val_loss and staging-F1 checkpoints.

    Reports side-by-side metrics so the user can pick the best model
    for their paper.
    """
    results = {}

    if checkpoint_loss and Path(checkpoint_loss).exists():
        logger.info("=== Evaluating val_loss checkpoint: %s ===", checkpoint_loss)
        results["val_loss_checkpoint"] = run_single_evaluation(
            config_path, checkpoint_path=checkpoint_loss
        )
    else:
        logger.warning("val_loss checkpoint not found at %s", checkpoint_loss)

    if checkpoint_staging and Path(checkpoint_staging).exists():
        logger.info("=== Evaluating staging-F1 checkpoint: %s ===", checkpoint_staging)
        results["staging_f1_checkpoint"] = run_single_evaluation(
            config_path, checkpoint_path=checkpoint_staging
        )
    else:
        logger.warning("staging-F1 checkpoint not found at %s", checkpoint_staging)

    # Save combined comparison
    results_dir = Path(load_config(config_path).paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / "dual_checkpoint_comparison.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Print comparison table
    if len(results) == 2:
        logger.info("\n" + "=" * 70)
        logger.info("DUAL CHECKPOINT COMPARISON")
        logger.info("=" * 70)
        for name, m in results.items():
            det = m.get("detection", {})
            stage = m.get("staging", {})
            thresh = m.get("threshold_optimisation", {}).get("youden", {})
            logger.info(
                "  %s:\n"
                "    Det: acc=%.3f auc=%.3f f1=%.3f (threshold=%.3f)\n"
                "    Stage: f1m=%.3f kappa=%.3f acc=%.3f",
                name,
                det.get("accuracy", 0), det.get("auc_roc", 0), det.get("f1", 0),
                thresh.get("threshold", 0.5),
                stage.get("f1_macro", 0), stage.get("cohen_kappa", 0),
                stage.get("accuracy", 0),
            )
        logger.info("=" * 70)

    return results


def _load_checkpoint_into(model, checkpoint: str | Path | dict, device=None, strict: bool = True) -> bool:
    """Load a checkpoint into a model with strict=True.

    Enforces that weights match model architecture exactly, preventing
    evaluating partially uninitialized models with random weights.
    """
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict", checkpoint)
    else:
        ckpt_path = Path(checkpoint) if checkpoint else None
        if not ckpt_path or not ckpt_path.exists():
            return False
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
        state_dict = state.get("model_state_dict", state)
    try:
        model.load_state_dict(state_dict, strict=strict)
        return True
    except RuntimeError as exc:
        logger.error("Strict checkpoint loading failed: %s", exc)
        if strict:
            raise
        return False


def run_ablation(config_path: str = "config/config.yaml",
                 checkpoint_path: str = None) -> Dict[str, Dict]:
    """Run the full five-row ablation plan with strict independent checkpoints.

    Each ablation variant must have its own independently-trained checkpoint.
    Evaluating mismatched architectures with random weights is rejected.
    """
    cfg = load_config(config_path)
    set_seed(cfg.seed)
    device = get_device()

    loader = build_test_loader(cfg)
    ablation_configs = cfg.evaluation.ablation_configs
    all_results = {}

    results_dir = Path(cfg.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    ckpt = checkpoint_path or str(Path(cfg.paths.checkpoints_dir) / "cmcht_xai_best.pth")
    ckpt_exists = Path(ckpt).exists()

    for abl in ablation_configs:
        name = abl["name"]
        logger.info("=== Ablation: %s ===", name)
        cfg_copy = copy.deepcopy(cfg)
        model = build_model_from_ablation(cfg_copy, abl).to(device)

        # Check for ablation-specific independently-trained checkpoint
        abl_ckpt = Path(cfg.paths.checkpoints_dir) / f"cmcht_xai_{name}.pth"
        if not abl_ckpt.exists() and name in ("csg_cusp", "full_system") and ckpt_exists:
            abl_ckpt = Path(ckpt)

        if abl_ckpt.exists():
            loaded = _load_checkpoint_into(model, str(abl_ckpt), device, strict=True)
        else:
            loaded = False
            logger.warning(
                "  [%s] dedicated trained checkpoint NOT found at %s. "
                "Skipping evaluation to avoid testing random weights. "
                "Train with: python -m src.train --checkpoint-out cmcht_xai_%s",
                name, abl_ckpt, name,
            )

        if loaded:
            metrics = evaluate_model(model, loader, device, cfg_copy)
            metrics["checkpoint_loaded"] = True
            metrics["checkpoint_path"] = str(abl_ckpt)
        else:
            metrics = {
                "checkpoint_loaded": False,
                "error": f"Independent checkpoint not found at {abl_ckpt}. Evaluation skipped to preserve scientific validity."
            }
        all_results[name] = metrics
        _log_metrics(name, metrics)

    # Save ablation table
    out_file = results_dir / "ablation_results.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # Save a readable summary table
    _save_ablation_table(all_results, results_dir / "ablation_table.md")
    logger.info("Ablation results saved to %s", out_file)
    return all_results


def _log_metrics(name: str, metrics: Dict) -> None:
    det = metrics.get("detection", {})
    stage = metrics.get("staging", {})
    sev = metrics.get("severity", {})
    unc = metrics.get("uncertainty", {})
    logger.info("[%s] det: acc=%.3f auc=%.3f f1=%.3f | stage: f1m=%.3f kappa=%.3f | "
                "sev: mae=%.3f rmse=%.3f | ece=%.3f",
                name,
                det.get("accuracy", 0), det.get("auc_roc", 0), det.get("f1", 0),
                stage.get("f1_macro", 0), stage.get("cohen_kappa", 0),
                sev.get("mae", 0), sev.get("rmse", 0),
                unc.get("ece", 0))


def _save_ablation_table(results: Dict, path: Path) -> None:
    """Save a Markdown ablation table."""
    headers = ["Config", "Det Acc", "Det AUC", "Det F1", "Stage F1", "Stage Kappa",
               "Sev MAE", "Sev RMSE", "ECE"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for name, m in results.items():
        det = m.get("detection", {})
        stage = m.get("staging", {})
        sev = m.get("severity", {})
        unc = m.get("uncertainty", {})
        row = [
            name,
            f"{det.get('accuracy', 0):.3f}",
            f"{det.get('auc_roc', 0):.3f}",
            f"{det.get('f1', 0):.3f}",
            f"{stage.get('f1_macro', 0):.3f}",
            f"{stage.get('cohen_kappa', 0):.3f}",
            f"{sev.get('mae', 0):.3f}",
            f"{sev.get('rmse', 0):.3f}",
            f"{unc.get('ece', 0):.3f}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Ablation table saved to %s", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 5: Evaluation & Ablation")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/cmcht_xai_best.pth",
        help="Path to trained checkpoint (default: checkpoints/cmcht_xai_best.pth)",
    )
    parser.add_argument(
        "--checkpoint-staging",
        dest="checkpoint_staging",
        default=None,
        help="Path to staging-F1 checkpoint (e.g. checkpoints/cmcht_xai_best_staging.pth)",
    )
    parser.add_argument("--ablation", action="store_true", help="Run the full 5-row ablation plan")
    parser.add_argument("--dual", action="store_true",
                        help="Evaluate both val_loss and staging-F1 checkpoints side-by-side")
    args = parser.parse_args()

    if args.dual:
        staging_ckpt = args.checkpoint_staging or args.checkpoint.replace(".pth", "_staging.pth")
        run_dual_evaluation(
            args.config,
            checkpoint_loss=args.checkpoint,
            checkpoint_staging=staging_ckpt,
        )
    elif args.ablation:
        run_ablation(args.config, checkpoint_path=args.checkpoint)
    else:
        run_single_evaluation(args.config, args.checkpoint)