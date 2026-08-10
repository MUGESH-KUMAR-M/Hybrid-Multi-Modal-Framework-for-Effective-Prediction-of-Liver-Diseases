import os
import sys
import time
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Subset, DataLoader

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import load_config, set_seed, get_device
from src.data.dataset import MultimodalLiverDataset, resolve_experiment_dataset
from src.data.augmentation import build_train_transform_from_cfg, build_val_transform
from src.models.cmcht_model import build_model
from src.training.confidence_gated_training import build_loss

class BaselineModel(nn.Module):
    def __init__(self, base_model, baseline_type):
        super().__init__()
        self.base_model = base_model
        self.baseline_type = baseline_type

    def forward(self, image, tabular, detection_gt=None, staging_gt=None, self_prob_dict=None, return_uncertainty=False):
        sensitivity_zeros = torch.zeros(image.size(0), tabular.size(1), device=image.device)
        if self.baseline_type == "Tabular_Only":
            tabular_emb = self.base_model.tabular_encoder(tabular)
            fused = torch.cat([torch.zeros_like(tabular_emb), tabular_emb], dim=-1)
            out = self.base_model.heads(fused, sensitivity=sensitivity_zeros)
            return out
            
        elif self.baseline_type == "Imaging_Only":
            image_emb = self.base_model.imaging_encoder(image)
            fused = torch.cat([image_emb, torch.zeros_like(image_emb)], dim=-1)
            out = self.base_model.heads(fused, sensitivity=sensitivity_zeros)
            return out
            
        elif self.baseline_type == "Simple_Concat":
            image_emb = self.base_model.imaging_encoder(image)
            tabular_emb = self.base_model.tabular_encoder(tabular)
            fused = torch.cat([image_emb, tabular_emb], dim=-1)
            out = self.base_model.heads(fused, sensitivity=sensitivity_zeros)
            return out
            
        elif self.baseline_type == "Single_Task":
            # Use normal forward but we only care about detection_logits
            out = self.base_model(image, tabular, return_uncertainty=return_uncertainty)
            # mock others so loss doesn't crash if we use it, but we use special loss
            out["staging_logits"] = torch.zeros(image.size(0), self.base_model.heads.staging.out_dim, device=image.device)
            out["severity_pred"] = torch.zeros(image.size(0), 1, device=image.device)
            return out

def get_params_m(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

def run_baselines():
    cfg = load_config("config/config.yaml")
    set_seed(cfg.seed)
    device = get_device()
    
    dataset_info = resolve_experiment_dataset(cfg, require_train=True, require_test=True)
    feature_names = list(dataset_info["feature_names"])
    
    train_transform = build_train_transform_from_cfg(cfg)
    val_transform = build_val_transform(cfg.data.image_size)
    
    full_train_ds_for_train = MultimodalLiverDataset(
        csv_path=str(dataset_info["train_csv"]),
        feature_names=feature_names,
        image_dir=dataset_info["image_dir"],
        image_size=cfg.data.image_size,
        transform=train_transform,
    )
    full_train_ds_for_val = MultimodalLiverDataset(
        csv_path=str(dataset_info["train_csv"]),
        feature_names=feature_names,
        image_dir=dataset_info["image_dir"],
        image_size=cfg.data.image_size,
        transform=val_transform,
    )
    
    # Load test set for inference timing
    test_ds = MultimodalLiverDataset(
        csv_path=str(dataset_info["test_csv"]),
        feature_names=feature_names,
        image_dir=dataset_info["image_dir"],
        image_size=cfg.data.image_size,
        transform=val_transform,
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    df = pd.read_csv(dataset_info["train_csv"])
    y_stage = df["staging_label"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(len(y_stage)), y_stage))
    
    baselines = [
        "Tabular_Only", 
        "Imaging_Only", 
        "Simple_Concat", 
        "Single_Task"
    ]
    
    results = []
    
    for b_idx, baseline in enumerate(baselines):
        print(f"\n{'='*40}\nRunning Baseline: {baseline}\n{'='*40}")
        
        b_aucs = []
        b_f1s = []
        b_maes = []
        
        cfg.training.epochs = 50
        
        for fold, (train_idx, val_idx) in enumerate(splits):
            print(f" Fold {fold}...")
            train_sub = Subset(full_train_ds_for_train, train_idx)
            val_sub = Subset(full_train_ds_for_val, val_idx)
            
            train_loader = DataLoader(train_sub, batch_size=cfg.training.batch_size, shuffle=True)
            val_loader = DataLoader(val_sub, batch_size=cfg.training.batch_size, shuffle=False)
            
            base_model = build_model(cfg)
            model = BaselineModel(base_model, baseline).to(device)
            
            loss_fn = build_loss(cfg).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)
            
            best_f1 = 0.0
            best_auc = 0.0
            best_mae = 999.0
            
            for epoch in range(cfg.training.epochs):
                model.train()
                for batch in train_loader:
                    images = batch["image"].to(device)
                    tabular = batch["tabular"].to(device)
                    det_gt = batch["detection_label"].to(device)
                    stage_gt = batch["staging_label"].to(device)
                    sev_gt = batch["severity_label"].to(device)
                    
                    out = model(images, tabular)
                    
                    if baseline == "Single_Task":
                        # custom loss just for detection
                        loss = nn.BCEWithLogitsLoss()(out["detection_logits"].view(-1), det_gt)
                    else:
                        losses = loss_fn(out, det_gt, stage_gt, sev_gt)
                        loss = losses["total"]
                        
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                
                # val
                model.eval()
                all_det = []
                all_det_gt = []
                all_stage_pred = []
                all_stage_gt = []
                all_sev_pred = []
                all_sev_gt = []
                with torch.no_grad():
                    for batch in val_loader:
                        images = batch["image"].to(device)
                        tabular = batch["tabular"].to(device)
                        det_gt = batch["detection_label"].to(device)
                        stage_gt = batch["staging_label"].to(device)
                        sev_gt = batch["severity_label"].to(device)
                        out = model(images, tabular)
                        
                        all_det.append(torch.sigmoid(out["detection_logits"]).cpu().numpy())
                        all_det_gt.append(det_gt.cpu().numpy())
                        if baseline != "Single_Task":
                            all_stage_pred.append(out["staging_logits"].argmax(-1).cpu().numpy())
                            all_stage_gt.append(stage_gt.cpu().numpy())
                            all_sev_pred.append(out["severity_pred"].cpu().numpy())
                            all_sev_gt.append(sev_gt.cpu().numpy())
                
                det_prob = np.concatenate(all_det).ravel()
                det_gt = np.concatenate(all_det_gt).ravel()
                
                from sklearn.metrics import roc_auc_score, f1_score, mean_absolute_error
                try:
                    auc = roc_auc_score(det_gt, det_prob)
                except:
                    auc = 0.5
                if auc > best_auc: best_auc = auc
                
                if baseline != "Single_Task":
                    stage_pred = np.concatenate(all_stage_pred).ravel()
                    stage_gt = np.concatenate(all_stage_gt).ravel()
                    sev_pred = np.concatenate(all_sev_pred).ravel()
                    sev_gt = np.concatenate(all_sev_gt).ravel()
                    
                    f1 = f1_score(stage_gt, stage_pred, average="macro")
                    mae = mean_absolute_error(sev_gt, sev_pred)
                    if f1 > best_f1: best_f1 = f1
                    if mae < best_mae: best_mae = mae
                
            b_aucs.append(best_auc)
            if baseline != "Single_Task":
                b_f1s.append(best_f1)
                b_maes.append(best_mae)
                
        # Inference time on test set
        model.eval()
        start = time.time()
        with torch.no_grad():
            for batch in test_loader:
                _ = model(batch["image"].to(device), batch["tabular"].to(device))
        end = time.time()
        inf_ms = ((end - start) / len(test_loader)) * 1000
        params_m = get_params_m(model)
        
        results.append({
            "Model": baseline,
            "Detection_AUC": f"{np.mean(b_aucs):.3f}",
            "Staging_F1": f"{np.mean(b_f1s):.3f}" if baseline != "Single_Task" else "-",
            "Severity_MAE": f"{np.mean(b_maes):.3f}" if baseline != "Single_Task" else "-",
            "Inference_ms": f"{inf_ms:.2f}",
            "Parameters_M": f"{params_m:.2f}"
        })
        
        # Save incrementally
        df_res = pd.DataFrame(results)
        df_res.to_csv("results/final/baselines_comparison.csv", index=False)
        print(f"Incremental save for {baseline} complete.")
    
    # Wait until CMCHT_XAI is available from CV
    cv_res_path = Path("results/final/cv_results.json")
    while not cv_res_path.exists():
        print("Waiting for CMCHT_XAI cv_results.json...")
        time.sleep(10)
        
    with open(cv_res_path) as f:
        cv_res = json.load(f)
    
    cmcht_model = build_model(cfg).to(device)
    start = time.time()
    with torch.no_grad():
        for batch in test_loader:
            _ = cmcht_model(batch["image"].to(device), batch["tabular"].to(device))
    end = time.time()
    inf_ms_cmcht = ((end - start) / len(test_loader)) * 1000
    params_cmcht = get_params_m(cmcht_model)
    
    results.append({
        "Model": "CMCHT_XAI",
        "Detection_AUC": cv_res["mean_std"]["detection_auc"].split()[0], # Get mean
        "Staging_F1": cv_res["mean_std"]["staging_f1"].split()[0],
        "Severity_MAE": cv_res["mean_std"]["severity_mae"].split()[0],
        "Inference_ms": f"{inf_ms_cmcht:.2f}",
        "Parameters_M": f"{params_cmcht:.2f}"
    })
    
    df_res = pd.DataFrame(results)
    df_res.to_csv("results/final/baselines_comparison.csv", index=False)
    print("Saved results/final/baselines_comparison.csv")

if __name__ == "__main__":
    run_baselines()
