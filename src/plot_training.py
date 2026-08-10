import json
import matplotlib.pyplot as plt
from pathlib import Path
import os

def plot_training_curves():
    # Load best fold from cv_results
    cv_res_path = Path("results/final/cv_results.json")
    if not cv_res_path.exists():
        print(f"Error: {cv_res_path} does not exist.")
        return
        
    with open(cv_res_path) as f:
        cv_res = json.load(f)
        
    best_fold = cv_res.get("best_fold", 0)
    history_path = Path(f"checkpoints/fold_{best_fold}_history.json")
    
    if not history_path.exists():
        print(f"Error: {history_path} does not exist.")
        return
        
    with open(history_path) as f:
        history = json.load(f)
        
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = history['epoch']
    
    # Panel 1: Train vs Val Loss
    axes[0, 0].plot(epochs, history['train_loss'], label='Train Loss', color='blue')
    axes[0, 0].plot(epochs, history['val_loss'], label='Val Loss', color='orange')
    axes[0, 0].set_title('Training vs Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Panel 2: Staging F1
    stage_f1 = history['stage_f1']
    peak_f1 = max(stage_f1)
    axes[0, 1].plot(epochs, stage_f1, color='green')
    axes[0, 1].axhline(y=peak_f1, color='red', linestyle='--', label=f'Peak F1={peak_f1:.3f}')
    axes[0, 1].set_title('Staging F1 Progression')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('F1 Score (Macro)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Panel 3: Detection Accuracy
    axes[1, 0].plot(epochs, history['det_acc'], color='purple')
    axes[1, 0].set_title('Detection Accuracy per Epoch')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].grid(True)
    
    # Panel 4: Severity MAE
    axes[1, 1].plot(epochs, history['sev_mae'], color='brown')
    axes[1, 1].set_title('Severity MAE per Epoch')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('MAE')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    out_dir = Path("results/final/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    out_file = out_dir / "training_curves.png"
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to {out_file}")

if __name__ == "__main__":
    plot_training_curves()
