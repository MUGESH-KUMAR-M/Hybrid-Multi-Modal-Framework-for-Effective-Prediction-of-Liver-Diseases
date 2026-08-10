"""
Test script to verify MC-Dropout is producing stochastic predictions.
"""
import torch
import numpy as np
from src.utils.logger import load_config, set_seed, get_device
from src.models.cmcht_model import build_model

def test_mc_dropout_variance():
    """Test that MC-Dropout produces variance across stochastic passes."""
    cfg = load_config("config/config.yaml")
    set_seed(cfg.seed)
    device = get_device()

    # Build model (use random weights to test MC-Dropout mechanism)
    model = build_model(cfg).to(device)
    print("Using randomly initialized model to test MC-Dropout mechanism")
    
    # Create dummy input matching the model's expected dimensions
    # Based on config: image_size=224, num_tabular_features=16
    images = torch.randn(4, 3, cfg.data.image_size, cfg.data.image_size).to(device)
    tabular = torch.randn(4, cfg.data.num_tabular_features).to(device)
    
    # Test MC-Dropout with the uncertainty.py function
    from src.explainability.uncertainty import mc_dropout_predict
    
    mc_out = mc_dropout_predict(model, images, tabular, n_passes=10, return_individual=True)
    
    print("=== MC-Dropout Variance Test ===")
    print(f"Batch size: {images.shape[0]}")
    print(f"Number of MC passes: {10}")
    print(f"\nDetection probability per pass (first sample):")
    individual_probs = mc_out["detection_individual"].cpu().numpy()  # (n_passes, B, 1)
    for i in range(10):
        print(f"  Pass {i+1}: {individual_probs[i, 0, 0]:.6f}")
    
    variance = individual_probs[:, 0, 0].var()
    print(f"\nVariance across passes (first sample): {variance:.8f}")
    print(f"Mean detection uncertainty (all samples): {mc_out['detection_uncertainty'].mean().item():.8f}")
    
    # Check if variance is essentially zero
    if variance < 1e-6:
        print("\n⚠️  WARNING: Variance is near zero - MC-Dropout may not be working correctly!")
        print("   Possible causes:")
        print("   - Dropout layers not in forward path")
        print("   - Model in eval mode with dropout disabled")
        print("   - Dropout rate too low")
    else:
        print(f"\n✓ MC-Dropout is producing stochastic predictions (variance = {variance:.6f})")

if __name__ == "__main__":
    test_mc_dropout_variance()
