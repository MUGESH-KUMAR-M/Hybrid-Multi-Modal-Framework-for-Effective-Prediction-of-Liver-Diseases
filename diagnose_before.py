"""Capture BEFORE-fix state for the three bug diagnostics."""
import pandas as pd
import numpy as np
from pathlib import Path

PROC = Path("data/processed")

print("=" * 70)
print("BEFORE-FIX DIAGNOSTICS")
print("=" * 70)

# --- Issue 1: Split verification (class counts per split) ---
print("\n--- Issue 1: SMOTE/Split Verification ---")
datasets = {
    "ILPD": ["ilpd_train.csv", "ilpd_test.csv"],
    "Cirrhosis": ["cirrhosis_train.csv", "cirrhosis_test.csv"],
    "NAFLD": ["nafld_paired_train.csv", "nafld_paired_val.csv", "nafld_paired_test.csv"],
}
for name, files in datasets.items():
    print(f"\n  [{name}]")
    for f in files:
        p = PROC / f
        if not p.exists():
            print(f"    {f}: NOT FOUND")
            continue
        df = pd.read_csv(p)
        print(f"    {f}: {len(df)} rows")
        if "label" in df.columns:
            vc = df["label"].value_counts().sort_index().to_dict()
            print(f"      label distribution: {vc}")
        if "detection_label" in df.columns:
            vc = df["detection_label"].astype(int).value_counts().sort_index().to_dict()
            print(f"      detection_label distribution: {vc}")
        if "staging_label" in df.columns:
            vc = df["staging_label"].astype(int).value_counts().sort_index().to_dict()
            print(f"      staging_label distribution: {vc}")

# --- Issue 2: Cirrhosis detection_label problem ---
print("\n--- Issue 2: Cirrhosis detection_label = 1 for ALL rows ---")
for f in ["cirrhosis_train.csv", "cirrhosis_test.csv"]:
    p = PROC / f
    if not p.exists():
        continue
    df = pd.read_csv(p)
    det_vals = df["detection_label"].astype(int).unique()
    print(f"  {f}: unique detection_label values = {sorted(det_vals)}")
    if len(det_vals) == 1 and det_vals[0] == 1:
        print(f"    *** BUG CONFIRMED: All {len(df)} samples have detection_label=1 ***")

# --- Issue 3: MC-Dropout zero uncertainty ---
print("\n--- Issue 3: MC-Dropout Uncertainty from Last Eval ---")
import json
metrics_path = Path("results/evaluation_metrics.json")
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text())
    unc = metrics.get("uncertainty", {})
    print(f"  mean_detection_uncertainty: {unc.get('mean_detection_uncertainty', 'N/A')}")
    print(f"  n_flagged_for_review: {unc.get('n_flagged_for_review', 'N/A')}")
    print(f"  pct_flagged: {unc.get('pct_flagged', 'N/A')}")
    if unc.get("mean_detection_uncertainty", 1) == 0.0:
        print("    *** BUG CONFIRMED: Uncertainty is exactly 0.0 ***")
else:
    print("  No evaluation_metrics.json found")

print("\n" + "=" * 70)
print("BEFORE-FIX DIAGNOSTICS COMPLETE")
print("=" * 70)
