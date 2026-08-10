import re
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def plot_counterfactuals():
    cf_path = Path("results/explainability/counterfactuals.txt")
    if not cf_path.exists():
        print(f"Error: {cf_path} not found.")
        return
        
    with open(cf_path, "r") as f:
        lines = f.readlines()
        
    # We want to extract original vs CF values for top 4 features: BMI, ALT, AST, Cholesterol
    top_features = ["BMI", "ALT", "AST", "Cholesterol"]
    
    # We will pick the first CF for each sample (up to 3 samples)
    data = []
    
    current_sample = -1
    for line in lines:
        match = re.search(r'Sample (\d+), CF 1:', line)
        if match:
            current_sample = int(match.group(1))
            row_data = {"Sample": f"Patient {current_sample+1}"}
            for feat in top_features:
                # Regex to find: change {feat} from {val1} to {val2}
                feat_match = re.search(rf'change {feat} from ([\d.-]+) to ([\d.-]+)', line)
                if feat_match:
                    orig = float(feat_match.group(1))
                    new_val = float(feat_match.group(2))
                    row_data[feat] = (orig, new_val)
                else:
                    row_data[feat] = None
            data.append(row_data)

    if not data:
        print("No valid counterfactuals parsed.")
        return

    fig, ax = plt.subplots(figsize=(10, 2 + len(data) * 0.8))
    ax.axis('tight')
    ax.axis('off')
    
    col_labels = ["Patient"] + top_features
    cell_text = []
    cell_colors = []
    
    for row in data:
        row_text = [row["Sample"]]
        row_color = ["w"]
        for feat in top_features:
            val = row[feat]
            if val is None:
                row_text.append("-")
                row_color.append("w")
            else:
                orig, new_val = val
                row_text.append(f"{orig:.2f} → {new_val:.2f}")
                if new_val < orig:
                    row_color.append("#d4edda") # light green
                elif new_val > orig:
                    row_color.append("#f8d7da") # light red
                else:
                    row_color.append("w")
        cell_text.append(row_text)
        cell_colors.append(row_color)
        
    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellColours=cell_colors,
        loc='center',
        cellLoc='center'
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.8)
    
    plt.title("Minimal Feature Changes to Flip Prediction from Disease to Healthy", pad=20, fontsize=14, fontweight="bold")
    
    out_dir = Path("results/final/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "counterfactual_example.png"
    
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"Saved counterfactual plot to {out_file}")

if __name__ == "__main__":
    plot_counterfactuals()
