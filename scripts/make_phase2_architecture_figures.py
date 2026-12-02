"""Phase 2 block diagram (same 5-layer layout as the Phase 1 review slide 16) and Phase 2 flow diagram."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(sys.argv[1])
INK, INK2 = "#191919", "#555555"
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 200})


def rbox(ax, x, y, w, h, txt, fc="white", ec="#444444", fs=8, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.05", fc=fc, ec=ec, lw=1, ls=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")


def layer(ax, y, h, title, fc, ec):
    ax.add_patch(Rectangle((0.15, y), 9.7, h, fc=fc, ec=ec, lw=2))
    ax.text(5, y + h - 0.22, title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK, zorder=10,
            bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec="none"))


def arr(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))


# ---------------------------------------------------------------- Phase 2 block diagram
fig, ax = plt.subplots(figsize=(9, 11)); ax.set_xlim(0, 10); ax.set_ylim(0, 13.2); ax.axis("off")
# 1 input
layer(ax, 10.0, 3.0, "1. Input & Encoding Layer (verified NAFLD data)", "#dbeafe", "#2563eb")
rbox(ax, 0.4, 11.7, 4.4, 0.85, "Routine markers (16)\nage, sex, BMI, waist, ALT, AST, GGT, ALP,\nalbumin, platelets, HbA1c, glucose, lipids", fs=7.5, bold=True)
rbox(ax, 5.3, 11.7, 4.3, 0.85, "B-mode liver ultrasound (optional)\n(CT removed – not used for NAFLD)", fs=7.5, bold=True)
rbox(ax, 0.4, 10.2, 4.4, 1.15, "Tabular branch\nfold-internal imputation + scaling\n→ LR (reference) | CatBoost | TabPFN |\nFT-Transformer / ResMLP", fs=7.3, ls="--")
rbox(ax, 5.3, 10.2, 4.3, 1.15, "Image branch\nliver-sector crop + text removal\n→ frozen DINOv2 ViT-S/14 features\n(vs fine-tuned CNN)", fs=7.3, ls="--")
arr(ax, 2.6, 11.7, 2.6, 11.35); arr(ax, 7.45, 11.7, 7.45, 11.35)
# 2 prediction cascade
layer(ax, 6.7, 3.0, "2. Clinical Cascade Layer (CUSP idea, re-targeted to NAFLD)", "#fef3c7", "#b45309")
rbox(ax, 0.4, 8.2, 2.9, 0.9, "Head A\nNAFLD detection\np(NAFLD)  [CAP ≥ 302]", fs=7.5, bold=True)
rbox(ax, 3.6, 8.2, 2.9, 0.9, "Head B (NAFLD-positive)\nfibrosis triage\np(F≥2), p(F≥3)  [LSM]", fs=7.5, bold=True)
rbox(ax, 6.8, 8.2, 2.8, 0.9, "Head C\nimage steatosis\np(steatosis | image)", fs=7.5, bold=True)
rbox(ax, 0.4, 6.9, 6.1, 0.95, "Comparators computed alongside (never trained): FIB-4 (1.3 / 2.67), NFS, FLI, HSI", fc="#fffbeb", fs=7.5)
rbox(ax, 6.8, 6.9, 2.8, 0.95, "CSG cross-attention fusion:\ndemo only (no validated\npaired data) – N16 if data", fc="#fffbeb", fs=7, ls="--")
arr(ax, 3.3, 8.65, 3.6, 8.65); arr(ax, 2.6, 10.2, 1.85, 9.1); arr(ax, 2.6, 10.2, 5.05, 9.1); arr(ax, 7.45, 10.2, 8.2, 9.1)
# 3 trust
layer(ax, 4.2, 2.2, "3. Trust Layer (replaces MC-Dropout only)", "#dcfce7", "#15803d")
rbox(ax, 0.4, 4.4, 2.9, 1.25, "Calibration\nPlatt / isotonic\nfit on development\nout-of-fold only", fs=7.5)
rbox(ax, 3.6, 4.4, 2.9, 1.25, "Abstention\nτ fixed on development;\nrisk–coverage curve;\nsubgroup coverage ≥ 60 %", fs=7.5)
rbox(ax, 6.8, 4.4, 2.8, 1.25, "Explanation\nSHAP · counterfactuals\n(modifiable markers) ·\nconcepts · Grad-CAM", fs=7.5)
arr(ax, 2.0, 6.9, 1.85, 5.65); arr(ax, 5.0, 6.9, 5.05, 5.65); arr(ax, 8.2, 6.9, 8.2, 5.65)
# 4 risk
layer(ax, 2.2, 1.7, "4. Risk-Context Layer (replaces MELD 'severity')", "#fce7f3", "#be185d")
rbox(ax, 0.4, 2.35, 9.2, 0.85, "Cox / penalised Cox (Olmsted 20 y, NHANES III 26.7 y): 5-year observed rate for similar profiles; "
     "NAFLD → diabetes HR 2.05;\nFIB-4 ≥ 2.67 → CVD death HR 1.52. Shown as context, never as a diagnosis.", fs=7.3)
# 5 output
layer(ax, 0.1, 1.85, "5. Output Layer (API v3 /assess)", "#ede9fe", "#6d28d9")
rbox(ax, 1.0, 0.25, 8.0, 1.25, "p(NAFLD) · p(F≥2) · p(F≥3) – calibrated\nABSTAIN flag + reason  ·  top contributing markers  ·  counterfactual\n"
     "FIB-4 / NFS / FLI for comparison  ·  image result shown separately  ·  risk-context sentence", fs=8, bold=True)
for y1, y2 in ((4.2, 3.9), (2.2, 1.95)): arr(ax, 5, y1, 5, y2)
fig.savefig(OUT / "f13_phase2_block.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- Phase 2 flow diagram
steps = [("1", "Verified data", "registry, SHA-256,\nlicences, NAFLD exclusions"),
         ("2", "Leak-proof labels", "Eddowes cut-offs; drop\nlabel-leaking columns"),
         ("3", "Temporal split", "develop 2017–18;\n2021–23 locked away"),
         ("4", "Pre-registration", "H1–H4 + frozen test\nscript committed"),
         ("5", "Model search", "nested 5×5 CV\n(dev data only)"),
         ("6", "Calibrate + abstain", "Platt/isotonic; τ fixed\non development"),
         ("7", "Freeze & test once", "NHANES 2021–23 +\nWuhan; bootstrap CIs"),
         ("8", "Sensitivity + XAI", "subgroups, MASLD,\nSHAP, counterfactuals"),
         ("9", "Clinical reporting", "API v3 + dashboard,\nmodel card, TRIPOD+AI")]
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")
pos = [(0.2 + i * 2.15, 2.55) for i in range(5)] + [(0.2 + (8 - i) * 2.15, 0.2) for i in range(5, 9)]
for (n, t, sub), (x, y) in zip(steps, pos):
    ax.add_patch(FancyBboxPatch((x, y), 1.9, 1.7, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec="#2563eb", lw=1.4))
    ax.add_patch(plt.Circle((x + 0.95, y + 1.7), 0.2, fc="white", ec=INK, lw=1.2))
    ax.text(x + 0.95, y + 1.7, n, ha="center", va="center", fontsize=9, weight="bold")
    ax.text(x + 0.95, y + 1.18, t, ha="center", va="center", fontsize=8.2, weight="bold", color=INK, wrap=True)
    ax.add_patch(Rectangle((x + 0.1, y + 0.1), 1.7, 0.75, fc="#f1f5f9", ec="none"))
    ax.text(x + 0.95, y + 0.47, sub, ha="center", va="center", fontsize=7.2, color=INK2)
for i in range(4): arr(ax, pos[i][0] + 1.9, 3.4, pos[i + 1][0], 3.4)
arr(ax, pos[4][0] + 0.95, 2.55, pos[5][0] + 0.95, 2.1)
for i in range(5, 8): arr(ax, pos[i][0], 1.05, pos[i + 1][0] + 1.9, 1.05)
fig.savefig(OUT / "f14_phase2_flow.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
print("ok")
