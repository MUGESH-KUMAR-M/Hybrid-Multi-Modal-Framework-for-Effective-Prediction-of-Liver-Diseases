"""Figures for the Phase 2 document. All numbers are copied from results/external/baselines.md (2026-12-02)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path("/mnt/d/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig)


# ---------------------------------------------------------------- F1 architecture
def box(ax, x, y, w, h, text, fc, ec, bold=False, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            weight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))


fig, ax = plt.subplots(figsize=(10, 5.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
box(ax, 0.1, 3.6, 2.1, 1.6, "Routine markers\nage, sex, BMI, waist,\nALT, AST, GGT, ALP,\nalbumin, platelets,\nHbA1c, glucose, lipids", "#eef4fd", BLUE)
box(ax, 0.1, 1.2, 2.1, 1.2, "Optional B-mode\nultrasound image", "#e8f8f4", AQUA)
box(ax, 3.0, 4.5, 2.4, 0.95, "Track A\nNAFLD detection\np(NAFLD)", "white", BLUE, True)
box(ax, 3.0, 3.2, 2.4, 0.95, "Track B (NAFLD-positive)\nfibrosis triage\np(F≥2), p(F≥3)", "white", BLUE, True)
box(ax, 3.0, 1.3, 2.4, 0.95, "Track C\nimage steatosis\np(steatosis | image)", "white", AQUA, True)
box(ax, 3.0, 0.1, 2.4, 0.9, "Track D  risk context\nCox models (Olmsted,\nNHANES III)", "white", ORANGE, True)
box(ax, 6.2, 3.2, 1.9, 2.25, "Calibration\n(Platt / isotonic,\nfit on development)\n+\nAbstention\n(threshold τ fixed\non development)", "#f5f5f5", INK2)
box(ax, 8.6, 3.5, 1.35, 1.6, "Decision\n+ abstain flag\n+ explanation\n(SHAP, counter-\nfactuals)", "#eef4fd", BLUE, True, 8)
box(ax, 6.2, 1.3, 3.75, 0.95, "Shown side by side with the marker result\n(not merged: no validated paired data)", "#e8f8f4", AQUA, fs=8)
box(ax, 6.2, 0.1, 3.75, 0.9, "\"People with a similar profile:\nobserved 5-year rate …\"", "#fff3ec", ORANGE, fs=8)
for y in (4.97, 3.67): arrow(ax, 2.2, 4.4, 3.0, y)
arrow(ax, 2.2, 1.8, 3.0, 1.78); arrow(ax, 2.2, 3.9, 3.0, 0.6)
for y in (4.97, 3.67): arrow(ax, 5.4, y, 6.2, y if y < 4.5 else 4.6)
arrow(ax, 8.1, 4.3, 8.6, 4.3); arrow(ax, 5.4, 1.78, 6.2, 1.78); arrow(ax, 5.4, 0.55, 6.2, 0.55)
save(fig, "f1_architecture.png")

# ---------------------------------------------------------------- F2 datasets
ds = [("NHANES 2017–18 (development, A/B)", 4443), ("NHANES 2021–23 (temporal test, A/B)", 5089),
      ("Wuhan, China (2nd external test, A)", 1592), ("Byra (image branch, C) – patients", 55),
      ("Olmsted NAFLD cohort (risk, D)", 17549), ("NHANES III + mortality (risk, D)", 12587)]
fig, ax = plt.subplots(figsize=(8, 3.2))
names, ns = zip(*ds); y = np.arange(len(ds))[::-1]
ax.barh(y, ns, color=BLUE, height=0.55)
for yi, n in zip(y, ns): ax.text(n + 250, yi, f"{n:,}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(y, names); ax.set_xlabel("eligible people (after NAFLD exclusions)")
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlim(0, 20500)
ax.set_title("Verified NAFLD datasets used in Phase 2", loc="left", color=INK, fontsize=10)
save(fig, "f2_datasets.png")


# ---------------------------------------------------------------- forest helper
def forest(ax, rows, xlabel, ref=None, xlim=None, log=False):
    y = np.arange(len(rows))[::-1]
    for yi, (lab, est, lo, hi, col) in zip(y, rows):
        if lo is not None: ax.plot([lo, hi], [yi, yi], color=col, lw=2, solid_capstyle="round")
        ax.plot(est, yi, "o", color=col, ms=8, mec="white", mew=1.5)
        txt = f"{est:.3f}" if lo is None else f"{est:.3f} [{lo:.3f}, {hi:.3f}]"
        ax.text(1.02, yi, txt, transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlabel(xlabel); ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    if ref is not None: ax.axvline(ref, color=INK2, lw=0.8, ls="--")
    if log: ax.set_xscale("log")
    if xlim: ax.set_xlim(*xlim)


# ---------------------------------------------------------------- F3 Track A
fig, axs = plt.subplots(2, 1, figsize=(8, 4.6), gridspec_kw={"height_ratios": [4, 3]})
forest(axs[0], [("Logistic, 11 markers", .850, .837, .861, BLUE), ("HistGB, 16 markers", .851, .840, .863, BLUE),
                ("FLI (fit-free score)", .849, .837, .861, GREY), ("HSI (fit-free score)", .815, .801, .827, GREY)],
       "", xlim=(0.70, 0.90))
axs[0].set_title("NHANES 2021–23 temporal test (n = 5,089) – NAFLD = CAP ≥ 302 dB/m", loc="left", color=INK, fontsize=9.5)
forest(axs[1], [("NHANES-trained model", .764, .735, .792, BLUE), ("HSI (fit-free score)", .768, .738, .796, GREY),
                ("Wuhan-internal CV (ceiling)", .781, .753, .809, AQUA)], "AUROC (95% bootstrap CI)", xlim=(0.70, 0.90))
axs[1].set_title("Wuhan external test, strict non-drinkers (n = 1,072) – NAFLD by ultrasound", loc="left", color=INK, fontsize=9.5)
fig.tight_layout(); save(fig, "f3_trackA.png")

# ---------------------------------------------------------------- F4 Track B
fig, axs = plt.subplots(2, 1, figsize=(8, 4.4))
forest(axs[0], [("Logistic, 16 markers", .740, .709, .770, BLUE), ("NFS", .657, .620, .693, GREY),
                ("FIB-4", .576, .539, .613, ORANGE)], "", ref=0.5, xlim=(0.45, 0.85))
axs[0].set_title("F≥2 (LSM ≥ 8.2 kPa) within NAFLD – temporal test n = 1,315", loc="left", color=INK, fontsize=9.5)
forest(axs[1], [("Logistic, 16 markers", .776, .743, .809, BLUE), ("NFS", .699, .663, .739, GREY),
                ("FIB-4", .591, .547, .635, ORANGE)], "AUROC (95% bootstrap CI); dashed line = chance", ref=0.5, xlim=(0.45, 0.85))
axs[1].set_title("F≥3 (LSM ≥ 9.7 kPa) within NAFLD – the headline comparison", loc="left", color=INK, fontsize=9.5)
fig.tight_layout(); save(fig, "f4_trackB.png")

# ---------------------------------------------------------------- F5 net benefit F>=3
th = np.array([0.1, 0.2, 0.3]); m = [0.0927, 0.0561, 0.0399]; ra = [0.0798, -0.0352, -0.1831]
fig, ax = plt.subplots(figsize=(7, 3.2)); w = 0.035
ax.bar(th - w / 2 - 0.002, m, w, color=BLUE, label="16-marker logistic model")
ax.bar(th + w / 2 + 0.002, ra, w, color=GREY, label="Refer everyone with NAFLD")
ax.axhline(0, color=INK2, lw=0.8)
for t, a, b in zip(th, m, ra):
    ax.text(t - w / 2 - 0.002, a + 0.006, f"{a:.3f}", ha="center", fontsize=8, color=INK)
    ax.text(t + w / 2 + 0.002, b - 0.016 if b < 0 else b + 0.006, f"{b:.3f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(th, [f"{t:.1f}" for t in th]); ax.set_xlabel("threshold probability (how many referrals one true F≥3 is worth)")
ax.set_ylabel("net benefit"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", fontsize=8)
ax.set_title("Decision value for F≥3 triage, NHANES 2021–23", loc="left", color=INK, fontsize=10)
save(fig, "f5_netbenefit.png")

# ---------------------------------------------------------------- F6 Byra images
bf = pd.read_csv(ROOT / "data/archive_unpaired/processed/nafld_cohorts/byra_frames.csv")
pat = bf.groupby("patient_id").fat_percent.first().sort_values()
picks = [pat.index[0], pat.index[len(pat) // 3], pat.index[2 * len(pat) // 3], pat.index[-1]]
fig, axs = plt.subplots(1, 4, figsize=(10, 2.9))
for ax, pid in zip(axs, picks):
    r = bf[(bf.patient_id == pid) & (bf.frame == 0)].iloc[0]
    ax.imshow(Image.open(ROOT / "data/archive_unpaired/raw/byra/frames" / r.path).convert("L"), cmap="gray"); ax.axis("off")
    ax.set_title(f"patient {pid}: biopsy fat {r.fat_percent:g}%\n{'steatosis' if r.steatosis else 'no steatosis'} (label)",
                 fontsize=8.5, color=INK)
fig.tight_layout(); save(fig, "f6_byra.png")

# ---------------------------------------------------------------- F7 risk HRs
rows = [("Olmsted: NAFLD → incident type 2 diabetes", 2.054, 1.755, 2.404, BLUE),
        ("Olmsted: NAFLD → all-cause death", 1.437, 1.242, 1.661, BLUE),
        ("Olmsted: NAFLD → heart failure", 1.252, 1.026, 1.527, BLUE),
        ("Olmsted: NAFLD → myocardial infarction", 1.251, 0.976, 1.604, BLUE),
        ("Olmsted: NAFLD → stroke", 1.176, 0.961, 1.438, BLUE),
        ("NHANES III: ultrasound NAFLD → all-cause death", 1.134, 1.050, 1.226, AQUA),
        ("NHANES III: ultrasound NAFLD → CVD death", 1.047, 0.919, 1.194, AQUA),
        ("NHANES III: FIB-4 ≥ 2.67 → all-cause death", 1.371, 1.130, 1.662, ORANGE),
        ("NHANES III: FIB-4 ≥ 2.67 → CVD death", 1.515, 1.119, 2.051, ORANGE)]
fig, ax = plt.subplots(figsize=(8, 4.2))
forest(ax, rows, "hazard ratio, log scale (95% CI); dashed line = no effect", ref=1.0, log=True, xlim=(0.85, 2.6))
ax.set_xticks([0.9, 1, 1.25, 1.5, 2, 2.5], ["0.9", "1", "1.25", "1.5", "2", "2.5"])
for t in ax.get_xticklabels(): t.set_text(t.get_text())
ax.set_title("Track D: what NAFLD and FIB-4 mean for future events (adjusted Cox models)", loc="left", color=INK, fontsize=10)
save(fig, "f7_risk.png")

# ---------------------------------------------------------------- F8 calibration Olmsted
q = [1, 2, 3, 4, 5]; pr = [.0069, .0087, .0121, .0172, .0396]; ob = [.0043, .0061, .0157, .0214, .0486]
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.plot([0, .055], [0, .055], color=GREY, lw=1, ls="--")
ax.plot(pr, ob, "-o", color=BLUE, lw=2, ms=8, mec="white", mew=1.5)
for x, y_, k in zip(pr, ob, q): ax.text(x + .0012, y_ - .003, f"Q{k}", fontsize=8, color=INK2)
ax.set_xlabel("predicted 5-year risk"); ax.set_ylabel("observed 5-year rate (Kaplan–Meier)")
ax.set_xlim(0, .055); ax.set_ylim(0, .055); ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Olmsted: incident NAFLD, calibration\nby risk quintile (dashed = perfect)", loc="left", color=INK, fontsize=9.5)
save(fig, "f8_calibration.png")

# ---------------------------------------------------------------- F9 roadmap
wp = [("WP0 Hygiene, data layer, access requests", 1, 1), ("WP1 Pre-registration (hypotheses, frozen test script)", 1, 2),
      ("WP2 Learners + feature sets (N2–N4)", 2, 4), ("WP3 Calibration + abstention (N5, N6)", 4, 5),
      ("M1/G1 Freeze bundles, one external run (N7)", 5, 5), ("WP4 Sensitivity + subgroups (N8, N1)", 6, 7),
      ("WP5 Image branch (N11)", 6, 8), ("WP6 Explainability (N9, N10)", 7, 9), ("WP7 Risk module + Wuhan (N12–N14)", 8, 9),
      ("M2/G2 System frozen, model card", 10, 10), ("WP8 Integration: API v3, UI, Docker", 10, 12),
      ("WP9 Tests + CI", 12, 13), ("WP10 Thesis + paper + README", 13, 15), ("M3 Review package", 15, 15), ("Buffer / viva rehearsal", 16, 16)]
fig, ax = plt.subplots(figsize=(9, 4.6)); y = np.arange(len(wp))[::-1]
for yi, (lab, s, e) in zip(y, wp):
    milestone = lab.startswith("M")
    ax.barh(yi, e - s + 1, left=s - 0.5, height=0.55, color=ORANGE if milestone else BLUE)
ax.set_yticks(y, [w_[0] for w_ in wp], fontsize=8); ax.set_xticks(range(1, 17)); ax.set_xlim(0.4, 16.6)
ax.set_xlabel("week (Dec 2026 → Mar/Apr 2027); orange = milestone / gate")
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Phase 2 roadmap (16 weeks)", loc="left", color=INK, fontsize=10)
save(fig, "f9_roadmap.png")

# ---------------------------------------------------------------- F10 validation design
fig, ax = plt.subplots(figsize=(10, 3.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
box(ax, 0.1, 1.0, 2.2, 1.2, "NHANES 2017–18\nn = 4,443\ndevelopment only", "#eef4fd", BLUE, True)
box(ax, 2.8, 1.0, 2.3, 1.2, "Nested 5×5 CV\nmodel, features,\ncalibrator, τ chosen", "white", BLUE)
box(ax, 5.6, 1.0, 1.6, 1.2, "FREEZE\nbundle + hash\ncommitted", "#f5f5f5", INK2, True)
box(ax, 7.7, 1.9, 2.2, 0.95, "NHANES 2021–23\nn = 5,089 – run once", "#fff3ec", ORANGE, True)
box(ax, 7.7, 0.35, 2.2, 0.95, "Wuhan, China\nn = 1,592 – run once", "#fff3ec", ORANGE, True)
arrow(ax, 2.3, 1.6, 2.8, 1.6); arrow(ax, 5.1, 1.6, 5.6, 1.6); arrow(ax, 7.2, 1.75, 7.7, 2.35); arrow(ax, 7.2, 1.45, 7.7, 0.85)
ax.text(5, 0.05, "0 shared participants between cycles (SEQN check). No pooling across reference standards.",
        ha="center", fontsize=8, color=INK2)
save(fig, "f10_validation.png")
print("figures:", sorted(p.name for p in OUT.glob("*.png")))
