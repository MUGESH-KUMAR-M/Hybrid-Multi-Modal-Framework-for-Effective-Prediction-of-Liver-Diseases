"""Track B (Fibrosis F>=3 within NAFLD): Calibration & Abstention Evaluation (H2).

Develops on NHANES 2017-18 (n=1,234 NAFLD adults), calibrates probabilities and
fits abstention thresholds strictly via dev CV, and evaluates on the frozen
temporal external test set NHANES 2021-23 (n=1,315 NAFLD adults).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "archive_unpaired" / "processed" / "nafld_cohorts"
OUT = ROOT / "results" / "external"

SEED = 42
N_BOOT = 1000
FEATURES_16 = [
    "age", "sex", "bmi", "waist_cm", "alt", "ast", "ggt", "alp",
    "albumin", "platelets", "hba1c", "glucose", "cholesterol", "hdl", "ldl", "triglycerides",
]


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Compute fixed-width Expected Calibration Error."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return round(float(ece), 4)


def boot_auroc_delta(y: np.ndarray, p: np.ndarray, mask: np.ndarray, n_boot: int = N_BOOT) -> List[float]:
    """Paired bootstrap 95% CI for (answered AUROC - full AUROC)."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ym, pm, mm = y[idx], p[idx], mask[idx]
        if len(np.unique(ym)) < 2 or mm.sum() < 10 or len(np.unique(ym[mm])) < 2:
            continue
        deltas.append(roc_auc_score(ym[mm], pm[mm]) - roc_auc_score(ym, pm))
    return [round(float(np.quantile(deltas, 0.025)), 3), round(float(np.quantile(deltas, 0.975)), 3)]


def subgroup_coverage(df: pd.DataFrame, mask: np.ndarray) -> Dict[str, float]:
    """Compute answered-case coverage across clinical subgroups."""
    groups = {
        "female": df["sex"] == 0,
        "male": df["sex"] == 1,
        "age_lt_50": df["age"] < 50,
        "age_ge_50": df["age"] >= 50,
        "bmi_lt_30": df["bmi"] < 30,
        "bmi_ge_30": df["bmi"] >= 30,
        "diabetes_hba1c_ge_6_5": df["hba1c"] >= 6.5,
    }
    return {
        k: round(float(mask[g.fillna(False).values].mean()), 3)
        for k, g in groups.items()
        if g.fillna(False).sum() > 0
    }


def evaluate_track_b() -> dict:
    dev = pd.read_csv(PROC / "nhanes_2017_2018.csv")
    ext = pd.read_csv(PROC / "nhanes_2021_2023.csv")
    dev = dev[(dev.analysis_eligible == 1) & (dev.steatosis_s1 == 1)].reset_index(drop=True)
    ext = ext[(ext.analysis_eligible == 1) & (ext.steatosis_s1 == 1)].reset_index(drop=True)

    y_dev = dev["fibrosis_f3"].values.astype(int)
    y_ext = ext["fibrosis_f3"].values.astype(int)
    X_dev, X_ext = dev[FEATURES_16], ext[FEATURES_16]

    base_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.3)),
    ])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # Uncalibrated baseline
    base_pipe.fit(X_dev, y_dev)
    p_ext_raw = base_pipe.predict_proba(X_ext)[:, 1]

    # Platt-calibrated via dev CV (recalibrates class_weight="balanced" priors)
    cal_model = CalibratedClassifierCV(base_pipe, method="sigmoid", cv=cv)
    cal_model.fit(X_dev, y_dev)
    p_dev_oof = cross_val_predict(cal_model, X_dev, y_dev, cv=cv, method="predict_proba")[:, 1]
    p_ext_cal = cal_model.predict_proba(X_ext)[:, 1]

    # Margin uncertainty score s(x) = |p - 0.5|
    score_dev = np.abs(p_dev_oof - 0.5)
    score_ext = np.abs(p_ext_cal - 0.5)

    full_auroc = round(float(roc_auc_score(y_ext, p_ext_cal)), 3)
    coverage_rows = []
    for target_cov in (0.90, 0.80, 0.70, 0.50):
        tau = float(np.quantile(score_dev, 1.0 - target_cov))
        accepted = score_ext >= tau
        ans_auroc = round(float(roc_auc_score(y_ext[accepted], p_ext_cal[accepted])), 3)
        delta_ci = boot_auroc_delta(y_ext, p_ext_cal, accepted)
        coverage_rows.append({
            "target_coverage": target_cov,
            "actual_coverage": round(float(accepted.mean()), 3),
            "tau": round(tau, 4),
            "answered_n": int(accepted.sum()),
            "answered_auroc": ans_auroc,
            "full_auroc": full_auroc,
            "delta_auroc": round(ans_auroc - full_auroc, 3),
            "delta_auroc_95ci": delta_ci,
            "answered_ece": compute_ece(y_ext[accepted], p_ext_cal[accepted]),
            "subgroup_coverage": subgroup_coverage(ext, accepted),
        })

    return {
        "task": "F>=3 (LSM>=9.7 kPa) within NAFLD",
        "n_dev": int(len(dev)),
        "n_ext": int(len(ext)),
        "prevalence_dev": round(float(y_dev.mean()), 3),
        "prevalence_ext": round(float(y_ext.mean()), 3),
        "uncalibrated": {
            "auroc": round(float(roc_auc_score(y_ext, p_ext_raw)), 3),
            "ece": compute_ece(y_ext, p_ext_raw),
            "brier": round(float(brier_score_loss(y_ext, p_ext_raw)), 4),
        },
        "platt_calibrated": {
            "auroc": full_auroc,
            "ece": compute_ece(y_ext, p_ext_cal),
            "brier": round(float(brier_score_loss(y_ext, p_ext_cal)), 4),
        },
        "abstention": coverage_rows,
    }


def to_markdown(res: dict) -> str:
    lines = [
        "# Track B Reliability: Calibration & Abstention (F>=3 within NAFLD)",
        "",
        f"Dev: NHANES 2017-18 (`n={res['n_dev']}`, prev={res['prevalence_dev']}) -> "
        f"External test: NHANES 2021-23 (`n={res['n_ext']}`, prev={res['prevalence_ext']}).",
        "",
        "## Calibration Comparison (Full External Cohort)",
        "",
        "| Model | AUROC | ECE | Brier |",
        "|---|---|---|---|",
        f"| Uncalibrated (`class_weight=balanced`) | {res['uncalibrated']['auroc']} | {res['uncalibrated']['ece']} | {res['uncalibrated']['brier']} |",
        f"| Platt-calibrated (dev CV sigmoid) | {res['platt_calibrated']['auroc']} | {res['platt_calibrated']['ece']} | {res['platt_calibrated']['brier']} |",
        "",
        "## Risk-Coverage Abstention (Thresholds fixed on dev CV)",
        "",
        "| Target Cov | Actual Cov | Answered n | Answered AUROC | Full AUROC | Delta AUROC [95% CI] | Answered ECE | Min Subgroup Cov |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res["abstention"]:
        min_sub = min(r["subgroup_coverage"].values())
        lines.append(
            f"| {r['target_coverage']:.0%} | {r['actual_coverage']:.1%} | {r['answered_n']} | "
            f"{r['answered_auroc']} | {r['full_auroc']} | {r['delta_auroc']:+.3f} {r['delta_auroc_95ci']} | "
            f"{r['answered_ece']} | {min_sub:.1%} |"
        )
    row80 = next(r for r in res["abstention"] if r["target_coverage"] == 0.80)
    lines += [
        "",
        "## Subgroup Coverage at 80% Target Coverage",
        "",
        "| Subgroup | Coverage |",
        "|---|---|",
    ]
    for k, v in row80["subgroup_coverage"].items():
        lines.append(f"| {k} | {v:.1%} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = evaluate_track_b()
    (OUT / "trackb_reliability.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (OUT / "trackb_reliability.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
