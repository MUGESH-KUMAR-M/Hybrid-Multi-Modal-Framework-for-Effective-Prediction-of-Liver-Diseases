"""Wuhan Union Hospital health-check NAFLD table (Dryad doi:10.5061/dryad.7d7wm3809, CC0).

1,592 adults aged >= 40, NAFLD by liver ultrasound, routine labs. One row per person; no images
(so it is NOT paired image + lab data - it is a second external test for marker-based NAFLD detection).

Issues found on 2026-12-02 and how they are handled
  * `FIB-4 score` is exactly 0 for all 619 non-NAFLD rows and > 0 for all 973 NAFLD rows: the authors
    computed it only for NAFLD cases. It reveals the label -> dropped, never used.
  * Age is given only as 10-year bands (40-49 ... 70-79). Exact age can be back-solved from FIB-4, but only
    for NAFLD rows, which would again leak the label -> band midpoint (45/55/65/75) is used for everyone.
  * Authors mean-imputed missing values (SPSS). Measured labs have <= 2 decimals; imputed cells carry the
    full-precision column mean -> cells with > 2 decimals are set back to missing (< 1 % per column).
  * `Alcohol use` is yes/no without amount, and 357 NAFLD-labelled people report drinking, so the label means
    "fatty liver on ultrasound". `nafld_strict_eligible` = non-drinkers (classical NAFLD); all rows are a
    sensitivity analysis.
  * `ASCVD risk score` is an outcome-type derived score, not a routine marker -> not used as a feature.
Units are converted to the NHANES/US units used everywhere else in the project.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

XLSX = ("Association_of_fat-to-muscle_ratio_with_non-alcoholic_fatty_liver_disease_"
        "a_single-centre_retrospective_study_1.xlsx")
AGE_BAND_MID = {1: 45.0, 2: 55.0, 3: 65.0, 4: 75.0}
MMOL_TO_MGDL = {"TC": 38.67, "HDL-C": 38.67, "LDL-C": 38.67, "TG": 88.57, "FBG": 18.016}
LAB_COLS = ["UA", "FBG", "TC", "TG", "HDL-C", "LDL-C"]      # columns recorded to 2 decimals


def imputed_mask(s: pd.Series) -> pd.Series:
    """True where a value has more than 2 decimals, i.e. was filled with the column mean by the authors."""
    return (s.round(2) - s).abs() > 1e-9


def build_wuhan(raw: Path) -> pd.DataFrame:
    d = pd.read_excel(raw / XLSX)
    d.columns = [c.strip() for c in d.columns]
    imputed = pd.DataFrame({c: imputed_mask(d[c]) for c in LAB_COLS})
    for c in LAB_COLS:
        d.loc[imputed[c], c] = np.nan

    out = pd.DataFrame({
        "id": d["I.D. number"].astype(int),
        "age_band": d["age"].astype(int),
        "age": d["age"].map(AGE_BAND_MID),
        "sex": d["sex"].astype(int),                    # 1 = male, 0 = female (same coding as NHANES tables)
        "bmi": d["BMI"],
        "alt": d["ALT"].astype(float), "ast": d["AST"].astype(float),
        "platelets": d["PLT"].astype(float),
        "glucose": d["FBG"] * MMOL_TO_MGDL["FBG"],      # fasting
        "glucose_fasting": d["FBG"] * MMOL_TO_MGDL["FBG"],
        "cholesterol": d["TC"] * MMOL_TO_MGDL["TC"],
        "hdl": d["HDL-C"] * MMOL_TO_MGDL["HDL-C"],
        "ldl": d["LDL-C"] * MMOL_TO_MGDL["LDL-C"],
        "triglycerides": d["TG"] * MMOL_TO_MGDL["TG"],
        "uric_acid": d["UA"], "sbp": d["SBP"].astype(float), "dbp": d["DBP"].astype(float),
        "fat_to_muscle_ratio": d["FMR"],
        "smoker": d["Tobacco use"], "alcohol_use": d["Alcohol use"],
        "hypertension": d["Hypertension"], "diabetes": d["Diabetes"],
        "nafld_us": d["NAFLD"].astype(int),
        "n_imputed_cells_reset": imputed.sum(axis=1),
    })
    female = (out.sex == 0).astype(float)
    out["hsi"] = 8 * out.alt / out.ast + out.bmi + 2 * female + 2 * out.diabetes.astype(float)   # Lee 2010
    out["nafld_strict_eligible"] = (out.alcohol_use == 0).astype(int)
    return out
