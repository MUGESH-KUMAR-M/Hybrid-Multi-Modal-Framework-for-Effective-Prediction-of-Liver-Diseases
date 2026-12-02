"""Analysis tables from NHANES (2017-2018, 2021-2023 elastography cycles; NHANES III + mortality).

Column names follow the Mendeley/HepatoFusion paired table (`age, sex, bmi, waist_cm, alt,
ast, glucose, cholesterol, ldl, hdl, triglycerides`) so models and harmonisation code can be
reused; extra markers keep their usual short names.

Labels (continuous NHANES, FibroScan):
    steatosis_s1   CAP >= 302 dB/m   (Eddowes et al., Gastroenterology 2019, Youden cut-off vs biopsy S>=1)
    steatosis_s2   CAP >= 331 dB/m   (same study, S>=2)
    fibrosis_f2    LSM >= 8.2 kPa    (same study, F>=2)
    fibrosis_f3    LSM >= 9.7 kPa    (F>=3)
    fibrosis_f4    LSM >= 13.6 kPa   (F4, cirrhosis range)
These are *measurement-defined* labels (FibroScan), not biopsy; report them as such.

MASLD (Rinella et al., J Hepatol 2023 Delphi consensus): steatosis + >= 1 cardiometabolic
criterion, and no other cause. Blood pressure is not loaded here, so the cardiometabolic count
is a lower bound (documented in docs/Phase2_Dataset_Research.md).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from .sas_fixed_width import read_fixed_width, read_mortality

CAP_S1, CAP_S2, LSM_F2, LSM_F3, LSM_F4 = 302.0, 331.0, 8.2, 9.7, 13.6
GRAMS_PER_US_DRINK = 14.0
# ALQ121 "past 12 months, how often drank" -> drinking days per week
ALQ121_DAYS_PER_WEEK = {0: 0.0, 1: 7.0, 2: 5.5, 3: 3.5, 4: 2.0, 5: 1.0, 6: 2.5 / 4.345,
                        7: 1.0 / 4.345, 8: 9.0 / 52.0, 9: 4.5 / 52.0, 10: 1.5 / 52.0}

CYCLES = {"J": "nhanes_2017_2018", "L": "nhanes_2021_2023"}


def _xpt(raw: Path, name: str) -> pd.DataFrame:
    return pd.read_sas(raw / f"{name}.xpt", format="xport")


def _alcohol_g_per_day(alq: pd.DataFrame) -> pd.Series:
    never = alq["ALQ111"] == 2                       # never had a drink in life
    freq = alq["ALQ121"].map(ALQ121_DAYS_PER_WEEK)   # 77/99 -> NaN
    per_day = alq["ALQ130"].where(alq["ALQ130"] < 77)
    g = freq * per_day * GRAMS_PER_US_DRINK / 7.0
    g = g.where(~(freq == 0), 0.0)                   # did not drink in past 12 months
    return g.where(~never, 0.0)


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Fit-free clinical scores used as comparators (formulas as published)."""
    female = (df["sex"] == 0).astype(float)
    diab = (df.get("hba1c") >= 6.5).astype(float).where(df.get("hba1c").notna())
    df["fib4"] = df["age"] * df["ast"] / (df["platelets"] * np.sqrt(df["alt"]))                     # Sterling 2006
    df["hsi"] = 8 * df["alt"] / df["ast"] + df["bmi"] + 2 * female + 2 * diab                        # Lee 2010
    x = (0.953 * np.log(df["triglycerides"]) + 0.139 * df["bmi"] + 0.718 * np.log(df["ggt"])
         + 0.053 * df["waist_cm"] - 15.745)
    df["fli"] = 100 / (1 + np.exp(-x))                                                              # Bedogni 2006
    ifg = ((df.get("hba1c") >= 5.7) | (df.get("glucose_fasting") >= 110)).astype(float)
    df["nfs"] = (-1.675 + 0.037 * df["age"] + 0.094 * df["bmi"] + 1.13 * ifg + 0.99 * df["ast"] / df["alt"]
                 - 0.013 * df["platelets"] - 0.66 * df["albumin"])                                   # Angulo 2007
    return df


def build_nhanes_lux(raw: Path, cycle: str) -> pd.DataFrame:
    """One row per participant who had the elastography exam (any age); filters are flags."""
    t = {k: _xpt(raw, f"{k}_{cycle}") for k in
         ["DEMO", "BMX", "BIOPRO", "HDL", "TRIGLY", "GLU", "TCHOL", "LUX", "ALQ", "HEPC", "HEPBD", "GHB", "CBC"]}
    tg_fast = "LBXTR" if "LBXTR" in t["TRIGLY"] else "LBXTLG"   # renamed in 2021-2023
    d = t["LUX"][["SEQN", "LUAXSTAT", "LUXSMED", "LUXSIQR", "LUXSIQRM", "LUXCAPM", "LUXCPIQR"]]
    pick = [("DEMO", ["RIDAGEYR", "RIAGENDR", "RIDRETH3", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]),
            ("BMX", ["BMXBMI", "BMXWAIST"]),
            ("BIOPRO", ["LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAPSI", "LBXSAL", "LBXSTB", "LBXSGL", "LBXSTR"]),
            ("HDL", ["LBDHDD"]), ("TCHOL", ["LBXTC"]), ("TRIGLY", [tg_fast, "LBDLDL"]), ("GLU", ["LBXGLU"]),
            ("GHB", ["LBXGH"]), ("CBC", ["LBXPLTSI"]), ("HEPBD", ["LBDHBG"]), ("HEPC", ["LBXHCR"])]
    for k, cols in pick:
        d = d.merge(t[k][["SEQN"] + cols], on="SEQN", how="left")
    alq = t["ALQ"][["SEQN"]].assign(alcohol_g_day=_alcohol_g_per_day(t["ALQ"]))
    d = d.merge(alq, on="SEQN", how="left")

    out = pd.DataFrame({
        "seqn": d.SEQN.astype("int64"), "cycle": CYCLES[cycle],
        "age": d.RIDAGEYR, "sex": (d.RIAGENDR == 1).astype(int),       # 1 = male, 0 = female (as in the paired table)
        "race_eth": d.RIDRETH3, "bmi": d.BMXBMI, "waist_cm": d.BMXWAIST,
        "alt": d.LBXSATSI, "ast": d.LBXSASSI, "ggt": d.LBXSGTSI, "alp": d.LBXSAPSI,
        "albumin": d.LBXSAL, "bilirubin": d.LBXSTB, "platelets": d.LBXPLTSI, "hba1c": d.LBXGH,
        "glucose": d.LBXSGL,                    # serum glucose, not necessarily fasting (full sample)
        "glucose_fasting": d.LBXGLU,            # fasting subsample only
        "cholesterol": d.LBXTC, "hdl": d.LBDHDD, "ldl": d.LBDLDL,
        "triglycerides": d.LBXSTR,              # serum biochemistry TG, full sample
        "triglycerides_fasting": d[tg_fast],
        "cap": d.LUXCAPM, "lsm": d.LUXSMED, "lsm_iqr_ratio": d.LUXSIQRM,
        "exam_complete": (d.LUAXSTAT == 1).astype(int),
        "hbsag_pos": (d.LBDHBG == 1).astype(int), "hcv_rna_pos": (d.LBXHCR == 1).astype(int),
        "alcohol_g_day": d.alcohol_g_day,
        "wt_mec": d.WTMEC2YR, "psu": d.SDMVPSU, "strata": d.SDMVSTRA,
    })
    male = out.sex == 1
    out["lsm_reliable"] = ((out.lsm_iqr_ratio <= 30) | (out.lsm < 7.1)).astype(int)   # Boursier 2013 criterion
    out["steatosis_s1"] = (out.cap >= CAP_S1).astype(int).where(out.cap.notna())
    out["steatosis_s2"] = (out.cap >= CAP_S2).astype(int).where(out.cap.notna())
    for name, cut in [("fibrosis_f2", LSM_F2), ("fibrosis_f3", LSM_F3), ("fibrosis_f4", LSM_F4)]:
        out[name] = (out.lsm >= cut).astype(int).where(out.lsm.notna())

    asian = out.race_eth == 6
    tg = out.triglycerides_fasting.fillna(out.triglycerides)
    crit = pd.DataFrame({
        "bmi_waist": (out.bmi >= np.where(asian, 23, 25)) | (out.waist_cm > np.where(male, 94, 80)),
        "glycaemia": (out.hba1c >= 5.7) | (out.glucose_fasting >= 100),
        "triglycerides": tg >= 150,
        "low_hdl": out.hdl <= np.where(male, 40, 50),
    })
    out["cardiometabolic_n"] = crit.sum(axis=1)            # lower bound: blood pressure not loaded
    out["excess_alcohol"] = (out.alcohol_g_day > np.where(male, 30, 20)).astype(int).where(out.alcohol_g_day.notna())
    out["viral_hepatitis"] = ((out.hbsag_pos == 1) | (out.hcv_rna_pos == 1)).astype(int)
    out["masld"] = ((out.steatosis_s1 == 1) & (out.cardiometabolic_n >= 1) & (out.excess_alcohol != 1)
                    & (out.viral_hepatitis == 0)).astype(int).where(out.cap.notna())
    out["analysis_eligible"] = ((out.age >= 18) & (out.exam_complete == 1) & out.cap.notna() & out.lsm.notna()
                                & (out.lsm_reliable == 1) & (out.viral_hepatitis == 0)
                                & (out.excess_alcohol != 1)).astype(int)
    return add_scores(out)


# ------------------------------------------------------------------ NHANES III (1988-1994)
MMOL_TO_MGDL = {"cholesterol": 38.67, "hdl": 38.67, "triglycerides": 88.57, "glucose": 18.016}


def nhanes3_alcohol_g_per_day(d: pd.DataFrame) -> pd.Series:
    """NHANES III adult alcohol intake (g/day) from the MEC interview.

    days drank in the past 12 months (MAPE3S) / 365 * drinks per drinking day (MAPE4) * 14 g.
    MAPE1/MAPE2 == 2 (fewer than 12 drinks in life / in the past year) -> 0 g. Out-of-range or
    reserve codes (days > 365, drinks >= 88) -> unknown (NaN), never zero.
    """
    g = d.MAPE3S.where(d.MAPE3S <= 365) / 365.0 * d.MAPE4.where(d.MAPE4 < 88) * GRAMS_PER_US_DRINK
    return g.where(~((d.MAPE1 == 2) | (d.MAPE2 == 2)), 0.0)


def build_nhanes3(raw: Path, mortality_dat: Path) -> pd.DataFrame:
    hg = pd.read_sas(raw / "HGUHS.xpt", format="xport")
    lab = read_fixed_width(raw / "lab.dat", raw / "lab.sas",
                           ["SEQN", "HSAGEIR", "HSSEX", "DMARETHN", "WTPFEX6", "PHPFAST", "PLPSI", "TCPSI",
                            "TGPSI", "HDPSI", "G1PSI", "ASPSI", "ATPSI", "GGPSI", "APPSI", "AMPSI", "TBPSI", "GHP",
                            "SAP", "HCP"])          # SAP = HBsAg, HCP = HCV antibody (1 = positive)
    # MAPE* = adult MEC alcohol interview: >=12 drinks in life / in last 12 months, days drank, drinks per day
    exam = read_fixed_width(raw / "exam.dat", raw / "exam.sas",
                            ["SEQN", "BMPBMI", "BMPWAIST", "MAPE1", "MAPE2", "MAPE3S", "MAPE4"])
    mort = read_mortality(mortality_dat)
    d = hg.assign(SEQN=hg.SEQN.astype("int64")).merge(lab, on="SEQN", how="left").merge(exam, on="SEQN", how="left")
    d = d.merge(mort, on="SEQN", how="left")
    out = pd.DataFrame({
        "seqn": d.SEQN, "age": d.HSAGEIR, "sex": (d.HSSEX == 1).astype(int), "race_eth": d.DMARETHN,
        "bmi": d.BMPBMI, "waist_cm": d.BMPWAIST, "fasting_hours": d.PHPFAST,
        "alt": d.ATPSI, "ast": d.ASPSI, "ggt": d.GGPSI, "alp": d.APPSI, "albumin": d.AMPSI / 10.0,
        "bilirubin": d.TBPSI / 17.1, "platelets": d.PLPSI, "hba1c": d.GHP,
        "cholesterol": d.TCPSI * MMOL_TO_MGDL["cholesterol"], "hdl": d.HDPSI * MMOL_TO_MGDL["hdl"],
        "triglycerides": d.TGPSI * MMOL_TO_MGDL["triglycerides"], "glucose": d.G1PSI * MMOL_TO_MGDL["glucose"],
        "us_grade": d.GUPHSPF.where(d.GUPHSPF.isin([1, 2, 3, 4])),        # 1 normal .. 4 severe
        "us_steatosis": (d.GUPHSPFR == 2).astype(int).where(d.GUPHSPFR.isin([1, 2])),  # moderate/severe
        "us_liver_kidney_contrast": d.GUPHSLKC, "us_parenchymal_brightness": d.GUPHSPB,
        "us_deep_attenuation": d.GUPHSDBA, "us_vessel_walls": d.GUPHSVW, "us_gallbladder_wall": d.GUPHSDGB,
        "wt_exam": d.WTPFEX6,
        "mort_eligible": d.ELIGSTAT, "died": d.MORTSTAT, "followup_months": d.PERMTH_EXM,
        "cause_group": d.UCOD_LEADING,
    })
    out["glucose_fasting"] = out.glucose.where(out.fasting_hours >= 8)
    out["cvd_death"] = (out.cause_group.isin([1, 5]) & (out.died == 1)).astype(int).where(out.died.notna())

    g = nhanes3_alcohol_g_per_day(d)
    out["alcohol_g_day"] = g
    male = out.sex == 1
    out["excess_alcohol"] = (g > np.where(male, 30, 20)).astype(int).where(g.notna())
    out["viral_hepatitis"] = ((d.SAP == 1) | (d.HCP == 1)).astype(int)
    # NAFLD in the classical sense: ultrasound steatosis without excess alcohol or viral hepatitis
    out["nafld_us"] = ((out.us_steatosis == 1) & (out.excess_alcohol != 1) & (out.viral_hepatitis == 0)).astype(int).where(out.us_steatosis.notna())
    out["analysis_eligible"] = ((out.age >= 20) & (out.age <= 74) & out.us_steatosis.notna()
                                & (out.mort_eligible == 1) & out.followup_months.notna()
                                & (out.excess_alcohol != 1) & (out.viral_hepatitis == 0)).astype(int)
    return add_scores(out)
