"""Track E clinical model: overall survival after the first TACE for hepatocellular carcinoma (HCC).

Intended use
    Input  : pre-treatment clinical data of an adult with HCC who has just had (or is about to have) a first TACE.
    Output : a risk score (Cox linear predictor; higher = shorter expected survival) and the probability of being
             alive 1, 2 and 3 years after that first TACE.
    It does NOT diagnose liver disease and does NOT apply to other liver conditions or other HCC treatments.

Model: penalised Cox proportional-hazards on pre-treatment inputs only (see src/hcc/registry.py for the
columns that must never be inputs). Survival probabilities use the Breslow baseline of the fitted model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from src.hcc import registry

HORIZONS_DAYS = {"1y": 365, "2y": 730, "3y": 1095}

# Raw inputs a user must supply (units as in WAW-TACE; albumin is g/dL in the data even though the codebook says g/L).
RAW_INPUTS = {
    "age": "years",
    "female": "0/1",
    "etiology": "one of: viral, alcoholic, other",
    "lesions_number": "count of HCC lesions on pre-TACE CT",
    "largest_diameter_mm": "maximal axial diameter of the largest lesion, portal phase (mm)",
    "albumin_g_dl": "g/dL",
    "bilirubin_mg_dl": "mg/dL",
    "afp_ng_ml": "ng/mL",
    "inr": "ratio",
    "creatinine_mg_dl": "mg/dL",
    "alt_iu_l": "IU/L",
}


FEATURE_SOURCES = {
    "age_10y": ["age"], "female": ["female"], "etiology_viral": ["etiology"], "etiology_alcoholic": ["etiology"],
    "multifocal": ["lesions_number"], "log2_largest_diameter": ["largest_diameter_mm"],
    "albi": ["albumin_g_dl", "bilirubin_mg_dl"], "log10_afp": ["afp_ng_ml"], "inr": ["inr"],
    "log2_creatinine": ["creatinine_mg_dl"], "log2_alt": ["alt_iu_l"],
}


def required_inputs(features) -> list:
    return sorted({src for f in features for src in FEATURE_SOURCES[f]})


def albi_score(albumin_g_dl, bilirubin_mg_dl):
    """ALBI = 0.66*log10(bilirubin umol/L) - 0.085*albumin g/L (Johnson et al., J Clin Oncol 2015)."""
    return 0.66 * np.log10(np.asarray(bilirubin_mg_dl, float) * 17.1) - 0.085 * np.asarray(albumin_g_dl, float) * 10


def raw_from_waw(d: pd.DataFrame) -> pd.DataFrame:
    """Map the WAW-TACE table to RAW_INPUTS (pre-treatment columns only)."""
    used = {"age", "gender_woman", "etiology", "lesions_number", "lesion1_diameter", "lab_albumin", "lab_bilirubin",
            "lab_afp", "lab_inr", "lab_creatinine", "lab_alt"}
    assert not used & set(registry.WAW_FORBIDDEN_AS_INPUT)
    return pd.DataFrame({
        "age": d.age.astype(float), "female": d.gender_woman.astype(float),
        "etiology": d.etiology.map({"virus": "viral", "alcoholic": "alcoholic", "other": "other"}),
        "lesions_number": d.lesions_number.astype(float), "largest_diameter_mm": d.lesion1_diameter.astype(float),
        "albumin_g_dl": d.lab_albumin.astype(float), "bilirubin_mg_dl": d.lab_bilirubin.astype(float),
        "afp_ng_ml": d.lab_afp.astype(float), "inr": d.lab_inr.astype(float),
        "creatinine_mg_dl": d.lab_creatinine.astype(float), "alt_iu_l": d.lab_alt.astype(float),
    })


# "compact" = the components of the existing TACE scores (HAP / mHAP-II / ALBI-TAE / six-and-twelve) kept continuous;
# fixed a priori from those scores, not selected from this cohort's results.
FEATURE_SETS = {
    "full": ["age_10y", "female", "etiology_viral", "etiology_alcoholic", "multifocal", "log2_largest_diameter",
             "albi", "log10_afp", "inr", "log2_creatinine", "log2_alt"],
    "compact": ["albi", "log10_afp", "log2_largest_diameter", "multifocal"],
}


def design(raw: pd.DataFrame) -> pd.DataFrame:
    """Model matrix. Skewed labs are logged; liver function enters as ALBI (albumin + bilirubin together)."""
    x = pd.DataFrame(index=raw.index)
    x["age_10y"] = raw.age / 10
    x["female"] = raw.female
    x["etiology_viral"] = (raw.etiology == "viral").astype(float)
    x["etiology_alcoholic"] = (raw.etiology == "alcoholic").astype(float)
    x["multifocal"] = (raw.lesions_number >= 2).astype(float)
    x["log2_largest_diameter"] = np.log2(raw.largest_diameter_mm)
    x["albi"] = albi_score(raw.albumin_g_dl, raw.bilirubin_mg_dl)
    x["log10_afp"] = np.log10(raw.afp_ng_ml.clip(lower=1))
    x["inr"] = raw.inr
    x["log2_creatinine"] = np.log2(raw.creatinine_mg_dl)
    x["log2_alt"] = np.log2(raw.alt_iu_l)
    return x


@dataclass
class CoxBundle:
    features: List[str]
    mean: Dict[str, float]
    sd: Dict[str, float]
    coef: Dict[str, float]               # per standardised unit
    baseline_survival: Dict[str, float]  # S0 at each horizon (for linear predictor 0 = cohort-mean profile)
    penalizer: float
    training_ranges: Dict[str, List[float]]   # 1st-99th percentile of the raw inputs
    risk_score_percentiles: List[float]       # training risk-score distribution (0..100 step 10)
    note: str = ""

    def risk_score(self, x: pd.DataFrame) -> np.ndarray:
        z = (x[self.features] - pd.Series(self.mean)) / pd.Series(self.sd)
        return z.values @ np.array([self.coef[f] for f in self.features])

    def survival(self, x: pd.DataFrame) -> pd.DataFrame:
        lp = self.risk_score(x)
        return pd.DataFrame({h: self.baseline_survival[h] ** np.exp(lp) for h in HORIZONS_DAYS}, index=x.index)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=1))

    @classmethod
    def load(cls, path: Path) -> "CoxBundle":
        return cls(**json.loads(Path(path).read_text()))


def fit_cox(x: pd.DataFrame, time, event, penalizer: float) -> CoxPHFitter:
    df = x.assign(T=np.asarray(time, float), E=np.asarray(event, int))
    return CoxPHFitter(penalizer=penalizer, l1_ratio=0.0).fit(df, "T", "E")


def fit_bundle(raw: pd.DataFrame, time, event, penalizer: float, note: str = "",
               feature_set: str = "full") -> CoxBundle:
    x = design(raw)[FEATURE_SETS[feature_set]]
    keep = [c for c in x.columns if x[c].std() > 1e-9]
    mu, sd = x[keep].mean(), x[keep].std()
    m = fit_cox((x[keep] - mu) / sd, time, event, penalizer)
    lp = ((x[keep] - mu) / sd).values @ m.params_[keep].values
    # Breslow baseline at lp = 0 (mean standardised profile)
    s0 = {h: float(np.exp(-_breslow_cumhaz(np.asarray(time, float), np.asarray(event, int), lp, t)))
          for h, t in HORIZONS_DAYS.items()}
    ranges = {c: [float(raw[c].quantile(0.01)), float(raw[c].quantile(0.99))]
              for c in raw.columns if c != "etiology"}
    return CoxBundle(features=keep, mean=mu.to_dict(), sd=sd.to_dict(), coef=m.params_[keep].to_dict(),
                     baseline_survival=s0, penalizer=penalizer, training_ranges=ranges,
                     risk_score_percentiles=[float(v) for v in np.percentile(lp, np.arange(0, 101, 10))], note=note)


def _breslow_cumhaz(time, event, lp, t) -> float:
    """Breslow estimator of the baseline cumulative hazard H0(t) for linear predictor lp."""
    risk = np.exp(lp)
    h = 0.0
    for u in np.unique(time[(event == 1) & (time <= t)]):
        d = ((time == u) & (event == 1)).sum()
        h += d / risk[time >= u].sum()
    return h


def predict(bundle: CoxBundle, patient: Dict[str, object]) -> Dict[str, object]:
    """Risk score + 1/2/3-year survival for one patient, with warnings for inputs outside the training range."""
    need = required_inputs(bundle.features)
    missing = [k for k in need if patient.get(k) is None]
    if missing:
        raise ValueError(f"missing inputs for this model: {missing}")
    if "etiology" in need and patient["etiology"] not in ("viral", "alcoholic", "other"):
        raise ValueError("etiology must be one of: viral, alcoholic, other")
    for k in need:
        if k != "etiology" and not np.isfinite(float(patient[k])):
            raise ValueError(f"{k} must be a number")
    for k in ("largest_diameter_mm", "albumin_g_dl", "bilirubin_mg_dl", "creatinine_mg_dl", "alt_iu_l"):
        if k in need and float(patient[k]) <= 0:
            raise ValueError(f"{k} must be > 0")
    full = {k: patient.get(k, np.nan) for k in RAW_INPUTS}
    if full["etiology"] is np.nan or full["etiology"] is None:
        full["etiology"] = "other"                       # unused by models without etiology
    raw = pd.DataFrame([full])
    warnings = [f"{k}={float(raw[k].iloc[0]):g} outside the development range {lo:g}-{hi:g} (1st-99th percentile)"
                for k, (lo, hi) in bundle.training_ranges.items()
                if k in need and not (lo <= float(raw[k].iloc[0]) <= hi)]
    x = design(raw)
    lp = float(bundle.risk_score(x)[0])
    surv = {h: round(float(v), 3) for h, v in bundle.survival(x).iloc[0].items()}
    pct = int(np.searchsorted(bundle.risk_score_percentiles, lp) * 10)
    return {"risk_score": round(lp, 3), "risk_percentile_in_development_cohort": min(pct, 100),
            "survival_probability": surv, "inputs_used": need, "warnings": warnings,
            "intended_use": "Overall survival after the first TACE for HCC. Not a diagnosis; not for other liver "
                            "conditions or treatments. Research use only; internally validated (WAW-TACE)."}
