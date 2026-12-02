"""Data-quality profile used for every external table: size, labels, missingness, duplicates,
class balance and physiologically implausible values."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

# Plausible adult ranges (wide on purpose: they flag unit or parsing errors, not disease).
PLAUSIBLE = {
    "age": (0, 120), "bmi": (10, 90), "waist_cm": (40, 250), "alt": (1, 5000), "ast": (1, 5000),
    "ggt": (1, 5000), "alp": (5, 3000), "albumin": (1, 7), "bilirubin": (0, 40), "platelets": (5, 1500),
    "hba1c": (3, 20), "glucose": (20, 1000), "glucose_fasting": (20, 1000), "cholesterol": (40, 1000),
    "hdl": (5, 250), "ldl": (5, 600), "triglycerides": (10, 6000), "cap": (100, 400), "lsm": (1.5, 75),
    "sbp": (60, 280), "dbp": (30, 180),
}


def profile(df: pd.DataFrame, name: str, id_col: str, label_cols: Iterable[str],
            feature_cols: Optional[List[str]] = None) -> Dict:
    feature_cols = feature_cols or [c for c in df.columns if c in PLAUSIBLE]
    out: Dict = {"dataset": name, "rows": int(len(df)), "unique_ids": int(df[id_col].nunique()),
                 "duplicate_ids": int(df[id_col].duplicated().sum())}
    feat = df[feature_cols]
    out["duplicate_feature_rows"] = int(feat.dropna(how="all").duplicated().sum())
    out["missing_fraction"] = {c: round(float(v), 4) for c, v in feat.isna().mean().items() if v > 0}
    bad = {}
    for c in feature_cols:
        lo, hi = PLAUSIBLE.get(c, (-np.inf, np.inf))
        n = int(((df[c] < lo) | (df[c] > hi)).sum())
        if n:
            bad[c] = n
    out["implausible_values"] = bad
    out["labels"] = {}
    for c in label_cols:
        vc = df[c].value_counts(dropna=False).sort_index()
        out["labels"][c] = {str(k): int(v) for k, v in vc.items()}
    return out
